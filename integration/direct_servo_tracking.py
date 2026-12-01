"""Track five expressions and drive the Mega over USB serial."""

import argparse
import os
from pathlib import Path
import time

from computer_vision.expression import detect_expression
from servo_control.direct_serial import NEUTRAL, expression_angles, open_controller, send_angles

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
EXPRESSION_HOLD = 0.2
MIN_SEND_INTERVAL = 0.04


def track(connection, camera_index):
    import cv2
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}")
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            start = time.monotonic()
            last_timestamp = -1
            pending = active = "neutral"
            pending_since = transition_start = start
            current = origin = target = last_sent = NEUTRAL
            last_send_time = start

            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Could not read a webcam frame")

                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                now = time.monotonic()
                timestamp = max(last_timestamp + 1, int((now - start) * 1000))
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)
                now = time.monotonic()

                face_found = bool(result.face_blendshapes)
                scores = {
                    item.category_name: item.score
                    for item in (result.face_blendshapes[0] if face_found else [])
                }
                detected = detect_expression(scores)
                if detected != pending:
                    pending, pending_since = detected, now

                if active != pending and (not face_found or now - pending_since >= EXPRESSION_HOLD):
                    active = pending
                    origin, target = current, expression_angles(active)
                    transition_start = now

                duration = 0.3 if active == "surprise" else 0.4
                progress = min(1.0, (now - transition_start) / duration)
                ease = progress * progress * (3 - 2 * progress)
                current = tuple(a + (b - a) * ease for a, b in zip(origin, target))
                angles = tuple(map(round, current))
                if angles != last_sent and now - last_send_time >= MIN_SEND_INTERVAL:
                    send_angles(connection, angles)
                    last_sent, last_send_time = angles, now

                status = detected if face_found else "No face"
                cv2.putText(frame, f"{status} | Servos: {last_sent} | Q to quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.imshow("Animatronic Face - Direct Servo Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=os.environ.get("ARDUINO_PORT"),
                        help="Arduino serial port (defaults to ARDUINO_PORT)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--test-serial", action="store_true",
                        help="Send a test pose and return to neutral without opening the camera")
    args = parser.parse_args()
    if not args.port:
        parser.error("set --port or ARDUINO_PORT")

    try:
        with open_controller(args.port) as connection:
            if args.test_serial:
                test_pose = (90, 75, 105, 90)
                send_angles(connection, test_pose)
                print("Arduino acknowledged 90,75,105,90")
                time.sleep(1)
            else:
                track(connection, args.camera)
        if args.test_serial:
            print("Arduino acknowledged return to neutral")
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
