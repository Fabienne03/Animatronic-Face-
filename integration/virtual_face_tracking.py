
import cv2
import mediapipe as mp
import numpy as np
import sys
import time
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "computer_vision"))

from virtual_prototype.virtual_face import draw_face
from computer_vision.expression import detect_expression
from servo_control import servo_mapping as servos


MODEL_PATH = str(
    ROOT / "models" / "face_landmarker.task"
)

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1
)

landmarker = (
    mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )
)

cap = cv2.VideoCapture(0)

angles = servos.NEUTRAL_ANGLES.copy()

start = time.monotonic()
last_timestamp = -1

SHOW_LANDMARKS = True

print("Starting Animatronic Face Live Demo...")
print("Q - Quit")
print("L - Toggle facial landmarks")

try:

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    servos.connect_arduino()

    while True:

        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            last_timestamp + 1,
            int((time.monotonic() - start) * 1000)
        )

        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if result.face_blendshapes:

            scores = {
                item.category_name: item.score
                for item in result.face_blendshapes[0]
            }

            # Detect happy, sad, angry, etc.
            expression = detect_expression(scores)

            # Calculate all ten servo angles
            target = servos.map_blendshapes(scores)

            status = "Live Tracking"

        else:

            target = servos.NEUTRAL_ANGLES.copy()

            expression = "No Face Detected"
            status = "Waiting for Face"

        # Smooth movement and transmit to Arduino
        angles = servos.smooth_angles(
            angles, target
        )

        virtual_face = draw_face(
            angles, status, mood=expression
        )

        webcam = frame.copy()

        if SHOW_LANDMARKS and result.face_landmarks:

            h, w = webcam.shape[:2]

            for point in result.face_landmarks[0]:

                x = int(point.x * w)
                y = int(point.y * h)

                cv2.circle(
                    webcam,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

        webcam = cv2.flip(webcam, 1)

        # Give the webcam labels their own space outside the video.
        height = virtual_face.shape[0]
        header_height = 75
        footer_height = 60
        video_height = height - header_height - footer_height
        width = round(webcam.shape[1] * video_height / webcam.shape[0])
        webcam = cv2.resize(webcam, (width, video_height))
        webcam = cv2.copyMakeBorder(
            webcam, header_height, footer_height, 0, 0,
            cv2.BORDER_CONSTANT, value=(34, 29, 25)
        )

        connected = servos.arduino is not None and servos.arduino.is_open
        hardware_status = "Arduino connected" if connected else "Virtual mode"
        hardware_color = (150, 225, 160) if connected else (120, 205, 250)
        labels = (
            ("LIVE WEBCAM", 37, 0.65, (225, 232, 240)),
            (f"Expression: {expression}", 62, 0.55, (225, 232, 240)),
            (hardware_status, height - 34, 0.55, hardware_color),
            ("L  Toggle landmarks   Q  Quit", height - 12, 0.5, (225, 232, 240)),
        )
        for label, y, font_scale, color in labels:
            cv2.putText(
                webcam, label, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, 1, cv2.LINE_AA
            )

        dashboard = np.hstack((webcam, virtual_face))

        display_width = 1200

        scale = (
            display_width / dashboard.shape[1]
        )

        dashboard = cv2.resize(
            dashboard,
            (
                display_width,
                int(dashboard.shape[0] * scale)
            )
        )

        cv2.imshow(
            "Animatronic Face - Live Demo",
            dashboard
        )


        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("l"):
            SHOW_LANDMARKS = not SHOW_LANDMARKS


finally:

    servos.close_arduino()
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

    print("Live demo stopped.")
