
import cv2
import mediapipe as mp
import numpy as np
import sys
import time

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from servo_control import servo_mapping as servos

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import expression detection
from expression import detect_expression

# Import servo mapping and hardware communication
from servo_control import servo_mapping as servos


MODEL_PATH = ROOT / "models" / "face_landmarker.task"

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    landmarker.close()
    raise RuntimeError("Could not open webcam.")


# ==========================================
# SERVO SETUP
# ==========================================

current_angles = servos.NEUTRAL_ANGLES.copy()

timestamp_ms = 0
current_angles = servos.NEUTRAL_ANGLES.copy()
servos.connect_arduino()

last_print = 0
start_time = time.monotonic()

print("Face tracking is running.")
print("Tracking all 10 servos.")
print("Press Q to quit.")

servos.connect_arduino()


try:

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = max(
            timestamp_ms + 1,
            int((time.monotonic() - start_time) * 1000)
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # Default to neutral when no face is detected
        target_angles = servos.NEUTRAL_ANGLES.copy()
        expression = "No face detected"

        if result.face_landmarks:

            height, width = frame.shape[:2]

            # Draw facial landmarks
            for point in result.face_landmarks[0]:

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

            if result.face_blendshapes:

                blendshapes = {
                    bs.category_name: bs.score
                    for bs in result.face_blendshapes[0]
                }

                # Detect facial expression
                expression = detect_expression(blendshapes)
                target_angles = servos.map_blendshapes(blendshapes)
                current_angles = servos.smooth_angles(current_angles, target_angles)

                # Convert facial movements into servo angles
                target_angles = servos.map_blendshapes(
                    blendshapes
                )

        # Smooth movements and send angles to Arduino
        current_angles = servos.smooth_angles(
            current_angles,
            target_angles
        )

        # Display expression
        cv2.putText(
            frame,
            f"Expression: {expression}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display Arduino connection status
        connected = (
            servos.arduino is not None
            and servos.arduino.is_open
        )

        status = (
            "Arduino: Connected"
            if connected
            else "Arduino: Disconnected"
        )

        status_color = (
            (0, 255, 0)
            if connected
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            status,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        # Print calculated angles once per second
        now = time.monotonic()

        if now - last_print >= 1:

            print(
                "Tracking angles:",
                np.rint(current_angles).astype(int).tolist()
            )

            last_print = now

        # Display live webcam
        cv2.imshow(
            "Animatronic Face - Live Tracking",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    servos.close_arduino()
    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
    servos.close_arduino()

    print("Face tracking stopped.")
