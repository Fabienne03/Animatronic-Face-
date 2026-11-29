
import cv2
import mediapipe as mp
import numpy as np
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from virtual_prototype.virtual_face import draw_face

from servo_control.servo_mapping import (
    map_blendshapes,
    smooth_angles,
    NEUTRAL_ANGLES
)

MODEL_PATH = str(
    ROOT / "models" / "face_landmarker.task"
)

# MediaPipe configuration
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

# Initialize all ten servos
angles = NEUTRAL_ANGLES.copy()

start = time.monotonic()
last_timestamp = -1

print("Starting 10-servo facial tracking...")

try:

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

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

            # Convert blendshapes into 10 servo angles
            target = map_blendshapes(scores)

            status = "Live Tracking"

        else:

            target = NEUTRAL_ANGLES.copy()
            status = "No Face Detected"

        # Smooth servo movement
        angles = smooth_angles(angles, target)

       
        # Render virtual animatronic face
        virtual_face = draw_face(angles, status)

        # Prepare webcam display
        webcam = cv2.flip(frame, 1)

        # Match webcam height to virtual face
        height = virtual_face.shape[0]
        scale = height / webcam.shape[0]
        width = int(webcam.shape[1] * scale)

        webcam = cv2.resize(webcam, (width, height))

        # Add webcam title
        cv2.putText(
            webcam,
            "LIVE WEBCAM",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (100, 255, 180),
            2
        )

        # Combine webcam and virtual face
        dashboard = np.hstack([
            webcam,
            virtual_face
        ])

        # Resize dashboard for MacBook screen
        display_width = 1200

        scale = display_width / dashboard.shape[1]

        dashboard = cv2.resize(
            dashboard,
            (
                display_width,
                int(dashboard.shape[0] * scale)
            )
        )

        # Display combined dashboard
        cv2.imshow(
            "Animatronic Face - Live MVP",
            dashboard
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
