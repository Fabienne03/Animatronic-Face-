
import cv2
import mediapipe as mp
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------------------------------
# 1. HELPER FUNCTIONS
# ---------------------------------------

def distance(a, b):
    """Calculate distance between two landmarks."""
    return math.hypot(a.x - b.x, a.y - b.y)


def normalize(value, minimum, maximum):
    """Convert a measurement to a value from 0 to 1."""
    if abs(maximum - minimum) < 0.00001:
        return 0.0

    result = (value - minimum) / (maximum - minimum)
    return max(0.0, min(1.0, result))


# ---------------------------------------
# 2. MEDIAPIPE SETUP
# ---------------------------------------

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

start_time = time.monotonic()
last_timestamp = -1

# Store calibration measurements
calibration = {
    "neutral": None,
    "mouth": None,
    "brows": None,
    "blink": None
}

raw = None

# ---------------------------------------
# 3. MAIN CAMERA LOOP
# ---------------------------------------

while True:
    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(
        (time.monotonic() - start_time) * 1000
    )
    timestamp = max(timestamp, last_timestamp + 1)
    last_timestamp = timestamp

    result = landmarker.detect_for_video(
        image, timestamp
    )

    raw = None

    if result.face_landmarks:
        points = result.face_landmarks[0]

        height, width = frame.shape[:2]

        # ---------------------------------------
        # 4. DRAW GREEN FACIAL LANDMARKS
        # ---------------------------------------

        for point in points:
            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                frame,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )

        # ---------------------------------------
        # 5. EXTRACT FACIAL MEASUREMENTS
        # ---------------------------------------

        face_width = distance(
            points[33], points[263]
        )

        if face_width > 0.00001:
            raw = {
                "mouth": distance(
                    points[13], points[14]
                ) / face_width,

                "left": distance(
                    points[105], points[159]
                ) / face_width,

                "right": distance(
                    points[334], points[386]
                ) / face_width,

                "blink": (
                    distance(points[159], points[145])
                    + distance(points[386], points[374])
                ) / (2 * face_width)
            }

            # ---------------------------------------
            # 6. CALCULATE NORMALIZED VALUES
            # ---------------------------------------

            values = {}

            neutral = calibration["neutral"]

            if neutral is not None:
                # Mouth: closed -> open
                if calibration["mouth"] is not None:
                    values["Mouth"] = normalize(
                        raw["mouth"],
                        neutral["mouth"],
                        calibration["mouth"]
                    )

                # Eyebrows: relaxed -> raised
                if calibration["brows"] is not None:
                    values["Left Brow"] = normalize(
                        raw["left"],
                        neutral["left"],
                        calibration["brows"]["left"]
                    )

                    values["Right Brow"] = normalize(
                        raw["right"],
                        neutral["right"],
                        calibration["brows"]["right"]
                    )

                # Blink: eyes open -> closed
                if calibration["blink"] is not None:
                    values["Blink"] = normalize(
                        raw["blink"],
                        neutral["blink"],
                        calibration["blink"]
                    )

            # ---------------------------------------
            # 7. DISPLAY MEASUREMENTS
            # ---------------------------------------

            display = [
                ("Mouth", "mouth"),
                ("Left Brow", "left"),
                ("Right Brow", "right"),
                ("Blink", "blink")
            ]

            for i, (label, raw_key) in enumerate(display):
                value = values.get(label)

                if value is None:
                    output = "Not calibrated"
                else:
                    output = f"{value:.2f}"

                text = (
                    f"{label}: {output} "
                    f"(raw {raw[raw_key]:.3f})"
                )

                cv2.putText(
                    frame,
                    text,
                    (15, 35 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

    # ---------------------------------------
    # 8. DISPLAY CALIBRATION INSTRUCTIONS
    # ---------------------------------------

    instructions = (
        "N: Neutral | M: Mouth | "
        "E: Eyebrows | B: Blink | Q: Quit"
    )

    cv2.putText(
        frame,
        instructions,
        (15, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        2
    )

    cv2.imshow("Animatronic Face Calibration", frame)

    # ---------------------------------------
    # 9. KEYBOARD CALIBRATION
    # ---------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if raw is None:
        continue

    if key == ord("n"):
        calibration["neutral"] = raw.copy()

        # Reset old calibrations
        calibration["mouth"] = None
        calibration["brows"] = None
        calibration["blink"] = None

        print("Neutral face calibrated!")

    elif key == ord("m"):
        if calibration["neutral"] is None:
            print("Calibrate neutral face first!")
        else:
            calibration["mouth"] = raw["mouth"]
            print("Mouth calibrated!")

    elif key == ord("e"):
        if calibration["neutral"] is None:
            print("Calibrate neutral face first!")
        else:
            calibration["brows"] = {
                "left": raw["left"],
                "right": raw["right"]
            }
            print("Eyebrows calibrated!")

    elif key == ord("b"):
        if calibration["neutral"] is None:
            print("Calibrate neutral face first!")
        else:
            calibration["blink"] = raw["blink"]
            print("Blink calibrated!")

camera.release()
cv2.destroyAllWindows()
landmarker.close()
