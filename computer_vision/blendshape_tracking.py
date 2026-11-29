
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------------------------
# 1. LOAD MEDIAPIPE MODEL
# ---------------------------------

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,

    # Enable pretrained facial expression scores
    output_face_blendshapes=True
)

landmarker = vision.FaceLandmarker.create_from_options(options)

# ---------------------------------
# 2. OPEN WEBCAM
# ---------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

start_time = time.monotonic()
last_timestamp = -1

# ---------------------------------
# 3. DRAW PROGRESS BARS
# ---------------------------------

def draw_bar(frame, label, value, y):
    value = max(0.0, min(1.0, value))

    # Background bar
    cv2.rectangle(
        frame,
        (20, y),
        (220, y + 18),
        (70, 70, 70),
        -1
    )

    # Green filled bar
    cv2.rectangle(
        frame,
        (20, y),
        (20 + int(value * 200), y + 18),
        (0, 255, 0),
        -1
    )

    cv2.putText(
        frame,
        f"{label}: {value:.2f}",
        (20, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

# ---------------------------------
# 4. MAIN CAMERA LOOP
# ---------------------------------

while True:
    success, frame = camera.read()

    if not success:
        break

    # Mirror webcam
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

    if result.face_landmarks and result.face_blendshapes:

        points = result.face_landmarks[0]

        height, width = frame.shape[:2]

        # Draw green facial landmarks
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

        # Convert blendshape results into dictionary
        scores = {
            item.category_name: item.score
            for item in result.face_blendshapes[0]
        }

        # Get facial expression scores
        left_brow = scores.get("browOuterUpLeft", 0.0)
        right_brow = scores.get("browOuterUpRight", 0.0)
        jaw = scores.get("jawOpen", 0.0)

        left_blink = scores.get("eyeBlinkLeft", 0.0)
        right_blink = scores.get("eyeBlinkRight", 0.0)

        blink = (left_blink + right_blink) / 2

        # Draw live expression bars
        draw_bar(frame, "Left Brow", left_brow, 70)
        draw_bar(frame, "Right Brow", right_brow, 130)
        draw_bar(frame, "Jaw Open", jaw, 190)
        draw_bar(frame, "Blink", blink, 250)

    cv2.imshow(
        "Animatronic Face - Blendshape Tracking",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
landmarker.close()
