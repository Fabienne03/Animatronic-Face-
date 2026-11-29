"""MediaPipe smile detection -> Arduino Mega LED on pin 8."""
import time
from pathlib import Path
import cv2
import mediapipe as mp
import serial
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PORT = "/dev/cu.usbmodem11201" # Change if Arduino IDE shows another port
BAUD = 9600
SMILE_ON = 0.45
SMILE_OFF = 0.30  # Hysteresis prevents LED flicker

model_path = Path(__file__).with_name('face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
)

arduino = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)  # Arduino Mega typically resets when serial port opens
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    arduino.close()
    raise RuntimeError('Could not open webcam')

happy = False
start = time.monotonic()
last_timestamp = -1

try:
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(int((time.monotonic() - start) * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            result = landmarker.detect_for_video(image, timestamp)
            smile = 0.0
            face_found = bool(result.face_landmarks and result.face_blendshapes)
            if face_found:
                height, width = frame.shape[:2]
                for point in result.face_landmarks[0]:
                    cv2.circle(frame, (int(point.x * width), int(point.y * height)), 1, (0, 255, 0), -1)
                scores = {item.category_name: item.score for item in result.face_blendshapes[0]}
                smile = (scores.get('mouthSmileLeft', 0.0) + scores.get('mouthSmileRight', 0.0)) / 2

            next_happy = (smile >= SMILE_OFF if happy else smile >= SMILE_ON) if face_found else False
            if next_happy != happy:
                happy = next_happy
                arduino.write(b'H' if happy else b'N')
                print(f"{'HAPPY - LED ON' if happy else 'NEUTRAL - LED OFF'} | smile={smile:.2f}")

            cv2.putText(frame, f"Smile: {smile:.2f} | {'HAPPY - LED ON' if happy else 'LED OFF'}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 0) if happy else (255, 255, 255), 2)
            cv2.putText(frame, 'Press Q to quit', (15, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1)
            cv2.imshow('Animatronic Face - Happy LED Test', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
finally:
    try:
        arduino.write(b'N')
        arduino.flush()
    finally:
        camera.release()
        cv2.destroyAllWindows()
        arduino.close()
