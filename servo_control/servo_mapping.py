
import numpy as np
import serial
import serial.tools.list_ports
import time
import atexit


HARDWARE_ENABLED = True
BAUD_RATE = 9600
UPDATE_RATE = 15

# Set to your exact port if auto-detection fails
ARDUINO_PORT = None

arduino = None
last_send_time = 0
last_connection_attempt = -float("inf")


SERVO_NAMES = [
    "Left Eyebrow",
    "Right Eyebrow",
    "Left Mouth",
    "Right Mouth",
    "Jaw",
    "Horizontal Gaze",
    "Vertical Gaze",
    "Shared Blinking",
    "Unused",
    "Unused"
]

NEUTRAL_ANGLES = np.array([90.0] * 10)

# Individual physical servo adjustments
SERVO_OFFSETS = np.array([
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0
])

# Change 1 to -1 to reverse a servo
SERVO_DIRECTIONS = np.array([
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1
])


SERVO_MIN = np.array([
    45,   # Left eyebrow
    45,   # Right eyebrow
    45,   # Left mouth
    45,   # Right mouth
    0,   # Jaw
    75,   # Horizontal gaze
    75,   # Vertical gaze
    75,   # Shared blinking
    90,   # Unused
    90    # Unused
])

SERVO_MAX = np.array([
    135,  # Left eyebrow
    135,  # Right eyebrow
    150,  # Left mouth
    150,  # Right mouth
    180,  # Jaw
    105,  # Horizontal gaze
    105,  # Vertical gaze
    105,  # Shared blinking
    90,   # Unused
    90    # Unused
])
def connect_arduino():

    global arduino, last_connection_attempt

    if not HARDWARE_ENABLED:
        return False

    if arduino is not None and arduino.is_open:
        return True

    now = time.monotonic()

    if now - last_connection_attempt < 5:
        return False

    last_connection_attempt = now

    port = ARDUINO_PORT

    if port is None:

        ports = serial.tools.list_ports.comports()

        candidates = [
            device.device
            for device in ports
            if "usbmodem" in device.device
            or "usbserial" in device.device
        ]

        if len(candidates) == 1:
            port = candidates[0]

        elif len(candidates) > 1:
            print("Multiple devices found. Set ARDUINO_PORT.")
            return False

    if port is None:
        print("Arduino not found. Virtual mode active.")
        return False

    try:

        arduino = serial.Serial(
            port,
            BAUD_RATE,
            timeout=0,
            write_timeout=0.1
        )

        time.sleep(2)
        arduino.reset_input_buffer()

        print(f"Arduino connected: {port}")

        return True

    except (serial.SerialException, OSError) as error:

        print(f"Arduino connection failed: {error}")

        arduino = None

        return False


def send_servo_angles(angles):

    global last_send_time, arduino

    if not HARDWARE_ENABLED:
        return

    current_time = time.monotonic()

    if current_time - last_send_time < 1 / UPDATE_RATE:
        return

    if not connect_arduino():
        return

    angles = np.asarray(angles, dtype=float)

    if angles.shape != (10,) or not np.all(np.isfinite(angles)):
        return

    # Convert 10 virtual channels to 8 physical servos
    angles = np.array([
        angles[0],                       # Left eyebrow
        angles[1],                       # Right eyebrow
        angles[2],                       # Left mouth
        angles[3],                       # Right mouth
        angles[4],                       # Jaw
        (angles[5] + angles[6]) / 2,      # Horizontal gaze
        angles[9],                       # Vertical gaze
        max(angles[7], angles[8]) ,      # Shared blinking
        90,                              # Spare
        90                               # Spare
    ], dtype=float)

    # Apply physical servo calibration
    physical_angles = (
        90
        + (angles - 90) * SERVO_DIRECTIONS
        + SERVO_OFFSETS
    )

    physical_angles = np.clip(
        physical_angles,
        SERVO_MIN,
        SERVO_MAX
    )

    physical_angles = np.rint(
        physical_angles
    ).astype(int)

    command = ",".join(
        map(str, physical_angles)
    ) + "\n"

    try:

        # Clear previous Arduino responses
        if arduino.in_waiting:
            arduino.read(arduino.in_waiting)

        arduino.write(command.encode("ascii"))

        last_send_time = time.monotonic()

        print({
            name: int(angle)
            for name, angle in zip(
                SERVO_NAMES[:8],
                physical_angles[:8]
            )
        })

    except (serial.SerialException, OSError) as error:

        print(f"Serial error: {error}")

        close_arduino()


def close_arduino():

    global arduino

    if arduino is not None:

        try:
            arduino.close()
        except (serial.SerialException, OSError):
            pass

        arduino = None


atexit.register(close_arduino)


def map_blendshapes(scores):

    def get(name, deadzone=None, sensitivity=None):
        if sensitivity is None:
            if name.startswith("brow"):
                sensitivity = 2.6

            elif name.startswith("mouthSmile"):
                sensitivity = 2.5

            elif name.startswith("mouthFrown"):
                sensitivity = 3.5

            elif name.startswith("jaw"):
                sensitivity = 2.4

            elif name.startswith("eyeBlink"):
                sensitivity = 1.5

            elif name.startswith("eyeLook"):
                sensitivity = 1.8

            else:
                sensitivity = 2.0

        if deadzone is None:
            # Higher deadzone around glasses/eyes/brows reduces frame & glare noise
            if name.startswith("brow"):
                deadzone = 0.06
            elif name.startswith("eye"):
                deadzone =0.09
            else:
                deadzone = 0.04
        deadzone = float(deadzone)

        raw_score = float(scores.get(name, 0) or 0)

        adjusted_score = max(
            0, raw_score - deadzone
        )

        return float(
            np.clip(
                adjusted_score * sensitivity,
                0,
                1,
            )
        )

    left_brow_up = max(get("browOuterUpLeft"), 0.7 * get("browInnerUp"))
    left_brow = (
        90
        + left_brow_up * 45
        - get("browDownLeft") * 35
    )
    right_brow_up = max(get("browOuterUpRight"), 0.7 * get("browInnerUp"))
    right_brow = (
        90
        + right_brow_up * 45
        - get("browDownRight") * 35
    )

    # Channel 2: Left mouth
    left_mouth = (
        90
        + get("mouthSmileLeft") * 50
        - get("mouthFrownLeft") * 35
    )

    # Channel 3: Right mouth
    right_mouth = (
        90
        + get("mouthSmileRight") * 50
        - get("mouthFrownRight") * 35
    )

    # Channel 4: Jaw
    jaw = 90 + get("jawOpen") * 60

    # Channel 5: Left eye
    left_eye = (
        90
        + get("eyeLookInLeft") * 40
        - get("eyeLookOutLeft") * 40
    )

    # Channel 6: Right eye
    right_eye = (
        90
        + get("eyeLookOutRight") * 40
        - get("eyeLookInRight") * 40
    )

    # Channel 7: Left eyelid
    left_eyelid = (
        90 + get("eyeBlinkLeft") * 60
    )

    # Channel 8: Right eyelid
    right_eyelid = (
        90 + get("eyeBlinkRight") * 60
    )

    # Channel 9: Vertical gaze
    look_up = (
        get("eyeLookUpLeft")
        + get("eyeLookUpRight")
    ) / 2

    look_down = (
        get("eyeLookDownLeft")
        + get("eyeLookDownRight")
    ) / 2

    vertical_gaze = (
        90 + look_up * 40 - look_down * 40
    )

    angles = np.array([
        left_brow,
        right_brow,
        left_mouth,
        right_mouth,
        jaw,
        left_eye,
        right_eye,
        left_eyelid,
        right_eyelid,
        vertical_gaze
    ], dtype=float)

    return np.clip(angles, 45, 150)


# ==========================================
# MOVEMENT SMOOTHING
# ==========================================

def smooth_angles(current, target):

    alpha = np.array([
        0.35,  # Left eyebrow
        0.35,  # Right eyebrow
        0.55,  # Left mouth
        0.55,  # Right mouth
        0.65,  # Jaw
        0.50,  # Left eye
        0.50,  # Right eye
        0.60,  # Left eyelid
        0.60,  # Right eyelid
        0.50   # Vertical gaze
    ])

    smoothed = current + alpha * (target - current)

    # Send the smoothed angles to Arduino
    send_servo_angles(smoothed)

    # Keep the virtual dashboard working
    return smoothed

    