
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
    "Left Eye Horizontal",
    "Left Eye Vertical",
    "Left Eyelid",
    "Right Eye Horizontal",
    "Right Eye Vertical",
    "Right Eyelid"
]

NUM_SERVOS = len(SERVO_NAMES)

NEUTRAL_ANGLES = np.array([90.0] * NUM_SERVOS)

# Individual physical servo adjustments
SERVO_OFFSETS = np.array([
    0, 0,       # Eyebrows
    0, 0, 0,    # Mouth and jaw
    0, 0, 0,    # Left eye
    0, 0, 0     # Right eye
])

# Change 1 to -1 to reverse a servo
SERVO_DIRECTIONS = np.array([
    1, 1,       # Eyebrows
    1, 1, 1,    # Mouth and jaw
    1, 1, 1,    # Left eye
    1, 1, 1     # Right eye
])

SERVO_MIN = np.array([
    0,    # Left eyebrow
    0,    # Right eyebrow
    45,   # Left mouth
    45,   # Right mouth
    0,    # Jaw
    30,   # Left eye horizontal
    5,    # Left eye vertical
    30,   # Left eyelid
    40,   # Right eye horizontal
    10,   # Right eye vertical
    80    # Right eyelid
])

SERVO_MAX = np.array([
    180,  # Left eyebrow
    180,  # Right eyebrow
    150,  # Left mouth
    150,  # Right mouth
    180,  # Jaw
    180,  # Left eye horizontal
    100,  # Left eye vertical
    180,  # Left eyelid
    150,  # Right eye horizontal
    100,  # Right eye vertical
    180   # Right eyelid
])

# Eye servos were installed at different angles, so each one has its own
# resting angle and its own end for each direction. Measured with
# servo_control/eye_range_test.py.
#
# channel: (rest, angle at full positive, angle at full negative, virtual span)
# Positive means: look in (left eye) / look out (right eye), look up, close lid.
# If a servo moves the wrong way, swap its two end angles.
EYE_CALIBRATION = {
    5:  (90, 180, 30, 40),   # Left eye horizontal
    6:  (5, 100, 5, 40),     # Left eye vertical: 5 straight, 100 up, can't look down
    7:  (90, 180, 30, 60),   # Left eyelid
    8:  (90, 150, 40, 40),   # Right eye horizontal
    9:  (10, 100, 10, 40),   # Right eye vertical: 10 straight, 100 up, can't look down
    10: (80, 180, 80, 60),   # Right eyelid
}


def eye_to_physical(channel, angle):
    """Turn a 90-centred eye angle into this servo's real angle."""
    rest, positive_end, negative_end, span = EYE_CALIBRATION[channel]
    amount = float(np.clip((angle - 90) / span, -1, 1))
    end = positive_end if amount >= 0 else negative_end
    return rest + abs(amount) * (end - rest)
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

    # Validate all 11 servo channels
    if angles.shape != (NUM_SERVOS,) or not np.all(np.isfinite(angles)):
        print(f"Invalid servo angles: {angles.shape}")
        return

    # Apply individual physical servo calibration
    physical_angles = (
        90
        + (angles - 90) * SERVO_DIRECTIONS
        + SERVO_OFFSETS
    )

    # Move each eye servo from its own resting angle toward its own limits
    for channel in EYE_CALIBRATION:
        physical_angles[channel] = eye_to_physical(channel, angles[channel])

    # Apply individual movement limits
    physical_angles = np.clip(
        physical_angles,
        SERVO_MIN,
        SERVO_MAX
    )

    physical_angles = np.rint(
        physical_angles
    ).astype(int)

    # Send all 11 servo angles to Arduino
    command = ",".join(
        map(str, physical_angles)
    ) + "\n"

    try:

        # Clear previous Arduino responses
        if arduino.in_waiting:
            arduino.read(arduino.in_waiting)

        arduino.write(command.encode("ascii"))

        last_send_time = time.monotonic()

        # Display all 11 servo angles
        print({
            name: int(angle)
            for name, angle in zip(
                SERVO_NAMES,
                physical_angles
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


BLINK_START = 0.50
BLINK_FULL = 0.68
# Keep a blink closed long enough for the eyelid servos to get there.
BLINK_HOLD_SECONDS = 0.18

blink_hold_until = 0.0


def raw(scores, name):
    return float(scores.get(name, 0) or 0)


def ramp(value, start, full):
    """0 below start, 1 at or above full, straight line between."""
    return float(np.clip((value - start) / (full - start), 0, 1))


def eyelid_closure(scores):
    global blink_hold_until

    blink = (raw(scores, "eyeBlinkLeft") + raw(scores, "eyeBlinkRight")) / 2
    closure = ramp(blink, BLINK_START, BLINK_FULL)

    now = time.monotonic()

    if closure >= 0.8:
        blink_hold_until = now + BLINK_HOLD_SECONDS
    elif now < blink_hold_until:
        closure = 1.0

    return closure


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
            if name.startswith("brow"):
                deadzone = 0.06
            elif name.startswith("eye"):
                deadzone = 0.09
            else:
                deadzone = 0.04

        deadzone = float(deadzone)

        raw_score = float(scores.get(name, 0) or 0)

        adjusted_score = max(0, raw_score - deadzone)

        return float(
            np.clip(adjusted_score * sensitivity, 0, 1)
        )

    # Channel 0: Left eyebrow
    left_brow_up = max(
        get("browOuterUpLeft"),
        0.7 * get("browInnerUp")
    )

    left_brow = (
        90
        + left_brow_up * 100
        - get("browDownLeft") * 145
    )

    # Channel 1: Right eyebrow
    right_brow_up = max(
        get("browOuterUpRight"),
        0.7 * get("browInnerUp")
    )

    right_brow = (
        90
        + right_brow_up * 100
        - get("browDownRight") * 145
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

    # ==========================================
    # LEFT EYE - 3 SERVOS
    # ==========================================

    # Channel 5: Left eye horizontal
    left_eye_horizontal = (
        90
        + get("eyeLookInLeft") * 40
        - get("eyeLookOutLeft") * 40
    )

    # Eyelids: both close together. Looking down alone gives a blink
    # score near 0.5, and closed eyes give 0.65-0.8, so start closing at 0.5.
    lid_closure = eyelid_closure(scores)

    # Up/down: looking straight gives look-up near 0.07 and look-down
    # near 0.15. Blinks also raise look-down, so ignore gaze while closing.
    up = (raw(scores, "eyeLookUpLeft") + raw(scores, "eyeLookUpRight")) / 2
    down = (raw(scores, "eyeLookDownLeft") + raw(scores, "eyeLookDownRight")) / 2
    vertical = (
        ramp(up, 0.12, 0.35) - ramp(down, 0.25, 0.55)
    ) * (1 - lid_closure)

    # Channel 6: Left eye vertical
    left_eye_vertical = 90 + vertical * 40

    # Channel 7: Left eyelid
    left_eyelid = 90 + lid_closure * 60

    # ==========================================
    # RIGHT EYE - 3 SERVOS
    # ==========================================

    # Channel 8: Right eye horizontal
    right_eye_horizontal = (
        90
        + get("eyeLookOutRight") * 40
        - get("eyeLookInRight") * 40
    )

    # Channel 9: Right eye vertical
    right_eye_vertical = 90 + vertical * 40

    # Channel 10: Right eyelid
    right_eyelid = 90 + lid_closure * 60

    # All 11 servo channels
    angles = np.array([
        left_brow,
        right_brow,
        left_mouth,
        right_mouth,
        jaw,
        left_eye_horizontal,
        left_eye_vertical,
        left_eyelid,
        right_eye_horizontal,
        right_eye_vertical,
        right_eyelid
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
        0.50,  # Left eye horizontal
        0.50,  # Left eye vertical
        0.60,  # Left eyelid
        0.50,  # Right eye horizontal
        0.50,  # Right eye vertical
        0.60   # Right eyelid
    ])

    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)

    smoothed = current + alpha * (target - current)

    # Send the smoothed angles to Arduino
    send_servo_angles(smoothed)

    # Keep the virtual dashboard working
    return smoothed