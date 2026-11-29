
import numpy as np

SERVO_NAMES = [
    "Left Eyebrow",
    "Right Eyebrow",
    "Left Mouth",
    "Right Mouth",
    "Jaw",
    "Left Eye",
    "Right Eye",
    "Left Eyelid",
    "Right Eyelid",
    "Vertical Gaze"
]

NEUTRAL_ANGLES = np.array([90.0] * 10)


def map_blendshapes(scores):

    # Individual feature sensitivity
    def get(name):

        if name.startswith("brow"):
            sensitivity = 3.0

        elif name.startswith("mouthSmile"):
            sensitivity = 2.5

        elif name.startswith("mouthFrown"):
            sensitivity = 3.5

        elif name.startswith("jaw"):
            sensitivity = 1.8

        elif name.startswith("eyeBlink"):
            sensitivity = 1.4

        elif name.startswith("eyeLook"):
            sensitivity = 2.0

        else:
            sensitivity = 2.0

        deadzone = 0.03
        raw_score = scores.get(name, 0)

        adjusted_score = max(
            0, raw_score - deadzone
        )

        return np.clip(
            adjusted_score * sensitivity,
            0, 1
        )

    # Servo 1: Left eyebrow
    left_brow = (
        90
        + get("browOuterUpLeft") * 50
        - get("browDownLeft") * 35
    )

    # Servo 2: Right eyebrow
    right_brow = (
        90
        + get("browOuterUpRight") * 50
        - get("browDownRight") * 35
    )

    # Servo 3: Left mouth
    left_mouth = (
        90
        + get("mouthSmileLeft") * 50
        - get("mouthFrownLeft") * 30
    )

    # Servo 4: Right mouth
    right_mouth = (
        90
        + get("mouthSmileRight") * 50
        - get("mouthFrownRight") * 30
    )

    # Servo 5: Jaw
    jaw = 90 + get("jawOpen") * 60

    # Servo 6: Left eye
    left_eye = (
        90
        + get("eyeLookInLeft") * 40
        - get("eyeLookOutLeft") * 40
    )

    # Servo 7: Right eye
    right_eye = (
        90
        + get("eyeLookOutRight") * 40
        - get("eyeLookInRight") * 40
    )

    # Servo 8: Left eyelid
    left_eyelid = (
        90 + get("eyeBlinkLeft") * 60
    )

    # Servo 9: Right eyelid
    right_eyelid = (
        90 + get("eyeBlinkRight") * 60
    )

    # Servo 10: Vertical gaze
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

    # Combine all 10 servo angles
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

    # Return all 10 angles
    return np.clip(angles, 45, 150)


def smooth_angles(current, target):

    alpha = np.array([
        0.50,  # Left eyebrow
        0.50,  # Right eyebrow
        0.55,  # Left mouth
        0.55,  # Right mouth
        0.60,  # Jaw
        0.65,  # Left eye
        0.65,  # Right eye
        0.95,  # Left eyelid
        0.95,  # Right eyelid
        0.65   # Vertical gaze
    ])

    return current + alpha * (target - current)
