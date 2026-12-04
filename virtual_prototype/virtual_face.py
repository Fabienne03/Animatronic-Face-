
import cv2
import numpy as np


# 11-servo configuration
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


# Preset facial expressions
EXPRESSIONS = {
    "Neutral": [
        90,90,90,90,90,90,90,90,90,90,90
    ],
    "Happy": [
        105,105,140,140,105,90,90,105,90,90,105
    ],
    "Sad": [
        115,115,60,60,90,90,70,105,90,70,105
    ],
    "Angry": [
        55,55,70,70,95,90,90,110,90,90,110
    ],
    "Surprised": [
        140,140,90,90,150,90,90,90,90,90,90
    ],
    "Blink": [
        90,90,90,90,90,90,90,150,90,90,150
    ],
    "Wink": [
        90,90,125,125,100,90,90,150,90,90,90
    ],
    "Look Left": [
        90,90,90,90,90,50,90,90,50,90,90
    ],
    "Look Right": [
        90,90,90,90,90,130,90,90,130,90,90
    ],
    "Look Up": [
        90,90,90,90,90,90,130,90,90,130,90
    ],
    "Look Down": [
        90,90,90,90,90,90,50,90,90,50,90
    ]
}


def draw_face(
    angles,
    expression="Live Tracking",
    *,
    mood=None,
    blendshapes=None
):

    canvas = np.full(
        (650, 560, 3),
        (34, 29, 25),
        dtype=np.uint8
    )

    # Accept either a dictionary or a list
    if isinstance(angles, dict):
        angles = [angles[name] for name in SERVO_NAMES]

    angles = np.asarray(angles, dtype=float)

    if angles.shape != (11,):
        raise ValueError(
            f"Expected 11 servo angles, received {angles.shape}"
        )

    # Convert degrees into normalized movement.
    # 0 degrees   = -1
    # 90 degrees  =  0
    # 180 degrees =  1
    normalized = np.clip(
        (angles - 90.0) / 90.0,
        -1.0,
        1.0
    )

    (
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
    ) = normalized

    angry = (mood or expression).lower() in (
        "anger", "angry"
    )

    # ----------------------------------------
    # MAIN FACE PANEL
    # ----------------------------------------

    cv2.ellipse(
        canvas,
        (280, 310),
        (190, 260),
        0, 0, 360,
        (218, 225, 232),
        -1,
        cv2.LINE_AA
    )

    # ----------------------------------------
    # EYEBROWS
    # ----------------------------------------

    brow_x = np.linspace(-40, 40, 21)
    brow_arch = 6 * (brow_x / 40) ** 2

    for x, travel, direction in [
        (200, left_brow, 1),
        (360, right_brow, -1)
    ]:

        y = 169 - travel * (
            30 if travel > 0 else 13
        )

        tilt = direction * (
            travel * 0.18
            + max(0, -travel) * 0.55
        )

        if angry:
            tilt += direction * 0.16

        brow = np.rint(
            np.column_stack((
                x + brow_x,
                y + brow_arch + brow_x * tilt
            ))
        ).astype(np.int32)

        cv2.polylines(
            canvas,
            [brow],
            False,
            (45, 40, 38),
            8,
            cv2.LINE_AA
        )

    # ----------------------------------------
    # INDEPENDENT EYES AND EYELIDS
    # ----------------------------------------

    for x, gaze_x, gaze_y, lid, direction in [
        (
            200,
            left_eye_horizontal,
            left_eye_vertical,
            left_eyelid,
            1
        ),
        (
            360,
            right_eye_horizontal,
            right_eye_vertical,
            right_eyelid,
            -1
        )
    ]:

        eye_layer = canvas.copy()

        # White of the eye
        cv2.ellipse(
            eye_layer,
            (x, 235),
            (45, 30),
            0, 0, 360,
            (255, 255, 255),
            -1
        )

        # Independent horizontal and vertical gaze
        pupil_x = round(x + gaze_x * 23)
        pupil_y = round(235 - gaze_y * 11)

        # Iris
        cv2.circle(
            eye_layer,
            (pupil_x, pupil_y),
            14,
            (100, 130, 150),
            -1,
            cv2.LINE_AA
        )

        # Pupil
        cv2.circle(
            eye_layer,
            (pupil_x, pupil_y),
            8,
            (25, 25, 25),
            -1,
            cv2.LINE_AA
        )

        # Eyelid closing amount
        # Full blink at 150 degrees
        blink = np.clip(
            (lid - 0.03) / (2 / 3 - 0.03),
            0,
            1
        )

        lid_y = round(205 + blink * 60)

        squint = (
            round(13 * (1 - blink))
            if angry else 0
        )

        if lid_y > 205 or squint:

            eyelid = np.array([
                (x - 45, 205),
                (x + 45, 205),
                (
                    x + 45,
                    lid_y + squint * (2 + direction)
                ),
                (
                    x - 45,
                    lid_y + squint * (2 - direction)
                )
            ], dtype=np.int32)

            cv2.fillConvexPoly(
                eye_layer,
                eyelid,
                (175, 185, 195),
                cv2.LINE_AA
            )

        # Clip pupils and eyelids to the eye shape
        mask = np.zeros(
            canvas.shape[:2],
            dtype=np.uint8
        )

        cv2.ellipse(
            mask,
            (x, 235),
            (45, 30),
            0, 0, 360,
            255,
            -1
        )

        canvas[mask > 0] = eye_layer[mask > 0]

    # ----------------------------------------
    # NOSE
    # ----------------------------------------

    cv2.line(
        canvas,
        (280, 270),
        (265, 335),
        (130, 130, 130),
        3
    )

    # ----------------------------------------
    # MOUTH AND JAW
    # ----------------------------------------

    jaw_open = max(0, jaw)

    smile = max(
        0,
        (left_mouth + right_mouth) / 2
    )

    roundness = (
        0 if angry
        else min(1, jaw_open * 1.5) * (1 - smile)
    )

    scores = blendshapes or {}

    pucker = np.clip(
        (scores.get("mouthPucker", 0) - 0.018) * 3.6,
        0,
        1
    )

    lower_lip_raise = np.clip(
        (scores.get("mouthShrugLower", 0) - 0.06) * 3.6,
        0,
        1
    )

    pout = (
        max(pucker, lower_lip_raise)
        * max(0, 1 - jaw_open * 1.5)
        * (1 - smile)
    )

    half_width = (
        88 - 55 * roundness - 30 * pout
    )

    half_height = (
        1 + 48 * jaw_open + 3 * pout
    )

    center_y = 395 + 18 * roundness

    phase = np.linspace(0, np.pi, 60)

    horizontal = -np.cos(phase)
    curve = np.sin(phase)

    x = 280 + half_width * horizontal

    corner_offsets = []
    frown_strength = 0

    for side, travel in [
        ("Left", left_mouth),
        ("Right", right_mouth)
    ]:

        frown_score = scores.get(
            f"mouthFrown{side}", 0
        )

        smile_score = scores.get(
            f"mouthSmile{side}", 0
        )

        early_frown = np.clip(
            (frown_score - smile_score - 0.006) * 8.5,
            0,
            1
        )

        frown = np.clip(
            max(-travel * 1.25, early_frown),
            0,
            1
        )

        frown_strength = max(
            frown_strength,
            frown
        )

        corner_offsets.append(
            (frown - max(0, travel)) * 36
        )

    left_y, right_y = (
        center_y
        + np.asarray(corner_offsets) * (1 - roundness)
        + 18 * pout
    )

    arch = max(
        12 if angry else 0,
        8 * frown_strength * (1 - roundness),
        5 * pout
    )

    baseline = np.interp(
        horizontal,
        (-1, 0, 1),
        (left_y, center_y - arch, right_y)
    )

    upper = np.column_stack((
        x,
        baseline - half_height * curve
    ))

    lower = np.column_stack((
        x,
        baseline + (half_height + 6 * pout) * curve
    ))

    mouth = np.vstack(
        (upper, lower[::-1])
    ).astype(np.int32)

    cv2.fillPoly(
        canvas,
        [mouth],
        (50, 30, 80)
    )

    cv2.polylines(
        canvas,
        [mouth],
        True,
        (100, 100, 220),
        4,
        cv2.LINE_AA
    )

    # ----------------------------------------
    # DASHBOARD TITLE
    # ----------------------------------------

    cv2.putText(
        canvas,
        "VIRTUAL FACE",
        (20, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (225, 232, 240),
        1,
        cv2.LINE_AA
    )

    # ----------------------------------------
    # TRACKING STATUS
    # ----------------------------------------

    text_size = cv2.getTextSize(
        expression,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        1
    )[0]

    text_x = (
        canvas.shape[1] - text_size[0]
    ) // 2

    cv2.putText(
        canvas,
        expression,
        (text_x, 622),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (225, 232, 240),
        1,
        cv2.LINE_AA
    )

    return canvas


# ----------------------------------------
# STANDALONE VIRTUAL FACE TEST
# ----------------------------------------

if __name__ == "__main__":

    expression = "Neutral"

    keys = {
        "1": "Neutral",
        "2": "Happy",
        "3": "Sad",
        "4": "Angry",
        "5": "Surprised",
        "6": "Blink",
        "7": "Wink",
        "8": "Look Left",
        "9": "Look Right",
        "u": "Look Up",
        "d": "Look Down"
    }

    print("Starting 11-servo virtual face...")
    print("1 - Neutral")
    print("2 - Happy")
    print("3 - Sad")
    print("4 - Angry")
    print("5 - Surprised")
    print("6 - Blink")
    print("7 - Wink")
    print("8 - Look Left")
    print("9 - Look Right")
    print("U - Look Up")
    print("D - Look Down")
    print("Q - Quit")

    while True:

        frame = draw_face(
            EXPRESSIONS[expression],
            expression
        )

        cv2.imshow(
            "Virtual Animatronic Face",
            frame
        )

        key = cv2.waitKey(20) & 0xFF

        if chr(key).lower() in keys:
            expression = keys[chr(key).lower()]

        elif key in (ord("q"), ord("Q")):
            break

    cv2.destroyAllWindows()
