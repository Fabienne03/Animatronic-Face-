

import cv2
import numpy as np

SERVO_NAMES = [
    "Left Eyebrow", "Right Eyebrow",
    "Left Mouth", "Right Mouth", "Jaw",
    "Left Eye", "Right Eye",
    "Left Eyelid", "Right Eyelid",
    "Vertical Gaze"
]

EXPRESSIONS = {
    "Neutral":   [90,90,90,90,90,90,90,90,90,90],
    "Happy":     [105,105,140,140,105,90,90,105,105,90],
    "Sad":       [115,115,60,60,90,90,90,105,105,70],
    "Angry":     [55,55,70,70,95,90,90,110,110,90],
    "Surprised": [140,140,90,90,150,90,90,90,90,90],
    "Blink":     [90,90,90,90,90,90,90,150,150,90],
    "Wink":      [90,90,125,125,100,90,90,150,90,90],
    "Look Left": [90,90,90,90,90,50,50,90,90,90],
    "Look Right":[90,90,90,90,90,130,130,90,90,90],
    "Look Up":   [90,90,90,90,90,90,90,90,90,130],
    "Look Down": [90,90,90,90,90,90,90,90,90,50]
}


def draw_face(angles, expression="Live Tracking", *, mood=None, blendshapes=None):

    canvas = np.full((650, 560, 3), (34, 29, 25), dtype=np.uint8)

    (
        left_brow, right_brow,
        left_mouth, right_mouth,
        jaw, left_eye, right_eye,
        left_lid, right_lid,
        vertical_gaze
    ) = np.clip((np.asarray(angles, dtype=float) - 90) / 90, -1, 1)

    angry = (mood or expression).lower() in ("anger", "angry")

    # Main face panel
    cv2.ellipse(
        canvas, (280, 310), (190, 260),
        0, 0, 360, (218, 225, 232), -1, cv2.LINE_AA
    )

    # Convert servo travel to vertical motion and a slight mirrored tilt.
    brow_x = np.linspace(-40, 40, 21)
    brow_arch = 6 * (brow_x / 40) ** 2
    for x, travel, direction in [
        (200, left_brow, 1),
        (360, right_brow, -1)
    ]:
        y = 169 - travel * (30 if travel > 0 else 13)
        # A lowered brow slopes down toward the nose.
        tilt = direction * (travel * 0.18 + max(0, -travel) * 0.55)
        if angry:
            tilt += direction * 0.16
        brow = np.rint(np.column_stack((
            x + brow_x,
            y + brow_arch + brow_x * tilt
        ))).astype(np.int32)
        cv2.polylines(canvas, [brow], False, (45, 40, 38), 8, cv2.LINE_AA)

    # Eyes, pupils and eyelids
    for x, gaze, lid, direction in [
        (200, left_eye, left_lid, 1),
        (360, right_eye, right_lid, -1)
    ]:

        eye_layer = canvas.copy()

        cv2.ellipse(
            eye_layer, (x, 235), (45, 30),
            0, 0, 360, (255,255,255), -1
        )

        pupil_x = round(x + gaze * 23)
        pupil_y = round(235 - vertical_gaze * 11)

        cv2.circle(
            eye_layer, (pupil_x, pupil_y),
            14, (100,130,150), -1
        )

        cv2.circle(
            eye_layer, (pupil_x, pupil_y),
            8, (25,25,25), -1
        )

        # Eyelid closing amount
        # Ignore tiny lid movements and keep a full blink at 150 degrees.
        blink = np.clip((lid - 0.03) / (2 / 3 - 0.03), 0, 1)
        lid_y = round(205 + blink * 60)
        squint = round(13 * (1 - blink)) if angry else 0

        if lid_y > 205 or squint:
            eyelid = np.array([
                (x - 45, 205),
                (x + 45, 205),
                (x + 45, lid_y + squint * (2 + direction)),
                (x - 45, lid_y + squint * (2 - direction)),
            ], dtype=np.int32)
            cv2.fillConvexPoly(
                eye_layer, eyelid, (175, 185, 195), cv2.LINE_AA
            )

        # Clip pupils and eyelids to eye shape
        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)

        cv2.ellipse(
            mask, (x,235), (45,30),
            0,0,360,255,-1
        )

        canvas[mask > 0] = eye_layer[mask > 0]

    # Nose
    cv2.line(
        canvas, (280,270), (265,335),
        (130,130,130), 3
    )

    # Jaw opening rounds the mouth unless the corners are pulled into a smile.
    jaw_open = max(0, jaw)
    smile = max(0, (left_mouth + right_mouth) / 2)
    roundness = 0 if angry else min(1, jaw_open * 1.5) * (1 - smile)
    scores = blendshapes or {}
    pucker = np.clip((scores.get("mouthPucker", 0) - 0.018) * 3.6, 0, 1)
    lower_lip_raise = np.clip((scores.get("mouthShrugLower", 0) - 0.06) * 3.6, 0, 1)
    pout = max(pucker, lower_lip_raise) * max(0, 1 - jaw_open * 1.5) * (1 - smile)
    half_width = 88 - 55 * roundness - 30 * pout
    half_height = 1 + 48 * jaw_open + 3 * pout
    center_y = 395 + 18 * roundness

    phase = np.linspace(0, np.pi, 60)
    horizontal = -np.cos(phase)
    curve = np.sin(phase)
    x = 280 + half_width * horizontal

    corner_offsets = []
    frown_strength = 0
    for side, travel in (("Left", left_mouth), ("Right", right_mouth)):
        # Capture subtle frowns even below the servo mapping's dead zone.
        frown_score = scores.get(f"mouthFrown{side}", 0)
        smile_score = scores.get(f"mouthSmile{side}", 0)
        early_frown = np.clip((frown_score - smile_score - 0.006) * 8.5, 0, 1)
        frown = np.clip(max(-travel * 1.25, early_frown), 0, 1)
        frown_strength = max(frown_strength, frown)
        corner_offsets.append((frown - max(0, travel)) * 36)

    left_y, right_y = center_y + np.asarray(corner_offsets) * (1 - roundness) + 18 * pout
    arch = max(12 if angry else 0, 8 * frown_strength * (1 - roundness), 5 * pout)
    baseline = np.interp(horizontal, (-1, 0, 1), (
        left_y, center_y - arch, right_y
    ))
    upper = np.column_stack((x, baseline - half_height * curve))
    lower = np.column_stack((x, baseline + (half_height + 6 * pout) * curve))

    mouth = np.vstack(
        (upper, lower[::-1])
    ).astype(np.int32)

    cv2.fillPoly(canvas, [mouth], (50,30,80))

    cv2.polylines(
        canvas, [mouth], True,
        (100,100,220), 4, cv2.LINE_AA
    )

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

    # Tracking status
    text_size = cv2.getTextSize(
        expression,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        1
    )[0]

    text_x = (canvas.shape[1] - text_size[0]) // 2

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

    print("Starting 10-servo virtual face...")

    while True:

        frame = draw_face(
            EXPRESSIONS[expression],
            expression
        )

        cv2.imshow("Virtual Animatronic Face", frame)

        key = cv2.waitKey(20) & 0xFF

        if chr(key) in keys:
            expression = keys[chr(key)]

        elif key == ord("q"):
            break

    cv2.destroyAllWindows()