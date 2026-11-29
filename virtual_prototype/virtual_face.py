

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


def draw_face(angles, expression="Live Tracking"):

    canvas = np.full((650, 950, 3), 30, dtype=np.uint8)

    # Unpack all ten servo angles
    (
        left_brow, right_brow,
        left_mouth, right_mouth,
        jaw, left_eye, right_eye,
        left_lid, right_lid,
        vertical_gaze
    ) = angles

    # Main face panel
    cv2.ellipse(
        canvas, (280, 310), (190, 260),
        0, 0, 360, (210, 210, 210), -1
    )

    # Draw eyebrows
    for x, angle, direction in [
        (200, left_brow, -1),
        (360, right_brow, 1)
    ]:
        theta = np.radians((angle - 90) * direction)

        y = int(165 - (angle - 90) * 0.4)

        dx = int(40 * np.cos(theta))
        dy = int(40 * np.sin(theta))

        cv2.line(
            canvas, (x-dx, y-dy),
            (x+dx, y+dy), (40,40,40), 10
        )

    # Eyes, pupils and eyelids
    for x, eye_angle, lid_angle in [
        (200, left_eye, left_lid),
        (360, right_eye, right_lid)
    ]:

        eye_layer = canvas.copy()

        cv2.ellipse(
            eye_layer, (x, 235), (45, 30),
            0, 0, 360, (255,255,255), -1
        )

        pupil_x = int(x + (eye_angle - 90) * 0.5)
        pupil_y = int(235 - (vertical_gaze - 90) * 0.3)

        cv2.circle(
            eye_layer, (pupil_x, pupil_y),
            17, (100,130,150), -1
        )

        cv2.circle(
            eye_layer, (pupil_x, pupil_y),
            9, (25,25,25), -1
        )

        # Eyelid closing amount
        blink = np.clip((lid_angle - 90) / 60, 0, 1)
        lid_height = int(blink * 60)

        cv2.rectangle(
            eye_layer,
            (x-45, 205),
            (x+45, 205+lid_height),
            (165,165,165), -1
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

    # Mouth corners and jaw
    left_y = int(395 - (left_mouth - 90) * 0.8)
    right_y = int(395 - (right_mouth - 90) * 0.8)
    jaw_y = int(410 + max(0, jaw - 90) * 1.6)

    t = np.linspace(0, 1, 60)

    upper = np.column_stack((
        180 + 200*t,
        (1-t)**2 * left_y
        + 2*t*(1-t)*395
        + t**2 * right_y
    ))

    lower = np.column_stack((
        180 + 200*t,
        (1-t)**2 * left_y
        + 2*t*(1-t)*jaw_y
        + t**2 * right_y
    ))

    mouth = np.vstack(
        (upper, lower[::-1])
    ).astype(np.int32)

    cv2.fillPoly(canvas, [mouth], (50,30,80))

    cv2.polylines(
        canvas, [mouth], True,
        (100,100,220), 4
    )

    # Status
    cv2.putText(
        canvas, expression, (530,45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (100,255,180), 2
    )

    # Display all ten servo angles
    for i, (name, angle) in enumerate(
        zip(SERVO_NAMES, angles)
    ):
        y = 95 + i * 51

        cv2.putText(
            canvas,
            f"S{i+1} {name}: {int(angle)} deg",
            (530,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255,255,255), 1
        )

        cv2.rectangle(
            canvas, (530,y+10),
            (900,y+20), (70,70,70), -1
        )

        length = int(
            np.clip(angle,0,180) / 180 * 370
        )

        cv2.rectangle(
            canvas, (530,y+10),
            (530+length,y+20),
            (100,220,150), -1
        )

    cv2.putText(
        canvas, "ANIMATRONIC FACE - 10 SERVO MVP",
        (30,625), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255,255,255), 2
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
