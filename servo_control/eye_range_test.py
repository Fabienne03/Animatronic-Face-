"""Find the safe travel of each eye servo by stepping it with the keyboard.

Run from the project folder with the Arduino plugged in:
    python servo_control/eye_range_test.py

Keys (click the window first):
    1-6        pick a servo
    a / d      move 1 degree down / up
    s / w      move 5 degrees down / up
    [          save the current angle as this servo's LOW limit
    ]          save the current angle as this servo's HIGH limit
    space      send the picked servo back to 90
    q          quit and print the limits you saved

Stop stepping as soon as the eye or lid reaches its end or the servo
buzzes, then step back 2-3 degrees and save that angle.
"""

import csv
from pathlib import Path
import time

import cv2
import numpy as np
import serial
import serial.tools.list_ports


# Positions in the 11-value line the Arduino sketch reads.
SERVOS = [
    (5, "Left eye  left/right"),
    (6, "Left eye  up/down"),
    (7, "Left eyelid"),
    (8, "Right eye left/right"),
    (9, "Right eye up/down"),
    (10, "Right eyelid"),
]
# The sketch refuses to go past these while testing.
SKETCH_MIN, SKETCH_MAX = 0, 180
RESULTS = Path(__file__).resolve().parents[1] / "eye_limits.csv"


def find_port():
    ports = [
        p.device for p in serial.tools.list_ports.comports()
        if "usbmodem" in p.device or "usbserial" in p.device
    ]
    if len(ports) != 1:
        raise SystemExit(f"Expected one Arduino, found: {ports or 'none'}")
    return ports[0]


def main():
    port = find_port()
    arduino = serial.Serial(port, 9600, timeout=0.2)
    time.sleep(2.5)  # The board restarts when the port opens.
    greeting = arduino.read(arduino.in_waiting or 1).decode(errors="replace").strip()
    print(f"Connected on {port}: {greeting or '(no greeting)'}")

    angles = [90] * 11
    low = {index: None for index, _ in SERVOS}
    high = {index: None for index, _ in SERVOS}
    picked = 0
    reply = ""

    def send():
        nonlocal reply
        arduino.reset_input_buffer()
        arduino.write((",".join(map(str, angles)) + "\n").encode())
        time.sleep(0.05)
        reply = arduino.read(arduino.in_waiting or 1).decode(errors="replace").strip()

    send()

    while True:
        panel = np.full((420, 620, 3), 30, np.uint8)
        cv2.putText(panel, "Eye range test   (click here, then use keys)", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        for row, (index, name) in enumerate(SERVOS):
            y = 75 + row * 40
            colour = (0, 255, 255) if row == picked else (220, 220, 220)
            lo = "-" if low[index] is None else low[index]
            hi = "-" if high[index] is None else high[index]
            cv2.putText(panel, f"{row + 1}  {name:22s} {angles[index]:4d}   low {lo:>3}   high {hi:>3}",
                        (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
        help_lines = [
            "a/d: -1/+1    s/w: -5/+5    space: back to 90",
            "[ : save LOW limit    ] : save HIGH limit    q: quit",
            f"Board reply: {reply}",
        ]
        for i, text in enumerate(help_lines):
            cv2.putText(panel, text, (15, 340 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 255, 150), 1)
        cv2.imshow("Eye range test", panel)

        key = cv2.waitKey(50) & 0xFF
        index = SERVOS[picked][0]
        step = {ord("a"): -1, ord("d"): 1, ord("s"): -5, ord("w"): 5}.get(key)

        if key == ord("q"):
            break
        elif ord("1") <= key <= ord("6"):
            picked = key - ord("1")
        elif step:
            angles[index] = int(np.clip(angles[index] + step, SKETCH_MIN, SKETCH_MAX))
            send()
        elif key == ord(" "):
            angles[index] = 90
            send()
        elif key == ord("["):
            low[index] = angles[index]
        elif key == ord("]"):
            high[index] = angles[index]

    for index, _ in SERVOS:
        angles[index] = 90
    send()
    arduino.close()
    cv2.destroyAllWindows()

    with RESULTS.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["position", "servo", "low", "high"])
        for index, name in SERVOS:
            writer.writerow([index, name.replace("  ", " "), low[index], high[index]])

    print("\nSaved limits:")
    for index, name in SERVOS:
        print(f"  {name:22s} low {low[index]}   high {high[index]}")
    print(f"\nWritten to {RESULTS}")


if __name__ == "__main__":
    main()
