"""Four-channel mouth poses and serial transport for the Mega 2560."""

from contextlib import contextmanager, suppress
from time import sleep

import serial

BAUD_RATE = 9600
NEUTRAL = (90, 90, 90, 90)
MIN_ANGLE = 60
MAX_ANGLE = 120

# Legacy mouth_servo_driver.ino keyframes in UL, UR, LL, LR order.
# Scale each normalized offset to 30 degrees and retain mirrored directions.
MOUTH_POSES = {
    "neutral": (0.0, 0.0, 0.0, 0.0),
    "happy": (0.8, 0.8, 0.8, 0.8),
    "sad": (-0.8, -0.8, -0.8, -0.8),
    "anger": (-0.3, -0.3, 0.3, 0.3),
    "surprise": (0.6, 0.6, -0.9, -0.9),
}
DIRECTIONS = (1, -1, 1, -1)
ANGLE_SPAN = MAX_ANGLE - NEUTRAL[0]


def expression_angles(expression):
    return tuple(
        center + round(offset * direction * ANGLE_SPAN)
        for center, offset, direction in zip(NEUTRAL, MOUTH_POSES[expression], DIRECTIONS)
    )


def send_angles(connection, angles):
    angles = tuple(angles)
    if len(angles) != len(NEUTRAL):
        raise ValueError("Expected four servo angles")
    bounded = [min(MAX_ANGLE, max(MIN_ANGLE, round(angle))) for angle in angles]
    packet = (",".join(map(str, bounded)) + "\n").encode("ascii")
    if connection.write(packet) != len(packet):
        raise OSError("Incomplete write to the Arduino")
    reply = connection.readline().strip()
    if reply != b"OK":
        detail = reply.decode("ascii", errors="replace") if reply else "no acknowledgment"
        raise OSError(f"Arduino did not accept {packet.decode().strip()}: {detail}")


@contextmanager
def open_controller(port):
    with serial.Serial(port, BAUD_RATE, timeout=1, write_timeout=1) as connection:
        sleep(2)  # Opening USB serial can reset the Mega.
        connection.reset_input_buffer()
        send_angles(connection, NEUTRAL)
        try:
            yield connection
        except BaseException:
            with suppress(OSError):
                send_angles(connection, NEUTRAL)
            raise
        else:
            send_angles(connection, NEUTRAL)
