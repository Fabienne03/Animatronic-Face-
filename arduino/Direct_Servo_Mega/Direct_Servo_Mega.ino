#include <Servo.h>

const uint8_t PINS[] = {3, 5, 6, 9};
const uint8_t SERVO_COUNT = sizeof(PINS) / sizeof(PINS[0]);
const int NEUTRAL = 90;
const int MIN_ANGLE = 60;
const int MAX_ANGLE = 120;

Servo servos[SERVO_COUNT];
// Four 3-digit angles, three commas, and an optional carriage return.
char line[16];
uint8_t length = 0;
bool overflow = false;

bool parseAngles(int (&angles)[SERVO_COUNT]) {
  uint8_t end = length;
  if (end && line[end - 1] == '\r') {
    --end;
  }
  uint8_t pos = 0;
  for (uint8_t i = 0; i < SERVO_COUNT; ++i) {
    int angle = 0;
    uint8_t digits = 0;
    while (pos < end && line[pos] >= '0' && line[pos] <= '9') {
      if (++digits > 3) {
        return false;
      }
      angle = angle * 10 + (line[pos++] - '0');
    }
    if (!digits || angle > 180) {
      return false;
    }
    angles[i] = constrain(angle, MIN_ANGLE, MAX_ANGLE);
    if (i + 1 < SERVO_COUNT && (pos == end || line[pos++] != ',')) {
      return false;
    }
  }
  return pos == end;
}

void setup() {
  for (uint8_t i = 0; i < SERVO_COUNT; ++i) {
    servos[i].attach(PINS[i], 1000, 2000);
    servos[i].write(NEUTRAL);
  }
  Serial.begin(9600);
}

void loop() {
  while (Serial.available()) {
    const char input = Serial.read();
    if (input == '\n') {
      int angles[SERVO_COUNT];
      if (!overflow && parseAngles(angles)) {
        for (uint8_t i = 0; i < SERVO_COUNT; ++i) {
          servos[i].write(angles[i]);
        }
        Serial.println("OK");
      } else {
        Serial.println("ERR");
      }
      length = 0;
      overflow = false;
    } else if (!overflow) {
      if (length < sizeof(line)) {
        line[length++] = input;
      } else {
        overflow = true;
      }
    }
  }
}
