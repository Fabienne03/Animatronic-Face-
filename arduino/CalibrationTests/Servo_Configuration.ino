
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pwm(0x40);

const int NUM_SERVOS = 8;
const int SERVO_MIN = 205;
const int SERVO_MAX = 410;

// ==========================================
// PHYSICAL SERVO CHANNELS
// ==========================================

const int CHANNELS[8] = {
  2, 3, 5,  // Left eye
  1, 0, 4,  // Right eye
  6, 7      // Eyebrows
};

// Corresponding Python array positions
const int PYTHON_INDEX[8] = {
  5, 6, 7,  // Left eye
  8, 9, 10, // Right eye
  0, 1      // Eyebrows
};

// ==========================================
// SERVO CALIBRATION
// ==========================================

int SERVO_DIRECTIONS[8] = {
  1, 1, 1,  // Left eye
  1, 1, 1,  // Right eye
  1, -1     // Mirrored eyebrows
};

int SERVO_OFFSETS[8] = {
  0, 0, 0,
  0, 0, 0,
  0, 0
};

// Eye limits measured with servo_control/eye_range_test.py
// Order: horizontal, vertical, eyelid
int MIN_ANGLES[8] = {
  30, 5, 30,    // Left eye
  40, 10, 80,   // Right eye
  40, 40        // Eyebrows
};

int MAX_ANGLES[8] = {
  180, 100, 180,  // Left eye
  150, 100, 180,  // Right eye
  165, 165        // Eyebrows
};

bool stopped = false;

// ==========================================
// STOP ALL SERVOS
// ==========================================

void stopAll() {
  for (int i = 0; i < 16; i++) {
    pwm.setPWM(i, 0, 4096);
  }
}

// ==========================================
// MOVE SERVO
// ==========================================

void moveServo(int i, int angle) {

  // Apply rotation direction
  angle = 90 +
    SERVO_DIRECTIONS[i] * (angle - 90);

  // Apply neutral offset
  angle += SERVO_OFFSETS[i];

  // Apply movement limits
  angle = constrain(
    angle,
    MIN_ANGLES[i],
    MAX_ANGLES[i]
  );

  int pulse = map(
    angle,
    0, 180,
    SERVO_MIN, SERVO_MAX
  );

  pwm.setPWM(CHANNELS[i], 0, pulse);
}

// ==========================================
// SETUP
// ==========================================

void setup() {

  Serial.begin(9600);
  Serial.setTimeout(50);

  Wire.begin();

  Wire.beginTransmission(0x40);

  if (Wire.endTransmission() != 0) {
    Serial.println("PCA9685 NOT FOUND");

    while (true) {
      delay(1000);
    }
  }

  pwm.begin();
  pwm.setPWMFreq(50);

  stopAll();

  Serial.println("PCA9685 CONNECTED");
  Serial.println("8 SERVOS READY");
}

// ==========================================
// LIVE FACIAL TRACKING
// ==========================================

void loop() {

  if (Serial.available() > 0) {

    String data = Serial.readStringUntil('\n');
    data.trim();

    // Stop movement
    if (data == "S" || data == "s") {
      stopped = true;
      stopAll();
      Serial.println("STOPPED");
      return;
    }

    // Resume movement
    if (data == "R" || data == "r") {
      stopped = false;
      Serial.println("READY");
      return;
    }

    if (stopped) {
      return;
    }

    // Receive all 11 angles from Python
    int angles[11];

    int count = sscanf(
      data.c_str(),
      "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
      &angles[0],
      &angles[1],
      &angles[2],
      &angles[3],
      &angles[4],
      &angles[5],
      &angles[6],
      &angles[7],
      &angles[8],
      &angles[9],
      &angles[10]
    );

    if (count == 11) {

      // Move eyes and eyebrows only
      for (int i = 0; i < NUM_SERVOS; i++) {
        moveServo(i, angles[PYTHON_INDEX[i]]);
      }

      Serial.println("OK");

    } else {
      Serial.println("INVALID DATA");
    }
  }
}
