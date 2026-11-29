
#include <Servo.h>

Servo mouthServo;

void setup() {
  Serial.begin(9600);
  Serial.setTimeout(20);
  mouthServo.attach(2);
  mouthServo.write(90);
}

void loop() {
  if (Serial.available() > 0) {
    int angle = Serial.parseInt();

    if (angle >= 0 && angle <= 180) {
      mouthServo.write(angle);
    }
  }
}
