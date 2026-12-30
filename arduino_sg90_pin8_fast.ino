#include <Servo.h>

// Arduino Uno + SG90
// Servo signal: D8
// Serial protocol: ASCII angle followed by newline, at 115200 baud.

const byte SERVO_PIN = 8;
const int SAFE_MIN_ANGLE = 20;
const int SAFE_MAX_ANGLE = 160;
const int START_ANGLE = 90;

// Faster than the previous 1-degree/15-ms slew limiter.
// 5 ms gives a 200-degree/second command slew ceiling; the SG90's
// actual mechanical speed remains the limiting factor.
const unsigned long SERVO_STEP_INTERVAL_MS = 5;

Servo panServo;

int currentAngle = START_ANGLE;
int targetAngle = START_ANGLE;
unsigned long lastStepTime = 0;

char inputBuffer[8];
byte inputLength = 0;

void setup() {
  Serial.begin(115200);
  panServo.attach(SERVO_PIN);
  panServo.write(START_ANGLE);
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char incoming = (char)Serial.read();

    if (incoming == '\n' || incoming == '\r') {
      if (inputLength > 0) {
        inputBuffer[inputLength] = '\0';
        int requestedAngle = atoi(inputBuffer);
        targetAngle = constrain(requestedAngle, SAFE_MIN_ANGLE, SAFE_MAX_ANGLE);
        inputLength = 0;
      }
    } else if (incoming >= '0' && incoming <= '9') {
      if (inputLength < sizeof(inputBuffer) - 1) {
        inputBuffer[inputLength++] = incoming;
      } else {
        inputLength = 0;
      }
    } else {
      inputLength = 0;
    }
  }
}

void updateServoSmoothly() {
  unsigned long now = millis();
  if (now - lastStepTime < SERVO_STEP_INTERVAL_MS) return;
  lastStepTime = now;

  if (currentAngle < targetAngle) {
    currentAngle++;
    panServo.write(currentAngle);
  } else if (currentAngle > targetAngle) {
    currentAngle--;
    panServo.write(currentAngle);
  }
}

void loop() {
  readSerialCommands();
  updateServoSmoothly();
}
