// Designed to run on a Teensy-LC
// Required libraries:
// - AccelStepper 1.61.0 (https://www.arduino.cc/reference/en/libraries/accelstepper/)
// - FastLED 3.5.0 (https://www.arduino.cc/reference/en/libraries/fastled/)

#include <AccelStepper.h>
#include <FastLED.h>
#include <limits.h>
#include "config.h"
#include "debug.h"
#include "sensors.h"



// Sensors
SensorImpl sensors[] = {
  SensorImpl(
    CONFIG_PIN_SENSOR_0, CONFIG_SENSOR_0_ANGLE,
    CONFIG_SENSOR_0_NOTICE_DISTANCE, CONFIG_SENSOR_0_DISREGARD_DISTANCE),
  SensorImpl(
    CONFIG_PIN_SENSOR_1, CONFIG_SENSOR_1_ANGLE,
    CONFIG_SENSOR_1_NOTICE_DISTANCE, CONFIG_SENSOR_1_DISREGARD_DISTANCE),
  SensorImpl(
    CONFIG_PIN_SENSOR_2, CONFIG_SENSOR_2_ANGLE,
    CONFIG_SENSOR_2_NOTICE_DISTANCE, CONFIG_SENSOR_2_DISREGARD_DISTANCE),
  SensorImpl(
    CONFIG_PIN_SENSOR_3, CONFIG_SENSOR_3_ANGLE,
    CONFIG_SENSOR_3_NOTICE_DISTANCE, CONFIG_SENSOR_3_DISREGARD_DISTANCE),
  SensorImpl(
    CONFIG_PIN_SENSOR_4, CONFIG_SENSOR_4_ANGLE,
    CONFIG_SENSOR_4_NOTICE_DISTANCE, CONFIG_SENSOR_4_DISREGARD_DISTANCE),
  SensorImpl(
    CONFIG_PIN_SENSOR_5, CONFIG_SENSOR_5_ANGLE,
    CONFIG_SENSOR_5_NOTICE_DISTANCE, CONFIG_SENSOR_5_DISREGARD_DISTANCE),
};
// We need these explicitly listed out due to some C++ quirks.
// These are C++ lambdas, see https://en.cppreference.com/w/cpp/language/lambda
void (*sensorInterruptHandlers[])() = {
  []() {
    sensors[0].handleChange();
  },
  []() {
    sensors[1].handleChange();
  },
  []() {
    sensors[2].handleChange();
  },
  []() {
    sensors[3].handleChange();
  },
  []() {
    sensors[4].handleChange();
  },
  []() {
    sensors[5].handleChange();
  },
};

// Motors
#define MOTOR_LR_STEPS_PER_ROTATION (CONFIG_MOTOR_LR_FULL_STEPS * CONFIG_MOTOR_LR_MICROSTEPS)
#define MOTOR_LR_MAX_SPEED (MOTOR_LR_STEPS_PER_ROTATION * CONFIG_MOTOR_LR_MAX_RPS)
#define MOTOR_LR_ACCELERATION MOTOR_LR_MAX_SPEED
#define MOTOR_HEAD_STEPS_PER_ROTATION (CONFIG_MOTOR_HEAD_FULL_STEPS * CONFIG_MOTOR_HEAD_MICROSTEPS)
#define MOTOR_HEAD_MAX_SPEED (MOTOR_HEAD_STEPS_PER_ROTATION * CONFIG_MOTOR_HEAD_MAX_RPS)
#define MOTOR_HEAD_ACCELERATION (MOTOR_HEAD_MAX_SPEED * 0.5)

AccelStepper leftMotor(AccelStepper::DRIVER, CONFIG_PIN_LEFT_STEP, CONFIG_PIN_LEFT_DIR);
AccelStepper rightMotor(AccelStepper::DRIVER, CONFIG_PIN_RIGHT_STEP, CONFIG_PIN_RIGHT_DIR);
AccelStepper headMotor(AccelStepper::DRIVER, CONFIG_PIN_HEAD_STEP, CONFIG_PIN_HEAD_DIR);

// LEDs
// See https://thingpulse.com/breathing-leds-cracking-the-algorithm-behind-our-breathing-pattern/
#define LED_BREATHING_MULTIPLIER ((CONFIG_LED_MAX_BRIGHTNESS - CONFIG_LED_MIN_BRIGHTNESS) / 2.3504)

CRGB leds[CONFIG_LED_COUNT];

// Behavior in physical space
// These are calculated from values in config.h and shouldn't need to be changed
#define BEHAVIOR_FORWARD_STEPS ((long)(MOTOR_LR_STEPS_PER_ROTATION * (CONFIG_EXTENT_LONG_AXIS - CONFIG_EXTENT_SHORT_AXIS) / (PI * CONFIG_WHEEL_DIAMETER)))
#define BEHAVIOR_TURN_OUTER_STEPS ((long)(MOTOR_LR_STEPS_PER_ROTATION * (CONFIG_EXTENT_SHORT_AXIS / 2.0) / CONFIG_WHEEL_DIAMETER))
#define BEHAVIOR_TURN_INNER_STEPS ((long)(MOTOR_LR_STEPS_PER_ROTATION * (CONFIG_EXTENT_SHORT_AXIS / 2.0 - CONFIG_AXLE_LENGTH) / CONFIG_WHEEL_DIAMETER))
#define BEHAVIOR_TURN_INNER_MAX_SPEED ( \
  MOTOR_LR_MAX_SPEED * BEHAVIOR_TURN_INNER_STEPS / BEHAVIOR_TURN_OUTER_STEPS)
// This can be any number as long as it's much larger than BEHAVIOR_FORWARD_STEPS and BEHAVIOR_TURN_OUTER_STEPS
#define BEHAVIOR_TOO_MANY_STEPS ((BEHAVIOR_FORWARD_STEPS + BEHAVIOR_TURN_OUTER_STEPS) * 4)

// State machine state
enum State {
  PROWLING,
  INTRUDER_DETECTED,
  TURNING_HEAD_TO_INTRUDER,
  FACING_INTRUDER,
  TURNING_HEAD_FORWARD
};

State currentState = State::PROWLING;
bool isTurning = true;  // The first action will be the opposite of this
bool intruderPresent = false;
int intruderIndex = 0;



char piState = 'X';  // X = no signal
unsigned long lastPiMsg = 0;
#define PI_TIMEOUT_MILLIS 2000

#define IDLE_GREEN 0xFFEF00  // as written in your spec; use 0x4CBB17 for true green
struct Pair {
  uint32_t a, b;
};
const Pair PAIRS[] = {
  { 0xFFEA00, 0xFFFFFF },    // A  yellow / white      (just lost everyone)
  { 0xFFFFFF, IDLE_GREEN },  // B  white / green       (idle, nobody around)
  { 0xFFEA00, 0x4CBB17 },    // C  yellow / green      (people detected)
  { 0x4CBB17, 0x40E0D0 },    // D  green / turquoise   (approaching)
  { 0x40E0D0, 0x0000FF },    // E  turquoise / blue    (~20% of screen / 7.5 ft)
  { 0x0000FF, 0x7F0FFF },    // F  blue / violet       (~50% / 5 ft)
  { 0x7F0FFF, 0xFF0000 },    // G  violet / red        (~75%)
  { 0xFF0000, 0xFF5F1F },    // H  red / orange        (retreating)
};

void readPi() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c >= 'A' && c <= 'H') {
      piState = c;
      lastPiMsg = millis();
    }
  }
  //if (piState != 'X' && millis() - lastPiMsg > PI_TIMEOUT_MILLIS) {
  //  piState = 'X';  // Pi went quiet, resume normal behavior
  //}
}

// Returns true if the Pi is in control of the LEDs right now
bool showPiColor() {
  if (piState == 'X') return false;
  EVERY_N_MILLISECONDS(CONFIG_LED_UPDATE_INTERVAL_MILLIS) {
    const Pair& p = PAIRS[piState - 'A'];
    uint8_t mix = beatsin8(12);  // color fade between the pair, about 5 s per cycle
    CRGB c = blend(CRGB(p.a), CRGB(p.b), mix);
    uint8_t bri = beatsin8(24, CONFIG_LED_MIN_BRIGHTNESS, CONFIG_LED_MAX_BRIGHTNESS);  // breathing, about 2.5 s
    fill_solid(leds, CONFIG_LED_COUNT, c);
    FastLED.setBrightness(bri);
    FastLED.show();
  }
  return true;
}


void setup() {
  DEBUG_BEGIN(57600);
  Serial.begin(115200);

  // Sanity check for config
  if (CONFIG_EXTENT_SHORT_AXIS > CONFIG_EXTENT_LONG_AXIS) {
    DEBUG_PRINTLN(
      F("Invalid configuration, CONFIG_EXTENT_SHORT_AXIS must be <= CONFIG_EXTENT_LONG_AXIS"));
    while (true)
      ;
  }
  if (CONFIG_EXTENT_SHORT_AXIS <= 2 * CONFIG_AXLE_LENGTH) {
    DEBUG_PRINTLN(
      F("Invalid configuration, CONFIG_EXTENT_SHORT_AXIS must be > 2 * CONFIG_AXLE_LENGTH"));
    while (true)
      ;
  }

  DEBUG_PRINT(F("forward_steps="));
  DEBUG_PRINT(BEHAVIOR_FORWARD_STEPS);
  DEBUG_PRINT(F(" turn_inner_steps="));
  DEBUG_PRINT(BEHAVIOR_TURN_INNER_STEPS);
  DEBUG_PRINT(F(" turn_inner_max_speed="));
  DEBUG_PRINT(BEHAVIOR_TURN_INNER_MAX_SPEED);
  DEBUG_PRINT(F(" lr_max_speed="));
  DEBUG_PRINT(MOTOR_LR_MAX_SPEED);
  DEBUG_PRINTLN();

  DEBUG_PRINTLN(F("Setting up motors..."));

  pinMode(CONFIG_PIN_LR_MS1, OUTPUT);
  pinMode(CONFIG_PIN_LR_MS2, OUTPUT);
  pinMode(CONFIG_PIN_LR_MS3, OUTPUT);
  pinMode(CONFIG_PIN_HEAD_MS1, OUTPUT);
  pinMode(CONFIG_PIN_HEAD_MS2, OUTPUT);
  pinMode(CONFIG_PIN_HEAD_MS3, OUTPUT);
  // From microstepping resolution truth table, see page 6 of A4988 datasheet
  digitalWrite(CONFIG_PIN_LR_MS1, CONFIG_MOTOR_LR_MICROSTEPS == 2 || CONFIG_MOTOR_LR_MICROSTEPS >= 8);
  digitalWrite(CONFIG_PIN_LR_MS2, CONFIG_MOTOR_LR_MICROSTEPS >= 4);
  digitalWrite(CONFIG_PIN_LR_MS3, CONFIG_MOTOR_LR_MICROSTEPS == 16);
  digitalWrite(CONFIG_PIN_HEAD_MS1, CONFIG_MOTOR_HEAD_MICROSTEPS == 2 || CONFIG_MOTOR_HEAD_MICROSTEPS >= 8);
  digitalWrite(CONFIG_PIN_HEAD_MS2, CONFIG_MOTOR_HEAD_MICROSTEPS >= 4);
  digitalWrite(CONFIG_PIN_HEAD_MS3, CONFIG_MOTOR_HEAD_MICROSTEPS == 16);

  leftMotor.setCurrentPosition(0);
  leftMotor.setMaxSpeed(MOTOR_LR_MAX_SPEED);
  leftMotor.setAcceleration(MOTOR_LR_ACCELERATION);
  rightMotor.setCurrentPosition(0);
  rightMotor.setMaxSpeed(MOTOR_LR_MAX_SPEED);
  rightMotor.setAcceleration(MOTOR_LR_ACCELERATION);
  headMotor.setCurrentPosition(0);
  headMotor.setMaxSpeed(MOTOR_HEAD_MAX_SPEED);
  headMotor.setAcceleration(MOTOR_HEAD_ACCELERATION);

  DEBUG_PRINTLN(F("Setting up LEDs..."));

  FastLED.addLeds<WS2812B, CONFIG_PIN_LED_DATA, CONFIG_LED_RGB_ORDER>(leds, CONFIG_LED_COUNT);
  FastLED.setBrightness(CONFIG_LED_MAX_BRIGHTNESS);

  DEBUG_PRINTLN(F("Setting up sensors..."));
/*
  SensorImpl::systemSetup(CONFIG_PIN_SENSOR_TRIGGER);

  // For each sensor, attach an interrupt on its pin
  for (int i = 0; i < CONFIG_SENSOR_COUNT; i++) {
    sensors[i].setup();
    attachInterrupt(digitalPinToInterrupt(sensors[i].pin), sensorInterruptHandlers[i], CHANGE);
  }
*/
  DEBUG_PRINTLN(F("Ready."));
}



void loop() {
  readPi();

  //EVERY_N_MILLISECONDS(CONFIG_SENSOR_CHECK_INTERVAL_MILLIS) {
  //  checkForIntruders();
  //}

  switch (currentState) {
    case State::INTRUDER_DETECTED:
      // Whenever we have a new intruder, start turning to face them
      currentState = State::TURNING_HEAD_TO_INTRUDER;
      turnHeadToAngle(sensors[intruderIndex].angle);
      break;

    case State::TURNING_HEAD_TO_INTRUDER:
      // Always complete the head turn before doing anything else
      if (!headMotor.run()) {
        currentState = State::FACING_INTRUDER;
      }
      updateLightsForIntruder();
      break;

    case State::FACING_INTRUDER:
      if (!intruderPresent) {
        // No more intruder, turn head forward before resuming prowl
        currentState = State::TURNING_HEAD_FORWARD;
        turnHeadToAngle(0);
      } else if (angleToHeadPosition(sensors[intruderIndex].angle) != headMotor.currentPosition()) {
        // We found a different intruder than the one we're facing
        currentState = State::INTRUDER_DETECTED;
      }
      updateLightsForIntruder();
      break;

    case State::TURNING_HEAD_FORWARD:
      // Check for intruders in this state, otherwise complete the movement and resume prowl
      if (intruderPresent) {
        currentState = State::INTRUDER_DETECTED;
      } else if (!headMotor.run()) {
        currentState = State::PROWLING;
      }
      updateLightsForProwl();
      break;

    case State::PROWLING:
      // Check for intruders in this state, otherwise walk in circles
      if (intruderPresent) {
        currentState = State::INTRUDER_DETECTED;
      } else {
        prowl();
        updateLightsForProwl();
      }
      break;
  }
}



void updateLightsForProwl() {
  if (showPiColor()) return;

  // Breathe in white
  // See https://thingpulse.com/breathing-leds-cracking-the-algorithm-behind-our-breathing-pattern/
  EVERY_N_MILLISECONDS(CONFIG_LED_UPDATE_INTERVAL_MILLIS) {
    uint8_t brightness = (exp(sin(millis() / 2000.0 * PI)) - 0.368) * LED_BREATHING_MULTIPLIER;

    fill_solid(leds, CONFIG_LED_COUNT, CRGB::White);
    FastLED.setBrightness(CONFIG_LED_MIN_BRIGHTNESS + brightness);
    FastLED.show();
  }
}

void updateLightsForIntruder() {
  if (showPiColor()) return;

  // Blink red
 /* EVERY_N_MILLISECONDS(256) {
    fill_solid(leds, CONFIG_LED_COUNT, leds[0] == CRGB(255, 0, 0) ? CRGB::Black : CRGB::Red);
    FastLED.setBrightness(CONFIG_LED_MAX_BRIGHTNESS);
    FastLED.show();
  }*/
}

void checkForIntruders() {
  SensorImpl::trigger(CONFIG_PIN_SENSOR_TRIGGER);

  // If we're already turning towards/facing someone and they're still there, nothing to do
  if (intruderPresent && sensors[intruderIndex].getDistance() < sensors[intruderIndex].disregardDistance) {
    return;
  }

  int closestIndex = 0;
  int closestDistance = sensors[0].getDistance() - sensors[0].noticeDistance;

  for (int i = 1; i < CONFIG_SENSOR_COUNT; i++) {
    int distance = sensors[i].getDistance() - sensors[i].noticeDistance;

    if (distance < closestDistance) {
      closestIndex = i;
      closestDistance = distance;
    }
  }

  // We measure distance relative to the sensor's notice distance, so a negative number means
  // within range.
  if (closestDistance <= 0) {
    intruderPresent = true;
    intruderIndex = closestIndex;
    DEBUG_PRINT(F("Found intruder at sensor "));
    DEBUG_PRINT(intruderIndex);
    DEBUG_PRINT(F(" distance="));
    DEBUG_PRINTLN(closestDistance + sensors[intruderIndex].noticeDistance);
  } else if (intruderPresent) {
    intruderPresent = false;
    DEBUG_PRINTLN(F("Intruder gone"));
  }
}

void turnHeadToAngle(int angle) {
  long currentPosition = headMotor.currentPosition();
  long desiredPosition = angleToHeadPosition(angle);

  if (desiredPosition != currentPosition) {
    // In order to make sure the head takes the shortest path to the next position, any time we
    // would need to rotate more than half way around, rotate the other way instead.
    // To accomplish this, set the current position to the equivalent closer position.
    // For example, if the head would need to do a 3/4 turn clockwise, add a full turn to the
    // current position so that it will do a 1/4 turn counterclockwise instead.
    if (desiredPosition - currentPosition > MOTOR_HEAD_STEPS_PER_ROTATION / 2) {
      headMotor.setCurrentPosition(currentPosition + MOTOR_HEAD_STEPS_PER_ROTATION);
    } else if (desiredPosition - currentPosition < MOTOR_HEAD_STEPS_PER_ROTATION / -2) {
      headMotor.setCurrentPosition(currentPosition - MOTOR_HEAD_STEPS_PER_ROTATION);
    }
    DEBUG_PRINT(F("Turning to angle="));
    DEBUG_PRINT(angle);
    DEBUG_PRINT(F(" steps="));
    DEBUG_PRINTLN(desiredPosition - headMotor.currentPosition());
    headMotor.moveTo(desiredPosition);
  }
}

long angleToHeadPosition(int angle) {
  return MOTOR_HEAD_STEPS_PER_ROTATION * angle / 360;
}

void prowl() {
  long changeAt = BEHAVIOR_TOO_MANY_STEPS - (isTurning ? BEHAVIOR_TURN_INNER_STEPS : BEHAVIOR_FORWARD_STEPS);
  AccelStepper& innerMotor = CONFIG_TURN_CLOCKWISE ? rightMotor : leftMotor;
  AccelStepper& outerMotor = CONFIG_TURN_CLOCKWISE ? leftMotor : rightMotor;

  // Always check the inner motor -- both travel the same distance for walking forward, but the
  // inner motor is the one we measure for turns so that we can account for accel/decel
  if (innerMotor.distanceToGo() <= changeAt) {
    isTurning = !isTurning;
    DEBUG_PRINTLN(isTurning ? F("Turning") : F("Walking forward"));
    innerMotor.setMaxSpeed(isTurning ? BEHAVIOR_TURN_INNER_MAX_SPEED : MOTOR_LR_MAX_SPEED);
    outerMotor.setMaxSpeed(MOTOR_LR_MAX_SPEED);
    // Always run for a huge number of steps so we don't decelerate between walking and turning
    innerMotor.move(BEHAVIOR_TOO_MANY_STEPS);
    outerMotor.move(BEHAVIOR_TOO_MANY_STEPS);
  }

  leftMotor.run();
  rightMotor.run();
}
