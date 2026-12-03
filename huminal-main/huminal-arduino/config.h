#ifndef __HUMINAL_CONFIG_H__
#define __HUMINAL_CONFIG_H__

// --------
// Most common settings
// --------
// Length and width of the rectangle to prowl, the robot will turn along the shorter axis (inches)
#define CONFIG_EXTENT_LONG_AXIS 108
#define CONFIG_EXTENT_SHORT_AXIS 108

// Maximum speed of the left and right motors (full rotations per second)
#define CONFIG_MOTOR_LR_MAX_RPS 0.5
// Maximum speed of the head motor (full rotations per second)
#define CONFIG_MOTOR_HEAD_MAX_RPS 0.5

// Number of active sensors (minimum 1, maximum 6)
#define CONFIG_SENSOR_COUNT 6

// Angle to turn the head when each sensor is triggered (degrees)
// Negative numbers are counterclockwise from neutral, positive numbers are clockwise from neutral
// All of these must be defined, but only the first CONFIG_SENSOR_COUNT will be used
#define CONFIG_SENSOR_0_ANGLE 0
#define CONFIG_SENSOR_1_ANGLE -60
#define CONFIG_SENSOR_2_ANGLE -120
#define CONFIG_SENSOR_3_ANGLE -180
#define CONFIG_SENSOR_4_ANGLE -240
#define CONFIG_SENSOR_5_ANGLE -300

// Maximum distance someone needs to be to trigger intruder mode (inches)
// All of these must be defined, but only the first CONFIG_SENSOR_COUNT will be used
#define CONFIG_SENSOR_0_NOTICE_DISTANCE 24
#define CONFIG_SENSOR_1_NOTICE_DISTANCE 24
#define CONFIG_SENSOR_2_NOTICE_DISTANCE 24
#define CONFIG_SENSOR_3_NOTICE_DISTANCE 12
#define CONFIG_SENSOR_4_NOTICE_DISTANCE 12
#define CONFIG_SENSOR_5_NOTICE_DISTANCE 12

// When in intruder mode, minimum distance the intruder must to before the robot will begin to
// ignore them again (inches)
// All of these must be defined, but only the first CONFIG_SENSOR_COUNT will be used
#define CONFIG_SENSOR_0_DISREGARD_DISTANCE 30
#define CONFIG_SENSOR_1_DISREGARD_DISTANCE 30
#define CONFIG_SENSOR_2_DISREGARD_DISTANCE 30
#define CONFIG_SENSOR_3_DISREGARD_DISTANCE 16
#define CONFIG_SENSOR_4_DISREGARD_DISTANCE 16
#define CONFIG_SENSOR_5_DISREGARD_DISTANCE 16

// How many LEDs are in the NeoPixel chain (minimum 1)
#define CONFIG_LED_COUNT 150



// --------
// ADVANCED SETTINGS
// --------

// --------
// Physical space
// --------
// Which direction the robot should move in space, true for clockwise, false for counterclockwise
#define CONFIG_TURN_CLOCKWISE true

// --------
// Robot build
// --------
// Diameter of the drive wheels (inches)
#define CONFIG_WHEEL_DIAMETER 6
// Length of the drive axle (distance between drive wheels, inches)
#define CONFIG_AXLE_LENGTH 18.0625

// --------
// Motors
// --------
// How many full steps the left and right stepper motors have per rotation (from motor specs)
#define CONFIG_MOTOR_LR_FULL_STEPS 200
// Left and right motor microstepping mode: 1 (full steps only, no microstepping), 2, 4, 8, or 16
#define CONFIG_MOTOR_LR_MICROSTEPS 16
// How many full steps the head stepper motor has per rotation (from motor specs)
#define CONFIG_MOTOR_HEAD_FULL_STEPS 200
// Head motor microstepping mode: 1 (full steps only, no microstepping), 2, 4, 8, or 16
#define CONFIG_MOTOR_HEAD_MICROSTEPS 16

// --------
// Sensors
// --------
// How often to trigger the sensors (ms), MaxSonar sensors need 50 ms per sensor (per the datasheet).
// If you are running the sensors sequentially, no need to change this value. v3.0 of the PCB
// allows you to change the number of sequential sensors via the switches on the PCB. If you want
// to run them all in parallel, set this to 50 instead.
#define CONFIG_SENSOR_CHECK_INTERVAL_MILLIS (50 * CONFIG_SENSOR_COUNT)

// --------
// LEDs
// --------
// This can be found in your LED datasheet, any ordering of the letters R, G, and B is supported.
// Typically it's GRB for LED strips, but the through-hole NeoPixels are RGB.
#define CONFIG_LED_RGB_ORDER GRB
// Minimum brightness for the fading effect (0-254). Low numbers (below 24 or so) can start to look
// choppy, high numbers will make the fading more subtle.
#define CONFIG_LED_MIN_BRIGHTNESS 24
// Maximum brightness (CONFIG_LED_MIN_BRIGHTNESS to 255)
#define CONFIG_LED_MAX_BRIGHTNESS 255
// How often the LEDs are updated (ms, recommended values are 8, 16, 32, or 64)
// Lower numbers give smoother animation but require more CPU time
#define CONFIG_LED_UPDATE_INTERVAL_MILLIS 32

// --------
// Pin assignments
// --------
// Designed for Teensy LC, see https://www.pjrc.com/teensy/pinout.html#Teensy_LC
// These default pin assignments should always match the schematic in the cad directory
// Data pin for NeoPixel LED chain
#define CONFIG_PIN_LED_DATA 12
// Left motor driver
#define CONFIG_PIN_LEFT_DIR 11
#define CONFIG_PIN_LEFT_STEP 10
// Left and right motor driver microstepping pins. These are tied together since they really
// shouldn't ever be different.
#define CONFIG_PIN_LR_MS1 18
#define CONFIG_PIN_LR_MS2 17
#define CONFIG_PIN_LR_MS3 16
// Right motor driver
#define CONFIG_PIN_RIGHT_DIR 14
#define CONFIG_PIN_RIGHT_STEP 15
// Head motor driver
#define CONFIG_PIN_HEAD_DIR 19
#define CONFIG_PIN_HEAD_STEP 20
#define CONFIG_PIN_HEAD_MS1 23
#define CONFIG_PIN_HEAD_MS2 22
#define CONFIG_PIN_HEAD_MS3 21
// MaxSonar sensors
#define CONFIG_PIN_SENSOR_TRIGGER 8
// All of these pins must support interrupts (2-15, 20-23)
#define CONFIG_PIN_SENSOR_0 7
#define CONFIG_PIN_SENSOR_1 6
#define CONFIG_PIN_SENSOR_2 5
#define CONFIG_PIN_SENSOR_3 4
#define CONFIG_PIN_SENSOR_4 3
#define CONFIG_PIN_SENSOR_5 2

// --------
// Debugging
// --------
// Global debug mode setting (true or false), serial console is only used when true
#define CONFIG_DEBUG true
// Which sensor implementation to use (see sensors.h)
// Currently SwitchSensor for debugging or MaxSonarSensor for production use
#define SensorImpl MaxSonarSensor

#endif
