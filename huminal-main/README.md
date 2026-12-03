# Huminal

Copyright Sena Clara Creston

Engineer: Michael Meisel

## Configuration

A great deal of the hardware setup and behavior of the Huminal is determined by configuration values set in a file called `config.h`. As these values will differ for each install, the actual `config.h` is intentionally left out of this git repository. Instead, [a sample config file](huminal-arduino/config.h.sample) is included that contains all of the variables that must be set, extensive comments explaining their use, and reasonable default values.

Before compiling the code, you must create a `config.h` file. To ensure all variables are present, always start by copying `config.h.sample` to `config.h`, then change any values that are specific to your install or that you would like to be different from the defaults.

## Motors

This version removes the encoders completely -- stepper motors are generally used in an [open loop system](https://en.wikipedia.org/wiki/Open-loop_controller). This simplifies the design and hardware requirements, but will require that the motors are tuned in such a way that they rarely skip or slip. In practice, this probably means ensuring they get enough torque.

The code assumes that turning the motor "forward" will drive the robot forward. When the motors are mounted in opposite directions (as they are on the Huminal at the time of writing), the motor will need to wired such that the right motor runs in reverse (it should turn counterclockwise when run "forward" and clockwise when run in "reverse"). This is reflected in the schematic and PCB labels.

## Sensors

The code supports two types of "sensors" -- the actual MaxSonar-EZ sensors and a bank of switches for ease of testing.

For the MaxSonar sensors, any number of sensors can be triggered at the same time, from 1 to all. More sensors triggered simultaneously will make the robot more responsive, but the sensors may interfere with each other. If interference is an issue, they will need to be triggered sequentially instead.

Whether the sensors are triggered simultaneously or sequentially is determined by the wiring, but you must also update `CONFIG_SENSOR_CHECK_INTERVAL_MILLIS` in the config file accordingly (see [the sample config file](huminal-arduino/config.h.sample) for details). On the PCB, there are switches you can use to configure this. Each switch is labeled with `SW` followed by a number, which corresponds to the sensor number (`SW1` for sensor 1, `SW2` for sensor 2, and so on). Each switch can either be in the `SIM` (simultaneous) or `SEQ` (sequential) position. When set to `SIM`, the corresponding sensor will be triggered directly from the microcontroller. When set to `SEQ`, the corresponding sensor will be triggered when the previous sensor completes a reading. Note that there is no switch for sensor 0 -- it has no previous sensor to trigger it, so it must always be in `SIM` mode.

Some example configurations:
- To run all sensors simultaneously (fastest), set all switches to `SIM` and set `CONFIG_SENSOR_CHECK_INTERVAL_MILLIS` to 50.
- To run only one sensor at a time (most reliable), set all switches to `SEQ` and set `CONFIG_SENSOR_CHECK_INTERVAL_MILLIS` to 50 times the number of sensors you are using (e.g. 200 if you are using only four sensors).
- Suppose you want to place three sensors on each side of the robot, and you would like to run the two sides of the robot in parallel, but only one sensor at a time per side. Place sensors 0 to 2 on one side of the robot and sensors 3 to 5 on the other. Set `SW3` to `SIM` and the rest of the switches to `SEQ`. Set `CONFIG_SENSOR_CHECK_INTERVAL_MILLIS` to 150 (50 * 3). Now the microcontroller will trigger sensors 0 and 3 at the same time. Those sensors will trigger sensors 1 and 4 when they complete a reading, which in turn will trigger sensors 2 and 5. By now, 150 ms have passed, and the microcontroller will repeat the process.

## Lights

This is built for a chain of NeoPixels (any strip/chain with a WS2812-compatible controller). The LEDs will be white and fade in and out in a breathing pattern while prowling. They will blink red when an intruder is detected. They should be connected to the terminal labeled `LED1` on the PCB.

## Power

The robot is powered by two batteries, each with a dual 12V/5V output. The 12V outputs are wired in series to provide 24V for the motors, while the 5V outputs are wired in parallel to power everything else. Batteries should be rated for at least a 3A output.

The batteries are connected to the PCB via four plugs: two barrel jacks for the two 12V outputs, and two USB-C ports for the two 5V outputs.

The PCB also supports a global power switch connected to the terminal labeled `PSW1`.

## TODO

- Testing
  - Try to get a reliable oval (exactly 180 degree turns)
- Documentation
  - Add state machine diagram
  - Add diagram to explain movement geometry
- Next gen PCB
  - 7th sensor
  - Make the two USB ports work in parallel
  - Better power circuit isolation
  - Fix color labels for motors (grn/blk are switched on M2 (left), but should be switched on M3 (right))
  - Add head/left/right labels for motors
  - Noise coming from LEDs?
  - On-board LEDs to show sensor readings
  - Switch sensors on and off on the board
  - Make it clear what orientation the boards go in (particularly the motor controllers)