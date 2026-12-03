#ifndef __HUMINAL_MAX_SONAR_SENSOR_H__
#define __HUMINAL_MAX_SONAR_SENSOR_H__

#include <Arduino.h>

#define SENSOR_HISTORY_SIZE 4

class MaxSonarSensor {
public:
    const uint8_t pin;
    const int angle;
    const int noticeDistance;
    const int disregardDistance;

    MaxSonarSensor(uint8_t pinArg, int angleArg, int ndArg, int ddArg);

    void setup();
    void handleChange();
    // Distance in inches. Mean of the last 5 measurements, excluding the largest and smallest values
    int getDistance();

    static void systemSetup(int triggerPin);
    static void trigger(int pin);

private:
    unsigned long lastPulseStartTime;
    int distances[SENSOR_HISTORY_SIZE];
    int distanceCount = 0;
    int distancesHead = 0;
};

#endif
