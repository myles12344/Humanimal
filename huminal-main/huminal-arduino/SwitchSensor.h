#ifndef __HUMINAL_SWITCH_SENSOR_H__
#define __HUMINAL_SWITCH_SENSOR_H__

#include <Arduino.h>
#include <limits.h>

class SwitchSensor {
public:
    const uint8_t pin;
    const int angle;
    const int noticeDistance;
    const int disregardDistance;

    SwitchSensor(uint8_t pinArg, int angleArg, int ndArg, int ddArg)
        : pin(pinArg), angle(angleArg), noticeDistance(ndArg), disregardDistance(ddArg)
    {
    }

    void setup();
    void handleChange();
    // Distance in inches. Mean of the last 5 measurements, excluding the largest and smallest values
    int getDistance();

    static void systemSetup(int triggerPin);
    static void trigger(int pin);

private:
    int distance = INT_MAX;
};

#endif
