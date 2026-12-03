#include "MaxSonarSensor.h"
#include <limits.h>
#include <util/atomic.h>

MaxSonarSensor::MaxSonarSensor(uint8_t pinArg, int angleArg, int ndArg, int ddArg)
    : pin(pinArg), angle(angleArg), noticeDistance(ndArg), disregardDistance(ddArg)
{
    for (int i = 0; i < SENSOR_HISTORY_SIZE; i++) {
        distances[i] = INT_MAX;
    }
}

void MaxSonarSensor::setup() {
    pinMode(pin, INPUT);
}

void MaxSonarSensor::handleChange() {
    if (digitalRead(pin) == HIGH) {
        lastPulseStartTime = micros();
    }
    else {
        // 147 comes from the sensor datasheet
        // See https://www.maxbotix.com/documents/LV-MaxSonar-EZ_Datasheet.pdf
        int newDistance = (micros() - lastPulseStartTime) / 147;

        distances[distancesHead] = newDistance;
        distancesHead = (distancesHead + 1) % SENSOR_HISTORY_SIZE;
    }
}

int MaxSonarSensor::getDistance() {
    int largest = INT_MIN;
    int sum = 0;

    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        for (int i = 0; i < SENSOR_HISTORY_SIZE; i++) {
            int distance = distances[i];

            if (distance > largest) {
                largest = distance;
            }
            sum += distance;
        }
    }

    return (sum - largest) / (SENSOR_HISTORY_SIZE - 1);
}

void MaxSonarSensor::systemSetup(int triggerPin) {
    pinMode(triggerPin, OUTPUT);

    // Sensors take 250 ms to start up, then ~100ms to calibrate and take the first measurement
    // See https://www.maxbotix.com/documents/LV-MaxSonar-EZ_Datasheet.pdf
    digitalWrite(triggerPin, HIGH);
    delay(300);
    digitalWrite(triggerPin, LOW);
    delay(100);
}

void MaxSonarSensor::trigger(int pin) {
    digitalWrite(pin, HIGH);
    // Minimum delay to ensure the trigger is detected is 20 microseconds, this is so short that it
    // doesn't seem worth doing asynchronously.
    delayMicroseconds(25);
    digitalWrite(pin, LOW);
}
