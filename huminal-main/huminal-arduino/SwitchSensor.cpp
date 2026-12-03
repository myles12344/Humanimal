#include "SwitchSensor.h"
#include <util/atomic.h>


void SwitchSensor::setup() {
    pinMode(pin, INPUT_PULLUP);
}

void SwitchSensor::handleChange() {
    // Note reversed logic since we're using pull-up mode
    distance = digitalRead(pin) == LOW ? 0 : INT_MAX;
}

int SwitchSensor::getDistance() {
    int d;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        d = distance;
    }
    return d;
}

void SwitchSensor::systemSetup(int) {
    // No op
}

void SwitchSensor::trigger(int) {
    // No op
}
