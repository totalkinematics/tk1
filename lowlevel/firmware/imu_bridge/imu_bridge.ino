// IMU bridge for the tk1. Board: ESP32-C3 SuperMini. Library: Adafruit BNO08x.
//
// Reads the BNO085 game rotation vector and calibrated gyro at 200 Hz, reads the emergency-stop
// sense contact, and streams the packet that lowlevel/imu.py parses.
//
// Wiring: BNO085 VIN to 3V3, GND to GND, SDA to GPIO 8, SCL to GPIO 9.
//         Emergency-stop auxiliary NC contact between GPIO 4 and GND. Pressed opens it, the pin reads high.
//         RC receiver channel 5 signal to GPIO 5 (receiver ground to GND). Flag bit 1 is set only while
//         fresh pulses say "run", so a transmitter that is off, unbound or out of range reads as stopped.
//         Dump resistor thermal cutoff 1 (ST-22, NC) between GPIO 6 and GND, on its own input: open (hot)
//         reads high and sets flag bit 2, so the daemon names a hot resistor instead of seeing a press and
//         latching a wiring fault (Fable R3 R3-PW-6).
//         The e-stop and cutoff flags change only after three samples in a row (debounce.h), and GPIO 5 is pulled
//         down, so an RC wire that has come off reads no pulses instead of floating (Fable R4 R4-SN-9).
//
// Reports: sh2 calls onReport for every report in an SHTP packet (reports.h says why). One packet goes to the PC
// for each rotation vector, carrying the newest gyro, and none while the gyro is older than three periods.

#include <Adafruit_BNO08x.h>
#include <Wire.h>

const int PIN_SDA = 8;
const int PIN_SCL = 9;
const int PIN_ESTOP = 4;
const int PIN_RC = 5;
const int PIN_CUTOFF = 6;
#define RC_IRAM IRAM_ATTR
#include "rc_input.h"  // the RC logic, tested on the host by tests/test_bridge_rc.py
#include "debounce.h"  // the stop inputs' sample count, tested there too
#include "reports.h"   // which reports make a packet, tested there too

Debounced estopInput = {true, 0};   // pressed and hot until three samples in a row read closed
Debounced cutoffInput = {true, 0};
uint32_t stopSampleUs = 0;
bool stopSampled = false;
uint8_t stopSamples = 0;

volatile RcInput rc = {0, 0, 0, false, false};

const uint32_t REPORT_US = 5000;

void resetStopInputs() {
  // Require DEBOUNCE_SAMPLES fresh samples again after startup or a loop stall past STOP_STALE_US
  // (Audit 2026-12-07, tk1-ctrl-11 / NEON-R1-1 / OPUS-1 / OPUS-2 / CARBON-R2-1).
  debounceReset(&estopInput);
  debounceReset(&cutoffInput);
  stopSampled = false;
  stopSamples = 0;
}

void sampleStopInputs(uint32_t now) {
  // Sample both stop contacts on a fixed REPORT_US (5 ms) cadence independent of packet sends, so a ride-through
  // gyro stall keeps live stop state without leaking stale flags, and a sub-QUIET gap (< STOP_STALE_US = 100 ms)
  // in harness/bench mode never latches a false e-stop (OPUS-2, OPUS-R2-1).
  if (!stopSampled) {
    stopSampleUs = now;
    stopSampled = true;
  } else {
    uint32_t elapsed = (uint32_t)(now - stopSampleUs);
    if (elapsed < REPORT_US) return;
    if (elapsed > STOP_STALE_US) {
      resetStopInputs();
      stopSampleUs = now;
      stopSampled = true;
    } else {
      stopSampleUs = now;
    }
  }
  debounce(&estopInput, digitalRead(PIN_ESTOP) == HIGH);
  debounce(&cutoffInput, digitalRead(PIN_CUTOFF) == HIGH);
  if (stopSamples < DEBOUNCE_SAMPLES) stopSamples++;
}

void IRAM_ATTR onRcEdge() {
  rcEdge(&rc, digitalRead(PIN_RC), micros());
}

void rcExpireNow() {
  noInterrupts();
  rcExpire(&rc, micros());
  interrupts();
}

bool rcRun() {
  noInterrupts();
  uint32_t now = micros();
  rcExpire(&rc, now);
  bool run = rcRunning(&rc, now);
  interrupts();
  return run;
}

Adafruit_BNO08x bno(-1);
Reports reports = {{1, 0, 0, 0}, {0, 0, 0}, 0, false, false};
uint8_t sequence = 0;

// Called by sh2_service for each report in the packet it has just read, in the order the sensor sent them.
void onReport(void *cookie, sh2_SensorEvent_t *event) {
  (void)cookie;
  sh2_SensorValue_t value;
  if (sh2_decodeSensorEvent(&value, event) != SH2_OK) return;
  if (value.sensorId == SH2_GAME_ROTATION_VECTOR) {
    reportRotation(&reports, value.un.gameRotationVector.real, value.un.gameRotationVector.i,
                   value.un.gameRotationVector.j, value.un.gameRotationVector.k);
  } else if (value.sensorId == SH2_GYROSCOPE_CALIBRATED) {
    reportGyro(&reports, value.un.gyroscope.x, value.un.gyroscope.y, value.un.gyroscope.z, micros());
  }
}

uint16_t crc16(const uint8_t *data, size_t length) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < length; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int bit = 0; bit < 8; bit++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

bool enableReports() {
  // both, or the bridge streams good-CRC packets with a stale gyro (GE-DRI-4)
  bool rotation = bno.enableReport(SH2_GAME_ROTATION_VECTOR, REPORT_US);
  bool gyroscope = bno.enableReport(SH2_GYROSCOPE_CALIBRATED, REPORT_US);
  return rotation && gyroscope;
}

void setup() {
  Serial.begin(921600);
  pinMode(PIN_ESTOP, INPUT_PULLUP);
  pinMode(PIN_CUTOFF, INPUT_PULLUP);
  pinMode(PIN_RC, INPUT_PULLDOWN);
  resetStopInputs();
  reportReset(&reports);
  attachInterrupt(digitalPinToInterrupt(PIN_RC), onRcEdge, CHANGE);
  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  while (!bno.begin_I2C(0x4A, &Wire)) delay(100);
  sh2_setSensorCallback(onReport, NULL);  // after begin_I2C, which registers the library's one-value handler
  while (!enableReports()) delay(100);
}

void sendPacket() {
  sampleStopInputs(micros());
  // Wait for DEBOUNCE_SAMPLES real GPIO samples before transmitting so boot/reopen never emits synthetic
  // estop=1 / resistor_hot=1 packets on a closed circuit while open/hot circuits still report 1 from packet 0
  // (Audit 2026-12-07, CARBON-R2-1).
  if (stopSamples < DEBOUNCE_SAMPLES) return;
  uint8_t packet[34];
  packet[0] = 0xAA;
  packet[1] = 0x55;
  packet[2] = sequence++;
  bool pressed = estopInput.state;
  bool hot = cutoffInput.state;
  packet[3] = (pressed ? 0x01 : 0x00) | (rcRun() ? 0x02 : 0x00) | (hot ? 0x04 : 0x00);
  memcpy(packet + 4, reports.quat, 16);
  memcpy(packet + 20, reports.gyro, 12);
  uint16_t crc = crc16(packet + 2, 30);
  packet[32] = crc & 0xFF;
  packet[33] = crc >> 8;
  if (Serial.availableForWrite() >= (int)sizeof(packet)) {
    Serial.write(packet, sizeof(packet));
  }
}

void loop() {
  rcExpireNow();  // a stale pulse clears rcValid here; only the edge handler sets it (SN2-9)
  sampleStopInputs(micros());  // keep stop debouncers live at 200 Hz even while the gyro is silent
  reportExpire(&reports, micros(), REPORT_US);  // a stale gyro is forgotten before micros() can wrap back (M8)
  if (bno.wasReset()) {
    // Only reset IMU report state: PIN_ESTOP and PIN_CUTOFF are independent ESP32-C3 GPIOs sampled below
    // (Audit 2026-12-07, CARBON-R2-1).
    reportReset(&reports);  // the gyro from before the reset is not current (Neon review 2026-12-02, M8)
    while (!enableReports()) {
      rcExpireNow();
      sampleStopInputs(micros());
      delay(10);  // silent meanwhile: the robot damps on a silent bridge
    }
  }
  sh2_service();  // reads one SHTP packet, if one is waiting, and calls onReport for every report in it
  if (reportTake(&reports, micros(), REPORT_US)) sendPacket();
}
