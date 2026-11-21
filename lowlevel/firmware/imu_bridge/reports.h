// The two sensor reports the bridge forwards, as pure logic with no Arduino or sh2 calls, so
// tests/test_bridge_rc.py compiles and runs it on the host.
//
// The BNO085 may put the rotation vector and the gyro in one SHTP packet. The sketch used to read them through
// Adafruit's getSensorEvent, which hands back one value per packet: of two reports in one packet only the last was
// seen, so either the rotation vector was lost and the packet rate fell, or packets flowed with a gyro that was
// refreshed only now and then (Fable R4 R4-SN-5). Now sh2 calls the sketch for every report, and these three
// functions decide what goes out: one packet per rotation vector, and none while the gyro is stale.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// A packet is held back once the newest gyro report is older than this many report periods: the bridge goes
// silent and the robot damps, instead of walking on an angular velocity of unknown age. lowlevel/safety.py holds
// the same number as Limits.bridge_gyro_stale_periods; the test compares them.
static const uint32_t GYRO_STALE_PERIODS = 3;

typedef struct {
  float quat[4];     // real, i, j, k of the newest game rotation vector
  float gyro[3];     // rad/s, the newest calibrated gyro
  uint32_t gyro_us;  // when that gyro report was decoded
  bool gyro_seen;    // false until the first gyro report: no packet goes out before it
  bool due;          // a rotation vector has arrived since the last packet
} Reports;

static inline void reportGyro(Reports *reports, float x, float y, float z, uint32_t now_us) {
  reports->gyro[0] = x;
  reports->gyro[1] = y;
  reports->gyro[2] = z;
  reports->gyro_us = now_us;
  reports->gyro_seen = true;
}

static inline void reportRotation(Reports *reports, float real, float i, float j, float k) {
  reports->quat[0] = real;
  reports->quat[1] = i;
  reports->quat[2] = j;
  reports->quat[3] = k;
  reports->due = true;
}

// True once for each rotation vector, and only while the gyro is fresh. The subtraction is unsigned, so it stays
// right when micros() wraps after 71 minutes.
static inline bool reportTake(Reports *reports, uint32_t now_us, uint32_t period_us) {
  if (!reports->due) return false;
  reports->due = false;
  return reports->gyro_seen && (uint32_t)(now_us - reports->gyro_us) <= GYRO_STALE_PERIODS * period_us;
}
