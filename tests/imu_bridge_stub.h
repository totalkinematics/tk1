// Minimal host C++ stubs for compiling and testing lowlevel/firmware/imu_bridge/imu_bridge.ino on the host
// with -std=c++17 -Wall -Wextra -Werror (Audit 2026-12-07, NEON-R1-1 / OPUS-1 / OPUS-2).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif

constexpr int HIGH = 1;
constexpr int LOW = 0;
constexpr int INPUT_PULLUP = 1;
constexpr int INPUT_PULLDOWN = 2;
constexpr int CHANGE = 3;

constexpr int SH2_OK = 0;
constexpr uint8_t SH2_GAME_ROTATION_VECTOR = 0x08;
constexpr uint8_t SH2_GYROSCOPE_CALIBRATED = 0x02;

struct sh2_SensorEvent_t {
  uint8_t sensorId;
  float a, b, c, d;
};

struct sh2_SensorValue_t {
  uint8_t sensorId;
  union {
    struct {
      float real, i, j, k;
    } gameRotationVector;
    struct {
      float x, y, z;
    } gyroscope;
  } un;
};

typedef void (*sh2_SensorCallback_t)(void *cookie, sh2_SensorEvent_t *event);

namespace stub {

inline uint32_t now_us = 0;
inline int pins[16] = {0};
inline bool interrupts_enabled = true;
inline int tx_available = 64;
inline std::vector<std::vector<uint8_t>> written_packets;
inline bool bno_begin_ok = true;
inline int enable_report_fail_calls = 0;
inline bool bno_was_reset_flag = false;
inline sh2_SensorCallback_t sensor_cb = nullptr;
inline void *sensor_cookie = nullptr;
inline std::vector<sh2_SensorEvent_t> queued_events;
inline uint32_t sh2_service_advance_us = 0;

inline void reset_all() {
  now_us = 0;
  for (int &p : pins) p = LOW;
  interrupts_enabled = true;
  tx_available = 64;
  written_packets.clear();
  bno_begin_ok = true;
  enable_report_fail_calls = 0;
  bno_was_reset_flag = false;
  sensor_cb = nullptr;
  sensor_cookie = nullptr;
  queued_events.clear();
  sh2_service_advance_us = 0;
}

}  // namespace stub

inline uint32_t micros() { return stub::now_us; }
inline void delay(uint32_t ms) { stub::now_us += ms * 1000u; }
inline void pinMode(int, int) {}
inline int digitalRead(int pin) { return (pin >= 0 && pin < 16) ? stub::pins[pin] : LOW; }
inline int digitalPinToInterrupt(int pin) { return pin; }
inline void attachInterrupt(int, void (*)(), int) {}
inline void noInterrupts() { stub::interrupts_enabled = false; }
inline void interrupts() { stub::interrupts_enabled = true; }

struct HardwareSerialStub {
  void begin(unsigned long) {}
  int availableForWrite() const { return stub::tx_available; }
  size_t write(const uint8_t *buf, size_t len) {
    stub::written_packets.emplace_back(buf, buf + len);
    return len;
  }
};
inline HardwareSerialStub Serial;

struct TwoWire {
  void begin(int, int, uint32_t) {}
};
inline TwoWire Wire;

class Adafruit_BNO08x {
 public:
  explicit Adafruit_BNO08x(int) {}
  bool begin_I2C(uint8_t, TwoWire *) { return stub::bno_begin_ok; }
  bool enableReport(uint8_t, uint32_t) {
    if (stub::enable_report_fail_calls > 0) {
      --stub::enable_report_fail_calls;
      return false;
    }
    return true;
  }
  bool wasReset() {
    bool flag = stub::bno_was_reset_flag;
    stub::bno_was_reset_flag = false;
    return flag;
  }
};

inline void sh2_setSensorCallback(sh2_SensorCallback_t cb, void *cookie) {
  stub::sensor_cb = cb;
  stub::sensor_cookie = cookie;
}

inline int sh2_decodeSensorEvent(sh2_SensorValue_t *value, const sh2_SensorEvent_t *event) {
  value->sensorId = event->sensorId;
  if (event->sensorId == SH2_GAME_ROTATION_VECTOR) {
    value->un.gameRotationVector = {event->a, event->b, event->c, event->d};
    return SH2_OK;
  }
  if (event->sensorId == SH2_GYROSCOPE_CALIBRATED) {
    value->un.gyroscope = {event->a, event->b, event->c};
    return SH2_OK;
  }
  return -1;
}

inline void sh2_service() {
  stub::now_us += stub::sh2_service_advance_us;
  if (stub::sensor_cb == nullptr) return;
  auto batch = std::move(stub::queued_events);
  stub::queued_events.clear();
  for (auto &ev : batch) {
    stub::sensor_cb(stub::sensor_cookie, &ev);
  }
}
