// RC "run" input for the IMU bridge, as pure logic with no Arduino calls, so tests/test_bridge_rc.py compiles and
// runs it on the host with micros() stubbed.
//
// A run reading needs `valid`, which only the edge handler sets and which loop() clears once the last pulse is
// stale. Staleness alone wraps: micros() is 32 bits and wraps every 71.6 minutes, so after pulses stopped,
// now - seen fell under RC_STALE_US again for 0.1 s once per wrap and a dead input read "run" (Fable R2 SN2-9).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifndef RC_IRAM
#define RC_IRAM
#endif

static const uint32_t RC_RUN_MIN_US = 1700;
static const uint32_t RC_RUN_MAX_US = 2200;
static const uint32_t RC_STALE_US = 100000;

typedef struct {
  uint32_t rise;
  uint32_t width;
  uint32_t seen;
  bool valid;
  bool rising;  // a rising edge has come since the last falling one
} RcInput;

// Edge handler (interrupt context). A falling edge completes a pulse only after a rising edge: the first edge after
// boot measured from rise = 0, so a fall 1.7 to 2.2 ms after power-up read "run" with no transmitter (Neon review
// 2026-12-02, M8). It is the only place `valid` is set.
static inline RC_IRAM void rcEdge(volatile RcInput *rc, bool high, uint32_t now) {
  if (high) {
    rc->rise = now;
    rc->rising = true;
  } else if (rc->rising) {
    rc->rising = false;
    rc->width = now - rc->rise;
    rc->seen = now;
    rc->valid = true;
  }
}

// loop() context, interrupts off: clear `valid` once the last pulse is stale. loop() runs far more often than once a
// wrap, so a stale pulse is always caught before its difference can wrap back under RC_STALE_US.
// A rise with no fall for longer than a run pulse is forgotten too: an input stuck high for a whole wrap whose fall
// then landed 1.7 to 2.2 ms past the wrapped rise read as a run pulse (Neon re-check 2026-12-02, tk1-control-4 R4-6).
static inline void rcExpire(volatile RcInput *rc, uint32_t now) {
  if (rc->valid && (uint32_t)(now - rc->seen) >= RC_STALE_US) rc->valid = false;
  if (rc->rising && (uint32_t)(now - rc->rise) > RC_RUN_MAX_US) rc->rising = false;
}

static inline bool rcRunning(const volatile RcInput *rc, uint32_t now) {
  return rc->valid && (uint32_t)(now - rc->seen) < RC_STALE_US && rc->width >= RC_RUN_MIN_US &&
         rc->width <= RC_RUN_MAX_US;
}
