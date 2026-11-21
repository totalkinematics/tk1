// A stop input sampled once per packet, as pure logic with no Arduino calls, so tests/test_bridge_rc.py compiles and
// runs it on the host.
//
// The flag sent to the PC changes only after DEBOUNCE_SAMPLES samples in a row disagree with it, in either
// direction: 15 ms at one sample per 5 ms packet. One sample of noise on the lead, or a contact that lifts for a
// few milliseconds, used to read as a pressed stop or a hot resistor (Fable R4 R4-SN-9). The hardware stop path does
// not pass through here and already allows 0.3 s.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// lowlevel/safety.py holds the same number as Limits.bridge_debounce_samples; the test compares them.
static const uint8_t DEBOUNCE_SAMPLES = 3;

typedef struct {
  bool state;   // what is reported. Start it true: a stop reads pressed until three samples say otherwise.
  uint8_t run;  // samples in a row that disagreed with `state`
} Debounced;

static inline bool debounce(Debounced *input, bool sample) {
  if (sample == input->state) {
    input->run = 0;
  } else if (++input->run >= DEBOUNCE_SAMPLES) {
    input->state = sample;
    input->run = 0;
  }
  return input->state;
}
