"""The bridge's RC run input never reads 'run' again once its pulses stop, across a micros() wrap (Fable R2 SN2-9).

The logic lives in lowlevel/firmware/imu_bridge/rc_input.h with time passed in, so this compiles it on the host and
steps a stubbed micros() through a whole 71.6-minute wrap."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

FIRMWARE = Path(__file__).resolve().parent.parent / "lowlevel" / "firmware" / "imu_bridge"

HARNESS = r"""
#include <stdio.h>
#include "rc_input.h"

static RcInput rc;

static void pulse(uint32_t start, uint32_t width) {
  rcEdge(&rc, true, start);
  rcEdge(&rc, false, start + width);
}

static int running(uint32_t now) {
  rcExpire(&rc, now);
  return rcRunning(&rc, now);
}

int main(void) {
  uint32_t t = 0xFFFFFFFFu - 500000u; /* close to a wrap, so the pulses cross it */
  for (int i = 0; i < 50; i++, t += 20000u) pulse(t, 1900u);
  uint32_t last = rc.seen;
  printf("after_pulse %d\n", running(last + 1000u));
  printf("at_50ms %d\n", running(last + 50000u));
  printf("at_150ms %d\n", running(last + 150000u));
  /* the pulses have stopped: loop() every millisecond for a whole wrap and more */
  unsigned long fixed = 0, old = 0;
  for (uint64_t dt = 150000u; dt < 4294967296ull + 300000u; dt += 1000u) {
    uint32_t now = last + (uint32_t)dt;
    fixed += running(now);
    old += (uint32_t)(now - rc.seen) < RC_STALE_US && rc.width >= RC_RUN_MIN_US && rc.width <= RC_RUN_MAX_US;
  }
  printf("fixed_true %lu\nold_true %lu\n", fixed, old);
  uint32_t back = last + 5000000u;
  pulse(back, 1900u);
  printf("resumed %d\n", running(back + 2000u));
  pulse(back + 20000u, 1100u);
  printf("stop_position %d\n", running(back + 22000u));
  return 0;
}
"""


def _compiler() -> str | None:
    for name in ("cc", "clang", "gcc"):
        path = shutil.which(name)
        if path is not None:
            return path
    return None


def test_a_dead_rc_input_never_reads_run_again_across_a_wrap(tmp_path: Path) -> None:
    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler on this machine")
    source, program = tmp_path / "harness.c", tmp_path / "harness"
    source.write_text(HARNESS)
    built = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", "-I", str(FIRMWARE), str(source), "-o", str(program)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    output = subprocess.run([str(program)], capture_output=True, text=True, timeout=120, check=True).stdout
    results = {key: int(value) for key, value in (line.split() for line in output.splitlines())}
    assert results["after_pulse"] == 1 and results["at_50ms"] == 1, results
    assert results["at_150ms"] == 0, results
    assert results["old_true"] >= 90, f"the harness must reproduce the old 0.1 s window, or it proves nothing: {results}"
    assert results["fixed_true"] == 0, results
    assert results["resumed"] == 1, "fresh pulses at run read as run again"
    assert results["stop_position"] == 0, "a fresh pulse at the stop position reads as stop"


DEBOUNCE = r"""
#include <stdio.h>
#include "debounce.h"

int main(void) {
  Debounced input = {true, 0}; /* as the sketch starts both stop inputs */
  const int samples[] = {0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0};
  for (unsigned i = 0; i < sizeof samples / sizeof samples[0]; i++) printf("%d", debounce(&input, samples[i]));
  printf("\n%d\n", DEBOUNCE_SAMPLES);
  return 0;
}
"""


def test_a_stop_input_changes_only_after_three_samples_in_a_row(tmp_path: Path) -> None:
    """Fable R4 R4-SN-9: the e-stop and cutoff 1 flags were one digitalRead a packet, so one 5 ms sample of noise read
    as a press, and on cutoff 1 it switched motor power off."""
    from lowlevel.safety import LIMITS

    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler on this machine")
    source, program = tmp_path / "debounce.c", tmp_path / "debounce"
    source.write_text(DEBOUNCE)
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", "-I", str(FIRMWARE), str(source), "-o", str(program)],
        check=True,
        capture_output=True,
    )
    flags, count = subprocess.run([str(program)], check=True, capture_output=True, text=True).stdout.split()
    #   samples   0 0 0 1 0 1 1 0 1 1 1 0 0 1 0 0 0
    assert flags == "11000000001111110", "it changes on the third sample in a row, and a break starts the count again"
    assert int(count) == LIMITS.bridge_debounce_samples


def test_the_sketch_debounces_both_stop_inputs_and_pulls_the_rc_pin_down() -> None:
    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert '#include "debounce.h"' in sketch
    assert "debounce(&estopInput, digitalRead(PIN_ESTOP) == HIGH)" in sketch
    assert "debounce(&cutoffInput, digitalRead(PIN_CUTOFF) == HIGH)" in sketch
    assert "pinMode(PIN_RC, INPUT_PULLDOWN);" in sketch, "an RC wire that came off must not float"
    assert sketch.count("digitalRead(PIN_ESTOP)") == sketch.count("digitalRead(PIN_CUTOFF)") == 1, "no undebounced read"


REPORTS = r"""
#include <stdio.h>
#include "reports.h"

static Reports fresh(void) { Reports r = {{1, 0, 0, 0}, {0, 0, 0}, 0, false, false}; return r; }

int main(void) {
  const uint32_t period = 5000;
  Reports r = fresh();
  /* no packet before the first gyro report, and none with no rotation vector */
  reportRotation(&r, 1, 0, 0, 0);
  printf("before_gyro %d\n", reportTake(&r, 100, period));
  reportGyro(&r, 0.1f, 0.2f, 0.3f, 200);
  printf("gyro_alone %d\n", reportTake(&r, 300, period));

  /* both reports in one SHTP packet, in either order: one packet, carrying both */
  r = fresh();
  reportGyro(&r, 1, 2, 3, 1000);
  reportRotation(&r, 0.5f, 0.5f, 0.5f, 0.5f);
  printf("gyro_then_rotation %d %g %g\n", reportTake(&r, 1100, period), r.gyro[2], r.quat[3]);
  printf("once_per_rotation %d\n", reportTake(&r, 1200, period));
  reportRotation(&r, 0.7f, 0, 0.7f, 0);
  reportGyro(&r, 4, 5, 6, 6000);
  printf("rotation_then_gyro %d %g %g\n", reportTake(&r, 6100, period), r.gyro[2], r.quat[2]);

  /* rotation vectors keep coming and the gyro stops: packets stop after three periods */
  int sent = 0, last_sent = 0;
  for (int n = 1; n <= 10; n++) {
    reportRotation(&r, 1, 0, 0, 0);
    if (reportTake(&r, 6000 + n * period, period)) { sent++; last_sent = n; }
  }
  printf("stale_gyro %d %d\n", sent, last_sent);
  reportGyro(&r, 7, 8, 9, 6000 + 11 * period);
  reportRotation(&r, 1, 0, 0, 0);
  printf("gyro_back %d\n", reportTake(&r, 6000 + 11 * period + 50, period));

  /* micros() wraps after 71 minutes */
  r = fresh();
  reportGyro(&r, 1, 1, 1, 0xFFFFFF00u);
  reportRotation(&r, 1, 0, 0, 0);
  printf("across_wrap %d\n", reportTake(&r, 0x00000100u, period));
  printf("periods %u\n", (unsigned)GYRO_STALE_PERIODS);
  return 0;
}
"""


def test_every_report_in_a_packet_is_used_and_a_stale_gyro_stops_the_packets(tmp_path: Path) -> None:
    """Fable R4 R4-SN-5: through Adafruit's one-value wrapper the sketch saw the last report of each SHTP packet, so a
    rotation vector and a gyro report that shared one cost either the packet or the gyro."""
    from lowlevel.safety import LIMITS

    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler on this machine")
    source, program = tmp_path / "reports.c", tmp_path / "reports"
    source.write_text(REPORTS)
    built = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", "-I", str(FIRMWARE), str(source), "-o", str(program)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    output = subprocess.run([str(program)], check=True, capture_output=True, text=True).stdout
    results = {key: values.split() for key, values in (line.split(" ", 1) for line in output.splitlines())}
    assert results["before_gyro"] == ["0"] and results["gyro_alone"] == ["0"]
    assert results["gyro_then_rotation"] == ["1", "3", "0.5"], "one packet, with the gyro and the quaternion it came with"
    assert results["once_per_rotation"] == ["0"]
    assert results["rotation_then_gyro"] == ["1", "6", "0.7"], "the gyro that followed in the same packet is the one sent"
    periods = LIMITS.bridge_gyro_stale_periods
    assert results["stale_gyro"] == [str(periods), str(periods)], "packets stop once the gyro is older than three periods"
    assert results["gyro_back"] == ["1"] and results["across_wrap"] == ["1"]
    assert results["periods"] == [str(periods)]


def test_the_sketch_takes_every_report_from_sh2() -> None:
    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert '#include "reports.h"' in sketch
    assert "getSensorEvent" not in sketch, "Adafruit's wrapper hands back one report per SHTP packet"
    setup = sketch[sketch.index("void setup()") : sketch.index("void sendPacket()")]
    assert setup.index("bno.begin_I2C") < setup.index("sh2_setSensorCallback(onReport, NULL);"), (
        "begin_I2C registers the library's own handler, so ours goes in after it"
    )
    handler = sketch[sketch.index("void onReport(") : sketch.index("uint16_t crc16")]
    assert "sh2_decodeSensorEvent(&value, event) != SH2_OK" in handler
    assert "reportRotation(&reports" in handler and "reportGyro(&reports" in handler and "micros()" in handler
    loop = sketch[sketch.index("void loop()") :]
    assert loop.index("sh2_service();") < loop.index("if (reportTake(&reports, micros(), REPORT_US)) sendPacket();")
    assert loop.count("sendPacket()") == 1 and "memcpy(packet + 20, reports.gyro, 12);" in sketch


def test_the_sketch_uses_the_tested_logic() -> None:
    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert '#include "rc_input.h"' in sketch
    assert "rcExpire" in sketch[sketch.index("void loop()") :], "loop() clears a stale pulse"
    assert "rcSeen" not in sketch and "micros() - seen" not in sketch, "the old wrapping check is gone"


def test_debounce_reset_restores_failsafe_state_and_sketch_compiles_on_host(tmp_path: Path) -> None:
    """debounceReset() returns a debounced stop input to pressed with run=0, and the full .ino compiles with -Werror."""
    from lowlevel.safety import LIMITS

    cc = _compiler()
    if cc is not None:
        source, program = tmp_path / "debounce_reset.c", tmp_path / "debounce_reset"
        source.write_text(
            r"""
#include <stdio.h>
#include "debounce.h"
int main(void) {
  Debounced input = {true, 0};
  for (int i = 0; i < 3; i++) debounce(&input, false);
  int cleared = input.state;
  debounceReset(&input);
  int after_reset = input.state;
  int after_run = input.run;
  int p1 = debounce(&input, false);
  int p2 = debounce(&input, false);
  int p3 = debounce(&input, false);
  printf("%d %d %d %d %d %d %u\n", cleared, after_reset, after_run, p1, p2, p3, (unsigned)STOP_STALE_US);
  return 0;
}
"""
        )
        subprocess.run(
            [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(FIRMWARE), str(source), "-o", str(program)],
            check=True,
            capture_output=True,
        )
        vals = [int(x) for x in subprocess.run([str(program)], check=True, capture_output=True, text=True).stdout.split()]
        assert vals[:6] == [0, 1, 0, 1, 1, 0], vals
        assert vals[6] == round(LIMITS.imu_timeout * 1_000_000)

    cxx = next((shutil.which(name) for name in ("c++", "clang++", "g++") if shutil.which(name)), None)
    if cxx is None:
        pytest.skip("no C++ compiler on this machine")
    tests_dir = Path(__file__).resolve().parent
    sketch_lines = (FIRMWARE / "imu_bridge.ino").read_text().splitlines()
    stripped = "\n".join(line if not line.startswith("#include <") else f"// {line}" for line in sketch_lines)
    tu = tmp_path / "imu_bridge_syntax.cpp"
    tu.write_text('#include "imu_bridge_stub.h"\n#line 1 "imu_bridge.ino"\n' + stripped + "\n")
    built = subprocess.run(
        [cxx, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-I", str(FIRMWARE), "-I", str(tests_dir), str(tu)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    # CARBON-R2-1: independent GPIO stop debouncers are never reset by BNO085 wasReset(), and sendPacket() waits
    # for DEBOUNCE_SAMPLES real samples before emitting any packet.
    sketch_text = (FIRMWARE / "imu_bridge.ino").read_text()
    was_reset_block = sketch_text[sketch_text.index("if (bno.wasReset())") : sketch_text.index("sh2_service();")]
    assert "resetStopInputs" not in was_reset_block, "BNO085 I2C reset must not reset independent GPIO stop debouncers"
    send_block = sketch_text[sketch_text.index("void sendPacket()") : sketch_text.index("void loop()")]
    assert "stopSamples < DEBOUNCE_SAMPLES" in send_block, "sendPacket() must gate on 3-sample warm-up"
