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


def test_the_sketch_uses_the_tested_logic() -> None:
    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert '#include "rc_input.h"' in sketch
    assert "rcExpire" in sketch[sketch.index("void loop()") :], "loop() clears a stale pulse"
    assert "rcSeen" not in sketch and "micros() - seen" not in sketch, "the old wrapping check is gone"
