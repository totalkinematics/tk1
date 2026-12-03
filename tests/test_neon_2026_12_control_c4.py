"""Neon re-check 2026-12-02, tk1-control-4.

R4-1: can_timeout_ticks(0) gave 0, the watchdog off, to any caller. Tested in test_neon_2026_12_control_minors.
R4-2: set_held and the drop watch's first read took a jaw closed past its target as holding.
R4-3: rpc_stop and _latch sent the damping straight after a period's frames, past a ten-frame queue.
R4-4: one mlockall with MCL_ONFAULT left mapped pages cold. Tested in test_neon_2026_12_control_m4.
R4-5: a servo's error outlived a bus that went down and came back with it silent.
R4-6: the RC input's rise was never forgotten, so a fall a whole wrap later read as a run pulse.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import GRIP_REACHED
from skills.robot import Robot
from tests.test_bridge_rc import FIRMWARE, _compiler
from tests.test_neon_2026_12_control_m6 import HalfDuplex, _bus, _until
from tests.test_neon_2026_12_control_m11 import CLOSED, _reads, _watch, daemon  # noqa: F401
from tests.test_neon_2026_12_control_minors import _legs_on_shallow_buses


def test_a_jaw_closed_past_its_target_is_not_recorded_as_holding(daemon) -> None:  # noqa: F811
    _reads(daemon, lambda: {"left_gripper": CLOSED - 2 * GRIP_REACHED})
    reply = daemon.call("set_held", {"side": "left", "width": 0.04})
    assert not reply["ok"] and "holds nothing" in reply["reason"], reply
    assert daemon.loop.targets.held == {}


def test_a_first_read_past_the_target_is_watched_as_empty(daemon) -> None:  # noqa: F811
    _reads(daemon, dict)
    assert daemon.call("set_held", {"side": "left", "width": 0.04})["ok"]
    _reads(daemon, lambda: {"left_gripper": CLOSED - 2 * GRIP_REACHED})
    _watch(daemon)
    assert daemon.call("status", {})["dropped"] == ["left"]


@pytest.mark.slow
def test_an_rpc_stop_never_outruns_a_ten_frame_queue() -> None:
    sim, legs, shallow = _legs_on_shallow_buses()
    try:
        assert Robot(SteppingLink(legs)).stand().ok
        legs.step(1)  # a period's frames have just gone out
        legs.rpc_stop()
        assert {i: b.refused for i, b in shallow.items()} == dict.fromkeys(shallow, 0), "damping frames refused"
    finally:
        legs.stop()



def test_a_servo_error_does_not_outlive_its_bus(monkeypatch) -> None:
    first, silent = HalfDuplex(1, 3, errors={3: 0x20}), HalfDuplex(1)
    bus = _bus(monkeypatch, first, silent)
    try:
        assert _until(lambda: "left_gripper" in bus.errors)
        first.close()  # unplugged; it comes back with the gripper silent
        assert _until(lambda: "left_gripper" not in bus.errors, 2.0), bus.errors
    finally:
        bus.close()


STUCK = r"""
#include <stdio.h>
#include "rc_input.h"

static RcInput rc;

int main(void) {
  uint32_t t = 1000u;
  rcEdge(&rc, true, t); /* the input goes high and stays there */
  for (uint64_t i = 0; i <= 0x100000000ull; i += 1000u) rcExpire(&rc, (uint32_t)(t + i)); /* loop() every ms */
  uint32_t fall = t + 1900u; /* a whole wrap later, 1.9 ms past the wrapped rise */
  rcEdge(&rc, false, fall);
  rcExpire(&rc, fall);
  printf("%d\n", rcRunning(&rc, fall));
  return 0;
}
"""


def test_an_input_stuck_high_for_a_wrap_never_reads_run(tmp_path: Path) -> None:
    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler on this machine")
    source, program = tmp_path / "stuck.c", tmp_path / "stuck"
    source.write_text(STUCK)
    built = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", "-I", str(FIRMWARE), str(source), "-o", str(program)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    output = subprocess.run([str(program)], capture_output=True, text=True, timeout=120, check=True).stdout
    assert output.strip() == "0", "a fall a wrap after its rise read as a run pulse"
