"""Fixes from Fable round 3, skills, MCP and servos (reports/fable-r3/software.md, sensing.md)."""

from __future__ import annotations

import pytest

from lowlevel.control import SERVO_SPEED
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, STAND


def _recording(sim: SimRobot) -> list[tuple[str, float]]:
    sent: list[tuple[str, float]] = []
    original = SimRobot.set_servo.__get__(sim)

    def record(name: str, angle: float) -> None:
        sent.append((name, angle))
        original(name, angle)

    sim.set_servo = record
    return sent


@pytest.mark.slow
def test_the_first_servo_command_after_a_clean_start_is_slewed():  # R3-SW-7
    sim = SimRobot(body=STAND)
    sent = _recording(sim)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(10)
        start = sim.servo_angles()["neck_pan"]
        sent.clear()
        assert daemon.call("set_servos", {"angles": {"neck_pan": 1.0}})["ok"]
        daemon.step(3)
        pans = [angle for name, angle in sent if name == "neck_pan"]
        step = SERVO_SPEED / CONTROL_RATE_HZ
        assert len(pans) == 3, pans
        assert pans[0] == pytest.approx(start + step, abs=1e-4), (
            "the first goal starts from the measured angle, not at the target"
        )
        assert [b - a for a, b in zip(pans, pans[1:])] == pytest.approx([step, step], abs=1e-9)
    finally:
        daemon.stop()


@pytest.mark.slow
def test_a_servo_with_no_reading_and_no_earlier_goal_is_not_sent():  # R3-SW-7
    sim = SimRobot(body=STAND)
    sent = _recording(sim)
    sim.servo_angles = lambda: {}  # the servo driver has read nothing yet
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("set_servos", {"angles": {"neck_pan": 1.0}})["ok"]
        daemon.step(3)
        assert [name for name, _ in sent] == [], "a guessed start would swing it at full speed"
    finally:
        daemon.stop()
