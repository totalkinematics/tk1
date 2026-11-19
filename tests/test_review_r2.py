"""Fixes from Fable round 2 (reports/fable-r2/software.md)."""

from __future__ import annotations

import pytest

from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import STAND


@pytest.mark.slow
def test_a_stop_active_at_boot_freezes_only_servos_with_a_real_reading():  # R2-3
    sim = SimRobot(body=STAND)
    sim.estop = True  # button in, or transmitter off, at power-up
    readable = {"neck_pan": 0.4}
    sim.servo_angles = lambda: dict(readable)  # the servo driver has read only the neck pan so far
    sent: list[tuple[str, float]] = []
    original = SimRobot.set_servo.__get__(sim)

    def record(name: str, angle: float) -> None:
        sent.append((name, angle))
        original(name, angle)

    sim.set_servo = record
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        assert sent == [("neck_pan", 0.4)], "no goal for a servo that has not been read"
        assert not daemon.loop._servos_frozen
        readable.update({"neck_tilt": 0.5, "left_gripper": 1.2, "right_gripper": 0.9})
        daemon.step(5)
        assert sorted(sent[1:]) == [("left_gripper", 1.2), ("neck_tilt", 0.5), ("right_gripper", 0.9)]
        assert [name for name, _ in sent].count("neck_pan") == 1, "a frozen servo is not sent again"
        assert daemon.loop._servos_frozen
        assert daemon.loop.targets.servos == {
            "neck_pan": 0.4, "neck_tilt": 0.5, "left_gripper": 1.2, "right_gripper": 0.9
        }
    finally:
        daemon.stop()
