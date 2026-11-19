"""Fixes from Fable round 3, skills, MCP and servos (reports/fable-r3/software.md, sensing.md)."""

from __future__ import annotations

import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import SERVO_SPEED
from lowlevel.daemon import Daemon
from sim.model import Prop
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import CONTROL_RATE_HZ, STAND

TABLE_TOP = 0.55


def _table_scene(*items: Prop) -> tuple[SimRobot, Daemon, Robot]:
    table = Prop("table", "box", (0.2, 0.35, TABLE_TOP / 2), (0.35, 0.0, TABLE_TOP / 2), 20.0, fixed=True)
    sim = SimRobot(body=STAND, props=(table, *items))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    return sim, daemon, Robot(SteppingLink(daemon))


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


@pytest.mark.slow
def test_a_gripper_that_never_moves_does_not_count_as_holding():  # R3-SW-5, the report's e3.py as a test
    sim, daemon, robot = _table_scene()
    stuck = 0.6  # resting open and ignoring every goal: limp after the EEPROM check, or a dead servo
    sim.data.qpos[sim.model.joint("left_gripper").qposadr[0]] = stuck
    sim.data.ctrl[sim.model.actuator("left_gripper").id] = stuck
    original = SimRobot.set_servo.__get__(sim)
    sim.set_servo = lambda name, angle: None if name == "left_gripper" else original(name, angle)
    try:
        assert robot.stand().ok
        outcome = robot.pick(0.25, 0.13, TABLE_TOP + 0.05 - STAND.base_height, width=0.04)
        assert not outcome.ok, outcome.detail
        assert "did not close" in outcome.detail, outcome.detail
        assert daemon.loop.targets.payload == {}, "nothing was weighed into the arm's feed-forward"
    finally:
        daemon.stop()


@pytest.mark.slow
def test_a_limp_gripper_is_in_status_and_refused_by_name():  # R3-SW-5
    sim = SimRobot(body=STAND)
    reason = "servo 3: address 16 did not read back 500"
    sim.limp_servos = {"left_gripper": reason}
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("status", {})["servo_faults"] == {"left_gripper": reason}
        refused = daemon.call("set_servos", {"angles": {"left_gripper": 1.2}})
        assert not refused["ok"] and "left_gripper" in refused["reason"] and reason in refused["reason"]
        assert daemon.loop.targets.servos == {}, "a refused call changes no target"
        assert daemon.call("set_servos", {"angles": {"neck_pan": 0.2}})["ok"], "the other servos still work"
    finally:
        daemon.stop()
