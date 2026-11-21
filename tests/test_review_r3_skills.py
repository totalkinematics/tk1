"""Fixes from Fable round 3, skills, MCP and servos (reports/fable-r3/software.md, sensing.md)."""

from __future__ import annotations

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import SERVO_SPEED
from lowlevel.daemon import Daemon
from sim.model import Prop
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import Robot
from spec.robot import CONTROL_RATE_HZ, STAND, WHEELS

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
        assert [b - a for a, b in zip(pans, pans[1:], strict=False)] == pytest.approx([step, step], abs=1e-9)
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


BOTTLE_CENTRE = TABLE_TOP + 0.05
BOTTLE_AT = (0.25, 0.13, BOTTLE_CENTRE - STAND.base_height)


def _bottle() -> Prop:
    return Prop("item", "cylinder", (0.02, 0.05), (0.25, 0.13, BOTTLE_CENTRE), 0.15)


@pytest.mark.slow
def test_what_a_hand_holds_survives_a_new_skills_process():  # R3-SW-6
    _, daemon, robot = _table_scene(_bottle())
    try:
        assert robot.stand().ok
        picked = robot.pick(*BOTTLE_AT, width=0.04)
        assert picked.ok, picked.detail
        assert daemon.call("status", {})["held"] == {"left": pytest.approx(0.04)}
        restarted = Robot(SteppingLink(daemon))  # the MCP server restarts whenever its SSH session drops
        placed = restarted.place(0.24, 0.04, BOTTLE_AT[2])
        assert placed.ok, placed.detail
        status = daemon.call("status", {})
        assert status["held"] == {} and status["payload"] == {}
    finally:
        daemon.stop()


@pytest.mark.slow
def test_a_pick_stopped_after_the_close_is_remembered_and_can_be_released():  # R3-SW-6
    from skills.robot import GRIP_OPEN

    _, daemon, robot = _table_scene(_bottle())
    original = robot._move_arm

    def stop_once_closed(side, angles, seconds=2.0):
        if daemon.loop.targets.servos.get("left_gripper", GRIP_OPEN) < GRIP_OPEN - 0.1:
            daemon.call("stop", {})  # the jaws are on the object: a stop, a trip or a cancel lands here
        original(side, angles, seconds)

    robot._move_arm = stop_once_closed
    try:
        assert robot.stand().ok
        outcome = robot.pick(*BOTTLE_AT, width=0.04)
        assert not outcome.ok, outcome.detail
        assert daemon.call("status", {})["held"] == {"left": pytest.approx(0.04)}, "the closed hand is remembered"
        robot._move_arm = original
        assert robot.stand().ok
        again = robot.pick(*BOTTLE_AT, width=0.04)
        assert not again.ok and "already holds" in again.detail, "a new pick must not open the hand and drop it"
        daemon.loop.targets.payload["left"] = 0.15  # as a weighed pick leaves it
        released = robot.release("left")
        assert released.ok, released.detail
        status = daemon.call("status", {})
        assert status["held"] == {} and status["payload"] == {}, "no feed-forward for an object it no longer holds"
        assert daemon.loop.targets.servos["left_gripper"] == pytest.approx(GRIP_OPEN)
        assert not robot.release("middle").ok
    finally:
        daemon.stop()


def test_release_is_a_tool_the_model_can_call():  # R3-SW-6
    import asyncio

    from mcp_server import server

    tools = {tool.name: tool for tool in asyncio.run(server.server.list_tools())}
    assert "release" in tools
    assert "hand" in tools["release"].input_schema["properties"]


class _FrozenPhone:
    """A phone whose ARKit session stopped: every pose is the one it had when the walk began, 'tracking normal'."""

    def __init__(self, link) -> None:
        self._pose = SimPhone(link).pose()

    def pose(self):
        return self._pose

    def depth(self):
        raise RuntimeError("no depth")


@pytest.mark.slow
def test_a_frozen_phone_pose_cannot_stretch_a_walk():  # R3-SN-7, the report's check
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, phone=_FrozenPhone(link))
    try:
        assert robot.stand().ok
        start = sim.base_position()[:2].copy()
        outcome = robot.walk_to(2.0)
        moved = float(np.linalg.norm(sim.base_position()[:2] - start))
        assert not outcome.ok, outcome.detail
        assert moved < 2.5, f"a 2 m call drove {moved:.1f} m on a frozen pose"
    finally:
        daemon.stop()
