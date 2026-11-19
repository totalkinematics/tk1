"""The top module works with any lower module, and the robot finds out which one it has."""

from __future__ import annotations

import pytest

from lowlevel.bus import LocalBus
from lowlevel.client import SteppingLink
from lowlevel.control import Behaviour, ControlLoop
from lowlevel.daemon import Daemon
from lowlevel.robot import detect_body
from lowlevel.safety import Mode
from sim.actuator import SimActuator
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, DIMENSIONS, LEGS, STAND, Joint


def _buses(joints: tuple[Joint, ...]) -> dict[int, LocalBus]:
    nodes: dict[int, list[SimActuator]] = {bus: [] for bus in (1, 2, 3, 4)}
    for joint in joints:
        nodes[joint.can_bus].append(SimActuator(joint.can_id, joint.actuator))
    return {bus: LocalBus(members) for bus, members in nodes.items()}


def _no_wait(_seconds: float) -> None:
    return None


def test_the_answering_actuators_name_the_lower_module() -> None:
    assert detect_body(_buses(LEGS.joints), _no_wait) == LEGS
    assert detect_body(_buses(ARM_JOINTS), _no_wait) == STAND


def test_a_partly_answering_module_is_a_wiring_fault() -> None:
    without_left_knee = tuple(j for j in LEGS.joints if j.code != "LL4")
    with pytest.raises(RuntimeError, match="LL4"):
        detect_body(_buses(without_left_knee), _no_wait)


def test_the_waist_plane_in_the_spec_is_the_pelvis_plate_top_in_the_cad() -> None:
    from cad import leg

    assert leg.YAW_MOUNT_Z == pytest.approx(DIMENSIONS.waist * 1000.0)


@pytest.mark.slow
def test_on_the_stand_the_arms_work_and_the_robot_refuses_to_move() -> None:
    sim = SimRobot(body=STAND)
    loop = ControlLoop(sim, balancing=False)
    loop.start()
    assert loop.stand() is None
    reach = {"left_shoulder_pitch": -0.8, "left_elbow": -1.2}
    loop.targets.arms.update(reach)
    loop.run(3.0)
    assert loop.robot.supervisor.mode == Mode.RUNNING, loop.robot.supervisor.reason
    for name, angle in reach.items():
        assert sim.joint_angle(name) == pytest.approx(angle, abs=0.02)
    assert loop.walk() == "the robot is on its stand and cannot move"
    assert loop.behaviour == Behaviour.STAND


@pytest.mark.slow
def test_claude_is_told_the_robot_cannot_walk_on_its_stand() -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    status = robot.status()
    assert status["body"] == "stand"
    assert status["max_speed"] == [0.0, 0.0, 0.0]
    assert robot.stand().ok
    outcome = robot.walk_to(0.5)
    assert not outcome.ok
    assert "cannot move" in outcome.detail
    daemon.stop()


@pytest.mark.slow
def test_get_status_says_which_lower_module_is_fitted(monkeypatch, tmp_path) -> None:  # R3-SN-12
    import asyncio
    import json

    from mcp_server import server

    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    monkeypatch.setattr(server, "_robot", Robot(SteppingLink(daemon)))
    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")
    try:
        summary = json.loads(getattr(server.get_status, "fn", server.get_status)())
    finally:
        daemon.stop()
    assert summary["body"] == "stand", "the server's instructions say get_status names the module"
    for key in ("battery_volts", "payload", "held", "wiring_fault", "servo_faults"):
        assert key in summary, f"get_status drops {key}"
    tools = {tool.name: tool for tool in asyncio.run(server.server.list_tools())}
    assert "module" in tools["get_status"].description
