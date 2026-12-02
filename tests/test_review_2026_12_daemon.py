"""The daemon, supervisor and control loop fixes from the 2026-12-01 review (TKS-5, TKC-1, TKS-6, TKS-1, TKC-4, TKC-6,
TKC-8, TKC-10)."""

from __future__ import annotations

import inspect
import io
from pathlib import Path

import pytest

from lowlevel import client
from lowlevel import daemon as daemon_module
from lowlevel.client import DirectLink
from lowlevel.control import Behaviour
from lowlevel.daemon import WALK_NOT_ARMED, Daemon, Server
from lowlevel.safety import LIMITS, Mode, arm_lag_limit
from sim.world import SimRobot
from spec.robot import LEGS

REPO = Path(__file__).resolve().parent.parent
HOIST = "walking on legs needs an operator to arm it at the robot, with the robot in the hoist"
"""The start of the refusal: the MCP server's tool text and the skills read it."""


def _legs(walk_arming: bool) -> Daemon:
    daemon = Daemon(SimRobot(body=LEGS), policy=None, walk_arming=walk_arming)
    daemon.start(threaded=False)
    daemon.step(2)
    return daemon


def test_walking_on_the_robots_legs_needs_a_live_operator_arming() -> None:  # TKS-5
    assert WALK_NOT_ARMED.startswith(HOIST)
    daemon = _legs(walk_arming=True)
    try:
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_armed_until"] is None
        assert not daemon.call("arm_walk", {"minutes": LIMITS.walk_arm_max_minutes + 1})["ok"]
        armed = daemon.call("arm_walk", {})
        assert armed["ok"] and armed["walk_armed_until"] == daemon.hardware.now() + 60.0 * LIMITS.walk_arm_minutes
        assert daemon.call("status", {})["walk_armed_until"] == armed["walk_armed_until"]
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED, "armed, the walk goes on to the loop's own rules"
        daemon.walk_armed_until = daemon.hardware.now() + 0.006
        daemon.step(2)
        daemon.loop.behaviour = Behaviour.WALK  # a walk under way when the arming runs out stops taking velocities
        assert daemon.call("set_velocity", {"turn": 0.3})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_armed_until"] is None
        daemon.loop.behaviour = Behaviour.STAND
        assert daemon.call("arm_walk", {"minutes": 5})["ok"]
        assert daemon.call("arm_walk", {"minutes": 0}) == {"ok": True, "reason": "", "walk_armed_until": None}
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
    finally:
        daemon.stop()


def test_the_simulator_walks_without_an_arming_and_only_the_real_robot_is_gated() -> None:  # TKS-5
    daemon = _legs(walk_arming=False)
    try:
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED
    finally:
        daemon.stop()
    assert "walk_arming=bool(args.real)" in inspect.getsource(daemon_module.main)


def test_the_operator_arms_from_the_client_and_no_model_can() -> None:  # TKS-5
    assert client.build_parser().parse_args(["arm-walk"]).minutes == LIMITS.walk_arm_minutes
    daemon = _legs(walk_arming=True)
    try:
        out = io.StringIO()
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "30"])
        assert client._run(DirectLink(daemon), args, out) == 0 and "armed for 30 min" in out.getvalue()
        assert daemon.call("status", {})["walk_armed_until"] is not None
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "600"])
        assert client._run(DirectLink(daemon), args, io.StringIO()) == 1
    finally:
        daemon.stop()
    for path in (REPO / "mcp_server").glob("*.py"):
        assert "arm_walk" not in path.read_text(), f"{path.name} must not let a model arm walking"
    server = Server(None, port=0)
    try:
        assert server.server_address[0] == daemon_module.HOST == "127.0.0.1", "the RPC answers on localhost only"
    finally:
        server.server_close()


def _arm_lagging(supervisor, start: float, seconds: float, lag: float, velocity: float = 0.0, name="left_shoulder_pitch"):
    from dataclasses import replace

    from lowlevel.robot import JointCommand
    from spec.robot import JOINT_BY_NAME
    from tests.test_safety import healthy, hold, run

    joint = JOINT_BY_NAME[name]
    now = start
    while now < start + seconds and supervisor.mode == Mode.RUNNING:
        commands = hold()
        commands[name] = JointCommand(joint.default + lag, joint.kp, joint.kd)
        states = healthy(now)
        states[name] = replace(states[name], velocity=velocity)
        run(supervisor, now, commands=commands, command_time=now, states=states)
        now += 0.004
    return now - start


def test_an_arm_joint_held_back_from_its_command_trips_after_half_a_second() -> None:  # TKC-1
    from spec.robot import JOINT_BY_NAME
    from tests.test_safety import running

    share = arm_lag_limit(JOINT_BY_NAME["left_shoulder_pitch"])
    assert share == pytest.approx(0.15)
    supervisor = running()
    assert _arm_lagging(supervisor, 1.0, 0.6, lag=0.3) == pytest.approx(LIMITS.arm_stall_seconds, abs=0.01)
    assert supervisor.mode == Mode.DAMPING and "blocked" in supervisor.reason
    for kept_running in (
        dict(lag=share * 0.9),  # trailing inside the share, as tracking at ARM_SPEED does
        dict(lag=0.3, velocity=1.0),  # far behind but on its way
        dict(lag=0.5, name="left_knee"),  # the legs keep the rules the policy was trained with
    ):
        supervisor = running()
        _arm_lagging(supervisor, 1.0, 2.0, **kept_running)
        assert supervisor.mode == Mode.RUNNING, (kept_running, supervisor.reason)


def test_an_arm_joint_faster_than_three_times_arm_speed_trips() -> None:  # TKC-1
    from lowlevel.control import ARM_SPEED
    from tests.test_safety import running

    assert LIMITS.arm_speed_trip == pytest.approx(3 * ARM_SPEED)
    supervisor = running()
    _arm_lagging(supervisor, 1.0, 0.01, lag=0.0, velocity=LIMITS.arm_speed_trip + 0.1)
    assert supervisor.mode == Mode.DAMPING and "rad/s" in supervisor.reason
    supervisor = running()
    _arm_lagging(supervisor, 1.0, 0.01, lag=0.0, velocity=LIMITS.arm_speed_trip + 0.1, name="left_knee")
    assert supervisor.mode == Mode.RUNNING


def test_a_blocked_arm_on_the_simulated_robot_trips_and_its_target_waits_for_it() -> None:  # TKC-1
    from lowlevel.control import ARM_SPEED, ControlLoop
    from spec.robot import JOINT_BY_NAME, STAND

    sim = SimRobot(body=STAND)
    loop = ControlLoop(sim, balancing=False)
    loop.start()
    assert loop.stand() is None
    loop.run(0.2)
    name = "left_shoulder_pitch"
    joint = sim.model.joint(name)
    dof, adr = joint.dofadr[0], joint.qposadr[0]
    block = float(sim.data.qpos[adr])
    loop.targets.arms[name] = JOINT_BY_NAME[name].default - 0.8
    seconds = 0.0
    while loop.robot.supervisor.mode == Mode.RUNNING and seconds < 3.0:
        # a foam block: a stiff spring holds the joint where the move began
        sim.data.qfrc_applied[dof] = -300.0 * (sim.data.qpos[adr] - block) - 5.0 * sim.data.qvel[dof]
        lag = abs(loop._arm_now[name] - loop.robot.states[name].position)
        assert lag <= arm_lag_limit(JOINT_BY_NAME[name]) + 2 * ARM_SPEED * loop.dt, "the target ran on past the block"
        loop.tick()
        seconds += loop.dt
    assert "blocked" in loop.robot.supervisor.reason and seconds < 1.0, (seconds, loop.robot.supervisor.reason)


def test_the_position_term_and_the_feed_forward_together_stay_inside_the_torque_limit() -> None:  # TKC-6
    from lowlevel.robot import JointCommand, JointState
    from lowlevel.safety import Supervisor
    from spec.robot import JOINT_BY_NAME

    supervisor = Supervisor()
    for name in ("left_shoulder_pitch", "left_elbow", "left_knee"):
        joint = JOINT_BY_NAME[name]
        q = (joint.lower + joint.upper) / 2
        state = JointState(q, 0.0, 0.0, 30.0, True, (), 1.0)
        for ahead, torque in ((1.0, 99.0), (-1.0, -99.0), (1.0, -99.0), (0.01, 0.5 * joint.torque_limit)):
            sent = supervisor._clamp(joint, JointCommand(q + ahead, joint.kp, joint.kd, 0.0, torque), state)
            total = sent.kp * (sent.position - q) + sent.torque
            assert abs(total) <= joint.torque_limit + 1e-9, (name, ahead, torque, total)
        small = supervisor._clamp(joint, JointCommand(q + 0.01, joint.kp, joint.kd, 0.0, 1.0), state)
        assert small.position == pytest.approx(q + 0.01), "a command inside the limit is not touched"
