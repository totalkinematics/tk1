"""The supervisor's rules, each exercised without a robot, then once more on the simulated one."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from lowlevel.hardware import ImuSample
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor, allowed_seconds
from sim.world import SimRobot
from spec.actuators import RS03
from spec.robot import JOINT_BY_NAME, JOINTS

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def healthy(now: float = 1.0) -> dict[str, JointState]:
    return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}


def hold() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


def running(now: float = 1.0) -> Supervisor:
    supervisor = Supervisor()
    assert supervisor.reset(now, healthy(now), ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)), False, True) is None
    return supervisor


def run(supervisor: Supervisor, now: float = 1.0, **changes) -> dict[str, JointCommand]:
    args = dict(
        commands=hold(),
        command_time=now,
        states=healthy(now),
        imu=ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)),
        estop=False,
        balancing=True,
    )
    args.update(changes)
    return supervisor.filter(now, **args)


def is_damping(sent: dict[str, JointCommand]) -> bool:
    return all(c.kp == 0.0 and c.torque == 0.0 and c.kd > 0.0 for c in sent.values())


def test_starts_damped_and_passes_commands_once_reset() -> None:
    fresh = Supervisor()
    assert is_damping(run(fresh))
    sent = run(running())
    assert sent["left_knee"].kp == JOINT_BY_NAME["left_knee"].kp
    assert sent["left_knee"].position == pytest.approx(JOINT_BY_NAME["left_knee"].default)


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({"estop": True}, "emergency stop"),
        ({"command_time": 1.0 - LIMITS.command_timeout - 0.01}, "no command"),
        ({"imu": None}, "IMU"),
        ({"imu": ImuSample(1.0 - LIMITS.imu_timeout - 0.01, UPRIGHT, (0, 0, 0))}, "IMU"),
        ({"imu": ImuSample(1.0, (math.cos(0.45), math.sin(0.45), 0.0, 0.0), (0, 0, 0))}, "tilted"),
    ],
)
def test_trips_to_damping(changes: dict, word: str) -> None:
    supervisor = running()
    assert is_damping(run(supervisor, **changes))
    assert supervisor.mode == Mode.DAMPING and word in supervisor.reason


@pytest.mark.parametrize(
    ("field", "value", "word"),
    [
        ("time", 1.0 - LIMITS.feedback_timeout - 0.01, "no feedback"),
        ("faults", ("overtemperature",), "actuator fault"),
        ("enabled", False, "not enabled"),
        ("temperature", LIMITS.temperature_trip + 1.0, " C"),
        ("position", JOINT_BY_NAME["left_knee"].upper + LIMITS.overtravel + 0.05, "outside its range"),
        ("velocity", RS03.no_load_speed, "rad/s"),
    ],
)
def test_one_bad_joint_trips_everything(field: str, value, word: str) -> None:
    supervisor = running()
    states = healthy()
    states["left_knee"] = replace(states["left_knee"], **{field: value})
    assert is_damping(run(supervisor, states=states))
    assert "LL4" in supervisor.reason and word in supervisor.reason


def test_trip_latches_until_reset_and_reset_refuses_while_unhealthy() -> None:
    supervisor = running()
    run(supervisor, estop=True)
    assert is_damping(run(supervisor)), "a trip must not clear by itself when the cause goes away"
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    assert "emergency stop" in (supervisor.reset(1.0, healthy(), imu, True, True) or "")
    assert supervisor.reset(1.0, healthy(), imu, False, True) is None
    assert not is_damping(run(supervisor))


def test_low_battery_blocks_standing_and_a_flat_battery_trips() -> None:
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    fresh = Supervisor()
    assert "battery" in (
        fresh.reset(1.0, healthy(), imu, False, True, battery=LIMITS.battery_low - 0.1) or ""
    )
    supervisor = running()
    assert not is_damping(run(supervisor, battery=LIMITS.battery_low - 0.5)), (
        "a low pack still finishes the current motion"
    )
    assert is_damping(run(supervisor, battery=LIMITS.battery_trip - 0.1))
    assert "battery" in supervisor.reason


def test_tilt_is_ignored_on_the_harness() -> None:
    supervisor = running()
    tipped = ImuSample(1.0, (math.cos(0.6), math.sin(0.6), 0.0, 0.0), (0, 0, 0))
    assert not is_damping(run(supervisor, imu=tipped, balancing=False))


def test_commands_are_clamped_to_range_gain_and_torque() -> None:
    supervisor = running()
    knee = JOINT_BY_NAME["left_knee"]
    wild = hold() | {"left_knee": JointCommand(position=9.0, kp=1e6, kd=1e6, velocity=1e3, torque=1e3)}
    sent = run(supervisor, commands=wild)["left_knee"]
    assert sent.kp == pytest.approx(min(knee.kp * LIMITS.gain_headroom, knee.actuator.can.kp))
    assert sent.kd == pytest.approx(min(knee.kd * LIMITS.gain_headroom, knee.actuator.can.kd))
    assert sent.torque == pytest.approx(knee.torque_limit)
    assert sent.kp * abs(sent.position - knee.default) <= knee.torque_limit + 1e-9
    assert abs(sent.velocity) <= knee.actuator.no_load_speed
    far = hold() | {"left_knee": JointCommand(position=9.0, kp=1.0, kd=0.1)}
    assert run(supervisor, commands=far)["left_knee"].position == pytest.approx(
        knee.upper - LIMITS.position_margin
    )


def test_missing_joint_command_is_damped_not_dropped() -> None:
    supervisor = running()
    partial = {name: command for name, command in hold().items() if name != "left_knee"}
    sent = run(supervisor, commands=partial)
    assert sent["left_knee"].kp == 0.0 and sent["left_knee"].kd > 0.0
    assert sent["right_knee"].kp > 0.0


def test_allowed_seconds_follows_the_vendor_curve() -> None:
    assert math.isinf(allowed_seconds(RS03, RS03.stall_torque))
    assert allowed_seconds(RS03, 20.0) == pytest.approx(190.0)
    assert allowed_seconds(RS03, 60.0) == pytest.approx(1.0)
    assert allowed_seconds(RS03, 99.0) == pytest.approx(1.0)
    assert 25.0 < allowed_seconds(RS03, 25.0) < 190.0
    assert allowed_seconds(RS03, 15.0) > 190.0


def test_sustained_overload_trips_and_recovers_by_cooling() -> None:
    supervisor = running()
    states = healthy()
    for step in range(1, 4000):
        now = 1.0 + step * 0.05
        states = healthy(now)
        states["left_knee"] = replace(states["left_knee"], torque=30.0)
        run(supervisor, now=now, states=states)
        if supervisor.mode == Mode.DAMPING:
            break
    held = now - 1.0
    assert "overload" in supervisor.reason
    assert held == pytest.approx(LIMITS.overload_trip * 25.0, rel=0.1), "30 N·m is allowed 25 s at standstill"
    for step in range(1, 4000):
        cool = now + step * 0.05
        run(supervisor, now=cool, states=healthy(cool))
    assert supervisor.overload["left_knee"] < 0.1


def test_simulated_robot_drops_to_damping_when_a_bus_is_unplugged() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    for _ in range(20):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    assert robot.supervisor.mode == Mode.RUNNING
    sim.buses[1].connected = False
    for _ in range(40):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    assert robot.supervisor.mode == Mode.DAMPING and "no feedback" in robot.supervisor.reason
    assert sim.actuators["left_knee"].mode.name == "RESET", (
        "the unplugged actuators' own watchdog must also fire"
    )
    assert sim.actuators["right_knee"].command.kp == 0.0


def test_simulated_estop_latches() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.estop = True
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    assert is_damping(robot.command(hold()))
    sim.estop = False
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    assert is_damping(robot.command(hold()))
    assert robot.reset() is None
    assert not is_damping(robot.command(hold()))
