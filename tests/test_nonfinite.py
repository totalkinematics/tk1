"""A NaN from the controller, the walking policy or the IMU trips the supervisor by name instead of crashing the loop
or reading as upright (review finding F3)."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from lowlevel import imu as imu_bridge
from lowlevel.control import LEG_JOINTS, Legs
from lowlevel.hardware import BatteryReading, ImuSample
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import Mode, SafeRobot, Supervisor
from spec.robot import CONTROL_RATE_HZ, JOINTS, LEGS, POLICY_RATE_HZ

UPRIGHT = (1.0, 0.0, 0.0, 0.0)
NAN = math.nan


def healthy(now: float = 1.0) -> dict[str, JointState]:
    return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}


def hold() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


def running(now: float = 1.0) -> Supervisor:
    supervisor = Supervisor()
    sample = ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0))
    assert supervisor.reset(now, healthy(now), sample, False, True, BatteryReading(46.0, now)) is None
    return supervisor


def run(supervisor: Supervisor, now: float = 1.0, **changes) -> dict[str, JointCommand]:
    args = dict(
        commands=hold(),
        command_time=now,
        states=healthy(now),
        imu=ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)),
        estop=False,
        balancing=True,
        battery=BatteryReading(46.0, now),
    )
    args.update(changes)
    return supervisor.filter(now, **args)


def is_damping(sent: dict[str, JointCommand]) -> bool:
    return all(c.kp == 0.0 and c.torque == 0.0 and c.kd > 0.0 for c in sent.values())


def test_a_non_finite_command_trips_by_name():
    for field in ("position", "kp", "kd", "velocity", "torque"):
        supervisor = running()
        commands = hold()
        name = JOINTS[0].name
        commands[name] = replace(commands[name], **{field: NAN})
        sent = run(supervisor, commands=commands)
        assert is_damping(sent), field
        assert supervisor.mode == Mode.DAMPING and "non-finite command" in supervisor.reason
        assert all(math.isfinite(v) for c in sent.values() for v in (c.position, c.kp, c.kd, c.velocity, c.torque))


def test_a_nan_or_zero_quaternion_is_not_upright():
    for quaternion in ((NAN, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)):
        supervisor = running()
        sent = run(supervisor, imu=ImuSample(1.0, quaternion, (0.0, 0.0, 0.0)))
        assert is_damping(sent), quaternion
        assert "IMU sample" in supervisor.reason
    supervisor = running()
    assert is_damping(run(supervisor, imu=ImuSample(1.0, UPRIGHT, (NAN, 0.0, 0.0))))


def test_the_imu_is_ignored_on_the_harness():
    supervisor = running()
    sent = run(supervisor, balancing=False, imu=ImuSample(1.0, (NAN, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    assert not is_damping(sent)


def test_the_parser_drops_a_nan_packet_with_a_valid_crc():
    parser = imu_bridge.Parser()
    bad = imu_bridge.encode(imu_bridge.Packet(1, False, True, (NAN, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    good = imu_bridge.encode(imu_bridge.Packet(2, False, True, UPRIGHT, (0.0, 0.0, 0.0)))
    packets = parser.feed(bad + good)
    assert [p.sequence for p in packets] == [2]
    assert parser.dropped == 1


class _NanPolicy:
    def act(self, observation: np.ndarray) -> np.ndarray:
        return np.full(len(LEG_JOINTS), np.nan, dtype=np.float32)


def test_the_policy_rides_out_two_nan_actions_then_trips():
    legs = Legs(_NanPolicy())
    assert legs.begin_walking() is None
    now = 1.0
    fake_hw = SimpleNamespace(body=LEGS, now=lambda: now)
    robot = SafeRobot(fake_hw)  # type: ignore[arg-type]
    supervisor = running(now)
    robot.supervisor = supervisor
    robot.states = healthy(now)
    decimation = round(CONTROL_RATE_HZ / POLICY_RATE_HZ)  # control ticks per policy period
    for action in range(1, Legs.BAD_ACTION_LIMIT + 2):
        for _ in range(decimation):
            robot.imu = ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0))
            commands = legs.walk((0.2, 0.0, 0.0), robot, now)
            now += 1.0 / CONTROL_RATE_HZ
            assert all(math.isfinite(c.position) for c in commands.values())
        tripped = supervisor.mode == Mode.DAMPING
        assert tripped == (action > Legs.BAD_ACTION_LIMIT), action
    assert "policy" in supervisor.reason
