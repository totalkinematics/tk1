"""Neon review 2026-12-02, M2: holes in how the supervisor reads telemetry, stale reports and non-finite numbers.

(1) The five telemetry channels were read in one try: any one raising passed `hot=False` on to the dump-resistor
count, which restarted it, so a hot resistor with a flaky battery read never had motor power cut. Each channel is now
read alone; a failed cutoff read keeps the last reading.
(2) `SafeRobot.reset` woke the actuators, and cleared brownout faults, on a power board report however old. A stand
now refuses on a stale report before anything is sent.
(3) A NaN battery, temperature, velocity or torque compared False against every limit, so it passed the supervisor;
a NaN torque made `allowed_seconds` raise StopIteration before the damping frames went out.
"""

from __future__ import annotations

import math

import pytest

from lowlevel.hardware import BatteryReading, MotorPowerReading
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import LIMITS, Mode, Supervisor, allowed_seconds
from spec.robot import JOINTS
from tests.test_resistor_hot import CUT_AFTER, standing, tick

NAN = math.nan


def test_a_flaky_battery_read_does_not_hold_off_the_hot_resistor_cut(monkeypatch) -> None:
    sim, robot = standing()
    read = sim.battery
    calls = iter(range(10**6))

    def flaky():
        if next(calls) % 2:
            raise OSError("can4: No buffer space available")
        return read()

    monkeypatch.setattr(sim, "battery", flaky)
    sim.resistor_cutoff_open = True
    tick(sim, robot, CUT_AFTER + 10)
    assert robot.supervisor.mode == Mode.DAMPING
    assert sim.power_latched, "the 2 s count must run through a failed read of another channel"


def test_a_failed_cutoff_read_keeps_the_last_reading(monkeypatch) -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    tick(sim, robot)
    read = sim.resistor_hot
    calls = iter(range(10**6))

    def flaky():
        if next(calls) % 3 == 0:
            raise OSError("bridge read failed")
        return read()

    monkeypatch.setattr(sim, "resistor_hot", flaky)
    tick(sim, robot, CUT_AFTER + 10)
    assert sim.power_latched
    monkeypatch.setattr(sim, "resistor_hot", lambda: (_ for _ in ()).throw(OSError("bridge read failed")))
    tick(sim, robot)
    assert "resistor_hot: OSError: bridge read failed" in (robot.telemetry_error or "")
    assert robot.supervisor.reason.startswith("dump resistor hot"), robot.supervisor.reason
    assert robot.reset() is not None


def test_a_stand_on_a_stale_power_board_report_wakes_nothing(monkeypatch) -> None:
    sim, robot = standing()
    tick(sim, robot)
    robot.command(None)
    robot.supervisor.trip("test stop")
    old = sim.now() - LIMITS.battery_timeout - 0.5
    monkeypatch.setattr(sim, "motor_power", lambda: MotorPowerReading(True, old))
    monkeypatch.setattr(sim, "battery", lambda: BatteryReading(48.0, old))
    woken = []
    monkeypatch.setattr(robot._io, "reenable", lambda *a, **k: woken.append(k) or [])
    refused = robot.reset()
    assert refused is not None and "no battery reading" in refused, refused
    assert not woken, "an old report says nothing about motor power now"


def healthy(now: float = 1.0) -> dict[str, JointState]:
    return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}


def running(now: float = 1.0) -> Supervisor:
    supervisor = Supervisor()
    assert supervisor.reset(now, healthy(now), None, False, False, BatteryReading(48.0, now)) is None
    return supervisor


@pytest.mark.parametrize("field", ["position", "velocity", "torque", "temperature"])
def test_a_non_finite_joint_reading_trips_by_name(field: str) -> None:
    supervisor = running()
    states = healthy(1.004)
    name = JOINTS[0].name
    states[name] = JointState(**{**states[name].__dict__, field: NAN})
    commands = {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}
    supervisor.filter(1.004, commands, 1.004, states, None, False, False, BatteryReading(48.0, 1.004))
    assert supervisor.mode == Mode.DAMPING
    assert JOINTS[0].code in supervisor.reason and "not a number" in supervisor.reason


def test_a_non_finite_battery_reading_trips_and_blocks_a_stand() -> None:
    supervisor = running()
    commands = {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}
    supervisor.filter(1.004, commands, 1.004, healthy(1.004), None, False, False, BatteryReading(NAN, 1.004))
    assert supervisor.mode == Mode.DAMPING and "battery" in supervisor.reason
    assert supervisor.blocked(BatteryReading(NAN, 1.004)) is not None


def test_a_non_finite_torque_has_no_overload_allowance_and_does_not_raise() -> None:
    actuator = JOINTS[0].actuator
    assert allowed_seconds(actuator, NAN) == actuator.stall_curve[-1].seconds
    assert allowed_seconds(actuator, math.inf) == actuator.stall_curve[-1].seconds
