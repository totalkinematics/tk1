"""A low-battery trip switches motor power off at the power board a minute later and says to pull the key (Fable R2
PWR-07). Damping alone leaves the pack draining towards the board's own 20 V cutoff.

The cut latches until a charged pack is seen (Fable R3 R3-SW-8, R3-PW-2): a pack rebounds above the trip as soon as
damping removes the load, and a power-clear on a flat pack would otherwise put its load back for good."""

from __future__ import annotations

from dataclasses import replace

import pytest

from lowlevel import powerboard as pb
from lowlevel.hardware import BatteryReading, MotorPowerReading
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
from sim.world import SimRobot

LOW = LIMITS.battery_trip - 0.5
REBOUND = LOW + 1.3
"""What a tripped pack reads seconds after damping removes the load: above the trip, under the standing limit."""
CHARGED = LIMITS.battery_low + 0.1


def test_the_cut_waits_for_the_trip_to_hold_and_fires_once() -> None:
    supervisor = Supervisor()
    hold = LIMITS.battery_cut_after
    assert not supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0), voltage_untrusted=False)
    assert not supervisor.battery_cut_due(hold - 0.1, BatteryReading(LOW, hold - 0.1), voltage_untrusted=False)
    assert supervisor.battery_cut_due(hold, BatteryReading(LOW, hold), voltage_untrusted=False)
    assert "XT90-S key" in supervisor.reason and supervisor.tripped
    assert not supervisor.battery_cut_due(hold + 1.0, BatteryReading(LOW, hold + 1.0), voltage_untrusted=False), (
        "one cut, not one per tick"
    )


def test_a_rebound_does_not_restart_the_count() -> None:
    """R3-PW-2. The old rule restarted the count at any reading above the trip, so the cut never came."""
    supervisor = Supervisor()
    hold = LIMITS.battery_cut_after
    assert REBOUND > LIMITS.battery_trip
    supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0), voltage_untrusted=False)
    assert not supervisor.battery_cut_due(hold / 2, BatteryReading(REBOUND, hold / 2), voltage_untrusted=False)
    assert supervisor.battery_cut_due(hold, BatteryReading(REBOUND, hold), voltage_untrusted=False), (
        "the count ran through the rebound"
    )
    assert "XT90-S key" in supervisor.reason


def test_only_a_charged_pack_ends_the_count_and_a_stale_reading_proves_nothing() -> None:
    supervisor = Supervisor()
    hold = LIMITS.battery_cut_after
    supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0), voltage_untrusted=False)
    supervisor.battery_cut_due(hold / 2, BatteryReading(CHARGED, hold / 2), voltage_untrusted=False)
    assert not supervisor.battery_cut_due(hold, BatteryReading(LOW, hold), voltage_untrusted=False), (
        "the count began again at the charged pack"
    )
    stale = BatteryReading(LOW, 3 * hold - LIMITS.battery_timeout - 1.0)
    assert not supervisor.battery_cut_due(3 * hold, stale, voltage_untrusted=False), "a stale reading proves nothing"
    assert supervisor.battery_cut is None


def test_the_cut_stays_latched_until_a_charged_pack_and_is_sent_again_if_motor_power_returns() -> None:
    """R3-SW-8. A power-clear, or a lost frame, leaves motor power on a flat pack: the cut goes out again."""
    supervisor = Supervisor()
    hold, retry = LIMITS.battery_cut_after, LIMITS.battery_cut_retry
    supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0), MotorPowerReading(True, 0.0), voltage_untrusted=False)
    assert supervisor.battery_cut_due(
        hold, BatteryReading(LOW, hold), MotorPowerReading(True, hold), voltage_untrusted=False
    )
    off = hold + 1.0
    assert not supervisor.battery_cut_due(
        off, BatteryReading(REBOUND, off), MotorPowerReading(False, off), voltage_untrusted=False
    )
    on = hold + 100.0
    assert supervisor.battery_cut_due(
        on, BatteryReading(REBOUND, on), MotorPowerReading(True, on), voltage_untrusted=False
    )
    soon = on + retry / 2
    assert not supervisor.battery_cut_due(
        soon, BatteryReading(REBOUND, soon), MotorPowerReading(True, soon), voltage_untrusted=False
    )
    later = on + retry
    assert supervisor.battery_cut_due(
        later, BatteryReading(REBOUND, later), MotorPowerReading(True, later), voltage_untrusted=False
    )
    assert supervisor.battery_cut is not None
    done = later + 1.0
    assert not supervisor.battery_cut_due(
        done, BatteryReading(CHARGED, done), MotorPowerReading(True, done), voltage_untrusted=False
    )
    assert supervisor.battery_cut is None, "a charged pack ends the latch"


def test_the_first_low_battery_trip_already_says_to_pull_the_key() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.battery_volts = LOW
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command(None)
    assert robot.supervisor.mode == Mode.DAMPING
    assert "XT90-S key" in robot.supervisor.reason and "charge" in robot.supervisor.reason


def test_the_simulated_board_loses_motor_power_and_stand_says_why() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim, replace(LIMITS, battery_cut_after=0.2))
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.battery_volts = LOW
    for _ in range(100):  # 0.4 s
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(None)
    assert robot.supervisor.mode == Mode.DAMPING
    assert sim.power_latched, "the power board was not told to switch motor power off"
    assert "XT90-S key" in robot.supervisor.reason
    assert robot.reset() == robot.supervisor.battery_cut, "stand must name the battery cut, not a latched stop"


def _run(sim: SimRobot, robot: SafeRobot, seconds: float) -> None:
    for _ in range(round(seconds / 0.004)):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(None)


def test_a_power_clear_on_a_flat_pack_is_cut_again_and_a_rebound_still_cuts() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim, replace(LIMITS, battery_cut_after=0.2, battery_cut_retry=0.1))
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.battery_volts = LOW
    _run(sim, robot, 0.02)
    sim.battery_volts = REBOUND  # damped, so the load is gone and the pack rebounds
    _run(sim, robot, 0.4)
    assert sim.power_latched, "the rebound stopped the cut"
    sim.power_latched = False  # power-clear, or the cut frame was lost
    _run(sim, robot, 0.4)
    assert sim.power_latched, "motor power stayed on a flat pack"
    assert robot.reset() == robot.supervisor.battery_cut
    sim.battery_volts, sim.power_latched = CHARGED + 2.0, False  # charged, key back in, power-clear
    _run(sim, robot, 0.02)
    assert robot.supervisor.battery_cut is None
    assert robot.reset() is None


def test_a_new_daemon_on_a_flat_pack_names_the_pack_not_a_latched_stop() -> None:
    """After a restart the cut flag is gone and motor power is off. `stand` said to run power-clear."""
    sim = SimRobot(floating=False)
    sim.battery_volts, sim.power_latched = REBOUND, True
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    refused = robot.reset()
    assert "charge" in refused and "power-clear" not in refused


class _Board:
    """A power board that answers status queries with `volts` and keeps what it is sent."""

    def __init__(self, volts: float | None) -> None:
        self.volts, self.sent, self.pending, self.time = volts, [], [], 0.0

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)
        if frame.can_id >> 24 == pb.Type.QUERY and self.volts is not None:
            self.pending.append(pb.status_frame(pb.Status(self.volts, 0.0, 0.1, 30.0, False, ())))

    def receive(self) -> list[pb.Frame]:
        frames, self.pending = self.pending, []
        return frames

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds

    def controls(self) -> list[pb.Frame]:
        return [frame for frame in self.sent if frame.can_id >> 24 == pb.Type.CONTROL]


def test_power_clear_refuses_a_flat_pack_and_sends_nothing() -> None:
    """power-clear talks to the board itself, and the daemon's latch dies with the daemon: the board's own reading
    decides."""
    board = _Board(REBOUND)
    with pytest.raises(pb.PackLow, match="charge"):
        pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: True)
    assert board.controls() == []
    for volts in (CHARGED, None):  # a charged pack, and a board that gives no status (unknown is not refused)
        board = _Board(volts)
        pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: True)
        assert len(board.controls()) == 1
