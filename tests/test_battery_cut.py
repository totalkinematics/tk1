"""A held low-battery trip switches motor power off at the power board, once, and says to pull the key (Fable R2
PWR-07). Damping alone leaves the pack draining towards the board's own 20 V cutoff."""

from __future__ import annotations

from dataclasses import replace

from lowlevel.hardware import BatteryReading
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
from sim.world import SimRobot

LOW = LIMITS.battery_trip - 0.5


def test_the_cut_waits_for_the_trip_to_hold_and_fires_once() -> None:
    supervisor = Supervisor()
    hold = LIMITS.battery_cut_after
    assert not supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0))
    assert not supervisor.battery_cut_due(hold - 0.1, BatteryReading(LOW, hold - 0.1))
    assert supervisor.battery_cut_due(hold, BatteryReading(LOW, hold))
    assert "XT90-S key" in supervisor.reason and supervisor.tripped
    assert not supervisor.battery_cut_due(hold + 1.0, BatteryReading(LOW, hold + 1.0)), "one cut, not one per tick"


def test_a_recovered_or_stale_reading_restarts_the_count() -> None:
    supervisor = Supervisor()
    hold = LIMITS.battery_cut_after
    supervisor.battery_cut_due(0.0, BatteryReading(LOW, 0.0))
    supervisor.battery_cut_due(hold / 2, BatteryReading(LIMITS.battery_trip + 1.0, hold / 2))
    assert not supervisor.battery_cut_due(hold, BatteryReading(LOW, hold)), "the count began again at the recovery"
    stale = BatteryReading(LOW, 2 * hold - LIMITS.battery_timeout - 1.0)
    assert not supervisor.battery_cut_due(2 * hold, stale), "a stale reading proves nothing"
    assert supervisor.battery_cut is None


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
