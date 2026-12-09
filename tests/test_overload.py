"""The walking policy runs on time, so a loop that cannot keep its period still steps the gait at its trained rate,
and a rule reads the missed-period counters: an overloaded loop refuses walking and brings a walk to the stand hold
(Fable R2 SN2-3)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lowlevel.control import GAIT_PERIOD, LEG_JOINTS, Behaviour, ControlLoop, Legs, next_period
from lowlevel.daemon import Daemon
from lowlevel.hardware import ImuSample
from lowlevel.robot import JointState
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, LEGS, STAND, WHEELS

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


class _Counting:
    """A policy that records when it was asked and the gait phase it was shown."""

    def __init__(self) -> None:
        self.phases: list[float] = []

    def act(self, observation: np.ndarray) -> np.ndarray:
        sin, cos = float(observation[-2]), float(observation[-1])
        self.phases.append((np.arctan2(sin, cos) / (2.0 * np.pi)) % 1.0)
        return np.zeros(len(LEG_JOINTS), dtype=np.float32)


def test_a_loop_that_takes_4_5_ms_a_tick_keeps_the_policy_at_50_hz_and_sets_the_overload_flag():
    policy = _Counting()
    legs = Legs(policy)
    assert legs.begin_walking() is None
    dt = 1.0 / CONTROL_RATE_HZ
    t = scheduled = 0.0
    fake_hw = SimpleNamespace(body=LEGS, now=lambda: t)
    robot = SafeRobot(fake_hw)  # type: ignore[arg-type]
    supervisor = robot.supervisor
    robot.states = {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), 0.0) for j in LEG_JOINTS}
    overloaded_at = None
    acted_at: list[float] = []
    while t < 2.0:
        start = max(t, scheduled)  # a tick starts when it is due, or when the last one finished
        scheduled, missed = next_period(scheduled, start, dt)
        supervisor.note_timing(start, missed)
        if supervisor.loop_overloaded and overloaded_at is None:
            overloaded_at = start
        robot.imu = ImuSample(start, UPRIGHT, (0.0, 0.0, 0.0))
        before = len(policy.phases)
        legs.walk((0.2, 0.0, 0.0), robot, start)
        if len(policy.phases) > before:
            acted_at.append(start)
        t = start + 0.0045  # every tick takes 4.5 ms against a 4 ms period
    rate = len(policy.phases) / 2.0
    assert 49.0 <= rate <= 51.0, f"policy ran at {rate:.1f} Hz (counting ticks it ran at 44.4)"
    assert overloaded_at is not None and overloaded_at < 1.0, overloaded_at
    expected = (acted_at[-1] - acted_at[0]) / GAIT_PERIOD % 1.0
    error = abs((policy.phases[-1] - expected + 0.5) % 1.0 - 0.5)
    assert error < 1e-4, f"the gait clock is {error:.4f} of a stride off the elapsed time"


def test_the_overload_flag_needs_more_than_the_limit_and_clears_once_the_loop_keeps_time():
    supervisor = Supervisor()
    for i in range(LIMITS.overload_missed):
        supervisor.note_timing(0.1 * i, 1)
    assert not supervisor.loop_overloaded, "exactly the limit is not overloaded"
    supervisor.note_timing(0.55, 1)
    assert supervisor.loop_overloaded and "overloaded" in (supervisor.overloaded() or "")
    supervisor.note_timing(1.6, 0)
    assert not supervisor.loop_overloaded and supervisor.overloaded() is None


def test_r18_opus_r17_2_old_misses_evict_from_left_while_new_misses_keep_arriving() -> None:
    """OPUS-R17-2: left-end eviction in Supervisor.note_timing() ages out old misses even while newer
    in-window misses keep arriving (preventing false overload trips and unbounded deque growth)."""
    sup = Supervisor()
    sup.note_timing(0.0, 3)
    sup.note_timing(0.9, 3)
    sup.note_timing(1.5, 1)
    assert not sup.loop_overloaded and sup.overloaded() is None
    assert list(sup._misses) == [(0.9, 3), (1.5, 1)]

    # 20 s at 250 Hz with one late period every 0.3 s (<= 4 misses/s, below overload_missed=5 in 1.0 s):
    # loop_overloaded must stay False on every tick and the deque must stay bounded.
    steady = Supervisor()
    next_late = 0.3
    for tick in range(round(20 * CONTROL_RATE_HZ)):
        now = tick / CONTROL_RATE_HZ
        missed = 0
        if now >= next_late:
            missed = 1
            next_late += 0.3
        steady.note_timing(now, missed)
        assert not steady.loop_overloaded, f"false overload at t={now:.3f}s, deque={list(steady._misses)}"
    assert steady.overloaded() is None
    assert len(steady._misses) <= 4, len(steady._misses)


@pytest.mark.slow
def test_an_overloaded_daemon_refuses_walking_and_says_so(monkeypatch):
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        assert daemon.call("stand", {})["ok"]
        original = sim.sleep_until
        monkeypatch.setattr(sim, "sleep_until", lambda until: original(until + 0.005))  # each tick 6 ms late
        daemon.step(20)
        status = daemon.call("status", {})
        assert status["loop_overloaded"] and status["loop_missed_periods"] > LIMITS.overload_missed, status
        assert status["safety"] == "running", "overload refuses walking; it does not damp a robot standing still"
        refused = daemon.call("walk", {})
        assert not refused["ok"] and "overloaded" in refused["reason"], refused
        monkeypatch.setattr(sim, "sleep_until", original)
        daemon.step(round(1.5 * CONTROL_RATE_HZ))
        assert not daemon.call("status", {})["loop_overloaded"], "the flag clears once the loop keeps time"
    finally:
        daemon.stop()


@pytest.mark.slow
def test_an_overloaded_loop_brings_a_moving_base_to_the_stand_hold(monkeypatch):
    sim = SimRobot(body=WHEELS)
    loop = ControlLoop(sim)
    loop.start()
    assert loop.stand() is None
    loop.run(2.5)
    assert loop.walk() is None
    loop.targets.velocity = (0.3, 0.0, 0.0)
    loop.run(1.0)
    original = sim.sleep_until
    monkeypatch.setattr(sim, "sleep_until", lambda until: original(until + 0.005))
    for _ in range(500):  # about 4 s at one tick per 8 ms
        loop.targets.velocity = (0.3, 0.0, 0.0)  # the client keeps asking to drive
        loop.tick()
    supervisor = loop.robot.supervisor
    assert supervisor.loop_overloaded
    assert loop.behaviour == Behaviour.STAND, "the loop stopped the base and took the stand hold"
    assert supervisor.mode == Mode.RUNNING, supervisor.reason


def test_status_carries_every_joints_overload_allowance_and_walk_refuses_above_the_walk_limit():
    """Fable R4 R4-AC-1: the build guide says to read the allowance after every lap, and status had none. A walk begun
    with little allowance left trips part way, which on legs is a fall into the hoist."""
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(round(2.5 * CONTROL_RATE_HZ))
        supervisor = daemon.loop.robot.supervisor
        status = daemon.call("status", {})
        assert set(status["overload"]) == {joint.name for joint in WHEELS.joints}
        assert status["overload_walk"] == LIMITS.overload_walk < status["overload_trip"] == LIMITS.overload_trip
        supervisor.overload["left_wheel"] = LIMITS.overload_walk + 0.1
        assert daemon.call("status", {})["overload"]["left_wheel"] == pytest.approx(LIMITS.overload_walk + 0.1)
        refused = daemon.call("walk", {})
        assert not refused["ok"] and "left_wheel has used 0.60 of its overload allowance" in refused["reason"], refused
        # an unloaded joint drains the whole allowance in cooling_time, so 0.1 of it takes a tenth of that
        seconds = 0.1 * LIMITS.cooling_time
        assert f"stand for about {seconds:.0f} s first" in refused["reason"] or (
            f"stand for about {seconds + 1:.0f} s first" in refused["reason"]
        ), refused
        assert daemon.call("status", {})["behaviour"] == "stand"
        supervisor.overload["left_wheel"] = LIMITS.overload_walk - 0.01
        assert daemon.call("walk", {})["ok"]
    finally:
        daemon.stop()
