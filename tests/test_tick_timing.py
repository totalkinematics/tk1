"""The daemon measures each control tick against the wall clock, so a stall shows in status even in simulation, where
the loop's own overrun counters use simulated time and can never be late (Fable R2 SN2-1)."""

from __future__ import annotations

import statistics
import time
from types import SimpleNamespace

import pytest

from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import STAND


def test_three_stalls_on_the_control_thread_show_in_status(monkeypatch):
    wall = SimpleNamespace(t=100_000.0)
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False, wall=lambda: wall.t)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        real_tick = daemon.loop.tick
        ticks = SimpleNamespace(n=0)

        def tick() -> None:
            ticks.n += 1
            real_tick()
            wall.t += 0.120 if ticks.n in (100, 200, 300) else 0.004  # three 120 ms stalls, as in e1_overrun.py

        monkeypatch.setattr(daemon.loop, "tick", tick)
        daemon.step(400)
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    assert status["tick_gaps_over_20ms"] == 3 and status["tick_gaps_over_6ms"] == 3, status
    assert status["tick_gap_max_ms"] == pytest.approx(120.0)
    assert status["tick_gap_p999_ms"] > 4.0
    assert status["loop_overruns"] == 0, "simulated time is never late: only the wall clock sees the stall"
    assert status["pace_resyncs"] == 0, "not a realtime simulation"


def test_a_realtime_simulation_resyncs_after_a_stall_instead_of_bursting():
    sim = SimRobot(body=STAND, realtime=True)
    try:
        sim.pace(0.0)  # building the model may already have put it behind
        before = sim.resyncs
        time.sleep(0.05)  # a 50 ms stall
        sim.pace(0.004)
        assert sim.resyncs == before + 1
        start = time.monotonic()
        sim.pace(0.008)
        waited = time.monotonic() - start
        assert 0.002 < waited < 0.05, f"the next tick waited {waited * 1000:.1f} ms: no catch-up burst after a resync"
    finally:
        sim.close()


def test_status_times_each_ticks_own_work_with_the_simulators_physics_left_out(monkeypatch):  # TKC-4
    wall = SimpleNamespace(t=100_000.0)
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False, wall=lambda: wall.t)
    daemon.start(threaded=False)
    try:

        def tick() -> None:  # 2 ms on the wall, 1.5 of them stepping physics
            wall.t += 0.002
            sim.physics_seconds += 0.0015

        monkeypatch.setattr(daemon.loop, "tick", tick)
        daemon.step(100)
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    assert status["tick_busy_p99_ms"] == pytest.approx(0.5)
    # Deterministic per-tick CPU budget on `time.thread_time` (immune to OS scheduler preemption under concurrent host
    # load, NEON-R11-7) paired with a wall-clock `time.monotonic` median check.
    cpu = Daemon(SimRobot(body=STAND), policy=None, balancing=False, wall=time.thread_time)
    cpu.start(threaded=False)
    try:
        cpu.step(100)
        cpu_p99 = float(cpu.call("status", {})["tick_busy_p99_ms"])
    finally:
        cpu.stop()
    assert 0.0 < cpu_p99 < 4.0, f"thread_time p99 tick busy {cpu_p99:.2f} ms >= 4.0 ms"

    real = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    real.start(threaded=False)
    try:
        real.step(50)
        mono_p99 = float(real.call("status", {})["tick_busy_p99_ms"])
        mono_med = statistics.median(real.timing.busy) * 1000.0
    finally:
        real.stop()
    assert mono_p99 > 0.0
    assert 0.0 < mono_med < 4.0, f"monotonic median tick busy {mono_med:.2f} ms >= 4.0 ms"
