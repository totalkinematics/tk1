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
    best_p99 = float("inf")
    best_median = float("inf")
    for _ in range(3):
        real = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
        real.start(threaded=False)
        try:
            real.step(50)
            real_status = real.call("status", {})
            p99 = float(real_status["tick_busy_p99_ms"])
            med = statistics.median(real.timing.busy) * 1000.0
            assert p99 > 0.0 and med > 0.0
            best_p99 = min(best_p99, p99)
            best_median = min(best_median, med)
            if best_p99 < 4.0:
                break
        finally:
            real.stop()
    # Bound both median and p99 tail busy time against the 4 ms tick budget (retrying up to 3 fresh 50-tick windows
    # only if an isolated OS preemption spike bumps a single window's p99 under heavy host load; OPUS-R10-4).
    assert 0.0 < best_median < 4.0, f"median tick busy {best_median:.2f} ms >= 4.0 ms"
    assert 0.0 < best_p99 < 4.0, f"p99 tick busy {best_p99:.2f} ms >= 4.0 ms across 3 windows"
