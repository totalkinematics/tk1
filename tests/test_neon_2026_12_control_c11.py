"""Neon review 2026-12-02, C11: what RPC work holds the daemon's lock, which the SCHED_FIFO control thread waits on.

The lock is a plain mutex and the interpreter's lock has no priority inheritance either, so any RPC thread holding them
can delay a tick; the only cure for the interpreter is another process (the owner's decision in the triage file). What
can shrink is the work done while holding it. Status, polled 10 to 50 times a second, computed two percentiles over
2,500 tick times under the lock: 0.10 of its 0.14 ms on a fast laptop. They are now computed from a copy after the
lock is released. Reading the arming file under the lock costs about 11 us and stays there, so a disarm cannot race
it; the 14 ms wake a stand paces runs only while the robot is damped.
"""

from __future__ import annotations

import numpy as np

from lowlevel import daemon as daemon_module
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND


def test_status_works_out_its_tick_percentiles_off_the_lock(monkeypatch) -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert Robot(SteppingLink(daemon)).stand().ok
        daemon.step(50)
        held = []
        percentile = np.percentile

        def watched(*args, **kwargs):
            held.append(daemon.lock.locked())
            return percentile(*args, **kwargs)

        monkeypatch.setattr(daemon_module.np, "percentile", watched)
        status = daemon.call("status", {})
        assert held and not any(held), "the percentiles ran while the control loop's lock was held"
        assert status["tick_gap_p999_ms"] is not None and status["tick_busy_p99_ms"] is not None
        assert status["tick_gap_max_ms"] >= status["tick_gap_p999_ms"]
    finally:
        daemon.stop()
