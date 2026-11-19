"""A long simulated run keeps a bounded CAN frame history, so its memory and garbage-collection pauses stay flat and
any timing taken from it measures the loop, not a leak (Fable R2 SN2-7)."""

from __future__ import annotations

import pytest

from lowlevel.bus import SENT_KEEP, Frame, LocalBus
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import STAND


def test_the_simulated_bus_keeps_only_the_newest_frames() -> None:
    bus = LocalBus()
    for i in range(SENT_KEEP + 500):
        bus.send(Frame(i, b""))
    assert len(bus.sent) == SENT_KEEP
    assert bus.sent[0].can_id == 500 and bus.sent[-1].can_id == SENT_KEEP + 499


@pytest.mark.slow
def test_a_long_simulated_run_does_not_grow_the_frame_history() -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        assert daemon.call("stand", {})["ok"]
        daemon.step(1500)
        lengths = {index: len(bus.sent) for index, bus in sim.buses.items()}
        assert any(length == SENT_KEEP for length in lengths.values()), f"the run sent too little to test: {lengths}"
        assert all(length <= SENT_KEEP for length in lengths.values()), lengths
    finally:
        daemon.stop()
