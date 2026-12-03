"""Neon review 2026-12-02, M4: the daemon's real-time start.

Nothing locked the daemon's memory, so a page of it could go to swap and be read back while the control thread
waited. gc.freeze() froze whatever garbage existed at that moment with everything else, so it was never freed.
pin_others moved only the threads Python knows: a thread a native library starts (OpenBLAS's pool, started when numpy
is imported) kept every core, the control core included."""

from __future__ import annotations

import gc
import threading
import weakref
from pathlib import Path

import pytest

from lowlevel import realtime
from lowlevel.daemon import Daemon
from lowlevel.realtime import Scheduling, SchedulingRefused
from sim.world import SimRobot
from spec.robot import STAND
from tests.test_scheduling import FakeOs

REPO = Path(__file__).resolve().parent.parent
LOCK_FLAGS = 1 | 2 | 4  # MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT, from Linux's <asm-generic/mman-common.h>


class Native(FakeOs):
    """The process holds one more thread than threading.enumerate() shows, as after numpy starts OpenBLAS's pool. Its
    memory lock is recorded, or refused as under a shell's 8 MB RLIMIT_MEMLOCK."""

    def __init__(self, refuse_lock: bool = False) -> None:
        super().__init__()
        self.refuse_lock = refuse_lock

    def listdir(self, path: str) -> list[str]:
        assert path == "/proc/self/task"
        return [str(t.native_id) for t in threading.enumerate()] + ["99999"]

    def mlockall(self, flags: int) -> None:
        if self.refuse_lock:
            raise OSError(12, "Cannot allocate memory")
        with self._lock:
            self.calls.append(("mlockall", threading.current_thread().name, flags))


def test_a_thread_python_does_not_know_is_pinned_off_the_control_core() -> None:
    fake = Native()
    assert realtime.pin_others(Scheduling(), fake) is None
    assert ("affinity", "99999", {0, 1, 2}) in fake.calls, "a native library's thread kept the control core"


def test_the_daemon_locks_its_memory_before_anything_is_sent() -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(
        sim, policy=None, balancing=False, scheduling=Scheduling(), sched_os=Native(refuse_lock=True)
    )
    try:
        with pytest.raises(SchedulingRefused, match="Cannot allocate memory"):
            daemon.start()
        assert sum(len(bus.sent) for bus in sim.buses.values()) == 0, "nothing reached the actuators"
    finally:
        sim.close()
    fake = Native()
    assert realtime.lock_memory(fake) is None
    assert [c for c in fake.calls if c[0] == "mlockall"] == [  # all mapped now first, then on fault (R4-4)
        ("mlockall", threading.current_thread().name, 1),
        ("mlockall", threading.current_thread().name, LOCK_FLAGS),
    ]


@pytest.mark.slow
def test_garbage_left_at_the_start_is_collected_not_frozen(tmp_path) -> None:
    class Cycle:
        pass

    gc.disable()  # so that only the start itself can collect it
    try:
        garbage = Cycle()
        garbage.me = garbage
        gone = weakref.ref(garbage)
        del garbage
        sim = SimRobot(body=STAND)
        daemon = Daemon(
            sim, policy=None, balancing=False, log_dir=tmp_path, scheduling=Scheduling(), sched_os=Native()
        )
        daemon.start()
        daemon.stop()
        gc.collect()
        assert gone() is None, "frozen with the rest at the start, so never freed"
    finally:
        gc.enable()
        gc.unfreeze()


@pytest.mark.parametrize("unit", ["tk1-daemon", "tk1-timing", "tk1-daemon-harness"])
def test_every_daemon_unit_lets_it_lock_its_memory(unit: str) -> None:
    lines = (REPO / "config" / f"{unit}.service").read_text().splitlines()
    assert "LimitMEMLOCK=infinity" in lines
