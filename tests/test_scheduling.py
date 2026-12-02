"""Only the control thread runs SCHED_FIFO, alone on its core; every other thread stays at normal priority on the
other cores, and a refusal stops the start before any actuator frame (Fable R2 SN2-2)."""

from __future__ import annotations

import threading

import pytest

from lowlevel.daemon import Daemon
from lowlevel.realtime import Scheduling, SchedulingRefused
from sim.world import SimRobot
from spec.robot import STAND


class FakeOs:
    """The Linux scheduling calls, recorded by the name of the thread they apply to."""

    SCHED_FIFO = 1

    def __init__(self, refuse: bool = False) -> None:
        self.refuse = refuse
        self.calls: list[tuple[str, str, object]] = []
        self._lock = threading.Lock()

    def _who(self, pid: int) -> str:
        if pid == 0:
            return threading.current_thread().name
        return next((t.name for t in threading.enumerate() if t.native_id == pid), str(pid))

    def sched_param(self, priority: int) -> int:
        return priority

    def sched_getaffinity(self, pid: int) -> set[int]:
        return {0, 1, 2, 3}

    def sched_setaffinity(self, pid: int, cpus) -> None:
        with self._lock:
            self.calls.append(("affinity", self._who(pid), set(cpus)))

    def listdir(self, path: str) -> list[str]:
        return [str(t.native_id) for t in threading.enumerate()]  # /proc/self/task

    def mlockall(self, flags: int) -> None:
        pass

    def sched_setscheduler(self, pid: int, policy: int, param: int) -> None:
        if self.refuse:
            raise PermissionError(1, "Operation not permitted")
        with self._lock:
            self.calls.append(("fifo", self._who(pid), param))


def _frames_sent(sim: SimRobot) -> int:
    return sum(len(bus.sent) for bus in sim.buses.values())


@pytest.mark.slow
def test_only_the_control_thread_runs_fifo_on_its_own_core(tmp_path):
    fake = FakeOs()
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False, log_dir=tmp_path, scheduling=Scheduling(), sched_os=fake)
    daemon.start()
    try:
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    assert [c for c in fake.calls if c[0] == "fifo"] == [("fifo", "control", 40)], fake.calls
    assert ("affinity", "control", {3}) in fake.calls
    caller = threading.current_thread().name
    assert ("affinity", caller, {0, 1, 2}) in fake.calls, "the RPC server's thread, whose handlers inherit it"
    assert ("affinity", "recorder", {0, 1, 2}) in fake.calls, "the log writer is off the control core"
    assert all(cpus == {0, 1, 2} for kind, who, cpus in fake.calls if kind == "affinity" and who != "control")
    assert status["scheduling"] == {"control_core": 3, "priority": 40, "error": None}
    assert status["loop_alive"]


def test_a_refused_fifo_stops_the_start_before_any_actuator_frame():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False, scheduling=Scheduling(), sched_os=FakeOs(refuse=True))
    try:
        with pytest.raises(SchedulingRefused, match="Operation not permitted"):
            daemon.start()
        assert _frames_sent(sim) == 0, "nothing reached the actuators"
        assert not daemon.running and daemon._thread is None
    finally:
        sim.close()


@pytest.mark.slow
def test_a_refusal_that_is_not_required_runs_and_reports_it():
    sim = SimRobot(body=STAND)
    daemon = Daemon(
        sim, policy=None, balancing=False, scheduling=Scheduling(required=False), sched_os=FakeOs(refuse=True)
    )
    daemon.start()
    try:
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    assert status["loop_alive"]
    assert "refused" in status["scheduling"]["error"], status["scheduling"]


def test_no_scheduling_touches_nothing():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("status", {})["scheduling"] is None
    finally:
        daemon.stop()
