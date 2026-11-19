"""A skill ends on any trip, on a refused command and on a cancelled tool call, and only one motion tool runs at a
time (Fable R2 findings R2-2 and R2-6)."""

from __future__ import annotations

import threading
import time

import anyio
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Outcome, Robot, _abortable
from spec.robot import STAND


class _TripMidway:
    """The daemon reports a trip that is not a stop (new epoch, damping) after the skill's second status read."""

    def __init__(self) -> None:
        self.reads = 0
        self.time = 0.0

    def call(self, method: str, **params):
        if method == "status":
            self.reads += 1
            self.time += 0.1
            tripped = self.reads > 2
            return {
                "time": self.time,
                "stop_count": 0,
                "epoch": 2 if tripped else 1,
                "safety": "damping" if tripped else "running",
                "fault": "LA1 left_shoulder_pitch: overload allowance used up" if tripped else "",
            }
        return {"ok": True, "reason": "", "applied": {"neck_pan": 0.0, "neck_tilt": 0.0}}

    def pause(self, seconds: float) -> None:
        pass


def test_a_trip_that_is_not_a_stop_ends_the_skill():  # R2-2
    outcome = Robot(_TripMidway()).point_head(10.0, 10.0)
    assert not outcome.ok and "overload" in outcome.detail


class _Refusing:
    def call(self, method: str, **params):
        if method == "status":
            return {"time": 0.0, "stop_count": 0, "epoch": 1, "safety": "running"}
        return {"ok": False, "reason": "the robot is not standing. Call stand first"}

    def pause(self, seconds: float) -> None:
        pass


class _Waver(Robot):
    @_abortable
    def wave(self) -> Outcome:
        self._move_arm("left", {"left_elbow": 0.5})
        return Outcome(True, "waved")


def test_a_refused_arm_move_fails_the_skill():  # R2-2
    outcome = _Waver(_Refusing()).wave()
    assert not outcome.ok and "not standing" in outcome.detail


@pytest.mark.slow
def test_every_trip_and_stand_moves_the_epoch():  # R2-2
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    try:
        assert robot.stand().ok
        before = daemon.call("status", {})["epoch"]
        with daemon.lock:
            daemon.loop.robot.supervisor.trip("test: overload")
        tripped = daemon.call("status", {})["epoch"]
        assert tripped > before
        assert robot.stand().ok, "stand watches from its own new epoch, not the one before the trip"
        assert daemon.call("status", {})["epoch"] > tripped
    finally:
        daemon.stop()


class _Slow:
    """A daemon whose robot-time clock runs 5x faster than wall time, recording every call with its wall time."""

    def __init__(self) -> None:
        self.time = 0.0
        self.calls: list[tuple[float, str]] = []
        self.lock = threading.Lock()

    def call(self, method: str, **params):
        with self.lock:
            self.calls.append((time.monotonic(), method))
        if method == "status":
            self.time += 0.05
            return {
                "time": self.time,
                "stop_count": 0,
                "epoch": 1,
                "safety": "running",
                "joints": {"left_elbow": {"angle": 0.3}},
            }
        return {"ok": True, "reason": "", "epoch": 1}

    def pause(self, seconds: float) -> None:
        time.sleep(0.01)


def _tool(function):
    return getattr(function, "fn", function)


def test_a_cancelled_tool_holds_at_once_and_frees_the_motion_lock(monkeypatch, tmp_path):  # R2-6
    from mcp_server import server

    link = _Slow()
    monkeypatch.setattr(server, "_robot", Robot(link))
    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")

    async def run_then_cancel() -> float:
        async with anyio.create_task_group() as group:
            group.start_soon(_tool(server.stand))
            await anyio.sleep(0.1)
            group.cancel_scope.cancel()
        return time.monotonic()

    cancelled_at = anyio.run(run_then_cancel)
    time.sleep(0.5)
    late = [(round(t - cancelled_at, 3), m) for t, m in link.calls if t > cancelled_at + 0.2]
    assert late == [], f"calls after the cancel: {late}"
    after = [m for t, m in link.calls if t > cancelled_at - 0.05]
    assert "set_arms" in after, "the arm holds where it is"
    assert sum(1 for _, m in link.calls if m == "status") < 40, "the 2.5 s stand wait did not run on"
    assert server._motion.acquire(blocking=False), "the motion lock is free again"
    server._motion.release()


def test_a_second_motion_tool_is_refused_while_one_runs(monkeypatch, tmp_path):  # R2-6
    from mcp_server import server

    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")
    assert server._motion.acquire(blocking=False)
    monkeypatch.setattr(server, "_motion_name", "pick")
    try:
        reply = anyio.run(_tool(server.turn), 30.0)
    finally:
        server._motion.release()
    assert reply.startswith("Failed:") and "pick is still running" in reply


def test_a_call_cancelled_before_its_worker_starts_frees_the_motion_lock(monkeypatch, tmp_path):  # review RS-1
    from mcp_server import server

    monkeypatch.setattr(server, "_robot", Robot(_Slow()))
    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")

    async def cancelled_at_once() -> None:
        with anyio.CancelScope() as scope:
            scope.cancel()  # cancelled before the await can hand work to a thread
            await _tool(server.stand)()

    anyio.run(cancelled_at_once)
    time.sleep(0.2)
    assert server._motion.acquire(blocking=False), "the motion lock leaked: every later motion tool would fail"
    server._motion.release()
