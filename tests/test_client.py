"""The daemon link: shared safely between threads, recovers from a stalled daemon, and paces polling."""

from __future__ import annotations

import json
import socketserver
import threading
import time

import pytest

from lowlevel.client import POLL_PAUSE, DaemonNotAnswering, TcpLink
from lowlevel.daemon import Daemon, Server
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND


@pytest.mark.slow
def test_threads_sharing_one_link_each_get_their_own_replies() -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    server = Server(daemon, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    link = TcpLink(port=server.server_address[1])
    failures: list[str] = []

    def worker(n: int) -> None:
        for _ in range(40):
            try:
                reply = link.call("set_servos", angles={"neck_pan": 0.01 * n})
                if reply["applied"]["neck_pan"] != pytest.approx(0.01 * n):
                    failures.append(f"thread {n} got {reply}")
                link.call("status")
            except Exception as error:
                failures.append(f"thread {n}: {type(error).__name__}: {error}")

    try:
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not failures, failures[:3]
        assert daemon.calls.maxlen == 1000, "the call history must stay bounded"
        begin = time.perf_counter()
        link.pause(5.0)
        assert time.perf_counter() - begin < POLL_PAUSE + 0.05, "a poll pause is capped, not the whole wait"
    finally:
        link.close()
        server.shutdown()
        server.server_close()
        daemon.stop()


def test_a_stalled_daemon_drops_the_connection_and_the_next_call_reconnects() -> None:
    connections: list[int] = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            connections.append(1)
            first = len(connections) == 1
            for line in self.rfile:
                request = json.loads(line)
                if first:
                    threading.Event().wait(0.5)  # stall past the client's timeout
                    return
                self.wfile.write((json.dumps({"id": request["id"], "result": "ok"}) + "\n").encode())
                self.wfile.flush()

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        link = TcpLink(port=server.server_address[1], timeout=0.2)
        with pytest.raises(DaemonNotAnswering):
            link.call("status")
        assert link.call("status") == "ok", "the next call must reconnect, not fail forever"
        assert len(connections) == 2
        link.close()
    finally:
        server.shutdown()
        server.server_close()


def test_waiting_pauses_between_status_polls() -> None:
    class Clock:
        def __init__(self) -> None:
            self.time = 0.0
            self.pauses: list[float] = []

        def call(self, method: str, **params):
            assert method == "status"
            self.time += 0.001
            return {"time": self.time}

        def pause(self, seconds: float) -> None:
            self.pauses.append(seconds)
            self.time += min(seconds, POLL_PAUSE)

    link = Clock()
    Robot(link)._wait(0.1)
    assert 1 <= len(link.pauses) <= 10, f"{len(link.pauses)} pauses for a 0.1 s wait"
    assert all(p > 0.0 for p in link.pauses)


def test_stop_is_reported_only_when_the_daemon_confirms_it() -> None:
    class Refusing:
        def call(self, method: str, **params):
            return {"ok": False, "reason": "garbled"}

        def pause(self, seconds: float) -> None:
            pass

    assert not Robot(Refusing()).stop().ok
