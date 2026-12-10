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


def _serve(answer) -> socketserver.ThreadingTCPServer:
    """A fake daemon on a free port that replies to each request line with `answer(request)`."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for line in self.rfile:
                reply = answer(json.loads(line))
                self.wfile.write((json.dumps(reply) + "\n").encode())
                self.wfile.flush()

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_stop_does_not_wait_behind_a_slow_call() -> None:
    release = threading.Event()

    def answer(request: dict) -> dict:
        if request["method"] == "slow":
            release.wait(3.0)
        return {"id": request["id"], "result": {"ok": True}}

    server = _serve(answer)
    link = TcpLink(port=server.server_address[1], timeout=5.0)
    slow = threading.Thread(target=link.call, args=("slow",))
    try:
        slow.start()
        time.sleep(0.1)
        begin = time.perf_counter()
        assert link.call("stop") == {"ok": True}
        assert time.perf_counter() - begin < 0.5, "stop queued behind the slow call"
        assert slow.is_alive(), "the slow call must still be in flight, or this proves nothing"
    finally:
        release.set()
        slow.join(5.0)
        link.close()
        server.shutdown()
        server.server_close()


def test_a_malformed_reply_or_unsendable_params_raise_a_clear_error() -> None:
    def answer(request: dict) -> dict:
        if request["method"] == "bad":
            return {"id": request["id"]}
        return {"id": request["id"], "result": "ok"}

    server = _serve(answer)
    link = TcpLink(port=server.server_address[1])
    try:
        with pytest.raises(ValueError, match="not JSON"):
            link.call("status", angles=object())
        assert link.call("status") == "ok", "nothing was sent, so the connection must still work"
        with pytest.raises(DaemonNotAnswering, match="malformed"):
            link.call("bad")
        assert link.call("status") == "ok", "the next call must reconnect"
    finally:
        link.close()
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


def test_channel_connect_closes_socket_on_makefile_failure_and_reentry(monkeypatch) -> None:
    """CARBON-R27-1: _Channel.connect() never leaks a live TCP socket if makefile() raises
    OSError or BaseException, or if connect() is re-entered with an open socket."""
    import gc
    import socket
    import warnings

    from lowlevel import client as client_mod

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    port = listener.getsockname()[1]
    peers: list[socket.socket] = []
    stop_accept = threading.Event()

    def _accept_loop() -> None:
        listener.settimeout(0.05)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                peers.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    accepter = threading.Thread(target=_accept_loop, daemon=True)
    accepter.start()
    real_create = socket.create_connection
    created_socks: list[socket.socket] = []

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)

            # 1. makefile() raises OSError -> DaemonNotAnswering, socket closed, no leak.
            class _FailOsMakefileSocket:
                def __init__(self, inner: socket.socket) -> None:
                    self._inner = inner

                def makefile(self, *_a, **_k):
                    raise OSError("makefile failed")

                def close(self) -> None:
                    self._inner.close()

            def _create_fail_os(*args, **kwargs):
                s = real_create(*args, **kwargs)
                created_socks.append(s)
                return _FailOsMakefileSocket(s)

            monkeypatch.setattr(client_mod.socket, "create_connection", _create_fail_os)
            ch = client_mod._Channel(("127.0.0.1", port), timeout=1.0)
            with pytest.raises(DaemonNotAnswering, match="makefile failed"):
                ch.connect()
            assert ch._socket is None and ch._file is None
            assert created_socks[-1].fileno() == -1

            # 2. makefile() raises KeyboardInterrupt (BaseException) -> propagates, socket closed.
            class _FailBaseMakefileSocket(_FailOsMakefileSocket):
                def makefile(self, *_a, **_k):
                    raise KeyboardInterrupt("ctrl-c in makefile")

            def _create_fail_base(*args, **kwargs):
                s = real_create(*args, **kwargs)
                created_socks.append(s)
                return _FailBaseMakefileSocket(s)

            monkeypatch.setattr(client_mod.socket, "create_connection", _create_fail_base)
            with pytest.raises(KeyboardInterrupt, match="ctrl-c in makefile"):
                ch.connect()
            assert ch._socket is None and ch._file is None
            assert created_socks[-1].fileno() == -1

            # 3. Re-entering connect() while a previous socket is open closes the old one first.
            monkeypatch.setattr(client_mod.socket, "create_connection", real_create)
            ch.connect()
            first_sock = ch._socket
            assert first_sock is not None and first_sock.fileno() != -1
            ch._file.close()
            ch._file = None  # half-open state: _socket open, _file None
            ch.connect()
            assert first_sock.fileno() == -1
            assert ch._socket is not None and ch._socket is not first_sock
            ch.drop()
            assert ch._socket is None and ch._file is None

            # 4. drop() still closes _socket if _file.close() raises BaseException.
            ch.connect()
            live_sock = ch._socket
            live_file = ch._file
            assert live_sock is not None and live_file is not None

            class _InterruptFile:
                def close(self) -> None:
                    live_file.close()
                    raise KeyboardInterrupt("ctrl-c in file.close")

            ch._file = _InterruptFile()
            with pytest.raises(KeyboardInterrupt, match="ctrl-c in file.close"):
                ch.drop()
            assert live_sock.fileno() == -1
            assert ch._socket is None and ch._file is None

            # 5. TcpLink.close() still drops _priority if _main.drop() raises BaseException.
            link = TcpLink(host="127.0.0.1", port=port, timeout=1.0)
            link._priority.connect()
            main_sock = link._main._socket
            prio_sock = link._priority._socket
            assert main_sock is not None and prio_sock is not None
            orig_main_drop = link._main.drop

            def _interrupt_main_drop() -> None:
                orig_main_drop()
                raise KeyboardInterrupt("ctrl-c in main.drop")

            link._main.drop = _interrupt_main_drop  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt, match="ctrl-c in main.drop"):
                link.close()
            assert main_sock.fileno() == -1 and prio_sock.fileno() == -1

            gc.collect()
            res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
            assert res_warnings == [], [str(w.message) for w in res_warnings]
    finally:
        stop_accept.set()
        accepter.join(timeout=2.0)
        for conn in peers:
            conn.close()
        listener.close()
