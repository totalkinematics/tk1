"""Client for the robot daemon. Skills and the MCP server use this and nothing lower."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Protocol

from lowlevel.daemon import HOST, PORT

POLL_PAUSE = 0.02
"""Longest pause between status polls on a live daemon: about 50 polls a second instead of a tight loop."""
PRIORITY = frozenset({"stop"})
"""Methods sent on their own connection, so they never queue behind a slow call on the shared one."""


class DaemonNotAnswering(RuntimeError):
    """The daemon did not answer: it is down, restarting or stalled. The link reconnects on the next call."""


class RobotLink(Protocol):
    def call(self, method: str, **params: Any) -> Any: ...

    def pause(self, seconds: float) -> None:
        """Let robot time pass between polls. Sleeps on a live daemon; does nothing where polling drives the clock."""
        ...


def _well_formed(reply: Any, request_id: int) -> bool:
    return (
        isinstance(reply, dict) and reply.get("id") == request_id and (("result" in reply) != ("error" in reply))
    )


class _Channel:
    """One connection to the daemon. Calls on it are serialised, each reply must carry its request's id and exactly
    one of a result or an error, and a timeout or a bad reply drops the connection so the next call reconnects."""

    def __init__(self, address: tuple[str, int], timeout: float) -> None:
        self._address, self._timeout = address, timeout
        self.lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._file: Any = None
        self._next_id = 0

    def connect(self) -> None:
        try:
            self._socket = socket.create_connection(self._address, timeout=self._timeout)
        except OSError as error:
            host, port = self._address
            raise DaemonNotAnswering(f"the daemon is not answering at {host}:{port}: {error}") from error
        self._file = self._socket.makefile("rwb")

    def drop(self) -> None:
        for closable in (self._file, self._socket):
            if closable is not None:
                try:
                    closable.close()
                except OSError:
                    pass
        self._file = self._socket = None

    def call(self, method: str, params: dict[str, Any]) -> Any:
        with self.lock:
            self._next_id += 1
            request_id = self._next_id
            try:
                line = (json.dumps({"id": request_id, "method": method, "params": params}) + "\n").encode()
            except (TypeError, ValueError) as error:
                raise ValueError(f"cannot send {method}: its parameters are not JSON: {error}") from error
            if self._file is None:
                self.connect()
            try:
                self._file.write(line)
                self._file.flush()
                answer = self._file.readline()
                if not answer:
                    raise ConnectionError("the daemon closed the connection")
                reply = json.loads(answer)
            except (OSError, ValueError) as error:
                self.drop()
                raise DaemonNotAnswering(f"the daemon is not answering: {error}") from error
            if not _well_formed(reply, request_id):
                self.drop()
                raise DaemonNotAnswering(f"a malformed reply to request {request_id}, so the link was reset")
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]


class TcpLink:
    """The daemon link, safe to share between threads. Ordinary calls share one connection; `stop` has its own, so it
    reaches the daemon at once even while another thread waits on a slow call."""

    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 2.0) -> None:
        self._main = _Channel((host, port), timeout)
        self._priority = _Channel((host, port), timeout)
        with self._main.lock:
            self._main.connect()

    def call(self, method: str, **params: Any) -> Any:
        return (self._priority if method in PRIORITY else self._main).call(method, params)

    def pause(self, seconds: float) -> None:
        time.sleep(max(0.0, min(POLL_PAUSE, seconds)))

    def close(self) -> None:
        for channel in (self._main, self._priority):
            with channel.lock:
                channel.drop()


class DirectLink:
    """Calls a daemon in the same process. Tests use it, with the same call path past the socket. The daemon runs its
    own control thread, so waiting means sleeping."""

    def __init__(self, daemon: Any) -> None:
        self._daemon = daemon

    def call(self, method: str, **params: Any) -> Any:
        return self._daemon.call(method, params)

    def pause(self, seconds: float) -> None:
        time.sleep(max(0.0, min(POLL_PAUSE, seconds)))


class SteppingLink:
    """Drives a simulated daemon's clock from the client side: every status poll advances the simulation.

    Skills pace themselves by polling status, so this runs a whole skill deterministically and as fast
    as the machine allows. Start the daemon with `threaded=False`.
    """

    def __init__(self, daemon: Any, ticks_per_poll: int = 25) -> None:
        self._daemon = daemon
        self._ticks = ticks_per_poll

    def call(self, method: str, **params: Any) -> Any:
        if method == "status":
            self._daemon.step(self._ticks)
        return self._daemon.call(method, params)

    def pause(self, seconds: float) -> None:
        """Nothing to wait for: the next status poll advances the clock."""
