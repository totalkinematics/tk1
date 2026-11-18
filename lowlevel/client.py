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


class DaemonNotAnswering(RuntimeError):
    """The daemon did not answer: it is down, restarting or stalled. The link reconnects on the next call."""


class RobotLink(Protocol):
    def call(self, method: str, **params: Any) -> Any: ...

    def pause(self, seconds: float) -> None:
        """Let robot time pass between polls. Sleeps on a live daemon; does nothing where polling drives the clock."""
        ...


class TcpLink:
    """One connection to the daemon, safe to share between threads: calls are serialised, each reply must carry its
    request's id, and a timeout, a garbled reply or a daemon restart drops the connection so the next call
    reconnects."""

    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 2.0) -> None:
        self._address, self._timeout = (host, port), timeout
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._file: Any = None
        self._next_id = 0
        with self._lock:
            self._connect()

    def _connect(self) -> None:
        try:
            self._socket = socket.create_connection(self._address, timeout=self._timeout)
        except OSError as error:
            host, port = self._address
            raise DaemonNotAnswering(f"the daemon is not answering at {host}:{port}: {error}") from error
        self._file = self._socket.makefile("rwb")

    def _drop(self) -> None:
        for closable in (self._file, self._socket):
            if closable is not None:
                try:
                    closable.close()
                except OSError:
                    pass
        self._file = self._socket = None

    def call(self, method: str, **params: Any) -> Any:
        with self._lock:
            if self._file is None:
                self._connect()
            self._next_id += 1
            request_id = self._next_id
            try:
                self._file.write(
                    (json.dumps({"id": request_id, "method": method, "params": params}) + "\n").encode()
                )
                self._file.flush()
                line = self._file.readline()
                if not line:
                    raise ConnectionError("the daemon closed the connection")
                reply = json.loads(line)
            except (OSError, ValueError) as error:
                self._drop()
                raise DaemonNotAnswering(f"the daemon is not answering: {error}") from error
            if not isinstance(reply, dict) or reply.get("id") != request_id:
                self._drop()
                raise DaemonNotAnswering(f"a reply did not match request {request_id}, so the link was reset")
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def pause(self, seconds: float) -> None:
        time.sleep(max(0.0, min(POLL_PAUSE, seconds)))

    def close(self) -> None:
        with self._lock:
            self._drop()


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
