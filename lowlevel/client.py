"""Client for the robot daemon. Skills and the MCP server use this and nothing lower."""

from __future__ import annotations

import json
import socket
from typing import Any, Protocol

from lowlevel.daemon import HOST, PORT


class RobotLink(Protocol):
    def call(self, method: str, **params: Any) -> Any: ...


class TcpLink:
    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 2.0) -> None:
        self._socket = socket.create_connection((host, port), timeout=timeout)
        self._file = self._socket.makefile("rwb")
        self._next_id = 0

    def call(self, method: str, **params: Any) -> Any:
        self._next_id += 1
        self._file.write(
            (json.dumps({"id": self._next_id, "method": method, "params": params}) + "\n").encode()
        )
        self._file.flush()
        reply = json.loads(self._file.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def close(self) -> None:
        self._file.close()
        self._socket.close()


class DirectLink:
    """Calls a daemon in the same process. Tests use it, with the same call path past the socket."""

    def __init__(self, daemon: Any) -> None:
        self._daemon = daemon

    def call(self, method: str, **params: Any) -> Any:
        return self._daemon.call(method, params)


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
