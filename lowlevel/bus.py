"""CAN frames and the buses that carry them.

The control code talks to `Bus`. On the robot that is SocketCAN through the RobStride USB-CAN hub,
which shows up as can0..can4. In simulation and in tests it is an in-process bus with simulated
actuators on the other end, so the same control code runs against both.
"""

from __future__ import annotations

import fcntl
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Frame:
    """One CAN 2.0B frame with a 29-bit identifier."""

    can_id: int
    data: bytes

    def __post_init__(self) -> None:
        if not 0 <= self.can_id < 1 << 29:
            raise ValueError(f"CAN id {self.can_id:#x} does not fit in 29 bits")
        if len(self.data) > 8:
            raise ValueError(f"{len(self.data)} data bytes do not fit in a CAN 2.0 frame")


class BusError(Exception):
    """A frame could not be sent: the interface is down, or its transmit queue is full because nothing on the bus
    acknowledges frames, as when a limb's trunk cable is pulled."""


ACTUATOR_LOCK = Path("/run/lock/tk1-actuators.lock")
"""Held by the one process allowed to command the actuators: the daemon, or a bench command that moves one."""


class ActuatorsBusy(RuntimeError):
    """Another process holds the actuators."""


def claim_actuators(path: Path | None = None) -> int:
    """Take the actuator lock, or raise ActuatorsBusy naming its holder. Returns the descriptor to release.

    Taken before any CAN socket opens, so a second daemon or a bench command started beside a running robot fails
    before it sends a frame (SW7). The kernel drops the lock when the process exits, however it exits.
    """
    if path is None:
        lock = ACTUATOR_LOCK
        path = lock if lock.parent.is_dir() else Path(tempfile.gettempdir()) / lock.name
    # The daemon runs as root under systemd, whose umask made the file 0644 in sticky /run/lock: every later bench
    # command as the robot user failed to open it for writing. Created 0666 whatever the umask, and one that cannot be
    # written is still locked, read-only (flock needs no write access) (Neon review 2026-12-02, minor).
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        writable = True
    except PermissionError:
        fd, writable = os.open(path, os.O_RDONLY), False
    else:
        try:
            os.fchmod(fd, 0o666)
        except PermissionError:
            pass  # another user's file: it stays as they made it
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        holder = os.read(fd, 32).decode(errors="replace").strip() or "unknown"
        os.close(fd)
        raise ActuatorsBusy(
            f"another process (pid {holder}) holds the actuators. Stop it first (sudo systemctl stop tk1-daemon)"
        ) from None
    if writable:
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
    return fd


def release_actuators(fd: int) -> None:
    os.close(fd)


class Bus(Protocol):
    def send(self, frame: Frame) -> None:
        """Queue one frame. Raises BusError, and nothing else, if it cannot be sent."""
        ...

    def receive(self) -> list[Frame]:
        """The frames that have arrived since the last call, oldest first, at most RECEIVE_MAX of them. Never
        blocks."""
        ...

    def close(self) -> None: ...


RECEIVE_MAX = 256
"""Frames one SocketCanBus.receive reads at most. A 4 ms control period on a 1 Mbit/s bus holds about 30; the drain
had no bound, so a node babbling faster than Python reads would have held the control loop in one call (Neon review
2026-12-02, M7). What is left is read in the next call."""


class SocketCanBus:
    """A Linux SocketCAN interface. Bring it up first: ip link set can0 up type can bitrate 1000000."""

    def __init__(self, channel: str) -> None:
        import can

        self._can = can
        self.channel = channel
        self._bus = can.Bus(interface="socketcan", channel=channel, receive_own_messages=False)
        self.error_frames = 0
        """Error frames the controller reported (bus-off, error-passive, overflow): counted for status, never parsed."""

    def send(self, frame: Frame) -> None:
        message = self._can.Message(arbitration_id=frame.can_id, data=frame.data, is_extended_id=True)
        try:
            self._bus.send(message)
        except (self._can.CanError, OSError, ValueError) as error:
            raise BusError(f"{self.channel}: {error}") from error

    def receive(self) -> list[Frame]:
        """At most RECEIVE_MAX messages read; `more` says whether it stopped at that bound, not on an empty socket."""
        frames = []
        self.more = True
        for _ in range(RECEIVE_MAX):
            try:
                message = self._bus.recv(timeout=0.0)
            except (self._can.CanError, OSError, ValueError) as error:  # one error type for callers, as send has (RL-1, Deep W2 m1)
                raise BusError(f"{self.channel}: {error}") from error
            if message is None:
                self.more = False
                break
            if message.is_error_frame:
                self.error_frames += 1  # dropped uncounted before (M7)
            elif message.is_extended_id and not message.is_remote_frame:  # a remote frame carries no data (M7)
                frames.append(Frame(message.arbitration_id, bytes(message.data)))
        return frames

    def close(self) -> None:
        self._bus.shutdown()


SENT_KEEP = 4096
"""Frames a LocalBus keeps in `sent` for tests to read. A long simulated run sends about a thousand frames a second on
legs; keeping all of them grew the process 1 MB a second and its garbage-collection pauses without limit (Fable R2
SN2-7)."""


class Node(Protocol):
    """Something on a simulated bus that answers frames, such as a simulated actuator."""

    def handle(self, frame: Frame) -> list[Frame]: ...


class LocalBus:
    """An in-process bus. Frames sent by the host go to every node, and their replies queue for the host."""

    def __init__(self, nodes: list[Node] | None = None) -> None:
        self.nodes: list[Node] = list(nodes or [])
        self._inbox: deque[Frame] = deque()
        self.sent: deque[Frame] = deque(maxlen=SENT_KEEP)
        """The newest SENT_KEEP frames sent, oldest dropped first."""
        self.connected = True
        """Set False to model a pulled cable: frames vanish in both directions."""
        self.fail_sends = False
        """Set True to model a bus nothing acknowledges: send raises BusError, as SocketCAN does once its transmit
        queue fills."""

    def send(self, frame: Frame) -> None:
        if self.fail_sends:
            raise BusError("simulated bus: transmit queue full, no node acknowledges")
        self.sent.append(frame)
        if not self.connected:
            return
        for node in self.nodes:
            self._inbox.extend(node.handle(frame))

    def clear(self) -> None:
        """Forget every frame sent and every reply not yet read, as a bus powered up afresh holds none."""
        self._inbox.clear()
        self.sent.clear()

    def receive(self) -> list[Frame]:
        frames = list(self._inbox) if self.connected else []
        self._inbox.clear()
        return frames

    def close(self) -> None:
        self.nodes.clear()
