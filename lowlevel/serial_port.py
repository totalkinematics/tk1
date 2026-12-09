"""Shared serial-port opener for the IMU bridge, bus servos, and bench CLI."""

from __future__ import annotations

import errno


def is_serial_busy(error: BaseException) -> bool:
    """Whether a serial open failure indicates lock/device contention rather than a missing or unreadable port."""
    if isinstance(error, BlockingIOError):
        return True
    err_no = getattr(error, "errno", None)
    if err_no in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EBUSY):
        return True
    return "exclusively lock" in str(error).lower()


def open_exclusive(port: str, baudrate: int, *, timeout: float):
    """Open a serial port with pyserial's `exclusive=True` (advisory `fcntl.flock`, `LOCK_EX | LOCK_NB`).

    Because pyserial 3.5+ implements `exclusive=True` via advisory `fcntl.flock` rather than kernel `TIOCEXCL`,
    this refuses other exclusive pyserial openers (such as a running daemon alongside a bench command), not
    arbitrary non-locking openers like `cat` or `screen` (OPUS-R3-7).
    """
    import serial

    return serial.Serial(port, baudrate, timeout=timeout, exclusive=True)
