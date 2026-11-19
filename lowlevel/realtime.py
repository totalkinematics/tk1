"""Per-thread real-time scheduling for the daemon (Fable R2 SN2-2).

Only the control thread runs SCHED_FIFO, alone on its own core. Every other thread (the RPC server and its handlers,
the log writer, the IMU reader, the servo bus) stays at normal priority on the other cores. A policy or affinity set
for the whole service would be inherited by every thread, and under SCHED_FIFO threads of equal priority are not
time-sliced: the control thread would wait out each 70 to 85 ms log save, past the actuators' watchdog (S1 again).

Linux only: on Linux, pid 0 in sched_setaffinity and sched_setscheduler means the calling thread. The service unit
keeps LimitRTPRIO=50 so the call is allowed.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Scheduling:
    control_core: int = 3
    """The core the control thread runs on, alone. The N100 has cores 0 to 3."""
    priority: int = 40
    """SCHED_FIFO priority of the control thread; under the unit's LimitRTPRIO=50."""
    required: bool = True
    """Refuse to start the robot when the scheduling cannot be applied."""


class SchedulingRefused(RuntimeError):
    """The real-time scheduling could not be applied. Nothing was sent to the actuators."""


def _unsupported(os_module: Any) -> str | None:
    needed = ("sched_getaffinity", "sched_setaffinity", "sched_setscheduler", "SCHED_FIFO")
    if not all(hasattr(os_module, name) for name in needed):
        return "per-thread real-time scheduling needs Linux"
    return None


def pin_others(scheduling: Scheduling, os_module: Any = os) -> str | None:
    """Pin the calling thread, and every other live thread, to every core but the control core. Threads started later
    by the calling thread (RPC handlers) inherit its affinity. Returns why it could not, or None."""
    unsupported = _unsupported(os_module)
    if unsupported is not None:
        return unsupported
    cores = set(os_module.sched_getaffinity(0))
    others = cores - {scheduling.control_core}
    if scheduling.control_core not in cores or not others:
        return f"core {scheduling.control_core} is not one of this process's cores {sorted(cores)}, or it is the only one"
    try:
        os_module.sched_setaffinity(0, others)
        for thread in threading.enumerate():
            if thread is threading.current_thread() or thread.native_id is None:
                continue
            try:
                os_module.sched_setaffinity(thread.native_id, others)
            except ProcessLookupError:
                continue  # it ended meanwhile
    except OSError as error:
        return f"pinning the other threads to cores {sorted(others)} was refused: {error}"
    return None


def make_control_realtime(scheduling: Scheduling, os_module: Any = os) -> str | None:
    """Put the calling thread on the control core at SCHED_FIFO. Returns why it could not, or None."""
    unsupported = _unsupported(os_module)
    if unsupported is not None:
        return unsupported
    try:
        os_module.sched_setaffinity(0, {scheduling.control_core})
        os_module.sched_setscheduler(0, os_module.SCHED_FIFO, os_module.sched_param(scheduling.priority))
    except OSError as error:
        return (
            f"SCHED_FIFO {scheduling.priority} on core {scheduling.control_core} was refused: {error}. Run the daemon "
            "as the tk1-daemon service, or for the simulated timing check as tk1-timing (their LimitRTPRIO=50 allows "
            "it; a shell's limit is 0), or pass --no-realtime"
        )
    return None
