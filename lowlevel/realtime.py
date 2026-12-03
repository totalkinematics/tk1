"""Per-thread real-time scheduling for the daemon (Fable R2 SN2-2).

Only the control thread runs SCHED_FIFO, alone on its own core. Every other thread (the RPC server and its handlers,
the log writer, the IMU reader, the servo bus) stays at normal priority on the other cores. A policy or affinity set
for the whole service would be inherited by every thread, and under SCHED_FIFO threads of equal priority are not
time-sliced: the control thread would wait out each 70 to 85 ms log save, past the actuators' watchdog (S1 again).

Linux only: on Linux, pid 0 in sched_setaffinity and sched_setscheduler means the calling thread. The service unit
keeps LimitRTPRIO=50 so the call is allowed, and LimitMEMLOCK=infinity so the daemon may lock its memory.
"""

from __future__ import annotations

import ctypes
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


MCL_CURRENT, MCL_FUTURE, MCL_ONFAULT = 1, 2, 4
"""mlockall's flags, from Linux's <asm-generic/mman-common.h>."""


class _System:
    """The os module's scheduling calls, and mlockall, which os does not wrap. Tests pass a stand-in instead."""

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def mlockall(self, flags: int) -> None:
        if ctypes.CDLL(None, use_errno=True).mlockall(flags) != 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number))


SYSTEM = _System()


def _unsupported(os_module: Any) -> str | None:
    needed = ("sched_getaffinity", "sched_setaffinity", "sched_setscheduler", "SCHED_FIFO")
    if not all(hasattr(os_module, name) for name in needed):
        return "per-thread real-time scheduling needs Linux"
    return None


def pin_others(scheduling: Scheduling, os_module: Any = SYSTEM) -> str | None:
    """Pin the calling thread, and every other live thread, to every core but the control core. Threads started later
    by the calling thread (RPC handlers) inherit its affinity. Returns why it could not, or None.

    Every thread of the process is in /proc/self/task, also those a native library started that Python does not know:
    OpenBLAS starts its pool when numpy is imported. Walking threading.enumerate() left those on every core, the control
    core included (Neon review 2026-12-02, M4)."""
    unsupported = _unsupported(os_module)
    if unsupported is not None:
        return unsupported
    cores = set(os_module.sched_getaffinity(0))
    others = cores - {scheduling.control_core}
    if scheduling.control_core not in cores or not others:
        return f"core {scheduling.control_core} is not one of this process's cores {sorted(cores)}, or it is the only one"
    try:
        os_module.sched_setaffinity(0, others)
        caller = threading.get_native_id()
        for task in os_module.listdir("/proc/self/task"):
            if int(task) == caller:
                continue
            try:
                os_module.sched_setaffinity(int(task), others)
            except ProcessLookupError:
                continue  # it ended meanwhile
    except OSError as error:
        return f"pinning the other threads to cores {sorted(others)} was refused: {error}"
    return None


def lock_memory(os_module: Any = SYSTEM) -> str | None:
    """Keep the daemon's memory in RAM (mlockall), so the control thread never waits for a page read back from swap
    (Neon review 2026-12-02, M4). MCL_ONFAULT locks each page when it is first touched instead of all at once: with
    MCL_FUTURE alone every new thread's 8 MB stack would be filled in when it starts, and an RPC handler starts one
    per connection. But MCL_ONFAULT applies to MCL_CURRENT too, so pages already mapped and not yet touched (cold
    code in onnxruntime, numpy, a fault branch) were read in on the control thread at first use: a first call with
    MCL_CURRENT alone faults in and locks everything mapped now, before the control thread starts (Neon re-check
    2026-12-02, tk1-control-4 R4-4). Returns why it could not, or None."""
    unsupported = _unsupported(os_module)
    if unsupported is not None:
        return unsupported
    try:
        os_module.mlockall(MCL_CURRENT)
        os_module.mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT)
    except OSError as error:
        return (
            f"locking the daemon's memory was refused: {error}. Run the daemon as the tk1-daemon service, or for the "
            "simulated timing check as tk1-timing (their LimitMEMLOCK=infinity allows it; a shell's limit is 8 MB), "
            "or pass --no-realtime"
        )
    return None


def make_control_realtime(scheduling: Scheduling, os_module: Any = SYSTEM) -> str | None:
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
