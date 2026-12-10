"""The robot daemon: the one process that owns the actuators.

It runs the control loop in a thread and answers a small JSON-lines RPC on localhost. Skills and the MCP
server are clients. They can ask for behaviours and targets. They cannot send joint commands or touch a
limit, because no such call exists here.

Usage: uv run python -m lowlevel.daemon --sim            (simulated robot, real time)
       uv run python -m lowlevel.daemon --real --harness (the robot, hanging in its harness)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import socketserver
import stat
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lowlevel.control import MIN_COMMAND, Behaviour, ControlLoop, Policy
from lowlevel.feetech import BUS_DOWN
from lowlevel.gravity import MAX_PAYLOAD_KG
from lowlevel.hardware import Hardware
from lowlevel.log import Recorder
from lowlevel.realtime import (
    SYSTEM,
    Scheduling,
    SchedulingRefused,
    lock_memory,
    make_control_realtime,
    pin_others,
)
from lowlevel.robot import pace_arm
from lowlevel.safety import LIMITS, TELEMETRY_FAILED, quaternion_valid
from lowlevel.safety import Mode as SafetyMode
from spec.robot import BODIES, SERVO_JOINTS

HOST, PORT = "127.0.0.1", 8765
MAX_RPC_LINE = 65536
"""Maximum bytes accepted for one JSON-lines RPC request under mlockall (tk1-ctrl-12)."""
RPC_LINE_TIMEOUT = 5.0
"""Seconds allowed to complete an already-started partial RPC line before dropping the connection."""
VELOCITY_HOLD = 0.5
"""Seconds a velocity request stays in force. A client that stops refreshing it stops the robot."""
STAND_DOWN_SECONDS = 2.0
"""Seconds the daemon damps every joint when it is stopped (systemctl stop, Ctrl-C) before it resets the actuators.
A reset actuator is limp: without this the arms drop from wherever they are, and legs drop into the hoist undamped
(Fable R3 R3-SW-4). Two seconds lowers a raised arm at the damping gain; the unit file allows 15 s for the stop."""
STOPPING = "the daemon is stopping"
WALK_NOT_ARMED = (
    "walking on legs needs an operator to arm it at the robot, with the robot in the hoist. Only a person at the robot "
    "can arm it: ask one. The hoist carries the robot on every walk until a fall test passes on hardware"
)
"""Why walk and set_velocity refuse on the robot's legs without a live arming (review 2026-12-01, TKS-5). A model reads
it, so it names no command (check 2026-12-02, CRC-1)."""
WALK_ARMING = Path("/run/tk1-walk-armed")
"""The operator's arming: the Unix time it runs out, in a file only root can write. `lowlevel.client arm-walk` writes it
through sudo, which asks for the password at the operator's terminal, so the robot user's SSH login, which a model
driving the robot holds, cannot arm walking (check 2026-12-02, CRC-1). /run is root's alone and is emptied at boot."""


def _finite_number(value: Any) -> float | None:
    """Convert real numeric `value` to a finite float, rejecting booleans, strings, non-numbers, overflow ints, and
    NaN/Inf (NEON-R13-5, CARBON-R13-5)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _clean(value: float | None, digits: int | None = None) -> float | None:
    """Return finite float (optionally rounded) or None so RPC replies never emit JSON NaN/Infinity."""
    if value is None or not math.isfinite(value):
        return None
    return float(value) if digits is None else round(float(value), digits)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace any non-finite float with None so allow_nan=False can never fail on telemetry."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj
def _simulated(hardware: Hardware) -> bool:
    """Whether `hardware` is the simulator. The robot's daemon never imports sim.world, so there nothing is."""
    world = sys.modules.get("sim.world")
    return world is not None and isinstance(hardware, world.SimRobot)


def _short_repr(value: Any, limit: int = 48) -> str:
    shown = repr(value)
    return shown if len(shown) <= limit else f"{shown[: limit - 3]}..."


def _parse_finite(value: Any) -> float | None:
    """Convert `value` to a finite float, or return None on bool, NaN, infinity, or integer overflow."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite_float(value: float | None, ndigits: int | None = None) -> float | None:
    """Return `value` (optionally rounded to `ndigits`) if finite, else None for strict RFC-8259 JSON."""
    if value is None:
        return None
    number = _parse_finite(value)
    if number is None:
        return None
    return number if ndigits is None else round(number, ndigits)


def non_finite(value: Any, path: str = "params") -> str | None:
    """The path of the first NaN or infinite number in an RPC's parameters, or None if every number is finite."""
    if hasattr(value, "tolist"):  # numpy scalars and arrays from in-process callers: np.float32 is not a float
        value = value.tolist()
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if isinstance(value, int) and not isinstance(value, bool):
        return None if _parse_finite(value) is not None else path
    if isinstance(value, str):  # handlers float() their numbers, and float("nan") is NaN
        try:
            number = float(value)
        except ValueError:
            return None
        return None if math.isfinite(number) else path
    if isinstance(value, dict):
        for key, item in value.items():
            bad = non_finite(item, f"{path}.{key}")
            if bad is not None:
                return bad
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            bad = non_finite(item, f"{path}[{index}]")
            if bad is not None:
                return bad
    return None


TICK_GAPS_KEPT = 2500
"""Wall-clock gaps between tick starts kept for the percentile: 10 s at 250 Hz."""


class TickTiming:
    """Wall-clock gaps between control tick starts (Fable R2 SN2-1), and how long each tick's own work took.

    The loop's own overrun counters use the hardware clock, which in simulation is simulated time, so a stalled tick
    there is never late. This measures what the machine actually did, on any hardware: the order-1 N100 check reads it.
    A gap says nothing about headroom (a tick of 3.9 ms and one of 0.4 ms both leave 4 ms gaps), so the work is timed
    too (review 2026-12-01, TKC-4).
    """

    def __init__(self) -> None:
        self.gaps: deque[float] = deque(maxlen=TICK_GAPS_KEPT)
        self.busy: deque[float] = deque(maxlen=TICK_GAPS_KEPT)
        self.largest = 0.0
        self.over_6ms = 0
        self.over_20ms = 0
        self._last: float | None = None

    def mark(self, now: float) -> None:
        if self._last is not None:
            gap = now - self._last
            self.gaps.append(gap)
            self.largest = max(self.largest, gap)
            self.over_6ms += gap > 0.006
            self.over_20ms += gap > 0.020
        self._last = now

    def snapshot(self) -> tuple[tuple[float, ...], tuple[float, ...], float, int, int]:
        """A copy to report from, cheap enough to take under the daemon's lock."""
        return tuple(self.gaps), tuple(self.busy), self.largest, self.over_6ms, self.over_20ms

    @staticmethod
    def report(snapshot: tuple[tuple[float, ...], tuple[float, ...], float, int, int]) -> dict[str, Any]:
        """The figures `status` shows, worked out from a snapshot with the lock released: the percentiles were 0.10 ms
        of status's 0.14 ms under the lock on a fast laptop (Neon review 2026-12-02, C11)."""
        gaps, busy_times, largest, over_6ms, over_20ms = snapshot
        p999 = float(np.percentile(np.asarray(gaps), 99.9)) if gaps else None
        busy = float(np.percentile(np.asarray(busy_times), 99.0)) if busy_times else None
        return {
            "tick_busy_p99_ms": _finite_float(None if busy is None else busy * 1000.0, 3),
            "tick_gap_max_ms": _finite_float(largest * 1000.0, 3),
            "tick_gap_p999_ms": _finite_float(None if p999 is None else p999 * 1000.0, 3),
            "tick_gaps_over_6ms": over_6ms,
            "tick_gaps_over_20ms": over_20ms,
        }


class Daemon:
    def __init__(
        self,
        hardware: Hardware,
        policy: Policy | None,
        balancing: bool = True,
        log_dir: Path | None = None,
        wall: Callable[[], float] = time.monotonic,
        scheduling: Scheduling | None = None,
        sched_os: Any = SYSTEM,
        walk_arming: bool | None = None,
        arming_file: Path = WALK_ARMING,
        arming_owner: int = 0,
    ) -> None:
        self.hardware = hardware
        self.walk_arming = not _simulated(hardware) if walk_arming is None else walk_arming
        """True on the robot: a legs body walks only while the operator's arming lasts. Left out, only the simulator is
        not gated, so a daemon built on any other hardware fails closed (check 2026-12-02, CRC-6)."""
        self.arming_file, self.arming_owner = arming_file, arming_owner
        """Where the operator's arming is read, and the uid that must own it: root on the robot, the test's own in tests."""
        self._walk_void_before = -math.inf
        """Unix time before which an arming file does not count: the daemon's start, the last trip or the last disarm."""
        self._walk_voided: set[tuple[int, int, int]] = set()
        """The arming files a void found in place, as (device, inode, mtime in ns): none of them counts again, whatever
        the wall clock reads, and a new arming renames a new file in (Neon re-check 2026-12-02, tk1-control-5 R5-1)."""
        self._void_walk_arming()  # a daemon restarted, by the harness unit's stop at C9 too, starts disarmed (R5-2)
        self.loop = ControlLoop(hardware, policy, balancing)
        self.lock = threading.Lock()
        self.running = False
        self._thread: threading.Thread | None = None
        self._velocity_until = 0.0
        self.recorder = Recorder(log_dir, hardware.body) if log_dir is not None else None
        self.calls: deque[tuple[float, str, dict]] = deque(maxlen=1000)
        """The latest RPC calls, for debugging. Bounded: skills poll status many times a second."""
        self.loop_error: str | None = None
        """The first exception a control period raised. Set once; standing and walking are refused until restart."""
        self.loop_errors = 0
        self.stop_count = 0
        """Stops requested over RPC. A skill that sees it change while running gives up."""
        self._wall = wall
        self.timing = TickTiming()
        """Wall-clock gaps between tick starts, whatever clock the hardware keeps."""
        self.scheduling = scheduling
        """Real-time scheduling for the control thread, or None to leave every thread at normal priority (SN2-2)."""
        self._sched_os = sched_os
        self.scheduling_error: str | None = None
        """Why the scheduling could not be applied, when it is not required."""
        self.stopping = False
        """Set by `stop`. From then on the robot is damped and nothing stands it."""
        self._shut_down = False
        """Set once `robot.shutdown()` / `hardware.close()` has run so late RPCs never touch reset/closed hardware."""

    def start(self, threaded: bool = True) -> None:
        """Start the actuators and the control thread. With `threaded=False` the caller drives time through `step`."""
        if threaded and self.scheduling is not None:
            self._start_realtime(self.scheduling)
            return
        self.loop.start()
        self.running = True
        if threaded:
            self._thread = threading.Thread(target=self._run, name="control", daemon=True)
            self._thread.start()

    def _start_realtime(self, scheduling: Scheduling) -> None:
        """Pin every other thread off the control core, start the control thread and let it make itself SCHED_FIFO on
        that core, and only then start the actuators. A refusal raises SchedulingRefused with nothing sent."""
        errors = [pin_others(scheduling, self._sched_os), lock_memory(self._sched_os)]
        applied, go = threading.Event(), threading.Event()

        def control() -> None:
            errors.append(make_control_realtime(scheduling, self._sched_os))
            applied.set()
            go.wait()
            if self.running:
                self._run()

        self._thread = threading.Thread(target=control, name="control", daemon=True)
        self._thread.start()
        if not applied.wait(5.0):
            errors.append("the control thread did not start")
        error = "; ".join(dict.fromkeys(e for e in errors if e is not None)) or None
        if error is not None and scheduling.required:
            go.set()  # running is still False: the thread ends without touching the robot
            self._thread.join(timeout=2.0)
            self._thread = None
            raise SchedulingRefused(f"real-time scheduling refused, nothing sent to the actuators: {error}")
        self.scheduling_error = error
        try:
            self.loop.start()
            self.running = True
            # What exists now is never collected again, so collections stay short (SN2-2). Garbage left now would be
            # frozen with it and never freed, so it goes first (Neon review 2026-12-02, M4). The cyclic collector stays
            # on: over 40,000 simulated ticks with status calls its pauses peaked at 0.44 ms against the 4 ms period
            # and it found no cycle to free, while switched off any cycle (an exception's traceback, say) would never
            # be freed.
            gc.collect()
            gc.freeze()
        except BaseException:
            self.running = False
            go.set()
            self._thread.join(timeout=2.0)
            self._thread = None
            raise
        go.set()

    def step(self, ticks: int = 1) -> None:
        for _ in range(ticks):
            self.loop.wait()  # outside the lock: RPC, stop included, must not queue behind a sleeping loop
            with self.lock:
                start = self._wall()
                self.timing.mark(start)  # the tick's real start: after the pace and any RPC holding the lock
                physics = getattr(self.hardware, "physics_seconds", 0.0)
                try:
                    now = self.hardware.now()
                    if not math.isfinite(now) or now > self._velocity_until:
                        self.loop.targets.velocity = (0.0, 0.0, 0.0)
                    self.loop.tick()
                    if self.recorder is not None:
                        self.recorder.add(self.hardware.now(), self.loop)
                except Exception as error:
                    self._latch(error)
                self._void_on_trip()
                # its own work, the recorder's included: the simulator's physics and pacing are not the robot's
                physics = getattr(self.hardware, "physics_seconds", 0.0) - physics
                self.timing.busy.append(max(0.0, self._wall() - start - physics))

    def _latch(self, error: Exception) -> None:
        """A control period raised. Damp, keep the first error for `status`, and refuse standing and walking until
        the daemon restarts. Later periods still run, damped, so the actuators see damping rather than silence for
        as long as the buses carry it. Call with the lock held."""
        self.loop_errors += 1
        if self.loop_error is None:
            self.loop_error = f"control loop error: {type(error).__name__}: {error}"
        self.loop.idle()
        self.loop.robot.supervisor.trip(self.loop_error)
        # the period's frames may have just gone out: let them leave first (Neon re-check 2026-12-02, tk1-control-4
        # R4-3), as Daemon.stop does; never abort emergency damping on a non-finite clock or pace() error (NEON-R12-2)
        pace_arm(self.hardware, best_effort=True)
        try:
            self.loop.robot.command(None)
        except Exception:
            pass  # the actuators' own CAN watchdogs take over

    def _run(self) -> None:
        while self.running:
            self.step()

    def stop(self, damp_seconds: float = 0.0) -> None:
        """Damp, keep damping for `damp_seconds`, then reset the actuators and save the log's tail.

        The control loop keeps its period through the stand-down, so the actuators see damping frames, not silence,
        and the log records it. `main` passes STAND_DOWN_SECONDS on every exit, SIGTERM included."""
        with self.lock:
            self.stopping = True
            loop = self.loop
            loop.targets.velocity = (0.0, 0.0, 0.0)
            loop.targets.arms.clear()
            loop.targets.servos.clear()
            loop.targets.payload.clear()
            loop.idle()
            loop.robot.supervisor.trip(STOPPING)
            # Now, not at the next control period. The last period's frames may have left a moment ago: let them
            # go first, so the damping does not find a full 10-frame queue (Neon review 2026-12-02, minor, NEON-R12-2)
            pace_arm(self.hardware, best_effort=True)
            try:
                loop.sent = loop.robot.command(None)
            except Exception:
                pass  # the control loop latches and names it; the actuators' own watchdogs are behind that
            try:
                loop.freeze_servos()  # after the damping, so a servo read that raises cannot hold it (Neon M3)
            except Exception:
                pass
        if damp_seconds > 0.0:
            self._stand_down(damp_seconds)
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            with self.lock:
                self.loop.idle()
                try:
                    pace_arm(self.hardware, best_effort=True)  # after the damping sent above (Neon minor, NEON-R12-2)
                    self.loop.robot.command(None)
                finally:
                    try:
                        self.loop.robot.shutdown()
                    finally:
                        self._shut_down = True
        finally:
            if self.recorder is not None:
                self.recorder.close()

    def _stand_down(self, seconds: float) -> None:
        """Let the loop send damping for `seconds` on the hardware clock. A control thread that has died ends the
        wait at once, and a clock that stopped ends it after three times as long on the wall clock."""
        if self._thread is None:
            self.step(math.ceil(seconds / self.loop.dt))
            return
        until, give_up = self.hardware.now() + seconds, self._wall() + 3.0 * seconds
        while self._thread.is_alive() and self.hardware.now() < until and self._wall() < give_up:
            time.sleep(0.01)

    def call(self, method: str, params: Mapping[str, Any]) -> Any:
        if not isinstance(method, str):
            raise ValueError("method must be a string")
        handler = getattr(self, f"rpc_{method}", None)
        if handler is None:
            raise ValueError(f"unknown method '{method}'")
        if not isinstance(params, Mapping) or not all(isinstance(k, str) for k in params):
            raise ValueError(f"{method}: params must be a mapping with string keys")
        bad = non_finite(params)
        if bad is not None:
            # min/max clamps pass NaN through as a limit, so a NaN would reach the robot as full speed or full range
            raise ValueError(f"{method}: {bad} is not a finite number")
        with self.lock:
            self.calls.append((self.hardware.now(), method, dict(params)))
            try:
                self.loop.check_diverged()
                result = handler(**params)
                timing = self.timing.snapshot() if method == "status" else None
            finally:
                self._void_on_trip()
        if timing is not None:
            result |= TickTiming.report(timing)  # off the lock the control thread waits on (Neon C11)
        return result

    def _void_on_trip(self) -> None:
        """A trip, a stop included, voids every arming made before it: the robot may have been unclipped since, and an
        arming made while it lasts never counts (CRC-6). Call with the lock held."""
        if self.loop.robot.supervisor.tripped:
            self._void_walk_arming()

    def _void_walk_arming(self) -> None:
        """Void every arming made before now. The file in place now is voided by its identity, not by comparing times:
        a wall clock stepped back (NTP) would otherwise revive it, set back before the trip (Neon review 2026-12-02, M1)
        or between the arming and the void (Neon re-check 2026-12-02, tk1-control-2 F2). The time line is the wall
        clock's now, never the file's time, so after a clock stepped back a new arming counts at once (tk1-control-5
        R5-1); it still refuses a file prepared before the void and moved in with its old time."""
        try:
            info = os.lstat(self.arming_file)
        except OSError:
            pass
        else:
            self._walk_voided.add((info.st_dev, info.st_ino, info.st_mtime_ns))
        self._walk_void_before = time.time()

    def rpc_status(self) -> dict[str, Any]:
        loop, robot = self.loop, self.loop.robot
        armed_until, not_armed = self._walk_arming() if self.walk_arming else (None, None)
        # A channel that errors reads as None here and is named in telemetry_error: status is how the operator finds
        # out which cable it is, so it must answer (Fable R3 R3-SW-9)
        errors: list[str] = []

        def read(what: Callable[[], Any]) -> Any:
            try:
                return what()
            except Exception as error:
                errors.append(f"{TELEMETRY_FAILED}: {type(error).__name__}: {error}")
                return None

        battery = read(self.hardware.battery)
        estop = read(self.hardware.estop_pressed)
        resistor_hot = read(getattr(self.hardware, "resistor_hot", lambda: None))
        board = read(getattr(self.hardware, "board_report", lambda: None))
        servos = read(self.hardware.servo_angles)
        link = read(self.hardware.imu_report) or {}
        joints = self.hardware.body.joints
        hottest = (
            max(joints, key=lambda j: robot.states[j.name].temperature)
            if joints and all(math.isfinite(robot.states[j.name].temperature) for j in joints)
            else None
        )
        raw_now = self.hardware.now()
        finite_now = raw_now if math.isfinite(raw_now) else None
        imu = robot.imu
        tilt = yaw = gravity = gyro = None  # C6 checks their signs; an invalid or stale sample reads as missing, never as NaN
        if imu is not None and finite_now is not None and robot.imu_is_fresh(finite_now):
            if quaternion_valid(imu.quaternion):
                raw_gravity = imu.gravity
                if all(math.isfinite(v) for v in raw_gravity):
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -raw_gravity[2]))))
                    gravity = [round(v, 4) for v in raw_gravity]
                w, x, y, z = imu.quaternion
                raw_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                if math.isfinite(raw_yaw):
                    yaw = raw_yaw
            if all(math.isfinite(v) for v in imu.gyro):
                gyro = [round(v, 4) for v in imu.gyro]
        grip_targets = {
            side: fv
            for side in loop.targets.held
            if (fv := _finite_float(loop.targets.servos.get(f"{side}_gripper"), 4)) is not None
        }
        return {
            "time": finite_now,
            "body": self.hardware.body.lower,
            "max_speed": list(loop.locomotion.max_speed),
            "gait_forward": getattr(self.hardware, "gait_forward", None),
            "behaviour": loop.behaviour.value,
            "safety": robot.supervisor.mode.value,
            "fault": robot.supervisor.reason,
            "simulation_diverged": bool(getattr(self.hardware, "diverged", False) or finite_now is None),
            "loop_threaded": self._thread is not None,
            "loop_alive": self._thread is not None and self._thread.is_alive(),
            "loop_error": self.loop_error,
            "loop_errors": self.loop_errors,
            "stop_count": self.stop_count,
            "epoch": robot.supervisor.epoch,
            "loop_overruns": loop.overruns,
            "loop_missed_periods": loop.missed_periods,
            "loop_overloaded": robot.supervisor.loop_overloaded,
            # The walk-to-stand handover (Fable R4): how long a walk with no command has waited for the legs to come
            # still, and how long the last one took. Past Limits.still_timeout, stand fails by name
            "settle_wait": _finite_float(loop.settle_wait(), 3),
            "settle_last": _finite_float(loop.settle_last, 3),
            "still_timeout": robot.supervisor.limits.still_timeout,
            "log_dropped_chunks": None if self.recorder is None else self.recorder.dropped_chunks,
            "log_error": None if self.recorder is None else self.recorder.write_error,
            "log_failed_chunks": None if self.recorder is None else self.recorder.failed_chunks,
            "pace_resyncs": getattr(self.hardware, "resyncs", None),
            "scheduling": None
            if self.scheduling is None
            else {
                "control_core": self.scheduling.control_core,
                "priority": self.scheduling.priority,
                "error": self.scheduling_error,
            },
            "wiring_fault": robot.supervisor.wiring_fault,
            "battery_cut": robot.supervisor.battery_cut,
            "tilt_degrees": _clean(tilt),
            "yaw": _clean(yaw),
            "gravity": gravity,
            "gyro": gyro,
            "imu_trim": getattr(self.hardware, "imu_trim", None),  # config/robot.yaml's level trim; None in simulation
            # How the IMU is arriving (Fable R3 R3-SN-13): the bridge sends 200 packets a second, and the supervisor
            # damps a balancing robot once the newest sample is 50 ms old
            "imu_age_ms": None
            if imu is None or finite_now is None or not math.isfinite(imu.time)
            else _finite_float((finite_now - imu.time) * 1000.0, 1),
            "imu_hz": link.get("imu_hz"),
            "imu_gaps": link.get("imu_gaps"),
            "imu_crc_drops": link.get("imu_crc_drops"),
            "imu_reopens": link.get("imu_reopens"),
            "imu_arrival_gap_max_ms": link.get("imu_arrival_gap_max_ms"),
            "emergency_stop": estop,
            "resistor_hot": resistor_hot,
            "telemetry_error": errors[0] if errors else robot.telemetry_error,
            "can_bad_frames": robot.bad_frames,
            "can_error_frames": read(getattr(self.hardware, "can_error_frames", lambda: None)),
            "power_board": board,
            "servo_faults": read(getattr(self.hardware, "servo_faults", dict)),
            "servo_errors": read(getattr(self.hardware, "servo_errors", dict)),
            "battery_volts": _finite_float(None if battery is None else battery.volts),
            "battery_age": None
            if battery is None or finite_now is None or not math.isfinite(battery.time)
            else _finite_float(finite_now - battery.time, 2),
            "hottest_joint": None
            if hottest is None
            else {"name": hottest.name, "celsius": _finite_float(robot.states[hottest.name].temperature)},
            # Each joint's share of its standstill overload allowance (Fable R4 R4-AC-1): the supervisor damps the
            # robot at overload_trip, and walk refuses to start above overload_walk
            "overload": {j.name: _finite_float(robot.supervisor.overload[j.name], 3) for j in joints},
            "overload_walk": robot.supervisor.limits.overload_walk,
            "overload_trip": robot.supervisor.limits.overload_trip,
            "velocity_command": [0.0 if (fv := _finite_float(v)) is None else fv for v in loop.targets.velocity],
            "walk_armed_until": armed_until,  # Unix time
            "walk_not_armed": not_armed,  # why no arming counts, for the operator's arm-walk; None if armed or not gated
            "payload": {side: fv for side, v in loop.targets.payload.items() if (fv := _finite_float(v)) is not None},
            "held": {side: fv for side, v in loop.targets.held.items() if (fv := _finite_float(v)) is not None},
            "held_heights": {
                side: fv for side, v in loop.targets.held_heights.items() if (fv := _finite_float(v)) is not None
            },
            "held_up": {side: list(vec) for side, vec in loop.targets.held_up.items()},
            "parked": {
                side: {
                    "spot": list(entry["spot"]),
                    "width": entry["width"],
                    "height": entry["height"],
                }
                for side, entry in loop.targets.parked.items()
            },
            "grip_targets": grip_targets,
            "dropped": sorted(loop.dropped),  # hands whose object slipped out; held and payload lost them (TKS-1)
            "joints": {
                j.name: {
                    "angle": angle,
                    "torque": _finite_float(robot.states[j.name].torque, 2),
                    "celsius": _finite_float(robot.states[j.name].temperature, 1),
                }
                for j in joints
                if (angle := _finite_float(robot.states[j.name].position, 4)) is not None
            },
            "servos": {
                name: fv for name, angle in (servos or {}).items() if (fv := _finite_float(angle, 3)) is not None
            },
        }

    def _broken(self) -> str | None:
        if self._shut_down or self.stopping:
            return f"{STOPPING}. Start it again."
        if self.loop_error is not None:
            return f"{self.loop_error}. Restart the daemon."
        if self._thread is not None and not self._thread.is_alive():
            return "the control thread has stopped. Restart the daemon."
        return None

    def rpc_stand(self, stop_count: int | None = None, epoch: int | None = None) -> dict[str, Any]:
        """Stand. A skill passes the stop_count and epoch it saw when it began, so a stop or safety trip that arrived
        since is never silently undone (Audit 2026-12-07, tk1-ctrl-4 / tk1-skills-mcp-1 / CROSS-04)."""
        supervisor = self.loop.robot.supervisor
        if stop_count is not None and (isinstance(stop_count, (bool, np.bool_)) or not isinstance(stop_count, int)):
            return {
                "ok": False,
                "reason": "stop_count must be an integer",
                "epoch": supervisor.epoch,
            }
        if epoch is not None and (isinstance(epoch, (bool, np.bool_)) or not isinstance(epoch, int)):
            return {
                "ok": False,
                "reason": "epoch must be an integer",
                "epoch": supervisor.epoch,
            }
        if stop_count is not None and stop_count != self.stop_count:
            return {
                "ok": False,
                "reason": "a stop was requested after this stand began. Call stand again to go on",
                "epoch": supervisor.epoch,
            }
        if epoch is not None and epoch != supervisor.epoch:
            return {
                "ok": False,
                "reason": "a trip or stand occurred after this skill began. Check status and call stand again to go on",
                "epoch": supervisor.epoch,
            }
        refused = self._broken() or self.loop.stand()
        return {"ok": refused is None, "reason": refused or "", "epoch": supervisor.epoch}

    def _walk_arming(self) -> tuple[float | None, str | None]:
        """The Unix time the operator's arming runs out, or None and why no arming counts (CRC-1)."""
        try:
            # O_NOFOLLOW refuses a symlink; O_NONBLOCK keeps a FIFO from hanging the daemon's lock
            fd = os.open(self.arming_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None, "not armed"
        except OSError as error:
            return None, f"{self.arming_file}: {error.strerror}"
        try:
            info = os.fstat(fd)
            text = os.read(fd, 64).decode(errors="replace") if stat.S_ISREG(info.st_mode) else ""
        finally:
            os.close(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != self.arming_owner or info.st_mode & 0o022:
            return None, f"{self.arming_file} is not a regular file only uid {self.arming_owner} can write"
        if (info.st_dev, info.st_ino, info.st_mtime_ns) in self._walk_voided or info.st_mtime <= self._walk_void_before:
            return None, "the arming was made before the daemon started, the last trip or the last disarm: stand, then arm"
        try:
            until = float(text)
        except ValueError:
            return None, f"{self.arming_file} does not hold a time"
        left = until - time.time()
        if not math.isfinite(left) or left <= 0.0:
            return None, "the arming has run out"
        if left > 60.0 * LIMITS.walk_arm_max_minutes:
            return None, f"the arming runs out more than {LIMITS.walk_arm_max_minutes:g} minutes from now"
        return until, None

    def _walk_unarmed(self) -> str | None:
        """Why walking is refused for want of an operator's arming, or None."""
        if not self.walk_arming or self.hardware.body.lower != "legs":
            return None
        return None if self._walk_arming()[0] is not None else WALK_NOT_ARMED

    def rpc_walk(self) -> dict[str, Any]:
        refused = self._broken() or self._walk_unarmed() or self.loop.walk()
        return {"ok": refused is None, "reason": refused or ""}

    def rpc_disarm_walk(self) -> dict[str, Any]:
        """End the operator's arming now. Anyone may: no call arms, only root's file does (CRC-1). The legs stop driving
        now, not when the velocity hold runs out 0.5 s later (Neon review 2026-12-02, M1)."""
        self._void_walk_arming()
        self._end_velocity()
        return {"ok": True, "reason": ""}

    def _end_velocity(self) -> None:
        self.loop.targets.velocity = (0.0, 0.0, 0.0)
        self._velocity_until = 0.0

    def rpc_stop(self) -> dict[str, Any]:
        """Damp every actuator now. Always allowed.

        Trips the supervisor as the e-stop does, so the neck and grippers freeze, a skill still running is refused,
        and only `stand` leaves the stop. Old arm and servo targets are dropped, so `stand` does not replay them; a
        gripper holding an object keeps its squeeze (TKC-8).
        Returns only after the damping command went out, not at the next control period.
        """
        loop = self.loop
        loop.targets.velocity = (0.0, 0.0, 0.0)
        loop.targets.arms.clear()
        holding = loop._holding_grippers()
        loop.targets.servos = {name: goal for name, goal in loop.targets.servos.items() if name in holding}
        loop.idle()
        loop.robot.supervisor.trip("stop requested")
        # Damp and count first, then the servos: a servo read that raised used to leave the joints on their last
        # command until the next period, and the stop uncounted (Neon review 2026-12-02, M3)
        self.stop_count += 1
        if self._shut_down:
            return {"ok": True, "reason": ""}
        errors: list[str] = []
        try:
            pace_arm(self.hardware, best_effort=True)  # after the period's frames, as Daemon.stop (R4-3, NEON-R12-2)
            loop.sent = loop.robot.command(None)
        except Exception as error:
            errors.append(f"damping command failed: {error}")
        try:
            loop.freeze_servos()  # now, not at the next control period
        except Exception as error:  # the joints are damped: say so, not a daemon error (tk1-control-2 F3)
            prefix = "servos not frozen" if errors else "actuators damped; servos not frozen"
            errors.append(f"{prefix}: {error}")
        return {"ok": True, "reason": "; ".join(errors)}

    def rpc_set_velocity(
        self, forward: float = 0.0, sideways: float = 0.0, turn: float = 0.0
    ) -> dict[str, Any]:
        if broken := self._broken():
            return {"ok": False, "reason": broken}
        diverged = self.loop.check_diverged()
        if diverged is not None:
            self._end_velocity()
            return {"ok": False, "reason": diverged}
        if self.loop.behaviour != Behaviour.WALK:
            return {"ok": False, "reason": "the robot is not moving under its own power"}
        blocked = self.loop.robot.board_block()
        if blocked is not None:
            if self.loop.robot.supervisor.mode == SafetyMode.RUNNING:
                self.loop.robot.supervisor.trip(blocked)
                self.loop.idle()
            self._end_velocity()
            return {"ok": False, "reason": blocked}
        unarmed = self._walk_unarmed()
        if unarmed is not None:  # an arming that runs out mid-walk: the legs settle now, not 0.5 s on (Neon M1)
            self._end_velocity()
            return {"ok": False, "reason": unarmed}
        overloaded = self.loop.robot.supervisor.overloaded()
        if overloaded is not None:
            return {"ok": False, "reason": overloaded}
        wanted_list: list[float] = []
        for param_name, val in (("forward", forward), ("sideways", sideways), ("turn", turn)):
            if isinstance(val, (bool, np.bool_)):
                return {"ok": False, "reason": f"{param_name} must be a number, not bool"}
            num = _finite_number(val)
            if num is None:
                return {"ok": False, "reason": f"{param_name} must be a finite number"}
            wanted_list.append(num)
        caps = self.loop.locomotion.max_speed
        limited = tuple(max(-cap, min(cap, value)) for value, cap in zip(wanted_list, caps, strict=True))
        if math.hypot(*limited) < MIN_COMMAND:
            limited = (0.0, 0.0, 0.0)
        self.loop.targets.velocity = limited
        self._velocity_until = self.hardware.now() + VELOCITY_HOLD
        return {"ok": True, "reason": "", "applied": list(limited)}

    def rpc_set_arms(self, angles: Mapping[str, float]) -> dict[str, Any]:
        if not isinstance(angles, Mapping) or not all(isinstance(k, str) for k in angles):
            return {"ok": False, "reason": "angles must be a mapping of joint names to finite numbers"}
        known = {j.name: j for j in self.loop._arm_joints}
        unknown = sorted(set(angles) - set(known))
        if unknown:
            return {"ok": False, "reason": f"not arm joints: {unknown}"}
        if broken := self._broken():
            return {"ok": False, "reason": broken}
        blocked = self.loop.robot.board_block()
        if blocked is not None:
            if self.loop.robot.supervisor.mode == SafetyMode.RUNNING:
                self.loop.robot.supervisor.trip(blocked)
                self.loop.idle()
            return {"ok": False, "reason": blocked}
        diverged = self.loop.check_diverged()
        if diverged is not None:
            return {"ok": False, "reason": diverged}
        if self.loop.behaviour not in (Behaviour.STAND, Behaviour.WALK):
            # a target set while stopped would survive into the next stand and swing the arm there
            return {"ok": False, "reason": "the robot is not standing. Call stand first"}
        applied: dict[str, float] = {}
        for name, value in angles.items():
            if isinstance(value, (bool, np.bool_)):
                return {"ok": False, "reason": f"{name} must be a number, not bool"}
            num = _finite_number(value)
            if num is None:
                return {"ok": False, "reason": f"{name} must be a finite number"}
            applied[name] = max(known[name].lower, min(known[name].upper, num))
        self.loop.targets.arms.update(applied)
        return {"ok": True, "reason": "", "applied": applied}

    def rpc_set_servos(self, angles: Mapping[str, float]) -> dict[str, Any]:
        if not isinstance(angles, Mapping) or not all(isinstance(k, str) for k in angles):
            return {"ok": False, "reason": "angles must be a mapping of joint names to finite numbers"}
        if broken := self._broken():
            return {"ok": False, "reason": broken}
        locked = self.loop.servo_lock()
        if locked is not None:
            return {"ok": False, "reason": locked}
        known = {s.name: s for s in SERVO_JOINTS}
        unknown = sorted(set(angles) - set(known))
        if unknown:
            return {"ok": False, "reason": f"not servo joints: {unknown}"}
        faulted = getattr(self.hardware, "servo_faults", dict)()
        limp = sorted(set(angles) & set(faulted))
        if limp:  # R3-SW-5: a limp servo ignores its goal, and a skill would read that as success
            named = "; ".join(f"{name} is limp: {faulted[name]}" for name in limp)
            if all(faulted[name].startswith(BUS_DOWN) for name in limp):  # R4-SW-8: the driver reopens the port itself
                return {"ok": False, "reason": f"{named}. The servos answer again by themselves once the port is back"}
            return {"ok": False, "reason": f"{named}. Check it with sysid.bench servo-scan, then restart the daemon"}
        applied: dict[str, float] = {}
        for name, value in angles.items():
            if isinstance(value, (bool, np.bool_)):
                return {"ok": False, "reason": f"{name} must be a number, not bool"}
            num = _finite_number(value)
            if num is None:
                return {"ok": False, "reason": f"{name} must be a finite number"}
            applied[name] = max(known[name].lower, min(known[name].upper, num))
        self.loop.targets.servos.update(applied)
        return {"ok": True, "reason": "", "applied": applied}

    def rpc_set_payload(self, side: str, kg: float | None = None) -> dict[str, Any]:
        """Tell the arm feed-forward what `side`'s hand holds, so a held object does not sag the arm (AR2-6).

        With `kg` left out, weigh it now from the arm's measured torques: call it with the arm still. Either way the
        mass is clamped to 0 to MAX_PAYLOAD_KG, the most a hand is sized for.
        """
        if broken := self._broken():
            return {"ok": False, "reason": broken, "applied": None, "measured": None}
        if side not in ("left", "right"):
            return {"ok": False, "reason": f"no hand '{side}': left or right", "applied": None, "measured": None}
        diverged = self.loop.check_diverged()
        if diverged is not None:
            return {"ok": False, "reason": diverged, "applied": None, "measured": None}
        measured = None
        if kg is None:
            if self.loop.behaviour not in (Behaviour.STAND, Behaviour.WALK):
                return {
                    "ok": False,
                    "reason": "the robot is not standing, so its arm cannot weigh anything",
                    "applied": None,
                    "measured": None,
                }
            if self.loop.robot.imu is not None and self.loop.robot.fresh_imu() is None:
                return {
                    "ok": False,
                    "reason": "cannot weigh payload: invalid, non-finite, or stale IMU reading",
                    "applied": None,
                    "measured": None,
                }
            measured = self.loop.weigh(side)
            value = _finite_number(measured)
            if value is None:
                return {"ok": False, "reason": "measured payload is not finite", "applied": None, "measured": None}
        else:
            if isinstance(kg, (bool, np.bool_)):
                return {"ok": False, "reason": "payload kg must be a number, not bool", "applied": None, "measured": None}
            value = _finite_number(kg)
            if value is None:
                return {"ok": False, "reason": "payload kg must be a finite number", "applied": None, "measured": None}
        applied = max(0.0, min(MAX_PAYLOAD_KG, value))
        if applied > 0.0:
            self.loop.targets.payload[side] = applied
        else:
            self.loop.targets.payload.pop(side, None)
        return {"ok": True, "reason": "", "applied": applied, "measured": _clean(measured)}

    def rpc_set_held(
        self,
        side: str,
        width: float | None = None,
        height: float | None = None,
        held_up: list[float] | None = None,
    ) -> dict[str, Any]:
        """Record that `side`'s hand has closed on an object `width` metres wide (and optionally `height` metres tall
        and in-hand world-up vector `held_up`) or, with `width` left out, that it holds nothing. The skills read it
        back from status, so what a hand holds survives a skill that ends early and a restart of the MCP server
        (Fable R3 R3-SW-6, OPUS-3, OPUS-R11-2)."""
        def _held_up_out() -> dict[str, list[float]]:
            return {s: list(v) for s, v in self.loop.targets.held_up.items()}

        def _held_out() -> dict[str, Any]:
            return {
                "held": {s: fv for s, v in self.loop.targets.held.items() if (fv := _finite_float(v)) is not None},
                "held_heights": {
                    s: fv for s, v in self.loop.targets.held_heights.items() if (fv := _finite_float(v)) is not None
                },
                "held_up": _held_up_out(),
            }

        if broken := self._broken():
            return {"ok": False, "reason": broken, **_held_out()}
        if side not in ("left", "right"):
            return {"ok": False, "reason": f"no hand '{side}': left or right", **_held_out()}
        w_val: float | None = None
        if width is not None:
            w_val = _finite_number(width)
            if w_val is None:
                return {"ok": False, "reason": "object width must be a finite number", **_held_out()}
            if w_val > 0.0:
                diverged = self.loop.check_diverged()
                if diverged is not None:
                    return {"ok": False, "reason": diverged, **_held_out()}
        h_val: float | None = None
        if height is not None:
            h_val = _finite_number(height)
            if h_val is None or h_val <= 0.0:
                return {"ok": False, "reason": "object height must be finite and positive", **_held_out()}
        refused = self.loop.set_held(side, w_val, h_val, held_up=held_up)
        if refused is not None:
            return {"ok": False, "reason": refused, **_held_out()}
        return {"ok": True, "reason": "", **_held_out()}

    def rpc_set_parked(
        self,
        side: str,
        spot: list[float] | None = None,
        width: float | None = None,
        height: float | None = None,
    ) -> dict[str, Any]:
        """Record or clear an empty arm parked beside an un-retractable obstacle so reconnects never lose parked-arm
        protection (CARBON-R9-1, OPUS-R9-1, NEON-R9-1)."""
        def _snapshot() -> dict[str, dict[str, Any]]:
            return {
                s: {"spot": list(e["spot"]), "width": e["width"], "height": e["height"]}
                for s, e in self.loop.targets.parked.items()
            }

        if broken := self._broken():
            return {"ok": False, "reason": broken, "parked": _snapshot()}
        if side not in ("left", "right"):
            return {"ok": False, "reason": f"no hand '{side}': left or right", "parked": _snapshot()}
        refused = self.loop.set_parked(side, spot, width=width, height=height)
        if refused is not None:
            return {"ok": False, "reason": refused, "parked": _snapshot()}
        return {"ok": True, "reason": "", "parked": _snapshot()}

    def rpc_phone_pose(self) -> list[float]:
        """Simulation only: the chest phone's camera pose, as the phone app reports it on the robot."""
        if broken := self._broken():
            raise RuntimeError(broken)
        pose = getattr(self.hardware, "phone_pose", None)
        if pose is None:
            raise ValueError("this hardware has no simulated phone")
        return pose()

    def rpc_camera(self, name: str, depth: bool | None = None) -> dict[str, Any]:
        """Simulation only: a rendered camera frame. On the robot the skills process opens the cameras itself."""
        if broken := self._broken():
            raise RuntimeError(broken)
        diverged = self.loop.check_diverged()
        if diverged is not None:
            raise RuntimeError(diverged)
        render = getattr(self.hardware, "render", None)
        if render is None:
            raise ValueError("this hardware has no rendered cameras")
        return render(name, depth=depth)


class _Handler(socketserver.StreamRequestHandler):
    max_line: int = MAX_RPC_LINE
    line_timeout: float = RPC_LINE_TIMEOUT

    def _next_line(self, buf: bytearray) -> bytes | None:
        deadline: float | None = None
        while True:
            newline = buf.find(b"\n")
            if newline != -1:
                line = bytes(buf[: newline + 1])
                del buf[: newline + 1]
                return line
            if len(buf) > self.max_line:
                raise OverflowError(f"request line exceeds {self.max_line} bytes")
            if buf:
                if deadline is None:
                    deadline = time.monotonic() + self.line_timeout
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("request line timed out")
                self.connection.settimeout(remaining)
            else:
                self.connection.settimeout(None)
            chunk = self.connection.recv(min(4096, self.max_line + 1 - len(buf)))
            if not chunk:
                return bytes(buf) if buf else None
            if not buf:
                deadline = time.monotonic() + self.line_timeout
            buf.extend(chunk)

    def handle(self) -> None:
        daemon: Daemon = self.server.daemon_ref  # type: ignore[attr-defined]
        buf = bytearray()
        while True:
            request_id = None
            try:
                line = self._next_line(buf)
            except OverflowError as error:
                reply = {"id": None, "error": f"ValueError: {error}"}
                try:
                    self.wfile.write((json.dumps(reply, allow_nan=False) + "\n").encode())
                    self.wfile.flush()
                except OSError:
                    pass
                return
            except (TimeoutError, OSError):
                return
            if not line:
                return
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("request must be a JSON object")
                raw_id = request.get("id")
                request_id = raw_id if non_finite(raw_id, "id") is None else None
                method = request.get("method")
                if not isinstance(method, str):
                    raise ValueError("request method must be a string")
                params = request.get("params", {})
                if not isinstance(params, Mapping):
                    raise ValueError(f"{method}: params must be a mapping")
                reply = {
                    "id": request_id,
                    "result": daemon.call(method, params),
                }
                payload = (json.dumps(_sanitize_json(reply), allow_nan=False) + "\n").encode()
            except Exception as error:
                reply = {"id": request_id, "error": f"{type(error).__name__}: {error}"}
                payload = (json.dumps(_sanitize_json(reply), allow_nan=False) + "\n").encode()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except OSError:
                return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, daemon: Daemon | None, host: str = HOST, port: int = PORT) -> None:
        """Binds at once. `main` binds before it builds any hardware and sets `daemon_ref` once the daemon runs."""
        super().__init__((host, port), _Handler)
        self.daemon_ref = daemon


STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
"""systemd's stop, Ctrl-C, and the hang-up a dropped SSH session sends a daemon started by hand: all three leave through
the stand-down (Fable R4 R4-SW-1, R4-SW-3)."""
GIL_SWITCH_INTERVAL = 0.0005
"""Seconds a thread may keep the interpreter while another waits. CPython's default is 5 ms, longer than the 4 ms control
period: the control thread is FIFO on its own core, but it still waits for the interpreter behind the log writer or an
RPC handler (Fable R4 R4-SW-2)."""


def _terminate(signum: int, frame: Any) -> None:
    """A stop signal leaves through the same path as Ctrl-C, once. Every stop signal is ignored from here on, before the
    exception is raised: `systemctl stop` can deliver SIGTERM twice within a millisecond, and a second
    KeyboardInterrupt raised while the first unwinds would skip the stand-down (Fable R4 R4-SW-1)."""
    for stop in STOP_SIGNALS:
        signal.signal(stop, signal.SIG_IGN)
    raise KeyboardInterrupt


def _bind(port: int) -> Server:
    try:
        return Server(None, port=port)
    except OSError as error:
        raise SystemExit(f"{HOST}:{port} is taken ({error}): a robot daemon is already running") from None


def refuse_if_running(port: int = PORT) -> None:
    """Raise SystemExit naming the daemon if one holds the RPC port, the same bind the daemon itself makes. The units'
    ExecStartPre: systemd reports a daemon that refuses the port only in its journal, after `systemctl start` has
    returned, while a failed ExecStartPre fails the start where the operator sees it."""
    _bind(port).server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--sim", action="store_true", help="run the simulated robot in real time")
    where.add_argument("--real", action="store_true", help="run the robot")
    where.add_argument(
        "--refuse-if-running",
        action="store_true",
        help="exit at once, with an error naming it if a daemon holds the RPC port. Every daemon unit runs this before "
        "it starts, so starting one fails while another runs instead of stopping it (Neon review 2026-12-02, C9)",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="walking policy, default assets/policies/walk.onnx if present",
    )
    parser.add_argument(
        "--body",
        choices=sorted(BODIES),
        default="legs",
        help="simulated lower module (the robot detects its own)",
    )
    parser.add_argument("--harness", action="store_true", help="feet off the floor: ignore tilt")
    parser.add_argument("--log", type=Path, default=Path("logs/runs"))
    parser.add_argument("--port", type=int, default=PORT, help="RPC port on localhost (tests pass 0 for a free one)")
    parser.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="control thread SCHED_FIFO alone on core 3, other threads on cores 0 to 2 (Linux). On by default with "
        "--real, where a refusal stops the daemon; --realtime with --sim reports a refusal in status instead",
    )
    args = parser.parse_args()
    if args.refuse_if_running:
        refuse_if_running(args.port)
        return
    realtime = args.real if args.realtime is None else args.realtime
    scheduling = Scheduling(required=bool(args.real)) if realtime else None

    # Bind before building any hardware: a second daemon must fail here, before it scans a bus or sends a frame.
    # Failing after start() would damp and reset the actuators under the daemon already running (SW7). Before the
    # policy loads, too: onnxruntime's import and the policy take a second or two, and a unit started then would pass
    # --refuse-if-running and fail later, quietly (Neon re-check 2026-12-02, tk1-control-1 F2).
    server = _bind(args.port)
    port = server.server_address[1]
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy

    path = args.policy or (DEFAULT_POLICY if DEFAULT_POLICY.exists() else None)
    policy = OnnxPolicy(path) if path is not None else None
    with server:
        if args.sim:
            from sim.world import SimRobot

            hardware: Hardware = SimRobot(body=BODIES[args.body], realtime=True)
        else:
            from can import CanError

            from lowlevel import powerboard, real
            from lowlevel.bus import ActuatorsBusy, BusError

            try:
                hardware = real.RealHardware()
            except ActuatorsBusy as busy:
                raise SystemExit(f"refused, nothing sent: {busy}") from None
            except (BusError, RuntimeError, ValueError, OSError, CanError) as error:
                # A bus that refuses frames, a lower module that cannot be told, a setting the robot cannot run with,
                # a USB device that is not plugged in (pyserial and python-can name the port or channel): one line
                # that names the cause, not a traceback (Fable R3 R3-SW-1, R4 R4-SW-8). No actuator was enabled.
                try:
                    power_channel = real.RealConfig.load().power_channel
                except Exception:
                    power_channel = powerboard.POWER_CHANNEL
                owed = powerboard.load_key_cycle_owed(channel=power_channel)
                if owed is not None:
                    print(f"WARNING: {owed}", flush=True)
                readback_lost = powerboard.readback_lost_of(error)
                if readback_lost is not None:
                    print(f"WARNING: {readback_lost}", flush=True)
                raise SystemExit(f"refused to start, no actuator enabled: {error}") from None
            report = hardware.board_report() or {}
            owed = report.get("key_cycle_owed")
            if owed is not None:
                print(f"WARNING: {owed}", flush=True)
            readback_lost = report.get("readback_lost")
            if readback_lost is not None:
                print(f"WARNING: {readback_lost}", flush=True)
        balancing = hardware.body.floating and not args.harness
        daemon = Daemon(
            hardware, policy, balancing=balancing, log_dir=args.log, scheduling=scheduling
        )
        sys.setswitchinterval(GIL_SWITCH_INTERVAL)
        # Before the actuators start and before the banner anyone waits for: Python's default for SIGTERM and SIGHUP
        # ends the process without running `finally`, no damping and no log tail (SW8, Fable R4 R4-SW-1)
        for stop in STOP_SIGNALS:
            signal.signal(stop, _terminate)
        refused: SchedulingRefused | None = None
        try:
            try:
                daemon.start()
            except SchedulingRefused as error:
                refused = error  # nothing was sent: no stand-down
            else:
                server.daemon_ref = daemon
                print(f"robot daemon on {HOST}:{port}, {hardware.body.lower}, policy: {path or 'none'}", flush=True)
                if daemon.loop.robot.supervisor.tripped:
                    print(f"WARNING: started damped: {daemon.loop.robot.supervisor.reason}", flush=True)
                if daemon.scheduling_error is not None:
                    print(f"WARNING: running without real-time scheduling: {daemon.scheduling_error}")
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            for stop in STOP_SIGNALS:
                signal.signal(stop, signal.SIG_IGN)  # a second signal must not cut the stand-down short
            if refused is None:
                print(f"stopping: damping for {STAND_DOWN_SECONDS:g} s, then resetting the actuators", flush=True)
                daemon.stop(STAND_DOWN_SECONDS)
            elif getattr(daemon, "recorder", None) is not None:
                daemon.recorder.close()
            server.server_close()
            lock = getattr(daemon, "lock", None)
            if lock is not None:
                with lock:
                    daemon._shut_down = True
                    hardware.close()
            else:
                hardware.close()
        if refused is not None:
            raise SystemExit(str(refused))


if __name__ == "__main__":
    main()
