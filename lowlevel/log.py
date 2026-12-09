"""Run recorder. A real run and a simulated run write the same columns, so they can be plotted against each other."""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from lowlevel.hardware import ImuSample
    from spec.robot import Body


class LoggedRobot(Protocol):
    """Robot view required by `Recorder.add`: supervisor, joint states, and freshness-checked IMU."""

    supervisor: Any
    states: Mapping[str, Any]

    def fresh_imu(self, now: float | None = None) -> ImuSample | None: ...


class LoggedLoop(Protocol):
    """Control-loop view required by `Recorder.add`."""

    robot: LoggedRobot
    behaviour: Any
    targets: Any
    sent: Mapping[str, Any]

FLUSH_ROWS = 2500
"""Rows per chunk: 10 s at 250 Hz."""
QUEUE_CHUNKS = 8
"""Full chunks waiting for the writer. Past this the newest chunk is dropped and counted: the log may lose data, the
control loop may not wait."""

CLOSE_TIMEOUT = 5.0
"""Seconds close() waits to hand the writer its stop signal. A writer stuck on a save must not hang shutdown."""
JOIN_TIMEOUT = 30.0
"""Seconds close() waits for the writer to save what is queued."""

Save = Callable[[Path, dict[str, np.ndarray]], None]
"""Writes one chunk's arrays: `columns`; `data`, float32 rows; `time`, float64 seconds since the recorder's first row;
`start_wall`, `time.time()` at that row, to line the log up with mcp_calls.jsonl; `start_clock`, the hardware clock at
that row."""


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **arrays)


class Recorder:
    """Buffers one row per control tick and writes compressed .npz chunks: time, mode, command, state, IMU.

    `add` runs on the control thread inside the control period, so it only appends. Compressing a chunk takes tens of
    milliseconds (on the N100, more than the supervisor's 50 ms command timeout), so a writer thread stacks and saves it.
    zlib releases the GIL while it compresses, so the writer does not hold up the control thread either.

    Time is kept in float64 seconds since the first row. The robot's clock is seconds since boot, and in float32 that
    steps in 1 ms after 2.5 hours of uptime and gives two rows one time after 19 hours (Fable R2 SN2-8).
    """

    def __init__(self, folder: Path, body: Body, save: Save | None = None) -> None:
        self.names = [j.name for j in body.joints]
        self.folder = folder / time.strftime("%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.columns = np.array(self._column_names())
        self._save = save or _save_npz
        self._ncols = len(self.columns)
        self._buf = np.empty((FLUSH_ROWS, self._ncols), dtype=np.float32)
        self._times = np.empty(FLUSH_ROWS, dtype=np.float64)
        self._count = 0
        self._behaviour_ids: dict[object, float] = {}
        self._start: float | None = None
        """The hardware clock at the first row."""
        self.start_wall: float | None = None
        """time.time() at the first row."""
        self._lock = threading.Lock()
        self._chunk = 0
        self._queue: queue.Queue[tuple[Path, np.ndarray, np.ndarray, float, float] | None] = queue.Queue(
            maxsize=QUEUE_CHUNKS
        )
        self.dropped_chunks = 0
        """Chunks lost because the writer fell QUEUE_CHUNKS behind."""
        self.write_error: str | None = None
        """The first error saving a chunk (a full disk, say). Later chunks are still tried."""
        self.failed_chunks = 0
        """Chunks whose save raised."""
        self._writer = threading.Thread(target=self._write, name="recorder", daemon=True)
        self._writer.start()

    def _column_names(self) -> list[str]:
        columns = ["time", "behaviour", "running", "gx", "gy", "gz", "wx", "wy", "wz", "cmd_vx", "cmd_vy", "cmd_wz"]
        for name in self.names:
            columns += [f"{name}.{field}" for field in ("q", "dq", "tau", "temp", "q_cmd", "kp", "kd")]
        return columns

    def _write(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, data, times, start_clock, start_wall = item
            try:
                self._save(
                    path,
                    {
                        "columns": self.columns,
                        "data": data,
                        "time": times,
                        "start_wall": np.float64(start_wall),
                        "start_clock": np.float64(start_clock),
                    },
                )
            except Exception as error:  # a failed save loses that chunk, never the robot
                self.failed_chunks += 1
                if self.write_error is None:
                    self.write_error = f"{type(error).__name__}: {error}"

    def _take_chunk_locked(self) -> tuple[Path, np.ndarray, np.ndarray, float, float] | None:
        if not self._count:
            return None
        count = self._count
        data = self._buf[:count]
        times = self._times[:count]
        self._buf = np.empty((FLUSH_ROWS, self._ncols), dtype=np.float32)
        self._times = np.empty(FLUSH_ROWS, dtype=np.float64)
        self._count = 0
        path = self.folder / f"chunk{self._chunk:04d}.npz"
        self._chunk += 1
        start_clock = math.nan if self._start is None else self._start
        start_wall = math.nan if self.start_wall is None else self.start_wall
        return (path, data, times, start_clock, start_wall)

    def _enqueue(self, chunk: tuple[Path, np.ndarray, np.ndarray, float, float] | None) -> None:
        if chunk is None:
            return
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            self.dropped_chunks += 1

    def add(self, now: float, loop: LoggedLoop) -> None:
        with self._lock:
            if (self._start is None or not math.isfinite(self._start)) and math.isfinite(now):
                self._start, self.start_wall = now, time.time()
            start = self._start
        if start is not None and math.isfinite(start) and math.isfinite(now):
            delta = now - start
            elapsed = delta if math.isfinite(delta) else math.nan
        else:
            elapsed = math.nan
        robot = loop.robot
        imu = robot.fresh_imu(now) if hasattr(robot, "fresh_imu") else robot.imu
        behaviour = loop.behaviour
        b_id = self._behaviour_ids.get(behaviour)
        if b_id is None:
            self._behaviour_ids = {member: float(i) for i, member in enumerate(type(behaviour))}
            b_id = self._behaviour_ids[behaviour]
        states, sent_map = robot.states, loop.sent
        chunk: tuple[Path, np.ndarray, np.ndarray, float, float] | None = None
        with self._lock:
            row = self._buf[self._count]
            with np.errstate(over="ignore", invalid="ignore"):
                row[0] = elapsed
                row[1] = b_id
                row[2] = 1.0 if robot.supervisor.mode.value == "running" else 0.0
                if imu is not None:
                    gx, gy, gz = imu.gravity
                    wx, wy, wz = imu.gyro
                    row[3], row[4], row[5], row[6], row[7], row[8] = gx, gy, gz, wx, wy, wz
                else:
                    row[3:9] = 0.0
                vx, vy, wz_cmd = loop.targets.velocity
                row[9], row[10], row[11] = vx, vy, wz_cmd
                col = 12
                for name in self.names:
                    state = states[name]
                    row[col] = state.position
                    row[col + 1] = state.velocity
                    row[col + 2] = state.torque
                    row[col + 3] = state.temperature
                    sent = sent_map.get(name)
                    if sent is not None:
                        row[col + 4] = sent.position
                        row[col + 5] = sent.kp
                        row[col + 6] = sent.kd
                    else:
                        row[col + 4] = 0.0
                        row[col + 5] = 0.0
                        row[col + 6] = 0.0
                    col += 7
                if not np.isfinite(row).all():
                    row[~np.isfinite(row)] = np.float32(np.nan)
            self._times[self._count] = elapsed
            self._count += 1
            if self._count >= FLUSH_ROWS:
                chunk = self._take_chunk_locked()
        self._enqueue(chunk)

    def flush(self) -> None:
        """Hand the buffered rows to the writer. Never waits: a full queue drops the chunk and counts it."""
        with self._lock:
            chunk = self._take_chunk_locked()
        self._enqueue(chunk)

    def close(self) -> None:
        """Write what is buffered and wait for the writer to finish."""
        if not self._writer.is_alive():
            return
        self.flush()
        if self.dropped_chunks and self.write_error is None:
            self.write_error = f"{self.dropped_chunks} log chunks dropped: the writer fell behind"
        try:
            self._queue.put(None, timeout=CLOSE_TIMEOUT)
        except queue.Full:
            # the writer is stuck on a save: give up rather than hang shutdown (it is a daemon thread)
            self.write_error = self.write_error or "the log writer was stuck at shutdown: the last chunks were not saved"
            return
        self._writer.join(timeout=JOIN_TIMEOUT)
        if self._writer.is_alive():
            self.write_error = self.write_error or "the log writer timed out at shutdown: the last chunks were not saved"


def _chunk_key(path: Path) -> tuple[int, str]:
    stem = path.stem.removeprefix("chunk")
    return (int(stem), path.name) if stem.isdigit() else (sys.maxsize, path.name)


def load(folder: Path) -> tuple[list[str], np.ndarray]:
    """The columns and every row, as float64. The time column is the float64 `time` array where the chunks have it:
    seconds since the recorder's first row."""
    chunks = sorted(folder.glob("chunk*.npz"), key=_chunk_key)
    if not chunks:
        raise FileNotFoundError(f"no log chunks in {folder}")
    parts = [np.load(chunk, allow_pickle=False) for chunk in chunks]
    data = np.concatenate([p["data"] for p in parts]).astype(np.float64)
    if all("time" in p.files for p in parts):
        data[:, 0] = np.concatenate([p["time"] for p in parts])
    return [str(c) for c in parts[0]["columns"]], data
