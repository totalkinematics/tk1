"""Run recorder. A real run and a simulated run write the same columns, so they can be plotted against each other."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lowlevel.control import ControlLoop
    from spec.robot import Body

FLUSH_ROWS = 2500


class Recorder:
    """Buffers one row per control tick and writes compressed .npz chunks: time, mode, command, state, IMU."""

    def __init__(self, folder: Path, body: Body) -> None:
        self.names = [j.name for j in body.joints]
        self.folder = folder / time.strftime("%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self._rows: list[np.ndarray] = []
        self._chunk = 0

    def add(self, now: float, loop: ControlLoop) -> None:
        robot = loop.robot
        imu = robot.imu
        row = [
            now,
            float(list(type(loop.behaviour)).index(loop.behaviour)),
            float(robot.supervisor.mode.value == "running"),
        ]
        row += list(imu.gravity) + list(imu.gyro) if imu is not None else [0.0] * 6
        row += list(loop.targets.velocity)
        for name in self.names:
            state, sent = robot.states[name], loop.sent.get(name)
            row += [state.position, state.velocity, state.torque, state.temperature]
            row += [sent.position, sent.kp, sent.kd] if sent is not None else [0.0, 0.0, 0.0]
        self._rows.append(np.asarray(row, dtype=np.float32))
        if len(self._rows) >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        columns = [
            "time",
            "behaviour",
            "running",
            "gx",
            "gy",
            "gz",
            "wx",
            "wy",
            "wz",
            "cmd_vx",
            "cmd_vy",
            "cmd_wz",
        ]
        for name in self.names:
            columns += [f"{name}.{field}" for field in ("q", "dq", "tau", "temp", "q_cmd", "kp", "kd")]
        np.savez_compressed(
            self.folder / f"chunk{self._chunk:04d}.npz", columns=np.array(columns), data=np.stack(self._rows)
        )
        self._rows.clear()
        self._chunk += 1

    def close(self) -> None:
        self.flush()


def load(folder: Path) -> tuple[list[str], np.ndarray]:
    chunks = sorted(folder.glob("chunk*.npz"))
    if not chunks:
        raise FileNotFoundError(f"no log chunks in {folder}")
    parts = [np.load(chunk, allow_pickle=False) for chunk in chunks]
    return [str(c) for c in parts[0]["columns"]], np.concatenate([p["data"] for p in parts])
