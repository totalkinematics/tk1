"""Stopping the daemon damps the robot, stands it down and saves the log's tail (Fable R3 R3-SW-4).

SIGTERM is what `systemctl stop` sends. It used to end Python without running `finally`: no damping frame, the
actuators limp on their own watchdog 0.1 s later, and up to 10 s of log lost, the part that says why the operator
stopped.
"""

from __future__ import annotations

import re
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lowlevel import log
from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.daemon import STAND_DOWN_SECONDS, Daemon
from lowlevel.safety import DAMPING_KD
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, STAND

ROOT = Path(__file__).resolve().parent.parent
ARM = ARM_JOINTS[0]


@pytest.mark.slow
def test_a_stand_down_damps_for_its_whole_time_before_any_actuator_is_reset():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    assert Robot(SteppingLink(daemon)).stand().ok
    bus = sim.buses[ARM.can_bus]
    bus.sent.clear()
    began = sim.now()
    daemon.stop(damp_seconds=0.5)
    assert sim.now() - began >= 0.5 - 1e-6
    assert not daemon.call("stand", {})["ok"], "nothing stands a robot whose daemon is stopping"
    kinds = [
        rs.split_identifier(frame.can_id)[0] for frame in bus.sent if frame.can_id & 0xFF == ARM.can_id
    ]
    assert rs.Type.STOP in kinds
    before_reset = kinds[: kinds.index(rs.Type.STOP)]
    assert before_reset.count(rs.Type.CONTROL) >= 100, "0.5 s of damping frames at 250 Hz before the reset"
    damping = [
        rs.parse_control(frame, ARM.actuator.can)
        for frame in bus.sent
        if frame.can_id & 0xFF == ARM.can_id and rs.split_identifier(frame.can_id)[0] == rs.Type.CONTROL
    ]
    assert all(command.kp == 0.0 for command in damping)
    assert damping[-1].kd == pytest.approx(DAMPING_KD[ARM.actuator.model], rel=0.01)


@pytest.mark.slow
def test_sigterm_damps_and_leaves_the_last_short_log_chunk(tmp_path):
    process = subprocess.Popen(
        [sys.executable, "-m", "lowlevel.daemon", "--sim", "--body", "stand", "--port", "0", "--log", str(tmp_path)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        banner = process.stdout.readline()
        assert re.search(r"robot daemon on 127\.0\.0\.1:\d+", banner), banner
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=STAND_DOWN_SECONDS + 20.0)
    finally:
        process.kill()
        process.stdout.close()
    assert process.returncode == 0, "SIGTERM ends the daemon through its own exit path"
    runs = [folder for folder in tmp_path.iterdir() if folder.is_dir()]
    assert len(runs) == 1
    columns, data = log.load(runs[0])
    assert 0 < len(data) < log.FLUSH_ROWS, "the chunk on disk is the short one buffered when the signal arrived"
    span = data[-1, 0] - data[0, 0]
    assert span >= STAND_DOWN_SECONDS * 0.9, f"the log covers the damped stand-down, got {span:.2f} s"
    assert not np.any(data[:, columns.index("running")])
