"""Stopping the daemon damps the robot, stands it down and saves the log's tail (Fable R3 R3-SW-4).

SIGTERM is what `systemctl stop` sends. It used to end Python without running `finally`: no damping frame, the
actuators limp on their own watchdog 0.1 s later, and up to 10 s of log lost, the part that says why the operator
stopped.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from lowlevel import daemon as daemon_module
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


def _start(log_dir: Path) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", "lowlevel.daemon", "--sim", "--body", "stand", "--port", "0", "--log", str(log_dir)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    banner = process.stdout.readline()
    assert re.search(r"robot daemon on 127\.0\.0\.1:\d+", banner), banner
    return process


def _stood_down(process: subprocess.Popen, log_dir: Path) -> str | None:
    """None if the daemon left through its stand-down and saved a log chunk, else what went wrong."""
    try:
        output, _ = process.communicate(timeout=STAND_DOWN_SECONDS + 20.0)
    except subprocess.TimeoutExpired:
        process.kill()
        return "it did not exit"
    chunks = list(log_dir.rglob("*.npz"))
    if process.returncode != 0 or "stopping: damping" not in output or not chunks:
        return f"exit {process.returncode}, {len(chunks)} log chunk(s), output: {output[-300:]!r}"
    return None


SECOND_SIGNAL_AFTER = 50e-6
"""Seconds between the two SIGTERMs. `systemctl stop` under `uv run` delivered two a fraction of a millisecond apart;
at 50 us the second skipped the stand-down in 6 of 12 and 1 of 12 measured runs (Fable R4 R4-SW-1)."""


@pytest.mark.slow
def test_a_second_sigterm_right_behind_the_first_never_skips_the_stand_down(tmp_path):
    failures = []
    for batch in range(4):  # 20 runs, five at a time: each is a second of start and 2 s of stand-down
        started = []
        for index in range(batch * 5, batch * 5 + 5):
            folder = tmp_path / str(index)
            started.append((index, _start(folder), folder))
        try:
            for index, process, _ in started:
                time.sleep(0.3 + 0.007 * index)  # a different point of the serve loop each run
                os.kill(process.pid, signal.SIGTERM)
                until = time.perf_counter() + SECOND_SIGNAL_AFTER
                while time.perf_counter() < until:
                    pass
                os.kill(process.pid, signal.SIGTERM)
            for index, process, folder in started:
                problem = _stood_down(process, folder)
                if problem is not None:
                    failures.append(f"run {index}: {problem}")
        finally:
            for _, process, _ in started:
                process.kill()
                process.stdout.close()
    assert not failures, failures


@pytest.fixture
def signals_restored():
    saved = {stop: signal.getsignal(stop) for stop in daemon_module.STOP_SIGNALS}
    interval = sys.getswitchinterval()
    yield
    for stop, handler in saved.items():
        signal.signal(stop, handler)
    sys.setswitchinterval(interval)


def test_the_stop_handler_ignores_every_stop_signal_before_it_raises(signals_restored):
    """What closes the race above for certain: a handler that only raised left the signals live until main's
    `finally`, and a second one landing while the first unwound raised KeyboardInterrupt inside that `finally`."""
    for stop in daemon_module.STOP_SIGNALS:
        signal.signal(stop, daemon_module._terminate)
    with pytest.raises(KeyboardInterrupt):
        daemon_module._terminate(signal.SIGTERM, None)
    assert {signal.SIGTERM, signal.SIGINT, signal.SIGHUP} <= set(daemon_module.STOP_SIGNALS)
    assert all(signal.getsignal(stop) == signal.SIG_IGN for stop in daemon_module.STOP_SIGNALS)


def test_a_stop_signal_during_start_up_still_stands_down(tmp_path, monkeypatch, capsys, signals_restored):
    """The handler used to be installed after `daemon.start()` and the banner, so a `systemctl restart` during
    start-up, or a test that signalled as soon as it read the banner, met Python's default: killed, no stand-down."""

    def unhandled(signum, frame):
        raise AssertionError("no stop handler was installed before the daemon started")

    signal.signal(signal.SIGTERM, unhandled)
    start = daemon_module.Daemon.start

    def start_then_signal(self, threaded=True):
        start(self, threaded)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)  # the handler runs here, before start returns to main

    monkeypatch.setattr(daemon_module.Daemon, "start", start_then_signal)
    monkeypatch.setattr(daemon_module, "STAND_DOWN_SECONDS", 0.2)
    monkeypatch.setattr("sys.argv", ["daemon", "--sim", "--body", "stand", "--port", "0", "--log", str(tmp_path)])
    daemon_module.main()
    output = capsys.readouterr().out
    assert "stopping: damping" in output and "robot daemon on" not in output
    assert list(tmp_path.rglob("*.npz")), "the log's tail was saved"


@pytest.mark.slow
def test_sighup_takes_the_same_way_out_as_sigterm(tmp_path):
    """Fable R4 R4-SW-3: a daemon started by hand over SSH gets SIGHUP when the session drops, and Python's default
    for it ends the process at once: every joint limp, undamped, no log tail."""
    process = _start(tmp_path)
    try:
        process.send_signal(signal.SIGHUP)
        assert _stood_down(process, tmp_path) is None
    finally:
        process.kill()
        process.stdout.close()
