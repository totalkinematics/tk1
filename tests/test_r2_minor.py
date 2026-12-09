"""Minor findings from the re-check of 25dcd1d and Fable R2: M-1/C-2-NEW, R2-7, R2-9, H-NEW-1 to H-NEW-3."""

from __future__ import annotations

import enum
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lowlevel import log
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon, non_finite
from lowlevel.safety import WAKING, Supervisor
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def _cut_and_restore(sim, daemon) -> None:
    sim.estop = True
    sim.power_latched = True
    daemon.step(50)
    sim.estop = False
    sim.power_latched = False
    daemon.step(10)


@pytest.mark.slow
def test_a_joint_that_never_answers_is_named_then_reported_missing(rig):  # M-1, C-2-NEW
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut_and_restore(sim, daemon)
    name, node = next(iter(sim.actuators.items()))
    node.handle = lambda frame: []  # a broken lead: frames go out, nothing comes back
    code = next(j.code for j in sim.body.joints if j.name == name)
    first = daemon.call("stand", {})
    assert not first["ok"] and first["reason"].startswith(WAKING) and code in first["reason"], first
    daemon.step(round(1.2 / daemon.loop.dt))
    second = daemon.call("stand", {})
    assert not second["ok"] and not second["reason"].startswith(WAKING), second
    assert name in second["reason"] or code in second["reason"], second


@pytest.mark.slow
def test_a_telemetry_read_error_trips_and_keeps_damping(rig, monkeypatch):  # R2-7
    sim, daemon, robot = rig
    assert robot.stand().ok

    def down():
        raise OSError("can4: network is down")

    monkeypatch.setattr(sim, "motor_power", down)
    daemon.step(5)
    supervisor = daemon.loop.robot.supervisor
    assert supervisor.tripped and "telemetry read failed" in supervisor.reason and "can4" in supervisor.reason
    assert daemon.loop_error is None, "the control period did not raise"
    assert daemon.loop.sent and all(command.kp == 0.0 for command in daemon.loop.sent.values())
    assert daemon.call("stop", {})["ok"]


def test_a_stop_before_the_first_stand_says_so_and_moves_the_epoch_once():  # R2-9
    supervisor = Supervisor()
    supervisor.trip("stop requested")
    supervisor.trip("CAN bus 1: test")
    assert supervisor.tripped and supervisor.reason == "stop requested"
    assert supervisor.epoch == 1


def test_non_finite_sees_numpy_numbers():  # H-NEW-3
    assert non_finite({"forward": np.float32("nan")}) == "params.forward"
    assert non_finite({"angles": np.array([0.1, np.inf])}) == "params.angles[1]"
    assert non_finite({"forward": np.float64(0.2), "turn": np.int64(1)}) is None


class _Behaviour(enum.Enum):
    IDLE = 0


def _body():
    return SimpleNamespace(joints=[SimpleNamespace(name="a"), SimpleNamespace(name="b")])


def _loop():
    state = SimpleNamespace(position=0.1, velocity=0.0, torque=0.0, temperature=30.0)
    robot = SimpleNamespace(
        imu=None,
        fresh_imu=lambda now=None: None,
        supervisor=SimpleNamespace(mode=SimpleNamespace(value="running")),
        states={"a": state, "b": state},
    )
    return SimpleNamespace(
        robot=robot, behaviour=_Behaviour.IDLE, targets=SimpleNamespace(velocity=(0.0, 0.0, 0.0)), sent={}
    )


def test_close_reports_dropped_chunks(tmp_path):  # H-NEW-2
    release = threading.Event()

    def stuck(path, arrays):
        release.wait(10.0)

    recorder = log.Recorder(tmp_path, _body(), save=stuck)
    loop = _loop()
    for i in range((log.QUEUE_CHUNKS + 3) * log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    assert recorder.dropped_chunks >= 1
    release.set()
    recorder.close()
    assert recorder.write_error is not None and "dropped" in recorder.write_error


def test_close_reports_a_writer_that_outlives_the_join(tmp_path, monkeypatch):  # H-NEW-1
    release = threading.Event()

    def stuck(path, arrays):
        release.wait(10.0)

    monkeypatch.setattr(log, "JOIN_TIMEOUT", 0.2)
    recorder = log.Recorder(tmp_path, _body(), save=stuck)
    loop = _loop()
    for i in range(log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    time.sleep(0.1)  # the writer takes the chunk and sticks on it; the queue has room for the stop signal
    start = time.monotonic()
    recorder.close()
    assert time.monotonic() - start < 2.0
    assert recorder.write_error is not None and "timed out" in recorder.write_error
    release.set()
