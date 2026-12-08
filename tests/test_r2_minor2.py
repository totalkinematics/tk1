"""Second minor batch: F8 (say argument injection), R2-10/S5 (gravity and gyro in status), and the H-F4 edge cases
the re-check found untested (non-finite yaw, phone pose and listen)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.daemon import Daemon
from lowlevel.hardware import ImuSample
from sim.world import SimRobot
from skills import speech
from skills.robot import Robot
from spec.robot import STAND


def test_say_gives_espeak_the_text_on_stdin(monkeypatch):  # F8
    calls = []
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)

    class _FakePopen:
        def __init__(self, args, **kwargs):
            self._args = args
            self._kwargs = kwargs
            self.pid = 999999
            self.returncode = 0

        def communicate(self, input=None, timeout=None):
            calls.append((self._args, self._kwargs | {"input": input}))
            return (b"", b"")

    monkeypatch.setattr(speech.subprocess, "Popen", _FakePopen)
    text = "--write-file=/home/robot/.ssh/authorized_keys"
    assert speech.say(text) == "espeak-ng"
    (args, kwargs), = calls
    assert args == ["espeak-ng", "--stdin"]
    assert kwargs["input"] == text.encode()


@pytest.mark.parametrize("seconds", [math.nan, math.inf, -math.inf])
def test_listen_refuses_a_non_finite_duration(seconds):  # H-F4 edge
    with pytest.raises(ValueError):
        speech.listen(seconds)


@pytest.fixture
def daemon():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield daemon
    daemon.stop()


@pytest.mark.slow
def test_status_reports_gravity_and_gyro_upright(daemon):  # R2-10, S5
    daemon.step(10)
    status = daemon.call("status", {})
    assert status["gravity"] is not None and status["gravity"][2] < -0.9, status["gravity"]
    assert status["gyro"] is not None and len(status["gyro"]) == 3


@pytest.mark.slow
def test_a_non_finite_imu_sample_reads_as_missing(daemon):  # H-F4 edge
    nan = math.nan
    daemon.loop.robot.imu = ImuSample(daemon.hardware.now(), (nan, nan, nan, nan), (nan, 0.0, 0.0))
    status = daemon.call("status", {})
    assert status["yaw"] is None
    assert status["tilt_degrees"] is None
    assert status["gravity"] is None and status["gyro"] is None


class _NanPhone:
    def pose(self):
        return np.full((4, 4), np.nan)


class _NoLink:
    def call(self, method: str, **params):
        raise AssertionError(f"no daemon call expected, got {method}")

    def pause(self, seconds: float) -> None:
        pass


def test_a_non_finite_phone_pose_falls_back_to_dead_reckoning():  # H-F4 edge
    robot = Robot(_NoLink(), phone=_NanPhone())
    assert robot._on_floor({"neck_pan": 0.0, "neck_tilt": 0.0}) is None
