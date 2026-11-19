"""A telemetry channel that errors, and a feedback frame that cannot be read, must not hide the robot's state
(Fable R3 R3-SW-9, R3-SW-10)."""

from __future__ import annotations

import pytest

from lowlevel import robstride as rs
from lowlevel.bus import BusError, Frame
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, STAND

ARM = ARM_JOINTS[0]


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def _down():
    raise BusError("can4: Network is down")


@pytest.mark.slow
def test_status_and_stand_answer_while_the_power_board_channel_errors(rig, monkeypatch):
    sim, daemon, robot = rig
    assert robot.stand().ok
    monkeypatch.setattr(sim, "battery", _down)
    daemon.step(5)
    status = daemon.call("status", {})  # raised BusError before the fix
    assert status["safety"] == "damping"
    assert "can4: Network is down" in status["fault"]
    assert "can4: Network is down" in status["telemetry_error"]
    assert status["battery_volts"] is None and status["battery_age"] is None
    refused = daemon.call("stand", {})  # raised too
    assert not refused["ok"] and "can4: Network is down" in refused["reason"]
    monkeypatch.undo()
    daemon.step(5)
    assert daemon.call("status", {})["telemetry_error"] is None
    assert robot.stand().ok, "no restart needed once the channel answers"


@pytest.mark.slow
def test_a_feedback_frame_that_cannot_be_read_is_dropped_and_counted(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    node = sim.actuators[ARM.name]
    good = node._feedback()
    unknown_mode = Frame(good.can_id | (3 << 22), good.data)  # mode bits 3: the manual defines 0, 1 and 2
    short = Frame(good.can_id, good.data[:6])
    sim.buses[ARM.can_bus]._inbox.extend([unknown_mode, short])
    daemon.step(5)
    status = daemon.call("status", {})
    assert status["loop_error"] is None, "one odd frame latched a loop error until the daemon restarted"
    assert status["can_bad_frames"] == 2
    assert status["safety"] == "running"
    assert rs.Mode.RUN == node.mode
