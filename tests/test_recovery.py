"""After a real stop cuts motor power, power-clear and stand recover the robot with no daemon restart (review finding
F4). The simulated actuators lose power with the branch, come back in reset mode and forget their CAN watchdog."""

from __future__ import annotations

import pytest

from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.safety import LIMITS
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


def test_power_clear_then_stand_needs_no_restart(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    sim.estop = True
    sim.power_latched = True  # the board latches the stop, as the real one does
    daemon.step(50)
    assert daemon.call("status", {})["safety"] == "damping"
    assert all(node.mode == rs.Mode.RESET and node.can_timeout == 0.0 for node in sim.actuators.values())
    sim.estop = False
    daemon.step(10)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "motor power is off" in refused["reason"]
    sim.power_latched = False  # power-clear
    daemon.step(10)
    assert robot.stand().ok
    assert all(node.mode == rs.Mode.RUN for node in sim.actuators.values())
    assert all(node.can_timeout == pytest.approx(LIMITS.actuator_watchdog) for node in sim.actuators.values()), (
        "the CAN watchdog is armed again"
    )


def test_a_joint_with_a_fault_is_not_re_enabled(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    daemon.call("stop", {})
    node = next(iter(sim.actuators.values()))
    node.faults.add("overtemperature")
    node.mode = rs.Mode.RESET
    daemon.step(5)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "fault" in refused["reason"]
    assert node.faults == {"overtemperature"} and node.mode == rs.Mode.RESET
