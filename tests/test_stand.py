"""The whole stack on the simulated robot: buses, actuators, supervisor and control loop, standing on the floor."""

from __future__ import annotations

import math

import pytest

from lowlevel.control import Behaviour, ControlLoop
from lowlevel.safety import Mode
from sim.world import SimRobot
from spec.robot import DIMENSIONS, JOINTS

pytestmark = pytest.mark.slow


def test_robot_stands_for_ten_seconds() -> None:
    sim = SimRobot()
    loop = ControlLoop(sim)
    loop.start()
    assert loop.stand() is None
    start_height = sim.base_height()
    loop.run(10.0)
    assert loop.robot.supervisor.mode == Mode.RUNNING, loop.robot.supervisor.reason
    assert loop.behaviour == Behaviour.STAND
    assert sim.tilt() < math.radians(5.0)
    assert sim.base_height() == pytest.approx(start_height, abs=0.02)
    assert sim.base_height() > 0.9 * DIMENSIONS.hip_height
    for joint in JOINTS:
        assert abs(sim.joint_torque(joint.name)) < joint.actuator.stall_torque, (
            f"{joint.name} is over its continuous torque while standing"
        )


def test_idle_robot_sinks_slowly_on_damping() -> None:
    sim = SimRobot()
    loop = ControlLoop(sim)
    loop.start()
    loop.run(0.4)
    assert loop.behaviour == Behaviour.IDLE
    assert all(command.kp == 0.0 for command in loop.sent.values())
    assert sim.base_height() > 0.25, "damping should lower the robot, not drop it"


def test_estop_during_stand_ends_in_damping() -> None:
    sim = SimRobot()
    loop = ControlLoop(sim)
    loop.start()
    assert loop.stand() is None
    loop.run(3.0)
    sim.estop = True
    loop.run(0.1)
    assert loop.behaviour == Behaviour.IDLE and "emergency stop" in loop.robot.supervisor.reason
