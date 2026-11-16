"""Skills against the simulated robot, through the daemon's RPC: the path a model's tool calls take."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills import kinematics
from skills.robot import Robot
from skills.vision import LinkCameras
from spec.robot import DIMENSIONS

pytestmark = pytest.mark.slow


@pytest.fixture
def rig():
    sim = SimRobot()
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    yield sim, daemon, Robot(link, LinkCameras(link))
    daemon.stop()


def test_rpc_refuses_what_it_should(rig) -> None:
    _, daemon, robot = rig
    assert daemon.call("set_velocity", {"forward": 5.0})["ok"] is False, "no velocity while not walking"
    assert daemon.call("walk", {})["ok"] is False, "no walking without a policy"
    assert daemon.call("set_arms", {"angles": {"left_knee": 1.0}})["ok"] is False, (
        "legs are not reachable through set_arms"
    )
    with pytest.raises(ValueError):
        daemon.call("set_limits", {"max_tilt": 3.0})
    assert robot.stand().ok
    applied = daemon.call("set_arms", {"angles": {"left_elbow": -9.0}})["applied"]["left_elbow"]
    assert applied == pytest.approx(-2.2), "arm targets are clamped to the joint range"


def test_stand_then_stop(rig) -> None:
    sim, _, robot = rig
    assert robot.stand().ok
    assert robot.status()["behaviour"] == "stand" and sim.tilt() < math.radians(5.0)
    assert robot.stop().ok
    assert robot.status()["behaviour"] == "idle"


def test_arm_reaches_a_point_while_the_robot_stands(rig) -> None:
    sim, _, robot = rig
    assert robot.stand().ok
    target = np.array([0.24, 0.20, 0.20])
    angles = kinematics.solve("left", target, {})
    assert angles is not None
    assert kinematics.grip_point("left", angles) == pytest.approx(target, abs=0.005)
    robot._move_arm("left", angles, seconds=3.0)
    base = sim.data.body("base")
    reached = base.xmat.reshape(3, 3).T @ (sim.data.site("left_grip").xpos - base.xpos)
    assert reached == pytest.approx(target, abs=0.03), "gravity sag on the arm should stay under 3 cm"
    assert sim.tilt() < math.radians(6.0), "reaching forward must not tip the standing robot"


def test_pick_refuses_out_of_reach_and_when_not_standing(rig) -> None:
    _, _, robot = rig
    assert "standing still" in robot.pick(0.2, 0.2, 0.2).detail
    assert robot.stand().ok
    far = robot.pick(1.5, 0.2, 0.2)
    assert not far.ok and "reach" in far.detail


def test_pick_reports_an_empty_hand(rig) -> None:
    _, _, robot = rig
    assert robot.stand().ok
    outcome = robot.pick(0.24, 0.20, 0.20)
    assert not outcome.ok and "holds nothing" in outcome.detail
    assert robot.place(0.2, 0.2, 0.2).detail == "neither hand holds anything"


def test_locate_finds_the_floor_where_the_head_is_looking(rig) -> None:
    sim, daemon, robot = rig
    try:
        sim.render("depth")
    except Exception as error:
        pytest.skip(f"no OpenGL context for the simulated cameras: {error}")
    assert robot.stand().ok
    daemon.call("set_servos", {"angles": {"neck_tilt": 0.6}})
    robot._wait(1.5)
    located = robot.locate(320, 300)
    assert located.ok, located.detail
    point = located.data
    base = sim.data.body("base")
    world = base.xpos + base.xmat.reshape(3, 3) @ np.array([point["x"], point["y"], point["z"]])
    assert world[2] == pytest.approx(0.0, abs=0.02), "the located point must lie on the floor"
    assert 0.3 < point["x"] < 1.5 and abs(point["y"]) < 0.1
    left_of_centre = robot.locate(200, 300).data
    assert left_of_centre["y"] > point["y"] + 0.05, "a pixel left of centre is to the robot's left"
    assert robot.look("head").shape == (480, 640, 3)
    assert DIMENSIONS.eye_baseline > 0


def test_the_arm_solver_never_reaches_into_the_torso() -> None:
    assert kinematics.solve("left", np.array([0.0, 0.05, 0.25]), {}) is None
    reach = kinematics.solve("left", np.array([0.24, 0.20, 0.20]), {})
    assert reach is not None and not kinematics.inside_torso(kinematics.elbow_point("left", reach))
