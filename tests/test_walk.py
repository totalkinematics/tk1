"""The shipped walking policy, driven the way a model drives it: skills over the daemon's RPC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.world import SimRobot
from skills.robot import Robot

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no trained policy")]


@pytest.fixture
def robot_and_sim():
    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    yield Robot(SteppingLink(daemon)), sim
    daemon.stop()


def _yaw(sim: SimRobot) -> float:
    m = sim.data.body("base").xmat
    return math.atan2(m[3], m[0])


def test_walk_to_a_point_and_turn(robot_and_sim) -> None:
    robot, sim = robot_and_sim
    assert robot.stand().ok
    start = sim.base_position().copy()
    outcome = robot.walk_to(1.0, 0.3)
    assert outcome.ok, outcome.detail
    moved = sim.base_position() - start
    assert np.linalg.norm(moved[:2] - np.array([1.0, 0.3])) < 0.25, (
        f"dead reckoning ended {moved[:2]} from the start"
    )
    before = _yaw(sim)
    assert robot.turn(60.0).ok
    turned = math.degrees((_yaw(sim) - before + math.pi) % (2 * math.pi) - math.pi)
    assert turned == pytest.approx(60.0, abs=15.0)
    assert robot.status()["safety"] == "running"
