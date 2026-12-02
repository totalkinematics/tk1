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


class _StallingPhone:
    """A phone whose first pose read hangs 2.5 s, as a name lookup for a phone that is not there does, then fails; every
    later call fails at once (the QUIET window). Driven through a SteppingLink, the hang lets the daemon run on."""

    def __init__(self, daemon: Daemon) -> None:
        self.daemon, self.reads = daemon, 0

    def pose(self):
        self.reads += 1
        if self.reads == 1:
            self.daemon.step(round(2.5 / self.daemon.loop.dt))
        raise ConnectionError("the phone is not answering")

    def depth(self):
        raise ConnectionError("the phone is not answering")


def test_a_stall_longer_than_the_velocity_hold_does_not_end_the_walk() -> None:
    """Review 2026-12-01, TKS-3: the legs took the stand hold during the stall, every later set_velocity was refused
    unread, and walk_to stepped in place to 'timed out before reaching the goal', 2 cm from where it began."""
    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    phone = _StallingPhone(daemon)
    robot = Robot(SteppingLink(daemon), phone=phone)
    try:
        assert robot.stand().ok
        start = sim.base_position().copy()
        outcome = robot.walk_to(1.0)
        moved = float(sim.base_position()[0] - start[0])
    finally:
        daemon.stop()
    assert phone.reads >= 1, "the stall happened"
    assert outcome.ok, outcome.detail
    assert moved > 0.75, f"walked {moved:.2f} m of 1 m"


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
