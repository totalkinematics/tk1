"""The wheeled base: it drives where it is told, steers to goals off to the side, and cannot be tipped by a stop."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import ControlLoop
from lowlevel.daemon import Daemon
from lowlevel.robot import detect_body
from lowlevel.safety import Mode
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import Robot
from spec.robot import ARM_JOINTS, WHEELS
from tests.test_modules import _buses, _no_wait

pytestmark = pytest.mark.slow


def _driving() -> tuple[SimRobot, ControlLoop]:
    sim = SimRobot(body=WHEELS)
    loop = ControlLoop(sim)
    loop.start()
    assert loop.stand() is None
    loop.run(2.5)
    assert loop.walk() is None
    return sim, loop


def _yaw(sim: SimRobot) -> float:
    m = sim.data.body("base").xmat
    return math.atan2(m[3], m[0])


def test_wheel_actuators_answering_mean_the_wheeled_base() -> None:
    assert detect_body(_buses((*WHEELS.lower_joints, *ARM_JOINTS)), _no_wait) == WHEELS


def test_it_drives_forward_and_turns_as_commanded() -> None:
    sim, loop = _driving()
    start = sim.base_position()
    loop.targets.velocity = (0.4, 0.0, 0.0)
    loop.run(3.0)
    moved = sim.base_position() - start
    assert moved[0] == pytest.approx(0.4 * 3.0 - 0.4**2 / (2 * 0.5), abs=0.12)
    assert abs(moved[1]) < 0.03
    before = _yaw(sim)
    loop.targets.velocity = (0.0, 0.0, 0.8)
    loop.run(3.0)
    turned = (_yaw(sim) - before + math.pi) % (2 * math.pi) - math.pi
    commanded = 0.8 * 3.0 - 0.8**2 / (2 * 1.5)
    assert 0.75 * commanded < turned < 1.05 * commanded, (
        "turning in place lags its command; walk_to closes the loop on yaw"
    )
    assert loop.robot.supervisor.mode == Mode.RUNNING


@pytest.mark.parametrize("how", ["trip", "reverse"])
def test_no_stop_tips_it(how: str) -> None:
    sim, loop = _driving()
    loop.targets.velocity = (0.5, 0.0, 0.0)
    loop.run(3.0)
    if how == "trip":
        loop.idle()
    else:
        loop.targets.velocity = (-0.5, 0.0, 0.0)
    worst = 0.0
    for _ in range(750):
        loop.tick()
        worst = max(worst, sim.tilt())
    assert math.degrees(worst) < 5.0


def test_walk_to_steers_a_wheeled_base_to_a_goal_off_to_the_side() -> None:
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    outcome = robot.walk_to(0.8, 0.5)
    daemon.stop()
    assert outcome.ok, outcome.detail
    assert np.linalg.norm(sim.base_position()[:2] - np.array([0.8, 0.5])) < 0.15


def test_with_the_phones_tracking_walk_to_lands_within_a_few_centimetres() -> None:
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, phone=SimPhone(link))
    assert robot.stand().ok
    outcome = robot.walk_to(0.8, 0.5)
    daemon.stop()
    assert outcome.ok and "phone's tracking" in outcome.detail, outcome.detail
    assert np.linalg.norm(sim.base_position()[:2] - np.array([0.8, 0.5])) < 0.04


def test_backing_up_stops_for_something_the_rear_cameras_see() -> None:
    from sim.model import Prop

    crate = Prop("crate", "box", (0.15, 0.3, 0.6), (-0.75, 0.0, 0.6), 30.0, fixed=True)
    sim = SimRobot(body=WHEELS, props=(crate,))
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, phone=SimPhone(link))
    assert robot.stand().ok
    outcome = robot.walk_to(-1.0)
    gap = sim.base_position()[0] + 0.6
    daemon.stop()
    assert not outcome.ok and "behind" in outcome.detail, outcome.detail
    assert gap > 0.25, f"stopped {gap:.2f} m short of the crate's face"
