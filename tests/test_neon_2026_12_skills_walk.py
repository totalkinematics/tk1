"""What the 2026-12-02 Gemini 4 Neon review found in walk_to and turn (C13).

The simulation has contact only at the feet, so a walk into something above them shows as nothing touched: the tests
here measure where the robot came to rest and what walk_to answered, not contacts, except for low boxes.
"""

from __future__ import annotations

import math

import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.model import Prop
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import Robot
from skills.vision import LinkCameras
from spec.robot import DIMENSIONS

TOE = DIMENSIONS.foot_toe


def _legs(*props: Prop, phone: bool = True, cameras=None):
    sim = SimRobot(props=props)
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, (cameras or LinkCameras)(link), SimPhone(link) if phone else None)
    assert robot.stand().ok
    return sim, daemon, robot


def _yaw(sim: SimRobot) -> float:
    m = sim.data.body("base").xmat
    return math.atan2(m[3], m[0])


def _touches(sim: SimRobot, daemon: Daemon, name: str) -> set[str]:
    """Bodies of the robot that touch the prop `name` from here on, as the daemon steps."""
    model, data, body, touched, step = sim.model, sim.data, sim.model.body(name).id, set(), daemon.step

    def watched(n: int = 1) -> None:
        for _ in range(n):
            step(1)
            for contact in data.contact[: data.ncon]:
                pair = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
                other = model.body(pair[0] if pair[1] == body else pair[1]).name
                if body in pair and contact.dist < 0 and other != "world":
                    touched.add(other)

    daemon.step = watched
    return touched


@pytest.mark.slow
@pytest.mark.parametrize("degrees", [90.0, -90.0])
@pytest.mark.parametrize("phone", [True, False])
def test_a_turn_in_place_ends_facing_its_heading(degrees: float, phone: bool) -> None:  # C13.1
    """Turning steps the feet, and the phone's tracking saw the base drift past the 3 cm that counts as there: walk_to
    then walked back to the spot holding the start heading, turning back toward 0, and with the head not tilted to
    watch the floor it stopped: turn(-90) ended at -65 degrees, 'the floor ahead is out of the depth camera's view'."""
    sim, daemon, robot = _legs(phone=phone)
    try:
        before = _yaw(sim)
        turned = robot.turn(degrees)
        after = _yaw(sim)
        safety = robot.status()["safety"]
    finally:
        daemon.stop()
        sim.close()
    assert turned.ok, turned.detail
    assert math.degrees((after - before + math.pi) % (2 * math.pi) - math.pi) == pytest.approx(degrees, abs=10.0)
    assert safety == "running"
