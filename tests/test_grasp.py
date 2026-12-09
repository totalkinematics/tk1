"""Grasping: the simulated jaws are the SO-101's, and pick and place work on real contact physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.estimate import FIXED_JAW, MOVING_JAW
from sim.model import Geom, Prop
from sim.world import SimRobot
from skills.robot import Robot
from spec.kinematics import link_transforms
from spec.robot import FIXED_JAW_FACE, GRIP, STAND

TABLE_TOP = 0.55


def _face(pad: Geom, z: float, facing: float) -> float:
    """X of a pad's gripping face at height z in its link frame."""
    half_x = pad.size[0]
    normal = np.array([facing * math.cos(pad.tilt), -facing * math.sin(pad.tilt)])
    centre = np.array([pad.pos[0], pad.pos[2]]) + half_x * normal
    along = np.array([-math.sin(pad.tilt), -math.cos(pad.tilt)])
    return float(centre[0] + (z - centre[1]) / along[1] * along[0])


def _vendor_points(component) -> np.ndarray:
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    private_copy = cq.Shape.cast(BRepBuilderAPI_Copy(component.solid.wrapped, True, False).Shape())
    vertices, triangles = private_copy.tessellate(0.2, 0.2)
    return np.array([(p.x, p.y, p.z) for p in vertices]) / 1000.0


@pytest.mark.cad
def test_the_jaw_pads_lie_on_the_so101_gripping_faces() -> None:
    from cad import arm

    body = next(c for c in arm.hand().components if "gripper body" in c.key)
    jaw = arm.finger().components[0]
    fixed, moving = _vendor_points(body), _vendor_points(jaw)
    for z in (-0.060, -0.080, -0.100):
        band = fixed[np.abs(fixed[:, 2] - z) < 0.004]
        assert _face(FIXED_JAW[0], z, 1.0) == pytest.approx(band[:, 0].max(), abs=0.002)
    for z in (-0.035, -0.045, -0.058):
        band = moving[np.abs(moving[:, 2] - z) < 0.004]
        assert _face(MOVING_JAW[0], z, -1.0) == pytest.approx(band[:, 0].min(), abs=0.002)
    at_grip = fixed[np.abs(fixed[:, 2] - GRIP[2]) < 0.006]
    assert FIXED_JAW_FACE == pytest.approx(at_grip[:, 0].max(), abs=0.0015)


def test_the_gripper_opens_away_from_its_fixed_jaw() -> None:
    def tip(angle: float) -> float:
        poses = link_transforms({"left_gripper": angle})
        return float((np.linalg.inv(poses["left_hand"]) @ poses["left_finger"] @ [0.004, 0.0, -0.08, 1.0])[0])

    assert tip(0.0) > FIXED_JAW_FACE
    assert tip(0.6) > tip(0.3) > tip(0.0)


def _table_scene(*items: Prop) -> tuple[SimRobot, Daemon, Robot]:
    table = Prop("table", "box", (0.2, 0.35, TABLE_TOP / 2), (0.35, 0.0, TABLE_TOP / 2), 20.0, fixed=True)
    sim = SimRobot(body=STAND, props=(table, *items))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    return sim, daemon, robot


def _upright(sim: SimRobot, name: str) -> bool:
    return bool(sim.data.body(name).xmat[8] > math.cos(math.radians(10.0)))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kind", "size", "width", "at", "to"),
    [
        ("cylinder", (0.02, 0.05), 0.04, (0.25, 0.13), (0.24, 0.04)),
        ("box", (0.015, 0.015, 0.04), 0.03, (0.26, -0.12), (0.22, -0.03)),
    ],
    ids=["bottle in the left hand", "block in the right hand"],
)
def test_pick_lifts_an_object_and_place_sets_it_down_upright(kind, size, width, at, to) -> None:
    half_height = size[-1]
    centre = TABLE_TOP + half_height
    sim, daemon, robot = _table_scene(Prop("item", kind, size, (*at, centre), 0.15))
    base = STAND.base_height
    picked = robot.pick(*at, centre - base, width=width)
    assert picked.ok, picked.detail
    assert sim.prop_position("item")[2] > centre + 0.03, "lifted clear of the table"
    from skills.robot import GRIP_CLOSED, GRIP_SQUEEZE

    gripper = "left_gripper" if at[1] >= 0.0 else "right_gripper"
    target = daemon.loop.targets.servos[gripper]
    held = daemon.call("status", {})["servos"][gripper]
    assert target > GRIP_CLOSED + 0.02, "the carry must not keep the servo driving to fully closed, at stall"
    contact = daemon.loop._grip_contact[gripper.removesuffix("_gripper")]  # pick's reading as the jaws met it
    assert target == pytest.approx(contact - GRIP_SQUEEZE, abs=0.01), f"carry target {target:.2f}, contact {contact:.2f}"
    assert held > target + GRIP_SQUEEZE / 2, f"the object holds the jaws at {held:.2f}, the target is {target:.2f}"
    placed = robot.place(*to, centre - base)
    assert placed.ok, placed.detail
    robot._wait(1.0)
    landed = sim.prop_position("item")
    assert np.linalg.norm(landed[:2] - np.array(to)) < 0.02
    assert landed[2] == pytest.approx(centre, abs=0.005)
    assert _upright(sim, "item")
    daemon.stop()


@pytest.mark.slow
def test_a_half_kilo_object_is_lifted_to_within_a_centimetre_of_the_plan() -> None:
    """Review AR2-6: without the payload feed-forward, 0.5 kg sagged the grip about 29 mm against the C7 gate's 1 cm.
    pick weighs the object once it holds it; the same pose with the payload cleared shows the sag the test guards."""
    from lowlevel.gravity import MAX_PAYLOAD_KG
    from skills import kinematics

    size = (0.015, 0.015, 0.04)
    at = (0.26, -0.12)
    centre = TABLE_TOP + size[-1]
    sim, daemon, robot = _table_scene(Prop("item", "box", size, (*at, centre), MAX_PAYLOAD_KG))

    def sag() -> float:
        measured = {name: joint["angle"] for name, joint in daemon.call("status", {})["joints"].items()}
        commanded = measured | daemon.loop.targets.arms
        return float(
            np.linalg.norm(kinematics.grip_point("right", measured) - kinematics.grip_point("right", commanded))
        )

    picked = robot.pick(*at, centre - STAND.base_height, width=0.03)
    assert picked.ok, picked.detail
    assert picked.data["kg"] == pytest.approx(MAX_PAYLOAD_KG, abs=0.1)
    assert sim.prop_position("item")[2] > centre + 0.03, "lifted clear of the table"
    held = sag()
    assert held < 0.01, f"grip {held * 1000:.0f} mm from where it was sent"
    daemon.call("set_payload", {"side": "right", "kg": 0.0})
    robot._wait(1.5)
    assert sag() > 0.01 > held, "without the feed-forward the same hold sags past the gate"
    daemon.stop()


class _ScriptedLink:
    """Answers status with the next scripted left gripper angle, 0.1 s of robot time per call."""

    def __init__(self, angles) -> None:
        self.angles = angles
        self.calls = 0

    def call(self, method: str, **params):
        assert method == "status"
        index = self.calls
        self.calls += 1
        return {"time": 0.1 * index, "servos": {"left_gripper": self.angles(index)}}

    def pause(self, seconds: float) -> None:
        pass


def test_a_stale_reading_from_before_contact_is_not_trusted() -> None:
    script = [1.2, 0.5, 0.5]
    robot = Robot(_ScriptedLink(lambda i: script[min(i, len(script) - 1)]))
    assert robot._settled_grip("left_gripper") == pytest.approx(0.5)


def test_a_gripper_that_keeps_moving_gives_no_reading() -> None:
    robot = Robot(_ScriptedLink(lambda i: 1.2 - 0.05 * i))
    assert robot._settled_grip("left_gripper") is None


def test_holding_means_the_object_keeps_the_servo_off_its_target() -> None:
    from skills.robot import GRIP_SQUEEZE, grip_holds

    assert grip_holds(0.5, 0.5 - GRIP_SQUEEZE)
    assert not grip_holds(0.405, 0.4), "a servo that reached its target holds nothing"


@pytest.mark.slow
def test_pick_reports_an_empty_hand_when_nothing_is_there() -> None:
    _, daemon, robot = _table_scene()
    outcome = robot.pick(0.25, 0.13, TABLE_TOP + 0.05 - STAND.base_height, width=0.04)
    assert not outcome.ok
    assert "holds nothing" in outcome.detail
    daemon.stop()
