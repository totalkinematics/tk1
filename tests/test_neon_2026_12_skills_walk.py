"""What the 2026-12-02 Gemini 4 Neon review found in walk_to and turn (C13).

The simulation has contact only at the feet, so a walk into something above them shows as nothing touched: the tests
here measure where the robot came to rest and what walk_to answered, not contacts, except for low boxes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.model import Prop
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import LEVEL_TILT, SIDE_STEP, WATCH_TILT, Robot, in_the_way
from skills.vision import CameraUnavailable, Intrinsics, LinkCameras
from spec.robot import DIMENSIONS

TOE = DIMENSIONS.foot_toe


def _legs(*props: Prop, phone: bool | type = True, cameras=None):
    sim = SimRobot(props=props)
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    phones = SimPhone if phone is True else phone or None
    robot = Robot(link, (cameras or LinkCameras)(link), phones(link) if phones else None)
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


class _Jumping(SimPhone):
    """The phone's tracking jumps 0.3 m a moment into the walk, as ARKit relocalizing after an interruption does."""

    def __init__(self, link) -> None:
        super().__init__(link)
        self.reads = 0

    def pose(self):
        pose = super().pose()
        self.reads += 1
        if self.reads > 5:
            pose = pose.copy()
            pose[0, 3] += 0.3
        return pose


@pytest.mark.slow
def test_a_turn_does_not_step_far_back_unwatched_when_its_position_reading_jumps() -> None:  # C13.1
    """Once at its goal a walk steps back onto it unchecked as turning drifts the base. A position reading that jumped
    0.3 m would have walked the robot 0.3 m with no look, until the commanded travel ran out."""
    sim, daemon, robot = _legs(phone=_Jumping)
    try:
        start = sim.base_position().copy()
        turned = robot.turn(90.0)
        moved = float(np.linalg.norm((sim.base_position() - start)[:2]))
    finally:
        daemon.stop()
        sim.close()
    assert not turned.ok and "off the goal" in turned.detail, turned.detail
    assert moved < 0.12, f"the base moved {moved:.2f} m"


def _level_look(metres: float, tilt: float = LEVEL_TILT) -> float | None:
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": tilt}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    return Robot(None, cameras=_Reads(metres))._path_blocked(status, 1.5, level=True)  # type: ignore[arg-type]


def test_the_level_look_refuses_a_view_it_cannot_read() -> None:  # C13.3, RR6
    """With the head level, an unreadable view (glass, a black panel, sunlight, a thing nearer than the camera's 0.2 m)
    gave no points and so nothing overhead, and the robot walked into what it could not see."""
    with pytest.raises(CameraUnavailable, match="reads nothing"):
        _level_look(np.nan)
    assert _level_look(8.0) is None, "a room read past the walk's end has nothing in the way"


def test_the_level_look_refuses_a_head_that_did_not_come_level() -> None:  # C13.3
    """The look sent the head level and waited 0.8 s, then trusted it: a tilt servo that stayed down left the lane over
    the walk out of view, and that read as nothing in the way."""
    assert _level_look(8.0, LEVEL_TILT + 0.02) is None, "a servo a little short of level still sees the lane"
    with pytest.raises(CameraUnavailable, match="not level"):
        _level_look(8.0, 0.0)


class _BlindLevel:
    """The simulated depth camera, reading nothing while the head is level."""

    def __init__(self, link) -> None:
        self.cameras, self.link = LinkCameras(link), link

    def depth(self):
        depth, intrinsics = self.cameras.depth()
        if abs(self.link.call("status")["servos"]["neck_tilt"] - LEVEL_TILT) < 0.05:
            depth = np.full_like(depth, np.nan)
        return depth, intrinsics

    def color(self, name: str):
        return self.cameras.color(name)


@pytest.mark.slow
@pytest.mark.parametrize("phone", [True, False])
def test_a_walk_does_not_start_under_a_slab_it_cannot_read(phone: bool) -> None:  # C13.3
    """A slab 0.985 m up, 0.3 m past the toes, that the level look cannot read: the robot walked 1.5 m under it."""
    slab = Prop("slab", "box", (0.3, 0.6, 0.015), (TOE + 0.3 + 0.3, 0.0, 0.985), 20.0, fixed=True)
    sim, daemon, robot = _legs(slab, phone=phone, cameras=_BlindLevel)
    try:
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.5)
        moved = float(sim.base_position()[0]) - start
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and walked.detail.startswith("did not start"), walked.detail
    assert moved < 0.05, f"walked {moved:.2f} m"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("walk", "box"),
    [((0.0, 1.5), ((0.15, 0.05, 0.05), (0.0, 0.8))), ((1.0, 1.0), ((0.1, 0.1, 0.05), (0.55, 0.55)))],
    ids=["sideways", "diagonal"],
)
@pytest.mark.parametrize("phone", [True, False])
def test_a_walk_far_to_the_side_does_not_walk_blind_into_a_low_box(walk, box, phone: bool) -> None:  # C13.4
    """walk_to checked only straight ahead, and only while its speed ahead was 0.05 m/s or more: walking sideways it
    checked nothing, and diagonally a lane its path left. A foot struck a low box across walk_to(0, 1.5) and across
    walk_to(1, 1), and the robot fell."""
    size, (x, y) = box
    sim, daemon, robot = _legs(Prop("thing", "box", size, (x, y, size[2]), 10.0, fixed=True), phone=phone)
    touched = _touches(sim, daemon, "thing")
    try:
        start = sim.base_position().copy()
        walked = robot.walk_to(*walk)
        daemon.step(250)
        moved = float(np.linalg.norm((sim.base_position() - start)[:2]))
        safety = robot.status()["safety"]
    finally:
        daemon.stop()
        sim.close()
    assert not touched, f"{sorted(touched)} touched it; walk_to said: {walked.detail}"
    assert safety == "running"
    assert not walked.ok and "turn" in walked.detail, walked.detail
    assert moved < 0.05, f"moved {moved:.2f} m"


def _patch(x: tuple[float, float], y: tuple[float, float], height: float) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(*x, 0.005), np.arange(*y, 0.005))
    return np.stack([xs, ys, np.full_like(xs, height - DIMENSIONS.working_height)], axis=-1).reshape(-1, 3)


def test_the_lane_follows_a_walk_that_steps_to_the_side() -> None:  # C13.4
    """A walk holds its heading as it steps aside: the robot sweeps a lane slanted toward its goal, not straight ahead."""
    down = (0.0, 0.0, -1.0)
    beside = _patch((0.45, 0.6), (0.27, 0.4), 0.05)  # on the way to (1, 0.5), left of the lane straight ahead
    assert in_the_way(beside, down, TOE, 1.0) is None
    assert in_the_way(beside, down, TOE, 1.0, goal=(1.0, 0.5)) == pytest.approx(0.45 - TOE, abs=0.01)
    right = _patch((0.45, 0.6), (-0.25, -0.1), 0.05)  # straight ahead on the right, which the walk leaves
    assert in_the_way(right, down, TOE, 1.0) is not None
    assert in_the_way(right, down, TOE, 1.0, goal=(1.0, 0.5)) is None
    past = _patch((1.2, 1.3), (0.3, 0.6), 0.05)  # past the goal the lane runs straight on
    assert in_the_way(past, down, TOE, 1.5, goal=(1.0, 0.5)) is not None


class _Reads:
    """A depth camera every pixel of which reads `metres` (NaN: nothing), at a `fov` degree field."""

    def __init__(self, metres: float, fov: float = 42.5) -> None:
        self.metres, self.fov = metres, fov

    def depth(self):
        return np.full((480, 640), self.metres), Intrinsics.from_fov(640, 480, self.fov)


@pytest.mark.parametrize("fov", [39.5, 42.5, 45.5])
def test_from_full_tilt_the_slanted_lane_is_in_view_to_about_25_degrees(fov: float) -> None:  # C13.4
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}}
    robot = Robot(None, cameras=_Reads(8.0, fov))  # type: ignore[arg-type]
    assert robot._path_blocked(status, 1.0, aside=math.tan(math.radians(22.0))) is None, "the ball's bearing, 20 degrees"
    assert robot._path_blocked(status, 0.05, aside=SIDE_STEP) is None, "a side step"
    with pytest.raises(CameraUnavailable, match="turn to face the goal first"):
        robot._path_blocked(status, 1.0, aside=1.0)


@pytest.mark.slow
@pytest.mark.parametrize("top", [0.55, 0.6])
@pytest.mark.parametrize("phone", [True, False])
def test_a_walk_to_the_work_table_from_further_off_ends_where_pick_reaches_it(top: float, phone: bool) -> None:  # C13.2
    """The work table is 0.5 to 0.6 m high. From 1.5 m off the walk stopped 0.39 m short of its edge: the face entered
    the stop distance bottom first, its top still past it along x as the body leaned, and read as a low thing; and the
    look with the head level counted a 0.6 m table's top as hanging over the way."""
    edge = TOE + 1.5
    table = Prop("table", "box", (0.2, 0.35, top / 2), (edge + 0.2, 0.0, top / 2), 20.0, fixed=True)
    sim, daemon, robot = _legs(table, phone=phone)
    try:
        walked = robot.walk_to(1.5 - 0.041)
        gap = edge - (float(sim.base_position()[0]) + TOE)
    finally:
        daemon.stop()
        sim.close()
    assert walked.ok, walked.detail
    assert 0.02 < gap < 0.07, f"toes {gap:.3f} m from the table's edge"
