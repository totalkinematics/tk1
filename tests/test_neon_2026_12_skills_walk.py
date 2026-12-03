"""What the 2026-12-02 Gemini 4 Neon review found in walk_to and turn (C13).

The simulation has contact only at the feet, so a walk into something above them shows as nothing touched: the tests
here measure where the robot came to rest and what walk_to answered, not contacts, except for low boxes.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.model import Prop
from sim.world import SimRobot
from skills import robot as robot_module
from skills.phone import SimPhone
from skills.robot import HEAD_TOLERANCE, LEVEL_TILT, SIDE_STEP, WATCH_TILT, Robot, in_the_way, level_pan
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
    assert not turned.ok and ("off the goal" in turned.detail or "jumped" in turned.detail), turned.detail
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


@pytest.mark.slow
@pytest.mark.parametrize("phone", [True, False])
def test_a_low_box_in_front_of_one_foot_is_not_the_face_of_a_cabinet_beside_it(phone: bool) -> None:  # M11
    """A table's face may come within 2 cm of the toes, judged by whether something WORK_HEIGHT tall stands just behind
    the nearest low reading anywhere in the lane: a cabinet over the lane's left half let a box 4 cm in front of it,
    before the right foot, pass as its face, and without the phone the foot struck the box."""
    edge = TOE + 1.0
    cabinet = Prop("cabinet", "box", (0.2, 0.19, 0.29), (edge + 0.2, 0.21, 0.29), 20.0, fixed=True)
    box = Prop("box", "box", (0.05, 0.04, 0.05), (edge - 0.04 + 0.05, -0.12, 0.05), 1.0, fixed=True)
    sim, daemon, robot = _legs(cabinet, box, phone=phone)
    try:
        touched = _touches(sim, daemon, "box")
        walked = robot.walk_to(1.0 - 0.041)
        gap = (edge - 0.04) - (float(sim.base_position()[0]) + TOE)
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "something is" in walked.detail, walked.detail
    assert not touched and gap > 0.05, f"toes {gap:.3f} m from the box, touching {sorted(touched)}"


class _Gone(SimPhone):
    """A phone that goes away mid-walk: one pose read hangs `hang` seconds, as a read that waits out another call's
    reply and then its own timeout does, and every read after fails at once, as the Phone does for QUIET seconds."""

    daemon: Daemon
    after = 2.0
    hang = 1.0

    def pose(self):
        sim = self.daemon.hardware
        if not hasattr(self, "gone"):
            self.gone = sim.now() + self.after
        if sim.now() < self.gone:
            return super().pose()
        if not getattr(self, "hung", False):
            self.hung = True
            self.daemon.step(round(self.hang / self.daemon.loop.dt))
        raise ConnectionError("the phone is not answering")


@pytest.mark.slow
@pytest.mark.parametrize("hang", [1.0, 2.0])
def test_a_phone_that_goes_away_mid_walk_does_not_lose_the_hold_s_travel(hang: float) -> None:  # M11
    """1 s: the look after the stall judged a frame of the robot standing by the gravity and joints read before it, in
    mid-step; the floor read 3 to 5 cm high and the walk stopped 0.13 m short of it. 2 s: the legs took the stand hold
    (the 0.5 s velocity hold and SETTLE_SECONDS), the next command was refused and its reply cleared what the daemon had
    held, so the legs' walk in the hold was never counted and dead reckoning ended the 1 m walk 5.4 cm long."""
    holder: dict = {}

    class Gone(_Gone):
        def __init__(self, link) -> None:
            super().__init__(link)
            self.daemon = holder["daemon"]
            self.hang = hang

    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    holder["daemon"] = daemon
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), Gone(link))
    try:
        assert robot.stand().ok
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.0)
        over = float(sim.base_position()[0]) - start - 1.0
        hung = robot.phone.hung
    finally:
        daemon.stop()
        sim.close()
    assert hung and walked.ok, walked.detail
    # long is what strikes things; dead reckoning from a restart counts the gait's speed-up as walked, so up to 7 cm short
    assert -0.08 < over < 0.03, f"ended {over:+.3f} m from its goal"


@pytest.mark.slow
def test_the_travel_bound_counts_the_gait_s_measured_stride(monkeypatch: pytest.MonkeyPatch) -> None:  # M11
    """C9 sets GAIT_FORWARD from the real gait. The bound on travel counted what was commanded, unscaled, so a gait
    that covers under 0.87 of it would stop every 2 m walk without the phone, 'told to travel 2.4 m'."""
    monkeypatch.setattr(robot_module, "GAIT_FORWARD", 0.85)
    sim, daemon, robot = _legs(phone=False)
    try:
        walked = robot.walk_to(2.0)
    finally:
        daemon.stop()
        sim.close()
    assert walked.ok, walked.detail


class _Frozen(SimPhone):
    """ARKit's tracking frozen on one pose, still 'normal': the walk sees itself standing still."""

    def pose(self):
        if not hasattr(self, "first"):
            self.first = super().pose()
        return self.first


@pytest.mark.slow
def test_a_walk_stopped_by_its_travel_bound_ends_standing() -> None:  # minor: exits that skip _halt
    """The travel bound, a lost IMU heading and the deadline zeroed the velocity and returned, leaving the legs in the
    walk behaviour, so a pick or a place straight after was refused."""
    sim, daemon, robot = _legs(phone=_Frozen)
    try:
        walked = robot.walk_to(0.5)
        behaviour = robot.status()["behaviour"]
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "told to travel" in walked.detail, walked.detail
    assert behaviour == "stand"


@pytest.mark.slow
def test_a_short_step_back_levels_the_head_to_watch_behind() -> None:  # minor: short backward walks leave the head tilted
    """A step back of BACK_STEP or less levelled the head only for a longer walk back, so after a walk forward left it
    tilted down the phone's rear LiDAR looked at the ceiling, read nothing behind, and the robot stepped back into a
    cabinet 0.95 m tall 0.12 m behind its heels."""
    heel = DIMENSIONS.foot_heel
    cabinet = Prop("cabinet", "box", (0.1, 0.3, 0.475), (-(heel + 0.12 + 0.1), 0.0, 0.475), 20.0, fixed=True)
    sim, daemon, robot = _legs(cabinet)
    try:
        robot._look_from(robot.status(), WATCH_TILT)
        start = float(sim.base_position()[0])
        walked = robot.walk_to(-0.15)
        moved = start - float(sim.base_position()[0])
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "behind its heels" in walked.detail, walked.detail
    assert moved < 0.05, f"stepped back {moved:.3f} m"


def _jumping(after: int, by: float) -> type:
    class Jumping(SimPhone):
        """The phone's tracking jumps `by` metres forward from its read after `after`, as ARKit relocalizing does."""

        reads = 0

        def pose(self):
            pose = super().pose()
            self.reads += 1
            if self.reads > after:
                pose = pose.copy()
                pose[0, 3] += by
            return pose

    return Jumping


@pytest.mark.slow
@pytest.mark.parametrize("jump_check", [True, False])
def test_a_jump_past_the_goal_does_not_walk_the_robot_back_blind(monkeypatch: pytest.MonkeyPatch, jump_check: bool) -> None:
    """tk1-skills-1 F1: a forward pose jump past the goal turned walk_to(1.0) round to walk back with the head tilted
    down, where the rear LiDAR sees the ceiling, into a cabinet 0.12 m behind the heels, and the robot fell. The jump is
    caught as a jump; with that check off, a walk forward does not go back more than DRIFT either."""
    if not jump_check:
        monkeypatch.setattr(robot_module, "JUMP", 10.0)
    heel = DIMENSIONS.foot_heel
    cabinet = Prop("cabinet", "box", (0.1, 0.3, 0.475), (-(heel + 0.12 + 0.1), 0.0, 0.475), 20.0, fixed=True)
    sim, daemon, robot = _legs(cabinet, phone=_jumping(3, 1.5))
    try:
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.0)
        daemon.step(250)
        moved = float(sim.base_position()[0]) - start
        safety = robot.status()["safety"]
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and ("jumped" if jump_check else "past the goal") in walked.detail, walked.detail
    assert moved > -0.05 and safety == "running", (moved, safety)


@pytest.mark.slow
def test_a_jump_on_a_turns_first_reads_is_not_stepped_back_unwatched() -> None:
    """tk1-skills-1 F1: settled began False, so a jump on a turn's second read skipped DRIFT's stop and the turn walked
    0.25 m unwatched until the travel bound."""
    sim, daemon, robot = _legs(phone=_jumping(1, 0.3))
    try:
        start = sim.base_position().copy()
        turned = robot.turn(90.0)
        moved = float(np.linalg.norm((sim.base_position() - start)[:2]))
    finally:
        daemon.stop()
        sim.close()
    assert not turned.ok, turned.detail
    assert moved < 0.12, f"the base moved {moved:.2f} m"


@pytest.mark.parametrize("fov", [39.5, 42.5, 45.5])
def test_the_level_look_sees_the_slanted_lane_or_refuses(fov: float) -> None:
    """tk1-skills-1 F2: the level look checked a straight lane only, and walk_to(1.5, 0.75) walked into a beam at head
    height on the lane's outer edge, out of the level camera's view."""
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    robot = Robot(None, cameras=_Reads(8.0, fov))  # type: ignore[arg-type]
    assert robot._path_blocked(status, 1.5, level=True) is None
    with pytest.raises(CameraUnavailable, match="did not pan where it was sent"):
        robot._path_blocked(status, 1.5, level=True, aside=0.75)  # walk_to pans toward it first (tk1-skills-6 F5)
    # walk_to pans the head toward the goal for this look, which keeps a lane up to 45 degrees off in view
    for goal in ((1.5, 0.75), (1.5, -0.75), (1.0, 1.0), (0.6, 0.35), (2.0, -1.2)):
        panned = {"servos": dict(status["servos"], neck_pan=level_pan(goal))} | {k: v for k, v in status.items() if k != "servos"}
        assert robot._path_blocked(panned, goal[0], level=True, aside=goal[1]) is None, goal


class _BlindAbove(_Reads):
    """Reads the floor in the lower half of the image and nothing in the upper 49%."""

    def depth(self):
        depth, intrinsics = super().depth()
        depth[:235] = np.nan
        return depth, intrinsics


def test_the_level_look_refuses_an_unread_band_at_head_height() -> None:
    """tk1-skills-1 F3: the whole image's unread share decided, and a lower half reading the floor let walk_to(1.5) walk
    under a slab at 1.10 m whose rows the camera could not read."""
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    with pytest.raises(CameraUnavailable, match="reads nothing"):
        Robot(None, cameras=_BlindAbove(3.0))._path_blocked(status, 1.5, level=True)  # type: ignore[arg-type]


class _NoHeading:
    """The simulated daemon's link with the IMU's heading gone."""

    def __init__(self, link) -> None:
        self.link = link

    def call(self, method: str, **params):
        reply = self.link.call(method, **params)
        if method == "status":
            reply = dict(reply, yaw=None)
        return reply

    def pause(self, seconds: float) -> None:
        self.link.pause(seconds)


@pytest.mark.slow
def test_a_walk_refused_for_no_heading_ends_standing() -> None:
    """tk1-skills-1 F4: the refusal came after the legs began to walk, and left them stepping in place."""
    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    try:
        assert Robot(link).stand().ok
        walked = Robot(_NoHeading(link), LinkCameras(link)).walk_to(0.5)  # type: ignore[arg-type]
        behaviour = link.call("status")["behaviour"]
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "no heading" in walked.detail, walked.detail
    assert behaviour == "stand"


class _Slow(_Reads):
    def depth(self):
        time.sleep(0.15)
        return super().depth()


def test_a_late_depth_frame_is_judged_by_the_posture_read_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """tk1-skills-1 F5: a stall inside the depth read projected the frame by the gravity and joints of a body mid-step
    read before it; the floor read high and an empty walk stopped."""
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    robot = Robot(None, cameras=_Slow(8.0))  # type: ignore[arg-type]
    reads = []
    monkeypatch.setattr(robot, "status", lambda: reads.append(1) or status)
    robot._path_blocked(status, 1.0)
    assert reads, "the posture is read again after a late frame"


class _HangsThenAnswers(SimPhone):
    """One pose read hangs 2 s and then answers with a fresh pose; every read after fails at once."""

    daemon: Daemon

    def pose(self):
        sim = self.daemon.hardware
        if not hasattr(self, "at"):
            self.at = sim.now() + 2.0
        if sim.now() < self.at:
            return super().pose()
        if not getattr(self, "hung", False):
            self.hung = True
            self.daemon.step(round(2.0 / self.daemon.loop.dt))
            return super().pose()
        raise ConnectionError("the phone is not answering")


@pytest.mark.slow
def test_a_hold_run_out_in_a_stall_that_ends_on_a_fresh_pose_is_counted_once() -> None:
    """tk1-skills-1 F5: the travel the legs walked out in the stall was counted from the fresh pose and again as lapsed,
    and dead reckoning after it ended walk_to(1.0) 11 cm short."""
    holder: dict = {}

    class Phone(_HangsThenAnswers):
        def __init__(self, link) -> None:
            super().__init__(link)
            self.daemon = holder["daemon"]

    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    holder["daemon"] = daemon
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), Phone(link))
    try:
        assert robot.stand().ok
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.0)
        over = float(sim.base_position()[0]) - start - 1.0
    finally:
        daemon.stop()
        sim.close()
    assert walked.ok, walked.detail
    assert -0.08 < over < 0.03, f"ended {over:+.3f} m from its goal"


@pytest.mark.parametrize("fov", [39.5, 42.5, 45.5])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_side_step_is_in_view_with_the_neck_at_its_tolerance(fov: float, side: float) -> None:
    """tk1-skills-1 F6: watch_near allowed the pan's tolerance for a lane straight ahead only, and walk_to(0.06, 0.15)
    refused with the pan 0.019 rad off, which _look_from leaves."""
    pan = -side * (HEAD_TOLERANCE - 0.001)
    status = {"servos": {"neck_pan": pan, "neck_tilt": WATCH_TILT - HEAD_TOLERANCE + 0.001}, "joints": {}, "held": {}}
    robot = Robot(None, cameras=_Reads(8.0, fov))  # type: ignore[arg-type]
    assert robot._path_blocked(status, 0.06, aside=side * SIDE_STEP) is None


@pytest.mark.slow
@pytest.mark.parametrize("by", [0.98, -0.30])
def test_a_jump_on_a_walks_second_read_is_caught(by: float) -> None:
    """tk1-skills-6 F1: the jump check began on the second read, so a jump there ended walk_to(1.0) in place as arrived,
    or walked it 0.29 m past its goal."""
    sim, daemon, robot = _legs(phone=_jumping(1, by))
    try:
        walked = robot.walk_to(1.0)
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "jumped" in walked.detail, walked.detail


def test_a_jump_is_judged_by_what_the_legs_can_walk_between_the_two_reads() -> None:
    """tk1-skills-6 F2: a whole velocity hold on every read let 0.2 m jumps through each 0.1 s tick, and the time before a
    read that hung 2 s, taken as its pose's, let a 0.6 m jump through on the next tick."""
    from skills.robot import JUMP, walk_reach

    assert walk_reach(0.0, 0.0, 0.1, 0.1) + JUMP < 0.21  # one tick
    assert walk_reach(0.0, 2.0, 2.1, 2.1) + JUMP < 0.6  # the tick after a 2 s hang
    assert walk_reach(0.0, 2.0, 2.1, 2.1) > walk_reach(0.0, 0.0, 0.1, 0.1)  # the hang's own hold is allowed
    assert walk_reach(5.0, 5.0, 4.0, 4.0) >= 0.0  # a clock that stepped back
    # tk1-skills-13 F3: a read that outlasts the hold allows the base's coast after it; a quick one does not
    assert walk_reach(0.0, 0.0, 0.1, 1.1, coast=0.09) == pytest.approx(walk_reach(0.0, 0.0, 0.1, 1.1) + 0.09)
    assert walk_reach(0.0, 0.0, 0.1, 0.2, coast=0.09) == walk_reach(0.0, 0.0, 0.1, 0.2)


class _HangsThenJumps(_HangsThenAnswers):
    """One read hangs 2 s with a fresh pose; every read after jumps 0.6 m forward."""

    def pose(self):
        if getattr(self, "hung", False):
            pose = SimPhone.pose(self).copy()
            pose[0, 3] += 0.6
            return pose
        return super().pose()


@pytest.mark.slow
def test_a_jump_right_after_a_hung_read_is_caught() -> None:
    holder: dict = {}

    class Phone(_HangsThenJumps):
        def __init__(self, link) -> None:
            super().__init__(link)
            self.daemon = holder["daemon"]

    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    holder["daemon"] = daemon
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), Phone(link))
    try:
        assert robot.stand().ok
        walked = robot.walk_to(2.0)
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "jumped" in walked.detail, walked.detail


@pytest.mark.slow
def test_a_walk_back_is_stopped_past_its_goal_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """tk1-skills-6 F3: only a walk forward was stopped past its goal; walk_to(-0.5) read past it turned to walk forward
    with the head level, where the floor ahead is out of view."""
    monkeypatch.setattr(robot_module, "JUMP", 10.0)  # the past-goal stop alone
    sim, daemon, robot = _legs(phone=_jumping(3, -0.6))
    try:
        walked = robot.walk_to(-0.5)
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and "past the goal" in walked.detail, walked.detail


def _turned(after: int, yaw: float) -> type:
    class Turned(SimPhone):
        """The phone's tracking reads the robot turned `yaw` radians about the phone from its read after `after`: about
        ARKit's up axis, y, and keeping the phone where it is, as a heading error does."""

        reads = 0

        def pose(self):
            pose = super().pose()
            self.reads += 1
            if self.reads > after:
                c, s = math.cos(yaw), math.sin(yaw)
                pose = pose.copy()
                pose[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ pose[:3, :3]
            return pose

    return Turned


@pytest.mark.slow
def test_a_side_step_is_not_read_as_past_its_goal_as_the_heading_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    """tk1-skills-6 F3: the stop read the goal along the robot's turning heading, so walk_to(0.0, 0.15) read 0.8 rad
    turned stopped at once as 0.11 m past a goal that had no forward part."""
    monkeypatch.setattr(robot_module, "JUMP", 10.0)
    sim, daemon, robot = _legs(phone=_turned(1, -0.8))
    try:
        walked = robot.walk_to(0.0, 0.15)
    finally:
        daemon.stop()
        sim.close()
    assert "past the goal" not in walked.detail, walked.detail


def test_a_pan_that_stayed_put_is_named_for_a_goal_straight_ahead() -> None:
    """tk1-skills-6 F5: a pan servo stuck 0.6 rad off on a walk straight ahead was told to turn toward the goal."""
    status = {"servos": {"neck_pan": 0.6, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    robot = Robot(None, cameras=_Reads(8.0, 42.5))  # type: ignore[arg-type]
    with pytest.raises(CameraUnavailable, match="did not pan where it was sent"):
        robot._path_blocked(status, 1.5, level=True)


class _Stall(SimPhone):
    """Read `at` of a walk's phone reads hangs `hang` seconds of the simulation's time and answers with a pose from its
    end, or from its start with `early`, as a reply held up on the way back gives; from read `jump_at` on, poses jump
    `by` metres forward; with `gone`, every read after the hang fails. `drops`: reads that give no pose. `then`: a later
    read and its own hang, with a pose from its end. `depth`: seconds the depth frame read just before read `at` takes."""

    daemon: Daemon
    at, hang, early, by, jump_at, gone, drops, then, depth = 0, 0.0, False, 0.0, 10**6, False, (), (0, 0.0), 0.0
    reads = 0

    def new_origin(self) -> None:
        self.reads = 0

    def pose(self):
        self.reads += 1
        if self.gone and self.reads > self.at:
            raise ConnectionError("the phone is not answering")
        pose = super().pose()
        if self.reads == self.at:
            self.daemon.step(round(self.hang / self.daemon.loop.dt))
            pose = pose if self.early else super().pose()
        if self.reads in self.drops:
            return None
        if self.reads == self.then[0]:
            self.daemon.step(round(self.then[1] / self.daemon.loop.dt))
            pose = super().pose()
        if self.reads >= self.jump_at:
            pose = pose.copy()
            pose[0, 3] += self.by
        return pose


def _stalled(goal: float, **settings) -> tuple:
    """walk_to(goal) on the legs, or the lower module `body`, with a _Stall phone set by `settings`: what it answered and
    how far the base went."""
    body = settings.pop("body", None)
    sim = SimRobot(body=body) if body is not None else SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    phone = type("Phone", (_Stall,), settings)(link)
    phone.daemon = daemon

    class Cameras(LinkCameras):
        def depth(self):
            if phone.depth and phone.reads == phone.at - 1:
                daemon.step(round(phone.depth / daemon.loop.dt))
            return super().depth()

    robot = Robot(link, Cameras(link), phone)
    try:
        assert robot.stand().ok
        start = float(sim.base_position()[0])
        walked = robot.walk_to(goal)
        moved = float(sim.base_position()[0]) - start
    finally:
        daemon.stop()
        sim.close()
    return walked, moved


@pytest.mark.slow
@pytest.mark.parametrize("drops", [(5,), (5, 6)])
def test_a_pose_or_two_lost_mid_walk_is_not_read_as_a_jump(drops: tuple) -> None:
    """tk1-skills-7 F1: the jump allowed what was told for one tick only, so a walk that lost a pose or two to a Wi-Fi
    hiccup stopped for the travel the legs had walked meanwhile."""
    walked, moved = _stalled(1.0, drops=drops)
    assert walked.ok, walked.detail
    assert abs(moved - 1.0) < 0.1, f"walked {moved:.3f} m"


@pytest.mark.slow
@pytest.mark.parametrize(
    "goal, settings",
    [
        # the walk's second read, before any command: tk1-skills-7 F2
        (1.0, {"at": 2, "hang": 0.5, "jump_at": 2, "by": 0.19}),
        # a hung read just after a stall's re-arm, the legs held still: F2 (tk1-skills-10 F3: read 6, not 8)
        (2.0, {"at": 5, "hang": 2.0, "then": (6, 0.5), "jump_at": 6, "by": 0.19}),
        # the read after a hang that ended on a fresh pose: F3, and less, as what it used is not left to the next; the
        # legs' coast after the hold, up to COAST's 8 cm, may still be to come, so 0.13 m is the floor here
        (2.0, {"at": 5, "hang": 0.6, "jump_at": 6, "by": 0.16}),
        (2.0, {"at": 5, "hang": 0.6, "jump_at": 6, "by": 0.13}),
        # the read after a hang that gave no pose: tk1-skills-10 F2
        (2.0, {"at": 5, "hang": 0.6, "drops": (5,), "jump_at": 6, "by": 0.14}),
        # through and after a hang just after a slow depth frame, whose time the tick had counted: tk1-skills-10 F2
        (2.0, {"at": 5, "hang": 0.6, "depth": 0.5, "jump_at": 5, "by": 0.19}),
        (2.0, {"at": 5, "hang": 0.6, "depth": 0.5, "drops": (5,), "jump_at": 6, "by": 0.19}),
    ],
)
def test_a_jump_through_or_after_a_hung_read_is_caught(goal: float, settings: dict) -> None:
    """tk1-skills-7 F2, F3, tk1-skills-10 F2: a hung read was allowed full speed through it whatever the legs held, the
    read after it counted the hang again under the next command, and a whole hold was allowed on top of what the tick
    had counted, so 0.14 to 0.22 m jumps ended walks short as arrived."""
    walked, _ = _stalled(goal, **settings)
    assert not walked.ok and "jumped" in walked.detail, walked.detail


@pytest.mark.slow
@pytest.mark.parametrize("depth", [0.0, 0.5])
@pytest.mark.parametrize("pose", ["fresh", "early", "none"])
@pytest.mark.parametrize("hang", [0.6, 2.0])
def test_a_hung_read_that_tracked_true_does_not_stop_the_walk(hang: float, pose: str, depth: float) -> None:
    """tk1-skills-7 F1, F4: a pose from before a 2 s stall failed the next read as a 0.1 m jump, and a 0.6 s simulated
    stall that took 0.07 s of wall time was read as quick and its hang as a jump. A hung read with no pose, or after a
    slow depth frame, is allowed the hold's rest and the gait's coast (tk1-skills-10 F2)."""
    drops = (5,) if pose == "none" else ()
    walked, moved = _stalled(1.5, at=5, hang=hang, early=pose == "early", drops=drops, depth=depth)
    assert walked.ok, walked.detail
    assert abs(moved - 1.5) < 0.1, f"walked {moved:.3f} m"


@pytest.mark.slow
@pytest.mark.parametrize("depth", [0.0, 0.5])
@pytest.mark.parametrize("pose", ["fresh", "early", "none"])
@pytest.mark.parametrize("hang", [0.6, 1.0, 2.0])
def test_a_hung_read_on_wheels_that_tracked_true_does_not_stop_the_drive(hang: float, pose: str, depth: float) -> None:
    """tk1-skills-11 F1: the coast allowed after a hold was the legs', 0.1 s, and a wheeled base ramping down from 0.3 m/s
    goes 7.7 cm, so honest stalls stopped 10 of 18 drives as jumps of 0.07 to 0.24 m."""
    from spec.robot import WHEELS

    drops = (5,) if pose == "none" else ()
    walked, moved = _stalled(1.5, body=WHEELS, at=5, hang=hang, early=pose == "early", drops=drops, depth=depth)
    assert walked.ok, walked.detail
    assert abs(moved - 1.5) < 0.1, f"drove {moved:.3f} m"


@pytest.mark.slow
@pytest.mark.parametrize("hang", [0.6, 0.8])
def test_a_hung_read_is_counted_once_when_the_phone_then_goes(hang: float) -> None:
    """tk1-skills-7 F3: the tick after a hung read that ended on a fresh pose counted the hang again, and with the phone
    gone after it dead reckoning ended walk_to(1.0) 13 to 15 cm short."""
    walked, moved = _stalled(1.0, at=5, hang=hang, gone=True)
    assert walked.ok, walked.detail
    assert -0.08 < moved - 1.0 < 0.03, f"ended {moved - 1.0:+.3f} m from its goal"


class _Creeping(SimPhone):
    """The phone's tracking creeps 3 cm forward on every read, as a slow drift does."""

    reads = 0

    def pose(self):
        pose = super().pose().copy()
        self.reads += 1
        pose[0, 3] += 0.03 * self.reads
        return pose


@pytest.mark.slow
def test_a_side_step_that_creeps_past_its_line_is_stopped() -> None:
    """tk1-skills-7 F5: the past-goal stop skipped a goal less than 5 cm ahead, and drift on walk_to(0.04, 0.15) walked the
    robot 0.3 m back with the head looking down."""
    sim, daemon, robot = _legs(phone=_Creeping)
    try:
        start = float(sim.base_position()[0])
        walked = robot.walk_to(0.04, 0.15)
        moved = float(sim.base_position()[0]) - start
    finally:
        daemon.stop()
        sim.close()
    assert not walked.ok and ("past the goal" in walked.detail or "behind where it started" in walked.detail), walked.detail
    assert moved > -0.15, f"walked {moved:.3f} m back"


class _Late(SimPhone):
    """Every pose is a read late, as a phone over Wi-Fi gives: honest, and the walk goes past where it reads."""

    def new_origin(self) -> None:
        self.last = None

    def pose(self):
        pose, self.last = getattr(self, "last", None), super().pose()
        return self.last if pose is None else pose


@pytest.mark.slow
@pytest.mark.parametrize("goal", [(0.5, 0.0), (-0.5, 0.0), (0.04, 0.15), (0.0, 0.15)])
def test_a_walk_on_late_poses_steps_back_over_its_overshoot(goal: tuple) -> None:
    """tk1-skills-7 F5: the stop for travel told back is judged from where the walk started, so a walk that went past its
    goal on poses a read late steps back over ground it walked, as the reading allows up to DRIFT."""
    sim, daemon, robot = _legs(phone=_Late)
    try:
        walked = robot.walk_to(*goal)
    finally:
        daemon.stop()
        sim.close()
    assert walked.ok, walked.detail


@pytest.mark.slow
@pytest.mark.parametrize("goal", [(-0.05, 0.0), (-0.03, 0.15), (-0.05, 0.15)])
def test_a_short_step_back_is_judged_as_a_walk_back(goal: tuple) -> None:
    """tk1-skills-10 F1: a goal under 5 cm behind was judged as a walk forward, so the travel back to it read as against
    its way and stopped it at 0.1 m."""
    sim, daemon, robot = _legs()
    try:
        walked = robot.walk_to(*goal)
    finally:
        daemon.stop()
        sim.close()
    assert walked.ok, walked.detail


@pytest.mark.slow
@pytest.mark.parametrize("back", [0.05, 0.03])
def test_a_short_step_back_after_a_walk_levels_the_head(back: float) -> None:
    """tk1-skills-11 F2: a step back under 5 cm after a walk forward left the head tilted down, where the rear LiDAR looks
    at the ceiling; and one of exactly ARRIVED, 3 cm, which the walk does not count as there (tk1-skills-12 F3)."""
    sim, daemon, robot = _legs()
    try:
        assert robot.walk_to(0.2).ok
        robot.walk_to(-back)
        tilt = robot.status()["servos"]["neck_tilt"]
    finally:
        daemon.stop()
        sim.close()
    assert abs(tilt) < 0.1, f"neck tilt {tilt:.3f} rad, where the watch tilt is {WATCH_TILT:.2f}"


@pytest.mark.slow
@pytest.mark.parametrize("pose", ["fresh", "none"])
@pytest.mark.parametrize("wheels, depth", [(True, 0.5), (True, 0.6), (False, 1.5)])
def test_a_slow_depth_frame_before_a_quick_phone_read_does_not_stop_the_walk(wheels: bool, depth: float, pose: str) -> None:
    """tk1-skills-12 F1: the coast was allowed only through a phone read that hung, so a depth frame that took 0.45 s or
    more, which let the hold run out before a quick phone read, stopped an honest wheeled drive as a 0.21 m jump."""
    from spec.robot import WHEELS

    body = {"body": WHEELS} if wheels else {}
    drops = (5,) if pose == "none" else ()
    walked, moved = _stalled(1.5, **body, at=5, hang=0.0, depth=depth, drops=drops)
    assert walked.ok, walked.detail
    assert abs(moved - 1.5) < 0.1, f"went {moved:.3f} m"
