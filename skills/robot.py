"""The skills: what the robot can be asked to do in one sentence.

Each skill is a bounded action with its limits written here in code. The MCP tools are thin wrappers
over these methods. Time is always the robot's own clock from `status`, so the same code paces itself
correctly on the real robot and on a simulation that runs faster than real time.
"""

from __future__ import annotations

import contextlib
import functools
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from lowlevel.client import DaemonNotAnswering, RobotLink
from lowlevel.control import (
    ARM_JOINTS,
    GRIP_REACHED,
    RAMP_SECONDS,
    RAMPING,
    START_SPEED,
    START_TURN,
    STEPPING,
    Wheels,
)
from lowlevel.daemon import VELOCITY_HOLD
from lowlevel.safety import LIMITS, WAKING
from skills import kinematics
from skills.phone import PhoneLike, base_on_floor, rear_points
from skills.vision import Cameras, CameraUnavailable, Intrinsics, base_to_pixel, pixel_to_base
from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS, SERVO_JOINTS, Side

WALK_SPEED = 0.3
ARRIVED = 0.03
"""Metres from its goal where walk_to counts as there. At 0.08 walks ended 5 to 8 cm short of the goal, and a walk to
a table could not bring its edge within the arms' reach (check 2026-12-02, CRS-2)."""
GAIT_FORWARD = 1.07
"""Metres the legs travel forward per metre of forward speed commanded: dead reckoning counts this, not 1. The
simulated gait ended walks of 0.5, 1 and 2 m 3, 8 and 14.5 cm long, so a foot reached things past the goal and a walk
to a table read its edge as short of the goal and stopped 0.4 m away (re-check 2026-12-02, RR1, RR5). C9's tape
measures the real gait's and sets this. Sideways and backing up end short and are left at 1."""
MAX_WALK_DISTANCE = 2.0
TRAVEL_MARGIN = 0.3
"""walk_to stops once the speeds it has commanded add up to the goal distance plus this, metres, whatever its position
reading says. A frozen phone pose reads as 'not moved' and would otherwise walk on to the deadline: 6.4 m on a 2 m
call (Fable R3 R3-SN-7)."""
NOT_MOVING = "the robot is not moving under its own power"
"""How lowlevel.daemon refuses set_velocity once the legs have taken the stand hold."""
MAX_TURN = math.radians(90.0)
OBSTACLE_DISTANCE = 0.4
"""walk_to stops for anything in its way this far past its toes (its heels, backing up), metres, and nearer than where
the walk ends plus STOP_MARGIN; walking forward with empty hands, plus TOE_MARGIN for a thing WORK_HEIGHT tall or more,
so it can walk up to a table it means to work at."""
STOP_MARGIN = 0.1
TOE_MARGIN = 0.02
"""Metres past where its toes end that a walk forward with empty hands stops for, for a thing WORK_HEIGHT tall or more.
KineBench's pick stands with the table's edge 0.041 m past the toes; at STOP_MARGIN the nearest a walk could end was
0.24 m (check 2026-12-02, CRS-2). A held object, folded to the chest, reaches up to 0.09 m past the toes, so a hand
holding something keeps STOP_MARGIN."""
WORK_HEIGHT = 0.45
"""TOE_MARGIN holds only for a thing at least this tall, metres. From full tilt the depth camera loses a thing 0.1 m
high 0.14 m before the toes and one 0.55 m high 0.04 m before them, and a walk ends up to 8 cm long: at TOE_MARGIN for
everything, a foot struck a box or a shoe 4 to 8 cm past the goal and walk_to answered success (re-check 2026-12-02,
RR1). A table stays in view until the toes are at it; a low thing keeps STOP_MARGIN."""
FACE = 0.05
"""A low reading within this of a tall one along x, metres, is the tall thing's own front (a table's face or apron)."""
COLUMN = 0.05
"""Width of the strips of the lane, metres, each judged on its own for a table's face: across the whole lane a cabinet
over its left half let a box 4 cm in front of it, in front of the right foot, pass as the cabinet's face, and the foot
struck it (Neon review 2026-12-02, M11)."""
OBSTACLE_BAND = (0.03, 1.15)
"""Heights above the floor, metres, of what walk_to stops for: a shoe or a box up to the top of the phone on the head,
1.12 m. The old check looked along the camera's axis and missed everything under about 0.75 m, the work table too
(review 2026-12-01, TKS-2)."""
OVERHEAD_BAND = (0.63, OBSTACLE_BAND[1])
"""Heights, metres, of what the look with the head level checks before a forward walk: above them the floor check,
from full tilt, no longer sees the whole stop distance, and from 0.87 m it saw a workbench, a shelf or the hoist's
cross-members late or never (check 2026-12-02, CRS-3). It starts 3 cm above the work table's 0.6 m at its highest, for
depth noise and the gait's lean: from 0.6 a 0.6 m table's top read as overhead from 1.5 m off and the walk stopped 0.4 m
short of it (Neon review 2026-12-02, C13). In the middle of the way the floor check sees 0.63 m from 0.04 to 0.38 m
past the toes at a 39.5 degree field, against 0.05 to 0.42 m for 0.6 m."""
SWEPT_HALF_WIDTH = 0.25
"""Half the width the robot sweeps as it walks, arms and a carried object included, metres."""
OBSTACLE_PIXELS = 300
"""Depth readings in the robot's way that make an obstacle; fewer is noise."""
SELF_RADIUS = 0.1
"""Depth readings this close to the robot's own legs and arms are the robot (a knee forward in its step, a hand and
what it holds), not an obstacle, metres."""
WATCH_TILT = next(joint.upper for joint in SERVO_JOINTS if joint.name == "neck_tilt")
"""The head's full tilt down. Walking forward, walk_to looks from here: the depth camera then sees the floor from
WATCH_NEAR ahead, and no head pose sees nearer."""
LEVEL_TILT = -DIMENSIONS.depth_pitch
"""The head's tilt up that levels the depth camera, which sits pitched down in the head. From here it sees things 0.85 to
1.15 m above the floor from 0.48 m past the toes across the lane, and in its middle from 0.39 m at 0.85 m, 0.13 m at
0.95, 0 at 1.0 and 0.24 m at 1.15; lower things from 0.52 m (0.8 m up) to 0.96 m (0.63 m up), where the look from full
tilt sees them as the walk comes within 0.18 to 0.43 m."""
LEVEL_CHECK = 0.6
"""Metres past the toes where walk_to checks that the head came level: the lane's corners there, 0.85 and 1.15 m up, are
in the depth camera's view at the 39.5 to 45.5 degree field a D435i unit may have with the neck within 0.08 rad short
of LEVEL_TILT to 0.15 rad past it and panned -0.12 to +0.04 rad (the camera sits 3 cm left of the middle); with the
head at 0 or at full tilt, they are not (Neon review 2026-12-02, C13)."""
HEAD_TOLERANCE = 0.02
"""rad. A neck this close to the pose walk_to looks from is not moved. At 0.05 a tilt servo that settled 1 to 2.5
degrees short of full tilt put the floor ahead out of view and refused every forward walk (check 2026-12-02, CRS-5)."""
DRIFT = 0.1
"""Metres a walk at its goal may find itself off it, turning, and step back onto it unwatched. Turns of 90 degrees with
the phone drifted under 5 cm before stepping back; a reading further off is a jump in the phone's tracking (ARKit
relocalizing) or a push, and walk_to stops (Neon review 2026-12-02, C13)."""
SIDE_STEP = 0.15
"""Metres to the side a walk goes with no check, a side step: the depth camera sees only ahead. A goal further to the side
is walked to only at less than 45 degrees off straight ahead, watching a lane that slants toward it, as far as the camera
at full tilt sees that lane (about 25 degrees off at a 39.5 degree field); turn to face anything further round. Its view
of the floor at its nearest spans 0.41 m either side, so the lane moved this far aside still fits. walk_to checked a
straight lane only, and only at 0.05 m/s ahead or more: walking sideways it checked nothing, and a foot struck a low box
across walk_to(0, 1.5) and walk_to(1, 1) and the robot fell (Neon review 2026-12-02, C13)."""
BACK_STEP = 0.2
"""Metres walk_to backs up without the phone's rear LiDAR, which sees nothing lower than about 0.8 m behind the heels
even then (TKS-4)."""
PAYLOAD_KG = 0.5
GRIP_OPEN, GRIP_CLOSED = 1.2, 0.05
GRIP_SQUEEZE = 0.1
"""Radians past the measured contact angle that a gripper holds during a carry. Holding at GRIP_CLOSED would leave the
servo pushing at stall against the object for the whole carry, near 2.7 A on the 12 V servo rail."""
JAW_MOVED = 0.1
"""Radians the jaw must close from its open reading before contact counts. The widest object the gripper takes, 7 cm,
meets the jaws at about 0.95 rad, 0.25 rad inside GRIP_OPEN, so a real grasp always passes; a jaw that ignores its
goals (limp, or a dead servo) stays where it was and would otherwise read as holding (Fable R3 R3-SW-5)."""
GRIP_SETTLE = 0.01
"""A gripper reading counts as settled once two readings 0.1 s apart agree within this many radians. One reading taken
straight after a command can predate it: the servo bus reads each servo in turn."""


def grip_holds(measured: float, target: float) -> bool:
    """Whether an object holds the gripper off its commanded target. A servo that reached its target, within its own
    positioning error (lowlevel.control.GRIP_REACHED, the line the daemon draws), holds nothing."""
    return measured - target >= GRIP_REACHED


APPROACH = 0.08
"""How far above the object the open hand stops before coming down onto it, metres."""
LIFT = 0.06
RAISE = 0.06
TUCK = {"shoulder_pitch": 0.6, "shoulder_roll": 0.15, "arm_yaw": 0.0, "elbow": -2.0, "wrist_roll": 0.0}
"""Forearm folded up in front of the chest. Passing through it brings a hanging hand up without swinging it
under the edge of a table the robot stands at."""
CARRY_TOLERANCE = 0.05
"""rad. An arm this close to its carry pose on every joint is not moved again before a walk."""


def carry_pose(side: Side, wrist_roll: float = 0.0) -> dict[str, float]:
    """The arm folded to the body for walking with something in the hand: TUCK's shoulder, arm yaw and elbow angles,
    with the wrist roll left where the grasp put it so the object stays upright.

    Walking with the arm as pick leaves it moved the centre of mass 14 mm forward and tripped ankle pitch at 57 s
    with 0.5 kg in the hand, against 117 s empty; folded, about 102 s (Fable R1 actuation re-run, R1L-1).
    """
    mirror = {"shoulder_roll": -1.0, "arm_yaw": -1.0} if side == "right" else {}
    pose = {f"{side}_{name}": angle * mirror.get(name, 1.0) for name, angle in TUCK.items() if name != "wrist_roll"}
    pose[f"{side}_wrist_roll"] = wrist_roll
    return pose
DROP = 0.01
"""place lets go this far above the spot, so the object is not pressed into the surface."""
MIN_WIDTH, MAX_WIDTH = 0.01, 0.07
HAND_PITCH = np.radians(15.0)
"""The gripper comes in this far below level, the most the arm allows across the whole reach at a 0.55 m table."""
POLL = 0.1
SLOW_FRAME = 0.1
"""Seconds a depth or phone read may take before the skill reads the body's posture again for it, timed by Robot._clock:
the wall's on hardware, the simulation's over a SteppingLink. A stall inside the read happens on the robot's time, which
only another status read would tell (Neon re-check 2026-12-02, tk1-skills-1 F5, tk1-skills-7 F4)."""
COAST = 0.08
"""Metres the legs' gait walks on, at most, once the daemon's velocity hold ends: it finishes its step, so the distance
hardly follows the speed. `skills.check coast` read 1.4 to 7.0 cm in simulation from 0.1 to 0.3 m/s by where in its step
the hold ends; taken as seconds of the speed held it was 0.1 s, under half of 7 cm at 0.3 m/s (tk1-skills-10 F2,
tk1-skills-12 F2, tk1-skills-13 F2). C9 measures the real gait's. A wheeled base ramps down at Wheels.ACCELERATION
instead and goes speed ** 2 / (2 * ACCELERATION), 9 cm from 0.3 m/s (tk1-skills-11 F1)."""
JUMP = 0.05
"""Metres a phone pose may move past what the walk's top speed allows between two reads, the time between them and one
velocity hold, before walk_to takes it for a jump in the tracking (ARKit relocalizing) and stops (Neon re-check
2026-12-02, tk1-skills-1 F1)."""


def reach(
    side: Side, target: np.ndarray, start: dict[str, float], grip: np.ndarray = kinematics.GRIP_OFFSET
) -> dict[str, float] | None:
    """Arm angles that put the grip point on `target` with the hand coming in nearly level and the jaws closing
    horizontally, or None when the arm cannot. `start` is the arm's current pose; the answer stays near it."""
    away = target - kinematics.shoulder(side)
    away[2] = 0.0
    level = away / max(float(np.linalg.norm(away)), 1e-6)
    pointing = np.cos(HAND_PITCH) * level - np.sin(HAND_PITCH) * np.array([0.0, 0.0, 1.0])
    wrist = f"{side}_wrist_roll"
    roll = start.get(wrist, 0.0)
    for _ in range(4):
        angles = kinematics.solve(side, target, start | {wrist: roll}, pointing, grip=grip)
        if angles is None:
            return None
        flat = kinematics.level_jaws(side, angles | {wrist: roll})
        if abs(flat - roll) < 0.01:
            return angles | {wrist: roll}
        roll, start = flat, start | angles
    return None


def grasp_plan(
    side: Side, target: np.ndarray, width: float, start: dict[str, float]
) -> list[dict[str, float]] | None:
    """High over the object, just above it, around it, and lifted. Coming down from above keeps the hand clear of
    the table edge and out of the space near the shoulder that the folded arm cannot reach."""
    grip = kinematics.aim(width)
    grasp = reach(side, target, start, grip)
    if grasp is None:
        return None
    up = np.array([0.0, 0.0, 1.0])
    plan = [
        reach(side, target + (APPROACH + RAISE) * up, grasp, grip),
        reach(side, target + APPROACH * up, grasp, grip),
        grasp,
        reach(side, target + LIFT * up, grasp, grip),
    ]
    return None if any(step is None for step in plan) else plan  # type: ignore[return-value]


def place_plan(
    side: Side, target: np.ndarray, width: float, start: dict[str, float]
) -> list[dict[str, float]] | None:
    """Above the spot and down onto it, holding an object `width` wide; `target` is where its centre should go."""
    held = kinematics.held(width)
    down = reach(side, target, start, held)
    above = None if down is None else reach(side, target + np.array([0.0, 0.0, LIFT]), down, held)
    return None if above is None or down is None else [above, down]


def _own_body(angles: dict[str, float]) -> np.ndarray:
    """Points along the robot's own legs and arms, base frame: a depth reading within SELF_RADIUS of one is the robot."""
    poses = link_transforms(angles)
    points = []
    for side in ("left", "right"):
        toe = poses[f"{side}_foot"] @ np.array([DIMENSIONS.foot_toe, 0.0, -DIMENSIONS.ankle_height, 1.0])
        grip = poses[f"{side}_hand"] @ kinematics.GRIP_OFFSET
        for chain in (("thigh", "shin", "foot"), ("upper_arm", "forearm", "hand")):
            joints = [poses[f"{side}_{link}"][:3, 3] for link in chain] + [(toe if chain[0] == "thigh" else grip)[:3]]
            for start, end in zip(joints, joints[1:], strict=False):  # each joint to the next
                points += [start, (start + end) / 2.0, end]
    return np.array(points)


def watch_near(intrinsics: Intrinsics) -> float:
    """Metres ahead of the hips where the floor walk_to must see begins: where the depth camera's bottom row meets the
    floor with the head HEAD_TOLERANCE short of full tilt and as far off in pan, from the unit's own intrinsics. 0.263 m at
    the D435i colour stream's 42.5 degrees, 0.289 m at the 39.5 its tolerance allows."""
    servos = {"neck_pan": 0.0, "neck_tilt": WATCH_TILT - HEAD_TOLERANCE}
    row = intrinsics.height - 1.0
    start, step = (pixel_to_base(intrinsics.cx, row, r, intrinsics, "depth", servos) for r in (0.0, 1.0))
    reach = (-DIMENSIONS.working_height - start[2]) / (step[2] - start[2])
    near = float(start[0] + reach * (step[0] - start[0]))
    # The pan is left alone within HEAD_TOLERANCE too, and 0.02 rad off it put a corner of the lane on row 482.6 of
    # 480, so walk_to refused for a floor out of view (Neon review 2026-12-02, minor): out to where both corners are seen.
    floor = -DIMENSIONS.working_height
    while near < 1.0 and not all(
        (pixel := base_to_pixel(np.array([near, y, floor]), intrinsics, "depth", servos | {"neck_pan": pan})) is not None
        and 0 <= pixel[0] < intrinsics.width
        and 0 <= pixel[1] < intrinsics.height
        for pan in (-HEAD_TOLERANCE, HEAD_TOLERANCE)
        # and the lane a side step moves SIDE_STEP aside, which walk_to(0.06, 0.15) refused for with the pan that far
        # off (Neon re-check 2026-12-02, tk1-skills-1 F6)
        for y in (-SWEPT_HALF_WIDTH - SIDE_STEP, SWEPT_HALF_WIDTH + SIDE_STEP)
    ):
        near += 0.001
    return near


def level_corners(
    goal: tuple[float, float] | None, ahead: float, servos: dict[str, float], intrinsics: Intrinsics
) -> list[Any]:
    """Where the corners of the lane to `goal`, 0.85 m and OVERHEAD_BAND's top above the floor, fall in the depth image
    with the neck at `servos`: LEVEL_CHECK past the toes and where the walk ends."""
    toe = DIMENSIONS.foot_toe
    return [
        base_to_pixel(np.array([x, lane_offset(x, goal) + y, z - DIMENSIONS.working_height]), intrinsics, "depth", servos)
        for x in (toe + LEVEL_CHECK, toe + max(ahead, LEVEL_CHECK))
        for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
        for z in (0.85, OVERHEAD_BAND[1])
    ]


def _in_view(pixels: list[Any], intrinsics: Intrinsics) -> bool:
    return all(c is not None and 0 <= c[0] < intrinsics.width and 0 <= c[1] < intrinsics.height for c in pixels)


LEVEL_FIELDS = (39.5, 42.5, 45.5)
"""Degrees: the colour field a D435i unit may have, as LEVEL_CHECK takes it."""


def walk_reach(began: float, ended: float, read_at: float, now: float, coast: float = 0.0) -> float:
    """How far the legs can move between two phone poses, metres: one read between robot times `began` and `ended`, the
    next between `read_at` and `now`. A pose is taken somewhere in its read, and through a read that hangs the legs walk
    at most the velocity hold the last command started; between reads, at full speed. A whole velocity hold on every
    read let 0.2 m jumps through each 0.1 s tick, and a read's start time taken as its pose's let a 0.6 m jump through
    after a 2 s hang (Neon re-check 2026-12-02, tk1-skills-6 F2). A read that outlasts the hold adds `coast`, metres the
    base goes on after it at full speed, or an honest 1 s stall on wheels read as a 0.24 m jump (tk1-skills-13 F3)."""
    reads = (max(ended - began, 0.0), max(now - read_at, 0.0))
    held = sum(min(read, VELOCITY_HOLD) for read in reads)
    on = coast if max(reads) >= VELOCITY_HOLD else 0.0
    return max(GAIT_FORWARD, 1.0) * WALK_SPEED * (held + max(read_at - ended, 0.0)) + on


def level_pan(goal: tuple[float, float]) -> float:
    """The neck pan, radians, for the look with the head level before a walk to `goal`: the middle of the pans that keep
    its slanted lane in view at every field a unit may have, or 0 straight ahead or where none does. Looking straight
    ahead the lane's far edge left the view of a walk 22 degrees off (Neon re-check 2026-12-02, tk1-skills-1 F2)."""
    if abs(goal[1]) < 1e-3:
        return 0.0
    fields = [Intrinsics.from_fov(640, 480, fov) for fov in LEVEL_FIELDS]
    fits = [
        float(pan)
        for pan in np.arange(-0.9, 0.9001, 0.02)
        if all(
            _in_view(level_corners(goal, goal[0], {"neck_pan": float(pan), "neck_tilt": LEVEL_TILT}, f), f)
            for f in fields
        )
    ]
    return round((min(fits) + max(fits)) / 2.0, 3) if fits else 0.0


def lane_offset(x: Any, goal: tuple[float, float] | None) -> Any:
    """How far left of straight ahead the middle of the robot's way lies `x` metres ahead of the hips, walking straight
    to `goal` (x ahead, y left, metres): a walk holds its heading as it steps aside, so its lane slants toward the goal
    and runs straight on past it. No goal, or none to the side: straight ahead."""
    if goal is None or goal[1] == 0.0:
        return 0.0
    if abs(goal[0]) < 1e-3:
        return goal[1]
    return goal[1] * np.clip(np.asarray(x, float) / goal[0], 0.0, 1.0)


def in_the_way(
    points: np.ndarray,
    down: Any,
    near: float,
    far: float,
    ahead: float = 1.0,
    band: tuple[float, float] = OBSTACLE_BAND,
    goal: tuple[float, float] | None = None,
) -> float | None:
    """How far past `near` the nearest thing in the robot's way is, metres, or None when nothing is.

    `points` are depth readings in the base frame, NaN where there is none. `down` is the IMU's unit gravity in that
    frame (status 'gravity'), so a body leaning in its gait does not read the floor ahead as an obstacle. What counts is
    `band` above the floor, inside the swept width, between `near` and `far` along x; `ahead` -1 looks behind.
    The swept width is about the way to `goal` (lane_offset).
    """
    x = ahead * points[..., 0]
    height = DIMENSIONS.working_height - points @ np.asarray(down if down is not None else (0.0, 0.0, -1.0), float)
    low, high = band
    aside = np.abs(points[..., 1] - lane_offset(points[..., 0], goal))
    inside = (x > near) & (x < far) & (aside < SWEPT_HALF_WIDTH) & (height > low) & (height < high)
    if np.count_nonzero(inside) <= OBSTACLE_PIXELS:
        return None
    return float(np.percentile(x[inside], 2)) - near


def _not_a_face(points: np.ndarray, down: Any, near: float, far: float, goal: tuple[float, float]) -> float | None:
    """How far past `near` the nearest thing in the way is that is not the lower face of something WORK_HEIGHT tall
    within FACE behind it in the same COLUMN-wide strip of the lane, or None.

    A table's face enters the stop distance bottom first: with the body leaning in its gait its top lies a few
    centimetres further on along x, and a walk to a 0.55 or 0.6 m table from 1.5 m stopped 0.39 m short of it (Neon
    review 2026-12-02, C13), so the tall part is looked for up to FACE past `far`.
    """
    x = points[:, 0]
    height = DIMENSIONS.working_height - points @ np.asarray(down if down is not None else (0.0, 0.0, -1.0), float)
    aside = points[:, 1] - lane_offset(x, goal)
    strips = round(2 * SWEPT_HALF_WIDTH / COLUMN)
    inside = (x > near) & (np.abs(aside) < SWEPT_HALF_WIDTH)
    strip = np.clip(np.floor((np.where(inside, aside, 0.0) + SWEPT_HALF_WIDTH) / COLUMN), 0, strips - 1).astype(int)
    tall = inside & (x < far + FACE) & (height > WORK_HEIGHT) & (height < OBSTACLE_BAND[1])
    front = np.full(strips, np.inf)
    for s in range(strips):
        found = x[tall & (strip == s)]
        if found.size > OBSTACLE_PIXELS / strips:
            front[s] = np.percentile(found, 2)
    face = inside & (x >= front[strip] - FACE)
    return in_the_way(np.where(face[:, None], np.nan, points), down, near, far, goal=goal)


@dataclass(frozen=True)
class Outcome:
    ok: bool
    detail: str
    data: dict[str, Any] | None = None


NECK = ("neck_pan", "neck_tilt")
"""Servos whose angles place the head cameras. Without current readings of both, a pixel cannot be placed."""


def _finite_number(value: Any) -> float | None:
    """Return `value` as a finite float, or None for missing, boolean, non-numeric, or non-finite values."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _not_finite(**values: float) -> str | None:
    """Why a skill must refuse its arguments, or None. NaN compares False with every limit, so it would pass them all."""
    for name, value in values.items():
        if not math.isfinite(float(value)):
            return f"{name} is not a finite number"
    return None


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Stopped(Exception):
    """The robot stopped while a skill was running: a stop, an e-stop, any trip, or a stand from elsewhere."""


class Refused(Exception):
    """The daemon refused a command a skill depends on, so the skill cannot go on as planned."""


class Cancelled(Exception):
    """The tool call running this skill was cancelled by the client."""


ARM_NAMES = frozenset(j.name for j in ARM_JOINTS)


def _abortable(skill):
    """Run a skill so that anything that stops the robot while it runs ends it with a failed Outcome.

    MCP tools run on worker threads over one Robot. The skill's first status read records the daemon's stop count,
    its epoch (which changes on every trip and every stand) and whether the robot was running. A later read that sees
    either counter change, or a running robot no longer running, raises Stopped. A refused command raises Refused. A
    cancelled tool call raises Cancelled, after which the robot holds where it is. The baseline is per thread, so a
    get_status on another thread is never affected.
    """

    @functools.wraps(skill)
    def run(self: Robot, *args, **kwargs):
        if getattr(self._skill, "base", None) is not None:  # nested (turn calls walk_to): the outer call owns it
            return skill(self, *args, **kwargs)
        self._skill.base = {}
        try:
            self.status()  # the baseline, read before the skill sends anything
            return skill(self, *args, **kwargs)
        except Stopped as why:
            return Outcome(False, f"stopped: {why}. Call stand to go on")
        except Refused as why:
            return Outcome(False, f"the robot refused a command: {why}")
        except Cancelled:
            self._skill.base = None
            self._skill.cancel = None
            self._hold()
            return Outcome(False, "cancelled: the robot holds where it is")
        finally:
            self._skill.base = None

    return run


class Robot:
    def __init__(
        self, link: RobotLink, cameras: Cameras | None = None, phone: PhoneLike | None = None
    ) -> None:
        self.link = link
        self.cameras = cameras
        self.phone = phone
        self._skill = threading.local()  # what each hand holds lives in the daemon (status 'held'), R3-SW-6
        self._grip_targets: dict[str, float] = {}
        """The gripper target each hand's pick closed it to: a gripper that reaches it holds nothing (TKS-1)."""

    def status(self) -> dict[str, Any]:
        cancel = getattr(self._skill, "cancel", None)
        if cancel is not None and cancel.is_set():
            raise Cancelled
        status = self.link.call("status")
        base = getattr(self._skill, "base", None)
        if base is not None and isinstance(status, dict):
            if not base:
                base.update(
                    stop_count=status.get("stop_count"),
                    epoch=status.get("epoch"),
                    running=status.get("safety") == "running",
                )
            elif status.get("stop_count") != base["stop_count"]:
                raise Stopped("a stop was requested while it ran")
            elif base["epoch"] is not None and status.get("epoch") != base["epoch"]:
                fault = status.get("fault") or "a stand from elsewhere"
                raise Stopped(f"the robot was stopped or stood up again while it ran ({fault})")
            elif base["running"] and status.get("safety") != "running":
                raise Stopped(f"the robot stopped while it ran ({status.get('fault')})")
            if "time" in status and _finite_number(status["time"]) is None:
                raise Stopped(status.get("fault") or "no finite robot clock")
        return status

    @contextlib.contextmanager
    def cancel_on(self, event: threading.Event):
        """While this block runs on this thread, setting `event` ends the running skill (see Cancelled)."""
        self._skill.cancel = event
        try:
            yield
        finally:
            self._skill.cancel = None

    def _send(self, method: str, **params: Any) -> Any:
        """Send a command a skill depends on. A refusal raises Refused instead of being ignored."""
        reply = self.link.call(method, **params)
        if isinstance(reply, dict) and reply.get("ok") is False:
            raise Refused(reply.get("reason") or method)
        return reply

    def _hold(self) -> None:
        """Best effort after a cancelled tool call: stop walking and hold the arms where they are."""
        try:
            self.link.call("set_velocity")
            joints = self.status().get("joints") or {}
            arms = {
                name: angle
                for name, joint in joints.items()
                if name in ARM_NAMES
                and isinstance(joint, dict)
                and (angle := _finite_number(joint.get("angle"))) is not None
            }
            if arms:
                self.link.call("set_arms", angles=arms)
        except Exception:
            pass  # the robot keeps what it was last told; stop is always available

    def _wait(self, seconds: float, since: dict[str, Any] | None = None) -> dict[str, Any]:
        """Block for `seconds` of robot time, from `since` if given, and return the status at the end."""
        status = since or self.status()
        now = _finite_number(status.get("time"))
        if now is None:
            raise Stopped(status.get("fault") or "no finite robot clock")
        end = now + seconds
        while now < end:
            self.link.pause(end - now)
            status = self.status()
            now = _finite_number(status.get("time"))
            if now is None:
                raise Stopped(status.get("fault") or "no finite robot clock")
        return status

    def _settled_grip(self, gripper: str, timeout: float = 1.0) -> float | None:
        """The gripper's angle once two readings 0.1 s apart agree, or None if it still moves after `timeout`."""
        status = self.status()
        start = _finite_number(status.get("time"))
        if start is None:
            raise Stopped(status.get("fault") or "no finite robot clock")
        last = _finite_number((status.get("servos") or {}).get(gripper))
        while status["time"] - start < timeout:
            status = self._wait(0.1)
            now = _finite_number((status.get("servos") or {}).get(gripper))  # absent while no valid reading
            if now is not None and last is not None and abs(now - last) <= GRIP_SETTLE:
                return now
            last = now
        return None

    def show_face(self, expression: str, text: str = "") -> Outcome:
        if self.phone is None:
            return Outcome(False, "no phone is on the head")
        try:
            self.phone.face(expression, text)
        except (OSError, RuntimeError, ValueError) as failure:
            return Outcome(False, f"the phone did not take it: {failure}")
        return Outcome(True, f"showing {expression}" + (f" with '{text}'" if text else ""))

    @_abortable
    def point_head(self, pan_degrees: float, tilt_degrees: float) -> Outcome:
        """Turn the head: pan left positive, tilt down positive. Limited to the neck's range."""
        bad = _not_finite(pan_degrees=pan_degrees, tilt_degrees=tilt_degrees)
        if bad:
            return Outcome(False, bad)
        reply = self.link.call(
            "set_servos",
            angles={"neck_pan": math.radians(pan_degrees), "neck_tilt": math.radians(tilt_degrees)},
        )
        if not reply["ok"]:
            return Outcome(False, reply["reason"])
        self._wait(0.8)
        pan, tilt = (math.degrees(reply["applied"][name]) for name in ("neck_pan", "neck_tilt"))
        return Outcome(True, f"head at pan {pan:.0f}, tilt {tilt:.0f} degrees", {"pan": pan, "tilt": tilt})

    def stop(self) -> Outcome:
        reply = self.link.call("stop")
        if not (isinstance(reply, dict) and reply.get("ok")):
            return Outcome(False, f"the daemon did not confirm the stop: {reply}")
        return Outcome(True, "every actuator is damped")

    @_abortable
    def stand(self) -> Outcome:
        base = self._skill.base
        since = base.get("stop_count")
        guard = {"stop_count": since} if isinstance(since, int) else {}  # the daemon refuses if a stop came since
        reply = self.link.call("stand", **guard)
        if not reply["ok"] and reply["reason"] == STEPPING:
            self.link.call("set_velocity")  # the loop takes the stand hold itself once both feet are down
            status = self.status()
            deadline = status["time"] + LIMITS.still_timeout
            while status.get("behaviour") == "walk" and status["time"] < deadline:
                status = self._wait(POLL)
            # standing now, this changes nothing; still walking, it refuses and names the stillness gate (NOT_STILL)
            reply = self.link.call("stand", **guard)
        if not reply["ok"] and reply["reason"].startswith(WAKING):
            self._wait(0.2)  # the daemon re-armed actuators after a power-clear; real ones answer a little late
            reply = self.link.call("stand", **guard)
        if not reply["ok"]:
            return Outcome(False, f"cannot stand: {reply['reason']}")
        if "epoch" in reply:  # this stand's own reset moved the epoch: watch for changes from here
            base.update(epoch=reply["epoch"], running=True)
        self._wait(2.5)  # a trip during the wait now ends the skill instead of reporting 'standing'
        return Outcome(True, "standing")

    def _ensure_walking(self) -> str | None:
        status = self.status()
        if not any(status["max_speed"]):
            return f"the robot is on its {status['body']} and cannot move"
        if status["safety"] != "running" or status["behaviour"] == "idle":
            return f"the robot is not standing ({status['fault'] or 'idle'}). Call stand first."
        if status["behaviour"] != "walk":
            reply = self.link.call("walk")
            if not reply["ok"] and reply["reason"] == RAMPING:
                self._wait(RAMP_SECONDS)  # the legs took the stand hold a moment ago: let its ramp finish
                reply = self.link.call("walk")
            if not reply["ok"]:
                return reply["reason"]
        return None

    def _path_blocked(
        self, status: dict[str, Any], ahead: float, level: bool = False, aside: float = 0.0
    ) -> float | None:
        """How far past the toes the nearest thing in the robot's way is, from the depth camera, if within the stop
        distance; `ahead` is how much further the walk goes, `aside` how far left it goes meanwhile. Raises CameraUnavailable when the floor ahead is out of
        view or mostly unread (closer than the camera's 0.2 m minimum, or a surface it cannot read): that is no check.
        `level`: the head is at LEVEL_TILT, and what counts is OVERHEAD_BAND above the floor out to where the walk
        ends, wherever the stop distance; the floor is not in view and not checked.
        """
        if self.cameras is None:
            return None
        raw_servos = status.get("servos") or {}
        if not all(_finite_number(raw_servos.get(name)) is not None for name in NECK):
            raise CameraUnavailable("no current reading of the neck angles")
        servos = {name: angle for name, raw in raw_servos.items() if (angle := _finite_number(raw)) is not None}
        asked = self._clock()
        depth, intrinsics = self.cameras.depth()
        if self._clock() - asked > SLOW_FRAME:
            # A frame that came late shows the body as it stood then, not as the status read before it: a 0.8 s stall
            # mid-step read the floor 3 to 5 cm high and stopped an empty walk for it (Neon re-check 2026-12-02,
            # tk1-skills-1 F5)
            status = self.status()
            raw_servos = status.get("servos") or {}
            if not all(_finite_number(raw_servos.get(name)) is not None for name in NECK):
                raise CameraUnavailable("no current reading of the neck angles")
            servos = {name: angle for name, raw in raw_servos.items() if (angle := _finite_number(raw)) is not None}
        toe = DIMENSIONS.foot_toe
        down = status.get("gravity")
        far = toe + max(ahead, 0.0) + STOP_MARGIN
        goal = (ahead, aside)
        if level:
            # The look found nothing wherever it could not read, and trusted the head to have come level: glass, a
            # black panel or a thing nearer than the camera's 0.2 m, or a tilt servo that stayed down, read as nothing
            # in the way, and the robot walked 1.5 m under a slab (Neon review 2026-12-02, C13; re-check RR6).
            # Every pixel's ray starts in the lane: the camera is ahead of the toes, at head height.
            # The lane slants toward a goal to the side, and its far edge left the view of a walk 22 degrees off
            # straight ahead, which then walked into a beam at head height (Neon re-check 2026-12-02, tk1-skills-1 F2):
            # its corners are checked where the check begins and where the walk ends.
            sent_pan = level_pan(goal)
            if abs(servos["neck_pan"] - sent_pan) > HEAD_TOLERANCE:
                # A pan servo that stayed put read as a goal too far to the side (Neon re-check 2026-12-02, tk1-skills-6 F5)
                raise CameraUnavailable(
                    f"the head did not pan where it was sent (neck pan {servos['neck_pan']:.2f} rad, sent {sent_pan:.2f})"
                )
            corners = level_corners(None, ahead, servos | {"neck_pan": 0.0}, intrinsics)
            if not _in_view(corners, intrinsics):
                raise CameraUnavailable(
                    f"the head is not level (neck tilt {servos['neck_tilt']:.2f} rad, pan {servos['neck_pan']:.2f}; "
                    f"level is {LEVEL_TILT:.2f}, 0)"
                )
            corners = level_corners(goal, ahead, servos, intrinsics)
            if not _in_view(corners, intrinsics):
                raise CameraUnavailable(
                    "the way to a goal this far to the side is out of the level camera's view, which looks for things "
                    "at head height (turn to face the goal first)"
                )
            us, vs = np.array(corners).T
            band = depth[int(vs.min()) : int(vs.max()) + 1, int(us.min()) : int(us.max()) + 1]
            # The whole image's share let a lower half reading the floor hide an upper band read nowhere, and the robot
            # walked under a slab at 1.10 m (Neon re-check 2026-12-02, tk1-skills-1 F3): the box the lane's corners
            # 0.85 to 1.15 m up span is judged on its own, its upper and lower halves each, as the floor's share of the
            # box could hide the band at head height too.
            rows = len(band) // 2
            if np.isnan(depth).mean() > 0.5 or any(np.isnan(part).mean() > 0.5 for part in (band[:rows], band[rows:])):
                raise CameraUnavailable(
                    "the depth camera reads nothing on most of the way at head height (glass, a dark or shiny surface, "
                    "sunlight, something nearer than 0.2 m, or open space past its range)"
                )
        else:
            corners = [
                base_to_pixel(np.array([x, lane_offset(x, goal) + y, -DIMENSIONS.working_height]), intrinsics, "depth", servos)
                for x in (watch_near(intrinsics), toe + OBSTACLE_DISTANCE)
                for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
            ]
            if any(c is None or not (0 <= c[0] < intrinsics.width and 0 <= c[1] < intrinsics.height) for c in corners):
                slant = math.degrees(math.atan2(aside, max(ahead, 1e-3)))
                where = (
                    "ahead"
                    if abs(lane_offset(toe + OBSTACLE_DISTANCE, goal)) < 0.01
                    else f"along its way, {abs(slant):.0f} degrees to its {'left' if aside > 0 else 'right'} (turn to "
                    "face the goal first)"
                )
                raise CameraUnavailable(f"the floor {where} is out of the depth camera's view")
            us, vs = np.array(corners).T
            floor = depth[int(vs.min()) : int(vs.max()) + 1, int(us.min()) : int(us.max()) + 1]
            if np.isnan(floor).mean() > 0.5:
                raise CameraUnavailable("the depth camera reads nothing on most of the floor ahead")
        v, u = np.indices(depth.shape)
        points = pixel_to_base(u, v, depth, intrinsics, "depth", servos).reshape(-1, 3)
        far = far if level else min(far, toe + OBSTACLE_DISTANCE)
        aside_of_lane = np.abs(points[:, 1] - lane_offset(points[:, 0], goal))
        lane = np.flatnonzero((points[:, 0] > toe) & (points[:, 0] < far) & (aside_of_lane < SWEPT_HALF_WIDTH))
        joint_angles: dict[str, float] = {}
        for name, joint in (status.get("joints") or {}).items():
            angle = _finite_number(joint.get("angle") if isinstance(joint, dict) else None)
            if angle is None:
                raise CameraUnavailable(f"no finite reading of joint angle '{name}'")
            joint_angles[name] = angle
        body = _own_body(joint_angles | servos)
        mine = (np.linalg.norm(points[lane, None, :] - body[None], axis=-1) < SELF_RADIUS).any(axis=1)
        points[lane[mine]] = np.nan  # a knee forward in its step, a hand and what it holds
        if level:
            return in_the_way(points, down, toe, far, band=OVERHEAD_BAND, goal=goal)
        nearest = in_the_way(points, down, toe, far, goal=goal)
        if nearest is None or status.get("held"):
            return nearest
        # empty hands, walking forward: a table may come within TOE_MARGIN of the toes, a low thing may not (RR1)
        low = _not_a_face(points, down, toe, far, goal)
        if low is not None:
            return low
        return nearest if nearest < max(ahead, 0.0) + TOE_MARGIN else None

    def _halt(self, detail: str, position: np.ndarray) -> Outcome:
        """End a walk short of its goal standing still, as a finished one ends, so pick, place or a look can follow."""
        self.link.call("set_velocity")
        settled = self.stand()
        return Outcome(False, detail if settled.ok else f"{detail}, then {settled.detail}", {"travelled": position.tolist()})

    def _clock(self) -> float:
        """Seconds as the robot's time runs: the wall's on hardware, the simulation's own over a SteppingLink, which runs
        it faster than the wall, so a 0.6 s simulated stall took 0.07 s of wall time, was taken as a quick read and its
        hang as a jump (Neon re-check 2026-12-02, tk1-skills-7 F4)."""
        clock = getattr(self.link, "clock", None)
        return float(clock()) if callable(clock) else time.monotonic()

    def _after_read(self, status: dict[str, Any], read_at: float, asked: float) -> tuple[dict[str, Any], float]:
        """The status to go on with after a phone read begun at robot time `read_at` and wall time `asked`, and the robot
        time by which its pose was taken. A read that hung past SLOW_FRAME reads the status again, as the pose may be
        from its end (Neon re-check 2026-12-02, tk1-skills-6 F2); a quick one counts its own length."""
        took = self._clock() - asked
        if took > SLOW_FRAME:
            status = self.status()
            return status, max(status["time"], read_at)
        return status, read_at + took

    def _look_from(self, status: dict[str, Any], tilt: float, pan: float = 0.0) -> None:
        """Point the head at `tilt` and `pan`, straight ahead by default, where walk_to's obstacle check needs it, unless
        it is there."""
        servos = status.get("servos") or {}
        pan_now = _finite_number(servos.get("neck_pan"))
        tilt_now = _finite_number(servos.get("neck_tilt"))
        if (
            pan_now is not None
            and tilt_now is not None
            and abs(pan_now - pan) < HEAD_TOLERANCE
            and abs(tilt_now - tilt) < HEAD_TOLERANCE
        ):
            return
        self._send("set_servos", angles={"neck_pan": pan, "neck_tilt": tilt})
        self._wait(0.8)

    def _let_go(self, side: str) -> None:
        """Forget what a hand held: the daemon's record of it and the arm's feed-forward for its weight."""
        self._send("set_payload", side=side, kg=0.0)
        self._send("set_held", side=side)
        self._grip_targets.pop(side, None)

    def _dropped(self, status: dict[str, Any], sides: list[str]) -> list[str]:
        """Which of `sides`, each holding something when a skill began, has dropped it since (review 2026-12-01,
        TKS-1): the daemon saw its jaws close and lists it in 'dropped', or the jaws read at the target pick closed
        them to, which nothing between them would allow. A drop seen here is forgotten here."""
        held, servos = status.get("held") or {}, status.get("servos") or {}
        gone = []
        for side in sides:
            target, angle = self._grip_targets.get(side), _finite_number(servos.get(f"{side}_gripper"))
            if side not in held:
                self._grip_targets.pop(side, None)
                if side in (status.get("dropped") or ()):
                    gone.append(side)
            elif target is not None and angle is not None and not grip_holds(angle, target):
                self._let_go(side)
                gone.append(side)
        return gone

    @_abortable
    def walk_to(self, forward: float, left: float = 0.0, heading_degrees: float = 0.0) -> Outcome:
        """Walk to a point given in the robot's current frame, then face `heading_degrees` relative to the start.
        A hand that held something at the start and has dropped it on the way is named: the walk is then a failure."""
        held = list(self.status().get("held") or {})
        outcome = self._walk(forward, left, heading_degrees, held)
        if outcome.data and outcome.data.get("dropped"):
            return outcome  # seen on the way and named already
        dropped = self._dropped(self.status(), held) if held else []
        if not dropped:
            return outcome
        said = " and ".join(f"the {side} hand dropped it" for side in dropped)
        return Outcome(False, f"{outcome.detail}, but {said}: look for it", outcome.data)

    def _walk(self, forward: float, left: float, heading_degrees: float, held: list[str]) -> Outcome:
        bad = _not_finite(forward=forward, left=left, heading_degrees=heading_degrees)
        if bad:
            return Outcome(False, bad)
        distance = math.hypot(forward, left)
        if not distance <= MAX_WALK_DISTANCE:  # written to fail closed: NaN compares False
            return Outcome(
                False, f"{distance:.1f} m is more than the {MAX_WALK_DISTANCE:.0f} m allowed per call"
            )
        if abs(left) > SIDE_STEP and forward < abs(left):
            return Outcome(
                False,
                f"the goal is {abs(left):.2f} m to the {'left' if left > 0 else 'right'} and walk_to watches only the "
                f"way ahead: it steps at most {SIDE_STEP:.2f} m sideways, and goes further aside only less than 45 "
                f"degrees off straight ahead. turn({math.degrees(math.atan2(left, forward)):.0f}) to face it first "
                "(at most 90 per call), then walk forward",
            )
        before = self.status()
        overhead = None  # how far past the toes the nearest thing OVERHEAD_BAND up lay when the walk began (CRS-3)
        if any(before.get("max_speed") or ()) and before.get("safety") == "running" and before.get("behaviour") != "idle":
            self._fold_held_arms(before)  # a hand holding something walks with its arm folded to the body (R1L-1)
            # The obstacle checks see only where the head points: what hangs over the way from level, once (CRS-3),
            # the floor ahead from full tilt (TKS-2), behind with the head level (TKS-4).
            if forward > 0.05 and self.cameras is not None:
                self._look_from(self.status(), LEVEL_TILT, level_pan((forward, left)))
                try:
                    overhead = self._path_blocked(self.status(), forward, level=True, aside=left)
                except CameraUnavailable as error:
                    return Outcome(False, f"did not start: {error}, so what hangs over the way ahead cannot be checked")
            if forward >= 0.0 and distance >= ARRIVED and self.cameras is not None:
                self._look_from(self.status(), WATCH_TILT)
            elif forward < 0.0 and distance >= ARRIVED and self.phone is not None:
                # Any step back, not only one past BACK_STEP: tilted down the rear LiDAR looks at the ceiling and read
                # that as nothing behind (Neon review 2026-12-02, minor)
                self._look_from(self.status(), 0.0)
        refused = self._ensure_walking()
        if refused:
            return Outcome(False, refused)
        status = self.status()
        start_yaw, last_time = status["yaw"], status["time"]
        # Legs step sideways; a wheeled base cannot, so it turns toward the goal and drives.
        holonomic = status["max_speed"][1] > 0.0
        top_coast = COAST if holonomic else WALK_SPEED**2 / (2.0 * Wheels.ACCELERATION)  # metres after a hold at full speed
        position = np.zeros(2)
        goal = np.array([forward, left])
        deadline = status["time"] + distance / (0.5 * WALK_SPEED) + 8.0
        if self.phone is not None and hasattr(self.phone, "new_origin"):
            self.phone.new_origin()  # this walk's poses all come from the world its first one is in (skills.phone)
        read_at, asked = status["time"], self._clock()
        origin = self._on_floor(status["servos"])
        status, read_until = self._after_read(status, read_at, asked)
        if origin is None and start_yaw is None:
            # The legs are walking by now: a plain return left them stepping in place (Neon re-check 2026-12-02,
            # tk1-skills-1 F4)
            return self._halt("no heading from the IMU, so the robot cannot steer. Check get_status", position)
        # Obstacles are checked the way the robot is driving: ahead going forward, behind backing up.
        moving = math.copysign(1.0, forward) if abs(forward) > 0.05 else 0.0
        remaining = goal.copy()
        rearmed = False
        # Reached the goal once: from then on the walk turns to its heading and only steps back onto it. A turn starts
        # there: begun False, a pose jump on its first reads stepped it 0.25 m off its spot unwatched, past DRIFT's stop
        # (Neon re-check 2026-12-02, tk1-skills-1 F1).
        settled = distance < ARRIVED
        # The robot times the last phone pose was read between, and the position it gave. Seeded from the origin: begun
        # empty, a jump on the walk's second read went unchecked and ended walk_to(1.0) in place as arrived (Neon
        # re-check 2026-12-02, tk1-skills-6 F1).
        last_seen = (read_at, read_until, np.zeros(2)) if origin is not None else None
        commanded_travel = 0.0
        told_since = 0.0  # travel commanded since the last phone pose was accepted
        sent = None  # the velocity the daemon holds, as its reply to set_velocity gave it
        counted = 0.0  # seconds of the velocity held since the last command that the travel counts
        lapsed = np.zeros(2)  # travel in a velocity hold that ran out before the next command, not yet counted
        blind = 0.0  # seconds steered on commanded speeds although the walk began on the phone's tracking
        along = 0.0  # metres told along the walk's way from its start, in its start frame
        cos, sin = 1.0, 0.0  # the heading from the start, as last read
        while True:
            way = "ahead" if moving > 0.0 else "behind"
            try:
                blocked = (
                    self._path_blocked(status, float(remaining[0]), aside=float(remaining[1]))
                    if moving > 0.0
                    else self._behind_blocked(status, -float(remaining[0]), forward < -BACK_STEP, float(remaining[1]))
                    if moving < 0.0
                    else None
                )
            except CameraUnavailable as error:
                return self._halt(f"stopped: {error}, so the way {way} cannot be checked", position)
            if blocked is None and moving > 0.0 and overhead is not None and overhead - position[0] < OBSTACLE_DISTANCE:
                blocked = overhead - float(position[0])  # seen from level before the walk, where it was then
            if blocked is not None:
                edge = "ahead of its toes" if moving > 0.0 else "behind its heels"
                return self._halt(f"stopped: something is {blocked:.2f} m {edge}", position)
            status = self._wait(POLL, status)
            if status["safety"] != "running":
                return Outcome(
                    False,
                    f"stopped by the safety supervisor: {status['fault']}",
                    {"travelled": position.tolist()},
                )
            gone = self._dropped(status, held) if held else []
            if gone:
                # A drop was looked for only once the walk ended: the robot walked on away from what it dropped, with
                # the stop line loosened to a table's 2 cm as the hand no longer held anything (Neon review 2026-12-02, M11)
                said = " and ".join(f"the {side} hand dropped it" for side in gone)
                stopped = self._halt(f"stopped: {said}: look for it", position)
                return Outcome(False, stopped.detail, {**(stopped.data or {}), "dropped": gone})
            if status.get("loop_overloaded"):  # SN2-3: the gait cannot keep time; stop and stand
                self.link.call("set_velocity")
                settled = self.stand()
                then = "" if settled.ok else f", then {settled.detail}"
                return Outcome(
                    False,
                    "stopped: the control loop is overloaded and cannot keep the gait's time "
                    f"({status.get('loop_missed_periods')} control periods missed so far){then}",
                    {"travelled": position.tolist()},
                )
            dt, last_time = status["time"] - last_time, status["time"]
            # The daemon holds a request VELOCITY_HOLD, then zeroes it: a read later than that, after a stall, counts what
            # was sent for the hold, not the zero it reads, which left the legs' 0.15 m in the hold uncounted (CRS-9).
            raw_vel = sent or status.get("velocity_command") or [0.0, 0.0]
            holding = np.array([_finite_number(v) or 0.0 for v in raw_vel[:2]], dtype=float)
            counted = min(dt, VELOCITY_HOLD)
            step, lapsed = counted * holding + lapsed, np.zeros(2)
            if holonomic and step[0] > 0.0:  # the legs; a wheeled base travels what it is told
                # Before the bound below too: it counted commanded travel, so a gait C9 measures under 0.87 of what it
                # is told would end every 2 m walk at the bound (Neon review 2026-12-02, M11).
                step = step * np.array([GAIT_FORWARD, 1.0])
            commanded_travel += float(np.linalg.norm(step))
            told_since += float(np.linalg.norm(step))
            if commanded_travel > distance + TRAVEL_MARGIN:
                return self._halt(
                    f"stopped: it was told to travel {commanded_travel:.1f} m for a {distance:.1f} m goal, so its "
                    "position reading cannot be trusted (the phone's tracking may have stalled). Look again",
                    position,
                )
            read_at, asked = status["time"], self._clock()
            measured = self._on_floor(status["servos"]) if origin is not None else None
            status, read_until = self._after_read(status, read_at, asked)
            # Through the read the legs walk on what the daemon holds, nothing when it held them still: full speed for it
            # let a 0.2 m jump through on a walk's second read and after a re-arm (Neon re-check 2026-12-02,
            # tk1-skills-7 F2). What is left of the hold this tick has not counted, and the gait's coast after it: a whole
            # hold on top of what the tick counted let 0.19 to 0.22 m jumps through after a slow depth frame
            # (tk1-skills-10 F2).
            scale = np.array([GAIT_FORWARD if holonomic and holding[0] > 0.0 else 1.0, 1.0])
            speed_held = float(np.linalg.norm(holding * scale))
            coast = COAST if holonomic else speed_held**2 / (2.0 * Wheels.ACCELERATION)  # metres, once the hold ends
            # The time since the hold ran out counts toward the coast too: a slow depth frame let it run out before a
            # quick phone read, and an honest wheeled drive stopped as a 0.21 m jump (tk1-skills-12 F1).
            lapsed_for = max(dt - VELOCITY_HOLD, 0.0)
            window, rest = max(read_until - read_at, 0.0) + lapsed_for, max(VELOCITY_HOLD - counted, 0.0)
            reach = min(window, rest) * speed_held + (coast if window >= rest and speed_held > 0.0 else 0.0)
            told = told_since + reach
            hang = max(status["time"] - read_at, 0.0)  # the read hung and the status was read again after it
            stalled = hang > 0.0 or lapsed_for > 0.0  # the hold ran out in a stall, here or before the read
            if hang > 0.0:
                # Counted now, what was left of the hold, and the next tick counts from here: counted from before the
                # read, the next tick took the hang again under the new command, which let a 0.16 m jump through and
                # dead-reckoned a walk 13 cm short (tk1-skills-7 F3)
                through = min(hang, max(VELOCITY_HOLD - counted, 0.0)) * holding * scale
                counted, last_time = min(counted + hang, VELOCITY_HOLD), status["time"]
                step = step + through
                commanded_travel += float(np.linalg.norm(through))
            # Told along the walk's way from its start, in its start frame, whatever the position reading says: tracking
            # that crept forward on a side step walked the robot 0.3 m back with the head looking down, and the reading
            # never put it past its goal (Neon re-check 2026-12-02, tk1-skills-7 F5). Back over ground it walked is
            # stepping where the feet stood; behind its start by DRIFT is not. Not once it has reached its goal, as a
            # turn then steps back onto its spot, which the reading holds to DRIFT.
            if not settled:
                along += (-1.0 if forward < 0.0 else 1.0) * (cos * step[0] - sin * step[1])
            if along < -DRIFT:
                return self._halt(
                    f"stopped: it was told to step {-along:.2f} m back behind where it started, against the way it was "
                    "walking, which it does not do unwatched (its position reading may have drifted). Look again",
                    position,
                )
            if measured is not None and origin is not None:
                (x0, y0, heading0), (x, y, heading) = origin, measured
                c0, s0 = math.cos(heading0), math.sin(heading0)
                position = np.array([c0 * (x - x0) + s0 * (y - y0), -s0 * (x - x0) + c0 * (y - y0)])
                left = 0.0
                if last_seen is not None:
                    began, ended, where = last_seen
                    jump = float(np.linalg.norm(position - where))
                    # Nor further than it was told to since: through a re-arm after a stall it stood, which full speed
                    # over the time between the reads would not see
                    if jump > min(walk_reach(began, ended, read_at, read_until, top_coast), told) + JUMP:
                        return self._halt(
                            f"stopped: the phone's tracking jumped {jump:.2f} m between two reads, more than the walk can "
                            "move, so its position cannot be trusted. Look again",
                            where,
                        )
                    if stalled:
                        # A pose from before the stall shows none of the walk through it and leaves it to the next
                        # read; one from its end uses it up. Left to the next read either way, a pose from before a
                        # stall no longer failed the next, and a 0.16 m jump just after a fresh one passed (tk1-skills-7
                        # F1, F3). What is left is at most the hold's rest and the coast, not a whole hold, or a 0.14 m
                        # jump after a fresh pose still passed; the coast too, or a wheeled base ramping down after a
                        # pose from before the stall failed the next read (tk1-skills-11 F1).
                        left = min(max(told - jump, 0.0), reach)
                last_seen = (read_at, read_until, position.copy())
                told_since = left
                yaw = _wrap(heading - heading0)
                cos, sin = math.cos(yaw), math.sin(yaw)
            else:
                if status["yaw"] is None or start_yaw is None:
                    return self._halt("stopped: lost the IMU heading while walking", position)
                yaw = _wrap(status["yaw"] - start_yaw)
                cos, sin = math.cos(yaw), math.sin(yaw)
                blind += dt + hang if origin is not None else 0.0
                # The next tick counts from the hang's end: the next pose is allowed the hold's rest and its coast
                told_since += reach if stalled else 0.0
                position += np.array([cos * step[0] - sin * step[1], sin * step[0] + cos * step[1]])
            remaining_world = goal - position
            remaining = np.array(
                [
                    cos * remaining_world[0] + sin * remaining_world[1],
                    -sin * remaining_world[0] + cos * remaining_world[1],
                ]
            )
            heading_error = _wrap(math.radians(heading_degrees) - yaw)
            arrived = np.linalg.norm(remaining) < ARRIVED
            settled = settled or arrived
            facing = abs(heading_error) < math.radians(6.0)
            if facing and (arrived or (settled and not holonomic)):
                break
            if status["time"] > deadline:
                return self._halt("timed out before reaching the goal", position)
            past = forward - position[0] if forward < 0.0 else position[0] - forward
            if not settled and past > DRIFT:
                # Past the goal: going back would step the other way with the head set for this way, tilted down
                # where the rear LiDAR sees the ceiling or level where the floor ahead is out of view, and a jump in
                # the tracking walked the robot back into a cabinet (Neon re-check 2026-12-02, tk1-skills-1 F1). Judged
                # along the walk in its start frame and both ways: across the robot's turning heading a side step read
                # as past its goal, and a walk back was not judged at all (tk1-skills-6 F3). Less than DRIFT is stepped
                # back to unwatched, as the feet go back only where they stood. A side step is judged forward of its
                # line, where the head looks down: x-drift on one walked 0.3 m back blind (tk1-skills-7 F5).
                return self._halt(
                    f"stopped: its position reading put it {past:.2f} m past the goal, and it does not walk back "
                    "unwatched. Look again",
                    position,
                )
            if settled and np.linalg.norm(remaining) > DRIFT:
                return self._halt(
                    f"stopped: its position reading put it {np.linalg.norm(remaining):.2f} m off the goal it had reached, "
                    "so it does not step back unwatched. Look again",
                    position,
                )
            speed = float(np.clip(1.5 * np.linalg.norm(remaining), START_SPEED, WALK_SPEED))
            velocity = (
                np.zeros(2) if arrived else remaining / max(float(np.linalg.norm(remaining)), 1e-6) * speed
            )
            if settled:
                # Turning steps the feet, and the phone saw the base drift past ARRIVED: the walk then walked back to
                # the spot holding the start heading, turning back toward it, and stopped for a floor the level head
                # could not see; turn(-90) ended at -65 degrees (Neon review 2026-12-02, C13). It now keeps turning and
                # steps back onto the spot unchecked: the feet go back only where they stood. Wheels do not drift so.
                velocity = velocity if holonomic else np.zeros(2)
                turn = float(np.clip(1.5 * heading_error, -0.6, 0.6))
                if not facing and abs(turn) < START_TURN:
                    turn = math.copysign(START_TURN, heading_error)
            elif not holonomic:
                # A goal behind is backed up to, keeping the heading, as a driver would.
                bearing = math.atan2(remaining[1], remaining[0])
                reverse = math.cos(bearing) < 0.0
                aim = _wrap(bearing - math.pi) if reverse else bearing
                turn = float(np.clip(2.0 * aim, -0.8, 0.8))
                velocity = np.array([speed * math.cos(bearing) if abs(aim) < 1.2 else 0.0, 0.0])
            else:
                turn = float(np.clip(-yaw, -0.3, 0.3))
            moving = 0.0 if settled or abs(velocity[0]) < 0.05 else math.copysign(1.0, float(velocity[0]))
            reply = self.link.call(
                "set_velocity",
                forward=float(velocity[0]),
                sideways=float(np.clip(velocity[1], -0.15, 0.15)),
                turn=turn,
            )
            sent = reply.get("applied") if isinstance(reply, dict) else None
            if isinstance(reply, dict) and reply.get("ok") is False:
                # A stall past the daemon's velocity hold (a slow phone or camera read) lets the legs take the stand
                # hold, and every later command was refused unread until the deadline: walk again, once (TKS-3).
                reason = reply.get("reason") or "set_velocity was refused"
                if reason == NOT_MOVING and measured is None:
                    # The hold ran out in a stall after the last read, a phone read timing out: the legs walked the
                    # rest of it, which the next read counts. A phone gone for good left it to dead reckoning, 0.15 m
                    # short (Neon review 2026-12-02, M11). Not when this read's pose already holds it: counted again, a
                    # stall that ended on a fresh pose ended the walk 11 cm short (Neon re-check 2026-12-02,
                    # tk1-skills-1 F5).
                    lapsed = max(VELOCITY_HOLD - counted, 0.0) * holding
                refused = reason if rearmed or reason != NOT_MOVING else self._ensure_walking()
                rearmed = True
                if refused:
                    return self._halt(f"stopped: {refused}", position)
            # The next look judges its depth frame by the posture read now, not the one read before the phone and the
            # command: a phone read that hung 1 s left the gravity and joints of a body in mid-step on a frame of it
            # standing, the floor read 3 to 5 cm high, and the walk stopped for it (Neon review 2026-12-02, M11). The
            # way left is taken on by what was commanded meanwhile, or a table read as nearer than the walk's end; for
            # at most POLL, as after a stall the legs walked the old hold, not this command, and more would shorten the look.
            status = self.status()
            raw_sent = sent or [0.0, 0.0]
            onward = min(max(status["time"] - last_time, 0.0), POLL) * np.array(
                [_finite_number(v) or 0.0 for v in raw_sent[:2]], dtype=float
            )
            remaining = remaining - onward * np.array([GAIT_FORWARD if holonomic and onward[0] > 0.0 else 1.0, 1.0])
        self.link.call("set_velocity")
        how = "by the phone's tracking" if origin is not None else "by dead reckoning"
        if blind > 0.0:
            # The outcome said 'by the phone's tracking' whenever the walk began on it, however much of it the phone
            # then missed (Fable R4 R4-SN-11). A position that was dead-reckoned part of the way is worth a look.
            how += f" except for {blind:.1f} s by dead reckoning, when the phone gave no pose"
        travelled = {"travelled": position.tolist(), "dead_reckoned_seconds": round(blind, 2)}
        # R2-5, AR2-7: settle and stand here, so the next call never stands mid-step and the legs do not wait braced.
        settled = self.stand()
        if not settled.ok:
            return Outcome(False, f"walked {distance:.2f} m, measured {how}, then {settled.detail}", travelled)
        return Outcome(True, f"walked {distance:.2f} m, measured {how}, and stands still", travelled)

    @_abortable
    def turn(self, degrees: float) -> Outcome:
        if not abs(math.radians(degrees)) <= MAX_TURN + 1e-6:  # fails closed for NaN
            return Outcome(False, "at most 90 degrees per call")
        return self.walk_to(0.0, 0.0, degrees)

    def look(self, camera: str = "depth") -> np.ndarray:
        """A colour photo. The default is the depth camera's, the one `locate` reads pixels from."""
        if camera == "rear":
            if self.phone is None:
                raise RuntimeError("no phone is on the head")
            return self.phone.photo()[0]
        if self.cameras is None:
            raise RuntimeError("no cameras are attached")
        return self.cameras.color(camera)

    def locate(self, u: float, v: float) -> Outcome:
        """The 3D position, in the robot's frame, of what is at pixel (u, v) of the depth camera's image."""
        bad = _not_finite(u=u, v=v)
        if bad:
            return Outcome(False, bad)
        if self.cameras is None:
            return Outcome(False, "no cameras are attached")
        try:
            depth, intrinsics = self.cameras.depth()
        except CameraUnavailable as error:
            return Outcome(False, str(error))
        row, column = round(v), round(u)
        if not (0 <= row < intrinsics.height and 0 <= column < intrinsics.width):
            return Outcome(
                False,
                f"pixel ({u:.0f}, {v:.0f}) is outside the {intrinsics.width} x {intrinsics.height} image",
            )
        window = depth[max(row - 3, 0) : row + 4, max(column - 3, 0) : column + 4]
        if np.all(np.isnan(window)):
            return Outcome(False, "no depth reading at that pixel. Pick a point on the object's surface.")
        raw_servos = self.status().get("servos") or {}
        if not all(_finite_number(raw_servos.get(name)) is not None for name in NECK):
            return Outcome(False, "no current reading of the neck angles, so the camera's pose is unknown. Check get_status")
        servos = {name: angle for name, raw in raw_servos.items() if (angle := _finite_number(raw)) is not None}
        point = pixel_to_base(u, v, float(np.nanmedian(window)), intrinsics, "depth", servos)
        return Outcome(
            True,
            f"x {point[0]:.2f} m ahead, y {point[1]:.2f} m left, z {point[2]:.2f} m above the hips",
            {"x": float(point[0]), "y": float(point[1]), "z": float(point[2])},
        )

    def _move_arm(self, side: Side, angles: dict[str, float], seconds: float = 2.0) -> None:
        self._send("set_arms", angles=angles)
        self._wait(seconds)

    def _behind_blocked(
        self, status: dict[str, Any], behind: float, required: bool, aside: float = 0.0
    ) -> float | None:
        """How far past the heels the nearest thing behind is, from the phone's rear LiDAR, if within the stop
        distance; `behind` is how much further the walk backs up.

        The LiDAR is on the head and looks level with it: at the stop distance it sees nothing lower than about 0.8 m
        above the floor, and nothing behind at all with the head tilted down (review 2026-12-01, TKS-4). A walk that
        backs up more than BACK_STEP is `required` to have it, and stops (CameraUnavailable) when the phone does not
        answer; a step does without.
        """
        raw_servos = status.get("servos") or {}
        try:
            if self.phone is None:
                raise RuntimeError("no phone is on the head")
            if not all(_finite_number(raw_servos.get(name)) is not None for name in NECK):
                raise RuntimeError("no current reading of the neck angles")
            depth, intrinsics = self.phone.depth()
        except DaemonNotAnswering:
            raise
        except (OSError, RuntimeError, ValueError) as failure:
            if required:
                raise CameraUnavailable(
                    f"the phone's rear LiDAR cannot watch behind ({failure}); without it walk_to backs up at most "
                    f"{BACK_STEP:.1f} m per call"
                ) from failure
            return None
        servos = {name: angle for name, raw in raw_servos.items() if (angle := _finite_number(raw)) is not None}
        heel = DIMENSIONS.foot_heel
        points = rear_points(depth, intrinsics, servos)
        reach = heel + min(OBSTACLE_DISTANCE, max(behind, 0.0) + STOP_MARGIN)
        return in_the_way(points, status.get("gravity"), heel, reach, ahead=-1.0, goal=(-behind, aside))

    def _on_floor(self, servos: dict[str, float]) -> tuple[float, float, float] | None:
        """Where the base is on the floor and which way it faces, from the phone's tracking, or None without it.

        With it, walk_to steers on measured position; without it, on the speeds it commanded.
        """
        if self.phone is None:
            return None
        try:
            pose = self.phone.pose()
        except DaemonNotAnswering:
            raise
        except (OSError, RuntimeError, ValueError):
            return None
        if (
            pose is None
            or not np.all(np.isfinite(pose))
            or not all(
                name in servos
                and isinstance(servos[name], (int, float))
                and not isinstance(servos[name], bool)
                and math.isfinite(servos[name])
                for name in NECK
            )
        ):
            return None  # a bad ARKit frame or no neck reading: fall back to dead reckoning rather than steer on it
        try:
            return base_on_floor(pose, servos)
        except ValueError:
            return None

    def _fold_held_arms(self, status: dict[str, Any]) -> None:
        """Before walking, bring every arm whose hand holds something to its carry pose (R1L-1)."""
        held = status.get("held") or {}
        joints = status.get("joints") or {}
        for side in ("left", "right"):
            if side not in held:
                continue
            roll_entry = joints.get(f"{side}_wrist_roll")
            roll = _finite_number(roll_entry.get("angle") if isinstance(roll_entry, dict) else None)
            pose = carry_pose(side, TUCK["wrist_roll"] if roll is None else roll)  # type: ignore[arg-type]
            there = all(
                (current := _finite_number(entry.get("angle") if isinstance(entry, dict) else None)) is not None
                and abs(current - angle) < CARRY_TOLERANCE
                for name, angle in pose.items()
                for entry in (joints.get(name),)
            )
            if not there:
                self._move_arm(side, pose)  # type: ignore[arg-type]

    def _tuck(self, side: Side) -> dict[str, float]:
        mirror = {"shoulder_roll": -1.0, "arm_yaw": -1.0, "wrist_roll": -1.0} if side == "right" else {}
        return {f"{side}_{name}": angle * mirror.get(name, 1.0) for name, angle in TUCK.items()}

    def _arm_angles(self, side: Side) -> dict[str, float]:
        joints = self.status().get("joints") or {}
        names = [*kinematics.joint_names(side), f"{side}_wrist_roll"]
        angles: dict[str, float] = {}
        for name in names:
            entry = joints.get(name)
            angle = _finite_number(entry.get("angle") if isinstance(entry, dict) else None)
            if angle is None:
                raise Refused(f"no finite reading of {name}")
            angles[name] = angle
        return angles

    @_abortable
    def pick(self, x: float, y: float, z: float, width: float = 0.05) -> Outcome:
        """Grasp the object whose middle is at (x, y, z) in the robot's frame and lift it.

        The open hand comes down over the object, nearly level, and the jaws close on its sides. Aim at its centre,
        at least 4 cm above what it stands on. `width` is the object's width across the jaws, 1 to 7 cm.
        """
        bad = _not_finite(x=x, y=y, z=z, width=width)
        if bad:
            return Outcome(False, bad)
        status = self.status()
        if status["behaviour"] != "stand":
            return Outcome(False, "pick works only while standing still. Call stand first.")
        side: Side = "left" if y >= 0.0 else "right"
        if side in (status.get("held") or {}):
            return Outcome(
                False, f"the {side} hand already holds something. place it, or release the {side} hand to drop it"
            )
        if not MIN_WIDTH <= width <= MAX_WIDTH:
            return Outcome(
                False, f"the gripper takes objects {MIN_WIDTH * 100:.0f} to {MAX_WIDTH * 100:.0f} cm wide"
            )
        plan = grasp_plan(side, np.array([x, y, z]), width, self._arm_angles(side))
        if plan is None:
            return Outcome(
                False,
                "that point is out of the arm's reach: it must be 0.22 to 0.42 m from the shoulder on that side, "
                "below it and in front of it. Walk closer, or use the other hand.",
            )
        high, above, grasp, lifted = plan
        gripper = f"{side}_gripper"
        self._send("set_servos", angles={gripper: GRIP_OPEN})
        if kinematics.grip_point(side, self._arm_angles(side))[2] < z:
            self._move_arm(side, self._tuck(side))
        self._move_arm(side, high)
        self._move_arm(side, above, 1.5)
        self._move_arm(side, grasp, 1.5)
        opened = self._settled_grip(gripper)
        if opened is None:
            return Outcome(
                False, "the gripper gives no steady reading, so a grip cannot be checked. Check get_status", {"hand": side}
            )
        self._send("set_servos", angles={gripper: GRIP_CLOSED})
        self._wait(1.0)
        contact = self._settled_grip(gripper)
        if contact is None:
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False, "the gripper did not settle after closing, so the grip cannot be trusted. Retry.", {"hand": side}
            )
        if opened - contact < JAW_MOVED:
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False,
                f"the gripper did not close: it read {opened:.2f} rad open and {contact:.2f} rad after closing. "
                "Check servo_faults in get_status",
                {"hand": side},
            )
        if not grip_holds(contact, GRIP_CLOSED):
            # The jaws closed all the way, so nothing is between them. The hand was recorded as holding something and
            # lifted empty; the daemon now refuses that record, and the pick stopped at its refusal with the jaws shut
            # (Neon review 2026-12-02, M11).
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False,
                "the jaws closed all the way, so the hand holds nothing: there was nothing between the jaws at that point. "
                "Look again and retry",
                {"hand": side},
            )
        # R3-SW-6: the jaws are on something. The daemon remembers it from here, so a stop, a trip or a cancel during
        # the lift leaves the hand known to hold it: place can still set it down and a new pick will not drop it.
        try:
            self._send("set_held", side=side, width=width)
        except Refused as why:
            # The daemon judges the jaws on the live angle, this check on the status's rounded one, so the two can
            # disagree at the edge; the refusal left the jaws shut on nothing (Neon re-check 2026-12-02, tk1-skills-3 F4)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False,
                f"the jaws closed to the edge of empty and the robot would not count the hand as holding anything ({why}). "
                "Look again and retry",
                {"hand": side},
            )
        target = max(GRIP_CLOSED, contact - GRIP_SQUEEZE)
        self._grip_targets[side] = target
        self._send("set_servos", angles={gripper: target})
        self._move_arm(side, lifted, 1.5)
        held = self._settled_grip(gripper)
        if held is not None and not grip_holds(held, target):
            self._let_go(side)  # its grip target too, which a later drop check would read (Neon review 2026-12-02, M11)
            return Outcome(
                False, "the gripper reached its target, so it holds nothing. Look again and retry.", {"hand": side}
            )
        weighed = self._send("set_payload", side=side)  # AR2-6: the arm's feed-forward carries what the hand holds
        self._wait(1.0)  # the arm rises back to its target as the feed-forward takes the load
        still = self._settled_grip(gripper)  # TKS-1: an object can slip out under its own weight after the lift
        if still is None:  # no steady reading is not an empty hand: the jaws stay closed on what they hold (CRS-9)
            return Outcome(
                False,
                f"the gripper did not settle after the lift, so the grip cannot be trusted. The {side} hand still counts "
                f"as holding it: look, then place it or release the {side} hand.",
                {"hand": side},
            )
        if not grip_holds(still, target):
            self._let_go(side)
            return Outcome(False, "it slipped out of the hand after the lift. Look again and retry.", {"hand": side})
        kg = float(weighed["applied"])
        return Outcome(True, f"holding it in the {side} hand, about {kg:.2f} kg", {"hand": side, "kg": kg})

    @_abortable
    def place(self, x: float, y: float, z: float) -> Outcome:
        """Put the held object down with its middle at (x, y, z), let go, and draw the hand back."""
        bad = _not_finite(x=x, y=y, z=z)
        if bad:
            return Outcome(False, bad)
        status = self.status()
        holding = status.get("held") or {}
        sides = [s for s in ("left", "right") if s in holding]
        # Both hands full: the hand on the spot's side, as pick chooses; the left one always was (Neon review
        # 2026-12-02, M11), and a spot on the right was out of its reach.
        side: Side | None = (sides[0] if len(sides) == 1 else "left" if y >= 0.0 else "right") if sides else None  # type: ignore[assignment]
        if side is None:
            dropped = " and ".join(f"the {s} hand dropped it" for s in status.get("dropped") or ())
            return Outcome(False, "neither hand holds anything" + (f": {dropped}" if dropped else ""))
        if self._dropped(status, [side]):
            return Outcome(False, f"the {side} hand dropped it before place: look for it")
        if status["behaviour"] != "stand":
            return Outcome(False, "place works only while standing still. Call stand first.")
        width = _finite_number(holding.get(side))
        if width is None or width <= 0.0:
            return Outcome(False, f"no finite held width for the {side} hand")
        plan = place_plan(side, np.array([x, y, z + DROP]), width, self._arm_angles(side))
        if plan is None:
            return Outcome(False, "that point is out of the arm's reach")
        if kinematics.grip_point(side, self._arm_angles(side))[2] < z + DROP:
            # A hand left hanging (a stop during a pick keeps what it holds on record) went straight out to above the
            # spot, sweeping what it held through the table's edge: fold it up first (Neon review 2026-12-02, M11)
            self._fold_held_arms(self.status())
        above, down = plan
        self._move_arm(side, above)
        self._move_arm(side, down, 1.5)
        self._send("set_servos", angles={f"{side}_gripper": GRIP_OPEN})
        self._wait(0.8)
        self._let_go(side)  # the feed-forward drops the object's weight
        self._move_arm(side, above, 1.5)
        return Outcome(True, f"released it from the {side} hand")

    @_abortable
    def release(self, hand: str) -> Outcome:
        """Open one gripper where the hand is and forget what it held, clearing the arm's payload feed-forward.

        For a hand left closed on something by a pick that ended early. Whatever it holds drops where it is, so set an
        object down with place when place can reach the spot (Fable R3 R3-SW-6).
        """
        if hand not in ("left", "right"):
            return Outcome(False, f"no hand '{hand}': left or right")
        self._send("set_servos", angles={f"{hand}_gripper": GRIP_OPEN})
        self._wait(0.8)
        self._let_go(hand)
        return Outcome(True, f"opened the {hand} hand; it holds nothing now")
