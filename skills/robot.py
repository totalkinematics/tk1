"""The skills: what the robot can be asked to do in one sentence.

Each skill is a bounded action with its limits written here in code. The MCP tools are thin wrappers
over these methods. Time is always the robot's own clock from `status`, so the same code paces itself
correctly on the real robot and on a simulation that runs faster than real time.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lowlevel.client import DaemonNotAnswering, RobotLink
from lowlevel.control import (
    ARM_JOINTS,
    ARM_SPEED,
    GRIP_REACHED,
    RAMP_SECONDS,
    RAMPING,
    START_SPEED,
    START_TURN,
    STEPPING,
    Wheels,
)
from lowlevel.daemon import VELOCITY_HOLD
from lowlevel.gravity import MAX_PAYLOAD_KG, ArmGravity
from lowlevel.safety import LIMITS, WAKING
from skills import kinematics
from skills.phone import PhoneLike, base_on_floor, rear_points
from skills.vision import Cameras, CameraUnavailable, Intrinsics, base_to_pixel, camera_offset, pixel_to_base
from spec.kinematics import link_transforms, rotation, transform
from spec.robot import DIMENSIONS, JOINT_BY_NAME, SERVO_JOINTS, Side

WALK_SPEED = 0.3
ARRIVED = 0.03
"""Metres from its goal where walk_to counts as there. At 0.08 walks ended 5 to 8 cm short of the goal, and a walk to
a table could not bring its edge within the arms' reach (check 2026-12-02, CRS-2)."""
GAIT_FORWARD = 1.07
"""Fallback metres the legs travel forward per metre of forward speed commanded when the daemon does not report
`gait_forward` (e.g. simulation). On hardware, C9's tape sets `gait_forward` in config/robot.yaml and the daemon
passes it through status. Sideways and backing up end short and are left at 1."""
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
the walk ends plus STOP_MARGIN; walking forward, plus TOE_MARGIN for a thing WORK_HEIGHT tall or more when hands are
empty or every carried object's known bottom clears the table with CARRY_BOB_MARGIN."""
STOP_MARGIN = 0.1
TOE_MARGIN = 0.02
"""Metres past where its toes end that a walk forward stops for, for a table WORK_HEIGHT tall or more when empty-handed
or when every held object's known height clears the table top below its carried bottom minus CARRY_BOB_MARGIN.
KineBench's pick stands with the table's edge 0.041 m past the toes; at STOP_MARGIN the nearest a walk could end was
0.24 m (check 2026-12-02, CRS-2). A held object with unknown height or whose bottom would clip the table keeps
STOP_MARGIN (Audit 2026-12-07, OPUS-3)."""
WORK_HEIGHT = 0.45
"""TOE_MARGIN holds only for a thing at least this tall, metres. From full tilt the depth camera loses a thing 0.1 m
high 0.14 m before the toes and one 0.55 m high 0.04 m before them, and a walk ends up to 8 cm long: at TOE_MARGIN for
everything, a foot struck a box or a shoe 4 to 8 cm past the goal and walk_to answered success (re-check 2026-12-02,
RR1). A table stays in view until the toes are at it; a low thing keeps STOP_MARGIN."""
WORK_TOP = 0.62
"""Maximum height of a work table that may be approached to TOE_MARGIN while carrying (further bounded by each held
object's bottom height `centre_z - height / 2 - CARRY_BOB_MARGIN`, falling back to STOP_MARGIN if height is unknown)."""
CARRY_BOB_MARGIN = 0.025
"""Vertical clearance margin (metres) below a carried object's bottom for gait bob and arm sag (OPUS-3)."""
TABLETOP_TOP = 0.76
"""Upper height of small tabletop objects on a 0.60 m table; anything taller always stops out to full STOP_MARGIN."""
TABLETOP_MAX_WIDTH = 0.15
"""Contiguous lateral width (metres) above which an obstacle past TOE_MARGIN counts as a wide surface rather than a
narrow tabletop prop (Audit 2026-12-07, NEON-R1-6)."""
GRASP_ARRIVAL = 0.025
"""Max metres the open hand may sit from the grasp target before closing the jaws; farther means descent was obstructed."""
MIN_WEIGHED_KG = -0.05
"""Lower bound on unclamped measured payload (kg) from set_payload after lifting. Rejects strong upward reaction
force (hand pushing down or bound against a fixed surface) while allowing legitimately light 5-20 g objects despite
ArmGravity.weigh()'s ~-0.011 kg MuJoCo bias and actuator friction variance. C7 bench step: weigh empty hand, a
rim-rested object, and a 4 cm block to verify margin on hardware (Audit 2026-12-07, NEON-R1-3 / OPUS-8.9)."""
FACE = 0.05
"""Lookahead past `far` along x, metres, when locating a work table's upper face in `_not_a_face`."""
FACE_TOL = 0.012
"""Depth-noise and residual-lean margin (metres) before a gravity-levelled table front that still counts as the table's
own lower face; tight enough that a short floor post (<= 0.62 m) or box flush against a table still stops at STOP_MARGIN
(OPUS-R5-1)."""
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
HEAD_SAG_TOLERANCE = 0.08
"""rad (~4.6 deg). Static gravity sag allowed on the neck tilt/pan servos when confirming `point_head` settled
(matching LEVEL_CHECK and `_confirm_pending_cluster`'s 0.08 rad sag bound, OPUS-R5-3)."""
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
GRIP_OPEN, GRIP_CLOSED = 1.35, 0.05
GRIP_SQUEEZE = 0.18
"""Radians past the measured contact angle that a gripper holds during a carry. Matches the gripper's 50% torque cap
(1.5 N·m, GRIPPER_MAX_TORQUE) without driving to GRIP_CLOSED at stall, while preserving squeeze margin when a wide
(5 cm) square box aligns between the scissor jaws on lift."""
JAW_MOVED = 0.1
"""Radians the jaw must close from its open reading before contact counts. The widest object the gripper takes, 5 cm,
meets the jaws near 0.90 rad, well inside GRIP_OPEN (1.35 rad, 64 mm open gap), so a real grasp always passes; a jaw
that ignores its goals (limp, or a dead servo) stays where it was and would otherwise read as holding (Fable R3 R3-SW-5)."""
GRIP_SETTLE = 0.01
"""A gripper reading counts as settled once two readings 0.1 s apart agree within this many radians. One reading taken
straight after a command can predate it: the servo bus reads each servo in turn."""
GRIP_OPEN_TOLERANCE = 0.05
"""Radians within GRIP_OPEN that a gripper must settle before release/place confirm the jaws opened (OPUS-R5-3)."""


def grip_holds(measured: float, target: float) -> bool:
    """Whether an object holds the gripper off its commanded target. A servo that reached its target, within its own
    positioning error (lowlevel.control.GRIP_REACHED, the line the daemon draws), holds nothing."""
    return measured - target >= GRIP_REACHED


APPROACH = 0.08
"""How far above the object the open hand stops before coming down onto it, metres."""
LIFT = 0.06
RAISE = 0.06
CLEAR = 0.15
"""Vertical clearance (m) above a released or missed object's middle before an empty hand folds back to tuck (Audit R)."""
TUCK = {"shoulder_pitch": 0.6, "shoulder_roll": 0.15, "arm_yaw": 0.0, "elbow": -2.0, "wrist_roll": 0.0}
"""Forearm folded up in front of the chest. Passing through it brings a hanging hand up without swinging it
under the edge of a table the robot stands at."""
TUCK_BACK_PITCH = 0.90
"""Shoulder pitch (rad, inside [-3.0, +1.0]) used when folding a hanging arm up in front of a 0.60 m work table at
TOE_MARGIN (0.129 m): pulls the forearm behind foot_toe before flexing the elbow (CARBON-R7-1)."""
HANGING_FOLD_BACK_X = DIMENSIONS.foot_toe + TOE_MARGIN - 0.003
"""Forward x limit (m, 0.126 m < 0.129 m TOE_MARGIN table front) that a rising hanging arm (empty or holding a tall
object) must stay behind while any part of the hand or held object bottom is below WORK_TOP (CARBON-R7-1)."""
CARRY_TOLERANCE = 0.05
"""rad. An arm this close to its carry pose on every joint is not moved again before a walk."""
HANGING_FOLD_Z = WORK_TOP - DIMENSIONS.working_height
"""Robot-frame height (m) of the tallest work table (0.62 m): an arm hanging below this height AND behind
`HANGING_FOLD_X` (0.15 m) folds up via `_tuck_back_waypoints` shoulder-back routing so it stays behind the 0.129 m
TOE_MARGIN table edge while below tabletop height, whereas an arm already extended forward over a 0.50-0.60 m work
table (`x >= HANGING_FOLD_X`) never pulls shoulder-back downward into the tabletop (CARBON-R4-4, NEON-R5-3, W4-PP-C1,
CARBON-R7-1)."""
HANGING_FOLD_X = 0.15
"""Robot-frame forward distance (m) of the work-table edge: an arm already past this x is over the table and must
lift/fold clear rather than pulling shoulder-back downward (NEON-R5-3, W4-PP-C1)."""


_SUSTAINED_MARGIN = 1.3
_HELD_TORQUE_LIMITS: dict[str, float] = {
    j.name: j.actuator.stall_torque / _SUSTAINED_MARGIN for j in ARM_JOINTS
}


@functools.lru_cache(maxsize=1)
def _arm_gravity() -> ArmGravity:
    return ArmGravity()


def _arm_torque_ok(side: Side, pose: Mapping[str, float], *, held: bool = True) -> bool:
    """Whether every joint on `side` stays within its standstill-continuous torque gate (`stall_torque / 1.3`)
    when holding `MAX_PAYLOAD_KG` (or empty when `held=False`; CARBON-R8-4)."""
    tqs = _arm_gravity().torques(pose, payload={side: MAX_PAYLOAD_KG} if held else None)
    prefix = f"{side}_"
    return all(
        math.isfinite(val) and abs(val) <= 0.92 * _HELD_TORQUE_LIMITS[name]
        for name, val in tqs.items()
        if name.startswith(prefix)
    )


def _hand_up(side: Side, pose: Mapping[str, float]) -> np.ndarray:
    """Unit local vertical axis of an object grasped with `level_jaws()` in the base frame (+Z when upright)."""
    y_axis = kinematics._arm_poses(side, pose)[1][:3, 1]
    return -y_axis if side == "left" else y_axis


def _default_held_up(side: Side) -> np.ndarray:
    """Default in-hand vertical unit vector of an object grasped with `level_jaws()` (hand frame)."""
    return np.array([0.0, -1.0 if side == "left" else 1.0, 0.0], dtype=float)


def _parse_held_up(raw: Any) -> np.ndarray | None:
    """Parse a finite non-zero 3-vector `held_up` into a unit numpy array (overflow-safe), or None."""
    if (
        isinstance(raw, (str, bytes))
        or not isinstance(raw, (list, tuple, np.ndarray))
        or getattr(raw, "ndim", 1) != 1
        or len(raw) != 3
    ):
        return None
    vals = [_finite_number(v) for v in raw]
    if any(v is None for v in vals):
        return None
    comps = [float(v) for v in vals]  # type: ignore[arg-type]
    scale = max(abs(c) for c in comps)
    if scale == 0.0:
        return None
    scaled = np.array([c / scale for c in comps], dtype=float)
    norm_s = math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2]))
    if not math.isfinite(norm_s) or norm_s <= 0.0 or (scale < 1e-6 and scale * norm_s < 1e-6):
        return None
    return scaled / norm_s


def _status_held_up(status: Mapping[str, Any], side: Side) -> np.ndarray | None:
    """Read normalized `held_up` vector for `side` from a daemon status dict, or None (CARBON-R12-1)."""
    raw_map = status.get("held_up")
    if not isinstance(raw_map, Mapping):
        return None
    return _parse_held_up(raw_map.get(side))


def _level_wrist_for_held(
    side: Side, angles: Mapping[str, float], held_up: np.ndarray | None = None
) -> float:
    """Wrist roll angle that keeps `R_hand @ held_up` maximally upright (+Z) within joint limits; reduces to
    `kinematics.level_jaws(side, angles)` when `held_up` is None (CARBON-R12-1)."""
    if held_up is None:
        return kinematics.level_jaws(side, angles)
    ux, uy = float(held_up[0]), float(held_up[1])
    if math.hypot(ux, uy) < 1e-6:
        return kinematics.level_jaws(side, angles)
    pose0 = kinematics._arm_poses(side, {**angles, f"{side}_wrist_roll": 0.0})[1]
    rx, ry = float(pose0[2, 0]), float(pose0[2, 1])
    if math.hypot(rx, ry) < 1e-6:
        return kinematics.level_jaws(side, angles)
    roll = math.atan2(ry * ux - rx * uy, rx * ux + ry * uy)
    joint = JOINT_BY_NAME[f"{side}_wrist_roll"]
    choices = [r for r in (roll, roll - 2.0 * math.pi, roll + 2.0 * math.pi) if joint.lower <= r <= joint.upper]
    if not choices:
        return float(np.clip(roll, joint.lower, joint.upper))
    ref = kinematics.level_jaws(side, angles)
    return min(choices, key=lambda r: abs(r - ref))


def _object_up(
    side: Side, pose: Mapping[str, float], held_up: np.ndarray | None = None
) -> np.ndarray:
    """Unit base-frame vertical axis of the held object at `pose` (`R_hand @ held_up`)."""
    rot = kinematics._arm_poses(side, pose)[1][:3, :3]
    if held_up is None:
        y_axis = rot[:, 1]
        return -y_axis if side == "left" else y_axis
    return rot @ held_up


def _path_upright_ok(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    *,
    min_up_z: float = 0.85,
    steps: int = 25,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether linear joint motion `start -> end` keeps the grasped upright axis within `acos(min_up_z)` of +Z
    throughout the move (NEON-R8-4, CARBON-R8-1, OPUS-R11-2)."""
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return False
    alphas = np.linspace(0.0, 1.0, steps)[:, None]
    _, _, _, _, h_rot, _ = kinematics.arm_link_frames(side, (1.0 - alphas) * q0 + alphas * q1)
    if held_up is None:
        u_z = -h_rot[:, 2, 1] if side == "left" else h_rot[:, 2, 1]
    else:
        u_z = h_rot[:, 2, :] @ held_up
    return float(np.min(u_z)) >= min_up_z


def _held_cylinder_bounds(
    hand_tf: np.ndarray,
    grip: np.ndarray,
    width: float,
    height: float,
    held_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3D axis-aligned bounds `(centre, axis, lo, hi)` of a rigidly held cylinder `(width, height)` aligned
    with the true in-hand axis `hand_tf[:3, :3] @ held_up` (or `hand_tf[:3, 1]` when `held_up` is None; NEON-R8-3,
    NEON-R8-5, CARBON-R8-2, CARBON-R12-1)."""
    centre = (hand_tf @ grip)[:3]
    u = hand_tf[:3, 1] if held_up is None else hand_tf[:3, :3] @ held_up
    un = float(np.linalg.norm(u))
    u = u / un if un > 1e-12 else np.array([0.0, 0.0, 1.0])
    ext = (height / 2.0) * np.abs(u) + (width / 2.0) * np.sqrt(np.maximum(0.0, 1.0 - u * u))
    return centre, u, centre - ext, centre + ext


def _held_cylinder_bounds_batch(
    h_rot: np.ndarray,
    h_pos: np.ndarray,
    grip3: np.ndarray,
    width: float,
    height: float,
    held_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact 3D AABB `(centres, lo, hi)` for batched hand frames `(h_rot, h_pos)` (CARBON-R12-1)."""
    centres = h_pos + np.einsum("nij,j->ni", h_rot, grip3)
    if held_up is None:
        u = h_rot[:, :, 1]
    else:
        u = np.einsum("nij,j->ni", h_rot, held_up)
        un = np.linalg.norm(u, axis=-1, keepdims=True)
        u = np.where(un > 1e-12, u / np.maximum(un, 1e-12), np.array([0.0, 0.0, 1.0]))
    ext = (height / 2.0) * np.abs(u) + (width / 2.0) * np.sqrt(np.maximum(0.0, 1.0 - u * u))
    return centres, centres - ext, centres + ext


def _is_hanging_held_pose(
    side: Side,
    angles: Mapping[str, float],
    grip: np.ndarray,
    *,
    width: float = 0.0,
    height: float | None = None,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether an arm hangs below work-table height (`WORK_TOP`) and behind its 0.15 m edge, so folding up must
    pull the shoulder back via `_tuck_back_waypoints` rather than sweeping forward under the tabletop (NEON-R5-3,
    W4-PP-C1, CARBON-R7-1, CARBON-R8-2, CARBON-R12-1, OPUS-R13-2)."""
    hand = kinematics._arm_poses(side, angles)[1]
    held_pt = (hand @ grip)[:3]
    jaw_pt = (hand @ kinematics.FIXED_JAW_TIP)[:3]
    eff_h = float(height) if (height is not None and height > 0.0) else (MAX_HEIGHT if width > 0.0 else None)
    if eff_h is not None:
        _, _, lo, _ = _held_cylinder_bounds(hand, grip, width, eff_h, held_up=held_up)
        low_z = min(float(lo[2]), float(jaw_pt[2]))
    else:
        low_z = min(float(held_pt[2]), float(jaw_pt[2]))
    return low_z < HANGING_FOLD_Z and max(float(held_pt[0]), float(jaw_pt[0])) < HANGING_FOLD_X


def _is_stowed_empty(side: Side, angles: Mapping[str, float]) -> bool:
    """Whether an empty arm is already safely stowed for walking/turning: folded at `_tuck(side)` or hanging compactly
    at the robot's side behind the toes and inside `SWEPT_HALF_WIDTH` (Audit R)."""
    tuck = carry_pose(side)
    if all(
        abs(angles.get(f"{side}_{name}", math.inf) - tuck[f"{side}_{name}"]) < CARRY_TOLERANCE
        for name in kinematics.ARM_ORDER
    ):
        return True
    elbow, hand = kinematics._arm_poses(side, angles)
    grip = (hand @ kinematics.GRIP_OFFSET)[:3]
    jaw = (hand @ kinematics.FIXED_JAW_TIP)[:3]
    y_limit = SWEPT_HALF_WIDTH - 0.02
    return (
        max(float(grip[0]), float(jaw[0]), float(elbow[0])) <= DIMENSIONS.foot_toe + 0.01
        and min(float(grip[0]), float(jaw[0]), float(elbow[0])) >= -DIMENSIONS.foot_heel - 0.05
        and max(abs(float(grip[1])), abs(float(jaw[1])), abs(float(elbow[1]))) <= y_limit
    )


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
MIN_WIDTH, MAX_WIDTH = 0.01, 0.05
MIN_HEIGHT, MAX_HEIGHT = 0.01, 0.50
"""Valid optional object height bounds (metres) accepted by pick() for carried-bottom clearance checks (OPUS-3)."""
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


def _arm_slew_seconds(start: Mapping[str, float], goal: Mapping[str, float], floor: float = 1.0) -> float:
    """Wait duration (s) for ControlLoop._arm_commands (ARM_SPEED = 1.5 rad/s) to finish slewing `start -> goal`,
    with 0.35 s settling margin and at least `floor` s (CARBON-R3-4)."""
    delta = max((abs(goal[name] - start.get(name, goal[name])) for name in goal), default=0.0)
    return max(floor, delta / ARM_SPEED + 0.35)


def _hanging_fold_legs_clear(
    side: Side,
    legs: list[tuple[Mapping[str, float], Mapping[str, float]]],
    grip: np.ndarray,
    width: float = 0.0,
    height: float | None = None,
    *,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether every leg of a hanging-arm fold keeps the hand, jaw tip, and any rigidly tilted held object behind
    `HANGING_FOLD_BACK_X` (0.126 m < 0.129 m TOE_MARGIN table front) whenever below `WORK_TOP` (CARBON-R7-1,
    NEON-R8-5, CARBON-R8-2, CARBON-R12-1, OPUS-R13-2)."""
    alphas = np.linspace(0.0, 1.0, 41)[:, None]
    grip3 = grip[:3]
    jaw3 = kinematics.FIXED_JAW_TIP[:3]
    half_w = width / 2.0
    eff_h = float(height) if (height is not None and height > 0.0) else (MAX_HEIGHT if width > 0.0 else None)
    for start, end in legs:
        q0 = kinematics.arm_q_vector(side, start)
        q1 = kinematics.arm_q_vector(side, end)
        _, _, _, _, h_rot, h_pos = kinematics.arm_link_frames(side, (1.0 - alphas) * q0 + alphas * q1)
        jp = h_pos + np.einsum("nij,j->ni", h_rot, jaw3)
        if eff_h is not None:
            _gp, lo, hi = _held_cylinder_bounds_batch(h_rot, h_pos, grip3, width, eff_h, held_up=held_up)
            below = (lo[:, 2] < HANGING_FOLD_Z) | (jp[:, 2] < HANGING_FOLD_Z)
            if np.any(below) and (
                float(np.max(hi[below, 0])) > HANGING_FOLD_BACK_X
                or float(np.max(jp[below, 0])) > HANGING_FOLD_BACK_X
            ):
                return False
        else:
            gp = h_pos + np.einsum("nij,j->ni", h_rot, grip3)
            below = (gp[:, 2] < HANGING_FOLD_Z) | (jp[:, 2] < HANGING_FOLD_Z)
            if np.any(below) and (
                float(np.max(gp[below, 0]) + half_w) > HANGING_FOLD_BACK_X
                or float(np.max(jp[below, 0])) > HANGING_FOLD_BACK_X
            ):
                return False
    return True


def _tuck_back_waypoints(
    side: Side,
    start: Mapping[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    target: dict[str, float] | None = None,
    *,
    width: float = 0.0,
    height: float | None = None,
    held_up: np.ndarray | None = None,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> list[dict[str, float]] | None:
    """Collision-free shoulder-back waypoint sequence for folding a hanging arm into `target` (default
    `carry_pose(side)`). Pulls `shoulder_pitch` to `TUCK_BACK_PITCH` (0.90 rad, with outward `arm_yaw` when holding
    an object), folds the elbow behind the `0.129 m` TOE_MARGIN table front, and only then pitches forward into
    `target` once clear of `WORK_TOP` (CARBON-R7-1, NEON-R2-1, CARBON-R2-3, CARBON-R4-4, NEON-R8-5, CARBON-R8-2,
    OPUS-R13-2, NEON-R13-4)."""
    tuck = carry_pose(side) if target is None else target
    eff_h = float(height) if (height is not None and height > 0.0) else (MAX_HEIGHT if width > 0.0 else None)
    pitch_name = f"{side}_shoulder_pitch"
    roll_name = f"{side}_shoulder_roll"
    yaw_name = f"{side}_arm_yaw"
    elbow_name = f"{side}_elbow"
    wrist_name = f"{side}_wrist_roll"
    back_pitch = max(TUCK_BACK_PITCH, tuck[pitch_name])
    mirror = 1.0 if side == "left" else -1.0
    out_roll = max(start.get(roll_name, 0.0) * mirror, tuck[roll_name] * mirror) * mirror
    base = {name: start.get(name, tuck[name]) for name in tuck}

    yaws: list[float] = []
    for y in (tuck[yaw_name], start.get(yaw_name, 0.0), 0.8 * mirror, 1.3 * mirror, -0.8 * mirror, -1.3 * mirror):
        if not any(abs(y - seen) < 1e-6 for seen in yaws):
            yaws.append(y)

    def _valid(wps: list[dict[str, float]]) -> bool:
        if any(kinematics.arm_in_torso(side, wp, grip) for wp in wps):
            return False
        chain: list[Mapping[str, float]] = [start, *wps, tuck]
        legs = list(zip(chain, chain[1:], strict=False))
        if not (
            all(kinematics.transit_clear(side, a, b, grip) for a, b in legs)
            and _hanging_fold_legs_clear(side, legs, grip, width, eff_h, held_up=held_up)
        ):
            return False
        if extra_obstacles or other_arm_pts is not None:
            for a, b in legs:
                if any(
                    _transit_hits_object(side, a, b, sp, ow, oh, grip, held_cyl=held_cyl)
                    for sp, ow, oh in extra_obstacles
                ):
                    return False
                if _transit_hits_arm(side, a, b, grip, other_arm_pts, held_cyl=held_cyl):
                    return False
        return True

    for yaw in yaws:
        back = base | {pitch_name: back_pitch, roll_name: out_roll, yaw_name: yaw}
        back_folded = back | {elbow_name: tuck[elbow_name], wrist_name: tuck[wrist_name]}
        wps2 = [back] if abs(base[elbow_name] - tuck[elbow_name]) < 0.05 else [back, back_folded]
        if _valid(wps2):
            return wps2
    for yaw in yaws:
        back = base | {pitch_name: back_pitch, roll_name: out_roll, yaw_name: yaw}
        back_folded = back | {elbow_name: tuck[elbow_name], wrist_name: tuck[wrist_name]}
        lifted_out = back_folded | {pitch_name: tuck[pitch_name]}
        wps3 = [back, back_folded, lifted_out]
        if _valid(wps3):
            return wps3
    if eff_h is not None:
        # Bridge through a compact high-tucked pose (eb=-2.15, sr=0.15, ay=0.0, leveled jaws) whose hanging fold stays
        # behind HANGING_FOLD_BACK_X until clear of WORK_TOP, then transition into an upright tall-carry `tuck`
        # (CARBON-R7-1, NEON-R9-2, OPUS-R13-2).
        for bridge_sp in (-0.10, -0.30, -0.45):
            bridge = {
                pitch_name: bridge_sp,
                roll_name: 0.15 * mirror,
                yaw_name: 0.0,
                elbow_name: -2.15,
                wrist_name: 0.0,
            }
            bridge[wrist_name] = _level_wrist_for_held(side, bridge, held_up)
            if (
                not kinematics.arm_in_torso(side, bridge, grip)
                and kinematics.transit_clear(side, bridge, tuck, grip)
                and _hanging_fold_legs_clear(side, [(bridge, tuck)], grip, width, eff_h, held_up=held_up)
            ):
                b_roll = max(start.get(roll_name, 0.0) * mirror, bridge[roll_name] * mirror) * mirror
                for yaw in yaws:
                    b_back = base | {pitch_name: back_pitch, roll_name: b_roll, yaw_name: yaw}
                    b_fold = b_back | {elbow_name: bridge[elbow_name], wrist_name: bridge[wrist_name]}
                    b_lift = b_fold | {pitch_name: bridge_sp}
                    for wps_b in ([b_back, b_fold, b_lift, bridge],):
                        if _valid(wps_b):
                            return wps_b
        # Keeping wrist_roll at 0.0 while pulling back and lifting above WORK_TOP handles horizontal starting grips.
        for yaw in yaws:
            back = base | {pitch_name: back_pitch, roll_name: out_roll, yaw_name: yaw, wrist_name: 0.0}
            back_folded = back | {elbow_name: tuck[elbow_name]}
            lifted_out = back_folded | {pitch_name: tuck[pitch_name], wrist_name: tuck[wrist_name]}
            for wps in ([back, back_folded], [back, back_folded, lifted_out]):
                if _valid(wps):
                    return wps
    return None


def _tuck_back_pose(
    side: Side,
    start: dict[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    target: dict[str, float] | None = None,
) -> dict[str, float] | None:
    """First shoulder-back intermediate pose from `_tuck_back_waypoints` (CARBON-R7-1)."""
    wps = _tuck_back_waypoints(side, start, grip, target=target)
    return wps[0] if wps else None


def _no_table_dip(
    side: Side, start: Mapping[str, float], end: Mapping[str, float], grip: np.ndarray, floor_z: float
) -> bool:
    """Whether linear joint motion `start -> end` keeps both `grip` and `FIXED_JAW_TIP` above `floor_z - 0.01 m`
    whenever extended forward past `HANGING_FOLD_X` (W4-PP-C1)."""
    for alpha in np.linspace(0.0, 1.0, 41):
        pose = {name: (1.0 - alpha) * start[name] + alpha * end[name] for name in end}
        hand = kinematics._arm_poses(side, pose)[1]
        for local in (grip, kinematics.FIXED_JAW_TIP):
            pt = (hand @ local)[:3]
            if float(pt[0]) > HANGING_FOLD_X and float(pt[2]) < floor_z - 0.01:
                return False
    return True


def _transit_no_table_dip(
    side: Side, start: Mapping[str, float], end: Mapping[str, float], grip: np.ndarray, floor_z: float
) -> bool:
    """Whether `_transit_arm(side, end, grip)` from `start` stays clear of the torso AND above `floor_z - 0.01 m`
    past `HANGING_FOLD_X`, including both legs of any `clear_waypoint` detour (NEON-R6-4)."""
    if not kinematics.transit_clear(side, start, end, grip):
        return False
    if not kinematics.path_in_torso(side, start, end, grip):
        return _no_table_dip(side, start, end, grip, floor_z)
    via = kinematics.clear_waypoint(side, start, end, grip)
    return (
        via is not None
        and _no_table_dip(side, start, via, grip, floor_z)
        and _no_table_dip(side, via, end, grip, floor_z)
    )


def _tuck_lift_pose(
    side: Side,
    start: dict[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    target: dict[str, float] | None = None,
    *,
    avoid: tuple[np.ndarray, float, float] | None = None,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float] | None:
    """Collision-free lift-first intermediate pose for tucking an arm currently extended forward over a tabletop
    (`x >= HANGING_FOLD_X`): lifts straight up clear (or backs/steps laterally clear of `avoid` / `extra_obstacles` /
    `other_arm_pts`) BEFORE pulling back to `target`, so `FIXED_JAW_TIP` never plunges downward through a
    0.50-0.60 m tabletop or bumps the target object or opposite arm (W4-PP-C1, NEON-R6-4, NEON-R8-6, NEON-R13-4,
    CARBON-R13-4)."""
    tuck = carry_pose(side) if target is None else target
    hand = kinematics._arm_poses(side, start)[1]
    spot = (hand @ grip)[:3]
    floor_z = min(float(spot[2]), float((hand @ kinematics.FIXED_JAW_TIP)[2]))
    retract_floor = min(floor_z, HANGING_FOLD_Z + 0.02)

    def _cand_ok(cand: dict[str, float] | None) -> bool:
        if cand is None:
            return False
        if (
            kinematics.arm_in_torso(side, cand, grip)
            or kinematics.path_in_torso(side, start, cand, grip)
            or not _no_table_dip(side, start, cand, grip, floor_z)
            or not _transit_no_table_dip(side, cand, tuck, grip, retract_floor)
        ):
            return False
        if avoid is not None:
            obj_spot, obj_w, obj_h = avoid
            if _path_hits_object(side, start, cand, obj_spot, obj_w, obj_h, grip) or _transit_hits_object(
                side, cand, tuck, obj_spot, obj_w, obj_h, grip
            ):
                return False
        if any(
            _transit_hits_object(side, start, cand, sp, ow, oh, grip)
            or _transit_hits_object(side, cand, tuck, sp, ow, oh, grip)
            for sp, ow, oh in extra_obstacles
        ):
            return False
        if _transit_hits_arm(side, start, cand, grip, other_arm_pts) or _transit_hits_arm(
            side, cand, tuck, grip, other_arm_pts
        ):
            return False
        return True

    for rise in (CLEAR, 0.10, APPROACH, LIFT):
        up = reach(side, spot + np.array([0.0, 0.0, rise]), start, grip)
        if _cand_ok(up):
            return up
    elbow_name = f"{side}_elbow"
    if abs(start.get(elbow_name, tuck[elbow_name]) - tuck[elbow_name]) > 0.1:
        fold = {name: start.get(name, tuck[name]) for name in tuck} | {elbow_name: tuck[elbow_name]}
        if _cand_ok(fold):
            return fold
    if avoid is not None or extra_obstacles or other_arm_pts is not None:
        mirror = 1.0 if side == "left" else -1.0
        dirs: list[np.ndarray] = []
        if avoid is not None:
            obj_spot, _obj_w, _obj_h = avoid
            away_xy = np.array([spot[0] - obj_spot[0], spot[1] - obj_spot[1], 0.0], dtype=float)
            away_n = float(np.linalg.norm(away_xy))
            if away_n > 1e-4:
                dirs.append(away_xy / away_n)
        dirs.extend([np.array([-1.0, 0.0, 0.0]), np.array([0.0, mirror, 0.0]), np.array([0.0, -mirror, 0.0])])
        up_vec = np.array([0.0, 0.0, 1.0])
        for d_vec in dirs:
            for dist in (0.06, 0.10, 0.14):
                for rise in (0.0, 0.06, 0.12):
                    cand = _reach_clear(side, spot + dist * d_vec + rise * up_vec, start, grip)
                    if _cand_ok(cand):
                        return cand
    return None


def tuck_from_below_clear(
    side: Side,
    start: dict[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    target: dict[str, float] | None = None,
    *,
    width: float = 0.0,
    height: float | None = None,
    held_up: np.ndarray | None = None,
    avoid: tuple[np.ndarray, float, float] | None = None,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> bool:
    """Whether folding up from `start` into `target` (default `carry_pose(side)`) has a collision-free route."""
    tuck = carry_pose(side) if target is None else target
    if all(abs(start.get(name, math.inf) - angle) < CARRY_TOLERANCE for name, angle in tuck.items()):
        return True

    def _leg_ok(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
        if avoid is not None and _transit_hits_object(side, a, b, *avoid, grip, held_cyl=held_cyl):
            return False
        if any(
            _transit_hits_object(side, a, b, sp, ow, oh, grip, held_cyl=held_cyl)
            for sp, ow, oh in extra_obstacles
        ):
            return False
        return not _transit_hits_arm(side, a, b, grip, other_arm_pts, held_cyl=held_cyl)

    if _is_hanging_held_pose(side, start, grip, width=width, height=height, held_up=held_up):
        wps = _tuck_back_waypoints(
            side,
            start,
            grip,
            target=tuck,
            width=width,
            height=height,
            held_up=held_up,
            extra_obstacles=extra_obstacles,
            other_arm_pts=other_arm_pts,
            held_cyl=held_cyl,
        )
        if wps is not None:
            chain: list[Mapping[str, float]] = [start, *wps, tuck]
            if all(_leg_ok(a, b) for a, b in zip(chain, chain[1:], strict=False)):
                return True
        return (
            kinematics.transit_clear(side, start, tuck, grip)
            and _hanging_fold_legs_clear(side, [(start, tuck)], grip, width, height, held_up=held_up)
            and _leg_ok(start, tuck)
        )
    if (
        _tuck_lift_pose(
            side,
            start,
            grip,
            target=tuck,
            avoid=avoid,
            extra_obstacles=extra_obstacles,
            other_arm_pts=other_arm_pts,
        )
        is not None
    ):
        return True
    hand = kinematics._arm_poses(side, start)[1]
    floor_z = min(float((hand @ grip)[2]), float((hand @ kinematics.FIXED_JAW_TIP)[2]))
    retract_floor = min(floor_z, HANGING_FOLD_Z + 0.02)
    return _transit_no_table_dip(side, start, tuck, grip, retract_floor) and _leg_ok(start, tuck)


def _elbow_down_seed(side: Side) -> dict[str, float]:
    """Low-elbow, low-arm-yaw seed keeping `EL05` `arm_yaw` gravity torque well below `limit_held` near shoulder
    height (CARBON-R8-4, NEON-R8-4)."""
    mirror = 1.0 if side == "left" else -1.0
    return {
        f"{side}_shoulder_pitch": -0.4,
        f"{side}_shoulder_roll": 0.1 * mirror,
        f"{side}_arm_yaw": 0.0,
        f"{side}_elbow": -1.5,
        f"{side}_wrist_roll": 1.57 * mirror,
    }


def _solve_level_jaws(
    side: Side,
    target: np.ndarray,
    seed: Mapping[str, float],
    pointing: np.ndarray | None,
    grip: np.ndarray = kinematics.GRIP_OFFSET,
) -> dict[str, float] | None:
    """Fixed-point IK solve with horizontal jaws (`level_jaws`)."""
    wrist = f"{side}_wrist_roll"
    roll = seed.get(wrist, 0.0)
    cur = dict(seed)
    for _ in range(4):
        sol = kinematics.solve(side, target, cur | {wrist: roll}, pointing=pointing, grip=grip)
        if sol is None:
            return None
        flat = kinematics.level_jaws(side, sol | {wrist: roll})
        if abs(flat - roll) < 0.01:
            return sol | {wrist: roll}
        roll, cur = flat, cur | sol
    return None


def _reach_safe(
    side: Side,
    target: np.ndarray,
    seed: Mapping[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    *,
    held_torque: bool = True,
    ref: Mapping[str, float] | None = None,
    max_axis_z: float | None = None,
    min_up_cos: float | None = None,
    allow_upward: bool = False,
) -> dict[str, float] | None:
    """Solve `target` enforcing standstill torque limits (`_arm_torque_ok`), optional uprightness (`min_up_cos`),
    and optional wrist/orientation continuity with `ref` (NEON-R8-4, CARBON-R8-1, CARBON-R8-4)."""
    wrist = f"{side}_wrist_roll"
    seed_dict = dict(seed)
    ref_up = None if ref is None else _hand_up(side, ref)

    def _ok(sol: dict[str, float] | None) -> bool:
        if sol is None:
            return False
        if kinematics.arm_in_torso(side, sol, grip):
            return False
        if not _arm_torque_ok(side, sol, held=held_torque):
            return False
        if max_axis_z is not None and float(kinematics.hand_axis(side, sol)[2]) > max_axis_z:
            return False
        up_vec = _hand_up(side, sol)
        if min_up_cos is not None and float(up_vec[2]) < min_up_cos:
            return False
        if ref is not None and ref_up is not None:
            if abs(sol[wrist] - ref[wrist]) >= 0.5 or float(np.dot(ref_up, up_vec)) <= 0.7:
                return False
        return True

    cand = reach(side, target, seed_dict, grip)
    if _ok(cand):
        return cand
    lvl = _reach_level(side, target, seed_dict, grip)
    if _ok(lvl):
        return lvl
    free = _solve_level_jaws(side, target, seed_dict, None, grip)
    if _ok(free):
        return free
    low_seed = _elbow_down_seed(side)
    lvl_low = _reach_level(side, target, low_seed, grip)
    if _ok(lvl_low):
        return lvl_low
    free_low = _solve_level_jaws(side, target, low_seed, None, grip)
    if _ok(free_low):
        return free_low
    if allow_upward:
        away = target - kinematics.shoulder(side)
        away[2] = 0.0
        level_dir = away / max(float(np.linalg.norm(away)), 1e-6)
        for deg in (10.0, 20.0):
            rad = math.radians(deg)
            pointing = math.cos(rad) * level_dir + math.sin(rad) * np.array([0.0, 0.0, 1.0])
            sol = _solve_level_jaws(side, target, low_seed, pointing, grip)
            if _ok(sol):
                return sol
    return None


def _reach_clear(
    side: Side,
    target: np.ndarray,
    seed: Mapping[str, float],
    grip: np.ndarray = kinematics.GRIP_OFFSET,
    *,
    max_axis_z: float | None = None,
) -> dict[str, float] | None:
    """Solve `target` staying on `seed`'s wrist/elbow branch when `reach()`'s downward `HAND_PITCH` would flip the
    arm elbow-over-shoulder and spin the wrist ~100 deg mid-descent on tall objects (OPUS-R6-3, NEON-R6-3,
    OPUS-R7-1)."""
    wrist = f"{side}_wrist_roll"
    seed_dict = dict(seed)

    def _ok_axis(sol: dict[str, float] | None) -> bool:
        if sol is None:
            return False
        if max_axis_z is not None and float(kinematics.hand_axis(side, sol)[2]) > max_axis_z:
            return False
        return True

    cand = None if float(target[2]) > float(kinematics.shoulder(side)[2]) + 0.02 else reach(side, target, seed_dict, grip)
    if _ok_axis(cand) and abs(cand[wrist] - seed_dict.get(wrist, cand[wrist])) < 0.5:  # type: ignore[index]
        return cand
    cont = _solve_level_jaws(side, target, seed_dict, None, grip)
    if _ok_axis(cont) and abs(cont[wrist] - seed_dict.get(wrist, cont[wrist])) < 0.5:  # type: ignore[index]
        return cont
    if cand is None and float(target[2]) > float(kinematics.shoulder(side)[2]) + 0.02:
        cand = reach(side, target, seed_dict, grip)
    if _ok_axis(cand):
        return cand
    if _ok_axis(cont):
        return cont
    return None


_OPEN_HAND_CHECK_POINTS = (
    kinematics.GRIP_OFFSET,
    kinematics.FIXED_JAW_TIP,
    np.array([0.057, 0.0, -0.105, 1.0]),
    np.array([0.0, 0.0, -0.04, 1.0]),
    np.array([-0.015, -0.03, -0.06, 1.0]),
    np.array([-0.015, 0.03, -0.06, 1.0]),
    np.array([0.025, -0.03, -0.06, 1.0]),
    np.array([0.025, 0.03, -0.06, 1.0]),
)
_OPEN_HAND_CHECK_ARRAY = np.array([pt[:3] for pt in _OPEN_HAND_CHECK_POINTS], dtype=float)


def _local_box_grid(
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    tilt_y: float = 0.0,
    nx: int = 3,
    ny: int = 5,
    nz: int = 5,
) -> np.ndarray:
    """3D sample grid on an MJCF box geom in its parent link frame (matches `assets/tk1.xml`, OPUS-R7-1/2)."""
    xs = np.linspace(-size[0], size[0], nx)
    ys = np.linspace(-size[1], size[1], ny)
    zs = np.linspace(-size[2], size[2], nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if tilt_y:
        pts = pts @ rotation((0.0, 1.0, 0.0), tilt_y).T
    return pts + np.array(pos, dtype=float)


# Exact link-frame collision envelopes matching assets/tk1.xml (hand_g0, hand_g1, open finger_g0, forearm_g0,
# upper_arm_g0) sampled at <= 6 mm spacing so even MIN_WIDTH (1 cm) cylinders cannot slip between grid points
# (OPUS-R7-1/2, OPUS-R8-5).
_HAND_G0_LOCAL = _local_box_grid((0.0, 0.0, -0.03), (0.015, 0.03, 0.02), 0.0, 7, 13, 9)
_JAW_FIXED_LOCAL: dict[Side, np.ndarray] = {
    "left": _local_box_grid((-0.0111453, -0.005, -0.0831679), (0.003, 0.012, 0.0330518), -0.056002, 2, 5, 13),
    "right": _local_box_grid((-0.0111453, 0.005, -0.0831679), (0.003, 0.012, 0.0330518), -0.056002, 2, 5, 13),
}
_OPEN_FINGER_TF = transform(rotation((0.0, -1.0, 0.0), GRIP_OPEN), (-0.0045, 0.0, -0.0344))
_OPEN_FINGER_LOCAL = _local_box_grid(
    (-0.00256106, 0.0, -0.0457426), (0.003, 0.008, 0.0180666), -0.0858992, 2, 4, 8
)
_JAW_OPEN_LOCAL = (_OPEN_FINGER_LOCAL @ _OPEN_FINGER_TF[:3, :3].T) + _OPEN_FINGER_TF[:3, 3]
_HAND_G0_SPARSE = _local_box_grid((0.0, 0.0, -0.03), (0.015, 0.03, 0.02), 0.0, 2, 3, 3)


def _finger_local_pts(grip_angle: float | None) -> np.ndarray:
    """Moving-jaw (`finger_g0`) sample points in hand-local frame at `grip_angle` rad (fallback `GRIP_OPEN`; NEON-R11-3)."""
    if grip_angle is None or not math.isfinite(grip_angle):
        return _JAW_OPEN_LOCAL
    finger_tf = transform(rotation((0.0, -1.0, 0.0), float(grip_angle)), (-0.0045, 0.0, -0.0344))
    return (_OPEN_FINGER_LOCAL @ finger_tf[:3, :3].T) + finger_tf[:3, 3]


_FOREARM_SEG_LOCAL = np.stack([np.zeros(11), np.zeros(11), np.linspace(-0.03, -0.17, 11)], axis=1)
_FOREARM_RADIUS = 0.022
_UPPER_ARM_SEG_LOCAL = np.stack([np.zeros(9), np.zeros(9), np.linspace(0.0, -0.105, 9)], axis=1)
_UPPER_ARM_RADIUS = 0.025


def _pts_to_cylinder_min_dist(
    pts: np.ndarray, cx: float, cy: float, z_lo: float, z_hi: float, radius: float, inflate: float = 0.0
) -> float:
    """Minimum signed distance from `pts` (..., 3) to vertical cylinder `(cx, cy, [z_lo, z_hi], radius)`, minus
    `inflate` (capsule radius)."""
    dr = np.hypot(pts[..., 0] - cx, pts[..., 1] - cy) - radius
    dz_lo = z_lo - pts[..., 2]
    dz_hi = pts[..., 2] - z_hi
    dz = np.maximum(np.maximum(dz_lo, dz_hi), 0.0)
    outside = np.hypot(np.maximum(dr, 0.0), dz)
    inside = np.maximum(dr, np.maximum(dz_lo, dz_hi))
    return float(np.min(np.where((dr < 0.0) & (dz == 0.0), inside, outside))) - inflate


def _path_object_clearance(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float,
    *,
    steps: int = 41,
    start_alpha: float = 0.0,
) -> tuple[float, float]:
    """Minimum signed clearance `(shell_min, jaw_min)` in metres along linear joint path `start -> end` against the
    object cylinder `(target, width, height)`. `shell_min` covers `hand_g0`, `forearm_g0`, and `upper_arm_g0`;
    `jaw_min` covers the fixed jaw `hand_g1` and open moving jaw `finger_g0` (OPUS-R7-1, OPUS-R7-2)."""
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return -math.inf, -math.inf
    alphas = np.array([[1.0]]) if steps <= 1 else np.linspace(start_alpha, 1.0, steps)[:, None]
    qs = (1.0 - alphas) * q0 + alphas * q1
    u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, qs)
    cx, cy = float(target[0]), float(target[1])
    z_lo = float(target[2]) - height / 2.0
    z_hi = float(target[2]) + height / 2.0
    r = width / 2.0

    hand_g0_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _HAND_G0_LOCAL)
    fore_w = f_pos[:, None, :] + np.einsum("nij,kj->nki", f_rot, _FOREARM_SEG_LOCAL)
    upper_w = u_pos[:, None, :] + np.einsum("nij,kj->nki", u_rot, _UPPER_ARM_SEG_LOCAL)
    shell_min = min(
        _pts_to_cylinder_min_dist(hand_g0_w, cx, cy, z_lo, z_hi, r),
        _pts_to_cylinder_min_dist(fore_w, cx, cy, z_lo, z_hi, r, _FOREARM_RADIUS),
        _pts_to_cylinder_min_dist(upper_w, cx, cy, z_lo, z_hi, r, _UPPER_ARM_RADIUS),
    )

    jaw_fixed_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _JAW_FIXED_LOCAL[side])
    jaw_open_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _JAW_OPEN_LOCAL)
    jaw_min = min(
        _pts_to_cylinder_min_dist(jaw_fixed_w, cx, cy, z_lo, z_hi, r),
        _pts_to_cylinder_min_dist(jaw_open_w, cx, cy, z_lo, z_hi, r),
    )
    return shell_min, jaw_min


def _path_clears_table(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    table_z: float,
    *,
    margin: float = 0.004,
    steps: int = 25,
) -> bool:
    """Whether `hand_g0`, open jaws (`hand_g1`, `finger_g0`), and `forearm_g0` stay at least `margin` above
    `table_z` along linear joint motion `start -> end` (OPUS-R7-1, OPUS-R7-2)."""
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return False
    alphas = np.linspace(0.0, 1.0, steps)[:, None]
    _, _, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, (1.0 - alphas) * q0 + alphas * q1)
    floor = table_z + margin
    hand_pts = np.vstack([_HAND_G0_LOCAL, _JAW_FIXED_LOCAL[side], _JAW_OPEN_LOCAL])
    hand_z = h_pos[:, None, 2] + np.einsum("nj,kj->nk", h_rot[:, 2, :], hand_pts)
    if float(np.min(hand_z)) < floor:
        return False
    fore_z = f_pos[:, None, 2] + np.einsum("nj,kj->nk", f_rot[:, 2, :], _FOREARM_SEG_LOCAL) - _FOREARM_RADIUS
    return float(np.min(fore_z)) >= floor


_HELD_CYL_RIM_SAMPLES = 24
_HELD_CYL_RIM_ANGLES = np.linspace(0.0, 2.0 * math.pi, _HELD_CYL_RIM_SAMPLES, endpoint=False)
_HELD_CYL_RIM_COS = np.cos(_HELD_CYL_RIM_ANGLES)
_HELD_CYL_RIM_SIN = np.sin(_HELD_CYL_RIM_ANGLES)


def _held_cylinder_local_spheres(
    side: Side,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None],
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Local hand-frame `(interior_pts, radius, rim_pts, rim_radius)` covering a carried cylinder `(grip, width,
    height, held_up)` with 24 rim samples per end + chord-sagitta margin, used to seed exact cylinder-vs-cylinder
    distance checks (NEON-R12-1, OPUS-R13-1)."""
    grip, w, h, held_up = held_cyl
    u = _default_held_up(side) if held_up is None else np.asarray(held_up, dtype=float)
    un = float(np.linalg.norm(u))
    u = u / un if un > 1e-12 else _default_held_up(side)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    r = max(float(w) / 2.0, 0.002)
    half_h = max(float(h) / 2.0, 0.002)
    c0 = grip[:3]
    if half_h > r:
        k = max(3, int(math.ceil((2.0 * (half_h - r)) / 0.02)) + 1)
        s_vals = np.linspace(-(half_h - r), half_h - r, k)
    else:
        s_vals = np.array([0.0])
    int_pts = c0[None, :] + s_vals[:, None] * u[None, :]
    ring_dirs = _HELD_CYL_RIM_COS[:, None] * e1[None, :] + _HELD_CYL_RIM_SIN[:, None] * e2[None, :]
    rim_lo = c0[None, :] - half_h * u[None, :] + r * ring_dirs
    rim_hi = c0[None, :] + half_h * u[None, :] + r * ring_dirs
    rim_pts = np.vstack([rim_lo, rim_hi])
    rim_r = max(0.002, r * (1.0 - math.cos(math.pi / _HELD_CYL_RIM_SAMPLES)))
    return int_pts, r, rim_pts, rim_r


def _held_cylinder_world_frames(
    side: Side,
    h_rot: np.ndarray,
    h_pos: np.ndarray,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """World-space `(centres, unit_axes, radius, half_h)` of a carried cylinder across batched hand frames."""
    grip, w, h, held_up = held_cyl
    u_loc = _default_held_up(side) if held_up is None else np.asarray(held_up, dtype=float)
    un = float(np.linalg.norm(u_loc))
    u_loc = u_loc / un if un > 1e-12 else _default_held_up(side)
    centres = h_pos + np.einsum("nij,j->ni", h_rot, grip[:3])
    axes = np.einsum("nij,j->ni", h_rot, u_loc)
    an = np.linalg.norm(axes, axis=-1, keepdims=True)
    axes = np.where(an > 1e-12, axes / np.maximum(an, 1e-12), np.array([0.0, 0.0, 1.0]))
    r = max(float(w) / 2.0, 0.002)
    half_h = max(float(h) / 2.0, 0.002)
    return centres, axes, r, half_h


def _tilted_cylinders_to_vertical_cylinder_min_dist(
    side: Side,
    h_rot: np.ndarray,
    h_pos: np.ndarray,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None],
    cx: float,
    cy: float,
    z_lo: float,
    z_hi: float,
    r_b: float,
    *,
    skip_above: float | None = None,
) -> float:
    """Exact minimum Euclidean distance (>= 0; 0 when intersecting) between a moving tilted finite solid cylinder
    `held_cyl` along `(h_rot, h_pos)` and vertical finite cylinder `(cx, cy, [z_lo, z_hi], r_b)` via dense rim/axis
    seeding + vectorized alternating projections onto the two convex cylinders (OPUS-R13-1)."""
    centres, axes, r_a, half_h_a = _held_cylinder_world_frames(side, h_rot, h_pos, held_cyl)
    if skip_above is not None:
        obs_c = np.array([cx, cy, 0.5 * (z_lo + z_hi)], dtype=float)
        r_bound = math.hypot(r_a, half_h_a) + math.hypot(r_b, 0.5 * (z_hi - z_lo))
        min_lb = float(np.min(np.linalg.norm(centres - obs_c[None, :], axis=-1))) - r_bound
        if min_lb >= skip_above:
            return min_lb
    int_loc, _, rim_loc, _ = _held_cylinder_local_spheres(side, held_cyl)
    seed_loc = np.vstack([int_loc, rim_loc])
    seed_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, seed_loc)

    def _proj_a(p: np.ndarray) -> np.ndarray:
        d = p - centres
        s_raw = np.sum(d * axes, axis=-1, keepdims=True)
        s = np.clip(s_raw, -half_h_a, half_h_a)
        rad = d - s_raw * axes
        rn = np.linalg.norm(rad, axis=-1, keepdims=True)
        rad = np.where(rn > r_a, rad * (r_a / np.maximum(rn, 1e-12)), rad)
        return centres + s * axes + rad

    def _proj_b(p: np.ndarray) -> np.ndarray:
        dx = p[..., 0] - cx
        dy = p[..., 1] - cy
        rn = np.hypot(dx, dy)
        scale = np.where(rn > r_b, r_b / np.maximum(rn, 1e-12), 1.0)
        pz = np.clip(p[..., 2], z_lo, z_hi)
        return np.stack([cx + dx * scale, cy + dy * scale, pz], axis=-1)

    # Pick the closest seed point on A per trajectory pose, and compare against projecting A's centre to B -> A.
    pb_seed = _proj_b(seed_w)
    d2_seed = np.sum((seed_w - pb_seed) ** 2, axis=-1)
    best_k = np.argmin(d2_seed, axis=1)
    idx_n = np.arange(centres.shape[0])
    pa = seed_w[idx_n, best_k]
    d2_best = d2_seed[idx_n, best_k]

    pa_alt = _proj_a(_proj_b(centres))
    d2_alt = np.sum((pa_alt - _proj_b(pa_alt)) ** 2, axis=-1)
    pa = np.where((d2_alt < d2_best)[:, None], pa_alt, pa)

    # Alternating projections between two compact convex cylinders monotonically converge to exact dist(A, B).
    pb = _proj_b(pa)
    for _ in range(12):
        pa = _proj_a(pb)
        pb = _proj_b(pa)
    return float(np.min(np.linalg.norm(pa - pb, axis=-1)))


def _tilted_cylinders_to_spheres_min_dist(
    side: Side,
    h_rot: np.ndarray,
    h_pos: np.ndarray,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None],
    other_pts: np.ndarray,
    other_rad: np.ndarray,
) -> float:
    """Exact minimum signed distance from a moving tilted solid cylinder `held_cyl` to static spheres
    `(other_pts, other_rad)` (OPUS-R13-1)."""
    centres, axes, r_a, half_h_a = _held_cylinder_world_frames(side, h_rot, h_pos, held_cyl)
    d = other_pts[None, :, :] - centres[:, None, :]
    s = np.sum(d * axes[:, None, :], axis=-1)
    d_sq = np.sum(d * d, axis=-1)
    rho = np.sqrt(np.maximum(0.0, d_sq - s * s))
    dr = rho - r_a
    da = np.abs(s) - half_h_a
    outside = np.hypot(np.maximum(dr, 0.0), np.maximum(da, 0.0))
    inside = np.maximum(dr, da)
    dist = np.where((dr < 0.0) & (da < 0.0), inside, outside) - other_rad[None, :]
    return float(np.min(dist))


def _path_hits_object(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float,
    grip: np.ndarray,
    *,
    r_pad: float = 0.012,
    z_pad: float = 0.015,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> bool:
    """Whether linear joint motion `start -> end` passes any open-hand point, hand housing (`hand_g0`), forearm
    capsule (`forearm_g0`), upper-arm capsule (`upper_arm_g0`), open jaws, or optional carried cylinder `held_cyl`
    through the target object's cylinder (OPUS-R6-3, NEON-R6-3, OPUS-R7-1, OPUS-R7-2, NEON-R12-1)."""
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return True
    alphas = np.linspace(0.0, 1.0, 41)[:, None]
    qs = (1.0 - alphas) * q0 + alphas * q1
    u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, qs)
    cx, cy = float(target[0]), float(target[1])
    z_lo = float(target[2]) - height / 2.0
    z_hi = float(target[2]) + height / 2.0
    z_top = z_hi + z_pad
    r_sq = (width / 2.0 + r_pad) ** 2
    pts_local = np.vstack([grip[:3][None, :], _OPEN_HAND_CHECK_ARRAY])
    open_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, pts_local)
    dx = open_w[..., 0] - cx
    dy = open_w[..., 1] - cy
    if bool(np.any((dx * dx + dy * dy <= r_sq) & (open_w[..., 2] < z_top) & (open_w[..., 2] >= z_lo - 0.004))):
        return True
    r = width / 2.0
    pad = min(0.003, r_pad)
    hand_g0_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _HAND_G0_LOCAL)
    if _pts_to_cylinder_min_dist(hand_g0_w, cx, cy, z_lo, z_hi, r) < pad:
        return True
    fore_w = f_pos[:, None, :] + np.einsum("nij,kj->nki", f_rot, _FOREARM_SEG_LOCAL)
    if _pts_to_cylinder_min_dist(fore_w, cx, cy, z_lo, z_hi, r, _FOREARM_RADIUS) < pad:
        return True
    upper_w = u_pos[:, None, :] + np.einsum("nij,kj->nki", u_rot, _UPPER_ARM_SEG_LOCAL)
    if _pts_to_cylinder_min_dist(upper_w, cx, cy, z_lo, z_hi, r, _UPPER_ARM_RADIUS) < pad:
        return True
    jaw_fixed_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _JAW_FIXED_LOCAL[side])
    if _pts_to_cylinder_min_dist(jaw_fixed_w, cx, cy, z_lo, z_hi, r) < pad:
        return True
    jaw_open_w = h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, _JAW_OPEN_LOCAL)
    if _pts_to_cylinder_min_dist(jaw_open_w, cx, cy, z_lo, z_hi, r) < pad:
        return True
    if held_cyl is not None:
        thr = max(pad, 0.005)
        if (
            _tilted_cylinders_to_vertical_cylinder_min_dist(
                side, h_rot, h_pos, held_cyl, cx, cy, z_lo, z_hi, r, skip_above=thr
            )
            < thr
        ):
            return True
    return False


def _pts_to_swept_cylinder_min_dist(
    pts: np.ndarray,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    z_lo: float,
    z_hi: float,
    radius: float,
    inflate: float = 0.0,
) -> float:
    """Exact minimum signed distance from static points `pts` (..., 3) to a vertical cylinder of radius `radius`
    and vertical span `[z_lo, z_hi]` swept continuously over the 2D box `[x_lo, x_hi] x [y_lo, y_hi]`, minus `inflate`
    (NEON-R9-4: zero discretization tunneling)."""
    dx_box = np.maximum(np.maximum(x_lo - pts[..., 0], pts[..., 0] - x_hi), 0.0)
    dy_box = np.maximum(np.maximum(y_lo - pts[..., 1], pts[..., 1] - y_hi), 0.0)
    dr = np.hypot(dx_box, dy_box) - radius
    dz_lo = z_lo - pts[..., 2]
    dz_hi = pts[..., 2] - z_hi
    dz = np.maximum(np.maximum(dz_lo, dz_hi), 0.0)
    outside = np.hypot(np.maximum(dr, 0.0), dz)
    inside = np.maximum(dr, np.maximum(dz_lo, dz_hi))
    return float(np.min(np.where((dr < 0.0) & (dz == 0.0), inside, outside))) - inflate


def _pose_floor_z(side: Side, pose: Mapping[str, float]) -> float:
    """Lowest z coordinate (m, base frame) among hand housing, open jaws, and forearm capsule at `pose`."""
    q = kinematics.arm_q_vector(side, pose)
    if not np.all(np.isfinite(q)):
        return math.inf
    _, _, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, q[None, :])
    hand_pts = np.vstack([_HAND_G0_LOCAL, _JAW_FIXED_LOCAL[side], _JAW_OPEN_LOCAL])
    hand_z = h_pos[0, 2] + h_rot[0, 2, :] @ hand_pts.T
    fore_z = f_pos[0, 2] + f_rot[0, 2, :] @ _FOREARM_SEG_LOCAL.T - _FOREARM_RADIUS
    return min(float(np.min(hand_z)), float(np.min(fore_z)))


def _straight_back_clear(
    side: Side,
    pose: Mapping[str, float],
    spot: np.ndarray,
    width: float | None,
    height: float | None,
    *,
    back_dist: float,
    sway_y: float,
) -> bool:
    """Whether backing straight away by `back_dist` metres with the arm stationary at `pose` clears the parked
    obstacle `(spot, width, height)` continuously across lateral gait sway `+-sway_y`. Unknown dimensions fail closed
    to `(MAX_WIDTH, MAX_HEIGHT)` and clearance is evaluated analytically against the swept 2D box with zero grid
    tunneling (OPUS-R8-1, CARBON-R8-3, OPUS-R9-3, NEON-R9-4)."""
    q = kinematics.arm_q_vector(side, pose)
    spot_arr = np.asarray(spot, dtype=float)
    if not (
        np.all(np.isfinite(q))
        and spot_arr.shape == (3,)
        and np.all(np.isfinite(spot_arr))
        and math.isfinite(back_dist)
        and math.isfinite(sway_y)
    ):
        return False
    eff_w = MAX_WIDTH if width is None else float(width)
    eff_h = MAX_HEIGHT if height is None else float(height)
    if not (math.isfinite(eff_w) and eff_w > 0.0 and math.isfinite(eff_h) and eff_h > 0.0):
        return False
    dist = max(0.05, abs(float(back_dist)))
    sway = max(0.0, abs(float(sway_y)))
    u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, q[None, :])
    x_lo = float(spot_arr[0])
    x_hi = x_lo + dist
    y_lo = float(spot_arr[1]) - sway
    y_hi = float(spot_arr[1]) + sway
    z_lo = float(spot_arr[2]) - eff_h / 2.0
    z_hi = float(spot_arr[2]) + eff_h / 2.0
    r = eff_w / 2.0

    hand_g0_w = h_pos[0] + _HAND_G0_LOCAL @ h_rot[0].T
    fore_w = f_pos[0] + _FOREARM_SEG_LOCAL @ f_rot[0].T
    upper_w = u_pos[0] + _UPPER_ARM_SEG_LOCAL @ u_rot[0].T
    sh_min = min(
        _pts_to_swept_cylinder_min_dist(hand_g0_w, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, r),
        _pts_to_swept_cylinder_min_dist(fore_w, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, r, _FOREARM_RADIUS),
        _pts_to_swept_cylinder_min_dist(upper_w, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, r, _UPPER_ARM_RADIUS),
    )
    if sh_min < 0.004:
        return False
    jaw_fixed_w = h_pos[0] + _JAW_FIXED_LOCAL[side] @ h_rot[0].T
    jaw_open_w = h_pos[0] + _JAW_OPEN_LOCAL @ h_rot[0].T
    jaw_min = min(
        _pts_to_swept_cylinder_min_dist(jaw_fixed_w, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, r),
        _pts_to_swept_cylinder_min_dist(jaw_open_w, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, r),
    )
    return jaw_min >= 0.002


def _transit_hits_object(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float,
    grip: np.ndarray,
    *,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> bool:
    """Whether `_transit_arm(side, end, grip)` from `start` (direct or via `clear_waypoint`) clips the target."""
    if not kinematics.path_in_torso(side, start, end, grip):
        return _path_hits_object(side, start, end, target, width, height, grip, held_cyl=held_cyl)
    via = kinematics.clear_waypoint(side, start, end, grip)
    if via is None:
        return True
    return _path_hits_object(side, start, via, target, width, height, grip, held_cyl=held_cyl) or _path_hits_object(
        side, via, end, target, width, height, grip, held_cyl=held_cyl
    )


def _static_arm_geoms(
    side: Side, angles: Mapping[str, float]
) -> tuple[np.ndarray, np.ndarray] | None:
    """World-space `(points, radii)` covering a stationary arm's upper arm, forearm, hand housing, and live jaws
    for inter-arm collision checking when the opposite arm is parked (CARBON-R11-5, NEON-R12-3)."""
    if not all(name in angles for name in kinematics.joint_names(side)):
        return None
    q = kinematics.arm_q_vector(side, angles)
    if not np.all(np.isfinite(q)):
        return None
    u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, q[None, :])
    grip_live = _finite_number(angles.get(f"{side}_gripper"))
    jaw_mov = _finger_local_pts(grip_live)[::2]
    jaw_fix = _JAW_FIXED_LOCAL[side][::4]
    upper_w = u_pos[0] + _UPPER_ARM_SEG_LOCAL @ u_rot[0].T
    fore_w = f_pos[0] + _FOREARM_SEG_LOCAL @ f_rot[0].T
    hand_w = h_pos[0] + _HAND_G0_SPARSE @ h_rot[0].T
    jaw_w = h_pos[0] + np.vstack([jaw_fix, jaw_mov]) @ h_rot[0].T
    pts = np.vstack([upper_w, fore_w, hand_w, jaw_w])
    radii = np.concatenate(
        [
            np.full(upper_w.shape[0], _UPPER_ARM_RADIUS),
            np.full(fore_w.shape[0], _FOREARM_RADIUS),
            np.full(hand_w.shape[0], 0.008),
            np.full(jaw_w.shape[0], 0.004),
        ]
    )
    return pts, radii


def _path_hits_arm(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None,
    *,
    min_dist: float = 0.005,
    steps: int = 21,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> bool:
    """Whether linear joint motion `start -> end` on `side` (including an optional carried cylinder `held_cyl`)
    comes within `min_dist` of a stationary opposite arm described by `other_arm_pts = (pts, radii)` (CARBON-R11-5,
    NEON-R12-1)."""
    if other_arm_pts is None:
        return False
    other_pts, other_rad = other_arm_pts
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return True
    alphas = np.array([[1.0]]) if steps <= 1 else np.linspace(0.0, 1.0, steps)[:, None]
    u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, (1.0 - alphas) * q0 + alphas * q1)
    hand_local = np.vstack([_HAND_G0_SPARSE, _JAW_FIXED_LOCAL[side][::4], _JAW_OPEN_LOCAL[::2]])
    hand_rad = np.concatenate(
        [
            np.full(_HAND_G0_SPARSE.shape[0], 0.008),
            np.full(_JAW_FIXED_LOCAL[side][::4].shape[0] + _JAW_OPEN_LOCAL[::2].shape[0], 0.004),
        ]
    )
    max_r = _UPPER_ARM_RADIUS
    checks: list[tuple[np.ndarray, float | np.ndarray]] = [
        (u_pos[:, None, :] + np.einsum("nij,kj->nki", u_rot, _UPPER_ARM_SEG_LOCAL), _UPPER_ARM_RADIUS),
        (f_pos[:, None, :] + np.einsum("nij,kj->nki", f_rot, _FOREARM_SEG_LOCAL), _FOREARM_RADIUS),
        (h_pos[:, None, :] + np.einsum("nij,kj->nki", h_rot, hand_local), hand_rad),
    ]
    if held_cyl is not None:
        if _tilted_cylinders_to_spheres_min_dist(side, h_rot, h_pos, held_cyl, other_pts, other_rad) < min_dist:
            return True
    o_lo = other_pts.min(axis=0) - (other_rad.max() + max_r + min_dist)
    o_hi = other_pts.max(axis=0) + (other_rad.max() + max_r + min_dist)
    for w_pts, w_rad in checks:
        flat = w_pts.reshape(-1, 3)
        in_box = np.all((flat >= o_lo) & (flat <= o_hi), axis=1)
        if not np.any(in_box):
            continue
        sub = flat[in_box]
        if isinstance(w_rad, np.ndarray):
            sub_r = np.tile(w_rad, w_pts.shape[0])[in_box][:, None]
        else:
            sub_r = w_rad
        diff = sub[:, None, :] - other_pts[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1)) - sub_r - other_rad[None, :]
        if float(np.min(dist)) < min_dist:
            return True
    return False


def _transit_hits_arm(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray,
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None,
    *,
    min_dist: float = 0.005,
    held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
) -> bool:
    """Whether `_transit_arm(side, end, grip)` from `start` collides with a stationary opposite arm (CARBON-R11-5,
    NEON-R12-1)."""
    if other_arm_pts is None:
        return False
    if not kinematics.path_in_torso(side, start, end, grip):
        return _path_hits_arm(side, start, end, other_arm_pts, min_dist=min_dist, held_cyl=held_cyl)
    via = kinematics.clear_waypoint(side, start, end, grip)
    if via is None:
        return True
    return _path_hits_arm(
        side, start, via, other_arm_pts, min_dist=min_dist, held_cyl=held_cyl
    ) or _path_hits_arm(side, via, end, other_arm_pts, min_dist=min_dist, held_cyl=held_cyl)


def _approach_waypoint(
    side: Side,
    start: Mapping[str, float],
    high: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float | None,
    grip: np.ndarray,
    *,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float] | None:
    """Rise/outward-clear intermediate waypoint before transiting to `high` when moving directly `start -> high`
    would sweep through the target object's cylinder, a parked obstacle on the opposite arm, or the stationary
    opposite arm (fails closed to `MAX_HEIGHT` when `height` is None; OPUS-R6-3, NEON-R6-3, OPUS-R7-1, OPUS-R9-2,
    CARBON-R11-5)."""
    eff_h = MAX_HEIGHT if height is None else float(height)

    def _leg_blocked(src: Mapping[str, float], dst: Mapping[str, float]) -> bool:
        if _transit_hits_object(side, src, dst, target, width, eff_h, grip):
            return True
        if any(_transit_hits_object(side, src, dst, sp, ow, oh, grip) for sp, ow, oh in extra_obstacles):
            return True
        return _transit_hits_arm(side, src, dst, grip, other_arm_pts)

    if not _leg_blocked(start, high):
        return None
    mirror = 1.0 if side == "left" else -1.0
    base = carry_pose(side, start.get(f"{side}_wrist_roll", TUCK["wrist_roll"]))
    for ay in (0.0, 0.6 * mirror, 1.1 * mirror):
        for sp in (-0.3, -0.6, -0.9, -1.2, 0.3, 0.6):
            for sr in (0.15, 0.35, 0.55, 0.75, 1.05):
                cand = base | {
                    f"{side}_shoulder_pitch": sp,
                    f"{side}_shoulder_roll": sr * mirror,
                    f"{side}_arm_yaw": ay,
                }
                if (
                    not kinematics.arm_in_torso(side, cand, grip)
                    and kinematics.transit_clear(side, start, cand, grip)
                    and kinematics.transit_clear(side, cand, high, grip)
                    and not _leg_blocked(start, cand)
                    and not _leg_blocked(cand, high)
                ):
                    return cand
    return None


def _retract_waypoint(
    side: Side,
    start: Mapping[str, float],
    tuck: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float | None,
    grip: np.ndarray,
    *,
    cartesian: bool = True,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float] | None:
    """Collision-free intermediate waypoint before transiting `start -> tuck` when a direct empty retract would
    sweep through a placed or missed object's cylinder, an opposite-arm parked obstacle, or a stationary parked arm
    (fails closed to `MAX_HEIGHT` when `height` is None). Searches folded joint-space poses (shoulder_pitch,
    shoulder_roll, arm_yaw, wrist_roll) and cartesian back-out/lateral/rise waypoints (CARBON-R6-2, OPUS-R7-2,
    OPUS-R9-2, NEON-R12-1)."""
    eff_h = MAX_HEIGHT if height is None else float(height)

    def _leg_blocked(src: Mapping[str, float], dst: Mapping[str, float]) -> bool:
        if _transit_hits_object(side, src, dst, target, width, eff_h, grip):
            return True
        if any(_transit_hits_object(side, src, dst, sp, ow, oh, grip) for sp, ow, oh in extra_obstacles):
            return True
        return _transit_hits_arm(side, src, dst, grip, other_arm_pts)

    if not _leg_blocked(start, tuck):
        return None
    mirror = 1.0 if side == "left" else -1.0
    wr_name = f"{side}_wrist_roll"
    z_table = float(target[2]) - eff_h / 2.0 if height is not None else _pose_floor_z(side, start) - 0.005

    def _waypoint_ok(cand: dict[str, float]) -> bool:
        return (
            not kinematics.arm_in_torso(side, cand, grip)
            and kinematics.transit_clear(side, start, cand, grip)
            and kinematics.transit_clear(side, cand, tuck, grip)
            and not _leg_blocked(start, cand)
            and not _leg_blocked(cand, tuck)
        )

    for wr in (tuck.get(wr_name, TUCK["wrist_roll"]), start.get(wr_name, TUCK["wrist_roll"])):
        base = carry_pose(side, wr)
        for ay in (0.0, 0.6 * mirror, 1.1 * mirror, -0.4 * mirror):
            for sp in (-0.3, -0.6, -0.9, -1.2, 0.3, 0.6):
                for sr in (0.15, 0.35, 0.55, 0.75, 1.05):
                    cand = base | {
                        f"{side}_shoulder_pitch": sp,
                        f"{side}_shoulder_roll": sr * mirror,
                        f"{side}_arm_yaw": ay,
                    }
                    if _waypoint_ok(cand):
                        return cand

    if not cartesian:
        return None
    # Cartesian back-out / lateral-out / rise candidates from the current open-hand position (OPUS-R7-2).
    tf = kinematics._arm_poses(side, start)[1]
    cur_pt = (tf @ grip)[:3]
    axis = -tf[:3, 2]
    back_xy = -np.array([axis[0], axis[1], 0.0])
    norm = float(np.linalg.norm(back_xy))
    back_dir = back_xy / norm if norm > 1e-6 else np.array([-1.0, 0.0, 0.0])
    out_dir = np.array([0.0, mirror, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    for back_d in (0.08, 0.12, 0.0):
        for lat_d in (0.0, 0.06, 0.10):
            for dz in (0.0, 0.06):
                if back_d == 0.0 and lat_d == 0.0 and dz == 0.0:
                    continue
                cand = _reach_clear(side, cur_pt + back_d * back_dir + lat_d * out_dir + dz * up, start, grip)
                if cand is not None and _path_clears_table(side, start, cand, z_table) and _waypoint_ok(cand):
                    return cand
    return None


def _approach_clear(
    side: Side,
    start: Mapping[str, float],
    high: Mapping[str, float],
    target: np.ndarray,
    width: float,
    height: float | None,
    grip: np.ndarray,
    *,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> bool:
    """Whether approaching `high` from `start` clears torso/head, the target object, and any opposite-arm parked
    obstacle/arm (failing closed to `MAX_HEIGHT` when `height` is None; OPUS-R9-2, CARBON-R11-5)."""
    eff_h = MAX_HEIGHT if height is None else float(height)
    if (
        kinematics.transit_clear(side, start, high, grip)
        and not _transit_hits_object(side, start, high, target, width, eff_h, grip)
        and not any(_transit_hits_object(side, start, high, sp, ow, oh, grip) for sp, ow, oh in extra_obstacles)
        and not _transit_hits_arm(side, start, high, grip, other_arm_pts)
    ):
        return True
    return (
        _approach_waypoint(
            side,
            start,
            high,
            target,
            width,
            eff_h,
            grip,
            extra_obstacles=extra_obstacles,
            other_arm_pts=other_arm_pts,
        )
        is not None
    )


@functools.lru_cache(maxsize=4)
def _carry_search_grid(side: Side, tier: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precomputed `(qs0, h_rot0, h_pos0, ref_wr)` for Tier 1 (132 poses) and Tier 2 (240 poses) carry grids so
    `_carry_pose_for_held` evaluates the exact same grid ~200x faster via vectorized FK (OPUS-R13-2)."""
    mirror = 1.0 if side == "left" else -1.0
    if tier == 1:
        eb_vals = (-2.15, -2.05, -2.00, -1.95, -1.85, -1.75)
        sp_vals = (
            0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05,
            0.00, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.35, -0.45, -0.60,
        )
        qs0 = np.array(
            [[sp, TUCK["shoulder_roll"] * mirror, TUCK["arm_yaw"] * mirror, eb, 0.0] for eb in eb_vals for sp in sp_vals],
            dtype=float,
        )
    else:
        sr_ext = (0.15, 0.25, 0.35, 0.45)
        ay_ext = (0.0, -0.35, -0.55, -0.65)
        eb_ext = (-2.15, -2.05, -1.95)
        sp_ext = (0.00, -0.10, -0.20, -0.30, -0.40)
        qs0 = np.array(
            [
                [sp, sr * mirror, ay * mirror, eb, 0.0]
                for sr in sr_ext
                for ay in ay_ext
                for eb in eb_ext
                for sp in sp_ext
            ],
            dtype=float,
        )
    _, _, _, _, h_rot0, h_pos0 = kinematics.arm_link_frames(side, qs0)
    names = (*kinematics.joint_names(side), f"{side}_wrist_roll")
    ref_wr = np.array(
        [kinematics.level_jaws(side, dict(zip(names, row, strict=True))) for row in qs0],
        dtype=float,
    )
    return qs0, h_rot0, h_pos0, ref_wr


def _level_wrists_batch(
    side: Side, h_rot0: np.ndarray, ref_wr: np.ndarray, held_up: np.ndarray | None
) -> np.ndarray:
    """Vectorized equivalent of `_level_wrist_for_held` across a grid of precomputed `wr=0` hand rotations."""
    if held_up is None:
        return ref_wr
    ux, uy = float(held_up[0]), float(held_up[1])
    if math.hypot(ux, uy) < 1e-6:
        return ref_wr
    rx, ry = h_rot0[:, 2, 0], h_rot0[:, 2, 1]
    deg_ok = np.hypot(rx, ry) >= 1e-6
    roll = np.arctan2(ry * ux - rx * uy, rx * ux + ry * uy)
    joint = JOINT_BY_NAME[f"{side}_wrist_roll"]
    lo, hi = joint.lower, joint.upper
    c0, c1, c2 = roll, roll - 2.0 * math.pi, roll + 2.0 * math.pi
    cands = np.stack([c0, c1, c2], axis=1)
    in_lim = (cands >= lo) & (cands <= hi)
    dists = np.where(in_lim, np.abs(cands - ref_wr[:, None]), math.inf)
    best_idx = np.argmin(dists, axis=1)
    has_any = np.any(in_lim, axis=1)
    chosen = np.where(
        has_any,
        cands[np.arange(roll.shape[0]), best_idx],
        np.clip(roll, lo, hi),
    )
    return np.where(deg_ok, chosen, ref_wr)


def _rotate_hand_z_batch(h_rot0: np.ndarray, wr: np.ndarray) -> np.ndarray:
    """Apply wrist-roll rotation `R_z(wr)` on the right of batched `wr=0` hand rotation matrices."""
    c, s = np.cos(wr), np.sin(wr)
    out = h_rot0.copy()
    r0 = h_rot0[:, :, 0]
    r1 = h_rot0[:, :, 1]
    out[:, :, 0] = r0 * c[:, None] + r1 * s[:, None]
    out[:, :, 1] = -r0 * s[:, None] + r1 * c[:, None]
    return out


@functools.lru_cache(maxsize=512)
def _carry_pose_for_held_cached(
    side: Side,
    width: float,
    eff_h: float,
    held_up_key: tuple[float, float, float] | None,
) -> tuple[tuple[str, float], ...] | None:
    held_up = None if held_up_key is None else np.array(held_up_key, dtype=float)
    base = carry_pose(side, 0.0)
    mirror = 1.0 if side == "left" else -1.0
    wrist_name = f"{side}_wrist_roll"
    names = (*kinematics.joint_names(side), wrist_name)
    held_pt = kinematics.held(width)
    base_leveled = base | {wrist_name: _level_wrist_for_held(side, base, held_up)}
    base_hand = kinematics._arm_poses(side, base_leveled)[1]
    _, base_u, base_lo, _ = _held_cylinder_bounds(base_hand, held_pt, width, eff_h, held_up=held_up)
    base_up_cos = float(base_u[2]) if held_up is not None else abs(float(base_u[2]))
    base_jt = (base_hand @ kinematics.FIXED_JAW_TIP)[:3]
    if (
        float(base_lo[2]) >= HANGING_FOLD_Z + CARRY_BOB_MARGIN
        and float(base_jt[2]) >= HANGING_FOLD_Z + 0.01
        and (held_up is None or base_up_cos >= math.cos(math.radians(33.0)))
        and not kinematics.arm_in_torso(side, base_leveled, held_pt)
        and _arm_torque_ok(side, base_leveled, held=True)
    ):
        return tuple(base_leveled.items())
    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    jaw3 = kinematics.FIXED_JAW_TIP[:3]

    # Tier 1: compact tucked grid (<= 33 deg tilt, xft <= 0.26 m) — covers objects up to 0.40 m compactly.
    qs1, h_rot0_1, h_pos0_1, ref_wr_1 = _carry_search_grid(side, 1)
    wr1 = _level_wrists_batch(side, h_rot0_1, ref_wr_1, held_up)
    h_rot1 = _rotate_hand_z_batch(h_rot0_1, wr1)
    _, lo1, hi1 = _held_cylinder_bounds_batch(h_rot1, h_pos0_1, held_pt[:3], width, eff_h, held_up=held_up)
    if held_up is None:
        up_cos1 = np.abs(h_rot1[:, 2, 1])
    else:
        u1 = np.einsum("nij,j->ni", h_rot1, held_up)
        un1 = np.linalg.norm(u1, axis=-1)
        up_cos1 = np.where(un1 > 1e-12, u1[:, 2] / np.maximum(un1, 1e-12), 1.0)
    jt_z1 = h_pos0_1[:, 2] + np.einsum("nj,j->n", h_rot1[:, 2, :], jaw3)
    xft1 = hi1[:, 0] - toe
    ok1 = (
        (up_cos1 >= math.cos(math.radians(33.0)))
        & (lo1[:, 2] >= HANGING_FOLD_Z + CARRY_BOB_MARGIN)
        & (jt_z1 >= HANGING_FOLD_Z + 0.01)
        & (xft1 <= 0.26)
    )
    idxs1 = np.flatnonzero(ok1)
    if idxs1.size:
        scores1 = (np.arccos(np.minimum(1.0, up_cos1[idxs1])) / 0.45) + 4.0 * np.maximum(0.0, xft1[idxs1])
        for order_i in np.argsort(scores1, kind="stable"):
            idx = int(idxs1[order_i])
            cand = dict(zip(names, (*qs1[idx, :4], float(wr1[idx])), strict=True))
            if not kinematics.arm_in_torso(side, cand, held_pt) and _arm_torque_ok(side, cand, held=True):
                return tuple(cand.items())

    # Tier 2: compact upright search for tall 0.41-0.50 m objects keeping elbow tightly tucked (`xft <= 0.24 m`)
    # so bipedal gait and 90 deg turns stay balanced under OnnxPolicy, `clear_top >= 0.60 m` (`bot >= 0.6255 m`),
    # `top <= 1.15 m`, `tilt <= 33 deg`, and `right_hip_roll` cyclic torque below 13.0 N·m (NEON-R9-2).
    qs2, h_rot0_2, h_pos0_2, ref_wr_2 = _carry_search_grid(side, 2)
    wr2 = _level_wrists_batch(side, h_rot0_2, ref_wr_2, held_up)
    h_rot2 = _rotate_hand_z_batch(h_rot0_2, wr2)
    centres2, lo2, hi2 = _held_cylinder_bounds_batch(h_rot2, h_pos0_2, held_pt[:3], width, eff_h, held_up=held_up)
    if held_up is None:
        up_cos2 = np.abs(h_rot2[:, 2, 1])
    else:
        u2 = np.einsum("nij,j->ni", h_rot2, held_up)
        un2 = np.linalg.norm(u2, axis=-1)
        up_cos2 = np.where(un2 > 1e-12, u2[:, 2] / np.maximum(un2, 1e-12), 1.0)
    jt_z2 = h_pos0_2[:, 2] + np.einsum("nj,j->n", h_rot2[:, 2, :], jaw3)
    xft2 = hi2[:, 0] - toe
    cy_side2 = centres2[:, 1] * mirror
    bot_60_clear = 0.6255 - wh
    for target_bot, max_tilt_deg, max_xft, cap_top, cy_bounds in (
        (bot_60_clear, 33.0, 0.24, OVERHEAD_BAND[1], (0.06, 0.22)),
        (bot_60_clear, 38.0, 0.32, None, None),
    ):
        ok2 = (
            (up_cos2 >= math.cos(math.radians(max_tilt_deg)))
            & (lo2[:, 2] >= target_bot)
            & (jt_z2 >= HANGING_FOLD_Z + 0.01)
            & (xft2 <= max_xft)
        )
        if cap_top is not None:
            ok2 &= wh + hi2[:, 2] + CARRY_BOB_MARGIN <= cap_top
        if cy_bounds is not None:
            ok2 &= (cy_side2 >= cy_bounds[0]) & (cy_side2 <= cy_bounds[1])
        idxs2 = np.flatnonzero(ok2)
        if idxs2.size:
            scores2 = (np.arccos(np.minimum(1.0, up_cos2[idxs2])) / 0.45) + 3.0 * np.maximum(0.0, xft2[idxs2])
            for order_i in np.argsort(scores2, kind="stable"):
                idx = int(idxs2[order_i])
                cand = dict(zip(names, (*qs2[idx, :4], float(wr2[idx])), strict=True))
                if not kinematics.arm_in_torso(side, cand, held_pt) and _arm_torque_ok(side, cand, held=True):
                    return tuple(cand.items())
    return None


def _carry_pose_for_held(
    side: Side,
    wrist_roll: float,
    width: float,
    height: float | None = None,
    *,
    held_up: np.ndarray | None = None,
) -> dict[str, float] | None:
    """Carry pose for a held object: fails closed to `MAX_HEIGHT` when `height` is unknown, levels the object's true
    vertical axis via `_level_wrist_for_held()`, and picks a standstill-torque-safe pose whose exact 3D oriented
    cylinder bottom clears `WORK_TOP` with margin while keeping tilt upright (<= 33 deg in Tier 1/primary Tier 2,
    <= 38 deg Tier 2 fallback, so bottles do not slip out under bipedal gait oscillation) and preserving overhead FOV
    and hip-roll cyclic torque limits (OPUS-R6-2, NEON-R6-3, NEON-R8-3, CARBON-R8-2, CARBON-R8-4, NEON-R9-2,
    NEON-R10-7, CARBON-R12-1, OPUS-R13-2)."""
    if height is not None and height <= 1.5 * width and held_up is None:
        base = carry_pose(side, wrist_roll)
        held_pt = kinematics.held(width)
        base_hand = kinematics._arm_poses(side, base)[1]
        _, _, base_lo, _ = _held_cylinder_bounds(base_hand, held_pt, width, float(height), held_up=None)
        base_jt = (base_hand @ kinematics.FIXED_JAW_TIP)[:3]
        if (
            float(base_lo[2]) >= HANGING_FOLD_Z + CARRY_BOB_MARGIN
            and float(base_jt[2]) >= HANGING_FOLD_Z + 0.01
            and not kinematics.arm_in_torso(side, base, held_pt)
            and _arm_torque_ok(side, base, held=True)
        ):
            return base
    eff_h = MAX_HEIGHT if height is None else float(height)
    held_up_key = (
        None if held_up is None else (float(held_up[0]), float(held_up[1]), float(held_up[2]))
    )
    res = _carry_pose_for_held_cached(side, float(width), eff_h, held_up_key)
    return None if res is None else dict(res)


def _fold_table_floors(
    side: Side,
    start: Mapping[str, float],
    grip: np.ndarray,
    height: float | None,
    width: float = 0.0,
    *,
    held_up: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """Tabletop clearance floors `(grip_floor_z, bot_floor_z)` for folding an over-table held arm using exact 3D
    oriented cylinder bounds (fails closed to `MAX_HEIGHT` when `width > 0` and `height is None`; CARBON-R8-2,
    CARBON-R12-1, OPUS-R13-2)."""
    hand = kinematics._arm_poses(side, start)[1]
    pt = (hand @ grip)[:3]
    jt = (hand @ kinematics.FIXED_JAW_TIP)[:3]
    grip_floor = min(float(pt[2]), float(jt[2]), HANGING_FOLD_Z + 0.02)
    eff_h = float(height) if (height is not None and height > 0.0) else (MAX_HEIGHT if width > 0.0 else None)
    if eff_h is None:
        return grip_floor, None
    _, _, lo, _ = _held_cylinder_bounds(hand, grip, width, eff_h, held_up=held_up)
    cur_bot = float(lo[2])
    bot_floor = min(cur_bot - 0.02, HANGING_FOLD_Z + 0.01)
    return grip_floor, bot_floor


def _held_no_table_dip(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray,
    width: float,
    height: float | None,
    grip_floor_z: float,
    bot_floor_z: float | None = None,
    *,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether linear joint motion `start -> end` keeps grip, fixed jaw tip, and the exact 3D oriented held cylinder
    bottom above tabletop clearance whenever extended past `HANGING_FOLD_X` (fails closed to `MAX_HEIGHT` when
    `width > 0` and `height is None`; OPUS-R6-2, NEON-R6-3, CARBON-R8-2, CARBON-R12-1, OPUS-R13-2)."""
    q0 = kinematics.arm_q_vector(side, start)
    q1 = kinematics.arm_q_vector(side, end)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return False
    alphas = np.linspace(0.0, 1.0, 41)[:, None]
    _, _, _, _, h_rot, h_pos = kinematics.arm_link_frames(side, (1.0 - alphas) * q0 + alphas * q1)
    jt = h_pos + np.einsum("nij,j->ni", h_rot, kinematics.FIXED_JAW_TIP[:3])
    eff_h = float(height) if (height is not None and height > 0.0) else (MAX_HEIGHT if width > 0.0 else None)
    if eff_h is not None:
        pt, lo, hi = _held_cylinder_bounds_batch(h_rot, h_pos, grip[:3], width, eff_h, held_up=held_up)
        over = (hi[:, 0] > HANGING_FOLD_X) | (jt[:, 0] > HANGING_FOLD_X)
        if not np.any(over):
            return True
        if float(np.min(pt[over, 2])) < grip_floor_z - 0.01 or float(np.min(jt[over, 2])) < grip_floor_z - 0.01:
            return False
        if bot_floor_z is not None and float(np.min(lo[over, 2])) < bot_floor_z:
            return False
        return True
    pt = h_pos + np.einsum("nij,j->ni", h_rot, grip[:3])
    over = (pt[:, 0] + width / 2.0 > HANGING_FOLD_X) | (jt[:, 0] > HANGING_FOLD_X)
    if not np.any(over):
        return True
    return not (float(np.min(pt[over, 2])) < grip_floor_z - 0.01 or float(np.min(jt[over, 2])) < grip_floor_z - 0.01)


def _held_transit_clears_table(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray,
    width: float,
    height: float | None,
    grip_floor_z: float,
    bot_floor_z: float | None = None,
    *,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether `_transit_arm(side, end, grip)` from `start` clears both torso and tabletop (OPUS-R6-2, NEON-R6-4)."""
    if not kinematics.transit_clear(side, start, end, grip):
        return False
    if not kinematics.path_in_torso(side, start, end, grip):
        return _held_no_table_dip(side, start, end, grip, width, height, grip_floor_z, bot_floor_z, held_up=held_up)
    via = kinematics.clear_waypoint(side, start, end, grip)
    if via is None:
        return False
    return _held_no_table_dip(
        side, start, via, grip, width, height, grip_floor_z, bot_floor_z, held_up=held_up
    ) and _held_no_table_dip(side, via, end, grip, width, height, grip_floor_z, bot_floor_z, held_up=held_up)


def _fold_lift_pose(
    side: Side,
    start: Mapping[str, float],
    target: dict[str, float],
    grip: np.ndarray,
    width: float,
    height: float | None,
    *,
    held_up: np.ndarray | None = None,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    min_up_z: float | None = None,
) -> dict[str, float] | None:
    """Lift-first intermediate pose for folding an over-table held arm when direct `start -> target` would dip the
    held object's bottom or jaw tip toward the tabletop (OPUS-R6-2, NEON-R6-3, CARBON-R12-1, NEON-R12-1, OPUS-R13-2,
    NEON-R13-2)."""
    eff_h = MAX_HEIGHT if height is None else float(height)
    grip_floor, bot_floor = _fold_table_floors(side, start, grip, eff_h, width=width, held_up=held_up)
    hand = kinematics._arm_poses(side, start)[1]
    spot = (hand @ grip)[:3]
    held_cyl = (grip, width, eff_h, held_up)

    def _obs_clear(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
        if any(
            _transit_hits_object(side, a, b, sp, ow, oh, grip, held_cyl=held_cyl)
            for sp, ow, oh in extra_obstacles
        ):
            return False
        if _transit_hits_arm(side, a, b, grip, other_arm_pts, held_cyl=held_cyl):
            return False
        if min_up_z is not None and not _transit_upright_ok(side, a, b, grip, min_up_z=min_up_z, held_up=held_up):
            return False
        return True

    for rise in (LIFT, APPROACH, 0.10):
        up = _reach_clear(side, spot + np.array([0.0, 0.0, rise]), start, grip)
        if (
            up is not None
            and not kinematics.arm_in_torso(side, up, grip)
            and _held_transit_clears_table(side, start, up, grip, width, eff_h, grip_floor, bot_floor, held_up=held_up)
            and _held_transit_clears_table(side, up, target, grip, width, eff_h, grip_floor, bot_floor, held_up=held_up)
            and _obs_clear(start, up)
            and _obs_clear(up, target)
        ):
            return up
    sp_name = f"{side}_shoulder_pitch"
    for sp in (target[sp_name], target[sp_name] - 0.25, -0.3):
        cand = {name: start.get(name, target[name]) for name in target} | {sp_name: sp}
        if (
            not kinematics.arm_in_torso(side, cand, grip)
            and _held_transit_clears_table(
                side, start, cand, grip, width, eff_h, grip_floor, bot_floor, held_up=held_up
            )
            and _held_transit_clears_table(
                side, cand, target, grip, width, eff_h, grip_floor, bot_floor, held_up=held_up
            )
            and _obs_clear(start, cand)
            and _obs_clear(cand, target)
        ):
            return cand
    return None


def _reach_level(
    side: Side, target: np.ndarray, start: Mapping[str, float], grip: np.ndarray = kinematics.GRIP_OFFSET
) -> dict[str, float] | None:
    """Solve `target` with a horizontal hand pointing (`0 deg` pitch) for tall objects where `HAND_PITCH` tilts
    `hand_g0` into the upper half of the object or fails near shoulder height (OPUS-R7-1)."""
    away = target - kinematics.shoulder(side)
    away[2] = 0.0
    level = away / max(float(np.linalg.norm(away)), 1e-6)
    return _solve_level_jaws(side, target, start, level, grip)


def _clamp_joint(name: str, angle: float) -> float:
    joint = JOINT_BY_NAME[name]
    return float(np.clip(angle, joint.lower + 0.03, joint.upper - 0.03))


def _tuck_pose(side: Side) -> dict[str, float]:
    mirror = {"shoulder_roll": -1.0, "arm_yaw": -1.0, "wrist_roll": -1.0} if side == "right" else {}
    return {f"{side}_{name}": angle * mirror.get(name, 1.0) for name, angle in TUCK.items()}


def _torso_sag_safe(side: Side, pose: Mapping[str, float], tuck: Mapping[str, float]) -> bool:
    """Whether `pose` keeps torso/head clearance and a clear transit to `tuck` even under live gravity sag
    (0.06 rad inward on shoulder_roll and 0.04 rad downward on elbow; NEON-R8-2)."""
    mirror = 1.0 if side == "left" else -1.0
    sr_name = f"{side}_shoulder_roll"
    eb_name = f"{side}_elbow"
    if kinematics.arm_in_torso(side, pose, kinematics.GRIP_OFFSET):
        return False
    for d_sr, d_eb in ((-0.06 * mirror, 0.0), (-0.06 * mirror, 0.04)):
        sagged = dict(pose)
        sagged[sr_name] = _clamp_joint(sr_name, pose[sr_name] + d_sr)
        if eb_name in sagged and d_eb:
            sagged[eb_name] = _clamp_joint(eb_name, pose[eb_name] + d_eb)
        if kinematics.arm_in_torso(side, sagged, kinematics.GRIP_OFFSET) or not kinematics.transit_clear(
            side, sagged, tuck, kinematics.GRIP_OFFSET
        ):
            return False
    return True


def _unknown_height(target: np.ndarray) -> float:
    """Conservative upper bound on the height of an unknown-height object standing on a locked 0.50-0.60 m work table
    whose middle is at `target[2]` (base frame): `2 * (z_world - 0.50)` clamped to `[0.08, MAX_HEIGHT]`, failing closed
    to `MAX_HEIGHT` whenever `z_world < 0.50` or non-finite (OPUS-R9-2, OPUS-R10-1)."""
    z_world = DIMENSIONS.working_height + float(target[2])
    if not math.isfinite(z_world) or z_world < 0.50:
        return MAX_HEIGHT
    return float(np.clip(2.0 * (z_world - 0.50), 0.08, MAX_HEIGHT))


def _min_upright_cos(
    width: float,
    height: float | None,
    *,
    placing: bool = False,
) -> float:
    """Minimum upright cosine (`_object_up(side, pose, held_up)[2]`) on grasp/down poses.

    When placing (`placing=True`), bounds release tilt across ALL aspect ratios strictly inside the static tipping
    half-angle `cone_deg = degrees(atan(eff_w / eff_h))`: `<= min(45.57, 0.80 * cone_deg)` deg (so slender objects
    stay inside `0.80 * cone_deg <= 17.4 deg` and shorter `1 < h/w <= 2.5` objects cannot be released past their
    tipping cone either; identical for known and unknown heights, failing closed to `MAX_HEIGHT` when `height is None`).
    For grasping (`placing=False`), returns `0.70` for `eff_h <= 2.5 * eff_w` and bounds slender hand tilt to
    `max(19.5, min(31.0, 31.0 - max(0.0, eff_h - 0.175) * 280.0))` deg (NEON-R9-3, NEON-R10-1, OPUS-R10-8, OPUS-R11-2,
    OPUS-R11-3, OPUS-R11-4, CARBON-R11-2, NEON-R11-2, OPUS-R12-2, OPUS-R13-3)."""
    eff_w = max(float(width), MIN_WIDTH)
    if height is None:
        if not placing:
            return 0.70
        eff_h = MAX_HEIGHT
    else:
        eff_h = float(height)
    if placing:
        cone_deg = math.degrees(math.atan(eff_w / eff_h))
        return max(0.70, math.cos(math.radians(0.80 * cone_deg)))
    if eff_h <= 2.5 * eff_w:
        return 0.70
    max_deg = max(19.5, min(31.0, 31.0 - max(0.0, eff_h - 0.175) * 280.0))
    return math.cos(math.radians(max_deg))


def _leg_clears_torso(
    side: Side,
    src: Mapping[str, float],
    dest: Mapping[str, float],
    leg_grip: np.ndarray,
    *,
    allow_exit_src: bool = False,
) -> bool:
    """Whether linear joint motion `src -> dest` stays clear of torso/head, or (when `allow_exit_src=True` and
    `src` is marginally grazed into `TORSO` 2 cm padding under gravity lag) exits `arm_in_torso` by its midpoint
    and stays clear from midpoint to `dest` (OPUS-R10-2)."""
    if kinematics.arm_in_torso(side, dest, leg_grip):
        return False
    if not kinematics.path_in_torso(side, src, dest, leg_grip):
        return True
    if not allow_exit_src or not kinematics.arm_in_torso(side, src, leg_grip):
        return False
    if max(abs(dest[k] - src[k]) for k in dest if k in src) > 0.5:
        return False
    mid = {k: 0.5 * (src[k] + dest[k]) for k in dest if k in src}
    return not kinematics.arm_in_torso(side, mid, leg_grip) and not kinematics.path_in_torso(side, mid, dest, leg_grip)


def _plan_retract_empty(
    side: Side,
    current: Mapping[str, float],
    spot: np.ndarray,
    grip: np.ndarray,
    *,
    min_clear: float = CLEAR,
    width: float | None = None,
    height: float | None = None,
    extra_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[bool, list[tuple[dict[str, float], float]] | None, dict[str, float] | None]:
    """Plan a collision-free, live-sag-safe retraction of an empty open hand from `current` around `(spot, width,
    height)` (plus any opposite-arm parked obstacles/arms) to `_tuck_pose(side)`. Unknown `width`/`height` fail
    closed to `(MAX_WIDTH, MAX_HEIGHT)`.

    Returns `(can_tuck, chosen_steps, retract_via)` where `can_tuck` is True iff a full collision-free,
    `_torso_sag_safe` fold to tuck exists (NEON-R8-2, OPUS-R8-1, CARBON-R8-3, OPUS-R9-2, OPUS-R9-4, NEON-R12-1)."""
    tuck = _tuck_pose(side)
    cur_tf = kinematics._arm_poses(side, current)[1]
    cur_pt = (cur_tf @ grip)[:3]
    cur_z = float(cur_pt[2])
    mirror = 1.0 if side == "left" else -1.0
    sr_name = f"{side}_shoulder_roll"
    eff_w = MAX_WIDTH if width is None else float(width)
    eff_h = MAX_HEIGHT if height is None else float(height)
    tall_clear = max(CLEAR, min_clear, eff_h / 2.0 + 0.03)
    candidates = (tall_clear, tall_clear + 0.03, tall_clear + RAISE, CLEAR, 0.10, APPROACH, LIFT)
    rises: list[float] = []
    for rise in candidates:
        if not any(abs(rise - seen) < 1e-6 for seen in rises):
            rises.append(rise)

    z_table = float(spot[2]) - eff_h / 2.0 if height is not None else _pose_floor_z(side, current) - 0.005
    up_vec = np.array([0.0, 0.0, 1.0])
    out_dir = np.array([0.0, mirror, 0.0])
    # Prefer symmetric open-jaw centering (`aim(MAX_WIDTH)`) for maximum jaw clearance on narrow/square objects,
    # falling back to `aim(eff_w)` near the torso boundary (e.g. close-in tall placements, OPUS-R10-2).
    aim_wide = kinematics.aim(max(eff_w, MAX_WIDTH))
    aim_obj = kinematics.aim(eff_w)
    aim_grips = (aim_wide,) if float(np.linalg.norm(aim_wide[:3] - aim_obj[:3])) < 1e-4 else (aim_wide, aim_obj)

    def _extra_leg_ok(src: Mapping[str, float], dst: Mapping[str, float], leg_grip: np.ndarray) -> bool:
        if any(
            _path_hits_object(side, src, dst, obs_spot, obs_w, obs_h, leg_grip, r_pad=0.008, z_pad=0.008)
            for obs_spot, obs_w, obs_h in extra_obstacles
        ):
            return False
        return not _path_hits_arm(side, src, dst, other_arm_pts)

    def _extra_transit_ok(src: Mapping[str, float], dst: Mapping[str, float], leg_grip: np.ndarray) -> bool:
        if any(
            _transit_hits_object(side, src, dst, obs_spot, obs_w, obs_h, leg_grip)
            for obs_spot, obs_w, obs_h in extra_obstacles
        ):
            return False
        return not _transit_hits_arm(side, src, dst, leg_grip, other_arm_pts)

    def _leg_clear(
        src: Mapping[str, float],
        dest: dict[str, float],
        leg_grip: np.ndarray,
        *,
        jaw_start_alpha: float = 0.0,
        allow_exit_src: bool = False,
    ) -> bool:
        if not _leg_clears_torso(side, src, dest, leg_grip, allow_exit_src=allow_exit_src):
            return False
        if not _extra_leg_ok(src, dest, leg_grip):
            return False
        sh_full, _ = _path_object_clearance(side, src, dest, spot, eff_w, eff_h, start_alpha=0.0)
        if sh_full < 0.004:
            return False
        _, jaw_after = _path_object_clearance(side, src, dest, spot, eff_w, eff_h, start_alpha=jaw_start_alpha)
        if jaw_after < 0.001:
            return False
        return _path_clears_table(side, src, dest, z_table, margin=0.003)

    def _direct_fold_ok(pose: Mapping[str, float]) -> bool:
        return (
            kinematics.transit_clear(side, pose, tuck, kinematics.GRIP_OFFSET)
            and not _transit_hits_object(side, pose, tuck, spot, eff_w, eff_h, kinematics.GRIP_OFFSET)
            and _extra_transit_ok(pose, tuck, kinematics.GRIP_OFFSET)
        )

    def _rollout_step(pose: Mapping[str, float]) -> dict[str, float] | None:
        out_cand = dict(pose) | {sr_name: _clamp_joint(sr_name, pose[sr_name] + 0.30 * mirror)}
        if (
            not kinematics.arm_in_torso(side, out_cand, kinematics.GRIP_OFFSET)
            and not kinematics.path_in_torso(side, pose, out_cand, kinematics.GRIP_OFFSET)
            and not _path_hits_object(side, pose, out_cand, spot, eff_w, eff_h, kinematics.GRIP_OFFSET)
            and _extra_leg_ok(pose, out_cand, kinematics.GRIP_OFFSET)
            and _direct_fold_ok(out_cand)
            and _torso_sag_safe(side, out_cand, tuck)
        ):
            return out_cand
        return None

    escape_steps: list[tuple[dict[str, float], float]] | None = None
    fallback_steps: list[tuple[dict[str, float], float]] | None = None
    fallback_via: dict[str, float] | None = None
    safe_park: list[tuple[dict[str, float], float]] | None = None

    # If the arm is already completely clear of the object and torso-sag-safe (e.g. after backing away with walk_to),
    # fold directly to tuck without reaching back out toward `spot` (OPUS-R8-1, CARBON-R8-3).
    cur_dict = dict(current)
    if _direct_fold_ok(cur_dict) and _torso_sag_safe(side, cur_dict, tuck):
        return True, None, None

    # Strategy 1: Clean vertical rise over shorter objects when full arm geoms stay >= 4 mm clear of the bottle.
    sh_pos = kinematics.shoulder(side)
    for rise in rises:
        if eff_h > 0.16 and rise < eff_h / 2.0 + 0.01:
            continue
        target = np.array([float(cur_pt[0]), float(cur_pt[1]), float(spot[2]) + rise])
        if float(target[2]) <= cur_z + 0.005 or float(np.linalg.norm(target - sh_pos)) > 0.44:
            continue
        up = _reach_clear(side, target, current, grip, max_axis_z=0.35)
        if up is None or not _leg_clear(current, up, grip, jaw_start_alpha=0.08, allow_exit_src=True):
            continue
        steps = [(up, 1.5)]
        if safe_park is None:
            safe_park = steps
        if _direct_fold_ok(up) and _torso_sag_safe(side, up, tuck):
            escape_steps = steps
            break
        out_up = _rollout_step(up)
        if out_up is not None:
            escape_steps = [*steps, (out_up, 1.0)]
            break
        if (
            fallback_steps is None
            and _torso_sag_safe(side, up, tuck)
            and kinematics.transit_clear(side, up, tuck, kinematics.GRIP_OFFSET)
        ):
            via = _retract_waypoint(
                side,
                up,
                tuck,
                spot,
                eff_w,
                eff_h,
                kinematics.GRIP_OFFSET,
                extra_obstacles=extra_obstacles,
                other_arm_pts=other_arm_pts,
            )
            if via is not None and _torso_sag_safe(side, via, tuck):
                fallback_steps = steps
                fallback_via = via

    # Strategy 2: Center open jaws at the object's XY (only when starting wrapped tightly around `spot` with a narrower
    # post-place `held` grip) and slide straight back along `-hand_axis_xy`. When already at `aim(eff_w)`, fold the
    # wider `aim(MAX_WIDTH)` target directly into the single escape leg `current -> cand` (OPUS-R11-1, CARBON-R11-1,
    # NEON-R11-1).
    if escape_steps is None:
        center_pt = np.array([float(spot[0]), float(spot[1]), float(cur_pt[2])])
        cur_xy_dist = math.hypot(float(cur_pt[0] - spot[0]), float(cur_pt[1] - spot[1]))
        for aim_grip in aim_grips:
            need_center = (
                float(grip[0]) < float(aim_obj[0]) - 1e-4
                and cur_xy_dist <= 0.03
                and float(np.linalg.norm(grip[:3] - aim_grip[:3])) > 1e-4
            )
            center: Mapping[str, float] | None = current
            prefix: list[tuple[dict[str, float], float]] = []
            if need_center:
                cand_c = _reach_clear(side, center_pt, current, aim_grip, max_axis_z=0.35)
                if (
                    cand_c is not None
                    and _leg_clears_torso(side, current, cand_c, aim_grip, allow_exit_src=True)
                    and _extra_leg_ok(current, cand_c, aim_grip)
                ):
                    sh_start, jw_start = _path_object_clearance(side, current, current, spot, eff_w, eff_h, steps=1)
                    sh_c, jw_c_full = _path_object_clearance(side, current, cand_c, spot, eff_w, eff_h, start_alpha=0.0)
                    sh_end, jw_c_end = _path_object_clearance(side, cand_c, cand_c, spot, eff_w, eff_h, steps=1)
                    if (
                        sh_c >= min(0.004, sh_start) - 0.0005
                        and sh_end >= 0.004
                        and jw_c_full >= min(0.001, jw_start) - 0.0005
                        and jw_c_end >= 0.001
                        and _path_clears_table(side, current, cand_c, z_table, margin=0.003)
                    ):
                        center = cand_c
                        prefix = [(cand_c, 0.5)]
                    else:
                        center = None
                else:
                    center = None

            if center is None:
                continue
            c_tf = kinematics._arm_poses(side, center)[1]
            c_pt = (c_tf @ (grip if center is current else aim_grip))[:3]
            axis = -c_tf[:3, 2]
            back_xy = -np.array([axis[0], axis[1], 0.0])
            back_norm = float(np.linalg.norm(back_xy))
            back_dir = back_xy / back_norm if back_norm > 1e-6 else np.array([-1.0, 0.0, 0.0])
            for lat in (0.0, 0.04, 0.08):
                for dz in (0.0, 0.04):
                    for dist in (0.10, 0.08, 0.12, 0.07, 0.06, 0.14):
                        p_back = c_pt + dist * back_dir + lat * out_dir + dz * up_vec
                        cand = _reach_clear(side, p_back, center, aim_grip, max_axis_z=0.35)
                        if cand is None or not _leg_clear(
                            center, cand, aim_grip, jaw_start_alpha=0.0, allow_exit_src=(center is current)
                        ):
                            continue
                        if _path_hits_object(side, cand, cand, spot, eff_w, eff_h, aim_grip, r_pad=0.004, z_pad=0.004):
                            continue
                        steps = [*prefix, (cand, 1.5)]
                        if safe_park is None:
                            safe_park = steps
                        if _direct_fold_ok(cand) and _torso_sag_safe(side, cand, tuck):
                            escape_steps = steps
                            break
                        out_cand = _rollout_step(cand)
                        if out_cand is not None:
                            escape_steps = [*steps, (out_cand, 1.0)]
                            break
                        if (
                            fallback_steps is None
                            and _torso_sag_safe(side, cand, tuck)
                            and kinematics.transit_clear(side, cand, tuck, kinematics.GRIP_OFFSET)
                        ):
                            via = _retract_waypoint(
                                side,
                                cand,
                                tuck,
                                spot,
                                eff_w,
                                eff_h,
                                kinematics.GRIP_OFFSET,
                                cartesian=False,
                                extra_obstacles=extra_obstacles,
                                other_arm_pts=other_arm_pts,
                            )
                            if via is not None and _torso_sag_safe(side, via, tuck):
                                fallback_steps = steps
                                fallback_via = via
                    if escape_steps is not None:
                        break
                if escape_steps is not None:
                    break
            if escape_steps is not None:
                break

    if escape_steps is not None:
        return True, escape_steps, None
    if fallback_steps is not None and fallback_via is not None:
        return True, fallback_steps, fallback_via

    end_pose = safe_park[-1][0] if safe_park is not None else current
    if _direct_fold_ok(end_pose) and _torso_sag_safe(side, end_pose, tuck):
        return True, safe_park, None
    out_end = _rollout_step(end_pose)
    if out_end is not None:
        return True, [*(safe_park or []), (out_end, 1.0)], None
    via = _retract_waypoint(
        side,
        end_pose,
        tuck,
        spot,
        eff_w,
        eff_h,
        kinematics.GRIP_OFFSET,
        extra_obstacles=extra_obstacles,
        other_arm_pts=other_arm_pts,
    )
    if via is not None and _torso_sag_safe(side, end_pose, tuck) and _torso_sag_safe(side, via, tuck):
        return True, safe_park, via
    return False, safe_park, None


def grasp_plan(
    side: Side,
    target: np.ndarray,
    width: float,
    start: dict[str, float],
    height: float | None = None,
    *,
    avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm: Mapping[str, float] | None = None,
) -> list[dict[str, float]] | None:
    """High/staging over or behind the object, pre-grasp (`above`), around it (`grasp`), and lifted (`lifted`).

    Coming down from above keeps the hand clear of the table edge and nearby objects whenever the full hand
    housing (`hand_g0`), forearm (`forearm_g0`), upper arm, and open jaws clear the object cylinder. Unknown `height`
    bounds uprightness and approach clearance from `_unknown_height(target)` up to `MAX_HEIGHT` (0.50 m); when a
    top-down approach would strike the upper half of a tall object or exceed shoulder reach, plans a collision-free
    horizontal back-in approach along `-hand_axis` and verifies every leg (`tuck -> high -> above -> grasp -> lifted
    -> carry`) against the full 3D arm geometry, object cylinder, any opposite-arm parked obstacle/arm, tabletop,
    torso, uprightness, and standstill torque limits (OPUS-R6-2, OPUS-R6-3, NEON-R6-3, OPUS-R7-1, NEON-R8-6,
    CARBON-R8-4, OPUS-R9-2, NEON-R9-3, OPUS-R11-3, CARBON-R11-5)."""
    grip = kinematics.aim(width)
    wrist = f"{side}_wrist_roll"
    up = np.array([0.0, 0.0, 1.0])
    eff_h = _unknown_height(target) if height is None else float(height)
    min_g_cos = _min_upright_cos(width, eff_h, placing=False)
    z_table = None if height is None else float(target[2]) - float(height) / 2.0
    other_side: Side = "right" if side == "left" else "left"
    other_arm_pts = _static_arm_geoms(other_side, other_arm) if other_arm is not None else None
    if other_arm is not None and other_arm_pts is None:
        return None

    def _extra_leg_ok(
        src: Mapping[str, float],
        dst: Mapping[str, float],
        leg_grip: np.ndarray,
        *,
        held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
    ) -> bool:
        if any(
            _path_hits_object(
                side, src, dst, obs_spot, obs_w, obs_h, leg_grip, r_pad=0.008, z_pad=0.008, held_cyl=held_cyl
            )
            for obs_spot, obs_w, obs_h in avoid_obstacles
        ):
            return False
        return not _path_hits_arm(side, src, dst, other_arm_pts, held_cyl=held_cyl)

    def _extra_transit_ok(
        src: Mapping[str, float],
        dst: Mapping[str, float],
        leg_grip: np.ndarray,
        *,
        held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] | None = None,
    ) -> bool:
        if any(
            _transit_hits_object(side, src, dst, obs_spot, obs_w, obs_h, leg_grip, held_cyl=held_cyl)
            for obs_spot, obs_w, obs_h in avoid_obstacles
        ):
            return False
        return not _transit_hits_arm(side, src, dst, leg_grip, other_arm_pts, held_cyl=held_cyl)

    def _grasp_ok(cand: dict[str, float] | None) -> bool:
        if cand is None or kinematics.arm_in_torso(side, cand, grip):
            return False
        if not _arm_torque_ok(side, cand, held=False):
            return False
        if float(_hand_up(side, cand)[2]) < min_g_cos:
            return False
        g_shell, g_jaw = _path_object_clearance(side, cand, cand, target, width, eff_h, steps=1)
        if g_shell < 0.003 or g_jaw < 0.0015:
            return False
        if z_table is not None and not _path_clears_table(side, cand, cand, z_table, margin=0.003, steps=1):
            return False
        if not _extra_leg_ok(cand, cand, grip):
            return False
        return True

    tuck = carry_pose(side)
    from_below = bool(kinematics.grip_point(side, start)[2] < target[2])
    avoid = (target, width, eff_h)
    if from_below and not tuck_from_below_clear(
        side,
        start,
        grip,
        avoid=avoid,
        extra_obstacles=avoid_obstacles,
        other_arm_pts=other_arm_pts,
    ):
        return None
    held_grip = kinematics.held(width)
    detour_tuck = carry_pose(side, start.get(wrist, TUCK["wrist_roll"]))
    tall_known = height is not None and height > 2.5 * width
    tall_upright = eff_h > 2.5 * width
    lift_min_cos = 0.85 if tall_known else 0.70

    def _iter_grasp_candidates():
        low_seed = _elbow_down_seed(side)
        seen: list[dict[str, float]] = []

        def _is_dup(cand: dict[str, float]) -> bool:
            return any(max(abs(cand[k] - prev[k]) for k in prev) < 0.03 for prev in seen)

        if not tall_upright:
            for solve_fn in (
                lambda: reach(side, target, start, grip),
                lambda: _reach_level(side, target, start, grip),
                lambda: _reach_level(side, target, low_seed, grip),
                lambda: _solve_level_jaws(side, target, start, None, grip),
                lambda: _solve_level_jaws(side, target, low_seed, None, grip),
            ):
                c = solve_fn()
                if _grasp_ok(c) and not _is_dup(c):  # type: ignore[arg-type]
                    seen.append(c)  # type: ignore[arg-type]
                    yield c
            return

        # Slender object (known or unknown height; NEON-R9-3, OPUS-R11-3): try level-hand first; if already in the top
        # uprightness bucket (>= 0.9975), yield lazily before running the remaining solvers, then fall back to
        # upright-sorted deduplicated candidates.
        first = _reach_level(side, target, start, grip)
        rest_cands: list[dict[str, float]] = []
        if _grasp_ok(first):
            assert first is not None
            if float(_hand_up(side, first)[2]) >= 0.9975:
                seen.append(first)
                yield first
            else:
                seen.append(first)
                rest_cands.append(first)
        for c in (
            _reach_level(side, target, low_seed, grip),
            reach(side, target, start, grip),
            _solve_level_jaws(side, target, start, None, grip),
            _solve_level_jaws(side, target, low_seed, None, grip),
        ):
            if _grasp_ok(c) and not _is_dup(c):  # type: ignore[arg-type]
                seen.append(c)  # type: ignore[arg-type]
                rest_cands.append(c)  # type: ignore[arg-type]
        for _, cand in sorted(
            enumerate(rest_cands),
            key=lambda item: (-round(float(_hand_up(side, item[1])[2]) / 0.005), item[0]),
        ):
            yield cand

    def _entry_ok(high_pose: dict[str, float]) -> bool:
        if from_below:
            return _approach_clear(
                side,
                tuck,
                high_pose,
                target,
                width,
                eff_h,
                grip,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        return _approach_clear(
            side,
            start,
            high_pose,
            target,
            width,
            eff_h,
            grip,
            extra_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        ) or (
            kinematics.transit_clear(side, start, detour_tuck, grip)
            and not _transit_hits_object(side, start, detour_tuck, target, width, eff_h, grip)
            and _extra_transit_ok(start, detour_tuck, grip)
            and _approach_clear(
                side,
                detour_tuck,
                high_pose,
                target,
                width,
                eff_h,
                grip,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        )

    for grasp in _iter_grasp_candidates():
        g_hand = kinematics._arm_poses(side, grasp)[1]
        g_up = g_hand[:3, :3].T @ up
        g_up_n = float(np.linalg.norm(g_up))
        grasp_up = g_up / g_up_n if g_up_n > 1e-9 else None
        held_cyl = (held_grip, width, eff_h, grasp_up)
        lifted = _reach_safe(
            side,
            target + LIFT * up,
            grasp,
            grip,
            held_torque=True,
            ref=grasp,
            max_axis_z=0.45,
            min_up_cos=lift_min_cos,
            allow_upward=True,
        )
        if lifted is None or kinematics.path_in_torso(side, grasp, lifted, grip):
            continue
        if not _extra_leg_ok(grasp, lifted, grip, held_cyl=held_cyl):
            continue
        if not _path_upright_ok(
            side,
            grasp,
            lifted,
            min_up_z=0.82 if height is not None and height > 2.5 * width else 0.68,
            held_up=grasp_up,
        ):
            continue
        carry = _carry_pose_for_held(side, lifted[wrist], width, eff_h, held_up=grasp_up)
        if carry is None or not _arm_torque_ok(side, carry, held=True):
            continue
        grip_floor, bot_floor = _fold_table_floors(
            side, lifted, held_grip, eff_h, width=width, held_up=grasp_up
        )
        fold_ok = (
            (
                _held_transit_clears_table(
                    side, lifted, carry, held_grip, width, eff_h, grip_floor, bot_floor, held_up=grasp_up
                )
                and _extra_transit_ok(lifted, carry, held_grip, held_cyl=held_cyl)
            )
            or _fold_lift_pose(
                side,
                lifted,
                carry,
                held_grip,
                width,
                eff_h,
                held_up=grasp_up,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
            is not None
        )
        if not fold_ok:
            continue

        z_tbl_check = z_table if z_table is not None else _pose_floor_z(side, grasp) - 0.005

        # Strategy 1: Top-down vertical descent verified against full 3D arm geoms (hand_g0, forearm_g0, upper_arm_g0,
        # open jaws), tabletop clearance, and standstill torque limits (OPUS-R7-1, CARBON-R8-4, OPUS-R9-2).
        sh_pos = kinematics.shoulder(side)
        base_above = max(APPROACH, eff_h / 2.0 + 0.03)
        for above_dz in (base_above, base_above + 0.025, base_above + 0.055):
            above_target = target + above_dz * up
            if float(np.linalg.norm(above_target - sh_pos)) > 0.44 or float(above_target[2]) > 0.46:
                continue
            above = _reach_safe(
                side, above_target, grasp, grip, held_torque=False, ref=grasp, max_axis_z=0.55, allow_upward=True
            )
            if above is None:
                continue
            if kinematics.path_in_torso(side, above, grasp, grip):
                continue
            if not _extra_leg_ok(above, grasp, grip):
                continue
            sh_ag, jaw_ag = _path_object_clearance(side, above, grasp, target, width, eff_h)
            if sh_ag < 0.003 or jaw_ag < 0.0015 or not _path_clears_table(side, above, grasp, z_tbl_check, margin=0.003):
                continue
            for high_dz in (max(APPROACH + RAISE, above_dz + RAISE), max(APPROACH + RAISE, above_dz + 0.03), above_dz):
                cand_high = (
                    above
                    if high_dz == above_dz
                    else _reach_safe(
                        side,
                        target + high_dz * up,
                        above,
                        grip,
                        held_torque=False,
                        ref=above,
                        max_axis_z=0.65,
                        allow_upward=True,
                    )
                )
                if cand_high is None:
                    continue
                if kinematics.path_in_torso(side, cand_high, above, grip):
                    continue
                if not _extra_leg_ok(cand_high, above, grip):
                    continue
                sh_ha, jaw_ha = _path_object_clearance(side, cand_high, above, target, width, eff_h)
                if sh_ha < 0.003 or jaw_ha < 0.0015:
                    continue
                if _entry_ok(cand_high):
                    return [cand_high, above, grasp, lifted]

        # Strategy 2: Back-in approach along the 3D jaw axis `-hand_axis` and horizontal `-hand_axis_xy` when top-down
        # would dip `hand_g0` into a tall object or exceed shoulder reach. When `height` is omitted (unknown cross-
        # section: could be a slightly yawed square box), widen the effective clearance envelope by 12% (`width * 1.12`)
        # so 5 cm square boxes never clip open jaw corners on horizontal entry while 4 cm targets remain reachable
        # (OPUS-R7-1, CARBON-R8-4, OPUS-R9-2, OPUS-R10-1).
        s2_w = width * 1.12 if height is None else width
        ax = kinematics.hand_axis(side, grasp)
        ax_norm = float(np.linalg.norm(ax))
        back_3d = -ax / ax_norm if ax_norm > 1e-6 else np.array([-1.0, 0.0, 0.0])
        back_xy = -np.array([ax[0], ax[1], 0.0])
        back_norm = float(np.linalg.norm(back_xy))
        back_dir = back_xy / back_norm if back_norm > 1e-6 else np.array([-1.0, 0.0, 0.0])
        for dist in (0.10, 0.12, 0.08, 0.07, 0.06, 0.14):
            above_positions = (
                (
                    target + dist * back_3d,
                    target + dist * back_dir,
                    target + dist * back_dir + 0.02 * up,
                    target + dist * back_dir + 0.04 * up,
                )
                if ax[2] < -0.10
                else (
                    target + dist * back_dir,
                    target + dist * back_dir + 0.02 * up,
                    target + dist * back_dir + 0.04 * up,
                )
            )
            for above_pos in above_positions:
                above = _reach_safe(
                    side, above_pos, grasp, grip, held_torque=False, ref=grasp, max_axis_z=0.35, allow_upward=True
                )
                if above is None:
                    continue
                if kinematics.arm_in_torso(side, above, grip) or kinematics.path_in_torso(side, above, grasp, grip):
                    continue
                if not _extra_leg_ok(above, grasp, grip):
                    continue
                if _path_hits_object(side, above, above, target, s2_w, eff_h, grip, r_pad=0.004, z_pad=0.004):
                    continue
                sh_ag, jaw_ag = _path_object_clearance(side, above, grasp, target, s2_w, eff_h)
                if sh_ag < 0.004 or jaw_ag < 0.0015 or not _path_clears_table(side, above, grasp, z_tbl_check, margin=0.004):
                    continue
                for high_pos in (above_pos + 0.04 * up, above_pos + 0.03 * back_dir, above_pos):
                    cand_high = (
                        above
                        if high_pos is above_pos
                        else _reach_safe(
                            side,
                            high_pos,
                            above,
                            grip,
                            held_torque=False,
                            ref=above,
                            max_axis_z=0.45,
                            allow_upward=True,
                        )
                    )
                    if cand_high is None:
                        continue
                    if kinematics.arm_in_torso(side, cand_high, grip) or kinematics.path_in_torso(side, cand_high, above, grip):
                        continue
                    if not _extra_leg_ok(cand_high, above, grip):
                        continue
                    if _path_hits_object(side, cand_high, above, target, s2_w, eff_h, grip, r_pad=0.004, z_pad=0.004):
                        continue
                    if not _path_clears_table(side, cand_high, above, z_tbl_check, margin=0.004):
                        continue
                    if _entry_ok(cand_high):
                        return [cand_high, above, grasp, lifted]
    return None


def _transit_upright_ok(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray,
    *,
    min_up_z: float = 0.85,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether `_transit_arm(side, end, grip)` from `start` (direct or via `clear_waypoint`) keeps the held object
    upright above `min_up_z` along every leg (NEON-R8-4, CARBON-R8-1, OPUS-R11-2)."""
    if not kinematics.path_in_torso(side, start, end, grip):
        return _path_upright_ok(side, start, end, min_up_z=min_up_z, held_up=held_up)
    via = kinematics.clear_waypoint(side, start, end, grip)
    return (
        via is not None
        and _path_upright_ok(side, start, via, min_up_z=min_up_z, held_up=held_up)
        and _path_upright_ok(side, via, end, min_up_z=min_up_z, held_up=held_up)
    )


def _sag_unstick_pose(
    side: Side, start: Mapping[str, float], grip: np.ndarray
) -> dict[str, float] | None:
    """When a live arm holding a payload sags marginally into `arm_in_torso` padding (e.g. 0.02-0.05 rad after a
    close-in pick), return a small shoulder-roll/pitch recovery step that exits `arm_in_torso`, or None if `start`
    is already clear or deeply buried. Callers holding a known-height object over a table must gate the step with
    `_safe_sag_unstick_pose` so the held object's lowest point never dips into the tabletop (OPUS-R10-3)."""
    if not kinematics.arm_in_torso(side, start, grip):
        return None
    mirror = 1.0 if side == "left" else -1.0
    sr_name = f"{side}_shoulder_roll"
    sp_name = f"{side}_shoulder_pitch"
    if sr_name not in start or sp_name not in start:
        return None
    for d_sr in (0.06, 0.12, 0.20):
        for d_sp in (0.0, -0.04, -0.08):
            cand = dict(start) | {
                sr_name: _clamp_joint(sr_name, start[sr_name] + d_sr * mirror),
                sp_name: _clamp_joint(sp_name, start[sp_name] + d_sp),
            }
            if kinematics.arm_in_torso(side, cand, grip):
                continue
            mid = {k: 0.5 * (start[k] + cand[k]) for k in cand}
            if not kinematics.path_in_torso(side, mid, cand, grip):
                return cand
    return None


def _safe_sag_unstick_pose(
    side: Side,
    start: Mapping[str, float],
    grip: np.ndarray,
    width: float,
    height: float | None,
    *,
    z_table: float | None = None,
    held_up: np.ndarray | None = None,
) -> dict[str, float] | None:
    """Table-dip-gated wrapper around `_sag_unstick_pose` shared by `_place_entry_route`, `place()`,
    `_fold_held_arms()`, and `_stow_empty_side()` so the executor never commands a table-dipping sag-recovery step
    (OPUS-R10-3, NEON-R11-6, CARBON-R12-1)."""
    unstuck = _sag_unstick_pose(side, start, grip)
    if unstuck is None:
        return None
    if height is None:
        if z_table is not None and not _path_clears_table(side, start, unstuck, z_table, margin=0.003):
            return None
        return unstuck
    if z_table is not None:
        grip_floor, bot_floor = z_table + 0.003, z_table + 0.005
    else:
        grip_floor, bot_floor = _fold_table_floors(side, start, grip, height, width=width, held_up=held_up)
    if not _held_no_table_dip(side, start, unstuck, grip, width, height, grip_floor, bot_floor, held_up=held_up):
        return None
    return unstuck


def _place_entry_route(
    side: Side,
    start: Mapping[str, float],
    above: Mapping[str, float],
    start_carry: dict[str, float],
    held: np.ndarray,
    width: float,
    height: float | None,
    target: np.ndarray,
    *,
    held_up: np.ndarray | None = None,
    max_height: float | None = None,
    avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
) -> str | None:
    """Return `'direct'` or `'carry'` for reaching `above` from `start` with a held object, or `None` if neither
    route is torso-, tabletop-, obstacle/arm-, and upright-clear (NEON-R8-4, CARBON-R8-1, CARBON-R11-2, OPUS-R11-2,
    NEON-R12-1, NEON-R12-2, CARBON-R12-2)."""
    wrist = f"{side}_wrist_roll"
    obj_center = target - np.array([0.0, 0.0, DROP])
    eff_h = MAX_HEIGHT if height is None else float(height)
    eff_h_upright = _unknown_height(obj_center) if height is None else float(height)
    if height is None and max_height is not None and math.isfinite(max_height) and max_height > 0.0:
        eff_h_upright = min(eff_h_upright, float(max_height))
    eff_h_table = eff_h_upright
    tall_upright = eff_h_upright > 2.5 * width
    z_table = None if height is None else float(target[2]) - DROP - height / 2.0
    held_cyl = (held, width, eff_h, held_up)

    def _obs_transit_ok(src: Mapping[str, float], dst: Mapping[str, float]) -> bool:
        if any(
            _transit_hits_object(side, src, dst, sp, ow, oh, held, held_cyl=held_cyl)
            for sp, ow, oh in avoid_obstacles
        ):
            return False
        return not _transit_hits_arm(side, src, dst, held, other_arm_pts, held_cyl=held_cyl)

    unstuck = _safe_sag_unstick_pose(side, start, held, width, eff_h_table, z_table=z_table, held_up=held_up)
    if unstuck is not None and (avoid_obstacles or other_arm_pts is not None):
        if any(
            _path_hits_object(side, start, unstuck, sp, ow, oh, held, r_pad=0.008, z_pad=0.008, held_cyl=held_cyl)
            for sp, ow, oh in avoid_obstacles
        ) or _path_hits_arm(side, start, unstuck, other_arm_pts, held_cyl=held_cyl):
            unstuck = None
    eff_start: Mapping[str, float] = start if unstuck is None else unstuck
    from_below = bool(kinematics.grip_point(side, eff_start)[2] < target[2])
    start_hanging = _is_hanging_held_pose(side, eff_start, held, width=width, height=eff_h_table, held_up=held_up)

    def _carry_fold_ok() -> bool:
        min_fold_z: float | None = None
        if tall_upright:
            carry_up_z = float(_object_up(side, start_carry, held_up)[2])
            if carry_up_z < 0.70:
                return False
            start_wr = eff_start.get(wrist, start_carry[wrist])
            if start_hanging:
                base_leveled_wr = _level_wrist_for_held(side, carry_pose(side, start_wr), held_up)
                if abs(_wrap(start_wr - base_leveled_wr)) > 1.75:
                    return False
            else:
                start_up_z = float(_object_up(side, eff_start, held_up)[2])
                if start_up_z < 0.70 or abs(_wrap(start_wr - start_carry[wrist])) >= 0.9:
                    return False
                min_fold_z = max(0.70, min(0.85, start_up_z - 0.05, carry_up_z - 0.05))
        if start_hanging:
            return tuck_from_below_clear(
                side,
                eff_start,
                held,
                target=start_carry,
                width=width,
                height=eff_h_table,
                held_up=held_up,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
                held_cyl=held_cyl,
            )
        grip_floor, bot_floor = _fold_table_floors(
            side, eff_start, held, eff_h_table, width=width, held_up=held_up
        )
        if (
            _held_transit_clears_table(
                side, eff_start, start_carry, held, width, eff_h_table, grip_floor, bot_floor, held_up=held_up
            )
            and _obs_transit_ok(eff_start, start_carry)
            and (
                min_fold_z is None
                or _transit_upright_ok(side, eff_start, start_carry, held, min_up_z=min_fold_z, held_up=held_up)
            )
        ):
            return True
        return (
            _fold_lift_pose(
                side,
                eff_start,
                start_carry,
                held,
                width,
                eff_h_table,
                held_up=held_up,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
                min_up_z=min_fold_z,
            )
            is not None
        )

    def _leg_to_above_ok(src: Mapping[str, float]) -> bool:
        if not kinematics.transit_clear(side, src, above, held):
            return False
        if not _obs_transit_ok(src, above):
            return False
        if height is not None:
            z_tbl = float(target[2]) - DROP - height / 2.0
            if not _held_transit_clears_table(
                side, src, above, held, width, height, z_tbl + 0.003, z_tbl + 0.005, held_up=held_up
            ):
                return False
        else:
            above_hand = kinematics._arm_poses(side, above)[1]
            above_grip_floor, _ = _fold_table_floors(side, above, held, eff_h_table, width=width, held_up=held_up)
            _, _, above_lo, _ = _held_cylinder_bounds(above_hand, held, width, eff_h_table, held_up=held_up)
            above_bot_floor = min(float(above_lo[2]) - 0.005, HANGING_FOLD_Z + 0.01)
            if not _held_transit_clears_table(
                side, src, above, held, width, eff_h_table, above_grip_floor, above_bot_floor, held_up=held_up
            ):
                return False
        if tall_upright:
            src_up_z = float(_object_up(side, src, held_up)[2])
            if src_up_z < 0.70:
                return False
            min_z = max(0.70, min(0.85, src_up_z - 0.05))
            if not _transit_upright_ok(side, src, above, held, min_up_z=min_z, held_up=held_up):
                return False
            if abs(_wrap(src.get(wrist, above[wrist]) - above[wrist])) >= 0.9:
                return False
        return True

    if not from_below and _leg_to_above_ok(eff_start):
        return "direct"
    if _carry_fold_ok() and _leg_to_above_ok(start_carry):
        return "carry"
    return None


def _place_carry_pose(
    side: Side,
    start: Mapping[str, float],
    width: float,
    height: float | None,
    *,
    held_up: np.ndarray | None = None,
    tall_upright: bool = False,
    max_height: float | None = None,
) -> dict[str, float] | None:
    """Carry pose for `place_plan()` / `Robot.place()`: delegates to `_carry_pose_for_held` using the conservative
    height bound (`height` when known, else `max_height` / `MAX_HEIGHT`), and enforces uprightness & wrist-inversion
    continuity uniformly for BOTH known and unknown heights whenever `tall_upright` is True: hanging neutral wrists
    re-level cleanly while inverted hanging wrists (`abs(_wrap(start_wr - base_leveled_wr)) > 1.75`) and sideways/
    inverted non-hanging starts (`_object_up[2] < 0.70` or `abs(_wrap(start_wr - pose[wrist])) >= 0.9`) return `None`
    (NEON-R12-2, CARBON-R12-2, OPUS-R13-2, NEON-R13-2, CARBON-R13-2)."""
    wrist = f"{side}_wrist_roll"
    start_wr = start.get(wrist, TUCK["wrist_roll"])
    if height is not None:
        eff_h = float(height)
    elif max_height is not None and math.isfinite(max_height) and max_height > 0.0:
        eff_h = float(max_height)
    else:
        eff_h = MAX_HEIGHT
    pose = _carry_pose_for_held(side, start_wr, width, eff_h, held_up=held_up)
    if pose is None or not tall_upright:
        return pose
    if float(_object_up(side, pose, held_up)[2]) < 0.70:
        return None
    held = kinematics.held(width)
    if _is_hanging_held_pose(side, start, held, width=width, height=eff_h, held_up=held_up):
        base_leveled_wr = _level_wrist_for_held(side, carry_pose(side, start_wr), held_up)
        if abs(_wrap(start_wr - base_leveled_wr)) > 1.75:
            return None
        return pose
    if float(_object_up(side, start, held_up)[2]) < 0.70:
        return None
    if abs(_wrap(start_wr - pose[wrist])) >= 0.9:
        return None
    return pose


def place_plan(
    side: Side,
    target: np.ndarray,
    width: float,
    start: dict[str, float],
    height: float | None = None,
    *,
    held_up: np.ndarray | None = None,
    max_height: float | None = None,
    avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
    other_arm: Mapping[str, float] | None = None,
) -> list[dict[str, float]] | None:
    """Above the spot and down onto it, holding an object `width` wide; `target` is where its centre should go.

    Mirrors `grasp_plan`'s upright continuity, exact in-hand object uprightness (`R_down @ held_up`), tabletop
    clearance, standstill torque limits, `_carry_pose_for_held` detour consistency, opposite-arm parked obstacle/arm
    avoidance, and fail-closed post-release empty-retraction pre-check (using `MAX_HEIGHT` for retraction when
    `height` is None; NEON-R8-4, CARBON-R8-1, CARBON-R8-3, CARBON-R8-4, OPUS-R8-1, OPUS-R9-2, NEON-R9-3, OPUS-R11-2,
    CARBON-R11-2, NEON-R11-2, NEON-R12-1, NEON-R12-2, CARBON-R12-1, CARBON-R12-2, OPUS-R12-2)."""
    held = kinematics.held(width)
    wrist = f"{side}_wrist_roll"
    up = np.array([0.0, 0.0, 1.0])
    obj_center = target - np.array([0.0, 0.0, DROP])
    eff_h = MAX_HEIGHT if height is None else float(height)
    eff_h_upright = _unknown_height(obj_center) if height is None else float(height)
    if height is None and max_height is not None and math.isfinite(max_height) and max_height > 0.0:
        eff_h_upright = min(eff_h_upright, float(max_height))
    min_d_cos = _min_upright_cos(width, eff_h_upright, placing=True)
    z_table = None if height is None else float(target[2]) - DROP - float(height) / 2.0
    other_side: Side = "right" if side == "left" else "left"
    other_arm_pts = _static_arm_geoms(other_side, other_arm) if other_arm is not None else None
    if other_arm is not None and other_arm_pts is None:
        return None
    held_cyl = (held, width, eff_h, held_up)

    def _extra_leg_ok(src: Mapping[str, float], dst: Mapping[str, float]) -> bool:
        if any(
            _path_hits_object(
                side, src, dst, obs_spot, obs_w, obs_h, held, r_pad=0.008, z_pad=0.008, held_cyl=held_cyl
            )
            for obs_spot, obs_w, obs_h in avoid_obstacles
        ):
            return False
        return not _path_hits_arm(side, src, dst, other_arm_pts, held_cyl=held_cyl)

    def _down_ok(cand: dict[str, float] | None) -> bool:
        if cand is None or kinematics.arm_in_torso(side, cand, held):
            return False
        if not _arm_torque_ok(side, cand, held=True):
            return False
        if float(_hand_up(side, cand)[2]) < 0.70:
            return False
        if float(_object_up(side, cand, held_up)[2]) < min_d_cos:
            return False
        if z_table is not None and not _path_clears_table(side, cand, cand, z_table, margin=0.002, steps=1):
            return False
        if not _extra_leg_ok(cand, cand):
            return False
        return True

    tall_upright = eff_h_upright > 2.5 * width
    start_carry = _place_carry_pose(
        side, start, width, height, held_up=held_up, tall_upright=tall_upright, max_height=eff_h_upright
    )
    if start_carry is None or not _arm_torque_ok(side, start_carry, held=True):
        return None
    above_min_cos = 0.85 if tall_upright else 0.70
    retract_clear = max(CLEAR, eff_h / 2.0 + 0.03)

    def _matched_pitch_candidates(low_seed: dict[str, float]) -> list[dict[str, float] | None]:
        if held_up is None or abs(float(held_up[2])) < 0.05:
            return []
        away = target - kinematics.shoulder(side)
        away[2] = 0.0
        level = away / max(float(np.linalg.norm(away)), 1e-6)
        az = float(np.clip(-float(held_up[2]), -0.65, 0.65))
        pointing = math.sqrt(max(0.0, 1.0 - az * az)) * level + az * up
        return [
            _solve_level_jaws(side, target, start, pointing, held),
            _solve_level_jaws(side, target, low_seed, pointing, held),
        ]

    def _iter_down_candidates():
        low_seed = _elbow_down_seed(side)
        seen: list[dict[str, float]] = []

        def _is_dup(cand: dict[str, float]) -> bool:
            return any(max(abs(cand[k] - prev[k]) for k in prev) < 0.03 for prev in seen)

        if not tall_upright:
            for solve_fn in (
                lambda: _reach_level(side, target, start, held),
                lambda: reach(side, target, start, held),
                lambda: _solve_level_jaws(side, target, start, None, held),
                lambda: _reach_level(side, target, low_seed, held),
                lambda: _solve_level_jaws(side, target, low_seed, None, held),
            ):
                c = solve_fn()
                if _down_ok(c) and not _is_dup(c):  # type: ignore[arg-type]
                    seen.append(c)  # type: ignore[arg-type]
                    yield c
            for c in _matched_pitch_candidates(low_seed):
                if _down_ok(c) and not _is_dup(c):  # type: ignore[arg-type]
                    seen.append(c)  # type: ignore[arg-type]
                    yield c
            return

        first = _reach_level(side, target, start, held)
        rest_cands: list[dict[str, float]] = []
        if _down_ok(first):
            assert first is not None
            if float(_object_up(side, first, held_up)[2]) >= 0.9975:
                seen.append(first)
                yield first
            else:
                seen.append(first)
                rest_cands.append(first)
        for c in (
            _reach_level(side, target, low_seed, held),
            reach(side, target, start, held),
            _solve_level_jaws(side, target, start, None, held),
            _solve_level_jaws(side, target, low_seed, None, held),
            *_matched_pitch_candidates(low_seed),
        ):
            if _down_ok(c) and not _is_dup(c):  # type: ignore[arg-type]
                seen.append(c)  # type: ignore[arg-type]
                rest_cands.append(c)  # type: ignore[arg-type]
        for _, cand in sorted(
            enumerate(rest_cands),
            key=lambda item: (-round(float(_object_up(side, item[1], held_up)[2]) / 0.005), item[0]),
        ):
            yield cand

    for down in _iter_down_candidates():
        z_tbl_check = z_table if z_table is not None else _pose_floor_z(side, down) - 0.005
        above: dict[str, float] | None = None
        for above_dz in (LIFT, 0.04):
            cand_a = _reach_safe(
                side,
                target + above_dz * up,
                down,
                held,
                held_torque=True,
                ref=down,
                min_up_cos=0.70 if held_up is not None else above_min_cos,
                allow_upward=True,
            )
            if cand_a is None or kinematics.path_in_torso(side, cand_a, down, held):
                continue
            if not _extra_leg_ok(cand_a, down):
                continue
            if float(_object_up(side, cand_a, held_up)[2]) < above_min_cos:
                continue
            if not _path_upright_ok(side, cand_a, down, min_up_z=above_min_cos, held_up=held_up):
                continue
            if not _path_clears_table(side, cand_a, down, z_tbl_check, margin=0.002):
                continue
            above = cand_a
            break
        if above is None:
            continue

        above_carry = _carry_pose_for_held(side, above[wrist], width, eff_h_upright, held_up=held_up)
        if above_carry is None or not _arm_torque_ok(side, above_carry, held=True):
            continue
        route = _place_entry_route(
            side,
            start,
            above,
            start_carry,
            held,
            width,
            height,
            target,
            held_up=held_up,
            max_height=max_height,
            avoid_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        )
        if route is None or not kinematics.transit_clear(side, above_carry, above, held):
            continue
        can_retract, _, _ = _plan_retract_empty(
            side,
            down,
            obj_center,
            held,
            min_clear=retract_clear,
            width=width,
            height=height,
            extra_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        )
        if not can_retract:
            continue
        # Verify post-release retraction survives realistic tracking/gravity lag (-0.015 rad pitch, -0.004 rad inward
        # roll, -0.015 rad yaw, -0.025 rad elbow) so live lag never traps a planner-approved place in parked
        # (OPUS-R10-2); `_retract_empty(..., planned_start=down)` handles broader runtime deviations up to 0.06 rad.
        mirror = 1.0 if side == "left" else -1.0
        sp_n, sr_n, ay_n, eb_n = (
            f"{side}_shoulder_pitch",
            f"{side}_shoulder_roll",
            f"{side}_arm_yaw",
            f"{side}_elbow",
        )
        pert = dict(down) | {
            sp_n: _clamp_joint(sp_n, down[sp_n] - 0.015),
            sr_n: _clamp_joint(sr_n, down[sr_n] - 0.004 * mirror),
            ay_n: _clamp_joint(ay_n, down[ay_n] - 0.015 * mirror),
            eb_n: _clamp_joint(eb_n, down[eb_n] - 0.025),
        }
        if _plan_retract_empty(
            side,
            pert,
            obj_center,
            held,
            min_clear=retract_clear,
            width=width,
            height=height,
            extra_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        )[0]:
            return [above, down]
    return None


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


def _mask_own_body(
    points: np.ndarray,
    lane: np.ndarray,
    status: Mapping[str, Any],
    servos: Mapping[str, float],
) -> None:
    """Mask depth points in `lane` belonging to the robot's own legs/arms (`SELF_RADIUS`) OR any rigidly held
    3D oriented cylinder `(width, height)` along `hand[:3, 1]` (NEON-R8-1)."""
    joint_angles: dict[str, float] = {}
    for name, joint in (status.get("joints") or {}).items():
        angle = _finite_number(joint.get("angle") if isinstance(joint, dict) else None)
        if angle is None:
            raise CameraUnavailable(f"no finite reading of joint angle '{name}'")
        joint_angles[name] = angle
    if lane.size == 0:
        return
    angles = joint_angles | dict(servos)
    body = _own_body(angles)
    pts = points[lane]
    mine = (np.linalg.norm(pts[:, None, :] - body[None], axis=-1) < SELF_RADIUS).any(axis=1)
    held = status.get("held") or {}
    if held:
        heights = status.get("held_heights") or {}
        for side, raw_w in held.items():
            if side not in ("left", "right"):
                continue
            width = _finite_number(raw_w)
            if width is None or width <= 0.0:
                width = MAX_WIDTH
            height = _finite_number(heights.get(side))
            known_h = height is not None and height > 0.0
            eff_h = height if known_h else MAX_HEIGHT
            s_pad = 0.035 if known_h else 0.03
            r_pad = 0.035 if known_h else 0.03
            hand_tf = kinematics._arm_poses(side, angles)[1]
            centre = (hand_tf @ kinematics.held(width))[:3]
            held_up = _status_held_up(status, side)
            u = hand_tf[:3, 1] if held_up is None else hand_tf[:3, :3] @ held_up
            un = float(np.linalg.norm(u))
            u = u / un if un > 1e-12 else np.array([0.0, 0.0, 1.0])
            d = pts - centre
            s = d @ u
            r_sq = np.maximum(0.0, np.sum(d * d, axis=1) - s * s)
            mine |= (np.abs(s) <= eff_h / 2.0 + s_pad) & (r_sq <= (width / 2.0 + r_pad) ** 2)
    points[lane[mine]] = np.nan


@functools.lru_cache(maxsize=32)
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
    goal: tuple[float, float] | None,
    ahead: float,
    servos: dict[str, float],
    intrinsics: Intrinsics,
    *,
    top_z: float = OVERHEAD_BAND[1],
) -> list[Any]:
    """Where the corners of the lane to `goal`, 0.85 m and `top_z` (default `OVERHEAD_BAND[1]`) above the floor,
    fall in the depth image with the neck at `servos`: LEVEL_CHECK past the toes and where the walk ends."""
    toe = DIMENSIONS.foot_toe
    return [
        base_to_pixel(np.array([x, lane_offset(x, goal) + y, z - DIMENSIONS.working_height]), intrinsics, "depth", servos)
        for x in (toe + LEVEL_CHECK, toe + max(ahead, LEVEL_CHECK))
        for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
        for z in (0.85, top_z)
    ]


def _in_view(pixels: list[Any], intrinsics: Intrinsics) -> bool:
    return all(c is not None and 0 <= c[0] < intrinsics.width and 0 <= c[1] < intrinsics.height for c in pixels)


LEVEL_FIELDS = (39.5, 42.5, 45.5)
"""Degrees: the colour field a D435i unit may have, as LEVEL_CHECK takes it."""


def walk_reach(
    began: float, ended: float, read_at: float, now: float, coast: float = 0.0, gait_forward: float = GAIT_FORWARD
) -> float:
    """How far the legs can move between two phone poses, metres: one read between robot times `began` and `ended`, the
    next between `read_at` and `now`. A pose is taken somewhere in its read, and through a read that hangs the legs walk
    at most the velocity hold the last command started; between reads, at full speed. A whole velocity hold on every
    read let 0.2 m jumps through each 0.1 s tick, and a read's start time taken as its pose's let a 0.6 m jump through
    after a 2 s hang (Neon re-check 2026-12-02, tk1-skills-6 F2). A read that outlasts the hold adds `coast`, metres the
    base goes on after it at full speed, or an honest 1 s stall on wheels read as a 0.24 m jump (tk1-skills-13 F3)."""
    reads = (max(ended - began, 0.0), max(now - read_at, 0.0))
    held = sum(min(read, VELOCITY_HOLD) for read in reads)
    on = coast if max(reads) >= VELOCITY_HOLD else 0.0
    return max(gait_forward, 1.0) * WALK_SPEED * (held + max(read_at - ended, 0.0)) + on


def _neck_chain() -> tuple[Any, ...]:
    by_child = {joint.child: joint for joint in SERVO_JOINTS}
    chain = []
    cur = "head"
    while cur != "base":
        joint = by_child[cur]
        chain.append(joint)
        cur = joint.parent
    chain.reverse()
    return tuple(chain)


_HEAD_CHAIN = _neck_chain()


def _head_transform(pan: float, tilt: float) -> np.ndarray:
    """Exact base->head 4x4 transform for (neck_pan, neck_tilt), avoiding full-body link_transforms in watch_pan()."""
    t = np.eye(4)
    angles = {"neck_pan": pan, "neck_tilt": tilt}
    for joint in _HEAD_CHAIN:
        step = np.eye(4)
        step[:3, :3] = rotation(joint.axis, angles.get(joint.name, 0.0))
        step[:3, 3] = joint.origin
        t = t @ step
    return t


def watch_pan(goal: tuple[float, float]) -> float:
    """The neck pan, radians, for watching the floor at WATCH_TILT on a diagonal walk to `goal`: pans slightly toward
    the slanted lane while keeping BOTH the slanted lane and the straight-ahead lane inside the depth view across all
    LEVEL_FIELDS, pan +- HEAD_TOLERANCE, and tilt in (WATCH_TILT - HEAD_TOLERANCE, WATCH_TILT) (NEON-R1-4). Returns 0
    for straight walks, side steps, or goals too wide to keep both in view across the tolerance box."""
    if goal[0] <= 0.0 or abs(goal[1]) <= SIDE_STEP:
        return 0.0
    toe = DIMENSIONS.foot_toe
    field_near = tuple((f := Intrinsics.from_fov(640, 480, fov), watch_near(f)) for fov in LEVEL_FIELDS)
    pts_by_field = tuple(
        (
            f,
            np.array(
                [
                    [x, lane_offset(x, lane_goal) + y, -DIMENSIONS.working_height]
                    for lane_goal in (goal, (0.0, 0.0))
                    for x in (near, toe + OBSTACLE_DISTANCE)
                    for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
                ],
                dtype=float,
            ),
        )
        for f, near in field_near
    )
    cam_off = camera_offset("depth")
    cp, sp = math.cos(DIMENSIONS.depth_pitch), math.sin(DIMENSIONS.depth_pitch)

    def fits_pan(pan: float) -> bool:
        for p in (pan - HEAD_TOLERANCE, pan + HEAD_TOLERANCE):
            for t in (WATCH_TILT - HEAD_TOLERANCE, WATCH_TILT):
                head = _head_transform(p, t)
                rt = head[:3, :3].T
                h_pos = head[:3, 3]
                for f, pts in pts_by_field:
                    local = (pts - h_pos) @ rt.T - cam_off
                    fwd = cp * local[:, 0] - sp * local[:, 2]
                    if np.any(fwd <= 0.0):
                        return False
                    up = sp * local[:, 0] + cp * local[:, 2]
                    u = f.cx - local[:, 1] / fwd * f.fx
                    v = f.cy - up / fwd * f.fy
                    if np.any((u < 0.0) | (u >= f.width) | (v < 0.0) | (v >= f.height)):
                        return False
        return True

    fits = [float(pan) for pan in np.arange(-0.6, 0.6001, 0.005) if fits_pan(float(pan))]
    return round((min(fits) + max(fits)) / 2.0, 3) if fits else 0.0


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


def _level_frame(down: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit (forward, left, down) axes in the base frame levelled against IMU gravity `down`."""
    g = np.asarray(down if down is not None else (0.0, 0.0, -1.0), dtype=float)
    gn = float(np.linalg.norm(g))
    g = g / gn if gn > 1e-6 else np.array([0.0, 0.0, -1.0])
    fwd = np.array([1.0, 0.0, 0.0]) - g[0] * g
    fn = float(np.linalg.norm(fwd))
    fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0, 0.0])
    left = np.cross(-g, fwd)
    ln = float(np.linalg.norm(left))
    left = left / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0])
    return fwd, left, g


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
    frame (status 'gravity'), so a body leaning in its gait neither reads the floor ahead as an obstacle nor biases
    horizontal distance by pitch. What counts is `band` above the floor, inside the swept width, between `near` and
    `far` along horizontal forward; `ahead` -1 looks behind. The swept width is about the way to `goal` (lane_offset).
    """
    fwd, left_axis, g = _level_frame(down)
    x_fwd = points @ fwd
    x = ahead * x_fwd
    height = DIMENSIONS.working_height - points @ g
    low, high = band
    aside = np.abs((points @ left_axis) - lane_offset(x_fwd, goal))
    inside = (x > near) & (x < far) & (aside < SWEPT_HALF_WIDTH) & (height > low) & (height < high)
    if np.count_nonzero(inside) <= OBSTACLE_PIXELS:
        return None
    return float(np.percentile(x[inside], 2)) - near


def _edge_clusters(
    x_h: np.ndarray, y_h: np.ndarray, mask: np.ndarray, min_pixels: int = OBSTACLE_PIXELS
) -> list[tuple[float, float, float, float, float]]:
    """Connected lateral clusters of points in `mask` across [-SWEPT_HALF_WIDTH, +SWEPT_HALF_WIDTH].

    Returns (span, x_front, x_back, y_lo, y_hi) for each contiguous cluster once total pixels in `mask` exceed
    `min_pixels`, using 1 cm lateral bins bridged across gaps <= 2 cm so small depth holes in a workbench stay one
    surface while separated narrow bottles stay distinct clusters and split obstacles totaling > `min_pixels` across
    a > 3 cm gap are never silently dropped (Audit 2026-12-07, NEON-R1-6, NEON-R2-2).
    """
    xs, ys = x_h[mask], y_h[mask]
    if xs.size <= min_pixels:
        return []
    bin_w = 0.01
    n_bins = max(1, round(2.0 * SWEPT_HALF_WIDTH / bin_w))
    bins = np.clip(np.floor((ys + SWEPT_HALF_WIDTH) / bin_w).astype(int), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    occ = np.flatnonzero(counts >= 5)
    cluster_floor = max(15, min_pixels // 10)
    clusters: list[tuple[float, float, float, float, float]] = []
    if occ.size > 0:
        splits = np.flatnonzero(np.diff(occ) > 3) + 1
        for group in np.split(occ, splits):
            lo_bin, hi_bin = int(group[0]), int(group[-1])
            in_cluster = (bins >= lo_bin) & (bins <= hi_bin)
            if int(np.count_nonzero(in_cluster)) < cluster_floor:
                continue
            cy, cx = ys[in_cluster], xs[in_cluster]
            y_lo, y_hi = float(np.percentile(cy, 2)), float(np.percentile(cy, 98))
            clusters.append(
                (y_hi - y_lo, float(np.percentile(cx, 2)), float(np.percentile(cx, 98)), y_lo, y_hi)
            )
    if not clusters:
        # Total pixels exceeded min_pixels, but fragments were too sparse to cluster individually: fail closed.
        y_lo, y_hi = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
        clusters.append((y_hi - y_lo, float(np.percentile(xs, 2)), float(np.percentile(xs, 98)), y_lo, y_hi))
    return clusters


def _table_support_spans(
    x_h: np.ndarray,
    y_h: np.ndarray,
    z_h: np.ndarray,
    near: float,
    far: float,
    *,
    exclude: np.ndarray | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """(x_front, x_back, y_lo, y_hi, z_top) of wide (>= TABLETOP_MAX_WIDTH) work-table surfaces in
    WORK_HEIGHT..WORK_TOP within `near..far` along x. Bridges narrow depth shadows cast by tabletop bottles across
    co-planar table pieces at matching height and overlapping x (CARBON-3, NEON-R2-3, CARBON-R2-2).

    Estimates each span's surface height from its upper horizontal surface (`median(cz[cz >= pct98 - 0.03])`) rather
    than the whole-cluster median so the table's vertical front face at 1.5 m cannot bias `sz` low (OPUS-R4-2), and
    accepts an optional `exclude` mask so a narrow cluster cannot serve as its own support (OPUS-R4-1)."""
    half_w = SWEPT_HALF_WIDTH + 0.15
    support_mask = (
        (x_h > near)
        & (x_h < far)
        & (np.abs(y_h) < half_w)
        & (z_h > WORK_HEIGHT)
        & (z_h <= WORK_TOP)
    )
    if exclude is not None:
        support_mask = support_mask & ~exclude
    xs, ys, zs = x_h[support_mask], y_h[support_mask], z_h[support_mask]
    if xs.size <= OBSTACLE_PIXELS:
        return []
    bin_w = 0.01
    n_bins = max(1, round(2.0 * half_w / bin_w))
    bins = np.clip(np.floor((ys + half_w) / bin_w).astype(int), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    occ = np.flatnonzero(counts >= 5)
    if occ.size == 0:
        return []
    splits = np.flatnonzero(np.diff(occ) > 3) + 1
    raw: list[tuple[float, float, float, float, float]] = []
    for group in np.split(occ, splits):
        lo_bin, hi_bin = int(group[0]), int(group[-1])
        in_cluster = (bins >= lo_bin) & (bins <= hi_bin)
        if int(np.count_nonzero(in_cluster)) < 30:
            continue
        cx, cy, cz = xs[in_cluster], ys[in_cluster], zs[in_cluster]
        z_hi = float(np.percentile(cz, 98))
        top_zs = cz[cz >= z_hi - 0.03]
        sz = float(np.median(top_zs)) if top_zs.size > 0 else float(np.median(cz))
        raw.append(
            (
                float(np.percentile(cx, 2)),
                float(np.percentile(cx, 98)),
                float(np.percentile(cy, 2)),
                float(np.percentile(cy, 98)),
                sz,
            )
        )
    raw.sort(key=lambda s: s[2])
    merged: list[tuple[float, float, float, float, float]] = []
    for span in raw:
        if (
            merged
            and abs(merged[-1][4] - span[4]) <= 0.03
            and min(merged[-1][1], span[1]) >= max(merged[-1][0], span[0]) - 0.05
            and span[2] - merged[-1][3] <= TABLETOP_MAX_WIDTH + 0.06
        ):
            prev = merged[-1]
            merged[-1] = (
                min(prev[0], span[0]),
                max(prev[1], span[1]),
                prev[2],
                max(prev[3], span[3]),
                0.5 * (prev[4] + span[4]),
            )
        else:
            merged.append(span)
    return [s for s in merged if (s[3] - s[2]) >= TABLETOP_MAX_WIDTH]


def _local_table_front(
    x_h: np.ndarray,
    y_h: np.ndarray,
    z_h: np.ndarray,
    sx_lo: float,
    sx_hi: float,
    sz: float,
    y_lo: float,
    y_hi: float,
    exclude: np.ndarray,
) -> float:
    """Supporting table's front edge `x` measured locally beside `[y_lo, y_hi]` from non-excluded flanking bands,
    linearly interpolated across left and right flanks when both exist so small yaw never shifts the edge (OPUS-R4-1)."""
    base = (
        ~exclude
        & (x_h >= sx_lo - 0.02)
        & (x_h <= sx_hi + 0.02)
        & (z_h > WORK_HEIGHT)
        & (z_h <= min(WORK_TOP, sz + 0.025))
    )
    left_m = base & (y_h >= y_hi + 0.015) & (y_h <= y_hi + 0.12)
    right_m = base & (y_h >= y_lo - 0.12) & (y_h <= y_lo - 0.015)
    has_l = int(np.count_nonzero(left_m)) >= 15
    has_r = int(np.count_nonzero(right_m)) >= 15
    if has_l and has_r:
        xl, yl = float(np.percentile(x_h[left_m], 2)), float(np.median(y_h[left_m]))
        xr, yr = float(np.percentile(x_h[right_m], 2)), float(np.median(y_h[right_m]))
        if yl > yr + 1e-3:
            ym = 0.5 * (y_lo + y_hi)
            return xr + ((ym - yr) / (yl - yr)) * (xl - xr)
        return 0.5 * (xl + xr)
    if has_l:
        return float(np.percentile(x_h[left_m], 2))
    if has_r:
        return float(np.percentile(x_h[right_m], 2))
    return sx_lo


def _direct_table_supports(
    x_h: np.ndarray,
    y_h: np.ndarray,
    z_h: np.ndarray,
    near: float,
    far: float,
    x_front: float,
    x_back: float,
    y_lo: float,
    y_hi: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float, float]]]:
    """Direct supporting table surfaces `(sz, local_x_lo)` beneath `(x_front, [y_lo, y_hi])` built strictly from table
    points outside the cluster's own footprint so a floor post in front of a table can never support itself (OPUS-R4-1).
    Also returns the self-excluded `supports` list for clipped-table checks."""
    own_fp = (
        (y_h >= y_lo - 0.015)
        & (y_h <= y_hi + 0.015)
        & (x_h >= x_front - 0.02)
        & (x_h <= max(x_back, x_front + 0.05) + 0.02)
    )
    supports = _table_support_spans(x_h, y_h, z_h, near, far, exclude=own_fp)
    direct: list[tuple[float, float]] = []
    for sx_lo, sx_hi, sy_lo, sy_hi, sz in supports:
        if not (sy_lo - 0.02 <= y_lo and y_hi <= sy_hi + 0.02):
            continue
        local_x_lo = _local_table_front(x_h, y_h, z_h, sx_lo, sx_hi, sz, y_lo, y_hi, own_fp)
        if local_x_lo - 0.012 <= x_front <= sx_hi + 0.02:
            direct.append((sz, local_x_lo))
    return direct, supports


def _direct_table_heights(
    x_front: float,
    y_lo: float,
    y_hi: float,
    supports: list[tuple[float, float, float, float, float]],
) -> list[float]:
    """Heights `sz` of work-table surfaces directly observed beneath `(x_front, [y_lo, y_hi])` in both x and y."""
    return [
        sz
        for sx_lo, sx_hi, sy_lo, sy_hi, sz in supports
        if sy_lo - 0.02 <= y_lo and y_hi <= sy_hi + 0.02 and sx_lo - 0.012 <= x_front <= sx_hi + 0.02
    ]


def _clipped_table_heights(
    x_h: np.ndarray,
    y_h: np.ndarray,
    z_h: np.ndarray,
    x_front: float,
    x_back: float,
    y_lo: float,
    y_hi: float,
    supports: list[tuple[float, float, float, float, float]],
    x_clip_fn: Any,
) -> list[float]:
    """Heights `sz` of work-table surfaces whose local front edge beside `[y_lo, y_hi]` sits at or near LEVEL_TILT's
    bottom-row clip line for the cluster's column (support beneath `x_front` was NOT directly proven, so deferral
    requires WATCH_TILT visibility or an aimed confirmation look, NEON-R3-1 / OPUS-R4-2 / NEON-R5-4)."""
    own_fp = (
        (y_h >= y_lo - 0.015)
        & (y_h <= y_hi + 0.015)
        & (x_h >= x_front - 0.02)
        & (x_h <= max(x_back, x_front + 0.05) + 0.02)
    )
    out: list[float] = []
    for sx_lo, sx_hi, sy_lo, sy_hi, sz in supports:
        if not (sy_lo - 0.02 <= y_lo and y_hi <= sy_hi + 0.02):
            continue
        if x_front > sx_hi + 0.02:
            continue
        local_x_lo = _local_table_front(x_h, y_h, z_h, sx_lo, sx_hi, sz, y_lo, y_hi, own_fp)
        clip_x = x_clip_fn(sz)
        if x_front < clip_x + 0.03 and local_x_lo <= clip_x + 0.03:
            out.append(sz)
    return out


def _cluster_vertical_base(
    x_h: np.ndarray,
    y_h: np.ndarray,
    z_h: np.ndarray,
    v_flat: np.ndarray,
    height: int,
    x_front: float,
    x_back: float,
    y_lo: float,
    y_hi: float,
    c_zs: np.ndarray,
    *,
    y_pad: float = 0.01,
    exclude: np.ndarray | None = None,
) -> tuple[float, bool]:
    """Lowest height continuously connected downward from a cluster in its `(x, y)` footprint (bridging <= 2 cm
    depth noise without jumping air gaps >= 4 cm), and whether that connected component touches the bottom image row
    (NEON-R3-1, OPUS-R4-1, OPUS-R4-7)."""
    if c_zs.size == 0:
        return math.inf, False
    col_mask = (
        (x_h >= x_front - 0.02)
        & (x_h <= x_back + 0.02)
        & (y_h >= y_lo - y_pad)
        & (y_h <= y_hi + y_pad)
        & (z_h > WORK_HEIGHT)
        & (z_h < TABLETOP_TOP)
    )
    if exclude is not None:
        col_mask = col_mask & ~exclude
    col_zs = z_h[col_mask]
    if col_zs.size == 0:
        return math.inf, False
    col_vs = v_flat[col_mask]
    bin_h = 0.01
    n_bins = max(1, round((TABLETOP_TOP - WORK_HEIGHT) / bin_h))
    bins = np.clip(np.floor((col_zs - WORK_HEIGHT) / bin_h).astype(int), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    start_z = float(np.percentile(c_zs, 2))
    cur = int(np.clip(math.floor((start_z - WORK_HEIGHT) / bin_h), 0, n_bins - 1))
    while True:
        lower = [b for b in range(max(0, cur - 3), cur) if counts[b] >= 3]
        if not lower:
            break
        cur = min(lower)
    connected = bins >= cur
    if not np.any(connected):
        return math.inf, False
    return float(np.percentile(col_zs[connected], 2)), bool(np.any(col_vs[connected] >= height - 3))


def _has_ray_carved_overhang(
    x_h: np.ndarray,
    y_raw: np.ndarray,
    z_h: np.ndarray,
    cam_xyz: tuple[float, float, float],
    c_mask: np.ndarray,
    lo_mask: np.ndarray,
    sz: float,
) -> bool:
    """Exact 3D azimuth-elevation free-space carving check for overhangs (OPUS-R4-7, CARBON-R5-2, Audit W).

    In the gravity-levelled frame centered at the depth camera `cam_xyz`, every straight camera ray lies in a
    vertical half-plane of constant azimuth `az = atan2(y - cy, x - cx)`. If a ray hits the tabletop/background
    (`z <= sz + 0.015`) strictly farther radially (`r_l > r_h + 0.015`), strictly steeper downward than the elevated
    point (`z_ray(r_h) < z_h - 0.015`), AND strictly above the supporting tabletop at `r_h` (`z_ray(r_h) >= sz + 0.005`),
    then that ray proved empty air directly between the tabletop and the elevated point. Requiring `z_ray(r_h) >= sz + 0.005`
    prevents floor/leg rays passing *underneath* open-frame, apron, or 8-10 mm thin-top work tables from falsely carving
    solid tabletop bottles, while still catching overhanging bars behind a cup (whether the carving ray lands on the
    tabletop or on the floor behind a shallow shelf). Requiring a contiguous run of >= 3 azimuth bins (~0.015 rad) and
    >= 40 overhang pixels eliminates single-bin grazing edge pixels on solid bottles/cylinders."""
    hi = c_mask & (z_h > sz + 0.025)
    if int(np.count_nonzero(hi)) < 40:
        return False
    lo = lo_mask & (z_h <= sz + 0.015)
    if not np.any(lo):
        return False
    cx, cy, cz = cam_xyz
    dx_h, dy_h, dz_h = x_h[hi] - cx, y_raw[hi] - cy, z_h[hi] - cz
    r_h = np.hypot(dx_h, dy_h)
    r_h_safe = np.maximum(r_h, 1e-3)
    az_h = np.arctan2(dy_h, dx_h)
    slope_thresh = (dz_h - 0.015) / r_h_safe
    slope_floor = (sz + 0.005 - cz) / r_h_safe

    dx_l, dy_l, dz_l = x_h[lo] - cx, y_raw[lo] - cy, z_h[lo] - cz
    r_l = np.hypot(dx_l, dy_l)
    az_l = np.arctan2(dy_l, dx_l)
    slope_l = dz_l / np.maximum(r_l, 1e-3)

    az_step = 0.005
    az_min = float(az_h.min()) - az_step
    n_bins = int(math.ceil((float(az_h.max()) - az_min) / az_step)) + 2
    hb = np.clip(np.floor((az_h - az_min) / az_step).astype(int), 0, n_bins - 1)
    lb = np.floor((az_l - az_min) / az_step).astype(int)
    valid_l = (lb >= 0) & (lb < n_bins)
    if not np.any(valid_l):
        return False
    lb, r_l, slope_l = lb[valid_l], r_l[valid_l], slope_l[valid_l]

    order = np.argsort(lb)
    lb_s, rl_s, sl_s = lb[order], r_l[order], slope_l[order]
    starts = np.searchsorted(lb_s, np.arange(n_bins), side="left")
    ends = np.searchsorted(lb_s, np.arange(n_bins), side="right")

    bin_hits = np.zeros(n_bins, dtype=int)
    for b in np.unique(hb):
        s, e = int(starts[b]), int(ends[b])
        if s == e:
            continue
        in_b = hb == b
        rh_b, sfl_b, sth_b = r_h[in_b], slope_floor[in_b], slope_thresh[in_b]
        rl_b, sl_b = rl_s[s:e], sl_s[s:e]
        eo = np.argsort(sl_b)
        sl_sorted = sl_b[eo]
        rl_sorted = rl_b[eo]
        i_lo = np.searchsorted(sl_sorted, sfl_b, side="left")
        i_hi = np.searchsorted(sl_sorted, sth_b, side="right")
        valid = i_hi > i_lo
        if not np.any(valid):
            continue
        # O(m log m) sparse table for exact O(1) range-max over rl_sorted[i_lo:i_hi]
        m = rl_sorted.size
        st = [rl_sorted]
        for k in range(1, m.bit_length()):
            half = 1 << (k - 1)
            prev = st[-1]
            st.append(np.maximum(prev[:-half], prev[half:]))
        v_lo, v_hi = i_lo[valid], i_hi[valid]
        ks = np.maximum(0, np.frexp(v_hi - v_lo)[1] - 1)
        max_r = np.empty(v_lo.size, dtype=rl_sorted.dtype)
        for k in np.unique(ks):
            sel = ks == k
            step_k = 1 << int(k)
            tbl = st[int(k)]
            max_r[sel] = np.maximum(tbl[v_lo[sel]], tbl[v_hi[sel] - step_k])
        cnt = int(np.count_nonzero(max_r > rh_b[valid] + 0.015))
        if cnt >= 3:
            bin_hits[b] = cnt

    occ = np.flatnonzero(bin_hits > 0)
    if occ.size < 3:
        return False
    splits = np.flatnonzero(np.diff(occ) > 1) + 1
    run_pixels = 0
    run_bins = 0
    for run in np.split(occ, splits):
        if run.size >= 3:
            run_bins += int(run.size)
            run_pixels += int(bin_hits[run].sum())
    return run_bins >= 3 and run_pixels >= 40


def _z_grounded(z_reached: float, sz: float) -> bool:
    """Two-sided vertical grounding check against a supporting work-table surface height `sz`: rejects both
    floating overhangs above `sz + 0.025` and floor-standing posts continuing below `sz - 0.03` (OPUS-R4-1/R4-4)."""
    return sz - 0.03 <= z_reached <= sz + 0.025


def _cluster_directly_supported(
    x_h: np.ndarray,
    y_h: np.ndarray,
    y_raw: np.ndarray,
    z_h: np.ndarray,
    v_flat: np.ndarray,
    height: int,
    cam_xyz: tuple[float, float, float],
    near: float,
    support_far: float,
    lo_mask: np.ndarray,
    c_mask: np.ndarray,
    x_front: float,
    x_back: float,
    y_lo: float,
    y_hi: float,
) -> tuple[bool, list[tuple[float, float, float, float, float]]]:
    """Unified direct work-table support test shared by LEVEL_TILT, confirmation looks, and WATCH_TILT
    (OPUS-R4-1, OPUS-R4-2, OPUS-R4-4, OPUS-R4-7, NEON-R5-4).

    Requires:
    1. A wide work-table surface built OUTSIDE the cluster's own footprint whose local front edge beside `[y_lo, y_hi]`
       lies at or before `x_front + 0.012` (prevents floor posts in front of a table from supporting themselves).
    2. Observed two-sided vertical continuity (`sz - 0.03 <= z_reached <= sz + 0.025`) with the supporting table's own
       front face excluded from the column (unobserved bottom-clipped bases always route through confirmation).
    3. Per-1 cm lateral strip grounding so a tabletop cup standing in front of a wider overhanging bar cannot mask
       the bar's ungrounded wings.
    4. Zero 3D ray-carved overhang beneath the cluster so an overhanging bar behind even a same-width cup is caught."""
    direct, supports = _direct_table_supports(x_h, y_h, z_h, near, support_far, x_front, x_back, y_lo, y_hi)
    if not direct:
        return False, supports
    c_zs = z_h[c_mask]
    for sz, local_x_lo in direct:
        table_face = (x_h >= local_x_lo - 0.012) & (x_h <= local_x_lo + 0.015) & (z_h < sz - 0.015)
        z_reached, _ = _cluster_vertical_base(
            x_h, y_h, z_h, v_flat, height, x_front, x_back, y_lo, y_hi, c_zs, exclude=table_face
        )
        if not _z_grounded(z_reached, sz):
            continue
        bad_strips = 0
        bad_pixels = 0
        ys0 = y_lo
        while ys0 < y_hi - 1e-4:
            ys1 = ys0 + 0.01
            sm = c_mask & (y_h >= ys0) & (y_h < ys1)
            n_sm = int(np.count_nonzero(sm))
            if n_sm >= 10:
                sxf, sxb = float(np.percentile(x_h[sm], 2)), float(np.percentile(x_h[sm], 98))
                sz_strip, _ = _cluster_vertical_base(
                    x_h, y_h, z_h, v_flat, height, sxf, sxb, ys0, ys1, z_h[sm], y_pad=0.0, exclude=table_face
                )
                if not _z_grounded(sz_strip, sz):
                    bad_strips += 1
                    bad_pixels += n_sm
            ys0 = ys1
        if bad_strips >= 2 or bad_pixels >= 100:
            continue
        if _has_ray_carved_overhang(x_h, y_raw, z_h, cam_xyz, c_mask, lo_mask, sz):
            continue
        return True, supports
    return False, supports


def _aim_for_cluster(x_front: float, y_base: float, z_target: float | None = None) -> tuple[float, float]:
    """Neck `(pan, tilt)` aiming the depth camera directly at `(x_front, y_base, z_target)` so both the cluster's base
    down to WORK_HEIGHT and its flanking table front edge sit cleanly inside the depth frame (OPUS-R4-2, CARBON-R5-3)."""
    cam_off = camera_offset("depth")
    pan_joint = next(j for j in SERVO_JOINTS if j.name == "neck_pan")
    pan = float(np.clip(math.atan2(y_base - cam_off[1], max(x_front - 0.04, 0.10)), pan_joint.lower + 0.05, pan_joint.upper - 0.05))
    head = _head_transform(pan, 0.0)
    cam_p = head[:3, 3] + head[:3, :3] @ cam_off
    dist_xy = math.hypot(x_front - float(cam_p[0]), y_base - float(cam_p[1]))
    z_mid = (0.5 * (WORK_HEIGHT + TABLETOP_TOP) if z_target is None else z_target) - DIMENSIONS.working_height
    pitch_want = math.atan2(float(cam_p[2]) - z_mid, max(dist_xy, 0.10))
    tilt = float(np.clip(pitch_want - DIMENSIONS.depth_pitch, LEVEL_TILT, WATCH_TILT))
    return round(pan, 3), round(tilt, 3)


def _watch_defer_y_bounds(intrinsics: Intrinsics, goal: tuple[float, float]) -> tuple[float, float] | None:
    """Asymmetric `[y_lo, y_hi]` lane corridor guaranteed visible in WATCH_TILT with >= 20 px border margin across
    `+-HEAD_TOLERANCE` in pan and tilt, approach distances `xd in (0.10, 0.14)`, heights `OVERHEAD_BAND[0]..TABLETOP_TOP`,
    and diagonal approach lane shifts, accounting for the D435i's `+depth_left` offset (NEON-R3-1)."""
    toe = DIMENSIONS.foot_toe
    wh = DIMENSIONS.working_height
    cam_off = camera_offset("depth")
    cp, sp = math.cos(DIMENSIONS.depth_pitch), math.sin(DIMENSIONS.depth_pitch)
    wp = watch_pan(goal)
    ahead, aside = goal
    slope = aside / ahead if ahead > 1e-3 else 0.0
    y_grid = np.linspace(-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH, 501)
    margin = 20.0
    lo_all, hi_all = -SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH
    for pe in (-HEAD_TOLERANCE, HEAD_TOLERANCE):
        for te in (-HEAD_TOLERANCE, HEAD_TOLERANCE):
            head = _head_transform(wp + pe, WATCH_TILT + te)
            rt = head[:3, :3].T
            h_pos = head[:3, 3]
            for xd in (0.10, 0.14):
                shifts = (
                    (max(0.0, xd - STOP_MARGIN) * slope, max(0.0, xd - TOE_MARGIN) * slope)
                    if abs(aside) > 1e-3
                    else (0.0,)
                )
                for z_check in (OVERHEAD_BAND[0], TABLETOP_TOP):
                    for shift in shifts:
                        pts = np.column_stack(
                            [np.full_like(y_grid, toe + xd), y_grid + shift, np.full_like(y_grid, z_check - wh)]
                        )
                        local = (pts - h_pos) @ rt.T - cam_off
                        fwd = cp * local[:, 0] - sp * local[:, 2]
                        up = sp * local[:, 0] + cp * local[:, 2]
                        u = intrinsics.cx - local[:, 1] / np.where(fwd > 1e-6, fwd, 1.0) * intrinsics.fx
                        v = intrinsics.cy - up / np.where(fwd > 1e-6, fwd, 1.0) * intrinsics.fy
                        ok = (
                            (fwd > 0.20)
                            & (u >= margin)
                            & (u < intrinsics.width - margin)
                            & (v >= margin)
                            & (v < intrinsics.height - margin)
                        )
                        if not np.any(ok):
                            return None
                        lo_all = max(lo_all, float(y_grid[ok].min()))
                        hi_all = min(hi_all, float(y_grid[ok].max()))
    return (lo_all, hi_all) if lo_all < hi_all else None


def _supported_by_table(
    x_front: float,
    y_lo: float,
    y_hi: float,
    supports: list[tuple[float, float, float, float, float]],
    *,
    z_reached: float | None = None,
) -> bool:
    """Whether a narrow cluster at `(x_front, [y_lo, y_hi])` sits directly on a detected work-table surface in x, y,
    and (when `z_reached` is provided) continuously reaches that table's height in `[sz - 0.03, sz + 0.025]`
    (NEON-R2-3, NEON-R3-1, OPUS-R4-1)."""
    direct_zs = _direct_table_heights(x_front, y_lo, y_hi, supports)
    if z_reached is None:
        return bool(direct_zs)
    return any(sz - 0.03 <= z_reached <= sz + 0.025 for sz in direct_zs)


def _carried_arm_pose(
    side: Side,
    angles: Mapping[str, float],
    width: float,
    height: float | None,
    *,
    held_up: np.ndarray | None = None,
) -> dict[str, float] | None:
    """The carry pose used to compute carried clearance: measured arm joints when all 5 joints of `side` are present
    and folded near the carry elbow (`<= -1.5 rad`), else `_carry_pose_for_held(side, roll, width, height, held_up=...)`
    (CARBON-R7-2, OPUS-R7-3, NEON-R9-2, OPUS-R10-9, CARBON-R12-1)."""
    roll = angles.get(f"{side}_wrist_roll", TUCK["wrist_roll"])
    planned = _carry_pose_for_held(side, roll, width, height, held_up=held_up)
    if planned is None:
        return None
    if all(name in angles for name in planned) and angles[f"{side}_elbow"] <= -1.5:
        return {name: angles[name] for name in planned}
    return planned


def _is_unleveled_carry(
    side: Side,
    pose: Mapping[str, float],
    u: np.ndarray,
    *,
    held_up: np.ndarray | None = None,
) -> bool:
    """Whether a carried hand deviates from a leveled upright carry pose (`u[2] < 0.74` or `wrist_roll` > 0.15 rad
    from `_level_wrist_for_held`), triggering the fail-closed world-vertical cylinder envelope union (CARBON-R8-2,
    NEON-R9-5, CARBON-R12-1)."""
    up_z = float(u[2]) if held_up is not None else abs(float(u[2]))
    if up_z < 0.74:
        return True
    roll = pose.get(f"{side}_wrist_roll")
    if roll is None or not math.isfinite(roll):
        return True
    leveled = _level_wrist_for_held(side, pose, held_up)
    return abs(_wrap(float(roll) - leveled)) > 0.15


def _brake_distance(stop_margin: float) -> float:
    """Forward braking/obstacle check distance past toes, expanded by carried forward protrusion beyond `STOP_MARGIN`
    so extended upright carry poses preserve full wall/table/box braking clearance (NEON-R9-2)."""
    return OBSTACLE_DISTANCE + max(0.0, stop_margin - STOP_MARGIN)


def _carried_clearance(status: dict[str, Any]) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Maximum table height cleared by every held object's exact 3D oriented bottom minus CARRY_BOB_MARGIN, and each
    carried hand's `(x_front_past_toe, y, y_span)` in its actual/planned `_carry_pose_for_held`. Returns None if any
    held hand's height is unknown or has no valid carry pose (OPUS-3, CARBON-R7-2, OPUS-R7-3, NEON-R8-3,
    CARBON-R8-2, NEON-R9-5, CARBON-R12-1)."""
    held = status.get("held") or {}
    heights = status.get("held_heights") or {}
    angles = _finite_joint_angles(status.get("joints"))
    toe = DIMENSIONS.foot_toe
    clear_top = WORK_TOP
    hands: list[tuple[float, float, float]] = []
    for side, raw_w in held.items():
        if side not in ("left", "right"):
            return None
        width = _finite_number(raw_w)
        height = _finite_number(heights.get(side))
        if width is None or width <= 0.0 or height is None or height <= 0.0:
            return None
        held_up = _status_held_up(status, side)
        pose = _carried_arm_pose(side, angles, width, height, held_up=held_up)
        if pose is None:
            return None
        hand_tf = kinematics._arm_poses(side, pose)[1]
        centre, u, lo, hi = _held_cylinder_bounds(hand_tf, kinematics.held(width), width, height, held_up=held_up)
        lo_z = float(lo[2])
        hi_x = float(hi[0])
        if _is_unleveled_carry(side, pose, u, held_up=held_up):
            # Unleveled hand (e.g. external set_held or base carry_pose with wrist_roll != level_jaws): fail closed by
            # also enveloping a world-vertical cylinder of height `height` (CARBON-R8-2, NEON-R9-5).
            lo_z = min(lo_z, float(centre[2]) - height / 2.0)
            hi_x = max(hi_x, float(centre[0]) + width / 2.0)
        bottom_z = lo_z + DIMENSIONS.working_height
        clear_top = min(clear_top, bottom_z - CARRY_BOB_MARGIN)
        hands.append((hi_x - toe, float(centre[1]), float(hi[1] - lo[1])))
    return clear_top, hands


def _carried_walk_margins(status: dict[str, Any]) -> tuple[float, float]:
    """Effective `(stop_margin, overhead_top)` accounting for exact 3D oriented forward protrusion and vertical reach
    of carried objects in `_carry_pose_for_held` (and worst-case up to `MAX_HEIGHT` when height is unknown;
    CARBON-R7-2, NEON-R8-3, CARBON-R8-2, NEON-R9-5, CARBON-R12-1)."""
    stop_margin = STOP_MARGIN
    overhead_top = OVERHEAD_BAND[1]
    held = status.get("held") or {}
    if not held:
        return stop_margin, overhead_top
    heights = status.get("held_heights") or {}
    angles = _finite_joint_angles(status.get("joints"))
    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    for side, raw_w in held.items():
        if side not in ("left", "right"):
            continue
        width = _finite_number(raw_w)
        if width is None or width <= 0.0:
            width = MAX_WIDTH
        height = _finite_number(heights.get(side))
        held_up = _status_held_up(status, side)
        roll = angles.get(f"{side}_wrist_roll", TUCK["wrist_roll"])
        held_pt = kinematics.held(width)
        if height is not None and height > 0.0:
            pose = _carried_arm_pose(side, angles, width, height, held_up=held_up)
            if pose is None:
                pose = carry_pose(side, roll)
            hand_tf = kinematics._arm_poses(side, pose)[1]
            centre, u, _lo, hi = _held_cylinder_bounds(hand_tf, held_pt, width, height, held_up=held_up)
            hi_x = float(hi[0])
            hi_z = float(hi[2])
            if _is_unleveled_carry(side, pose, u, held_up=held_up):
                hi_x = max(hi_x, float(centre[0]) + width / 2.0)
                hi_z = max(hi_z, float(centre[2]) + height / 2.0)
            stop_margin = max(stop_margin, (hi_x - toe) + 0.02)
            overhead_top = max(overhead_top, wh + hi_z + CARRY_BOB_MARGIN)
        else:
            # Unknown held height: envelope current/base pose and raised carry poses up to MAX_HEIGHT using exact 3D
            # oriented bounds (and vertical top bound in case external set_held grasped along world Z).
            candidates = [carry_pose(side, roll)]
            if all(name in angles for name in candidates[0]) and angles[f"{side}_elbow"] <= -0.8:
                candidates.append({name: angles[name] for name in candidates[0]})
            for probe_h in (0.25, 0.40, MAX_HEIGHT):
                p = _carry_pose_for_held(side, roll, width, probe_h, held_up=held_up)
                if p is not None:
                    candidates.append(p)
            for pose in candidates:
                hand_tf = kinematics._arm_poses(side, pose)[1]
                centre, _u, _lo, hi = _held_cylinder_bounds(hand_tf, held_pt, width, MAX_HEIGHT, held_up=held_up)
                stop_margin = max(stop_margin, (float(hi[0]) - toe) + 0.02)
                overhead_top = max(
                    overhead_top,
                    wh + float(hi[2]) + CARRY_BOB_MARGIN,
                    wh + float(centre[2]) + MAX_HEIGHT / 2.0 + CARRY_BOB_MARGIN,
                )
    return stop_margin, overhead_top


def _carried_hand_hit(
    ahead: float,
    x_front: float,
    y_lo: float,
    y_hi: float,
    carried_hands: list[tuple[float, float, float]],
) -> bool:
    """Whether a tabletop cluster `(x_front, [y_lo, y_hi])` in lane coordinates intrudes into any carried hand's
    3D swept corridor `(hand_x_front_past_toe, hand_y, hand_y_span)` at the end of a walk of length `ahead`
    (NEON-R1-6, CARBON-R5-3, NEON-R8-3, CARBON-R8-2)."""
    toe = DIMENSIONS.foot_toe
    for hand_x_front, hand_y, hand_y_span in carried_hands:
        x_limit = toe + max(ahead, 0.0) + hand_x_front + 0.01
        y_pad = hand_y_span / 2.0 + 0.02
        if x_front < x_limit and y_hi >= hand_y - y_pad and y_lo <= hand_y + y_pad:
            return True
    return False


def _not_a_face(points: np.ndarray, down: Any, near: float, far: float, goal: tuple[float, float]) -> float | None:
    """How far past `near` the nearest thing in the way is that is not the lower face of a wide (>= TABLETOP_MAX_WIDTH)
    work table WORK_HEIGHT..WORK_TOP tall within FACE behind it in the same COLUMN-wide strip of the lane, or None.

    A table's face enters the stop distance bottom first: with the body leaning in its gait its top lies a few
    centimetres further on along x, and a walk to a 0.55 or 0.6 m table from 1.5 m stopped 0.39 m short of it (Neon
    review 2026-12-02, C13), so the tall part is looked for up to FACE past `far`. Narrow (< TABLETOP_MAX_WIDTH)
    protrusions such as a floor post standing in front of a table cannot set a strip's table front (OPUS-R4-1).
    """
    fwd, left_axis, g = _level_frame(down)
    x = points @ fwd
    height = DIMENSIONS.working_height - points @ g
    aside = (points @ left_axis) - lane_offset(x, goal)
    pad_strips = round(0.15 / COLUMN)
    lane_strips = round(2 * SWEPT_HALF_WIDTH / COLUMN)
    total_strips = lane_strips + 2 * pad_strips
    wide_half = SWEPT_HALF_WIDTH + pad_strips * COLUMN
    in_wide = (x > near) & (np.abs(aside) < wide_half)
    wide_strip = np.clip(
        np.floor((np.where(in_wide, aside, 0.0) + wide_half) / COLUMN), 0, total_strips - 1
    ).astype(int)
    tall = in_wide & (x < far + FACE) & (height > WORK_HEIGHT) & (height <= WORK_TOP)
    min_strip_px = OBSTACLE_PIXELS / lane_strips
    raw_front = np.full(total_strips, np.inf)
    for s in range(total_strips):
        found = x[tall & (wide_strip == s)]
        if found.size > min_strip_px:
            raw_front[s] = np.percentile(found, 2)
    # Require true contiguous lateral span >= TABLETOP_MAX_WIDTH (via 1 cm bins, not coarse 5 cm strip counts)
    # at matching front (<= fs + 0.015) so narrow 6-14 cm floor posts straddling strip edges or standing 2 cm in front
    # of a table never mask themselves as a wide work table (OPUS-R4-1, NEON-R5-1).
    bin_w = 0.01
    n_ybins = max(1, round(2.0 * wide_half / bin_w))
    wide_front = np.full(total_strips, np.inf)
    for s in range(total_strips):
        fs = raw_front[s]
        if not math.isfinite(fs):
            continue
        lo_s = s
        while lo_s > 0 and raw_front[lo_s - 1] <= fs + 0.015:
            lo_s -= 1
        hi_s = s
        while hi_s + 1 < total_strips and raw_front[hi_s + 1] <= fs + 0.015:
            hi_s += 1
        match_mask = tall & (wide_strip >= lo_s) & (wide_strip <= hi_s) & (x <= fs + 0.015)
        ys = aside[match_mask]
        if ys.size <= min_strip_px:
            continue
        strip_ys = aside[match_mask & (wide_strip == s)]
        if strip_ys.size == 0:
            continue
        s_bin_lo = int(np.clip(math.floor((float(strip_ys.min()) + wide_half) / bin_w), 0, n_ybins - 1))
        s_bin_hi = int(np.clip(math.floor((float(strip_ys.max()) + wide_half) / bin_w), 0, n_ybins - 1))
        ybins = np.clip(np.floor((ys + wide_half) / bin_w).astype(int), 0, n_ybins - 1)
        occ = np.flatnonzero(np.bincount(ybins, minlength=n_ybins) >= 3)
        if occ.size == 0:
            continue
        splits = np.flatnonzero(np.diff(occ) > 3) + 1
        for group in np.split(occ, splits):
            g_lo, g_hi = int(group[0]), int(group[-1])
            if g_hi < s_bin_lo or g_lo > s_bin_hi:
                continue
            comp_ys = ys[(ybins >= g_lo) & (ybins <= g_hi)]
            if comp_ys.size > min_strip_px and float(np.percentile(comp_ys, 98) - np.percentile(comp_ys, 2)) >= TABLETOP_MAX_WIDTH:
                wide_front[s] = fs
                break
    # For a narrow protrusion standing in front of a wide table, only the wide table behind it can mask the table's
    # own lower face (not the protruding post). Mask strictly within FACE_TOL (1.2 cm) of the gravity-levelled table
    # front so flush short floor posts (<= 0.62 m, including <= 0.45 m) and boxes never erase into the table (OPUS-R5-1).
    front = np.full(lane_strips, np.inf)
    for i in range(lane_strips):
        ws = i + pad_strips
        if math.isfinite(wide_front[ws]):
            front[i] = wide_front[ws]
        elif math.isfinite(raw_front[ws]):
            # Check flanking wide strips (<= 2 strips away) for an actual table behind this narrow protrusion
            flanks = [
                wide_front[k]
                for k in range(max(0, ws - 2), min(total_strips, ws + 3))
                if math.isfinite(wide_front[k]) and wide_front[k] > raw_front[ws] + 0.015
            ]
            if flanks:
                front[i] = min(flanks)
        else:
            # FOV-clipped corner strip of a wide table (e.g. 0.60 m table under WATCH_TILT + gait roll where only
            # 5..min_strip_px tall pixels fit in the corner): inherit an immediately adjacent verified wide table's
            # front only when the strip still has >= 5 flush tall continuation pixels within 1.5 cm of it, preserving
            # full rejection of low boxes (0 tall pixels) and protruding floor posts (NEON-R10-3).
            strip_tall_x = x[tall & (wide_strip == ws)]
            if strip_tall_x.size >= 5:
                adj_fronts = [
                    wide_front[adj]
                    for adj in (ws - 1, ws + 1)
                    if 0 <= adj < total_strips
                    and math.isfinite(wide_front[adj])
                    and int(np.count_nonzero(np.abs(strip_tall_x - wide_front[adj]) <= 0.015)) >= 5
                ]
                if adj_fronts:
                    front[i] = min(adj_fronts)
    inside = (x > near) & (np.abs(aside) < SWEPT_HALF_WIDTH)
    strip = np.clip(np.floor((np.where(inside, aside, 0.0) + SWEPT_HALF_WIDTH) / COLUMN), 0, lane_strips - 1).astype(int)
    face = inside & (x >= front[strip] - FACE_TOL)
    return in_the_way(np.where(face[:, None], np.nan, points), down, near, far, goal=goal)


@dataclass(frozen=True)
class Outcome:
    ok: bool
    detail: str
    data: dict[str, Any] | None = None
    kind: str | None = None


NECK = ("neck_pan", "neck_tilt")
"""Servos whose angles place the head cameras. Without current readings of both, a pixel cannot be placed."""


def _finite_number(value: Any) -> float | None:
    """`value` as a finite float, or None for None, booleans, non-numbers, overflow ints, NaN or Inf (NEON-R1-2)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _not_finite(**values: float) -> str | None:
    """Why a skill must refuse its arguments, or None. NaN compares False with every limit, so it would pass them all."""
    for name, value in values.items():
        if not math.isfinite(float(value)):
            return f"{name} is not a finite number"
    return None


def _finite_servos(servos: Any) -> dict[str, float]:
    """Servo readings filtered to finite floats so None/NaN entries never raise TypeError downstream."""
    if not isinstance(servos, dict):
        return {}
    out: dict[str, float] = {}
    for name, value in servos.items():
        clean = _finite_number(value)
        if clean is not None:
            out[name] = clean
    return out


def _finite_joint_angles(joints: Any) -> dict[str, float]:
    """Joint angles from daemon status filtered to finite floats."""
    if not isinstance(joints, dict):
        return {}
    out: dict[str, float] = {}
    for name, entry in joints.items():
        if isinstance(entry, dict):
            clean = _finite_number(entry.get("angle"))
            if clean is not None:
                out[name] = clean
    return out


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
            self._skill.depth = getattr(self._skill, "depth", 1) + 1
            try:
                return skill(self, *args, **kwargs)
            finally:
                self._skill.depth -= 1
        self._skill.base = {}
        self._skill.depth = 1
        started = False
        try:
            self.status()  # the baseline, read before the skill sends anything
            started = True
            return skill(self, *args, **kwargs)
        except Stopped as why:
            return Outcome(False, f"stopped: {why}. Call stand to go on", kind="stopped")
        except Refused as why:
            return Outcome(False, f"the robot refused a command: {why}", {"reason": str(why)}, kind="refused")
        except Cancelled:
            self._skill.base = None
            self._skill.cancel = None
            self._hold()
            return Outcome(False, "cancelled: the robot holds where it is", kind="cancelled")
        except BaseException:
            self._skill.base = None
            self._skill.cancel = None
            if started:
                self._hold()  # best effort: zero velocity and hold arms/servos on timeout, RPC error, or interrupt (Audit G)
            raise
        finally:
            self._skill.base = None
            self._skill.depth = 0

    return run


_LOGGER = logging.getLogger(__name__)


def _parked_hint(status: Mapping[str, Any] | None, *, straight_back: bool = False) -> str:
    """Actionable recovery hint for a parked arm: never recommends `walk_to(-0.2)` when already attempting
    `straight_back` or on a fixed-stand body (`max_speed` all zero; OPUS-R9-3, CARBON-R10-1)."""
    can_move = bool(status is not None and any(status.get("max_speed") or ()))
    if straight_back or not can_move:
        return "clear the spot first"
    return "back straight away with walk_to(-0.2) or clear the spot first"


def _own_arm_mask_tight(
    pts: np.ndarray,
    angles: Mapping[str, float],
    *,
    pad: float = 0.012,
) -> np.ndarray:
    """Boolean mask of 3D base-frame points `pts` (N, 3) within `pad` metres of the robot's own physical arm link
    envelopes (upper arm, forearm, hand housing, fixed jaw, open moving jaw) on both sides. Unlike `_own_body`'s
    10 cm `SELF_RADIUS`, this tight envelope never erases a parked obstacle standing 4-6 cm beside the hand
    (CARBON-R10-1)."""
    mask = np.zeros(pts.shape[0], dtype=bool)
    if pts.shape[0] == 0:
        return mask
    for side in ("left", "right"):
        if not all(name in angles for name in kinematics.joint_names(side)):
            continue
        q = kinematics.arm_q_vector(side, angles)
        if not np.all(np.isfinite(q)):
            continue
        u_rot, u_pos, f_rot, f_pos, h_rot, h_pos = kinematics.arm_link_frames(side, q[None, :])
        # Upper-arm and forearm capsules
        u_seg = u_pos[0] + _UPPER_ARM_SEG_LOCAL @ u_rot[0].T
        f_seg = f_pos[0] + _FOREARM_SEG_LOCAL @ f_rot[0].T
        u_r2 = (_UPPER_ARM_RADIUS + pad) ** 2
        f_r2 = (_FOREARM_RADIUS + pad) ** 2
        for seg, r2 in ((u_seg, u_r2), (f_seg, f_r2)):
            a, b = seg[0], seg[-1]
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 > 1e-12:
                t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
                closest = a + t[:, None] * ab
                mask |= np.sum((pts - closest) ** 2, axis=1) <= r2
        # Hand housing & open jaws in hand-local frame (tight AABB + pad)
        rel = (pts - h_pos[0]) @ h_rot[0]
        # hand_g0: pos=(0,0,-0.03), size=(0.015,0.03,0.02)
        mask |= (
            (np.abs(rel[:, 0]) <= 0.015 + pad)
            & (np.abs(rel[:, 1]) <= 0.030 + pad)
            & (np.abs(rel[:, 2] + 0.030) <= 0.020 + pad)
        )
        # Fixed jaw & live moving jaw combined local points (tight 1.2 cm ball around sparse jaw samples, rotated by
        # live gripper angle so shy-open / partially closed jaws never self-occlude as phantom obstacles; NEON-R11-3).
        jaw_moving = _finger_local_pts(_finite_number(angles.get(f"{side}_gripper")))
        jaw_pts = np.vstack([_JAW_FIXED_LOCAL[side][::3], jaw_moving])
        # Pre-filter to hand bounding box before computing pairwise distances
        j_lo = jaw_pts.min(axis=0) - pad
        j_hi = jaw_pts.max(axis=0) + pad
        in_jbox = np.all((rel >= j_lo) & (rel <= j_hi), axis=1) & (~mask)
        if np.any(in_jbox):
            sub = rel[in_jbox]
            d2 = np.min(np.sum((sub[:, None, :] - jaw_pts[None, :, :]) ** 2, axis=-1), axis=1)
            mask[in_jbox] = d2 <= pad * pad
    return mask


def _parked_arm_snapshot(
    side: Side, status: Mapping[str, Any]
) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray]] | None:
    """Return `(angles_with_grip, static_geoms)` for a stationary parked arm, or None if any joint angle on `side`
    is missing or non-finite (NEON-R12-3)."""
    j = _finite_joint_angles(status.get("joints"))
    required = (*kinematics.joint_names(side), f"{side}_wrist_roll")
    if not all(n in j for n in required):
        return None
    out = {n: j[n] for n in required}
    g = _finite_servos(status.get("servos")).get(f"{side}_gripper")
    if g is not None:
        out[f"{side}_gripper"] = g
    geoms = _static_arm_geoms(side, out)
    if geoms is None:
        return None
    return out, geoms


class Robot:
    def __init__(
        self, link: RobotLink, cameras: Cameras | None = None, phone: PhoneLike | None = None
    ) -> None:
        self.link = link
        self.cameras = cameras
        self.phone = phone
        self._skill = threading.local()  # what each hand holds lives in the daemon (status 'held', 'grip_targets'), R3-SW-6
        self._parked: dict[Side, tuple[np.ndarray, float | None, float | None]] = {}
        self._daemon_parked_sides: set[Side] = set()
        self._held_up: dict[Side, np.ndarray] = {}
        self._held_max_h: dict[Side, float] = {}

    def _sync_parked(self, status: dict[str, Any]) -> None:
        """Keep `self._parked` synchronized with daemon-persisted `status['parked']` without clobbering local-only
        entries injected by unit tests on daemons/stubs without matching daemon records (CARBON-R9-1)."""
        raw = status.get("parked")
        if not isinstance(raw, dict):
            return
        live_sides: set[Side] = set()
        for side, entry in raw.items():
            if side not in ("left", "right") or not isinstance(entry, dict):
                continue
            spot = entry.get("spot")
            if not (isinstance(spot, (list, tuple)) and len(spot) == 3):
                continue
            coords = [_finite_number(v) for v in spot]
            if any(c is None for c in coords):
                continue
            w = _finite_number(entry.get("width"))
            h = _finite_number(entry.get("height"))
            live_sides.add(side)  # type: ignore[arg-type]
            self._parked[side] = (np.array(coords, dtype=float), w, h)  # type: ignore[index]
        for side in list(self._daemon_parked_sides - live_sides):
            self._parked.pop(side, None)
        self._daemon_parked_sides = live_sides

    def _push_parked(
        self,
        side: Side,
        spot: np.ndarray | None,
        width: float | None,
        height: float | None,
    ) -> bool:
        """Best-effort sync of a parked-arm update to the daemon. Silently ignores stub links lacking `set_parked`,
        but logs/warns on daemon refusals (`ok: False`) or transport failures without raising out of cleanup paths
        (CARBON-R9-1, NEON-R10-5, CARBON-R10-3, OPUS-R10-6)."""
        params: dict[str, Any] = {"side": side}
        if spot is not None:
            params["spot"] = [float(spot[0]), float(spot[1]), float(spot[2])]
            if width is not None:
                params["width"] = float(width)
            if height is not None:
                params["height"] = float(height)
        try:
            reply = self.link.call("set_parked", **params)
        except (KeyError, AttributeError, TypeError):
            return False
        except ValueError as err:
            if "unknown method" in str(err).lower() or "set_parked" in str(err).lower():
                return False
            msg = f"failed to sync parked state for {side} arm to daemon: {err}"
            _LOGGER.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return False
        except (DaemonNotAnswering, OSError, RuntimeError) as err:
            msg = f"failed to sync parked state for {side} arm to daemon: {err}"
            _LOGGER.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return False
        if isinstance(reply, dict) and reply.get("ok") is False:
            reason = reply.get("reason") or "set_parked refused"
            msg = f"daemon refused set_parked for {side} arm: {reason}"
            _LOGGER.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return False
        if isinstance(reply, dict) and reply.get("ok") and isinstance(reply.get("parked"), dict):
            if spot is not None and side in reply["parked"]:
                self._daemon_parked_sides.add(side)
            elif spot is None:
                self._daemon_parked_sides.discard(side)
            return True
        return False

    def _set_parked(
        self,
        side: Side,
        spot: np.ndarray,
        width: float | None,
        height: float | None,
    ) -> None:
        arr = np.asarray(spot, dtype=float).copy()
        self._parked[side] = (arr, width, height)
        self._push_parked(side, arr, width, height)

    def _clear_parked(self, side: Side) -> None:
        had = side in self._parked or side in self._daemon_parked_sides
        self._parked.pop(side, None)
        self._daemon_parked_sides.discard(side)
        if had:
            self._push_parked(side, None, None, None)

    def status(self) -> dict[str, Any]:
        cancel = getattr(self._skill, "cancel", None)
        if cancel is not None and cancel.is_set():
            raise Cancelled
        status = self.link.call("status")
        base = getattr(self._skill, "base", None)
        if isinstance(status, dict):
            self._sync_parked(status)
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
        """Send a command a skill depends on. A refusal raises Refused instead of being ignored (or Stopped if a stop
        or safety trip occurred while running under `_abortable`; NEON-R10-4)."""
        reply = self.link.call(method, **params)
        if isinstance(reply, dict) and reply.get("ok") is False:
            if getattr(self._skill, "base", None) is not None:
                self.status()  # raises Stopped if stop_count/epoch/safety changed before raising Refused
            raise Refused(reply.get("reason") or method)
        return reply

    def _hold(self) -> None:
        """Best effort after a cancelled tool call: stop walking and hold arms and non-held servos where they are."""
        try:
            self.link.call("set_velocity")
        except Exception:
            pass
        try:
            status = self.status()
        except Exception:
            return
        arms = {name: angle for name, angle in _finite_joint_angles(status.get("joints")).items() if name in ARM_NAMES}
        if arms:
            try:
                self.link.call("set_arms", angles=arms)
            except Exception:
                pass  # isolate arm faults so a closing gripper is still frozen below (NEON-R1-2)
        held = status.get("held") or {}
        grip_targets = status.get("grip_targets") or {}
        servos: dict[str, float] = {}
        unheld: list[str] = []
        for name, angle in _finite_servos(status.get("servos")).items():
            if name.endswith("_gripper"):
                side = name.removesuffix("_gripper")
                if side in held:
                    target = _finite_number(grip_targets.get(side))
                    # Preserve an active closing squeeze; freeze an opening gripper target (>= angle - GRIP_REACHED
                    # or wide open) and clear its zero-squeeze held/payload (W4-PP-C2, NEON-R6-1).
                    if target is None or (
                        target <= angle - GRIP_REACHED + 1e-9 and target < GRIP_OPEN - GRIP_OPEN_TOLERANCE
                    ):
                        continue
                    unheld.append(side)
            servos[name] = angle
        if servos:
            try:
                self.link.call("set_servos", angles=servos)
            except Exception:
                pass  # the robot keeps what it was last told; stop is always available
        for side in unheld:
            try:
                self.link.call("set_payload", side=side, kg=0.0)
                self.link.call("set_held", side=side)
            except Exception:
                pass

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
        last = _finite_servos(status.get("servos")).get(gripper)
        while status["time"] - start < timeout:
            status = self._wait(0.1)
            now = _finite_servos(status.get("servos")).get(gripper)  # absent while the servo gives no current reading
            if now is not None and last is not None and abs(now - last) <= GRIP_SETTLE:
                return now
            last = now
        return None

    def show_face(self, expression: str, text: str = "") -> Outcome:
        if self.phone is None:
            return Outcome(False, "no phone is on the head")
        try:
            self.phone.face(expression, text)
        except DaemonNotAnswering:
            raise
        except (OSError, RuntimeError, ValueError) as failure:
            return Outcome(False, f"the phone did not take it: {failure}")
        return Outcome(True, f"showing {expression}" + (f" with '{text}'" if text else ""))

    def _wait_for_head(
        self, pan: float, tilt: float, current: dict[str, Any] | None = None
    ) -> tuple[bool, dict[str, Any]]:
        """Wait until neck_pan and neck_tilt settle within HEAD_TOLERANCE, up to slew time plus settling margin."""
        status = current or self.status()
        servos = _finite_servos(status.get("servos"))
        dp = abs(servos.get("neck_pan", 0.0) - pan)
        dt = abs(servos.get("neck_tilt", 0.0) - tilt)
        # SERVO_SPEED = 2.0 rad/s; allow slew + 0.6 s settling, at least 0.8 s and at most 2.0 s
        budget = min(max(max(dp, dt) / 2.0 + 0.6, 0.8), 2.0)
        deadline = status["time"] + budget
        while True:
            servos = _finite_servos(status.get("servos"))
            if (
                abs(servos.get("neck_pan", math.inf) - pan) <= HEAD_TOLERANCE
                and abs(servos.get("neck_tilt", math.inf) - tilt) <= HEAD_TOLERANCE
            ):
                return True, status
            if status["time"] >= deadline:
                return False, status
            status = self._wait(min(POLL, max(deadline - status["time"], 0.02)), since=status)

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
        applied = reply["applied"]
        target_pan, target_tilt = float(applied["neck_pan"]), float(applied["neck_tilt"])
        settled, status = self._wait_for_head(target_pan, target_tilt)
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            return Outcome(
                False,
                "no current reading of the neck angles, so the head move cannot be confirmed. Check get_status",
            )
        pan = math.degrees(servos["neck_pan"])
        tilt = math.degrees(servos["neck_tilt"])
        within_sag = (
            abs(servos["neck_pan"] - target_pan) <= HEAD_SAG_TOLERANCE
            and abs(servos["neck_tilt"] - target_tilt) <= HEAD_SAG_TOLERANCE
        )
        if not (settled or within_sag):
            return Outcome(
                False,
                f"the head did not settle at pan {math.degrees(target_pan):.0f}, "
                f"tilt {math.degrees(target_tilt):.0f} degrees (reads pan {pan:.0f}, tilt {tilt:.0f}). "
                "Check servo_faults in get_status",
                {"pan": pan, "tilt": tilt},
            )
        return Outcome(True, f"head at pan {pan:.0f}, tilt {tilt:.0f} degrees", {"pan": pan, "tilt": tilt})

    def stop(self) -> Outcome:
        reply = self.link.call("stop")
        if not (isinstance(reply, dict) and reply.get("ok")):
            return Outcome(False, f"the daemon did not confirm the stop: {reply}")
        return Outcome(True, "every actuator is damped")

    @_abortable
    def stand(self) -> Outcome:
        base = self._skill.base
        nested = getattr(self._skill, "depth", 1) > 1
        if nested:
            # Verify no safety trip arrived during recent camera/phone I/O before asking daemon to stand (tk1-skills-mcp-1).
            self.status()
        guard: dict[str, int] = {}
        if isinstance(base.get("stop_count"), int):
            guard["stop_count"] = base["stop_count"]
        if isinstance(base.get("epoch"), int):
            guard["epoch"] = base["epoch"]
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
        if not nested and "epoch" in reply:  # this top-level stand's own reset moved the epoch: watch from here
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

    def _level_check(
        self, status: dict[str, Any], ahead: float, aside: float = 0.0
    ) -> tuple[float | None, list[tuple[float, float, float, float]]]:
        """LEVEL_TILT overhead check returning `(definite_hit, pending_clusters)`.

        `pending_clusters` holds narrow off-corridor `(x_front, x_back, y_lo, y_hi)` clusters in `near_end..far`
        whose support was unresolved ONLY because LEVEL_TILT's bottom row clipped off the table front below them.
        `_check_overhead` resolves `pending_clusters` with an aimed confirmation look before starting the walk
        (OPUS-R4-2); direct `_path_blocked(..., level=True)` callers fail closed over both."""
        if self.cameras is None:
            return None, []
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            raise CameraUnavailable("no current reading of the neck angles")
        asked = self._clock()
        depth, intrinsics = self.cameras.depth()
        if self._clock() - asked > SLOW_FRAME:
            status = self.status()
            servos = _finite_servos(status.get("servos"))
            if not all(name in servos for name in NECK):
                raise CameraUnavailable("no current reading of the neck angles")
        toe = DIMENSIONS.foot_toe
        down = status.get("gravity")
        stop_margin, overhead_top = _carried_walk_margins(status)
        far = toe + max(ahead, 0.0) + stop_margin
        goal = (ahead, aside)
        sent_pan = level_pan(goal)
        if abs(servos["neck_pan"] - sent_pan) > HEAD_TOLERANCE:
            raise CameraUnavailable(
                f"the head did not pan where it was sent (neck pan {servos['neck_pan']:.2f} rad, sent {sent_pan:.2f})"
            )
        corners = level_corners(None, ahead, servos | {"neck_pan": 0.0}, intrinsics, top_z=overhead_top)
        if not _in_view(corners, intrinsics):
            raise CameraUnavailable(
                f"the head is not level (neck tilt {servos['neck_tilt']:.2f} rad, pan {servos['neck_pan']:.2f}; "
                f"level is {LEVEL_TILT:.2f}, 0)"
            )
        corners = level_corners(goal, ahead, servos, intrinsics, top_z=overhead_top)
        if not _in_view(corners, intrinsics):
            raise CameraUnavailable(
                "the way to a goal this far to the side is out of the level camera's view, which looks for things "
                "at head height (turn to face the goal first)"
            )
        us, vs = np.array(corners).T
        band = depth[int(vs.min()) : int(vs.max()) + 1, int(us.min()) : int(us.max()) + 1]
        rows = len(band) // 2
        if np.isnan(depth).mean() > 0.5 or any(np.isnan(part).mean() > 0.5 for part in (band[:rows], band[rows:])):
            raise CameraUnavailable(
                "the depth camera reads nothing on most of the way at head height (glass, a dark or shiny surface, "
                "sunlight, something nearer than 0.2 m, or open space past its range)"
            )
        v, u = np.indices(depth.shape)
        points = pixel_to_base(u, v, depth, intrinsics, "depth", servos).reshape(-1, 3)
        fwd, left_axis, g = _level_frame(down)
        x_fwd = points @ fwd
        aside_of_lane = np.abs((points @ left_axis) - lane_offset(x_fwd, goal))
        lane = np.flatnonzero((x_fwd > toe) & (x_fwd < far) & (aside_of_lane < SWEPT_HALF_WIDTH))
        _mask_own_body(points, lane, status, servos)
        high = in_the_way(points, down, toe, far, band=(TABLETOP_TOP, overhead_top), goal=goal)
        near_end = min(far, toe + max(ahead, 0.0) + TOE_MARGIN)
        held = bool(status.get("held"))
        clearance = _carried_clearance(status) if held else None
        if held and clearance is None:
            # Unknown held object height: no tabletop prop exemption past near_end (OPUS-3, CARBON-R5-3).
            low_before = in_the_way(points, down, toe, far, band=(OVERHEAD_BAND[0], TABLETOP_TOP), goal=goal)
            hits = [h for h in (high, low_before) if h is not None]
            return (min(hits) if hits else None), []
        clear_top = clearance[0] if clearance is not None else WORK_TOP
        carried_hands = clearance[1] if clearance is not None else []
        low_band_lo = clear_top if clear_top < WORK_TOP else OVERHEAD_BAND[0]
        low_before = in_the_way(points, down, toe, near_end, band=(low_band_lo, TABLETOP_TOP), goal=goal)
        low_edge: float | None = None
        pending: list[tuple[float, float, float, float]] = []
        if far > near_end:
            x_h = points @ fwd
            y_raw = points @ left_axis
            y_h = y_raw - lane_offset(x_h, goal)
            z_h = DIMENSIONS.working_height - points @ g
            edge_mask = (
                (x_h > near_end)
                & (x_h < far)
                & (np.abs(y_h) < SWEPT_HALF_WIDTH)
                & (z_h > low_band_lo)
                & (z_h < TABLETOP_TOP)
            )
            clusters = _edge_clusters(x_h, y_h, edge_mask)
            if clusters:
                def _bottom_row_ray(u_col: float):
                    p0 = pixel_to_base(u_col, intrinsics.height - 1.0, 0.0, intrinsics, "depth", servos)
                    p1 = pixel_to_base(u_col, intrinsics.height - 1.0, 1.0, intrinsics, "depth", servos)
                    ray = p1 - p0
                    p0_x, p0_z = float(p0 @ fwd), DIMENSIONS.working_height - float(p0 @ g)
                    ray_x, ray_z = float(ray @ fwd), -float(ray @ g)

                    def x_clip_u(z: float) -> float:
                        return p0_x + ((z - p0_z) / ray_z) * ray_x if ray_z < -1e-6 else math.inf

                    def z_bottom_u(x: float) -> float:
                        return p0_z + ((x - p0_x) / ray_x) * ray_z if ray_x > 1e-6 else 0.0

                    return x_clip_u, z_bottom_u

                cam_pos = pixel_to_base(intrinsics.cx, intrinsics.cy, 0.0, intrinsics, "depth", servos)
                cam_xyz = (float(cam_pos @ fwd), float(cam_pos @ left_axis), DIMENSIONS.working_height - float(cam_pos @ g))
                lo_mask = np.isfinite(x_h) & (x_h > near_end)
                v_flat = v.reshape(-1)
                u_flat = u.reshape(-1)
                defer_bounds = _watch_defer_y_bounds(intrinsics, goal)
                blocking: list[float] = []
                for span, x_front, x_back, y_lo, y_hi in clusters:
                    if span >= TABLETOP_MAX_WIDTH:
                        blocking.append(x_front - toe)
                        continue
                    # Enforce carried-hand swept corridor before any tabletop exemption or WATCH deferral: a bottle in
                    # front of a carried hand can sit outside WATCH_TILT's frustum edge on short step-ups (CARBON-R5-3).
                    if carried_hands and _carried_hand_hit(ahead, x_front, y_lo, y_hi, carried_hands):
                        blocking.append(x_front - toe)
                        continue
                    c_mask = edge_mask & (y_h >= y_lo - 0.01) & (y_h <= y_hi + 0.01)
                    ok_direct, supports = _cluster_directly_supported(
                        x_h,
                        y_h,
                        y_raw,
                        z_h,
                        v_flat,
                        intrinsics.height,
                        cam_xyz,
                        toe,
                        far + 0.50,
                        lo_mask,
                        c_mask,
                        x_front,
                        x_back,
                        y_lo,
                        y_hi,
                    )
                    if ok_direct:
                        continue
                    # Support under x_front was not directly proven: check along the cluster's own image column
                    # whether support is genuinely frustum-clipped (NEON-R5-4).
                    u_c = float(np.median(u_flat[c_mask])) if np.any(c_mask) else intrinsics.cx
                    x_clip_u, z_bottom_u = _bottom_row_ray(u_c)
                    z_reached, touches_bottom = _cluster_vertical_base(
                        x_h, y_h, z_h, v_flat, intrinsics.height, x_front, x_back, y_lo, y_hi, z_h[c_mask]
                    )
                    clipped_zs = _clipped_table_heights(
                        x_h, y_h, z_h, x_front, x_back, y_lo, y_hi, supports, x_clip_u
                    )
                    is_clipped = any(
                        z_reached <= sz + 0.025 or (touches_bottom and z_bottom_u(x_front) > sz - 0.01)
                        for sz in clipped_zs
                    ) or (not supports and touches_bottom and z_bottom_u(x_front + 0.36) > WORK_HEIGHT)
                    if is_clipped:
                        if defer_bounds is not None and defer_bounds[0] <= y_lo and y_hi <= defer_bounds[1]:
                            continue  # safely inside WATCH_TILT's guaranteed-visible corridor
                        pending.append((x_front, x_back, y_lo, y_hi))
                        continue
                    blocking.append(x_front - toe)
                if blocking:
                    low_edge = min(blocking)
        hits = [h for h in (high, low_before, low_edge) if h is not None]
        return (min(hits) if hits else None), pending

    def _confirm_pending_cluster(
        self,
        ahead: float,
        aside: float,
        cluster: tuple[float, float, float, float],
    ) -> float | None:
        """Take one confirmation look aimed at an off-corridor clipped cluster `(x_front, x_back, y_lo, y_hi)` and
        resolve it strictly with `_cluster_directly_supported` (no clipped deferral; fails closed on unreadable view,
        aim failure, or any ungrounded / post / overhanging-bar geometry, OPUS-R4-1 / OPUS-R4-2 / OPUS-R4-7)."""
        p_xf, _p_xb, p_ylo, p_yhi = cluster
        toe = DIMENSIONS.foot_toe
        goal = (ahead, aside)
        y_base = float(lane_offset(p_xf, goal)) + 0.5 * (p_ylo + p_yhi)
        pan, tilt = _aim_for_cluster(p_xf, y_base)
        self._look_from(self.status(), tilt, pan)
        status = self.status()
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            return p_xf - toe
        # Allow up to 0.08 rad neck gravity sag (matching LEVEL_CHECK); exact framing is enforced by _in_view below.
        if abs(servos["neck_pan"] - pan) > 0.08 or abs(servos["neck_tilt"] - tilt) > 0.08:
            return p_xf - toe
        asked = self._clock()
        depth, intrinsics = self.cameras.depth()  # type: ignore[union-attr]
        if self._clock() - asked > SLOW_FRAME:
            status = self.status()
            servos = _finite_servos(status.get("servos"))
            if not all(name in servos for name in NECK):
                return p_xf - toe
        wh = DIMENSIONS.working_height
        check_corners = [
            base_to_pixel(np.array([p_xf, y_base + dy, z - wh]), intrinsics, "depth", servos)
            for dy in (-0.03, 0.03)
            for z in (WORK_HEIGHT + 0.03, TABLETOP_TOP - 0.01)
        ]
        if not _in_view(check_corners, intrinsics):
            return p_xf - toe
        us, vs = np.array(check_corners).T
        patch = depth[int(vs.min()) : int(vs.max()) + 1, int(us.min()) : int(us.max()) + 1]
        if patch.size == 0 or np.isnan(patch).mean() > 0.5:
            return p_xf - toe
        down = status.get("gravity")
        stop_margin, overhead_top = _carried_walk_margins(status)
        far = toe + max(ahead, 0.0) + stop_margin
        near_end = min(far, toe + max(ahead, 0.0) + TOE_MARGIN)
        v, u = np.indices(depth.shape)
        points = pixel_to_base(u, v, depth, intrinsics, "depth", servos).reshape(-1, 3)
        fwd, left_axis, g = _level_frame(down)
        x_fwd = points @ fwd
        aside_of_lane = np.abs((points @ left_axis) - lane_offset(x_fwd, goal))
        lane = np.flatnonzero((x_fwd > toe) & (x_fwd < far) & (aside_of_lane < SWEPT_HALF_WIDTH))
        _mask_own_body(points, lane, status, servos)
        held = bool(status.get("held"))
        clearance = _carried_clearance(status) if held else None
        if held and clearance is None:
            return p_xf - toe  # unknown held object height: fail closed on confirmation (OPUS-3, CARBON-R5-3)
        clear_top = clearance[0] if clearance is not None else WORK_TOP
        carried_hands = clearance[1] if clearance is not None else []
        low_band_lo = clear_top if clear_top < WORK_TOP else OVERHEAD_BAND[0]
        high = in_the_way(points, down, toe, far, band=(TABLETOP_TOP, overhead_top), goal=goal)
        low_before = in_the_way(points, down, toe, near_end, band=(low_band_lo, TABLETOP_TOP), goal=goal)
        hits = [h for h in (high, low_before) if h is not None]
        if hits:
            return min(hits)
        x_h = points @ fwd
        y_raw = points @ left_axis
        y_h = y_raw - lane_offset(x_h, goal)
        z_h = wh - points @ g
        edge_mask = (
            (x_h > near_end)
            & (x_h < far)
            & (np.abs(y_h) < SWEPT_HALF_WIDTH)
            & (z_h > low_band_lo)
            & (z_h < TABLETOP_TOP)
        )
        # Use a lower cluster threshold here because LEVEL_TILT already passed OBSTACLE_PIXELS and re-aiming toward
        # image center slightly reduces pinhole pixel stretch on borderline-height (0.63..0.65 m) bottle tips.
        clusters = _edge_clusters(x_h, y_h, edge_mask, min_pixels=30)
        overlapping = [c for c in clusters if c[4] >= p_ylo - 0.03 and c[3] <= p_yhi + 0.03]
        if not overlapping:
            return p_xf - toe  # cluster seen from level disappeared in confirm view: fail closed
        cam_pos = pixel_to_base(intrinsics.cx, intrinsics.cy, 0.0, intrinsics, "depth", servos)
        cam_xyz = (float(cam_pos @ fwd), float(cam_pos @ left_axis), wh - float(cam_pos @ g))
        lo_mask = np.isfinite(x_h) & (x_h > near_end)
        v_flat = v.reshape(-1)
        for span, x_front, x_back, y_lo, y_hi in overlapping:
            if span >= TABLETOP_MAX_WIDTH:
                return x_front - toe
            if carried_hands and _carried_hand_hit(ahead, x_front, y_lo, y_hi, carried_hands):
                return x_front - toe
            c_mask = edge_mask & (y_h >= y_lo - 0.01) & (y_h <= y_hi + 0.01)
            ok_direct, _ = _cluster_directly_supported(
                x_h,
                y_h,
                y_raw,
                z_h,
                v_flat,
                intrinsics.height,
                cam_xyz,
                toe,
                far + 0.50,
                lo_mask,
                c_mask,
                x_front,
                x_back,
                y_lo,
                y_hi,
            )
            if not ok_direct:
                return x_front - toe
        return None

    def _check_carried_hand_corridor(
        self,
        ahead: float,
        aside: float,
        hand: tuple[float, float, float],
        low_band_lo: float,
        *,
        unknown_height: bool = False,
    ) -> float | None:
        """Aimed pre-walk check for a carried hand's destination corridor when LEVEL_TILT clipped it off (CARBON-R5-3).

        On short/medium approaches (e.g. step-up `walk_to(0.20)`), a tabletop bottle in front of the carried hand
        (`y ≈ ±0.18 m`, `z = 0.60..0.75 m`) can lie below LEVEL_TILT's bottom row AND outside WATCH_TILT's right
        frustum border (because D435i sits +3.25 cm left). Aiming at the carried hand's swept box closes that blind
        spot while leaving opposite-side bottles and cleared tabletops unaffected."""
        toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
        goal = (ahead, aside)
        hand_x_front, hand_y, hand_y_span = hand
        pre_status = self.status()
        stop_margin, overhead_top = _carried_walk_margins(pre_status)
        far = toe + max(ahead, 0.0) + stop_margin
        near_end = min(far, toe + max(ahead, 0.0) + TOE_MARGIN)
        x_limit = min(far, toe + max(ahead, 0.0) + hand_x_front + 0.01)
        x_mid = 0.5 * (near_end + max(near_end, x_limit))
        y_base = float(lane_offset(x_mid, goal)) + hand_y
        y_pad = hand_y_span / 2.0 + 0.02
        z_target = 0.5 * (low_band_lo + TABLETOP_TOP)
        pan, tilt = _aim_for_cluster(x_mid, y_base, z_target=z_target)
        self._look_from(pre_status, tilt, pan)
        status = self.status()
        stop_margin, overhead_top = _carried_walk_margins(status)
        far = toe + max(ahead, 0.0) + stop_margin
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            return max(0.0, near_end - toe)
        if abs(servos["neck_pan"] - pan) > 0.08 or abs(servos["neck_tilt"] - tilt) > 0.08:
            return max(0.0, near_end - toe)
        asked = self._clock()
        depth, intrinsics = self.cameras.depth()  # type: ignore[union-attr]
        if self._clock() - asked > SLOW_FRAME:
            status = self.status()
            servos = _finite_servos(status.get("servos"))
            if not all(name in servos for name in NECK):
                return max(0.0, near_end - toe)
        check_corners = [
            base_to_pixel(np.array([x_mid, y_base + dy, z - wh]), intrinsics, "depth", servos)
            for dy in (-y_pad, y_pad)
            for z in (low_band_lo + 0.01, TABLETOP_TOP - 0.01)
        ]
        if not _in_view(check_corners, intrinsics):
            return max(0.0, near_end - toe)
        us, vs = np.array(check_corners).T
        patch = depth[int(vs.min()) : int(vs.max()) + 1, int(us.min()) : int(us.max()) + 1]
        if patch.size == 0 or np.isnan(patch).mean() > 0.5:
            return max(0.0, near_end - toe)
        down = status.get("gravity")
        v, u = np.indices(depth.shape)
        points = pixel_to_base(u, v, depth, intrinsics, "depth", servos).reshape(-1, 3)
        fwd, left_axis, g = _level_frame(down)
        x_fwd = points @ fwd
        aside_of_lane = np.abs((points @ left_axis) - lane_offset(x_fwd, goal))
        lane = np.flatnonzero((x_fwd > toe) & (x_fwd < far) & (aside_of_lane < SWEPT_HALF_WIDTH))
        _mask_own_body(points, lane, status, servos)
        high = in_the_way(points, down, toe, far, band=(TABLETOP_TOP, overhead_top), goal=goal)
        low_before = in_the_way(points, down, toe, near_end, band=(low_band_lo, TABLETOP_TOP), goal=goal)
        hits = [h for h in (high, low_before) if h is not None]
        if hits:
            return min(hits)
        if unknown_height:
            # Unknown held object height: any tabletop or obstacle >= WORK_HEIGHT in near_end..far blocks (OPUS-3).
            return in_the_way(points, down, toe, far, band=(WORK_HEIGHT, TABLETOP_TOP), goal=goal)
        x_h = points @ fwd
        y_raw = points @ left_axis
        y_h = y_raw - lane_offset(x_h, goal)
        z_h = wh - points @ g
        edge_mask = (
            (x_h > near_end)
            & (x_h < far)
            & (np.abs(y_h) < SWEPT_HALF_WIDTH)
            & (z_h > low_band_lo)
            & (z_h < TABLETOP_TOP)
        )
        for span, x_front, _x_back, y_lo, y_hi in _edge_clusters(x_h, y_h, edge_mask, min_pixels=30):
            if span >= TABLETOP_MAX_WIDTH:
                return x_front - toe
            if _carried_hand_hit(ahead, x_front, y_lo, y_hi, [hand]):
                return x_front - toe
        return None

    def _check_overhead(self, ahead: float, aside: float = 0.0) -> float | None:
        """Full pre-walk overhead check: LEVEL_TILT look plus aimed confirmation looks for any off-corridor clipped
        narrow clusters near the walk's end and any LEVEL-clipped carried-hand corridors (OPUS-R4-2, CARBON-R5-3)."""
        if self.cameras is None:
            return None
        self._look_from(self.status(), LEVEL_TILT, level_pan((ahead, aside)))
        status = self.status()
        definite, pending = self._level_check(status, ahead, aside=aside)
        toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
        unresolved = [p for p in pending if definite is None or (p[0] - toe) < definite]
        hits = [definite] if definite is not None else []
        for cluster in unresolved:
            resolved = self._confirm_pending_cluster(ahead, aside, cluster)
            if resolved is not None:
                hits.append(resolved)
        if not hits and status.get("held"):
            clearance = _carried_clearance(status)
            unknown_height = clearance is None
            if clearance is not None:
                clear_top, carried_hands = clearance
                low_band_lo = clear_top if clear_top < WORK_TOP else OVERHEAD_BAND[0]
            else:
                low_band_lo = OVERHEAD_BAND[0]
                angles = _finite_joint_angles(status.get("joints"))
                carried_hands = []
                for side, raw_w in (status.get("held") or {}).items():
                    width = _finite_number(raw_w)
                    if side in ("left", "right") and width is not None and width > 0.0:
                        held_up = _status_held_up(status, side)
                        roll = angles.get(f"{side}_wrist_roll", TUCK["wrist_roll"])
                        held_pt = kinematics.held(width)
                        poses = [carry_pose(side, roll)]
                        if all(name in angles for name in poses[0]) and angles[f"{side}_elbow"] <= -0.8:
                            poses.append({name: angles[name] for name in poses[0]})
                        for probe_h in (0.25, 0.40, MAX_HEIGHT):
                            p = _carry_pose_for_held(side, roll, width, probe_h, held_up=held_up)
                            if p is not None:
                                poses.append(p)
                        worst_box: tuple[float, float, float] | None = None
                        for p in poses:
                            hand_tf = kinematics._arm_poses(side, p)[1]
                            centre, _u, lo, hi = _held_cylinder_bounds(
                                hand_tf, held_pt, width, MAX_HEIGHT, held_up=held_up
                            )
                            cand_box = (float(hi[0]) - toe, float(centre[1]), float(hi[1] - lo[1]))
                            if worst_box is None or cand_box[0] > worst_box[0]:
                                worst_box = cand_box
                        if worst_box is not None:
                            carried_hands.append(worst_box)
            if carried_hands:
                servos = _finite_servos(status.get("servos"))
                # Use conservative 39.5 deg narrowest D435i FOV to decide whether LEVEL_TILT already saw the hand box.
                intr_min = Intrinsics.from_fov(640, 480, 39.5)
                stop_margin, _ = _carried_walk_margins(status)
                far = toe + max(ahead, 0.0) + stop_margin
                near_end = min(far, toe + max(ahead, 0.0) + TOE_MARGIN)
                goal = (ahead, aside)
                for hand in carried_hands:
                    hand_x_front, hand_y, hand_y_span = hand
                    x_limit = min(far, toe + max(ahead, 0.0) + hand_x_front + 0.01)
                    x_mid = 0.5 * (near_end + max(near_end, x_limit))
                    y_base = float(lane_offset(x_mid, goal)) + hand_y
                    y_pad = hand_y_span / 2.0 + 0.02
                    lvl_corners = [
                        base_to_pixel(np.array([x_mid, y_base + dy, z - wh]), intr_min, "depth", servos)
                        for dy in (-y_pad, y_pad)
                        for z in (low_band_lo + 0.01, TABLETOP_TOP - 0.01)
                    ]
                    if unknown_height or not _in_view(lvl_corners, intr_min):
                        resolved = self._check_carried_hand_corridor(
                            ahead, aside, hand, low_band_lo, unknown_height=unknown_height
                        )
                        if resolved is not None:
                            hits.append(resolved)
        return min(hits) if hits else None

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
        if level:
            definite, pending = self._level_check(status, ahead, aside=aside)
            toe = DIMENSIONS.foot_toe
            hits = [definite] if definite is not None else []
            hits.extend(p[0] - toe for p in pending)
            return min(hits) if hits else None
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            raise CameraUnavailable("no current reading of the neck angles")
        asked = self._clock()
        depth, intrinsics = self.cameras.depth()
        if self._clock() - asked > SLOW_FRAME:
            # A frame that came late shows the body as it stood then, not as the status read before it: a 0.8 s stall
            # mid-step read the floor 3 to 5 cm high and stopped an empty walk for it (Neon re-check 2026-12-02,
            # tk1-skills-1 F5)
            status = self.status()
            servos = _finite_servos(status.get("servos"))
            if not all(name in servos for name in NECK):
                raise CameraUnavailable("no current reading of the neck angles")
        toe = DIMENSIONS.foot_toe
        down = status.get("gravity")
        stop_margin, overhead_top = _carried_walk_margins(status)
        brake_dist = _brake_distance(stop_margin)
        far = toe + max(ahead, 0.0) + stop_margin
        goal = (ahead, aside)
        corners = [
            base_to_pixel(np.array([x, lane_offset(x, goal) + y, -DIMENSIONS.working_height]), intrinsics, "depth", servos)
            for x in (watch_near(intrinsics), toe + brake_dist)
            for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
        ]
        if any(c is None or not (0 <= c[0] < intrinsics.width and 0 <= c[1] < intrinsics.height) for c in corners):
            slant = math.degrees(math.atan2(aside, max(ahead, 1e-3)))
            where = (
                "ahead"
                if abs(lane_offset(toe + brake_dist, goal)) < 0.01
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
        far = min(far, toe + brake_dist)
        fwd, left_axis, g = _level_frame(down)
        x_fwd = points @ fwd
        aside_of_lane = np.abs((points @ left_axis) - lane_offset(x_fwd, goal))
        lane = np.flatnonzero((x_fwd > toe) & (x_fwd < far) & (aside_of_lane < SWEPT_HALF_WIDTH))
        _mask_own_body(points, lane, status, servos)
        nearest = in_the_way(points, down, toe, far, band=(OBSTACLE_BAND[0], overhead_top), goal=goal)
        if nearest is None:
            return None
        near_end = min(far, toe + max(ahead, 0.0) + TOE_MARGIN)
        if status.get("held"):
            # Only approach to TOE_MARGIN while carrying when every held object's known bottom clears the table with
            # CARRY_BOB_MARGIN (OPUS-3). Tall or unknown-height carried objects keep full STOP_MARGIN. Narrow tabletop
            # props past near_end are exempted only when a work-table surface supports them and they stay clear of
            # every carried hand's swept corridor (NEON-R1-6, CARBON-3, OPUS-R4-1, OPUS-R4-7, CARBON-R7-2, OPUS-R7-3).
            clearance = _carried_clearance(status)
            if clearance is None:
                return nearest
            clear_top, carried_hands = clearance
            if in_the_way(points, down, toe, far, band=(TABLETOP_TOP, overhead_top), goal=goal) is not None:
                return nearest
            if in_the_way(points, down, toe, near_end, band=(clear_top, TABLETOP_TOP), goal=goal) is not None:
                return nearest
            if far > near_end:
                x_h = points @ fwd
                y_raw = points @ left_axis
                y_h = y_raw - lane_offset(x_h, goal)
                z_h = DIMENSIONS.working_height - points @ g
                edge_mask = (
                    (x_h > near_end)
                    & (x_h < far)
                    & (np.abs(y_h) < SWEPT_HALF_WIDTH)
                    & (z_h > clear_top)
                    & (z_h < TABLETOP_TOP)
                )
                clusters = _edge_clusters(x_h, y_h, edge_mask)
                if clusters:
                    cam_pos = pixel_to_base(intrinsics.cx, intrinsics.cy, 0.0, intrinsics, "depth", servos)
                    cam_xyz = (
                        float(cam_pos @ fwd),
                        float(cam_pos @ left_axis),
                        DIMENSIONS.working_height - float(cam_pos @ g),
                    )
                    lo_mask = np.isfinite(x_h) & (x_h > near_end)
                    v_flat = v.reshape(-1)
                    for span, x_front, x_back, y_lo, y_hi in clusters:
                        if span >= TABLETOP_MAX_WIDTH:
                            return nearest
                        c_mask = edge_mask & (y_h >= y_lo - 0.01) & (y_h <= y_hi + 0.01)
                        ok_direct, _ = _cluster_directly_supported(
                            x_h,
                            y_h,
                            y_raw,
                            z_h,
                            v_flat,
                            intrinsics.height,
                            cam_xyz,
                            toe,
                            far + 0.30,
                            lo_mask,
                            c_mask,
                            x_front,
                            x_back,
                            y_lo,
                            y_hi,
                        )
                        if not ok_direct:
                            return nearest
                        if _carried_hand_hit(ahead, x_front, y_lo, y_hi, carried_hands):
                            return nearest
        else:
            # Empty-handed: wide surfaces, floor posts in front of tables, or overhanging bars above tables keep
            # STOP_MARGIN even at short range where LEVEL_TILT did not see below 0.76 m (CARBON-3, OPUS-R4-1, OPUS-R4-7).
            if in_the_way(points, down, toe, far, band=(TABLETOP_TOP, OBSTACLE_BAND[1]), goal=goal) is not None:
                return nearest
            if far > near_end:
                x_h = points @ fwd
                y_raw = points @ left_axis
                y_h = y_raw - lane_offset(x_h, goal)
                z_h = DIMENSIONS.working_height - points @ g
                edge_mask = (
                    (x_h > near_end)
                    & (x_h < far)
                    & (np.abs(y_h) < SWEPT_HALF_WIDTH)
                    & (z_h > OVERHEAD_BAND[0])
                    & (z_h < TABLETOP_TOP)
                )
                clusters = _edge_clusters(x_h, y_h, edge_mask)
                if clusters:
                    cam_pos = pixel_to_base(intrinsics.cx, intrinsics.cy, 0.0, intrinsics, "depth", servos)
                    cam_xyz = (
                        float(cam_pos @ fwd),
                        float(cam_pos @ left_axis),
                        DIMENSIONS.working_height - float(cam_pos @ g),
                    )
                    lo_mask = np.isfinite(x_h) & (x_h > near_end)
                    v_flat = v.reshape(-1)
                    for span, x_front, x_back, y_lo, y_hi in clusters:
                        if span >= TABLETOP_MAX_WIDTH:
                            return nearest
                        c_mask = edge_mask & (y_h >= y_lo - 0.01) & (y_h <= y_hi + 0.01)
                        ok_direct, _ = _cluster_directly_supported(
                            x_h,
                            y_h,
                            y_raw,
                            z_h,
                            v_flat,
                            intrinsics.height,
                            cam_xyz,
                            toe,
                            far + 0.30,
                            lo_mask,
                            c_mask,
                            x_front,
                            x_back,
                            y_lo,
                            y_hi,
                        )
                        if not ok_direct:
                            return nearest
        # walking forward to a work table: a table face may come within TOE_MARGIN of the toes, a low thing may not (RR1)
        low = _not_a_face(points, down, toe, far, goal)
        if low is not None:
            return low
        return nearest if nearest < max(ahead, 0.0) + TOE_MARGIN else None

    def _halt(
        self,
        detail: str,
        position: np.ndarray,
        yaw: float = 0.0,
        *,
        shift_parked: bool = True,
    ) -> Outcome:
        """End a walk short of its goal standing still, as a finished one ends, so pick, place or a look can follow."""
        self.link.call("set_velocity")
        moved = abs(float(position[0])) > 1e-3 or abs(float(position[1])) > 1e-3 or abs(float(yaw)) > 1e-3
        if shift_parked and self._parked and moved:
            self._shift_parked_spots(position, yaw)
        settled = self.stand()
        if self._parked and moved and settled.ok:
            self._stow_empty_arms(self.status())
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
        servos = _finite_servos(status.get("servos"))
        pan_now = servos.get("neck_pan")
        tilt_now = servos.get("neck_tilt")
        if (
            pan_now is not None
            and tilt_now is not None
            and abs(pan_now - pan) < HEAD_TOLERANCE
            and abs(tilt_now - tilt) < HEAD_TOLERANCE
        ):
            return
        self._send("set_servos", angles={"neck_pan": pan, "neck_tilt": tilt})
        self._wait_for_head(pan, tilt, current=status)

    def _let_go(self, side: str) -> None:
        """Forget what a hand held: the daemon's record of it and the arm's feed-forward for its weight."""
        self._held_up.pop(side, None)  # type: ignore[arg-type]
        self._held_max_h.pop(side, None)  # type: ignore[arg-type]
        self._send("set_payload", side=side, kg=0.0)
        self._send("set_held", side=side)

    def _dropped(self, status: dict[str, Any], sides: list[str]) -> list[str]:
        """Which of `sides`, each holding something when a skill began, has dropped it since (review 2026-12-01,
        TKS-1): the daemon's debounced _watch_grips clears held and lists the side in 'dropped'."""
        held = status.get("held") or {}
        dropped = set(status.get("dropped") or ())
        return [side for side in sides if side not in held and side in dropped]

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
        if not abs(math.radians(heading_degrees)) <= MAX_TURN + 1e-6:  # fails closed for NaN (tk1-skills-mcp-4)
            return Outcome(False, "at most 90 degrees per call")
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
        holonomic_pre = float((before.get("max_speed") or (0.0, 0.0, 0.0))[1]) > 0.0
        # Non-holonomic wheels steer via bearing = atan2(left, forward), inducing large yaw sweeps even for small
        # lateral offsets; require strictly straight backing on wheels (NEON-R10-2).
        straight_back = forward < -0.05 and (
            abs(left) <= 0.01 and abs(heading_degrees) <= 1.0
            if holonomic_pre
            else abs(left) <= 1e-4 and abs(heading_degrees) <= 1e-3
        )
        if any(before.get("max_speed") or ()) and before.get("safety") == "running" and before.get("behaviour") != "idle":
            self._fold_held_arms(before)  # a hand holding something walks with its arm folded to the body (R1L-1)
            can_back_clear: set[Side] = set()
            if straight_back and self._parked:
                # Backing straight away pulls an arm parked clear of gait sway away from a front tabletop obstacle
                # before stowing (CARBON-R8-3, OPUS-R8-1, NEON-R10-2); refuse if sway, yaw, or coast would brush it.
                extra_sway = abs(left) + 0.45 * math.sin(math.radians(abs(heading_degrees)))
                sway_y = (0.05 if holonomic_pre else 0.015) + extra_sway
                coast_pre = COAST if holonomic_pre else (min(WALK_SPEED, 1.5 * (-forward)) ** 2) / (2.0 * Wheels.ACCELERATION)
                back_dist_pre = -forward + ARRIVED + coast_pre
                for p_side, (p_spot, p_w, p_h) in self._parked.items():
                    if _straight_back_clear(
                        p_side,
                        self._arm_angles(p_side),
                        p_spot,
                        p_w,
                        p_h,
                        back_dist=back_dist_pre,
                        sway_y=sway_y,
                    ):
                        can_back_clear.add(p_side)
            parked = self._stow_empty_arms(before, skip=can_back_clear or None)
            if parked:
                named = " and ".join(f"the {s} arm" for s in parked)
                hint = _parked_hint(before, straight_back=straight_back)
                return Outcome(
                    False,
                    f"cannot stow {named} without hitting an object it is parked beside; {hint}",
                    {"parked": parked},
                )
            # The obstacle checks see only where the head points: what hangs over the way from level, once (CRS-3),
            # the floor ahead from full tilt (TKS-2), behind with the head level (TKS-4).
            if forward > 0.05 and self.cameras is not None:
                try:
                    overhead = self._check_overhead(forward, left)
                except CameraUnavailable as error:
                    return Outcome(False, f"did not start: {error}, so what hangs over the way ahead cannot be checked")
            if forward >= 0.0 and distance >= ARRIVED and self.cameras is not None:
                self._look_from(self.status(), WATCH_TILT, watch_pan((forward, left)))
                if forward > 0.0 and abs(left) > SIDE_STEP:
                    try:
                        blocked_now = self._path_blocked(self.status(), forward, aside=left)
                    except CameraUnavailable as error:
                        return Outcome(False, f"did not start: {error}, so the way ahead cannot be checked")
                    if blocked_now is not None:
                        return Outcome(False, f"did not start: something is {blocked_now:.2f} m ahead of its toes")
            elif forward < 0.0 and distance >= ARRIVED and self.phone is not None:
                # Any step back, not only one past BACK_STEP: tilted down the rear LiDAR looks at the ceiling and read
                # that as nothing behind (Neon review 2026-12-02, minor)
                self._look_from(self.status(), 0.0)
        refused = self._ensure_walking()
        if refused:
            return Outcome(False, refused)
        status = self.status()
        raw_gait = status.get("gait_forward")
        gait_forward = float(raw_gait) if raw_gait is not None else GAIT_FORWARD
        start_yaw, last_time = status["yaw"], status["time"]
        # Legs step sideways; a wheeled base cannot, so it turns toward the goal and drives.
        holonomic = status["max_speed"][1] > 0.0
        top_coast = COAST if holonomic else WALK_SPEED**2 / (2.0 * Wheels.ACCELERATION)  # metres after a hold at full speed
        position = np.zeros(2)
        yaw = 0.0
        parked_shifted = False

        def _sync_parked_motion(pos: np.ndarray | None = None) -> None:
            nonlocal parked_shifted
            if parked_shifted or not self._parked:
                return
            use_pos = position if pos is None else pos
            if abs(float(use_pos[0])) > 1e-3 or abs(float(use_pos[1])) > 1e-3 or abs(float(yaw)) > 1e-3:
                self._shift_parked_spots(use_pos, yaw)
                parked_shifted = True

        def _stop_walk(detail: str, pos: np.ndarray | None = None) -> Outcome:
            use_pos = position if pos is None else pos
            _sync_parked_motion(use_pos)
            return self._halt(detail, use_pos, yaw, shift_parked=False)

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
            return _stop_walk("no heading from the IMU, so the robot cannot steer. Check get_status", position)
        # Obstacles are checked the way the robot is driving: ahead going forward, behind backing up, from ARRIVED up.
        moving = math.copysign(1.0, forward) if abs(forward) >= ARRIVED else 0.0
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
        try:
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
                    return _stop_walk(f"stopped: {error}, so the way {way} cannot be checked", position)
                if blocked is None and moving > 0.0 and overhead is not None:
                    stop_margin_now, _ = _carried_walk_margins(status)
                    if overhead - position[0] < _brake_distance(stop_margin_now):
                        blocked = overhead - float(position[0])  # seen from level before the walk, where it was then
                if blocked is not None:
                    edge = "ahead of its toes" if moving > 0.0 else "behind its heels"
                    return _stop_walk(f"stopped: something is {blocked:.2f} m {edge}", position)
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
                    stopped = _stop_walk(f"stopped: {said}: look for it", position)
                    return Outcome(False, stopped.detail, {**(stopped.data or {}), "dropped": gone})
                if status.get("loop_overloaded"):  # SN2-3: the gait cannot keep time; stop and stand
                    self.link.call("set_velocity")
                    _sync_parked_motion()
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
                    step = step * np.array([gait_forward, 1.0])
                commanded_travel += float(np.linalg.norm(step))
                told_since += float(np.linalg.norm(step))
                if commanded_travel > distance + TRAVEL_MARGIN:
                    return _stop_walk(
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
                scale = np.array([gait_forward if holonomic and holding[0] > 0.0 else 1.0, 1.0])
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
                    return _stop_walk(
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
                        if jump > min(walk_reach(began, ended, read_at, read_until, top_coast, gait_forward), told) + JUMP:
                            return _stop_walk(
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
                        return _stop_walk("stopped: lost the IMU heading while walking", position)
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
                    return _stop_walk("timed out before reaching the goal", position)
                past = forward - position[0] if forward < 0.0 else position[0] - forward
                if not settled and past > DRIFT:
                    # Past the goal: going back would step the other way with the head set for this way, tilted down
                    # where the rear LiDAR sees the ceiling or level where the floor ahead is out of view, and a jump in
                    # the tracking walked the robot back into a cabinet (Neon re-check 2026-12-02, tk1-skills-1 F1). Judged
                    # along the walk in its start frame and both ways: across the robot's turning heading a side step read
                    # as past its goal, and a walk back was not judged at all (tk1-skills-6 F3). Less than DRIFT is stepped
                    # back to unwatched, as the feet go back only where they stood. A side step is judged forward of its
                    # line, where the head looks down: x-drift on one walked 0.3 m back blind (tk1-skills-7 F5).
                    return _stop_walk(
                        f"stopped: its position reading put it {past:.2f} m past the goal, and it does not walk back "
                        "unwatched. Look again",
                        position,
                    )
                if settled and np.linalg.norm(remaining) > DRIFT:
                    return _stop_walk(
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
                reversing_drift = (forward < 0.0 and float(velocity[0]) > 0.0) or (
                    forward >= 0.0 and float(velocity[0]) < 0.0
                )
                moving = (
                    0.0
                    if settled or reversing_drift or abs(velocity[0]) < 0.05
                    else math.copysign(1.0, float(velocity[0]))
                )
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
                        return _stop_walk(f"stopped: {refused}", position)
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
                remaining = remaining - onward * np.array([gait_forward if holonomic and onward[0] > 0.0 else 1.0, 1.0])
        except BaseException:
            with contextlib.suppress(Exception):
                self.link.call("set_velocity")
            raise
        finally:
            with contextlib.suppress(DaemonNotAnswering, OSError, RuntimeError):
                _sync_parked_motion()
        self.link.call("set_velocity")
        how = "by the phone's tracking" if origin is not None else "by dead reckoning"
        if blind > 0.0:
            # The outcome said 'by the phone's tracking' whenever the walk began on it, however much of it the phone
            # then missed (Fable R4 R4-SN-11). A position that was dead-reckoned part of the way is worth a look.
            how += f" except for {blind:.1f} s by dead reckoning, when the phone gave no pose"
        travelled = {"travelled": position.tolist(), "dead_reckoned_seconds": round(blind, 2)}
        # R2-5, AR2-7: settle and stand here, so the next call never stands mid-step and the legs do not wait braced.
        settled = self.stand()
        if self._parked and parked_shifted and settled.ok:
            self._stow_empty_arms(self.status())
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
        valid = window[np.isfinite(window) & (window > 0.0)]
        if valid.size == 0:
            return Outcome(False, "no depth reading at that pixel. Pick a point on the object's surface.")
        servos = _finite_servos(self.status().get("servos"))
        if not all(name in servos for name in NECK):
            return Outcome(False, "no current reading of the neck angles, so the camera's pose is unknown. Check get_status")
        point = pixel_to_base(u, v, float(np.median(valid)), intrinsics, "depth", servos)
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
        servos = _finite_servos(status.get("servos"))
        try:
            if self.phone is None:
                raise RuntimeError("no phone is on the head")
            if not all(name in servos for name in NECK):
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
        clean = _finite_servos(servos)
        if pose is None or not np.all(np.isfinite(pose)) or not all(name in clean for name in NECK):
            return None  # a bad ARKit frame or no neck reading: fall back to dead reckoning rather than steer on it
        try:
            return base_on_floor(pose, clean)
        except ValueError:
            return None

    def _transit_arm(
        self,
        side: Side,
        goal: dict[str, float],
        grip: np.ndarray = kinematics.GRIP_OFFSET,
        seconds: float = 2.0,
        *,
        detour: dict[str, float] | None = None,
    ) -> None:
        """Move an arm across a transit (tuck -> high, lifted -> carry, carry -> above), inserting an elbow-out
        intermediate waypoint when the straight joint-space move would brush the torso chassis or head. If no direct
        or single-waypoint clear path exists, tries routing through `detour` (or base `carry_pose`); refuses rather
        than driving into the body (Audit 2026-12-07, OPUS-8.1, NEON-R8-4, CARBON-R8-1)."""
        current = self._arm_angles(side)
        if not kinematics.path_in_torso(side, current, goal, grip):
            self._move_arm(side, goal, _arm_slew_seconds(current, goal, seconds))
            return
        via = kinematics.clear_waypoint(side, current, goal, grip)
        if via is not None:
            self._move_arm(side, via, _arm_slew_seconds(current, via, 1.5))
            self._move_arm(side, goal, _arm_slew_seconds(via, goal, seconds))
            return
        tuck = carry_pose(side, current.get(f"{side}_wrist_roll", TUCK["wrist_roll"])) if detour is None else detour
        if kinematics.transit_clear(side, current, tuck, grip) and kinematics.transit_clear(side, tuck, goal, grip):
            prev = current
            via_in = kinematics.clear_waypoint(side, current, tuck, grip)
            if via_in is not None:
                self._move_arm(side, via_in, _arm_slew_seconds(prev, via_in, 1.5))
                prev = via_in
            self._move_arm(side, tuck, _arm_slew_seconds(prev, tuck, 1.5))
            prev = tuck
            via_out = kinematics.clear_waypoint(side, tuck, goal, grip)
            if via_out is not None:
                self._move_arm(side, via_out, _arm_slew_seconds(prev, via_out, 1.5))
                prev = via_out
            self._move_arm(side, goal, _arm_slew_seconds(prev, goal, seconds))
            return
        raise Refused(f"no collision-free transit for the {side} arm (direct move and detours brush the torso or head)")

    def _other_arm_avoidance(
        self,
        side: Side,
        status: Mapping[str, Any],
        *,
        ignore_parked_match: Callable[[np.ndarray, float | None, float | None], bool] | None = None,
    ) -> tuple[
        bool,
        str,
        tuple[tuple[np.ndarray, float, float], ...],
        dict[str, float] | None,
        tuple[np.ndarray, np.ndarray] | None,
    ]:
        """Collect stationary opposite-arm geometry and obstacle cylinders whenever `other_side` is parked, holding an
        object (dual-hand), or physically extended (`not _is_stowed_empty`). Fails closed (`ok=False`) when a parked,
        held, or partially-reported opposite arm's joint angles are unreadable (NEON-R12-3, NEON-R13-1, CARBON-R13-3,
        CARBON-R13-4)."""
        other_side: Side = "right" if side == "left" else "left"
        holding = status.get("held") or {}
        in_parked = other_side in self._parked
        in_held = other_side in holding
        raw_joints = status.get("joints")
        other_required = (*kinematics.joint_names(other_side), f"{other_side}_wrist_roll")
        any_other_listed = isinstance(raw_joints, Mapping) and any(n in raw_joints for n in other_required)
        other_snap = _parked_arm_snapshot(other_side, status)
        if in_parked or in_held:
            kind = "parked" if in_parked else "held"
            if other_snap is None:
                return False, kind, (), None, None
            other_angles, other_pts = other_snap
            obs: list[tuple[np.ndarray, float, float]] = []
            if in_parked:
                p_spot_o, p_w_o, p_h_o = self._parked[other_side]
                if ignore_parked_match is None or not ignore_parked_match(p_spot_o, p_w_o, p_h_o):
                    obs.append(
                        (
                            p_spot_o,
                            MAX_WIDTH if p_w_o is None else float(p_w_o),
                            MAX_HEIGHT if p_h_o is None else float(p_h_o),
                        )
                    )
            if in_held:
                raw_ow = _finite_number(holding.get(other_side))
                other_w = MAX_WIDTH if (raw_ow is None or raw_ow <= 0.0) else float(raw_ow)
                raw_oh = _finite_number((status.get("held_heights") or {}).get(other_side))
                other_h = (
                    float(raw_oh)
                    if (raw_oh is not None and raw_oh > 0.0)
                    else self._held_max_h.get(other_side, MAX_HEIGHT)
                )
                other_up = _status_held_up(status, other_side)
                if other_up is None:
                    other_up = self._held_up.get(other_side)
                other_hand_tf = kinematics._arm_poses(other_side, other_angles)[1]
                o_centre, o_u, o_lo, o_hi = _held_cylinder_bounds(
                    other_hand_tf, kinematics.held(other_w), other_w, other_h, held_up=other_up
                )
                o_span_xy = max(other_w, float(o_hi[0] - o_lo[0]), float(o_hi[1] - o_lo[1]))
                o_span_z = max(other_h if abs(float(o_u[2])) >= 0.95 else float(o_hi[2] - o_lo[2]), 0.01)
                obs.append((o_centre, o_span_xy, o_span_z))
            return True, kind, tuple(obs), other_angles, other_pts
        if other_snap is None:
            if any_other_listed:
                return False, "extended", (), None, None
            return True, "", (), None, None
        other_angles, other_pts = other_snap
        if not _is_stowed_empty(other_side, other_angles):
            return True, "extended", (), other_angles, other_pts
        return True, "", (), None, None

    def _fold_held_arms(
        self,
        status: dict[str, Any],
        sides: tuple[Side, ...] = ("left", "right"),
        *,
        z_table: float | None = None,
        tall_upright: bool = False,
        avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
        other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
        max_heights: Mapping[Side, float] | None = None,
    ) -> None:
        """Before walking or raising a hanging held hand for place, bring the selected held arm(s) to their carry pose
        (R1L-1, CARBON-R4-4, W4-PP-M2, OPUS-R6-2, NEON-R6-3, NEON-R8-5, CARBON-R8-2, CARBON-R12-1, NEON-R12-1,
        OPUS-R13-2, NEON-R13-1, NEON-R13-2, CARBON-R13-3).
        Hanging arms below `HANGING_FOLD_Z` and behind `HANGING_FOLD_X` pull the shoulder back via `_tuck_back_waypoints`
        first; over-table arms carrying tall or unknown-height objects fold into a height-cleared carry pose (using
        recorded height, stored `_held_max_h`, or `MAX_HEIGHT`, lifting first if needed) or refuse rather than dragging
        across the tabletop or opposite parked/held/extended arms."""
        cur_status = status
        moved_any = False
        for side in sides:
            if moved_any:
                cur_status = self.status()
            held = cur_status.get("held") or {}
            if side not in held:
                continue
            held_heights = cur_status.get("held_heights") or {}
            angles = _finite_joint_angles(cur_status.get("joints"))
            width = _finite_number(held[side])
            if width is None or width <= 0.0:
                raise Refused(f"no finite held width for the {side} hand")
            height = _finite_number(held_heights.get(side))
            if height is not None and height > 0.0:
                eff_h = float(height)
            else:
                mh = (max_heights or {}).get(side)
                if mh is None:
                    mh = self._held_max_h.get(side)
                eff_h = float(mh) if (mh is not None and math.isfinite(mh) and mh > 0.0) else MAX_HEIGHT
            held_up = _status_held_up(cur_status, side)
            if held_up is None:
                held_up = self._held_up.get(side)
            roll = angles.get(f"{side}_wrist_roll", TUCK["wrist_roll"])
            pose = (
                _place_carry_pose(side, angles, width, height, held_up=held_up, tall_upright=True, max_height=eff_h)
                if tall_upright
                else _carry_pose_for_held(side, roll, width, eff_h, held_up=held_up)
            )
            if pose is None:
                raise Refused(f"cannot fold the {side} arm clear of the tabletop; place it first")
            there = all(abs(angles.get(name, math.inf) - angle) < CARRY_TOLERANCE for name, angle in pose.items())
            if not there:
                side_obs = avoid_obstacles
                side_other_pts = other_arm_pts
                if not side_obs and side_other_pts is None:
                    other_side: Side = "right" if side == "left" else "left"
                    ok_o, kind_o, obs_o, _, pts_o = self._other_arm_avoidance(side, cur_status)
                    if not ok_o:
                        raise Refused(
                            f"cannot fold the {side} arm because the {kind_o or 'opposite'} {other_side} arm's "
                            "joint angles are unreadable"
                        )
                    side_obs, side_other_pts = obs_o, pts_o
                grip = kinematics.held(width)
                obs_h = MAX_HEIGHT if height is None else float(height)
                held_cyl = (grip, width, obs_h, held_up)

                def _obs_clear(
                    a: Mapping[str, float],
                    b: Mapping[str, float],
                    _side: Side = side,
                    _grip: np.ndarray = grip,
                    _held_cyl: tuple[np.ndarray, float, float, np.ndarray | None] = held_cyl,
                    _side_obs: Sequence[tuple[np.ndarray, float, float]] = side_obs,
                    _side_other_pts: tuple[np.ndarray, np.ndarray] | None = side_other_pts,
                ) -> bool:
                    if any(
                        _transit_hits_object(_side, a, b, sp, ow, oh, _grip, held_cyl=_held_cyl)
                        for sp, ow, oh in _side_obs
                    ):
                        return False
                    return not _transit_hits_arm(_side, a, b, _grip, _side_other_pts, held_cyl=_held_cyl)

                current = self._arm_angles(side)
                unstuck = _safe_sag_unstick_pose(
                    side, current, grip, width, eff_h, z_table=z_table, held_up=held_up
                )
                if unstuck is not None and (side_obs or side_other_pts is not None):
                    if any(
                        _path_hits_object(
                            side, current, unstuck, sp, ow, oh, grip, r_pad=0.008, z_pad=0.008, held_cyl=held_cyl
                        )
                        for sp, ow, oh in side_obs
                    ) or _path_hits_arm(side, current, unstuck, side_other_pts, held_cyl=held_cyl):
                        unstuck = None
                if unstuck is not None:
                    self._move_arm(side, unstuck, _arm_slew_seconds(current, unstuck, 0.6))
                    current = self._arm_angles(side)
                if _is_hanging_held_pose(side, current, grip, width=width, height=eff_h, held_up=held_up):
                    wps = _tuck_back_waypoints(
                        side,
                        current,
                        grip,
                        target=pose,
                        width=width,
                        height=eff_h,
                        held_up=held_up,
                        extra_obstacles=side_obs,
                        other_arm_pts=side_other_pts,
                        held_cyl=held_cyl,
                    )
                    if wps is None and not _hanging_fold_legs_clear(
                        side, [(current, pose)], grip, width, eff_h, held_up=held_up
                    ):
                        raise Refused(f"cannot fold the {side} arm clear of the tabletop; place it first")
                    chain: list[Mapping[str, float]] = [current, *(wps or ()), pose]
                    if (side_obs or side_other_pts is not None) and not all(
                        _obs_clear(a, b) for a, b in zip(chain, chain[1:], strict=False)
                    ):
                        raise Refused(f"cannot fold the {side} arm clear of the parked obstacle/arm")
                    prev = current
                    for wp in wps or ():
                        self._transit_arm(side, wp, grip, _arm_slew_seconds(prev, wp, 1.0), detour=pose)
                        prev = wp
                    self._transit_arm(side, pose, grip, detour=pose)
                else:
                    min_fold_z: float | None = None
                    if tall_upright:
                        cur_up_z = float(_object_up(side, current, held_up)[2])
                        pose_up_z = float(_object_up(side, pose, held_up)[2])
                        wrist_name = f"{side}_wrist_roll"
                        if (
                            cur_up_z < 0.70
                            or pose_up_z < 0.70
                            or abs(_wrap(current.get(wrist_name, pose[wrist_name]) - pose[wrist_name])) >= 0.9
                        ):
                            raise Refused(f"cannot fold the {side} arm upright without inverting the object")
                        min_fold_z = max(0.70, min(0.85, cur_up_z - 0.05, pose_up_z - 0.05))
                    grip_floor, bot_floor = _fold_table_floors(
                        side, current, grip, eff_h, width=width, held_up=held_up
                    )
                    if (
                        _held_transit_clears_table(
                            side, current, pose, grip, width, eff_h, grip_floor, bot_floor, held_up=held_up
                        )
                        and _obs_clear(current, pose)
                        and (
                            min_fold_z is None
                            or _transit_upright_ok(side, current, pose, grip, min_up_z=min_fold_z, held_up=held_up)
                        )
                    ):
                        self._transit_arm(side, pose, grip, detour=pose)
                    else:
                        lift = _fold_lift_pose(
                            side,
                            current,
                            pose,
                            grip,
                            width,
                            eff_h,
                            held_up=held_up,
                            extra_obstacles=side_obs,
                            other_arm_pts=side_other_pts,
                            min_up_z=min_fold_z,
                        )
                        if lift is None:
                            raise Refused(f"cannot fold the {side} arm clear of the tabletop; place it first")
                        self._transit_arm(side, lift, grip, _arm_slew_seconds(current, lift, 1.0), detour=pose)
                        self._transit_arm(side, pose, grip, detour=pose)
                moved_any = True
        self._reseat_held_grips(sides)

    def _reseat_held_grips(self, sides: tuple[Side, ...] = ("left", "right")) -> None:
        """Restore `GRIP_SQUEEZE` clamping margin when a carried object has settled slightly toward the scissor jaw
        tips during a fold or turn (reducing `live - target` below full `GRIP_SQUEEZE`), without ever closing on an
        empty gripper or exceeding `GRIP_SQUEEZE` past measured contact (NEON-R9-2)."""
        st = self.status()
        held = st.get("held") or {}
        grip_targets = st.get("grip_targets")
        servos = _finite_servos(st.get("servos"))
        if not held or not isinstance(grip_targets, dict):
            return
        updates: dict[str, float] = {}
        for side in sides:
            if side not in held:
                continue
            gripper = f"{side}_gripper"
            live = servos.get(gripper)
            cur_target = _finite_number(grip_targets.get(side, grip_targets.get(gripper)))
            if live is None or cur_target is None or not grip_holds(live, cur_target):
                continue
            new_target = max(GRIP_CLOSED, live - GRIP_SQUEEZE)
            if new_target < cur_target - 0.015:
                updates[gripper] = new_target
        if updates:
            self._send("set_servos", angles=updates)
            self._wait(0.2)

    def _shift_parked_spots(self, delta_xy: np.ndarray, yaw: float = 0.0) -> None:
        """Transform recorded parked-arm obstacle positions into the robot's new base frame after moving.

        Updates all sides locally before pushing to the daemon so a link error on the first arm never leaves the
        second arm stale in `self._parked` (NEON-R10-5, CARBON-R10-3)."""
        c, s = math.cos(-yaw), math.sin(-yaw)
        dx, dy = float(delta_xy[0]), float(delta_xy[1])
        shifted: list[tuple[Side, np.ndarray, float | None, float | None]] = []
        for side, (p_spot, p_w, p_h) in list(self._parked.items()):
            rx, ry = float(p_spot[0]) - dx, float(p_spot[1]) - dy
            nx = c * rx - s * ry
            ny = s * rx + c * ry
            new_spot = np.array([nx, ny, float(p_spot[2])], dtype=float)
            self._parked[side] = (new_spot, p_w, p_h)
            shifted.append((side, new_spot, p_w, p_h))
        for side, new_spot, p_w, p_h in shifted:
            self._push_parked(side, new_spot, p_w, p_h)

    def _retract_empty(
        self,
        side: Side,
        spot: np.ndarray,
        grip: np.ndarray,
        *,
        min_clear: float = CLEAR,
        width: float | None = None,
        height: float | None = None,
        planned_start: Mapping[str, float] | None = None,
        avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
        other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> bool:
        """Retract an empty open hand clear of a placed or missed object (and any opposite-arm parked obstacles/arms)
        and fold it cleanly to `_tuck(side)`, checking full 3D hand housing (`hand_g0`), forearm (`forearm_g0`),
        upper arm, open jaws, and live gravity sag. Unknown `width`/`height` fail closed to `(MAX_WIDTH, MAX_HEIGHT)`.

        Returns True when the arm folded cleanly to `_tuck(side)`, or False if no collision-free path to `_tuck`
        exists (recording `(spot, width, height)` in `self._parked[side]` and the daemon so later
        `pick`/`release`/`walk_to`/`turn` calls never fold blind through the object; Audit R, CARBON-R6-2, OPUS-R7-2,
        NEON-R8-2, OPUS-R8-1, CARBON-R8-3, OPUS-R9-2, OPUS-R9-4, NEON-R9-6, CARBON-R9-1, OPUS-R10-2, NEON-R10-6,
        NEON-R12-1)."""
        current = self._arm_angles(side)
        tuck = self._tuck(side)
        mirror = 1.0 if side == "left" else -1.0
        sr_name = f"{side}_shoulder_roll"
        eff_w = MAX_WIDTH if width is None else float(width)
        eff_h = MAX_HEIGHT if height is None else float(height)
        spot_arr = np.asarray(spot, dtype=float)

        def _extra_leg_ok(src: Mapping[str, float], dst: Mapping[str, float], leg_grip: np.ndarray) -> bool:
            if any(
                _path_hits_object(side, src, dst, sp, ow, oh, leg_grip, r_pad=0.008, z_pad=0.008)
                for sp, ow, oh in avoid_obstacles
            ):
                return False
            return not _path_hits_arm(side, src, dst, other_arm_pts)

        def _extra_transit_ok(src: Mapping[str, float], dst: Mapping[str, float], leg_grip: np.ndarray) -> bool:
            if any(
                _transit_hits_object(side, src, dst, sp, ow, oh, leg_grip)
                for sp, ow, oh in avoid_obstacles
            ):
                return False
            return not _transit_hits_arm(side, src, dst, leg_grip, other_arm_pts)

        can_tuck, chosen, _planned_via = _plan_retract_empty(
            side,
            current,
            spot_arr,
            grip,
            min_clear=min_clear,
            width=width,
            height=height,
            extra_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        )
        if (
            not can_tuck
            and planned_start is not None
            and all(k in current for k in planned_start)
            and max(abs(current[k] - planned_start[k]) for k in planned_start) <= 0.06
        ):
            # Live pose lagged slightly off the planner-approved `down` pose: re-verify recovery directly into the
            # planned first escape step (`p_steps[0]`, e.g. centered open jaw or vertical lift) before parking
            # (OPUS-R10-2).
            p_ok, p_steps, _ = _plan_retract_empty(
                side,
                planned_start,
                spot_arr,
                grip,
                min_clear=min_clear,
                width=width,
                height=height,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
            z_tbl = float(spot_arr[2]) - eff_h / 2.0 if height is not None else _pose_floor_z(side, current) - 0.005
            first_step = p_steps[0][0] if p_steps else dict(planned_start)
            sh_p, _ = _path_object_clearance(side, current, first_step, spot_arr, eff_w, eff_h, start_alpha=0.0)
            _, jw_end = _path_object_clearance(side, first_step, first_step, spot_arr, eff_w, eff_h, steps=1)
            if (
                p_ok
                and _leg_clears_torso(side, current, first_step, grip, allow_exit_src=True)
                and _extra_leg_ok(current, first_step, grip)
                and sh_p >= 0.003
                and jw_end >= 0.001
                and _path_clears_table(side, current, first_step, z_tbl, margin=0.002)
            ):
                can_tuck = True
                chosen = p_steps if p_steps else [(dict(planned_start), 0.5)]
        if not can_tuck and side in self._parked:
            p_spot, p_w, p_h = self._parked[side]
            same_spot = (
                float(np.linalg.norm(spot_arr - p_spot)) < 1e-3
                and p_w == width
                and p_h == height
            )
            if same_spot:
                # Already parked beside this obstacle and still cannot fold clear: leave the arm stationary.
                return False
        try:
            if chosen is not None:
                prev_pose: Mapping[str, float] = current
                for step_pose, floor_s in chosen:
                    self._move_arm(side, step_pose, _arm_slew_seconds(prev_pose, step_pose, floor_s))
                    prev_pose = step_pose

            cur = self._arm_angles(side)
            if _transit_hits_object(
                side, cur, tuck, spot_arr, eff_w, eff_h, kinematics.GRIP_OFFSET
            ) or not _extra_transit_ok(cur, tuck, kinematics.GRIP_OFFSET):
                via = _retract_waypoint(
                    side,
                    cur,
                    tuck,
                    spot_arr,
                    eff_w,
                    eff_h,
                    kinematics.GRIP_OFFSET,
                    extra_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
                if via is None or not _torso_sag_safe(side, via, tuck):
                    self._set_parked(side, spot_arr, width, height)
                    return False
                self._transit_arm(side, via, kinematics.GRIP_OFFSET)
                cur = self._arm_angles(side)
                # Re-verify live post-`via` pose under gravity sag before folding to tuck (NEON-R9-6, OPUS-R9-4).
                if _transit_hits_object(
                    side, cur, tuck, spot_arr, eff_w, eff_h, kinematics.GRIP_OFFSET
                ) or not _extra_transit_ok(cur, tuck, kinematics.GRIP_OFFSET):
                    self._set_parked(side, spot_arr, width, height)
                    return False
            if not kinematics.transit_clear(side, cur, tuck, kinematics.GRIP_OFFSET) or not _torso_sag_safe(
                side, cur, tuck
            ):
                out_cur = dict(cur) | {sr_name: _clamp_joint(sr_name, cur[sr_name] + 0.30 * mirror)}
                out_ok = (
                    not kinematics.arm_in_torso(side, out_cur, kinematics.GRIP_OFFSET)
                    and not kinematics.path_in_torso(side, cur, out_cur, kinematics.GRIP_OFFSET)
                    and kinematics.transit_clear(side, out_cur, tuck, kinematics.GRIP_OFFSET)
                    and _torso_sag_safe(side, out_cur, tuck)
                    and not _path_hits_object(side, cur, out_cur, spot_arr, eff_w, eff_h, kinematics.GRIP_OFFSET)
                    and not _transit_hits_object(side, out_cur, tuck, spot_arr, eff_w, eff_h, kinematics.GRIP_OFFSET)
                    and _extra_leg_ok(cur, out_cur, kinematics.GRIP_OFFSET)
                    and _extra_transit_ok(out_cur, tuck, kinematics.GRIP_OFFSET)
                )
                if not out_ok:
                    self._set_parked(side, spot_arr, width, height)
                    return False
                self._move_arm(side, out_cur, _arm_slew_seconds(cur, out_cur, 1.0))
                cur = self._arm_angles(side)
                if (
                    not kinematics.transit_clear(side, cur, tuck, kinematics.GRIP_OFFSET)
                    or not _torso_sag_safe(side, cur, tuck)
                    or _transit_hits_object(side, cur, tuck, spot_arr, eff_w, eff_h, kinematics.GRIP_OFFSET)
                    or not _extra_transit_ok(cur, tuck, kinematics.GRIP_OFFSET)
                ):
                    self._set_parked(side, spot_arr, width, height)
                    return False
            self._transit_arm(side, tuck, kinematics.GRIP_OFFSET)
        except BaseException:
            # Mid-retract stop/cancel/interrupt after `held` has cleared: record parked obstacle unless the arm
            # has already reached a stowed pose so follow-up skills never sweep blind through the bottle (NEON-R11-5).
            try:
                cur_st = self.link.call("status")
                if isinstance(cur_st, dict) and side not in (cur_st.get("held") or {}):
                    cur_angles = _finite_joint_angles(cur_st.get("joints"))
                    stowed = all(n in cur_angles for n in kinematics.joint_names(side)) and _is_stowed_empty(
                        side,
                        {n: cur_angles.get(n, 0.0) for n in (*kinematics.joint_names(side), f"{side}_wrist_roll")},
                    )
                    if not stowed:
                        self._set_parked(side, spot_arr, width, height)
            except Exception:
                self._set_parked(side, spot_arr, width, height)
            raise
        self._clear_parked(side)
        return True

    def _parked_spot_verified_clear(
        self,
        side: Side,
        status: dict[str, Any],
        spot: np.ndarray,
        width: float | None,
        height: float | None,
    ) -> bool:
        """Verify via depth camera ray-carving (excluding the robot's own tight arm link envelopes) that a
        previously parked obstacle cylinder `(spot, width, height)` is now empty and backed by valid depth behind
        it. Fails closed (returns False) on missing cameras, unknown height (`height is None`), short objects
        (`< 0.045 m`), unreadable/NaN depth, occlusion, or any remaining occupied points (CARBON-R10-1, OPUS-R10-2,
        CARBON-R11-4, NEON-R12-4)."""
        if self.cameras is None:
            return False
        # Unknown height or objects shorter than 4.5 cm cannot be separated reliably above the 2.5 cm tabletop noise
        # margin (nor bounded against empty-air ray flooding): fail closed to manual `clear-parked` or `walk_to`
        # rather than falsely declaring an occupied spot clear (CARBON-R11-4, NEON-R12-4).
        if height is None:
            return False
        eff_w = MAX_WIDTH if width is None else float(width)
        eff_h = float(height)
        if not math.isfinite(eff_h) or eff_h < 0.045:
            return False
        cx, cy, cz = float(spot[0]), float(spot[1]), float(spot[2])
        z_lo = cz - eff_h / 2.0 + 0.025
        z_hi_rays = cz + eff_h / 2.0
        z_hi_occ = z_hi_rays + 0.02
        if z_hi_rays <= z_lo + 0.01:
            return False
        z_focus = z_lo + min(0.08, 0.5 * (z_hi_rays - z_lo))
        focus_pt = np.array([cx, cy, z_focus], dtype=float)
        servos = _finite_servos(status.get("servos"))
        if not all(name in servos for name in NECK):
            return False
        try:
            depth, intrinsics = self.cameras.depth()
        except (CameraUnavailable, OSError, RuntimeError, ValueError):
            return False
        px = base_to_pixel(focus_pt, intrinsics, "depth", servos)
        in_frame = px is not None and 20.0 <= px[0] < intrinsics.width - 20.0 and 20.0 <= px[1] < intrinsics.height - 20.0
        if not in_frame and status.get("safety") == "running" and status.get("behaviour") == "stand":
            pan, tilt = _aim_for_cluster(cx, cy, z_target=z_focus + DIMENSIONS.working_height)
            self._look_from(status, tilt, pan)
            status = self.status()
            servos = _finite_servos(status.get("servos"))
            if not all(name in servos for name in NECK):
                return False
            try:
                depth, intrinsics = self.cameras.depth()
            except (CameraUnavailable, OSError, RuntimeError, ValueError):
                return False
            px = base_to_pixel(focus_pt, intrinsics, "depth", servos)
            in_frame = px is not None and 10.0 <= px[0] < intrinsics.width - 10.0 and 10.0 <= px[1] < intrinsics.height - 10.0
        if not in_frame:
            return False
        r_check = eff_w / 2.0 + 0.025
        r_inner = max(eff_w / 2.0, 0.015)
        # Project bounding box of the cylinder into pixel space to avoid processing the whole frame.
        corners = [
            base_to_pixel(np.array([cx + dx, cy + dy, z], dtype=float), intrinsics, "depth", servos)
            for dx in (-r_check, r_check)
            for dy in (-r_check, r_check)
            for z in (z_lo, z_focus, min(z_hi_occ, z_lo + 0.35), z_hi_occ)
        ]
        vis = [c for c in corners if c is not None]
        if not vis:
            return False
        us_c = [c[0] for c in vis]
        vs_c = [c[1] for c in vis]
        u0 = max(0, int(math.floor(min(us_c))) - 6)
        u1 = min(intrinsics.width, int(math.ceil(max(us_c))) + 7)
        v0 = max(0, int(math.floor(min(vs_c))) - 6)
        v1 = min(intrinsics.height, int(math.ceil(max(vs_c))) + 7)
        if u1 <= u0 or v1 <= v0:
            return False
        sub_d = depth[v0:v1, u0:u1]
        v_grid, u_grid = np.mgrid[v0:v1, u0:u1]
        cam_pos = pixel_to_base(intrinsics.cx, intrinsics.cy, 0.0, intrinsics, "depth", servos)
        ray_1 = pixel_to_base(u_grid, v_grid, 1.0, intrinsics, "depth", servos) - cam_pos
        ray_norm = np.linalg.norm(ray_1, axis=-1, keepdims=True)
        rays = ray_1 / np.maximum(ray_norm, 1e-12)
        # Ray-cylinder intersection with inner cylinder (cx, cy, r_inner, [z_lo, z_hi])
        ox = float(cam_pos[0]) - cx
        oy = float(cam_pos[1]) - cy
        dx_r = rays[..., 0]
        dy_r = rays[..., 1]
        dz_r = rays[..., 2]
        a = dx_r * dx_r + dy_r * dy_r
        b = 2.0 * (ox * dx_r + oy * dy_r)
        c_val = ox * ox + oy * oy - r_inner * r_inner
        disc = b * b - 4.0 * a * c_val
        hits_inf = (a > 1e-12) & (disc >= 0.0)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t_enter = np.where(hits_inf, (-b - sqrt_disc) / np.maximum(2.0 * a, 1e-12), -1.0)
        t_exit = np.where(hits_inf, (-b + sqrt_disc) / np.maximum(2.0 * a, 1e-12), -1.0)
        z_enter = float(cam_pos[2]) + t_enter * dz_r
        z_exit = float(cam_pos[2]) + t_exit * dz_r
        cyl_rays = hits_inf & (t_enter > 0.05) & (
            ((z_enter >= z_lo) & (z_enter <= z_hi_rays)) | ((z_exit >= z_lo) & (z_exit <= z_hi_rays))
        )
        if int(np.count_nonzero(cyl_rays)) < 60:
            return False
        valid_d = np.isfinite(sub_d) & (sub_d > 0.05)
        if not np.any(valid_d):
            return False
        pts_all = pixel_to_base(u_grid[valid_d], v_grid[valid_d], sub_d[valid_d], intrinsics, "depth", servos)
        angles = _finite_joint_angles(status.get("joints")) | dict(servos)
        arm_mask = _own_arm_mask_tight(pts_all, angles, pad=0.012)
        # Map valid pixels back into 2D grid for ray-carving classification
        arm_grid = np.zeros(sub_d.shape, dtype=bool)
        arm_grid[valid_d] = arm_mask
        t_meas = np.full(sub_d.shape, np.nan)
        t_meas[valid_d] = np.linalg.norm(pts_all - cam_pos, axis=-1)
        # Occupied check: any unmasked 3D point inside the expanded obstacle cylinder
        non_arm_pts = pts_all[~arm_mask]
        if non_arm_pts.size:
            dr_occ = np.hypot(non_arm_pts[:, 0] - cx, non_arm_pts[:, 1] - cy)
            occupied = int(
                np.count_nonzero((dr_occ <= r_check) & (non_arm_pts[:, 2] >= z_lo) & (non_arm_pts[:, 2] <= z_hi_occ))
            )
        else:
            occupied = 0
        if occupied > 15:
            return False
        # Free-space (see-through) check: rays passing through the cylinder that measure valid depth behind it
        occluded_by_arm = cyl_rays & arm_grid & (t_meas < t_enter + 0.02)
        unoccluded = int(np.count_nonzero(cyl_rays & (~occluded_by_arm)))
        see_through = int(np.count_nonzero(cyl_rays & valid_d & (~arm_grid) & (t_meas >= t_exit + 0.02)))
        return see_through >= 40 and see_through >= 0.25 * max(unoccluded, 1)

    def _stow_cleared_parked_side(
        self,
        side: Side,
        status: dict[str, Any],
        p_spot: np.ndarray,
        p_width: float | None,
        p_height: float | None,
        *,
        other_obs: Sequence[tuple[np.ndarray, float, float]] | None = None,
        other_pts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> bool:
        """Stow `side` to `_tuck(side)` after its parked obstacle has been removed (picked by the other hand or
        verified clear via depth), checking every executed leg against the opposite arm/obstacles and calling
        `_clear_parked(side)` ONLY AFTER reaching `_tuck(side)` (CARBON-R13-3, CARBON-R13-4, NEON-R13-4)."""
        cur = self._arm_angles(side)
        tuck = self._tuck(side)
        if _is_stowed_empty(side, cur):
            self._clear_parked(side)
            return True
        if other_obs is None and other_pts is None:
            ok_o, _, obs_o, _, pts_o = self._other_arm_avoidance(side, status)
            if not ok_o:
                return False
            other_obs, other_pts = obs_o, pts_o
        obs_tuple = tuple(other_obs or ())

        def _obs_clear(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
            if any(
                _transit_hits_object(side, a, b, sp, ow, oh, kinematics.GRIP_OFFSET)
                for sp, ow, oh in obs_tuple
            ):
                return False
            return not _transit_hits_arm(side, a, b, kinematics.GRIP_OFFSET, other_pts)

        def _obs_leg_clear(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
            if any(
                _path_hits_object(side, a, b, sp, ow, oh, kinematics.GRIP_OFFSET, r_pad=0.008, z_pad=0.008)
                for sp, ow, oh in obs_tuple
            ):
                return False
            return not _path_hits_arm(side, a, b, other_pts)

        if _is_hanging_held_pose(side, cur, kinematics.GRIP_OFFSET):
            if not tuck_from_below_clear(
                side,
                cur,
                kinematics.GRIP_OFFSET,
                target=tuck,
                extra_obstacles=obs_tuple,
                other_arm_pts=other_pts,
            ):
                return False
            self._tuck_from_below(
                side, kinematics.GRIP_OFFSET, avoid_obstacles=obs_tuple, other_arm_pts=other_pts
            )
            self._clear_parked(side)
            return True
        z_tbl_stow = (
            float(p_spot[2]) - float(p_height) / 2.0
            if p_height is not None
            else _pose_floor_z(side, cur) - 0.005
        )
        if kinematics.transit_clear(side, cur, tuck, kinematics.GRIP_OFFSET):
            if not _obs_clear(cur, tuck):
                mid = _tuck_lift_pose(
                    side,
                    cur,
                    kinematics.GRIP_OFFSET,
                    target=tuck,
                    extra_obstacles=obs_tuple,
                    other_arm_pts=other_pts,
                )
                if mid is not None:
                    self._transit_arm(side, mid, kinematics.GRIP_OFFSET, _arm_slew_seconds(cur, mid, 1.0))
                    cur = self._arm_angles(side)
                    if not kinematics.transit_clear(side, cur, tuck, kinematics.GRIP_OFFSET) or not _obs_clear(cur, tuck):
                        return False
                elif obs_tuple:
                    can_t, chosen, via = _plan_retract_empty(
                        side,
                        cur,
                        obs_tuple[0][0],
                        kinematics.GRIP_OFFSET,
                        width=obs_tuple[0][1],
                        height=obs_tuple[0][2],
                        extra_obstacles=obs_tuple[1:],
                        other_arm_pts=other_pts,
                    )
                    if not can_t:
                        return False
                    prev_p: Mapping[str, float] = cur
                    for step_pose, floor_s in chosen or ():
                        self._move_arm(side, step_pose, _arm_slew_seconds(prev_p, step_pose, floor_s))
                        prev_p = step_pose
                    if via is not None:
                        self._transit_arm(side, via, kinematics.GRIP_OFFSET)
                    cur = self._arm_angles(side)
                    if not kinematics.transit_clear(side, cur, tuck, kinematics.GRIP_OFFSET) or not _obs_clear(cur, tuck):
                        return False
                else:
                    return False
            self._transit_arm(side, tuck, kinematics.GRIP_OFFSET)
            self._clear_parked(side)
            return True
        unstuck = _safe_sag_unstick_pose(
            side,
            cur,
            kinematics.GRIP_OFFSET,
            0.0,
            None,
            z_table=z_tbl_stow,
        )
        if (
            unstuck is not None
            and _obs_leg_clear(cur, unstuck)
            and kinematics.transit_clear(side, unstuck, tuck, kinematics.GRIP_OFFSET)
            and _obs_clear(unstuck, tuck)
        ):
            self._move_arm(side, unstuck, _arm_slew_seconds(cur, unstuck, 0.8))
            cur2 = self._arm_angles(side)
            if not kinematics.transit_clear(side, cur2, tuck, kinematics.GRIP_OFFSET) or not _obs_clear(cur2, tuck):
                return False
            self._transit_arm(side, tuck, kinematics.GRIP_OFFSET)
            self._clear_parked(side)
            return True
        detour = carry_pose(side, cur.get(f"{side}_wrist_roll", TUCK["wrist_roll"]))
        if (
            kinematics.transit_clear(side, cur, detour, kinematics.GRIP_OFFSET)
            and kinematics.transit_clear(side, detour, tuck, kinematics.GRIP_OFFSET)
            and _obs_clear(cur, detour)
            and _obs_clear(detour, tuck)
        ):
            self._transit_arm(side, tuck, kinematics.GRIP_OFFSET, detour=detour)
            self._clear_parked(side)
            return True
        return False

    def _stow_empty_side(
        self,
        side: Side,
        status: dict[str, Any],
        *,
        released_width: float | None = None,
        released_height: float | None = None,
        released_spot: np.ndarray | None = None,
    ) -> bool:
        """Fold one extended empty arm cleanly to `_tuck(side)`; leaves already-tucked or naturally hanging arms
        alone, and respects any recorded `self._parked[side]` obstacle instead of folding blind (OPUS-R8-1,
        CARBON-R8-3). When blocked by a recorded parked obstacle and cameras are attached, re-verifies via depth
        whether the spot has been cleared so `"clear the spot first"` recovers cleanly without restarting the daemon
        (CARBON-R10-1, OPUS-R10-2). Preserves released object metadata `(released_width, released_height)` on clean
        `release()` opens (CARBON-R12-4) and checks opposite parked/held/extended arms and full waypoint chains
        before moving or clearing `_parked` (NEON-R13-4, CARBON-R13-3, CARBON-R13-4). Returns True when the arm is
        stowed, False when still blocked."""
        angles = _finite_joint_angles(status.get("joints"))
        if not all(name in angles for name in kinematics.joint_names(side)):
            return side not in self._parked
        names = [*kinematics.joint_names(side), f"{side}_wrist_roll"]
        current = {name: angles.get(name, 0.0) for name in names}
        if _is_stowed_empty(side, current):
            self._clear_parked(side)
            return True
        ok_o, _, other_obs, _, other_pts = self._other_arm_avoidance(side, status)
        if not ok_o:
            return False
        grip_live = _finite_servos(status.get("servos")).get(f"{side}_gripper")
        jaws_open = grip_live is not None and abs(grip_live - GRIP_OPEN) <= GRIP_OPEN_TOLERANCE
        if side in self._parked:
            p_spot, p_width, p_height = self._parked[side]
            eff_h = MAX_HEIGHT if p_height is None else p_height
            min_clear = max(CLEAR, eff_h / 2.0 + 0.03)
            # Only attempt obstacle-avoiding retraction when the gripper is confirmed open at GRIP_OPEN: partially-open
            # jaws (e.g. shy-open release at 1.25 rad) or an unreadable/faulted servo (`grip_live is None`) must fail
            # closed rather than dragging the object (CARBON-R10-2, CARBON-R11-3).
            retract_kw: dict[str, Any] = {"min_clear": min_clear, "width": p_width, "height": p_height}
            if other_obs or other_pts is not None:
                retract_kw["avoid_obstacles"] = other_obs
                retract_kw["other_arm_pts"] = other_pts
            if jaws_open and self._retract_empty(side, p_spot, kinematics.GRIP_OFFSET, **retract_kw):
                return True
            if self._parked_spot_verified_clear(side, status, p_spot, p_width, p_height):
                return self._stow_cleared_parked_side(
                    side, status, p_spot, p_width, p_height, other_obs=other_obs, other_pts=other_pts
                )
            return False
        if _is_hanging_held_pose(side, current, kinematics.GRIP_OFFSET):
            if not tuck_from_below_clear(
                side,
                current,
                kinematics.GRIP_OFFSET,
                extra_obstacles=other_obs,
                other_arm_pts=other_pts,
            ):
                return False
            self._tuck_from_below(
                side, kinematics.GRIP_OFFSET, avoid_obstacles=other_obs, other_arm_pts=other_pts
            )
            return True
        grip_off = kinematics.held(released_width) if released_width is not None else kinematics.GRIP_OFFSET
        spot = (
            np.asarray(released_spot, dtype=float)
            if released_spot is not None
            else (kinematics._arm_poses(side, current)[1] @ grip_off)[:3]
        )
        tuck = self._tuck(side)
        eff_rel_w = MAX_WIDTH if released_width is None else float(released_width)
        eff_rel_h = MAX_HEIGHT if released_height is None else float(released_height)
        direct_behind = float(spot[0]) < HANGING_FOLD_X and (
            released_spot is None
            or (
                jaws_open
                and not _transit_hits_object(
                    side, current, tuck, spot, eff_rel_w, eff_rel_h, kinematics.GRIP_OFFSET
                )
            )
        )
        tuck_pt = (kinematics._arm_poses(side, tuck)[1] @ kinematics.GRIP_OFFSET)[:3]
        near_tuck = (
            jaws_open
            and released_spot is None
            and float(spot[0]) <= float(tuck_pt[0]) + 0.015
            and float(spot[2]) >= HANGING_FOLD_Z
            and all(abs(current.get(name, math.inf) - angle) < 0.15 for name, angle in tuck.items())
        )
        if (
            (direct_behind or near_tuck)
            and kinematics.transit_clear(side, current, tuck, kinematics.GRIP_OFFSET)
            and _torso_sag_safe(side, current, tuck)
            and not any(
                _transit_hits_object(side, current, tuck, sp, ow, oh, kinematics.GRIP_OFFSET)
                for sp, ow, oh in other_obs
            )
            and not _transit_hits_arm(side, current, tuck, kinematics.GRIP_OFFSET, other_pts)
        ):
            # Arm is behind the work-table edge and clear of any released/opposite obstacle: fold directly.
            self._transit_arm(side, tuck, kinematics.GRIP_OFFSET)
            self._clear_parked(side)
            return True
        if not jaws_open:
            self._set_parked(side, spot, released_width, released_height)
            return False
        eff_h = MAX_HEIGHT if released_height is None else float(released_height)
        min_clear = max(CLEAR, eff_h / 2.0 + 0.03)
        retract_kw_rel: dict[str, Any] = {
            "min_clear": min_clear,
            "width": released_width,
            "height": released_height,
        }
        if other_obs or other_pts is not None:
            retract_kw_rel["avoid_obstacles"] = other_obs
            retract_kw_rel["other_arm_pts"] = other_pts
        return self._retract_empty(side, spot, grip_off, **retract_kw_rel)

    def _stow_empty_arms(self, status: dict[str, Any], *, skip: set[Side] | None = None) -> list[Side]:
        """Before walking or turning, fold any extended non-held arm cleanly to `_tuck(side)` so it cannot sweep
        tabletop objects or nearby obstacles (Audit R, OPUS-R8-1, CARBON-R8-3, CARBON-R13-4). Refreshes live `status`
        between sides so the second arm snapshots the first arm's actual post-stow pose. Returns any sides that remain
        parked because folding would strike a recorded obstacle."""
        cur_status = status
        blocked: list[Side] = []
        ran_any = False
        for side in ("left", "right"):
            if ran_any:
                cur_status = self.status()
            held = cur_status.get("held") or {}
            if side in held or (skip and side in skip):
                continue
            ran_any = True
            if not self._stow_empty_side(side, cur_status):  # type: ignore[arg-type]
                blocked.append(side)  # type: ignore[arg-type]
        return blocked

    def _tuck_from_below(
        self,
        side: Side,
        grip: np.ndarray = kinematics.GRIP_OFFSET,
        *,
        avoid: tuple[np.ndarray, float, float] | None = None,
        avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
        other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Raise an arm below a target up into `_tuck(side)` without sweeping the forearm under a table edge
        (including 0.60 m tables at TOE_MARGIN 0.129 m), dipping an over-table hand into a tabletop, bumping a
        nearby `avoid` target object or opposite-arm obstacle/arm, or brushing the torso/head (NEON-R2-1, W4-PP-C1,
        CARBON-R7-1, NEON-R8-6, NEON-R13-4, CARBON-R13-4)."""
        current = self._arm_angles(side)
        tuck = self._tuck(side)
        if all(abs(current.get(name, math.inf) - angle) < CARRY_TOLERANCE for name, angle in tuck.items()):
            return

        def _leg_blocked(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
            if avoid is not None and _transit_hits_object(side, a, b, *avoid, grip):
                return True
            if any(_transit_hits_object(side, a, b, sp, ow, oh, grip) for sp, ow, oh in avoid_obstacles):
                return True
            return _transit_hits_arm(side, a, b, grip, other_arm_pts)

        if _is_hanging_held_pose(side, current, grip):
            wps = _tuck_back_waypoints(
                side,
                current,
                grip,
                target=tuck,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
            if wps is None and not _hanging_fold_legs_clear(side, [(current, tuck)], grip):
                raise Refused(f"no collision-free lift to tuck for the {side} arm")
            chain: list[Mapping[str, float]] = [current, *(wps or ()), tuck]
            if any(_leg_blocked(a, b) for a, b in zip(chain, chain[1:], strict=False)):
                raise Refused(f"no collision-free lift to tuck for the {side} arm beside the object")
            prev = current
            for wp in wps or ():
                self._transit_arm(side, wp, grip, _arm_slew_seconds(prev, wp, 1.0))
                prev = wp
        else:
            mid = _tuck_lift_pose(
                side,
                current,
                grip,
                target=tuck,
                avoid=avoid,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
            if mid is not None:
                self._transit_arm(side, mid, grip, _arm_slew_seconds(current, mid, 1.0))
        cur = self._arm_angles(side)
        if _leg_blocked(cur, tuck):
            via: dict[str, float] | None = None
            if avoid is not None:
                via = _retract_waypoint(
                    side,
                    cur,
                    tuck,
                    *avoid,
                    grip,
                    extra_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            elif avoid_obstacles:
                via = _retract_waypoint(
                    side,
                    cur,
                    tuck,
                    *avoid_obstacles[0],
                    grip,
                    extra_obstacles=avoid_obstacles[1:],
                    other_arm_pts=other_arm_pts,
                )
            if via is None:
                raise Refused(f"no collision-free lift to tuck for the {side} arm beside the object")
            self._transit_arm(side, via, grip)
        self._transit_arm(side, tuck, grip)

    def _abandon_arm(
        self,
        side: Side,
        spot: np.ndarray,
        grip: np.ndarray,
        *,
        min_clear: float,
        width: float | None,
        height: float | None,
        detail: str,
        data: dict[str, Any] | None = None,
        avoid_obstacles: Sequence[tuple[np.ndarray, float, float]] = (),
        other_arm_pts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Outcome:
        """Retract an empty arm after a failed pick or mid-descent drop, reporting accurately if the arm stays
        parked beside the object rather than falsely telling the caller to retry (OPUS-R8-2, NEON-R8-6)."""
        retract_kw: dict[str, Any] = {
            "min_clear": min_clear,
            "width": width,
            "height": height,
        }
        if avoid_obstacles or other_arm_pts is not None:
            retract_kw["avoid_obstacles"] = avoid_obstacles
            retract_kw["other_arm_pts"] = other_arm_pts
        retracted = self._retract_empty(side, spot, grip, **retract_kw)
        out_data = dict(data or {"hand": side})
        if not retracted:
            out_data["parked"] = [side]
            base = detail
            for suffix in (
                " Look again and retry.",
                " Look again and retry",
                " Retry.",
                " Retry",
            ):
                if base.endswith(suffix):
                    base = base[: -len(suffix)]
                    break
            hint = _parked_hint(self.status())
            return Outcome(
                False,
                f"{base}; the {side} arm cannot fold back without hitting the object, so it stays raised; {hint}",
                out_data,
            )
        return Outcome(False, detail, out_data)

    def _tuck(self, side: Side) -> dict[str, float]:
        return _tuck_pose(side)

    def _arm_angles(self, side: Side) -> dict[str, float]:
        angles = _finite_joint_angles(self.status().get("joints"))
        names = [*kinematics.joint_names(side), f"{side}_wrist_roll"]
        missing = [name for name in names if name not in angles]
        if missing:
            raise Refused(f"no finite reading for arm joint(s): {', '.join(missing)}")
        return {name: angles[name] for name in names}

    @_abortable
    def pick(self, x: float, y: float, z: float, width: float = 0.05, height: float | None = None) -> Outcome:
        """Grasp the object whose middle is at (x, y, z) in the robot's frame and lift it.

        The open hand comes down over or backs cleanly into the object, nearly level, and the jaws close on its sides.
        Aim at its centre, at least 4 cm above what it stands on. `width` is the object's width across the jaws,
        1 to 5 cm. Optional `height` (1 to 50 cm) gives exact tight clearances for pick approach, post-place
        retraction, and carried-bottom table approaches; omitting `height` conservatively bounds approach height from
        the 0.50 m work-table floor up to `MAX_HEIGHT` (0.50 m), widens horizontal back-in clearance by 12% for unknown
        cross-sections, and fails closed to `MAX_HEIGHT` (0.50 m) for retraction, parked straight-back checks, and
        `walk_to` stop margins (OPUS-3, CARBON-R8-2, OPUS-R9-2, OPUS-R10-1, NEON-R11-6). Refuses if `side` is parked
        beside an obstacle until stowed or cleared (or falls back to the opposite hand when picking the parked
        obstacle itself within the opposite arm's reach near the midline; OPUS-R9-1, NEON-R9-1, CARBON-R9-1,
        CARBON-R10-1, OPUS-R11-6, CARBON-R11-5, NEON-R11-4).
        """
        bad = _not_finite(x=x, y=y, z=z, width=width, **({"height": height} if height is not None else {}))
        if bad:
            return Outcome(False, bad)
        status = self.status()
        if status["behaviour"] != "stand":
            return Outcome(False, "pick works only while standing still. Call stand first.")
        side: Side = "left" if y >= 0.0 else "right"
        if not MIN_WIDTH <= width <= MAX_WIDTH:
            return Outcome(
                False, f"the gripper takes objects {MIN_WIDTH * 100:.0f} to {MAX_WIDTH * 100:.0f} cm wide"
            )
        if height is not None and not MIN_HEIGHT <= height <= MAX_HEIGHT:
            return Outcome(
                False, f"height must be {MIN_HEIGHT * 100:.0f} to {MAX_HEIGHT * 100:.0f} cm when provided"
            )
        spot = np.array([x, y, z])
        eff_h = _unknown_height(spot) if height is None else float(height)

        def _matches_parked(p_spot: np.ndarray, p_w: float | None, p_h: float | None) -> bool:
            h_self = (eff_h if height is None else float(height)) / 2.0
            h_other = (MAX_HEIGHT if p_h is None else float(p_h)) / 2.0
            return (
                math.hypot(float(spot[0] - p_spot[0]), float(spot[1] - p_spot[1])) <= 0.015
                and (p_w is None or abs(width - float(p_w)) <= 0.01)
                and abs(float(spot[2] - p_spot[2])) <= h_self + h_other + 0.03
            )

        holding = status.get("held") or {}
        if side in holding:
            return Outcome(
                False, f"the {side} hand already holds something. place it, or release the {side} hand to drop it"
            )
        preplanned: list[dict[str, float]] | None = None
        if side in self._parked and not self._stow_empty_side(side, status):
            # When the preferred arm is parked at `spot` itself, try opposite-hand recovery if the opposite hand is
            # free, the parked arm's live joint angles are readable (fail closed if unreadable; NEON-R12-3), and a
            # collision-free grasp exists around the stationary parked arm (NEON-R11-4).
            other_try: Side = "right" if side == "left" else "left"
            p_spot_s, p_w_s, p_h_s = self._parked[side]
            if (
                other_try not in holding
                and other_try not in self._parked
                and _matches_parked(p_spot_s, p_w_s, p_h_s)
            ):
                st_now = self.status()
                parked_snap_s = _parked_arm_snapshot(side, st_now)
                if parked_snap_s is not None:
                    parked_arm_s, _ = parked_snap_s
                    other_start = self._arm_angles(other_try)
                    alt_plan = grasp_plan(
                        other_try, spot, width, other_start, height=height, other_arm=parked_arm_s
                    )
                    if alt_plan is not None:
                        side = other_try
                        preplanned = alt_plan
            if preplanned is None:
                return Outcome(
                    False,
                    f"cannot pick with the {side} arm while it is parked beside an object; {_parked_hint(status)}",
                    {"hand": side, "parked": [side]},
                )
        start = self._arm_angles(side)
        other_side: Side = "right" if side == "left" else "left"
        st_other = self.status()
        ok_o, kind_o, avoid_obstacles, other_arm_angles, other_arm_pts = self._other_arm_avoidance(
            side, st_other, ignore_parked_match=_matches_parked
        )
        if not ok_o:
            if kind_o == "parked":
                return Outcome(
                    False,
                    f"cannot plan a collision-free grasp with the {side} arm because the parked {other_side} arm's "
                    f"joint angles are unreadable; {_parked_hint(status)}",
                    {"hand": side, "parked": [other_side]},
                )
            return Outcome(
                False,
                f"cannot plan a collision-free grasp with the {side} arm because the {other_side} arm's "
                "joint angles are unreadable",
                {"hand": side},
            )
        plan = (
            preplanned
            if preplanned is not None
            else grasp_plan(
                side,
                spot,
                width,
                start,
                height=height,
                avoid_obstacles=avoid_obstacles,
                other_arm=other_arm_angles,
            )
        )
        if plan is None:
            if (avoid_obstacles or other_arm_angles is not None) and grasp_plan(
                side, spot, width, start, height=height
            ) is not None:
                if kind_o == "parked":
                    return Outcome(
                        False,
                        f"cannot plan a collision-free grasp with the {side} arm while the {other_side} arm is parked "
                        f"beside an obstacle; {_parked_hint(status)}",
                        {"hand": side, "parked": [other_side]},
                    )
                if kind_o == "held":
                    return Outcome(
                        False,
                        f"cannot plan a collision-free grasp with the {side} arm while the {other_side} arm is "
                        "holding an object in the way",
                        {"hand": side},
                    )
                return Outcome(
                    False,
                    f"cannot plan a collision-free grasp with the {side} arm while the {other_side} arm is "
                    "extended in the way",
                    {"hand": side},
                )
            aim_w = kinematics.aim(width)
            if height is None and grasp_plan(side, spot, width, start, height=0.08) is not None:
                return Outcome(
                    False,
                    "cannot plan a collision-free grasp without knowing the object's height (omitting height "
                    "assumes a taller object and wider jaw clearance). Pass exact height, walk closer, or use the "
                    "other hand.",
                )
            if reach(side, spot, start, aim_w) is not None or _reach_level(side, spot, start, aim_w) is not None:
                return Outcome(
                    False,
                    "cannot plan a collision-free grasp for an object this tall at that point (the hand housing, "
                    "forearm, or carry fold would clip the object or table). Walk closer, pass exact height, use the "
                    "other hand, or choose a shorter object.",
                )
            return Outcome(
                False,
                "that point is out of the arm's reach: it must be 0.22 to 0.42 m from the shoulder on that side, "
                "below it and in front of it. Walk closer, or use the other hand.",
            )
        high, above, grasp, lifted = plan
        aim_grip = kinematics.aim(width)
        retract_clear = max(CLEAR, (MAX_HEIGHT if height is None else float(height)) / 2.0 + 0.03)
        gripper = f"{side}_gripper"
        self._send("set_servos", angles={gripper: GRIP_OPEN})
        avoid = (spot, width, eff_h)
        if kinematics.grip_point(side, start)[2] < z:
            self._tuck_from_below(
                side,
                aim_grip,
                avoid=avoid,
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        else:
            cur = self._arm_angles(side)
            if not _approach_clear(
                side,
                cur,
                high,
                spot,
                width,
                eff_h,
                aim_grip,
                extra_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            ):
                detour_tuck = carry_pose(side, cur.get(f"{side}_wrist_roll", TUCK["wrist_roll"]))
                if (
                    kinematics.transit_clear(side, cur, detour_tuck, aim_grip)
                    and not _transit_hits_object(side, cur, detour_tuck, spot, width, eff_h, aim_grip)
                    and not any(
                        _transit_hits_object(side, cur, detour_tuck, sp, ow, oh, aim_grip)
                        for sp, ow, oh in avoid_obstacles
                    )
                    and not _transit_hits_arm(side, cur, detour_tuck, aim_grip, other_arm_pts)
                    and _approach_clear(
                        side,
                        detour_tuck,
                        high,
                        spot,
                        width,
                        eff_h,
                        aim_grip,
                        extra_obstacles=avoid_obstacles,
                        other_arm_pts=other_arm_pts,
                    )
                ):
                    self._transit_arm(side, detour_tuck, aim_grip)
                else:
                    raise Refused(
                        f"no collision-free approach for the {side} arm (direct move and detour_tuck clip the object)"
                    )
        cur_rise = self._arm_angles(side)
        rise_via = _approach_waypoint(
            side,
            cur_rise,
            high,
            spot,
            width,
            eff_h,
            aim_grip,
            extra_obstacles=avoid_obstacles,
            other_arm_pts=other_arm_pts,
        )
        if rise_via is not None:
            self._transit_arm(side, rise_via, aim_grip)
        elif (
            _transit_hits_object(side, cur_rise, high, spot, width, eff_h, aim_grip)
            or any(
                _transit_hits_object(side, cur_rise, high, sp, ow, oh, aim_grip) for sp, ow, oh in avoid_obstacles
            )
            or _transit_hits_arm(side, cur_rise, high, aim_grip, other_arm_pts)
        ):
            raise Refused(f"no collision-free rise to approach for the {side} arm beside the object")
        self._transit_arm(side, high, aim_grip)
        self._move_arm(side, above, _arm_slew_seconds(self._arm_angles(side), above, 1.5))
        grasp_up_local: np.ndarray | None = None
        try:
            self._move_arm(side, grasp, _arm_slew_seconds(self._arm_angles(side), grasp, 1.5))
            grasp_angles = self._arm_angles(side)
            grasp_hand_tf = link_transforms(grasp_angles)[f"{side}_hand"]
            reached = (grasp_hand_tf @ aim_grip)[:3]
            if float(np.linalg.norm(reached - spot)) > GRASP_ARRIVAL:
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail="the hand did not reach the object (something may have obstructed its descent). Look again and retry",
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            u_obj = grasp_hand_tf[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            u_norm = float(np.linalg.norm(u_obj))
            if u_norm > 1e-9:
                grasp_up_local = u_obj / u_norm
            opened = self._settled_grip(gripper)
            if opened is None:
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail="the gripper gives no steady reading, so a grip cannot be checked. Check get_status",
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            self._send("set_servos", angles={gripper: GRIP_CLOSED})
            self._wait(1.0)
            contact = self._settled_grip(gripper)
            if contact is None:
                self._send("set_servos", angles={gripper: GRIP_OPEN})
                self._wait(0.8)
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail="the gripper did not settle after closing, so the grip cannot be trusted. Retry.",
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            if opened - contact < JAW_MOVED:
                self._send("set_servos", angles={gripper: GRIP_OPEN})
                self._wait(0.8)
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail=(
                        f"the gripper did not close: it read {opened:.2f} rad open and {contact:.2f} rad after closing. "
                        "Check servo_faults in get_status"
                    ),
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            if not grip_holds(contact, GRIP_CLOSED):
                # The jaws closed all the way, so nothing is between them. The hand was recorded as holding something and
                # lifted empty; the daemon now refuses that record, and the pick stopped at its refusal with the jaws shut
                # (Neon review 2026-12-02, M11). Open first, then retract cleanly to tuck (Audit R).
                self._send("set_servos", angles={gripper: GRIP_OPEN})
                self._wait(0.8)
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail=(
                        "the jaws closed all the way, so the hand holds nothing: there was nothing between the jaws at that point "
                        "(the object may have moved or been knocked over). Look again and retry"
                    ),
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            # R3-SW-6: the jaws are on something. The daemon remembers it from here, so a stop, a trip or a cancel during
            # the lift leaves the hand known to hold it: place can still set it down and a new pick will not drop it.
            try:
                held_params: dict[str, Any] = {"side": side, "width": width}
                if height is not None:
                    held_params["height"] = height
                if grasp_up_local is not None:
                    held_params["held_up"] = [float(v) for v in grasp_up_local]
                self._send("set_held", **held_params)
                if grasp_up_local is not None:
                    self._held_up[side] = grasp_up_local
                else:
                    self._held_up.pop(side, None)
                if height is None:
                    self._held_max_h[side] = eff_h
                else:
                    self._held_max_h.pop(side, None)
            except Refused as why:
                # The daemon judges the jaws on the live angle, this check on the status's rounded one, so the two can
                # disagree at the edge; the refusal left the jaws shut on nothing (Neon re-check 2026-12-02, tk1-skills-3 F4)
                self._send("set_servos", angles={gripper: GRIP_OPEN})
                self._wait(0.8)
                return self._abandon_arm(
                    side,
                    spot,
                    aim_grip,
                    min_clear=retract_clear,
                    width=width,
                    height=height,
                    detail=(
                        f"the jaws closed to the edge of empty and the robot would not count the hand as holding anything ({why}). "
                        "Look again and retry"
                    ),
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
        except BaseException:
            # Cancelled/stopped while hand is descended around `spot` without `held` set: record parked obstacle so
            # the next pick/walk does not sweep blind through the object (CARBON-R10-2).
            try:
                cur_st = self.link.call("status")
                if isinstance(cur_st, dict) and side not in (cur_st.get("held") or {}):
                    self._set_parked(side, spot, width, height)
            except Exception:
                pass
            raise
        target = max(GRIP_CLOSED, contact - GRIP_SQUEEZE)
        self._send("set_servos", angles={gripper: target})
        self._move_arm(side, lifted, _arm_slew_seconds(self._arm_angles(side), lifted, 1.5))
        held = self._settled_grip(gripper)
        if held is not None and not grip_holds(held, target):
            self._let_go(side)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail="the gripper reached its target, so it holds nothing. Look again and retry.",
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        after_lift = self.status()
        if side not in (after_lift.get("held") or {}) or self._dropped(after_lift, [side]):
            # Daemon's unrounded _watch_grips already marked the hand dropped (even if 3-decimal status rounded up, W4-PP-M4).
            self._held_up.pop(side, None)
            self._held_max_h.pop(side, None)
            self._send("set_payload", side=side, kg=0.0)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail="it slipped out of the hand during the lift. Look again and retry.",
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        weighed = self._send("set_payload", side=side)  # AR2-6: the arm's feed-forward carries what the hand holds
        measured = weighed.get("measured") if isinstance(weighed, dict) else None
        if isinstance(measured, (int, float)) and not isinstance(measured, bool) and float(measured) < MIN_WEIGHED_KG:
            self._move_arm(side, grasp, _arm_slew_seconds(self._arm_angles(side), grasp, 1.5))  # lower back to surface height before releasing (NEON-R1-3, CARBON-5, OPUS-R7-4)
            unopened = self._open_and_park_if_unconfirmed(side, spot, width, height)
            if unopened is not None:
                return unopened
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail=(
                    f"the arm felt downward resistance ({float(measured):.3f} kg), so the object may be bound or resting "
                    "on the surface. Look again and retry."
                ),
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        self._wait(1.0)  # the arm rises back to its target as the feed-forward takes the load
        lifted_reached = (link_transforms(self._arm_angles(side))[f"{side}_hand"] @ aim_grip)[:3]
        if float(np.linalg.norm(lifted_reached - np.array([x, y, z + LIFT]))) > GRASP_ARRIVAL:
            self._send("set_payload", side=side, kg=0.0)  # drop pinned upward feed-forward before lowering/opening (W4-PP-I3)
            self._move_arm(side, grasp, _arm_slew_seconds(self._arm_angles(side), grasp, 1.5))
            unopened = self._open_and_park_if_unconfirmed(side, spot, width, height)
            if unopened is not None:
                return unopened
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail="the arm did not reach the lifted height (the object may be pinned or caught). Look again and retry.",
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        still = self._settled_grip(gripper)  # TKS-1: an object can slip out under its own weight after the lift
        after_weigh = self.status()
        if side not in (after_weigh.get("held") or {}) or self._dropped(after_weigh, [side]):
            self._held_up.pop(side, None)
            self._held_max_h.pop(side, None)
            self._send("set_payload", side=side, kg=0.0)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail="it slipped out of the hand after the lift. Look again and retry.",
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        if still is None:  # no steady reading is not an empty hand: the jaws stay closed on what they hold (CRS-9)
            return Outcome(
                False,
                f"the gripper did not settle after the lift, so the grip cannot be trusted. The {side} hand still counts "
                f"as holding it: look, then place it or release the {side} hand.",
                {"hand": side},
            )
        if not grip_holds(still, target):
            self._let_go(side)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                spot,
                aim_grip,
                min_clear=retract_clear,
                width=width,
                height=height,
                detail="it slipped out of the hand after the lift. Look again and retry.",
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        self._clear_parked(side)
        other: Side = "right" if side == "left" else "left"
        if other in self._parked:
            p_spot, p_w, p_h = self._parked[other]
            st_post = self.status()
            if _matches_parked(p_spot, p_w, p_h) or self._parked_spot_verified_clear(
                other, st_post, p_spot, p_w, p_h
            ):
                self._stow_cleared_parked_side(other, st_post, p_spot, p_w, p_h)
        kg = float(weighed["applied"])
        return Outcome(True, f"holding it in the {side} hand, about {kg:.2f} kg", {"hand": side, "kg": kg})

    def _open_and_park_if_unconfirmed(
        self,
        side: Side,
        spot: np.ndarray,
        width: float | None,
        height: float | None,
    ) -> Outcome | None:
        """Open `side`'s gripper via `_open_and_let_go(side)`; whenever release is unconfirmed or interrupted after
        `held` has already cleared, record `_parked[side]` beside `(spot, width, height)` so a subsequent `pick`,
        `walk_to`, or `turn` never sweeps through the released object (CARBON-R10-2)."""
        try:
            unopened = self._open_and_let_go(side)
        except BaseException:
            try:
                cur_st = self.link.call("status")
                if isinstance(cur_st, dict) and side not in (cur_st.get("held") or {}):
                    self._set_parked(side, spot, width, height)
            except Exception:
                pass
            raise
        if unopened is not None:
            cur_st = self.status()
            if side not in (cur_st.get("held") or {}):
                self._set_parked(side, spot, width, height)
                data = dict(unopened.data or {"hand": side})
                data["parked"] = [side]
                return Outcome(False, unopened.detail, data, kind=unopened.kind)
            return unopened
        return None

    def _open_and_let_go(self, side: Side) -> Outcome | None:
        """Command `side`'s gripper open, confirm via `_settled_grip` that it settled at `GRIP_OPEN`, and clear
        `held`/`payload` via `_let_go(side)` (OPUS-R5-3, W4-PP-C2, W4-PP-I3, NEON-R6-1, NEON-R6-2).

        If cancelled early while still running (jaw opened < `JAW_MOVED`), restores the active closing squeeze so
        an object still between the jaws stays held (or `_watch_grips` detects a drop if it already slipped out).
        If stopped, E-stopped, unreadable, or already opened >= `JAW_MOVED`, clears `payload`/`held` rather than
        leaving zero-squeeze phantom hold state."""
        gripper = f"{side}_gripper"
        before_status = self.status()
        was_held = side in (before_status.get("held") or {})
        before_angle = _finite_servos(before_status.get("servos")).get(gripper)
        before_target = _finite_number((before_status.get("grip_targets") or {}).get(side))
        self._send("set_servos", angles={gripper: GRIP_OPEN})
        try:
            self._wait(0.8)
            opened = self._settled_grip(gripper)
        except BaseException as exc:
            if was_held:
                try:
                    cur_status = self.link.call("status")
                    cur_angle = _finite_servos(cur_status.get("servos")).get(gripper)
                    running = cur_status.get("safety") == "running" and not cur_status.get("emergency_stop")
                    barely_moved = (
                        cur_angle is not None
                        and before_angle is not None
                        and abs(cur_angle - GRIP_OPEN) > GRIP_OPEN_TOLERANCE
                        and cur_angle - before_angle < JAW_MOVED
                    )
                    if (
                        isinstance(exc, Cancelled)
                        and running
                        and barely_moved
                        and side in (cur_status.get("held") or {})
                    ):
                        squeeze = (
                            before_target
                            if before_target is not None
                            and before_target <= min(before_angle, cur_angle) - GRIP_REACHED + 1e-9
                            and before_target < GRIP_OPEN - GRIP_OPEN_TOLERANCE
                            else max(GRIP_CLOSED, min(before_angle, cur_angle) - GRIP_SQUEEZE)
                        )
                        self.link.call("set_servos", angles={gripper: squeeze})
                    else:
                        self._held_up.pop(side, None)  # type: ignore[arg-type]
                        self._held_max_h.pop(side, None)  # type: ignore[arg-type]
                        self.link.call("set_payload", side=side, kg=0.0)
                        self.link.call("set_held", side=side)
                except Exception:
                    pass
            raise
        if opened is None:
            still_held = side in (self.status().get("held") or {})
            if still_held:
                return Outcome(
                    False,
                    f"the {side} gripper gives no steady reading after opening, so release cannot be confirmed. "
                    f"The {side} hand still counts as holding it: check servo_faults in get_status",
                    {"hand": side},
                )
            return Outcome(
                False,
                f"the {side} gripper gives no steady reading after opening, so its final angle could not be confirmed, "
                f"though the {side} hand no longer counts as holding anything: check servo_faults in get_status",
                {"hand": side},
            )
        if abs(opened - GRIP_OPEN) > GRIP_OPEN_TOLERANCE:
            still_held = side in (self.status().get("held") or {})
            if still_held and before_angle is not None and opened - before_angle >= 0.15:
                # Jaw opened well past its pre-release contact angle before stalling shy of GRIP_OPEN: the object has
                # already released, so clear phantom held/payload rather than keeping feed-forward latched (NEON-R7-6).
                self._let_go(side)
                still_held = False
            if still_held:
                return Outcome(
                    False,
                    f"the {side} gripper did not confirm opening (reads {opened:.2f} rad, open is {GRIP_OPEN:.2f} rad). "
                    f"The {side} hand still counts as holding it: check servo_faults in get_status",
                    {"hand": side},
                )
            return Outcome(
                False,
                f"the {side} gripper did not settle at open (reads {opened:.2f} rad, open is {GRIP_OPEN:.2f} rad), "
                f"though the {side} hand no longer counts as holding anything: check servo_faults in get_status",
                {"hand": side},
            )
        self._let_go(side)
        return None

    @_abortable
    def place(self, x: float, y: float, z: float) -> Outcome:
        """Put the held object down with its middle at (x, y, z), let go, lift clear, and fold the hand back to tuck."""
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
        if status["behaviour"] != "stand":
            return Outcome(False, "place works only while standing still. Call stand first.")
        spot = np.array([x, y, z + DROP])
        held_width = _finite_number(holding.get(side))
        if held_width is None or held_width <= 0.0:
            return Outcome(False, f"no finite held width for the {side} hand")
        held_grip = kinematics.held(held_width)
        recorded_height = _finite_number((status.get("held_heights") or {}).get(side))
        held_up = _status_held_up(status, side)
        if held_up is None:
            held_up = self._held_up.get(side)
        held_max_h = self._held_max_h.get(side) if recorded_height is None else None
        start = self._arm_angles(side)
        other_side: Side = "right" if side == "left" else "left"
        ok_o, kind_o, avoid_obstacles, other_arm_angles, other_arm_pts = self._other_arm_avoidance(side, status)
        if not ok_o:
            if kind_o == "parked":
                return Outcome(
                    False,
                    f"cannot plan a collision-free placement with the {side} arm because the parked {other_side} arm's "
                    f"joint angles are unreadable; {_parked_hint(status)}",
                    {"hand": side, "parked": [other_side]},
                )
            return Outcome(
                False,
                f"cannot plan a collision-free placement with the {side} arm because the {other_side} arm's "
                "joint angles are unreadable",
                {"hand": side},
            )
        plan = place_plan(
            side,
            spot,
            held_width,
            start,
            height=recorded_height,
            held_up=held_up,
            max_height=held_max_h,
            avoid_obstacles=avoid_obstacles,
            other_arm=other_arm_angles,
        )
        if plan is None:
            if (avoid_obstacles or other_arm_angles is not None) and place_plan(
                side, spot, held_width, start, height=recorded_height, held_up=held_up, max_height=held_max_h
            ) is not None:
                if kind_o == "parked":
                    return Outcome(
                        False,
                        f"cannot plan a collision-free placement with the {side} arm while the {other_side} arm is parked "
                        f"beside an obstacle; {_parked_hint(status)}",
                        {"hand": side, "parked": [other_side]},
                    )
                if kind_o == "held":
                    return Outcome(
                        False,
                        f"cannot plan a collision-free placement with the {side} arm while the {other_side} arm is "
                        "holding an object in the way",
                        {"hand": side},
                    )
                return Outcome(
                    False,
                    f"cannot plan a collision-free placement with the {side} arm while the {other_side} arm is "
                    "extended in the way",
                    {"hand": side},
                )
            if held_up is not None and place_plan(
                side,
                spot,
                held_width,
                start,
                height=recorded_height,
                held_up=None,
                max_height=held_max_h,
                avoid_obstacles=avoid_obstacles,
                other_arm=other_arm_angles,
            ) is not None:
                in_hand_cos = float(np.clip(np.dot(held_up, _default_held_up(side)), -1.0, 1.0))
                in_hand_deg = math.degrees(math.acos(in_hand_cos))
                return Outcome(
                    False,
                    f"the object sits tilted in the {side} hand (picked at {in_hand_deg:.0f} deg); setting it down "
                    "here would leave it leaning past its tipping angle. Place it back near where it was picked, or "
                    "re-grasp it level (do not use release to drop it).",
                    {"hand": side},
                )
            if recorded_height is None and any(
                place_plan(
                    side,
                    spot,
                    held_width,
                    start,
                    height=probe_h,
                    held_up=held_up,
                    avoid_obstacles=avoid_obstacles,
                    other_arm=other_arm_angles,
                )
                is not None
                for probe_h in (0.08, min(0.04, held_width))
            ):
                return Outcome(
                    False,
                    "cannot plan an upright, collision-free placement without knowing the object's height "
                    "(omitting height assumes a taller object). Pick with exact height, walk closer, or choose "
                    "another spot.",
                )
            return Outcome(False, "that point is out of the arm's reach")
        above, down = plan
        z_table_place = None if recorded_height is None else float(spot[2]) - DROP - recorded_height / 2.0
        eff_h = MAX_HEIGHT if recorded_height is None else float(recorded_height)
        eff_h_upright = _unknown_height(np.array([x, y, z])) if recorded_height is None else float(recorded_height)
        if recorded_height is None and held_max_h is not None and math.isfinite(held_max_h) and held_max_h > 0.0:
            eff_h_upright = min(eff_h_upright, float(held_max_h))
        eff_h_table = eff_h_upright
        tall_upright = eff_h_upright > 2.5 * held_width
        held_cyl = (held_grip, held_width, eff_h, held_up)
        unstuck = _safe_sag_unstick_pose(
            side, start, held_grip, held_width, eff_h_table, z_table=z_table_place, held_up=held_up
        )
        if unstuck is not None and (avoid_obstacles or other_arm_pts is not None):
            if any(
                _path_hits_object(
                    side, start, unstuck, sp, ow, oh, held_grip, r_pad=0.008, z_pad=0.008, held_cyl=held_cyl
                )
                for sp, ow, oh in avoid_obstacles
            ) or _path_hits_arm(side, start, unstuck, other_arm_pts, held_cyl=held_cyl):
                unstuck = None
        if unstuck is not None:
            self._move_arm(side, unstuck, _arm_slew_seconds(start, unstuck, 0.6))
            start = self._arm_angles(side)
        start_carry = _place_carry_pose(
            side,
            start,
            held_width,
            recorded_height,
            held_up=held_up,
            tall_upright=tall_upright,
            max_height=eff_h_table,
        )
        route = (
            "carry"
            if start_carry is None
            else _place_entry_route(
                side,
                start,
                above,
                start_carry,
                held_grip,
                held_width,
                recorded_height,
                spot,
                held_up=held_up,
                max_height=held_max_h,
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        )
        if route is None or kinematics.grip_point(side, start)[2] < z + DROP or route == "carry":
            # A hanging arm, an unverified sagged start (`route is None`), or a direct transit that would dip/flip/clip
            # folds through `_place_carry_pose` first, matching `place_plan` (M11, W4-PP-M2, NEON-R8-4, CARBON-R8-1,
            # NEON-R10-7, NEON-R12-1, NEON-R12-2, OPUS-R13-2).
            self._fold_held_arms(
                self.status(),
                sides=(side,),
                z_table=z_table_place,
                tall_upright=tall_upright,
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
                max_heights={side: eff_h_table},
            )
            if route is None:
                folded = self._arm_angles(side)
                folded_carry = _place_carry_pose(
                    side,
                    folded,
                    held_width,
                    recorded_height,
                    held_up=held_up,
                    tall_upright=tall_upright,
                    max_height=eff_h_table,
                )
                if (
                    folded_carry is None
                    or _place_entry_route(
                        side,
                        folded,
                        above,
                        folded_carry,
                        held_grip,
                        held_width,
                        recorded_height,
                        spot,
                        held_up=held_up,
                        max_height=held_max_h,
                        avoid_obstacles=avoid_obstacles,
                        other_arm_pts=other_arm_pts,
                    )
                    is None
                ):
                    return Outcome(
                        False,
                        f"cannot transit the {side} arm safely to the spot from its current pose",
                        {"hand": side},
                    )
        min_clear = max(CLEAR, eff_h / 2.0 + 0.03)
        obj_center = np.array([x, y, z])
        gripper = f"{side}_gripper"
        cur_pre_above = self._arm_angles(side)
        if (avoid_obstacles or other_arm_pts is not None) and (
            any(
                _transit_hits_object(side, cur_pre_above, above, sp, ow, oh, held_grip, held_cyl=held_cyl)
                for sp, ow, oh in avoid_obstacles
            )
            or _transit_hits_arm(side, cur_pre_above, above, held_grip, other_arm_pts, held_cyl=held_cyl)
        ):
            if kind_o == "parked":
                return Outcome(
                    False,
                    f"cannot transit the {side} arm safely past the parked {other_side} arm/obstacle",
                    {"hand": side, "parked": [other_side]},
                )
            return Outcome(
                False,
                f"cannot transit the {side} arm safely past the {other_side} arm/object",
                {"hand": side},
            )
        self._transit_arm(side, above, held_grip, detour=start_carry)
        after_above = self.status()
        if self._dropped(after_above, [side]) or side not in (after_above.get("held") or {}):
            self._held_up.pop(side, None)
            self._held_max_h.pop(side, None)
            self._send("set_payload", side=side, kg=0.0)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                obj_center,
                held_grip,
                min_clear=min_clear,
                width=held_width,
                height=recorded_height,
                detail=f"the {side} hand dropped it on the way to the spot: look for it",
                data={"hand": side, "dropped": [side]},
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        self._move_arm(side, down, _arm_slew_seconds(self._arm_angles(side), down, 1.5))
        after_down = self.status()
        if self._dropped(after_down, [side]) or side not in (after_down.get("held") or {}):
            self._held_up.pop(side, None)
            self._held_max_h.pop(side, None)
            self._send("set_payload", side=side, kg=0.0)
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            self._wait(0.8)
            return self._abandon_arm(
                side,
                obj_center,
                held_grip,
                min_clear=min_clear,
                width=held_width,
                height=recorded_height,
                detail=f"the {side} hand dropped it on the way to the spot: look for it",
                data={"hand": side, "dropped": [side]},
                avoid_obstacles=avoid_obstacles,
                other_arm_pts=other_arm_pts,
            )
        reached = (link_transforms(self._arm_angles(side))[f"{side}_hand"] @ held_grip)[:3]
        if float(np.linalg.norm(reached - spot)) > GRASP_ARRIVAL:
            self._move_arm(side, above, _arm_slew_seconds(self._arm_angles(side), above, 1.5))
            after_back = self.status()
            if self._dropped(after_back, [side]) or side not in (after_back.get("held") or {}):
                self._held_up.pop(side, None)
                self._held_max_h.pop(side, None)
                self._send("set_payload", side=side, kg=0.0)
                self._send("set_servos", angles={gripper: GRIP_OPEN})
                self._wait(0.8)
                return self._abandon_arm(
                    side,
                    obj_center,
                    held_grip,
                    min_clear=min_clear,
                    width=held_width,
                    height=recorded_height,
                    detail=f"the hand did not reach the spot and the {side} hand dropped it: look for it",
                    data={"hand": side, "dropped": [side]},
                    avoid_obstacles=avoid_obstacles,
                    other_arm_pts=other_arm_pts,
                )
            return Outcome(
                False,
                f"the hand did not reach the spot (something under it may be in the way); "
                f"the {side} hand still holds it. Look again and retry",
                {"hand": side},
            )
        unopened = self._open_and_park_if_unconfirmed(side, obj_center, held_width, recorded_height)
        if unopened is not None:
            return unopened
        retract_place_kw: dict[str, Any] = {
            "min_clear": min_clear,
            "width": held_width,
            "height": recorded_height,
            "planned_start": down,
        }
        if avoid_obstacles or other_arm_pts is not None:
            retract_place_kw["avoid_obstacles"] = avoid_obstacles
            retract_place_kw["other_arm_pts"] = other_arm_pts
        retracted = self._retract_empty(side, obj_center, held_grip, **retract_place_kw)
        if not retracted:
            return Outcome(
                False,
                f"released it at the spot, but the {side} arm cannot fold back without hitting it, so it stays "
                f"raised; {_parked_hint(self.status())}",
                {"hand": side, "parked": [side]},
            )
        return Outcome(True, f"released it from the {side} hand")

    @_abortable
    def release(self, hand: str) -> Outcome:
        """Open one gripper where the hand is, forget what it held, and fold an extended arm back while standing.

        For a hand left closed on something by a pick that ended early. Whatever it holds drops where it is, so set an
        object down with place when place can reach the spot (Fable R3 R3-SW-6). Do not use release to work around a
        place tilt or tipping-angle refusal (OPUS-R12-1). Routes shy-open or interrupted releases through
        `_open_and_park_if_unconfirmed()` and preserves `(prev_width, prev_height)` through post-open stowing so
        short released objects fold cleanly and parked metadata keeps `< 4.5 cm` heights (CARBON-R11-3, NEON-R11-5,
        CARBON-R12-4).
        """
        if hand not in ("left", "right"):
            return Outcome(False, f"no hand '{hand}': left or right")
        side: Side = hand  # type: ignore[assignment]
        before = self.status()
        holding = before.get("held") or {}
        was_held = side in holding
        prev_width = _finite_number(holding.get(side)) if was_held else None
        prev_height = _finite_number((before.get("held_heights") or {}).get(side)) if was_held else None
        angles = _finite_joint_angles(before.get("joints"))
        cur_spot: np.ndarray | None = None
        extended = False
        if all(name in angles for name in kinematics.joint_names(side)):
            cur_arm = {name: angles.get(name, 0.0) for name in (*kinematics.joint_names(side), f"{side}_wrist_roll")}
            extended = not _is_stowed_empty(side, cur_arm)
            grip_off = kinematics.held(prev_width) if prev_width is not None else kinematics.GRIP_OFFSET
            cur_spot = (kinematics._arm_poses(side, cur_arm)[1] @ grip_off)[:3]
        if side in self._parked and not was_held:
            park_spot, park_w, park_h = self._parked[side]
            unopened = self._open_and_park_if_unconfirmed(side, park_spot, park_w, park_h)
        elif cur_spot is not None and extended:
            unopened = self._open_and_park_if_unconfirmed(side, cur_spot, prev_width, prev_height)
        else:
            unopened = self._open_and_let_go(side)
        if unopened is not None:
            return unopened
        after = self.status()
        if after.get("behaviour") == "stand":
            if not self._stow_empty_side(
                side,
                after,
                released_width=prev_width if was_held else None,
                released_height=prev_height if was_held else None,
                released_spot=cur_spot if was_held else None,
            ):
                return Outcome(
                    False,
                    f"opened the {hand} hand, but the {hand} arm is parked beside an object and cannot fold back "
                    f"without hitting it; {_parked_hint(after)}",
                    {"hand": hand, "parked": [hand]},
                )
        return Outcome(True, f"opened the {hand} hand; it holds nothing now")
