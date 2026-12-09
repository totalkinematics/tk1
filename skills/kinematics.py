"""Arm reach: where the grip point is for given arm angles, and which angles put it at a target."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS, FIXED_JAW_FACE, GRIP, JOINT_BY_NAME, Side

ARM_ORDER = ("shoulder_pitch", "shoulder_roll", "arm_yaw", "elbow")
"""The four joints that move the grip point. Wrist roll turns the gripper about its own axis."""
GRIP_OFFSET = np.array([*GRIP, 1.0])
FIXED_JAW_TIP = np.array([-0.010, 0.0, -0.1157, 1.0])
"""The middle of the fixed jaw's end in the hand frame, metres: the one point of an open hand a person can measure
from, so `skills.check reach` puts it on the point asked for (C7a). The end is about 5 mm square in the SO-101 model
and sits 3 mm off the hand's own plane, to a side that depends on how the gripper is mounted, so Y is left at 0.
tests/test_check.py holds X and Z to the vendor model."""
CLEARANCE = 0.008
"""Gap left between the fixed jaw and the object as the open hand comes down over it, metres."""
OPEN_JAW_MID = 0.025
"""X midpoint between the fixed jaw (-7 mm) and the SO-101 moving jaw tip (+57.1 mm) at GRIP_OPEN = 1.35 rad, metres."""


def held(width: float) -> np.ndarray:
    """Where a held object's centre sits in the hand frame: pressed against the fixed jaw."""
    return np.array([FIXED_JAW_FACE + width / 2.0, 0.0, GRIP[2], 1.0])


def aim(width: float) -> np.ndarray:
    """The point in the hand frame to put on an object's centre before closing: at least CLEARANCE from the fixed jaw
    when room allows, centred between the open jaws for wider objects so neither jaw strikes on descent."""
    return np.array([min(FIXED_JAW_FACE + width / 2.0 + CLEARANCE, OPEN_JAW_MID), 0.0, GRIP[2], 1.0])


REACH = DIMENSIONS.upper_arm + DIMENSIONS.elbow_to_grip


def joint_names(side: Side) -> list[str]:
    return [f"{side}_{name}" for name in ARM_ORDER]


def grip_point(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    """Grip point in the base frame, metres."""
    return (link_transforms(angles)[f"{side}_hand"] @ GRIP_OFFSET)[:3]


def hand_axis(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    """The way the gripper points, from the wrist toward the jaw tips, in the base frame."""
    return -link_transforms(angles)[f"{side}_hand"][:3, 2]


def level_jaws(side: Side, angles: Mapping[str, float]) -> float:
    """The wrist roll that makes the jaws close horizontally, so they meet a standing object from its sides.

    The jaws open along the hand's X axis, and wrist roll turns that axis about the hand's own. Of the two
    rolls that level it, this picks the one that opens the moving jaw outward, away from the torso.
    """
    pose = link_transforms({**angles, f"{side}_wrist_roll": 0.0})[f"{side}_hand"]
    x, y = pose[:3, 0], pose[:3, 1]
    roll = float(np.arctan2(-x[2], y[2]))
    outward = 1.0 if side == "left" else -1.0
    joint = JOINT_BY_NAME[f"{side}_wrist_roll"]

    def opening(r: float) -> float:
        return float((np.cos(r) * x + np.sin(r) * y)[1] * outward)

    choices = [r for r in (roll, roll - np.pi, roll + np.pi) if joint.lower <= r <= joint.upper]
    return max(choices, key=opening)


def shoulder(side: Side) -> np.ndarray:
    return np.array(JOINT_BY_NAME[f"{side}_shoulder_pitch"].origin)


TORSO = (np.array([-0.075, -0.15, 0.08]), np.array([0.075, 0.15, 0.45]))
"""A box around the torso, metres in the base frame, with 2 cm of margin. No reach may end inside it."""
HEAD = (np.array([-0.085, -0.090, 0.432]), np.array([0.090, 0.090, 0.630]))
"""A keep-out box covering the neck, head shell, RealSense D435i, stereo pair, and landscape iPhone across pan/tilt."""
_SEGMENT_T = np.linspace(0.0, 1.0, 41)[:, None]


def inside_torso(point: np.ndarray) -> bool:
    return any(bool(np.all(point >= low) and np.all(point <= high)) for low, high in (TORSO, HEAD))


def elbow_point(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    return link_transforms(angles)[f"{side}_forearm"][:3, 3]


ROOT = 0.06
"""Metres of the upper arm from the shoulder that the torso check leaves out: the arm's root is fixed to the torso."""


CHASSIS = (np.array([-0.052, -0.1262, 0.0824]), np.array([0.052, 0.1262, 0.432]))
"""The torso chassis itself, metres in the base frame: cad/torso.py's side pans (HALF_DEPTH, WEB_OUT) from the pelvis
plate (PELVIS_Z0) to the top of the top plate (TOP_Z + TOP_SHEET). tests/test_neon_2026_12_skills_ik.py holds it to
the CAD."""

LINK_RADIUS = {"upper_arm": 0.025, "forearm": 0.022, "hand": 0.03, "jaw_tip": 0.02}
"""How far each arm link reaches from the line through its joints, metres: the model's upper arm and forearm capsules
(assets/tk1.xml), the hand box's largest half-extent, and the fixed jaw tip past GRIP. The arm hanging beside the body,
0.174 m out, clears the chassis grown by these with 18 mm to spare."""


_ARM_CHAIN = {
    side: tuple(
        JOINT_BY_NAME[f"{side}_{name}"]
        for name in ("shoulder_pitch", "shoulder_roll", "arm_yaw", "elbow", "wrist_roll")
    )
    for side in ("left", "right")
}


def _skew(axis: tuple[float, float, float]) -> np.ndarray:
    x, y, z = axis
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


_ARM_CHAIN_BATCH = {
    side: tuple(
        (
            joint.name,
            joint.child == f"{side}_forearm",
            k := _skew(joint.axis),
            k @ k,
            np.array(joint.origin, dtype=float),
        )
        for joint in chain
    )
    for side, chain in _ARM_CHAIN.items()
}


_EYE3 = np.eye(3)


def _arm_poses(side: Side, angles: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Exact `(elbow_pos, hand_tf)` in base frame along the 5-joint arm chain (matches `link_transforms`)."""
    rot = _EYE3
    pos = np.zeros(3)
    elbow = pos
    for name, is_forearm, k, k2, origin in _ARM_CHAIN_BATCH[side]:
        pos = pos + rot @ origin
        q = angles.get(name, 0.0)
        if q:
            rot = rot @ (_EYE3 + math.sin(q) * k + (1.0 - math.cos(q)) * k2)
        if is_forearm:
            elbow = pos.copy()
    tf = np.empty((4, 4))
    tf[:3, :3] = rot
    tf[:3, 3] = pos
    tf[3, :3] = 0.0
    tf[3, 3] = 1.0
    return elbow, tf


def arm_q_vector(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    """5-joint arm angle vector in `_ARM_CHAIN[side]` order (`shoulder_pitch..wrist_roll`)."""
    return np.array([angles.get(name, 0.0) for name, *_ in _ARM_CHAIN_BATCH[side]], dtype=float)


def arm_link_frames(
    side: Side, q_samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized base-frame `(rot, pos)` for `(upper_arm, forearm, hand)` across `n` batched 5-joint samples.

    Matches `link_transforms` exactly while running ~200x faster for dense path-vs-object collision checks
    (OPUS-R7-1, OPUS-R7-2)."""
    n = int(q_samples.shape[0])
    rot = np.broadcast_to(_EYE3, (n, 3, 3)).copy()
    pos = np.zeros((n, 3))
    upper_rot = np.zeros((n, 3, 3))
    upper_pos = np.zeros((n, 3))
    fore_rot = np.zeros((n, 3, 3))
    fore_pos = np.zeros((n, 3))
    for idx, (_name, is_forearm, k, k2, origin) in enumerate(_ARM_CHAIN_BATCH[side]):
        pos = pos + np.einsum("nij,j->ni", rot, origin)
        q = q_samples[:, idx]
        rj = _EYE3 + np.sin(q)[:, None, None] * k + (1.0 - np.cos(q))[:, None, None] * k2
        rot = rot @ rj
        if idx == 2:
            upper_rot, upper_pos = rot.copy(), pos.copy()
        elif is_forearm:
            fore_rot, fore_pos = rot.copy(), pos.copy()
    return upper_rot, upper_pos, fore_rot, fore_pos, rot, pos


def _arms_in_torso(side: Side, q_samples: np.ndarray, grip: np.ndarray) -> bool:
    """Single vectorized torso/head collision kernel shared by `arm_in_torso` (n=1) and `path_in_torso` (OPUS-R4-9).
    Fails closed (`True`) on any non-finite joint angle or grip offset (NEON-R5-6)."""
    if not (np.all(np.isfinite(q_samples)) and np.all(np.isfinite(grip))):
        return True
    n = int(q_samples.shape[0])
    rot = np.broadcast_to(_EYE3, (n, 3, 3)).copy()
    pos = np.zeros((n, 3))
    elbow = np.zeros((n, 3))
    for idx, (_name, is_forearm, k, k2, origin) in enumerate(_ARM_CHAIN_BATCH[side]):
        pos = pos + np.einsum("nij,j->ni", rot, origin)
        q = q_samples[:, idx]
        rj = _EYE3 + np.sin(q)[:, None, None] * k + (1.0 - np.cos(q))[:, None, None] * k2
        rot = rot @ rj
        if is_forearm:
            elbow = pos.copy()
    for low, high in (TORSO, HEAD):
        if bool(np.any(np.all((elbow >= low) & (elbow <= high), axis=1))):
            return True
    root = shoulder(side)
    wrist = pos
    point_of_grip = wrist + np.einsum("nij,j->ni", rot, grip[:3])
    jaw_tip = wrist + np.einsum("nij,j->ni", rot, FIXED_JAW_TIP[:3])
    root_sq = ROOT * ROOT
    t = _SEGMENT_T[None, :, :]
    for seg_a, seg_b, radius in (
        (np.broadcast_to(root, (n, 3)), elbow, LINK_RADIUS["upper_arm"]),
        (elbow, wrist, LINK_RADIUS["forearm"]),
        (wrist, point_of_grip, LINK_RADIUS["hand"]),
        (point_of_grip, jaw_tip, LINK_RADIUS["jaw_tip"]),
    ):
        pts = seg_a[:, None, :] + t * (seg_b - seg_a)[:, None, :]
        far = np.sum((pts - root) ** 2, axis=-1) > root_sq
        if not np.any(far):
            continue
        checked = pts[far]
        r_sq = radius * radius
        for low, high in (CHASSIS, HEAD):
            outside = np.maximum(np.maximum(low - checked, checked - high), 0.0)
            if bool(np.any(np.sum(outside * outside, axis=1) < r_sq)):
                return True
    return False


def arm_in_torso(side: Side, angles: Mapping[str, float], grip: np.ndarray = GRIP_OFFSET) -> bool:
    """Whether the arm passes into the torso chassis or head/phone keep-out: the shoulder to the elbow past ROOT,
    the elbow to the wrist, the wrist to `grip`, and `grip` to `FIXED_JAW_TIP`, each grown by its link's radius."""
    q = np.array([[angles.get(name, 0.0) for name, *_ in _ARM_CHAIN_BATCH[side]]], dtype=float)
    return _arms_in_torso(side, q, grip)


def path_in_torso(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray = GRIP_OFFSET,
    steps: int = 65,
) -> bool:
    """Whether the linear joint-space move from `start` to `end` passes through the torso chassis or head keep-out.

    Samples densely across `[0.0025, 0.9975]` with at most `0.015` rad per step on the largest joint delta so
    near-endpoint chassis grazing in `(0.0, 0.05)` and `(0.95, 1.0)` cannot slip between samples (CARBON-R3-4),
    and checks `arm_in_torso(side, start, grip)` on zero-delta moves so `path_in_torso(p, p) == arm_in_torso(p)`
    (NEON-R5-6)."""
    q0 = np.array([start.get(name, 0.0) for name, *_ in _ARM_CHAIN_BATCH[side]], dtype=float)
    q1 = np.array([end.get(name, 0.0) for name, *_ in _ARM_CHAIN_BATCH[side]], dtype=float)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1)) and np.all(np.isfinite(grip))):
        return True
    max_delta = float(np.max(np.abs(q1 - q0)))
    if max_delta == 0.0:
        return arm_in_torso(side, start, grip)
    count = max(steps, 65, math.ceil(max_delta / 0.015))
    alphas = np.linspace(0.0025, 0.9975, count)[:, None]
    return _arms_in_torso(side, (1.0 - alphas) * q0 + alphas * q1, grip)


def clear_waypoint(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray = GRIP_OFFSET,
) -> dict[str, float] | None:
    """An elbow-out intermediate pose that routes `start -> end` clear of the torso/head when the straight move
    collides, or None if no detour is found (or if the direct path is already clear)."""
    if not path_in_torso(side, start, end, grip):
        return None
    if arm_in_torso(side, end, grip):
        return None
    mirror = 1.0 if side == "left" else -1.0
    roll_name = f"{side}_shoulder_roll"
    pitch_name = f"{side}_shoulder_pitch"
    roll_joint = JOINT_BY_NAME[roll_name]
    names = tuple(sorted(set(start) | set(end)))
    mid = {name: 0.5 * (start.get(name, 0.0) + end.get(name, 0.0)) for name in names}
    base_roll = max(start.get(roll_name, 0.0) * mirror, end.get(roll_name, 0.0) * mirror, 0.0)
    for delta in (0.25, 0.45, 0.65, 0.85):
        out_roll = float(np.clip((base_roll + delta) * mirror, roll_joint.lower + 0.03, roll_joint.upper - 0.03))
        for pitch in (mid[pitch_name], min(start.get(pitch_name, 0.0), end.get(pitch_name, 0.0))):
            via = mid | {roll_name: out_roll, pitch_name: pitch}
            if (
                not arm_in_torso(side, via, grip)
                and not path_in_torso(side, start, via, grip)
                and not path_in_torso(side, via, end, grip)
            ):
                return via
    return None


def transit_clear(
    side: Side,
    start: Mapping[str, float],
    end: Mapping[str, float],
    grip: np.ndarray = GRIP_OFFSET,
) -> bool:
    """Whether `start -> end` clears the torso/head directly or via an elbow-out `clear_waypoint` detour."""
    return not path_in_torso(side, start, end, grip) or clear_waypoint(side, start, end, grip) is not None


def solve(
    side: Side,
    target: np.ndarray,
    start: Mapping[str, float],
    pointing: np.ndarray | None = None,
    tolerance: float = 0.004,
    grip: np.ndarray = GRIP_OFFSET,
) -> dict[str, float] | None:
    """Arm angles that put the grip point on `target`, or None if it is out of reach or outside the joint ranges.

    Four joints place a point with one degree of freedom to spare. Given `pointing`, that spare freedom turns
    the gripper as close to that direction as the arm allows, without moving the grip point.
    """
    if np.linalg.norm(target - shoulder(side)) > 0.97 * REACH or inside_torso(target):
        return None
    names = joint_names(side)
    joints = [JOINT_BY_NAME[name] for name in names]
    lower = np.array([j.lower for j in joints]) + 0.03
    upper = np.array([j.upper for j in joints]) - 0.03
    fixed = {k: v for k, v in start.items() if k not in names}
    mirror = 1.0 if side == "left" else -1.0
    here = np.array([start.get(name, 0.0) for name in names])
    seeds = [
        here,
        np.array([-0.8, 0.2, 0.0, -1.2]) * [1, mirror, 1, 1],
    ]

    def pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angles = fixed | dict(zip(names, q, strict=True))
        hand = _arm_poses(side, angles)[1]
        return (hand @ grip)[:3], -hand[:3, 2]

    for seed in seeds:
        q = np.clip(seed, lower, upper)
        best: tuple[float, dict[str, float]] | None = None
        for _ in range(200 if pointing is not None else 120):
            point, axis = pose(q)
            error = target - point
            clash = False
            if np.linalg.norm(error) < tolerance:
                solution = dict(zip(names, (float(v) for v in q), strict=True))
                clash = arm_in_torso(side, fixed | solution, grip)
                if not clash:
                    if pointing is None:
                        return solution
                    miss = float(np.linalg.norm(pointing - axis))
                    if best is None or miss < best[0]:
                        best = (miss, solution)
            jacobian, turning = np.zeros((3, len(names))), np.zeros((3, len(names)))
            for i in range(len(names)):
                nudged = q.copy()
                nudged[i] += 1.0e-4
                moved, turned = pose(nudged)
                jacobian[:, i] = (moved - point) / 1.0e-4
                turning[:, i] = (turned - axis) / 1.0e-4
            inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + 1.0e-4 * np.eye(3))
            step = inverse @ error
            free = np.eye(len(names)) - inverse @ jacobian  # moves that keep the grip point where it is
            if clash:
                # On the target with the forearm on the torso's side pan: suppress the pointing gradient while rolling
                # the shoulder out in the 1-DOF nullspace so pointing does not trap the arm inside the chassis
                step += free @ (np.array([0.0, 0.25, 0.0, 0.0]) * mirror)
            elif pointing is not None:
                step += free @ (0.5 * turning.T @ (pointing - axis))
            q = np.clip(q + np.clip(step, -0.2, 0.2), lower, upper)
        if best is not None:
            return best[1]
    return None
