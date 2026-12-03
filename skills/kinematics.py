"""Arm reach: where the grip point is for given arm angles, and which angles put it at a target."""

from __future__ import annotations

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


def held(width: float) -> np.ndarray:
    """Where a held object's centre sits in the hand frame: pressed against the fixed jaw."""
    return np.array([FIXED_JAW_FACE + width / 2.0, 0.0, GRIP[2], 1.0])


def aim(width: float) -> np.ndarray:
    """The point in the hand frame to put on an object's centre before closing: the fixed jaw clear of its side."""
    return np.array([FIXED_JAW_FACE + width / 2.0 + CLEARANCE, 0.0, GRIP[2], 1.0])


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


def inside_torso(point: np.ndarray) -> bool:
    low, high = TORSO
    return bool(np.all(point >= low) and np.all(point <= high))


def elbow_point(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    return link_transforms(angles)[f"{side}_forearm"][:3, 3]


ROOT = 0.06
"""Metres of the upper arm from the shoulder that the torso check leaves out: the arm's root is fixed to the torso."""


CHASSIS = (np.array([-0.052, -0.1262, 0.0824]), np.array([0.052, 0.1262, 0.432]))
"""The torso chassis itself, metres in the base frame: cad/torso.py's side pans (HALF_DEPTH, WEB_OUT) from the pelvis
plate (PELVIS_Z0) to the top of the top plate (TOP_Z + TOP_SHEET). tests/test_neon_2026_12_skills_ik.py holds it to
the CAD."""

LINK_RADIUS = {"upper_arm": 0.025, "forearm": 0.022, "hand": 0.03}
"""How far each arm link reaches from the line through its joints, metres: the model's upper arm and forearm capsules
(assets/tk1.xml) and the hand box's largest half-extent. The arm hanging beside the body, 0.174 m out, clears the
chassis grown by these with 18 mm to spare."""


def arm_in_torso(side: Side, angles: Mapping[str, float], grip: np.ndarray = GRIP_OFFSET) -> bool:
    """Whether the arm passes into the torso chassis: the shoulder to the elbow past ROOT, the elbow to the wrist, and
    the wrist to `grip`, each grown by its link's radius. Only the target and the elbow were checked, and reaching close
    in across the chest the upper arm passed 1.5 cm into the torso, where on the robot it would stall and trip the
    arm-blocked stop (Neon review 2026-12-02, M11). Then the lines through the links were checked, not the links, against
    a box 2 cm inside TORSO, and the hand and forearm passed up to 18.5 mm into the chassis; the shoulder's own 92 mm
    and the wrist were skipped (Neon re-check 2026-12-02, tk1-skills-3 F2)."""
    poses = link_transforms(angles)
    root = shoulder(side)
    elbow, wrist = poses[f"{side}_forearm"][:3, 3], poses[f"{side}_hand"][:3, 3]
    if inside_torso(elbow):
        return True
    point_of_grip = (poses[f"{side}_hand"] @ grip)[:3]
    segments = (
        (root, elbow, LINK_RADIUS["upper_arm"]),
        (elbow, wrist, LINK_RADIUS["forearm"]),
        (wrist, point_of_grip, LINK_RADIUS["hand"]),
    )
    low, high = CHASSIS
    for start, end, radius in segments:
        for t in np.linspace(0.0, 1.0, 41):
            point = start + t * (end - start)
            # the distance from the link's axis to the chassis box, corners rounded as a capsule meets them
            if np.linalg.norm(point - root) > ROOT and np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0.0)) < radius:
                return True
    return False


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
        hand = link_transforms(angles)[f"{side}_hand"]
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
            if pointing is not None:
                step += free @ (0.5 * turning.T @ (pointing - axis))
            if clash:
                # On the target with the forearm on the torso's side pan, as reaching across the front puts it: roll
                # the shoulder out with the spare freedom, keeping the grip point, from where the arm is, so a grasp's
                # next step starts from the arm this one left (Neon re-check 2026-12-02, tk1-skills-3 F2)
                step += free @ (np.array([0.0, 0.15, 0.0, 0.0]) * (1.0 if side == "left" else -1.0))
            q = np.clip(q + np.clip(step, -0.2, 0.2), lower, upper)
        if best is not None:
            return best[1]
    return None
