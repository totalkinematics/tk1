"""Arm reach: where the grip point is for given arm angles, and which angles put it at a target."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS, JOINT_BY_NAME, Side

ARM_ORDER = ("shoulder_pitch", "shoulder_roll", "arm_yaw", "elbow")
"""The four joints that move the grip point. Wrist roll turns the gripper about its own axis."""
GRIP_OFFSET = np.array([0.0, 0.0, -(DIMENSIONS.elbow_to_grip - DIMENSIONS.elbow_to_wrist), 1.0])
REACH = DIMENSIONS.upper_arm + DIMENSIONS.elbow_to_grip


def joint_names(side: Side) -> list[str]:
    return [f"{side}_{name}" for name in ARM_ORDER]


def grip_point(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    """Grip point in the base frame, metres."""
    return (link_transforms(angles)[f"{side}_hand"] @ GRIP_OFFSET)[:3]


def shoulder(side: Side) -> np.ndarray:
    return np.array(JOINT_BY_NAME[f"{side}_shoulder_pitch"].origin)


TORSO = (np.array([-0.075, -0.15, 0.08]), np.array([0.075, 0.15, 0.45]))
"""A box around the torso, metres in the base frame, with 2 cm of margin. No reach may end inside it."""


def inside_torso(point: np.ndarray) -> bool:
    low, high = TORSO
    return bool(np.all(point >= low) and np.all(point <= high))


def elbow_point(side: Side, angles: Mapping[str, float]) -> np.ndarray:
    return link_transforms(angles)[f"{side}_forearm"][:3, 3]


def solve(
    side: Side, target: np.ndarray, start: Mapping[str, float], tolerance: float = 0.004
) -> dict[str, float] | None:
    """Arm angles that put the grip point on `target`, or None if it is out of reach or outside the joint ranges."""
    if np.linalg.norm(target - shoulder(side)) > 0.97 * REACH:
        return None
    names = joint_names(side)
    joints = [JOINT_BY_NAME[name] for name in names]
    lower = np.array([j.lower for j in joints]) + 0.03
    upper = np.array([j.upper for j in joints]) - 0.03
    seeds = [
        np.array([start.get(name, 0.0) for name in names]),
        np.array([-0.8, 0.2, 0.0, -1.2]) * [1, 1 if side == "left" else -1, 1, 1],
    ]
    for seed in seeds:
        q = np.clip(seed, lower, upper)
        for _ in range(200):
            error = target - grip_point(side, dict(zip(names, q, strict=True)))
            if np.linalg.norm(error) < tolerance:
                solution = dict(zip(names, (float(v) for v in q), strict=True))
                if inside_torso(target) or inside_torso(elbow_point(side, solution)):
                    break
                return solution
            jacobian = np.zeros((3, len(names)))
            for i in range(len(names)):
                nudged = q.copy()
                nudged[i] += 1.0e-4
                jacobian[:, i] = (
                    grip_point(side, dict(zip(names, nudged, strict=True))) - (target - error)
                ) / 1.0e-4
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1.0e-4 * np.eye(3), error)
            q = np.clip(q + np.clip(step, -0.2, 0.2), lower, upper)
    return None
