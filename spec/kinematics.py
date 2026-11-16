"""Forward kinematics of the link tree in spec.robot. Pure numpy, shared by CAD and simulation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from spec.robot import JOINTS, SERVO_JOINTS, WHEEL_JOINTS, Joint, ServoJoint

BASE = "base"


def rotation(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def transform(rot: np.ndarray, pos: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = pos
    return out


def parent_joint(joints: tuple[Joint, ...] = JOINTS) -> dict[str, Joint | ServoJoint]:
    """Each non-base link, keyed to the joint that attaches it to its parent."""
    return {j.child: j for j in (*joints, *SERVO_JOINTS)}


def link_names() -> list[str]:
    return [BASE, *parent_joint()]


def link_transforms(angles: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
    """Base-frame pose of every link for the given joint angles. Missing joints are at zero."""
    angles = angles or {}
    joints = parent_joint((*JOINTS, *WHEEL_JOINTS))
    poses: dict[str, np.ndarray] = {BASE: np.eye(4)}

    def solve(link: str) -> np.ndarray:
        if link not in poses:
            joint = joints[link]
            local = transform(rotation(joint.axis, angles.get(joint.name, 0.0)), joint.origin)
            poses[link] = solve(joint.parent) @ local
        return poses[link]

    for name in joints:
        solve(name)
    return poses
