"""Gravity torques on the arm joints, so the arms hold where they are sent instead of sagging.

Each arm joint carries the weight of every link beyond it. The masses and centres of mass are the CAD's, in
assets/inertials.json, and the geometry is spec.kinematics, so the robot and the simulation agree.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from spec.kinematics import link_transforms
from spec.robot import ARM_JOINTS, SERVO_JOINTS, Joint

INERTIALS = Path(__file__).resolve().parent.parent / "assets" / "inertials.json"
G = 9.81


class ArmGravity:
    def __init__(self, path: Path = INERTIALS, joints: Sequence[Joint] = ARM_JOINTS) -> None:
        raw = json.loads(path.read_text())
        self.joints = tuple(joints)
        self.mass = {link: float(entry["mass"]) for link, entry in raw.items()}
        self.com = {link: np.array(entry["com"], dtype=float) for link, entry in raw.items()}
        children: dict[str, list[str]] = {}
        for joint in (*self.joints, *SERVO_JOINTS):
            children.setdefault(joint.parent, []).append(joint.child)
        self.carried: dict[str, list[str]] = {}
        for joint in self.joints:
            links, stack = [], [joint.child]
            while stack:
                link = stack.pop()
                links.append(link)
                stack += children.get(link, [])
            self.carried[joint.name] = links

    def torques(self, angles: Mapping[str, float], down: np.ndarray | None = None) -> dict[str, float]:
        """Torque each arm joint must add to hold the arm still. `down` is gravity's direction in the base frame."""
        down = np.array([0.0, 0.0, -1.0]) if down is None else np.asarray(down, dtype=float)
        poses = link_transforms(angles)
        out = {}
        for joint in self.joints:
            pose = poses[joint.parent]
            pivot = pose[:3, :3] @ np.array(joint.origin) + pose[:3, 3]
            axis = pose[:3, :3] @ np.array(joint.axis)
            moment = np.zeros(3)
            for link in self.carried[joint.name]:
                centre = poses[link][:3, :3] @ self.com[link] + poses[link][:3, 3]
                moment += np.cross(centre - pivot, self.mass[link] * G * down)
            out[joint.name] = -float(axis @ moment)
        return out
