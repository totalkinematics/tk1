"""Gravity torques on the arm joints, so the arms hold where they are sent instead of sagging.

Each arm joint carries the weight of every link beyond it, and of what its hand holds. The masses and centres of mass
are the CAD's, in assets/inertials.json, and the geometry is spec.kinematics, so the robot and the simulation agree.
A held object is a point mass at spec.robot.GRIP in its hand: without it 0.5 kg sagged the grip about 29 mm, three
times the top-half gate's 1 cm (review AR2-6).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from spec.kinematics import link_transforms
from spec.robot import ARM_JOINTS, GRIP, SERVO_JOINTS, Joint, Side

INERTIALS = Path(__file__).resolve().parent.parent / "assets" / "inertials.json"
G = 9.81
MAX_PAYLOAD_KG = 0.5
"""The most one hand is sized to carry, kg: the torque gate's payload. A payload the loop is given is clamped to it."""
GRIP_POINT = np.array([*GRIP, 1.0])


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

    def torques(
        self,
        angles: Mapping[str, float],
        down: np.ndarray | None = None,
        payload: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Torque each arm joint must add to hold the arm still. `down` is gravity's direction in the base frame.
        `payload` is the mass in kg each hand holds at GRIP, by side ('left', 'right'); a side left out is empty."""
        down = np.array([0.0, 0.0, -1.0]) if down is None else np.asarray(down, dtype=float)
        poses = link_transforms(angles)
        loads = {f"{side}_hand": float(kg) for side, kg in (payload or {}).items() if kg}
        held = {link: (poses[link] @ GRIP_POINT)[:3] for link in loads}
        out = {}
        for joint in self.joints:
            pose = poses[joint.parent]
            pivot = pose[:3, :3] @ np.array(joint.origin) + pose[:3, 3]
            axis = pose[:3, :3] @ np.array(joint.axis)
            moment = np.zeros(3)
            for link in self.carried[joint.name]:
                centre = poses[link][:3, :3] @ self.com[link] + poses[link][:3, 3]
                moment += np.cross(centre - pivot, self.mass[link] * G * down)
                if link in held:
                    moment += np.cross(held[link] - pivot, loads[link] * G * down)
            out[joint.name] = -float(axis @ moment)
        return out

    def weigh(
        self,
        side: Side,
        angles: Mapping[str, float],
        measured: Mapping[str, float],
        down: np.ndarray | None = None,
    ) -> float:
        """The mass in kg at `side`'s GRIP that best explains the `measured` torques of that arm, by least squares.

        Held still, an arm's output torque balances gravity whatever share its position gains carry, so this reads the
        load and not the sag. Not clamped: the caller judges a negative or oversized answer.
        """
        bare = self.torques(angles, down)
        loaded = self.torques(angles, down, {side: 1.0})
        names = [j.name for j in self.joints if j.name.startswith(f"{side}_")]
        per_kg = np.array([loaded[name] - bare[name] for name in names])
        residual = np.array([measured[name] - bare[name] for name in names])
        return float(per_kg @ residual / max(float(per_kg @ per_kg), 1e-9))
