"""Gravity torques on the arm joints, so the arms hold where they are sent instead of sagging.

Each arm joint carries the weight of every link beyond it, and of what its hand holds. The masses and centres of mass
are the CAD's, in assets/inertials.json, and the geometry is spec.kinematics, so the robot and the simulation agree.
A held object is a point mass at spec.robot.GRIP in its hand: without it 0.5 kg sagged the grip about 29 mm, three
times the top-half gate's 1 cm (review AR2-6).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from spec.kinematics import BASE, parent_joint
from spec.robot import ARM_JOINTS, GRIP, JOINTS, SERVO_JOINTS, WHEEL_JOINTS, Joint, Side

INERTIALS = Path(__file__).resolve().parent.parent / "assets" / "inertials.json"
G = 9.81
MAX_PAYLOAD_KG = 0.5
"""The most one hand is sized to carry, kg: the torque gate's payload. A payload the loop is given is clamped to it."""


class _Link:
    """One link of the arm tree with everything about it that never changes, as plain floats."""

    __slots__ = ("parent", "joint", "arm_joint", "axis", "origin", "mass", "moment", "load")

    def __init__(self, parent: int, joint: str, arm_joint: bool, axis, origin, mass: float, com, load: str | None):
        self.parent, self.joint, self.arm_joint = parent, joint, arm_joint
        self.axis, self.origin = tuple(map(float, axis)), tuple(map(float, origin))
        self.mass = mass
        self.moment = (mass * com[0], mass * com[1], mass * com[2])
        """Mass times centre of mass, in the link's own frame."""
        self.load = load
        """The payload key ('left', 'right') if this link is a hand."""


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
        # The tree `torques` walks, parents before children: every carried link and the links between it and the
        # base. Built once, so a control tick does float arithmetic only (Fable R4 R4-SW-2: the numpy version, a 4x4
        # pose per link and a cross product per joint and link, was over half the tick).
        attached = parent_joint((*JOINTS, *WHEEL_JOINTS))
        arm_names = {joint.name for joint in self.joints}
        index: dict[str, int] = {BASE: -1}
        self._links: list[_Link] = []

        carried = {link for links in self.carried.values() for link in links}

        def add(link: str) -> int:
            if link not in index:
                joint = attached[link]
                assert abs(math.hypot(*joint.axis) - 1.0) < 1e-9, f"{joint.name}: its axis is not a unit vector"
                parent = add(joint.parent)
                index[link] = len(self._links)
                side = link.removesuffix("_hand") if link.endswith("_hand") else None
                self._links.append(
                    _Link(
                        parent,
                        joint.name,
                        joint.name in arm_names,
                        joint.axis,
                        joint.origin,
                        self.mass[link] if link in carried else 0.0,
                        self.com[link] if link in carried else (0.0, 0.0, 0.0),
                        side,
                    )
                )
            return index[link]

        for link in sorted(carried):
            add(link)

    def torques(
        self,
        angles: Mapping[str, float],
        down: np.ndarray | None = None,
        payload: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Torque each arm joint must add to hold the arm still. `down` is gravity's direction in the base frame.
        `payload` is the mass in kg each hand holds at GRIP, by side ('left', 'right'); a side left out is empty.

        Exact at every call, nothing cached between ticks. Outward, gravity's direction is turned into each link's own
        frame; inward, each link hands its parent its mass and first moment. A joint's torque is then its axis dotted
        with (first moment of everything it carries, about its pivot) x (gravity), all in the child link's frame, where
        the axis is the joint's own constant.
        """
        if down is None:
            base_down = (0.0, 0.0, -1.0)
        else:
            base_down = (float(down[0]), float(down[1]), float(down[2]))
        links = self._links
        count = len(links)
        downs: list[tuple[float, float, float]] = [base_down] * count
        turns: list[tuple[float, float]] = [(0.0, 0.0)] * count
        for i, link in enumerate(links):
            angle = angles.get(link.joint, 0.0)
            vx, vy, vz = downs[link.parent] if link.parent >= 0 else base_down
            if angle:
                if not math.isfinite(angle):  # as numpy answered: NaN torques, which the supervisor refuses by name
                    return dict.fromkeys((joint.name for joint in self.joints), math.nan)
                s, c1 = math.sin(angle), 1.0 - math.cos(angle)
                turns[i] = (s, c1)
                kx, ky, kz = link.axis
                ax, ay, az = ky * vz - kz * vy, kz * vx - kx * vz, kx * vy - ky * vx  # axis x v
                # the transpose of spec.kinematics.rotation: v - s (k x v) + (1 - c) k x (k x v)
                vx, vy, vz = (
                    vx - s * ax + c1 * (ky * az - kz * ay),
                    vy - s * ay + c1 * (kz * ax - kx * az),
                    vz - s * az + c1 * (kx * ay - ky * ax),
                )
            downs[i] = (vx, vy, vz)
        masses = [link.mass for link in links]
        moments = [link.moment for link in links]
        out: dict[str, float] = {}
        for i in range(count - 1, -1, -1):
            link = links[i]
            mass = masses[i]
            mx, my, mz = moments[i]
            if link.load is not None and payload:
                kg = float(payload.get(link.load) or 0.0)
                if kg:
                    mass += kg
                    mx, my, mz = mx + kg * GRIP[0], my + kg * GRIP[1], mz + kg * GRIP[2]
            kx, ky, kz = link.axis
            if link.arm_joint:
                dx, dy, dz = downs[i]
                out[link.joint] = -G * (
                    kx * (my * dz - mz * dy) + ky * (mz * dx - mx * dz) + kz * (mx * dy - my * dx)
                )
            parent = link.parent
            if parent >= 0:
                s, c1 = turns[i]
                if s or c1:  # into the parent's frame: v + s (k x v) + (1 - c) k x (k x v)
                    ax, ay, az = ky * mz - kz * my, kz * mx - kx * mz, kx * my - ky * mx
                    mx, my, mz = (
                        mx + s * ax + c1 * (ky * az - kz * ay),
                        my + s * ay + c1 * (kz * ax - kx * az),
                        mz + s * az + c1 * (kx * ay - ky * ax),
                    )
                ox, oy, oz = link.origin
                px, py, pz = moments[parent]
                moments[parent] = (px + mx + mass * ox, py + my + mass * oy, pz + mz + mass * oz)
                masses[parent] += mass
        return {joint.name: out[joint.name] for joint in self.joints}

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
