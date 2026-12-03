"""What the 2026-12-02 Gemini 4 Neon review found in the arm's inverse kinematics (M11)."""

from __future__ import annotations

import numpy as np

from lowlevel.control import ARM_JOINTS
from skills import kinematics
from skills.robot import reach
from spec.kinematics import link_transforms


def _hanging(side: str) -> dict[str, float]:
    return {j.name: 0.0 for j in ARM_JOINTS if j.name.startswith(side)}


def _deepest_in_torso(side: str, angles: dict[str, float]) -> float:
    """How far inside the torso's own surface (TORSO less its 2 cm margin) the arm reaches, metres; 0 if not."""
    poses = link_transforms(angles)
    upper, elbow = poses[f"{side}_upper_arm"][:3, 3], poses[f"{side}_forearm"][:3, 3]
    grip = (poses[f"{side}_hand"] @ kinematics.GRIP_OFFSET)[:3]
    low, high = kinematics.TORSO[0] + 0.02, kinematics.TORSO[1] - 0.02
    deepest = 0.0
    for a, b in ((upper, elbow), (elbow, grip)):
        for t in np.linspace(0.0, 1.0, 41):
            p = a + t * (b - a)
            if np.linalg.norm(p - kinematics.shoulder(side)) > 0.06:  # the arm's root is attached to the torso
                deepest = max(deepest, float(np.min(np.minimum(p - low, high - p))))
    return deepest


def test_no_reach_puts_the_arm_through_the_torso() -> None:
    """Only the target and the elbow were checked against the torso: reaching close in across the chest, 0.27 m from
    the shoulder and inside the reach pick names, the upper arm passed 1.5 cm into the torso, where on the robot it
    would stall and trip the arm-blocked stop."""
    for target in ((0.12, -0.05, 0.15), (0.12, 0.0, 0.1), (0.12, -0.05, 0.2)):
        angles = reach("left", np.array(target), _hanging("left"), kinematics.aim(0.04))
        assert angles is None or _deepest_in_torso("left", angles) <= 0.0, (target, angles)


def test_a_target_inside_the_torso_is_refused_at_once() -> None:
    assert kinematics.solve("left", np.array([0.0, 0.0, 0.3]), _hanging("left")) is None
