"""What the 2026-12-02 Gemini 4 Neon review found in the arm's inverse kinematics (M11)."""

from __future__ import annotations

import numpy as np
import pytest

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


def _into_chassis(side: str, angles: dict[str, float], grip: np.ndarray) -> float:
    """How far the arm's links, as the model's capsules and the hand's box, reach into the CAD torso chassis, metres;
    negative when clear. Measured as each link's radius less the distance from its axis to the chassis box."""
    poses = link_transforms(angles)
    shoulder = kinematics.shoulder(side)
    elbow, wrist = poses[f"{side}_forearm"][:3, 3], poses[f"{side}_hand"][:3, 3]
    tip = (poses[f"{side}_hand"] @ grip)[:3]
    low, high = kinematics.CHASSIS
    deepest = -np.inf
    for a, b, radius in ((shoulder, elbow, 0.025), (elbow, wrist, 0.022), (wrist, tip, 0.03)):
        for t in np.linspace(0.0, 1.0, 81):
            p = a + t * (b - a)
            if np.linalg.norm(p - shoulder) <= kinematics.ROOT:
                continue
            outside = np.maximum(np.maximum(low - p, p - high), 0.0)
            gap = float(np.linalg.norm(outside)) if np.any(outside > 0) else -float(np.min(np.minimum(p - low, high - p)))
            deepest = max(deepest, radius - gap)
    return deepest


def test_no_link_of_a_planned_arm_enters_the_chassis() -> None:
    """The lines through the links were checked against a box 2 cm inside TORSO, and close-in reaches the IK accepted
    put the forearm 18.5 mm and the hand 15 mm into the chassis (Neon re-check 2026-12-02, tk1-skills-3 F2)."""
    grip = kinematics.aim(0.04)
    targets = [(0.16, 0.10, 0.16), (0.16, 0.0, 0.05), (0.20, 0.05, 0.10), (0.12, 0.05, 0.22)]
    targets += [(x, y, z) for x in (0.12, 0.16, 0.20) for y in (-0.05, 0.0, 0.05, 0.10) for z in (0.05, 0.15, 0.25)]
    for target in targets:
        angles = kinematics.solve("left", np.array(target), _hanging("left"), grip=grip)
        if angles is not None:
            assert _into_chassis("left", angles, grip) <= 0.0, target
        angles = reach("left", np.array(target), _hanging("left"), grip)
        if angles is not None:
            assert _into_chassis("left", angles, grip) <= 0.0, target


def test_the_arm_the_skills_use_stays_clear_of_the_chassis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grown by the links' radii, the chassis must still leave the hanging arm and the carry pose alone, and refuse a
    table reach only where the arm the IK found without the check touches the chassis. An elbow-out seed that found
    those reaches another way broke the grasp's continuity between its steps, and picks closed on nothing; the IK now
    rolls the shoulder out from where the arm is."""
    from skills.robot import carry_pose, grasp_plan

    for side in ("left", "right"):
        assert not kinematics.arm_in_torso(side, _hanging(side))
        assert not kinematics.arm_in_torso(side, _hanging(side) | carry_pose(side))
    grid = [(x, y, z) for x in (0.16, 0.20, 0.25, 0.30, 0.35) for y in (0.04, 0.10, 0.16, 0.22) for z in (0.06, 0.10, 0.15)]
    checked = {t for t in grid if grasp_plan("left", np.array(t), 0.04, _hanging("left")) is not None}
    monkeypatch.setattr(kinematics, "arm_in_torso", lambda *args, **kwargs: False)
    unchecked = {t: grasp_plan("left", np.array(t), 0.04, _hanging("left")) for t in grid}
    refused = {target: plan for target, plan in unchecked.items() if plan is not None and target not in checked}
    assert refused, "the grid reaches no target the check refuses, so nothing below runs (tk1-skills-6 F4)"
    for target, plan in refused.items():
        touching = max(_into_chassis("left", _hanging("left") | step, kinematics.aim(0.04)) for step in plan)
        assert touching > 0.0, f"{target} is refused with the arm {-touching * 1000:.1f} mm clear"
    assert len(checked) >= 12, len(checked)


def test_the_chassis_is_the_cad_torso() -> None:
    torso = pytest.importorskip("cad.torso")
    low, high = kinematics.CHASSIS
    assert high[0] == pytest.approx(torso.HALF_DEPTH / 1000.0) and low[0] == pytest.approx(-high[0])
    assert high[1] == pytest.approx(torso.WEB_OUT / 1000.0, abs=1e-4) and low[1] == pytest.approx(-high[1])
    assert low[2] == pytest.approx(torso.PELVIS_Z0 / 1000.0, abs=1e-4)
    assert high[2] == pytest.approx((torso.TOP_Z + torso.TOP_SHEET) / 1000.0, abs=1e-4)
