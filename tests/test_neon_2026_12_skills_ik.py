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
    monkeypatch.setattr(kinematics, "_arms_in_torso", lambda *args, **kwargs: False)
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


def test_opus_r4_9_single_torso_check_implementation_and_batch_scalar_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R4-9: arm_in_torso and path_in_torso must share ONE vectorized implementation with no fragile
    module-global identity dispatch (`_DEFAULT_ARM_IN_TORSO`), and batch path checks must agree 100% with
    scalar per-pose checks across random and boundary in-limit moves for both arms."""
    import math

    from spec.robot import JOINT_BY_NAME

    assert not hasattr(kinematics, "_DEFAULT_ARM_IN_TORSO"), "fragile function-identity dispatch still present"
    assert hasattr(kinematics, "_arms_in_torso"), "expected unified _arms_in_torso kernel"

    rng = np.random.default_rng(20261207)
    for side in ("left", "right"):
        chain = [JOINT_BY_NAME[f"{side}_{n}"] for n in ("shoulder_pitch", "shoulder_roll", "arm_yaw", "elbow", "wrist_roll")]
        lows = np.array([j.lower for j in chain])
        highs = np.array([j.upper for j in chain])
        names = [j.name for j in chain]
        grip = kinematics.aim(0.04) if side == "left" else kinematics.GRIP_OFFSET

        # Compare path_in_torso against scalar arm_in_torso loop across 150 random moves per arm
        for _ in range(150):
            q0 = rng.uniform(lows, highs)
            q1 = rng.uniform(lows, highs)
            start = dict(zip(names, (float(v) for v in q0), strict=True))
            end = dict(zip(names, (float(v) for v in q1), strict=True))
            batch_hit = kinematics.path_in_torso(side, start, end, grip)
            max_delta = float(np.max(np.abs(q1 - q0)))
            count = max(65, math.ceil(max_delta / 0.015))
            alphas = np.linspace(0.0025, 0.9975, count)
            scalar_hit = any(
                kinematics.arm_in_torso(
                    side,
                    {n: float((1.0 - a) * start[n] + a * end[n]) for n in names},
                    grip,
                )
                for a in alphas
            )
            assert batch_hit == scalar_hit, (side, start, end, batch_hit, scalar_hit)

        # Also check scalar arm_in_torso against independent link_transforms geometry on 40 random poses
        for _ in range(40):
            q = rng.uniform(lows, highs)
            pose = dict(zip(names, (float(v) for v in q), strict=True))
            tf = link_transforms(pose)
            root = kinematics.shoulder(side)
            elbow = tf[f"{side}_forearm"][:3, 3]
            hand = tf[f"{side}_hand"]
            wrist = hand[:3, 3]
            tip = (hand @ grip)[:3]
            jaw_tip = (hand @ kinematics.FIXED_JAW_TIP)[:3]
            oracle_hit = kinematics.inside_torso(elbow)
            if not oracle_hit:
                for a, b, rad in (
                    (root, elbow, kinematics.LINK_RADIUS["upper_arm"]),
                    (elbow, wrist, kinematics.LINK_RADIUS["forearm"]),
                    (wrist, tip, kinematics.LINK_RADIUS["hand"]),
                    (tip, jaw_tip, kinematics.LINK_RADIUS["jaw_tip"]),
                ):
                    pts = a + kinematics._SEGMENT_T * (b - a)
                    far = np.linalg.norm(pts - root, axis=1) > kinematics.ROOT
                    if not np.any(far):
                        continue
                    checked = pts[far]
                    for low, high in (kinematics.CHASSIS, kinematics.HEAD):
                        outside = np.maximum(np.maximum(low - checked, checked - high), 0.0)
                        if bool(np.any(np.linalg.norm(outside, axis=1) < rad)):
                            oracle_hit = True
                            break
                    if oracle_hit:
                        break
            assert kinematics.arm_in_torso(side, pose, grip) == oracle_hit

    # Patching the single _arms_in_torso kernel routes BOTH arm_in_torso and path_in_torso
    calls = [0]

    def spy_false(*args, **kwargs) -> bool:
        calls[0] += 1
        return False

    monkeypatch.setattr(kinematics, "_arms_in_torso", spy_false)
    assert not kinematics.arm_in_torso("left", _hanging("left"))
    assert not kinematics.path_in_torso("left", _hanging("left"), {"left_shoulder_pitch": -0.5})
    assert calls[0] == 2


def test_neon_r5_6_arm_and_path_in_torso_fail_closed_on_nan_and_colliding_zero_delta() -> None:
    """NEON-R5-6: Unified `_arms_in_torso` / `path_in_torso` / `transit_clear` must fail closed (True / False) on NaN
    or Inf joint angles/grip offsets and on colliding zero-delta moves (`path_in_torso(p, p) == arm_in_torso(p)`)."""
    for side in ("left", "right"):
        sign = 1.0 if side == "left" else -1.0
        hanging = _hanging(side)
        in_torso = {
            f"{side}_shoulder_pitch": 0.0,
            f"{side}_shoulder_roll": -0.5 * sign,
            f"{side}_arm_yaw": 0.0,
            f"{side}_elbow": -1.5,
            f"{side}_wrist_roll": 0.0,
        }
        assert kinematics.arm_in_torso(side, in_torso)
        assert not kinematics.arm_in_torso(side, hanging)

        # Zero-delta path checks must match arm_in_torso(p) and transit_clear must reject colliding poses
        assert kinematics.path_in_torso(side, in_torso, in_torso) is True
        assert kinematics.path_in_torso(side, hanging, hanging) is False
        assert not kinematics.transit_clear(side, in_torso, in_torso)
        assert kinematics.transit_clear(side, hanging, hanging)

        # Non-finite angles or grip must fail closed
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_pose = hanging | {f"{side}_elbow": bad_val}
            assert kinematics.arm_in_torso(side, bad_pose) is True
            assert kinematics.path_in_torso(side, bad_pose, hanging) is True
            assert kinematics.path_in_torso(side, hanging, bad_pose) is True
            assert kinematics.path_in_torso(side, bad_pose, bad_pose) is True
            assert not kinematics.transit_clear(side, bad_pose, hanging)
            assert not kinematics.transit_clear(side, hanging, bad_pose)
            bad_grip = np.array([bad_val, 0.0, 0.0, 1.0])
            assert kinematics.arm_in_torso(side, hanging, bad_grip) is True
            assert kinematics.path_in_torso(side, hanging, hanging, bad_grip) is True
            assert not kinematics.transit_clear(side, hanging, hanging, bad_grip)

