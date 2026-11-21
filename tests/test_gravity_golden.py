"""ArmGravity.torques against the numpy implementation it replaced (Fable R4 R4-SW-2).

The control loop calls it every tick, where the numpy version was over half the tick. The rewrite must give the same
torques: the copy below is the old code, kept only as the reference."""

from __future__ import annotations

import math
import time

import numpy as np

from lowlevel.gravity import ArmGravity, G
from spec.kinematics import link_transforms
from spec.robot import ARM_JOINTS, GRIP, JOINTS, SERVO_JOINTS

GRIP_POINT = np.array([*GRIP, 1.0])


def reference(gravity: ArmGravity, angles, down=None, payload=None) -> dict[str, float]:
    """ArmGravity.torques as it stood at 4e6a7c8."""
    down = np.array([0.0, 0.0, -1.0]) if down is None else np.asarray(down, dtype=float)
    poses = link_transforms(angles)
    loads = {f"{side}_hand": float(kg) for side, kg in (payload or {}).items() if kg}
    held = {link: (poses[link] @ GRIP_POINT)[:3] for link in loads}
    out = {}
    for joint in gravity.joints:
        pose = poses[joint.parent]
        pivot = pose[:3, :3] @ np.array(joint.origin) + pose[:3, 3]
        axis = pose[:3, :3] @ np.array(joint.axis)
        moment = np.zeros(3)
        for link in gravity.carried[joint.name]:
            centre = poses[link][:3, :3] @ gravity.com[link] + poses[link][:3, 3]
            moment += np.cross(centre - pivot, gravity.mass[link] * G * down)
            if link in held:
                moment += np.cross(held[link] - pivot, loads[link] * G * down)
        out[joint.name] = -float(axis @ moment)
    return out


def test_torques_equal_the_numpy_implementation_over_random_poses_and_payloads() -> None:
    gravity = ArmGravity()
    rng = np.random.default_rng(4)
    worst = 0.0
    for case in range(500):
        # every joint, legs and servos too: a pose may name joints the arms do not hang from, or leave some out
        angles = {j.name: float(rng.uniform(-math.pi, math.pi)) for j in (*JOINTS, *SERVO_JOINTS) if rng.random() < 0.9}
        down = None
        if case % 4:
            down = rng.normal(size=3)
            down /= np.linalg.norm(down)
        payload = None
        if case % 3:
            payload = {side: float(rng.uniform(0.0, 0.5)) for side in ("left", "right") if rng.random() < 0.7}
        want, got = reference(gravity, angles, down, payload), gravity.torques(angles, down, payload)
        assert list(got) == list(want) == [j.name for j in ARM_JOINTS]
        worst = max(worst, max(abs(got[name] - want[name]) for name in want))
    assert worst < 1e-9, f"the rewrite differs from the reference by {worst:.3g} N.m"


def test_a_non_finite_angle_gives_non_finite_torques_not_an_exception() -> None:
    """numpy answered NaN, which the supervisor refuses by name; math.sin(inf) would raise inside the control tick."""
    for bad in (math.nan, math.inf):
        torques = ArmGravity().torques({"left_elbow": bad})
        assert not any(math.isfinite(value) for value in torques.values())


def test_one_call_costs_under_a_tenth_of_a_millisecond() -> None:
    """The reason for the rewrite: 0.47 ms a call before. Best of five batches, so a busy machine does not fail it;
    the limit is 0.1 ms on a laptop, which the N100 (about 3.4 times slower) turns into about a twelfth of its period."""
    gravity = ArmGravity()
    angles = {j.name: 0.3 for j in ARM_JOINTS}
    down, payload = np.array([0.05, -0.02, -0.998]), {"left": 0.3}
    best = math.inf
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(200):
            gravity.torques(angles, down, payload)
        best = min(best, (time.perf_counter() - start) / 200)
    assert best < 1e-4, f"{best * 1e6:.0f} us a call"
