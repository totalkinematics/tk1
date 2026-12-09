"""The torque gate judges the arm poses the skills hold, not invented ones (review AR2-9)."""

from __future__ import annotations

import json

import pytest

from spec.robot import ARM_JOINTS
from tools import arm_poses, torque_check

LEFT_ARM = {j.name for j in ARM_JOINTS if j.name.startswith("left_")}


def _stored() -> dict:
    return json.loads(arm_poses.OUT.read_text())


def _arm_part(angles: dict[str, float]) -> tuple:
    return tuple(sorted((name, value) for name, value in angles.items() if name in LEFT_ARM))


def test_the_stored_sweep_covers_every_arm_joint_over_the_table_targets() -> None:
    data = _stored()
    assert set(data["worst"]) == LEFT_ARM
    assert data["targets"] == len(arm_poses.targets()), "the grid changed: rerun python -m tools.arm_poses"
    assert data["reached"] >= 100, data["reached"]


def test_the_gate_holds_the_skills_worst_poses_and_keeps_one_full_reach_transient() -> None:
    data = _stored()
    arm = [s for s in torque_check.SCENARIOS if LEFT_ARM & set(s.angles) and not s.balance_on]  # not the carried walks
    assert [s.name for s in arm if s.duty is None] == ["full reach forward with 0.5 kg"]
    held = {_arm_part(s.angles): s for s in arm if s.duty == 1.0}
    assert len(held) == len(arm) - 1, "every other arm scenario is a held pose"
    assert set(held) == {_arm_part(entry["pose"]) for entry in data["worst"].values()}
    for entry in data["worst"].values():
        scenario = held[_arm_part(entry["pose"])]
        assert scenario.payload_kg == (data["payload_kg"] if entry["held"] else 0.0)


def test_the_stored_torques_match_live_inertias_and_worst_compares_unrounded() -> None:
    """OPUS-R14-4: fast no-IK check verifying every stored torque in assets/arm_poses.json matches live ArmGravity
    inertias, and verifying arm_poses.worst() compares raw unrounded torques rather than raw vs rounded."""
    from lowlevel.gravity import ArmGravity

    data = _stored()
    gravity = ArmGravity()
    for joint, entry in data["worst"].items():
        load = {data["side"]: data["payload_kg"]} if entry["held"] else None
        live = round(abs(gravity.torques(entry["pose"], payload=load)[joint]), 3)
        assert live == entry["torque"], (
            f"{joint}: stored torque {entry['torque']} != live {live} from assets/inertials.json — rerun python -m tools.arm_poses"
        )

    class _FakeGravity:
        def torques(self, pose: dict[str, float], payload=None) -> dict[str, float]:
            return {j.name: float(pose[j.name]) for j in ARM_JOINTS if j.name.startswith("left_")}

    heavy = {j.name: 2.070421 for j in ARM_JOINTS if j.name.startswith("left_")}
    lighter = {j.name: 2.070007 for j in ARM_JOINTS if j.name.startswith("left_")}
    rec_heavy = {"step": "heavy", "held": True, "target": [0, 0, 0], "pose": heavy}
    rec_lighter = {"step": "lighter", "held": True, "target": [1, 0, 0], "pose": lighter}
    # OPUS-R15-6: check BOTH record orders so round-before-compare mutant (which ties at 2.070 and keeps first) is killed.
    for order in ([rec_heavy, rec_lighter], [rec_lighter, rec_heavy]):
        picked = arm_poses.worst(order, gravity=_FakeGravity())  # type: ignore[arg-type]
        assert picked["left_elbow"]["step"] == "heavy" and picked["left_elbow"]["torque"] == 2.07, order


@pytest.mark.slow
def test_the_stored_poses_are_what_the_skills_plan_today() -> None:
    replanned: dict[tuple, dict[str, dict]] = {}
    for joint, entry in _stored()["worst"].items():
        target = tuple(entry["target"])
        if target not in replanned:
            replanned[target] = {record["step"]: record for record in arm_poses.plan_target(target)}
        again = replanned[target].get(entry["step"])
        assert again is not None, f"{joint}: {entry['step']} at {target} is no longer planned: rerun tools.arm_poses"
        assert again["held"] == entry["held"]
        for name, angle in entry["pose"].items():
            assert again["pose"][name] == pytest.approx(angle, abs=1e-6), (
                f"{joint}: {entry['step']} at {target} now plans {name} differently: rerun tools.arm_poses"
            )


@pytest.mark.slow
def test_the_torque_gate_passes(capsys) -> None:
    """Every joint passes: with _balance() obeying spec/robot.py's +-0.15 rad hip-roll limit (Audit 2026-12-07,
    tk1-spec-cad-12 & tk1-spec-cad-22, OPUS-5), carried single-support hip roll drops from 13.28 N·m (unreachable
    +0.222 rad) to 12.47 N·m against the 13.00 N·m cyclic limit."""
    rc = torque_check.run(use_estimate=False)
    failing = [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.rstrip().endswith("FAIL")]
    assert rc == 0 and failing == [], failing
