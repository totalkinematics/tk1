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
def test_the_torque_gate_fails_only_on_the_held_hip_roll(capsys) -> None:
    """Every joint passes but the one the owner holds: walking on one leg with 0.5 kg carried in the other side's hand,
    the hip roll's cyclic figure is 13.28 N·m against 13.00 (Neon re-check 2026-12-02, tk1-hardware-3 R3-1)."""
    torque_check.run(use_estimate=False)
    failing = [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.rstrip().endswith("FAIL")]
    assert failing in ([], ["left_hip_roll"]), failing


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="owner's decision (Neon re-check 2026-12-02, tk1-hardware-3 R3-1): carrying 0.5 kg "
                   "in one hand while standing on the other leg, the hip roll RS03's cyclic figure is 13.28 N·m against 13.00")
def test_the_torque_gate_passes() -> None:
    assert torque_check.run(use_estimate=False) == 0
