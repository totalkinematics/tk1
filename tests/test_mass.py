"""The mass budget is a rule, not a printout: every group of the built robot stays under its cap."""

from __future__ import annotations

import pytest

from spec.robot import MASS_BUDGET

pytestmark = pytest.mark.cad


def test_every_mass_group_is_under_its_cap() -> None:
    from cad.export import mass_rollup

    groups = mass_rollup()
    caps = {cap.group: cap.cap_kg for cap in MASS_BUDGET}
    unbudgeted = sorted(set(groups) - set(caps))
    stale = sorted(set(caps) - set(groups))
    assert not unbudgeted, f"mass groups with no cap in spec.robot.MASS_BUDGET: {unbudgeted}"
    assert not stale, f"caps in spec.robot.MASS_BUDGET for groups nothing on the robot belongs to: {stale}"
    over = {g: (round(groups[g], 3), caps[g]) for g in groups if groups[g] > caps[g]}
    assert not over, f"over their caps (kg, cap): {over}. Save mass, or rebalance MASS_BUDGET without raising the total"


EXPECTED_GROUPS = {
    "leg_actuators",
    "arm_actuators",
    "structure",
    "battery",
    "electronics",
    "head",
    "phone",
    "grippers",
    "hardware",
}
"""The budget's groups. Renaming or adding one is a deliberate change to this set and to MASS_BUDGET together."""


def test_the_budget_has_exactly_the_expected_groups() -> None:
    assert {cap.group for cap in MASS_BUDGET} == EXPECTED_GROUPS


def test_each_actuator_group_holds_exactly_its_joints_actuators() -> None:
    """A misassigned actuator moves mass between groups even when names and caps still match."""
    from cad.export import mass_rollup
    from spec.robot import ARM_JOINTS, LEG_JOINTS

    groups = mass_rollup()
    for group, joints in (("arm_actuators", ARM_JOINTS), ("leg_actuators", LEG_JOINTS)):
        expected = sum(j.actuator.mass for j in joints)
        assert groups[group] == pytest.approx(expected, abs=1e-6), (
            f"{group} holds {groups[group]:.3f} kg, its joints' actuators weigh {expected:.3f} kg"
        )


def test_the_budget_total_is_unchanged() -> None:
    assert sum(cap.cap_kg for cap in MASS_BUDGET) == pytest.approx(21.15), (
        "rebalance caps between groups; raising the total needs a decision in docs/plan.md"
    )
