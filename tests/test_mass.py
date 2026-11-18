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


def test_the_budget_total_is_unchanged() -> None:
    assert sum(cap.cap_kg for cap in MASS_BUDGET) == pytest.approx(21.15), (
        "rebalance caps between groups; raising the total needs a decision in docs/plan.md"
    )
