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
    "fasteners",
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


def test_plan_md_states_the_caps_in_the_spec() -> None:
    """docs/plan.md's mass budget table is where a cap change is recorded; it must say what spec.robot enforces."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "plan.md").read_text()
    section = text.split("### Mass budget", 1)[1].split("\n### ", 1)[0]
    stated = {}
    for line in section.splitlines():
        cells = [c.strip().strip("*") for c in line.split("|")[1:-1]]
        if len(cells) == 2 and cells[0] in EXPECTED_GROUPS | {"Total"}:
            stated[cells[0]] = float(cells[1])
    caps = {cap.group: cap.cap_kg for cap in MASS_BUDGET}
    assert stated.pop("Total") == pytest.approx(sum(caps.values()))
    assert stated == pytest.approx(caps), f"docs/plan.md says {stated}, spec.robot.MASS_BUDGET {caps}"


def test_the_budget_total_is_unchanged() -> None:
    """21.15 kg until 2026-11-21, when the decided leg fixes and the uncounted powered parts went in (R4-ST-4)."""
    assert sum(cap.cap_kg for cap in MASS_BUDGET) == pytest.approx(21.88), (
        "rebalance caps between groups; raising the total needs a decision in docs/plan.md"
    )


def test_the_decided_leg_fixes_are_held_in_reserve_and_reach_the_simulation() -> None:
    """R4-ST-4: the budget passed only because 0.44 kg of decided leg fixes were not in the CAD. One line in the spec
    holds 0.45 kg for them, on the parts they change, and the roll-up and the link inertias both carry it."""
    import json

    from cad import assembly
    from cad.export import INERTIALS_JSON, link_inertials, mass_rollup
    from spec.robot import STRUCTURE_RESERVE_KG

    parts = {part.id: part for part in assembly.robot().parts}
    copies = {key: 2 if parts[key].sided else 1 for key in STRUCTURE_RESERVE_KG}
    reserve = sum(kg * copies[key] for key, kg in STRUCTURE_RESERVE_KG.items())
    assert reserve == pytest.approx(0.45) and set(STRUCTURE_RESERVE_KG) == {"P02", "L01"}
    drawn = sum(part.mass * (2 if part.sided else 1) for part in assembly.robot().parts)  # an ID can be on two links
    assert mass_rollup()["structure"] == pytest.approx(drawn + reserve, abs=1e-6)
    bodies = link_inertials()
    whole = sum(body.mass for body in bodies.values())
    assert whole == pytest.approx(sum(mass_rollup().values()), abs=1e-6)
    hip = next(i for i in assembly.placed_items() if i.part_id == "L01")
    assert hip.mass == pytest.approx(parts["L01"].mass + STRUCTURE_RESERVE_KG["L01"])
    assets = json.loads(INERTIALS_JSON.read_text())
    on_file = sum(assets[link]["mass"] for link in bodies)
    assert on_file == pytest.approx(whole, abs=1e-4), "assets/inertials.json is not at the CAD's mass: rerun cad.export --files"
