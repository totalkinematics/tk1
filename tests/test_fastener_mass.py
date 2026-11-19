"""Fasteners weigh something (R3-ST-10): each has a unit mass, a part it rides on, and a place in the mass budget.

At bbffcd1 the roll-up summed parts and components only, so about 0.7 kg of screws, nuts and the two eye nuts were
in no group and the simulated robot was that much light.
"""

from __future__ import annotations

import pytest

from cad import assembly
from cad.export import link_inertials, mass_rollup
from cad.lib.fastener_mass import unit_mass

pytestmark = pytest.mark.cad


@pytest.mark.parametrize(
    ("spec", "grams"),
    [("ISO 4762 M4x10 socket head, 12.9", 1.8), ("ISO 4762 M3x10 socket head, 12.9", 0.88)],
)
def test_unit_mass_matches_the_catalogue(spec: str, grams: float) -> None:
    assert unit_mass(spec) * 1000 == pytest.approx(grams, rel=0.10)


def test_a_nut_and_washer_add_to_the_screw() -> None:
    bare = unit_mass("ISO 7380 M4x12 button head, 10.9")
    with_nut = unit_mass("ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut")
    with_both = unit_mass("ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut, DIN 125 washer under the nut")
    assert bare < with_nut < with_both


def test_every_fastener_has_a_unit_mass() -> None:
    for fastener in assembly.everything().fasteners:
        assert unit_mass(fastener.spec) > 0.0, fastener.spec


def test_an_unreadable_spec_stops_the_export() -> None:
    with pytest.raises(ValueError):
        unit_mass("a bag of mixed screws")


def _assemblies():
    return {"robot": assembly.robot(), "top": assembly.top(), **assembly.lower_modules()}


@pytest.mark.parametrize("name", ["robot", "top", "stand", "wheels"])
def test_every_fastener_rides_on_a_part_of_its_assembly(name: str) -> None:
    """None may drop out of the mass silently: `fastener_part` raises for one that names no part."""
    built = _assemblies()[name]
    placed = assembly.fastener_masses(built)
    fitted = [f for f in built.fasteners if not f.loose]
    assert {p.label for p in placed} == {f"{f.spec}: {f.use}" for f in fitted}
    expected = sum(unit_mass(f.spec) * f.count * (2 if f.sided else 1) for f in fitted)
    assert sum(p.mass for p in placed) == pytest.approx(expected)


def test_the_top_module_leaves_the_pelvis_plates_fasteners_with_the_legs() -> None:
    uses = [f.use for f in assembly.top().fasteners]
    assert not [use for use in uses if "P02" in use], uses


def test_fasteners_are_a_mass_group_and_in_the_link_inertias() -> None:
    groups = mass_rollup()
    assert 0.3 < groups["fasteners"] < 1.0, groups["fasteners"]
    with_them = link_inertials()
    without = link_inertials(assembly.placed_items(), ())
    added = sum(body.mass for body in with_them.values()) - sum(body.mass for body in without.values())
    assert added == pytest.approx(groups["fasteners"])
