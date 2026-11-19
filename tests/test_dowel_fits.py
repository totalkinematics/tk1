"""Every top-half part that takes output dowels has a fit callout in its order notes (struct S-4).

An untoleranced dowel hole comes out at random as a press fit, which has to be forced on against the actuator's output
bearing, or as slop, which leaves all the torque to the screws. F7 over an m6 dowel is a slip fit.
"""

from __future__ import annotations

import csv
import re

import pytest

from cad import assembly, export
from cad.lib import build as b
from tools.bom import part_order

pytestmark = pytest.mark.cad


def _dowelled_order_2_parts() -> dict[str, float]:
    """Part ID to dowel diameter, for every order-2 part a dowel fastener names."""
    found: dict[str, float] = {}
    for fastener in assembly.robot().fasteners:
        pin = re.match(r"ISO 2338 dowel pin (\d+(?:\.\d+)?) m6", fastener.spec)
        if not pin:
            continue
        for part_id in re.findall(r"\b[A-Z]\d\d\b", fastener.use):
            if part_order(part_id) == 2:
                found[part_id] = float(pin.group(1))
    return found


def test_the_arm_dowel_parts_are_found() -> None:
    assert set(_dowelled_order_2_parts()) == {"A02", "A11"}


def test_every_order_2_dowel_part_carries_its_fit() -> None:
    parts = {part.id: part for part in assembly.robot().parts}
    for part_id, diameter in _dowelled_order_2_parts().items():
        assert diameter in parts[part_id].dowel_fit, f"{part_id}: set dowel_fit=({diameter:g},)"


def test_f7_over_m6_is_a_slip_fit() -> None:
    for diameter, (hole_low, hole_high) in b.HOLE_F7.items():
        pin_low, pin_high = b.DOWEL_M6[diameter]
        tightest, loosest = hole_low - pin_high, hole_high - pin_low
        assert -0.005 <= tightest and loosest <= 0.025, f"{diameter:g} mm: {tightest:+.3f} to {loosest:+.3f} mm"


def test_parts_csv_calls_out_the_fit() -> None:
    if not (export.OUT / "parts.csv").exists():
        pytest.skip("run cad.export --files first")
    with (export.OUT / "parts.csv").open() as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    for part_id, diameter in _dowelled_order_2_parts().items():
        assert f"{diameter:g} F7" in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"
