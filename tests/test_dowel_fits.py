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


def _dowelled_parts() -> dict[str, float]:
    """Part ID to dowel diameter, for every part across all orders that a dowel fastener names."""
    found: dict[str, float] = {}
    for fastener in assembly.everything().fasteners:
        pin = re.match(r"ISO 2338 dowel pin (\d+(?:\.\d+)?) m6", fastener.spec)
        if not pin:
            continue
        for part_id in re.findall(r"\b[A-Z]\d\d\b", fastener.use):
            found[part_id] = float(pin.group(1))
    return found


def _dowelled_order_2_parts() -> dict[str, float]:
    """Part ID to dowel diameter, for every order-2 part a dowel fastener names."""
    return {part_id: dia for part_id, dia in _dowelled_parts().items() if part_order(part_id) == 2}


def test_the_arm_dowel_parts_are_found() -> None:
    assert set(_dowelled_order_2_parts()) == {"A02", "A11"}
    assert set(_dowelled_parts()) == {"A02", "A11", "W06", "L01", "L02", "L05", "L06", "L12", "L13"}


def test_every_dowel_part_across_all_orders_carries_its_fit() -> None:
    """Audit 2026-12-07, TK1-SPEC-CAD-9: every dowelled part in orders 2, 3 and 4 declares dowel_fit."""
    parts = {part.id: part for part in assembly.everything().parts}
    for part_id, diameter in _dowelled_parts().items():
        assert diameter in parts[part_id].dowel_fit, f"{part_id}: set dowel_fit=({diameter:g},)"
        note = b.dowel_fit_note(diameter, located=parts[part_id].dowel_located)
        if parts[part_id].dowel_located:
            assert "slot" in note and "takes no dowel" in note
        else:
            assert "all three dowel holes" in note and "slot" not in note


def test_f7_over_m6_is_a_slip_fit() -> None:
    for diameter, (hole_low, hole_high) in b.HOLE_F7.items():
        pin_low, pin_high = b.DOWEL_M6[diameter]
        tightest, loosest = hole_low - pin_high, hole_high - pin_low
        assert -0.005 <= tightest and loosest <= 0.025, f"{diameter:g} mm: {tightest:+.3f} to {loosest:+.3f} mm"


def _part_and_frame(part_id: str):
    from cad import arm

    frames = {"A02": (arm.RS02, arm.F_ROLL), "A11": (arm.RS00, arm.F_ELBOW_OUT)}
    part = next(p for p in assembly.robot().parts if p.id == part_id)
    return part, *frames[part_id]


def _clear(solid, matrix, actuator, xy, diameter: float) -> bool:
    z = actuator.geometry.output_height
    probe = b.cylinder(b.at(matrix, (*xy, z + 0.3)), b.at(matrix, (*xy, z + 1.0)), diameter)
    return solid.intersect(probe).Volume() < 1e-6


@pytest.mark.parametrize("part_id", ["A02", "A11"])
def test_two_dowels_locate_and_the_third_hole_is_free(part_id: str) -> None:
    """R3-ST-9: three round F7 holes would need their positions within about 0.01 mm of the actuator's pattern. One
    round hole and one slot toward it locate the part; the third hole is opened and takes no dowel."""
    import numpy as np

    part, actuator, matrix = _part_and_frame(part_id)
    pins = actuator.geometry.output_pins
    d = pins.diameter
    p0, p1, p2 = (np.array(p) for p in pins.points())
    toward = (p0 - p1) / np.linalg.norm(p0 - p1)
    across = np.array([-toward[1], toward[0]])
    assert _clear(part.solid, matrix, actuator, p0, d - 0.05), f"{part_id}: first hole smaller than its dowel"
    assert not _clear(part.solid, matrix, actuator, p0, d + 0.1), f"{part_id}: first hole must stay round at F7"
    for side in (1.0, -1.0):
        assert _clear(part.solid, matrix, actuator, p1 + side * toward * 0.12, d - 0.05), f"{part_id}: no slot"
        assert not _clear(part.solid, matrix, actuator, p1 + side * across * 0.12, d - 0.05), (
            f"{part_id}: the slot must be F7 across"
        )
    assert _clear(part.solid, matrix, actuator, p2, d + b.FREE_PIN_OPEN - 0.05), f"{part_id}: third hole not opened"


def test_each_arm_output_takes_two_dowels() -> None:
    counts = {f.use: f.count for f in assembly.robot().fasteners if f.spec.startswith("ISO 2338")}
    arm_uses = [use for use in counts if use.startswith(("A02", "A11"))]
    assert arm_uses and all(counts[use] == 2 for use in arm_uses), counts


def test_parts_csv_calls_out_the_fit() -> None:
    if not (export.OUT / "parts.csv").exists():
        pytest.skip("run cad.export --files first")
    parts = {part.id: part for part in assembly.everything().parts}
    with (export.OUT / "parts.csv").open() as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    for part_id, diameter in _dowelled_parts().items():
        assert f"{diameter:g} F7" in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"
        if parts[part_id].dowel_located:
            assert "slot" in rows[part_id]["notes"], f"{part_id}: the note must name the slot and the free hole"
        else:
            assert "all three dowel holes" in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"
