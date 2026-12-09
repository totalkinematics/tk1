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
    assert set(_dowelled_parts()) == {
        "A02", "A11", "W06", "W03", "W04", "W07", "L01", "L02", "L05", "L06", "L12", "L13", "L14"
    }


def _brep_pin_circle_count(part, diameter: float) -> int:
    """Count distinct actuator 3-pin circles of `diameter` cut into `part.solid` (ignoring standalone zero-pin holes)."""
    import itertools
    import math

    cyls = []
    free_centers = []
    for face in part.solid.Faces():
        if face.geomType() != "CYLINDER":
            continue
        circles = [edge for edge in face.Edges() if edge.geomType() == "CIRCLE"]
        if not circles:
            continue
        dia = 2.0 * circles[0].radius()
        c = face.Center()
        pt = (c.x, c.y, c.z)
        if abs(dia - diameter) < 0.05:
            cyls.append(pt)
        elif abs(dia - (diameter + b.FREE_PIN_OPEN)) < 0.05:
            free_centers.append(pt)
    if part.dowel_located:
        # Each located circle has 1 round hole + 2 slot-end semicircular cylinders (3 faces at `diameter`) + 1 free hole.
        assert len(free_centers) >= 1 and len(cyls) == 3 * len(free_centers), (
            f"{part.id}: expected 3 faces at {diameter:g} mm per free hole, found {len(cyls)} and {len(free_centers)} free"
        )
        return len(free_centers)
    # Unlocated 3-pin circles form equilateral triangles (side = sqrt(3)*r, with actuator pin radius r in 8..30 mm).
    used: set[int] = set()
    circles_found = 0
    for i, j, k in itertools.combinations(range(len(cyls)), 3):
        if i in used or j in used or k in used:
            continue
        d1 = math.dist(cyls[i], cyls[j])
        d2 = math.dist(cyls[j], cyls[k])
        d3 = math.dist(cyls[k], cyls[i])
        if 12.0 <= min(d1, d2, d3) and max(d1, d2, d3) - min(d1, d2, d3) < 0.15:
            used.update((i, j, k))
            circles_found += 1
    return circles_found


def test_every_dowel_part_across_all_orders_carries_its_fit() -> None:
    """Audit 2026-12-07, tk1-spec-cad-9 / NEON-4: every dowelled part in orders 2, 3 and 4 declares one dowel_fit
    entry per actuator pin circle cut into its B-Rep, and multi-circle parts (L02, L06) call out all six holes."""
    from collections import Counter

    parts = {part.id: part for part in assembly.everything().parts}
    for part_id, diameter in _dowelled_parts().items():
        part = parts[part_id]
        counts = Counter(part.dowel_fit)
        assert diameter in counts, f"{part_id}: set dowel_fit with {diameter:g}"
        brep_circles = _brep_pin_circle_count(part, diameter)
        assert counts[diameter] == brep_circles, (
            f"{part_id}: B-Rep has {brep_circles} pin circle(s) of {diameter:g} mm, but dowel_fit declares {counts[diameter]}"
        )
        note = b.dowel_fit_note(
            diameter, located=part.dowel_located, circles=counts[diameter], match_ream=(part.process != "cnc")
        )
        if part.dowel_located:
            assert "slot" in note and "takes no dowel" in note
        elif counts[diameter] == 1:
            assert "all three dowel holes" in note and "slot" not in note
        else:
            assert "all six dowel holes" in note and "two actuator pin circles" in note and "slot" not in note
    assert len(parts["L02"].dowel_fit) == 2
    assert len(parts["L06"].dowel_fit) == 2


def test_f7_over_m6_is_a_slip_fit() -> None:
    for diameter, (hole_low, hole_high) in b.HOLE_F7.items():
        pin_low, pin_high = b.DOWEL_M6[diameter]
        tightest, loosest = hole_low - pin_high, hole_high - pin_low
        assert -0.005 <= tightest and loosest <= 0.025, f"{diameter:g} mm: {tightest:+.3f} to {loosest:+.3f} mm"


def _part_and_frame(part_id: str):
    from cad import arm, leg, wheels

    frames = {
        "A02": (arm.RS02, arm.F_ROLL),
        "A11": (arm.RS00, arm.F_ELBOW_OUT),
        "L13": (leg.RS00, leg.F_ANKLE_ROLL),
        "W06": (wheels.RS00, wheels.F_WHEEL),
    }
    part = next(p for p in assembly.everything().parts if p.id == part_id)
    actuator, matrix = frames[part_id]
    solid = part.solid.translate((0.0, wheels.WHEEL_Y, wheels.AXLE_Z)) if part_id == "W06" else part.solid
    return solid, actuator, matrix


def _clear(solid, matrix, actuator, xy, diameter: float) -> bool:
    z = actuator.geometry.output_height
    probe = b.cylinder(b.at(matrix, (*xy, z + 0.3)), b.at(matrix, (*xy, z + 1.0)), diameter)
    return solid.intersect(probe).Volume() < 1e-6


@pytest.mark.parametrize("part_id", ["A02", "A11"])
def test_two_dowels_locate_and_the_third_hole_is_free(part_id: str) -> None:
    """R3-ST-9 / CARBON-2 / OPUS-R13-4: without oversized actuator pin holes, three round F7 holes would need their
    positions within about 0.01 mm of the actuator's pattern. Located arm joints (A02, A11, where screw friction
    already exceeds torque_limit) therefore use one round hole, one slot toward it, and a free third hole. The five
    4 mm leg joints (RS03/RS02/RS06) rely on documented +0.05..+0.10 mm actuator pin-hole clearance wet-set in
    Loctite 603, while the two 3 mm RS00 stacks (L13+L14, W06+wheels) are explicitly gated on C3 gauging the
    order-1 RS00's untoleranced 3 mm holes before orders 3 and 4."""
    import numpy as np

    solid, actuator, matrix = _part_and_frame(part_id)
    pins = actuator.geometry.output_pins
    d = pins.diameter
    p0, p1, p2 = (np.array(p) for p in pins.points())
    toward = (p0 - p1) / np.linalg.norm(p0 - p1)
    across = np.array([-toward[1], toward[0]])
    assert _clear(solid, matrix, actuator, p0, d - 0.05), f"{part_id}: first hole smaller than its dowel"
    assert not _clear(solid, matrix, actuator, p0, d + 0.1), f"{part_id}: first hole must stay round at F7"
    for side in (1.0, -1.0):
        assert _clear(solid, matrix, actuator, p1 + side * toward * 0.12, d - 0.05), f"{part_id}: no slot"
        assert not _clear(solid, matrix, actuator, p1 + side * across * 0.12, d - 0.05), (
            f"{part_id}: the slot must be F7 across"
        )
    assert _clear(solid, matrix, actuator, p2, d + b.FREE_PIN_OPEN - 0.05), f"{part_id}: third hole not opened"


def test_every_stopping_inside_output_adapter_uses_located_dowels() -> None:
    """CARBON-2 & OPUS-R12-1: output adapters whose dowels stop inside the adapter (carrying zero dowel torque to the
    driven part: A11) use locate=True (dowel_located=True, 2 dowels per side); torque-carrying through-dowelled
    adapters and outer driven parts (L13+L14, W06+W03/W04/W07) use 3-pin dowel_located=False."""
    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    stopping = [
        f for f in everything.fasteners if f.spec.startswith("ISO 2338") and "stopping inside" in f.use
    ]
    found_ids = set()
    for f in stopping:
        for pid in re.findall(r"\b[A-Z]\d\d\b", f.use):
            found_ids.add(pid)
            assert parts[pid].dowel_located is True, f"CARBON-2: {pid} stops dowels inside adapter and must set dowel_located=True"
            per_side = f.count if f.sided else f.count // 2
            assert per_side == 2, f"CARBON-2: {pid} expected 2 dowels per side (located), got {per_side}"
    assert found_ids == {"A11"}
    for pid in ("L13", "L14", "W06", "W03", "W04", "W07"):
        assert parts[pid].dowel_located is False, f"OPUS-R12-1: {pid} must use 3-pin torque dowels (dowel_located=False)"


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
        part = parts[part_id]
        assert f"{diameter:g} F7" in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"
        for expected in export._dowel_notes(part):
            assert expected in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"


def test_dowel_hole_tolerances_and_c3_rs00_gate_reconciled() -> None:
    """OPUS-R13-4 & NEON-R13-1: spec.actuators.PinCircle.hole_tol records documented vendor tolerances (+0.10/0 on
    RS03/RS02, +0.05/0 on RS06, None on untoleranced RS00 until C3 gauges it), docs/build.md never claims oversized
    holes on RS00 or reaming through already-reamed CNC adapters, documents L13 outboard mounting on L14 for rear-tab
    drill-press clearance, covers pitch mismatch in recovery prose, and gates orders 3 & 4 on C3's 3.00-3.05 mm pin
    gauge check with verified 2-pin fallback math."""
    import math

    from spec.actuators import EL05, RS00, RS02, RS03, RS06

    assert RS03.geometry.output_pins.hole_tol == (0.0, 0.10)
    assert RS02.geometry.output_pins.hole_tol == (0.0, 0.10)
    assert RS06.geometry.output_pins.hole_tol == (0.0, 0.05)
    assert RS00.geometry.output_pins.hole_tol is None
    assert EL05.geometry.output_pins.hole_tol is None

    # Every documented loose-dowel actuator with hole_tol has >= 0.03 mm max wet clearance over max m6 pin (> ±0.02 mm CNC TP).
    for act in (RS03, RS02, RS06):
        pins = act.geometry.output_pins
        assert pins is not None and pins.hole_tol is not None
        max_wet_clearance = pins.hole_tol[1] - b.DOWEL_M6[pins.diameter][1]
        assert max_wet_clearance >= 0.03, f"{act.model}: wet clearance {max_wet_clearance:.3f} mm < 0.03 mm"

    # Verify RS00 2-pin round+slot fallback math (14 N·m peak across chord L = sqrt(3)*R = 21.18 mm).
    r_m = RS00.geometry.output_pins.pcd / 2000.0
    force_2pin = RS00.peak_torque / (math.sqrt(3.0) * r_m)
    shear_mpa = force_2pin / (math.pi / 4.0 * 3.0**2)
    bearing_l14_mpa = force_2pin / (3.0 * (0.125 * 25.4))
    assert shear_mpa < 100.0 and bearing_l14_mpa < 0.40 * 193.0, (shear_mpa, bearing_l14_mpa)

    build_md = (export.REPO / "docs" / "build.md").read_text()
    flat_build = " ".join(build_md.split())
    assert "using the already-reamed CNC" not in flat_build, "NEON-R13-1: never guide reamer through finished soft 6061"
    assert "Dry-fit all three pins through the reamed stack into the actuator's slightly oversized output holes" not in flat_build
    assert "outboard `+X` face" in build_md and "rear tab" in build_md, "NEON-R13-1: L14 outboard drill-press access missing"
    assert "pitch mismatch" in flat_build.lower(), "OPUS-R13-4: recovery prose must cover pitch mismatch"

    c3_row = next(line for line in build_md.splitlines() if line.startswith("| C3 |"))
    assert "3.00–3.05 mm" in c3_row and "0.03 mm" in c3_row and "under 3 mm" in c3_row, (
        "OPUS-R13-4: C3 must gauge RS00 3 mm holes with 3.00-3.05 mm pin gauges and state the 0.03 mm decision rule"
    )
