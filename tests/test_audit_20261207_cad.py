"""Regression tests for the 2026-12-07 full audit (`tk1-cad-spec` + `CROSS-08`)."""

from __future__ import annotations

import pytest

from cad.lib import build as b
from cad.lib.fastener_mass import unit_mass
from spec.actuators import RS06

pytestmark = pytest.mark.cad


# --- TK1-SPEC-CAD-15, TK1-SPEC-CAD-20, CROSS-08: cad/lib/build.py fastener helpers ---


def test_screw_fit_guards_worst_case_bottoming() -> None:
    """TK1-SPEC-CAD-15: screw_fit must reject screws that bottom at longest js15 + stack_tol."""
    # X02 (6.0) + X10 (7.35) = 13.35 mm against RS06 STEP depth 4.7 mm with 0.40 mm print tolerance:
    # bare M4x18 engages 4.65 mm nominal and 5.40 mm worst-case (0.70 mm bottomed), so it must be rejected.
    with pytest.raises(ValueError):
        b.screw_fit("M4", 13.35, 4.7, washer_allowed=False, min_engagement_diameters=0.9, stack_tol=0.40)
    # On a DIN 125 washer (0.8 mm), M4x18 engages 3.85 mm nominal and 4.60 mm worst-case (<= 4.7 mm).
    length, washer = b.screw_fit("M4", 13.35, 4.7, washer_allowed=True, min_engagement_diameters=0.9, stack_tol=0.40)
    assert (length, washer) == (18, True)
    # Even with stack_tol=0.0, worst-case js15 reach must stay within depth - MIN_BOTTOM_GAP.
    length2, washer2 = b.screw_fit("M3", 20.55, 5.0, washer_allowed=True)
    stack = 20.55 + (b.WASHER_THICKNESS["M3"] if washer2 else 0.0)
    assert length2 + b.length_tolerance(length2) - stack <= 5.0 - b.MIN_BOTTOM_GAP + 1e-6


def test_output_screw_refuses_silent_fallback_to_drawing_depth() -> None:
    """TK1-SPEC-CAD-15: output_screw must not silently fall back from least_depth to drawing depth."""
    with pytest.raises(ValueError):
        b.output_screw(RS06, 7.628)
    spec = b.output_screw(RS06, 7.628, allow_drawing_depth=True)
    assert "M4x12" in spec


def test_dowel_fit_note_supports_located_and_three_pin() -> None:
    """TK1-SPEC-CAD-9: dowel_fit_note emits either 2-pin round+slot+free or 3-pin F7 callout."""
    located = b.dowel_fit_note(4.0, located=True)
    assert "4 F7" in located and "slot" in located and "takes no dowel" in located
    three_pin = b.dowel_fit_note(4.0, located=False)
    assert "4 F7" in three_pin and "all three dowel holes" in three_pin and "slot" not in three_pin


def test_computed_fastener_helpers_and_masses() -> None:
    """TK1-SPEC-CAD-1, TK1-SPEC-CAD-7, TK1-SPEC-CAD-20, CROSS-08."""
    cam = b.through_bolt("M2", 3.0 + 1.6, washer_under_nut=True, washer_under_head=True, head="pan", nut="plain")
    assert "M2x8" in cam and "M2 nut" in cam and "two DIN 125 washers" in cam
    assert unit_mass(cam) > 0.0

    foot = b.through_bolt("M5", 30.35, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc")
    assert "ISO 4762 M5x40" in foot and "M5 nyloc nut" in foot and "two DIN 125 washers" in foot
    assert unit_mass(foot) > 0.0

    st = b.self_tapping("M2", 3.0, min_depth=2.5, max_depth=5.0)
    assert st == "M2x6 self-tapping pan head"
    assert unit_mass(st) > 0.0

    axle = b.axle_screw("M6", 8.0, 6.35, 3.5)
    assert axle == "ISO 4762 M6x16 socket head, 12.9"
    with pytest.raises(ValueError):
        b.axle_screw("M6", 8.0, 6.35, 1.5)

    zpin = b.zero_pin(4.0, (11.825, 9.128, 11.925))
    assert zpin == "ISO 2338 dowel pin 4 h8 x 16, used as a removable zero pin"
    assert unit_mass(zpin) > 0.0

    nylon = b.nylon_pan_head("M3", 1.6, 5.0)
    assert nylon == "M3x6 nylon pan head"
    assert 0.0 < unit_mass(nylon) < 0.0005


# --- TK1-SPEC-CAD-1, TK1-SPEC-CAD-4, TK1-SPEC-CAD-8: cad/bench.py ---


def test_x03_bench_foot_clamps_x01_with_computed_bolt_and_non_intersecting_holes() -> None:
    """TK1-SPEC-CAD-1: X03 bolt must clear the boss + nut/washers, align with X01 holes, and not hit bench holes."""
    import re

    from cad import bench

    x01 = bench.mount_plate()
    x03 = bench.foot()
    slot_z = bench.FOOT_SLOT_Z
    # Place X03 under X01's right foot position (x=+95), with X01 standing on X03's slot floor.
    placed = x03.solid.translate((95.0, 0.0, -slot_z))
    assert placed.intersect(x01.solid).Volume() < 1e-3, "X03 overlaps X01 when seated in its slot"
    for z in (12.0, 28.0):
        probe = b.cylinder((95.0, -50.0, z), (95.0, 50.0, z), 5.0)
        assert placed.intersect(probe).Volume() < 1e-6, f"X03 blocks M5 bolt at X01 z={z}"
        assert x01.solid.intersect(probe).Volume() < 1e-6, f"X01 blocks M5 bolt at X01 z={z}"
        # Vertical bench-clamp holes at y=±70 must sit clear of the horizontal boss.
        for cy in (-70.0, 70.0):
            vert = b.cylinder((95.0, cy, -slot_z - 1.0), (95.0, cy, 50.0), 6.5)
            horiz = b.cylinder((95.0, -90.0, z), (95.0, 90.0, z), b.SCREWS["M5"].clearance)
            # The boss itself must end well before y=±70 so horizontal bolts never cross the clamp holes.
            boss_at_z = x03.solid.intersect(b.box((-31.0, -91.0, slot_z + z - 1.0), (31.0, 91.0, slot_z + z + 1.0)))
            bb = boss_at_z.BoundingBox()
            assert bb.ymax < 60.0 and bb.ymin > -60.0, f"X03 boss at z={slot_z + z} reaches clamp holes: {bb}"
            assert vert.intersect(b.cylinder((95.0, bb.ymin, z), (95.0, bb.ymax, z), 5.5)).Volume() < 1e-6
            assert horiz.Volume() > 0
    # Bolt length must exceed actual boss Y span across the washer landing zone + washers + nut + run-out.
    boss_slice = x03.solid.intersect(b.box((-15.0, -91.0, slot_z + 11.0), (15.0, 91.0, slot_z + 29.0)))
    boss_span = boss_slice.BoundingBox().ylen
    spec = next(f.spec for f in bench.build().fasteners if f.use == "bench feet to X01")
    length = int(re.search(r"M5x(\d+)", spec).group(1))
    nut_h = b.NYLOC_HEIGHT["M5"] if "nyloc" in spec else b.NUT_HEIGHT["M5"]
    assert length >= boss_span + 2 * b.WASHER_THICKNESS["M5"] + nut_h + b.NUT_RUN_OUT * b.PITCH["M5"] - 1e-6, (
        f"{spec} is too short for {boss_span:.2f} mm X03 boss"
    )


def test_x06_hip_roll_zero_gauge_clears_l01_and_measures_exact_flange_height() -> None:
    """TK1-SPEC-CAD-4: X06 must seat on L02 with zero overlap into L01/L02 and touch L01's flange at FLANGE_Z."""
    from cad import bench, leg

    l01 = next(p for p in leg.hip_yaw_link().parts if p.id == "L01")
    l02 = next(p for p in leg.hip_roll_link().parts if p.id == "L02")
    l03 = next(p for p in leg.thigh().parts if p.id == "L03")
    x06 = bench.roll_gauge()
    wall_cx = leg.WALL_IN_X - leg.WALL / 2.0
    placed = x06.solid.translate((wall_cx, 0.0, 30.0 - bench.ROLL_GAUGE_SEAT_Z))
    assert placed.intersect(l01.solid).Volume() < 1e-3, "X06 collides with L01"
    assert placed.intersect(l02.solid).Volume() < 1e-3, "X06 collides with L02"
    assert placed.intersect(l03.solid).Volume() < 1e-3, "X06 collides with L03 thigh"
    bb = placed.BoundingBox()
    assert bb.zmax == pytest.approx(leg.FLANGE_Z, abs=0.05), f"X06 top {bb.zmax:.3f} vs FLANGE_Z {leg.FLANGE_Z:.3f}"
    # Both gauging post tops must land on solid L01 flange (not over the lightening cutout or gussets).
    for side in (-1.0, 1.0):
        cap = placed.intersect(b.box((-80.0, side * 15.0, leg.FLANGE_Z - 1.0), (-50.0, side * 32.0, leg.FLANGE_Z + 0.1)))
        assert cap.Solids(), f"no X06 post cap on side {side}"
        cbb = cap.BoundingBox()
        flange_above = b.box((cbb.xmin, cbb.ymin, leg.FLANGE_Z + 0.1), (cbb.xmax, cbb.ymax, leg.FLANGE_Z + 1.1))
        assert l01.solid.intersect(flange_above).Volume() > 0.9 * flange_above.Volume(), (
            f"X06 post on side {side} does not land on solid L01 flange"
        )


def test_el05_gauge_bar_uses_real_3mm_pin_tip_and_output_screw() -> None:
    """TK1-SPEC-CAD-8: EL05 gauge bar must account for the 3.0 mm pin tips and use b.output_screw."""
    import re

    from cad import bench
    from spec.actuators import EL05

    assert bench.EL05_PINS == pytest.approx(3.0)
    fasteners = bench.build().fasteners
    spec = next(f.spec for f in fasteners if f.use.startswith("gauge bar to the EL05"))
    assert "sorted to" in spec, f"EL05 gauge bar screw must come from b.output_screw: {spec}"
    length = int(re.search(r"M4x(\d+)", spec).group(1))
    stack = bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM
    bar_tol = 0.15
    deepest = length + b.length_tolerance(length) - (stack - bar_tol)
    assert deepest <= EL05.geometry.output_bolts.depth - b.MIN_BOTTOM_GAP + 1e-6, deepest
    full_worst = length - (stack + bar_tol) - b.POINT_PITCHES * b.PITCH["M4"]
    assert full_worst >= 0.5, f"only {full_worst:.2f} mm full thread engaged at worst case"


# --- TK1-SPEC-CAD-2: cad/arm.py A07 gripper adapter ---


def test_a07_gripper_adapter_has_1mm_ligament_boss_contact_and_computed_m3_screw() -> None:
    """TK1-SPEC-CAD-2: A07 must keep >=1.0 mm wall between M3 threads and M4 counterbores, seat into SO-101's recess
    without overlap, keep full 6 mm M3 tap depth, and compute its SO-101 screw via build helpers."""
    import math

    import numpy as np

    from cad import arm
    from cad.lib.hardware import HORN_SQUARE
    from spec.actuators import EL05

    hand = arm.hand()
    a07 = next(p for p in hand.parts if p.id == "A07")
    gripper = next(c for c in hand.components if "gripper body" in c.key)

    # 1. Zero overlap with SO-101 gripper body, and A07 boss seats within 0.1 mm of the SO-101 horn recess (z=-11.25).
    assert a07.solid.intersect(gripper.solid).Volume() < 1e-3, "A07 overlaps SO-101 gripper body"
    bb = a07.solid.BoundingBox()
    assert bb.zmin <= -11.15, f"A07 bottom {bb.zmin:.2f} mm leaves an air gap to SO-101 recess at -11.25 mm"

    # 2. Minimum wall between every M3 major thread (r=1.5) and every M4 counterbore (measured on A07) >= 1.0 mm.
    ob = EL05.geometry.output_bolts
    m4_pts = []
    for k in range(ob.count):
        ang = math.radians(360.0 / ob.count * k + ob.first_angle)
        p = b.at(arm.F_WRIST_OUT, (ob.pcd / 2.0 * math.cos(ang), ob.pcd / 2.0 * math.sin(ang), 0.0))
        m4_pts.append((float(p[0]), float(p[1])))
    m3_pts = []
    for sx in (-HORN_SQUARE, HORN_SQUARE):
        for sy in (-HORN_SQUARE, HORN_SQUARE):
            pt = arm.GRIPPER_BASE[:3, :3] @ np.array([sx, sy - 0.22, 0.0]) + arm.GRIPPER_BASE[:3, 3]
            m3_pts.append((float(pt[0]), float(pt[1])))
    min_center_dist = min(math.hypot(x1 - x2, y1 - y2) for x1, y1 in m3_pts for x2, y2 in m4_pts)
    bore_dia = getattr(arm, "GRIPPER_BORE_DIA", b.SCREWS["M4"].head + 0.6)
    wall = min_center_dist - bore_dia / 2.0 - b.thread_diameter("M3") / 2.0
    assert wall >= 1.0 - 1e-6, f"M3-to-M4 counterbore wall is only {wall:.3f} mm (dist={min_center_dist:.3f}, bore={bore_dia})"

    # 3. Verify solid ligament exists in the actual B-Rep between M3 thread walls and M4 counterbores at z=-8.0 mm.
    for x1, y1 in m3_pts:
        x2, y2 = min(m4_pts, key=lambda p: math.hypot(x1 - p[0], y1 - p[1]))
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        # Midpoint of the solid wall between r_m3=1.5 and r_bore=bore_dia/2
        t = (1.5 + (dist - 1.5 - bore_dia / 2.0) / 2.0) / dist
        probe = b.cylinder((x1 + t * dx, y1 + t * dy, -9.5), (x1 + t * dx, y1 + t * dy, -6.5), 0.8)
        assert a07.solid.intersect(probe).Volume() > 0.99 * probe.Volume(), "B-Rep ligament between M3 and M4 is breached"

    # 4. SO-101 M3 screw is M3x6 (computed, never M3x8) and M4 output screw notes reduced head matching bore_dia.
    m3_spec = next(f.spec for f in hand.fasteners if f.use == "SO-101 gripper body to A07")
    assert "M3x6" in m3_spec, f"expected M3x6 for SO-101 3 mm flange, got {m3_spec}"
    m4_spec = next(f.spec for f in hand.fasteners if f.use == "A07 to wrist roll output")
    assert "5.5 mm" in m4_spec and "M4x8" in m4_spec, f"expected small-head M4x8 for 6.0 mm bore, got {m4_spec}"


