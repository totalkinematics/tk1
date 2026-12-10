"""Regression tests for the 2026-12-07 full audit (`tk1-cad-spec` + `CROSS-08`)."""

from __future__ import annotations

import pytest

from cad.lib import build as b
from cad.lib.fastener_mass import unit_mass
from spec.actuators import RS06

pytestmark = pytest.mark.cad


# --- tk1-spec-cad-15, tk1-spec-cad-20, CROSS-08: cad/lib/build.py fastener helpers ---


def test_screw_fit_guards_worst_case_bottoming() -> None:
    """tk1-spec-cad-15 / NEON-3 / OPUS-2: screw_fit must be strictly monotonic in stack_tol and always enforce
    MIN_BOTTOM_GAP (0.2 mm) at worst-case js15 + stack_tol (never weakening the gap when stack_tol > 0)."""
    import re

    from cad import bench
    from spec.actuators import RS02, RS03

    # 1. Monotonicity witness: adding positive stack_tol must never make an illegal screw legal.
    with pytest.raises(ValueError):
        b.screw_fit("M4", 20.60, 5.0, washer_allowed=False, stack_tol=0.0)
    for tol in (0.001, 0.01, 0.05, 0.13, 0.20, 0.40):
        with pytest.raises(ValueError):
            b.screw_fit("M4", 20.60, 5.0, washer_allowed=False, stack_tol=tol)

    # 2. Systematic monotonicity + strict MIN_BOTTOM_GAP check across grips and tolerances.
    for grip_tenths in range(50, 220, 5):
        grip = grip_tenths / 10.0
        try:
            b.screw_fit("M4", grip, 5.0, washer_allowed=False, stack_tol=0.0)
            legal_at_zero = True
        except ValueError:
            legal_at_zero = False
        for tol in (0.01, 0.10, 0.20, 0.40):
            if not legal_at_zero:
                with pytest.raises(ValueError):
                    b.screw_fit("M4", grip, 5.0, washer_allowed=False, stack_tol=tol)
            else:
                try:
                    length, washer = b.screw_fit("M4", grip, 5.0, washer_allowed=False, stack_tol=tol)
                except ValueError:
                    continue
                stack = grip + (b.WASHER_THICKNESS["M4"] if washer else 0.0)
                assert length + b.length_tolerance(length) + tol - stack <= 5.0 - b.MIN_BOTTOM_GAP + 1e-6

    # 3. Real printed bench stacks (X02+X10->RS06, X02+X11->RS02, X02->RS03) must clear MIN_BOTTOM_GAP=0.2 mm.
    under_bar = bench.OUTPUT_FLOOR
    fasteners = {f.use: f.spec for f in bench.build().fasteners}
    bench_checks = [
        ("X02 through X10 to the RS06 output", RS06, under_bar + bench.SPACER_T, 2 * bench.PRINT_TOL),
        ("X02 through X11 to the RS02 output", RS02, under_bar + bench.RS02_SPACER_T, 2 * bench.PRINT_TOL),
        ("X02 to the RS03 output", RS03, under_bar, bench.PRINT_TOL),
    ]
    for use, act, grip, tol in bench_checks:
        spec = fasteners[use]
        length = int(re.search(r"M4x(\d+)", spec).group(1))
        washer = b.WASHER_THICKNESS["M4"] if "washer" in spec else 0.0
        worst_reach = length + b.length_tolerance(length) + tol - (grip + washer)
        assert worst_reach <= act.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP + 1e-6, (
            f"{use}: {spec} worst reach {worst_reach:.3f} > {act.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP:.3f}"
        )


def test_output_screw_refuses_silent_fallback_to_drawing_depth() -> None:
    """tk1-spec-cad-15: output_screw must not silently fall back from least_depth to drawing depth."""
    with pytest.raises(ValueError):
        b.output_screw(RS06, 7.628)
    spec = b.output_screw(RS06, 7.628, allow_drawing_depth=True)
    assert "M4x12" in spec


def test_dowel_fit_note_supports_located_and_three_pin() -> None:
    """tk1-spec-cad-9 / NEON-4: dowel_fit_note emits 2-pin round+slot+free, single-circle 3-pin, or multi-circle F7."""
    located = b.dowel_fit_note(4.0, located=True)
    assert "4 F7" in located and "slot" in located and "takes no dowel" in located
    three_pin = b.dowel_fit_note(4.0, located=False)
    assert "4 F7" in three_pin and "all three dowel holes" in three_pin and "slot" not in three_pin
    six_pin = b.dowel_fit_note(4.0, located=False, circles=2)
    assert "4 F7" in six_pin and "all six dowel holes" in six_pin and "two actuator pin circles" in six_pin


def test_computed_fastener_helpers_and_masses() -> None:
    """tk1-spec-cad-1, tk1-spec-cad-7, tk1-spec-cad-20, CROSS-08."""
    cam = b.through_bolt("M2", 3.0 + 1.6, washer_under_nut=True, washer_under_head=True, head="pan", nut="plain")
    assert "M2x8" in cam and "M2 nut" in cam and "two DIN 125 washers" in cam
    assert unit_mass(cam) > 0.0

    foot = b.through_bolt("M5", 30.35, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc")
    assert "ISO 4762 M5x40" in foot and "M5 nyloc nut" in foot and "two DIN 125 washers" in foot
    assert unit_mass(foot) > 0.0

    st = b.self_tapping("M2", 3.0, min_depth=2.5, max_depth=5.0)
    assert st == "M2x6 self-tapping pan head"
    assert unit_mass(st) > 0.0

    axle = b.axle_screw("M6", 8.0, 6.35, 3.5, run_out=1.0)
    assert axle == "ISO 4762 M6x16 socket head, 12.9"
    with pytest.raises(ValueError):
        b.axle_screw("M6", 8.0, 6.35, 1.5, run_out=1.0)

    zpin = b.zero_pin(4.0, (11.825, 9.128, 11.925))
    assert zpin == "ISO 2338 dowel pin 4 h8 x 18, used as a removable zero pin"
    assert unit_mass(zpin) > 0.0

    nylon = b.nylon_through_bolt("M3", 10.6)
    assert nylon == "M3x16 nylon pan head, with M3 nylon nut"
    assert 0.0 < unit_mass(nylon) < 0.0005
    assert not hasattr(b, "nylon_pan_head"), "dead nylon_pan_head helper should stay removed"


# --- tk1-spec-cad-1, tk1-spec-cad-4, tk1-spec-cad-8: cad/bench.py ---


def test_x03_bench_foot_clamps_x01_with_computed_bolt_and_non_intersecting_holes() -> None:
    """tk1-spec-cad-1: X03 bolt must clear the boss + nut/washers, align with X01 holes, and not hit bench holes."""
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
    """tk1-spec-cad-4: X06 must seat on L02 with zero overlap into L01/L02 and touch L01's flange at FLANGE_Z."""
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
    """tk1-spec-cad-8: EL05 gauge bar must account for the 3.0 mm pin tips and use b.output_screw."""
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


# --- tk1-spec-cad-2: cad/arm.py A07 gripper adapter ---


def test_a07_gripper_adapter_has_1mm_ligament_boss_contact_and_computed_m3_screw() -> None:
    """tk1-spec-cad-2 / NEON-2 / OPUS-3 / OPUS-4: A07 must keep >=1.0 mm wall between M3 threads and M4 counterbores,
    provide >=0.60 mm radial bearing lip under 5.5 mm small-head M4x8 screws (4.2 mm close-fit clearance holes),
    cite verified dk=5.5 mm catalog screws, seat into SO-101's 20.0 mm recess without overlap, keep full 6 mm M3 tap
    depth, and compute its SO-101 screw via build helpers."""
    import math
    from pathlib import Path

    import numpy as np

    from cad import arm
    from cad.lib.hardware import HORN_SQUARE
    from spec.actuators import EL05

    hand = arm.hand()
    a07 = next(p for p in hand.parts if p.id == "A07")
    gripper = next(c for c in hand.components if "gripper body" in c.key)

    # 1. Zero overlap with SO-101 gripper body (both real STEP and clash envelope), and A07 boss seats within 0.1 mm of recess.
    assert a07.solid.intersect(gripper.solid).Volume() < 1e-3, "A07 overlaps SO-101 gripper body"
    assert a07.solid.intersect(gripper.clash_solid).Volume() < 1e-3, "A07 overlaps SO-101 clash envelope"
    bb = a07.solid.BoundingBox()
    assert bb.zmin <= -11.15, f"A07 bottom {bb.zmin:.2f} mm leaves an air gap to SO-101 recess at -11.25 mm"

    # 2. Minimum wall between every M3 major thread (r=1.5) and every M4 counterbore (measured on A07) >= 1.0 mm,
    #    and radial bearing lip under 5.5 mm small-head M4x8 screws >= 0.60 mm via close-fit 4.2 mm clearance holes.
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
    bore_dia = arm.GRIPPER_BORE_DIA
    wall = min_center_dist - bore_dia / 2.0 - b.thread_diameter("M3") / 2.0
    assert wall >= 1.0 - 1e-6, f"M3-to-M4 counterbore wall is only {wall:.3f} mm (dist={min_center_dist:.3f}, bore={bore_dia})"
    bearing_lip = (arm.GRIPPER_HEAD_DIA - arm.GRIPPER_CLEARANCE_DIA) / 2.0
    assert bearing_lip >= 0.60 - 1e-6, f"A07 M4 head bearing lip {bearing_lip:.3f} mm < 0.60 mm"
    cyl_dias = [
        round(2.0 * e.radius(), 2)
        for f in a07.solid.Faces()
        if f.geomType() == "CYLINDER"
        for e in f.Edges()[:1]
        if e.geomType() == "CIRCLE"
    ]
    assert cyl_dias.count(round(arm.GRIPPER_CLEARANCE_DIA, 2)) == 6, (
        f"expected 6 close-fit {arm.GRIPPER_CLEARANCE_DIA} mm M4 holes on A07, got {sorted(cyl_dias)}"
    )

    # 3. Verify solid ligament exists in the actual B-Rep between M3 thread walls and M4 counterbores at z=-8.0 mm.
    for x1, y1 in m3_pts:
        x2, y2 = min(m4_pts, key=lambda p: math.hypot(x1 - p[0], y1 - p[1]))
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        # Midpoint of the solid wall between r_m3=1.5 and r_bore=bore_dia/2
        t = (1.5 + (dist - 1.5 - bore_dia / 2.0) / 2.0) / dist
        probe = b.cylinder((x1 + t * dx, y1 + t * dy, -9.5), (x1 + t * dx, y1 + t * dy, -6.5), 0.8)
        assert a07.solid.intersect(probe).Volume() > 0.99 * probe.Volume(), "B-Rep ligament between M3 and M4 is breached"

    # 4. SO-101 M3 screw is M3x6 (computed, never M3x8), M4 output screw uses small-head dk=5.5 mm alloy steel
    #    (never falsely claiming ISO Class 10.9 on Misumi CSHSM4-8 / CSHSMT4-8, and always citing NBK SNS-M4-8-SD
    #    with the -SD suffix, NEVER standard 7.0 mm-head SNS-M4-8; NEON-6), plus edge-break note for da max 4.7 mm.
    import re

    m3_spec = next(f.spec for f in hand.fasteners if f.use == "SO-101 gripper body to A07")
    assert "M3x6" in m3_spec, f"expected M3x6 for SO-101 3 mm flange, got {m3_spec}"
    m4_spec = next(f.spec for f in hand.fasteners if f.use == "A07 to wrist roll output")
    assert "5.5 mm" in m4_spec and "M4x8" in m4_spec and "10.9" not in m4_spec and "12.9" not in m4_spec, (
        f"expected alloy-steel small-head M4x8 (dk 5.5 mm, no unsubstantiated 10.9 stamp), got {m4_spec}"
    )
    arm_src = Path(arm.__file__).read_text()
    assert "CBS4-8" not in arm_src and "93070A" not in arm_src, "arm.py still cites 7.0 mm-head M4 screws"
    notes_text = " ".join(a07.notes)
    assert re.search(r"SNS-M4-8(?!-SD)", arm_src) is None, "arm.py cites standard 7.0 mm-head SNS-M4-8 (missing -SD)"
    assert "SNS-M4-8-SD" in notes_text and "CSHSM4-8" in notes_text and "CSHSMT4-8" in notes_text
    assert "SNS-M4-{a07_len}-SD" in arm_src and "CSHSM4-{a07_len}" in arm_src and "CSHSMT4-{a07_len}" in arm_src
    assert "Class 10.9 small-head" not in arm_src, "arm.py still claims unsubstantiated Class 10.9 on Misumi CSHSM/CSHSMT"
    assert any("break" in n.lower() or "chamfer" in n.lower() for n in a07.notes), "A07 missing hole edge-break note"
    assert "actual 19.6 mm x 1.0 mm circular horn recess" not in arm_src


# --- tk1-spec-cad-3, tk1-spec-cad-7, tk1-spec-cad-19: cad/head.py, cad/phone.py ---


def test_h02_yoke_and_h01_pan_horn_screws_clear_sts3215_case() -> None:
    """tk1-spec-cad-3 / OPUS-1 / CARBON-1 / NEON-1 / NEON-2 / NEON-3 / NEON-7 / NEON-9 / OPUS-R2-3 / OPUS-R2-5:
    STS3215 clash envelopes must model the real vendor STEP plus both Molex 5264-03 plugs & cable-bend keep-outs;
    H01, H02, and T02 must have 0.0 mm^3 overlap with real pan & tilt STS3215_03a.step AND Molex 5264 plugs across
    full pan/tilt sweeps (-35..+35 deg tilt including -25 deg LEVEL_TILT, -70..+70 deg pan); T02 must maintain
    >= 1.0xT laser web around the pan servo holes and clear rotating H01 + M2 screw heads; H02 must not protrude
    above SHELL_Z[1]; and all horn M3 screws (H02 top/bottom + H01 pan) must include YOKE_MJF_TOL."""
    import math
    import re

    from cad import head, phone, torso
    from cad.lib import hardware as hw

    # 1. Verify STS3215 STEP constants match STS3215_03a.step.
    servo_step = hw._so101("STS3215_03a.step")
    assert hw.STS3215_PIN_TIP == pytest.approx(servo_step.BoundingBox().zmin, abs=0.05)
    assert getattr(hw, "STS3215_FLANGE_HALF", None) == pytest.approx(15.9, abs=0.05)
    assert getattr(hw, "STS3215_CAP_TOP", None) == pytest.approx(17.0, abs=0.05)
    assert getattr(hw, "STS3215_SCREW_TOP", None) == pytest.approx(servo_step.BoundingBox().zmax, abs=0.05)
    top_faces, bot_faces = [], []
    for sx in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
        for sy in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
            top_hit = servo_step.intersect(
                b.cylinder((hw.STS3215_AXIS_X + sx, sy, 14.4), (hw.STS3215_AXIS_X + sx, sy, 25.0), 3.0)
            )
            bot_hit = servo_step.intersect(
                b.cylinder((hw.STS3215_AXIS_X + sx, sy, -25.0), (hw.STS3215_AXIS_X + sx, sy, -14.4), 3.0)
            )
            top_faces.append(top_hit.BoundingBox().zmax)
            bot_faces.append(bot_hit.BoundingBox().zmin)
    step_horn_top = max(top_faces)
    step_horn_bot = min(bot_faces)
    assert hw.STS3215_HORN_TOP == pytest.approx(step_horn_top, abs=0.05)
    assert hw.STS3215_HORN_BOTTOM == pytest.approx(step_horn_bot, abs=0.05)
    assert hw.STS3215_HORN_TOP_CLEARANCE == pytest.approx(step_horn_top - hw.STS3215_BODY[1][2], abs=0.05)
    assert hw.STS3215_HORN_BOTTOM_CLEARANCE == pytest.approx(hw.STS3215_BODY[0][2] - step_horn_bot, abs=0.05)
    assert hw.STS3215_HORN_CLEARANCE == pytest.approx(
        min(hw.STS3215_HORN_TOP_CLEARANCE, hw.STS3215_HORN_BOTTOM_CLEARANCE), abs=1e-6
    )

    # Molex 5264-03 (50-37-5033) plug + cable-bend keep-out in servo local frame (both 3-pin ports):
    # real datasheet housing 5.00 mm deep across pins (x=[-4.05, +0.95]), 8.90 mm wide (y=+-[0.75, 9.65]),
    # standing 10.0 mm past pin tips (-19.4 -> -29.4: ~4 mm housing + 6 mm cable bend; NEON-R3-7).
    assert hw.STS3215_PLUG_X[1] - hw.STS3215_PLUG_X[0] >= 5.00 - 1e-6, (
        f"NEON-R3-7: STS3215_PLUG_X {hw.STS3215_PLUG_X} understates Molex 5264-03 5.00 mm depth"
    )
    assert hw.STS3215_PLUG_Y[1] - hw.STS3215_PLUG_Y[0] >= 8.90 - 1e-6, (
        f"NEON-R3-7: STS3215_PLUG_Y {hw.STS3215_PLUG_Y} understates Molex 5264-03 8.90 mm width"
    )
    plug_local = b.union(
        [b.box((-4.05, side * 0.75, -29.4), (0.95, side * 9.65, -14.4)) for side in (-1.0, 1.0)]
    )

    # 2. NEON-1, NEON-3, OPUS-R2-3: real STEP + Molex 5264 plug checks for H01 and H02 across full tilt range.
    head_full = head.build()
    neck = head.neck()
    head_asm = head.head()
    h02 = next(p for p in head_asm.parts if p.id == "H02")
    h01_part = next(p for p in neck.parts if p.id == "H01")
    h01 = h01_part.solid.translate((0.0, 0.0, -head.TILT_Z))
    tilt_comp = next(c for c in neck.components if "tilt" in c.key)
    tilt_step = tilt_comp.solid.translate((0.0, 0.0, -head.TILT_Z))
    tilt_clash = tilt_comp.clash_solid.translate((0.0, 0.0, -head.TILT_Z))
    tilt_plug = plug_local.moved(b.location(head.TILT_SERVO)).translate((0.0, 0.0, -head.TILT_Z))
    tilt_case = b.box(*hw.STS3215_BODY).moved(b.location(head.TILT_SERVO)).translate((0.0, 0.0, -head.TILT_Z))

    # Clash envelope must contain both the real STEP (beyond +-14.4 box) and the Molex 5264 plug keep-out.
    assert tilt_clash.Volume() > tilt_step.Volume() + 500.0, "STS3215 clash envelope omits Molex 5264 plug keep-out"
    assert tilt_clash.intersect(tilt_plug).Volume() > 0.99 * tilt_plug.Volume(), (
        "STS3215 clash envelope does not cover Molex 5264 plug keep-out"
    )

    # NEON-1: H01 must have 0.000 mm^3 overlap with real tilt STS3215_03a.step AND its Molex 5264 plugs.
    assert len(h01_part.solid.Solids()) == 1, "H01 must remain a single manifold solid"
    assert h01.intersect(tilt_step).Volume() < 1e-3, (
        f"NEON-1: H01 collides with real tilt STS3215_03a.step by {h01.intersect(tilt_step).Volume():.2f} mm^3"
    )
    assert h01.intersect(tilt_plug).Volume() < 1e-3, (
        f"NEON-1: H01 collides with tilt Molex 5264 plug by {h01.intersect(tilt_plug).Volume():.2f} mm^3"
    )
    assert h01.intersect(tilt_clash).Volume() < 1e-3

    # OPUS-R2-3 & NEON-R3-5 & OPUS-R3-1: H02 must have 0.000 mm^3 overlap with real tilt STEP, enlarged Molex 5264-03
    # plugs, and maintain >= 0.80 mm clearance to H01 across every intermediate tilt angle (-35..+35 deg in 5 deg
    # steps + fine 0.01 rad sweep across the exact SERVO_JOINTS neck_tilt limits).
    from spec.robot import SERVO_JOINTS

    assert len(h02.solid.Solids()) == 1, "H02 must remain a single manifold solid"
    tilt_joint = next(s for s in SERVO_JOINTS if s.name == "neck_tilt")
    fine_tilts_deg = [math.degrees(tilt_joint.lower + 0.01 * k) for k in range(int(round((tilt_joint.upper - tilt_joint.lower) / 0.01)) + 1)]
    tilt_angles = sorted(set(list(range(-35, 36, 5)) + [-32, -31, -30, -29, -28]))
    for tilt_deg in tilt_angles:
        rotated = h02.solid.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), tilt_deg)
        assert rotated.intersect(tilt_step).Volume() < 1e-3, (
            f"H02 collides with tilt servo vendor STEP at neck_tilt={tilt_deg} deg"
        )
        assert rotated.intersect(tilt_plug).Volume() < 1e-3, (
            f"OPUS-R2-3: H02 collides with tilt Molex 5264 plug at neck_tilt={tilt_deg} deg "
            f"({rotated.intersect(tilt_plug).Volume():.2f} mm^3)"
        )
        assert rotated.distance(tilt_plug) >= 0.8, (
            f"OPUS-R2-3: H02 comes within {rotated.distance(tilt_plug):.2f} mm of tilt Molex 5264 plug at {tilt_deg} deg"
        )
        assert rotated.intersect(h01).Volume() < 1e-3, f"H02 collides with H01 cradle at neck_tilt={tilt_deg} deg"
        h01_gap = rotated.distance(h01)
        assert h01_gap >= 0.80, (
            f"NEON-R3-5: H01 x H02 clearance drops to {h01_gap:.3f} mm (< 0.80 mm) at neck_tilt={tilt_deg} deg"
        )
    for tilt_deg in fine_tilts_deg:
        rotated = h02.solid.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), tilt_deg)
        h01_gap = rotated.distance(h01)
        assert h01_gap >= 0.80, (
            f"OPUS-R3-1: H01 x H02 clearance drops to {h01_gap:.3f} mm (< 0.80 mm) at neck_tilt={math.radians(tilt_deg):+.2f} rad"
        )

    # NEON-9: H02 (outside phone.frame()) must not protrude above roof SHELL_Z[1] = 64.0 mm.
    above_roof = h02.solid.cut(phone.frame()).intersect(
        b.box((-100.0, -100.0, head.SHELL_Z[1] + 1e-4), (100.0, 100.0, 200.0))
    )
    assert above_roof.Volume() < 1e-3, (
        f"NEON-9: H02 shell/yoke/ribs protrude {above_roof.Volume():.2f} mm^3 above SHELL_Z[1]={head.SHELL_Z[1]}"
    )

    # Probe H02 material immediately outside each real STEP horn face (0.2..1.0 mm past the horn face) and confirm
    # all four M3 holes + 8 mm centre bore punch cleanly through both yokes.
    for side, y_face in ((1.0, step_horn_top), (-1.0, step_horn_bot)):
        seat_probe = b.cylinder((0.0, y_face + side * 0.2, 0.0), (0.0, y_face + side * 1.0, 0.0), 20.0).cut(
            b.cylinder((0.0, y_face, 0.0), (0.0, y_face + side * 1.2, 0.0), 16.0)
        )
        assert h02.solid.intersect(seat_probe).Volume() > 0.85 * seat_probe.Volume(), (
            f"H02 {'top' if side > 0 else 'bottom'} yoke does not seat flush on real STEP horn face y={y_face:.2f}"
        )
    for sx in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
        for sz in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
            hole = b.cylinder(
                (sx, step_horn_bot - head.YOKE_BOTTOM - 1.0, sz),
                (sx, step_horn_bot + 0.5, sz),
                b.SCREWS["M3"].clearance - 0.1,
            )
            assert h02.solid.intersect(hole).Volume() < 1e-6, f"H02 bottom yoke M3 hole blocked at ({sx}, {sz})"
    centre = b.cylinder(
        (0.0, step_horn_bot - head.YOKE_BOTTOM - 1.0, 0.0),
        (0.0, step_horn_bot + 0.5, 0.0),
        7.8,
    )
    assert h02.solid.intersect(centre).Volume() < 1e-6, "H02 bottom yoke 8 mm centre bore blocked"

    # 3. NEON-2 & NEON-3: real pan STS3215_03a.step vs T02 & H01, T02 >= 1.0xT laser web, and M2 screw-head clearance.
    t02 = torso.top_plate()
    pan_comp = next(c for c in head_full.components if "pan" in c.key)
    pan_step = pan_comp.solid
    pan_clash = pan_comp.clash_solid
    assert t02.solid.intersect(pan_step).Volume() < 1e-3, (
        f"NEON-2: T02 collides with real pan STS3215_03a.step by {t02.solid.intersect(pan_step).Volume():.2f} mm^3"
    )
    assert t02.solid.intersect(pan_clash).Volume() < 1e-3
    t02_neck_hole = getattr(torso, "NECK_HOLE", 22.0)
    for mx, my in torso.NECK_SERVO_HOLES:
        web = math.hypot(mx, my) - t02_neck_hole / 2.0 - 2.3 / 2.0
        assert web >= torso.TOP_SHEET - 1e-6, (
            f"NEON-2: T02 M2 hole ({mx}, {my}) leaves only {web:.3f} mm ({web / torso.TOP_SHEET:.2f}xT) laser web"
        )
    h01_base = h01_part.solid.translate((0.0, 0.0, head.NECK_Z))
    m2_heads = b.union(
        [
            b.cylinder((mx, my, torso.TOP_Z + torso.TOP_SHEET), (mx, my, torso.TOP_Z + torso.TOP_SHEET + 1.6), 4.0)
            for mx, my in torso.NECK_SERVO_HOLES
        ]
    )
    for pan_deg in (-70, -45, 0, 45, 70):
        h01_rot = h01_base.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), pan_deg)
        assert h01_rot.intersect(pan_step).Volume() < 1e-3, (
            f"NEON-3: H01 collides with pan STS3215_03a.step (central spline screw) at pan={pan_deg} deg "
            f"({h01_rot.intersect(pan_step).Volume():.2f} mm^3)"
        )
        assert h01_rot.intersect(t02.solid).Volume() < 1e-3, f"NEON-2: H01 collides with T02 at pan={pan_deg} deg"
        assert h01_rot.intersect(m2_heads).Volume() < 1e-3, (
            f"NEON-2: H01 collides with T02 M2 pan screw heads at pan={pan_deg} deg"
        )
        assert h01_rot.distance(m2_heads) >= 0.5, (
            f"NEON-2: H01 comes within {h01_rot.distance(m2_heads):.2f} mm of M2 pan screw heads at pan={pan_deg} deg"
        )

    # 4. NEON-7 & OPUS-R2-5: separate top/bottom yoke screws AND H01 pan-horn screw must include YOKE_MJF_TOL,
    #    clear the +-14.4 mm servo case by >= MIN_BOTTOM_GAP at +js15 + MJF tol, and engage >= 2 full pitches past 2P
    #    at -js15 - MJF tol.
    top_f = next(f for f in head_asm.fasteners if f.use == "H02 top yoke to tilt servo top horn")
    bot_f = next(f for f in head_asm.fasteners if f.use == "H02 bottom yoke to tilt servo bottom horn")
    assert top_f.count == 4 and bot_f.count == 4
    for side, y_face, grip, f_item in (
        (1.0, step_horn_top, head.YOKE, top_f),
        (-1.0, step_horn_bot, head.YOKE_BOTTOM, bot_f),
    ):
        length = int(re.search(r"M3x(\d+)", f_item.spec).group(1))
        washer = b.WASHER_THICKNESS["M3"] if "washer" in f_item.spec else 0.0
        reach_worst = length + b.length_tolerance(length) + head.YOKE_MJF_TOL - (grip + washer)
        eng_min = length - b.length_tolerance(length) - head.YOKE_MJF_TOL - (grip + washer)
        full_min = eng_min - b.POINT_PITCHES * b.PITCH["M3"]
        assert full_min >= 2.0 * b.PITCH["M3"] - 1e-6, (
            f"{f_item.use}: {f_item.spec} has only {full_min:.2f} mm worst-case full thread"
        )
        tip = y_face - side * reach_worst
        for sx in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
            for sz in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
                cyl = b.cylinder((sx, y_face, sz), (sx, tip, sz), 3.0)
                assert cyl.intersect(tilt_case).Volume() < 1e-6, (
                    f"{f_item.use}: {f_item.spec} pierces STS3215 case (worst reach {reach_worst:.2f} mm)"
                )
                assert cyl.distance(tilt_case) >= b.MIN_BOTTOM_GAP - 1e-6, (
                    f"{f_item.use}: {f_item.spec} comes within {cyl.distance(tilt_case):.2f} mm of STS3215 case"
                )
    assert hasattr(head, "YOKE_BOTTOM_WORST_GAP"), "OPUS-R2-5: compute YOKE_BOTTOM_WORST_GAP in cad/head.py"
    assert head.YOKE_BOTTOM_WORST_GAP >= b.MIN_BOTTOM_GAP - 1e-6

    pan_case = b.box(*hw.STS3215_BODY).moved(b.location(head.PAN_SERVO))
    pan_spec = next(f.spec for f in neck.fasteners if f.use == "H01 to pan servo horn")
    pan_len = int(re.search(r"M3x(\d+)", pan_spec).group(1))
    pan_washer = b.WASHER_THICKNESS["M3"] if "washer" in pan_spec else 0.0
    pan_reach = pan_len + b.length_tolerance(pan_len) + head.YOKE_MJF_TOL - (head.H01_BASE + pan_washer)
    pan_eng_min = pan_len - b.length_tolerance(pan_len) - head.YOKE_MJF_TOL - (head.H01_BASE + pan_washer)
    pan_full_min = pan_eng_min - b.POINT_PITCHES * b.PITCH["M3"]
    assert pan_full_min >= 2.0 * b.PITCH["M3"] - 1e-6, (
        f"NEON-7: H01 pan screw {pan_spec} has only {pan_full_min:.2f} mm ({pan_full_min / b.PITCH['M3']:.2f} pitches) "
        "full thread past 2P at -js15 - YOKE_MJF_TOL"
    )
    horn_z = head.NECK_Z + head.PAN_HORN_TOP
    for sx in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
        for sy in (-hw.HORN_SQUARE, hw.HORN_SQUARE):
            cyl = b.cylinder((sx, sy, horn_z), (sx, sy, horn_z - pan_reach), 3.0)
            assert cyl.intersect(pan_case).Volume() < 1e-6, f"{pan_spec} pierces pan STS3215 case"
            assert cyl.distance(pan_case) >= b.MIN_BOTTOM_GAP - 1e-6


def test_h02_d435i_screw_driver_access_and_side_usb_c_cutout() -> None:
    """NEON-R3-1 & NEON-R3-2: H02 must leave unobstructed straight-line insertion (>= 12 mm, Ø7.2 mm for M3x6 +
    3 DIN 125 washers) and 1/4-inch torque driver bit access (Ø6.35 mm, d=1.5..50 mm) behind both D435i M3 holes,
    AND cut clean pitched side USB-C relief window(s) clearing the BOM straight USB 3 cable plug + bend radius
    (d435i_usb_keepout(), 0.0 mm^3 overlap with H02 and H01 across full pan/tilt) while keeping >= 1.5 mm PA12 wall."""
    from cad import head

    neck = head.neck()
    head_asm = head.head()
    h02 = next(p for p in head_asm.parts if p.id == "H02")
    h01 = next(p for p in neck.parts if p.id == "H01").solid.translate((0.0, 0.0, -head.TILT_Z))

    front = head.SHELL_X[1] - head.WALL
    depth_rib_x = front - head.D435I[0] - head.D435I_RIB
    cz = head.D435I_Z0 + head.D435I[2] / 2.0

    # 1. NEON-R3-1 & OPUS-R3-2: Straight-line insertion (d=0.05..12 mm, Ø7.2 mm > 7.0 mm DIN 125 washer) and 1/4" hex
    #    driver bit across corners (6.35 / cos(30 deg) = 7.332 -> Ø7.34 mm, d=0.05..80 mm) must have 0.000 mm^3 overlap
    #    with H02, phone, and H01 on both y=+-22.5 mm mounting holes.
    from cad import phone

    phone_solid = phone.phone().solid
    for side in (-1.0, 1.0):
        insertion = head._pitched(
            b.cylinder((depth_rib_x - 12.0, side * 22.5, cz), (depth_rib_x - 0.05, side * 22.5, cz), 7.2)
        )
        driver_bit = head._pitched(
            b.cylinder((depth_rib_x - 80.0, side * 22.5, cz), (depth_rib_x - 0.05, side * 22.5, cz), 7.34)
        )
        ins_ov = h02.solid.intersect(insertion).Volume()
        bit_ov = h02.solid.intersect(driver_bit).Volume()
        assert ins_ov < 1e-6, f"NEON-R3-1: H02 blocks D435i M3x6+washers insertion on y={side * 22.5:+.1f} ({ins_ov:.2f} mm^3)"
        assert bit_ov < 1e-6, f"OPUS-R3-2: H02 blocks 1/4-in hex driver bit (Ø7.34 across corners) on y={side * 22.5:+.1f} ({bit_ov:.2f} mm^3)"
        assert phone_solid.intersect(driver_bit).Volume() < 1e-6, f"OPUS-R3-2: phone blocks 1/4-in driver bit on y={side * 22.5:+.1f}"
        assert h01.intersect(driver_bit).Volume() < 1e-6, f"OPUS-R3-2: H01 blocks 1/4-in driver bit on y={side * 22.5:+.1f}"

    # 2. NEON-R3-2: Straight USB-C USB 3 plug + cable bend keepout (head.d435i_usb_keepout()) must have 0.000 mm^3
    #    overlap with H02 and H01 across full tilt, and >= 1.5 mm PA12 wall must remain around the side cutout.
    assert hasattr(head, "d435i_usb_keepout"), "NEON-R3-2: model d435i_usb_keepout() in cad/head.py"
    usb_keepout = head.d435i_usb_keepout()
    assert usb_keepout.Volume() > 1000.0
    usb_ov = h02.solid.intersect(usb_keepout).Volume()
    assert usb_ov < 1e-6, f"NEON-R3-2: H02 collides with D435i straight USB-C plug/bend keep-out ({usb_ov:.2f} mm^3)"
    assert h02.solid.distance(usb_keepout) >= 1.0, (
        f"NEON-R3-2: H02 cutout comes within {h02.solid.distance(usb_keepout):.2f} mm of D435i USB-C keep-out"
    )
    for tilt_deg in range(-35, 36, 5):
        rot_usb = usb_keepout.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), tilt_deg)
        assert rot_usb.intersect(h01).Volume() < 1e-6, f"D435i USB-C cable collides with H01 at tilt={tilt_deg} deg"
    # Verify >= 1.5 mm PA12 wall remains in front of and above the side USB cutout on both side walls.
    for side in (-1.0, 1.0):
        y0, y1 = sorted((side * (head.SHELL_HALF_W - head.WALL + 0.1), side * (head.SHELL_HALF_W - 0.1)))
        # Front vertical post (1.5 mm wide immediately behind front face x=62) at cutout height
        front_post = b.box((head.SHELL_X[1] - 1.5, y0, 38.0), (head.SHELL_X[1] - 0.2, y1, 48.0))
        assert h02.solid.intersect(front_post).Volume() > 0.90 * front_post.Volume(), (
            f"NEON-R3-2: < 1.5 mm PA12 wall in front of side USB cutout on side {side:+.0f}"
        )
        # Upper bridge (1.5 mm below roof corner z=64) over cutout
        top_bridge = b.box((40.0, side * 48.0 if side < 0 else side * 46.5, head.SHELL_Z[1] - head.WALL + 0.1), (56.0, side * 46.5 if side < 0 else side * 48.0, head.SHELL_Z[1] - 0.1))
        assert h02.solid.intersect(top_bridge).Volume() > 0.90 * top_bridge.Volume(), (
            f"NEON-R3-2: roof bridge above side USB cutout weakened on side {side:+.0f}"
        )


def test_h02_stereo_camera_m2_screw_spans_rib_pcb_washers_and_nut() -> None:
    """tk1-spec-cad-7: stereo camera M2 screw must clear 3 mm rib + 1.6 mm PCB + two washers + nut + 2 pitches."""
    import re

    from cad import head

    spec = next(f.spec for f in head.head().fasteners if f.use == "stereo camera to H02")
    length = int(re.search(r"M2x(\d+)", spec).group(1))
    assert "washer" in spec and "M2 nut" in spec, f"expected washers + M2 nut over 2.4 mm PA12 slots: {spec}"
    required = 3.0 + 1.6 + 2 * b.WASHER_THICKNESS["M2"] + b.NUT_HEIGHT["M2"] + b.NUT_RUN_OUT * b.PITCH["M2"]
    assert length >= required - 1e-6, f"{spec} ({length} mm) is shorter than required {required:.2f} mm stack"


def test_phone_frame_insert_bosses_have_at_least_1_75mm_wall_around_inserts() -> None:
    """tk1-spec-cad-19: PA12 phone frame insert bosses must leave >=1.75 mm Z wall on both sides of 4.0 mm inserts."""
    from cad import phone

    frame = phone.frame()
    clip = phone.end_clip()
    assert frame.intersect(clip.solid).Volume() < 1e-3, "H04 end clip overlaps H02 phone frame"
    py1 = phone._span(1, phone.CLEARANCE)[1]
    r_hole = phone.INSERT / 2.0
    for z_hole in phone._clip_screw_z():
        # Check solid PA12 material 1.75 mm above and below each 4.0 mm insert hole along the insert depth.
        for dz in (-(r_hole + 0.2), -(r_hole + 1.75), r_hole + 0.2, r_hole + 1.75):
            probe = b.cylinder(
                (phone.CENTRE[0], py1 - phone.INSERT_DEPTH + 0.5, z_hole + dz),
                (phone.CENTRE[0], py1 - 0.5, z_hole + dz),
                0.3,
            )
            assert frame.intersect(probe).Volume() > 0.99 * probe.Volume(), (
                f"phone frame wall breached at z={z_hole + dz:.2f} mm (hole at {z_hole:.2f} mm)"
            )


# --- tk1-spec-cad-5, tk1-spec-cad-13, tk1-spec-cad-9 (W06): cad/wheels.py, cad/stand.py ---


def test_w07_wheel_flange_has_plain_m3_clearance_holes_not_counterbores() -> None:
    """tk1-spec-cad-5: W07 is a 3.175 mm laser plate and must take plain 3.4 mm M3 holes + DIN 125 washer, never 6 mm
    counterbores that punch through the entire disc."""
    from cad import wheels
    from spec.actuators import RS00

    asm = wheels.build()
    w07 = next(p for p in asm.parts if p.id == "W07")
    radii = {
        round(2.0 * edge.radius(), 2)
        for face in w07.solid.Faces()
        if face.geomType() == "CYLINDER"
        for edge in face.Edges()
        if edge.geomType() == "CIRCLE"
    }
    assert round(b.SCREWS["M3"].clearance, 2) in radii, f"W07 missing 3.4 mm M3 clearance holes: {sorted(radii)}"
    assert not any(5.5 <= d <= 7.0 for d in radii), f"W07 still has punched-through counterbores: {sorted(radii)}"
    spec = next(f.spec for f in asm.fasteners if f.use == "wheel discs and W06 to the RS00 outputs")
    assert "M3x25" in spec and "washer" in spec and "sorted to 25.0 mm or longer" in spec, (
        f"expected sorted M3x25 on DIN 125 washer, got {spec}"
    )
    # Worst-case +js15 + multi-part ASTM B209 / ISO 2768-m >6..30 mm (±0.20 mm) / DIN 125 stack tolerance must stay
    # within RS00 least_depth - MIN_BOTTOM_GAP, and caliper-sorted >= 25.0 mm keeps >= 2.5P full thread (CARBON-R12-1).
    stack = wheels.OUTER - RS00.geometry.output_height + b.WASHER_THICKNESS["M3"]
    total_tol = wheels.WHEEL_STACK_TOL + b.WASHER_TOL["M3"]
    assert 25 + b.length_tolerance(25) + total_tol - stack <= RS00.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP + 1e-6
    assert (25 - total_tol - stack) - b.POINT_PITCHES * b.PITCH["M3"] >= 2.5 * b.PITCH["M3"] - 1e-6


def test_wheeled_base_has_anti_rotation_corner_brackets_and_through_bolted_nylocs() -> None:
    """tk1-spec-cad-13 / NEON-6: W01 and W02 must carry four corner brackets like the stand so the column cannot spin,
    fastened with standard M8 through-bolts + M8 nyloc nuts through plain 9.0 mm clearance holes (no uncommon M8x14
    tapped screws), with button heads clearing P04 above W02 and the floor below W01."""
    import re

    from cad import assembly, stand, waist, wheels
    from cad.lib.fastener_mass import BUTTON_HEAD

    asm = wheels.build()
    brackets = [c for c in asm.components if "bracket" in c.key]
    assert len(brackets) == 4, f"expected 4 anti-rotation corner brackets in wheels.build(), found {len(brackets)}"
    w01 = next(p for p in asm.parts if p.id == "W01")
    w02 = next(p for p in asm.parts if p.id == "W02")
    clearance = b.SCREWS["M8"].clearance - 0.1
    for x, y in stand.bracket_points():
        p1 = b.cylinder((x, y, wheels.CHASSIS_Z0 - 0.5), (x, y, wheels.CHASSIS_Z1 + 0.5), clearance)
        assert w01.solid.intersect(p1).Volume() < 1e-6, f"W01 missing 9.0 mm M8 clearance hole at ({x}, {y})"
        p2 = b.cylinder((x, y, waist.WAIST_Z - wheels.PLATE - 0.5), (x, y, waist.WAIST_Z + 0.5), clearance)
        assert w02.solid.intersect(p2).Volume() < 1e-6, f"W02 missing 9.0 mm M8 clearance hole at ({x}, {y})"
    # Standard M8 through-bolt + M8 nyloc nut + DIN 125 washer (never uncommon M8x14 tapped into 6.35 mm plate).
    spec = next(f.spec for f in asm.fasteners if "corner brackets' plate legs" in f.use)
    assert "M8 nyloc nut" in spec and "DIN 125 washer" in spec and "M8x14" not in spec, spec
    length = int(re.search(r"M8x(\d+)", spec).group(1))
    beyond = (
        length
        - b.length_tolerance(length)
        - wheels.PLATE
        - stand.BRACKET_WALL
        - b.WASHER_THICKNESS["M8"]
        - b.NYLOC_HEIGHT["M8"]
    )
    assert beyond >= b.NUT_RUN_OUT * b.PITCH["M8"] - 1e-6, f"{spec} stands only {beyond:.2f} mm past nut at -js15"
    # Verify M8 button heads above W02 clear P04 / top module (46.5 mm open above W02) and below W01 clear the floor.
    dk, k = BUTTON_HEAD["M8"]
    assert wheels.CHASSIS_Z0 - k - wheels.FLOOR_Z >= 20.0
    top_world = [
        (item, sol, sol.BoundingBox())
        for item, sol in assembly.world_shapes({}, clash=False, items=assembly.place(assembly.top()))
    ]
    for x, y in stand.bracket_points():
        head_cyl = b.cylinder((x, y, waist.WAIST_Z), (x, y, waist.WAIST_Z + k), dk)
        hb = head_cyl.BoundingBox()
        for item, sol, sb in top_world:
            if (
                sb.xmax < hb.xmin - 1.0
                or sb.xmin > hb.xmax + 1.0
                or sb.ymax < hb.ymin - 1.0
                or sb.ymin > hb.ymax + 1.0
                or sb.zmax < hb.zmin - 1.0
                or sb.zmin > hb.zmax + 1.0
            ):
                continue
            assert head_cyl.intersect(sol).Volume() < 1e-6, f"W02 button head at ({x}, {y}) hits {item.label}"
    # Verify brackets do not collide with any other base-link solid in wheels.build().
    base_solids = [
        *[
            (p.id, p.solid if s == 1 else p.solid.mirror("XZ"))
            for p in asm.parts
            if p.link == "base"
            for s in ((1, -1) if p.sided else (1,))
        ],
        *[
            (c.key, c.solid if s == 1 else c.solid.mirror("XZ"))
            for c in asm.components
            if c.link == "base" and "bracket" not in c.key
            for s in ((1, -1) if c.sided else (1,))
        ],
    ]
    for brk in brackets:
        for name, sol in base_solids:
            assert brk.solid.intersect(sol).Volume() < 1e-3, f"{brk.key} overlaps {name}"


def test_w06_wheel_hub_declares_located_dowel_fit_and_two_dowels_per_side() -> None:
    """tk1-spec-cad-9 & OPUS-R12-1 (W06+W03/W04/W07): wheel hub W06 and all three wheel discs use 3-pin torque
    dowels (dowel_located=False, dowel_fit=(3.0,), 6 total 3 m6 x 26 pins) carrying full 14 N·m RS00 peak torque."""
    from cad import c3, wheels
    from spec.actuators import RS00

    asm = wheels.build()
    for pid in ("W06", "W03", "W04", "W07"):
        part = next(p for p in asm.parts if p.id == pid)
        assert part.dowel_fit == (RS00.geometry.output_pins.diameter,), pid
        assert part.dowel_located is c3.CONFIG.locate_rs00, pid
        assert part.dowel_torque is True, pid
    dowel_f = next(f for f in asm.fasteners if "W06" in f.use and "dowel" in f.spec)
    want_count = 4 if c3.CONFIG.locate_rs00 else 6
    assert dowel_f.count == want_count and dowel_f.spec.length == 26, f"expected {want_count}x 3 m6 x 26 dowels, got {dowel_f}"


# --- tk1-spec-cad-6, tk1-spec-cad-16, tk1-spec-cad-17, tk1-spec-cad-18-prep: cad/torso.py, spec/robot.py ---


def test_torso_nylon_board_mounts_are_buyable_and_never_bottom_out() -> None:
    """tk1-spec-cad-6 / NEON-1: board mounts must use standard off-the-shelf unthreaded 6 mm M3 nylon spacers and
    computed M3 nylon through-bolts + M3 nylon nuts (no unbuyable 8 mm-stud male-female standoffs and zero blind-thread
    bottoming risk), with full worst-case -js15 nut run-out on every board stack."""
    import re

    from cad import torso

    fasteners = torso.build().fasteners
    assert not any("8 mm stud" in f.spec or "male-female" in f.spec for f in fasteners), (
        "unbuyable or blind-bottoming male-female nylon standoffs remain in torso.build()"
    )
    spacers = [f for f in fasteners if "unthreaded nylon spacer" in f.spec]
    bolts = [f for f in fasteners if "nylon pan head" in f.spec and "nylon nut" in f.spec]
    total_spacers = sum(f.count * (2 if f.sided else 1) for f in spacers)
    total_bolts = sum(f.count * (2 if f.sided else 1) for f in bolts)
    assert total_spacers == 20 and total_bolts == 20

    expected_stacks = [
        ("power board and CAN hub to T04", torso.TRAY_SHEET + torso.STANDOFF + torso.PERFBOARD[2], 8),
        ("servo converter's carrier board to T06", torso.BACK_PANEL + torso.STANDOFF + torso.PERFBOARD[2], 4),
        ("stop delay relay's carrier board to the left T01", torso.SHEET + torso.STANDOFF + torso.PERFBOARD[2], 4),
        (
            "stop delay relay module to its carrier board",
            torso.PERFBOARD[2] + torso.STANDOFF + torso.PERFBOARD[2],
            4,
        ),
    ]
    for use_substr, grip, expected_qty in expected_stacks:
        matching_spacers = [f for f in spacers if use_substr in f.use]
        matching_bolts = [f for f in bolts if use_substr in f.use]
        assert sum(f.count for f in matching_spacers) == expected_qty, use_substr
        assert sum(f.count for f in matching_bolts) == expected_qty, use_substr
        spec = matching_bolts[0].spec
        length = int(re.search(r"M3x(\d+)", spec).group(1))
        min_past_nut = length - b.length_tolerance(length) - grip - b.NUT_HEIGHT["M3"]
        assert min_past_nut >= b.NUT_RUN_OUT * b.PITCH["M3"] - 1e-6, (
            f"{use_substr}: {spec} stands only {min_past_nut:.2f} mm past nut at -js15"
        )
        # Carrier-to-T01 bolt tail+nut inside the carrier must clear the 6 mm standoff gap to the relay module.
        if "carrier board to the left T01" in use_substr:
            max_tail = length + b.length_tolerance(length) - grip
            assert max_tail < torso.STANDOFF, f"T01 carrier bolt protrudes {max_tail:.2f} mm >= {torso.STANDOFF} mm"
        # Verify nylon nut mass is actually included in unit_mass(spec) (not ignored by a prefix early return).
        bare_screw = f"M3x{length} nylon pan head"
        assert unit_mass(spec) > unit_mass(bare_screw)
        assert unit_mass(matching_spacers[0].spec) > 0.0


def test_t07_clinch_screw_clears_pem_barrel_washer_and_world_solids_across_hip_yaw() -> None:
    """tk1-spec-cad-16 / OPUS-6: T07 clinch screw must span PETG carrier + washer + P04 + PEM S-M3-1 barrel +
    2 pitches while both the +js15 screw tip and PEM barrel stay >1.0 mm clear of every world solid (including
    RS02 hip yaw and moving leg links) across the default pose and all hip-yaw joint limits."""
    import re

    from cad import assembly, torso
    from spec.robot import JOINT_BY_NAME

    asm = torso.build()
    spec = next(f.spec for f in asm.fasteners if f.use.startswith("T07 down to P04"))
    assert "washer" in spec, f"PETG carrier T07 needs a DIN 125 washer under the M3 socket head: {spec}"
    length = int(re.search(r"M3x(\d+)", spec).group(1))
    pem_below = torso.PEM_SM3_1_BELOW
    required = torso.IMU_CARRIER_T + b.WASHER_THICKNESS["M3"] + torso.TRAY_SHEET + pem_below + b.NUT_RUN_OUT * b.PITCH["M3"]
    assert length >= required - 1e-6, f"{spec} ({length} mm) too short for PEM S-M3-1 stack ({required:.2f} mm)"
    p04_bot = torso.TRAY_Z["battery"]
    tip_below = length + b.length_tolerance(length) - (torso.IMU_CARRIER_T + b.WASHER_THICKNESS["M3"]) - torso.TRAY_SHEET
    stubs = [
        (name, cyl, cyl.BoundingBox())
        for x, y in torso.IMU_CARRIER_SCREWS
        for name, cyl in (
            (f"tip@({x},{y})", b.cylinder((x, y, p04_bot - tip_below), (x, y, p04_bot), 3.0)),
            (f"pem@({x},{y})", b.cylinder((x, y, p04_bot - pem_below), (x, y, p04_bot), 6.35)),
        )
    ]
    placed = assembly.placed_items()
    sxmin = min(cb.xmin for _, _, cb in stubs) - 10.0
    sxmax = max(cb.xmax for _, _, cb in stubs) + 10.0
    symin = min(cb.ymin for _, _, cb in stubs) - 10.0
    symax = max(cb.ymax for _, _, cb in stubs) + 10.0
    szmin = min(cb.zmin for _, _, cb in stubs) - 10.0
    szmax = max(cb.zmax for _, _, cb in stubs) + 10.0
    ly, ry = JOINT_BY_NAME["left_hip_yaw"], JOINT_BY_NAME["right_hip_yaw"]
    poses = [
        {},
        {"left_hip_yaw": ly.lower, "right_hip_yaw": ry.lower},
        {"left_hip_yaw": ly.upper, "right_hip_yaw": ry.upper},
        {"left_hip_yaw": ly.lower, "right_hip_yaw": ry.upper},
        {"left_hip_yaw": ly.upper, "right_hip_yaw": ry.lower},
    ]
    for pose in poses:
        near_items = [
            item
            for item, csol in assembly.world_shapes(pose, clash=True, items=placed)
            if item.part_id != "P04"
            and not (
                csol.BoundingBox().xmax < sxmin
                or csol.BoundingBox().xmin > sxmax
                or csol.BoundingBox().ymax < symin
                or csol.BoundingBox().ymin > symax
                or csol.BoundingBox().zmax < szmin
                or csol.BoundingBox().zmin > szmax
            )
        ]
        for item, sol in assembly.world_shapes(pose, clash=False, items=near_items):
            for stub_name, cyl, _ in stubs:
                assert cyl.intersect(sol).Volume() < 1e-6, f"T07 {stub_name} overlaps {item.label} in pose {pose}"
                assert cyl.distance(sol) > 1.0, (
                    f"T07 {stub_name} comes within {cyl.distance(sol):.2f} mm of {item.label} in pose {pose}"
                )


def test_servo_adapter_is_physically_supported_on_hub_converter() -> None:
    """tk1-spec-cad-17: Waveshare servo adapter must sit on hub converter (not float 26 mm in mid-air)."""
    from cad import torso

    asm = torso.build()
    sa = next(c for c in asm.components if c.key == "servo adapter")
    hub = next(c for c in asm.components if c.key == "hub converter")
    assert sa.solid.distance(hub.solid) <= 0.05, f"servo adapter floats {sa.solid.distance(hub.solid):.2f} mm off hub converter"
    assert sa.solid.intersect(hub.solid).Volume() < 1e-3, "servo adapter overlaps hub converter"


def test_imu_pos_constant_matches_cad_torso_board_centre() -> None:
    """tk1-spec-cad-18 prep: spec.robot.IMU_POS must expose the CAD BNO085 board centre in metres."""
    from cad import torso
    from spec import robot

    assert hasattr(robot, "IMU_POS"), "spec.robot must expose IMU_POS for downstream XML/sim sync"
    assert hasattr(torso, "IMU_SITE_MM"), "cad.torso must expose IMU_SITE_MM"
    expected = tuple(v / 1000.0 for v in torso.IMU_SITE_MM)
    assert robot.IMU_POS == pytest.approx(expected, abs=5e-4)


# --- tk1-spec-cad-14: tools/fixtures.py plywood leg-hanger bearing washer stack ---


def test_hanger_screw_uses_fender_washer_stack_for_low_plywood_bearing_stress() -> None:
    """tk1-spec-cad-14 / NEON-7: M4 leg-hanger screws must never bear bare on 23/32 in. plywood; a 3/16 in. (M4) ID
    fender-washer stack keeps plywood bearing stress under 5 MPa at full tab preload, stays inside [NUT_BELOW, WAIST_TIP]
    nominally, clears WAIST_TIP + WAIST_TIP_SPREAD at worst-case +js15 + washer tolerance, and documents the combined
    stack + screw dry-fit bench check."""
    import math
    from pathlib import Path

    from cad import leg, torso, waist
    from tools import fixtures

    screw = fixtures.hanger_screw()
    plate = torso.PELVIS_Z1 - torso.PELVIS_Z0
    assert screw.washer is True, f"hanger_screw() fell back to bare socket head on plywood: {screw}"
    assert fixtures.HANGER_FENDER_ID <= 5.0, f"fender washer ID {fixtures.HANGER_FENDER_ID:.2f} mm > 5.0 mm"
    assert fixtures.HANGER_FENDER_COUNT == 2 and fixtures.HANGER_DIN125_COUNT == 2
    assert fixtures.HANGER_DRY_FIT_MIN >= waist.NUT_BELOW_MAX + 0.25 - 1e-6
    tip = screw.tip_below(plate)
    tol = b.length_tolerance(screw.length) + fixtures.HANGER_WASHER_TOL
    assert fixtures.HANGER_DRY_FIT_MIN <= tip <= leg.WAIST_TIP + 1e-6, (
        f"tip {tip:.3f} outside [{fixtures.HANGER_DRY_FIT_MIN:.3f}, {leg.WAIST_TIP:.3f}]"
    )
    assert tip + tol <= leg.WAIST_TIP + leg.WAIST_TIP_SPREAD + 1e-6, (
        f"worst-case long tip {tip + tol:.3f} mm exceeds WAIST_TIP + WAIST_TIP_SPREAD"
    )
    assert tip - tol >= waist.NUT_BELOW_MAX - 1e-6, (
        f"worst-case short tip {tip - tol:.3f} mm stops inside PEM S-M4-0 T_max ({waist.NUT_BELOW_MAX:.2f} mm)"
    )
    # Combined js15 + washer + plywood variation can still push the bench dry-fit out of the window, so the bench
    # guide must instruct measuring/dry-fitting the combined stack and provide two-sided washer adjustments.
    src = Path(fixtures.__file__).read_text()
    assert "measure the combined" in src and "dry-fit one screw" in src
    assert "swap one DIN 125 washer for a third fender washer" in src
    assert "remove one DIN 125 washer" in src
    fender_od = fixtures.HANGER_FENDER_OD
    area = math.pi * ((fender_od / 2.0) ** 2 - (fixtures.DRILL_M4 / 2.0) ** 2)
    preload = waist.TAB_TORQUE / (0.2 * 0.004)  # N at 1.5 N.m, K=0.2
    stress_mpa = preload / area
    assert stress_mpa < 5.0, f"plywood bearing stress {stress_mpa:.1f} MPa >= 5.0 MPa (OD={fender_od} mm)"


def test_fixtures_shopping_list_rates_quick_links_and_specifies_hanger_screws() -> None:
    """tk1-power-bom-docs-15 handoff + tk1-spec-cad-14 / NEON-7: pulley quick link must be rated above 2x DESIGN_LOAD
    (3.2 kN), 1/4 in. spreader quick links must state >= 880 lb WLL, and hanger screws must name the computed
    ISO 4762 12.9 + DIN 125 + 3/16 in. (M4) fender washer hardware with no generic nyloc pack."""
    from tools import fixtures

    assert fixtures.QUICK_LINK_5_16_WLL_LB * fixtures.LBF >= 2.0 * fixtures.DESIGN_LOAD
    assert fixtures.QUICK_LINK_1_4_WLL_LB * fixtures.LBF >= 2.0 * fixtures.DESIGN_LOAD
    shop = fixtures.shopping({"2x4": [[]], "2x6": [[]]}, 30, 10)
    by_item = {row.item: row for row in shop}
    q_quarter = [row for row in shop if row.item.startswith("1/4 in. quick link")]
    q_five16 = [row for row in shop if row.item.startswith("5/16 in. quick link")]
    assert len(q_quarter) == 1 and f"{fixtures.QUICK_LINK_1_4_WLL_LB} lb" in q_quarter[0].item
    assert q_quarter[0].qty == 3 and "pulley" not in q_quarter[0].use.lower()
    assert len(q_five16) == 1 and f"{fixtures.QUICK_LINK_5_16_WLL_LB:,} lb" in q_five16[0].item
    assert q_five16[0].qty == 4 and "pulley" in q_five16[0].use.lower()
    screw = fixtures.hanger_screw()
    hanger_rows = [row for row in shop if "pelvis plate" in row.use]
    assert len(hanger_rows) == 1
    assert screw.spec in hanger_rows[0].item
    assert "3/16 in." in hanger_rows[0].item and "M4" in hanger_rows[0].item and "fender washers" in hanger_rows[0].item
    assert "nyloc" not in hanger_rows[0].item.lower()
    assert not any("metric pack" in name.lower() for name in by_item)


def test_c9_hip_yaw_zero_pin_reaches_l01_through_plywood_hanger_with_grip() -> None:
    """NEON-R3-3: C9 hip-yaw zeroing through the 23/32 in. plywood leg hanger plate must buy and verify a real
    ISO 2338 4 h8 pin long enough to seat on L01's blind floor, pass P02 and the hanger plate's 1/4 in. holes cleanly,
    and protrude >= 4.0 mm above the hanger top for hand extraction (never masked by a fake 28.26 mm cylinder)."""
    import re

    from cad import leg, torso, waist
    from tools import fixtures

    assert hasattr(leg, "C9_YAW_ZERO_PIN"), "NEON-R3-3: compute dedicated C9 hip-yaw zero pin in cad/leg.py"
    c9_spec = leg.C9_YAW_ZERO_PIN
    c9_len = int(re.search(r"4 h8 x (\d+)", c9_spec).group(1))
    fasteners = leg.build().fasteners
    c9_f = next(f for f in fasteners if f.spec == c9_spec)
    assert c9_f.loose is True and c9_f.count >= 2

    # Seat the real bought pin on L01's blind floor and check engagement + clearance + grip above the hanger plate.
    l01_floor = leg.FLANGE_Z + leg.FLANGE - leg.YAW_BLIND_DEPTH
    hanger_top = waist.WAIST_Z + fixtures.PLY
    pin_top = l01_floor + c9_len
    assert pin_top >= hanger_top + 4.0 - 1e-6, (
        f"NEON-R3-3: C9 zero pin {c9_spec} ends at z={pin_top:.2f} mm, leaving < 4.0 mm grip above hanger top "
        f"{hanger_top:.2f} mm"
    )
    # Prove the direct leg zero pin (20 mm) cannot protrude above the hanger plate (regression witness).
    direct_spec = next(f.spec for f in fasteners if f.loose and "locks a leg joint at zero" in f.use)
    direct_len = int(re.search(r"4 h8 x (\d+)", direct_spec).group(1))
    assert l01_floor + direct_len < hanger_top, f"expected direct {direct_len} mm pin to bury below hanger top"

    # Physical B-Rep checks: real pin clears hanger plate's 1/4 in. holes by >= 0.5 mm and passes P02 + L01 freely.
    hanger_solid = fixtures.hanger().shape
    p02_solid = torso.pelvis_plate().solid
    l01_solid = next(p for p in leg.hip_yaw_link().parts if p.id == "L01").solid
    for px, py in fixtures.hip_yaw_pins():
        real_pin = b.cylinder((px, py, l01_floor + 0.05), (px, py, pin_top), leg.ZERO_PIN)
        assert real_pin.distance(hanger_solid) >= 0.5, f"C9 pin at ({px}, {py}) rubs hanger plate"
        probe_p02 = b.cylinder((px, py, torso.PELVIS_Z0 - 0.1), (px, py, torso.PELVIS_Z1 + 0.1), leg.ZERO_PIN - 0.2)
        assert p02_solid.intersect(probe_p02).Volume() < 1e-6, f"C9 pin blocked by P02 at ({px}, {py})"
    lx, ly = leg.YAW_ZERO_XY
    probe_l01 = b.cylinder((lx, ly, l01_floor + 0.05), (lx, ly, leg.FLANGE_Z + leg.FLANGE + 0.1), leg.ZERO_PIN - 0.2)
    assert l01_solid.intersect(probe_l01).Volume() < 1e-6, "C9 pin blocked by L01 blind hole"

    # Verify fixtures.c9_zero_pin_clearances() checks real pin length and fails if given the 16 mm pin.
    assert hasattr(fixtures, "c9_zero_pin_clearances"), "NEON-R3-3: expose c9_zero_pin_clearances() in tools/fixtures.py"
    ok_checks = fixtures.c9_zero_pin_clearances(fixtures.hanger())
    assert ok_checks and all(c.ok for c in ok_checks), ok_checks
    bad_checks = fixtures.c9_zero_pin_clearances(fixtures.hanger(), pin_length=float(direct_len))
    assert any(not c.ok for c in bad_checks), "NEON-R3-3: c9_zero_pin_clearances must fail when given 16 mm pin"


def test_hoist_finite_radius_slings_and_eye_nuts_clear_head_across_neck_pan_tilt_grid() -> None:
    """CARBON-1: Widened workshop hoist spreader bar and finite-radius 3/16 in. sling chains + 5/16 in. quick links
    (keeping sling pull angle <= 45 deg per DIN 582 M8 rating) plus YZ-aligned DIN 582 eye nuts must clear H02, H04,
    and iPhone 16 Pro across the full 2D neck_pan x neck_tilt grid, spreader must clear knee braces at top of travel,
    and cad/check.py must sweep neck_pan/neck_tilt and check eye-nut clearance."""
    import cadquery as cq

    from cad import assembly, check, head
    from spec.kinematics import link_transforms
    from tools import fixtures

    assert hasattr(fixtures, "sling_solids"), "CARBON-1: model finite-radius sling solids in tools/fixtures.py"
    assert hasattr(fixtures, "sling_angle_deg"), "CARBON-1: expose sling_angle_deg() in tools/fixtures.py"
    assert hasattr(check, "hoist_eye_problems"), "CARBON-1: add hoist_eye_problems() in cad/check.py"

    # 1. Sling angle <= 45 deg DIN 582 in-plane limit, and POSES includes worst-case panned/tilted head poses.
    robot_top = fixtures.robot(fixtures.POSES["standing"]).BoundingBox().zmax
    h = fixtures.heights(robot_top)
    angle = fixtures.sling_angle_deg(h)
    assert angle <= 45.0 + 1e-6, f"CARBON-1: sling angle {angle:.2f} deg exceeds DIN 582 M8 45 deg limit"
    assert any(
        abs(p.get("neck_pan", 0.0)) >= 0.8 and p.get("neck_tilt", 0.0) >= 0.55 for p in fixtures.POSES.values()
    ), "CARBON-1: tools/fixtures.py:POSES must include panned + tilted-down head poses"

    # 2. Spreader bar clears hoist frame (knee braces) at full TRAVEL height.
    frame_shape = cq.Compound.makeCompound([p.shape for p in fixtures.frame(h)])
    spreader_top = cq.Compound.makeCompound(
        [p.shape.moved(cq.Location(cq.Vector(0.0, 0.0, fixtures.TRAVEL))) for p in fixtures.hoist(h)]
    )
    assert spreader_top.distance(frame_shape) >= 10.0, (
        f"CARBON-1: spreader bar at top of travel comes within {spreader_top.distance(frame_shape):.2f} mm of frame"
    )

    # 3. Full 2D neck_pan x neck_tilt grid clearance against finite-radius 3/16 in. chains, 5/16 in. quick links,
    #    and YZ-aligned DIN 582 M8 eye nuts, evaluating clash_solid (including D435i & iPhone USB-C cable keep-outs, NEON-R5-1).
    slings = fixtures.sling_solids(h)
    chains = cq.Compound.makeCompound(slings["chains"])
    ql_natural = cq.Compound.makeCompound(slings["quick_links"])
    ql_swept = cq.Compound.makeCompound(slings["quick_links_swept"])
    eye_nuts = cq.Compound.makeCompound(slings["eye_nuts"])

    h_asm = head.head()
    head_items = cq.Compound.makeCompound(
        [
            *[p.solid for p in h_asm.parts],
            *[c.clash_solid for c in h_asm.components if not c.skip_clash],
        ]
    )
    for pan in (-1.2, -0.95, -0.85, -0.8, -0.75, -0.7, -0.65, 0.0, 0.65, 0.7, 0.75, 0.8, 0.85, 0.95, 1.2):
        for tilt in (-0.6, 0.0, 0.5, 0.6):
            T = assembly.link_matrix_mm(link_transforms({"neck_pan": pan, "neck_tilt": tilt})["head"])
            placed = head_items.moved(b.location(T))
            ch_gap = placed.distance(chains)
            ql_gap = placed.distance(ql_natural)
            sw_gap = placed.distance(ql_swept)
            ey_gap = placed.distance(eye_nuts)
            assert ch_gap >= 10.0, (
                f"CARBON-1/NEON-R5-1: 3/16 in. chain (r=10 mm) gap {ch_gap:.2f} mm < 10 mm at pan={pan}, tilt={tilt}"
            )
            assert ql_gap >= 10.0, (
                f"CARBON-1/NEON-R5-1: 5/16 in. quick link gap {ql_gap:.2f} mm < 10 mm at pan={pan}, tilt={tilt}"
            )
            assert sw_gap >= 2.0, (
                f"CARBON-1/NEON-R5-1: swept 5/16 in. quick link (r=14.5 mm) gap {sw_gap:.2f} mm < 2 mm at pan={pan}, tilt={tilt}"
            )
            assert ey_gap >= 5.0, (
                f"CARBON-1/NEON-R5-1: DIN 582 M8 eye nut gap {ey_gap:.2f} mm < 5 mm at pan={pan}, tilt={tilt}"
            )

    # 4. cad/check.py:sweep_poses() sweeps neck_pan and neck_tilt directly, and hoist_eye_problems() passes.
    swept_names = [name for name, _ in check.sweep_poses(5)]
    assert any(name.startswith("neck_pan=") for name in swept_names), "CARBON-1: sweep_poses() omits neck_pan sweep"
    assert any(name.startswith("neck_tilt=") for name in swept_names), "CARBON-1: sweep_poses() omits neck_tilt sweep"
    assert check.hoist_eye_problems() == []


# --- tk1-spec-cad-10 & tk1-spec-cad-11: cad/check.py bolt reach, spin check, module clashes, H02 x RS00 ---


def test_bolt_problems_reaches_through_t01_and_checks_lower_module_internal_clashes() -> None:
    """tk1-spec-cad-10: bolt_problems must probe deep enough to reach T01 behind T03 (7.925 mm), require spin=0
    for left-side actuators (never masking a mis-clocked left output via mirror_spins), and module_problems must
    catch internal clashes in stand/wheels."""
    from dataclasses import replace

    from cad import assembly, check, stand

    assert check.BODY_SCREW_PATH >= 8.0
    assert abs(check.REAR_SCREW_PATH) >= 6.0

    # Plugging T01's shoulder-pitch bolt holes (4.75..7.925 mm from RS02 face, beyond old 4.0 mm reach) MUST fail.
    placed = list(assembly.placed_items())
    sp = next(i for i in placed if i.component and "shoulder pitch" in i.component.key and not i.flipped)
    g = sp.component.actuator.geometry
    matrix = assembly.link_matrix_mm(assembly.link_transforms({})[sp.link]) @ sp.component.frame
    x0, y0 = g.body_bolts.points()[0]
    plug_a = b.at(matrix, (x0, y0, 5.2))
    plug_b = b.at(matrix, (x0, y0, 7.6))
    plug = b.cylinder(plug_a, plug_b, 4.0)
    patched = tuple(
        replace(item, solid=item.solid.fuse(plug)) if item.part_id == "T01" and not item.flipped else item
        for item in placed
    )
    problems = check.bolt_problems(patched)
    assert any("RS02 shoulder pitch" in p and "body screw" in p and "T01" in p for p in problems), (
        f"bolt_problems missed blocked hole inside T01 behind T03: {problems}"
    )

    # Mis-clocking an unflipped left output (replacing left L01 with mirrored right L01) MUST fail spin=0.
    l01_left_idx = next(idx for idx, i in enumerate(placed) if i.part_id == "L01" and i.link == "left_hip_yaw_link")
    l01_right = next(i for i in placed if i.part_id == "L01" and i.link == "right_hip_yaw_link")
    misclocked = list(placed)
    misclocked[l01_left_idx] = replace(placed[l01_left_idx], solid=l01_right.solid)
    spin_problems = check.bolt_problems(tuple(misclocked))
    assert any("RS02 left hip yaw" in p and "output" in p for p in spin_problems), (
        f"bolt_problems masked mis-clocked left output via mirror_spins: {spin_problems}"
    )

    # module_problems must catch an internal clash inside stand (e.g. an extra colliding block on base).
    stand_asm = stand.build()
    col = next(c for c in stand_asm.components if c.key == "column")
    stand_asm.components.append(replace(col, key="synthetic clash column"))
    assert check.module_problems({"stand": stand_asm}), "module_problems missed internal clash inside stand"


def test_shoulder_limits_prevent_h02_rs00_head_collision_and_sweep_checks_it() -> None:
    """tk1-spec-cad-11: arm limits (shoulder_pitch >= -2.5 while keeping shoulder_roll=-0.05 for table reach &
    default sag headroom) must prevent RS00 elbow from colliding with H02 head shell across all head pan/tilt
    corners, and sweep_poses must include those combined poses."""
    from cad import check
    from spec.robot import JOINT_BY_NAME

    sp_left = JOINT_BY_NAME["left_shoulder_pitch"]
    sr_left = JOINT_BY_NAME["left_shoulder_roll"]
    assert sp_left.lower >= -2.6, f"left_shoulder_pitch.lower={sp_left.lower} reaches behind ear into H02 phone frame"
    assert sr_left.lower <= -0.05, "keep inward shoulder_roll headroom for table place and rest gravity sag"

    poses = check.sweep_poses(3)
    combined = [
        (name, pose)
        for name, pose in poses
        if pose.get("left_shoulder_pitch", 0.0) <= sp_left.lower + 1e-6
        and abs(pose.get("neck_pan", 0.0)) >= 1.1
        and abs(pose.get("neck_tilt", 0.0)) >= 0.5
    ]
    assert len(combined) >= 4, f"sweep_poses missing combined arms-up + head-corner poses: {len(combined)}"

    for pan in (-1.2, 0.0, 1.2):
        for tilt in (-0.6, 0.6):
            pose = check.default_pose() | {
                "left_shoulder_pitch": sp_left.lower,
                "left_shoulder_roll": sr_left.lower,
                "left_elbow": 0.0,
                "neck_pan": pan,
                "neck_tilt": tilt,
            }
            hits = check.clashes(pose, f"arms up + pan={pan} tilt={tilt}", across_links_only=True)
            assert not hits, f"H02 x RS00 collision still occurs inside spec limits: {hits}"


# --- tk1-spec-cad-12 & tk1-spec-cad-22: tools/torque_check.py CoP gate, limits, GRIP[0], balance ---


def test_torque_check_fails_run_on_tipping_cop_and_uses_full_grip_offset() -> None:
    """tk1-spec-cad-12: cop_problem() must cause run() to return 1, and _bodies() must place the payload at
    spec.robot.GRIP (including GRIP[0] = +13 mm) so wrist-roll torque is not collapsed 20x."""
    from spec.robot import GRIP
    from tools import torque_check as tc

    bare = tc._bodies(False, 0.0)["left_hand"]
    held = tc._bodies(False, 0.5)["left_hand"]
    expected_x = (bare.mass * bare.com[0] + 0.5 * GRIP[0]) / (bare.mass + 0.5)
    assert held.com[0] == pytest.approx(expected_x, abs=1e-6), (
        f"_bodies() dropped GRIP[0]={GRIP[0]}: got x={held.com[0]:.6f} vs {expected_x:.6f}"
    )

    # An unbalanced single-support pose (balance_on=None) places CoM ~100 mm medial of the left sole -> off foot -> FAIL.
    tipping = tc.Scenario("synthetic tipping single support", 1.0, tc._crouch(0.4), ("left",), balance_on=None)
    assert tc.run(use_estimate=False, scenarios=(tipping,)) == 1, "run() returned 0 despite CoP off the sole"


def test_torque_check_scenarios_obey_joint_limits_and_single_support_clears_hip_roll_cap() -> None:
    """tk1-spec-cad-12 & tk1-spec-cad-22: _crouch(1.6) and _balance() must stay strictly inside spec/robot.py
    joint limits (keeping soles horizontal via torso roll when hip_roll meets its 0.15 rad stop), limit violations
    must fail run(), and on physically reachable geometry carried single-support hip_roll clears 13.00 N.m cyclic."""
    import mujoco

    from spec.robot import JOINT_BY_NAME
    from tools import torque_check as tc

    crouch16 = tc._crouch(1.6)
    assert not tc.limit_problems(crouch16), f"_crouch(1.6) violates joint limits: {tc.limit_problems(crouch16)}"
    assert crouch16["left_hip_pitch"] + crouch16["left_knee"] + crouch16["left_ankle_pitch"] == pytest.approx(0.0)

    # Out-of-limit scenario must fail run().
    illegal = tc.Scenario("illegal hip roll", 1.0, tc._crouch(0.4) | {"left_hip_roll": -0.25}, ("left", "right"))
    assert tc.run(use_estimate=False, scenarios=(illegal,)) == 1

    # Every built-in torque_check scenario (non-skill-cache scenarios + STANDING) must obey joint limits and CoP.
    builtin = [s for s in tc.SCENARIOS if not s.name.startswith("skill hold,")] + [tc.STANDING]
    for scenario in builtin:
        model = mujoco.MjModel.from_xml_string(tc.build_mjcf(tc._bodies(False, scenario.payload_kg)))
        data = mujoco.MjData(model)
        angles, base_roll = tc._balance(model, data, scenario) if scenario.balance_on else (dict(scenario.angles), 0.0)
        assert not tc.limit_problems(angles), f"{scenario.name}: {tc.limit_problems(angles)}"
        tc._set_pose(model, data, angles, base_roll)
        for foot in scenario.stance:
            sole_z = data.site(f"{foot}_sole").xmat.reshape(3, 3)[2]
            assert sole_z[2] == pytest.approx(1.0, abs=1e-5), f"{scenario.name}: {foot} sole not horizontal: {sole_z}"
        torque, wrenches = tc.static_torques(model, data, scenario.stance)
        for foot, wrench in zip(scenario.stance, wrenches, strict=True):
            assert tc.cop_problem(model, foot, wrench) is None, f"{scenario.name}: {tc.cop_problem(model, foot, wrench)}"
        if scenario.balance_on == "right" and scenario.payload_kg > 0:
            cyclic = (scenario.duty**0.5) * abs(float(torque[model.joint("right_hip_roll").dofadr[0]]))
            hr = JOINT_BY_NAME["right_hip_roll"].actuator
            limit_cyclic = min(hr.rated_torque / tc.SUSTAINED_MARGIN, hr.stall_torque)
            assert cyclic <= limit_cyclic, f"reachable right hip roll cyclic {cyclic:.2f} > {limit_cyclic:.2f}"


# --- tk1-spec-cad-21: assembly.place Part.count guard, stand/wheel column split, brand font portability ---


def test_assembly_place_rejects_part_count_gt_1_and_columns_split_and_brand_font_portable(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tk1-spec-cad-21: assembly.place() must reject Part.count != 1 so robot mass/inertia cannot silently
    undercount, stand & wheeled-base columns must carry distinct cut lengths in components, and tools.brand
    must resolve fonts via TK1_BRAND_FONT / cross-platform search instead of a hardcoded macOS path."""
    from cad import assembly, stand, wheels
    from cad.lib.part import Assembly, Part
    from tools import brand

    # 1. assembly.place() must reject Part.count > 1.
    dup = Part("Z99", "Synthetic pair", "base", b.box((0, 0, 0), (10, 10, 10)), "6061-T6", "cnc", sided=False, count=2)
    with pytest.raises(ValueError, match="count"):
        assembly.place(Assembly(parts=[dup]))

    # 2. Stand (551 mm) and wheeled-base (539 mm) columns must carry distinct names with cut lengths.
    stand_col = next(c for c in stand.build().components if c.key == "column")
    wheel_col = next(c for c in wheels.build().components if c.key == "column")
    assert stand_col.name != wheel_col.name, f"stand and wheel columns collide under identical name: {stand_col.name!r}"
    assert "551 mm" in stand_col.name and "539 mm" in wheel_col.name
    assert round(stand_col.mass * 1000) != round(wheel_col.mass * 1000)

    # 3. tools.brand.resolve_font honors TK1_BRAND_FONT override cleanly on any OS.
    fake_font = tmp_path / "CustomInter.ttf"
    fake_font.write_bytes(b"")
    monkeypatch.setenv("TK1_BRAND_FONT", str(fake_font))
    assert brand.resolve_font() == fake_font
    assert not hasattr(stand, "COLUMN_NAME"), "NEON-4 / OPUS-R2-1: remove dead COLUMN_NAME from cad/stand.py"


# --- Round 3 regression tests: NEON-4, NEON-5, NEON-8, OPUS-R2-1, OPUS-R2-2, OPUS-R2-4, OPUS-R2-6 ---


def test_p04_fuse_rail_clinch_screw_and_t01_relay_carrier_orientation() -> None:
    """NEON-8: P04 pack-fuse rail clinch screw must span PEM S-M4-0 even at -js15 while clearing RS02 hip yaw by
    >= 1.0 mm at +js15 and sitting below DIN_RAIL[1]; left T01 relay carrier M3x16 nylon bolts must state head-inside /
    nut-outside orientation so the FRM01 PCB underside keeps >= 3.0 mm clearance and the outside tail clears the arm."""
    import re
    from pathlib import Path

    from cad import assembly, check, torso, waist
    from cad.lib.fastener_mass import PAN_HEAD
    from spec.robot import JOINT_BY_NAME

    fasteners = torso.build().fasteners
    rail_f = next(f for f in fasteners if f.use.startswith("pack fuse rail"))
    m = re.search(r"M4x(\d+)", rail_f.spec)
    assert m is not None, rail_f.spec
    length = int(m.group(1))
    washers = 2 if "two DIN 125" in rail_f.spec else (1 if "DIN 125" in rail_f.spec else 0)
    grip = torso.DIN_RAIL[2] + washers * b.WASHER_THICKNESS["M4"]
    tip_nom = length - grip - torso.TRAY_SHEET
    washer_tol = washers * b.WASHER_TOL["M4"]
    tip_min = tip_nom - b.length_tolerance(length)
    tip_min_washers = tip_min - washer_tol
    tip_min_worst = tip_min_washers - waist.TAB_TOL
    tip_max = tip_nom + b.length_tolerance(length)
    tip_max_worst = tip_max + washer_tol + waist.TAB_TOL
    assert tip_min >= waist.NUT_BELOW - 1e-6, (
        f"NEON-8: P04 fuse rail {rail_f.spec} stops {waist.NUT_BELOW - tip_min:.3f} mm short of PEM S-M4-0 at -js15"
    )
    # NEON-R10-3: verify exact two-washer arithmetic (+0.87 mm past nominal NUT_BELOW, +0.50 mm past NUT_BELOW_MAX).
    assert tip_min_washers - waist.NUT_BELOW == pytest.approx(0.8714, abs=0.005)
    assert tip_min_worst - waist.NUT_BELOW_MAX == pytest.approx(0.501, abs=0.005)
    assert torso.DIN_RAIL[2] + washers * b.WASHER_THICKNESS["M4"] + b.SCREWS["M4"].head_height <= torso.DIN_RAIL[1], (
        "P04 fuse rail screw head + washers protrude above TS35/7.5 DIN rail"
    )
    p04_bot = torso.TRAY_Z["battery"]
    placed = assembly.placed_items()
    rs02 = next(i for i in placed if i.label.startswith("RS02 left hip yaw"))
    for x, y in torso.FUSE_RAIL_SCREWS:
        tip_cyl = b.cylinder((x, y, p04_bot - tip_max), (x, y, p04_bot), 4.0)
        assert tip_cyl.intersect(rs02.solid).Volume() < 1e-6
        assert tip_cyl.distance(rs02.solid) >= 1.0 - 1e-6, (
            f"P04 fuse rail {rail_f.spec} (+js15) comes within {tip_cyl.distance(rs02.solid):.2f} mm of RS02 hip yaw"
        )
        worst_cyl = b.cylinder((x, y, p04_bot - tip_max_worst), (x, y, p04_bot), 4.0)
        assert worst_cyl.distance(rs02.solid) >= 1.0 - 1e-6, (
            f"NEON-R10-3: P04 fuse rail worst-case tip comes within {worst_cyl.distance(rs02.solid):.2f} mm of RS02"
        )
    torso_src = (Path(__file__).resolve().parents[1] / "cad" / "torso.py").read_text()
    assert "+0.87 mm past nominal PEM S-M4-0" in torso_src and "+0.50 mm past NUT_BELOW_MAX" in torso_src
    assert "+0.97 mm" not in torso_src

    carrier_f = next(
        f for f in fasteners if "stop delay relay's carrier board to the left T01" in f.use and "nylon pan head" in f.spec
    )
    assert "head" in carrier_f.use.lower() and "outside" in carrier_f.use.lower(), (
        f"NEON-8: carrier bolt use string must specify head-inside / nut-outside orientation: {carrier_f.use!r}"
    )
    _, pan_k = PAN_HEAD["M3"]
    assert torso.STANDOFF - pan_k >= 3.0, "M3 nylon pan head leaves < 3.0 mm to FRM01 PCB underside"
    c_len = int(re.search(r"M3x(\d+)", carrier_f.spec).group(1))
    c_grip = torso.SHEET + torso.STANDOFF + torso.PERFBOARD[2]
    out_protrusion = c_len + b.length_tolerance(c_len) - c_grip
    sr = JOINT_BY_NAME["left_shoulder_roll"]
    sp = JOINT_BY_NAME["left_shoulder_pitch"]
    pose = check.default_pose() | {"left_shoulder_roll": sr.lower, "left_shoulder_pitch": sp.upper}
    bolts = [b.cylinder((x, torso.WEB_OUT, z), (x, torso.WEB_OUT + out_protrusion, z), 6.4) for x, z in torso.RESISTOR_HOLES]
    for item, sol in assembly.world_shapes(pose, clash=True, items=placed):
        if item.part_id == "T01":
            continue
        sb = sol.BoundingBox()
        if sb.ymax < torso.WEB_OUT - 2 or sb.ymin > torso.WEB_OUT + out_protrusion + 20 or sb.zmax < 270 or sb.zmin > 340:
            continue
        for bolt in bolts:
            assert bolt.distance(sol) >= 10.0, f"outside T01 relay carrier bolt within {bolt.distance(sol):.2f} mm of {item.label}"


def test_every_leg_zero_pin_hole_carries_h7_ream_callout_and_undersize_dxf() -> None:
    """OPUS-R2-6: every part intersected by leg.ZERO_PINS (P02, L01, L02, L04, L07, L09, L11, L14) must declare
    4.0 in part.reamed, carry 4 H7 / 3.8 mm callouts in parts.csv, cut 3.8 mm (not 4.0 mm) in its DXF, and appear
    in docs/build.md's arrival reaming step."""
    import csv

    import ezdxf

    from cad import assembly, export, leg

    placed = assembly.world_shapes({}, clash=False)
    parts = [(item, shape, shape.BoundingBox()) for item, shape in placed if item.part_id is not None]
    poses = assembly.link_transforms({})
    zero_part_ids: set[str] = set()
    for _, link, start, end in leg.ZERO_PINS:
        pose = assembly.link_matrix_mm(poses[f"left_{link}"])
        a, c = b.at(pose, start), b.at(pose, end)
        collar = b.cylinder(a, c, leg.ZERO_PIN + 5.0)
        cbox = collar.BoundingBox()
        for item, shape, box in parts:
            if (
                box.xmax < cbox.xmin
                or cbox.xmax < box.xmin
                or box.ymax < cbox.ymin
                or cbox.ymax < box.ymin
                or box.zmax < cbox.zmin
                or cbox.zmax < box.zmin
            ):
                continue
            if shape.intersect(collar).Volume() > 1.0:
                zero_part_ids.add(item.part_id)
    assert zero_part_ids == {"P02", "L01", "L02", "L04", "L07", "L09", "L11", "L14"}, sorted(zero_part_ids)

    parts_by_id = {p.id: p for p in assembly.everything().parts}
    with (export.OUT / "parts.csv").open() as handle:
        csv_rows = {row["id"]: row for row in csv.DictReader(handle)}
    ream_step = (export.REPO / "docs" / "build.md").read_text().split("2. Ream every H7 hole")[1].split("3. Every reamed")[0]
    for pid in sorted(zero_part_ids):
        part = parts_by_id[pid]
        assert leg.ZERO_PIN in part.reamed, f"OPUS-R2-6: {pid} zero-pin hole missing 4.0 in part.reamed"
        assert "4 H7" in csv_rows[pid]["notes"] and "3.8 mm" in csv_rows[pid]["notes"], (
            f"OPUS-R2-6: {pid} parts.csv notes missing 4 H7 / 3.8 mm ream callout"
        )
        assert pid in ream_step, f"OPUS-R2-6: {pid} missing from docs/build.md arrival reaming step"
        for fname in csv_rows[pid]["files"].split():
            if not fname.endswith(".dxf"):
                continue
            space = ezdxf.readfile(export.OUT / "dxf" / fname).modelspace()
            dias = [round(2.0 * circle.dxf.radius, 2) for circle in space.query("CIRCLE")]
            assert 3.8 in dias and 4.0 not in dias, f"OPUS-R2-6: {fname} must cut zero-pin at 3.8 mm, got {sorted(dias)}"


def test_generated_mjcf_fixtures_doc_and_bom_outputs_match_code() -> None:
    """NEON-4, NEON-5, OPUS-R2-1, OPUS-R2-2, OPUS-R2-4: generated assets/tk1.xml, docs/fixtures.md, bom/bom.csv,
    and docs/bom.md must stay in sync with their generators, and Order 3 must bill the 4 wheel corner brackets."""
    import yaml

    from sim.model import MODEL_XML, build_mjcf, load_inertials
    from tools import bom, fixtures

    # OPUS-R2-4 / NEON-5: assets/tk1.xml must match build_mjcf(load_inertials()) (incl. shoulder_pitch="-2.5 1").
    expected_xml = build_mjcf(load_inertials())
    assert MODEL_XML.read_text() == expected_xml, "OPUS-R2-4: assets/tk1.xml is stale; run python -m cad.export"
    assert 'range="-2.5 1"' in MODEL_XML.read_text()

    # OPUS-R2-2 / NEON-5: docs/fixtures.md itself must ship the rated pulley quick link and NEON-7 fender washers.
    doc_text = fixtures.DOC.read_text()
    assert "1,500 lb" in doc_text, "OPUS-R2-2: docs/fixtures.md missing 1,500 lb pulley quick-link rating"
    assert "3/16 in. (M4)" in doc_text, "OPUS-R2-2: docs/fixtures.md missing NEON-7 3/16 in. (M4) fender washers"
    assert "dry-fit one screw" in doc_text, "OPUS-R2-2: docs/fixtures.md missing NEON-7 combined-stack dry-fit check"

    # NEON-4 / OPUS-R2-1: Order 3 wheel-brackets billed (4 + 4 = 8 total HBLFSSW8-SET), and bom.csv/bom.md match build().
    data = yaml.safe_load(bom.ITEMS.read_text())
    items = {item["key"]: item for item in data["items"]}
    assert "wheel-brackets" in items and items["wheel-brackets"]["order"] == 3 and items["wheel-brackets"]["qty"] == 4
    lines = bom.build()
    bracket_qty = sum(line.qty for line in lines if "HBLFSSW8-SET" in line.name)
    assert bracket_qty == 8, f"expected 8 HBLFSSW8-SET brackets (4 stand + 4 wheel), got {bracket_qty}"
    assert "Order 3: wheeled base" in bom.BOM_MD.read_text()
    import csv

    with bom.BOM_CSV.open() as handle:
        on_disk = [(int(r["order"]), r["category"], r["item"], int(r["qty"]), r["unit_usd"]) for r in csv.DictReader(handle)]
    expected_csv = [(line.order, line.category, line.name, line.qty, f"{line.unit:.2f}") for line in lines]
    assert on_disk == expected_csv, "OPUS-R2-1: bom/bom.csv is stale; run python -m tools.bom"


# --- Opus R3 fold regression tests: OPUS-R3-3, OPUS-R3-4, OPUS-R3-8, OPUS-R3-9 ---


def test_h01_lower_boss_in_t02_bore_clears_tolerance_stack_and_has_centring_step() -> None:
    """OPUS-R3-3: H01's stepped lower boss inside T02's laser bore must clear both the post-centring worst-case
    tolerance stack (MJF boss OD + laser bore OD + M3 horn float) and 1.5x the uncentred 6-term RSS stack while
    retaining >= 0.80 mm PA12 wall outside the Ø3.2 M3 holes and >= 1.0xT laser web on T02, and document the
    deburr + pan-servo centring step across H01 notes, T02 notes, and docs/build.md."""
    import math
    from pathlib import Path

    from cad import head, torso
    from cad.lib.hardware import HORN_SQUARE

    radial_clearance = (torso.NECK_HOLE - head.H01_LOWER_DIA) / 2.0
    m2_float = (2.3 - 2.0) / 2.0  # 4x M2 screws in Ø2.3 laser holes
    m3_float = (head.H01_PAN_CLEARANCE - 3.0) / 2.0  # 4x M3 screws in Ø3.2 H01 holes
    mjf_dia_rad = 0.30 / 2.0  # conservative HP MJF PA12 ±0.30 mm OD -> ±0.15 mm radial
    laser_dia_rad = 0.127 / 2.0  # SendCutSend ±0.005 in bore diameter -> ±0.0635 mm radial
    laser_pos = 0.127  # SendCutSend ±0.005 in bore-to-M2 position
    servo_runout = 0.100  # STS3215 spline-to-flange runout allowance

    post_centre_wc = mjf_dia_rad + laser_dia_rad + m3_float + servo_runout
    uncentred_rss = math.sqrt(
        m2_float**2 + m3_float**2 + mjf_dia_rad**2 + laser_dia_rad**2 + laser_pos**2 + servo_runout**2
    )
    assert radial_clearance >= 0.50 - 1e-6, (
        f"OPUS-R3-3: H01 lower boss Ø{head.H01_LOWER_DIA} in T02 Ø{torso.NECK_HOLE} leaves only "
        f"{radial_clearance:.3f} mm radial clearance (< 0.50 mm)"
    )
    assert radial_clearance >= post_centre_wc + 0.08, (
        f"OPUS-R3-3/W4-MINOR-4: radial clearance {radial_clearance:.3f} mm leaves < 0.08 mm margin over post-centring "
        f"worst-case stack (incl. spline runout) {post_centre_wc:.3f} mm"
    )
    assert radial_clearance >= 1.5 * uncentred_rss, (
        f"OPUS-R3-3: radial clearance {radial_clearance:.3f} mm < 1.5x uncentred RSS {uncentred_rss:.3f} mm"
    )

    # Structural floors: >= 0.75 mm PA12 wall outside Ø3.2 M3 holes (0.800 mm nominal; HP MJF min is 0.70 mm)
    # and >= 1.0xT laser web on T02.
    hole_outer_r = math.hypot(HORN_SQUARE, HORN_SQUARE) + head.H01_PAN_CLEARANCE / 2.0
    pa12_wall = head.H01_LOWER_DIA / 2.0 - hole_outer_r
    assert pa12_wall >= 0.75 - 1e-6, f"OPUS-R3-3: H01 lower boss PA12 wall {pa12_wall:.3f} mm < 0.75 mm"
    min_web = min(math.hypot(mx, my) - torso.NECK_HOLE / 2.0 - 2.3 / 2.0 for mx, my in torso.NECK_SERVO_HOLES)
    assert min_web >= torso.TOP_SHEET - 1e-6, f"T02 laser web {min_web:.3f} mm < {torso.TOP_SHEET:.3f} mm"

    # Real B-Rep radial distance across pan sweep matches nominal radial clearance.
    h01 = next(p for p in head.neck().parts if p.id == "H01")
    t02 = torso.top_plate()
    h01_base = h01.solid.translate((0.0, 0.0, head.NECK_Z))
    for pan_deg in (-70, 0, 70):
        gap = h01_base.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), pan_deg).distance(t02.solid)
        assert gap >= 0.49, f"OPUS-R3-3: H01-to-T02 B-Rep gap is {gap:.3f} mm (< 0.49 mm) at pan={pan_deg} deg"

    # Deburr + centring step must appear in H01 notes, T02 notes, and docs/build.md Head section.
    h01_notes = " ".join(h01.notes).lower()
    t02_notes = " ".join(t02.notes).lower()
    head_section = " ".join(
        (Path(__file__).resolve().parents[1] / "docs" / "build.md")
        .read_text()
        .split("### Head (H01, H02)")[1]
        .split("\n### ")[0]
        .split()
    ).lower()
    assert "deburr" in t02_notes and "centre" in t02_notes and "0.4 mm" in t02_notes, (
        f"OPUS-R3-3/W4-MINOR-4: T02 notes missing deburr/0.4 mm shim centring step: {t02.notes}"
    )
    assert "centre" in h01_notes and "m2" in h01_notes and "0.4 mm" in h01_notes, (
        f"OPUS-R3-3/W4-MINOR-4: H01 notes missing 0.4 mm shim pan-servo centring step: {h01.notes}"
    )
    assert "deburr" in head_section and "centre" in head_section and "0.4 mm" in head_section and "1.2 rad" in head_section, (
        "OPUS-R3-3/W4-MINOR-4: docs/build.md Head section missing deburr + 0.4 mm shim + ±1.2 rad pan-servo centring step"
    )


def test_f7_dowel_holes_reconcile_with_it7_vendor_limit_and_bench_reaming() -> None:
    """OPUS-R3-4: No vendor here holds IT7 (neither H7 nor F7) on STEP-only orders; every round F7 dowel hole must
    be ordered REAM_STOCK (0.2 mm) small and reamed on assembly with 4 F7 / 3 F7 chucking reamers in the tools kit,
    while the four located parts' non-reamable slots are machined finished within JLCCNC's ±0.02 mm band above
    max m6 dowel diameter."""
    import csv
    from pathlib import Path

    import yaml

    from cad import arm, export
    from cad.lib.part import REAM_STOCK

    # 1. Typed CNC linear tolerance and slip-fit locating slot widths guarantee positive clearance over max m6 dowel.
    assert hasattr(b, "CNC_LINEAR_TOL") and b.CNC_LINEAR_TOL == pytest.approx(0.02)
    assert hasattr(b, "LOCATING_SLOT_WIDTH")
    for dia in (3.0, 4.0):
        slot_nom, slot_tol = b.LOCATING_SLOT_WIDTH[dia]
        assert slot_tol == pytest.approx(b.CNC_LINEAR_TOL)
        pin_low, pin_high = dia + b.DOWEL_M6[dia][0], dia + b.DOWEL_M6[dia][1]
        tightest = (slot_nom - slot_tol) - pin_high
        loosest = (slot_nom + slot_tol) - pin_low
        assert tightest > 0.0, f"OPUS-R3-4: {dia:g} mm slot can bind on max m6 pin ({tightest:+.4f} mm)"
        assert loosest <= 0.06, f"OPUS-R3-4: {dia:g} mm slot too loose ({loosest:+.4f} mm)"

    # 2. dowel_fit_note must order round F7 holes REAM_STOCK small (never finished IT7 from JLCCNC), and located
    #    notes must specify the ±0.02 mm slip slot (not "F7 wide").
    for dia in (3.0, 4.0):
        pilot = f"{dia - REAM_STOCK:g} mm"
        loc = b.dowel_fit_note(dia, located=True)
        three = b.dowel_fit_note(dia, located=False, circles=1)
        six = b.dowel_fit_note(dia, located=False, circles=2)
        for text in (loc, three, six):
            assert pilot in text, f"OPUS-R3-4: dowel_fit_note({dia}) missing undersize pilot {pilot}: {text}"
            assert "reamed on assembly" in text.lower(), f"OPUS-R3-4: missing bench reaming note: {text}"
            assert "tighter than the general tolerance" not in text.lower(), (
                f"OPUS-R3-4: still demands vendor IT7 tolerance: {text}"
            )
            assert f"machine the first round to {dia:g} f7" not in text.lower()
            assert f"machine all three dowel holes to {dia:g} f7" not in text.lower()
            assert "machine all six dowel holes" not in text.lower()
        assert f"{dia:g} f7 wide" not in loc.lower(), f"OPUS-R3-4: located slot still asks JLCCNC for IT7: {loc}"
        slot_nom, slot_tol = b.LOCATING_SLOT_WIDTH[dia]
        assert f"{slot_nom:.3f} ±{slot_tol:.2f} mm" in loc, loc

    # 3. Real B-Rep locating slot widths match LOCATING_SLOT_WIDTH nominal midpoints on the two located arm parts (A02, A11).
    slot_cases = [
        ("A02", next(p for p in arm.build().parts if p.id == "A02"), 4.0),
        ("A11", next(p for p in arm.build().parts if p.id == "A11"), 3.0),
    ]
    for pid, part, dia in slot_cases:
        slot_nom, _ = b.LOCATING_SLOT_WIDTH[dia]
        cyl_dias = [
            round(2.0 * edge.radius(), 3)
            for face in part.solid.Faces()
            if face.geomType() == "CYLINDER"
            for edge in face.Edges()[:1]
            if edge.geomType() == "CIRCLE"
        ]
        assert any(abs(d - slot_nom) < 0.002 for d in cyl_dias), (
            f"OPUS-R3-4: {pid} locating slot width {slot_nom:.3f} mm not found in B-Rep cylinders {sorted(set(cyl_dias))}"
        )

    # 4. docs/build.md §3 ream step lists all 9 F7 dowel parts + bench rework path, and bom/items.yaml tools line
    #    includes both 4 F7 and 3 F7 chucking reamers.
    repo = Path(__file__).resolve().parents[1]
    build_md = (repo / "docs" / "build.md").read_text()
    ream_step = build_md.split("2. Ream every H7 hole")[1].split("3. Every reamed")[0]
    assert "IT7" in ream_step and "F7" in ream_step, "OPUS-R3-4: §3 step 2 must cover both H7 and F7 IT7 holes"
    for pid in ("A02", "A11", "W06", "L01", "L02", "L05", "L06", "L12", "L13"):
        assert pid in ream_step, f"OPUS-R3-4: dowelled part {pid} missing from docs/build.md §3 ream step"
    hw_section = " ".join(build_md.split("## 4. Hardware standards")[1].split("\n## ")[0].split())
    assert "reamed to" in hw_section.lower() and "needle file" in hw_section.lower(), (
        "OPUS-R3-4: §4 Hardware standards missing F7 bench reaming and slot-deburr rework path"
    )
    items = {i["key"]: i for i in yaml.safe_load((repo / "bom" / "items.yaml").read_text())["items"]}
    tools_name = items["tools"]["name"]
    assert "4 F7" in tools_name and "3 F7" in tools_name, (
        f"OPUS-R3-4: bom/items.yaml tools line missing 4 F7 and 3 F7 reamers: {tools_name}"
    )

    # 5. All 11 CNC reamed/dowelled parts (22 STEP files) export exact REAM_STOCK pilots directly in
    #    their B-Rep geometry (NEON-R4-2, CARBON-R4-1), no CNC part emits a lossy 2D DXF (Deep-W2 MAJ-3),
    #    and parts.csv carries zero IT7 vendor ask.
    import cadquery as cq

    from tests.test_part_files import _full_hole_diameters

    for side in ("L", "R"):
        assert not (export.OUT / "dxf" / f"L06_{side}.dxf").exists(), (
            f"Deep-W2 MAJ-3: CNC part L06_{side} must not export a lossy 2D DXF"
        )
    from cad import assembly

    extra_reamed_pilots = {"L01": {3.8: 1}, "L02": {3.8: 1, 18.8: 1}, "L07": {3.8: 2, 18.8: 2}, "L11": {3.8: 1}}
    cnc_step_pilots: dict[str, dict[float, int]] = {}
    for p, _ in export._unique_parts(assembly.everything().parts):
        if p.process != "cnc" or not (p.reamed or p.dowel_fit):
            continue
        counts = dict(extra_reamed_pilots.get(p.id, {}))
        for dia, loc in zip(p.dowel_fit, p.dowel_located_flags, strict=True):
            pilot = round(dia - REAM_STOCK, 3)
            counts[pilot] = counts.get(pilot, 0) + (1 if loc else 3)
        cnc_step_pilots[p.id] = counts
    assert {"A02", "A11", "W06", "L01", "L02", "L05", "L06", "L07", "L11", "L12", "L13"} <= set(cnc_step_pilots)
    for pid, expected in cnc_step_pilots.items():
        for side in ("L", "R"):
            shape = cq.importers.importStep(str(export.OUT / "step" / f"{pid}_{side}.step")).val()
            holes = _full_hole_diameters(shape)
            for pilot, count in expected.items():
                nom = round(pilot + REAM_STOCK, 3)
                assert sum(1 for d in holes if abs(d - pilot) < 0.01) == count, (
                    f"NEON-R4-2/CARBON-R4-1: {pid}_{side}.step expected {count}x {pilot} mm pilots, got {sorted(holes)}"
                )
                assert sum(1 for d in holes if abs(d - nom) < 0.01) == 0, (
                    f"NEON-R4-2/CARBON-R4-1: {pid}_{side}.step still has un-undersized {nom} mm bore"
                )
    with (export.OUT / "parts.csv").open() as handle:
        for row in csv.DictReader(handle):
            assert "tighter than the general tolerance" not in row["notes"].lower(), (
                f"OPUS-R3-4: {row['id']} parts.csv still demands finished IT7 from JLCCNC"
            )


def test_fastener_helpers_return_typed_lengths_without_regex_or_assert() -> None:
    """OPUS-R3-8: Fastener sizing helpers in cad/lib/build.py must return FastenerSpec(str) carrying typed .length
    and .washers so cad/arm.py, cad/head.py, and tools/fixtures.py never re-parse generated strings with regex or
    rely on assert statements stripped by python -O, and cad/arm.py docstrings must not hardcode M4x8 SKUs."""
    import ast
    from pathlib import Path

    from cad import arm, head, leg
    from spec.actuators import EL05
    from tools import fixtures

    assert hasattr(b, "FastenerSpec") and issubclass(b.FastenerSpec, str)
    a07_8 = b.output_screw(EL05, arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE, counterbore=True, head_dia=arm.GRIPPER_HEAD_DIA)
    assert isinstance(a07_8, b.FastenerSpec) and a07_8.length == 8 and a07_8.washers == 0
    a07_10 = b.output_screw(EL05, 7.6, counterbore=True, head_dia=arm.GRIPPER_HEAD_DIA)
    assert isinstance(a07_10, b.FastenerSpec) and a07_10.length == 10 and a07_10.washers == 0
    assert isinstance(head.YOKE_TOP_SCREW, b.FastenerSpec) and head.YOKE_TOP_SCREW.length == 6
    assert isinstance(head.YOKE_BOTTOM_SCREW, b.FastenerSpec) and head.YOKE_BOTTOM_SCREW.length == 6
    assert isinstance(head.H01_PAN_SCREW, b.FastenerSpec) and head.H01_PAN_SCREW.length == 10
    assert isinstance(head.D435I_SCREW, b.FastenerSpec) and head.D435I_SCREW.length == 6 and head.D435I_SCREW.washers == 1
    assert isinstance(leg.C9_YAW_ZERO_PIN, b.FastenerSpec) and leg.C9_YAW_ZERO_PIN.length == 40
    assert leg.C9_YAW_ZERO_PIN.length in b.DOWEL_LENGTHS and 36 not in b.DOWEL_LENGTHS

    # AST hygiene: no `import re` in cad/arm.py or cad/head.py, no `assert` in arm.hand(), no `re.search` in
    # fixtures.c9_zero_pin_clearances(), and no literal M4x8 / SNS-M4-8-SD / CSHSM4-8 / CSHSMT4-8 in cad/arm.py.
    for mod in (arm, head):
        src = Path(mod.__file__).read_text()
        tree = ast.parse(src)
        imports = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        assert "re" not in imports, f"OPUS-R3-8: {mod.__name__} still imports re to parse generated fastener specs"
    arm_src = Path(arm.__file__).read_text()
    arm_tree = ast.parse(arm_src)
    hand_fn = next(n for n in arm_tree.body if isinstance(n, ast.FunctionDef) and n.name == "hand")
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(hand_fn)), (
        "OPUS-R3-8: cad/arm.py:hand() still uses an assert stripped under python -O"
    )
    for literal in ("M4x8", "SNS-M4-8-SD", "CSHSM4-8", "CSHSMT4-8"):
        assert literal not in arm_src, f"OPUS-R3-8: cad/arm.py still hardcodes {literal!r}"
    fix_tree = ast.parse(Path(fixtures.__file__).read_text())
    c9_fn = next(n for n in fix_tree.body if isinstance(n, ast.FunctionDef) and n.name == "c9_zero_pin_clearances")
    c9_src = ast.get_source_segment(Path(fixtures.__file__).read_text(), c9_fn) or ""
    assert "re.search" not in c9_src, "OPUS-R3-8: c9_zero_pin_clearances still regex-parses C9_YAW_ZERO_PIN"


def test_neck_z_docstring_matches_real_offset_above_t02() -> None:
    """OPUS-R3-9: head.NECK_Z sits 0.968 mm above T02's top face (433.0 vs 432.032 mm); its docstring must state
    the real offset rather than claiming it lies on T02's top surface."""
    import ast
    from pathlib import Path

    from cad import head, torso

    t02_top = torso.TOP_Z + torso.TOP_SHEET
    offset = head.NECK_Z - t02_top
    assert offset == pytest.approx(0.968, abs=1e-3), f"unexpected NECK_Z - T02_top offset: {offset:.4f} mm"

    tree = ast.parse(Path(head.__file__).read_text())
    neck_doc = None
    for idx, stmt in enumerate(tree.body[:-1]):
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "NECK_Z" for t in stmt.targets)
            and isinstance(tree.body[idx + 1], ast.Expr)
            and isinstance(tree.body[idx + 1].value, ast.Constant)
            and isinstance(tree.body[idx + 1].value.value, str)
        ):
            neck_doc = tree.body[idx + 1].value.value
            break
    assert neck_doc is not None, "OPUS-R3-9: NECK_Z attribute docstring missing"
    flat_doc = " ".join(neck_doc.split())
    assert "the top surface of the torso top plate" not in flat_doc.lower(), (
        f"OPUS-R3-9: NECK_Z docstring still puts pan origin on T02 top surface: {flat_doc!r}"
    )
    assert "0.968" in flat_doc and "above" in flat_doc.lower(), (
        f"OPUS-R3-9: NECK_Z docstring must state the 0.968 mm offset above T02: {flat_doc!r}"
    )


def test_dowelled_cnc_parts_have_2d_callout_pdfs_and_precision_tier_docs() -> None:
    """CARBON-R4-2 / NEON-R5-3 / Deep-W2 MAJ-3, MIN-3: JLCCNC's default STEP-only tolerance is ISO 2768-m (±0.10 mm).
    All 14 critical CNC parts (9 dowelled at ±0.02 mm, 2 EL05 stack parts A03/A07 at ±0.05 mm, and 3 CNC-tapped parts
    L10/L11/X12 at ISO 2768-m + thread callouts) must generate deterministic, untruncated 2D callout PDFs in
    cad/out/drawings/, CNC parts must NOT export lossy 2D DXFs, and docs/build.md + bom/items.yaml must match 100%."""
    import csv
    from pathlib import Path

    import pymupdf
    import yaml

    from cad import assembly, c3, export

    repo = Path(__file__).resolve().parents[1]
    unique_parts = {p.id: p for p, _ in export._unique_parts(assembly.everything().parts)}
    dowelled = {"A02", "A11", "W06", "L01", "L02", "L05", "L06", "L12", "L13"}
    if c3.CONFIG.locate_hip_pitch != c3.CONFIG.locate_knee:
        dowelled.add("L16")
    located = {pid for pid in dowelled if any(unique_parts[pid].dowel_located_flags)}
    el05_stack = {"A03", "A07"}
    cnc_tapped = {"L10", "L11", "X12"}
    all_pdf_parts = dowelled | el05_stack | cnc_tapped

    # 1. docs/build.md and bom/items.yaml document ±0.02 mm (9 dowelled), ±0.05 mm (A03/A07), and ISO 2768-m + 2D PDFs.
    build_md = (repo / "docs" / "build.md").read_text()
    cnc_row = next(line for line in build_md.splitlines() if line.startswith("| CNC |"))
    assert "±0.02" in cnc_row and "±0.05" in cnc_row, f"NEON-R5-3: §3 CNC row missing ±0.02 / ±0.05 mm tiers: {cnc_row}"
    assert ".pdf" in cnc_row and "2768-m" in cnc_row, f"CARBON-R4-2: §3 CNC row must name 2D PDF and ISO 2768-m: {cnc_row}"
    for pid in sorted(el05_stack | cnc_tapped):
        assert pid in cnc_row, f"NEON-R5-3: §3 CNC row missing {pid}: {cnc_row}"
    ream_step = build_md.split("2. Ream every H7 hole")[1].split("3. Every reamed")[0]
    assert "ISO 2768-m" in ream_step and "2D" in ream_step and ".pdf" in ream_step, (
        "CARBON-R4-2: §3 step 2 must document ISO 2768-m default vs precision tiers + 2D PDFs"
    )
    assert "without a custom 2D GD&T drawing is +-0.02 mm" not in " ".join(ream_step.split()), (
        "CARBON-R4-2: stale claim that STEP-only without a 2D drawing holds ±0.02 mm"
    )

    bom_data = yaml.safe_load((repo / "bom" / "items.yaml").read_text())
    cnc_note = bom_data["custom_parts"]["vendors"]["cnc"]["note"]
    assert "±0.02" in cnc_note and "±0.05" in cnc_note and ".pdf" in cnc_note, (
        f"NEON-R5-3: bom/items.yaml cnc vendor note: {cnc_note}"
    )

    # 2. Exactly the 14 critical CNC parts have generated 2D callout PDFs listed in parts.csv; no CNC part emits a DXF.
    with (export.OUT / "parts.csv").open() as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    for pid, row in rows.items():
        files = row["files"].split()
        if row["process"] == "cnc":
            assert not any(f.endswith(".dxf") for f in files), (
                f"Deep-W2 MAJ-3: CNC part {pid} must not export a DXF: {files}"
            )
            assert "STEP/DXF" not in row["notes"], f"Deep-W2 MAJ-3: CNC part {pid} note still mentions STEP/DXF"
    actual_pdfs = {p.stem for p in (export.OUT / "drawings").glob("*.pdf")}
    assert actual_pdfs == all_pdf_parts, f"NEON-R5-3: unexpected PDF set {sorted(actual_pdfs)}"

    for pid in sorted(all_pdf_parts):
        pdf_name = f"{pid}.pdf"
        assert pdf_name in rows[pid]["files"].split(), f"NEON-R5-3: {pdf_name} missing from parts.csv files for {pid}"
        pdf_path = export.OUT / "drawings" / pdf_name
        assert pdf_path.exists() and pdf_path.stat().st_size > 1000, f"NEON-R5-3: {pdf_path} missing or empty"
        doc = pymupdf.open(str(pdf_path))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert pid in text and "6061-T6" in text and "ISO 2768-m" in text, (
            f"NEON-R5-3: {pdf_name} missing required title/ISO 2768-m callouts"
        )
        # Verify zero silent note truncation (Deep-W2 MIN-3): last word of every part note appears in the PDF.
        part_obj = next(p for p, _ in export._unique_parts() if p.id == pid)
        flat_pdf = " ".join(text.split())
        for note in part_obj.notes:
            tail = " ".join(note.split()[-4:])
            assert tail in flat_pdf, f"Deep-W2 MIN-3: {pdf_name} truncated note ending with {tail!r}"
        if pid in dowelled:
            assert "±0.02" in text, f"CARBON-R4-2: {pdf_name} missing ±0.02 mm tier callout"
            if pid in located:
                slot_dia = unique_parts[pid].dowel_fit[0]
                slot_nom, slot_tol = b.LOCATING_SLOT_WIDTH[slot_dia]
                expected_slot = f"{slot_nom:.3f} ±{slot_tol:.2f}"
                assert expected_slot in text, f"CARBON-R4-2: {pdf_name} missing slot callout {expected_slot}"
            elif pid in {"W06", "L13"}:
                assert "2.80" in text and "3 F7" in text, f"OPUS-R12-1: {pdf_name} missing 2.80 mm pilot / 3 F7 callout"
            else:
                assert "3.80" in text and "4 F7" in text, f"CARBON-R4-2: {pdf_name} missing 3.80 mm pilot / 4 F7 callout"
        elif pid in el05_stack:
            assert "±0.05" in text and "5.60 ±0.05" in text, f"NEON-R5-3: {pdf_name} missing 5.60 ±0.05 mm EL05 stack callout"
        elif pid in cnc_tapped:
            assert "tapped" in text.lower(), f"NEON-R5-3: {pdf_name} missing tapped-thread callout"


def test_h02_d435i_front_window_has_no_sliver_and_allows_front_insertion() -> None:
    """NEON-R4-3: H02's pitched D435i window cutter must exit cleanly past x=SHELL_X[1] with zero razor sliver
    above the stereo window and allow 0.000 mm^3-overlap straight front insertion of the 25 x 90 x 25 mm D435i."""
    import numpy as np

    from cad import head

    h02 = next(p for p in head.head().parts if p.id == "H02").solid
    front = head.SHELL_X[1] - head.WALL

    # 1. No razor sliver at centerline y=0 between stereo window and D435i window (old sliver sat at x=61.92..62.0, z=27.0..27.18).
    sliver_zone = b.box((front, -34.0, head.EYE_Z + 8.5), (head.SHELL_X[1] + 0.5, 34.0, head.EYE_Z + 10.5))
    assert h02.intersect(sliver_zone).Volume() < 1e-6, "NEON-R4-3: razor sliver remains above stereo window"

    # 2. Full sharp-cornered 25 x 90 x 25 mm D435i box slides straight in from the front along its pitched +X axis.
    for t in np.linspace(0.0, 40.0, 21):
        cam = head._pitched(
            b.box(
                (front - head.D435I[0] + float(t), -head.D435I[1] / 2.0, head.D435I_Z0),
                (front + float(t), head.D435I[1] / 2.0, head.D435I_Z0 + head.D435I[2]),
            )
        )
        ov = h02.intersect(cam).Volume()
        assert ov < 1e-6, f"NEON-R4-3: D435i front insertion blocked at t={t:.1f} mm ({ov:.3f} mm^3)"


def test_socket_head_on_washers_respects_stack_tol_and_h02_rib_eliminates_washers() -> None:
    """CARBON-R4-3 & OPUS-R17-2: socket_head_on_washers must enforce stack_tol + stacked washer tolerance + >=1 full
    thread pitch past 2P, and H02's D435I_RIB = 3.7 mm (3.2 mm net) + 1 DIN 125 M3 washer seats caliper-sorted M3x6
    screws (>= 6.0 mm) within Intel's 3.0 mm insertion limit with >= 2.0 full pitches and <= 25 / 30 MPa PA12 bearing."""
    from cad import head

    # 1. Old 2.5 mm rib with MJF stack_tol + 3 stacked washers leaves <1 full pitch and must be rejected.
    with pytest.raises(ValueError):
        b.socket_head_on_washers("M3", 2.5, 3.0, min_engagement_diameters=0.5, stack_tol=head.YOKE_MJF_TOL)

    # 2. H02 prints D435I_RIB = 3.7 mm (3.2 mm net under 0.5 mm pocket) + 1 DIN 125 M3 washer -> sorted M3x6 (>= 2P).
    assert head.D435I_RIB == pytest.approx(3.7)
    assert head.D435I_SCREW.length == 6 and head.D435I_SCREW.washers == 1
    assert "sorted to 6.0 mm or longer" in head.D435I_SCREW
    stack = (head.D435I_RIB - head.D435I_POCKET) + b.WASHER_THICKNESS["M3"]
    tol = head.YOKE_MJF_TOL + b.WASHER_TOL["M3"]
    max_in = head.D435I_SCREW.length + b.length_tolerance(6) - (stack - tol)
    min_full = (head.D435I_SCREW.length - (stack + tol)) - b.POINT_PITCHES * b.PITCH["M3"]
    assert max_in <= b.D435I_MOUNT[1] - b.MIN_BOTTOM_GAP + 1e-6, f"max insertion {max_in:.3f} mm too deep"
    assert min_full >= 2.0 * b.PITCH["M3"] - 1e-6, f"worst-case full engagement {min_full:.3f} mm < 2P"


def test_phone_frame_slot_fits_iphone_plus_0_5mm_felt_on_both_lips() -> None:
    """NEON-R4-4: phone.frame() X-slot must fit the 8.25 mm iPhone 16 Pro plus 0.5 mm adhesive felt on both front and
    back lips with positive clearance and 0.000 mm^3 slide-in interference (including the 4.28 mm camera plateau)."""
    import numpy as np

    from cad import phone

    assert hasattr(phone, "FELT") and phone.FELT == pytest.approx(0.5)
    px0, px1 = phone._span(0, phone.CLEARANCE / 2.0 + phone.FELT)
    slot_x = px1 - px0
    net_clearance = slot_x - (phone.SIZE[0] + 2.0 * phone.FELT)
    assert net_clearance >= phone.CLEARANCE - 1e-6, (
        f"NEON-R4-4: phone slot {slot_x:.3f} mm minus 2x{phone.FELT} mm felt leaves {net_clearance:+.3f} mm"
    )
    frame = phone.frame()
    clip = phone.end_clip().solid
    assert frame.intersect(clip).Volume() < 1e-6, "NEON-R4-4: widened phone frame overlaps H04 end clip"
    # Model 0.5 mm felt strips on both lips inside the frame and verify phone + rear camera plateau slides in cleanly.
    py0, py1 = phone._span(1, phone.CLEARANCE)
    pz0, pz1 = phone._span(2, phone.CLEARANCE)
    felt_back = b.box((px0, py0, pz0), (px0 + phone.FELT, py1, pz1)).cut(
        b.box((px0 - 1.0, py0 + phone.LIP, pz0 + phone.LIP), (px0 + phone.FELT + 1.0, py1 + 1.0, pz1 - phone.LIP))
    )
    felt_front = b.box((px1 - phone.FELT, py0, pz0), (px1, py1, pz1)).cut(
        b.box((px1 - phone.FELT - 1.0, py0 + phone.LIP, pz0 + phone.LIP), (px1 + 1.0, py1 + 1.0, pz1 - phone.LIP))
    )
    lined = b.union([frame, felt_back, felt_front])
    half = tuple(v / 2.0 for v in phone.SIZE)
    ph_box = phone.phone().solid
    plateau = b.box(
        (phone.CENTRE[0] - half[0] - 4.28, phone.CENTRE[1] + half[1] - 4.7 - 36.0, phone.CENTRE[2] + half[2] - 4.7 - 36.0),
        (phone.CENTRE[0] - half[0], phone.CENTRE[1] + half[1] - 4.7, phone.CENTRE[2] + half[2] - 4.7),
    )
    ph_full = ph_box.fuse(plateau)
    for dy in np.linspace(0.0, 160.0, 17):
        assert lined.intersect(ph_full.translate((0.0, float(dy), 0.0))).Volume() < 1e-6, (
            f"NEON-R4-4: phone + camera plateau collides with felt-lined frame at dy={dy:.1f} mm"
        )


def test_h02_roof_ports_document_and_bom_75mm_long_reach_2_5mm_hex_bit() -> None:
    """NEON-R4-5: H02's 8.0 mm pitched roof ports stop a 12 mm bit sleeve ~42.4 mm behind the rib (~40.7 mm from the
    M3x6 socket bottom), so cad/head.py, bom/items.yaml, and docs/build.md must specify a 75 mm+ 2.5 mm hex power bit."""
    from pathlib import Path

    import yaml

    from cad import head

    assert hasattr(head, "D435I_DRIVER_MIN_STICKOUT") and head.D435I_DRIVER_MIN_STICKOUT >= 41.0
    h02 = next(p for p in head.head().parts if p.id == "H02")
    front = head.SHELL_X[1] - head.WALL
    depth_rib_x = front - head.D435I[0] - head.D435I_RIB
    cz = head.D435I_Z0 + head.D435I[2] / 2.0
    # Confirm a 12 mm bit sleeve stops above the roof (>40 mm from M3 socket floor at t=1.7 mm), while bare bit clears.
    sleeve_at_35 = head._pitched(b.cylinder((depth_rib_x - 80.0, 22.5, cz), (depth_rib_x - 35.0, 22.5, cz), 12.0))
    assert h02.solid.intersect(sleeve_at_35).Volume() > 1.0, "expected 12 mm bit sleeve to stop at H02 roof"
    sleeve_clear = head._pitched(b.cylinder((depth_rib_x - 80.0, 22.5, cz), (depth_rib_x - 43.0, 22.5, cz), 12.0))
    assert h02.solid.intersect(sleeve_clear).Volume() < 1e-6, "12 mm sleeve should clear roof at t=43 mm"

    repo = Path(__file__).resolve().parents[1]
    items = {i["key"]: i for i in yaml.safe_load((repo / "bom" / "items.yaml").read_text())["items"]}
    tools_name = items["tools"]["name"]
    assert "75 mm" in tools_name and "2.5 mm" in tools_name, f"NEON-R4-5: BOM tools missing 75 mm 2.5 mm bit: {tools_name}"
    head_doc = (repo / "docs" / "build.md").read_text().split("### Head (H01, H02)")[1].split("\n### ")[0]
    assert "75 mm" in head_doc and "2.5 mm" in head_doc, "NEON-R4-5: docs/build.md Head section missing 75 mm 2.5 mm bit"
    assert "75 mm" in " ".join(h02.notes) and "2.5 mm" in " ".join(h02.notes)


def test_head_usb_c_keepouts_are_wired_into_clash_envelopes_without_shifting_inertias() -> None:
    """CARBON-R4-4: D435i and iPhone USB-C cable keep-outs must be included in Component.clash_solid so cad.check
    automatically guards them across all poses and DIN 582 hoist eye sweeps, without shifting link_inertials CoM."""
    from cad import assembly, check, head, phone

    head_asm = head.head()
    d435i = next(c for c in head_asm.components if c.key == "RealSense D435i")
    ph = next(c for c in head_asm.components if c.key == "phone")
    assert d435i.keepout is not None, "CARBON-R4-4: RealSense D435i missing USB-C keepout"
    assert ph.keepout is not None, "CARBON-R4-4: phone missing USB-C keepout"
    assert hasattr(phone, "usb_keepout")
    # clash_solid contains the protruding keepout volumes, while inertia_solid stays pure component mass geometry.
    assert d435i.clash_solid.Volume() > d435i.solid.Volume() + 500.0
    assert ph.clash_solid.Volume() > ph.solid.Volume() + 500.0
    assert abs(d435i.inertia_solid.Volume() - d435i.solid.Volume()) < 1e-3
    assert abs(ph.inertia_solid.Volume() - ph.solid.Volume()) < 1e-3
    # Same-link clash check (against H02/H04) and hoist eye sweeps pass with both USB-C keepouts active.
    h02 = next(p for p in head_asm.parts if p.id == "H02").solid
    h04 = next(p for p in head_asm.parts if p.id == "H04").solid
    assert h02.intersect(d435i.clash_solid).Volume() < 1e-6
    assert h02.intersect(ph.keepout).Volume() < 1e-6
    assert h04.intersect(ph.keepout).Volume() < 1e-6
    assert check.hoist_eye_problems(samples=5) == []
    # Verify assembly.placed_items carries the keepout into clash_solid for head components.
    placed_head = {p.component.key: p for p in assembly.placed_items() if p.component and p.link == "head"}
    assert placed_head["RealSense D435i"].clash_solid.BoundingBox().ymax > 75.0
    assert placed_head["phone"].clash_solid.BoundingBox().ymax > 95.0


def test_fixtures_markdown_formats_fractional_clearances_without_rounding_to_zero() -> None:
    """NEON-R4-7: tools/fixtures.py must not use ,.0f banker's rounding that renders 0.5 mm clearance as '0 mm'."""
    from tools import fixtures

    assert hasattr(fixtures, "_fmt_mm")
    assert fixtures._fmt_mm(0.5) == "0.5"
    assert fixtures._fmt_mm(0.25) == "0.2" or fixtures._fmt_mm(0.25) == "0.3"
    assert fixtures._fmt_mm(4.0) == "4"
    assert fixtures._fmt_mm(150.0) == "150"
    doc = fixtures.DOC.read_text()
    row = next(line for line in doc.splitlines() if "Hip yaw zero pins through the leg hanger plate" in line)
    assert "| 0 mm |" not in row, f"NEON-R4-7: docs/fixtures.md still prints 0 mm for 0.5 mm clearance: {row}"
    assert "| 0.5 mm |" in row, f"NEON-R4-7: docs/fixtures.md missing 0.5 mm required clearance: {row}"


# --- Blind Opus R4 fixes (OPUS-R4-1..6) ---


def test_iso_2338_dowel_lengths_and_tolerance_aware_zero_pin_picker() -> None:
    """OPUS-R4-1: DOWEL_LENGTHS must contain only real ISO 2338 standard lengths (no 36 mm; includes 22, 26, 35, 40)
    and zero_pin()/dowel() must account for ISO 2338's ±0.5 mm length tolerance so worst-case pin grip >= 4.0 mm."""
    from pathlib import Path

    from cad import leg
    from tools import fixtures

    assert 36 not in b.DOWEL_LENGTHS, f"OPUS-R4-1: non-ISO-2338 length 36 still in DOWEL_LENGTHS: {b.DOWEL_LENGTHS}"
    for std_len in (22, 26, 35, 40):
        assert std_len in b.DOWEL_LENGTHS, f"OPUS-R4-1: ISO 2338 length {std_len} missing from DOWEL_LENGTHS"
    assert hasattr(b, "DOWEL_LENGTH_TOL") and b.DOWEL_LENGTH_TOL >= 0.5

    # A 30.58 mm span + 4.0 mm grip = 34.58 mm; a 35 mm pin at -0.5 mm tol is 34.50 mm (3.92 mm grip < 4.0 mm),
    # so zero_pin must skip 35 and pick 40 mm.
    picked = b.zero_pin(4.0, (30.58,))
    assert picked.length == 40, f"OPUS-R4-1: expected 40 mm ISO 2338 pin for 30.58 mm span, got {picked}"
    assert leg.C9_YAW_ZERO_PIN.length in b.DOWEL_LENGTHS
    assert leg.C9_YAW_ZERO_PIN.length - b.DOWEL_LENGTH_TOL >= leg.C9_YAW_ZERO_SPAN + 4.0 - 1e-6

    # c9_zero_pin_clearances must enforce worst-case (-DOWEL_LENGTH_TOL) grip >= 4.0 mm and reject a 35 mm pin.
    bad_35 = fixtures.c9_zero_pin_clearances(fixtures.hanger(), pin_length=35.0)
    assert any(not c.ok for c in bad_35), f"OPUS-R4-1: 35 mm C9 pin should fail worst-case 4 mm grip: {bad_35}"
    ok_real = fixtures.c9_zero_pin_clearances(fixtures.hanger())
    assert all(c.ok for c in ok_real), ok_real

    # Docs and fasteners.csv stay synced to the real ISO 2338 pin lengths (no stale 36 mm or 18 mm).
    repo = Path(__file__).resolve().parents[1]
    c9_row = next(line for line in (repo / "docs" / "build.md").read_text().splitlines() if line.startswith("| C9 |"))
    assert f"{leg.C9_YAW_ZERO_PIN.length} mm" in c9_row and "36 mm" not in c9_row
    assert f"{leg.LEG_ZERO_PIN.length} mm" in c9_row and "18 mm" not in c9_row
    fix_md = fixtures.DOC.read_text()
    assert str(leg.C9_YAW_ZERO_PIN) in fix_md and "4 h8 x 36" not in fix_md
    assert f"{leg.LEG_ZERO_PIN.length} mm leg zero pins" in fix_md and "18 mm" not in fix_md


def test_build_guide_renders_manifest_matches_current_steps_and_pngs() -> None:
    """OPUS-R4-3 / NEON-R5-6: All seven docs/img/*.png renders (including fixtures.png) must stay synchronized with
    their STEP, geometry/component, and render-script inputs via tools/renders.py's deterministic docs/img/renders.json
    manifest, and tools.renders must appear in the canonical regenerate lists (docs/build.md, README.md, CLAUDE.md)."""
    import json
    from pathlib import Path

    from tools import renders

    repo = Path(__file__).resolve().parents[1]
    assert hasattr(renders, "MANIFEST") and hasattr(renders, "compute_manifest")
    assert renders.MANIFEST.exists(), "OPUS-R4-3: docs/img/renders.json missing; run python -m tools.renders"
    committed = json.loads(renders.MANIFEST.read_text())
    expected = renders.compute_manifest()
    assert committed == expected, "OPUS-R4-3/NEON-R5-6: docs/img/*.png renders are stale; run python -m tools.renders"
    for name in ("robot", "leg", "torso", "arm", "head", "robot_step", "fixtures"):
        assert (renders.OUT / f"{name}.png").exists(), f"missing docs/img/{name}.png"
        assert name in committed["renders"]
        assert committed["renders"][name].get("sources"), f"NEON-R5-6: render {name!r} missing non-STEP sources"
    assert "tools/fixtures.py" in committed["renders"]["fixtures"]["sources"]
    assert "cad/lib/render.py" in committed["renders"]["robot"]["sources"]
    for doc in ("docs/build.md", "README.md", "CLAUDE.md"):
        assert "tools.renders" in (repo / doc).read_text(), f"OPUS-R4-3: {doc} missing tools.renders in regenerate list"


def test_fixtures_hoist_sweep_covers_head_up_tilt_and_tightest_neck_pans() -> None:
    """OPUS-R4-4: tools/fixtures.py must sample head-up neck tilt and the tightest neck pans matching its docstrings
    (SPREADER_EYE full pan/tilt sweep and HEAD_CLEARANCE >= 100 mm head-up clearance), keeping quick links >= 10 mm
    and spreader >= 100 mm across every sampled pose."""
    from spec.robot import SERVO_JOINTS
    from tools import fixtures

    slim = {s.name: (s.lower, s.upper) for s in SERVO_JOINTS}
    pan_lo, pan_hi = slim["neck_pan"]
    tilt_lo, tilt_hi = slim["neck_tilt"]

    # POSES includes head-up poses (centred and panned) in addition to head-down extremes.
    assert any(p.get("neck_tilt", 0.0) <= -0.35 and p.get("neck_pan", 0.0) == 0.0 for p in fixtures.POSES.values()), (
        "OPUS-R4-4: fixtures.POSES missing centred head-up pose"
    )
    assert any(p.get("neck_tilt", 0.0) <= -0.35 and abs(p.get("neck_pan", 0.0)) >= 1.0 for p in fixtures.POSES.values()), (
        "OPUS-R4-4: fixtures.POSES missing panned head-up pose"
    )

    # Full 2D neck sweep covers servo limits and the tightest intermediate pans/tilts.
    assert hasattr(fixtures, "NECK_SWEEP_PANS") and hasattr(fixtures, "NECK_SWEEP_TILTS")
    assert hasattr(fixtures, "neck_sweep_clearances")
    pans = tuple(round(float(p), 3) for p in fixtures.NECK_SWEEP_PANS)
    tilts = tuple(round(float(t), 3) for t in fixtures.NECK_SWEEP_TILTS)
    assert min(pans) <= pan_lo + 1e-6 and max(pans) >= pan_hi - 1e-6
    assert min(tilts) <= tilt_lo + 1e-6 and max(tilts) >= tilt_hi - 1e-6
    for p in (-1.0, -0.9, -0.8, 0.0, 0.8, 0.9, 1.0):
        assert p in pans, f"OPUS-R4-4: NECK_SWEEP_PANS missing binding pan {p}"
    for t in (-0.6, -0.4, 0.0, 0.6):
        assert t in tilts, f"OPUS-R4-4: NECK_SWEEP_TILTS missing binding tilt {t}"

    # Committed docs/fixtures.md contains the binding neck-sweep rows and every row passes.
    doc = fixtures.DOC.read_text()
    assert "neck sweep min" in doc, "OPUS-R4-4: docs/fixtures.md missing full neck-sweep minimum rows"
    assert "| NO |" not in doc


def test_fastener_spec_exposes_typed_size_and_no_cad_code_splits_fastener_strings() -> None:
    """OPUS-R4-5 / CARBON-R5-3: FastenerSpec must expose typed .size, .thread, and structured mass attributes
    (working for ISO, Small-head, clinch, waist tab, dowel, and spacer layouts), all screw helpers must annotate
    and return FastenerSpec, and no code under cad/ (including cad/lib/) or tools/ may call .split() on any
    FastenerSpec binding, factory call, or .spec attribute."""
    import ast
    from pathlib import Path
    from typing import get_type_hints

    from cad import arm, assembly, bench, head, leg, torso, waist
    from cad.lib.fastener_mass import FIXED
    from spec.actuators import EL05, RS02
    from tools import fixtures

    # Typed attributes work on standard, small-head (where .split()[2] would return 'socket'), through-bolt, tab, and pins.
    small = b.output_screw(EL05, arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE, counterbore=True, head_dia=arm.GRIPPER_HEAD_DIA)
    assert small.startswith("Small-head M4x8")
    assert small.split()[2] == "socket", "sanity check: positional .split()[2] breaks on Small-head format"
    assert small.size == "M4x8" and small.thread == "M4"
    assert head.D435I_SCREW.size == "M3x6" and head.D435I_SCREW.thread == "M3"
    assert head.STEREO_SCREW.size == "M2x8" and head.STEREO_SCREW.thread == "M2"
    x03_bolt = b.through_bolt("M5", bench.FOOT_BOSS_Y, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc")
    assert x03_bolt.size == "M5x40" and x03_bolt.thread == "M5"
    assert leg.C9_YAW_ZERO_PIN.size == f"4 h8 x {leg.C9_YAW_ZERO_PIN.length}"

    # Part notes embed exact typed sizes.
    h02_notes = " ".join(next(p for p in head.head().parts if p.id == "H02").notes)
    assert head.D435I_SCREW.size in h02_notes and head.STEREO_SCREW.size in h02_notes
    x03_notes = " ".join(bench.foot().notes)
    assert x03_bolt.size in x03_notes

    # CARBON-R5-3: waist.TabScrew.spec, body_screw, rear_screw, and _clinch_screw all annotate and return FastenerSpec.
    assert get_type_hints(b.body_screw)["return"] is b.FastenerSpec
    assert get_type_hints(b.rear_screw)["return"] is b.FastenerSpec
    assert get_type_hints(torso._clinch_screw)["return"] is b.FastenerSpec
    assert get_type_hints(waist.TabScrew.spec.fget)["return"] is b.FastenerSpec

    assert isinstance(b.body_screw(RS02, 4.0), b.FastenerSpec)
    assert isinstance(b.rear_screw(EL05, 4.0), b.FastenerSpec)
    assert isinstance(torso._clinch_screw("M4", torso.DIN_RAIL[2], torso.TRAY_SHEET, 0.8), b.FastenerSpec)
    tab_with_washer = waist.tab_screw(waist.TAB, 4.064, washer=True).spec
    tab_bare = waist.tab_screw(waist.TAB, 6.35, washer=False).spec
    assert isinstance(tab_with_washer, b.FastenerSpec) and tab_with_washer.size == "M4x12" and tab_with_washer.washers == 1
    assert isinstance(tab_bare, b.FastenerSpec) and tab_bare.size == "M4x14" and tab_bare.washers == 0
    assert isinstance(fixtures.hanger_screw().spec, b.FastenerSpec) and fixtures.hanger_screw().spec.size == "M4x30"

    # Every computed screw/bolt/pin/spacer Fastener.spec in assembly.everything() is a FastenerSpec with non-empty .size.
    for fastener in assembly.everything().fasteners:
        if any(fastener.spec.startswith(prefix) for prefix in FIXED) or fastener.spec.startswith("DIN 988 shim washer"):
            continue
        assert isinstance(fastener.spec, b.FastenerSpec), (
            f"CARBON-R5-3: computed fastener spec is plain {type(fastener.spec).__name__}: {fastener.spec!r} ({fastener.use})"
        )
        assert fastener.spec.size, f"CARBON-R5-3: FastenerSpec missing .size: {fastener.spec!r}"

    # AST guard across all cad/**/*.py (including cad/lib/) and tools/**/*.py: reject .split() on any FastenerSpec
    # binding, factory call expression, .spec attribute, or str(...) wrapper around one.
    fastener_factories = {
        "FastenerSpec",
        "flat_head",
        "socket_head",
        "socket_head_on_washers",
        "through_bolt",
        "self_tapping",
        "axle_screw",
        "nylon_through_bolt",
        "nylon_spacer",
        "aluminum_spacer",
        "zero_pin",
        "eye_nut_screw",
        "output_screw",
        "body_screw",
        "rear_screw",
        "_clinch_screw",
        "dowel",
        "tab_screw",
        "hanger_screw",
    }

    def _call_name(call: ast.Call) -> str:
        fn = call.func
        return fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")

    def _is_fastener_expr(expr: ast.expr, spec_names: set[str]) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in spec_names
        if isinstance(expr, ast.Call):
            cname = _call_name(expr)
            if cname in fastener_factories:
                return True
            if cname == "str" and expr.args:
                return _is_fastener_expr(expr.args[0], spec_names)
            return False
        if isinstance(expr, ast.Attribute):
            return expr.attr == "spec" or _is_fastener_expr(expr.value, spec_names)
        if isinstance(expr, ast.Subscript):
            return _is_fastener_expr(expr.value, spec_names)
        return False

    def _find_split_offenders(source: str, label: str) -> list[str]:
        tree = ast.parse(source)
        spec_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_fastener_expr(node.value, spec_names):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        spec_names.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_fastener_expr(node.value, spec_names):
                if isinstance(node.target, ast.Name):
                    spec_names.add(node.target.id)
        found: list[str] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "split"
                and _is_fastener_expr(node.func.value, spec_names)
            ):
                found.append(f"{label}:{node.lineno}: {ast.unparse(node)}")
        return found

    # Self-test that the AST guard catches Name, direct factory call, .spec attribute, and str(...) bypass patterns.
    for bad_snippet in (
        "s = b.output_screw(RS02, 4.0)\ns.split()\n",
        "b.output_screw(RS02, 4.0).split()\n",
        "f.spec.split()\n",
        "fixtures.hanger_screw().spec.split()\n",
        "str(f.spec).split()\n",
        "s: b.FastenerSpec = _clinch_screw('M4', 2, 2)\ns.split()\n",
    ):
        assert _find_split_offenders(bad_snippet, "<synthetic>"), (
            f"CARBON-R5-3: AST guard failed to catch bypass snippet: {bad_snippet!r}"
        )

    repo = Path(__file__).resolve().parents[1]
    scanned = [*sorted((repo / "cad").rglob("*.py")), *sorted((repo / "tools").rglob("*.py"))]
    assert any(p.relative_to(repo).as_posix() == "cad/lib/build.py" for p in scanned)
    assert any(p.relative_to(repo).as_posix() == "tools/bom.py" for p in scanned)
    offenders: list[str] = []
    for path in scanned:
        offenders.extend(_find_split_offenders(path.read_text(), path.relative_to(repo).as_posix()))
    assert not offenders, f"OPUS-R4-5/CARBON-R5-3: CAD/tools code still splits FastenerSpec strings: {offenders}"


# --- Round 6 regression tests: NEON-R5-1..6, W4 torso/waist, Deep-W2 CAD code ---


def test_leg_zero_pin_reaches_l01_blind_floor_with_worst_case_grip() -> None:
    """NEON-R5-2: LEG_ZERO_PIN must measure hip yaw from L01's actual 4.0 mm blind hole floor (13.525 mm below P02
    top) so ISO 2338 4 h8 x 20 leaves >= 4.0 mm grip above P02 even at -0.5 mm pin tolerance + plate/machining tol."""
    from cad import leg, torso

    l01_floor = leg.FLANGE_Z + leg.FLANGE - leg.YAW_BLIND_DEPTH
    yaw_span = torso.PELVIS_Z1 - l01_floor
    assert yaw_span == pytest.approx(13.525, abs=0.05)
    assert leg.LEG_ZERO_SPANS[0] == pytest.approx(yaw_span, abs=1e-6)
    assert leg.LEG_ZERO_PIN.length == 20, f"NEON-R5-2: expected 20 mm ISO 2338 leg zero pin, got {leg.LEG_ZERO_PIN}"
    # Worst-case short pin (19.5 mm) on worst-case deep span (13.525 + 0.1524 plate + 0.25 blind/machining = 13.93 mm)
    # still leaves > 5.5 mm grip above P02 (>= 4.0 mm).
    assert leg.LEG_ZERO_PIN.length - b.DOWEL_LENGTH_TOL - (yaw_span + leg.PLATE_UNDER + 0.25) >= 4.0
    # Verify B-Rep blind hole bottom in L01 stops at l01_floor (not through the flange).
    l01 = next(p for p in leg.hip_yaw_link().parts if p.id == "L01").solid
    lx, ly = leg.YAW_ZERO_XY
    probe_in = b.cylinder((lx, ly, l01_floor + 0.1), (lx, ly, leg.FLANGE_Z + leg.FLANGE + 0.1), leg.ZERO_PIN - 0.2)
    probe_below = b.cylinder((lx, ly, leg.FLANGE_Z + 0.1), (lx, ly, l01_floor - 0.1), leg.ZERO_PIN - 0.2)
    assert l01.intersect(probe_in).Volume() < 1e-6, "L01 blind zero-pin hole blocked"
    assert l01.intersect(probe_below).Volume() > 10.0, "L01 blind zero-pin floor missing"


def test_l05_merged_notes_and_plan_md_mass_parity() -> None:
    """NEON-R5-5: export._unique_parts() must merge distinct part.notes across duplicate Part IDs (so L05 qty=4 keeps
    both L02 hip-pitch and L06 knee notes in parts.csv and L05.pdf), and docs/plan.md must quote exact CAD mass."""
    import csv
    from pathlib import Path

    from cad import assembly, c3, export

    with (export.OUT / "parts.csv").open() as handle:
        part_rows = {r["id"]: r for r in csv.DictReader(handle)}
    l05_row = part_rows["L05"]
    if c3.CONFIG.locate_hip_pitch == c3.CONFIG.locate_knee:
        assert int(l05_row["qty"]) == 4
        assert "L02" in l05_row["notes"] and "L06" in l05_row["notes"], (
            f"NEON-R5-5: L05 merged notes dropped L02 or L06: {l05_row['notes']}"
        )
    else:
        assert int(l05_row["qty"]) == 2 and "L02" in l05_row["notes"]
        assert "L16" in part_rows and int(part_rows["L16"]["qty"]) == 2 and "L06" in part_rows["L16"]["notes"]

    from spec.robot import STRUCTURE_RESERVE_KG

    repo = Path(__file__).resolve().parents[1]
    plan = (repo / "docs" / "plan.md").read_text()
    cad_structure = sum(
        item.mass - STRUCTURE_RESERVE_KG.get(item.part_id, 0.0)
        for item in assembly.placed_items()
        if item.part_id is not None
    )
    assert f"{cad_structure:.2f} kg in the CAD" in plan, (
        f"NEON-R5-5: docs/plan.md stale structure CAD mass (expected {cad_structure:.2f} kg)"
    )


def test_dowels_respect_spacer_engagement_and_capped_flush_clearance() -> None:
    """Deep-W2 CRIT-1: b.dowel() must size dual-part spacer joints (L05+L02, L05+L06, L12+L06) for >= 2.0 mm worst-case
    grip into the outer plate, and capped adapter joints (A11 under solid A05, L13, W06) to stay flush at +0.5 mm pin
    tolerance on -0.20 mm adapter thickness without protruding into the solid backing sheet."""
    from cad import arm, leg, wheels
    from spec.actuators import RS00, RS03, RS06

    # A11 is capped by solid A05 (no dowel holes in A05); pin must stay below A11's outer face at worst case.
    a11_pin = next(f.spec for f in arm.forearm().fasteners if "A11 adapter" in f.use)
    a11_len = a11_pin.length
    a11_avail = RS00.geometry.output_pins.depth + (arm.FOREARM_Y0 - arm.ELBOW_MOUNT_Y - RS00.geometry.output_height)
    assert a11_len + b.DOWEL_LENGTH_TOL <= a11_avail - 0.20 + 1e-6, (
        f"Deep-W2 CRIT-1: A11 pin {a11_pin} (+0.5 mm tol) protrudes into solid A05 ({a11_avail - 0.20:.2f} mm room)"
    )
    assert a11_len == 10, f"expected 3 m6 x 10 for capped 7.30 mm A11, got {a11_pin}"

    # L12+L06 spacer dowel must reach >= 2.0 mm into L06 even at -0.5 mm pin tolerance + +0.10 mm spacer tolerance.
    l12_pin = next(f.spec for f in leg.shin().fasteners if "L12 and L06" in f.use)
    l12_spacer = leg.ARM_IN - leg.Y_MOUNT - RS06.geometry.output_height
    l12_outer_grip_wc = l12_pin.length - b.DOWEL_LENGTH_TOL - RS06.geometry.output_pins.depth - (l12_spacer + 0.10)
    assert l12_outer_grip_wc >= 2.0 - 1e-6, (
        f"Deep-W2 CRIT-1: L12+L06 dowel {l12_pin} worst-case grip in L06 is {l12_outer_grip_wc:.2f} mm (< 2.0 mm)"
    )

    # L05+L02 and L05/L16+L06 spacer dowels must also reach >= 2.0 mm into L02/L06 at worst case.
    l05_pin = next(f.spec for f in leg.shin().fasteners if ("L05 and L06" in f.use or "L16 and L06" in f.use))
    l05_spacer = leg.ARM_IN - leg.Y_MOUNT - RS03.geometry.output_height
    l05_outer_grip_wc = l05_pin.length - b.DOWEL_LENGTH_TOL - RS03.geometry.output_pins.depth - (l05_spacer + 0.10)
    assert l05_outer_grip_wc >= 2.0 - 1e-6, (
        f"Deep-W2 CRIT-1: L05+L06 dowel {l05_pin} worst-case grip in L06 is {l05_outer_grip_wc:.2f} mm (< 2.0 mm)"
    )

    # W06+W03/W04/W07 and L13+L14 through-dowels engage 100% of driven plates even at -0.5 mm pin + +0.20 mm spacer tol (OPUS-R12-1).
    w06_pin = next(f.spec for f in wheels.build().fasteners if "W06" in f.use and "dowel" in f.spec)
    assert w06_pin.length == 26
    w06_outer_wc = w06_pin.length - b.DOWEL_LENGTH_TOL - RS00.geometry.output_pins.depth - (wheels.HUB_TOP - RS00.geometry.output_height + wheels.HUB_TOL)
    assert w06_outer_wc >= wheels.STACK - 0.5, f"OPUS-R12-1: W06 through-dowel worst-case engagement {w06_outer_wc:.2f} mm"
    l13_pin = next(f.spec for f in leg.foot().fasteners if "L13" in f.use and "dowel" in f.spec)
    assert l13_pin.length == 16
    l13_thk = leg.FRONT_TAB_X - leg.ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height
    l13_outer_wc = l13_pin.length - b.DOWEL_LENGTH_TOL - RS00.geometry.output_pins.depth - (l13_thk + b.iso_2768_m_tol(l13_thk))
    assert l13_outer_wc >= leg.SOLE_SHEET + 0.5, f"OPUS-R12-1: L13+L14 through-dowel worst-case engagement {l13_outer_wc:.2f} mm"


def test_torso_w4_dfm_and_imu_xml_sync() -> None:
    """W4 MAJOR-2, MAJOR-3, MINOR-1, MINOR-2, MINOR-3, IMPR-1: T05 strap bridge >= 1.2xT (2.50 mm), T07 right M3
    washer has >= 1.0 mm solid land, P04 DIN rail spans 35 mm with 25 mm screw centres on solid webs, T03 clears ISO 4017
    e_max hex corners under full tolerance stack, and assets/tk1.xml <site name='imu'> matches spec.robot.IMU_POS."""
    import math
    import xml.etree.ElementTree as ET

    from cad import torso, waist
    from sim.model import MODEL_XML
    from spec import robot

    # W4 MAJOR-3: T05 strap-slot perimeter bridge >= 1.2 * TRAY_SHEET (2.50 mm).
    t05_bridge = torso.TRAY_HALF_DEPTH - (max(abs(x) for x in torso.COMPUTE_STRAP_X) + torso.COMPUTE_STRAP_LEN / 2.0)
    assert t05_bridge >= 1.2 * torso.TRAY_SHEET - 1e-6, f"W4 MAJOR-3: T05 bridge {t05_bridge:.2f} mm < 1.2*T"

    # W4 MINOR-3: T07 right M3 DIN 125 washer (OD 7.0 mm) clears SuperMini pocket by >= 1.0 mm, and pockets keep >= 1.5 mm wall.
    right_hole_x = max(x for x, _ in torso.IMU_CARRIER_SCREWS)
    pocket_right = torso.BRIDGE_CENTRE[0] + torso.BRIDGE[0] / 2.0 + 0.2
    washer_land = (right_hole_x - b.WASHER_OD["M3"] / 2.0) - pocket_right
    assert washer_land >= 1.0 - 1e-6, f"W4 MINOR-3: T07 right M3 washer land {washer_land:.2f} mm < 1.0 mm"
    bno_pocket_right = torso.IMU_BOARD_CENTRE[0] + torso.IMU_BOARD[0] / 2.0 + 0.3
    bridge_pocket_left = torso.BRIDGE_CENTRE[0] - torso.BRIDGE[0] / 2.0 - 0.2
    assert bridge_pocket_left - bno_pocket_right >= 1.5 - 1e-6

    # W4 MAJOR-2 / Deep-W2 CRIT-3: DIN rail 35 mm with 25 mm screw spacing (both screws on flanking 10 mm solid webs).
    assert torso.FUSE_RAIL_LENGTH == pytest.approx(35.0)
    ys = sorted(y for _, y in torso.FUSE_RAIL_SCREWS)
    assert ys[1] - ys[0] == pytest.approx(25.0)

    # W4 MINOR-2: T03_FLAT_Z clears ISO 4017 M8 e_max = 15.011 mm hex corners even under full tolerance stack.
    assert torso.LIFT_HEAD_GAP >= 1.0 - 1e-6
    t03_gap_nom = (torso.TOP_Z - torso.SHEET - b.WASHER_THICKNESS["M8"] - 5.3) - torso.T03_FLAT_Z
    assert t03_gap_nom >= 1.0 - 1e-6

    # W4 MINOR-1: assets/tk1.xml <site name="imu"> matches spec.robot.IMU_POS == torso.IMU_SITE_MM / 1000.
    root = ET.fromstring(MODEL_XML.read_text())
    imu_site = next(el for el in root.iter("site") if el.attrib.get("name") == "imu")
    xml_pos = tuple(float(v) for v in imu_site.attrib["pos"].split())
    assert xml_pos == pytest.approx(robot.IMU_POS, abs=1e-6)
    assert xml_pos == pytest.approx(tuple(v / 1000.0 for v in torso.IMU_SITE_MM), abs=1e-6)

    # W4 IMPR-1: waist.worst_case_engagement uses NUT_BELOW_MIN = 1.75 mm and NUT_SHANK_MIN = 0.69 mm.
    assert waist.NUT_BELOW_MIN == pytest.approx(1.75) and waist.NUT_BELOW_MAX == pytest.approx(2.25)
    assert waist.NUT_SHANK_MIN == pytest.approx(0.69)
    tip_min, full_engaged = waist.worst_case_engagement(waist.tab_screw(waist.TAB, 4.064, washer=True), 4.064)
    assert math.isfinite(tip_min) and tip_min >= waist.NUT_BELOW_MAX - 1e-6
    assert math.isfinite(full_engaged) and full_engaged >= 2.5 * b.PITCH["M4"] - 1e-6


def test_l08_and_l09_d8_countersink_holdback_is_documented_in_build_guide_and_parts_csv() -> None:
    """OPUS-R4-6: While owner decision D8 leaves L08/L09's eight edge M3 countersinks breaking out by 0.275 mm
    (held as a strict xfail in tests/test_neon_2026_12_hardware_cad.py), docs/build.md order 4 and L08/L09's part
    notes / parts.csv must explicitly hold L08 and L09 back and state D8's options and 2.4 mm foot-tab constraint
    in-repo, matching how P04 (D7) is held back."""
    import csv
    from pathlib import Path

    from cad import export, leg
    from tests import test_neon_2026_12_hardware_cad as hw_cad

    assert hw_cad.BREAKOUT == {"L08", "L09"}, "preserve existing D8 BREAKOUT owner-decision set"
    repo = Path(__file__).resolve().parents[1]
    build_md = (repo / "docs" / "build.md").read_text()
    order4 = " ".join(build_md.split("### Placing order 4")[1].split("\n## ")[0].split())
    assert "L08 and L09 are not ready to cut" in order4, "OPUS-R4-6: order 4 missing L08/L09 D8 holdback"
    assert "D8" in order4 and "0.275 mm" in order4 and "2.4 mm" in order4, (
        "OPUS-R4-6: order 4 must state D8, the 0.275 mm breakout, and the 2.4 mm foot-tab constraint in-repo"
    )
    ankle_parts = {p.id: " ".join(p.notes) for p in leg.ankle().parts}
    with (export.OUT / "parts.csv").open() as handle:
        csv_rows = {row["id"]: row["notes"] for row in csv.DictReader(handle)}
    for pid in sorted(hw_cad.BREAKOUT):
        assert "not ready to cut" in ankle_parts[pid].lower() and "D8" in ankle_parts[pid], (
            f"OPUS-R4-6: live {pid} part notes missing D8 holdback"
        )
        assert "not ready to cut" in csv_rows[pid].lower() and "D8" in csv_rows[pid], (
            f"OPUS-R4-6: parts.csv {pid} missing D8 holdback (rerun cad.export --files)"
        )


def test_fixtures_hoist_sweeps_skip_skip_clash_items_alongside_clash_solid() -> None:
    """CARBON-R5-1 remainder: tools/fixtures.py hoist clearance sweeps must exclude item.skip_clash items
    (matching cad/check.py) while evaluating item.clash_solid (including massless cable keep-outs)."""
    import numpy as np

    from cad import assembly, check, torso
    from cad.lib.part import Component
    from spec.kinematics import link_transforms
    from tools import fixtures

    placed = assembly.placed_items()
    assert any(item.skip_clash for item in placed), "sanity check: robot should contain skip_clash items (SO-101 jaw)"
    fixtures._placed_with_boxes.cache_clear()
    boxes = fixtures._placed_with_boxes()
    assert not any(item.skip_clash for item, _ in boxes), (
        f"CARBON-R5-1: fixtures._placed_with_boxes() failed to skip skip_clash items: "
        f"{[item.label for item, _ in boxes if item.skip_clash]}"
    )

    # Synthetic verification on neck_sweep_clearances: a skip_clash=True item touching an eye nut is ignored,
    # whereas a skip_clash=False item whose clash_solid keep-out touches the eye nut drops the gap to ~0 mm.
    standing_mats = {link: assembly.link_matrix_mm(mat) for link, mat in link_transforms(fixtures.POSES["standing"]).items()}
    robot_top = max(
        item.clash_solid.moved(b.location(standing_mats[item.link])).BoundingBox().zmax for item, _ in boxes
    )
    h = fixtures.heights(robot_top)
    slings = fixtures.sling_solids(h)
    ropes = fixtures.lines(h)
    spreader_targets = [(p.shape, fixtures._box_tuple(p.shape.BoundingBox())) for p in fixtures.hoist(h)]
    chain_targets = [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["chains"]]
    ql_targets = [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["quick_links"]]
    ql_swept_targets = [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["quick_links_swept"]]
    eye_targets = [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["eye_nuts"]]
    rope_targets = [(e, fixtures._box_tuple(e.BoundingBox())) for e in ropes["rope"]]

    # Place a small box inside the solid DIN 582 eye-nut collar (z0..z0+10 mm, Ø20 mm), mapped into the head frame.
    eye_world = np.array([torso.LIFT_HOLE[0], torso.LIFT_HOLE[1], torso.TOP_Z + torso.TOP_SHEET + 5.0, 1.0])
    head_mat = assembly.link_matrix_mm(link_transforms(check.default_pose())["head"])
    eye_in_head = (np.linalg.inv(head_mat) @ eye_world)[:3]
    probe = b.box(
        (float(eye_in_head[0]) - 2.0, float(eye_in_head[1]) - 2.0, float(eye_in_head[2]) - 2.0),
        (float(eye_in_head[0]) + 2.0, float(eye_in_head[1]) + 2.0, float(eye_in_head[2]) + 2.0),
    )
    benign = b.box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    def _corners(shape) -> np.ndarray:
        bb = shape.BoundingBox()
        return np.array(
            [[x, y, z] for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)],
            dtype=float,
        ).T

    benign_item = assembly.Placed("synthetic_benign (head)", "head", benign, benign, benign, 0.0, "head", None)
    benign_entry = (benign_item, _corners(benign))

    skipped_comp = Component("synthetic_skip", "synthetic skip", "head", 0.0, benign, keepout=probe, sided=False, skip_clash=True)
    skipped_item = assembly.Placed("synthetic_skip (head)", "head", benign, skipped_comp.clash_solid, benign, 0.0, "head", None, skipped_comp)
    rows_skipped = fixtures.neck_sweep_clearances(
        spreader_targets,
        chain_targets,
        ql_targets,
        ql_swept_targets,
        eye_targets,
        rope_targets,
        (benign_entry, (skipped_item, _corners(skipped_item.clash_solid))),
    )
    eye_skipped = next(r for r in rows_skipped if "eye nuts" in r.what)
    assert eye_skipped.ok and eye_skipped.gap >= 50.0, (
        f"CARBON-R5-1: neck_sweep_clearances did not ignore skip_clash=True item: {eye_skipped}"
    )

    active_comp = Component("synthetic_keepout", "synthetic keepout", "head", 0.0, benign, keepout=probe, sided=False, skip_clash=False)
    active_item = assembly.Placed("synthetic_keepout (head)", "head", benign, active_comp.clash_solid, benign, 0.0, "head", None, active_comp)
    rows_active = fixtures.neck_sweep_clearances(
        spreader_targets,
        chain_targets,
        ql_targets,
        ql_swept_targets,
        eye_targets,
        rope_targets,
        (benign_entry, (active_item, _corners(active_item.clash_solid))),
    )
    eye_active = next(r for r in rows_active if "eye nuts" in r.what)
    assert not eye_active.ok and eye_active.gap < 1.0, (
        f"CARBON-R5-1: neck_sweep_clearances ignored clash_solid keepout: {eye_active}"
    )


# --- Round 7 regression tests: NEON-R6-1..5 & CARBON-R6-1..2 ---


def test_non_dxf_parts_have_no_sheet_spec_or_dxf_face_countersink_labels() -> None:
    """CARBON-R6-2: 3D CNC parts (L06, L07, L10, L11, etc.) do not export DXFs and must not carry dead part.sheet
    metadata, sheet thickness_mm, or DXF-frame 'top face'/'bottom face' countersink labels in parts.csv or PDFs."""
    import csv

    import pymupdf

    from cad import export

    with (export.OUT / "parts.csv").open() as handle:
        csv_rows = {row["id"]: row for row in csv.DictReader(handle)}

    for part, _ in export._unique_parts():
        if export._exports_dxf(part):
            continue
        assert part.sheet is None, f"CARBON-R6-2: non-DXF part {part.id} ({part.process}) still defines dead part.sheet"
        row = csv_rows[part.id]
        assert row["thickness_mm"] == "", f"CARBON-R6-2: non-DXF part {part.id} emitted thickness_mm={row['thickness_mm']!r}"
        assert "top face" not in row["countersinks"] and "bottom face" not in row["countersinks"], (
            f"CARBON-R6-2: non-DXF part {part.id} emitted DXF face label in parts.csv: {row['countersinks']!r}"
        )
        pdf_path = export.OUT / "drawings" / f"{part.id}.pdf"
        if pdf_path.exists():
            text = "\n".join(page.get_text() for page in pymupdf.open(str(pdf_path)))
            feature_table = text.split("MANUFACTURING & BENCH-REAMING NOTES")[0]
            assert "top face" not in feature_table and "bottom face" not in feature_table, (
                f"CARBON-R6-2: non-DXF CNC drawing {part.id}.pdf feature table still carries DXF face label"
            )
            assert "deep, top face" not in text and "deep, bottom face" not in text, (
                f"CARBON-R6-2: non-DXF CNC drawing {part.id}.pdf still carries DXF countersink face label"
            )


def test_multi_part_output_screw_stacks_enforce_stack_tol_and_washer_tol() -> None:
    """NEON-R6-2: multi-part output_screw() stacks (W03+W04+W07+W06 -> RS00, L02+L05 -> RS03, L06+L05 -> RS03,
    L06+L12 -> RS06, L14+L13 -> RS00) must account for part stack tolerances plus DIN 125 washer tolerance so
    worst-case reach stays <= depth - MIN_BOTTOM_GAP with >= 2.5 full pitches past the 2P screw point chamfer."""
    from cad import leg, wheels
    from spec.actuators import RS00, RS03, RS06

    # OPUS-R9-4: pin WASHER_TOL to ISO 7089 / DIN 125-A thickness tolerances.
    assert b.WASHER_TOL == {"M2": 0.05, "M3": 0.05, "M4": 0.10, "M5": 0.10, "M6": 0.20, "M8": 0.20}

    # screw_fit must include WASHER_TOL[thread] automatically whenever it chooses washer=True.
    # For M4 (ISO 7089 washer 0.8 ± 0.10), grip=5.95, depth=6.0, stack_tol=0.15:
    # washer M4x12 eng = 12 - 6.75 = 5.25 -> 5.25 + 0.35 + 0.15 = 5.75 <= 5.80 WITHOUT washer_tol (and 5.80 at stale
    # ±0.05), but WITH ISO 7089 WASHER_TOL["M4"] (+0.10) = 5.85 > 5.80, so screw_fit must reject M4x12 and pick bare M4x10!
    length_edge, has_washer = b.screw_fit("M4", 5.95, 6.0, washer_allowed=True, stack_tol=0.15)
    assert length_edge == 10 and not has_washer, (
        f"NEON-R6-2/OPUS-R9-4: screw_fit ignored ISO 7089 WASHER_TOL['M4'] at boundary: got M4x{length_edge}, washer={has_washer}"
    )

    wheel_spec = next(f.spec for f in wheels.build().fasteners if f.use == "wheel discs and W06 to the RS00 outputs")
    assert hasattr(wheels, "WHEEL_STACK_TOL") and wheels.WHEEL_STACK_TOL >= 2 * 0.127 + 0.3048 + 0.20 - 1e-6
    assert wheel_spec.washers == 1 and wheel_spec.size == "M3x25" and "sorted to 25.0 mm or longer" in wheel_spec
    w_grip = wheels.OUTER - RS00.geometry.output_height + wheel_spec.washers * b.WASHER_THICKNESS["M3"]
    w_tol = wheels.WHEEL_STACK_TOL + wheel_spec.washers * b.WASHER_TOL["M3"]
    w_eng = wheel_spec.length - w_grip
    assert w_eng + b.length_tolerance(wheel_spec.length) + w_tol <= RS00.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP + 1e-6
    assert (w_eng - w_tol) - b.POINT_PITCHES * b.PITCH["M3"] >= 2.5 * b.PITCH["M3"] - 1e-6

    assert hasattr(leg, "CNC_PAIR_TOL") and leg.CNC_PAIR_TOL >= 0.20 - 1e-6
    pitch_stack = leg.ARM_OUT - leg.Y_MOUNT - RS03.geometry.output_height
    hip_pitch_spec = next(f.spec for f in leg.hip_roll_link().fasteners if f.use == "L02 drive arm to hip pitch output")
    knee_spec = next(f.spec for f in leg.shin().fasteners if f.use == "L06 to knee output")
    for label, spec in (("hip pitch L02+L05", hip_pitch_spec), ("knee L06+L05", knee_spec)):
        assert spec.washers == 1 and spec.size == "M4x12", f"NEON-R6-2: {label} should seat M4x12 on DIN 125 washer, got {spec}"
        grip = pitch_stack + spec.washers * b.WASHER_THICKNESS["M4"]
        tol = leg.CNC_PAIR_TOL + spec.washers * b.WASHER_TOL["M4"]
        eng = spec.length - grip
        assert eng + b.length_tolerance(spec.length) + tol <= RS03.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP + 1e-6, (
            f"NEON-R6-2: {label} exceeds RS03 MIN_BOTTOM_GAP under ISO 2768-m pair tol + washer tol"
        )
        assert (eng - b.length_tolerance(spec.length) - tol) - b.POINT_PITCHES * b.PITCH["M4"] >= 2.5 * b.PITCH["M4"] - 1e-6

    ankle_spec = next(f.spec for f in leg.shin().fasteners if f.use == "L06 to ankle pitch output")
    a_stack = leg.ARM_OUT - leg.Y_MOUNT - RS06.geometry.output_height + ankle_spec.washers * b.WASHER_THICKNESS["M4"]
    a_tol = leg.CNC_PAIR_TOL + ankle_spec.washers * b.WASHER_TOL["M4"]
    a_eng = ankle_spec.length - a_stack
    assert a_eng + b.length_tolerance(ankle_spec.length) + a_tol <= RS06.geometry.output_bolts.depth - b.MIN_BOTTOM_GAP + 1e-6
    assert (a_eng - b.length_tolerance(ankle_spec.length) - a_tol) - b.POINT_PITCHES * b.PITCH["M4"] >= 2.5 * b.PITCH["M4"] - 1e-6

    # OPUS-R7-3: also verify the 5th multi-part output_screw() stack (L14+L13 -> RS00 ankle roll).
    foot_spec = next(f.spec for f in leg.foot().fasteners if f.use == "L14 front tab to ankle roll output")
    assert foot_spec.size == "M3x14" and foot_spec.washers == 0, f"OPUS-R7-3: unexpected L14+L13 screw spec {foot_spec}"
    f_stack = (
        leg.FRONT_TAB_X
        + leg.SOLE_SHEET
        - leg.ROLL_MOUNT_X_ANKLE
        - RS00.geometry.output_height
        + foot_spec.washers * b.WASHER_THICKNESS["M3"]
    )
    l13_thk = leg.FRONT_TAB_X - leg.ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height
    f_tol = leg.TAB_UNDER + b.iso_2768_m_tol(l13_thk) + foot_spec.washers * b.WASHER_TOL["M3"]
    f_eng = foot_spec.length - f_stack
    assert f_eng + b.length_tolerance(foot_spec.length) + f_tol <= RS00.geometry.output_bolts.least_depth - b.MIN_BOTTOM_GAP + 1e-6
    assert (f_eng - b.length_tolerance(foot_spec.length) - f_tol) - b.POINT_PITCHES * b.PITCH["M3"] >= 2.5 * b.PITCH["M3"] - 1e-6


def test_renders_job_sources_cover_waist_kinematics_actuators_and_build() -> None:
    """NEON-R6-3: tools/renders.py:_JOB_SOURCES must track cad/lib/build.py, spec/actuators.py, spec/kinematics.py on
    every job, cad/waist.py on robot/robot_step/fixtures/torso/leg, and cover direct geometry/kinematics imports of
    each job's subassembly builder modules."""
    import ast
    from pathlib import Path

    from tools import renders

    repo = Path(__file__).resolve().parents[1]
    required_common = {
        "cad/assembly.py",
        "cad/c3.py",
        "cad/lib/build.py",
        "cad/lib/hardware.py",
        "cad/lib/part.py",
        "cad/lib/render.py",
        "cad/lib/vendor.py",
        "spec/actuators.py",
        "spec/kinematics.py",
        "spec/robot.py",
    }
    for job, sources in renders._JOB_SOURCES.items():
        src_set = set(sources)
        missing_common = required_common - src_set
        assert not missing_common, f"NEON-R6-3: renders._JOB_SOURCES[{job!r}] missing common sources {sorted(missing_common)}"

    for job in ("robot", "robot_step", "fixtures", "torso", "leg"):
        assert "cad/waist.py" in renders._JOB_SOURCES[job], f"NEON-R6-3: renders._JOB_SOURCES[{job!r}] missing cad/waist.py"

    # AST + dynamic assembly check: every builder module emitting any Part or Component onto a job's links,
    # plus every direct geometry/kinematics import of those builders (including cad/lib/sheet.py), is tracked
    # (NEON-R6-3, NEON-R7-1, CARBON-R7-4).
    from cad import arm, head, leg, phone, torso

    ignored_non_render = {
        "cad/lib/fastener_mass.py",
        "cad/check.py",
        "cad/bench.py",
        "cad/stand.py",
        "cad/wheels.py",
        "tools/bom.py",
        "tools/renders.py",
    }

    def _module_links(asm, prefix: str = "") -> set[str]:
        links: set[str] = set()
        for item in (*asm.parts, *asm.components):
            link = item.link
            if item.sided and link != "base":
                links.add(f"left_{link}")
                links.add(f"right_{link}")
            else:
                links.add(f"{prefix}{link}" if prefix and link != "base" else link)
        return links

    builder_links: dict[str, set[str]] = {
        "cad/torso.py": _module_links(torso.build()),
        "cad/leg.py": _module_links(leg.build()),
        "cad/arm.py": _module_links(arm.build()),
        "cad/head.py": _module_links(head.build()),
        "cad/phone.py": {phone.phone().link},
    }
    job_links: dict[str, set[str] | None] = {name: links for name, links, *_ in renders.jobs()}
    job_links["fixtures"] = None

    job_builders: dict[str, set[str]] = {}
    for job, links in job_links.items():
        active: set[str] = set()
        for rel, mod_links in builder_links.items():
            if links is None or (mod_links & links):
                active.add(rel)
        if links is None:
            active.update({"cad/assembly.py", "cad/waist.py"})
        if job == "fixtures":
            active.add("tools/fixtures.py")
        job_builders[job] = active

    assert "cad/head.py" in job_builders["torso"], "NEON-R7-1: cad/head.py places neck pan servo on link='base'"
    assert "cad/head.py" in renders._JOB_SOURCES["torso"], (
        "NEON-R7-1: tools/renders.py:_JOB_SOURCES['torso'] omits cad/head.py"
    )
    for sheet_job in ("robot", "robot_step", "fixtures", "torso", "arm", "leg"):
        assert "cad/lib/sheet.py" in renders._JOB_SOURCES[sheet_job], (
            f"CARBON-R7-4: tools/renders.py:_JOB_SOURCES[{sheet_job!r}] omits cad/lib/sheet.py"
        )

    def _local_imports(rel: str) -> set[str]:
        tree = ast.parse((repo / rel).read_text())
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    p = Path(*alias.name.split(".")).with_suffix(".py")
                    if (repo / p).exists():
                        found.add(p.as_posix())
            elif isinstance(node, ast.ImportFrom) and node.module:
                base = node.module.split(".")
                for alias in node.names:
                    p = Path(*base, alias.name).with_suffix(".py")
                    if (repo / p).exists():
                        found.add(p.as_posix())
                p = Path(*base).with_suffix(".py")
                if (repo / p).exists():
                    found.add(p.as_posix())
        return found

    for job, sources in renders._JOB_SOURCES.items():
        src_set = set(sources)
        direct: set[str] = set(job_builders[job]) - {"tools/fixtures.py"}
        for rel in job_builders[job]:
            direct |= {
                m
                for m in _local_imports(rel)
                if m.startswith(("cad/", "spec/")) and m not in ignored_non_render
            }
        missing = sorted(direct - src_set)
        assert not missing, f"NEON-R6-3/R7-1/CARBON-R7-4: renders._JOB_SOURCES[{job!r}] omits {missing}"


def test_unhanded_cnc_drawing_pdf_uses_part_frame_header_not_l_frame() -> None:
    """NEON-R6-4: Unhanded CNC 2D tolerance drawings (part.sided=False, e.g. X12.pdf) must label their coordinate
    column 'Location in part frame (mm)' instead of 'Location in _L frame (mm)', while handed drawings keep '_L frame'."""
    import pymupdf

    from cad import export

    checked_unhanded: list[str] = []
    checked_handed: list[str] = []
    for part, _ in export._unique_parts():
        pdf_path = export.OUT / "drawings" / f"{part.id}.pdf"
        if not pdf_path.exists():
            continue
        text = "\n".join(page.get_text() for page in pymupdf.open(str(pdf_path)))
        if part.sided:
            checked_handed.append(part.id)
            assert "Location in _L frame (mm)" in text, f"NEON-R6-4: handed {part.id}.pdf missing '_L frame' header"
        else:
            checked_unhanded.append(part.id)
            assert "Location in part frame (mm)" in text, (
                f"NEON-R6-4: unhanded {part.id}.pdf missing 'Location in part frame (mm)' header"
            )
            assert "_L frame" not in text, f"NEON-R6-4: unhanded {part.id}.pdf still references non-existent '_L frame'"

    assert "X12" in checked_unhanded, f"expected X12 among unhanded CNC PDFs, got {checked_unhanded}"
    assert len(checked_handed) >= 10, f"expected >= 10 handed CNC PDFs, got {checked_handed}"


def test_waist_tab_screw_docstring_matches_live_p02_engagement() -> None:
    """OPUS-R6-2 & OPUS-R9-4: cad/waist.py:tab_screw docstring must report the live P02 worst-case full-thread engagement
    (3.49 P / 2.44 mm, capped at A_min + T_min, +0.98 mm tip past T_max), never the stale pre-R6 3.79 P figure."""
    import re

    from cad import torso, waist

    doc = waist.tab_screw.__doc__ or ""
    assert "3.79" not in doc, f"OPUS-R6-2: stale 3.79 P figure remains in waist.tab_screw.__doc__: {doc}"
    p_match = re.search(r"(\d+\.\d+)\s*P", doc)
    mm_match = re.search(r"\((\d+\.\d+)\s*mm\)\s*worst-case", doc)
    tip_match = re.search(r"\+(\d+\.\d+)\s*mm\s+tip\s+past\s+T_max", doc)
    assert p_match and mm_match and tip_match, f"OPUS-R6-2: docstring missing engagement figures: {doc}"

    plate = torso.PELVIS_Z1 - torso.PELVIS_Z0
    screw = waist.tab_screw(waist.TAB, plate, washer=True)
    tip_min, full_engaged = waist.worst_case_engagement(screw, plate)
    assert float(p_match.group(1)) == pytest.approx(round(full_engaged / b.PITCH["M4"], 2))
    assert float(mm_match.group(1)) == pytest.approx(round(full_engaged, 2))
    assert float(tip_match.group(1)) == pytest.approx(round(tip_min - waist.NUT_BELOW_MAX, 2))


def test_neck_sweep_clearances_use_dense_uniform_pan_grid_and_honest_wording() -> None:
    """OPUS-R6-3: tools/fixtures.py must span the full neck_pan servo range with a uniform coarse pan grid
    (step <= 0.05 rad) plus 0.01 rad local pan refinement, use honest 'sampled grid minimum' wording in both code
    and docs/fixtures.md, and leave no local +/-0.05 rad (0.01 rad step) pan point > 0.05 mm below any published row."""
    import re

    from cad import assembly, check
    from spec.kinematics import link_transforms
    from spec.robot import SERVO_JOINTS
    from tools import fixtures

    pan_lo, pan_hi = next((s.lower, s.upper) for s in SERVO_JOINTS if s.name == "neck_pan")
    pans = fixtures.NECK_SWEEP_PANS
    assert pans[0] == pytest.approx(pan_lo) and pans[-1] == pytest.approx(pan_hi)
    gaps = [round(b_val - a_val, 6) for a_val, b_val in zip(pans[:-1], pans[1:], strict=True)]
    assert max(gaps) <= 0.05 + 1e-6, f"OPUS-R6-3: NECK_SWEEP_PANS has gap {max(gaps):.4f} rad > 0.05 rad"

    fn_doc = (fixtures.neck_sweep_clearances.__doc__ or "").lower()
    md_text = fixtures.DOC.read_text()
    assert "true worst-case minimum" not in fn_doc and "true worst-case minimum" not in md_text.lower()
    assert "sampled grid minimum" in fn_doc and "sampled grid minimum" in md_text.lower()

    row_re = re.compile(
        r"^\|\s*(?P<what>[^|]+?)\s*\|\s*neck sweep min \(pan (?P<pan>[+-]?\d+\.\d+), tilt (?P<tilt>[+-]?\d+\.\d+)\)\s*\|"
        r"\s*(?P<gap>[\d,.]+)\s*mm\s*\|\s*(?P<need>[\d,.]+)\s*mm\s*\|\s*(?P<ok>yes|NO)\s*\|$"
    )
    published: dict[str, tuple[float, float, float]] = {}
    for line in md_text.splitlines():
        m = row_re.match(line)
        if m:
            assert m.group("ok") == "yes", f"failing neck sweep row in docs/fixtures.md: {line}"
            published[m.group("what")] = (
                float(m.group("pan")),
                float(m.group("tilt")),
                float(m.group("gap").replace(",", "")),
            )
    assert len(published) == 7, f"expected 7 neck sweep rows in docs/fixtures.md (including raised rope), got {sorted(published)}"

    tilt_lo, tilt_hi = next((s.lower, s.upper) for s in SERVO_JOINTS if s.name == "neck_tilt")
    tilts = fixtures.NECK_SWEEP_TILTS
    assert tilts[0] == pytest.approx(tilt_lo) and tilts[-1] == pytest.approx(tilt_hi)
    tilt_gaps = [round(b_val - a_val, 6) for a_val, b_val in zip(tilts[:-1], tilts[1:], strict=True)]
    assert max(tilt_gaps) <= 0.10 + 1e-6, f"CARBON-R7-2: NECK_SWEEP_TILTS has gap {max(tilt_gaps):.4f} rad > 0.10 rad"

    boxes = fixtures._placed_with_boxes()
    base_pose = check.default_pose()
    standing_mats = {link: assembly.link_matrix_mm(mat) for link, mat in link_transforms(base_pose).items()}
    robot_top = max(
        item.clash_solid.moved(b.location(standing_mats[item.link])).BoundingBox().zmax for item, _ in boxes
    )
    h = fixtures.heights(robot_top)
    slings = fixtures.sling_solids(h)
    rope_floor = [(s, fixtures._box_tuple(s.BoundingBox())) for s in fixtures.rope_solids(h, 0.0)]
    rope_raised = [(s, fixtures._box_tuple(s.BoundingBox())) for s in fixtures.rope_solids(h, fixtures.TRAVEL)]
    targets_by_what = {
        "Robot to the spreader bar": (
            [(p.shape, fixtures._box_tuple(p.shape.BoundingBox())) for p in fixtures.hoist(h)],
            0.0,
        ),
        "Robot to the 3/16 in. sling chains (r=10 mm)": (
            [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["chains"]],
            0.0,
        ),
        "Robot to the 5/16 in. quick links (natural plane)": (
            [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["quick_links"]],
            0.0,
        ),
        "Robot to the 5/16 in. quick links (swept r=14.5 mm)": (
            [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["quick_links_swept"]],
            0.0,
        ),
        "Head and arms to the DIN 582 eye nuts": (
            [(s, fixtures._box_tuple(s.BoundingBox())) for s in slings["eye_nuts"]],
            0.0,
        ),
        "Robot to the hoist rope (r=4.76 mm)": (rope_floor, 0.0),
        "Robot to the hoist rope (r=4.76 mm), raised": (rope_raised, fixtures.TRAVEL),
    }
    head_items = [(item, corners) for item, corners in boxes if not item.skip_clash and item.link in ("neck", "head")]

    live_at_pub: dict[str, float] = {}
    for what, (p0, t0, pub_gap) in published.items():
        tlist, z_shift = targets_by_what[what]
        local_min = float("inf")
        for k in range(-5, 6):
            p = round(max(pan_lo, min(pan_hi, p0 + k * 0.01)), 4)
            mats = {
                link: assembly.link_matrix_mm(mat)
                for link, mat in link_transforms(base_pose | {"neck_pan": p, "neck_tilt": t0}).items()
                if link in ("neck", "head")
            }
            locs = {link: b.location(mat) for link, mat in mats.items()}
            parts = [
                (item.clash_solid.moved(locs[item.link]), fixtures._world_box(corners, mats[item.link]))
                for item, corners in head_items
            ]
            d = fixtures._min_distance(parts, tlist, z_shift)
            if k == 0:
                live_at_pub[what] = d
            local_min = min(local_min, d)
        assert pub_gap - local_min <= 0.05 + 1e-6, (
            f"OPUS-R6-3: {what} published {pub_gap:.1f} mm at ({p0:+.2f}, {t0:+.2f}), "
            f"but +/-0.05 rad local search found {local_min:.3f} mm (overstated by {pub_gap - local_min:.3f} mm)"
        )

    assert round(live_at_pub["Robot to the 3/16 in. sling chains (r=10 mm)"], 2) <= 12.88
    assert live_at_pub["Robot to the 5/16 in. quick links (swept r=14.5 mm)"] <= 4.75


def test_r7_worst_case_short_engagement_flat_head_bottom_gap_and_output_strip_margins() -> None:
    """CARBON-R7-1, CARBON-R7-3, NEON-R7-4:
    1. screw_fit() enforces >= 2.5 P worst-case short full-thread engagement past ISO 4753's 2P chamfer.
    2. flat_head() defaults plate_tol to ISO 2768-m (0.10 mm) and enforces MIN_BOTTOM_GAP = 0.20 mm.
    3. A01+A10 (ISO 2768-m pair + countersink), A05+A11, X02+X10->RS06, X14+X15->RS03, X14+X16+X11->RS02 all pass
       bottoming (>= 0.20 mm) and worst-case full-thread engagement (>= 2.5 P) under real manufacturing tolerances.
    4. Every actuator output joint across assembly.everything().fasteners stays within conservative 6061-T6 thread
       strip load at its documented docs/build.md torque (<= 0.50x strip on bench/EL05/X12, <= 0.70x strip on robot)."""
    import inspect
    import math
    from pathlib import Path

    from cad import arm, bench
    from spec.actuators import RS00, RS02, RS03, RS06

    # 1. screw_fit rejects < 2.5 P worst-case full thread unless sort_length=True lifts it above 2.5 P.
    with pytest.raises(ValueError):
        b.screw_fit("M4", 15.875, 6.0, washer_allowed=False, stack_tol=0.381 + 0.3048)
    sorted_len, sorted_w = b.screw_fit("M4", 15.875, 6.0, washer_allowed=False, stack_tol=0.381 + 0.3048, sort_length=True)
    assert sorted_len == 20 and not sorted_w

    # 2. flat_head defaults plate_tol to ISO_2768_M_TOL (0.10 mm) and enforces MIN_BOTTOM_GAP (0.20 mm).
    assert hasattr(b, "ISO_2768_M_TOL") and b.ISO_2768_M_TOL == pytest.approx(0.10)
    assert inspect.signature(b.flat_head).parameters["plate_tol"].default == pytest.approx(b.ISO_2768_M_TOL)
    # At grip=10.5248, depth=7.0, plate_tol=0.20: M4x16 reaches 6.8602 > 6.80 (must reject M4x16!).
    with pytest.raises(ValueError):
        b.flat_head("M4", 10.5248, 7.0, plate_tol=0.20)

    # 3. Real-tolerance audit of A01+A10, A05+A11, and all bench/robot actuator output stacks.
    a01_stack = (arm.SIDE_Y1 - arm.PITCH_MOUNT_Y) - RS02.geometry.output_height
    a01_spec = next(f.spec for f in arm.shoulder_pitch_link().fasteners if f.use == "A01 to shoulder pitch output, no dowels")
    assert a01_spec.size == "M4x16"
    a01_reach_iso_csk = b.flat_head_reach("M4", a01_spec.length, a01_stack, None, plate_tol=3 * b.ISO_2768_M_TOL)
    assert a01_reach_iso_csk <= RS02.geometry.output_bolts.depth - b.MIN_BOTTOM_GAP + 1e-6, (
        f"CARBON-R7-3: A01+A10 reach {a01_reach_iso_csk:.3f} mm violates MIN_BOTTOM_GAP on 7.0 mm RS02 thread"
    )

    a05_stack = (arm.FOREARM_Y0 + arm.FOREARM_SHEET - arm.ELBOW_MOUNT_Y) - RS00.geometry.output_height
    a05_spec = next(f.spec for f in arm.forearm().fasteners if f.use == "A05 to elbow output")
    assert a05_spec == b.output_screw(RS00, a05_stack, stack_tol=arm.ELBOW_STACK_TOL)

    # Check EVERY actuator output joint across robot, wheels, and bench via a live b.output_screw() wrap-and-census
    # (OPUS-R11-2: no hand-duplicated torque table) plus undowelled flat-head A01+A10->RS02 under per-head-type VDI
    # 2230 nut factors (socket K=0.14..0.20, countersunk K_csk=0.175..0.28; OPUS-R10-2, NEON-R11-1, OPUS-R11-1).
    from cad import assembly
    from spec.actuators import ACTUATORS
    from spec.robot import ARM_TORQUE_LIMIT

    assert hasattr(bench, "LEVER_STACK_TOL") and bench.LEVER_STACK_TOL >= 0.381 + 0.3048 - 1e-6
    assert (
        hasattr(bench, "BENCH_OUTPUT_TORQUE")
        and hasattr(bench, "BENCH_RS06_OUTPUT_TORQUE")
        and hasattr(bench, "BENCH_LEVER_TORQUE")
        and hasattr(b, "RS_M4_OUTPUT_TORQUE")
        and hasattr(b, "A01_OUTPUT_TORQUE")
        and hasattr(b, "RS00_OUTPUT_TORQUE")
        and set(b.OUTPUT_TORQUE_DEFAULTS) == set(ACTUATORS)
        and b.NUT_FACTOR_STRIP_SOCKET < b.NUT_FACTOR_STRIP_COUNTERSUNK < b.NUT_FACTOR_CLAMP_SOCKET < b.NUT_FACTOR_CLAMP_COUNTERSUNK
    )
    build_md = " ".join((Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text().split())
    assert f"M3 into RS00 outputs {b.RS00_OUTPUT_TORQUE:g} N·m" in build_md
    assert f"M4 into robot RS outputs {b.RS_M4_OUTPUT_TORQUE:g} N·m" in build_md
    assert f"M4 flat heads into undowelled A01 shoulder pitch output {b.A01_OUTPUT_TORQUE:g} N·m" in build_md
    assert f"M4 into bench-fixture RS03 and RS02 X02 outputs {bench.BENCH_OUTPUT_TORQUE:g} N·m" in build_md
    assert f"RS06 X02+X10 output {bench.BENCH_RS06_OUTPUT_TORQUE:g} N·m" in build_md
    assert f"C4a proof-load lever X14+X15/X16 outputs {bench.BENCH_LEVER_TORQUE:g} N·m" in build_md

    # OPUS-R11-2: wrap b.output_screw() directly across assembly.everything() so zero RS/EL05 call site can escape.
    captured_outputs: list[tuple[str, int, object, float, float, float, float, bool, b.FastenerSpec]] = []
    orig_output_screw = b.output_screw

    def wrap_output_screw(actuator, stack, *args, **kwargs):
        spec = orig_output_screw(actuator, stack, *args, **kwargs)
        frame = inspect.stack()[1]
        fname = Path(frame.filename).name
        default_tq, default_ratio = b.OUTPUT_TORQUE_DEFAULTS[actuator.model]
        tq = default_tq if kwargs.get("torque_nm") is None else float(kwargs["torque_nm"])
        ratio = default_ratio if kwargs.get("max_strip_ratio") is None else float(kwargs["max_strip_ratio"])
        stol = float(kwargs.get("stack_tol", 0.0))
        if actuator.model == "EL05":
            stol = max(b.STACK_TOLERANCE, stol)
        is_sorted = actuator.model == "EL05" or bool(kwargs.get("sort_length", False))
        captured_outputs.append((fname, frame.lineno, actuator, float(stack), stol, tq, ratio, is_sorted, spec))
        return spec

    b.output_screw = wrap_output_screw
    assembly.robot.cache_clear()
    assembly.fixtures.cache_clear()
    assembly.lower_modules.cache_clear()
    try:
        assembly.everything()
    finally:
        b.output_screw = orig_output_screw

    unique_outputs = []
    seen_out: set[tuple[object, ...]] = set()
    for rec in captured_outputs:
        key = (rec[0], rec[1], rec[2].model, round(rec[3], 4), round(rec[4], 4), rec[5], rec[6], str(rec[8]))
        if key not in seen_out:
            seen_out.add(key)
            unique_outputs.append(rec)
    assert len(unique_outputs) >= 20, f"OPUS-R11-2: expected >= 20 unique output_screw sites, got {len(unique_outputs)}"

    for fname, lineno, act, bare, rtol, torque_nm, max_ratio, is_sorted, spec in unique_outputs:
        assert isinstance(spec, b.FastenerSpec) and spec.kind == "screw", (
            f"OPUS-R10-3: {fname}:{lineno} audited non-screw {spec!r}"
        )
        is_bench = fname == "bench.py"
        if is_bench:
            assert max_ratio <= 0.50 + 1e-6, f"OPUS-R11-2: bench site {fname}:{lineno} must enforce <= 0.50x strip"
        else:
            default_tq, default_ratio = b.OUTPUT_TORQUE_DEFAULTS[act.model]
            assert torque_nm == pytest.approx(default_tq) and max_ratio == pytest.approx(default_ratio)
        th = act.geometry.output_bolts.thread
        d = b.thread_diameter(th)
        p = b.PITCH[th]
        L = int(spec.length)
        w = spec.washers
        tot_g = bare + w * b.WASHER_THICKNESS[th]
        tot_t = rtol + w * b.WASHER_TOL[th]
        short_tol = 0.0 if is_sorted else b.length_tolerance(L)
        min_full = (L - short_tol) - (tot_g + tot_t) - b.POINT_PITCHES * p
        min_p = (0.5 / p) if act.model == "EL05" else b.DEFAULT_MIN_FULL_PITCHES
        assert min_full >= min_p * p - 1e-6, (
            f"CARBON-R7-1: {fname}:{lineno} {act.model} ({spec}) worst-case full thread {min_full:.2f} mm < {min_p:.2f}P"
        )
        k_strip = b.nut_factor("socket", "strip")
        preload = torque_nm / (k_strip * d / 1000.0)
        strip = 0.6 * math.pi * d * min_full * b.AL_THREAD_SHEAR_MPA
        assert preload <= max_ratio * strip + 1e-6, (
            f"OPUS-R11-2: {fname}:{lineno} {act.model} ({spec}) @ {torque_nm} N·m (K_strip={k_strip}) preloads "
            f"{preload:.0f} N > {max_ratio:.2f}x strip ({strip:.0f} N)"
        )

    # NEON-R11-1 & OPUS-R11-1: undowelled ISO 10642 flat-head A01+A10 -> RS02 audited with conical K_csk = 0.175..0.28.
    a01_d = b.thread_diameter("M4")
    a01_p = b.PITCH["M4"]
    a01_min_full = (a01_spec.length - b.length_tolerance(a01_spec.length)) - (a01_stack + arm.A01_A10_TOL) - b.POINT_PITCHES * a01_p
    a01_strip = 0.6 * math.pi * a01_d * a01_min_full * b.AL_THREAD_SHEAR_MPA
    a01_preload_strip = b.A01_OUTPUT_TORQUE / (b.nut_factor("countersunk", "strip") * a01_d / 1000.0)
    assert a01_preload_strip <= 0.70 * a01_strip + 1e-6, (
        f"NEON-R11-1: A01 @ {b.A01_OUTPUT_TORQUE} N·m preloads {a01_preload_strip:.0f} N > 0.70x strip ({a01_strip:.0f} N)"
    )
    a01_part = next(p for p in arm.shoulder_pitch_link().parts if p.id == "A01")
    assert any(f"{b.A01_OUTPUT_TORQUE:g} N·m" in n for n in a01_part.notes), a01_part.notes

    # Clamp-side verification by head type (socket K_CLAMP=0.20, countersunk K_CLAMP_COUNTERSUNK=0.28, faying mu=0.15):
    def _clamp(torque_nm: float, thread: str, head: str = "socket") -> float:
        return torque_nm / (b.nut_factor(head, "clamp") * b.thread_diameter(thread) / 1000.0)

    def _fric(torque_nm: float, bolts, head: str = "socket") -> float:
        return len(bolts.points()) * 0.15 * _clamp(torque_nm, bolts.thread, head) * (bolts.pcd / 2000.0)

    a01_fric = _fric(b.A01_OUTPUT_TORQUE, RS02.geometry.output_bolts, head="countersunk")
    assert a01_fric > RS02.peak_torque, (
        f"NEON-R11-1/OPUS-R11-1: A01 dry-cone friction {a01_fric:.2f} N·m <= RS02 peak {RS02.peak_torque} N·m"
    )
    assert a01_fric >= 1.5 * ARM_TORQUE_LIMIT["RS02"], (
        f"OPUS-R11-1: A01 dry-cone friction {a01_fric:.2f} N·m < 1.5x ARM_TORQUE_LIMIT['RS02'] ({1.5 * ARM_TORQUE_LIMIT['RS02']} N·m)"
    )
    # OPUS-R12-1: undowelled RS00 elbow output (A05) friction must exceed ARM_TORQUE_LIMIT['RS00'] (7.0 N·m);
    # the full generic undowelled-output >= max(j.torque_limit) census runs in test_r13_undowelled_actuator_outputs_hold_joint_torque_limit().
    assert _fric(b.RS00_OUTPUT_TORQUE, RS00.geometry.output_bolts, head="socket") >= ARM_TORQUE_LIMIT["RS00"]
    assert _clamp(b.EL05_OUTPUT_TORQUE, "M4", head="socket") > 330.0
    assert _fric(bench.BENCH_OUTPUT_TORQUE, RS03.geometry.output_bolts, head="socket") > RS03.stall_torque
    assert _fric(bench.BENCH_OUTPUT_TORQUE, RS02.geometry.output_bolts, head="socket") > RS02.stall_torque
    assert _fric(bench.BENCH_RS06_OUTPUT_TORQUE, RS06.geometry.output_bolts, head="socket") > RS06.stall_torque
    assert _clamp(bench.BENCH_LEVER_TORQUE, "M4", head="socket") > 2.0 * 40.0 / (6 * (RS03.geometry.output_bolts.pcd / 2000.0))
    assert _clamp(bench.BENCH_LEVER_TORQUE, "M4", head="socket") > 2.0 * 20.0 / (6 * (RS02.geometry.output_bolts.pcd / 2000.0))

    # OPUS-R10-4 (M18): boundary witness proving socket_head_on_washers() includes count * WASHER_TOL[thread].
    # At M4, grip=23.85, depth=6.0: count=1 (total_grip=24.65) gives M4x30 eng=5.35, deepest=5.35+0.42+0.10=5.87>5.80
    # (rejected WITH WASHER_TOL, accepted WITHOUT it), so valid selection must step up to washers=2 (deepest=5.17<=5.80).
    w_spec = b.socket_head_on_washers("M4", 23.85, 6.0)
    assert w_spec.size == "M4x30" and w_spec.washers == 2, f"OPUS-R10-4 (M18): expected M4x30 on 2 washers, got {w_spec}"

    # NEON-R10-1 (4): screw_fit(), flat_head(), and socket_head_on_washers() must reject NaN/inf/negative tolerances.
    for bad_tol in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError):
            b.screw_fit("M4", 5.0, 8.0, False, stack_tol=bad_tol)
        with pytest.raises(ValueError):
            b.flat_head("M4", 5.0, 8.0, plate_tol=bad_tol)
        with pytest.raises(ValueError):
            b.socket_head_on_washers("M4", 5.0, 8.0, stack_tol=bad_tol)


def test_hoist_rope_clears_robot_and_full_abduction_arm_at_standing_and_raised() -> None:
    """CARBON-R7-2: tools/fixtures.py must model the 3/8 in. hoist rope with finite radius ROPE_RADIUS, check
    'Robot to the hoist rope' at BOTH lift=0 and lift=TRAVEL in clearances() and neck_sweep_clearances(), include a
    full-abduction arm pose in POSES, and clear legal left-arm abduction (roll=1.40..1.60, pitch=-0.30, elbow=-0.30)
    by >= 100 mm to the rope and >= 150 mm to the frame at lift=0, 200, and 400 mm."""
    from cad import assembly, check
    from spec.kinematics import link_transforms
    from tools import fixtures

    assert hasattr(fixtures, "ROPE_RADIUS") and fixtures.ROPE_RADIUS >= 4.76 - 1e-6
    assert hasattr(fixtures, "rope_solids")
    assert any(abs(p.get("left_shoulder_roll", 0.0)) >= 1.55 for p in fixtures.POSES.values()), (
        "CARBON-R7-2: fixtures.POSES missing full-abduction arm pose"
    )

    report = fixtures.build()
    assert report.problems == [], f"CARBON-R7-2: hoist clearance failures: {report.problems}"
    rope_rows = [c for c in report.checks if c.what.startswith("Robot to the hoist rope")]
    raised_rope_rows = [c for c in rope_rows if "raised to the top" in c.pose]
    standing_rope_rows = [c for c in rope_rows if "standing on the floor" in c.pose]
    assert len(raised_rope_rows) == len(fixtures.POSES) and len(standing_rope_rows) == len(fixtures.POSES), (
        f"CARBON-R7-2: expected hoist-rope checks for all {len(fixtures.POSES)} poses at both lifts, "
        f"got standing={len(standing_rope_rows)}, raised={len(raised_rope_rows)}"
    )

    boxes = fixtures._placed_with_boxes()
    h = report.heights
    frame_targets = [(p.shape, fixtures._box_tuple(p.shape.BoundingBox())) for p in report.frame]
    for roll in (1.40, 1.60):
        pose = check.default_pose() | {
            "left_shoulder_roll": roll,
            "left_shoulder_pitch": -0.30,
            "left_elbow": -0.30,
        }
        mats = {k: assembly.link_matrix_mm(m) for k, m in link_transforms(pose).items()}
        locs = {k: b.location(m) for k, m in mats.items()}
        parts = [
            (it.clash_solid.moved(locs[it.link]), fixtures._world_box(c, mats[it.link]))
            for it, c in boxes
            if not it.skip_clash
        ]
        for lift in (0.0, 200.0, fixtures.TRAVEL):
            r_targets = [(s, fixtures._box_tuple(s.BoundingBox())) for s in fixtures.rope_solids(h, lift)]
            d_rope = fixtures._min_distance(parts, r_targets, lift)
            d_frame = fixtures._min_distance(parts, frame_targets, lift)
            assert d_rope >= 100.0, f"CARBON-R7-2: roll={roll} @ lift={lift}: rope gap {d_rope:.2f} mm < 100 mm"
            assert d_frame >= 150.0, f"CARBON-R7-2: roll={roll} @ lift={lift}: frame gap {d_frame:.2f} mm < 150 mm"


def test_write_manifest_only_jobs_prevents_mutual_manifest_laundering(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CARBON-R7-4: tools/renders.py:write_manifest(only_jobs=...) must update ONLY the specified job entries and
    leave untouched jobs' digests intact so running tools.fixtures alone never launders stale renders.py PNGs
    (and vice versa)."""
    import json

    from tools import renders

    tmp_manifest = tmp_path / "renders.json"
    sentinel_fixtures = {"png_sha256": "stale-fixtures-sentinel", "sources": {"x": "old"}, "steps": {}}
    sentinel_torso = {"png_sha256": "stale-torso-sentinel", "sources": {"y": "old"}, "steps": {}}
    initial = {
        "renders": {
            "fixtures": sentinel_fixtures,
            "torso": sentinel_torso,
            "robot": {"png_sha256": "old-robot", "sources": {}, "steps": {}},
        }
    }
    tmp_manifest.write_text(json.dumps(initial, indent=2) + "\n")
    monkeypatch.setattr(renders, "MANIFEST", tmp_manifest)

    # Updating only 'fixtures' must leave 'torso' and 'robot' untouched.
    renders.write_manifest(only_jobs=("fixtures",))
    after_fix = json.loads(tmp_manifest.read_text())["renders"]
    assert after_fix["torso"] == sentinel_torso, "CARBON-R7-4: only_jobs=('fixtures',) laundered torso entry"
    assert after_fix["fixtures"]["png_sha256"] != "stale-fixtures-sentinel"

    # Updating only 'torso' must leave 'fixtures' untouched.
    after_fix["fixtures"] = sentinel_fixtures
    tmp_manifest.write_text(json.dumps({"renders": after_fix}, indent=2) + "\n")
    renders.write_manifest(only_jobs=("torso",))
    after_torso = json.loads(tmp_manifest.read_text())["renders"]
    assert after_torso["fixtures"] == sentinel_fixtures, "CARBON-R7-4: only_jobs=('torso',) laundered fixtures entry"
    assert after_torso["torso"]["png_sha256"] != "stale-torso-sentinel"

    # NEON-R8-2: when MANIFEST does not exist yet, only_jobs must still validate unknown job names and write ONLY
    # the requested job entries (never stamping all 7 un-rendered jobs into a fresh manifest).
    tmp_manifest.unlink()
    with pytest.raises(TypeError, match="iterable of job names"):
        renders.write_manifest(only_jobs="fixtures")
    with pytest.raises(ValueError, match="unknown render job"):
        renders.write_manifest(only_jobs=("bogus_nonexistent_job",))
    assert not tmp_manifest.exists(), "NEON-R8-2: invalid only_jobs created manifest file"
    renders.write_manifest(only_jobs=("fixtures",))
    fresh_only = json.loads(tmp_manifest.read_text())["renders"]
    assert set(fresh_only) == {"fixtures"}, f"NEON-R8-2: missing manifest stamped un-rendered jobs: {sorted(fresh_only)}"
    assert list(tmp_path.glob("*.tmp")) == [], "leftover temporary manifest file"


def test_r9_clean_fixtures_then_renders_sequence_populates_complete_manifest(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEON-R9-1: starting from a missing docs/img/renders.json (even in a fresh directory), running tools.fixtures
    followed by tools.renders per docs/build.md §1 must write all 7 render jobs matching renders.compute_manifest()."""
    import json
    from types import SimpleNamespace

    from tools import fixtures, renders

    nested_manifest = tmp_path / "img" / "renders.json"
    fake_doc = tmp_path / "fixtures.md"
    fake_png = tmp_path / "img" / "fixtures.png"
    assert not nested_manifest.exists() and not nested_manifest.parent.exists()

    monkeypatch.setattr(renders, "MANIFEST", nested_manifest)
    monkeypatch.setattr(fixtures, "REPO", tmp_path)
    monkeypatch.setattr(fixtures, "DOC", fake_doc)
    monkeypatch.setattr(fixtures, "build", lambda: SimpleNamespace(checks=[], problems=[], total=0.0))
    monkeypatch.setattr(fixtures, "markdown", lambda _report: "# fake fixtures\n")
    monkeypatch.setattr(fixtures, "render", lambda _report: fake_png)

    # Step 1 of docs/build.md §1: tools.fixtures must unconditionally write the 'fixtures' manifest entry.
    assert fixtures.main() == 0
    assert nested_manifest.exists(), "NEON-R9-1: tools.fixtures skipped writing missing renders.json"
    after_fixtures = json.loads(nested_manifest.read_text())["renders"]
    assert set(after_fixtures) == {"fixtures"}, f"NEON-R9-1: unexpected jobs after fixtures: {sorted(after_fixtures)}"

    # Step 2 of docs/build.md §1: tools.renders writes the remaining 6 jobs and preserves 'fixtures'.
    renders.write_manifest(only_jobs=[name for name, *_ in renders.jobs()])
    final = json.loads(nested_manifest.read_text())
    expected = renders.compute_manifest()
    assert set(final["renders"]) == set(expected["renders"])
    assert len(final["renders"]) == 7 and "fixtures" in final["renders"]
    assert final == expected

    # OPUS-R10-4 (M25): invoke renders.main() directly against a manifest holding a sentinel 'fixtures' entry so
    # reverting tools/renders.py:write_manifest(only_jobs=rendered) -> write_manifest() fails immediately.
    sentinel_fixtures = {"png_sha256": "stale-fixtures-sentinel-m25", "sources": {}, "steps": {}}
    nested_manifest.write_text(json.dumps({"renders": {"fixtures": sentinel_fixtures}}, indent=2) + "\n")
    monkeypatch.setattr(renders, "OUT", tmp_path / "img")
    monkeypatch.setattr(renders.assembly, "compound", lambda pose, links=None: None)
    monkeypatch.setattr(renders, "contact_sheet", lambda shape, out_path, views, tile: out_path)
    assert renders.main() == 0
    after_main = json.loads(nested_manifest.read_text())["renders"]
    assert after_main["fixtures"] == sentinel_fixtures, (
        "OPUS-R10-4 (M25): renders.main() laundered untouched 'fixtures' entry"
    )
    assert set(after_main) == set(expected["renders"])


def test_r8_every_actuator_housing_screw_passes_strip_and_bottoming_margins() -> None:
    """OPUS-R8-1: every body_screw() and rear_screw() across assembly.everything() must stay within conservative
    6061-T6 worst-case strip load at its documented docs/build.md housing torque (<= 0.70x robot, <= 0.50x bench),
    keep >= MIN_BOTTOM_GAP bottoming margin, and keep >= 2.5P worst-case full-thread engagement."""
    import inspect
    import math
    from pathlib import Path

    from cad import assembly, bench
    from spec.actuators import Actuator

    records: list[tuple[str, str, int, Actuator, object, float, str | None, float, b.FastenerSpec]] = []
    orig_body = b.body_screw
    orig_rear = b.rear_screw

    def wrap_body(actuator: Actuator, plate_thickness: float, cone: str | None = None, plate_tol: float | None = None) -> b.FastenerSpec:
        spec = orig_body(actuator, plate_thickness, cone=cone, plate_tol=plate_tol)
        expected_tol = (b.iso_2768_m_tol(plate_thickness) if cone is None else b.astm_b209_plate_tol(plate_thickness)) if plate_tol is None else plate_tol
        assert spec.stack_tol == pytest.approx(expected_tol), (actuator.model, plate_thickness, cone, spec.stack_tol, expected_tol)
        frame = inspect.stack()[1]
        records.append(("body", Path(frame.filename).name, frame.lineno, actuator, actuator.geometry.body_bolts, plate_thickness, cone, spec.stack_tol, spec))
        return spec

    def wrap_rear(actuator: Actuator, plate_thickness: float, cone: str | None = None, plate_tol: float | None = None) -> b.FastenerSpec:
        spec = orig_rear(actuator, plate_thickness, cone=cone, plate_tol=plate_tol)
        expected_tol = (b.iso_2768_m_tol(plate_thickness) if cone is None else b.astm_b209_plate_tol(plate_thickness)) if plate_tol is None else plate_tol
        assert spec.stack_tol == pytest.approx(expected_tol), (actuator.model, plate_thickness, cone, spec.stack_tol, expected_tol)
        frame = inspect.stack()[1]
        records.append(("rear", Path(frame.filename).name, frame.lineno, actuator, actuator.geometry.rear_bolts, plate_thickness, cone, spec.stack_tol, spec))
        return spec

    b.body_screw = wrap_body
    b.rear_screw = wrap_rear
    assembly.robot.cache_clear()
    assembly.fixtures.cache_clear()
    assembly.lower_modules.cache_clear()
    try:
        assembly.everything()
    finally:
        b.body_screw = orig_body
        b.rear_screw = orig_rear

    unique: list[tuple[str, str, int, Actuator, object, float, str | None, float, b.FastenerSpec]] = []
    seen: set[tuple[object, ...]] = set()
    for rec in records:
        key = (rec[0], rec[1], rec[2], rec[3].model, rec[5], rec[6], rec[7], str(rec[8]))
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    assert len(unique) >= 15, f"OPUS-R8-1: expected >= 15 unique housing screw sites, got {len(unique)}"

    build_md = " ".join((Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text().split())
    assert f"M3 into 8 mm actuator housings (RS02, RS06, EL05, including bench rings X07 and X09) {b.M3_HOUSING_TORQUE:.1f} N·m" in build_md
    assert f"M3 into robot RS00 housings (L10, A03, W05) {b.RS00_HOUSING_TORQUE:g} N·m" in build_md
    assert f"M3 into bench ring X08 (RS00 housing) {bench.BENCH_RS00_HOUSING_TORQUE:g} N·m" in build_md
    assert f"M4 into robot RS03 housings (L01, L03) {b.M4_HOUSING_TORQUE:g} N·m" in build_md
    assert f"M4 into the bench RS03 housing through X01 {bench.BENCH_M4_HOUSING_TORQUE:g} N·m" in build_md

    for kind, fname, lineno, act, bolts, plate_thk, cone, plate_tol, spec in unique:
        is_bench = fname == "bench.py"
        if bolts.thread == "M3" and bolts.depth <= 5.0:
            torque_nm = bench.BENCH_RS00_HOUSING_TORQUE if is_bench else b.RS00_HOUSING_TORQUE
        elif bolts.thread == "M4":
            torque_nm = bench.BENCH_M4_HOUSING_TORQUE if is_bench else b.M4_HOUSING_TORQUE
        else:
            torque_nm = b.M3_HOUSING_TORQUE
        max_ratio = 0.50 if is_bench else 0.70
        grip = b.seated_grip(bolts.thread, plate_thk, cone)
        L = int(spec.length)
        d = b.thread_diameter(bolts.thread)
        p = b.PITCH[bolts.thread]
        reach = b.flat_head_reach(bolts.thread, L, grip, cone, plate_tol=plate_tol)
        assert bolts.depth - reach >= b.MIN_BOTTOM_GAP - 1e-6, (
            f"OPUS-R8-1: {kind} {fname}:{lineno} {act.model} ({spec}) bottom gap {bolts.depth - reach:.3f} < {b.MIN_BOTTOM_GAP}"
        )
        min_full = (L - b.length_tolerance(L)) - (grip + plate_tol) - b.POINT_PITCHES * p
        assert min_full >= b.DEFAULT_MIN_FULL_PITCHES * p - 1e-6, (
            f"OPUS-R8-1: {kind} {fname}:{lineno} {act.model} ({spec}) worst-case full thread {min_full/p:.2f}P < {b.DEFAULT_MIN_FULL_PITCHES}P"
        )
        k_csk_strip = b.nut_factor("countersunk", "strip")
        k_csk_clamp = b.nut_factor("countersunk", "clamp")
        preload = torque_nm / (k_csk_strip * d / 1000.0)
        strip = 0.6 * math.pi * d * min_full * b.AL_THREAD_SHEAR_MPA
        assert preload <= max_ratio * strip + 1e-6, (
            f"NEON-R11-1/OPUS-R11-1: {kind} {fname}:{lineno} {act.model} ({spec}) @ {torque_nm} N·m (K_csk_strip={k_csk_strip}) "
            f"preloads {preload:.0f} N > {max_ratio:.2f}x strip ({strip:.0f} N, ratio={preload/strip:.2f}x)"
        )
        clamp = torque_nm / (k_csk_clamp * d / 1000.0)
        fric = len(bolts.points()) * 0.15 * clamp * (bolts.pcd / 2000.0)
        min_fric = act.rated_torque if (is_bench and act.model == "RS00") else act.peak_torque
        assert fric > min_fric, (
            f"NEON-R11-1/OPUS-R11-1: {kind} {fname}:{lineno} {act.model} dry-cone friction {fric:.1f} N·m <= {min_fric} N·m "
            f"at K_csk_clamp={k_csk_clamp}"
        )

    # NEON-R9-5, CARBON-R9-3 & OPUS-R9-3: true discriminating boundary witness for flat_head()'s >= 2.5P full-thread
    # guard. At M3, grip=6.9, depth=5.5, M3x10 satisfies BOTH 1.0D nominal engagement (3.1 mm) and bottoming
    # (4.67 <= 5.30 mm at plate_tol=0.60): plate_tol=0.50 leaves 2.62P >= 2.5P (passes), while plate_tol=0.60 leaves
    # 2.42P < 2.5P and fails EXCLUSIVELY on the 2.5P predicate (passes again when min_full_pitches=0.0).
    assert b.flat_head("M3", 6.9, 5.5, plate_tol=0.50).size == "M3x10"
    with pytest.raises(ValueError, match=r"M3x10 flat head leaves only .* < 2\.5P worst-case full thread"):
        b.flat_head("M3", 6.9, 5.5, plate_tol=0.60)
    assert b.flat_head("M3", 6.9, 5.5, plate_tol=0.60, min_full_pitches=0.0).size == "M3x10"


def test_r8_vendor_load_cache_keys_on_step_pose_and_writes_atomically(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARBON-R8-1, CARBON-R9-1 & NEON-R9-3: cad.lib.vendor.load() must be strictly content-addressed over
    (file, mount_face_z, body_toward_plus_z, source_sha256, loader_sha256) with zero mtime reliance, write atomically
    via a temp file + os.replace, and raise OSError without publishing a cache file when exportBrep() returns False."""
    import os
    import shutil
    from pathlib import Path

    import cadquery as cq

    from cad.lib import vendor
    from spec.actuators import EL05, StepPose

    pose_cache = tmp_path / "pose_cache"
    monkeypatch.setattr(vendor, "CACHE_DIR", pose_cache)
    vendor.load.cache_clear()
    try:
        p0 = EL05.geometry.step
        bb0 = vendor.load(p0).BoundingBox()
        p1 = StepPose(
            file=p0.file,
            mount_face_z=p0.mount_face_z + 10.0,
            body_toward_plus_z=not p0.body_toward_plus_z,
        )
        vendor.load.cache_clear()
        bb1 = vendor.load(p1).BoundingBox()
        # Shifting mount_face_z by +10 and flipping body_toward_plus_z maps z -> -z - 10.
        assert bb1.zmin == pytest.approx(-(bb0.zmax + 10.0), abs=0.05), (bb0.zmin, bb0.zmax, bb1.zmin, bb1.zmax)
        assert bb1.zmax == pytest.approx(-(bb0.zmin + 10.0), abs=0.05), (bb0.zmin, bb0.zmax, bb1.zmin, bb1.zmax)
        breps = sorted(pose_cache.glob("*.canonical.brep"))
        assert len(breps) == 2, f"CARBON-R8-1: expected 2 distinct pose cache files, found {breps}"
        assert list(pose_cache.glob("*.tmp")) == [], "CARBON-R8-1: leftover temporary cache file"
    finally:
        vendor.load.cache_clear()

    # (a) Replacing source STEP with older-mtime AND equal-mtime STEP of different volume must return the new geometry.
    vdir = tmp_path / "vendor"
    cdir = tmp_path / "content_cache"
    vdir.mkdir()
    s_small = tmp_path / "small.step"
    s_large = tmp_path / "large.step"
    s_medium = tmp_path / "medium.step"
    cq.exporters.export(cq.Workplane("XY").cylinder(10.0, 15.0), str(s_small))
    cq.exporters.export(cq.Workplane("XY").cylinder(20.0, 25.0), str(s_large))
    cq.exporters.export(cq.Workplane("XY").cylinder(15.0, 20.0), str(s_medium))
    os.utime(s_large, (1700000000, 1700000000))
    os.utime(s_small, (1700000100, 1700000100))
    src = vdir / "act.step"
    shutil.copy2(s_small, src)

    loader_copy = tmp_path / "vendor_loader_copy.py"
    shutil.copy2(Path(vendor.__file__), loader_copy)
    monkeypatch.setattr(vendor, "VENDOR_DIR", vdir)
    monkeypatch.setattr(vendor, "CACHE_DIR", cdir)
    monkeypatch.setattr(vendor, "_LOADER_PATH", loader_copy)
    pose = StepPose("act.step", mount_face_z=5.0, body_toward_plus_z=False)
    v_small_true = cq.importers.importStep(str(s_small)).val().Volume()
    v_large_true = cq.importers.importStep(str(s_large)).val().Volume()
    v_medium_true = cq.importers.importStep(str(s_medium)).val().Volume()

    vendor.load.cache_clear()
    try:
        v1 = vendor.load(pose).Volume()
        assert v1 == pytest.approx(v_small_true, rel=1e-4)

        # (b) Touching loader mtime with unchanged content must hit the existing cache file (zero orphan .brep churn).
        brep_before = sorted(cdir.glob("*.canonical.brep"))
        assert len(brep_before) == 1
        os.utime(loader_copy, (1800000000, 1800000000))
        vendor.load.cache_clear()
        orig_import = cq.importers.importStep
        calls = 0

        def counting_import(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_import(*args, **kwargs)

        monkeypatch.setattr(cq.importers, "importStep", counting_import)
        v_hit = vendor.load(pose).Volume()
        assert v_hit == pytest.approx(v_small_true, rel=1e-4)
        assert calls == 0, "CARBON-R9-1: touching loader mtime with unchanged bytes missed BREP cache"
        assert sorted(cdir.glob("*.canonical.brep")) == brep_before

        # OPUS-R10-4 (M07b/M07c/M07d): single-field cache-miss checks for mount_face_z, body_toward_plus_z, and
        # loader_sha individually so dropping any single component from key_material fails immediately.
        bb_base = vendor.load(pose).BoundingBox()
        # M07c: change ONLY mount_face_z
        before_set = set(cdir.glob("*.canonical.brep"))
        calls = 0
        vendor.load.cache_clear()
        bb_z = vendor.load(StepPose("act.step", mount_face_z=15.0, body_toward_plus_z=False)).BoundingBox()
        assert calls == 1 and len(set(cdir.glob("*.canonical.brep")) - before_set) == 1
        assert bb_z.zmin == pytest.approx(bb_base.zmin - 10.0, abs=0.05)

        # M07d: change ONLY body_toward_plus_z
        before_set = set(cdir.glob("*.canonical.brep"))
        calls = 0
        vendor.load.cache_clear()
        bb_flip = vendor.load(StepPose("act.step", mount_face_z=5.0, body_toward_plus_z=True)).BoundingBox()
        assert calls == 1 and len(set(cdir.glob("*.canonical.brep")) - before_set) == 1
        assert bb_flip.zmin == pytest.approx(-bb_base.zmax, abs=0.05)

        # M07b: change ONLY loader_copy bytes (pose and source STEP identical)
        before_set = set(cdir.glob("*.canonical.brep"))
        loader_copy.write_text(loader_copy.read_text() + "\n# cache-bust-r11\n")
        calls = 0
        vendor.load.cache_clear()
        v_loader = vendor.load(pose).Volume()
        assert calls == 1 and len(set(cdir.glob("*.canonical.brep")) - before_set) == 1
        assert v_loader == pytest.approx(v_small_true, rel=1e-4)

        monkeypatch.setattr(cq.importers, "importStep", orig_import)

        # Replace with older-mtime STEP -> must return new large volume.
        shutil.copy2(s_large, src)
        vendor.load.cache_clear()
        v_older = vendor.load(pose).Volume()
        assert v_older == pytest.approx(v_large_true, rel=1e-4), "NEON-R9-3/CARBON-R9-1: stale cache on older mtime"

        # Replace with unseen medium STEP forced to equal mtime as latest .brep -> must return medium volume.
        latest_mtime = max(p.stat().st_mtime for p in cdir.glob("*.canonical.brep"))
        shutil.copy2(s_medium, src)
        os.utime(src, (latest_mtime, latest_mtime))
        vendor.load.cache_clear()
        v_equal = vendor.load(pose).Volume()
        assert v_equal == pytest.approx(v_medium_true, rel=1e-4), "CARBON-R9-1: stale cache on equal mtime"

        # (c) exportBrep() returning False must raise OSError and leave no corrupt .brep or .tmp file.
        fail_cache = tmp_path / "fail_cache"
        monkeypatch.setattr(vendor, "CACHE_DIR", fail_cache)

        def fail_export(self, filename: str) -> bool:
            Path(filename).write_bytes(b"corrupt-partial")
            return False

        monkeypatch.setattr(cq.Shape, "exportBrep", fail_export)
        vendor.load.cache_clear()
        with pytest.raises(OSError, match="failed to write BREP cache"):
            vendor.load(pose)
        assert list(fail_cache.glob("*.canonical.brep")) == [], "NEON-R9-3: failed exportBrep published corrupt cache"
        assert list(fail_cache.glob("*.tmp")) == [], "NEON-R9-3: failed exportBrep left temp file behind"
    finally:
        vendor.load.cache_clear()


def test_r12_non_actuator_torques_clinch_nuts_and_heat_set_inserts() -> None:
    """CARBON-R11-1: verify every documented torque cap in docs/build.md §4 (including W05->W01 M5x14, X01->X07/X08/X09
    rings, P04 PEM S-M4-0 clinch nuts, X02 & H02 brass heat-set inserts, leg standoffs, ankle block sides, and M6 axles)
    stays safely below worst-case strip / torque-out at K_strip and matches docs/build.md §4/§5/§6."""
    import math
    from pathlib import Path

    from cad import bench, leg, phone, torso, waist, wheels
    from spec.actuators import RS00, RS02, RS06
    from spec.robot import DIMENSIONS as D

    repo = Path(__file__).resolve().parents[1]
    build_md = " ".join((repo / "docs" / "build.md").read_text().split())

    # 1. W05->W01 M5x14 on DIN 125 washer: ISO 2768-m MOUNT_FOOT_TOL (±0.20 mm), capped at 2.0 N·m (<= 0.70x strip).
    w05_spec = next(f.spec for f in wheels.build().fasteners if f.use == "W05 to W01")
    assert isinstance(w05_spec, b.FastenerSpec) and w05_spec.size == "M5x14" and w05_spec.washers == 1
    assert wheels.MOUNT_FOOT_TOL >= 0.15 - 1e-6
    d5, p5 = b.thread_diameter("M5"), b.PITCH["M5"]
    tip_min_5 = (w05_spec.length - b.length_tolerance(w05_spec.length)) - (
        wheels.MOUNT_FOOT + wheels.MOUNT_FOOT_TOL + b.WASHER_THICKNESS["M5"] + b.WASHER_TOL["M5"]
    )
    min_full_5 = min(tip_min_5, wheels.PLATE - wheels.CORE_TOL) - b.POINT_PITCHES * p5
    strip_5 = 0.6 * math.pi * d5 * min_full_5 * b.AL_THREAD_SHEAR_MPA
    preload_5_strip = wheels.W05_MOUNT_TORQUE / (b.nut_factor("socket", "strip") * d5 / 1000.0)
    assert preload_5_strip <= 0.70 * strip_5 + 1e-6, (
        f"CARBON-R11-1: W05->W01 @ {wheels.W05_MOUNT_TORQUE} N·m preloads {preload_5_strip:.0f} N > 0.70x strip ({strip_5:.0f} N)"
    )
    preload_5_clamp = wheels.W05_MOUNT_TORQUE / (b.nut_factor("socket", "clamp") * d5 / 1000.0)
    wheel_peak_shear = RS00.peak_torque / D.wheel_radius
    assert 2 * 0.15 * preload_5_clamp > 3.0 * wheel_peak_shear
    assert f"M5 into W01 {wheels.W05_MOUNT_TORQUE:.1f} N·m" in build_md

    # 2. X01 -> adapter rings (X07, X08, X09): M4x12 flat head at 1.2 N·m (<= 0.50x bench strip even at K_sock=0.14).
    x01_ring_spec = next(f.spec for f in bench.build().fasteners if f.use.startswith("X01 into an adapter ring"))
    assert isinstance(x01_ring_spec, b.FastenerSpec) and x01_ring_spec.size == "M4x12"
    grip_x01 = b.seated_grip("M4", bench.PLATE, bench.PLATE_CONE)
    mf_x01 = (x01_ring_spec.length - b.length_tolerance(x01_ring_spec.length)) - (grip_x01 + bench.PLATE_TOL) - b.POINT_PITCHES * b.PITCH["M4"]
    strip_x01 = 0.6 * math.pi * 4.0 * mf_x01 * b.AL_THREAD_SHEAR_MPA
    assert bench.BENCH_M4_HOUSING_TORQUE / (b.nut_factor("countersunk", "strip") * 0.004) <= 0.50 * strip_x01 + 1e-6
    assert bench.BENCH_M4_HOUSING_TORQUE / (b.nut_factor("socket", "strip") * 0.004) <= 0.50 * strip_x01 + 1e-6
    ring_fric = 8 * 0.15 * (bench.BENCH_M4_HOUSING_TORQUE / (b.nut_factor("countersunk", "clamp") * 0.004)) * (98.0 / 2000.0)
    assert ring_fric > max(RS06.peak_torque, RS02.peak_torque, RS00.peak_torque)
    assert "bolting bench adapter rings (X07, X08, X09) to X01" in build_md
    assert "1.2 N·m for the RS03 on X01 and for bolting adapter rings X07, X08 or X09 to X01" in build_md

    # 3. P04 pack-fuse DIN rail PEM S-M4-0 clinch nuts capped at 1.5 N·m (<= 0.70x 2.37 N·m) + Loctite 222, never 243.
    p04_rail = next(f for f in torso.build().fasteners if f.use.startswith("pack fuse rail down to P04's clinch nuts"))
    assert f"{waist.TAB_TORQUE:g} N·m" in p04_rail.use and waist.TAB_THREADLOCKER in p04_rail.use and "not 243" in p04_rail.use
    assert waist.TAB_TORQUE <= 0.70 * waist.NUT_TORQUE_OUT
    assert "P04's two M4 pack-fuse DIN-rail screws into its PEM S-M4-0 clinch nuts take the same 1.5 N·m cap" in build_md

    # 4. Brass heat-set inserts in printed X02 (PA6-CF M5x5.8) and H02 (MJF PA12 M3x4): explicitly exempt from Loctite 243.
    assert bench.X02_CLAMP_TORQUE <= 1.5 and phone.H04_CLIP_TORQUE <= 0.35
    assert "none into a brass heat-set insert in a printed part such as X02 or H02" in build_md
    assert f"X02's two M5x12 bar-clamp screws at most {bench.X02_CLAMP_TORQUE:g} N·m" in build_md
    assert f"H04's two M3x8 phone end-clip screws on DIN 125 washers into H02 at most {phone.H04_CLIP_TORQUE:g} N·m" in build_md

    # 5. Standoffs, ankle block sides, and M6 idler axles stay <= 0.70x strip at K_strip and are documented in §4/§6.
    st_mf = (leg.STANDOFF_SCREW.length - b.length_tolerance(leg.STANDOFF_SCREW.length)) - (leg.PLATE + waist.plate_tol(leg.PLATE)) - 2 * b.PITCH["M4"]
    st_strip = 0.6 * math.pi * 4.0 * st_mf * b.AL_THREAD_SHEAR_MPA
    assert b.M4_HOUSING_TORQUE / (b.nut_factor("countersunk", "strip") * 0.004) <= 0.70 * st_strip
    assert "thigh and shin M4x12 standoff flat heads" in build_md
    bs_mf = (leg.BLOCK_SIDE_SCREW.length - b.length_tolerance(leg.BLOCK_SIDE_SCREW.length)) - (leg.PLATE + waist.plate_tol(leg.PLATE)) - 2 * b.PITCH["M3"]
    bs_strip = 0.6 * math.pi * 3.0 * bs_mf * b.AL_THREAD_SHEAR_MPA
    assert b.M3_HOUSING_TORQUE / (b.nut_factor("countersunk", "strip") * 0.003) <= 0.70 * bs_strip
    assert "ankle block side M3x10 flat heads" in build_md
    m6_strip = 0.6 * math.pi * 6.0 * (leg.PLATE - waist.plate_tol(leg.PLATE)) * b.AL_THREAD_SHEAR_MPA
    assert b.M6_AXLE_TORQUE / (b.nut_factor("socket", "strip") * 0.006) <= 0.70 * m6_strip

    # 6. Driver range coverage check: every setting named in §4 sits inside its driver's range.
    low_driver = build_md[build_md.index("the low-range driver (0.3 to 1.2 N·m) sets") : build_md.index("the 1 to 6 N·m driver sets")]
    mid_driver = build_md[build_md.index("the 1 to 6 N·m driver sets") : build_md.index("the 1/4 in. drive click torque wrench")]
    for val in (b.EL05_OUTPUT_TORQUE, b.D435I_TORQUE, b.RS00_OUTPUT_TORQUE, b.RS00_HOUSING_TORQUE, bench.BENCH_RS06_OUTPUT_TORQUE, bench.BENCH_LEVER_TORQUE, bench.BENCH_OUTPUT_TORQUE, b.M3_HOUSING_TORQUE, bench.BENCH_M4_HOUSING_TORQUE):
        assert 0.3 <= val <= 1.2 and f"{val:g}" in low_driver, (val, low_driver)
    for val in (b.RS_M4_OUTPUT_TORQUE, waist.TAB_TORQUE, b.A01_OUTPUT_TORQUE, wheels.W05_MOUNT_TORQUE, b.M4_HOUSING_TORQUE, 4):
        assert 1.0 <= val <= 6.0 and f"{val:g}" in mid_driver, (val, mid_driver)


def test_r12_flat_head_through_and_all_build_constructor_guards() -> None:
    """NEON-R11-2, CARBON-R11-2, NEON-R11-3, CARBON-R11-3 & OPUS-R11-2:
    1. flat_head(..., through=True) enforces plate_tol, -js15, POINT_PITCHES, and min_full_pitches.
    2. output_screw() enforces torque_nm and max_strip_ratio across EVERY actuator model in spec.actuators.ACTUATORS.
    3. All fastener sizing helpers reject bool, NaN, ±inf, negative/zero domains, unknown threads (ValueError),
       and geometrically impossible socket head_dia <= max(d, 2*s/sqrt(3))."""
    from cad import bench
    from spec.actuators import ACTUATORS, EL05, RS02, RS03

    # 1. flat_head(..., through=True) worst-case engagement bounds (NEON-R11-2, CARBON-R11-2).
    with pytest.raises(ValueError, match="worst-case full thread"):
        b.flat_head("M4", 5.9, 6.0, plate_tol=0.5, min_full_pitches=4.0, through=True)
    with pytest.raises(ValueError, match="worst-case full thread"):
        b.flat_head("M4", 6.83, 6.35, cone="M4", plate_tol=5.0, through=True)
    with pytest.raises(ValueError, match="worst-case full thread"):
        b.flat_head("M4", 6.83, 6.35, cone="M4", plate_tol=5.0, through=True, min_full_pitches=0.0)
    with pytest.raises(ValueError, match="worst-case full thread"):
        b.flat_head("M4", 6.83, 6.35, cone="M4", plate_tol=0.3, through=True, min_full_pitches=8.0)
    # Live X01 -> adapter ring call retains 4.45P >= 2.5P and still succeeds cleanly.
    live_through = b.flat_head(
        "M4", b.seated_grip("M4", bench.PLATE, bench.PLATE_CONE), bench.RING, cone=bench.PLATE_CONE, plate_tol=bench.PLATE_TOL, through=True
    )
    assert live_through.size == "M4x12"

    # 2. output_screw() enforces torque_nm & max_strip_ratio for EVERY actuator model (OPUS-R11-2).
    assert set(b.OUTPUT_TORQUE_DEFAULTS) == set(ACTUATORS)
    for model, act in ACTUATORS.items():
        stack = 5.6 if model == "EL05" else 5.0
        with pytest.raises(ValueError, match="full thread"):
            b.output_screw(act, stack, counterbore=(model == "EL05"), torque_nm=50.0)
    for bad_ratio in (0.0, -0.5, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            b.output_screw(RS02, 5.0, max_strip_ratio=bad_ratio)

    # 3. nut_factor() validates head and bound and preserves ordering.
    assert b.nut_factor("socket", "strip") == b.NUT_FACTOR_STRIP_SOCKET
    assert b.nut_factor("socket", "clamp") == b.NUT_FACTOR_CLAMP_SOCKET
    assert b.nut_factor("countersunk", "strip") == b.NUT_FACTOR_STRIP_COUNTERSUNK
    assert b.nut_factor("countersunk", "clamp") == b.NUT_FACTOR_CLAMP_COUNTERSUNK
    for bad_args in (("button", "strip"), ("socket", "proof"), ("flat", "clamp")):
        with pytest.raises(ValueError):
            b.nut_factor(*bad_args)  # type: ignore[arg-type]

    # 4. Constructor finiteness / bool / domain / unknown-thread / head_dia guards (NEON-R11-3, CARBON-R11-3).
    for bad_dk in (float("nan"), float("inf"), -1.0, 0.0, 1.0, 2.0, 4.0, True):
        with pytest.raises(ValueError):
            b.socket_head("M4", 5.0, 8.0, head_dia=bad_dk)
        with pytest.raises(ValueError):
            b.output_screw(EL05, 5.6, counterbore=True, head_dia=bad_dk)
    for bad_seat in (float("nan"), float("inf"), -1.0, 0.0, True):
        with pytest.raises(ValueError):
            b.washer_fits("M4", bad_seat)
        with pytest.raises(ValueError):
            b.socket_head("M4", 5.0, 8.0, seat=bad_seat)
    for fn_call in (
        lambda: b.through_bolt("M4", float("-inf")),
        lambda: b.through_bolt("M4", float("nan")),
        lambda: b.through_bolt("M4", True),
        lambda: b.through_bolt("M4", 4.0, head="torx"),
        lambda: b.through_bolt("M4", 4.0, nut="wing"),
        lambda: b.self_tapping("M2", float("nan"), 2.0, 5.0),
        lambda: b.self_tapping("M2", 3.0, 6.0, 5.0),
        lambda: b.axle_screw("M6", float("nan"), 4.0, 10.0),
        lambda: b.axle_screw("M6", 8.0, 4.0, 10.0, run_out=-1.0),
        lambda: b.nylon_spacer("M3", float("nan")),
        lambda: b.nylon_spacer("M3", 0.0),
        lambda: b.aluminum_spacer("M2", -2.0),
        lambda: b.aluminum_spacer("M2", True),
        lambda: b.nylon_through_bolt("M3", float("inf")),
        lambda: b.zero_pin(4.0, ()),
        lambda: b.zero_pin(4.0, (float("nan"),)),
        lambda: b.zero_pin(True, (10.0,)),
        lambda: b.eye_nut_screw("M8", 5.2, stack_tol=-1.0),
        lambda: b.eye_nut_screw("M8", float("nan")),
        lambda: b.eye_nut_screw("M4", 5.2),
        lambda: b.dowel(RS03, float("inf")),
        lambda: b.dowel(RS03, 10.0, spacer=float("nan")),
        lambda: b.dowel(RS03, 10.0, max_proud=-1.0),
        lambda: b.length_tolerance(float("nan")),
        lambda: b.screw_fit("M7", 5.0, 8.0, False),
        lambda: b.socket_head("M7", 5.0, 8.0),
        lambda: b.flat_head("M7", 5.0, 8.0),
        lambda: b.socket_head_on_washers("M7", 5.0, 8.0),
    ):
        with pytest.raises(ValueError):
            fn_call()


def test_r12_caster_height_floor_clearance_and_doc_parity() -> None:
    """CARBON-R11-4: cad/wheels.py, docs/build.md, docs/plan.md, and bom/items.yaml must agree on the 29 mm Pololu
    2692 caster sitting 1 mm off the floor under a 30 mm chassis underside (539 mm column, zero shims, and explicit
    warning that shimming between W01 and a caster lowers the ball toward the floor)."""
    from pathlib import Path

    from cad import waist, wheels
    from sim import estimate
    from spec.actuators import RS00

    repo = Path(__file__).resolve().parents[1]
    assert wheels.CASTER_BALL_HEIGHT == pytest.approx(29.0)
    assert wheels.CASTER_FLOOR_CLEARANCE == pytest.approx(1.0)
    assert wheels.CASTER_HEIGHT == pytest.approx(30.0)
    assert wheels.CHASSIS_Z0 - wheels.FLOOR_Z == pytest.approx(30.0)
    assert wheels.CASTER_FLOOR_CLEARANCE == pytest.approx(estimate.CASTER_LIFT * 1000.0)

    # Caster envelope stands 29 mm tall from FLOOR_Z + 1.0 mm to CHASSIS_Z0, and W05 foot clears RS00 body.
    asm = wheels.build()
    casters = [c for c in asm.components if c.key.startswith("caster ")]
    assert len(casters) == 2
    for caster in casters:
        bb = caster.solid.BoundingBox()
        assert bb.zmin - wheels.FLOOR_Z == pytest.approx(1.0, abs=1e-6)
        assert bb.zmax == pytest.approx(wheels.CHASSIS_Z0, abs=1e-6)
        assert bb.zlen == pytest.approx(29.0, abs=1e-6)
    rs00_bottom = wheels.AXLE_Z - RS00.geometry.envelope_od / 2.0
    assert rs00_bottom - (wheels.CHASSIS_Z1 + wheels.MOUNT_FOOT) >= 2.0

    # Wheel column cut length (539 mm) matches bom/items.yaml and docs/build.md.
    expected_col = round(waist.WAIST_Z - wheels.PLATE - wheels.COLUMN_Z0)
    assert expected_col == 539
    wheel_col = next(c for c in asm.components if c.key == "column")
    assert f"cut to {expected_col} mm" in wheel_col.name

    build_md = " ".join((repo / "docs" / "build.md").read_text().split())
    plan_md = " ".join((repo / "docs" / "plan.md").read_text().split())
    items_yaml = (repo / "bom" / "items.yaml").read_text()
    wheels_py = (repo / "cad" / "wheels.py").read_text()

    assert f"cut to {expected_col} mm" in items_yaml
    assert f"the {expected_col} mm column ends" in build_md
    assert "Shim each so its ball sits 1 mm off the floor" not in build_md
    assert "Shim each so its ball sits 1 mm off the floor" not in wheels_py
    assert "1.1 in tall" not in wheels_py
    assert "not the 28 mm the chassis uses" not in plan_md
    assert "29 mm ball casters directly under W01" in build_md
    assert "W01's underside sits 30 mm above the floor" in build_md
    assert "a shim between W01 and a caster lowers the ball toward the floor" in build_md
    assert "CASTER_HEIGHT = 30 mm" in plan_md
    estimate_py = (repo / "sim" / "estimate.py").read_text()
    assert "cad/wheels.py says to shim them so" not in estimate_py, (
        "NEON-R12-4: stale caster-shim docstring remains in sim/estimate.py"
    )


def test_r13_undowelled_actuator_outputs_hold_joint_torque_limit() -> None:
    """OPUS-R12-1: for EVERY actuator-output interface across robot() and wheels whose outer clamped part has NO
    torque-carrying dowels (no 3-pin dowel engagement into the driven part and no fixed drive pins), 6-screw friction
    at nut_factor(head, 'clamp') (mu = 0.15) MUST be >= max(j.torque_limit) over all joints on that interface.
    Positively through-dowelled RS00 outputs (L14 ankle roll and W03/W04/W07 wheels) must carry 3x 3 m6 pins through
    the CNC adapter and into the outer driven part with safe bearing stress."""
    import re

    from cad import assembly
    from spec.robot import JOINTS, WHEEL_JOINTS

    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    dowelled_by_torque_pins: set[str] = set()
    for f in everything.fasteners:
        if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and not f.loose:
            per_side = f.count if f.sided else f.count // 2
            if per_side in (2, 3) and "stopping inside" not in f.use:
                for pid in re.findall(r"\b[A-Z]\d\d\b", f.use):
                    p = parts.get(pid)
                    if p is not None and p.dowel_fit and (
                        p.dowel_torque is True or (p.dowel_torque is None and not all(p.dowel_located_flags))
                    ):
                        dowelled_by_torque_pins.add(pid)

    # Every RobStride actuator-driven joint mapped to its driven outer part ID and output-screw Fastener use string.
    joint_interfaces = [
        ("hip_yaw", "L01", "L01 to hip yaw output"),
        ("hip_roll", "L02", "L02 wall to hip roll output"),
        ("hip_pitch", "L02", "L02 drive arm to hip pitch output"),
        ("knee", "L06", "L06 to knee output"),
        ("ankle_pitch", "L06", "L06 to ankle pitch output"),
        ("ankle_roll", "L14", "L14 front tab to ankle roll output"),
        ("wheel", "W03", "wheel discs and W06 to the RS00 outputs"),
        ("shoulder_pitch", "A01", "A01 to shoulder pitch output, no dowels"),
        ("shoulder_roll", "A02", "A02 to shoulder roll output"),
        ("arm_yaw", "A03", "A03 to arm yaw output"),
        ("elbow", "A05", "A05 to elbow output"),
        ("wrist_roll", "A07", "A07 to wrist roll output"),
    ]
    all_joints = (*JOINTS, *WHEEL_JOINTS)
    fasteners_by_use = {
        f.use: f for f in everything.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "screw"
    }

    # Verify every single actuated RobStride joint in spec.robot is covered in joint_interfaces.
    covered_suffixes = {suffix for suffix, _, _ in joint_interfaces}
    for j in all_joints:
        assert any(j.name.endswith(s) for s in covered_suffixes), f"OPUS-R12-1: uncovered actuator joint {j.name}"

    undowelled_checked = set()
    for suffix, driven_pid, screw_use in joint_interfaces:
        matching = [j for j in all_joints if j.name.endswith(suffix)]
        assert matching, suffix
        act = matching[0].actuator
        max_limit = max(j.torque_limit for j in matching)
        has_fixed_pins = act.geometry.output_pins is not None and act.geometry.output_pins.depth < 0.0
        has_torque_dowels = has_fixed_pins or driven_pid in dowelled_by_torque_pins
        if has_torque_dowels:
            continue
        undowelled_checked.add(driven_pid)
        f = fasteners_by_use[screw_use]
        assert isinstance(f.torque_nm, (int, float)) and not isinstance(f.torque_nm, bool)
        head = "countersunk" if isinstance(f.spec, b.FastenerSpec) and f.spec.standard == "ISO 10642" else "socket"
        bolts = act.geometry.output_bolts
        preload = f.torque_nm / (b.nut_factor(head, "clamp") * b.thread_diameter(bolts.thread) / 1000.0)
        friction_nm = len(bolts.points()) * 0.15 * preload * (bolts.pcd / 2000.0)
        assert friction_nm >= max_limit - 1e-6, (
            f"OPUS-R12-1: undowelled {driven_pid} ({suffix}) screw friction {friction_nm:.2f} N·m < "
            f"joint torque_limit {max_limit:.2f} N·m"
        )

    assert undowelled_checked == {"A01", "A02", "A05"}, f"unexpected undowelled set: {undowelled_checked}"
    assert {"L13", "L14", "W06", "W03", "W04", "W07"} <= dowelled_by_torque_pins

    # Verify bearing stress of 3x Ø3 mm dowels on 27 mm PCD at 14.0 N·m peak in 3.175 mm 5052-H32 L14 is well below yield.
    from spec.actuators import RS00

    shear_per_pin = RS00.peak_torque / (3.0 * (RS00.geometry.output_pins.pcd / 2000.0))
    l14_bearing_mpa = shear_per_pin / (3.0 * (0.125 * 25.4))
    assert l14_bearing_mpa < 0.25 * 193.0, f"L14 dowel bearing stress {l14_bearing_mpa:.1f} MPa too high"


def test_r13_every_fastener_and_csv_row_has_valid_torque_and_threadlocker_policy() -> None:
    """OPUS-R12-2 & OPUS-R13-3: EVERY Fastener in assembly.everything() and EVERY row in cad/out/fasteners.csv must
    carry an explicit, validated tightening torque (or 'snug'/'finger'/'n/a') and threadlocker policy, with every
    numeric torque in the documented tool-covered set, clinch-nut screws <= 0.70x PEM torque-out with Loctite 222,
    nyloc nuts using 'none', and M8 12 N·m bolts <= 0.55x ISO 898-1 Class 8.8 proof load (actuator strip ratios are
    enforced in output_screw() and test_el05_outputs / test_r11_*)."""
    import csv
    from pathlib import Path

    from cad import assembly, export, leg, waist, wheels
    from cad.lib.part import Fastener

    # 1. Fastener domain guards reject missing/invalid torque_nm and threadlocker.
    valid_screw = b.socket_head("M4", 5.0, 8.0)
    for bad_tq in (0, 0.0, -1.0, float("nan"), float("inf"), True, "tight", "n/a"):
        with pytest.raises(ValueError):
            Fastener(valid_screw, 1, "test", torque_nm=bad_tq, threadlocker="none")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Fastener(b.dowel(leg.RS03, 10.0), 1, "test", torque_nm=1.0, threadlocker="Loctite 603")
    with pytest.raises(ValueError):
        Fastener(valid_screw, 1, "test", torque_nm=1.0, threadlocker="superglue")  # type: ignore[arg-type]

    # 2. Every live Fastener has valid non-empty torque_label and threadlocker, and fasteners.csv has 100% coverage.
    everything = assembly.everything()
    assert len(everything.fasteners) >= 100
    for f in everything.fasteners:
        assert f.torque_label and f.threadlocker in ("Loctite 243", "Loctite 222", "Loctite 603", "none")
        if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "screw":
            assert f.torque_nm != "n/a", f"OPUS-R12-2: screw {f.spec} ({f.use}) has torque_nm='n/a'"

    with (export.OUT / "fasteners.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows and "torque" in rows[0] and "threadlocker" in rows[0]
    for row in rows:
        assert row["torque"].strip(), f"OPUS-R12-2: empty torque cell on {row['fastener']}"
        assert row["threadlocker"].strip(), f"OPUS-R12-2: empty threadlocker cell on {row['fastener']}"
        assert "0.5 N·m" not in row["torque"] and "0.5 N·m" not in row["used_for"]

    # 3. Every numeric torque across assembly.everything() is in the documented tool-covered set and <= 0.70x capacity.
    documented_torques = {0.35, 0.4, 0.6, 0.65, 0.75, 0.8, 1.0, 1.2, 1.3, 1.5, 1.8, 2.0, 2.2, 4.0, 12.0}
    seen_numeric: set[float] = set()
    for f in everything.fasteners:
        if isinstance(f.torque_nm, (int, float)):
            val = float(f.torque_nm)
            seen_numeric.add(val)
            assert val in documented_torques, f"OPUS-R12-2: undocumented torque {val} N·m on {f.use}"
            if "clinch" in f.use:
                assert val <= 0.70 * waist.NUT_TORQUE_OUT + 1e-6, (f.use, val)
                assert f.threadlocker == "Loctite 222", (f.use, f.threadlocker)
            if "nyloc" in str(f.spec):
                assert f.threadlocker == "none", f"OPUS-R12-2: nyloc {f.use} must not specify Loctite"
    assert seen_numeric == documented_torques, f"unused documented torques: {sorted(documented_torques - seen_numeric)}"

    # Verify M8 12 N·m lift / stand / wheel bolts stay at 0.505x (<= 0.55x) ISO 898-1 Class 8.8 proof load (21.2 kN).
    m8_preload_strip = 12.0 / (b.nut_factor("socket", "strip") * 0.008)
    assert m8_preload_strip <= 0.55 * 21200.0
    assert wheels.W05_MOUNT_TORQUE in seen_numeric
    # Verify docs/build.md §4 names fasteners.csv torque/threadlocker columns.
    build_md = " ".join((Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text().split())
    assert "`torque` and `threadlocker`" in build_md


def test_r13_domain_and_finiteness_guards() -> None:
    """OPUS-R12-3 & NEON-R12-2: counterbore_depth (finite/bounded, no inf loop, ValueError on unknown thread),
    fixed_pin_hole_depth (rejects RS03/RS02/RS06/RS00), dowel_fit_note (finite known diameter, positive non-bool
    int circles), waist.plate_tol (finite positive non-bool), and through_bolt/nylon_through_bolt/self_tapping
    standard-thread domain validation."""
    import time

    from cad import waist
    from spec.actuators import EL05, RS00, RS02, RS03, RS06

    # 1. counterbore_depth: never hangs on inf, rejects unknown thread with ValueError (not KeyError).
    t0 = time.monotonic()
    for bad_call in (
        lambda: b.counterbore_depth("M4", float("inf"), 8.0),
        lambda: b.counterbore_depth("M4", float("nan"), 8.0),
        lambda: b.counterbore_depth("M4", -1.0, 8.0),
        lambda: b.counterbore_depth("M4", True, 8.0),
        lambda: b.counterbore_depth("M4", 10.0, float("inf")),
        lambda: b.counterbore_depth("M4", 10.0, 0.0),
        lambda: b.counterbore_depth("M4", 10.0, 8.0, min_engagement_diameters=float("nan")),
        lambda: b.counterbore_depth("M4", 10.0, 8.0, min_engagement_diameters=-0.5),
        lambda: b.counterbore_depth("M4", 10.0, 8.0, min_engagement_diameters=True),
        lambda: b.counterbore_depth("M7", 10.0, 8.0),
    ):
        with pytest.raises(ValueError):
            bad_call()
    assert time.monotonic() - t0 < 2.0, "OPUS-R12-3: counterbore_depth took too long on inf input"

    # 2. fixed_pin_hole_depth: only EL05 (negative depth = proud fixed pins) succeeds; loose-dowel actuators raise.
    assert b.fixed_pin_hole_depth(EL05) == pytest.approx(3.5)
    for loose_act in (RS03, RS06, RS02, RS00):
        with pytest.raises(ValueError, match="no fixed drive pins"):
            b.fixed_pin_hole_depth(loose_act)

    # 3. dowel_fit_note domain validation.
    for bad_call in (
        lambda: b.dowel_fit_note(5.0),
        lambda: b.dowel_fit_note(float("nan")),
        lambda: b.dowel_fit_note(float("inf")),
        lambda: b.dowel_fit_note(True),
        lambda: b.dowel_fit_note(4.0, circles=0),
        lambda: b.dowel_fit_note(4.0, circles=-1),
        lambda: b.dowel_fit_note(4.0, circles=1.5),  # type: ignore[arg-type]
        lambda: b.dowel_fit_note(4.0, circles=True),
        lambda: b.dowel_fit_note(3.0, located=False, torque_pins=False),
        lambda: b.dowel_fit_note(3.0, located=1),  # type: ignore[arg-type]
        lambda: b.dowel_fit_note(3.0, match_ream=1),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()

    # 4. waist.plate_tol finiteness & positivity validation.
    for bad_plate in (float("nan"), float("inf"), float("-inf"), 0.0, -4.0, True):
        with pytest.raises(ValueError):
            waist.plate_tol(bad_plate)

    # 5. through_bolt / nylon_through_bolt / self_tapping standard-thread domain guards.
    for bad_call in (
        lambda: b.through_bolt("M6", 6.0, head="pan"),
        lambda: b.through_bolt("M8", 6.0, head="pan"),
        lambda: b.through_bolt("M2", 4.0, head="flat"),
        lambda: b.through_bolt("M2.5", 4.0, head="flat"),
        lambda: b.through_bolt("M2", 4.0, head="button"),
        lambda: b.through_bolt("M2.5", 4.0, head="button"),
        lambda: b.nylon_through_bolt("M6", 8.0),
        lambda: b.nylon_through_bolt("M8", 8.0),
        lambda: b.self_tapping("M6", 4.0, 2.0, 5.0),
        lambda: b.self_tapping("M8", 4.0, 2.0, 5.0),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_r14_bolt_problems_catches_plugged_deep_dowel_and_screw_holes() -> None:
    """NEON-R13-2: cad.check.bolt_problems() must traverse the full driven output stack on L13+L14 (10.925 mm) and
    W06+W03+W04+W07 (21.050 mm), so plugging dowel holes on W03/W04/W07/L14 or output screw holes on W04/W07 fails."""
    from dataclasses import replace

    from cad import assembly, c3, check

    w_placed = assembly.place(assembly.lower_modules()["wheels"])
    assert check.bolt_problems(w_placed) == []
    loc_rs00 = c3.CONFIG.locate_rs00
    for pid in ("W03", "W04", "W07"):
        mut_dowel = tuple(
            replace(it, solid=b.plug_bores(it.solid, (3.0,), located=loc_rs00))
            if (it.part_id == pid and it.link == "left_wheel")
            else it
            for it in w_placed
        )
        probs = check.bolt_problems(mut_dowel)
        assert len(probs) == 3 and all(pid in p and "output pin" in p for p in probs), (pid, probs)
    for pid in ("W04", "W07"):
        mut_screw = tuple(
            replace(it, solid=b.plug_bores(it.solid, (3.4,))) if (it.part_id == pid and it.link == "left_wheel") else it
            for it in w_placed
        )
        probs = check.bolt_problems(mut_screw)
        assert len(probs) == 6 and all(pid in p and "output screw" in p for p in probs), (pid, probs)

    r_placed = assembly.placed_items()
    assert check.bolt_problems(r_placed) == []
    mut_l14 = tuple(
        replace(it, solid=b.plug_bores(it.solid, (3.0,), located=loc_rs00))
        if (it.part_id == "L14" and it.link == "left_foot")
        else it
        for it in r_placed
    )
    probs_l14 = check.bolt_problems(mut_l14)
    assert len(probs_l14) == 3 and all("L14" in p and "output pin" in p for p in probs_l14), probs_l14


def test_r14_dowel_worst_case_protrusion_and_counterbore_parity_and_guards() -> None:
    """NEON-R13-3, OPUS-R13-6, CARBON-R13-2, OPUS-R13-7, NEON-R13-5, CARBON-R13-3, OPUS-R13-5:
    - b.dowel() accounts for worst-case stack thinning (`through_tol`), rejects `capped=True` with `max_proud > 0`,
      and every live protruding joint stays within its declared `max_proud` and below adjacent screw head height.
    - b.counterbore_depth() rejects huge material (> 200 mm) in O(1) and honors `stack_tol` + `actuator` strip rules.
    - Fastener.__post_init__, waist.tab_screw/worst_case_engagement, through_bolt(grade=...), and full_thread() close
      all domain-validation and plain-str parity holes."""
    import time

    from cad import leg, waist, wheels
    from cad.lib.part import Fastener
    from spec.actuators import RS00, RS02, RS03, RS06

    # 1. b.dowel() worst-case stack-thinning & capped=True guards (NEON-R13-3, OPUS-R13-6).
    with pytest.raises(ValueError, match="capped=True"):
        b.dowel(RS00, 10.0, capped=True, max_proud=2.0)
    with pytest.raises(ValueError, match="spacer"):
        b.dowel(RS00, 5.0, spacer=6.0)
    # L14 stack with max_proud=2.0 must fail once through_tol is included (+2.302 mm > 2.0 mm).
    l13_thk = leg.FRONT_TAB_X - leg.ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height
    l13_tol = b.iso_2768_m_tol(l13_thk)
    l14_stack = l13_thk + leg.SOLE_SHEET
    with pytest.raises(ValueError, match="no stock dowel fits"):
        b.dowel(RS00, l14_stack, spacer=l13_thk, spacer_tol=l13_tol, through_tol=l13_tol + leg.TAB_UNDER, max_proud=2.0)
    # Every live protruding dowel joint meets worst-case thin-stack protrusion <= declared max_proud < adjacent head.
    live_protruding = [
        ("L05+L02", RS03, leg.ARM_OUT - leg.Y_MOUNT - RS03.geometry.output_height, leg.CNC_PAIR_TOL, 14, 1.2, 4.8),
        ("L05+L06", RS03, leg.ARM_OUT - leg.Y_MOUNT - RS03.geometry.output_height, leg.CNC_PAIR_TOL, 14, 1.2, 4.8),
        ("L12+L06", RS06, leg.ARM_OUT - leg.Y_MOUNT - RS06.geometry.output_height, leg.CNC_PAIR_TOL, 12, 1.2, 4.0),
        ("L13+L14", RS00, l14_stack, l13_tol + leg.TAB_UNDER, 16, 2.5, 3.0),
        ("W06+discs", RS00, wheels.OUTER - RS00.geometry.output_height, wheels.WHEEL_STACK_TOL, 26, 2.8, 3.5),
    ]
    for label, act, through, tol, length, cap_proud, head_h in live_protruding:
        wc_protrusion = length + b.DOWEL_LENGTH_TOL - act.geometry.output_pins.depth - (through - tol)
        assert wc_protrusion <= cap_proud + 1e-6, f"{label}: worst-case {wc_protrusion:.3f} > max_proud {cap_proud}"
        assert cap_proud < head_h, f"{label}: max_proud {cap_proud} >= adjacent screw head height {head_h}"

    # 2. counterbore_depth() O(1) upper bound & tolerance/strip-aware parity with output_screw() (CARBON-R13-2, OPUS-R13-7).
    t0 = time.monotonic()
    for huge in (200.1, 1e5, 1e6):
        with pytest.raises(ValueError, match="MAX_COUNTERBORE_MATERIAL"):
            b.counterbore_depth("M4", huge, 8.0)
    assert time.monotonic() - t0 < 0.5
    cb = b.counterbore_depth("M4", 11.10, 6.0, actuator=RS02, stack_tol=0.35)
    sp = b.output_screw(RS02, 11.10 - cb, counterbore=True, depth=6.0, stack_tol=0.35)
    assert sp.length == 10 and sp.washers == 0
    # Verify mismatched thread or torque_nm without actuator raises ValueError.
    with pytest.raises(ValueError):
        b.counterbore_depth("M3", 11.10, 6.0, actuator=RS02)
    with pytest.raises(ValueError):
        b.counterbore_depth("M4", 11.10, 6.0, torque_nm=1.3)

    # 3. Fastener.__post_init__ count, plain-str, and unthreaded-compound guards (NEON-R13-5, CARBON-R13-3, OPUS-R13-5).
    valid_screw = b.socket_head("M4", 5.0, 8.0)
    for bad_count in (0, -3, True, False, 1.5):
        with pytest.raises(ValueError):
            Fastener(valid_screw, bad_count, "test", torque_nm=1.3, threadlocker="Loctite 243")  # type: ignore[arg-type]
    for bad_fastener in (
        lambda: Fastener("ISO 4762 M4x12 socket head, 12.9", 1, "x", torque_nm="n/a", threadlocker="none"),
        lambda: Fastener("ISO 2338 dowel pin 3 m6 x 16", 1, "x", torque_nm=1.0, threadlocker="Loctite 603"),
        lambda: Fastener("M3 unthreaded nylon spacer, 6 mm", 1, "x", torque_nm=2.2, threadlocker="none"),
        lambda: Fastener("DIN 988 shim washer 6 x 12 x 1.0", 1, "x", torque_nm=1.0, threadlocker="none"),
        lambda: Fastener("PEM S-M4-0 self-clinching nut, installed by SendCutSend", 1, "x", torque_nm=1.5, threadlocker="none"),
        lambda: Fastener("M3 x 4 mm brass heat-set insert", 1, "x", torque_nm=0.4, threadlocker="none"),
        lambda: Fastener(b.dowel(RS03, 10.0), 1, "x", torque_nm="n/a", threadlocker="Loctite 243"),
        lambda: Fastener(b.dowel(RS03, 10.0), 1, "x", torque_nm="n/a", threadlocker="Loctite 222"),
        lambda: Fastener("ISO 2338 dowel pin 3 m6 x 16", 1, "x", torque_nm="n/a", threadlocker="Loctite 243"),
        lambda: Fastener(
            b.FastenerSpec("M3 unthreaded nylon spacer, 6 mm", length=6, thread="M3", kind="spacer", material="nylon"),
            1,
            "x",
            torque_nm="n/a",
            threadlocker="Loctite 243",
        ),
        lambda: Fastener("M3 unthreaded nylon spacer, 6 mm", 1, "x", torque_nm="n/a", threadlocker="Loctite 243"),
        lambda: Fastener("DIN 988 shim washer 6 x 12 x 1.0", 1, "x", torque_nm="n/a", threadlocker="Loctite 222"),
        lambda: Fastener(valid_screw, 1, "x", torque_nm=1.3, threadlocker="Loctite 603"),
        lambda: Fastener(b.through_bolt("M4", 6.0), 1, "x", torque_nm=2.2, threadlocker="Loctite 243"),
    ):
        with pytest.raises(ValueError):
            bad_fastener()

    # 4. waist.tab_screw / worst_case_engagement, through_bolt(grade=...), and full_thread() guards (NEON-R13-5).
    for bad_call in (
        lambda: waist.tab_screw(waist.TAB, 4.064, stack_tol=-1.0),
        lambda: waist.tab_screw(waist.TAB, -1.0, bounded=True),
        lambda: waist.tab_screw(-5.0, 4.064, bounded=True),
        lambda: waist.tab_screw(0.0, 4.064, bounded=True),
        lambda: waist.tab_screw(waist.TAB, 4.064, stack_tol=-0.1, bounded=True),
        lambda: waist.worst_case_engagement(waist.TabScrew(12, 3.175), 4.064, stack_tol=-0.1),
        lambda: waist.worst_case_engagement(waist.TabScrew(12, 3.175), -4.0),
        lambda: b.through_bolt("M4", 6.0, grade="bogus"),
        lambda: b.through_bolt("M4", 6.0, grade=""),
        lambda: b.full_thread("M4", 0.5),
        lambda: b.full_thread("M4", 2.1),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_r15_no_loctite_243_on_printed_parts_and_r14_guards() -> None:
    """NEON-R14-2, NEON-R14-5, CARBON-R14-3 & OPUS-R14-4:
    1. Zero fasteners clamping printed/MJF plastic parts (or plastic flanges) use Loctite 243 across assembly.everything().
    2. waist.plate_tol() delegates directly to b.astm_b209_plate_tol() across all stocked thicknesses and rejects out-of-range.
    3. b.dowel(), b.counterbore_depth(), and b.undersize_bores() enforce fail-closed guards.
    4. assets/arm_poses.json torques match live ArmGravity inertias and worst() compares unrounded torques."""
    import json
    from pathlib import Path

    import yaml

    from cad import assembly, waist
    from lowlevel.gravity import ArmGravity
    from spec.actuators import RS03
    from spec.robot import ARM_JOINTS
    from tools import arm_poses

    # 1. NEON-R14-2 & OPUS-R15-7: strict threadlocker allow-list for ALL printed/MJF/plastic-clamping fasteners
    #    and ALL brass heat-set insert joints across assembly.everything() (forbids ANY anaerobic threadlocker —
    #    222, 243, 271, 603, etc. — on brass heat-set inserts or plastic flanges, allowing Loctite 222 ONLY on the
    #    explicitly documented metal-thread clinch-nut and servo-horn joints per docs/build.md §4).
    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    allowed_loctite_222 = {
        "T07 down to P04's clinch nuts, from above",
        "H01 to pan servo horn",
        "H02 top yoke to tilt servo top horn",
        "H02 bottom yoke to tilt servo bottom horn",
    }
    brass_insert_uses = {"flat bar to X02", "H04 to H02"}
    violations = []
    seen_222: set[str] = set()
    for f in everything.fasteners:
        pids = set(assembly.PART_ID.findall(f.use))
        if f.on:
            pids.add(f.on)
        plastic_pids = [pid for pid in sorted(pids) if pid in parts and parts[pid].process in ("print", "mjf")]
        use_low = f.use.lower()
        is_insert = (
            f.use in brass_insert_uses
            or "heat-set insert" in str(f.spec).lower()
            or "insert" in use_low
        )
        is_plastic = bool(
            plastic_pids
            or "printed" in use_low
            or "gripper" in use_low
            or "realsense" in use_low
        )
        if is_insert:
            if f.threadlocker != "none":
                violations.append(("brass-insert", f.use, plastic_pids, f.threadlocker))
        elif is_plastic:
            if f.use in allowed_loctite_222:
                seen_222.add(f.use)
                if f.threadlocker != "Loctite 222":
                    violations.append(("expected-222", f.use, plastic_pids, f.threadlocker))
            elif f.threadlocker != "none":
                violations.append(("plastic-non-none", f.use, plastic_pids, f.threadlocker))
    assert seen_222 == allowed_loctite_222, f"allow-list drifted: {seen_222} != {allowed_loctite_222}"
    assert not violations, f"NEON-R14-2/OPUS-R15-7: plastic/insert threadlocker policy violations: {violations}"

    # 2. CARBON-R14-3: waist.plate_tol() parity with b.astm_b209_plate_tol() across every BOM stock thickness & out-of-range.
    repo = Path(__file__).resolve().parents[1]
    data = yaml.safe_load((repo / "bom" / "items.yaml").read_text())
    stock_inches: set[float] = set()
    for vendor in data["custom_parts"]["vendors"]["laser"]:
        for sizes in vendor["stock_in"].values():
            stock_inches.update(sizes)
    assert stock_inches
    for inch in sorted(stock_inches):
        mm = inch * 25.4
        assert waist.plate_tol(mm) == b.astm_b209_plate_tol(mm), (inch, mm)
    for out_of_range in (0.01, 0.1, 25.0, 500.0):
        with pytest.raises(ValueError):
            waist.plate_tol(out_of_range)

    # 3. NEON-R14-5: dowel(), counterbore_depth(), and undersize_bores() fail-closed guards.
    d_default = b.dowel(RS03, 10.0, spacer=4.0)
    assert d_default.stack_tol == pytest.approx(0.10), f"spacer > 0 must not silently drop spacer_tol: {d_default.stack_tol}"
    with pytest.raises(ValueError, match="through_tol"):
        b.dowel(RS03, 10.0, spacer=4.0, spacer_tol=0.30, through_tol=0.05)
    with pytest.raises(ValueError, match="capped"):
        b.dowel(RS03, 10.0, capped=1)  # type: ignore[arg-type]

    # Thin material (5.0 mm) must STILL validate invalid strip parameters instead of early-breaking out of the loop!
    with pytest.raises(ValueError, match="torque_nm"):
        b.counterbore_depth("M4", 5.0, 6.0, actuator=RS03, torque_nm=-5.0)
    with pytest.raises(ValueError, match="max_strip_ratio"):
        b.counterbore_depth("M4", 5.0, 6.0, actuator=RS03, max_strip_ratio=2.5)
    with pytest.raises(ValueError, match="min_engagement_diameters"):
        b.counterbore_depth("M4", 5.0, 6.0, actuator=RS03, min_engagement_diameters=float("nan"))
    with pytest.raises(ValueError, match="sort_length"):
        b.counterbore_depth("M4", 11.1, 6.0, sort_length=123)  # type: ignore[arg-type]

    plate = b.cut(b.box((-20.0, -20.0, 0.0), (20.0, 20.0, 4.0)), [b.cylinder((0, 0, -1), (0, 0, 5), 4.0)])
    for bad_stock in (0.0, -0.2, 4.0, 5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            b.undersize_bores(plate, (4.0,), stock=bad_stock)

    # 4. OPUS-R14-4: assets/arm_poses.json torques match live ArmGravity inertias and worst() compares raw floats.
    stored = json.loads(arm_poses.OUT.read_text())
    gravity = ArmGravity()
    for joint, entry in stored["worst"].items():
        load = {stored["side"]: stored["payload_kg"]} if entry["held"] else None
        assert round(abs(gravity.torques(entry["pose"], payload=load)[joint]), 3) == entry["torque"], joint
    assert any(j.name == "left_elbow" for j in ARM_JOINTS)


def test_r17_printed_part_screw_bearing_stress_and_require_washer_guards() -> None:
    """NEON-R16-1 / CARBON-R16-1 / OPUS-R16-1: mirror the plywood leg-hanger bearing rule across EVERY numeric-torque
    screw stack bearing on printed PA6-CF / PETG / MJF PA12 across assembly.everything(), and verify `require_washer`
    guards on screw_fit / socket_head / output_screw."""
    import math

    from cad import assembly, bench
    from spec.actuators import RS02, RS03

    # 1. General printed-part bearing-stress audit across assembly.everything().
    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    iso4762_dk = {"M2": 3.8, "M2.5": 4.5, "M3": 5.5, "M4": 7.0, "M5": 8.5, "M6": 10.0, "M8": 13.0}
    alu_head_seated_over_print = {
        "flat bar to X02",
        "X14 through X16 and X11 to the RS02 output",
    }
    checked_print_stacks: set[str] = set()
    checked_mjf_stacks: set[str] = set()

    for f in everything.fasteners:
        if not isinstance(f.torque_nm, (int, float)):
            continue
        pids = set(assembly.PART_ID.findall(f.use))
        if f.on:
            pids.add(f.on)
        plastic_parts = [parts[pid] for pid in sorted(pids) if pid in parts and parts[pid].process in ("print", "mjf")]
        if not plastic_parts:
            continue
        assert isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "screw", (f.use, f.spec)
        thread = f.spec.thread
        d_m = b.thread_diameter(thread) / 1000.0
        preload_strip = float(f.torque_nm) / (b.NUT_FACTOR_STRIP * d_m)
        preload_dry = float(f.torque_nm) / (b.NUT_FACTOR_CLAMP * d_m)

        if f.use in alu_head_seated_over_print:
            if f.use == "X14 through X16 and X11 to the RS02 output":
                # Aluminum X16 (Ø64 mm) distributes load across full printed X11 disc (Ø32.5 mm minus 6x Ø4.5 mm holes).
                x11_od = bench.ADAPTERS["RS02"].output_od
                x11_area = math.pi / 4.0 * (x11_od**2 - 6 * b.SCREWS["M4"].clearance**2)
                assert (6 * preload_strip) / x11_area < 15.0
            continue

        hole_d = b.SCREWS[thread].clearance
        outer_d = b.WASHER_OD[thread] if f.spec.washers >= 1 else (f.spec.head_dia or iso4762_dk[thread])
        bearing_area = math.pi / 4.0 * (outer_d**2 - hole_d**2)
        stress_strip_mpa = preload_strip / bearing_area
        stress_dry_mpa = preload_dry / bearing_area

        if any(p.process == "print" for p in plastic_parts):
            checked_print_stacks.add(f.use)
            assert f.spec.washers >= 1, (
                f"{f.use}: numeric-torque screw bearing on printed plastic must sit on a DIN 125 washer ({f.spec})"
            )
            assert stress_strip_mpa <= b.PRINT_BEARING_ALLOWABLE_STRIP_MPA, (
                f"{f.use}: printed PA6-CF/PETG bearing stress {stress_strip_mpa:.1f} MPa > "
                f"{b.PRINT_BEARING_ALLOWABLE_STRIP_MPA:g} MPa at K=0.14 ({f.spec})"
            )
            assert stress_dry_mpa <= b.PRINT_BEARING_ALLOWABLE_DRY_MPA, (
                f"{f.use}: printed PA6-CF/PETG bearing stress {stress_dry_mpa:.1f} MPa > "
                f"{b.PRINT_BEARING_ALLOWABLE_DRY_MPA:g} MPa at K=0.20 ({f.spec})"
            )
            # Counterfactual: dropping the washer would push bearing stress well above the 30 MPa PA6-CF limit.
            bare_area = math.pi / 4.0 * (iso4762_dk[thread] ** 2 - hole_d**2)
            assert preload_strip / bare_area > b.PRINT_BEARING_ALLOWABLE_STRIP_MPA, (
                f"{f.use}: expected bare head to exceed {b.PRINT_BEARING_ALLOWABLE_STRIP_MPA:g} MPa"
            )
        else:
            checked_mjf_stacks.add(f.use)
            assert f.threadlocker == "none", f"{f.use}: MJF PA12 numeric-torque joint must be dry"
            assert f.spec.washers >= 1, (
                f"{f.use}: OPUS-R17-2 numeric-torque screw bearing on MJF PA12 must sit on a DIN 125 washer ({f.spec})"
            )
            assert stress_strip_mpa <= b.MJF_PA12_BEARING_ALLOWABLE_STRIP_MPA, (
                f"{f.use}: MJF PA12 bearing stress {stress_strip_mpa:.1f} MPa > "
                f"{b.MJF_PA12_BEARING_ALLOWABLE_STRIP_MPA:g} MPa at K=0.14 ({f.spec})"
            )
            assert stress_dry_mpa <= b.MJF_PA12_BEARING_ALLOWABLE_DRY_MPA, (
                f"{f.use}: MJF PA12 dry bearing stress {stress_dry_mpa:.1f} MPa > "
                f"{b.MJF_PA12_BEARING_ALLOWABLE_DRY_MPA:g} MPa at K=0.20 ({f.spec})"
            )
            # Sourced PA12 MJF compressive yield (~50 MPa) gives SF >= 2.0 at dry K=0.20 and >= 1.67 at K=0.14.
            assert b.MJF_PA12_COMPRESSIVE_YIELD_MPA / stress_dry_mpa >= 2.0
            assert b.MJF_PA12_COMPRESSIVE_YIELD_MPA / stress_strip_mpa >= 1.66
            # Counterfactual: dropping the DIN 125 washer pushes bare M3 heads past MJF PA12 compressive yield.
            bare_area = math.pi / 4.0 * (iso4762_dk[thread] ** 2 - hole_d**2)
            assert preload_strip / bare_area > b.MJF_PA12_COMPRESSIVE_YIELD_MPA, (
                f"{f.use}: expected bare head to exceed PA12 yield at K=0.14"
            )

    assert checked_print_stacks == {
        "X02 to the RS03 output",
        "X02 through X11 to the RS02 output",
        "X02 through X10 to the RS06 output",
        "X02 to X12",
    }
    assert checked_mjf_stacks == {"RealSense D435i to H02", "H04 to H02"}

    # 2. Structural require_washer guards on screw_fit, socket_head, and output_screw.
    # Bare M4x12 has +0.8 mm longer engagement on grip=6.2/depth=6.85, so require_washer=True must force washer=True.
    bare_len, bare_w = b.screw_fit("M4", bench.OUTPUT_FLOOR, bench.X12_SCREW_ROOM, True, stack_tol=bench.PRINT_TOL)
    req_len, req_w = b.screw_fit(
        "M4", bench.OUTPUT_FLOOR, bench.X12_SCREW_ROOM, True, stack_tol=bench.PRINT_TOL, require_washer=True
    )
    assert bare_len == 12 and bare_w is False
    assert req_len == 12 and req_w is True

    spec_req = b.socket_head("M4", bench.OUTPUT_FLOOR, bench.X12_SCREW_ROOM, stack_tol=bench.PRINT_TOL, require_washer=True)
    assert spec_req.washers == 1 and "DIN 125 washer" in spec_req

    rs02_req = b.output_screw(
        RS02,
        bench.OUTPUT_FLOOR + bench.RS02_SPACER_T,
        stack_tol=2 * bench.PRINT_TOL,
        sort_length=True,
        torque_nm=bench.BENCH_OUTPUT_TORQUE,
        max_strip_ratio=0.50,
        require_washer=True,
    )
    assert rs02_req.washers == 1 and rs02_req.length == 16 and "DIN 125 washer" in rs02_req

    for bad_call in (
        lambda: b.screw_fit("M4", 6.2, 6.85, False, require_washer=True),
        lambda: b.screw_fit("M4", 6.2, 6.85, True, require_washer=1),  # type: ignore[arg-type]
        lambda: b.screw_fit("M4", 6.2, 6.85, 1),  # type: ignore[arg-type]
        lambda: b.screw_fit("M2.5", 3.0, 6.0, True, require_washer=True),
        lambda: b.socket_head("M4", 6.2, 6.85, seat=7.6, require_washer=True),
        lambda: b.socket_head("M4", 6.2, 6.85, require_washer="yes"),  # type: ignore[arg-type]
        lambda: b.output_screw(RS03, 6.2, counterbore=True, require_washer=True),
        lambda: b.output_screw(RS03, 6.2, require_washer=1),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_r17_render_callouts_part_fastener_validation_fab_solid_and_stale_prune(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEON-R16-3 / CARBON-R16-3 / CARBON-R16-4:
    1. render._extract_callout_rows() fails closed on missing slots, free holes, located pilots, 3-pin circles,
       and declared H7 reamed pilots, and enforces coaxial + coplanar 3-pin matching (preventing orthogonal H7 hijacking).
    2. Part.tolerance_tier and Fastener.(spec, use, sided, loose, order, on) enforce strict constructor validation.
    3. Part.fab_solid verifies locating-slot and free-hole counts even when d in part.reamed (L01/L02).
    4. export.write_part_files() prunes stale .step and .png files alongside .dxf and .pdf."""
    import math
    from dataclasses import replace

    import cadquery as cq

    from cad import assembly, export, leg
    from cad.lib.part import Assembly, Fastener, Part
    from cad.lib.render import _extract_callout_rows

    box = b.box((-25.0, -25.0, 0.0), (25.0, 25.0, 10.0))

    # 1a. _extract_callout_rows() must fail closed on missing located, 3-pin, and reamed features (never emit "(0x)").
    for broken_part, pat in (
        (Part("Z1", "Missing located slot", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True), "locating slot"),
        (Part("Z2", "Missing 3-pin circle", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False), "3-pin dowel circle"),
        (Part("Z3", "Missing H7 bore", "base", box, "6061-T6", "cnc", reamed=(19.0,)), "19 H7 reamed bore"),
    ):
        with pytest.raises(ValueError, match=pat):
            _extract_callout_rows(broken_part, box)

    # Located solid with slot only (no free hole) -> fails closed on missing free hole.
    slot_w = b.LOCATING_SLOT_WIDTH[4.0][0]
    p0 = (12.0, 0.0)
    p1 = (-6.0, 12.0 * math.sqrt(3.0) / 2.0)
    p2 = (-6.0, -12.0 * math.sqrt(3.0) / 2.0)
    slot_plane = cq.Plane(origin=(p1[0], p1[1], -0.5), xDir=(p0[0] - p1[0], p0[1] - p1[1], 0.0), normal=(0, 0, 1))
    slot_cut = cq.Workplane(slot_plane).slot2D(b.LOCATING_SLOT + slot_w, slot_w).extrude(11.0).val()
    with_slot_only = b.cut(box, [slot_cut, b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8)])
    with pytest.raises(ValueError, match="free pin hole"):
        _extract_callout_rows(
            Part("Z4", "Missing free", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True),
            with_slot_only,
        )
    # Located solid with slot + free hole, missing round pilot -> fails closed on missing round pilot.
    with_slot_and_free = b.cut(box, [slot_cut, b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0 + b.FREE_PIN_OPEN)])
    with pytest.raises(ValueError, match="round dowel pilot"):
        _extract_callout_rows(
            Part("Z5", "Missing round pilot", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True),
            with_slot_and_free,
        )
    # Located solid with 2 locating slots when n_loc == 1 (1 round pilot, 1 free hole) -> fails closed on slot count!
    extra_slot_plane = cq.Plane(origin=(0.0, 16.0, -0.5), xDir=(1.0, 0.0, 0.0), normal=(0, 0, 1))
    extra_slot_cut = cq.Workplane(extra_slot_plane).slot2D(b.LOCATING_SLOT + slot_w, slot_w).extrude(11.0).val()
    with_extra_slot = b.cut(
        box,
        [slot_cut, extra_slot_cut, b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8), b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0 + b.FREE_PIN_OPEN)],
    )
    with pytest.raises(ValueError, match="locating slot"):
        _extract_callout_rows(
            Part("Z5B", "Extra locating slot", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True),
            with_extra_slot,
        )

    # 1b. CARBON-R16-4: stepped block with vertical PCD 24.0 mm 3-pin pilots (z=0..10) + orthogonal horizontal 8 mm-deep
    #     4 H7 zero-pin pilot at (-6, 0, 23) whose 3D Euclidean distance to p1 & p2 equals the 20.785 mm equilateral chord.
    stepped = b.union([box, b.box((-10.0, -10.0, 10.0), (-2.0, 10.0, 28.0))])
    # Cut orthogonal horizontal bore FIRST so it precedes p0 in B-Rep face iteration order!
    stepped_fab = b.cut(
        stepped,
        [
            b.cylinder((-10.5, 0.0, 23.0), (-1.5, 0.0, 23.0), 3.8),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
        ],
    )
    stepped_part = Part(
        "Z6",
        "Stepped 3-pin plus orthogonal H7",
        "base",
        stepped,
        "6061-T6",
        "cnc",
        reamed=(4.0,),
        dowel_fit=(4.0,),
        dowel_located=False,
    )
    rows = {r[0]: r for r in _extract_callout_rows(stepped_part, stepped_fab)}
    assert "3-pin dowel pilots (3x)" in rows and "PCD 24.00 mm" in rows["3-pin dowel pilots (3x)"][1]
    assert "4 H7 zero-pin pilot (1x)" in rows
    assert "depth 8 mm" in rows["4 H7 zero-pin pilot (1x)"][1]
    assert "(-6.0, 0.0, 23.0)" in rows["4 H7 zero-pin pilot (1x)"][2]

    # Orthogonal-axis coplanar decoy (p1, p2 along Z at z=5 + horizontal X-axis bore centered at p0=(12, 0, 5)):
    # 0.0 mm axial offset & 20.785 mm equilateral in XY -> ONLY the axis-parallelism guard catches it!
    ortho_coplanar_solid = b.union([b.box((-15.0, -16.0, 0.0), (4.0, 16.0, 10.0)), b.box((8.0, -6.0, 0.0), (16.0, 6.0, 10.0))])
    ortho_coplanar_fab = b.cut(
        ortho_coplanar_solid,
        [
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            b.cylinder((7.5, 0.0, 5.0), (16.5, 0.0, 5.0), 3.8),
        ],
    )
    with pytest.raises(ValueError, match="3-pin dowel circle"):
        _extract_callout_rows(
            Part("Z6B", "Orthogonal coplanar decoy", "base", ortho_coplanar_solid, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False),
            ortho_coplanar_fab,
        )

    # Parallel-axis but non-coplanar decoy (p1, p2 along Z at z=5 + Z-axis bore at p0 XY=(12, 0) lifted to z=18..28):
    # parallel axes & 20.785 mm equilateral in XY, 18.0 mm axial offset -> ONLY the coplanarity guard catches it!
    lifted_step = b.union([box, b.box((6.0, -6.0, 10.0), (18.0, 6.0, 28.0))])
    non_coplanar_fab = b.cut(
        lifted_step,
        [
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            b.cylinder((*p0, 18.0), (*p0, 28.5), 3.8),
        ],
    )
    with pytest.raises(ValueError, match="3-pin dowel circle"):
        _extract_callout_rows(
            Part("Z7", "Non-coplanar 3-pin", "base", lifted_step, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False),
            non_coplanar_fab,
        )

    # Declared 4 H7 reamed bore missing among leftover pilots when 4.0 is also in dowel_fit -> raises ValueError.
    only_3pin_fab = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
        ],
    )
    with pytest.raises(ValueError, match="4 H7 reamed bore missing"):
        _extract_callout_rows(stepped_part, only_3pin_fab)

    # 2. Constructor validation on Part.tolerance_tier and Fastener.(spec, use, sided, loose, order, on).
    for ok_tier in ("", "±0.02 mm", "±0.05 mm", "±0.10 mm"):
        Part("Z8", "Valid tier", "base", box, "6061-T6", "cnc", tolerance_tier=ok_tier)
    for bad_tier in ("bogus", "±0.50 mm", "0.02 mm", None, 0.02):
        with pytest.raises(ValueError, match="tolerance_tier"):
            Part("Z8", "Bad tier", "base", box, "6061-T6", "cnc", tolerance_tier=bad_tier)  # type: ignore[arg-type]

    valid_screw = b.socket_head("M4", 5.0, 8.0)
    for ok_order in (None, 1, 2, 3, 4):
        Fastener(valid_screw, 1, "valid use", order=ok_order, torque_nm=1.3, threadlocker="Loctite 243")
    for bad_fastener in (
        lambda: Fastener("", 1, "valid use", torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener("   ", 1, "valid use", torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, "", torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, "   ", torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, 123, torque_nm=1.3, threadlocker="Loctite 243"),  # type: ignore[arg-type]
        lambda: Fastener(valid_screw, 1, "valid", sided=1, torque_nm=1.3, threadlocker="Loctite 243"),  # type: ignore[arg-type]
        lambda: Fastener(valid_screw, 1, "valid", loose=0, torque_nm=1.3, threadlocker="Loctite 243"),  # type: ignore[arg-type]
        lambda: Fastener(valid_screw, 1, "valid", order=0, torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, "valid", order=5, torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, "valid", order=True, torque_nm=1.3, threadlocker="Loctite 243"),  # type: ignore[arg-type]
        lambda: Fastener(valid_screw, 1, "valid", on="", torque_nm=1.3, threadlocker="Loctite 243"),
        lambda: Fastener(valid_screw, 1, "valid", on="  ", torque_nm=1.3, threadlocker="Loctite 243"),
    ):
        with pytest.raises(ValueError):
            bad_fastener()

    # 3. CARBON-R16-4: Part.fab_solid checks locating slots & free holes even when d in part.reamed (L01/L02).
    l01 = next(p for p in leg.hip_yaw_link(locate_hip_yaw=False).parts if p.id == "L01")
    l02 = next(p for p in leg.hip_roll_link(locate_hip_roll=False, locate_hip_pitch=False).parts if p.id == "L02")
    with pytest.raises(ValueError, match="locating slot"):
        _ = replace(l01, dowel_located=True).fab_solid
    with pytest.raises(ValueError, match="locating slot"):
        _ = replace(l02, dowel_located=(False, True)).fab_solid
    l01_loc = next(p for p in leg.hip_yaw_link(locate_hip_yaw=True).parts if p.id == "L01")
    assert l01_loc.fab_solid.isValid()
    with pytest.raises(ValueError, match="expected at least 4 full-circle bores"):
        _ = replace(l01_loc, dowel_located=False).fab_solid
    # Solid with 4 round 4 mm bores (passes min_counts={4.0: 4}) plus a stray locating slot -> rejected when located=False.
    four_round_plus_slot = b.cut(
        box,
        [
            slot_cut,
            b.cylinder((*p0, -0.5), (*p0, 10.5), 4.0),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0),
            b.cylinder((0.0, 0.0, -0.5), (0.0, 0.0, 10.5), 4.0),
            b.cylinder((0.0, -18.0, -0.5), (0.0, -18.0, 10.5), 4.0),
        ],
    )
    with pytest.raises(ValueError, match="expected 0 locating slot"):
        _ = Part(
            "Z9A", "Stray slot", "base", four_round_plus_slot, "6061-T6", "cnc", reamed=(4.0,), dowel_fit=(4.0,), dowel_located=False
        ).fab_solid
    # Solid with 1 round 4 mm + 1 locating slot but NO free 4.2 mm hole -> fails closed in fab_solid.
    slot_no_free = b.cut(box, [slot_cut, b.cylinder((*p0, -0.5), (*p0, 10.5), 4.0)])
    with pytest.raises(ValueError, match="free pin hole"):
        _ = Part("Z9", "Slot no free", "base", slot_no_free, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True).fab_solid

    # 4. CARBON-R16-3: write_part_files() prunes stale .step, .png, .dxf, and .pdf files cleanly.
    mini_out = tmp_path / "mini_out"
    (mini_out / "step").mkdir(parents=True)
    (mini_out / "dxf").mkdir(parents=True)
    (mini_out / "drawings").mkdir(parents=True)
    (mini_out / "step" / "L16_L.step").write_text("STALE")
    (mini_out / "step" / "L16_R.step").write_text("STALE")
    (mini_out / "dxf" / "L16_L.dxf").write_text("STALE")
    (mini_out / "drawings" / "L16.pdf").write_bytes(b"STALE")
    (mini_out / "drawings" / "L16.png").write_bytes(b"STALE")
    (mini_out / "drawings" / "Z9.png").write_bytes(b"KEEP_ACTIVE")

    mini_part = Part("Z9", "Mini part", "base", box, "6061-T6", "cnc", sided=False)
    mini_asm = Assembly(parts=[mini_part])
    monkeypatch.setattr(export, "OUT", mini_out)
    monkeypatch.setattr(assembly, "everything", lambda: mini_asm)
    monkeypatch.setattr(assembly, "robot", lambda: mini_asm)
    export.write_part_files(drawings=False)

    assert (mini_out / "step" / "Z9.step").exists()
    assert not (mini_out / "step" / "L16_L.step").exists()
    assert not (mini_out / "step" / "L16_R.step").exists()
    assert not (mini_out / "dxf" / "L16_L.dxf").exists()
    assert not (mini_out / "drawings" / "L16.pdf").exists()
    assert not (mini_out / "drawings" / "L16.png").exists()
    assert (mini_out / "drawings" / "Z9.png").read_bytes() == b"KEEP_ACTIVE"


def test_r18_section3_print_settings_table_parity_with_parts_csv() -> None:
    """NEON-R17-1: docs/build.md Section 3 Print Settings cell must agree with cad/bench.py, cad/out/parts.csv,
    and docs/build.md Section 1 on every 100% infill part, every PA6-CF / MJF PA12 fallback part (X02, X10, X11),
    X13's 4-wall/30% override, and the remaining 5-wall/40% gyroid PETG parts."""
    import csv
    import re

    from cad import export

    build_md = (export.REPO / "docs" / "build.md").read_text()
    sec1 = build_md.split("## 1. Regenerate the build files")[1].split("## 2. ")[0]
    sec3 = build_md.split("## 3. Getting the custom parts made")[1].split("## 4. ")[0]
    print_row = next(line for line in sec3.splitlines() if line.startswith("| Print |"))
    cells = [c.strip() for c in print_row.strip("|").split("|")]
    assert len(cells) == 4, cells
    settings = cells[3]
    assert "is the exception" not in settings, "NEON-R17-1: T07 is not the sole 100% infill exception"

    with (export.OUT / "parts.csv").open() as fh:
        printed = [row for row in csv.DictReader(fh) if row["process"] == "print"]
    assert printed

    pa6_ids = {row["id"] for row in printed if row["material"] == "PA6-CF"}
    infill100_ids = {row["id"] for row in printed if "100% infill" in row["notes"]}
    assert pa6_ids == {"X02", "X10", "X11"}
    assert infill100_ids == {"X02", "X10", "X11", "T07"}

    sentences = re.split(r"\.\s+", settings)
    for pid in sorted(pa6_ids):
        assert re.search(rf"\b{pid}\b", sec1), f"Section 1 missing PA6-CF/MJF part {pid}"
        assert any(
            re.search(rf"\b{pid}\b", s) and "PA6-CF" in s and "100% infill" in s and "MJF PA12" in s
            for s in sentences
        ), f"NEON-R17-1: Section 3 Print Settings must cover {pid} as PA6-CF 100% infill with MJF PA12 fallback: {settings}"

    for pid in sorted(infill100_ids):
        assert any(
            re.search(rf"\b{pid}\b", s) and "100% infill" in s for s in sentences
        ), f"NEON-R17-1: Section 3 Print Settings missing 100% infill for {pid}: {settings}"

    for row in printed:
        m = re.search(r"(\d+ walls, \d+% infill)", row["notes"])
        if m:
            override = m.group(1)
            assert any(
                re.search(rf"\b{row['id']}\b", s) and override in s for s in sentences
            ), f"NEON-R17-1: Section 3 Print Settings missing {override!r} for {row['id']}: {settings}"

    remaining = {row["id"] for row in printed} - infill100_ids - {"X13"}
    assert remaining == {"X03", "X06"}
    for pid in sorted(remaining):
        assert any(
            re.search(rf"\b{pid}\b", s) and "5 walls, 40% gyroid" in s for s in sentences
        ), f"NEON-R17-1: Section 3 Print Settings missing 5 walls, 40% gyroid for {pid}: {settings}"


def test_r18_fail_closed_unpaired_half_arcs_pilots_and_tolerance_tier() -> None:
    """NEON-R17-2, CARBON-R17-2, CARBON-R17-3 & OPUS-R17-3:
    1. verify_located_dowel_features(), Part.fab_solid, plug_bores(located=True), and render._extract_callout_rows()
       all fail closed on unpaired 180° locating-slot half-arcs (lone half-arc and wrong-length slot, for both
       want=0 and want=1).
    2. undersize_bores() / Part.fab_solid reject pre-existing pilot-sized bores (Ø3.80 mm) for both reamed=()
       and reamed=(4.0,), and _extract_callout_rows() fails closed on unaccounted leftover pilot bores when
       dia not in part.reamed as well as stray slots when n_loc == 0.
    3. Part.__post_init__ rejects tolerance_tier on non-CNC parts and conflicting tolerance_tier on dowel_fit parts."""
    import math

    import cadquery as cq

    from cad.lib.part import Part
    from cad.lib.render import _extract_callout_rows

    box = b.box((-25.0, -25.0, 0.0), (25.0, 25.0, 10.0))
    slot_w = b.LOCATING_SLOT_WIDTH[4.0][0]
    p0 = (12.0, 0.0)
    p1 = (-6.0, 12.0 * math.sqrt(3.0) / 2.0)
    p2 = (-6.0, -12.0 * math.sqrt(3.0) / 2.0)

    slot_plane = cq.Plane(origin=(p1[0], p1[1], -0.5), xDir=(p0[0] - p1[0], p0[1] - p1[1], 0.0), normal=(0, 0, 1))
    slot_cut = cq.Workplane(slot_plane).slot2D(b.LOCATING_SLOT + slot_w, slot_w).extrude(11.0).val()
    # Edge-centered cylinder produces an exact 180° concave half-cylinder (span == pi) at diameter slot_w = 4.035 mm.
    lone_half_arc_cut = b.cylinder((25.0, 0.0, -0.5), (25.0, 0.0, 10.5), slot_w)
    # Wrong-length slot (sep = 1.0 mm != LOCATING_SLOT = 0.3 mm) produces 2 unpaired 180° half-arcs at 4.035 mm.
    wrong_slot_plane = cq.Plane(origin=(0.0, -18.0, -0.5), xDir=(1.0, 0.0, 0.0), normal=(0, 0, 1))
    wrong_slot_cut = cq.Workplane(wrong_slot_plane).slot2D(1.0 + slot_w, slot_w).extrude(11.0).val()

    # 1a. OPUS-R17-3 case 1: want=0 (dowel_located=False) + lone 180° half-arc at 4.035 mm.
    three_pin_plus_arc = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 4.0),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 4.0),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0),
            lone_half_arc_cut,
        ],
    )
    three_pin_fab_plus_arc = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            lone_half_arc_cut,
        ],
    )
    with pytest.raises(ValueError, match=r"half-arcs"):
        b.verify_located_dowel_features(three_pin_plus_arc, {4.0: 0})
    p_want0 = Part("Z10", "3-pin plus lone arc", "base", three_pin_plus_arc, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False)
    with pytest.raises(ValueError, match=r"half-arcs"):
        _ = p_want0.fab_solid
    with pytest.raises(ValueError, match=r"half-arcs"):
        _extract_callout_rows(p_want0, three_pin_fab_plus_arc)
    # Stray complete slot when n_loc == 0 also fails closed in _extract_callout_rows().
    three_pin_fab_plus_slot = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            cq.Workplane(cq.Plane(origin=(0.0, -18.0, -0.5), xDir=(1.0, 0.0, 0.0), normal=(0, 0, 1)))
            .slot2D(b.LOCATING_SLOT + slot_w, slot_w)
            .extrude(11.0)
            .val(),
        ],
    )
    with pytest.raises(ValueError, match=r"expected 0 locating slot"):
        _extract_callout_rows(p_want0, three_pin_fab_plus_slot)

    # 1b. OPUS-R17-3 case 2 + NEON-R17-2 + CARBON-R17-2: want=1 (valid slot) + stray lone half-arc (3 arcs)
    #     OR wrong-length slot (4 arcs) — slot_count == 1 == want, so ONLY the half-arc count guard catches it!
    for label, stray_cut in (("lone_arc", lone_half_arc_cut), ("wrong_len_slot", wrong_slot_cut)):
        loc_solid = b.cut(
            box,
            [
                slot_cut,
                b.cylinder((*p0, -0.5), (*p0, 10.5), 4.0),
                b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0 + b.FREE_PIN_OPEN),
                stray_cut,
            ],
        )
        loc_fab = b.cut(
            box,
            [
                slot_cut,
                b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
                b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0 + b.FREE_PIN_OPEN),
                stray_cut,
            ],
        )
        with pytest.raises(ValueError, match=r"half-arcs"):
            b.verify_located_dowel_features(loc_solid, {4.0: 1})
        p_want1 = Part(
            "Z11", f"Located plus {label}", "base", loc_solid, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=True
        )
        with pytest.raises(ValueError, match=r"half-arcs"):
            _ = p_want1.fab_solid
        with pytest.raises(ValueError, match=r"half-arcs"):
            b.plug_bores(loc_solid, (4.0,), expected_counts={4.0: 1}, located=True)
        with pytest.raises(ValueError, match=r"half-arcs"):
            b.plug_bores(loc_solid, (4.0,), located=True)
        with pytest.raises(ValueError, match=r"half-arcs"):
            _extract_callout_rows(p_want1, loc_fab)

    # 2. CARBON-R17-2 + NEON-R17-2: pre-existing pilot-sized Ø3.80 mm bores in solid & leftover pilots in fab_solid.
    pre_pilot_3pin = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 4.0),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 4.0),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 4.0),
            b.cylinder((-18.0, -18.0, -0.5), (-18.0, -18.0, 10.5), 3.8),
        ],
    )
    with pytest.raises(ValueError, match="pre-existing pilot-sized bore"):
        _ = Part(
            "Z12A", "Pre-pilot no reamed", "base", pre_pilot_3pin, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False
        ).fab_solid
    pre_pilot_reamed = b.cut(
        pre_pilot_3pin,
        [b.cylinder((0.0, 18.0, -0.5), (0.0, 18.0, 10.5), 4.0)],
    )
    with pytest.raises(ValueError, match="pre-existing pilot-sized bore"):
        _ = Part(
            "Z12B",
            "Pre-pilot with reamed",
            "base",
            pre_pilot_reamed,
            "6061-T6",
            "cnc",
            reamed=(4.0,),
            dowel_fit=(4.0,),
            dowel_located=False,
        ).fab_solid
    fab_extra_pilot = b.cut(
        box,
        [
            b.cylinder((*p0, -0.5), (*p0, 10.5), 3.8),
            b.cylinder((*p1, -0.5), (*p1, 10.5), 3.8),
            b.cylinder((*p2, -0.5), (*p2, 10.5), 3.8),
            b.cylinder((-18.0, -18.0, -0.5), (-18.0, -18.0, 10.5), 3.8),
        ],
    )
    with pytest.raises(ValueError, match="unaccounted"):
        _extract_callout_rows(
            Part("Z12C", "Extra pilot", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False),
            fab_extra_pilot,
        )

    # 3. NEON-R17-2 + CARBON-R17-3: Part.__post_init__ rejects conflicting tolerance_tier on dowel_fit & non-CNC parts.
    Part("Z13OK", "Dowelled 0.02 tier", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False, tolerance_tier="±0.02 mm")
    for bad_tier in ("±0.05 mm", "±0.10 mm"):
        with pytest.raises(ValueError, match="dowelled CNC part requires"):
            Part(
                "Z13A", "Conflicting dowel tier", "base", box, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False, tolerance_tier=bad_tier
            )
    for non_cnc_proc, mat in (("laser", "6061-T6"), ("sheet", "5052-H32"), ("mjf", "PA12 MJF"), ("print", "PETG")):
        with pytest.raises(ValueError, match="only valid on CNC parts"):
            Part("Z13B", "Non-CNC tier", "base", box, mat, non_cnc_proc, tolerance_tier="±0.05 mm")






