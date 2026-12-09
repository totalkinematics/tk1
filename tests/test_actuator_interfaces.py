"""Every actuator number the brackets rely on must be present in RobStride's own STEP model."""

from __future__ import annotations

import pytest

from cad.lib import vendor
from spec.actuators import ACTUATORS, Actuator, BoltCircle, PinCircle

pytestmark = pytest.mark.cad

TAP_DRILL = {"M3": 2.5, "M4": 3.3}
ANGLE_TOL = 0.2


def angular_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def assert_circle_in_step(
    actuator: Actuator, circle: BoltCircle | PinCircle, diameter: float, label: str
) -> None:
    holes = vendor.holes_on_circle(actuator.geometry.step, circle.pcd, diameter / 2.0)
    found = [h.angle for h in holes]
    for wanted in circle.angles:
        assert any(angular_gap(wanted, f) < ANGLE_TOL for f in found), (
            f"{actuator.model} {label}: no Ø{diameter} hole at {wanted:.1f}° on PCD {circle.pcd}. STEP has {found}"
        )


@pytest.mark.parametrize("actuator", ACTUATORS.values(), ids=ACTUATORS.keys())
def test_body_bolt_circle_matches_step(actuator: Actuator) -> None:
    bolts = actuator.geometry.body_bolts
    assert_circle_in_step(actuator, bolts, TAP_DRILL[bolts.thread], "body bolts")
    holes = vendor.holes_on_circle(actuator.geometry.step, bolts.pcd, TAP_DRILL[bolts.thread] / 2.0)
    opening = max(h.z1 for h in holes)
    assert abs(opening) < 0.6, f"{actuator.model}: body threads open at z={opening}, not at the mounting face"


@pytest.mark.parametrize("actuator", ACTUATORS.values(), ids=ACTUATORS.keys())
def test_output_bolt_circle_matches_step(actuator: Actuator) -> None:
    bolts = actuator.geometry.output_bolts
    tap = 3.2 if actuator.model == "EL05" else TAP_DRILL[bolts.thread]
    assert_circle_in_step(actuator, bolts, tap, "output bolts")
    holes = vendor.holes_on_circle(actuator.geometry.step, bolts.pcd, tap / 2.0)
    opening = max(h.z1 for h in holes)
    assert abs(opening - actuator.geometry.output_height) < 0.6, (
        f"{actuator.model}: output threads open at z={opening}, spec says {actuator.geometry.output_height}"
    )


@pytest.mark.parametrize(
    "actuator", [a for a in ACTUATORS.values() if a.geometry.output_pins], ids=lambda a: a.model
)
def test_output_pin_circle_matches_step(actuator: Actuator) -> None:
    pins = actuator.geometry.output_pins
    assert pins is not None
    assert_circle_in_step(actuator, pins, pins.diameter, "output pins")


@pytest.mark.parametrize("actuator", ACTUATORS.values(), ids=ACTUATORS.keys())
def test_envelope_contains_step(actuator: Actuator) -> None:
    box = vendor.load(actuator.geometry.step).BoundingBox()
    geometry = actuator.geometry
    reach = max(abs(box.xmin), box.xmax, abs(box.ymin), box.ymax)
    assert reach <= geometry.envelope_od / 2.0 + 0.3, f"{actuator.model}: STEP reaches r={reach}"
    assert -box.zmin <= geometry.body_length + 0.3, f"{actuator.model}: STEP is {-box.zmin} long"
    assert box.zmax <= max(geometry.output_height, 0.0) + 3.2, (
        f"{actuator.model}: STEP front reaches z={box.zmax}"
    )


@pytest.mark.parametrize(
    "actuator", [a for a in ACTUATORS.values() if a.geometry.rear_bolts], ids=lambda a: a.model
)
def test_rear_bolt_circle_matches_step(actuator: Actuator) -> None:
    bolts = actuator.geometry.rear_bolts
    assert bolts is not None
    assert_circle_in_step(actuator, bolts, TAP_DRILL[bolts.thread], "rear bolts")


@pytest.mark.parametrize("actuator", ACTUATORS.values(), ids=ACTUATORS.keys())
def test_mirrored_bracket_fits_a_real_actuator(actuator: Actuator) -> None:
    """Right-side brackets are mirror images. They fit only if dowels sit midway between or on the output screws."""
    pins = actuator.geometry.output_pins
    if pins is None or pins.count == 0:
        return
    bolts = actuator.geometry.output_bolts
    pitch = 360.0 / bolts.count
    offset = (pins.first_angle - bolts.first_angle) % pitch
    assert min(offset, pitch - offset) < 0.5 or abs(offset - pitch / 2) < 0.5, (
        f"{actuator.model}: dowels are {offset:.1f} degrees from a screw, so a mirrored bracket would not fit"
    )


OPEN_DEPTHS = {
    "RS02": "TKM-1: 6.0 mm in the STEP, 7 minimum on the drawing. At 6.0 A01's flat heads have no stock length, so C3 "
    "measures the order-1 RS02 before order 2 cuts A01 and A02; set the measured depth then and drop this mark",
    "RS06": "TKM-1: 4.7 mm in the STEP, 6 on the drawing. At 4.7 L06's ankle screws have no stock length, so C3 "
    "measures the order-2 RS06 before L06 or X10 is made; set the measured depth then and drop this mark",
}
"""Output threads the vendor's STEP and drawing disagree on, open until a depth gauge settles them on a real unit."""


@pytest.mark.parametrize(
    "actuator",
    [
        pytest.param(
            a,
            marks=pytest.mark.xfail(strict=True, reason=OPEN_DEPTHS[a.model]),
        )
        if a.model in OPEN_DEPTHS
        else a
        for a in ACTUATORS.values()
    ],
    ids=ACTUATORS.keys(),
)
def test_output_thread_is_no_deeper_in_the_spec_than_in_the_step(actuator: Actuator) -> None:
    """The screw lengths are computed from the spec's depth, so a spec deeper than the vendor's model bottoms screws
    (review 2026-12-01, TKM-1: the RS02 and RS06 took the manuals' drawing callouts, deeper than the STEP)."""
    bolts = actuator.geometry.output_bolts
    tap = 3.2 if actuator.model == "EL05" else TAP_DRILL[bolts.thread]
    holes = vendor.holes_on_circle(actuator.geometry.step, bolts.pcd, tap / 2.0)
    depth = actuator.geometry.output_height - min(h.z0 for h in holes)
    assert bolts.depth <= depth + 0.05, f"{actuator.model}: spec {bolts.depth} mm, STEP {depth:.2f} mm"


def test_cnc_screw_features_respect_iso_2768_m_length_bands() -> None:
    """CARBON-R12-1 / NEON-R12-1 / OPUS-R13-3: every CNC-clamped FastenerSpec across assembly.everything() must
    actually record `spec.stack_tol >= sum(b.iso_2768_m_tol(cnc_dim))` (reading the live FastenerSpec produced by CAD
    rather than recomputing inside the test, so reverting any call site to 0.10 immediately fails), unless backed by
    an explicit tighter tolerance in `part.critical_callouts` AND its exported 2D callout PDF. Also verifies ASTM B209
    defaults when `cone is not None` and that no CNC PDF or docs/build.md claims a flat 'ISO 2768-m (±0.10 mm)'."""
    from pathlib import Path

    import pymupdf

    from cad import arm, assembly, bench, export, leg, wheels
    from cad.lib import build as b
    from spec.actuators import EL05, RS00, RS02, RS03, RS06

    # 1. Verify ISO 2768-1 Table 1 class m bands, ASTM B209 defaults, and invalid-input guards.
    assert b.iso_2768_m_tol(0.5) == pytest.approx(0.10)
    assert b.iso_2768_m_tol(6.0) == pytest.approx(0.10)
    assert b.iso_2768_m_tol(6.35) == pytest.approx(0.20)
    assert b.iso_2768_m_tol(30.0) == pytest.approx(0.20)
    assert b.iso_2768_m_tol(30.1) == pytest.approx(0.30)
    assert b.iso_2768_m_tol(120.0) == pytest.approx(0.30)
    assert b.iso_2768_m_tol(120.1) == pytest.approx(0.50)
    assert b.iso_2768_m_tol(400.0) == pytest.approx(0.50)
    for bad in (0.0, 0.49, -1.0, float("nan"), float("inf"), True, 5000.0):
        with pytest.raises(ValueError):
            b.iso_2768_m_tol(bad)
    # NEON-R13-5: body_screw / rear_screw with vendor cone default to ASTM B209 plate tol, never CNC 0.10 mm.
    assert b.body_screw(RS00, 6.35, cone="M3").stack_tol == pytest.approx(0.012 * 25.4)
    assert b.rear_screw(EL05, 0.125 * 25.4, cone="M3").stack_tol == pytest.approx(0.005 * 25.4)

    # 2. Walk LIVE Fasteners from assembly.everything() and inspect each FastenerSpec.stack_tol directly (OPUS-R13-3).
    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    by_use = {
        f.use: f
        for f in everything.fasteners
        if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "screw"
    }

    cnc_housing_uses: dict[str, tuple[str, float]] = {
        "A01 ring to shoulder roll housing": ("A01", b.iso_2768_m_tol(arm.PLATE)),
        "A02 shelf to arm yaw actuator": ("A02", b.iso_2768_m_tol(arm.PLATE)),
        "A03 to elbow housing": ("A03", b.iso_2768_m_tol(arm.ELBOW_PLATE)),
        "L01 ring to hip roll housing": ("L01", b.iso_2768_m_tol(leg.PLATE)),
        "L10 to ankle roll housing": ("L10", b.iso_2768_m_tol(leg.FRONT_PLATE)),
        "RS00 bodies to W05": ("W05", b.iso_2768_m_tol(wheels.WEB)),
    }
    for use, (pid, req_tol) in cnc_housing_uses.items():
        assert parts[pid].process == "cnc"
        spec = by_use[use].spec
        assert isinstance(spec, b.FastenerSpec) and spec.stack_tol is not None, (use, spec)
        assert spec.stack_tol >= req_tol - 1e-9, (
            f"OPUS-R13-3/CARBON-R12-1: live {pid} ({use}) stack_tol={spec.stack_tol:.4f} < req {req_tol:.4f}"
        )

    # Every CNC-clamped output / mount screw in assembly.everything() must record live stack_tol >= required tolerance.
    cnc_stack_uses: dict[str, float] = {
        "A01 to shoulder pitch output, no dowels": (
            b.iso_2768_m_tol(arm.PLATE)
            + b.iso_2768_m_tol(arm.PITCH_ADAPTER_TOP - RS02.geometry.output_height)
            + b.ISO_2768_M_TOL
        ),
        "A02 to shoulder roll output": b.iso_2768_m_tol(
            (arm.ROLL_PLATE_X0 + arm.PLATE - arm.ROLL_MOUNT_X) - RS02.geometry.output_height
        ),
        "A03 to arm yaw output": b.STACK_TOLERANCE,  # backed by A03.pdf 5.60 ±0.05 mm
        "A05 to elbow output": (
            arm.FOREARM_SHEET_TOL
            + b.iso_2768_m_tol(arm.FOREARM_Y0 - arm.ELBOW_MOUNT_Y - RS00.geometry.output_height)
        ),
        "A07 to wrist roll output": b.STACK_TOLERANCE,  # backed by A07.pdf 5.60 ±0.05 mm
        "L01 to hip yaw output": b.iso_2768_m_tol(leg.YAW_BORE_MATERIAL) + b.iso_2768_m_tol(leg.YAW_BORE),
        "L02 wall to hip roll output": b.iso_2768_m_tol(leg.ROLL_BORE_MATERIAL),  # 0.20 >= L02.pdf 3.66 ±0.10 mm
        "L02 drive arm to hip pitch output": (
            b.iso_2768_m_tol(leg.PLATE) + b.iso_2768_m_tol(leg.ARM_IN - leg.Y_MOUNT - RS03.geometry.output_height)
        ),
        "L06 to knee output": (
            b.iso_2768_m_tol(leg.PLATE) + b.iso_2768_m_tol(leg.ARM_IN - leg.Y_MOUNT - RS03.geometry.output_height)
        ),
        "L06 to ankle pitch output": (
            b.iso_2768_m_tol(leg.PLATE) + b.iso_2768_m_tol(leg.ARM_IN - leg.Y_MOUNT - RS06.geometry.output_height)
        ),
        "shin plates to standoffs": b.iso_2768_m_tol(leg.PLATE),
        "L14 front tab to ankle roll output": (
            leg.TAB_UNDER + b.iso_2768_m_tol(leg.FRONT_TAB_X - leg.ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height)
        ),
        "wheel discs and W06 to the RS00 outputs": (
            2 * wheels.FLANGE_TOL
            + wheels.CORE_TOL
            + b.iso_2768_m_tol(wheels.HUB_TOP - RS00.geometry.output_height)
        ),
        "W05 to W01": b.iso_2768_m_tol(wheels.MOUNT_FOOT),
        "X12 to the RS00 output": (
            b.iso_2768_m_tol(bench.CONVERTER_T) + b.iso_2768_m_tol(b.SCREWS["M3"].head_height + 0.4)
        ),
    }
    for use, req_tol in cnc_stack_uses.items():
        spec = by_use[use].spec
        assert isinstance(spec, b.FastenerSpec) and spec.stack_tol is not None, (use, spec)
        assert spec.stack_tol >= req_tol - 1e-9, (
            f"OPUS-R13-3/CARBON-R12-1: live ({use}) stack_tol={spec.stack_tol:.4f} < req {req_tol:.4f}"
        )

    # Verify every CNC-clamped blind socket/flat screw in assembly.everything() is accounted for above (explicitly
    # listing only screws whose clamped stack is non-CNC — printed gripper flange into A07, printed X02 into X12 —
    # or bearing-and-shim idler axles via b.axle_screw; NEVER silently skip stack_tol is None, NEON-R14-6).
    checked_uses = set(cnc_housing_uses) | set(cnc_stack_uses)
    non_cnc_clamped = {"SO-101 gripper body to A07", "X02 to X12"}
    idler_axle_uses = {"knee and ankle pitch idler axles", "ankle roll idler axle into L11"}
    for f in everything.fasteners:
        if f.use in checked_uses or f.use in non_cnc_clamped or f.use in idler_axle_uses:
            continue
        if not isinstance(f.spec, b.FastenerSpec):
            continue
        named = [f.on] if f.on else assembly.PART_ID.findall(f.use)
        is_cnc = any(pid in parts and parts[pid].process == "cnc" for pid in named)
        if not is_cnc:
            continue
        if f.spec.kind == "dowel" and not f.loose:
            assert f.spec.stack_tol is not None, f"NEON-R14-6: CNC dowel {f.use!r} missing stack_tol"
        elif f.spec.kind == "screw" and f.spec.standard in ("ISO 4762", "ISO 10642"):
            raise AssertionError(f"OPUS-R13-3/NEON-R14-6: uncovered CNC screw in ISO 2768-m guard: {f.use!r} ({named})")

    # 3. Tighter-than-ISO-2768-m CNC callouts (A03, A07 ±0.05 mm; L02 datum-face floor ±0.10 mm) are in PDFs.
    for pid, needle in (("A03", "5.60 ±0.05"), ("A07", "5.60 ±0.05"), ("L02", "3.66 ±0.10")):
        assert parts[pid].critical_callouts, f"{pid} missing critical_callouts"
        doc = pymupdf.open(str(export.OUT / "drawings" / f"{pid}.pdf"))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert needle in text, f"NEON-R12-1: {pid}.pdf missing critical callout {needle!r}"

    # 4. No exported CNC PDF or docs/build.md claims a flat 'ISO 2768-m (±0.10 mm)' general tolerance.
    for pdf_path in sorted((export.OUT / "drawings").glob("*.pdf")):
        doc = pymupdf.open(str(pdf_path))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert "ISO 2768-m (±0.10 mm)" not in text, f"CARBON-R12-1: {pdf_path.name} still prints flat ±0.10 mm banner"
        assert "±0.20 >6..30 mm" in text, f"CARBON-R12-1: {pdf_path.name} missing length-banded ISO 2768-m banner"
    repo = Path(__file__).resolve().parents[1]
    assert "ISO 2768-m (±0.10 mm)" not in (repo / "docs" / "build.md").read_text()


def test_vendor_step_root_fillets_clear_all_mounting_bores() -> None:
    """NEON-R15-2: every real pinned vendor actuator STEP (RS03, RS06, RS02, RS00, EL05) must have 0.000 mm3 B-Rep
    overlap with (a) synthetic mounting plates at nominal, -0.13 mm laser/CNC bore tolerance, and -0.25 mm combined
    bore tolerance + bolt-circle eccentricity, and (b) every actual robot and bench mounting plate solid across the
    entire design (X01, X07, X08, X09, T01, T03, A01, A03, P02, L01, L03, L08, L10, W05)."""
    from cad import assembly, bench
    from cad.lib import build as b

    # 1. Synthetic bore fillet-clearance checks against every vendor STEP solid (z >= 0.002 mm).
    for model, act in ACTUATORS.items():
        solid = vendor.load(act.geometry.step)
        bore = b.bracket_bore_diameter(act)
        for label, eff_bore in (
            ("nominal", bore),
            ("-0.13mm laser tol", bore - 0.13),
            ("-0.25mm tol+ecc", bore - 0.25),
        ):
            plate = b.cylinder((0.0, 0.0, 0.002), (0.0, 0.0, 6.0), 120.0).cut(
                b.cylinder((0.0, 0.0, -1.0), (0.0, 0.0, 7.0), eff_bore)
            )
            vol = solid.intersect(plate).Volume()
            assert vol < 1e-6, f"NEON-R15-2: {model} STEP clashes with {label} bore Ø{eff_bore:.2f} mm by {vol:.4f} mm3"

    # 2. Live 3D B-Rep checks against every real front-mounted robot actuator + every bench mount/ring plate.
    robot_placed = assembly.place(assembly.robot())
    wheels_placed = assembly.place(assembly.lower_modules()["wheels"])
    for scope, placed in (("robot", robot_placed), ("wheels", wheels_placed)):
        by_link: dict[str, list] = {}
        for item in placed:
            if item.part_id is not None:
                by_link.setdefault(item.link, []).append(item)
        checked_mounts = 0
        for item in placed:
            comp = item.component
            if comp is None or comp.actuator is None or comp.frame is None or comp.rear_mounted or item.flipped:
                continue
            # Clip actuator solid strictly above mounting face (z >= 0.002 mm in canonical actuator frame) so flat
            # mounting-plane contact never produces numerical noise while catching any root fillet intrusion.
            act_above = b.actuator_solid(comp.actuator, comp.frame).intersect(
                b.cylinder(
                    b.at(comp.frame, (0.0, 0.0, 0.002)),
                    b.at(comp.frame, (0.0, 0.0, 30.0)),
                    comp.actuator.geometry.envelope_od + 10.0,
                )
            )
            for mate in by_link.get(item.link, ()):
                vol = act_above.intersect(mate.solid).Volume()
                assert vol < 1e-5, (
                    f"NEON-R15-2: {scope} {item.label} STEP root fillet clashes with {mate.label} by {vol:.4f} mm3"
                )
            checked_mounts += 1
        assert checked_mounts >= 1, scope

    # Bench mount plate X01 (RS03) and adapter rings X09 (RS02), X07 (RS06), X08 (RS00).
    bench_parts = {p.id: p for p in bench.build().parts}
    bench_mounts = [
        ("X01", ACTUATORS["RS03"], bench.F_MOUNT),
        ("X09", ACTUATORS["RS02"], bench.F_RS02),
        ("X07", ACTUATORS["RS06"], bench.F_RS06),
        ("X08", ACTUATORS["RS00"], bench.F_RS00),
    ]
    for pid, act, frame in bench_mounts:
        act_above = b.actuator_solid(act, frame).intersect(
            b.cylinder(
                b.at(frame, (0.0, 0.0, 0.002)),
                b.at(frame, (0.0, 0.0, 30.0)),
                act.geometry.envelope_od + 10.0,
            )
        )
        vol = act_above.intersect(bench_parts[pid].solid).Volume()
        assert vol < 1e-5, f"NEON-R15-2: bench {act.model} STEP root fillet clashes with {pid} by {vol:.4f} mm3"
