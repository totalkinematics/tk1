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
    """CARBON-R12-1 / NEON-R12-1: every CNC feature thickness passed to output_screw, body_screw, rear_screw,
    socket_head, or flat_head across assembly.everything() must use tolerance >= b.iso_2768_m_tol(feature_mm) unless
    backed by an explicit tighter tolerance in part.critical_callouts AND its exported 2D callout PDF, and no CNC PDF,
    bom/items.yaml, or docs/build.md may claim a flat 'ISO 2768-m (±0.10 mm)' general tolerance."""
    from pathlib import Path

    import pymupdf

    from cad import arm, assembly, bench, export, leg, wheels
    from cad.lib import build as b
    from spec.actuators import EL05, RS00, RS02, RS03

    # 1. Verify ISO 2768-1 Table 1 class m bands and invalid-input guards.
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

    # 2. Every CNC housing wall & output stack across robot, wheels, and bench uses >= iso_2768_m_tol(feature_mm),
    #    except EL05 ±0.05 mm stacks (A03, A07) backed by explicit critical_callouts and 2D PDFs.
    parts = {p.id: p for p in assembly.everything().parts}
    cnc_housing_checks = [
        ("A01", RS02, arm.PLATE, None),
        ("A02", EL05, arm.PLATE, None),
        ("A03", RS00, arm.ELBOW_PLATE, None),
        ("L01", RS03, leg.PLATE, None),
        ("L10", RS00, leg.FRONT_PLATE, None),
        ("W05", RS00, wheels.WEB, None),
    ]
    for pid, act, thk, cone in cnc_housing_checks:
        assert parts[pid].process == "cnc"
        req_tol = b.iso_2768_m_tol(thk)
        fn = b.rear_screw if pid == "A02" else b.body_screw
        spec_default = fn(act, thk, cone=cone)
        spec_explicit = fn(act, thk, cone=cone, plate_tol=req_tol)
        assert spec_default == spec_explicit, f"{pid}: default tolerance diverged from iso_2768_m_tol({thk})={req_tol}"

    # Verify all non-EL05 CNC output / mount stacks carry >= sum(iso_2768_m_tol(cnc_dim)) for their CNC components.
    cnc_stack_checks = [
        ("A01+A10", arm.A01_A10_TOL, b.iso_2768_m_tol(arm.PLATE) + b.iso_2768_m_tol(arm.PITCH_ADAPTER_TOP - RS02.geometry.output_height) + b.ISO_2768_M_TOL),
        ("A02", b.iso_2768_m_tol((arm.ROLL_PLATE_X0 + arm.PLATE - arm.ROLL_MOUNT_X) - RS02.geometry.output_height), 0.20),
        ("A05+A11", arm.ELBOW_STACK_TOL, arm.FOREARM_SHEET_TOL + b.iso_2768_m_tol(arm.FOREARM_Y0 - arm.ELBOW_MOUNT_Y - RS00.geometry.output_height)),
        ("L01", b.iso_2768_m_tol(leg.YAW_BORE_MATERIAL) + b.iso_2768_m_tol(leg.YAW_BORE), 0.30),
        ("L02_roll", b.iso_2768_m_tol(leg.ROLL_BORE_MATERIAL), 0.20),
        ("L02+L05/L06+L12", leg.CNC_PAIR_TOL, b.iso_2768_m_tol(leg.PLATE) + b.iso_2768_m_tol(leg.ARM_IN - leg.Y_MOUNT - RS03.geometry.output_height)),
        ("L13+L14", leg.TAB_UNDER + b.iso_2768_m_tol(leg.FRONT_TAB_X - leg.ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height), leg.TAB_UNDER + 0.20),
        ("W06+discs", wheels.WHEEL_STACK_TOL, 2 * wheels.FLANGE_TOL + wheels.CORE_TOL + b.iso_2768_m_tol(wheels.HUB_TOP - RS00.geometry.output_height)),
        ("W05_foot", wheels.MOUNT_FOOT_TOL, b.iso_2768_m_tol(wheels.MOUNT_FOOT)),
        ("X12", b.iso_2768_m_tol(bench.CONVERTER_T) + b.iso_2768_m_tol(b.SCREWS["M3"].head_height + 0.4), 0.30),
    ]
    for label, used_tol, req_tol in cnc_stack_checks:
        assert used_tol >= req_tol - 1e-9, f"CARBON-R12-1: {label} used_tol {used_tol:.4f} < req {req_tol:.4f}"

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
