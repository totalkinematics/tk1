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
