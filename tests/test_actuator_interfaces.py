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


def assert_circle_in_step(actuator: Actuator, circle: BoltCircle | PinCircle, diameter: float, label: str) -> None:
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
    assert box.zmax <= max(geometry.output_height, 0.0) + 3.2, f"{actuator.model}: STEP front reaches z={box.zmax}"
