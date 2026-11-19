"""The unfolder must reproduce the textbook flat length of a simple bracket."""

from __future__ import annotations

import math

import pytest

from cad.lib import build as b
from cad.lib.sheet import SheetFace, SheetSpec, countersinks, describe_countersinks, plain_holes, unfold

pytestmark = pytest.mark.cad

T = 3.0
LEG_A, LEG_B, WIDTH = 60.0, 40.0, 30.0


def bracket():
    """An L: a base on the XY plane and a flange standing up at its +X end. Outside dimensions LEG_A by LEG_B."""
    base = b.box((0.0, 0.0, 0.0), (LEG_A, WIDTH, T))
    flange = b.box((LEG_A - T, 0.0, 0.0), (LEG_A, WIDTH, LEG_B))
    hole = b.through_hole((LEG_A - T, WIDTH / 2, 25.0), (1.0, 0.0, 0.0), 6.0, reach=5.0)
    solid = b.cut(b.union([base, flange]), [hole])
    spec = SheetSpec(
        T,
        (
            SheetFace((0.0, 0.0, T / 2), (0.0, 0.0, 1.0)),
            SheetFace((LEG_A - T / 2, 0.0, 0.0), (1.0, 0.0, 0.0), parent=0),
        ),
    )
    return solid, spec


def test_flat_length_matches_bend_allowance_formula() -> None:
    solid, spec = bracket()
    pattern = unfold(solid, spec)
    box = pattern.outline.BoundingBox()
    radius = spec.radius
    expected = (LEG_A - radius - T) + (LEG_B - radius - T) + math.pi / 2 * (radius + spec.k_factor * T)
    assert max(box.xlen, box.ylen) == pytest.approx(expected, abs=0.05)
    assert min(box.xlen, box.ylen) == pytest.approx(WIDTH, abs=0.05)


def test_hole_survives_and_bend_line_is_marked() -> None:
    solid, spec = bracket()
    pattern = unfold(solid, spec)
    circles = [e for e in pattern.outline.Edges() if e.geomType() == "CIRCLE" and e.IsClosed()]
    assert len(circles) == 1 and circles[0].radius() == pytest.approx(3.0, abs=0.01)
    assert len(pattern.bend_lines) == 1
    (x0, y0), (x1, y1) = pattern.bend_lines[0]
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(WIDTH, abs=0.1)
    assert len(pattern.outline.Faces()) == 1


def test_hole_lands_at_the_unfolded_height() -> None:
    solid, spec = bracket()
    pattern = unfold(solid, spec)
    circle = next(e for e in pattern.outline.Edges() if e.geomType() == "CIRCLE" and e.IsClosed())
    centre = circle.arcCenter()
    box = pattern.outline.BoundingBox()
    long_axis_position = centre.x - box.xmin if box.xlen > box.ylen else centre.y - box.ymin
    from_free_end = min(long_axis_position, max(box.xlen, box.ylen) - long_axis_position)
    assert from_free_end == pytest.approx(LEG_B - 25.0, abs=0.05)


@pytest.mark.parametrize(("inches", "deduction_inches"), [(0.080, 0.116), (0.125, 0.216)])
def test_vendor_bend_data_reproduces_sendcutsends_bend_deduction(
    inches: float, deduction_inches: float
) -> None:
    t = inches * 25.4
    spec = SheetSpec(t, ())
    deduction = 2.0 * (spec.radius + t) - spec.bend_allowance
    assert deduction == pytest.approx(deduction_inches * 25.4, abs=0.05)


def countersunk_plate():
    """A 4 mm plate on the XY plane with one M4 countersink opening on its top face and one M3 on its bottom."""
    plate = b.box((0.0, 0.0, 0.0), (40.0, 30.0, 4.0))
    top = b.countersunk_hole((10.0, 15.0, 4.0), (0.0, 0.0, -1.0), "M4", reach=6.0)
    bottom = b.countersunk_hole((30.0, 15.0, 0.0), (0.0, 0.0, 1.0), "M3", reach=6.0)
    return b.cut(plate, [top, bottom]), SheetSpec(4.0, (SheetFace((0.0, 0.0, 2.0), (0.0, 0.0, 1.0)),))


def test_a_countersunk_hole_cuts_as_its_clearance_hole() -> None:
    """A laser cuts the clearance hole; the countersink comes after. A mid-plane section would cut part of the cone."""
    solid, spec = countersunk_plate()
    pattern = unfold(plain_holes(solid), spec)
    diameters = sorted(round(2 * e.radius(), 2) for e in pattern.outline.Edges() if e.geomType() == "CIRCLE")
    assert diameters == [b.SCREWS["M3"].clearance, b.SCREWS["M4"].clearance]


def test_countersinks_are_read_off_the_solid_with_the_face_they_open_on() -> None:
    solid, spec = countersunk_plate()
    assert describe_countersinks(countersinks(solid), spec, solid) == (
        "1 x M3 90° to 6.9 mm, 1.75 deep, bottom face; 1 x M4 90° to 9.2 mm, 2.35 deep, top face"
    )
