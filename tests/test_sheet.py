"""The unfolder must reproduce the textbook flat length of a simple bracket."""

from __future__ import annotations

import math

import pytest

from cad.lib import build as b
from cad.lib.sheet import SheetFace, SheetSpec, unfold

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
