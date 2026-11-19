"""The hoist eyes sit over the centre of mass (struct S-15).

The robot hangs with its centre of mass under the eyes. Eyes 20 mm ahead of it tilted the hanging robot 2 to 4
degrees, and the arms are zeroed while it hangs. docs/build.md also zeroes the angle gauge on the torso first.
"""

from __future__ import annotations

import re

import cadquery as cq
import numpy as np
import pytest

from cad import assembly, torso
from cad.lib import build as b

pytestmark = pytest.mark.cad

LIMIT = 10.0
"""mm in x between the eyes and the centre of mass: under 1.5 degrees of tilt at the robot's height."""
LEG_LINKS = ("hip", "thigh", "shin", "ankle", "foot")


def _centre(shape: cq.Shape) -> np.ndarray:
    solids = shape.Solids()
    if not solids:
        box = shape.BoundingBox()
        return np.array([(box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2, (box.zmin + box.zmax) / 2])
    volumes = [s.Volume() for s in solids]
    centres = [cq.Shape.centerOfMass(s) for s in solids]
    return sum(np.array([c.x, c.y, c.z]) * v for c, v in zip(centres, volumes, strict=True)) / sum(volumes)


def _com_x(items) -> float:
    total, moment = 0.0, 0.0
    for item, shape in assembly.world_shapes({}, items=items):
        total += item.mass
        moment += item.mass * float(_centre(shape)[0])
    return moment / total


def test_the_eyes_are_over_the_centre_of_mass_on_legs() -> None:
    com = _com_x(assembly.placed_items())
    assert abs(com - torso.LIFT_HOLE[0]) <= LIMIT, f"centre of mass at x {com:.1f} mm, eyes at {torso.LIFT_HOLE[0]}"


def test_the_eyes_are_over_the_centre_of_mass_of_the_top_module() -> None:
    top = tuple(
        item
        for item in assembly.placed_items()
        if not any(key in item.link for key in LEG_LINKS)
        and item.part_id != "P02"
        and item.group != "leg_actuators"
    )
    com = _com_x(top)
    assert abs(com - torso.LIFT_HOLE[0]) <= LIMIT, f"centre of mass at x {com:.1f} mm, eyes at {torso.LIFT_HOLE[0]}"


def test_each_lift_point_is_an_eye_nut_on_a_screw_that_fills_its_thread() -> None:
    """SR2-4: a DIN 580 eye bolt on a plain nut could not be locked, and at 0.125 in its nut sat on 4.65 mm of thread."""
    spec = next(f.spec for f in torso.build().fasteners if f.use.startswith("harness lift point"))
    assert spec.startswith("ISO 4017 M8x") and "DIN 582 M8 eye nut" in spec, spec
    length = int(re.search(r"M8x(\d+)", spec).group(1))
    washer = b.WASHER_THICKNESS["M8"] if "washer under the head" in spec else 0.0
    engagement = length - washer - torso.TOP_SHEET - torso.SHEET
    assert engagement >= b.EYE_NUT_THREAD["M8"] - 1e-6, f"{spec} engages {engagement:.2f} mm of an 8.5 mm collar"
    past = engagement - b.EYE_NUT_THREAD["M8"]
    assert past <= b.EYE_NUT_PROTRUSION + 1e-6, f"{spec} stands {past:.2f} mm into the eye"
