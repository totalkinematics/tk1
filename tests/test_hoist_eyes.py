"""The hoist eyes sit over the centre of mass (struct S-15).

The robot hangs with its centre of mass under the eyes. Eyes 20 mm ahead of it tilted the hanging robot 2 to 4
degrees, and the arms are zeroed while it hangs. docs/build.md also zeroes the angle gauge on the torso first.
"""

from __future__ import annotations

import cadquery as cq
import numpy as np
import pytest

from cad import assembly, torso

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
