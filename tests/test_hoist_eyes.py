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
from cad.lib.fastener_mass import HEX
from spec.kinematics import BASE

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
    tol = b.length_tolerance(length) + 0.48
    worst_full = engagement - tol - b.POINT_PITCHES * b.PITCH["M8"]
    assert worst_full >= 0.70 * 8.0 - 1e-6, f"Deep-W2 MIN-5: {spec} worst-case full thread {worst_full:.2f} mm < 0.7D"
    past = engagement + tol - b.EYE_NUT_THREAD["M8"]
    assert past <= b.EYE_NUT_PROTRUSION + 1e-6, f"{spec} worst-case stands {past:.2f} mm into the eye"


HEX_CORNERS = 15.01
"""ISO 4017 M8: e_max = 2/sqrt(3) * 13.00 = 15.011 mm across sharp hex corners (W4-MINOR-2)."""
MIN_GAP = 0.3
"""mm between the turning head or washer and anything else on the torso."""
SOCKET_OD = 19.0
"""A 13 mm socket's outside diameter, mm (3/8 in drive), with margin."""
SOCKET_REACH = 40.0
"""How far below the head the socket and its extension need a straight path, mm."""


def _lift_solids():
    """The left lift screw's washer and head under the T01 top flange, and the head's lowest z."""
    x, y = torso.LIFT_HOLE
    under = torso.TOP_Z - torso.SHEET
    washer_bottom = under - b.WASHER_THICKNESS["M8"]
    head_bottom = washer_bottom - HEX["M8"][1]
    washer = b.cylinder((x, y, washer_bottom), (x, y, under), b.WASHER_OD["M8"])
    head = b.cylinder((x, y, head_bottom), (x, y, washer_bottom), HEX_CORNERS)
    return washer, head, head_bottom


def test_the_lift_screw_head_turns_clear_of_everything() -> None:
    """R3-ST-1: at bbffcd1 T03 stood 0.02 mm inside the turning head's corners and 0.22 mm from the washer."""
    washer, head, _ = _lift_solids()
    close = []
    for item in assembly.placed_items():
        if item.link != BASE:
            continue
        for name, solid in (("head", head), ("washer", washer)):
            if name == "washer" and item.part_id == "T01":
                continue
            gap = solid.distance(item.clash_solid)
            if gap < MIN_GAP:
                close.append((name, item.label, round(gap, 2)))
    assert not close, f"lift screw closer than {MIN_GAP} mm: {close}"


def test_the_lift_screw_is_torqued_from_below_before_the_shoulder_goes_on() -> None:
    """R3-ST-1: the shoulder housing sits 0.67 mm under the head, so no socket reaches the screw once it is fitted.
    The screws go in first; a socket from below then meets nothing that is already on the torso."""
    _, _, head_bottom = _lift_solids()
    x, y = torso.LIFT_HOLE
    socket = b.cylinder((x, y, head_bottom - SOCKET_REACH), (x, y, head_bottom), SOCKET_OD)
    later = torso.FITTED_AFTER_LIFT_SCREWS
    blocked = []
    for item in assembly.placed_items():
        if item.link != BASE or item.part_id in later:
            continue
        if item.component is not None and item.component.key in later:
            continue
        if socket.distance(item.clash_solid) <= 0.0:
            blocked.append(item.label)
    assert not blocked, f"a 13 mm socket from below meets {blocked}"
