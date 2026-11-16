"""The stand: a lower module with no joints, so the top module can be built, run and shown before the legs.

It holds the waist at the height the legs hold it, so the arms, cameras and every skill work as they will on legs.
Two laser-cut plates and a length of T-slot extrusion: the top plate takes the torso's four tab screws in clinch
nuts, exactly as the pelvis plate does, and the base plate is wide and heavy enough that a full reach with 0.5 kg
in hand cannot tip it.
"""

from __future__ import annotations

from cad import waist
from cad.lib import build as b
from cad.lib.part import Assembly, Component, Fastener, Part
from cad.lib.sheet import flat_plate
from spec.robot import DIMENSIONS as D

MM = 1000.0
PLATE = 0.25 * 25.4
FLOOR_Z = -D.working_height * MM
"""The floor in the base frame, mm."""
TOP_HALF = (52.0, 125.0)
"""The top plate's half size, the pelvis plate's footprint."""
BASE_HALF = 180.0
COLUMN = 40.0
COLUMN_LENGTH = round(waist.WAIST_Z - PLATE - (FLOOR_Z + PLATE))
FOOT_INSET = 25.0
M8_CLEARANCE = b.SCREWS["M8"].clearance
COLUMN_THREAD = 20.0
"""Depth of the M8 thread tapped into each end of the column, mm."""


COLUMN_NAME = "40 x 40 mm T-slot aluminium extrusion, M8 tapped both ends, cut to length"


def column(z0: float, z1: float) -> Component:
    return Component(
        "column",
        COLUMN_NAME,
        "base",
        1.5 * (z1 - z0) / MM,
        b.box((-COLUMN / 2, -COLUMN / 2, z0), (COLUMN / 2, COLUMN / 2, z1)),
        sided=False,
        group="lower module",
    )


def top_plate(
    part_id: str = "S01", name: str = "Stand top plate", column_length: float = COLUMN_LENGTH
) -> Part:
    z1 = waist.WAIST_Z
    plate = b.rounded_box((-TOP_HALF[0], -TOP_HALF[1], z1 - PLATE), (TOP_HALF[0], TOP_HALF[1], z1), "z", 8.0)
    cutters = waist.screw_holes(z1, PLATE)
    cutters.append(
        b.through_hole((0.0, 0.0, z1 - PLATE - 0.5), (0.0, 0.0, 1.0), M8_CLEARANCE, reach=PLATE + 1.0)
    )
    return Part(
        part_id,
        name,
        "base",
        b.cut(plate, cutters),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        sided=False,
        notes=(
            "Its top face is the waist. Four PEM CLS-M4-2 clinch nuts, pressed in from below, take the torso's tab screws.",
            f"An M8 screw down through the centre into the column's tapped end. Column cut to {column_length:.0f} mm.",
        ),
        sheet=flat_plate((0.0, 0.0, z1 - PLATE / 2), (0.0, 0.0, 1.0), PLATE),
    )


def base_plate() -> Part:
    z0 = FLOOR_Z
    plate = b.rounded_box((-BASE_HALF, -BASE_HALF, z0), (BASE_HALF, BASE_HALF, z0 + PLATE), "z", 20.0)
    cutters = [b.through_hole((0.0, 0.0, z0 - 0.5), (0.0, 0.0, 1.0), M8_CLEARANCE, reach=PLATE + 1.0)]
    corner = BASE_HALF - FOOT_INSET
    for x in (-corner, corner):
        for y in (-corner, corner):
            cutters.append(
                b.through_hole((x, y, z0 - 0.5), (0.0, 0.0, 1.0), b.SCREWS["M6"].clearance, reach=PLATE + 1.0)
            )
    return Part(
        "S02",
        "Stand base plate",
        "base",
        b.cut(plate, cutters),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        sided=False,
        notes=(
            "An M8 screw up through the centre into the column. Four M6 holes take the rubber feet.",
            "360 mm square and 2.2 kg: the robot's centre of mass stays over it at full reach with 0.5 kg in hand.",
        ),
        sheet=flat_plate((0.0, 0.0, z0 + PLATE / 2), (0.0, 0.0, 1.0), PLATE),
    )


def build() -> Assembly:
    out = Assembly()
    out.parts += [top_plate(), base_plate()]
    column_z0, column_z1 = FLOOR_Z + PLATE, waist.WAIST_Z - PLATE
    out.components += [
        column(column_z0, column_z1),
        Component(
            "stand brackets",
            "40 mm cast corner bracket with T-slot nuts and screws",
            "base",
            0.12,
            b.box((COLUMN / 2, -10.0, column_z0), (COLUMN / 2 + 40.0, 10.0, column_z0 + 40.0)),
            sided=False,
            group="lower module",
        ),
        Component(
            "stand feet",
            "Rubber bumper feet, 30 mm, M6 stud",
            "base",
            0.06,
            b.box(
                (-BASE_HALF + 10.0, -BASE_HALF + 10.0, FLOOR_Z - 0.1),
                (-BASE_HALF + 40.0, -BASE_HALF + 40.0, FLOOR_Z),
            ),
            sided=False,
            group="lower module",
        ),
    ]
    out.fasteners += [
        Fastener(
            b.socket_head("M8", PLATE, COLUMN_THREAD),
            2,
            "S01 and S02 to the column's tapped ends",
            sided=False,
        ),
        Fastener(
            "PEM CLS-M4-2 clinch nut, installed by SendCutSend",
            4,
            "S01, for the torso's tab screws",
            sided=False,
        ),
    ]
    return out
