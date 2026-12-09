"""The stand: a lower module with no joints, so the top module can be built, run and shown before the legs.

It holds the waist at the height the legs hold it, so the arms, cameras and every skill work as they will on legs.
Two laser-cut plates and a length of T-slot extrusion: the top plate takes the torso's four tab screws in clinch
nuts, exactly as the pelvis plate does, and the base plate bolts down to a plywood board wide and heavy enough that a
full reach with 0.5 kg in hand and a 30 N push at the shoulder cannot tip it.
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
BOARD = 23 / 32 * 25.4
"""The base board under S02: a 2 x 2 ft project panel of 23/32 in plywood, bolted through S02's four M6 holes (R3-ST-6).
Its edges at +-305 mm replace the rubber feet at +-155 mm as the tip edge, and its own mass sits on the floor, so the
top half takes a 30 N push at the shoulder (tests/test_stand_tip.py). Its thickness is in the height stack (R3-ST-7),
and it is thicker than the column screw's 8 mm socket head under S02, which its centre hole clears."""
BOARD_HALF = 12 * 25.4
BOARD_HOLE = b.SCREWS["M8"].head + 2.0
BOARD_NAME = (
    "Base board: 23/32 in plywood project panel, 2 x 2 ft, a 16 mm centre hole and four 6.6 mm holes countersunk from below"
)
PLY_DENSITY = 0.55e-6
"""kg per mm3, softwood plywood."""
S02_Z0 = FLOOR_Z + BOARD
"""S02's underside, on the base board."""
TOP_HALF = (52.0, 125.0)
"""The top plate's half size, the pelvis plate's footprint."""
BASE_HALF = 180.0
COLUMN = 40.0
COLUMN_LENGTH = round(waist.WAIST_Z - PLATE - (S02_Z0 + PLATE))
FOOT_INSET = 25.0
M8_CLEARANCE = b.SCREWS["M8"].clearance
COLUMN_THREAD = 15.0
"""Depth of the M8 thread in each end of the column, mm: Misumi's HPW end tap, M8 x 15 in a helical insert
(catalog 2012 p.681). Its other end tap, TPW, is M12 x 36. The screw length follows from this depth."""


M8_TORQUE = 12.0
"""N·m for every M8 of the stand: the two screws into the column's helical inserts, the brackets' screws into their
T-nuts and the flat heads with nylocs through the plates (R4-ST-2). 7.5 kN of preload at a nut factor of 0.2, a
quarter of a 10.9 M8's proof load: the joints are aluminium on aluminium and carry 18 kg, so nothing asks for more,
and a T-nut in a 6063 slot is the weakest thread there."""


def column_name(length_mm: float) -> str:
    """Component description embedding the cut length so components.csv lists stand and wheel columns separately
    (Audit 2026-12-07, tk1-spec-cad-21)."""
    return f"40 x 40 mm T-slot aluminium extrusion, M8 x 15 helical-insert tap both ends, cut to {length_mm:.0f} mm"

BRACKET_NAME = "Misumi HBLFSSW8-SET cast corner bracket, with CBM8-20 screws and HNTT8-8 T-nuts"
"""Four of them square the column to the plates, two at each end on opposite faces. Every size below is from Misumi's
framing catalog, P.645 (reports/bracket.md)."""
BRACKET_LEG = 75.0
"""Each leg's length from the inside corner."""
BRACKET_WIDTH = 30.0
BRACKET_WALL = 8.5
"""The plate-side leg's wall (the drawing's leg B, the only one dimensioned)."""
BRACKET_HOLES = (20.0, 60.0)
"""Leg B's two 8.2 mm holes, from the inside corner. Leg B lies on the plate; leg A (35, 60) bolts to the column."""
BRACKET_MASS = 0.105
BRACKET_SIDES = (1.0, -1.0)
"""The column faces the brackets sit on: +y and -y."""


def bracket_points() -> list[tuple[float, float]]:
    """(x, y) of the plate holes under the brackets' plate legs, mm in the base frame."""
    return [(0.0, side * (COLUMN / 2 + d)) for side in BRACKET_SIDES for d in BRACKET_HOLES]


def bracket(side: float, z_corner: float, up: bool) -> Component:
    """One bracket's envelope: the full 30 x 75 x 75 mm block it stays inside, from the inside corner at `z_corner`."""
    y0, y1 = sorted((side * COLUMN / 2, side * (COLUMN / 2 + BRACKET_LEG)))
    z0, z1 = (z_corner, z_corner + BRACKET_LEG) if up else (z_corner - BRACKET_LEG, z_corner)
    return Component(
        f"stand bracket {'bottom' if up else 'top'} {'left' if side > 0 else 'right'}",
        BRACKET_NAME,
        "base",
        BRACKET_MASS,
        b.box((-BRACKET_WIDTH / 2, y0, z0), (BRACKET_WIDTH / 2, y1, z1)),
        sided=False,
        group="lower module",
    )


def column(z0: float, z1: float) -> Component:
    return Component(
        "column",
        column_name(z1 - z0),
        "base",
        1.5 * (z1 - z0) / MM,
        b.box((-COLUMN / 2, -COLUMN / 2, z0), (COLUMN / 2, COLUMN / 2, z1)),
        sided=False,
        group="lower module",
    )


def top_plate(
    part_id: str = "S01",
    name: str = "Stand top plate",
    column_length: float = COLUMN_LENGTH,
    bracket_holes: bool | str = False,
) -> Part:
    z1 = waist.WAIST_Z
    plate = b.rounded_box((-TOP_HALF[0], -TOP_HALF[1], z1 - PLATE), (TOP_HALF[0], TOP_HALF[1], z1), "z", 8.0)
    cutters = waist.screw_holes(z1, PLATE)
    cutters.append(
        b.through_hole((0.0, 0.0, z1 - PLATE - 0.5), (0.0, 0.0, 1.0), M8_CLEARANCE, reach=PLATE + 1.0)
    )
    notes = (
        f"Its top face is the waist. Four {waist.NUT_SKU} clinch nuts, pressed in from below, take the torso's tab screws.",
        f"An M8 screw down through the centre into the column's tapped end. Column cut to {column_length:.0f} mm.",
    )
    if bracket_holes is True or bracket_holes == "countersunk":
        cutters += [
            b.countersunk_hole((x, y, z1), (0.0, 0.0, -1.0), "M8", reach=PLATE + 1.0) for x, y in bracket_points()
        ]
        notes += ("Countersink the four M8 bracket holes 90 degrees on the top face: their screws sit flush with the waist.",)
    elif bracket_holes == "clearance":
        cutters += [
            b.through_hole((x, y, z1 - PLATE - 0.5), (0.0, 0.0, 1.0), M8_CLEARANCE, reach=PLATE + 1.0)
            for x, y in bracket_points()
        ]
        notes += (
            "Four M8 clearance holes take the upper column corner brackets on through-bolts and nyloc nuts.",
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
        notes=notes,
        sheet=flat_plate((0.0, 0.0, z1 - PLATE / 2), (0.0, 0.0, 1.0), PLATE),
    )


def base_plate() -> Part:
    z0 = S02_Z0
    plate = b.rounded_box((-BASE_HALF, -BASE_HALF, z0), (BASE_HALF, BASE_HALF, z0 + PLATE), "z", 20.0)
    cutters = [b.through_hole((0.0, 0.0, z0 - 0.5), (0.0, 0.0, 1.0), M8_CLEARANCE, reach=PLATE + 1.0)]
    corner = BASE_HALF - FOOT_INSET
    for x in (-corner, corner):
        for y in (-corner, corner):
            cutters.append(
                b.through_hole((x, y, z0 - 0.5), (0.0, 0.0, 1.0), b.SCREWS["M6"].clearance, reach=PLATE + 1.0)
            )
    cutters += [
        b.countersunk_hole((x, y, z0), (0.0, 0.0, 1.0), "M8", reach=PLATE + 1.0) for x, y in bracket_points()
    ]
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
            "An M8 screw up through the centre into the column. Four M6 holes bolt it down to the plywood base board.",
            "Countersink the four M8 bracket holes 90 degrees on the bottom face.",
            "360 mm square and 2.2 kg, on a 610 mm square base board: the top half stands a 30 N push at the shoulder.",
        ),
        sheet=flat_plate((0.0, 0.0, z0 + PLATE / 2), (0.0, 0.0, 1.0), PLATE),
    )


def base_board() -> Component:
    """The plywood board S02 bolts down to (R3-ST-6): the stand's footprint on the floor."""
    board = b.box((-BOARD_HALF, -BOARD_HALF, FLOOR_Z), (BOARD_HALF, BOARD_HALF, S02_Z0))
    corner = BASE_HALF - FOOT_INSET
    holes = [b.through_hole((0.0, 0.0, FLOOR_Z), (0.0, 0.0, 1.0), BOARD_HOLE, reach=BOARD + 1.0)]
    holes += [
        b.through_hole((x, y, FLOOR_Z), (0.0, 0.0, 1.0), b.SCREWS["M6"].clearance, reach=BOARD + 1.0)
        for x in (-corner, corner)
        for y in (-corner, corner)
    ]
    solid = b.cut(board, holes)
    return Component(
        "stand base board", BOARD_NAME, "base", b.volume(solid) * PLY_DENSITY, solid, sided=False, group="lower module"
    )


def build() -> Assembly:
    out = Assembly()
    out.parts += [top_plate(bracket_holes=True), base_plate()]
    column_z0, column_z1 = S02_Z0 + PLATE, waist.WAIST_Z - PLATE
    out.components += [
        column(column_z0, column_z1),
        *[bracket(side, column_z0, up=True) for side in BRACKET_SIDES],
        *[bracket(side, column_z1, up=False) for side in BRACKET_SIDES],
        base_board(),
    ]
    out.fasteners += [
        Fastener(
            b.socket_head("M8", PLATE, COLUMN_THREAD),
            2,
            "S01 and S02 to the column's tapped ends",
            sided=False,
            torque_nm=M8_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.through_bolt("M8", PLATE + BRACKET_WALL, head="flat"),
            2 * len(bracket_points()),
            "S01 and S02 to the corner brackets' plate legs, countersunk flush",
            sided=False,
            torque_nm=M8_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            "Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET",
            8,
            "the corner brackets' column legs to the column; slide the T-nuts in from the column's ends first",
            sided=False,
            on="S02",
            torque_nm=M8_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.through_bolt("M6", BOARD + PLATE, head="flat"),
            4,
            "S02 down to the base board: flat heads up from under the board, countersunk by hand",
            sided=False,
            on="S02",
            torque_nm="snug",
            threadlocker="none",
        ),
        *waist.fasteners("S01", PLATE),
    ]
    return out
