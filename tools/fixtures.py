"""The workshop hoist: a rolling 2x4 frame that holds the tk1 up while it is built, and catches it while it learns to walk.

The robot hangs by its two DIN 582 M8 eye nuts from a spreader bar, on a rope over a pulley to a cleat, so it can be raised
to a working height with its legs free, or lowered until it carries its own weight with the rope slack. A plywood
hanger plate stands in for the torso so the legs can hang before the top half exists. Everything is home-centre
lumber and hardware. Every height comes from the spec and the CAD, the robot is checked for clearance in several
poses, and the cut list is packed into 8 ft boards.

Usage: uv run python -m tools.fixtures     writes docs/fixtures.md and docs/img/fixtures.png
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cadquery as cq
import numpy as np

from cad import assembly, check, leg, torso, waist
from cad.lib import build as b
from cad.lib.render import contact_sheet
from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS as D
from spec.robot import SERVO_JOINTS, TARGET_MASS_KG

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "fixtures.md"
IMAGE = REPO / "docs" / "img" / "fixtures.png"

INCH = 25.4
FLOOR = -D.working_height * 1000.0
"""The floor in the robot's base frame while it stands, mm."""
STUD = 96 * INCH
KERF = INCH / 8
THICK = 1.5 * INCH
"""A 2x4 or 2x6 is 1-1/2 in. thick."""
FOUR = 3.5 * INCH
SIX = 5.5 * INCH
PLY = 23 / 32 * INCH
"""A 2 x 2 ft project panel of 23/32 in. plywood."""
PANEL = 24 * INCH
CASTER = 4.0 * INCH
"""Floor to mounting plate of a 3 in. caster."""

HALF_WIDTH = 795.0
"""Half the clear width between the uprights, mm: gives >= 150 mm upright clearance and >= 170 mm hoist-rope clearance
across full legal arm abduction (|shoulder_roll| = 1.60 rad) at both floor and full lift (CARBON-R7-2)."""
BASE_RAIL = 48 * INCH
SIDE_BRACE = 30 * INCH
KNEE_BRACE = 18 * INCH
"""Long-side lengths of the 45 degree braces."""
OVERHANG = 2 * INCH
"""How far the beam runs past each upright."""
SPREADER = 30 * INCH
SPREADER_EYE = 345.0
"""The spreader's two lower eye bolts sit this far either side of centre: wide enough that the finite-radius 3/16 in.
sling chains and 5/16 in. quick links lean out at <= 45 degrees (DIN 582 M8 rated in-plane pull angle) and clear the
head, H04, and phone across full neck_pan and neck_tilt sweeps (Audit 2026-12-07, CARBON-1)."""
EYE = 1.75 * INCH
"""A 3/8 in. forged eye bolt's eye, from the wood to the top of the eye."""
ROBOT_EYE = 36.0
"""A DIN 582 M8 eye nut's height h above the plate it stands on (OD 36 mm, ID 20 mm, ring thickness 8 mm)."""
DIN582_RING_R = 18.0
"""Outer radius of a DIN 582 M8 eye nut ring (center sits DIN582_RING_R above T02's top face)."""
CHAIN_RADIUS = 10.0
"""Half-width clearance envelope of 3/16 in. grade 30 proof coil chain (~20 mm OD; CARBON-1)."""
QUICK_LINK_LEN = 58.0
"""Effective length along the sling of a 5/16 in. quick link past the DIN 582 ring outer rim (~74 mm OAL; CARBON-1)."""
QUICK_LINK_HALF_W = 14.5
"""Half-width of a 5/16 in. quick link (~29 mm outer width; CARBON-1)."""
QUICK_LINK_HALF_T = 7.0
"""Half-thickness of a 5/16 in. quick link barrel (~14 mm across the hex nut; CARBON-1)."""
PULLEY = 4.0 * INCH
"""Eye to bottom of a 2 in. single-sheave pulley block."""
ROPE_RADIUS = 3.0 / 16.0 * INCH
"""Radius of 3/8 in. double-braid polyester hoist rope, mm (4.7625 mm; CARBON-R7-2)."""
HEAD_CLEARANCE = 115.0
"""The spreader bar's underside above the top of the phone while the robot stands (keeps >= 100 mm head-up clearance
while keeping the 345 mm sling spread inside DIN 582 M8's 45 degree in-plane pull limit; CARBON-1)."""
TRAVEL = 400.0
"""How far the robot can be raised from standing: its feet clear the floor by this much at the top."""
CLEAT_HEIGHT = 1200.0
"""The cleat above the floor, on an upright's front face."""
HANGER_HALF = (100.0, 175.0)
"""The leg hanger plate's half size, mm: over the pelvis plate and past it to either side for its eye bolts."""
HANGER_EYE_Y = 145.0
HANGER_NUT = (13.0, 22.0)
"""Radius and depth of what a 1-1/2 in. eye bolt leaves under the plate: washer, nut and the end of its thread."""
HOLE_SAW = 3.5 * INCH
"""Clearance for each hip yaw actuator, which stands 41 mm above the pelvis plate into the torso."""
DRILL_M4 = 3 / 16 * INCH
HANGER_FENDER_ID = 3 / 16 * INCH
"""3/16 in. (4.76 mm, M4-compatible <= 5.0 mm) ID steel fender washers: never 1/4 in. or 5/16 in. ID, which leave
under 1 mm radial bridge under a 9.0 mm DIN 125 M4 washer (Audit 2026-12-07, NEON-7)."""
HANGER_FENDER_OD = INCH
"""1 in. (25.4 mm) OD steel fender washers under the leg-hanger M4 screws, spreading load onto plywood
(Audit 2026-12-07, tk1-spec-cad-14: keeps plywood bearing stress at 3.8 MPa at full 1.5 N·m preload vs 92 MPa bare)."""
HANGER_FENDER_T = 1.5
HANGER_FENDER_COUNT = 2
HANGER_DIN125_COUNT = 2
"""Two stacked 3/16 in. (M4) x 1 in. x 1.5 mm steel fender washers (3.0 mm) plus two DIN 125 M4 washers (1.6 mm)
size M4x30 to 3.08 mm below P02 nominally: centred in [2.50, WAIST_TIP=3.96] mm (NEON-R5-4, Deep-W2 MAJ-2). Buying
12 fender washers and 8 DIN 125 washers covers all four screws plus bench dry-fit adjustment (swap a DIN 125 for a
3rd fender washer +0.7 mm if long, or remove one DIN 125 -0.8 mm if short)."""
HANGER_FENDER_STACK = HANGER_FENDER_COUNT * HANGER_FENDER_T
HANGER_EXTRA_DIN125 = (HANGER_DIN125_COUNT - 1) * b.WASHER_THICKNESS["M4"]
"""Additional DIN 125 washer thickness beyond the one carried by `washer=True` in `waist.tab_screw`."""
HANGER_WASHER_TOL = 0.30
"""Combined thickness tolerance (+/-0.30 mm) across two stamped 1/16 in. steel fender washers and two DIN 125 washers
(Audit 2026-12-07, NEON-7, Deep-W2 MAJ-2)."""
HANGER_DRY_FIT_MIN = 2.5
"""Minimum protrusion under P02 during C9 leg-hanger bench dry-fit, mm: clears PEM S-M4-0 T_max (2.25 mm) and keeps
>= 2.5 full pitches (1.75 mm) past a 2P point chamfer even at A_min = 0.69 mm (Deep-W2 MAJ-2)."""
DRILL_EYE = 7 / 16 * INCH
DRILL_PIN = 1 / 4 * INCH
"""Over each hip yaw zero-pin hole, so C9 can pin hip yaw with the legs hung from this plate."""


def hip_yaw_pins() -> list[tuple[float, float]]:
    """Where the hip yaw zero pins pass through P02, mm in the base frame, from the same numbers P02 is cut from."""
    x, y = leg.YAW_ZERO_XY
    return [(x, side * (torso.HIP_Y + y)) for side in (1.0, -1.0)]

DESIGN_LOAD = waist.HOIST_CATCH
"""Peak pull when the robot falls into the slack rope, N: an estimate, seven to eight times its weight. The drop
test checks the frame against more than this before the robot ever hangs from it."""
LBF = 4.448222
"""Newtons per pound-force."""
PULLEY_RATING_LB = 100 * math.ceil(2.0 * DESIGN_LOAD / LBF / 100.0)
"""Working load the pulley block must be rated for, lb, rounded up to a whole hundred: the rope runs over it and down
both sides, so it carries twice the catch. A typed 600 lb (2.7 kN) was under the 3.2 kN it sees at a 1.6 kN catch."""
QUICK_LINK_1_4_WLL_LB = 880
"""Minimum working load limit (lb) for 1/4 in. quick links on the spreader-to-chain sling ends (3.9 kN > 1.6 kN;
unrated hardware-store zinc 1/4 in. quick links can be as low as 660 lb)."""
QUICK_LINK_5_16_WLL_LB = 1500
"""Minimum working load limit (lb) for 5/16 in. quick links at the overhead pulley (carries both rope legs,
3.2 kN / 720 lb) and at the robot's DIN 582 M8 eye nuts (6.7 kN > 3.2 kN)."""
ROBOT_KG = TARGET_MASS_KG
"""The whole robot on its legs at its mass budget, the most it may weigh (spec.robot.MASS_BUDGET; the CAD is an
eighth of a kilogram under it). It was typed in as 19.75 and went stale when the fasteners' 0.78 kg were counted
(R4-ST-2)."""
SAND_KG = 50 * 0.4536


@dataclass(frozen=True)
class Piece:
    name: str
    stock: str
    size: float | tuple[float, float]
    shape: cq.Shape
    note: str = "square ends"


@dataclass(frozen=True)
class Buy:
    item: str
    qty: int
    unit: float
    use: str


@dataclass(frozen=True)
class Clearance:
    what: str
    pose: str
    gap: float
    need: float

    @property
    def ok(self) -> bool:
        return self.gap >= self.need


@dataclass(frozen=True)
class Report:
    frame: list[Piece]
    hoist: list[Piece]
    hanger: Piece
    boards: dict[str, list[list[Piece]]]
    shopping: list[Buy]
    checks: list[Clearance]
    heights: dict[str, float]
    rope_ft: int
    chain_ft: int
    hanger_screw: str

    @property
    def total(self) -> float:
        return round(sum(buy.qty * buy.unit for buy in self.shopping), 2)

    @property
    def problems(self) -> list[Clearance]:
        return [c for c in self.checks if not c.ok]


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> cq.Shape:
    return b.box(lo, hi)


def brace(
    corner: tuple[float, float, float],
    along: tuple[float, float, float],
    up: tuple[float, float, float],
    long_side: float,
    depth: float,
    thickness: float,
) -> cq.Shape:
    """A 45 degree brace in the corner between two faces, its long side `long_side`, both ends cut at 45."""
    r = long_side / math.sqrt(2.0)
    inner = r - depth * math.sqrt(2.0)
    normal = cq.Vector(*along).cross(cq.Vector(*up))
    plane = cq.Plane(origin=corner, xDir=along, normal=normal.toTuple())
    profile = [(inner, 0.0), (r, 0.0), (0.0, r), (0.0, inner)]
    return (
        cq.Workplane(plane)
        .workplane(offset=-thickness / 2)
        .polyline(profile)
        .close()
        .extrude(thickness)
        .val()
    )


def heights(robot_top: float) -> dict[str, float]:
    spreader_bottom = robot_top + HEAD_CLEARANCE
    spreader_top = spreader_bottom + 2 * THICK
    beam_bottom = spreader_top + EYE + TRAVEL + PULLEY + EYE
    top = beam_bottom + SIX
    return {
        "legs_drop": torso.TOP_Z + ROBOT_EYE - (waist.WAIST_Z + PLY + EYE),
        "robot_top": robot_top,
        "spreader_bottom": spreader_bottom,
        "spreader_top": spreader_top,
        "beam_bottom": beam_bottom,
        "top": top,
        "rail_top": FLOOR + CASTER + THICK,
        "sheave": beam_bottom - EYE - PULLEY / 2,
        "cleat": FLOOR + CLEAT_HEIGHT,
    }


def frame(h: dict[str, float]) -> list[Piece]:
    rail_y = HALF_WIDTH + THICK / 2
    upright_length = h["top"] - h["rail_top"]
    beam_length = 2 * (HALF_WIDTH + THICK + OVERHANG)
    pieces = []
    for side in (1.0, -1.0):
        y0, y1 = sorted((side * HALF_WIDTH, side * (HALF_WIDTH + THICK)))
        pieces += [
            Piece(
                "Base rail, laid flat",
                "2x4",
                BASE_RAIL,
                box(
                    (-BASE_RAIL / 2, rail_y * side - FOUR / 2, h["rail_top"] - THICK),
                    (BASE_RAIL / 2, rail_y * side + FOUR / 2, h["rail_top"]),
                ),
            ),
            Piece(
                "Upright",
                "2x4",
                upright_length,
                box((-FOUR / 2, y0, h["rail_top"]), (FOUR / 2, y1, h["top"])),
            ),
            Piece(
                "Knee brace",
                "2x4",
                KNEE_BRACE,
                brace(
                    (0.0, side * HALF_WIDTH, h["beam_bottom"]),
                    (0.0, -side, 0.0),
                    (0.0, 0.0, -1.0),
                    KNEE_BRACE,
                    THICK,
                    FOUR,
                ),
                "45 degrees both ends, cuts square to each other",
            ),
        ]
        for direction in (1.0, -1.0):
            pieces.append(
                Piece(
                    "Side brace",
                    "2x4",
                    SIDE_BRACE,
                    brace(
                        (direction * FOUR / 2, side * rail_y, h["rail_top"]),
                        (direction, 0.0, 0.0),
                        (0.0, 0.0, 1.0),
                        SIDE_BRACE,
                        FOUR,
                        THICK,
                    ),
                    "45 degrees both ends, cuts square to each other",
                )
            )
            pieces.append(
                Piece(
                    "Caster",
                    "",
                    0.0,
                    box(
                        (
                            direction * (BASE_RAIL / 2 - 70.0) - 32.0,
                            side * rail_y - 32.0,
                            h["rail_top"] - THICK - CASTER,
                        ),
                        (
                            direction * (BASE_RAIL / 2 - 70.0) + 32.0,
                            side * rail_y + 32.0,
                            h["rail_top"] - THICK,
                        ),
                    ),
                )
            )
        x0, x1 = sorted((side * FOUR / 2, side * (FOUR / 2 + THICK)))
        pieces.append(
            Piece(
                "Beam, on edge",
                "2x6",
                beam_length,
                box((x0, -beam_length / 2, h["beam_bottom"]), (x1, beam_length / 2, h["top"])),
            )
        )
        z0 = h["beam_bottom"] + (1.0 - side) / 2 * THICK
        pieces.append(
            Piece(
                "Beam spacer, laid flat, two stacked",
                "2x4",
                2 * HALF_WIDTH,
                box((-FOUR / 2, -HALF_WIDTH, z0), (FOUR / 2, HALF_WIDTH, z0 + THICK)),
            )
        )
    return pieces


def hoist(h: dict[str, float]) -> list[Piece]:
    pieces = []
    for layer in range(2):
        z0 = h["spreader_bottom"] + layer * THICK
        pieces.append(
            Piece(
                "Spreader bar, laid flat, two stacked",
                "2x4",
                SPREADER,
                box((-FOUR / 2, -SPREADER / 2, z0), (FOUR / 2, SPREADER / 2, z0 + THICK)),
            )
        )
    return pieces


def hanger() -> Piece:
    x, y = HANGER_HALF
    plate = box((-x, -y, waist.WAIST_Z), (x, y, waist.WAIST_Z + PLY))
    holes = [
        b.through_hole((sx, sy, waist.WAIST_Z - 0.5), (0.0, 0.0, 1.0), DRILL_M4, reach=PLY + 1.0)
        for sx, sy in waist.SCREWS
    ]
    holes += [
        b.through_hole(
            (0.0, side * HANGER_EYE_Y, waist.WAIST_Z - 0.5), (0.0, 0.0, 1.0), DRILL_EYE, reach=PLY + 1.0
        )
        for side in (1.0, -1.0)
    ]
    holes += [
        b.through_hole((cx, cy, waist.WAIST_Z - 0.5), (0.0, 0.0, 1.0), HOLE_SAW, reach=PLY + 1.0)
        for cx, cy in hip_yaw_centres()
    ]
    holes += [
        b.through_hole((px, py, waist.WAIST_Z - 0.5), (0.0, 0.0, 1.0), DRILL_PIN, reach=PLY + 1.0)
        for px, py in hip_yaw_pins()
    ]
    return Piece("Leg hanger plate", "plywood", (2 * x, 2 * y), b.cut(plate, holes))


def hip_yaw_centres() -> list[tuple[float, float]]:
    out = []
    for item, shape in assembly.world_shapes(check.default_pose()):
        if item.link == "base" and item.group == "leg_actuators":
            bb = shape.BoundingBox()
            out.append((round((bb.xmin + bb.xmax) / 2, 1), round((bb.ymin + bb.ymax) / 2, 1)))
    return sorted(out)


def sling_angle_deg(h: dict[str, float]) -> float:
    """Angle of each hoist sling from vertical, degrees, measured from the DIN 582 ring centre to the spreader eye."""
    _, eye_y = torso.LIFT_HOLE
    ring_z = torso.TOP_Z + torso.TOP_SHEET + DIN582_RING_R
    spreader_z = h["spreader_bottom"] - EYE
    return math.degrees(math.atan2(SPREADER_EYE - eye_y, spreader_z - ring_z))


def _sling_endpoints(h: dict[str, float], side: float, lift: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ring_exit, quick_link_end, spreader_eye) in the base frame for one sling side (+1 left, -1 right)."""
    eye_x, eye_y = torso.LIFT_HOLE
    ring_c = np.array([eye_x, side * eye_y, torso.TOP_Z + torso.TOP_SHEET + DIN582_RING_R + lift])
    spreader_pt = np.array([0.0, side * SPREADER_EYE, h["spreader_bottom"] - EYE + lift])
    vec = spreader_pt - ring_c
    unit = vec / float(np.linalg.norm(vec))
    ring_exit = ring_c + unit * DIN582_RING_R
    ql_end = ring_exit + unit * QUICK_LINK_LEN
    return ring_exit, ql_end, spreader_pt


def sling_solids(h: dict[str, float], lift: float = 0.0) -> dict[str, list[cq.Shape]]:
    """Finite-radius solids for the 3/16 in. sling chains, 5/16 in. quick links (natural perpendicular plane and
    worst-case swept cylinder), and YZ-aligned DIN 582 M8 eye nuts on T02 (Audit 2026-12-07, CARBON-1)."""
    eye_x, eye_y = torso.LIFT_HOLE
    z0 = torso.TOP_Z + torso.TOP_SHEET + lift
    ring_z = z0 + DIN582_RING_R
    chains, quick_links, quick_links_swept, eye_nuts = [], [], [], []
    for side in (1.0, -1.0):
        ring_exit, ql_end, spreader_pt = _sling_endpoints(h, side, lift)
        u = spreader_pt - ring_exit
        u = u / float(np.linalg.norm(u))
        chains.append(b.cylinder(ql_end, spreader_pt, 2.0 * CHAIN_RADIUS))
        quick_links_swept.append(b.cylinder(ring_exit, ql_end, 2.0 * QUICK_LINK_HALF_W))
        # Interlocked with a YZ-plane DIN 582 eye nut, the 5/16 in. quick link's loop lies in the X-u plane
        # (29 mm across X, 14 mm thick across the YZ normal).
        v_yz = np.array([0.0, -u[2], u[1]])
        v_yz /= float(np.linalg.norm(v_yz))
        frame_ql = np.eye(4)
        frame_ql[:3, 0] = np.array([1.0, 0.0, 0.0])
        frame_ql[:3, 1] = v_yz
        frame_ql[:3, 2] = u
        frame_ql[:3, 3] = ring_exit
        quick_links.append(
            b.box(
                (-QUICK_LINK_HALF_W, -QUICK_LINK_HALF_T, 0.0),
                (QUICK_LINK_HALF_W, QUICK_LINK_HALF_T, QUICK_LINK_LEN),
            ).moved(b.location(frame_ql))
        )
        collar = b.cylinder((eye_x, side * eye_y, z0), (eye_x, side * eye_y, z0 + 10.0), 20.0)
        ring = b.cylinder((eye_x - 4.0, side * eye_y, ring_z), (eye_x + 4.0, side * eye_y, ring_z), 36.0).cut(
            b.cylinder((eye_x - 5.0, side * eye_y, ring_z), (eye_x + 5.0, side * eye_y, ring_z), 20.0)
        )
        eye_nuts.append(collar.fuse(ring))
    return {
        "chains": chains,
        "quick_links": quick_links,
        "quick_links_swept": quick_links_swept,
        "eye_nuts": eye_nuts,
    }


def guide_pulley_sheave(h: dict[str, float]) -> tuple[float, float, float]:
    """Centre of the second overhead guide pulley mounted on a horizontal 3/8 in. x 8 in. forged eye bolt through the
    front 2x6 beam, left upright, and rear 2x6 beam directly above the cleat (CARBON-R7-2)."""
    return (FOUR / 2 + THICK + EYE, HALF_WIDTH + THICK / 2, h["sheave"])


def lines(h: dict[str, float], lift: float = 0.0) -> dict[str, list[cq.Shape]]:
    """The chains and the hoist rope as edges, to check lengths and rope clearance with the robot raised `lift`."""

    def line(a: tuple[float, float, float], c: tuple[float, float, float]) -> cq.Shape:
        return cq.Edge.makeLine(cq.Vector(*a), cq.Vector(*c))

    chains = []
    for side in (1.0, -1.0):
        ring_exit, _, spreader_pt = _sling_endpoints(h, side, lift)
        chains.append(line(tuple(ring_exit), tuple(spreader_pt)))
    guide = guide_pulley_sheave(h)
    cleat = (FOUR / 2 + 20.0, HALF_WIDTH + THICK / 2, h["cleat"])
    rope = [
        line((0.0, 0.0, h["spreader_top"] + EYE + lift), (0.0, 0.0, h["sheave"])),
        line((0.0, 0.0, h["sheave"]), guide),
        line(guide, cleat),
    ]
    return {"chains": chains, "rope": rope}


def rope_solids(h: dict[str, float], lift: float = 0.0) -> list[cq.Shape]:
    """Finite-radius (ROPE_RADIUS = 4.76 mm) cylindrical solids for all three segments of the 3/8 in. hoist rope
    (vertical lift leg, overhead horizontal run to the left beam guide pulley, and vertical drop to the cleat;
    CARBON-R7-2)."""
    solids = []
    for edge in lines(h, lift)["rope"]:
        sp, ep = edge.startPoint(), edge.endPoint()
        solids.append(b.cylinder((sp.x, sp.y, sp.z), (ep.x, ep.y, ep.z), 2.0 * ROPE_RADIUS))
    return solids


def pack(pieces: list[Piece]) -> dict[str, list[list[Piece]]]:
    """First-fit decreasing into 8 ft boards, allowing a saw kerf per cut."""
    boards: dict[str, list[list[Piece]]] = {}
    for stock in sorted({p.stock for p in pieces if p.stock in ("2x4", "2x6")}):
        bins: list[list[Piece]] = []
        for piece in sorted((p for p in pieces if p.stock == stock), key=lambda p: -float(p.size)):  # type: ignore[arg-type]
            for board in bins:
                if sum(float(p.size) + KERF for p in board) + float(piece.size) <= STUD:  # type: ignore[arg-type]
                    board.append(piece)
                    break
            else:
                bins.append([piece])
        boards[stock] = bins
    return boards


POSES = {
    "standing": check.default_pose(),
    "arms out": check.leg_sweep_pose(),
    "arms wide": check.default_pose()
    | {
        "left_shoulder_roll": 1.60,
        "right_shoulder_roll": -1.60,
        "left_shoulder_pitch": -0.30,
        "right_shoulder_pitch": -0.30,
        "left_elbow": -0.30,
        "right_elbow": -0.30,
    },
    "mid-stride": check.default_pose()
    | {
        "left_hip_pitch": -0.6,
        "left_knee": 1.0,
        "left_ankle_pitch": -0.4,
        "right_hip_pitch": 0.15,
        "right_shoulder_pitch": -0.4,
        "left_shoulder_pitch": 0.3,
        "left_elbow": -0.6,
        "right_elbow": -0.6,
    },
    "hips out": check.default_pose() | {"left_hip_roll": 0.44, "right_hip_roll": -0.44},
    "head up": check.default_pose() | {"neck_pan": 0.0, "neck_tilt": -0.4},
    "head full up": check.default_pose() | {"neck_pan": 0.0, "neck_tilt": -0.6},
    "head far left up": check.default_pose() | {"neck_pan": 1.2, "neck_tilt": -0.4},
    "head far right up": check.default_pose() | {"neck_pan": -1.2, "neck_tilt": -0.4},
    "head left down": check.default_pose() | {"neck_pan": 0.85, "neck_tilt": 0.6},
    "head right down": check.default_pose() | {"neck_pan": -0.85, "neck_tilt": 0.6},
    "head far left down": check.default_pose() | {"neck_pan": 1.2, "neck_tilt": 0.6},
    "head far right down": check.default_pose() | {"neck_pan": -1.2, "neck_tilt": 0.6},
}

_SERVO_LIMITS = {s.name: (s.lower, s.upper) for s in SERVO_JOINTS}
NECK_SWEEP_PAN_STEP = 0.05
"""Coarse uniform pan step (rad) for the full-range 2D neck sweep (OPUS-R6-3)."""
NECK_SWEEP_TILT_STEP = 0.10
"""Coarse uniform tilt step (rad) for the full-range 2D neck sweep (CARBON-R7-2)."""
NECK_SWEEP_REFINE_STEP = 0.01
"""Fine local 2D (pan, tilt) step (rad) used within +/- one coarse step around each row's coarse minimum (OPUS-R6-3, CARBON-R7-2)."""


def _uniform_grid(lo: float, hi: float, step: float) -> tuple[float, ...]:
    count = max(1, round((hi - lo) / step))
    pts = {round(lo + i * step, 4) for i in range(count + 1) if lo + i * step <= hi + 1e-9}
    pts.update((round(lo, 4), 0.0, round(hi, 4)))
    return tuple(sorted(pts))


NECK_SWEEP_PANS: tuple[float, ...] = _uniform_grid(*_SERVO_LIMITS["neck_pan"], NECK_SWEEP_PAN_STEP)
"""Uniform 0.05 rad coarse neck pan grid (rad) spanning spec.robot.SERVO_JOINTS limits (49 samples;
`neck_sweep_clearances` refines each row's minimum locally at 0.01 rad pan/tilt step; OPUS-R4-4, NEON-R5-1, OPUS-R6-3)."""
NECK_SWEEP_TILTS: tuple[float, ...] = tuple(
    sorted({*_uniform_grid(*_SERVO_LIMITS["neck_tilt"], NECK_SWEEP_TILT_STEP), -0.35})
)
"""Uniform 0.10 rad coarse neck tilt grid (rad) spanning spec.robot.SERVO_JOINTS limits plus -0.35 (14 samples,
locally refined in 2D pan/tilt at 0.01 rad; OPUS-R4-4, CARBON-R7-2)."""


def robot(pose: dict[str, float], lift: float = 0.0, *, clash: bool = False) -> cq.Shape:
    shapes = [shape for _, shape in assembly.world_shapes(pose, clash=clash)]
    return cq.Compound.makeCompound(shapes).moved(cq.Location(cq.Vector(0.0, 0.0, lift)))


LEG_LINKS = ("hip_yaw_link", "hip_roll_link", "thigh", "shin", "ankle", "foot")


def legs_module(pose: dict[str, float], *, clash: bool = True) -> cq.Shape:
    """The legs and the hip yaw actuators that stand on the pelvis plate: what hangs from the leg hanger plate."""
    shapes = [
        shape
        for item, shape in assembly.world_shapes(pose, clash=clash)
        if item.link.endswith(LEG_LINKS) or (item.link == "base" and item.group == "leg_actuators")
    ]
    return cq.Compound.makeCompound(shapes)


def hanger_nuts() -> cq.Shape:
    radius, depth = HANGER_NUT
    return cq.Compound.makeCompound(
        [
            cq.Solid.makeCylinder(
                radius,
                depth,
                cq.Vector(0.0, side * HANGER_EYE_Y, waist.WAIST_Z - depth),
                cq.Vector(0.0, 0.0, 1.0),
            )
            for side in (1.0, -1.0)
        ]
    )


def hip_yaw_actuators() -> cq.Shape:
    """The two hip yaw actuators, which stand above the pelvis plate into the space the torso normally covers."""
    shapes = [
        shape
        for item, shape in assembly.world_shapes(check.default_pose())
        if item.link == "base" and item.group == "leg_actuators"
    ]
    return cq.Compound.makeCompound(shapes)


def c9_zero_pin_clearances(hanger_piece: Piece, pin_length: float | None = None) -> list[Clearance]:
    """Verify the real bought C9 hip-yaw zero pin (leg.C9_YAW_ZERO_PIN) seated on L01's blind floor clears the
    plywood hanger plate's 1/4 in. holes and protrudes >= 4.0 mm above the hanger top even at ISO 2338 -0.5 mm
    length tolerance (NEON-R3-3, OPUS-R4-1)."""
    if abs(PLY - leg.HANGER_PLY) > 1e-6:
        raise ValueError(f"tools/fixtures.py PLY={PLY:.3f} disagrees with cad/leg.py HANGER_PLY={leg.HANGER_PLY:.3f}")
    length = float(leg.C9_YAW_ZERO_PIN.length) if pin_length is None else pin_length
    l01_floor = leg.FLANGE_Z + leg.FLANGE - leg.YAW_BLIND_DEPTH
    pin_top = l01_floor + length
    grip_above = pin_top - b.DOWEL_LENGTH_TOL - (waist.WAIST_Z + PLY)
    pins = cq.Compound.makeCompound(
        [b.cylinder((px, py, l01_floor + 0.05), (px, py, pin_top), leg.ZERO_PIN) for px, py in hip_yaw_pins()]
    )
    hole_gap = pins.distance(hanger_piece.shape) if pin_top > waist.WAIST_Z + 1.0 else 0.0
    return [
        Clearance("Hip yaw zero pins through the leg hanger plate", "any", hole_gap, 0.5),
        Clearance("Hip yaw zero pin worst-case grip above the leg hanger plate", "any", grip_above, 4.0),
    ]


@lru_cache(maxsize=1)
def _placed_with_boxes() -> tuple[tuple[assembly.Placed, np.ndarray], ...]:
    """Each clash-checked placed item paired with the 8 corners (3x8) of its link-frame clash_solid bounding box,
    skipping `skip_clash` items (matching cad/check.py) and including massless cable keep-outs such as the D435i
    and iPhone USB-C envelopes (NEON-R5-1, CARBON-R5-1)."""
    out = []
    for item in assembly.placed_items():
        if item.skip_clash:
            continue
        bb = item.clash_solid.BoundingBox()
        corners = np.array(
            [[x, y, z] for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)],
            dtype=float,
        ).T
        out.append((item, corners))
    return tuple(out)


def _box_tuple(bb: cq.BoundBox) -> tuple[float, float, float, float, float, float]:
    return (bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax)


def _world_box(corners: np.ndarray, matrix: np.ndarray) -> tuple[float, float, float, float, float, float]:
    pts = matrix[:3, :3] @ corners + matrix[:3, 3:4]
    lo = pts.min(axis=1)
    hi = pts.max(axis=1)
    return (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2]))


def _box_distance(
    a: tuple[float, float, float, float, float, float],
    b_: tuple[float, float, float, float, float, float],
    z_shift: float = 0.0,
) -> float:
    dx = max(0.0, a[0] - b_[3], b_[0] - a[3])
    dy = max(0.0, a[1] - b_[4], b_[1] - a[4])
    dz = max(0.0, (a[2] + z_shift) - b_[5], b_[2] - (a[5] + z_shift))
    return math.hypot(dx, dy, dz)


def _min_distance(
    parts: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    z_shift: float = 0.0,
) -> float:
    """Exact minimum BRep distance between two shape sets, pruned by provable AABB lower bounds."""
    pairs = sorted(
        ((_box_distance(pb, tb, z_shift), ps, ts) for ps, pb in parts for ts, tb in targets),
        key=lambda item: item[0],
    )
    shift = cq.Location(cq.Vector(0.0, 0.0, z_shift)) if z_shift else None
    best = float("inf")
    for lower, ps, ts in pairs:
        if lower >= best:
            break
        moved = ps.moved(shift) if shift is not None else ps
        best = min(best, float(moved.distance(ts)))
    return best


def _point_segment_distance(point: np.ndarray, a: np.ndarray, c: np.ndarray) -> float:
    ab = c - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else max(0.0, min(1.0, float(np.dot(point - a, ab)) / denom))
    return float(np.linalg.norm(point - (a + t * ab)))


def _edge_endpoints(shape: cq.Shape) -> tuple[np.ndarray, np.ndarray] | None:
    if isinstance(shape, cq.Edge) and shape.geomType() == "LINE":
        sp, ep = shape.startPoint(), shape.endPoint()
        return np.array([sp.x, sp.y, sp.z], dtype=float), np.array([ep.x, ep.y, ep.z], dtype=float)
    return None


def _target_lower_bound(
    pb: tuple[float, float, float, float, float, float],
    tb: tuple[float, float, float, float, float, float],
    seg: tuple[np.ndarray, np.ndarray] | None,
    z_shift: float = 0.0,
) -> float:
    """Provable lower bound on the distance between AABB `pb` (shifted by `z_shift` in Z) and a target with AABB `tb`,
    tightened by the bounding-sphere-to-segment distance when the target is a straight line Edge."""
    lb = _box_distance(pb, tb, z_shift)
    if seg is not None:
        a, c = seg
        center = np.array(
            [(pb[0] + pb[3]) * 0.5, (pb[1] + pb[4]) * 0.5, (pb[2] + pb[5]) * 0.5 + z_shift], dtype=float
        )
        radius = 0.5 * math.sqrt((pb[3] - pb[0]) ** 2 + (pb[4] - pb[1]) ** 2 + (pb[5] - pb[2]) ** 2)
        lb = max(lb, _point_segment_distance(center, a, c) - radius)
    return lb


def neck_sweep_clearances(
    spreader_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    chain_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    ql_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    ql_swept_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    eye_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    rope_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]],
    placed_boxes: tuple[tuple[assembly.Placed, np.ndarray], ...],
    rope_raised_targets: list[tuple[cq.Shape, tuple[float, float, float, float, float, float]]] | None = None,
) -> list[Clearance]:
    """Sweep the 2D NECK_SWEEP_PANS x NECK_SWEEP_TILTS grid across spec.robot.SERVO_JOINTS limits and locally refine
    each row's coarse argmin in 2D (pan, tilt) at NECK_SWEEP_REFINE_STEP (0.01 rad), checking the finite-radius hoist
    rope at both standing (lift=0) and raised (lift=TRAVEL) and returning the sampled grid minimum for each hoist row
    (OPUS-R4-4, OPUS-R6-3, CARBON-R7-2)."""
    base_pose = check.default_pose()
    standing_mats = {link: assembly.link_matrix_mm(mat) for link, mat in link_transforms(base_pose).items()}
    standing_locs = {link: b.location(mat) for link, mat in standing_mats.items()}
    static_all = [
        (item.clash_solid.moved(standing_locs[item.link]), _world_box(corners, standing_mats[item.link]))
        for item, corners in placed_boxes
        if not item.skip_clash and item.link not in ("neck", "head")
    ]
    static_non_base = [
        (item.clash_solid.moved(standing_locs[item.link]), _world_box(corners, standing_mats[item.link]))
        for item, corners in placed_boxes
        if not item.skip_clash and item.link not in ("base", "neck", "head")
    ]
    neck_items = [
        (idx, item, corners)
        for idx, (item, corners) in enumerate(placed_boxes)
        if not item.skip_clash and item.link == "neck"
    ]
    head_items = [
        (idx, item, corners)
        for idx, (item, corners) in enumerate(placed_boxes)
        if not item.skip_clash and item.link == "head"
    ]
    raw_specs: list[tuple[str, list, list, float, float]] = [
        ("Robot to the spreader bar", spreader_targets, static_all, 100.0, 0.0),
        ("Robot to the 3/16 in. sling chains (r=10 mm)", chain_targets, static_all, 10.0, 0.0),
        ("Robot to the 5/16 in. quick links (natural plane)", ql_targets, static_all, 10.0, 0.0),
        ("Robot to the 5/16 in. quick links (swept r=14.5 mm)", ql_swept_targets, static_all, 2.0, 0.0),
        ("Head and arms to the DIN 582 eye nuts", eye_targets, static_non_base, 5.0, 0.0),
        ("Robot to the hoist rope (r=4.76 mm)", rope_targets, static_all, 100.0, 0.0),
    ]
    if rope_raised_targets is not None:
        raw_specs.append(("Robot to the hoist rope (r=4.76 mm), raised", rope_raised_targets, static_all, 100.0, TRAVEL))
    specs = [
        (what, [(ts, tb, _edge_endpoints(ts)) for ts, tb in tlist], static_parts, need, z_shift)
        for what, tlist, static_parts, need, z_shift in raw_specs
    ]
    static_floors = {
        what: _min_distance(static_parts, [(ts, tb) for ts, tb, _ in tlist], z_shift)
        for what, tlist, static_parts, _, z_shift in specs
    }
    worst: dict[str, tuple[float, float, float]] = {what: (float("inf"), 0.0, 0.0) for what, _, _, _, _ in specs}
    lift_locs = {z_shift: cq.Location(cq.Vector(0.0, 0.0, z_shift)) for _, _, _, _, z_shift in specs if z_shift != 0.0}

    def _eval_pan(pan: float, tilts: tuple[float, ...], active_specs: list) -> None:
        pose0 = base_pose | {"neck_pan": pan, "neck_tilt": tilts[0]}
        neck_mat = assembly.link_matrix_mm(link_transforms(pose0)["neck"])
        neck_loc = b.location(neck_mat)
        neck_boxes = [(idx, item, _world_box(corners, neck_mat)) for idx, item, corners in neck_items]
        neck_moved: dict[tuple[int, float], cq.Shape] = {}
        neck_floors: dict[str, float] = {}
        for what, tlist, _, _, z_shift in active_specs:
            upper = min(static_floors[what], worst[what][0])
            pairs = sorted(
                (
                    (lb, idx, item, ts)
                    for idx, item, pb in neck_boxes
                    for ts, tb, seg in tlist
                    if (lb := _target_lower_bound(pb, tb, seg, z_shift)) < upper
                ),
                key=lambda entry: entry[0],
            )
            best = upper
            for lb, idx, item, ts in pairs:
                if lb >= best:
                    break
                key = (idx, z_shift)
                if key not in neck_moved:
                    moved = item.clash_solid.moved(neck_loc)
                    if z_shift != 0.0:
                        moved = moved.moved(lift_locs[z_shift])
                    neck_moved[key] = moved
                best = min(best, float(neck_moved[key].distance(ts)))
            neck_floors[what] = best
            if best < worst[what][0]:
                worst[what] = (best, pan, tilts[0])
        for tilt in tilts:
            pose = base_pose | {"neck_pan": pan, "neck_tilt": tilt}
            head_mat = assembly.link_matrix_mm(link_transforms(pose)["head"])
            head_loc = b.location(head_mat)
            head_boxes = [(idx, item, _world_box(corners, head_mat)) for idx, item, corners in head_items]
            head_moved: dict[tuple[int, float], cq.Shape] = {}
            for what, tlist, _, _, z_shift in active_specs:
                upper = min(static_floors[what], neck_floors[what], worst[what][0])
                pairs = sorted(
                    (
                        (lb, idx, item, ts)
                        for idx, item, pb in head_boxes
                        for ts, tb, seg in tlist
                        if (lb := _target_lower_bound(pb, tb, seg, z_shift)) < upper
                    ),
                    key=lambda entry: entry[0],
                )
                best = upper
                for lb, idx, item, ts in pairs:
                    if lb >= best:
                        break
                    key = (idx, z_shift)
                    if key not in head_moved:
                        moved = item.clash_solid.moved(head_loc)
                        if z_shift != 0.0:
                            moved = moved.moved(lift_locs[z_shift])
                        head_moved[key] = moved
                    best = min(best, float(head_moved[key].distance(ts)))
                if best < worst[what][0]:
                    worst[what] = (best, pan, tilt)

    for pan in NECK_SWEEP_PANS:
        _eval_pan(pan, NECK_SWEEP_TILTS, specs)

    pan_lo, pan_hi = _SERVO_LIMITS["neck_pan"]
    tilt_lo, tilt_hi = _SERVO_LIMITS["neck_tilt"]
    coarse_pans = set(NECK_SWEEP_PANS)
    coarse_tilts = set(NECK_SWEEP_TILTS)
    pan_half = max(1, round(NECK_SWEEP_PAN_STEP / NECK_SWEEP_REFINE_STEP))
    tilt_half = max(1, round(NECK_SWEEP_TILT_STEP / NECK_SWEEP_REFINE_STEP))
    # Stage 1: refine tilt around each coarse argmin (keeps neck transforms constant at p0), then stage 2: refine 2D
    # (+/-pan_half in pan x +/-2 in tilt) around the refined tilt argmin.
    tilt_refine: dict[float, list[tuple[tuple[float, ...], list]]] = {}
    for spec in specs:
        _, p0, t0 = worst[spec[0]]
        ts = tuple(
            sorted(
                {
                    round(max(tilt_lo, min(tilt_hi, t0 + ti * NECK_SWEEP_REFINE_STEP)), 4)
                    for ti in range(-tilt_half, tilt_half + 1)
                }
                - (coarse_tilts if p0 in coarse_pans else set())
            )
        )
        if ts:
            tilt_refine.setdefault(p0, []).append((ts, [spec]))
    for p0, entries in sorted(tilt_refine.items()):
        for ts, active in entries:
            _eval_pan(p0, ts, active)
    pan_refine: dict[tuple[float, tuple[float, ...]], list] = {}
    for spec in specs:
        _, p0, t0 = worst[spec[0]]
        ts = tuple(
            sorted(
                {
                    round(max(tilt_lo, min(tilt_hi, t0 + ti * NECK_SWEEP_REFINE_STEP)), 4)
                    for ti in range(-2, 3)
                }
            )
        )
        for pi in range(-pan_half, pan_half + 1):
            p = round(max(pan_lo, min(pan_hi, p0 + pi * NECK_SWEEP_REFINE_STEP)), 4)
            pan_refine.setdefault((p, ts), []).append(spec)
    for (p, ts), active in sorted(pan_refine.items()):
        _eval_pan(p, ts, active)

    return [
        Clearance(
            what,
            f"neck sweep min (pan {worst[what][1]:+.2f}, tilt {worst[what][2]:+.2f})",
            worst[what][0],
            need,
        )
        for what, _, _, need, _ in specs
    ]


def clearances(
    h: dict[str, float], frame_pieces: list[Piece], hoist_pieces: list[Piece], hanger_piece: Piece
) -> list[Clearance]:
    frame_shape = cq.Compound.makeCompound([p.shape for p in frame_pieces])
    knee = cq.Compound.makeCompound([p.shape for p in frame_pieces if p.name == "Knee brace"])
    spreader = cq.Compound.makeCompound([p.shape for p in hoist_pieces])
    spreader_top = spreader.moved(cq.Location(cq.Vector(0.0, 0.0, TRAVEL)))
    slings = sling_solids(h)
    rope_floor = rope_solids(h, 0.0)
    rope_raised = rope_solids(h, TRAVEL)
    frame_targets = [(p.shape, _box_tuple(p.shape.BoundingBox())) for p in frame_pieces]
    spreader_targets = [(p.shape, _box_tuple(p.shape.BoundingBox())) for p in hoist_pieces]
    chain_targets = [(s, _box_tuple(s.BoundingBox())) for s in slings["chains"]]
    ql_targets = [(s, _box_tuple(s.BoundingBox())) for s in slings["quick_links"]]
    ql_swept_targets = [(s, _box_tuple(s.BoundingBox())) for s in slings["quick_links_swept"]]
    eye_targets = [(s, _box_tuple(s.BoundingBox())) for s in slings["eye_nuts"]]
    rope_targets_by_lift = {
        0.0: [(s, _box_tuple(s.BoundingBox())) for s in rope_floor],
        TRAVEL: [(s, _box_tuple(s.BoundingBox())) for s in rope_raised],
    }
    rope = cq.Compound.makeCompound(rope_floor)
    nut_shape = hanger_nuts()
    nut_targets = [(nut_shape, _box_tuple(nut_shape.BoundingBox()))]
    placed_boxes = _placed_with_boxes()
    out = []
    for name, pose in POSES.items():
        mats = {link: assembly.link_matrix_mm(mat) for link, mat in link_transforms(pose).items()}
        locs = {link: b.location(mat) for link, mat in mats.items()}
        world = [
            (item, item.clash_solid.moved(locs[item.link]), _world_box(corners, mats[item.link]))
            for item, corners in placed_boxes
            if not item.skip_clash
        ]
        all_parts = [(s, bb) for _, s, bb in world]
        non_base = [(s, bb) for item, s, bb in world if item.link != "base"]
        for lift, where in ((0.0, "standing on the floor"), (TRAVEL, "raised to the top")):
            label = f"{name}, {where}"
            out.append(Clearance("Robot to the frame", label, _min_distance(all_parts, frame_targets, lift), 150.0))
            if lift == 0.0:
                out.append(
                    Clearance("Robot to the spreader bar", label, _min_distance(all_parts, spreader_targets), 100.0)
                )
                out.append(
                    Clearance(
                        "Robot to the 3/16 in. sling chains (r=10 mm)",
                        label,
                        _min_distance(all_parts, chain_targets),
                        10.0,
                    )
                )
                out.append(
                    Clearance(
                        "Robot to the 5/16 in. quick links (natural plane)",
                        label,
                        _min_distance(all_parts, ql_targets),
                        10.0,
                    )
                )
                out.append(
                    Clearance(
                        "Robot to the 5/16 in. quick links (swept r=14.5 mm)",
                        label,
                        _min_distance(all_parts, ql_swept_targets),
                        2.0,
                    )
                )
                out.append(
                    Clearance(
                        "Head and arms to the DIN 582 eye nuts", label, _min_distance(non_base, eye_targets), 5.0
                    )
                )
            out.append(
                Clearance(
                    "Robot to the hoist rope (r=4.76 mm)",
                    label,
                    _min_distance(all_parts, rope_targets_by_lift[lift], lift),
                    100.0,
                )
            )
        if not name.startswith("head "):
            leg_parts = [
                (s, bb)
                for item, s, bb in world
                if item.link.endswith(LEG_LINKS) or (item.link == "base" and item.group == "leg_actuators")
            ]
            out.append(
                Clearance(
                    "Legs to the leg hanger plate's eye bolt nuts",
                    name,
                    _min_distance(leg_parts, nut_targets),
                    5.0,
                )
            )
    out.extend(
        neck_sweep_clearances(
            spreader_targets,
            chain_targets,
            ql_targets,
            ql_swept_targets,
            eye_targets,
            rope_targets_by_lift[0.0],
            placed_boxes,
            rope_raised_targets=rope_targets_by_lift[TRAVEL],
        )
    )
    out.append(Clearance("Spreader bar to the frame", "raised to the top", spreader_top.distance(frame_shape), 10.0))
    out.append(Clearance("Hoist rope to the knee brace", "any", rope.distance(knee), 10.0))
    out.append(
        Clearance(
            "Hip yaw actuators to the leg hanger plate's holes",
            "any",
            hip_yaw_actuators().distance(hanger_piece.shape),
            3.0,
        )
    )
    out.extend(c9_zero_pin_clearances(hanger_piece))
    return out


def shopping(boards: dict[str, list[list[Piece]]], rope_ft: int, chain_ft: int) -> list[Buy]:
    return [
        Buy("2x4 x 8 ft stud", len(boards["2x4"]), 4.48, "frame, spreader"),
        Buy("2x6 x 8 ft", len(boards["2x6"]), 8.98, "beam"),
        Buy("23/32 in. plywood project panel, 2 x 2 ft", 1, 13.98, "leg hanger plate"),
        Buy("3 in. swivel caster with brake", 4, 9.98, "under the base rails"),
        Buy("1/4 x 1-1/4 in. lag screw", 16, 0.38, "casters"),
        Buy("3/8-16 x 7 in. carriage bolt, with washer and nut", 7, 2.28, "beam to uprights, spacer to beam"),
        Buy("Steel angle, Simpson A35 or similar", 6, 1.28, "uprights to rails, knee braces to uprights"),
        Buy("#9 x 3 in. construction screws, 1 lb", 1, 11.98, "everything wood to wood"),
        Buy(
            "3/8-16 x 4 in. forged shoulder eye bolt, with washer and nut",
            4,
            7.98,
            "beam centre, spreader",
        ),
        Buy(
            "3/8-16 x 8 in. forged shoulder eye bolt, with washer and nut",
            1,
            9.98,
            "left beam guide pulley (horizontally through beam, left upright, beam)",
        ),
        Buy(
            "3/8-16 x 1-1/2 in. forged shoulder eye bolt, with washer and nut",
            2,
            6.98,
            "leg hanger plate",
        ),
        Buy(
            f"Single-sheave pulley block for 3/8 in. rope, rated {PULLEY_RATING_LB} lb or more",
            2,
            14.98,
            "centre of beam, and left beam guide above cleat",
        ),
        Buy("3/8 in. double-braid polyester rope, by the foot", rope_ft, 0.45, "hoist line"),
        Buy("4-1/2 in. cleat", 1, 6.98, "on the upright, ties off the hoist line"),
        Buy("3/16 in. grade 30 proof coil chain, by the foot", chain_ft, 2.49, "the two slings"),
        Buy(
            f"1/4 in. quick link, rated {QUICK_LINK_1_4_WLL_LB} lb WLL or more",
            3,
            3.48,
            "chains to the spreader's eye bolts, one spare",
        ),
        Buy(
            f"5/16 in. quick link, rated {QUICK_LINK_5_16_WLL_LB:,} lb WLL or more",
            4,
            4.48,
            "both overhead pulleys (3.2 kN rated), and chains to the robot's eye nuts "
            "(a 1/4 in. link opens about 7.4 mm, under the DIN 582 ring's 8 mm)",
        ),
        Buy(
            f"Four {hanger_screw().spec} (+ 4 extra DIN 125 M4 washers, 8 total) + "
            f"{4 * (HANGER_FENDER_COUNT + 1)} x 3/16 in. (M4) x 1 in. x {HANGER_FENDER_T:g} mm steel fender washers",
            1,
            8.98,
            "leg hanger plate to the pelvis plate P02 clinch nuts",
        ),
        Buy("Foam pipe insulation, 6 ft", 2, 3.98, "pad the uprights"),
        Buy("50 lb tube sand", 1, 6.98, "the drop test"),
    ]


def hanger_screw() -> waist.TabScrew:
    """The leg hanger plate's screws: through the clinch nuts like the torso's tab screws and no further under P02,
    where L01's flange sweeps as the hip yaws, always on two DIN 125 washers + two 3/16 in. (M4) steel fender washers
    so bearing stress stays under 4 MPa on plywood and nominal tip (3.08 mm) sits centred in [2.50, 3.96] mm
    (Audit 2026-12-07, tk1-spec-cad-14, NEON-7, NEON-R5-4, Deep-W2 MAJ-2)."""
    plate = torso.PELVIS_Z1 - torso.PELVIS_Z0
    screw = waist.tab_screw(PLY + HANGER_FENDER_STACK + HANGER_EXTRA_DIN125, plate, washer=True, bounded=True)
    tip = screw.tip_below(plate)
    worst_long = tip + b.length_tolerance(screw.length) + HANGER_WASHER_TOL
    if HANGER_DRY_FIT_MIN <= tip <= leg.WAIST_TIP + 1e-6 and worst_long <= leg.WAIST_TIP + leg.WAIST_TIP_SPREAD + 1e-6:
        return screw
    raise ValueError(
        f"no standard M4 through {PLY:.1f} mm plywood + {HANGER_FENDER_STACK:.1f} mm fender washers + "
        f"{HANGER_DIN125_COUNT} DIN 125 washers lands in [{HANGER_DRY_FIT_MIN:.2f}, {leg.WAIST_TIP:.2f}] mm nominal "
        f"(<= {leg.WAIST_TIP + leg.WAIST_TIP_SPREAD:.2f} mm worst-case) under P02"
    )


def build() -> Report:
    standing_mats = {link: assembly.link_matrix_mm(mat) for link, mat in link_transforms(POSES["standing"]).items()}
    standing_boxes = [(item, _world_box(corners, standing_mats[item.link])) for item, corners in _placed_with_boxes()]
    robot_top = float("-inf")
    for item, bb in sorted(standing_boxes, key=lambda pair: -pair[1][5]):
        if bb[5] <= robot_top:
            break
        zmax = item.clash_solid.moved(b.location(standing_mats[item.link])).BoundingBox().zmax
        robot_top = max(robot_top, float(zmax))
    h = heights(robot_top)
    frame_pieces = frame(h)
    hoist_pieces = hoist(h)
    hanger_piece = hanger()
    boards = pack([p for p in frame_pieces + hoist_pieces if p.stock])
    ropes = lines(h)
    rope_mm = sum(edge.Length() for edge in ropes["rope"]) + TRAVEL + h["legs_drop"] + 1500.0
    chain_mm = sum(edge.Length() for edge in ropes["chains"])
    rope_ft = math.ceil(rope_mm / (12 * INCH))
    chain_ft = math.ceil(chain_mm / (12 * INCH)) + 1
    return Report(
        frame=frame_pieces,
        hoist=hoist_pieces,
        hanger=hanger_piece,
        boards=boards,
        shopping=shopping(boards, rope_ft, chain_ft),
        checks=clearances(h, frame_pieces, hoist_pieces, hanger_piece),
        heights=h,
        rope_ft=rope_ft,
        chain_ft=chain_ft,
        hanger_screw=(
            f"{hanger_screw().spec} (two DIN 125 washers total), plus {HANGER_FENDER_COUNT} x 3/16 in. (M4) x 1 in. x "
            f"{HANGER_FENDER_T:g} mm steel fender washers"
        ),
    )


def inches(mm: float) -> str:
    sixteenths = Fraction(round(mm / INCH * 16), 16)
    whole = int(sixteenths)
    part = sixteenths - whole
    return f"{whole}-{part.numerator}/{part.denominator} in." if part else f"{whole} in."


def above_floor(z: float) -> str:
    return f"{z - FLOOR:,.0f} mm ({inches(z - FLOOR)})"


def cut_list(report: Report) -> str:
    rows = ["| Board | Cut into | Ends |", "|---|---|---|"]
    for stock, bins in report.boards.items():
        for n, board in enumerate(bins, 1):
            cuts = " + ".join(
                f"{p.name.split(',')[0].lower()} {float(p.size):,.0f} mm ({inches(float(p.size))})"
                for p in board
            )  # type: ignore[arg-type]
            ends = "; ".join(sorted({p.note for p in board}))
            rows.append(f"| {stock} #{n} | {cuts} | {ends} |")
    x, y = report.hanger.size  # type: ignore[misc]
    rows.append(
        f"| Plywood panel | leg hanger plate {x:.0f} x {y:.0f} mm ({inches(x)} x {inches(y)}) | square |"
    )
    return "\n".join(rows)


def _fmt_mm(value: float) -> str:
    """Format a millimetre clearance cleanly without banker's-rounding fractional values like 0.5 mm to 0 (NEON-R4-7)."""
    return f"{value:,.1f}" if abs(value - round(value)) > 1e-6 else f"{value:,.0f}"


def _fmt_coord(value: float) -> str:
    """Format a millimetre coordinate without printing a misleading '+' sign on zero (Deep-W2 MIN-1)."""
    return "0.0" if abs(value) < 0.05 else f"{value:+.1f}"


def markdown(report: Report) -> str:
    h = report.heights
    shop = "\n".join(
        f"| {b.item} | {b.qty} | ${b.unit:,.2f} | ${b.qty * b.unit:,.2f} | {b.use} |" for b in report.shopping
    )
    checks = "\n".join(
        f"| {c.what} | {c.pose} | "
        f"{f'{c.gap:,.1f}' if abs(c.gap) < 1.0 or abs(c.need - round(c.need)) > 1e-6 or c.pose.startswith('neck sweep') else f'{c.gap:,.0f}'} mm | "
        f"{_fmt_mm(c.need)} mm | {'yes' if c.ok else 'NO'} |"
        for c in report.checks
    )
    centres = ", ".join(f"({_fmt_coord(x)}, {_fmt_coord(y)})" for x, y in hip_yaw_centres())
    upright = next(p for p in report.frame if p.name == "Upright")
    beam = next(p for p in report.frame if p.name.startswith("Beam, on edge"))
    hx, hy = HANGER_HALF
    hanger = hanger_screw()
    hanger_tip = hanger.tip_below(torso.PELVIS_Z1 - torso.PELVIS_Z0)
    hanger_js15 = b.length_tolerance(hanger.length)
    direct_short = leg.C9_YAW_ZERO_SPAN - leg.LEG_ZERO_PIN.length
    c9_worst_grip = leg.C9_YAW_ZERO_PIN.length - b.DOWEL_LENGTH_TOL - leg.C9_YAW_ZERO_SPAN
    return f"""# Workshop hoist

Generated by `tools/fixtures.py` from the spec and the CAD. Rerun `uv run python -m tools.fixtures` after any change
to the robot's size; it fails if the robot no longer clears the frame.

A rolling frame of 2x4s and a 2x6 that holds the tk1 up while you build it, and catches it while it learns to walk.
The robot hangs by its two DIN 582 M8 eye nuts (on the torso top plate T02) from a spreader bar, on a rope over a pulley to
a cleat. Raise it until its feet are off the floor to build and zero it, wheel it where you need it, and lower it
until it stands on its own with the rope slack to test it. Before the top half exists, a plywood hanger plate takes
the torso's place on the pelvis plate so the legs can hang from the same rope. Nothing here needs to look good. All
of it comes from a home centre such as Home Depot.

![The hoist with the robot hanging in it](img/fixtures.png)

## Sizes

| | |
|---|---|
| Clear width between the uprights | {2 * HALF_WIDTH:,.0f} mm ({inches(2 * HALF_WIDTH)}); the robot is 0.49 m wide with its arms down |
| Footprint | {BASE_RAIL:,.0f} mm ({inches(BASE_RAIL)}) long, {2 * (HALF_WIDTH + THICK / 2) + FOUR:,.0f} mm wide outside the base rails |
| Height to the top of the beam | {above_floor(h["top"])} on 3 in. casters. It fits under an 8 ft ceiling, but not through a door: the beam unbolts |
| Top of the phone, robot standing | {above_floor(h["robot_top"])} |
| Spreader bar underside, robot standing | {above_floor(h["spreader_bottom"])} |
| Hoist travel | {TRAVEL:,.0f} mm: at the top, the feet are {TRAVEL:,.0f} mm off the floor and the waist is at {above_floor(waist.WAIST_Z + TRAVEL)} |
| Cleat | {above_floor(h["cleat"])}, on the front face of the left upright |

## Cut list

Eight-foot boards, packed so you buy as few as possible. Measure the long side of each brace; both of its ends are
cut at 45 degrees, square to each other, so one end sits flat on a rail or a beam and the other flat against an
upright.

{cut_list(report)}

## Shopping list

Prices are estimates from typical Home Depot shelf prices, not checked against the store. Total
**${report.total:,.2f}**. Skip anything you already own.

| Item | Qty | Each | Total | For |
|---|---|---|---|---|
{shop}

No PVC. Under a 20 kg robot falling into the rope, PVC pipe bends and cracks where a 2x4 does not, and a 2x4 costs
less for the strength.

## Building the frame

1. Cut the pieces on the cut list.
2. Screw a caster under each end of each base rail, centred, with four lag screws. Use casters with brakes on all
   four; lock them whenever the robot is hanging and you are not moving it.
3. Stand an upright on the middle of each base rail ({upright.size:,.0f} mm, {inches(float(upright.size))}), with its
   3-1/2 in. face toward the front. Fix it with two 3 in. screws up through the rail and a steel angle on each side.
4. Fit the two side braces on each rail, one in front of the upright and one behind, with 3 in. screws at both ends.
   The upright should now stand plumb on its own.
5. Screw the two spacer 2x4s together flat, one on the other. They make a block {2 * HALF_WIDTH:,.0f} mm long that
   fits exactly between the uprights.
6. Clamp the two 2x6 beam boards on edge to the front and back faces of the uprights, tops flush with the upright
   tops ({beam.size:,.0f} mm long, {inches(float(beam.size))}, running {OVERHANG:,.0f} mm past each upright). Slide the
   spacer block between them, its underside flush with the beam's underside. Drill 7/16 in. through beam, upright,
   beam at each end, two bolts per end, and through beam, spacer, beam at the two quarter points and 100 mm to one
   side of the middle, clear of the pulley's eye bolt there. Fit 3/8 x 7 in. carriage bolts. The frame now knocks
   down into two sides and a beam.
7. Fit a knee brace under the spacer block at each end, against the upright, with screws and a steel angle.
8. Drill 7/16 in. up through the middle of the spacer block and fit a 3/8 x 4 in. forged eye bolt, eye down, washer and
   nut on top. Hang the centre pulley from it with a 5/16 in. quick link (rated {QUICK_LINK_5_16_WLL_LB:,} lb WLL or more).
   Drill a horizontal 7/16 in. hole through front beam, left upright, and rear beam 45 mm above the beam's underside,
   fit the 3/8 x 8 in. forged eye bolt with its eye facing forward (+X), washer and nut on the back, and hang the second
   guide pulley from it on a 5/16 in. quick link so the rope runs horizontally overhead past the knee brace and straight
   down the front of the left upright to the cleat, keeping the arm workspace completely clear at every lift height.
9. Screw the cleat to the front face of the left upright at {CLEAT_HEIGHT:,.0f} mm.
10. Wrap the uprights in foam pipe insulation from 0.6 m up to the beam, so a swinging robot meets foam.

## The spreader and the slings

The spreader bar is two 2x4s, {SPREADER:,.0f} mm ({inches(SPREADER)}) long, screwed together flat. Drill three 7/16 in.
holes through both: one in the middle and one {SPREADER_EYE:,.0f} mm either side of it. Fit a forged eye bolt in each,
the middle one eye up and the outer two eye down. The rope ties to the middle eye with a bowline. Each sling is a
length of 3/16 in. chain leaning outward at {sling_angle_deg(h):.1f} degrees from vertical (within the DIN 582 M8 eye
nut's 45 degree rated in-plane pull angle, keeping the finite-radius chains and quick links clear of the head, H04, and
phone across full neck pan and tilt) with a quick link at each end: one to an outer eye of the spreader (1/4 in., rated
{QUICK_LINK_1_4_WLL_LB} lb WLL or more), one to the robot's eye nut, a 5/16 in. link (rated {QUICK_LINK_5_16_WLL_LB:,} lb WLL or more), since a 1/4 in. one does not open over the nut's 8 mm ring. Buy {report.chain_ft} ft of chain and cut it into two equal slings; adjust by a link until the robot hangs level. Keep both DIN 582 eye nuts torqued and aligned across the robot (YZ plane) with a paint-pen witness mark so neither twists under sling load.

The rope: {report.rope_ft} ft of 3/8 in. polyester, from the spreader up over the centre pulley, horizontally forward to
the left beam guide pulley, and down along the front of the left upright to the cleat.
Polyester stretches little, so the slack you set is the slack you get.

## The leg hanger plate

A {2 * hx:.0f} x {2 * hy:.0f} mm piece of the plywood panel. It bolts down onto the pelvis plate P02 exactly as the
torso's four tabs do, into the same clinch nuts, so the legs can hang from the hoist before the top half exists, and
"one leg on its stand" in commissioning C9 is one leg on this plate in the hoist, checked joint by joint with
`sysid.bench`: the daemon runs the legs only once both are fitted.

- Four 3/16 in. holes for the waist screws, {abs(waist.SCREWS[0][0]) * 2:.0f} mm apart front to back and
  {abs(waist.SCREWS[0][1]) * 2:.0f} mm apart side to side, centred on the plate. Screws: {report.hanger_screw}, four.
  The 3/16 in. (M4) ID fender-washer stack keeps bearing stress under 4 MPa on the plywood and sets the tip
  {hanger_tip:.2f} mm under P02 nominally (centred between the {HANGER_DRY_FIT_MIN:.1f} mm floor that clears PEM S-M4-0
  T_max {waist.NUT_BELOW_MAX:.2f} mm with >= 2.5 full thread pitches and the torso tab screws' {leg.WAIST_TIP:.2f} mm
  reach, clear of L01's flange as the hip yaws). Because that {leg.WAIST_TIP - HANGER_DRY_FIT_MIN:.2f} mm window is
  narrower than combined plywood, stamped-washer (±{HANGER_WASHER_TOL:.2f} mm), and M4x{hanger.length} js15
  (±{hanger_js15:.2f} mm) variation, measure the combined stack (plywood + {HANGER_FENDER_COUNT} fender washers +
  {HANGER_DIN125_COUNT} DIN 125 washers + actual screw length) or dry-fit one screw through the stack and P02 to
  confirm {HANGER_DRY_FIT_MIN:.1f} to {leg.WAIST_TIP:.1f} mm protrusion under P02: if it runs long
  (> {leg.WAIST_TIP:.1f} mm), swap one DIN 125 washer for a third fender washer (+0.7 mm stack, using the 4 spare
  fender washers in the shopping list); if it runs short (< {HANGER_DRY_FIT_MIN:.1f} mm), remove one DIN 125 washer
  (-0.8 mm stack, keeping one DIN 125 washer and two 1 in. fender washers on the plywood).
- Two 3-1/2 in. holes with a hole saw, centred at {centres} mm from the plate's centre (x forward, y left): the hip yaw
  actuators stand 41 mm above the pelvis plate, into the space the torso normally covers.
- Two 1/4 in. holes at {', '.join(f'({_fmt_coord(x)}, {_fmt_coord(y)})' for x, y in hip_yaw_pins())} mm, over the hip yaw zero-pin
  holes in P02, so hip yaw can be pinned at zero in C9 with the legs hung from this plate. Use the dedicated longer
  C9 hip-yaw zero pins from `cad/out/fasteners.csv` (`{leg.C9_YAW_ZERO_PIN}`): the {leg.LEG_ZERO_PIN.length} mm leg zero pins sit {direct_short:.1f} mm
  below the top of the 23/32 in. plywood when seated in L01 and cannot be gripped from above, whereas the longer pins seat on L01's blind
  floor and leave {c9_worst_grip:.1f} mm protruding above the plywood even at ISO 2338 -0.5 mm length tolerance to grip and verify removed.
- Two 7/16 in. holes on the centre line, {HANGER_EYE_Y:.0f} mm either side, for two 1-1/2 in. forged eye bolts, eye
  up. Not the 4 in. ones: a long bolt would reach down into the legs. The slings clip to these instead of the robot's
  eye nuts.
- On the same chains the legs hang {h["legs_drop"]:,.0f} mm higher than the whole robot would, so let out that much more
  rope to stand them on the floor. With one leg fitted the plate hangs tilted; take links out of the chain on the
  leg's side until it hangs level.

## Load and the drop test

The robot weighs up to {ROBOT_KG:.2f} kg on its legs, its mass budget. Falling into 50 mm of slack on polyester rope, the peak pull is an
estimate of about {DESIGN_LOAD / 1000:.1f} kN, seven to eight times its weight. Each rated part is chosen above that: the
chain's working load is 800 lb (3.6 kN), a 3/8 in. forged shoulder eye bolt's is about 1,400 lb (6 kN) straight up,
and the pulley needs {PULLEY_RATING_LB} lb ({PULLEY_RATING_LB * LBF / 1000:.1f} kN) or more and hangs from a 5/16 in.
quick link rated {QUICK_LINK_5_16_WLL_LB:,} lb ({QUICK_LINK_5_16_WLL_LB * LBF / 1000:.1f} kN) WLL or more, because both
carry both legs of the rope; the 1/4 in. spreader quick links need {QUICK_LINK_1_4_WLL_LB} lb ({QUICK_LINK_1_4_WLL_LB * LBF / 1000:.1f} kN) WLL or more. The robot's own lift points are
DIN 582 M8 eye nuts, 140 kg each, on M8 screws from below. The beam is two 2x6s on edge with a solid spacer; at
{DESIGN_LOAD * 2 / 1000:.1f} kN in the middle it is stressed to a few MPa, well inside what framing lumber carries.

The load is an estimate, so test it before the robot hangs from it:

1. Hang the 50 lb ({SAND_KG:.1f} kg) tube of sand from the spreader, the same chains and quick links, in place of the
   robot. It weighs more than the robot.
2. Set 100 mm of slack, twice what walking tests use, and drop it ten times by lifting it and letting go.
3. Check that nothing has moved: no bent eye bolt, no opened quick link, no crushed wood under a washer, no loose
   carriage bolt, the frame still square. Then hang the robot.

Repeat the drop test after moving the frame to another room or rebuilding it.

## Using it

- **Building.** Hang the top module, or the legs on the hanger plate, at whatever height suits the job, and lock the
  casters. Tie off at the cleat with a cleat hitch.
- **Zeroing** (build guide section 6). Raise the robot until the feet are clear so every joint hangs free.
- **Walking** (C9). Lower the robot until it stands, then let out 50 mm more and tie off. Unlock the casters; one person
  pushes the frame along behind the robot and keeps the rope slack, another holds the RC stop.

## Clearance checks

The robot from the CAD (including massless D435i and iPhone USB-C cable keep-outs via `clash_solid`), standing and
raised to the top of the hoist's travel, in {len(POSES)} named poses (including full arm abduction) plus a
{len(NECK_SWEEP_PANS)} x {len(NECK_SWEEP_TILTS)} uniform-grid ({NECK_SWEEP_PAN_STEP:g} rad pan,
{NECK_SWEEP_TILT_STEP:g} rad tilt, {NECK_SWEEP_REFINE_STEP:g} rad local 2D pan/tilt refinement) neck sweep across the
servo limits reporting the sampled grid minimum for each hoist target, against the frame, the spreader, the
finite-radius 3/16 in. chains, the 5/16 in. quick links, the DIN 582 eye nuts, and the finite-radius 3/8 in. hoist rope
(checked both standing and raised to full travel).

| Between | Pose | Gap | Needs | OK |
|---|---|---|---|---|
{checks}
"""


def render(report: Report) -> Path:
    """The frame with the robot raised halfway, the way it hangs while being built."""
    lift = TRAVEL / 2
    shapes = [p.shape.moved(cq.Location(cq.Vector(0.0, 0.0, lift))) for p in report.hoist]
    shapes += [p.shape for p in report.frame]
    shapes.append(robot(POSES["standing"], lift))
    slings = sling_solids(report.heights, lift)
    shapes += slings["chains"] + slings["quick_links"] + slings["eye_nuts"]
    shapes += rope_solids(report.heights, lift)
    return contact_sheet(cq.Compound.makeCompound(shapes), IMAGE, ("iso", "front", "left"), 700)


def main() -> int:
    report = build()
    for c in report.checks:
        gap_s = (
            f"{c.gap:8.1f}"
            if abs(c.gap) < 1.0 or abs(c.need - round(c.need)) > 1e-6 or c.pose.startswith("neck sweep")
            else f"{c.gap:8.0f}"
        )
        print(f"{'ok ' if c.ok else 'BAD'} {c.what:<52} {c.pose:<34} {gap_s} mm (needs {_fmt_mm(c.need)})")
    if report.problems:
        print(f"{len(report.problems)} clearance problems; docs not written")
        return 1
    DOC.write_text(markdown(report))
    print(render(report))
    from tools import renders

    if renders.MANIFEST.exists():
        renders.write_manifest(only_jobs=("fixtures",))
    print(f"wrote {DOC.relative_to(REPO)}, total ${report.total:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
