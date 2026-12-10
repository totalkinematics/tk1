"""Neck and head: two STS3215 servos, the RealSense depth camera, and the colour stereo pair.

The pan servo hangs under the torso top plate. The tilt servo rides on it in a printed cradle, and the
head shell is a yoke on the tilt servo's two horns. The stereo pair sits at eye height on the tilt
axis line, so a head tilt rotates the eyes without swinging them through an arc.
"""

from __future__ import annotations

import math

import numpy as np

from cad import phone, torso
from cad.lib import build as b
from cad.lib.fastener_mass import PAN_HEAD
from cad.lib.hardware import (
    HORN_SQUARE,
    STS3215_AXIS_X,
    STS3215_BODY,
    STS3215_CAP_TOP,
    STS3215_FLANGE_HALF,
    STS3215_HORN_BOTTOM,
    STS3215_HORN_BOTTOM_CLEARANCE,
    STS3215_HORN_TOP,
    STS3215_HORN_TOP_CLEARANCE,
    servo,
)
from cad.lib.part import Assembly, Component, Fastener, Part
from spec.robot import DIMENSIONS as D

MM = 1000.0
NECK_Z = (D.hip_to_shoulder + D.shoulder_to_neck) * MM
"""Neck pan joint origin in the base frame (`hip_to_shoulder + shoulder_to_neck` = 433.0 mm): 0.968 mm above T02's
top face (`torso.TOP_Z + torso.TOP_SHEET` = 432.032 mm). Features referenced to T02's top face use `torso.TOP_Z +
torso.TOP_SHEET` directly (Audit 2026-12-07, OPUS-R3-9)."""
TILT_Z = D.neck_to_tilt * MM
EYE_Z = D.eye_height * MM
EYE_X = D.eye_forward * MM
BASELINE = D.eye_baseline * MM

PAN_SERVO = np.array(
    [
        [1.0, 0.0, 0.0, -STS3215_AXIS_X],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, torso.TOP_Z - torso.PAN_SERVO_SPACER - STS3215_FLANGE_HALF],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""Pan servo in the base frame: output axis on the neck axis, real +15.9 mm mounting flanges seated on four 4.0 mm
spacers under T02 so the +17.0 mm gearbox cap and +18.7 mm top horn stay cleanly below T02 (Audit 2026-12-07, NEON-2)."""
PAN_HORN_TOP = float(PAN_SERVO[2, 3]) + STS3215_HORN_TOP - NECK_Z
"""Top of the pan horn in the neck frame."""

TILT_SERVO = np.array(
    [
        [1.0, 0.0, 0.0, -STS3215_AXIS_X],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, TILT_Z],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""Tilt servo in the neck frame: output axis along Y through the tilt axis, case extending backward."""
SERVO_HALF_W = STS3215_BODY[1][1]
SERVO_HALF_H = STS3215_BODY[1][2]
CASE_X0 = STS3215_BODY[0][0] - STS3215_AXIS_X
CASE_X1 = STS3215_BODY[1][0] - STS3215_AXIS_X
CHEEK_FIT = 0.15
"""Per-side MJF fit clearance between H01's cheeks and the tilt servo's real +-15.9 mm mounting flanges (NEON-1)."""
CHEEK_IN = STS3215_FLANGE_HALF + CHEEK_FIT
"""Inner face of H01's tilt-servo mounting cheeks (+-16.05 mm; NEON-1)."""
CHEEK = 2.6
"""Thickness of H01's tilt-servo mounting cheeks (outer faces at +-18.65 mm, clear of H02 yokes and Molex plugs)."""
FLOOR = 3.0
H01_LOWER_DIA = 18.8
"""Stepped lower pan-horn boss OD on H01: passes through T02's 19.8 mm bore with 0.50 mm nominal radial clearance
(clearing post-centring worst-case 0.314 mm by 0.186 mm and 1.71x the 6-term uncentred RSS 0.292 mm while leaving
0.80 mm radial PA12 wall outside the Ø3.2 M3 holes and 1.79 mm clearance to T02's M2 pan heads; NEON-2, OPUS-R3-3)."""
H01_STEP_Z = torso.TOP_Z + torso.TOP_SHEET + PAN_HEAD["M2"][1] + 0.8 - NECK_Z
"""Neck-frame Z where H01 flares from its 18.8 mm lower boss to 28.0 mm, leaving 0.80 mm axial clearance above T02's
four M2 pan screw heads (NEON-2, OPUS-R3-3)."""
H01_BASE = 7.0
"""Thickness of H01's pan-horn flange under the counterbored M3 screw heads (selects M3x10 with 3.12 full pitches at
-js15 - YOKE_MJF_TOL and 0.86 mm clearance to the servo case at +js15 + YOKE_MJF_TOL; NEON-2, NEON-7)."""
H01_PAN_CLEARANCE = 3.2
"""ISO 273 close-fit M3 clearance holes in H01's 18.8 mm lower boss (leaving 0.80 mm radial PA12 wall)."""
H01_CENTRE_BORE_DIA = 6.8
"""Central clearance bore in H01's pan-horn base clearing the pan horn's proud Ø5.4 mm retaining screw (NEON-3)."""
H01_CENTRE_BORE_DEPTH = 2.5
"""Depth of H01's central spline-screw clearance bore (1.00 mm above the 1.50 mm proud screw head; NEON-3)."""
YOKE = 3.0
YOKE_MJF_TOL = 0.15
"""PA12 MJF wall thickness tolerance applied to H01 and H02 horn screw stack-ups."""
YOKE_HUB_R = 10.5
"""Radius of H02's yoke arm hubs around the tilt axis (1.80 mm wall outside M3 holes, 1.29 mm clear of Molex 5264
plugs at the rear connector ports; OPUS-R2-3)."""
YOKE_BOTTOM = 3.5
"""Thickness of H02's -Y yoke arm seated directly on the real -17.7 mm bottom idler horn. Sweeping both yoke arms
forward into +X keeps them completely clear of the rear pins and seated Molex 5264 plugs across -35..+35 deg without
stepping the arm outboard (Audit 2026-12-07, OPUS-R2-3)."""
YOKE_TOP_SCREW = b.socket_head("M3", YOKE, STS3215_HORN_TOP_CLEARANCE, seat=6.0, stack_tol=YOKE_MJF_TOL)
YOKE_BOTTOM_SCREW = b.socket_head(
    "M3",
    YOKE_BOTTOM,
    STS3215_HORN_BOTTOM_CLEARANCE,
    min_engagement_diameters=0.8,
    seat=6.0,
    stack_tol=YOKE_MJF_TOL,
)
H01_PAN_SCREW = b.socket_head(
    "M3",
    H01_BASE,
    STS3215_HORN_TOP_CLEARANCE,
    min_engagement_diameters=0.65,
    seat=6.2,
    stack_tol=YOKE_MJF_TOL,
)


def _horn_worst_gap(spec: b.FastenerSpec, grip: float, clearance: float) -> float:
    """Computed worst-case (+js15 + YOKE_MJF_TOL) tip clearance to the +-14.4 mm STS3215 case (OPUS-R2-5, OPUS-R3-8)."""
    washer = spec.washers * b.WASHER_THICKNESS["M3"]
    return clearance - (spec.length + b.length_tolerance(spec.length) + YOKE_MJF_TOL - (grip + washer))


YOKE_BOTTOM_WORST_GAP = _horn_worst_gap(YOKE_BOTTOM_SCREW, YOKE_BOTTOM, STS3215_HORN_BOTTOM_CLEARANCE)
"""Computed worst-case (+js15 + YOKE_MJF_TOL) clearance from H02's bottom yoke M3 tips to the -14.4 mm case."""
if YOKE_BOTTOM_WORST_GAP < b.MIN_BOTTOM_GAP - 1e-6:
    raise ValueError(f"H02 bottom yoke screw worst-case gap {YOKE_BOTTOM_WORST_GAP:.3f} mm < {b.MIN_BOTTOM_GAP}")
EYE_RIB = 3.0
"""Thickness of H02's lower stereo-camera mounting rib."""
STEREO_PCB = 1.6
"""Thickness of the ELP stereo camera PCB."""
WALL = 1.6

SHELL_X = (-43.0, 62.0)
"""Rear wall shifted 2 mm back to -43.0 mm so H01 x H02 stays >= 2.3 mm clear across all intermediate tilts
(-35..+35 deg, incl. -30 deg worst case; NEON-R3-5)."""
SHELL_HALF_W = 56.0
SHELL_Z = (5.0, 64.0)
D435I = (25.0, 90.0, 25.0)
"""RealSense D435i: depth, width, height."""
D435I_USB_X = 14.2
"""Distance from the D435i's front glass back to the USB-C receptacle centreline (datasheet 337029-017 Fig. 10-9)."""
D435I_USB_PLUG = (13.0, 36.0, 8.0)
"""Straight USB 3.0 Type-C plug housing + cable-bend keep-out (depth along camera X, outward reach along +-Y,
height along camera Z), mm: 26 mm straight molded plug + 10 mm cable bend clearance (NEON-R3-2)."""
D435I_DRIVER_BORE = 8.0
"""Diameter of H02's pitched roof access ports clearing a 1/4 in. (6.35 mm) hex torque-driver bit onto both D435i
M3 mounting screws (NEON-R3-1)."""
D435I_DRIVER_MIN_STICKOUT = 42.0
"""Minimum bare 2.5 mm hex-bit stickout past a 12 mm bit holder/sleeve to seat in both D435i M3x6 sockets through
H02's 8.0 mm pitched roof ports (40.7 mm geometric minimum; use a 75 mm / 3 in. or 89 mm 1/4 in. hex 2.5 mm power bit;
NEON-R4-5)."""
D435I_Z0 = (D.eye_height + D.depth_above_eyes) * MM - D435I[2] / 2
D435I_RIB = 3.7
"""H02's upper rib behind the D435i, as printed: 3.2 mm net under the 0.5 mm pocket so M3x6 socket heads on a single
0.5 mm DIN 125 M3 washer (3.70 ±0.20 mm total stack, sorted >= 6.0 mm) engage 2.30 mm nominal (>= 2.20 full pitches
worst-case, <= 2.74 mm max vs Intel's 3.0 mm limit) while keeping MJF PA12 bearing stress at 19.8 MPa dry / 28.3 MPa
at K = 0.14 (OPUS-R17-2)."""
D435I_POCKET = 0.5
"""How far the camera's pocket cuts into that rib: what is left is under the screw heads."""
D435I_SCREW = b.socket_head(
    b.D435I_MOUNT[0],
    D435I_RIB - D435I_POCKET,
    b.D435I_MOUNT[1],
    min_engagement_diameters=0.5,
    stack_tol=YOKE_MJF_TOL,
    min_full_pitches=2.0,
    sort_length=True,
    require_washer=True,
)
"""Intel allows 3 mm of screw in the camera; with D435I_RIB = 3.7 mm (3.2 mm net) + 1 DIN 125 M3 washer (0.5 mm),
sorted M3x6 (>= 6.0 mm) fits within Intel's 3.0 mm limit and keeps MJF PA12 bearing stress <= 25 / 30 MPa."""
STEREO_BOARD = (18.0, 80.0, 16.5)
"""ELP-USB960P2CAM-V90 colour stereo board, 80 x 16.5 mm: depth with lenses, width, height."""
STEREO_SCREW = b.through_bolt(
    "M2", EYE_RIB + STEREO_PCB, washer_under_nut=True, washer_under_head=True, head="pan", nut="plain"
)
"""Computed stereo-camera screw spanning the 3 mm rib, 1.6 mm PCB, two DIN 125 washers, and M2 nut."""


def neck() -> Assembly:
    """H01: the cradle that bolts to the pan horn and holds the tilt servo by its real +-15.9 mm mounting flanges."""
    base_z0 = PAN_HORN_TOP
    floor_z1 = TILT_Z - SERVO_HALF_W
    floor_z0 = floor_z1 - FLOOR
    half = CHEEK_IN + CHEEK
    lower_boss = b.cylinder((0.0, 0.0, base_z0), (0.0, 0.0, H01_STEP_Z + 0.2), H01_LOWER_DIA)
    base = b.cylinder((0.0, 0.0, H01_STEP_Z), (0.0, 0.0, base_z0 + H01_BASE), 28.0)
    column = b.cylinder((0.0, 0.0, base_z0 + H01_BASE), (0.0, 0.0, floor_z0), 24.0)
    floor_front = b.box((CASE_X0 - 1.0, -SERVO_HALF_H, floor_z0), (CASE_X1 + 1.0, SERVO_HALF_H, floor_z1))
    floor_rear = b.box((CASE_X0 - 1.0, -half, floor_z0), (-21.0, half, floor_z1))
    # +Y cheek spans the rear M2 holes (-29.0 mm) with an interior pocket clearing the +17.0 mm gearbox cap;
    # -Y cheek ends at x=-30.2 mm around the -32.8 mm M2 holes, completely clear of the -17.7 mm rear cover and Molex
    # 5264 connector ports (NEON-1).
    cheek_pos = b.box((CASE_X0 - 1.0, CHEEK_IN, floor_z1), (-23.0, half, TILT_Z + SERVO_HALF_W))
    cheek_neg = b.box((CASE_X0 - 1.0, -half, floor_z1), (-30.2, -CHEEK_IN, TILT_Z + SERVO_HALF_W))
    body = b.union([lower_boss, base, column, floor_front, floor_rear, cheek_pos, cheek_neg])
    cutters = [
        # Central clearance bore for the pan horn's proud Ø5.4 x 1.50 mm spline retaining screw (NEON-3).
        b.cylinder((0.0, 0.0, base_z0 - 0.5), (0.0, 0.0, base_z0 + H01_CENTRE_BORE_DEPTH), H01_CENTRE_BORE_DIA),
        # Interior relief pocket in the +Y cheek clearing the +17.0 mm raised gearbox cap by 0.40 mm while retaining a
        # continuous 1.25 mm outer PA12 web (NEON-1).
        b.box((CASE_X0, CHEEK_IN - 0.5, TILT_Z - 7.4), (-22.0, STS3215_CAP_TOP + 0.4, TILT_Z + 7.4)),
    ]
    for sx in (-HORN_SQUARE, HORN_SQUARE):
        for sy in (-HORN_SQUARE, HORN_SQUARE):
            cutters.append(
                b.through_hole((sx, sy, base_z0), (0.0, 0.0, 1.0), H01_PAN_CLEARANCE, reach=H01_BASE + 2.0)
            )
            cutters.append(b.cylinder((sx, sy, base_z0 + H01_BASE), (sx, sy, floor_z1 + 1.0), 6.2))
    for x, face in ((-16.5 - STS3215_AXIS_X, 1.0), (-20.3 - STS3215_AXIS_X, -1.0)):
        for dz in (-10.25, 10.25):
            cutters.append(
                b.through_hole((x, face * (CHEEK_IN + CHEEK / 2), TILT_Z + dz), (0.0, 1.0, 0.0), 2.3, reach=3.0)
            )
    out = Assembly()
    out.parts.append(
        Part(
            "H01",
            "Neck cradle",
            "neck",
            b.cut(body, cutters),
            "PA12 MJF",
            "mjf",
            prototype="PETG print",
            sided=False,
            notes=(
                "Deburr T02's 19.8 mm centre bore, leave the pan servo's four M2 screws snug-loose, drop H01's 18.8 mm "
                "stepped lower boss through the bore onto the pan horn and bolt it down with four M3 screws before "
                "the tilt servo goes in (the tilt servo covers the screw wells); slip three temporary 0.4 mm paper or "
                "feeler strips into the 0.50 mm radial bore gap to centre the pan servo while tightening the four M2 "
                "screws, then remove the strips and swing ±1.2 rad to verify free travel.",
            ),
        )
    )
    out.components.append(servo("STS3215 neck tilt", "neck", TILT_SERVO, "head"))
    out.fasteners += [
        Fastener(
            H01_PAN_SCREW,
            4,
            "H01 to pan servo horn",
            sided=False,
            torque_nm="snug",
            threadlocker="Loctite 222",
        ),
        Fastener(
            b.self_tapping("M2", CHEEK, min_depth=2.5, max_depth=5.0),
            4,
            "H01 cheeks to tilt servo",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
    ]
    return out


def _yoke_plate(y0: float, y1: float) -> list:
    """S-curved yoke arm from the tilt horn hub (+16 mm forward in the lower Molex-plug clearance zone, then swept back
    to x = -14 mm above z = 34 mm) up into the head shell roof: stays >= 1.0 mm clear of both real 5.00 x 8.90 mm
    Molex 5264-03 plugs across -35..+35 deg tilt, below SHELL_Z[1], and completely clear of the pitched D435i mounting
    screws and 1/4 in. torque-driver access cylinders (OPUS-R2-3, NEON-9, NEON-R3-1, NEON-R3-7)."""
    z_top = SHELL_Z[1] - YOKE_HUB_R - 0.5
    return [
        b.hull_xz(
            [
                (0.0, 0.0, YOKE_HUB_R),
                (16.0, 18.0, YOKE_HUB_R),
                (-14.0, 44.0, YOKE_HUB_R),
                (-14.0, z_top, YOKE_HUB_R),
            ],
            min(y0, y1),
            max(y0, y1),
        ),
    ]


DEPTH_CENTRE = (SHELL_X[1] - WALL - D435I[0] / 2, D435I_Z0 + D435I[2] / 2)
"""The RealSense's centre in the head frame (x, z), mm: it, its rib and its window turn about here."""


def _pitched(shape):
    """Turn a solid about the RealSense's centre by DIMENSIONS.depth_pitch, so the camera looks down."""
    x, z = DEPTH_CENTRE
    return shape.rotate((x, 0.0, z), (x, 1.0, z), math.degrees(D.depth_pitch))


def d435i_usb_keepout(sides: tuple[float, ...] = (-1.0, 1.0)):
    """Keep-out for the D435i's straight USB 3.0 Type-C plug + cable bend radius in the head frame, mm (NEON-R3-2).

    Symmetric across both endcaps by default so the camera clears H02 whether mounted upright or inverted."""
    front = SHELL_X[1] - WALL
    cx = front - D435I_USB_X
    cz = D435I_Z0 + D435I[2] / 2.0
    plug_x, plug_y, plug_z = D435I_USB_PLUG
    half_y = D435I[1] / 2.0
    return b.union(
        [
            _pitched(
                b.box(
                    (cx - plug_x / 2.0, side * half_y, cz - plug_z / 2.0),
                    (cx + plug_x / 2.0, side * (half_y + plug_y), cz + plug_z / 2.0),
                )
            )
            for side in sides
        ]
    )


def head() -> Assembly:
    """H02: head shell and yoke in one printed part. Cameras bolt to two internal ribs."""
    outer = b.rounded_box(
        (SHELL_X[0], -SHELL_HALF_W, SHELL_Z[0]), (SHELL_X[1], SHELL_HALF_W, SHELL_Z[1]), "x", 10.0
    )
    inner = b.rounded_box(
        (SHELL_X[0] + WALL, -SHELL_HALF_W + WALL, SHELL_Z[0] - 1.0),
        (SHELL_X[1] - WALL, SHELL_HALF_W - WALL, SHELL_Z[1] - WALL),
        "x",
        8.4,
    )
    shell = outer.cut(inner)
    yoke = [
        *_yoke_plate(STS3215_HORN_TOP, STS3215_HORN_TOP + YOKE),
        *_yoke_plate(STS3215_HORN_BOTTOM - YOKE_BOTTOM, STS3215_HORN_BOTTOM),
    ]
    front = SHELL_X[1] - WALL
    depth_rib_x = front - D435I[0] - D435I_RIB
    eye_rib_x = front - STEREO_BOARD[0] - EYE_RIB
    ribs = [
        _pitched(
            b.box((depth_rib_x, -34.0, D435I_Z0 - 2.0), (depth_rib_x + D435I_RIB, 34.0, SHELL_Z[1] - WALL))
        ).intersect(outer),
        b.box(
            (eye_rib_x, -SHELL_HALF_W + WALL, SHELL_Z[0] + 2.0),
            (eye_rib_x + EYE_RIB, SHELL_HALF_W - WALL, D435I_Z0 - 4.0),
        ),
    ]
    body = b.union([shell, *yoke, *ribs, phone.frame()])
    cutters = [
        b.rounded_box((front - 1.0, -40.0, EYE_Z - 9.0), (SHELL_X[1] + 1.0, 40.0, EYE_Z + 9.0), "x", 6.0),
        # Full-reach pitched D435i insertion tunnel + pocket exiting cleanly past SHELL_X[1] so the 25 x 90 x 25 mm
        # D435i slides straight in from the front with zero overlap and zero unprintable front-wall sliver (NEON-R4-3).
        _pitched(
            b.box(
                (front - D435I[0] - D435I_POCKET, -D435I[1] / 2 - 0.5, D435I_Z0 - 0.5),
                (SHELL_X[1] + 20.0, D435I[1] / 2 + 0.5, D435I_Z0 + D435I[2] + 0.5),
            )
        ),
    ]
    # Symmetric pitched USB-C relief cutouts in both side walls clearing the BOM straight USB 3 cable plug + bend
    # radius (keeping >= 4.3 mm PA12 wall to the front face and >= 8.7 mm to the roof; NEON-R3-2).
    for side in (-1.0, 1.0):
        y_in = side * (D435I[1] / 2 + 2.0)
        y_out = side * (SHELL_HALF_W + 2.0)
        cutters.append(
            _pitched(
                b.rounded_box(
                    (front - 23.0, min(y_in, y_out), D435I_Z0 + 5.5),
                    (front - 5.0, max(y_in, y_out), D435I_Z0 + 19.5),
                    "y",
                    4.0,
                )
            )
        )
    for side in (1.0, -1.0):
        cutters.append(
            _pitched(
                b.through_hole(
                    (depth_rib_x, side * 22.5, D435I_Z0 + D435I[2] / 2),
                    (1.0, 0.0, 0.0),
                    b.SCREWS["M3"].clearance,
                    reach=5.0,
                )
            )
        )
        # Pitched roof access ports (starting 6 mm behind the rib so the 3.2 mm net rib and 3.5 mm head+washer clear)
        # passing a 75 mm+ long-reach 1/4 in. hex 2.5 mm power bit straight onto both D435i M3 heads (NEON-R3-1, NEON-R4-5).
        cutters.append(
            _pitched(
                b.cylinder(
                    (depth_rib_x - 60.0, side * 22.5, D435I_Z0 + D435I[2] / 2),
                    (depth_rib_x - 6.0, side * 22.5, D435I_Z0 + D435I[2] / 2),
                    D435I_DRIVER_BORE,
                )
            )
        )
        for z in (EYE_Z - 7.0, EYE_Z + 7.0):
            slot = np.array([eye_rib_x, side * 34.0, z])
            cutters.append(b.rounded_box(slot + (-1.0, -6.0, -1.2), slot + (5.0, 6.0, 1.2), "x", 1.15))
        y_face = STS3215_HORN_TOP if side > 0 else STS3215_HORN_BOTTOM
        yoke_reach = max(YOKE, YOKE_BOTTOM) + 2.0
        for sx in (-HORN_SQUARE, HORN_SQUARE):
            for sz in (-HORN_SQUARE, HORN_SQUARE):
                cutters.append(
                    b.through_hole((sx, y_face, sz), (0.0, 1.0, 0.0), b.SCREWS["M3"].clearance, reach=yoke_reach)
                )
        cutters.append(b.through_hole((0.0, y_face, 0.0), (0.0, 1.0, 0.0), 8.0, reach=yoke_reach))
    d435i_stack_note = (
        f" (each on {D435I_SCREW.washer_label}, sorted to {D435I_SCREW.length}.0 mm or longer; the {D435I_RIB:g} mm rib "
        f"leaves {D435I_RIB - D435I_POCKET:g} mm under the {D435I_POCKET:g} mm pocket plus a "
        f"{b.WASHER_THICKNESS[b.D435I_MOUNT[0]]:g} mm DIN 125 washer so insertion stays within Intel's "
        f"{b.D435I_MOUNT[1]:g} mm limit and PA12 bearing stays within 25/30 MPa),"
        if D435I_SCREW.washers
        else f" (bare, no washers; the {D435I_RIB:g} mm rib leaves {D435I_RIB - D435I_POCKET:g} mm under the "
        f"{D435I_POCKET:g} mm pocket so insertion stays within Intel's {b.D435I_MOUNT[1]:g} mm limit),"
    )
    out = Assembly()
    out.parts.append(
        Part(
            "H02",
            "Head shell",
            "head",
            b.cut(body, cutters),
            "PA12 MJF",
            "mjf",
            prototype="PETG print",
            sided=False,
            notes=(
                "The two inner plates bolt to the tilt servo horns, four M3 each.",
                f"Upper rib: RealSense D435i inserts from the front onto two {D435I_SCREW.size} screws"
                f"{d435i_stack_note} 45 mm apart, pitched 25 degrees down so it sees the arms' reach; two 8 mm pitched "
                f"roof ports pass a 75 mm (or 89 mm) long-reach 1/4 in. hex 2.5 mm power bit (>={D435I_DRIVER_MIN_STICKOUT:g} mm "
                "bare stickout) onto both heads, and symmetric side windows clear the straight USB-C plug and cable bend.",
                f"Lower rib: stereo camera board on four {STEREO_SCREW.size} screws with DIN 125 washers and "
                "M2 nuts in 12 mm slots, so any lens spacing from 40 to 70 mm fits. Measure the board before ordering "
                "and check its holes land in the slots.",
                "On top, the phone frame: an iPhone 16 Pro slides in from the left, screen forward, and H04 closes it. Two M3 heat-set inserts take H04's screws. Stick 0.5 mm felt on the lips (the 9.55 mm slot includes 2 x 0.5 mm felt clearance).",
            ),
        )
    )
    depth_x0 = front - D435I[0]
    eye_x0 = front - STEREO_BOARD[0]
    out.components += [
        Component(
            "RealSense D435i",
            "Intel RealSense D435i depth camera",
            "head",
            0.072,
            _pitched(b.box((depth_x0, -D435I[1] / 2, D435I_Z0), (front, D435I[1] / 2, D435I_Z0 + D435I[2]))),
            sided=False,
            group="head",
            keepout=d435i_usb_keepout(),
        ),
        Component(
            "stereo camera",
            "ELP-USB960P2CAM-V90 synchronized colour stereo camera",
            "head",
            0.030,
            b.box(
                (eye_x0, -STEREO_BOARD[1] / 2, EYE_Z - STEREO_BOARD[2] / 2),
                (front, STEREO_BOARD[1] / 2, EYE_Z + STEREO_BOARD[2] / 2),
            ),
            sided=False,
            group="head",
        ),
    ]
    out.parts.append(phone.end_clip())
    out.components.append(phone.phone())
    out.fasteners += [
        *phone.FASTENERS,
        Fastener(
            YOKE_TOP_SCREW,
            4,
            "H02 top yoke to tilt servo top horn",
            sided=False,
            torque_nm="snug",
            threadlocker="Loctite 222",
        ),
        Fastener(
            YOKE_BOTTOM_SCREW,
            4,
            "H02 bottom yoke to tilt servo bottom horn",
            sided=False,
            torque_nm="snug",
            threadlocker="Loctite 222",
        ),
        Fastener(
            D435I_SCREW,
            2,
            "RealSense D435i to H02",
            sided=False,
            torque_nm=b.D435I_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            STEREO_SCREW,
            4,
            "stereo camera to H02",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
    ]
    return out


def build() -> Assembly:
    out = Assembly()
    out.components.append(servo("STS3215 neck pan", "base", PAN_SERVO, "head"))
    out.extend(neck())
    out.extend(head())
    return out
