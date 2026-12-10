"""The wheeled base: a lower module that drives the top module around on two RobStride RS00 wheels.

A chassis plate rides 30 mm above the floor over two 29 mm ball casters, front and back (1 mm nominal floor clearance
unshimmed). On each side a machined mount stands on it and carries an RS00 on its mounting face. A hub through the
mount's bore bolts to the actuator's output and carries the wheel: two flanges and a grooved core, laser cut, with an
AS568-431 O-ring for a tyre. The stand's column and top plate carry the waist at the height the legs hold it.
"""

from __future__ import annotations

import numpy as np

from cad import c3, stand, waist
from cad.lib import build as b
from cad.lib.hardware import actuator_component
from cad.lib.part import Assembly, Component, Fastener, Part
from cad.lib.sheet import flat_plate
from spec.actuators import RS00
from spec.robot import DIMENSIONS as D

MM = 1000.0
FLOOR_Z = -D.working_height * MM
AXLE_Z = FLOOR_Z + D.wheel_radius * MM
CASTER_BALL_HEIGHT = 29.0
"""Overall height of the Pololu 1 in. ball caster with ball bearings (2692), mm (vendor datasheet / docs/plan.md)."""
CASTER_FLOOR_CLEARANCE = 1.0
"""Nominal clearance between each caster ball and the floor when the driving wheels stand on it, mm (matches
sim/estimate.py CASTER_LIFT = 0.001 m). The wheels carry the robot; a caster only takes weight as it leans."""
CASTER_HEIGHT = CASTER_BALL_HEIGHT + CASTER_FLOOR_CLEARANCE
"""Height of W01's underside above the floor, mm (30.0 mm): leaves 1.0 mm under a 29.0 mm caster unshimmed. Because a
caster mounts under W01, adding a shim between W01 and a caster lowers the ball toward the floor (reducing clearance)
rather than raising it — only shim if fitting a shorter replacement caster (CARBON-R11-4)."""
PLATE = 0.25 * 25.4
CHASSIS_Z0 = FLOOR_Z + CASTER_HEIGHT
CHASSIS_Z1 = CHASSIS_Z0 + PLATE
CHASSIS_HALF = (150.0, 160.0)
FLANGE, CORE = 0.125 * 25.4, 0.25 * 25.4
STACK = 2 * FLANGE + CORE
WHEEL_Y = D.wheel_track / 2 * MM
HUB_FACE_Y = WHEEL_Y - STACK / 2
"""The hub's outer face, where the wheel stack bolts on."""
WEB = 6.70
"""Thickness of W05's CNC RS00 housing web, mm: sized for ISO 2768-m >6..30 mm (±0.20 mm) so ISO 10642 M3x10 keeps
>= 0.50 mm bottoming clearance and <= 0.60x strip ratio at RS00_HOUSING_TORQUE (CARBON-R12-1, NEON-R12-1)."""
HUB_PROUD = 2.65
"""How far W06 stands proud of W05's web: keeps HUB_TOP = WEB + HUB_PROUD = 9.35 mm fixed so caliper-sorted M3x25 +
DIN 125 washer (>= 25.0 mm) engages RS00 3.45 mm nominal, <= 4.68 mm max (0.32 mm bottom clearance), and >= 1.64 mm
(3.28 P, 0.55x <= 0.70x strip) under full ASTM B209 Table 3 + ISO 2768-m >6..30 mm (±0.20 mm) + DIN 125 + js15 stack
tolerance (Audit 2026-12-07, tk1-spec-cad-5, NEON-R6-2, CARBON-R12-1, NEON-R12-1)."""
FLANGE_TOL = 0.005 * 25.4
"""±mm ASTM B209 thickness tolerance on 0.125 in. 6061-T6 laser wheel flange (W03, W07)."""
CORE_TOL = 0.012 * 25.4
"""±mm ASTM B209 Table 3 thickness tolerance on 0.250 in. 6061-T6 laser wheel core (W04)."""
MOUNT_FACE_Y = HUB_FACE_Y - HUB_PROUD - WEB
"""The RS00's mounting face, against the inboard face of the mount's web."""
HUB_TOP = HUB_FACE_Y - MOUNT_FACE_Y
"""The hub's outer face along the actuator axis, measured from the mounting face."""
HUB_TOL = b.iso_2768_m_tol(HUB_TOP - RS00.geometry.output_height)
"""±mm ISO 2768-m >6..30 mm CNC thickness tolerance on W06 wheel hub (8.35 mm -> ±0.20 mm; CARBON-R12-1, NEON-R12-1)."""
WHEEL_STACK_TOL = 2 * FLANGE_TOL + CORE_TOL + HUB_TOL
"""Linear worst-case part thickness stack tolerance for W03 + W04 + W07 + W06 (NEON-R6-2, CARBON-R12-1; screw_fit adds WASHER_TOL)."""
F_WHEEL = b.frame((0.0, MOUNT_FACE_Y, AXLE_Z), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
CORE_D = 136.8
"""Groove floor for the AS568-431 tyre: 132.7 mm inside diameter, stretched 3%."""
FLANGE_D = CORE_D + 7.0
TYRE_D = CORE_D + 2 * 6.99
BORE = b.bracket_bore_diameter(RS00)
MOUNT_FOOT = 8.0
MOUNT_FOOT_TOL = b.iso_2768_m_tol(MOUNT_FOOT)
"""±mm ISO 2768-m linear thickness tolerance for >6..30 mm CNC features on W05's 8.0 mm foot (CARBON-R11-1, CARBON-R12-1)."""
W05_MOUNT_TORQUE = 2.0
"""N·m for the four ISO 4762 M5x14 socket heads on DIN 125 washers bolting W05 into W01's 6.35 mm 6061-T6 threads: at
K_STRIP_SOCKET=0.14, 2.86 kN preload stays at 0.59x (<= 0.70x) of conservative 4.82 kN strip load (2.75 mm worst-case
full thread under ±0.20 mm CNC + ±0.10 mm washer + -js15); at K_CLAMP_SOCKET=0.20, 2.00 kN/bolt (4.00 kN/mount) holds
600 N friction shear (> 3.2x RS00 14 N·m peak wheel reaction; CARBON-R11-1)."""
CASTER_X = 125.0
COLUMN_Z0 = CHASSIS_Z1


def _on_wheel(shape):
    """A solid drawn in the base frame, moved into the wheel link's frame, whose origin is the axle centre."""
    return shape.translate((0.0, -WHEEL_Y, -AXLE_Z))


def _local(point: tuple[float, float, float]) -> np.ndarray:
    return F_WHEEL[:3, :3] @ np.array(point) + F_WHEEL[:3, 3]


def chassis_plate() -> Part:
    plate = b.rounded_box(
        (-CHASSIS_HALF[0], -CHASSIS_HALF[1], CHASSIS_Z0),
        (CHASSIS_HALF[0], CHASSIS_HALF[1], CHASSIS_Z1),
        "z",
        20.0,
    )
    cutters = [
        b.through_hole((0.0, 0.0, CHASSIS_Z0 - 0.5), (0.0, 0.0, 1.0), stand.M8_CLEARANCE, reach=PLATE + 1.0),
        *(
            b.through_hole((x, y, CHASSIS_Z0 - 0.5), (0.0, 0.0, 1.0), stand.M8_CLEARANCE, reach=PLATE + 1.0)
            for x, y in stand.bracket_points()
        ),
    ]
    for side in (1.0, -1.0):
        for x in (-20.0, 20.0):
            cutters.append(
                b.tapped_hole(
                    (x, side * (MOUNT_FACE_Y - 25.0), CHASSIS_Z1), (0.0, 0.0, -1.0), "M5", PLATE + 0.02
                )
            )
    cutters += b.window_grid((-110.0, -95.0, CHASSIS_Z0 - 1), (-35.0, 95.0, CHASSIS_Z1 + 1), "z", 1, 2, 12.0)
    cutters += b.window_grid((35.0, -95.0, CHASSIS_Z0 - 1), (110.0, 95.0, CHASSIS_Z1 + 1), "z", 1, 2, 12.0)
    return Part(
        "W01",
        "Wheeled base chassis plate",
        "base",
        b.cut(plate, cutters),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        sided=False,
        notes=(
            "Two M5 tapped holes per side take the wheel motor mounts; five M8 clearance holes take the column and the "
            "lower column corner brackets (through-bolts with nyloc nuts).",
            f"Drill the two ball casters' holes at assembly from the casters themselves, centred at x = ±{CASTER_X:.0f} mm.",
        ),
        sheet=flat_plate((0.0, 0.0, CHASSIS_Z0 + PLATE / 2), (0.0, 0.0, 1.0), PLATE),
    )


def motor_mount() -> Part:
    web = b.box((-35.0, MOUNT_FACE_Y, CHASSIS_Z1), (35.0, MOUNT_FACE_Y + WEB, AXLE_Z + 38.0))
    foot = b.box((-35.0, MOUNT_FACE_Y - 40.0, CHASSIS_Z1), (35.0, MOUNT_FACE_Y, CHASSIS_Z1 + MOUNT_FOOT))
    body = web.fuse(foot)
    cutters = b.body_mount_cutters(RS00, F_WHEEL, WEB)
    cutters.append(b.through_hole(_local((0.0, 0.0, -1.0)), (0.0, 1.0, 0.0), BORE, reach=WEB + 2.0))
    for x in (-20.0, 20.0):
        cutters.append(
            b.through_hole(
                (x, MOUNT_FACE_Y - 25.0, CHASSIS_Z1 - 0.5),
                (0.0, 0.0, 1.0),
                b.SCREWS["M5"].clearance,
                reach=10.0,
            )
        )
    return Part(
        "W05",
        "Wheel motor mount",
        "base",
        b.cut(body, cutters),
        "6061-T6",
        "cnc",
        notes=(
            "The RS00's mounting face seats on the web's inboard face; its output passes through the bore.",
        ),
    )


OUTER = HUB_TOP + STACK
"""The wheel's outer face along the actuator axis: where the output screws' heads sit on DIN 125 washers."""
WHEEL_OUTPUT_SCREW = b.output_screw(
    RS00, OUTER - RS00.geometry.output_height, stack_tol=WHEEL_STACK_TOL, sort_length=True
)
"""Caliper-sorted M3 socket head clamping W03/W04/W07 + W06 to each RS00 output under ISO 2768-m ±0.20 mm."""


def hub(locate: bool | None = None) -> Part:
    locate = c3.resolve("locate_rs00", locate)
    dowel_note = (
        "Two 3 F7/slot dowels per side pass through W06 and all three wheel discs (W03, W04, W07: omitted from the "
        "laser cuts; concentrically registered on two opposite 3.4 mm shanks and clamped flat over W06's centre with "
        "deep-throat C-clamps or a bridge bar, hole #1 transfer-drilled 2.8 mm and match-reamed 3 F7, hole #2 spotted "
        "by banking a 3.0 mm transfer punch firmly against the far end of W06's 3.030 ±0.02 mm CNC slot away from "
        "hole #1 and drilled/reamed/filed 0.3 mm toward hole #1 on the discs off W06 to match the centred "
        "[-0.15, +0.15] mm slot) to carry 14 N·m peak wheel torque."
        if locate
        else "Three 3 F7 dowels per side pass through W06 and all three wheel discs (W03, W04, W07: omitted from the "
        "laser cuts, concentrically registered on two opposite 3.4 mm shanks and clamped flat over W06's centre with "
        "deep-throat C-clamps or a bridge bar, transfer-drilled 2.8 mm through W06's pilots, then match-reamed "
        "together in one pass to 3 F7) to carry the RS00's full 14 N·m peak wheel torque."
    )
    return Part(
        "W06",
        "Wheel hub",
        "wheel",
        _on_wheel(b.output_adapter(RS00, F_WHEEL, HUB_TOP, locate=locate)),
        "6061-T6",
        "cnc",
        notes=(
            "A spacer from the RS00 output, through W05's bore, to the wheel: the six output screws pass through it.",
            dowel_note,
            f"Sort the six {WHEEL_OUTPUT_SCREW.size} output screws with calipers to {WHEEL_OUTPUT_SCREW.length}.0 mm "
            f"or longer and torque to {b.RS00_OUTPUT_TORQUE:g} N·m.",
        ),
        dowel_fit=(RS00.geometry.output_pins.diameter,),
        dowel_located=locate,
        dowel_torque=True,
    )


def _disc(part_id: str, name: str, y0: float, thickness: float, diameter: float, *, locate: bool) -> Part:
    disc = b.cylinder((0.0, y0, AXLE_Z), (0.0, y0 + thickness, AXLE_Z), diameter)
    cutters = b.output_cutters(RS00, F_WHEEL, OUTER, locate=locate)
    for angle in np.radians(np.arange(0.0, 360.0, 60.0)):
        centre = (34.0 * np.cos(angle), 0.0, AXLE_Z + 34.0 * np.sin(angle))
        cutters.append(
            b.cylinder((centre[0], y0 - 0.5, centre[2]), (centre[0], y0 + thickness + 0.5, centre[2]), 26.0)
        )
    dowel_note = (
        "The six RS00 output screws clamp all three discs and W06 to the output flange; all dowel holes are omitted "
        "from the laser cut so the discs register concentrically to un-reamed W06 on two opposite 3.4 mm shanks and "
        "clamp flat over W06's centre with deep-throat C-clamps or a bridge bar, transfer-drill/match-ream hole #1 "
        "(2.8 mm -> 3 F7), spot hole #2 by banking a 3.0 mm transfer punch firmly against the far end of W06's "
        "3.030 ±0.02 mm CNC slot away from hole #1 (never drill/ream inside the slot), and drill/ream/file 0.3 mm "
        "toward hole #1 on the discs alone off W06 to match the centred [-0.15, +0.15] mm slot so two 3 m6 dowels "
        "carry full 14 N·m peak wheel torque."
        if locate
        else "The six RS00 output screws clamp all three discs and W06 to the output flange; dowel holes are omitted "
        "from the laser cut so the discs register concentrically to un-reamed W06 on two opposite 3.4 mm shanks and "
        "clamp flat over W06's centre with deep-throat C-clamps or a bridge bar, transfer-drill 2.8 mm through W06's "
        "pilots, and match-ream in one pass to 3 F7 to carry full 14 N·m peak wheel torque."
    )
    return Part(
        part_id,
        name,
        "wheel",
        _on_wheel(b.cut(disc, cutters)),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        notes=(dowel_note,),
        dowel_fit=(RS00.geometry.output_pins.diameter,),
        dowel_located=locate,
        dowel_torque=True,
        sheet=flat_plate((0.0, y0 + thickness / 2 - WHEEL_Y, 0.0), (0.0, 1.0, 0.0), thickness),
    )


def build(locate_rs00: bool | None = None) -> Assembly:
    locate_rs00 = c3.resolve("locate_rs00", locate_rs00)
    out = Assembly()
    out.parts += [
        chassis_plate(),
        stand.top_plate("W02", "Wheeled base top plate", waist.WAIST_Z - PLATE - COLUMN_Z0, bracket_holes="clearance"),
        motor_mount(),
        hub(locate=locate_rs00),
        _disc("W03", "Wheel flange, inner", HUB_FACE_Y, FLANGE, FLANGE_D, locate=locate_rs00),
        _disc("W04", "Wheel core", HUB_FACE_Y + FLANGE, CORE, CORE_D, locate=locate_rs00),
        _disc("W07", "Wheel flange, outer", HUB_FACE_Y + FLANGE + CORE, FLANGE, FLANGE_D, locate=locate_rs00),
    ]
    column_z1 = waist.WAIST_Z - PLATE
    out.components += [
        stand.column(COLUMN_Z0, column_z1),
        *[stand.bracket(side, COLUMN_Z0, up=True) for side in stand.BRACKET_SIDES],
        *[stand.bracket(side, column_z1, up=False) for side in stand.BRACKET_SIDES],
        actuator_component("RS00 wheel", "base", RS00, F_WHEEL, group="lower module"),
        Component(
            "tyre",
            "AS568-431 nitrile O-ring, 132.7 mm ID x 6.99 mm section, 70A",
            "wheel",
            0.02,
            _on_wheel(
                b.cylinder(
                    (0.0, HUB_FACE_Y + FLANGE, AXLE_Z), (0.0, HUB_FACE_Y + FLANGE + CORE, AXLE_Z), TYRE_D
                ).cut(
                    b.cylinder(
                        (0.0, HUB_FACE_Y + FLANGE - 0.1, AXLE_Z),
                        (0.0, HUB_FACE_Y + FLANGE + CORE + 0.1, AXLE_Z),
                        CORE_D,
                    )
                )
            ),
            group="lower module",
        ),
        *(
            Component(
                f"caster {where}",
                "Pololu ball caster with 1 in plastic ball and ball bearings (2692)",
                "base",
                0.017,
                b.box((x - 18.0, -18.0, FLOOR_Z + CASTER_FLOOR_CLEARANCE), (x + 18.0, 18.0, CHASSIS_Z0)),
                sided=False,
                group="lower module",
            )
            for where, x in (("front", CASTER_X), ("rear", -CASTER_X))
        ),
    ]
    out.fasteners += [
        Fastener(
            b.body_screw(RS00, WEB),
            12,
            "RS00 bodies to W05",
            sided=False,
            torque_nm=b.RS00_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.output_screw(RS00, OUTER - RS00.geometry.output_height, stack_tol=WHEEL_STACK_TOL, sort_length=True),
            12,
            "wheel discs and W06 to the RS00 outputs",
            sided=False,
            torque_nm=b.RS00_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # Worst-case thin-stack protrusion +2.61 mm <= 2.8 mm (strictly below adjacent 3.5 mm washered M3x25 heads).
            b.dowel(
                RS00,
                OUTER - RS00.geometry.output_height,
                spacer=HUB_TOP - RS00.geometry.output_height,
                spacer_tol=HUB_TOL,
                through_tol=WHEEL_STACK_TOL,
                max_proud=2.8,
            ),
            4 if locate_rs00 else 6,
            "W06 and wheel discs (W03, W04, W07) to the RS00 outputs",
            sided=False,
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.socket_head("M5", MOUNT_FOOT, PLATE, stack_tol=MOUNT_FOOT_TOL),
            4,
            "W05 to W01",
            sided=False,
            torque_nm=W05_MOUNT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.socket_head("M8", PLATE, stand.COLUMN_THREAD),
            2,
            "W01 and W02 to the column",
            sided=False,
            torque_nm=stand.M8_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.through_bolt("M8", PLATE + stand.BRACKET_WALL, head="button", washer_under_nut=True),
            2 * len(stand.bracket_points()),
            "W01 and W02 to the corner brackets' plate legs",
            sided=False,
            torque_nm=stand.M8_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            "Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET",
            8,
            "the wheeled base corner brackets' column legs to the column",
            sided=False,
            on="W01",
            torque_nm=stand.M8_TORQUE,
            threadlocker="Loctite 243",
        ),
        *waist.fasteners("W02", PLATE),
    ]
    return out
