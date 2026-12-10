"""The left leg, hip yaw output to sole. The right leg is its mirror image.

Design pattern. The three pitch joints (hip pitch, knee, ankle pitch) are yokes: one arm bolts to the
actuator output, the other rides a 626 ball bearing on an M6 axle screw coaxial with the actuator, so
the actuator output carries torque and the bearing carries the side load. Ankle roll is a yoke too,
between the two bent tabs of the foot. Hip yaw and hip roll are flange mounts.

The thigh is two plates that hold both RS03 housings (hip pitch and knee), so the heaviest parts of
the leg sit in one stiff box. The hip pitch output therefore bolts to the hip yoke, and that joint's
housing swings with the thigh.
"""

from __future__ import annotations

import math

from cad import c3, waist
from cad.lib import build as b
from cad.lib.hardware import (
    BEARING_OD,
    BEARING_WIDTH,
    STANDOFF_THREAD,
    actuator_component,
    bearing,
    flanged_bearing,
    standoff,
)
from cad.lib.part import Assembly, Fastener, Part
from cad.lib.sheet import SheetFace, SheetSpec, flat_plate
from spec.actuators import RS00, RS02, RS03, RS06
from spec.robot import DIMENSIONS as D

MM = 1000.0
THIGH = D.thigh * MM
SHIN = D.shin * MM
ANKLE_H = D.ankle_height * MM

PLATE = 0.160 * 25.4
"""Leg plates: 0.160 in (4.06 mm) 6061-T6. Xometry stocks it; SendCutSend and OSH Cut go from 0.125 to 0.187 in."""
BOX_GAP = 60.0
"""Clear width inside the thigh and inside the ankle block."""
Y_MOUNT = BOX_GAP / 2.0
"""Plane of the actuator mounting faces of the pitch joints. Housings extend from here toward -Y."""
WASHER = 1.0
"""Gap between a yoke arm and the plate inside it: a DIN 988 6 x 12 x 1.0 shim on each idler axle."""
ARM_IN = Y_MOUNT + PLATE + WASHER
"""Inner faces of every yoke arm sit at +-ARM_IN."""
ARM_OUT = ARM_IN + PLATE


THIGH_END_R = 58.0
WALL_IN_X = -(THIGH_END_R + 5.0)
WALL = 6.0
WALL_LOW = 24.0
"""The hip yoke wall stops this far below the roll axis, so the thigh can swing back past it."""
ROLL_MOUNT_X = WALL_IN_X - WALL - 1.0 - PLATE
"""Hip roll actuator mounting face. Its housing extends backward from here."""
FLANGE = 6.0
YAW_MOUNT_Z = D.waist * MM
"""The pelvis plate's top face is the waist plane, which the spec fixes for every lower module."""
PELVIS_PLATE_Z = YAW_MOUNT_Z - PLATE
WAIST_SCREW = waist.tab_screw(waist.TAB, PLATE, washer=True)
"""P02 waist tab screw: M4x12 on a DIN 125 washer, meeting the full worst-case >= 2.5 P and >= T_max rule (OPUS-R4-2)."""
WAIST_TIP = WAIST_SCREW.tip_below(PLATE)
"""mm the torso's tab screws reach under the pelvis plate P02: through its clinch nuts, which stand 2.0 mm under it."""
TAB_UNDER = 0.005 * 25.4
"""mm a 0.125 in 5052 tab may run thin (the Neon review's figure, 2026-12-02)."""
PLATE_UNDER = 0.006 * 25.4
"""mm a 0.160 in 6061 plate such as P02 may run thin (the same review's figure)."""
CNC_PAIR_TOL = b.iso_2768_m_tol(PLATE) + b.iso_2768_m_tol(ARM_IN - Y_MOUNT - RS03.geometry.output_height)
"""±mm linear worst-case thickness tolerance of two ISO 2768-m machined parts stacked under an output screw (L02/L06 + L05/L12; NEON-R6-2, CARBON-R12-1)."""
MACHINED_Z = 0.13
"""mm either way on L01's machined height from the hip yaw output face to its flange top."""
WAIST_TIP_SPREAD = (
    b.length_tolerance(WAIST_SCREW.length)
    + TAB_UNDER
    + PLATE_UNDER
    + (b.WASHER_TOL["M4"] if WAIST_SCREW.washer else 0.0)
    + MACHINED_Z
)
"""mm the tab screw tips can reach past WAIST_TIP, or L01's flange stand above its drawn height, at the long end of the
tolerances: a long M4 (js15), a thin tab, a thin P02 and L01 machined tall. cad.check measures the gap from there."""
UNDER_WAIST_TIPS = 1.5
"""mm between those tips and L01's flange, which sweeps under the rear pair as the hip yaws: WAIST_TIP_SPREAD plus
cad.check's 0.5 mm WAIST_GAP, rounded up. At 1.0 the long end of the tolerances left about 0.3 to 0.43 mm (Neon review
2026-12-02, M14). The hip yaw actuator's axial play is not in the spread: unmeasured, and the 0.64 mm left over covers
what the RS02's bearing would plausibly allow."""
FLANGE_Z = PELVIS_PLATE_Z - WAIST_TIP - UNDER_WAIST_TIPS - FLANGE
"""L01's flange hangs from what is under P02, not from a typed height: at 75.0 its top was 1.4 mm under P02, and the
rear clinch nut and tab screw tip cut into it at every negative yaw (review 2026-12-01, TKM-2). A thicker P02 or a
longer tab screw now lowers the flange with it. tests/test_waist.py sweeps the nuts and tips against L01."""
PELVIS_PLATE_GAP = PELVIS_PLATE_Z - (FLANGE_Z + FLANGE)
"""Clearance between L01's flange and the pelvis plate: the tab screws' reach plus UNDER_WAIST_TIPS."""
if PELVIS_PLATE_GAP < 1.0:
    raise ValueError(f"pelvis plate {PLATE:.3f} mm thick leaves {PELVIS_PLATE_GAP:.2f} mm over L01's flange")

ANKLE_RING_R = 47.0
ROLL_MOUNT_X_ANKLE = 98.0
FRONT_PLATE = 6.70
"""Thickness of L10's CNC RS00 housing wall, mm: sized for ISO 2768-m >6..30 mm (±0.20 mm) so ISO 10642 M3x10 keeps
>= 0.50 mm bottoming clearance and <= 0.60x strip ratio at RS00_HOUSING_TORQUE (CARBON-R12-1, NEON-R12-1)."""
REAR_PLATE_X = -ANKLE_RING_R
REAR_PLATE = 6.35
BLOCK_HALF_H = 30.0
BLOCK_TAP = 9.0
"""mm the M3 holes in L10's and L11's side edges are drilled and tapped. The side plates' flat heads are sized to the
full thread a bottoming tap leaves (b.full_thread): the M3x12 typed here reached 7.94 mm at nominal and 8.97 at worst
into a hole with 7.5 mm of full thread (Neon review 2026-12-02, M14)."""
BLOCK_SIDE_SCREW = b.flat_head("M3", PLATE, b.full_thread("M3", BLOCK_TAP), plate_tol=waist.plate_tol(PLATE))
STANDOFF_SCREW = b.flat_head(
    "M4", b.seated_grip("M4", PLATE, None), STANDOFF_THREAD, plate_tol=waist.plate_tol(PLATE)
)
"""The thigh and shin plates' flat heads into the standoffs' M4 ends."""
IDLER_SHIM = 1.0
"""Thickness of each DIN 988 6 x 12 x 1.0 shim flanking an idler bearing."""
IDLER_GRIP = BEARING_WIDTH + 2.0 * IDLER_SHIM
"""Idler axle stack outside the tapped plate: 626 bearing plus one shim on each side."""
RS03_BEHIND_L04 = 2.0 * Y_MOUNT - RS03.geometry.body_length
"""Clearance from L04's inner face (-Y_MOUNT) to the RS03 rear face, mm."""
RS06_BEHIND_L09 = 2.0 * Y_MOUNT - RS06.geometry.body_length
"""Clearance from L09's inner face (-Y_MOUNT) to the RS06 rear face, mm."""
RS06_BEHIND_L11 = -RS06.geometry.body_od / 2.0 - REAR_PLATE_X
"""Clearance from L11's inner face (REAR_PLATE_X) to the RS06 ankle-pitch housing OD, mm."""
BLOCK_TAP_NOTE = (
    f"Four M3 holes in the side edges, drilled and tapped {BLOCK_TAP:g} deep with a bottoming tap: at least "
    f"{b.full_thread('M3', BLOCK_TAP):g} mm of full thread."
)
SOLE_SHEET = 0.125 * 25.4
SOLE_RUBBER = 3.0
FOOT_HALF_W = D.foot_width * MM / 2.0

F_HIP_YAW = b.frame((0.0, 0.0, YAW_MOUNT_Z), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
F_HIP_ROLL = b.frame((ROLL_MOUNT_X, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
F_HIP_PITCH = b.frame((0.0, Y_MOUNT, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
F_KNEE = b.frame((0.0, Y_MOUNT, -THIGH), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
F_ANKLE_PITCH = b.frame((0.0, Y_MOUNT, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
F_ANKLE_ROLL = b.frame((ROLL_MOUNT_X_ANKLE, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))

ZERO_PIN = 4.0
ZERO_PIN_R = 14.5
"""Zero-pin holes sit this far from a joint axis, on the idler side where they stay reachable.

With the joint at zero the holes in the two parts line up, a 4 mm dowel locks them, and the actuator's
mechanical zero is set in that state.
"""
ZERO_DIAGONAL = ZERO_PIN_R / math.sqrt(2.0)
YAW_ZERO_XY = (-40.0, -25.0)
YAW_BLIND_DEPTH = 4.0
"""Depth of L01's blind 4 H7 hip-yaw zero-pin hole from its flange top, mm."""
HANGER_PLY = 23 / 32 * 25.4
"""Thickness of the 23/32 in. plywood leg hanger plate used during C9 (matches tools/fixtures.py:PLY; NEON-R3-3)."""
C9_YAW_ZERO_SPAN = YAW_MOUNT_Z + HANGER_PLY - (FLANGE_Z + FLANGE - YAW_BLIND_DEPTH)
"""Span from L01's blind zero-pin floor up through P02 and the 23/32 in. plywood C9 leg hanger plate, mm."""
C9_YAW_ZERO_PIN = b.zero_pin(ZERO_PIN, (C9_YAW_ZERO_SPAN,))
"""Dedicated removable zero pin for C9 hip-yaw zeroing through the plywood leg hanger plate (NEON-R3-3)."""

THIGH_STANDOFFS = ((24.0, -72.0), (-24.0, -72.0), (24.0, -148.0), (-24.0, -148.0))
SHIN_STANDOFFS = ((16.0, -80.0), (-16.0, -115.0), (-16.0, -150.0))
SHIN_STANDOFF = 70.0
"""A stocked length. The yoke arms' inner faces sit 2 * ARM_IN = 70.13 mm apart, so the screws pull each arm 0.06 mm
onto its knee and ankle shims, which clamp the bearings' inner races. A standoff's own length tolerance is about that."""
if abs(2.0 * ARM_IN - SHIN_STANDOFF) > 0.15:
    raise ValueError(f"shin standoffs: arms {2.0 * ARM_IN:.3f} mm apart, no stocked length within 0.15 mm")
BLOCK_SCREW_Z = (-18.0, 18.0)

YAW_BORE_MATERIAL = YAW_MOUNT_Z - RS02.geometry.output_height - FLANGE_Z
"""L01 from its flange's underside to the hip yaw output face: where its output counterbores are cut."""
YAW_THREAD = RS02.geometry.output_bolts.least_depth
"""The hip yaw output thread L01's counterbores and screws are sized to: the STEP's 6.0 mm, not the drawing's 7.0, which
C3 reads on one RS02 only. A screw legal at 6.0 is legal at 7.0; at 7.0 the longest legal one, an M4x12, bottoms at 6.0
(Neon review 2026-12-02, M14)."""
YAW_BORE = b.counterbore_depth(
    RS02.geometry.output_bolts.thread,
    YAW_BORE_MATERIAL,
    YAW_THREAD,
    actuator=RS02,
    stack_tol=lambda depth: b.iso_2768_m_tol(YAW_BORE_MATERIAL) + b.iso_2768_m_tol(depth),
)
ROLL_BORE_MATERIAL = WALL_IN_X - (ROLL_MOUNT_X + RS03.geometry.output_height)
"""L02's wall and boss, from the wall's inner face to the hip roll output face."""
ROLL_BORE = b.counterbore_depth(
    RS03.geometry.output_bolts.thread,
    ROLL_BORE_MATERIAL,
    RS03.geometry.output_bolts.depth,
    actuator=RS03,
    stack_tol=b.iso_2768_m_tol(ROLL_BORE_MATERIAL),
)
"""Both counterbores take a socket head with no washer (struct S-3): a DIN 125 M4 is 9 mm across, the bore 7.6."""


def _lighten_xz(plate, windows: list[list[b.Circle]], y_low: float, y_high: float):
    return b.cut(plate, [b.hull_xz(w, y_low - 1.0, y_high + 1.0) for w in windows])


L01_WEB_HALF = 30.0
"""Half the width of L01's web and of its flange's back box."""
GUSSET_Y = (-L01_WEB_HALF, L01_WEB_HALF - PLATE)
"""The -y face of each of L01's two gussets, both flush with the web. The +y one stood at 25.0, a holdover from a 5 mm
plate, 0.94 mm in from the web (Neon review 2026-12-02, M14)."""


def hip_yaw_link(locate_hip_yaw: bool | None = None) -> Assembly:
    """L01: hangs from the hip yaw output and carries the hip roll actuator behind the hip.

    Defaults to `cad.c3.CONFIG.locate_hip_yaw` (OPUS-R17-1). Set `locate_hip_yaw=True` in `cad/c3.py` when C3
    gauges RS02 hip-yaw output pin holes at 4.00-4.02 mm (switching L01 to 2-pin round+slot with hardened
    ISO 8734 m6 dowels; NEON-R15-4, CARBON-R15-2, OPUS-R15-3).
    """
    locate_hip_yaw = c3.resolve("locate_hip_yaw", locate_hip_yaw)
    ring_low, ring_high = ROLL_MOUNT_X, ROLL_MOUNT_X + PLATE
    ring = b.hull_yz([(0.0, 0.0, THIGH_END_R)], ring_low, ring_high)
    web = b.box((ring_low, -L01_WEB_HALF, 0.0), (ring_high, L01_WEB_HALF, FLANGE_Z + FLANGE))
    flange = b.union(
        [
            b.box((ring_low, -L01_WEB_HALF, FLANGE_Z), (0.0, L01_WEB_HALF, FLANGE_Z + FLANGE)),
            b.cylinder((0.0, 0.0, FLANGE_Z), (0.0, 0.0, FLANGE_Z + FLANGE), 60.0),
        ]
    )
    boss_top = YAW_MOUNT_Z - RS02.geometry.output_height
    yaw_bore = YAW_BORE
    boss = b.cylinder((0.0, 0.0, FLANGE_Z + FLANGE), (0.0, 0.0, boss_top), 34.0)
    gussets = []
    for y_low in GUSSET_Y:
        triangle = b.polygon_prism(
            [(ring_high, FLANGE_Z), (ring_high + 30.0, FLANGE_Z), (ring_high, FLANGE_Z - 30.0)], PLATE
        )
        gussets.append(b.xz_plate(triangle, y_low, y_low + PLATE))
    body = b.union([ring, web, flange, boss, *gussets])
    body = b.cut(
        body,
        [
            b.rounded_box(
                (ring_high + 8.0, -20.0, FLANGE_Z - 1.0), (-26.0, 20.0, FLANGE_Z + FLANGE + 1.0), "z", 6.0
            ),
            *b.body_mount_cutters(RS03, F_HIP_ROLL, PLATE),
            *b.output_cutters(
                RS02, F_HIP_YAW, YAW_MOUNT_Z - FLANGE_Z, counterbore=True, bore_depth=yaw_bore, locate=locate_hip_yaw
            ),
            b.cylinder(
                (*YAW_ZERO_XY, FLANGE_Z + FLANGE - YAW_BLIND_DEPTH), (*YAW_ZERO_XY, FLANGE_Z + FLANGE + 0.01), ZERO_PIN
            ),
        ],
    )
    out = Assembly()
    out.parts.append(
        Part(
            "L01",
            "Hip yaw bracket",
            "hip_yaw_link",
            body,
            "6061-T6",
            "cnc",
            notes=(
                "Bolts to the hip yaw output from below.",
                "Carries the hip roll housing on its rear ring.",
                "Blind 4 H7 hole, 4 deep, in the top face is the hip yaw zero-pin hole.",
            ),
            reamed=(4.0,),
            dowel_fit=(RS02.geometry.output_pins.diameter,),
            dowel_located=locate_hip_yaw,
            dowel_torque=True,
        )
    )
    out.components.append(actuator_component("RS03 hip roll", "hip_yaw_link", RS03, F_HIP_ROLL))
    yaw_stack = boss_top - FLANGE_Z - yaw_bore
    out.fasteners += [
        Fastener(
            b.body_screw(RS03, PLATE),
            8,
            "L01 ring to hip roll housing",
            torque_nm=b.M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.output_screw(
                RS02,
                yaw_stack,
                counterbore=True,
                depth=YAW_THREAD,
                stack_tol=b.iso_2768_m_tol(YAW_BORE_MATERIAL) + b.iso_2768_m_tol(yaw_bore),
            ),
            6,
            "L01 to hip yaw output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.dowel(
                RS02,
                YAW_MOUNT_Z - FLANGE_Z - RS02.geometry.output_height,
                through_tol=b.iso_2768_m_tol(YAW_MOUNT_Z - FLANGE_Z - RS02.geometry.output_height),
                hardened=locate_hip_yaw,
            ),
            2 if locate_hip_yaw else 3,
            "L01 to hip yaw output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
    ]
    return out


def hip_roll_link(
    locate_hip_roll: bool | None = None,
    locate_hip_pitch: bool | None = None,
    *,
    l05_id: str = "L05",
) -> Assembly:
    """L02: the hip yoke. Bolts to the hip roll output and straddles the top of the thigh.

    Defaults to `cad.c3.CONFIG.locate_hip_roll` / `locate_hip_pitch` (OPUS-R17-1). Set them True in `cad/c3.py`
    when C3 gauges the corresponding RS03 output pin holes at 4.00-4.02 mm (switching that circle to 2-pin
    round+slot with hardened ISO 8734 m6 dowels; NEON-R15-4, CARBON-R15-2, OPUS-R15-3).
    """
    locate_hip_roll = c3.resolve("locate_hip_roll", locate_hip_roll)
    locate_hip_pitch = c3.resolve("locate_hip_pitch", locate_hip_pitch)
    arm_r = 30.0
    arms = []
    for y_low in (ARM_IN, -ARM_OUT):
        arms.append(
            b.hull_xz(
                [
                    (0.0, 0.0, arm_r),
                    (WALL_IN_X - WALL + 4.0, arm_r - 4.0, 4.0),
                    (WALL_IN_X - WALL + 4.0, -WALL_LOW + 4.0, 4.0),
                    (0.0, 0.0, arm_r),
                ],
                y_low,
                y_low + PLATE,
                filled=True,
            )
        )
        arms.append(b.cylinder((0.0, y_low, 0.0), (0.0, y_low + PLATE, 0.0), 2 * arm_r))
    wall = b.box((WALL_IN_X - WALL, -ARM_OUT, -WALL_LOW), (WALL_IN_X, ARM_OUT, arm_r))
    boss_end = ROLL_MOUNT_X + RS03.geometry.output_height
    roll_bore = ROLL_BORE
    boss = b.cylinder(
        (WALL_IN_X - WALL, 0.0, 0.0), (boss_end, 0.0, 0.0), RS03.geometry.output_bolts.pcd + 12.0
    )
    body = b.union([wall, boss, *arms])
    arm_window = [
        (-28.0, 9.0, 9.0),
        (-48.0, 12.0, 9.0),
        (-48.0, -8.0, 9.0),
        (-28.0, -9.0, 9.0),
        (-28.0, 9.0, 9.0),
    ]
    body = b.cut(body, [b.hull_xz(arm_window, -ARM_OUT - 1.0, ARM_OUT + 1.0, filled=True)])
    drive_head = ARM_OUT - Y_MOUNT
    body = b.cut(
        body,
        [
            *b.output_cutters(RS03, F_HIP_PITCH, drive_head, locate=locate_hip_pitch),
            b.cylinder((0.0, -ARM_OUT - 1.0, 0.0), (0.0, -ARM_IN + 1.0, 0.0), BEARING_OD),
            b.cylinder((0.0, -ARM_OUT - 1.0, -ZERO_PIN_R), (0.0, -ARM_IN + 1.0, -ZERO_PIN_R), ZERO_PIN),
            *b.output_cutters(
                RS03, F_HIP_ROLL, WALL_IN_X - ROLL_MOUNT_X, counterbore=True, bore_depth=roll_bore, locate=locate_hip_roll
            ),
        ],
    )
    adapter = b.output_adapter(RS03, F_HIP_PITCH, ARM_IN - Y_MOUNT, locate=locate_hip_pitch)
    l02_located: bool | tuple[bool, bool] = (
        locate_hip_pitch if locate_hip_pitch == locate_hip_roll else (locate_hip_pitch, locate_hip_roll)
    )
    n_f7 = (1 if locate_hip_pitch else 3) + (1 if locate_hip_roll else 3)
    f7_words = {2: "two", 4: "four", 6: "six"}[n_f7]
    out = Assembly()
    out.parts += [
        Part(
            "L02",
            "Hip yoke",
            "hip_roll_link",
            body,
            "6061-T6",
            "cnc",
            notes=(
                "Bearing bore 19 H7, slip fit, bearing floats axially.",
                f"One 4 H7 through-hole in the idler arm is the hip pitch zero-pin hole (separate from the {f7_words} 4 F7 output dowel holes).",
            ),
            reamed=(19.0, 4.0),
            dowel_fit=(RS03.geometry.output_pins.diameter, RS03.geometry.output_pins.diameter),
            dowel_located=l02_located,
            dowel_torque=True,
            critical_callouts=(
                (
                    "Hip-roll c'bore floor web (6x M4)",
                    f"Counterbore seat to RS03 output datum face: {ROLL_BORE_MATERIAL - ROLL_BORE:.2f} ±{b.ISO_2768_M_TOL:.2f} mm",
                    f"6x Ø{b.SCREWS['M4'].clearance:.2f} / Ø{b.SCREWS['M4'].head:.2f} c'bore on PCD {RS03.geometry.output_bolts.pcd:.2f} mm",
                ),
            ),
        ),
        Part(
            l05_id,
            "Output adapter, RS03",
            "hip_roll_link",
            adapter,
            "6061-T6",
            "cnc",
            notes=("Hip pitch output to L02 drive arm.",),
            dowel_fit=(RS03.geometry.output_pins.diameter,),
            dowel_located=locate_hip_pitch,
            dowel_torque=True,
        ),
    ]
    out.components.append(
        bearing(
            "626 hip pitch idler", "hip_roll_link", (0.0, -ARM_IN - BEARING_WIDTH / 2, 0.0), (0.0, 1.0, 0.0)
        )
    )
    roll_stack = WALL_IN_X - boss_end - roll_bore
    pitch_stack = ARM_OUT - Y_MOUNT - RS03.geometry.output_height
    out.fasteners += [
        Fastener(
            # L02.pdf dimensions the counterbore seat directly from the RS03 output datum face (3.66 ±0.10 mm, eliminating
            # independent outer-wall + counterbore-depth stackup); passing iso_2768_m_tol(ROLL_BORE_MATERIAL) = 0.20 mm
            # still holds 2x tolerance margin (CARBON-R12-1, NEON-R12-1).
            b.output_screw(
                RS03,
                roll_stack,
                counterbore=True,
                stack_tol=b.iso_2768_m_tol(ROLL_BORE_MATERIAL),
            ),
            6,
            "L02 wall to hip roll output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.dowel(
                RS03,
                WALL_IN_X - ROLL_MOUNT_X - RS03.geometry.output_height,
                through_tol=b.iso_2768_m_tol(WALL_IN_X - ROLL_MOUNT_X - RS03.geometry.output_height),
                hardened=locate_hip_roll,
            ),
            2 if locate_hip_roll else 3,
            "L02 wall to hip roll output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.output_screw(RS03, pitch_stack, stack_tol=CNC_PAIR_TOL),
            6,
            "L02 drive arm to hip pitch output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # Worst-case thin-stack protrusion +1.07 mm <= 1.2 mm (well below adjacent 4.8 mm washered M4x12 heads).
            b.dowel(
                RS03,
                ARM_OUT - Y_MOUNT - RS03.geometry.output_height,
                spacer=ARM_IN - Y_MOUNT - RS03.geometry.output_height,
                through_tol=CNC_PAIR_TOL,
                max_proud=1.2,
                hardened=locate_hip_pitch,
            ),
            2 if locate_hip_pitch else 3,
            f"{l05_id} and L02 drive arm to hip pitch output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.axle_screw("M6", IDLER_GRIP, PLATE, RS03_BEHIND_L04),
            1,
            "hip pitch idler axle into L04",
            torque_nm=b.M6_AXLE_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            "DIN 988 shim washer 6 x 12 x 1.0",
            2,
            "hip pitch idler axle, one each side of the bearing",
            on="L04",
            torque_nm="n/a",
            threadlocker="none",
        ),
    ]
    return out


def thigh() -> Assembly:
    """L03 and L04: two plates around both RS03 housings."""
    drive = b.hull_xz(
        [(0.0, 0.0, THIGH_END_R), (0.0, -THIGH / 2, 38.0), (0.0, -THIGH, THIGH_END_R)],
        Y_MOUNT,
        Y_MOUNT + PLATE,
    )
    drive = b.cut(
        drive,
        [
            *b.body_mount_cutters(RS03, F_HIP_PITCH, PLATE),
            *b.body_mount_cutters(RS03, F_KNEE, PLATE),
            *[
                b.countersunk_hole((x, Y_MOUNT + PLATE, z), (0.0, -1.0, 0.0), "M4", reach=PLATE + 1.0)
                for x, z in THIGH_STANDOFFS
            ],
        ],
    )
    drive = _lighten_xz(drive, [[(0.0, -84.0, 15.0), (0.0, -136.0, 15.0)]], Y_MOUNT, Y_MOUNT + PLATE)

    idler = b.hull_xz(
        [(0.0, 0.0, 20.0), (0.0, -72.0, 34.0), (0.0, -148.0, 34.0), (0.0, -THIGH, 20.0)],
        -Y_MOUNT - PLATE,
        -Y_MOUNT,
    )
    idler = b.cut(
        idler,
        [
            b.tapped_hole((0.0, -Y_MOUNT - PLATE, 0.0), (0.0, 1.0, 0.0), "M6", PLATE + 0.02),
            b.tapped_hole((0.0, -Y_MOUNT - PLATE, -THIGH), (0.0, 1.0, 0.0), "M6", PLATE + 0.02),
            b.through_hole((0.0, -Y_MOUNT, -ZERO_PIN_R), (0.0, 1.0, 0.0), ZERO_PIN, reach=PLATE + 1.0),
            b.through_hole(
                (0.0, -Y_MOUNT, -THIGH + ZERO_PIN_R), (0.0, 1.0, 0.0), ZERO_PIN, reach=PLATE + 1.0
            ),
            *[
                b.countersunk_hole((x, -Y_MOUNT - PLATE, z), (0.0, 1.0, 0.0), "M4", reach=PLATE + 1.0)
                for x, z in THIGH_STANDOFFS
            ],
        ],
    )
    # Inter-window bridges at z = -68..-77 and z = -143..-152 are 9.00 mm = 2.21 * t (>= 0.50 * t; CARBON-R15-1).
    idler = _lighten_xz(
        idler,
        [
            [(0.0, -34.0, 10.0), (0.0, -55.0, 13.0)],
            [(0.0, -90.0, 13.0), (0.0, -130.0, 13.0)],
            [(0.0, -165.0, 13.0), (0.0, -186.0, 10.0)],
        ],
        -Y_MOUNT - PLATE,
        -Y_MOUNT,
    )

    out = Assembly()
    out.parts += [
        Part(
            "L03",
            "Thigh drive plate",
            "thigh",
            drive,
            "6061-T6",
            "laser",
            notes=("Both RS03 housings bolt to this plate. It is their heat sink.",),
            sheet=flat_plate((0.0, Y_MOUNT + PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
        ),
        Part(
            "L04",
            "Thigh idler plate",
            "thigh",
            idler,
            "6061-T6",
            "laser",
            notes=(
                "Two M6 tapped holes are the idler axles of hip pitch and knee.",
                "Two 4 H7 holes are the hip pitch and knee zero-pin holes.",
            ),
            reamed=(4.0,),
            sheet=flat_plate((0.0, -Y_MOUNT - PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
        ),
    ]
    out.components += [
        actuator_component("RS03 hip pitch", "thigh", RS03, F_HIP_PITCH),
        actuator_component("RS03 knee", "thigh", RS03, F_KNEE),
        *[
            standoff(f"thigh standoff {i}", "thigh", (x, -Y_MOUNT, z), (x, Y_MOUNT, z))
            for i, (x, z) in enumerate(THIGH_STANDOFFS)
        ],
    ]
    out.fasteners += [
        Fastener(
            b.body_screw(RS03, PLATE, plate_tol=waist.plate_tol(PLATE)),
            16,
            "L03 to hip pitch and knee housings",
            torque_nm=b.M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            STANDOFF_SCREW,
            8,
            "thigh plates to standoffs",
            on="L03",
            torque_nm=b.M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


def shin(
    locate_knee: bool | None = None,
    locate_ankle_pitch: bool | None = None,
    *,
    l05_id: str | None = None,
) -> Assembly:
    """L06 and L07: the two shin plates, a yoke at the knee and a yoke at the ankle.

    Defaults to `cad.c3.CONFIG.locate_knee` / `locate_ankle_pitch` (OPUS-R17-1). Set them True in `cad/c3.py`
    when C3 gauges the knee RS03 or ankle-pitch RS06 output pin holes at 4.00-4.02 mm (switching that circle to
    2-pin round+slot with hardened ISO 8734 m6 dowels; NEON-R15-4, CARBON-R15-2, OPUS-R15-3).
    """
    locate_knee = c3.resolve("locate_knee", locate_knee)
    locate_ankle_pitch = c3.resolve("locate_ankle_pitch", locate_ankle_pitch)
    if l05_id is None:
        l05_id = "L05" if c3.CONFIG.locate_hip_pitch == locate_knee else "L16"
    knee_frame = F_KNEE.copy()
    knee_frame[2, 3] += THIGH
    ankle_frame = F_ANKLE_PITCH.copy()
    ankle_frame[2, 3] -= SHIN
    outline = [(0.0, 0.0, 30.0), (0.0, -115.0, 27.0), (0.0, -SHIN, 28.0)]
    windows = [
        [(0.0, -42.0, 11.0), (0.0, -66.0, 13.0)],
        [(2.0, -100.0, 8.0), (2.0, -132.0, 8.0)],
        [(0.0, -166.0, 12.0), (0.0, -184.0, 10.0)],
    ]
    head = ARM_OUT - Y_MOUNT

    drive = b.hull_xz(outline, ARM_IN, ARM_OUT)
    drive = b.cut(
        drive,
        [
            *b.output_cutters(RS03, knee_frame, head, locate=locate_knee),
            *b.output_cutters(RS06, ankle_frame, head, locate=locate_ankle_pitch),
            *[
                b.countersunk_hole((x, ARM_OUT, z), (0.0, -1.0, 0.0), "M4", reach=PLATE + 1.0)
                for x, z in SHIN_STANDOFFS
            ],
        ],
    )
    drive = _lighten_xz(drive, windows, ARM_IN, ARM_OUT)

    idler = b.hull_xz(outline, -ARM_OUT, -ARM_IN)
    idler = b.cut(
        idler,
        [
            b.cylinder((0.0, -ARM_OUT - 1.0, 0.0), (0.0, -ARM_IN + 1.0, 0.0), BEARING_OD),
            b.cylinder((0.0, -ARM_OUT - 1.0, -SHIN), (0.0, -ARM_IN + 1.0, -SHIN), BEARING_OD),
            b.cylinder((0.0, -ARM_OUT - 1.0, ZERO_PIN_R), (0.0, -ARM_IN + 1.0, ZERO_PIN_R), ZERO_PIN),
            b.cylinder(
                (ZERO_DIAGONAL, -ARM_OUT - 1.0, -SHIN + ZERO_DIAGONAL),
                (ZERO_DIAGONAL, -ARM_IN + 1.0, -SHIN + ZERO_DIAGONAL),
                ZERO_PIN,
            ),
            *[
                b.countersunk_hole((x, -ARM_OUT, z), (0.0, 1.0, 0.0), "M4", reach=PLATE + 1.0)
                for x, z in SHIN_STANDOFFS
            ],
        ],
    )
    idler = _lighten_xz(idler, windows, -ARM_OUT, -ARM_IN)

    l06_located: bool | tuple[bool, bool] = (
        locate_knee if locate_knee == locate_ankle_pitch else (locate_knee, locate_ankle_pitch)
    )
    out = Assembly()
    out.parts += [
        Part(
            "L06",
            "Shin drive plate",
            "shin",
            drive,
            "6061-T6",
            "cnc",
            dowel_fit=(RS03.geometry.output_pins.diameter, RS06.geometry.output_pins.diameter),
            dowel_located=l06_located,
            dowel_torque=True,
        ),
        Part(
            "L07",
            "Shin idler plate",
            "shin",
            idler,
            "6061-T6",
            "cnc",
            notes=(
                "Two bearing bores 19 H7, slip fit.",
                "Two 4 H7 holes are the knee and ankle pitch zero-pin holes.",
            ),
            reamed=(19.0, 4.0),
        ),
        Part(
            l05_id,
            "Output adapter, RS03",
            "shin",
            b.output_adapter(RS03, knee_frame, ARM_IN - Y_MOUNT, locate=locate_knee),
            "6061-T6",
            "cnc",
            notes=("Knee output to L06.",),
            dowel_fit=(RS03.geometry.output_pins.diameter,),
            dowel_located=locate_knee,
            dowel_torque=True,
        ),
        Part(
            "L12",
            "Output adapter, RS06",
            "shin",
            b.output_adapter(RS06, ankle_frame, ARM_IN - Y_MOUNT, locate=locate_ankle_pitch),
            "6061-T6",
            "cnc",
            notes=("Ankle pitch output to L06.",),
            dowel_fit=(RS06.geometry.output_pins.diameter,),
            dowel_located=locate_ankle_pitch,
            dowel_torque=True,
        ),
    ]
    out.components += [
        bearing("626 knee idler", "shin", (0.0, -ARM_IN - BEARING_WIDTH / 2, 0.0), (0.0, 1.0, 0.0)),
        bearing("626 ankle pitch idler", "shin", (0.0, -ARM_IN - BEARING_WIDTH / 2, -SHIN), (0.0, 1.0, 0.0)),
        *[
            standoff(f"shin standoff {i}", "shin", (x, -SHIN_STANDOFF / 2.0, z), (x, SHIN_STANDOFF / 2.0, z))
            for i, (x, z) in enumerate(SHIN_STANDOFFS)
        ],
    ]
    knee_stack = ARM_OUT - Y_MOUNT - RS03.geometry.output_height
    ankle_stack = ARM_OUT - Y_MOUNT - RS06.geometry.output_height
    out.fasteners += [
        Fastener(
            b.output_screw(RS03, knee_stack, stack_tol=CNC_PAIR_TOL),
            6,
            "L06 to knee output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        # RS06 STEP depth is 4.7 mm vs 6.0 mm drawing; at 4.7 mm no standard M4 engages >= 1.0D with 0.6 mm margin,
        # so C3 measures the order-2 RS06 before order 4 cuts L06/L12 (explicit drawing-depth opt-in, tk1-spec-cad-15).
        Fastener(
            b.output_screw(RS06, ankle_stack, allow_drawing_depth=True, stack_tol=CNC_PAIR_TOL),
            6,
            "L06 to ankle pitch output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # Worst-case thin-stack protrusion +1.07 mm <= 1.2 mm (well below adjacent 4.8 mm washered M4x12 heads).
            b.dowel(
                RS03,
                ARM_OUT - Y_MOUNT - RS03.geometry.output_height,
                spacer=ARM_IN - Y_MOUNT - RS03.geometry.output_height,
                through_tol=CNC_PAIR_TOL,
                max_proud=1.2,
                hardened=locate_knee,
            ),
            2 if locate_knee else 3,
            f"{l05_id} and L06 to knee output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            # Worst-case thin-stack protrusion +1.07 mm <= 1.2 mm (well below adjacent 4.0 mm M4x12 heads).
            b.dowel(
                RS06,
                ARM_OUT - Y_MOUNT - RS06.geometry.output_height,
                spacer=ARM_IN - Y_MOUNT - RS06.geometry.output_height,
                through_tol=CNC_PAIR_TOL,
                max_proud=1.2,
                hardened=locate_ankle_pitch,
            ),
            2 if locate_ankle_pitch else 3,
            "L12 and L06 to ankle pitch output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            STANDOFF_SCREW,
            6,
            "shin plates to standoffs",
            on="L06",
            torque_nm=b.M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.axle_screw("M6", IDLER_GRIP, PLATE, min(RS03_BEHIND_L04, RS06_BEHIND_L09)),
            2,
            "knee and ankle pitch idler axles",
            on="L07",
            torque_nm=b.M6_AXLE_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            "DIN 988 shim washer 6 x 12 x 1.0",
            4,
            "knee and ankle pitch idler axles, one each side of the bearing",
            on="L07",
            torque_nm="n/a",
            threadlocker="none",
        ),
    ]
    return out


def _block_side(y_low: float) -> tuple:
    y_high = y_low + PLATE
    front = ROLL_MOUNT_X_ANKLE + FRONT_PLATE
    rear = REAR_PLATE_X - REAR_PLATE
    plate = b.union(
        [
            b.cylinder((0.0, y_low, 0.0), (0.0, y_high, 0.0), 2 * ANKLE_RING_R),
            b.box((rear, y_low, -BLOCK_HALF_H), (front, y_high, BLOCK_HALF_H)),
        ]
    )
    outside_y, inward = (y_high, (0.0, -1.0, 0.0)) if y_low > 0 else (y_low, (0.0, 1.0, 0.0))
    screws = []
    for x in (ROLL_MOUNT_X_ANKLE + FRONT_PLATE / 2, REAR_PLATE_X - REAR_PLATE / 2):
        for z in BLOCK_SCREW_Z:
            screws.append(b.countersunk_hole((x, outside_y, z), inward, "M3", reach=PLATE + 1.0))
    return b.cut(plate, screws), y_high


D8_HOLDBACK_NOTE = (
    "Not ready to cut for the ankle block until owner decision D8 is settled: the four end M3 countersinks "
    "(6.9 mm rim, 3.175 mm from the rear plate end on L11 and 3.35 mm from the front end on L10) break out of the "
    "ends by 0.275 mm rear and 0.10 mm front (docs/build.md, placing order 4)."
)
"""In-repo owner-decision D8 holdback carried onto L08 and L09 parts.csv notes (OPUS-R4-6)."""


def ankle() -> Assembly:
    """The ankle block: a four-plate box that holds the ankle pitch housing and, ahead of it, the ankle roll housing."""
    drive, drive_top = _block_side(Y_MOUNT)
    drive = b.cut(drive, b.body_mount_cutters(RS06, F_ANKLE_PITCH, PLATE))
    drive = _lighten_xz(drive, [[(62.0, 0.0, 16.0), (80.0, 0.0, 16.0)]], Y_MOUNT, drive_top)

    idler, _ = _block_side(-Y_MOUNT - PLATE)
    idler = b.cut(
        idler,
        [
            b.tapped_hole((0.0, -Y_MOUNT - PLATE, 0.0), (0.0, 1.0, 0.0), "M6", PLATE + 0.02),
            b.through_hole(
                (ZERO_DIAGONAL, -Y_MOUNT, ZERO_DIAGONAL), (0.0, 1.0, 0.0), ZERO_PIN, reach=PLATE + 1.0
            ),
        ],
    )
    idler = _lighten_xz(
        idler,
        [
            [(62.0, 0.0, 16.0), (80.0, 0.0, 16.0)],
            [(0.0, 26.0, 11.0)],
            [(0.0, -26.0, 11.0)],
            [(-26.0, 0.0, 11.0)],
            [(26.0, 0.0, 11.0)],
        ],
        -Y_MOUNT - PLATE,
        -Y_MOUNT,
    )

    def cross_plate(x_low: float, thickness: float):
        plate = b.box((x_low, -Y_MOUNT, -BLOCK_HALF_H), (x_low + thickness, Y_MOUNT, BLOCK_HALF_H))
        taps = []
        for side in (-1.0, 1.0):
            for z in BLOCK_SCREW_Z:
                taps.append(
                    b.tapped_hole((x_low + thickness / 2, side * Y_MOUNT, z), (0.0, -side, 0.0), "M3", BLOCK_TAP)
                )
        return b.cut(plate, taps)

    front = b.cut(
        cross_plate(ROLL_MOUNT_X_ANKLE, FRONT_PLATE), b.body_mount_cutters(RS00, F_ANKLE_ROLL, FRONT_PLATE)
    )
    rear = cross_plate(REAR_PLATE_X - REAR_PLATE, REAR_PLATE)
    rear = b.cut(
        rear,
        [
            b.tapped_hole((REAR_PLATE_X - REAR_PLATE, 0.0, 0.0), (1.0, 0.0, 0.0), "M6", REAR_PLATE + 0.02),
            b.through_hole(
                (REAR_PLATE_X, ZERO_DIAGONAL, ZERO_DIAGONAL),
                (1.0, 0.0, 0.0),
                ZERO_PIN,
                reach=REAR_PLATE + 1.0,
            ),
        ],
    )

    out = Assembly()
    out.parts += [
        Part(
            "L08",
            "Ankle block, drive side",
            "ankle",
            drive,
            "6061-T6",
            "laser",
            notes=(
                "Ankle pitch housing bolts to this plate.",
                D8_HOLDBACK_NOTE,
            ),
            sheet=flat_plate((0.0, Y_MOUNT + PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
        ),
        Part(
            "L09",
            "Ankle block, idler side",
            "ankle",
            idler,
            "6061-T6",
            "laser",
            notes=(
                "M6 tapped hole is the ankle pitch idler axle.",
                "One 4 H7 hole is the ankle pitch zero-pin hole.",
                D8_HOLDBACK_NOTE,
            ),
            reamed=(4.0,),
            sheet=flat_plate((0.0, -Y_MOUNT - PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
        ),
        Part(
            "L10",
            "Ankle block, front plate",
            "ankle",
            front,
            "6061-T6",
            "cnc",
            notes=(
                "Ankle roll housing bolts to this plate.",
                BLOCK_TAP_NOTE,
            ),
            critical_callouts=(
                (
                    "Side-edge M3 threads (4x)",
                    f"M3 (0.5 mm pitch) tapped {BLOCK_TAP:g} mm deep with bottoming tap (>= {b.full_thread('M3', BLOCK_TAP):g} mm full thread)",
                    f"±y edges at x={ROLL_MOUNT_X_ANKLE + FRONT_PLATE / 2:.2f}, z={BLOCK_SCREW_Z[0]:g}, {BLOCK_SCREW_Z[1]:g}",
                ),
            ),
        ),
        Part(
            "L11",
            "Ankle block, rear plate",
            "ankle",
            rear,
            "6061-T6",
            "cnc",
            notes=(
                "M6 tapped hole is the ankle roll idler axle.",
                "One 4 H7 hole is the ankle roll zero-pin hole.",
                BLOCK_TAP_NOTE,
            ),
            reamed=(4.0,),
            critical_callouts=(
                (
                    "Axle thread (1x)",
                    f"M6 (1.0 mm pitch) tapped through ({REAR_PLATE:g} mm plate)",
                    f"Centre ({REAR_PLATE_X - REAR_PLATE / 2:.2f}, 0.0, 0.0)",
                ),
                (
                    "Side-edge M3 threads (4x)",
                    f"M3 (0.5 mm pitch) tapped {BLOCK_TAP:g} mm deep with bottoming tap (>= {b.full_thread('M3', BLOCK_TAP):g} mm full thread)",
                    f"±y edges at x={REAR_PLATE_X - REAR_PLATE / 2:.2f}, z={BLOCK_SCREW_Z[0]:g}, {BLOCK_SCREW_Z[1]:g}",
                ),
            ),
        ),
    ]
    out.components += [
        actuator_component("RS06 ankle pitch", "ankle", RS06, F_ANKLE_PITCH),
        actuator_component("RS00 ankle roll", "ankle", RS00, F_ANKLE_ROLL),
    ]
    out.fasteners += [
        Fastener(
            b.body_screw(RS06, PLATE, plate_tol=waist.plate_tol(PLATE)),
            8,
            "L08 to ankle pitch housing",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS00, FRONT_PLATE),
            6,
            "L10 to ankle roll housing",
            torque_nm=b.RS00_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            BLOCK_SIDE_SCREW,
            8,
            "ankle block sides to front and rear plates",
            on="L08",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


FOOT_GAP = 2.4
"""Rear foot tab to ankle block: the flanged roll bearing stands 1.3 mm proud of the rear tab, plus a 1.0 mm shim."""
FRONT_FOOT_GAP = 2.05
"""Front foot tab air gap ahead of L10 (6.70 mm wall): keeps FRONT_TAB_X and L13 thickness (7.75 mm) fixed so M3x14
keeps full engagement on the L13+L14 stack while leaving >2 mm air gap ahead of L08/L09/L10 (CARBON-R12-1)."""
FRONT_TAB_X = ROLL_MOUNT_X_ANKLE + FRONT_PLATE + FRONT_FOOT_GAP
REAR_TAB_X = REAR_PLATE_X - REAR_PLATE - FOOT_GAP
SOLE_TOP_Z = -(ANKLE_H - SOLE_RUBBER - SOLE_SHEET)


FOOT_SHEET = SheetSpec(
    SOLE_SHEET,
    (
        SheetFace((0.0, 0.0, SOLE_TOP_Z - SOLE_SHEET / 2), (0.0, 0.0, 1.0)),
        SheetFace((FRONT_TAB_X + SOLE_SHEET / 2, 0.0, 0.0), (1.0, 0.0, 0.0), parent=0),
        SheetFace((REAR_TAB_X - SOLE_SHEET / 2, 0.0, 0.0), (1.0, 0.0, 0.0), parent=0),
    ),
)


FOOT_TAB_HALF_W = 38.0
"""Half the width of each foot tab, along y."""


def _foot_reliefs() -> list:
    """Slots in the sole beside each end of both tabs, one sheet thick, so the flat pattern has SendCutSend's full bend
    relief there (R3-ST-3). tests/test_bend_rule.py measures them on the flat pattern."""
    reach = FOOT_SHEET.relief_cut
    z0, z1 = SOLE_TOP_Z - SOLE_SHEET - 1.0, SOLE_TOP_Z + 1.0
    front_mid = FRONT_TAB_X + SOLE_SHEET / 2
    rear_mid = REAR_TAB_X - SOLE_SHEET / 2
    spans = ((front_mid - reach, FRONT_TAB_X + SOLE_SHEET + 1.0), (REAR_TAB_X - SOLE_SHEET - 1.0, rear_mid + reach))
    out = []
    for x0, x1 in spans:
        for side in (1.0, -1.0):
            y0, y1 = sorted((side * FOOT_TAB_HALF_W, side * (FOOT_TAB_HALF_W + SOLE_SHEET)))
            out.append(b.box((x0, y0, z0), (x1, y1, z1)))
    return out


def foot(locate_rs00: bool | None = None) -> Assembly:
    """L14: one bent sheet. The front tab bolts to the ankle roll output, the rear tab rides the roll idler bearing.

    Defaults to `cad.c3.CONFIG.locate_rs00` (OPUS-R17-1). Set `locate_rs00=True` in `cad/c3.py` when C3's
    pin-gauge check finds RS00 output pin-hole clearance under 0.03 mm (switching L13+L14 and W06+wheels together
    to the 2-pin round+slot torque-carrying fallback; NEON-R14-1, CARBON-R14-1).
    """
    locate_rs00 = c3.resolve("locate_rs00", locate_rs00)
    sole = b.box(
        (REAR_TAB_X - SOLE_SHEET, -FOOT_HALF_W, SOLE_TOP_Z - SOLE_SHEET),
        (FRONT_TAB_X + SOLE_SHEET, FOOT_HALF_W, SOLE_TOP_Z),
    )
    tab_outline = [(-24.0, SOLE_TOP_Z + 14.0, 14.0), (0.0, 0.0, 20.0), (24.0, SOLE_TOP_Z + 14.0, 14.0)]

    def tab(x_low: float):
        base = b.box(
            (x_low, -FOOT_TAB_HALF_W, SOLE_TOP_Z - SOLE_SHEET), (x_low + SOLE_SHEET, FOOT_TAB_HALF_W, SOLE_TOP_Z + 14.0)
        )
        return b.union([b.hull_yz(tab_outline, x_low, x_low + SOLE_SHEET, filled=True), base])

    front_tab = tab(FRONT_TAB_X)
    rear_tab = tab(REAR_TAB_X - SOLE_SHEET)
    head = FRONT_TAB_X + SOLE_SHEET - ROLL_MOUNT_X_ANKLE
    body = b.union([sole, front_tab, rear_tab])
    body = b.cut(
        body,
        [
            *b.window_grid(
                (REAR_TAB_X + 12.0, -FOOT_HALF_W + 10.0, SOLE_TOP_Z - SOLE_SHEET - 1.0),
                (FRONT_TAB_X - 12.0, FOOT_HALF_W - 10.0, SOLE_TOP_Z + 1.0),
                "z",
                3,
                2,
                10.0,
                radius=6.0,
            ),
            *b.output_cutters(RS00, F_ANKLE_ROLL, head, locate=locate_rs00),
            *_foot_reliefs(),
            b.cylinder((REAR_TAB_X - SOLE_SHEET - 1.0, 0.0, 0.0), (REAR_TAB_X + 1.0, 0.0, 0.0), BEARING_OD),
            b.cylinder(
                (REAR_TAB_X - SOLE_SHEET - 1.0, ZERO_DIAGONAL, ZERO_DIAGONAL),
                (REAR_TAB_X + 1.0, ZERO_DIAGONAL, ZERO_DIAGONAL),
                ZERO_PIN,
            ),
        ],
    )
    rubber = b.box(
        (REAR_TAB_X - SOLE_SHEET, -FOOT_HALF_W, -ANKLE_H),
        (FRONT_TAB_X + SOLE_SHEET, FOOT_HALF_W, SOLE_TOP_Z - SOLE_SHEET),
    )
    adapter = b.output_adapter(RS00, F_ANKLE_ROLL, FRONT_TAB_X - ROLL_MOUNT_X_ANKLE, locate=locate_rs00)

    if locate_rs00:
        l14_dowel_note = (
            "All dowel holes in the front tab are omitted from the laser/sheet cut: after bending and before pressing "
            "the F626 bearing or bonding sole L15, register un-reamed L13 concentrically on the outboard +X face of "
            "the front tab with two opposite 3.4 mm shanks and C-clamps, transfer-drill/match-ream hole #1 (2.8 mm -> "
            "3 F7) through L13's round pilot, bank the 3.0 mm transfer punch firmly against the far end of L13's "
            "3.030 ±0.02 mm CNC slot (away from hole #1) before striking to spot hole #2 (never spin a drill or reamer "
            "inside the slot), then remove L13 and drill 2.8 mm, ream 3 F7, and needle-file 0.3 mm toward hole #1 in "
            "L14 alone so the filed slot matches the centred [-0.15, +0.15] mm CNC slot and two 3 m6 dowels carry "
            "14 N·m peak torque."
        )
        l13_dowel_note = (
            "Two 3 F7/slot dowels pass through L13 into L14's front tab (hole #1 transfer-drilled 2.8 mm and "
            "match-reamed 3 F7 with L13 concentrically registered on two opposite 3.4 mm shanks and C-clamped outboard "
            "on bare L14; hole #2 spotted by banking a 3.0 mm transfer punch firmly against the far end of L13's CNC "
            "slot away from hole #1, then drilled/reamed/filed 0.3 mm toward hole #1 on L14 off L13 to match the "
            "centred [-0.15, +0.15] mm slot) to carry the ankle roll actuator's full 14 N·m peak torque."
        )
    else:
        l14_dowel_note = (
            "Three dowel holes in the front tab are omitted from the laser/sheet cut: after bending and before "
            "pressing the F626 bearing or bonding sole L15, concentrically register un-reamed L13 (2.8 mm pilots) on "
            "the outboard +X face of the front tab using two opposite 3.4 mm shanks and clamp with C-clamps (clearing "
            "the rear tab on a drill press), transfer-drill 2.8 mm, then match-ream L13+L14 together in one pass to "
            "3 F7 so all three dowels carry the ankle roll actuator's full 14 N·m peak torque."
        )
        l13_dowel_note = (
            "Three 3 F7 dowels pass through L13 into L14's front tab (concentrically registered on two opposite "
            "3.4 mm shanks and C-clamped outboard on bare bent L14, transfer-drilled 2.8 mm through un-reamed L13, "
            "then match-reamed together in one pass to 3 F7) to carry the ankle roll actuator's full 14 N·m peak torque."
        )

    out = Assembly()
    out.parts += [
        Part(
            "L14",
            "Foot",
            "foot",
            body,
            "5052-H32",
            "sheet",
            prototype="PETG print",
            notes=(
                "0.125 in sheet, two 90 degree bends up, SendCutSend's standard 0.125 in radius.",
                "The bearing bore is 19 H7: ream it after bending, which distorts it.",
                "One 4 H7 hole in the rear tab is the ankle roll zero-pin hole; ream it after bending.",
                l14_dowel_note,
            ),
            reamed=(19.0, 4.0),
            dowel_fit=(RS00.geometry.output_pins.diameter,),
            dowel_located=locate_rs00,
            dowel_torque=True,
            sheet=FOOT_SHEET,
        ),
        Part(
            "L15",
            "Sole",
            "foot",
            rubber,
            "neoprene rubber",
            "stock",
            prototype="TPU 95A print",
            notes=("3 mm sheet, 60A to 70A, bonded with contact cement.",),
            sheet=flat_plate((0.0, 0.0, -ANKLE_H + SOLE_RUBBER / 2), (0.0, 0.0, 1.0), SOLE_RUBBER),
        ),
        Part(
            "L13",
            "Output adapter, RS00",
            "foot",
            adapter,
            "6061-T6",
            "cnc",
            notes=(
                "Ankle roll output to the front tab of L14.",
                l13_dowel_note,
            ),
            dowel_fit=(RS00.geometry.output_pins.diameter,),
            dowel_located=locate_rs00,
            dowel_torque=True,
        ),
    ]
    out.components.append(
        flanged_bearing("F626 ankle roll idler", "foot", (REAR_TAB_X - SOLE_SHEET, 0.0, 0.0), (1.0, 0.0, 0.0))
    )
    l13_thickness = FRONT_TAB_X - ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height
    l13_tol = b.iso_2768_m_tol(l13_thickness)
    stack = FRONT_TAB_X + SOLE_SHEET - ROLL_MOUNT_X_ANKLE - RS00.geometry.output_height
    out.fasteners += [
        Fastener(
            b.output_screw(RS00, stack, stack_tol=TAB_UNDER + l13_tol),
            6,
            "L14 front tab to ankle roll output",
            torque_nm=b.RS00_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # Worst-case thin-stack protrusion +2.30 mm <= 2.5 mm (strictly below adjacent 3.0 mm M3x14 socket heads).
            b.dowel(
                RS00,
                stack,
                spacer=l13_thickness,
                spacer_tol=l13_tol,
                through_tol=TAB_UNDER + l13_tol,
                max_proud=2.5,
            ),
            2 if locate_rs00 else 3,
            "L13 and L14 front tab to ankle roll output",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.axle_screw("M6", IDLER_GRIP, REAR_PLATE, RS06_BEHIND_L11, run_out=1.0),
            1,
            "ankle roll idler axle into L11",
            torque_nm=b.M6_AXLE_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            "DIN 988 shim washer 6 x 12 x 1.0",
            2,
            "ankle roll idler axle, one each side of the bearing",
            on="L11",
            torque_nm="n/a",
            threadlocker="none",
        ),
    ]
    return out


ZERO_PINS: tuple[tuple[str, str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("hip_yaw", "hip_yaw_link", (*YAW_ZERO_XY, FLANGE_Z + FLANGE - 3.5), (*YAW_ZERO_XY, YAW_MOUNT_Z)),
    ("hip_pitch", "thigh", (0.0, -ARM_OUT, -ZERO_PIN_R), (0.0, -Y_MOUNT, -ZERO_PIN_R)),
    ("knee", "shin", (0.0, -ARM_OUT, ZERO_PIN_R), (0.0, -Y_MOUNT, ZERO_PIN_R)),
    (
        "ankle_pitch",
        "ankle",
        (ZERO_DIAGONAL, -ARM_OUT, ZERO_DIAGONAL),
        (ZERO_DIAGONAL, -Y_MOUNT, ZERO_DIAGONAL),
    ),
    (
        "ankle_roll",
        "foot",
        (REAR_TAB_X - SOLE_SHEET, ZERO_DIAGONAL, ZERO_DIAGONAL),
        (REAR_PLATE_X, ZERO_DIAGONAL, ZERO_DIAGONAL),
    ),
)
"""Joint, link frame, and the two ends of the path a zero pin takes. cad.check proves each path is open at zero."""


LEG_ZERO_SPANS: tuple[float, ...] = (
    YAW_MOUNT_Z - (FLANGE_Z + FLANGE - YAW_BLIND_DEPTH),
    *(math.dist(p0, p1) for joint, _, p0, p1 in ZERO_PINS if joint != "hip_yaw"),
)
"""Physical seating spans for LEG_ZERO_PIN, mm: hip_yaw measured from L01's actual 4.0 mm blind hole floor up to P02's
top face (13.525 mm, not ZERO_PINS[0]'s 0.5 mm-lifted clash probe), guaranteeing >= 4.0 mm grip even at ISO 2338
-0.5 mm pin length tolerance (NEON-R5-2)."""

LEG_ZERO_PIN = b.zero_pin(ZERO_PIN, LEG_ZERO_SPANS)
"""Removable ISO 2338 h8 zero pin for direct leg-joint zeroing with >= 4 mm worst-case grip (OPUS-R4-1, NEON-R5-2)."""


def build(
    *,
    locate_hip_yaw: bool | None = None,
    locate_hip_roll: bool | None = None,
    locate_hip_pitch: bool | None = None,
    locate_knee: bool | None = None,
    locate_ankle_pitch: bool | None = None,
    locate_rs00: bool | None = None,
) -> Assembly:
    """Every left-leg item, each in its own link frame.

    Each `locate_*` parameter defaults to the single-source switch in `cad.c3.CONFIG` (OPUS-R17-1). Setting any
    joint's flag True switches its CNC parts to C3's 2-pin round+slot fallback (hardened ISO 8734 m6 pins on
    4 mm joints; 3 m6 pins on RS00). When `locate_hip_pitch != locate_knee`, the knee RS03 adapter takes
    distinct part ID `L16` so `export._unique_parts()` keeps both geometries distinct (NEON-R15-4, CARBON-R15-2).
    """
    locate_hip_yaw = c3.resolve("locate_hip_yaw", locate_hip_yaw)
    locate_hip_roll = c3.resolve("locate_hip_roll", locate_hip_roll)
    locate_hip_pitch = c3.resolve("locate_hip_pitch", locate_hip_pitch)
    locate_knee = c3.resolve("locate_knee", locate_knee)
    locate_ankle_pitch = c3.resolve("locate_ankle_pitch", locate_ankle_pitch)
    locate_rs00 = c3.resolve("locate_rs00", locate_rs00)
    out = Assembly()
    out.fasteners.append(
        Fastener(
            LEG_ZERO_PIN,
            3,
            "locks a leg joint at zero while its actuator zero is set",
            sided=False,
            loose=True,
            torque_nm="n/a",
            threadlocker="none",
        )
    )
    out.fasteners.append(
        Fastener(
            C9_YAW_ZERO_PIN,
            2,
            "locks hip yaw at zero through the 23/32 in. C9 leg hanger plate",
            sided=False,
            loose=True,
            torque_nm="n/a",
            threadlocker="none",
        )
    )
    knee_adapter_id = "L05" if locate_hip_pitch == locate_knee else "L16"
    for section in (
        hip_yaw_link(locate_hip_yaw=locate_hip_yaw),
        hip_roll_link(locate_hip_roll=locate_hip_roll, locate_hip_pitch=locate_hip_pitch, l05_id="L05"),
        thigh(),
        shin(locate_knee=locate_knee, locate_ankle_pitch=locate_ankle_pitch, l05_id=knee_adapter_id),
        ankle(),
        foot(locate_rs00=locate_rs00),
    ):
        out.extend(section)
    return out
