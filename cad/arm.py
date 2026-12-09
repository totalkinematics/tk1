"""The left arm, shoulder pitch output to gripper. The right arm is its mirror image.

Every arm joint is a flange mount: the housing bolts to one bracket, the next bracket bolts to the
output. The two EL05 actuators (arm yaw and wrist roll) hang from their rear faces, which leaves the
whole output flange free for the part they drive. The hand is the stock SO-101 follower gripper on
one adapter disc, so grasp policies trained on the desk arm see the same fingers and wrist camera.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from cad import torso
from cad.lib import build as b
from cad.lib.hardware import HORN_SQUARE, actuator_component, placed_model
from cad.lib.part import Assembly, Fastener, Part
from cad.lib.sheet import SheetFace, SheetSpec
from spec.actuators import EL05, RS00, RS02
from spec.robot import DIMENSIONS as D

MM = 1000.0
ARM_YAW_Z = -D.shoulder_to_arm_yaw * MM
ELBOW_Z = -(D.upper_arm - D.shoulder_to_arm_yaw) * MM
"""Elbow axis below the arm yaw output face, in the upper arm frame."""
WRIST_Z = -D.elbow_to_wrist * MM

PLATE = 5.0
WASHER = 1.6
PITCH_WASHER = 2.0
"""Clearance spacer added to A10 on the shoulder pitch output (2.0 mm vs 1.6 mm): brings the undowelled A01 + A10
stack to 10.925 mm so ISO 10642 M4x16 retains +0.44 mm (>= MIN_BOTTOM_GAP) bottom clearance in RS02's 7.0 mm thread
even under two-part ISO 2768-m thickness plus countersink depth tolerances (±0.30 mm; CARBON-R7-3, NEON-R7-4)."""
FOREARM_SHEET_TOL = 0.005 * 25.4
"""±mm ASTM B209 thickness tolerance on 0.125 in. 5052-H32 forearm sheet A05."""

PITCH_MOUNT_Y = torso.SHOULDER_MOUNT_Y - torso.SHOULDER_Y
"""Shoulder pitch mounting face, seen from the shoulder centre."""
PITCH_ADAPTER_TOP = torso.SHOULDER_GRIP + PITCH_WASHER
A01_A10_TOL = (
    b.iso_2768_m_tol(PLATE)
    + b.iso_2768_m_tol(PITCH_ADAPTER_TOP - RS02.geometry.output_height)
    + b.ISO_2768_M_TOL
)
"""±mm worst-case linear tolerance on undowelled A01 + A10 shoulder pitch stack: length-banded ISO 2768-m CNC
thicknesses for A01 (5.0 mm) and A10 (5.925 mm) plus A01's machined countersink depth (CARBON-R7-3, NEON-R7-4,
CARBON-R12-1)."""
SIDE_Y0 = PITCH_MOUNT_Y + PITCH_ADAPTER_TOP
SIDE_Y1 = SIDE_Y0 + PLATE
ROLL_MOUNT_X = 18.0
ROLL_PLATE_X0 = ROLL_MOUNT_X + PLATE + WASHER
SHELF_Z0 = ARM_YAW_Z + EL05.geometry.body_length
"""Underside of the shelf that the arm yaw actuator hangs from."""
ELBOW_PLATE = 6.70
"""Thickness of A03's CNC RS00 housing wall, mm: sized for ISO 2768-m >6..30 mm (±0.20 mm) so ISO 10642 M3x10 keeps
>= 0.50 mm bottoming clearance and <= 0.60x strip ratio at RS00_HOUSING_TORQUE (CARBON-R12-1, NEON-R12-1)."""
ELBOW_MOUNT_Y = RS00.geometry.body_length / 2.0
FOREARM_SHEET = 0.125 * 25.4
FOREARM_CONE = "M3"
"""SendCutSend's M3 cone (6.0 mm) on A05's wrist screws: the heads stand up to 0.36 mm proud, under A01's 1.6 mm
clearance (R3-ST-4)."""
FOREARM_Y0 = ELBOW_MOUNT_Y + ELBOW_PLATE + WASHER
ELBOW_STACK_TOL = FOREARM_SHEET_TOL + b.iso_2768_m_tol(FOREARM_Y0 - ELBOW_MOUNT_Y - RS00.geometry.output_height)
"""±mm worst-case thickness tolerance for the two-part A05 (sheet) + A11 (7.30 mm CNC, ±0.20 mm) elbow output stack
(NEON-R7-4, CARBON-R12-1, NEON-R12-1)."""
WRIST_SHELF_Z0 = WRIST_Z + EL05.geometry.body_length
GRIPPER_ADAPTER = 10.2
ROTOR_STEP = 1.0
"""Height of the boss that lifts a driven part clear of the EL05 stator rim, which is flush with its output."""
_EL05_GRIPS = b.full_engagement_grips(EL05.geometry.output_bolts.thread, EL05.geometry.output_bolts.depth)
UPPER_ARM_TOP = min(g for g in _EL05_GRIPS if g - ROTOR_STEP >= 4.5) - ROTOR_STEP
"""A03's top plate, sized so its output screws engage the EL05's shallow thread fully (struct S-6)."""
GRIPPER_BORE = GRIPPER_ADAPTER - max(
    g for g in _EL05_GRIPS if GRIPPER_ADAPTER - g >= b.SCREWS["M4"].head_height + 0.4
)
"""A07's counterbore depth, so its output screws engage the EL05's shallow thread fully (struct S-6)."""

F_PITCH = b.frame((0.0, PITCH_MOUNT_Y, 0.0), (0.0, 1.0, 0.0), tuple(float(c) for c in torso.F_SHOULDER[:3, 0]))
"""The shoulder pitch output, clocked with its housing (torso.SHOULDER_CLOCK), so A01 and A10 meet its holes."""
F_ROLL = b.frame((ROLL_MOUNT_X, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
F_YAW = b.frame((0.0, 0.0, ARM_YAW_Z), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
F_YAW_OUT = b.frame((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
F_ELBOW = b.frame((0.0, ELBOW_MOUNT_Y, ELBOW_Z), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
F_ELBOW_OUT = b.frame((0.0, ELBOW_MOUNT_Y, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
WRIST_CLOCK = math.radians(-15.0)
"""Clock the wrist roll EL05 15 degrees so its six M4 output holes sit halfway between the SO-101's four M3 holes
(5.52 mm centre distance vs 5.00 mm at 0 deg) without moving the gripper pose (Audit 2026-12-07, tk1-spec-cad-2)."""
F_WRIST = b.frame((0.0, 0.0, WRIST_Z), (0.0, 0.0, -1.0), (math.cos(WRIST_CLOCK), math.sin(WRIST_CLOCK), 0.0))
F_WRIST_OUT = b.frame((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (math.cos(WRIST_CLOCK), math.sin(WRIST_CLOCK), 0.0))


def shoulder_pitch_link() -> Assembly:
    """A01: bolts to the shoulder pitch output and carries the shoulder roll housing."""
    ring_x1 = ROLL_MOUNT_X + PLATE
    side = b.union(
        [
            b.hull_xz([(0.0, 0.0, 25.0)], SIDE_Y0, SIDE_Y1),
            b.box((0.0, SIDE_Y0, -25.0), (ring_x1, SIDE_Y1, 25.0)),
        ]
    )
    ring = b.union(
        [
            b.hull_yz([(0.0, 0.0, 42.0)], ROLL_MOUNT_X, ring_x1),
            b.box((ROLL_MOUNT_X, SIDE_Y0, -25.0), (ring_x1, 0.0, 25.0)),
        ]
    )
    body = b.union([side, ring])
    head_z = SIDE_Y1 - PITCH_MOUNT_Y
    body = b.cut(
        body,
        [
            *b.output_cutters(RS02, F_PITCH, head_z, countersink=True, pins=False),
            *b.body_mount_cutters(RS02, F_ROLL, PLATE),
        ],
    )
    stack = head_z - RS02.geometry.output_height
    a01_output_screw = b.flat_head("M4", stack, RS02.geometry.output_bolts.depth, plate_tol=A01_A10_TOL)
    out = Assembly()
    out.parts += [
        Part(
            "A01",
            "Shoulder bracket",
            "shoulder_pitch_link",
            body,
            "6061-T6",
            "cnc",
            notes=(
                "Fit this to the shoulder pitch output before the roll housing goes in. The roll housing covers the screws.",
                "Flat head screws only on this joint. A countersink on a 24 mm bolt circle leaves no room for dowels.",
                f"Torque the six {a01_output_screw.size} flat-head output screws to {b.A01_OUTPUT_TORQUE:g} N·m.",
            ),
        ),
        Part(
            "A10",
            "Output adapter, RS02",
            "shoulder_pitch_link",
            b.output_adapter(RS02, F_PITCH, PITCH_ADAPTER_TOP),
            "6061-T6",
            "cnc",
            notes=("Shoulder pitch output to A01, through T01 and T03.",),
        ),
    ]
    out.components.append(
        actuator_component("RS02 shoulder roll", "shoulder_pitch_link", RS02, F_ROLL, group="arm_actuators")
    )
    out.fasteners += [
        Fastener(
            a01_output_screw,
            6,
            "A01 to shoulder pitch output, no dowels",
            torque_nm=b.A01_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS02, PLATE),
            9,
            "A01 ring to shoulder roll housing",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


def shoulder_roll_link() -> Assembly:
    """A02: bolts to the shoulder roll output and hangs the arm yaw actuator under it."""
    plate_x1 = ROLL_PLATE_X0 + PLATE
    shelf_top = SHELF_Z0 + PLATE
    plate = b.union(
        [
            b.hull_yz([(0.0, 0.0, 22.0)], ROLL_PLATE_X0, plate_x1),
            b.box((ROLL_PLATE_X0, -22.0, SHELF_Z0), (plate_x1, 22.0, 0.0)),
        ]
    )
    boss = b.cylinder((ROLL_MOUNT_X + RS02.geometry.output_height, 0.0, 0.0), (ROLL_PLATE_X0, 0.0, 0.0), 34.0)
    shelf = b.union(
        [
            b.hull_xy([(0.0, 0.0, 25.0)], SHELF_Z0, shelf_top),
            b.box((0.0, -25.0, SHELF_Z0), (plate_x1, 25.0, shelf_top)),
        ]
    )
    body = b.union([plate, boss, shelf])
    head_z = plate_x1 - ROLL_MOUNT_X
    body = b.cut(
        body,
        [
            *b.output_cutters(RS02, F_ROLL, head_z, locate=True),
            *b.rear_mount_cutters(EL05, F_YAW, PLATE),
            b.through_hole((0.0, 0.0, SHELF_Z0), (0.0, 0.0, 1.0), 14.0, reach=8.0),
        ],
    )
    out = Assembly()
    out.parts.append(
        Part(
            "A02",
            "Upper-arm hanger",
            "shoulder_roll_link",
            body,
            "6061-T6",
            "cnc",
            notes=("Fit the arm yaw actuator to the shelf before bolting this to the roll output.",),
            dowel_fit=(RS02.geometry.output_pins.diameter,),
        )
    )
    out.components.append(
        actuator_component(
            "EL05 arm yaw", "shoulder_roll_link", EL05, F_YAW, group="arm_actuators", rear_mounted=True
        )
    )
    a02_stack = head_z - RS02.geometry.output_height
    out.fasteners += [
        Fastener(
            b.output_screw(RS02, a02_stack, stack_tol=b.iso_2768_m_tol(a02_stack)),
            6,
            "A02 to shoulder roll output",
            torque_nm=b.RS_M4_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.dowel(RS02, a02_stack, through_tol=b.iso_2768_m_tol(a02_stack)),
            2,
            "A02 to shoulder roll output: round hole and slot, the third hole free",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.rear_screw(EL05, PLATE),
            4,
            "A02 shelf to arm yaw actuator",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


def upper_arm() -> Assembly:
    """A03: bolts to the arm yaw output and carries the elbow housing."""
    side_y1 = ELBOW_MOUNT_Y + ELBOW_PLATE
    top = b.union(
        [
            b.hull_xy([(0.0, 0.0, 20.0)], -UPPER_ARM_TOP - ROTOR_STEP, -ROTOR_STEP),
            b.box((-20.0, 0.0, -UPPER_ARM_TOP - ROTOR_STEP), (20.0, side_y1, -ROTOR_STEP)),
            b.cylinder((0.0, 0.0, -ROTOR_STEP - 0.01), (0.0, 0.0, 0.0), 34.0),
        ]
    )
    side = b.union(
        [
            b.hull_xz([(0.0, -22.0, 20.0), (0.0, ELBOW_Z, 31.0)], ELBOW_MOUNT_Y, side_y1),
            b.box((-20.0, ELBOW_MOUNT_Y, -22.0), (20.0, side_y1, 0.0)),
        ]
    )
    body = b.cut(
        b.union([top, side]),
        [
            *b.output_cutters(EL05, F_YAW_OUT, UPPER_ARM_TOP + ROTOR_STEP),
            *b.body_mount_cutters(RS00, F_ELBOW, ELBOW_PLATE),
        ],
    )
    a03_output_screw = b.output_screw(EL05, UPPER_ARM_TOP + ROTOR_STEP)
    out = Assembly()
    out.parts.append(
        Part(
            "A03",
            "Upper-arm bracket",
            "upper_arm",
            body,
            "6061-T6",
            "cnc",
            notes=(
                f"Three 4.1 mm blind holes, {b.fixed_pin_hole_depth(EL05):g} deep at least, take the fixed drive pins of the "
                "arm yaw output.",
                "The 34 mm boss keeps the bracket off the stationary rim of the actuator face.",
                f"Boss face to the output screws' head seat: {UPPER_ARM_TOP + ROTOR_STEP:.2f} ±{b.STACK_TOLERANCE:g} mm, "
                "a toleranced feature (select JLCCNC's ±0.05 mm CNC tolerance tier and attach A03.pdf): the screws engage "
                "the EL05's 3 mm thread 2.4 mm at nominal.",
                f"Torque the six M4 output screws to {b.EL05_OUTPUT_TORQUE:g} N·m, "
                f"sorted to {a03_output_screw.length}.0 mm or longer.",
            ),
            critical_callouts=(
                (
                    "EL05 flange stack (6x M4)",
                    f"Boss face to M4 screw head seat: {UPPER_ARM_TOP + ROTOR_STEP:.2f} ±{b.STACK_TOLERANCE:.2f} mm "
                    f"(JLCCNC ±{b.STACK_TOLERANCE:.2f} mm CNC tier)",
                    f"6x Ø{b.SCREWS['M4'].clearance:.2f} on PCD {EL05.geometry.output_bolts.pcd:.2f} mm",
                ),
                (
                    "Fixed drive-pin holes (3x)",
                    f"Ø4.10 mm blind, depth >= {b.fixed_pin_hole_depth(EL05):.2f} mm from boss face",
                    f"PCD {EL05.geometry.output_pins.pcd:.2f} mm",
                ),
            ),
            tolerance_tier=f"±{b.STACK_TOLERANCE:.2f} mm",
        )
    )
    out.components.append(actuator_component("RS00 elbow", "upper_arm", RS00, F_ELBOW, group="arm_actuators"))
    out.fasteners += [
        Fastener(
            a03_output_screw,
            6,
            "A03 to arm yaw output",
            torque_nm=b.EL05_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS00, ELBOW_PLATE),
            6,
            "A03 to elbow housing",
            torque_nm=b.RS00_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


def forearm() -> Assembly:
    """A05: one bent sheet from the elbow output down to a shelf that the wrist roll actuator hangs from."""
    leg_y1 = FOREARM_Y0 + FOREARM_SHEET
    shelf_z1 = WRIST_SHELF_Z0 + FOREARM_SHEET
    drop = b.union(
        [
            b.hull_xz([(0.0, 0.0, 19.0), (0.0, WRIST_SHELF_Z0 + 40.0, 25.0)], FOREARM_Y0, leg_y1),
            b.box((-25.0, FOREARM_Y0, WRIST_SHELF_Z0), (25.0, leg_y1, WRIST_SHELF_Z0 + 40.0)),
        ]
    )
    shelf = b.union(
        [
            b.hull_xy([(0.0, 0.0, 25.0)], WRIST_SHELF_Z0, shelf_z1),
            b.box((-25.0, 0.0, WRIST_SHELF_Z0), (25.0, leg_y1, shelf_z1)),
        ]
    )
    head_z = leg_y1 - ELBOW_MOUNT_Y
    body = b.cut(
        b.union([drop, shelf]),
        [
            *b.output_cutters(RS00, F_ELBOW_OUT, head_z, pins=False),
            *b.rear_mount_cutters(EL05, F_WRIST, FOREARM_SHEET, cone=FOREARM_CONE),
            b.through_hole((0.0, 0.0, WRIST_SHELF_Z0), (0.0, 0.0, 1.0), 14.0, reach=6.0),
            *b.window_grid(
                (-12.0, FOREARM_Y0 - 1, WRIST_SHELF_Z0 + 22.0),
                (12.0, leg_y1 + 1, -34.0),
                "y",
                1,
                2,
                10.0,
                radius=6.0,
            ),
        ],
    )
    adapter = b.output_adapter(RS00, F_ELBOW_OUT, FOREARM_Y0 - ELBOW_MOUNT_Y, locate=True)
    out = Assembly()
    out.parts += [
        Part(
            "A05",
            "Forearm",
            "forearm",
            body,
            "5052-H32",
            "sheet",
            prototype="PETG print",
            notes=(
                "0.125 in sheet, one 90 degree bend.",
                "Fit the wrist roll actuator to the shelf with four flat head screws from above.",
            ),
            sheet=SheetSpec(
                FOREARM_SHEET,
                (
                    SheetFace((0.0, FOREARM_Y0 + FOREARM_SHEET / 2, 0.0), (0.0, 1.0, 0.0)),
                    SheetFace((0.0, 0.0, WRIST_SHELF_Z0 + FOREARM_SHEET / 2), (0.0, 0.0, 1.0), parent=0),
                ),
            ),
        ),
        Part(
            "A11",
            "Output adapter, RS00",
            "forearm",
            adapter,
            "6061-T6",
            "cnc",
            notes=("Elbow output to A05.",),
            dowel_fit=(RS00.geometry.output_pins.diameter,),
        ),
    ]
    out.components.append(
        actuator_component(
            "EL05 wrist roll", "forearm", EL05, F_WRIST, group="arm_actuators", rear_mounted=True
        )
    )
    a11_thickness = FOREARM_Y0 - ELBOW_MOUNT_Y - RS00.geometry.output_height
    out.fasteners += [
        Fastener(
            b.output_screw(RS00, head_z - RS00.geometry.output_height, stack_tol=ELBOW_STACK_TOL),
            6,
            "A05 to elbow output",
            torque_nm=b.RS00_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.dowel(RS00, a11_thickness, capped=True, cap_tol=b.iso_2768_m_tol(a11_thickness)),
            2,
            "A11 adapter to elbow output, stopping inside A11: round hole and slot, the third hole free",
            torque_nm="n/a",
            threadlocker="Loctite 603",
        ),
        Fastener(
            b.rear_screw(EL05, FOREARM_SHEET, cone=FOREARM_CONE, plate_tol=FOREARM_SHEET_TOL),
            4,
            "A05 shelf to wrist roll actuator",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out


GRIPPER_CLOCK = math.radians(15.0)
"""The gripper's orientation on the wrist, kept fixed so jaw faces stay aligned with skills/kinematics.py; WRIST_CLOCK
clocks the EL05 output 15 deg off the M3 pattern instead (Audit 2026-12-07, tk1-spec-cad-2)."""
_C, _S = math.cos(GRIPPER_CLOCK), math.sin(GRIPPER_CLOCK)
GRIPPER_BASE = np.array(
    [
        [_C, _S, 0.0, 0.0],
        [_S, -_C, 0.0, 0.0],
        [0.0, 0.0, -1.0, -GRIPPER_ADAPTER - 0.1],
        [0.0, 0.0, 0.0, 1.0],
    ]
) @ np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.22], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
"""SO-101 gripper body, turned to hang below the wrist with its servo-horn seat centred on the adapter."""
GRIPPER_DISC_DIA = 33.6
"""Outer diameter of A07: leaves 1.80 mm solid wall outside the 6.0 mm M4 counterbores on the 24 mm BCD."""
GRIPPER_BOSS_DIA = 19.4
"""Central boss diameter that drops into the SO-101 gripper's 20.0 mm x 1.0 mm horn recess (0.3 mm radial clearance)."""
GRIPPER_BOSS_H = 1.0
"""Central boss height below GRIPPER_ADAPTER: closes the 1.05 mm air gap to the SO-101 horn floor to 0.05 mm."""
GRIPPER_BORE_DIA = 6.0
"""Counterbore diameter for small-head (5.5 mm OD) M4 socket cap screws, leaving 1.02 mm metal wall to the M3 threads."""
GRIPPER_HEAD_DIA = 5.5
"""Head OD of small-head alloy-steel M4 socket cap screws (length derived in hand() from GRIPPER_ADAPTER - GRIPPER_BORE):
NBK SNS-M4-<L>-SD (SCM435, Class 12.9, dk=5.5 mm, k=4.0 mm) or Misumi CSHSM4-<L> (dk=5.5 mm, k=4.0 mm) / CSHSMT4-<L>
(dk=5.5 mm, k=2.8 mm, heat-treated alloy steel 33-43 HRC, no formal ISO 898-1 class stamp). 0.35 N·m EL05 assembly
torque gives ~625 N preload at K_STRIP=0.14 / 438 N at K_CLAMP=0.20 (Audit 2026-12-07, NEON-2, OPUS-3, CARBON-2, NEON-6, OPUS-R3-8, OPUS-R10-2)."""
GRIPPER_CLEARANCE_DIA = 4.2
"""ISO 273 fine close-fit M4 clearance hole on CNC-machined A07 (located by EL05's three fixed drive pins), giving a
0.65 mm radial bearing lip (9.90 mm^2 area) under 5.5 mm small-head M4 screws (Audit 2026-12-07, NEON-2, OPUS-R3-8)."""
SO101_FLANGE = 3.0
"""Thickness of the SO-101 gripper's printed horn-mount flange, from its screw seat to the recess floor."""
GRIPPER_THREAD = 6.0


def hand() -> Assembly:
    """A07 adapter disc plus the stock SO-101 follower gripper."""
    axis = F_WRIST_OUT[:3, 2]
    boss_face_z = -(GRIPPER_ADAPTER + GRIPPER_BOSS_H)
    disc = b.union(
        [
            b.cylinder((0.0, 0.0, 0.0), (0.0, 0.0, -GRIPPER_ADAPTER), GRIPPER_DISC_DIA),
            b.cylinder((0.0, 0.0, -GRIPPER_ADAPTER + 0.1), (0.0, 0.0, boss_face_z), GRIPPER_BOSS_DIA),
        ]
    )
    cutters = b.output_cutters(
        EL05,
        F_WRIST_OUT,
        GRIPPER_ADAPTER + GRIPPER_BOSS_H,
        counterbore=True,
        bore_depth=GRIPPER_BORE + GRIPPER_BOSS_H,
        bore_dia=GRIPPER_BORE_DIA,
        clearance_dia=GRIPPER_CLEARANCE_DIA,
    )
    for sx in (-HORN_SQUARE, HORN_SQUARE):
        for sy in (-HORN_SQUARE, HORN_SQUARE):
            xy = GRIPPER_BASE[:3, :3] @ np.array([sx, sy - 0.22, 0.0]) + GRIPPER_BASE[:3, 3]
            point = np.array([float(xy[0]), float(xy[1]), boss_face_z])
            cutters.append(b.tapped_hole(point, -axis, "M3", GRIPPER_THREAD))
    stack = GRIPPER_ADAPTER - GRIPPER_BORE
    a07_screw = b.output_screw(EL05, stack, counterbore=True, head_dia=GRIPPER_HEAD_DIA)
    a07_len = a07_screw.length

    out = Assembly()
    out.parts.append(
        Part(
            "A07",
            "Gripper adapter",
            "hand",
            b.cut(disc, cutters),
            "6061-T6",
            "cnc",
            notes=(
                "Wrist roll output to the SO-101 gripper body.",
                f"Gripper side: {GRIPPER_BOSS_DIA:g} mm x {GRIPPER_BOSS_H:g} mm central boss seats in the SO-101 horn "
                f"recess; four M3 tapped holes {GRIPPER_THREAD:g} deep on a 9.9 mm square (STS3215 horn pattern, "
                "clocked 15 deg off the M4 holes).",
                f"Drill the six M4 holes {GRIPPER_CLEARANCE_DIA:g} mm close-fit clearance (0.3 mm x 45 deg edge break "
                f"at the counterbore floor to clear the screw underhead fillet) and counterbore {GRIPPER_BORE_DIA:g} mm "
                f"diameter for {GRIPPER_HEAD_DIA:g} mm small-head alloy-steel socket cap screws (NBK SNS-M4-{a07_len}-SD "
                f"Class 12.9, or Misumi CSHSM4-{a07_len} / CSHSMT4-{a07_len} heat-treated alloy steel 33-43 HRC), "
                "keeping >=1.0 mm wall to the M3 threads.",
                f"Actuator side: three 4.1 mm blind holes, {b.fixed_pin_hole_depth(EL05):g} deep at least, for the fixed "
                "drive pins.",
                f"Counterbore floor to the actuator face: {GRIPPER_ADAPTER - GRIPPER_BORE:.2f} ±{b.STACK_TOLERANCE:g} mm, "
                "a toleranced feature (select JLCCNC's ±0.05 mm CNC tolerance tier and attach A07.pdf): the screws engage "
                "the EL05's 3 mm thread 2.4 mm at nominal.",
                f"Torque the six M4 output screws to {b.EL05_OUTPUT_TORQUE:g} N·m, "
                f"sorted to {a07_len}.0 mm or longer.",
            ),
            critical_callouts=(
                (
                    "Counterbore floor web (6x M4)",
                    f"Counterbore seat to actuator rear face: {GRIPPER_ADAPTER - GRIPPER_BORE:.2f} "
                    f"±{b.STACK_TOLERANCE:.2f} mm (JLCCNC ±{b.STACK_TOLERANCE:.2f} mm CNC tier); 0.3 x 45° floor edge break",
                    f"6x Ø{GRIPPER_CLEARANCE_DIA:.2f} / Ø{GRIPPER_BORE_DIA:.2f} c'bore on PCD {EL05.geometry.output_bolts.pcd:.2f} mm",
                ),
                (
                    "Gripper mount threads (4x)",
                    f"M3 (0.5 mm pitch) tapped {GRIPPER_THREAD:.1f} mm deep from boss face",
                    f"4x on {2 * HORN_SQUARE:.1f} mm square (clocked 15° off M4)",
                ),
                (
                    "Fixed drive-pin holes (3x)",
                    f"Ø4.10 mm blind, depth >= {b.fixed_pin_hole_depth(EL05):.2f} mm from actuator face",
                    f"PCD {EL05.geometry.output_pins.pcd:.2f} mm",
                ),
            ),
            tolerance_tier=f"±{b.STACK_TOLERANCE:.2f} mm",
        )
    )
    gripper = placed_model(
        "SO-101 gripper body",
        "SO-101 follower gripper body with STS3215, printed",
        "hand",
        "Wrist_Roll_Follower_SO101.step",
        GRIPPER_BASE,
        0.115,
        "grippers",
    )
    # Carve a 19.6 mm (GRIPPER_BOSS_DIA + 0.2) pocket inside the SO-101's 20.0 mm x 1.0 mm circular horn recess
    # (0.000 mm^3 overlap with Wrist_Roll_Follower_SO101.step) so A07's seated boss does not falsely trigger cad.check's
    # envelope clash.
    recess = b.cylinder((0.0, 0.0, boss_face_z), (0.0, 0.0, -GRIPPER_ADAPTER + 0.5), GRIPPER_BOSS_DIA + 0.2)
    out.components.append(replace(gripper, envelope=gripper.envelope.cut(recess)))
    out.fasteners += [
        Fastener(
            a07_screw,
            6,
            "A07 to wrist roll output",
            torque_nm=b.EL05_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.socket_head("M3", SO101_FLANGE, b.full_thread("M3", GRIPPER_THREAD)),
            4,
            "SO-101 gripper body to A07",
            torque_nm="snug",
            threadlocker="none",
        ),
    ]
    return out


JAW = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""SO-101 moving jaw: its horn axis onto the finger joint axis, its tip pointing down."""


def finger() -> Assembly:
    out = Assembly()
    out.components.append(
        placed_model(
            "SO-101 moving jaw",
            "SO-101 moving jaw, printed",
            "finger",
            "Moving_Jaw_SO101.step",
            JAW,
            0.02,
            "grippers",
            skip_clash=True,
        )
    )
    return out


def build() -> Assembly:
    out = Assembly()
    for section in (shoulder_pitch_link, shoulder_roll_link, upper_arm, forearm, hand, finger):
        out.extend(section())
    return out
