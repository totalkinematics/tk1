"""The base link: pelvis plate, torso chassis, and everything that rides inside it.

The chassis is sheet metal. Two side pans carry the shoulder actuators, the pelvis plate carries the
hip yaw actuators, and three trays tie the pans together and hold the battery, power electronics and
computer. The front stays open so every tray slides out forward. Actuators bolt to 5 mm aluminum:
the pelvis plate itself, and a doubler ring behind each shoulder.
"""

from __future__ import annotations

import numpy as np

from cad import leg, waist
from cad.lib import build as b
from cad.lib.fastener_mass import HEX
from cad.lib.hardware import actuator_component
from cad.lib.part import Assembly, Component, Fastener, Part
from cad.lib.sheet import SheetFace, SheetSpec, flat_plate
from spec.actuators import RS02
from spec.robot import DIMENSIONS as D

MM = 1000.0
HIP_Y = D.hip_spacing * MM / 2.0
SHOULDER_Z = D.hip_to_shoulder * MM
SHOULDER_Y = D.shoulder_width * MM / 2.0

LEGS_ORDER = 4
"""P02 is the legs module's top plate, modelled here but bought with the legs in order 4 (tools.bom.part_order); its
screws and clinch nuts are bought with it (R3-ST-13). tests/test_stale_text.py holds every fastener to its part."""
PELVIS_Z0 = leg.PELVIS_PLATE_Z
PELVIS_Z1 = leg.YAW_MOUNT_Z
HALF_DEPTH = 52.0
SHEET = waist.TAB
"""T01, the side pans: 0.125 in 5052. The shoulder flat heads seat in it and the waist tabs carry the legs."""
TOP_SHEET = 0.080 * 25.4
"""T02, the flat top plate: its own thickness, so a change to the side pans does not drag it along (SR2-5)."""
WEB_IN = 123.0
WEB_OUT = WEB_IN + SHEET
DOUBLER = 0.187 * 25.4
"""0.187 in (4.75 mm) 6061-T6, which SendCutSend stocks, so T03 goes in the same cart as T01 (R3-ST-12). It was 0.190 in
from Xometry, the only order-2 part that needed a second laser vendor, for 0.08 mm."""
SHOULDER_MOUNT_Y = WEB_IN - DOUBLER
TOP_Z = 430.0
TRAY_SHEET = 0.080 * 25.4
BACK_PANEL = 1.0
"""T06, 0.040 in sheet, modelled at 1.0 mm."""
TRAY_HALF_DEPTH = 48.0
TRAY_FLANGE = 22.0
TRAY_Z = {"battery": 133.0, "power": 195.0, "compute": 255.0}
TAB_HALF_WIDTH = 5.5
"""Half the width of a side pan's waist tab, along x."""
TRAY_SCREW_X = (-30.0, 30.0)
FILLET_CLEARANCE = 0.5
"""mm between a tray's notched rear corner and T01's rear bend fillet, whose inside radius is SendCutSend's 3.2 mm
on 0.125 in sheet (R3-ST-2). tests/test_bend_rule.py keeps every item out of every bend's fillet."""
TRAY_SCREW_RISE = 12.0
TAB_HOLES = tuple((x, y) for x, y in waist.SCREWS if y > 0)
"""Tab screw positions on the left side pan; the right mirrors them."""
IMU_CARRIER = (-36.0, -116.0, 36.0, -86.0)
"""x0, y0, x1, y1 of T07, the printed IMU carrier on P04's free -y end, outside the packs (which end at y -78.5) and
the pack fuse at the +y end (R3-SN-4)."""
IMU_CARRIER_T = 8.0
IMU_CARRIER_Z0 = TRAY_Z["battery"] + TRAY_SHEET
IMU_CARRIER_TOP = IMU_CARRIER_Z0 + IMU_CARRIER_T
IMU_CARRIER_SCREWS = ((-30.0, -109.0), (30.0, -109.0))
"""T07's two M3 screws, from above into clinch nuts in P04: a key reaches them with both packs in."""
IMU_NUT_SKU = "PEM S-M3-1"
IMU_NUT = f"{IMU_NUT_SKU} self-clinching nut, installed by SendCutSend"
IMU_NUT_HOLE = 0.166 * 25.4
"""The hole a PEM S-M3-1 is pressed into, mm."""
PEM_SM3_1_BELOW = 1.50
"""mm the PEM S-M3-1 nut barrel projects below the clinched sheet (PEM S-M3-1 datasheet barrel projection
T = 1.50 +- 0.25 mm, Audit 2026-12-07, tk1-spec-cad-16, W4-IMPR-3)."""
PEM_SM3_1_TOL = 0.25
"""PEM S-M3-1 datasheet barrel tolerance (+-0.25 mm on T = 1.50 mm)."""
ADAFRUIT_4754 = {
    "outline": (25.4, 22.86),
    "holes": ((2.54, 2.54), (22.86, 2.54), (2.54, 20.32), (22.86, 20.32)),
    "hole": 2.5,
}
"""Adafruit 4754 BNO085 breakout, mm from the board's corner: its outline, its four plated mounting holes and their
diameter (M2.5, not M3: round 1 FS-04). Read from Adafruit's own board file, Adafruit_BNO08x.brd in
github.com/adafruit/Adafruit-BNO085-PCB, by the Fable R4 sensing review (R4-SN-1): 1.0 x 0.9 in, holes 20.32 x
17.78 mm apart. The carrier was first drawn for a 1.0 x 0.8 in board, which no file gave. Its two header rows lie on
the hole lines, 3.81 mm from each hole. tests/test_imu_bridge.py holds the carrier to these numbers, and C3b measures
the board itself before order 2's print."""
IMU_BOARD = (*ADAFRUIT_4754["outline"], 1.6)
"""Length along x, width, board thickness, mm."""
IMU_BOARD_CENTRE = (-12.0, -100.0)
IMU_SITE_MM = (IMU_BOARD_CENTRE[0], IMU_BOARD_CENTRE[1], IMU_CARRIER_TOP + IMU_BOARD[2] / 2.0)
"""BNO085 board centre in the base frame, mm: single CAD source of truth for spec.robot.IMU_POS (tk1-spec-cad-18)."""
IMU_BOARD_HOLE = ADAFRUIT_4754["hole"]
IMU_BOARD_HOLES = tuple(
    (IMU_BOARD_CENTRE[0] + x - IMU_BOARD[0] / 2, IMU_BOARD_CENTRE[1] + y - IMU_BOARD[1] / 2)
    for x, y in ADAFRUIT_4754["holes"]
)
IMU_POCKET = 4.0
"""Depth of the pocket under the face-down board: its parts and STEMMA sockets stand in it, its holes on bosses."""
IMU_BOSS = 5.5
"""Boss diameter, mm: 1.7 mm of wall around the pilot. Its edge is 1.06 mm from the centre of the nearest header pin,
so a boss cannot be much wider."""
IMU_PILOT = 6.5
"""Depth of the printed pilot hole in each boss, mm, at the M2.5 tap drill: the screw cuts its own thread in the PETG
and 1.5 mm of floor stays under it. A 3.5 mm heat-set insert left a 1.15 mm wall in a boss that cannot grow past the
header rows (R4-SN-1, R4-ST-8)."""
BRIDGE = (22.5, 18.0, 4.5)
"""ESP32-C3 SuperMini with its USB-C socket, mm: length along x, width, height."""
BRIDGE_CENTRE = (14.0, -100.0)
"""ESP32-C3 SuperMini pocket centre in T07: shifted 1.0 mm toward -x so the right M3 DIN 125 washer at (30, -109) keeps
1.05 mm solid land outside the pocket while preserving 1.55 mm wall to the BNO085 pocket (W4-MINOR-3)."""
BRIDGE_POCKET = 5.0
FUSE_BLOCK = (73.7, 24.6, 41.9)
"""Littelfuse LFT300601C, the Class T block for the JLLN050 pack fuse, mm: length lug to lug, width, height. From the
300 V 60 A one-pole drawing in Littelfuse's LF series Class T fuse block datasheet (rev. 010821, p. 3). Its ordering
table marks the 30 and 60 A blocks DIN rail mount, and that is how this one is held: the drawing gives its two 4.5 mm
bolt holes but not the height of their seat, so no screw through them can be computed."""
FUSE_BLOCK_TAB = 4.5
"""The rail release tab stands this far past one end, at the base (same drawing). It lies inside FUSE_LEAD."""
FUSE_BLOCK_MASS = 0.068
"""kg. Littelfuse publishes no weight; this is Steiner Electric's gross weight per pack, 0.15 lb, so an upper bound.
Weigh the block on arrival (tools/mass_table.csv)."""
FUSE_MASS = 0.009
"""kg, one JLLN050: 0.32 oz on Witonics' listing, not a Littelfuse figure. Weigh it on arrival."""
FUSE_LEAD = 13.0
"""mm kept free past each lug for a 12 AWG lead to leave along the block and turn: about three times the lead's
diameter. An allowance of this design, not a vendor figure; cad.check keeps everything out of it."""
DIN_RAIL = (35.0, 7.5, 1.0)
"""TS35/7.5 top-hat rail, mm: width, depth, sheet thickness. Phoenix Contact NS 35/7,5 PERF (0801733) data sheet and
its dimensional drawing: steel, EN 60715."""
DIN_SLOT = (6.2, 15.0)
"""The rail's slots, mm: width and length along the rail (same data sheet)."""
DIN_SLOT_PITCH = 25.0
DIN_RAIL_KG_PER_M = 0.33
"""660 g for the 2 m piece (same data sheet)."""
END_CLAMP = (5.15, 48.6, 35.3)
"""Phoenix Contact CLIPFIX 35-5 (3022276) end clamp, mm: width along the rail, length across it, height off the
rail's mounting face. From Phoenix Contact's catalog data as a search of 2026-11-19 quoted it; its page refused a fetch."""
END_CLAMP_MASS = 0.00465
"""kg each (same source)."""
FUSE_CENTRE = (1.5, 100.0)
"""x, y of the block on P04's +y end, its length along x: its lugs then keep FUSE_LEAD from the side pans' rear flange
(x -48.8) and from the open front (x 52), and it stands 9 mm outside the packs, which end at y 78.5."""
FUSE_RAIL_LENGTH = float(np.ceil(FUSE_BLOCK[1] + 2 * END_CLAMP[0]))
"""mm of rail along y: the block's width between two end clamps. Cut from the servo feed's 100 mm piece centred on one
15 mm slot (extending across both flanking 10 mm solid webs), and drill two 4.5 mm holes 25 mm apart through the centres
of those two solid webs so both M4 screws seat in closed 360-degree steel holes (W4-MAJOR-2, Deep-W2 CRIT-3)."""
FUSE_RAIL_SCREWS = tuple((FUSE_CENTRE[0], FUSE_CENTRE[1] + side * DIN_SLOT_PITCH / 2) for side in (-1.0, 1.0))
"""Two M4 screws on washers, 25 mm apart through the two 4.5 mm drilled web holes in the 35 mm rail piece, into clinch
nuts in P04."""
STANDOFF = 6.0
"""Length of the unthreaded M3 nylon spacers under every bare board, mm (the spec in build()'s fastener list)."""
PERFBOARD = (70.0, 50.0, 1.6)
"""A 50 x 70 mm perfboard on a 2.54 mm grid, mm: the carrier under the servo converter and under the stop delay relay.
Its four M3 holes are drilled by hand, so no cut sheet depends on a bought board's hole pattern."""
PERFBOARD_MASS = 0.009
"""kg, estimate: 5.6 cm3 of 1.6 mm FR4 less its holes. Weigh one on arrival (tools/mass_table.csv)."""
SERVO_PSU = (50.8, 25.4, 10.5)
"""Mean Well RSDW60G-12, mm: length, width, height off the board. RSDW60/RDDW60 datasheet of 2024-04-30, p. 3 and 5:
a potted metal case on six 1 mm pins on a 2.54 mm grid, +Vin, -Vin and remote at one end and +Vout, -Vout and trim
45.72 mm away at the other, so it solders straight into the perfboard."""
SERVO_PSU_MASS = 0.0376
"""kg, the same datasheet's packing line for the F and G models."""
TERMINAL_BLOCK_MASS = 0.003
"""kg, estimate, one 2-way 5.08 mm screw terminal block; the carrier has one at each end of the converter."""
SERVO_PSU_HOLES = (60.96, 40.64)
"""Pitch of the carrier's four M3 holes along y and z, mm: 24 and 16 grid steps, so each is a grid hole opened to
3.2 mm, outside the converter's pins and its terminal blocks."""
SERVO_PSU_CENTRE = (40.5, 226.0)
"""y, z of the carrier on T06's inner face in the power bay, behind the CAN hub: T04's floor is at z 197 and T05's
underside at 255, the power board ends at y -5 and the PC supply starts at y 84. Board, converter and standoffs
stand 18.1 mm off the panel, 5.9 mm short of the CAN hub. Free air on both faces; the datasheet allows full load to
45 C ambient in natural convection, and the servo bus averages far under its 5 A."""
STOP_RELAY = (65.0, 35.0, 19.0)
"""FRM01 timer relay module, mm: length, width, height with its relay. ESTIMATE from sellers' listings, not read on a
page and not a vendor drawing. No cut part depends on it: the module stands on a perfboard carrier, and the carrier
takes the left pan's four spare M3 holes (RESISTOR_HOLES, which the right pan uses for the dump resistor). Measure the
module when order 1 delivers it and drill the carrier to suit (docs/build.md, section 6)."""
STOP_RELAY_DROP = -2.0
"""mm from the middle of the pan's four holes to the middle of the carrier, and the module sits at the carrier's lower
edge: its top is then 1.3 mm under the left shoulder plug's keep-out (z 315.8) and its foot 2.5 mm over the USB hub."""
STOP_RELAY_MASS = 0.025
"""kg, estimate. Weigh it at C1 (tools/mass_table.csv)."""
BRICK = (46.0, 27.0)
"""The most the 12 V to 5 V converter and the phone's 12 V to USB-C PD module may measure along x and y, mm: purchase
limits stated on their BOM lines. They lie on T05 against the mini PC's -y side, one under each of the PC's straps."""
BRICK_Y = (-85.5, -58.5)
BRICK_STRAP_Y = -89.0
"""y of the PC's two strap slots on that side: outside the converters, so each strap runs from the PC's top edge over
a converter's outer edge and down, and holds it against the tray and the PC."""
SPEAKERPHONE = (100.0, 100.0, 35.0)
"""The most the USB speakerphone may measure, mm, and it lies on the mini PC under the PC's two straps. A purchase
limit stated on its BOM line, not a part's drawing: none is chosen yet."""
SPEAKERPHONE_MASS = 0.150
"""kg, the most it may weigh (same BOM line)."""
RESISTOR_LENGTH = 65.2
"""Arcol HS100 10R J, the pre-charge and regen dump resistor. Its sizes are maxima from the Arcol HS datasheet, p. 2.
E, the body and flange length, along x."""
RESISTOR_FLANGE_WIDTH = 47.5
"""A, across both mounting flanges, along z."""
RESISTOR_FIN_WIDTH = 27.3
"""D, across the finned housing."""
RESISTOR_HEIGHT = 24.1
"""C, from the mounting face to the top of the fins."""
RESISTOR_TERMINALS = 88.0
"""B, terminal to terminal."""
RESISTOR_FLANGE = 3.7
"""K, the mounting flange's thickness."""
RESISTOR_PITCH = (35.0, 37.0)
"""F along the length and G across the width, between its four 3.2 mm holes."""
RESISTOR_MASS = 0.115
"""Datasheet p. 2, approximate weight."""
RESISTOR_Z = 306.0
"""Its centre on the right side pan's inner face: above the compute tray's flange and screws (z 277), under the shoulder
doubler (z 335), about 95 mm above the packs. The pan carries its heat to the outside air."""
RESISTOR_HOLES = tuple(
    (x, RESISTOR_Z + z)
    for x in (-RESISTOR_PITCH[0] / 2, RESISTOR_PITCH[0] / 2)
    for z in (-RESISTOR_PITCH[1] / 2, RESISTOR_PITCH[1] / 2)
)
"""(x, z) of its screws in both side pans: the pans are mirrored from one script, and the right one carries it."""
TOP_HOLES = ((-34.0, 113.0), (34.0, 113.0))
"""M4 screws through T02 and the top flange. The lift screw between them clamps the middle. At x 34 the rear one keeps
6 mm from the top rear corner's bend relief, which ends the top flange at x -42.3 (R3-ST-3)."""
TOP_FLANGE_Y = 101.0
"""Free edge of the side pans' top flange: 22 mm wide, so the lift hole can sit clear of the bend."""
LIFT_HOLE = (0.0, 111.0)
"""On the centre-of-mass line (struct S-15): the robot hangs level, within 10 mm of its centre of mass on legs and as
a top module alone. tests/test_hoist_eyes.py checks it. One DIN 582 M8 eye nut per side, on a screw from below
through the T01 top flange and T02 (SR2-4). The harness chains hook here."""
REAR_FLANGE_Y = 103.0
"""A 20 mm flange: SendCutSend needs 12.1 mm on 0.125 in sheet, and its holes 8 mm from the bend (SR2-5)."""
REAR_OPEN_Z = 130.0
"""Where the rear flanges and T06 start (struct S-12). Below it, under the battery tray (z 133), the back stays open:
on legs the hip yaw RS02s close every path from the front, so a 3 mm L-key reaches the rear tab screws from behind.
tests/test_waist_access.py checks the path."""
REAR_HOLE_Y = WEB_IN - 10.0
"""The rear flange's M3 holes, 10 mm in from the web; the back panel's holes match."""
REAR_HOLE_Z = (145.0, 210.0, 275.0, 340.0, 405.0)
NECK_SERVO_HOLES = ((-29.0, 10.25), (-29.0, -10.25), (-8.3, 10.25), (-8.3, -10.25))
"""STS3215 top-face screw holes, relative to its output axis, from the SO-ARM100 servo model."""
PAN_SERVO_SPACER = 4.0
"""Unthreaded 4.0 mm aluminum M2 spacers between T02 underside and the pan servo's real +15.9 mm mounting flanges,
keeping the +17.0 mm raised gearbox cap (2.90 mm gap) and +18.7 mm horn (1.20 mm gap) clear of T02 (NEON-2)."""
NECK_HOLE = 19.8
"""T02 centre bore passing H01's 18.8 mm stepped pan-horn boss with 0.50 mm nominal radial clearance while preserving a
2.14 mm (1.05xT) laser web to the front (-8.3, +-10.25) M2 holes (Audit 2026-12-07, NEON-2, OPUS-R3-3)."""

SHOULDER_CLOCK = 213.9
"""Degrees the LEFT shoulder pitch housing is turned about its axis, from the RS02 model's +X (the side of the rear
cover that carries its socket, round 2's renders) pointing up, toward the front (R3-ST-11). T01 and T03 are cut to the
housing, so any angle is available. At 213.9 the left socket faces rearward and down, away from T02 and the head, and
the nine body screws sit at 20 + 40k degrees from the top: two straddle it at z 414.3 and none is under the lift screw.
tests/test_shoulder_clock.py holds both."""
SHOULDER_CLOCK_RIGHT = 186.1
"""Degrees the RIGHT real right-handed (det=+1) RS02 shoulder pitch housing is turned about its axis (6.1 deg rear of
down): aligns all 9 asymmetric body bolts (first_angle=6.1 deg) and all 6 output bolts / 3 output pins to 0.000 mm with
mirrored T01_R, T03_R, A01_R, and A10_R while keeping the XT30(2+2) plug keep-out clear of T06 and the Arcol HS100 dump
resistor (W4-MAJOR-1)."""


def _shoulder_frame(side: float) -> np.ndarray:
    clock = np.radians(SHOULDER_CLOCK if side > 0 else SHOULDER_CLOCK_RIGHT)
    return b.frame(
        (0.0, side * SHOULDER_MOUNT_Y, SHOULDER_Z),
        (0.0, side, 0.0),
        (float(np.sin(clock)), 0.0, float(np.cos(clock))),
    )


F_SHOULDER = _shoulder_frame(1.0)
F_SHOULDER_RIGHT = _shoulder_frame(-1.0)
SHOULDER_GRIP = DOUBLER + SHEET
SHOULDER_CONE = "M3"
"""SendCutSend's M3 cone (6.0 mm, 1.35 deep) on T01's shoulder screws, cut before bending. The ISO 10642 heads stand up
to 0.36 mm proud on T01's outer face, where nothing seats (R3-ST-4)."""
LIFT_HEAD_BOTTOM = TOP_Z - SHEET - b.WASHER_THICKNESS["M8"] - HEX["M8"][1]
"""Underside of the lift screw's ISO 4017 head, on its DIN 125 washer under the T01 top flange."""
LIFT_HEAD_GAP = 1.0
"""mm nominal axial gap below the M8 lift screw head to T03's top flat (clears ISO 4017 Grade A k_max + ISO 7089 M8
washer tol + T01/T03 tolerances = 0.604 mm for e_max = 15.01 mm hex corners; W4-MINOR-2)."""
T03_FLAT_Z = LIFT_HEAD_BOTTOM - LIFT_HEAD_GAP
"""T03 is cut flat across its top here, so the lift screw's head turns clear of it at any angle (R3-ST-1). The flat
is also under T01's top bend fillet, which starts at TOP_Z - SHEET - radius (R3-ST-2)."""
LIFT_TORQUE = 12.0
"""N·m on each M8 lift screw, from below with a 13 mm socket, the eye nut held (R4-ST-2, R4-BP-9). At a nut factor of
0.2 that is 7.5 kN of preload, more than four times the whole of fixtures.md's 1.6 kN hoist catch on one eye: 52 MPa under the washer and 29 MPa
under the eye nut's 20 mm collar, both far under 5052's 193 MPa yield, and about a third of an 8.8 screw's proof
load."""
FITTED_AFTER_LIFT_SCREWS = ("T03", "RS02 shoulder pitch left", "RS02 shoulder pitch right")
"""The shoulder housing is 0.7 mm under the lift screw's head once fitted, so no socket reaches the screw then. Both
lift screws go in and are torqued from below with a 13 mm socket before these. tests/test_hoist_eyes.py checks the
socket's path against everything fitted earlier."""
PLUG_KEEP_OUT = (30.0, 24.0, 20.0)
"""Radially out from the housing, across, and along the axis from the rear face, mm: an XT30(2+2) plug and the bend
of its leads at the shoulder RS02's socket (round 2, SR2-7). Nothing on the torso may enter it."""


def shoulder_plug_keep_out(side: float = 1.0):
    """A real right-handed shoulder RS02's plug and lead bend at its socket on the model's +X side of the rear cover
    (`side=+1.0` left at 213.9 deg, `side=-1.0` right at 186.1 deg; W4-MAJOR-1)."""
    radial, across, along = PLUG_KEEP_OUT
    r0 = RS02.geometry.body_od / 2
    rear = -RS02.geometry.body_length
    local = b.box((r0, -across / 2, rear), (r0 + radial, across / 2, rear + along))
    return local.moved(b.location(_shoulder_frame(side)))


def _yaw_frame(side: float) -> np.ndarray:
    return b.frame((0.0, side * HIP_Y, PELVIS_Z1), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))


def _box_component(key: str, name: str, lo, hi, mass: float, group: str, sided: bool = False) -> Component:
    return Component(key, name, "base", mass, b.box(lo, hi), sided=sided, group=group)


def _resistor_solid():
    """The HS100 on the right side pan's inner face, fins inward: flange, finned body, and a terminal envelope."""
    y0, half = -WEB_IN, RESISTOR_LENGTH / 2
    flange = b.box(
        (-half, y0, RESISTOR_Z - RESISTOR_FLANGE_WIDTH / 2), (half, y0 + RESISTOR_FLANGE, RESISTOR_Z + RESISTOR_FLANGE_WIDTH / 2)
    )
    fins = b.box(
        (-half, y0, RESISTOR_Z - RESISTOR_FIN_WIDTH / 2), (half, y0 + RESISTOR_HEIGHT, RESISTOR_Z + RESISTOR_FIN_WIDTH / 2)
    )
    # The datasheet gives the terminal span B but not the tabs' size, so the terminals and their wire ends are kept
    # inside a stated envelope: the whole finned cross-section, carried out to B. Nothing else may enter it.
    leads = b.box(
        (-RESISTOR_TERMINALS / 2, y0 + RESISTOR_FLANGE, RESISTOR_Z - RESISTOR_FIN_WIDTH / 2),
        (RESISTOR_TERMINALS / 2, y0 + RESISTOR_HEIGHT, RESISTOR_Z + RESISTOR_FIN_WIDTH / 2),
    )
    return b.union([flange, fins, leads])


def _fuse_solid():
    """The Class T block standing on its rail, and the room each lug's lead needs. The datasheet does not dimension how
    far the block's base sits down over the rail, so it is drawn wholly on top of it: the highest it can stand."""
    length, width, height = FUSE_BLOCK
    (cx, cy), z0 = FUSE_CENTRE, TRAY_Z["battery"] + TRAY_SHEET
    top = z0 + DIN_RAIL[1] + height
    block = b.box((cx - length / 2, cy - width / 2, z0 + DIN_RAIL[1]), (cx + length / 2, cy + width / 2, top))
    leads = [
        b.box((cx + side * length / 2, cy - width / 2, z0), (cx + side * (length / 2 + FUSE_LEAD), cy + width / 2, top))
        for side in (-1.0, 1.0)
    ]
    return b.union([block, *leads])


def _fuse_rail_solid():
    """The rail piece along y on P04, and an end clamp against each side of the block."""
    (cx, cy), z0 = FUSE_CENTRE, TRAY_Z["battery"] + TRAY_SHEET
    width, depth, _ = DIN_RAIL
    clamp, across, tall = END_CLAMP
    rail = b.box((cx - width / 2, cy - FUSE_RAIL_LENGTH / 2, z0), (cx + width / 2, cy + FUSE_RAIL_LENGTH / 2, z0 + depth))
    clamps = []
    for side in (-1.0, 1.0):
        y0, y1 = sorted((cy + side * FUSE_BLOCK[1] / 2, cy + side * (FUSE_BLOCK[1] / 2 + clamp)))
        clamps.append(b.box((cx - across / 2, y0, z0 + depth), (cx + across / 2, y1, z0 + tall)))
    return b.union([rail, *clamps])


def _panel_board(centre: tuple[float, float], parts: list[tuple[float, float, float]], x0: float = -HALF_DEPTH):
    """A perfboard on STANDOFF standoffs on a panel normal to x, its length along y, with what stands on it: each of
    `parts` is (length along y, height along z, how far it stands off the board), centred on the board."""
    (cy, cz), (length, width, thick) = centre, PERFBOARD
    face = x0 + STANDOFF
    solids = [b.box((face, cy - length / 2, cz - width / 2), (face + thick, cy + length / 2, cz + width / 2))]
    for along, across, tall in parts:
        solids.append(b.box((face + thick, cy - along / 2, cz - across / 2), (face + thick + tall, cy + along / 2, cz + across / 2)))
    return b.union(solids)


def _stop_relay_solid():
    """The carrier board on the left pan's spare holes, and the relay module on its own standoffs inward of it."""
    length, width, thick = PERFBOARD
    face = WEB_IN - STANDOFF
    module_face = face - thick - STANDOFF
    along, across, tall = STOP_RELAY
    z0 = RESISTOR_Z + STOP_RELAY_DROP - width / 2
    return b.union(
        [
            b.box((-length / 2, face - thick, z0), (length / 2, face, z0 + width)),
            b.box((-along / 2, module_face - tall, z0 + 0.5), (along / 2, module_face, z0 + 0.5 + across)),
        ]
    )


def servo_psu_holes() -> tuple[tuple[float, float], ...]:
    """(y, z) of the servo converter carrier's four M3 standoffs on T06."""
    (cy, cz), (dy, dz) = SERVO_PSU_CENTRE, SERVO_PSU_HOLES
    return tuple((cy + sy * dy / 2, cz + sz * dz / 2) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0))


def pelvis_plate() -> Part:
    plate = b.rounded_box((-HALF_DEPTH, -WEB_OUT, PELVIS_Z0), (HALF_DEPTH, WEB_OUT, PELVIS_Z1), "z", 8.0)
    cutters = []
    for side in (1.0, -1.0):
        cutters += b.body_mount_cutters(RS02, _yaw_frame(side), PELVIS_Z1 - PELVIS_Z0)
        cutters.append(b.through_hole((-38.0, side * 28.0, PELVIS_Z0), (0.0, 0.0, 1.0), 18.0, reach=10.0))
        zero = (leg.YAW_ZERO_XY[0], side * (HIP_Y + leg.YAW_ZERO_XY[1]), PELVIS_Z0)
        cutters.append(b.through_hole(zero, (0.0, 0.0, 1.0), leg.ZERO_PIN, reach=10.0))
    cutters += waist.screw_holes(PELVIS_Z1, PELVIS_Z1 - PELVIS_Z0)
    cutters.append(b.rounded_box((14.0, -30.0, PELVIS_Z0 - 1), (44.0, 30.0, PELVIS_Z1 + 1), "z", 6.0))
    cutters.append(b.rounded_box((-44.0, -12.0, PELVIS_Z0 - 1), (-18.0, 12.0, PELVIS_Z1 + 1), "z", 6.0))
    return Part(
        "P02",
        "Pelvis plate",
        "base",
        b.cut(plate, cutters),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        sided=False,
        notes=(
            "The legs module's top plate: its top face is the waist, where the torso bolts on.",
            "Both hip yaw housings bolt to this plate from below.",
            f"Four {waist.NUT_SKU} clinch nuts, pressed in from below, take the torso's tab screws:"
            " by the vendor if it offers hardware insertion, otherwise in a bench vise.",
            "Two 18 mm holes pass the leg harnesses.",
            "Two 4 H7 holes are the hip yaw zero-pin holes.",
        ),
        reamed=(4.0,),
        sheet=flat_plate((0.0, 0.0, (PELVIS_Z0 + PELVIS_Z1) / 2), (0.0, 0.0, 1.0), PELVIS_Z1 - PELVIS_Z0),
    )


SIDE_PAN_SHEET = SheetSpec(
    SHEET,
    (
        SheetFace((0.0, WEB_IN + SHEET / 2, 0.0), (0.0, 1.0, 0.0)),
        SheetFace((0.0, 0.0, PELVIS_Z1 + SHEET / 2), (0.0, 0.0, 1.0), parent=0),
        SheetFace((0.0, 0.0, TOP_Z - SHEET / 2), (0.0, 0.0, 1.0), parent=0),
        SheetFace((-HALF_DEPTH + SHEET / 2, 0.0, 0.0), (1.0, 0.0, 0.0), parent=0),
    ),
)


def _side_pan_reliefs() -> list:
    """Bend reliefs cut into the folded side pan, so its flat pattern has SendCutSend's full depth beside every bend
    end (R3-ST-3): the web's lower edge beside and between the tabs, a notch beside the rear flange's lower end, and the
    top rear corner, where the top and rear bends meet. tests/test_bend_rule.py measures them on the flat pattern."""
    spec = SIDE_PAN_SHEET
    reach = spec.relief_cut
    y0, y1 = WEB_IN - 1.0, WEB_OUT + 1.0
    tab_z = PELVIS_Z1 + SHEET / 2 + reach
    rear_x = -HALF_DEPTH + SHEET / 2 + reach
    corner_z = TOP_Z - SHEET / 2 - reach
    edges = sorted(e for x, _ in TAB_HOLES for e in (x - TAB_HALF_WIDTH, x + TAB_HALF_WIDTH))
    stops = [-HALF_DEPTH - 1.0, *edges, HALF_DEPTH + 1.0]
    out = [b.box((stops[i], y0, PELVIS_Z1 - 1.0), (stops[i + 1], y1, tab_z)) for i in range(0, len(stops), 2)]
    out.append(b.box((-HALF_DEPTH - 1.0, y0, REAR_OPEN_Z - SHEET), (rear_x, y1, REAR_OPEN_Z)))
    out.append(b.box((-HALF_DEPTH - 1.0, TOP_FLANGE_Y - 1.0, corner_z), (rear_x, y1, TOP_Z + 1.0)))
    return out


def side_pan() -> Part:
    web = b.box((-HALF_DEPTH, WEB_IN, PELVIS_Z1), (HALF_DEPTH, WEB_OUT, TOP_Z))
    tabs = [
        b.box((x - TAB_HALF_WIDTH, 103.0, PELVIS_Z1), (x + TAB_HALF_WIDTH, WEB_IN, PELVIS_Z1 + SHEET))
        for x, _ in TAB_HOLES
    ]
    top = b.box((-HALF_DEPTH, TOP_FLANGE_Y, TOP_Z - SHEET), (HALF_DEPTH, WEB_IN, TOP_Z))
    rear = b.box((-HALF_DEPTH, REAR_FLANGE_Y, REAR_OPEN_Z), (-HALF_DEPTH + SHEET, WEB_IN, TOP_Z - SHEET - 2.0))
    body = b.union([web, top, rear, *tabs])
    cutters = b.body_mount_cutters(RS02, F_SHOULDER, SHOULDER_GRIP, cone=SHOULDER_CONE)
    cutters += _side_pan_reliefs()
    for x, y in TAB_HOLES:
        cutters.append(
            b.through_hole((x, y, PELVIS_Z1), (0.0, 0.0, 1.0), b.SCREWS["M4"].clearance, reach=5.0)
        )
    for x, y in TOP_HOLES:
        cutters.append(b.through_hole((x, y, TOP_Z), (0.0, 0.0, 1.0), b.SCREWS["M4"].clearance, reach=5.0))
    cutters.append(b.through_hole((LIFT_HOLE[0], LIFT_HOLE[1], TOP_Z), (0.0, 0.0, 1.0), 8.4, reach=5.0))
    for z0 in TRAY_Z.values():
        for x in TRAY_SCREW_X:
            centre = np.array([x, WEB_IN, z0 + TRAY_SCREW_RISE])
            cutters.append(b.through_hole(centre, (0.0, 1.0, 0.0), b.SCREWS["M4"].clearance, reach=6.0))
    for z in REAR_HOLE_Z:
        cutters.append(
            b.through_hole(
                (-HALF_DEPTH, REAR_HOLE_Y, z), (1.0, 0.0, 0.0), b.SCREWS["M3"].clearance, reach=SHEET + 1.0
            )
        )
    for x, z in RESISTOR_HOLES:
        cutters.append(
            b.through_hole((x, WEB_IN - 0.5, z), (0.0, 1.0, 0.0), b.SCREWS["M3"].clearance, reach=SHEET + 1.0)
        )
    return Part(
        "T01",
        "Torso side pan",
        "base",
        b.cut(body, cutters),
        "5052-H32",
        "sheet",
        prototype="PETG print",
        notes=(
            "0.125 in (3.2 mm) sheet. Four bends, all 90 degrees inward: two foot tabs, the top flange, the rear flange.",
            "Five M3 clearance holes in the rear flange take the back panel on screws and nuts.",
            "Shoulder housing bolts through this sheet and the T03 doubler.",
            "Four M3 holes above the compute tray take the dump resistor on the right pan, on thermal paste. The left "
            "pan's four take the stop delay relay's carrier board on nylon spacers.",
            "Bend reliefs, full depth: the web's lower edge beside the tabs, beside the rear flange's lower end, and the "
            "top rear corner.",
        ),
        sheet=SIDE_PAN_SHEET,
    )


def shoulder_doubler() -> Part:
    disc = b.cylinder((0.0, SHOULDER_MOUNT_Y, SHOULDER_Z), (0.0, WEB_IN, SHOULDER_Z), 90.0)
    flat = b.box((-50.0, SHOULDER_MOUNT_Y - 1.0, T03_FLAT_Z), (50.0, WEB_IN + 1.0, SHOULDER_Z + 50.0))
    return Part(
        "T03",
        "Shoulder doubler ring",
        "base",
        b.cut(disc, [*b.body_mount_cutters(RS02, F_SHOULDER, SHOULDER_GRIP, cone=SHOULDER_CONE), flat]),
        "6061-T6",
        "laser",
        prototype="laser-cut 6061",
        notes=(
            "Sits between the shoulder housing and T01 and spreads its heat.",
            "Flat across the top, under the lift screw's head. Fit it after both lift screws are torqued.",
        ),
        sheet=flat_plate((0.0, SHOULDER_MOUNT_Y + DOUBLER / 2, 0.0), (0.0, 1.0, 0.0), DOUBLER),
    )


def top_plate() -> Part:
    plate = b.rounded_box((-HALF_DEPTH, -WEB_OUT, TOP_Z), (HALF_DEPTH, WEB_OUT, TOP_Z + TOP_SHEET), "z", 8.0)
    cutters = []
    for side in (1.0, -1.0):
        for x, y in TOP_HOLES:
            cutters.append(
                b.through_hole((x, side * y, TOP_Z), (0.0, 0.0, 1.0), b.SCREWS["M4"].clearance, reach=5.0)
            )
        cutters.append(
            b.through_hole((LIFT_HOLE[0], side * LIFT_HOLE[1], TOP_Z), (0.0, 0.0, 1.0), 8.4, reach=5.0)
        )
        cutters.append(
            b.rounded_box((-36.0, side * 40.0, TOP_Z - 1), (36.0, side * 96.0, TOP_Z + TOP_SHEET + 1), "z", 8.0)
        )
    cutters.append(b.through_hole((0.0, 0.0, TOP_Z), (0.0, 0.0, 1.0), NECK_HOLE, reach=5.0))
    for x, y in NECK_SERVO_HOLES:
        cutters.append(b.through_hole((x, y, TOP_Z), (0.0, 0.0, 1.0), 2.3, reach=5.0))
    cutters.append(b.rounded_box((22.0, -12.0, TOP_Z - 1), (40.0, 12.0, TOP_Z + TOP_SHEET + 1), "z", 4.0))
    return Part(
        "T02",
        "Torso top plate",
        "base",
        b.cut(plate, cutters),
        "5052-H32",
        "laser",
        prototype="PETG print",
        sided=False,
        notes=(
            "0.080 in (2 mm) sheet, flat.",
            f"Deburr the {NECK_HOLE:g} mm centre bore before assembly. The neck pan servo hangs under it on four M2 "
            f"screws through {PAN_SERVO_SPACER:g} mm aluminum spacers so its gearbox cap and horn clear the plate; "
            "leave the four M2 screws snug-loose until H01's lower boss is bolted to the horn, slip three temporary "
            "0.4 mm paper or feeler strips into the 0.50 mm radial bore gap to centre the servo while tightening the "
            "four M2 screws, then remove the strips and swing ±1.2 rad to verify free travel.",
            "The slot ahead of it passes the head harness.",
            "The two 8.4 mm holes take the lift points: an M8 screw from below into a DIN 582 eye nut on top.",
        ),
        sheet=flat_plate((0.0, 0.0, TOP_Z + TOP_SHEET / 2), (0.0, 0.0, 1.0), TOP_SHEET),
    )


def _tray(part_id: str, name: str, z0: float, floor_cutters: list, notes: tuple[str, ...]) -> Part:
    floor = b.box((-TRAY_HALF_DEPTH, -WEB_IN, z0), (TRAY_HALF_DEPTH, WEB_IN, z0 + TRAY_SHEET))
    ends = [
        b.box(
            (-TRAY_HALF_DEPTH, side * WEB_IN, z0),
            (TRAY_HALF_DEPTH, side * (WEB_IN - TRAY_SHEET), z0 + TRAY_FLANGE),
        )
        for side in (1.0, -1.0)
    ]
    body = b.union([floor, *ends])
    cutters = list(floor_cutters)
    notch_x = -HALF_DEPTH + SHEET + SIDE_PAN_SHEET.radius + FILLET_CLEARANCE
    own = SheetSpec(TRAY_SHEET, ())
    notch_y = WEB_IN - TRAY_SHEET / 2 - own.relief_cut
    for side in (1.0, -1.0):
        y0, y1 = sorted((side * notch_y, side * (WEB_IN + 1.0)))
        cutters.append(b.box((-TRAY_HALF_DEPTH - 1.0, y0, z0 - 1.0), (notch_x, y1, z0 + TRAY_FLANGE + 1.0)))
        for x in TRAY_SCREW_X:
            cutters.append(
                b.through_hole(
                    (x, side * WEB_IN, z0 + TRAY_SCREW_RISE),
                    (0.0, 1.0, 0.0),
                    b.SCREWS["M4"].clearance,
                    reach=4.0,
                )
            )
    return Part(
        part_id,
        name,
        "base",
        b.cut(body, cutters),
        "5052-H32",
        "sheet",
        prototype="PETG print",
        sided=False,
        notes=(
            "0.080 in (2 mm) sheet, two 90 degree bends up at the ends.",
            "Both rear corners are notched clear of the side pans' rear bend, deep enough to relieve the tray's own bends.",
            *notes,
        ),
        sheet=SheetSpec(
            TRAY_SHEET,
            (
                SheetFace((0.0, 0.0, z0 + TRAY_SHEET / 2), (0.0, 0.0, 1.0)),
                SheetFace((0.0, WEB_IN - TRAY_SHEET / 2, 0.0), (0.0, 1.0, 0.0), parent=0),
                SheetFace((0.0, -WEB_IN + TRAY_SHEET / 2, 0.0), (0.0, 1.0, 0.0), parent=0),
            ),
        ),
    )


def _slot(x: float, y: float, z0: float, along: str, length: float = 22.0, width: float = 4.0):
    half_l, half_w = length / 2, width / 2
    lo = (x - half_l, y - half_w, z0 - 1) if along == "x" else (x - half_w, y - half_l, z0 - 1)
    hi = (
        (x + half_l, y + half_w, z0 + TRAY_SHEET + 1)
        if along == "x"
        else (x + half_w, y + half_l, z0 + TRAY_SHEET + 1)
    )
    return b.rounded_box(lo, hi, "z", width / 2 - 0.1)


def _floor_hole(x: float, y: float, z0: float, diameter: float):
    return b.through_hole((x, y, z0), (0.0, 0.0, 1.0), diameter, reach=4.0)


BATTERY = (45.0, 157.0, 52.0)
"""One CNHL Black 6S 5000 mAh 40C pack: x, y, z. It stands on its narrow edge, long side across the robot."""
PACK_INNER_X = 1.0
"""x of each pack's inner face: the two packs stand 2 mm apart about x 0, the front one ahead, the rear one behind."""
STRAP_SLOTS = tuple((x, y) for y in (-50.0, 0.0, 50.0) for x in (-44.0, 0.0, 44.0))
"""Centres of P04's nine strap slots. With 45 mm packs at PACK_INNER_X they lie under the packs, the outer rows under
their outer 4 mm and the middle row under both inner faces, so no strap passes around a pack through them, and a pack
over 47 mm thick overhangs the floor (Neon review 2026-12-02, M14). Where the straps go is the owner's call with the
pack, before P04 is cut: tests/test_neon_2026_12_hardware_cad.py holds it open."""
STRAP_SLOT = (4.0, 24.0)
"""mm, each slot's width along x and length along y."""
POWER_BOARD_HOLES = tuple((x, y - 60.0) for x in (-40.0, 40.0) for y in (-50.0, 50.0))
CAN_HUB_HOLES = tuple((x, y + 40.5) for x in (-21.5, 21.5) for y in (-28.5, 28.5))


def battery_tray() -> Part:
    z0 = TRAY_Z["battery"]
    cutters = []
    cutters += [_slot(x, y, z0, "y", length=STRAP_SLOT[1], width=STRAP_SLOT[0]) for x, y in STRAP_SLOTS]
    cutters += [_floor_hole(x, y, z0, waist.NUT_HOLE) for x, y in FUSE_RAIL_SCREWS]
    cutters += [_floor_hole(x, y, z0, IMU_NUT_HOLE) for x, y in IMU_CARRIER_SCREWS]
    return _tray(
        "P04",
        "Battery tray",
        z0,
        cutters,
        (
            "Nine slots for the pack straps. They lie under 45 mm packs, so no strap passes around the packs through "
            "them: where the straps go is settled with the pack before this part is cut (docs/build.md, placing order 2).",
            f"Two {waist.NUT_SKU} clinch nuts, pressed in from below at the +y end, take the pack fuse block's DIN rail. "
            "The floor is left uncut under the block and its lugs.",
            f"Two {IMU_NUT_SKU} clinch nuts, pressed in from below at the -y end, take the IMU carrier "
            "T07's screws from above, outside the packs.",
        ),
    )


def imu_carrier() -> Part:
    """T07: the BNO085 face down on four M2.5 screws over a pocket, the SuperMini in a second pocket, screwed down to
    P04 from above (R3-SN-4). Its underside is the IMU's datum face."""
    x0, y0, x1, y1 = IMU_CARRIER
    z0, top = IMU_CARRIER_Z0, IMU_CARRIER_TOP
    body = b.box((x0, y0, z0), (x1, y1, top))
    bx, by = IMU_BOARD_CENTRE
    length, width, _ = IMU_BOARD
    pocket = b.box(
        (bx - length / 2 - 0.3, by - width / 2 - 0.3, top - IMU_POCKET), (bx + length / 2 + 0.3, by + width / 2 + 0.3, top + 1.0)
    )
    bosses = [b.cylinder((x, y, top - IMU_POCKET - 0.01), (x, y, top + 1.01), IMU_BOSS) for x, y in IMU_BOARD_HOLES]
    cx, cy = BRIDGE_CENTRE
    bl, bw, _ = BRIDGE
    cutters = [
        b.cut(pocket, bosses),
        *[b.cylinder((x, y, top - IMU_PILOT), (x, y, top + 0.01), b.SCREWS["M2.5"].tap_drill) for x, y in IMU_BOARD_HOLES],
        b.box((cx - bl / 2 - 0.2, cy - bw / 2 - 0.2, top - BRIDGE_POCKET), (cx + bl / 2 + 0.2, cy + bw / 2 + 0.2, top + 1.0)),
        *[
            b.through_hole((x, y, z0), (0.0, 0.0, 1.0), b.SCREWS["M3"].clearance, reach=IMU_CARRIER_T + 2.0)
            for x, y in IMU_CARRIER_SCREWS
        ],
    ]
    return Part(
        "T07",
        "IMU carrier",
        "base",
        b.cut(body, cutters),
        "PETG",
        "print",
        prototype="PETG print",
        sided=False,
        notes=(
            "Print flat, underside down, 100% infill: the underside is the IMU's datum face on P04.",
            f"Four {b.SCREWS['M2.5'].tap_drill:g} mm pilot holes in the bosses take the BNO085 board's M2.5 screws, which "
            "cut their own thread: the board lies face down over the pocket. No inserts.",
            "The ESP32-C3 SuperMini sits in the second pocket, USB toward the front and its lead out of the top, held by "
            "a cable tie.",
        ),
    )


def _imu_solid():
    """The face-down BNO085 board and its parts in T07's pocket, and the SuperMini in its own."""
    bx, by = IMU_BOARD_CENTRE
    length, width, thick = IMU_BOARD
    top = IMU_CARRIER_TOP
    cx, cy = BRIDGE_CENTRE
    bl, bw, bh = BRIDGE
    return b.union(
        [
            b.box((bx - length / 2, by - width / 2, top), (bx + length / 2, by + width / 2, top + thick)),
            b.box((bx - 7.0, by - 5.0, top - 3.0), (bx + 7.0, by + 5.0, top)),
            b.box((cx - bl / 2, cy - bw / 2, top - bh - 0.2), (cx + bl / 2, cy + bw / 2, top - 0.2)),
        ]
    )


def _clinch_screw(
    thread: str,
    grip: float,
    sheet: float,
    nut_below: float = 0.0,
    washer: bool = False,
    washers: int = 0,
    run_out: float = b.NUT_RUN_OUT,
    stack_tol: float = 0.0,
    nut_tol: float = 0.0,
) -> b.FastenerSpec:
    """The shortest standard socket head that clamps `grip` (plus optional DIN 125 washers) and runs `run_out` pitches
    past a clinch nut projecting `nut_below` mm under `sheet` at nominal while still clearing the worst-case barrel end
    (`nut_below + nut_tol`) at -js15 and `+stack_tol` (Audit 2026-12-07, tk1-spec-cad-16, NEON-8, NEON-R5-6, W4-IMPR-3)."""
    count = washers if washers else (1 if washer else 0)
    total_grip = grip + count * b.WASHER_THICKNESS[thread]
    total_tol = stack_tol + count * b.WASHER_TOL[thread]
    if count == 0:
        tail = ""
    elif count == 1:
        tail = ", on a DIN 125 washer"
    else:
        word = {2: "two", 3: "three", 4: "four"}[count]
        tail = f", on {word} DIN 125 washers"
    for length in b.STANDARD_LENGTHS:
        if (
            length - total_grip >= sheet + nut_below + run_out * b.PITCH[thread] - 1e-6
            and length - b.length_tolerance(length) - (total_grip + total_tol) >= sheet + nut_below + nut_tol - 1e-6
        ):
            return b.FastenerSpec(
                f"ISO 4762 {thread}x{length} socket head, 12.9{tail}",
                length=length,
                washers=count,
                thread=thread,
                kind="screw",
                standard="ISO 4762",
            )
    raise ValueError(f"{thread}: no standard length through {total_grip} mm and a clinch nut")


FUSE_RAIL_WASHERS = 2
"""Two DIN 125 M4 washers under each pack-fuse DIN rail screw: selects M4x8 with +0.87 mm past nominal PEM S-M4-0
(NUT_BELOW = 2.01 mm) at -js15 and two ISO 7089 ±0.10 mm washers (+0.50 mm past NUT_BELOW_MAX = 2.25 mm including
TAB_TOL = 0.127 mm) while leaving 1.02 mm full worst-case (1.34 mm at +js15 alone) clearance above the RS02 hip yaw
housing and 0.90 mm below the TS35/7.5 rail top (Audit 2026-12-07, NEON-8, OPUS-R9-4, NEON-R10-3)."""
FUSE_RAIL_SCREW = _clinch_screw(
    "M4",
    DIN_RAIL[2],
    TRAY_SHEET,
    nut_below=waist.NUT_BELOW,
    washers=FUSE_RAIL_WASHERS,
    run_out=1.5,
    stack_tol=waist.TAB_TOL,
    nut_tol=waist.NUT_BELOW_TOL,
)


def power_tray() -> Part:
    z0 = TRAY_Z["power"]
    cutters = [
        _floor_hole(x, y, z0, b.SCREWS["M3"].clearance) for x, y in (*POWER_BOARD_HOLES, *CAN_HUB_HOLES)
    ]
    cutters += [_slot(x, 95.0, z0, "y", length=34.0) for x in (-30.0, 30.0)]
    cutters += b.window_grid((-30.0, -100.0, z0 - 1), (30.0, -20.0, z0 + 3), "z", 2, 2, 10.0)
    cutters.append(_floor_hole(0.0, 40.5, z0, 30.0))
    return _tray(
        "T04",
        "Power tray",
        z0,
        cutters,
        (
            "M3 clearance holes match the RobStride power board (80 x 100) and CAN hub (43 x 57).",
            "The PC supply straps down through the two long slots.",
        ),
    )


COMPUTE_STRAP_X = (-35.5, 35.5)
COMPUTE_STRAP_LEN = 20.0
"""T05 mini-PC strap slots along X: |x| <= 45.5 mm preserves a 2.50 mm (1.23xT) perimeter bridge inside
TRAY_HALF_DEPTH = 48.0 mm for 0.080 in (2.032 mm) SendCutSend laser cutting (W4-MAJOR-3)."""


def compute_tray() -> Part:
    z0 = TRAY_Z["compute"]
    cutters = [
        _slot(x, y, z0, "x", length=COMPUTE_STRAP_LEN)
        for x in COMPUTE_STRAP_X
        for y in (BRICK_STRAP_Y, 64.0)
    ]
    cutters += [_slot(x, 86.0, z0, "y", length=30.0) for x in (-30.0, 30.0)]
    cutters += b.window_grid((-26.0, -50.0, z0 - 1), (26.0, 50.0, z0 + 3), "z", 2, 3, 10.0)
    return _tray(
        "T05",
        "Compute tray",
        z0,
        cutters,
        (
            "Slots take two straps over the mini PC and one over the USB hub.",
            "On the robot's right the PC's strap slots stand 31 mm off the PC: each strap also comes down over a "
            "12 V converter lying beside it; the bus servo adapter sits on top of the 5 V hub converter on VHB tape "
            "under the front strap.",
        ),
    )


def back_panel() -> Part:
    x0 = -HALF_DEPTH - 1.0
    panel = b.rounded_box((x0, -WEB_OUT, REAR_OPEN_Z), (-HALF_DEPTH, WEB_OUT, TOP_Z), "x", 8.0)
    cutters = []
    keep_out = []
    for side in (1.0, -1.0):
        for z in REAR_HOLE_Z:
            centre = np.array([x0, side * REAR_HOLE_Y, z])
            cutters.append(b.through_hole(centre, (1.0, 0.0, 0.0), b.SCREWS["M3"].clearance, reach=4.0))
    for (y, z), diameter in (((45.0, 350.0), 22.3), ((-55.0, 350.0), 7.0)):
        centre = np.array([x0, y, z])
        cutters.append(b.through_hole(centre, (1.0, 0.0, 0.0), diameter, reach=4.0))
        keep_out.append((centre, 20.0))
    for y, z in servo_psu_holes():
        centre = np.array([x0, y, z])
        cutters.append(b.through_hole(centre, (1.0, 0.0, 0.0), b.SCREWS["M3"].clearance, reach=4.0))
        keep_out.append((centre, 4.0))
    key = np.array([x0, -12.0, 350.0])
    cutters.append(b.rounded_box(key + (-1.0, -15.0, -7.5), key + (3.0, 15.0, 7.5), "x", 3.0))
    keep_out.append((key, 22.0))
    cutters += b.window_grid(
        (x0 - 1, -100.0, REAR_OPEN_Z + 13.0), (-HALF_DEPTH + 1, 100.0, 318.0), "x", 4, 4, 10.0, keep_out, radius=8.0
    )
    return Part(
        "T06",
        "Back panel",
        "base",
        b.cut(panel, cutters),
        "5052-H32",
        "laser",
        prototype="PETG print",
        sided=False,
        notes=(
            "0.040 in (1 mm) sheet, flat. It is the shear web that stops the chassis racking sideways.",
            "Openings, left to right from behind: RC antenna grommet 7 mm, XT90-S power key 30 x 15 mm, emergency stop 22 mm.",
            "Four M3 holes between the power and compute trays take the servo converter's carrier board on nylon "
            "spacers, inside.",
        ),
        sheet=flat_plate((x0 + 0.5, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0),
    )


def components() -> list[Component]:
    bx, by, bz = BATTERY
    z_batt = TRAY_Z["battery"] + TRAY_SHEET
    z_power = TRAY_Z["power"] + TRAY_SHEET
    z_compute = TRAY_Z["compute"] + TRAY_SHEET
    items = [
        actuator_component("RS02 left hip yaw", "base", RS02, _yaw_frame(1.0), sided=False),
        actuator_component("RS02 right hip yaw", "base", RS02, _yaw_frame(-1.0), sided=False),
        actuator_component("RS02 shoulder pitch left", "base", RS02, F_SHOULDER, group="arm_actuators", sided=False),
        actuator_component(
            "RS02 shoulder pitch right", "base", RS02, F_SHOULDER_RIGHT, group="arm_actuators", sided=False
        ),
        _box_component(
            "battery front",
            "6S 5000 mAh LiPo pack",
            (PACK_INNER_X, -by / 2, z_batt),
            (PACK_INNER_X + bx, by / 2, z_batt + bz),
            0.745,
            "battery",
        ),
        _box_component(
            "battery rear",
            "6S 5000 mAh LiPo pack",
            (-PACK_INNER_X - bx, -by / 2, z_batt),
            (-PACK_INNER_X, by / 2, z_batt + bz),
            0.745,
            "battery",
        ),
        Component(
            "pack fuse",
            "Littelfuse JLLN050 Class T pack fuse in an LFT300601C block",
            "base",
            FUSE_BLOCK_MASS + FUSE_MASS,
            _fuse_solid(),
            sided=False,
            group="electronics",
        ),
        Component(
            "fuse rail",
            f"TS35/7.5 DIN rail under the pack fuse block, {FUSE_RAIL_LENGTH:.0f} mm, with two end clamps",
            "base",
            DIN_RAIL_KG_PER_M * FUSE_RAIL_LENGTH / MM + 2 * END_CLAMP_MASS,
            _fuse_rail_solid(),
            sided=False,
            group="electronics",
        ),
        Component(
            "pre-charge resistor",
            "10 ohm 100 W aluminium-housed resistor",
            "base",
            RESISTOR_MASS,
            _resistor_solid(),
            sided=False,
            group="electronics",
        ),
        _box_component(
            "power board",
            "RobStride power board",
            (-45.0, -115.0, z_power + 6.0),
            (45.0, -5.0, z_power + 26.0),
            0.13,
            "electronics",
        ),
        _box_component(
            "CAN hub",
            "RobStride USB-CAN hub",
            (-28.0, 8.0, z_power + 6.0),
            (28.0, 73.0, z_power + 18.0),
            0.04,
            "electronics",
        ),
        _box_component(
            "PC supply",
            "24 V to 12 V buck converter, 10 A",
            (-30.0, 84.0, z_power),
            (25.0, 114.0, z_power + 22.0),
            0.07,
            "electronics",
        ),
        _box_component(
            "servo fuse holder",
            "MINI blade fuse holder in the servo converter's feed",
            (31.0, 20.0, z_power),
            (45.0, 60.0, z_power + 14.0),
            0.015,
            "electronics",
        ),
        Component(
            "servo converter",
            "Mean Well RSDW60G-12 servo converter on its carrier board",
            "base",
            SERVO_PSU_MASS + PERFBOARD_MASS + 2 * TERMINAL_BLOCK_MASS,
            _panel_board(SERVO_PSU_CENTRE, [(SERVO_PSU[0], SERVO_PSU[1], SERVO_PSU[2])]),
            sided=False,
            group="electronics",
        ),
        Component(
            "stop delay relay",
            "FRM01 stop delay relay on its carrier board",
            "base",
            STOP_RELAY_MASS + PERFBOARD_MASS,
            _stop_relay_solid(),
            sided=False,
            group="electronics",
        ),
        _box_component(
            "mini PC",
            "Intel N100 mini PC",
            (-51.0, -57.5, z_compute),
            (51.0, 57.5, z_compute + 39.0),
            0.29,
            "electronics",
        ),
        _box_component(
            "USB hub",
            "Powered USB 3 hub",
            (-50.0, 70.0, z_compute),
            (50.0, 100.0, z_compute + 20.0),
            0.08,
            "electronics",
        ),
        _box_component(
            "hub converter",
            "12 V to 5 V converter, 3 A",
            (2.0, BRICK_Y[0], z_compute),
            (2.0 + BRICK[0], BRICK_Y[1], z_compute + 14.0),
            0.03,
            "electronics",
        ),
        _box_component(
            "PD module",
            "12 V to USB-C PD module",
            (-2.0 - BRICK[0], BRICK_Y[0], z_compute),
            (-2.0, BRICK_Y[1], z_compute + 15.0),
            0.03,
            "electronics",
        ),
        _box_component(
            "speakerphone",
            "USB speakerphone",
            (-SPEAKERPHONE[0] / 2, -SPEAKERPHONE[1] / 2, z_compute + 39.0),
            (SPEAKERPHONE[0] / 2, SPEAKERPHONE[1] / 2, z_compute + 39.0 + SPEAKERPHONE[2]),
            SPEAKERPHONE_MASS,
            "electronics",
        ),
        _box_component(
            "RC receiver",
            "FlySky FS-iA6B receiver",
            (-48.0, -118.0, z_compute),
            (-1.0, -92.0, z_compute + 15.0),
            0.015,
            "electronics",
        ),
        _box_component(
            "RC relay",
            "RC PWM relay switch, NO contact, receiver failsafe set to stop",
            (4.0, -118.0, z_compute),
            (44.0, -98.0, z_compute + 16.0),
            0.012,
            "electronics",
        ),
        _box_component(
            "servo adapter",
            "Waveshare bus servo adapter (A)",
            (5.0, -83.0, z_compute + 14.0),
            (45.0, -61.0, z_compute + 24.0),
            0.01,
            "electronics",
        ),
        Component("IMU", "BNO085 on ESP32-C3 bridge", "base", 0.012, _imu_solid(), sided=False, group="electronics"),
        Component(
            "e-stop",
            "22 mm latching emergency stop",
            "base",
            0.06,
            b.cylinder((-HALF_DEPTH, 45.0, 350.0), (-HALF_DEPTH + 42.0, 45.0, 350.0), 29.0),
            sided=False,
            group="electronics",
        ),
        _box_component(
            "harness",
            "Wiring harness, connectors, straps",
            (-20.0, -20.0, 340.0),
            (20.0, 20.0, 360.0),
            0.40,
            "electronics",
        ),
    ]
    return items


def build() -> Assembly:
    out = Assembly()
    out.parts += [
        pelvis_plate(),
        side_pan(),
        shoulder_doubler(),
        top_plate(),
        battery_tray(),
        power_tray(),
        compute_tray(),
        back_panel(),
        imu_carrier(),
    ]
    out.components += components()
    yaw_screw = b.body_screw(RS02, PELVIS_Z1 - PELVIS_Z0, plate_tol=waist.plate_tol(PELVIS_Z1 - PELVIS_Z0))
    out.fasteners += [
        Fastener(
            yaw_screw,
            18,
            "P02 to both hip yaw housings",
            sided=False,
            order=LEGS_ORDER,
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS02, SHOULDER_GRIP, cone=SHOULDER_CONE, plate_tol=waist.TAB_TOL + 0.007 * 25.4),
            9,
            "T01 and T03 to shoulder pitch housing",
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        *waist.fasteners("P02", PELVIS_Z1 - PELVIS_Z0, order=LEGS_ORDER, nut=waist.NUT_XOMETRY, washer=True),
        Fastener(
            b.through_bolt("M4", TOP_SHEET + SHEET, washer_under_nut=False),
            len(TOP_HOLES),
            "T02 to T01 top flange",
            torque_nm=b.NYLOC_TORQUE["M4"],
            threadlocker="none",
        ),
        Fastener(
            b.through_bolt("M4", SHEET + TRAY_SHEET, washer_under_nut=False),
            6,
            "three trays to T01",
            torque_nm=b.NYLOC_TORQUE["M4"],
            threadlocker="none",
        ),
        Fastener(
            b.through_bolt("M3", BACK_PANEL + SHEET, washer_under_nut=False),
            5,
            "T06 to T01 rear flange",
            torque_nm=b.NYLOC_TORQUE["M3"],
            threadlocker="none",
        ),
        Fastener(
            b.aluminum_spacer("M2", PAN_SERVO_SPACER),
            4,
            "neck pan servo to T02",
            sided=False,
            on="T02",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.self_tapping("M2", TOP_SHEET + PAN_SERVO_SPACER, min_depth=2.5, max_depth=5.0),
            4,
            "neck pan servo to T02",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.eye_nut_screw("M8", TOP_SHEET + SHEET),
            1,
            "harness lift point: up through the T01 top flange and T02 into the eye nut",
            torque_nm=LIFT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.nylon_spacer("M3", STANDOFF),
            8,
            "power board and CAN hub to T04",
            sided=False,
            on="T04",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_spacer("M3", STANDOFF),
            len(servo_psu_holes()),
            "servo converter's carrier board to T06",
            sided=False,
            on="T06",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_spacer("M3", STANDOFF),
            len(RESISTOR_HOLES),
            "stop delay relay's carrier board to the left T01",
            sided=False,
            on="T01",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_spacer("M3", STANDOFF),
            len(RESISTOR_HOLES),
            "stop delay relay module to its carrier board",
            sided=False,
            on="T01",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_through_bolt("M3", TRAY_SHEET + STANDOFF + PERFBOARD[2]),
            8,
            "power board and CAN hub to T04 (through nylon spacers)",
            sided=False,
            on="T04",
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_through_bolt("M3", BACK_PANEL + STANDOFF + PERFBOARD[2]),
            len(servo_psu_holes()),
            "servo converter's carrier board to T06 (through nylon spacers)",
            sided=False,
            on="T06",
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_through_bolt("M3", SHEET + STANDOFF + PERFBOARD[2]),
            len(RESISTOR_HOLES),
            "stop delay relay's carrier board to the left T01 (through nylon spacers; pan heads on carrier inner face, "
            "nuts outside T01)",
            sided=False,
            on="T01",
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.nylon_through_bolt("M3", PERFBOARD[2] + STANDOFF + PERFBOARD[2]),
            len(RESISTOR_HOLES),
            "stop delay relay module to its carrier board (through nylon spacers)",
            sided=False,
            on="T01",
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.socket_head("M2.5", IMU_BOARD[2], IMU_PILOT),
            4,
            "BNO085 board to T07's printed pilot holes: snug by hand, no threadlocker",
            sided=False,
            on="T07",
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            _clinch_screw(
                "M3",
                IMU_CARRIER_T,
                TRAY_SHEET,
                nut_below=PEM_SM3_1_BELOW,
                washer=True,
                stack_tol=0.20 + waist.TAB_TOL,
                nut_tol=PEM_SM3_1_TOL,
            ),
            2,
            "T07 down to P04's clinch nuts, from above",
            sided=False,
            on="T07",
            torque_nm="snug",
            threadlocker="Loctite 222",
        ),
        Fastener(
            IMU_NUT,
            2,
            "P04, for T07's screws",
            sided=False,
            on="P04",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            FUSE_RAIL_SCREW,
            len(FUSE_RAIL_SCREWS),
            f"pack fuse rail down to P04's clinch nuts, through its two drilled 4.5 mm web holes: start by hand, "
            f"{waist.TAB_TORQUE:g} N·m, {waist.TAB_THREADLOCKER}, not 243",
            sided=False,
            on="P04",
            torque_nm=waist.TAB_TORQUE,
            threadlocker=waist.TAB_THREADLOCKER,
        ),
        Fastener(
            waist.NUT,
            len(FUSE_RAIL_SCREWS),
            "P04, for the pack fuse rail's screws",
            sided=False,
            on="P04",
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.through_bolt("M3", SHEET + RESISTOR_FLANGE),
            4,
            "dump resistor to the right T01, thermal paste between",
            sided=False,
            torque_nm=b.NYLOC_TORQUE["M3"],
            threadlocker="none",
        ),
    ]
    return out
