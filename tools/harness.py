"""Cable cut list from the CAD: every limb lead and actuator jumper, with length for slack and joint travel.

Usage: uv run python -m tools.harness     writes docs/harness.md
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from cad import assembly, torso
from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS, JOINTS, PHONE, Joint

OUT = Path(__file__).resolve().parent.parent / "docs" / "harness.md"
SLACK = 1.4
"""Length factor over the straight run: room for the service loop each joint needs at its full range."""
ROUND_TO = 25.0
POWER_BOARD = np.array([0.0, -60.0, 225.0])
"""Branch outputs, mm in the base frame (power tray)."""
WAIST_DISCONNECT: dict[str, np.ndarray] = {
    "LL": np.array([0.0, DIMENSIONS.hip_spacing / 4 * 1000.0, DIMENSIONS.waist * 1000.0]),
    "RL": np.array([0.0, -DIMENSIONS.hip_spacing / 4 * 1000.0, DIMENSIONS.waist * 1000.0]),
}
"""Where each leg trunk unplugs at the waist, mm in the base frame: on the waist plane, halfway from the centre to
its hip, under the battery tray. The lower module comes off with these two plugs (review PWR-08). Confirm the spot
when the top module's underside is laid out."""
WAIST_PLUG = (
    "none: XT30(2+2) pair at the waist disconnect "
    "(upstream power/board side: recessed XT30(2+2)-F; downstream leg side: XT30(2+2)-M)"
)


def actuator_rears() -> dict[str, np.ndarray]:
    """Where each actuator's connectors are: the centre of its rear face, mm in the base frame, standing pose."""
    poses = link_transforms({})
    out = {}
    for item in assembly.placed_items():
        component = item.component
        if component is None or component.actuator is None or component.frame is None:
            continue
        mirror = np.diag([1.0, -1.0, 1.0, 1.0]) if item.flipped else np.eye(4)
        frame = assembly.link_matrix_mm(poses[item.link]) @ mirror @ component.frame
        rear = frame[:3, :3] @ np.array([0.0, 0.0, -component.actuator.geometry.body_length]) + frame[:3, 3]
        out[item.label] = rear
    return out


def cut_length(a: np.ndarray, b: np.ndarray) -> int:
    straight = float(np.linalg.norm(a - b))
    return int(math.ceil(max(straight * SLACK, 150.0) / ROUND_TO) * ROUND_TO)


STUB = {
    "RS03": "XT30U-F for power and a GH1.25 2-pin for CAN (the RS03 has separate sockets)",
    "RS06": "XT30(2+2)-F",
    "RS02": "XT30(2+2)-F",
    "RS00": "XT30(2+2)-F",
    "EL05": "XT30(2+2)-F",
}
COMPUTE_TRAY = np.array([0.0, -73.0, 300.0])
"""Servo adapter, mm in the base frame."""
PC = np.array([0.0, 0.0, 277.0])
IMU_BRIDGE = np.array([*torso.BRIDGE_CENTRE, torso.IMU_CARRIER_TOP])
"""The ESP32-C3 SuperMini on carrier T07, mm in the base frame (R3-SN-4)."""
ESTOP = np.array([-torso.HALF_DEPTH, 45.0, 350.0])
RC_RECEIVER = np.array([-24.5, -99.0, torso.TRAY_Z["compute"] + torso.TRAY_SHEET + 7.0])
USB_HUB = np.array([0.0, 85.0, torso.TRAY_Z["compute"] + torso.TRAY_SHEET + 10.0])
PD_MODULE = np.array(
    [
        -2.0 - torso.BRICK[0] / 2.0,
        sum(torso.BRICK_Y) / 2.0,
        torso.TRAY_Z["compute"] + torso.TRAY_SHEET + 7.5,
    ]
)
"""12 V to USB-C PD module on the compute tray T05 (`cad/torso.py`), mm in the base frame."""
CAN_HUB = np.array([0.0, 40.5, torso.TRAY_Z["power"] + torso.TRAY_SHEET + 10.0])
"""The CAN hub on the power tray T04 (`torso.CAN_HUB_HOLES`), mm in the base frame."""
PHONE_HALF_LENGTH = 74.8
"""Half of an iPhone 16 Pro's 149.6 mm: its USB-C port is at the end on the robot's left."""
HAND_SWEEP = 150
"""Extra length, mm, on a lead that runs to a hand, for the hand's sweep past the last tap."""


def point(link: str, local: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    pose = link_transforms({})[link]
    return (pose @ np.array([*(v / 1000.0 for v in local), 1.0]))[:3] * 1000.0


def find(joint: Joint, rears: Mapping[str, np.ndarray]) -> np.ndarray:
    """The rear face of the one actuator that drives `joint`. A left part's label may name no side, so a right joint
    matches only a label that says right, a left joint only one that does not, and exactly one must match: a looser
    rule gave the right shoulder the left actuator's position (review PWR-08)."""
    role = joint.name.split("_", 1)[1].replace("_", " ")
    right = joint.name.startswith("right_")
    matches = [
        position
        for label, position in rears.items()
        if role in label and joint.actuator.model in label and ("right" in label) == right
    ]
    if len(matches) != 1:
        raise KeyError(f"{joint.name}: {len(matches)} actuators match, expected one")
    return matches[0]


def trunk_segments(rears: Mapping[str, np.ndarray] | None = None) -> list[tuple[str, str, int, str]]:
    """(limb, segment, length mm, stub plug) for every limb trunk, from the power board and CAN hub out."""
    rears = actuator_rears() if rears is None else rears
    chains: dict[str, list[Joint]] = {}
    for joint in JOINTS:
        chains.setdefault(joint.code[:2], []).append(joint)
    out = []
    for code, members in chains.items():
        first_target = WAIST_DISCONNECT[code] if code in WAIST_DISCONNECT else find(members[0], rears)
        first_len = max(cut_length(POWER_BOARD, first_target), cut_length(CAN_HUB, first_target))
        if code in WAIST_DISCONNECT:
            waist = WAIST_DISCONNECT[code]
            out.append((code, f"power board and CAN hub to the {code} waist disconnect", first_len, WAIST_PLUG))
            previous, previous_name = waist, f"{code} waist disconnect"
            start_idx = 0
        else:
            first_joint = members[0]
            out.append(
                (
                    code,
                    f"power board and CAN hub to the {first_joint.code} tap",
                    first_len,
                    STUB[first_joint.actuator.model],
                )
            )
            previous, previous_name = first_target, f"{first_joint.code} tap"
            start_idx = 1
        for joint in members[start_idx:]:
            here = find(joint, rears)
            out.append(
                (code, f"{previous_name} to the {joint.code} tap", cut_length(previous, here), STUB[joint.actuator.model])
            )
            previous, previous_name = here, f"{joint.code} tap"
    return out


def hand_run(side: str, rears: Mapping[str, np.ndarray], *, start: np.ndarray = COMPUTE_TRAY) -> int:
    """A lead from `start` (servo adapter or USB hub) to a hand, laid along the arm's trunk: start to the shoulder,
    tap to tap past all five actuators, then on to the hand. Each leg gets the trunk's own slack, so the lead has a
    service loop at every joint. A straight line from tray to hand gave it 60 mm for all five together (R3-PW-8)."""
    code = "LA" if side == "left" else "RA"
    stops = [start, *(find(joint, rears) for joint in JOINTS if joint.code[:2] == code)]
    stops.append(point(f"{side}_hand", (0.0, 0.0, -60.0)))
    return sum(cut_length(a, b) for a, b in zip(stops, stops[1:], strict=False)) + HAND_SWEEP


def phone_port() -> np.ndarray:
    """The phone's USB-C port, mm in the base frame, head level: the end of the phone on the robot's left."""
    x, _, z = (v * 1000.0 for v in PHONE.centre)
    return point(PHONE.link, (x, PHONE_HALF_LENGTH, z))


def other_runs(rears: Mapping[str, np.ndarray] | None = None) -> list[tuple[str, str, int, str]]:
    rears = actuator_rears() if rears is None else rears
    other = []
    for side in ("left", "right"):
        servo_length = hand_run(side, rears, start=COMPUTE_TRAY)
        usb_length = hand_run(side, rears, start=USB_HUB)
        other.append(
            (
                "servo",
                f"servo adapter to the {side} gripper servo",
                servo_length,
                "Feetech 3-pin 5264 servo lead, extended (1.5 m, leads line), via the 3-pin 5264 bus splitter/hub, laid along the arm trunk",
            )
        )
        other.append(
            (
                "USB",
                f"{side} wrist camera to the USB hub",
                usb_length,
                "USB 2.0 extension, thin and flexible, routed with the gripper lead",
            )
        )
    head = point("head", (0.0, 0.0, 40.0))
    other += [
        (
            "servo",
            "servo adapter to the neck pan servo",
            cut_length(COMPUTE_TRAY, point("neck")),
            "Feetech 3-pin 5264 F-F servo cable, 300 mm (leads line; exceeds the STS3215's included 150 mm lead)",
        ),
        (
            "servo",
            "neck pan servo to the neck tilt servo",
            150,
            "Feetech 3-pin 5264 F-F servo lead, 150 mm (included with STS3215, daisy-chained from neck pan's second port)",
        ),
        (
            "USB",
            "RealSense D435i to the PC",
            cut_length(PC, head) + 150,
            "USB-C to USB-A, USB 3, thin, with a service loop at the neck",
        ),
        (
            "USB",
            "stereo camera to the PC",
            cut_length(PC, head) + 150,
            "the camera's own lead, or USB 2.0 extension",
        ),
        (
            "signal",
            "e-stop sense pair to the IMU bridge",
            cut_length(ESTOP, IMU_BRIDGE),
            "22 AWG twisted pair from e-stop NC 1's screw terminals to GPIO 4 and GND, soldered at the bridge at C6",
        ),
        (
            "signal",
            "RC receiver channel 5 to the IMU bridge",
            cut_length(RC_RECEIVER, IMU_BRIDGE),
            "servo lead (second leg of the JR/Futaba Y-splitter on channel 5), signal and ground ONLY (de-pin or cut "
            "back and heat-shrink the unused live center +5 V red wire so it cannot short the stop-chain 5 V rail or "
            "the 3.3 V SuperMini), to GPIO 5 through the 1 kohm resistor or the 1 kohm over 2 kohm divider C3b "
            "decides, soldered at the bridge at C6, which clamps its ground wire",
        ),
        ("USB", "IMU bridge USB to the USB hub", cut_length(IMU_BRIDGE, USB_HUB), "USB-C to USB-A data cable, thin"),
        ("USB", "CAN hub to the PC", cut_length(CAN_HUB, PC), "USB-C to USB-A data cable (the wiring kit's, order 1)"),
        ("USB", "servo adapter to the USB hub", cut_length(COMPUTE_TRAY, USB_HUB), "USB-C to USB-A data cable (the leads line, order 2)"),
        ("USB", "USB hub to the PC", cut_length(USB_HUB, PC), "the hub's own upstream lead"),
        (
            "USB",
            "phone to its USB-C PD module on the compute tray",
            cut_length(PD_MODULE, phone_port()) + 150,
            "USB-C to USB-C, right-angle plug at the phone, with a service loop at the neck",
        ),
    ]
    return other


POWER_LEADS: tuple[tuple[str, str, str, str], ...] = (
    ("packs' series lead to the fuse lead", "12 AWG", "2 x 150", "XT90 (female on series lead, mating male on fuse lead), and a matching female XT90 on the tether to take its place"),
    ("fuse lead: pack fuse to the XT90-S key socket on T06", "12 AWG", "2 x 350", "XT90 male (input), 12 AWG bootlace ferrules in Class T block lugs (bench: MAXI holder); ONLY red + breaks through the XT90-S female panel socket on T06 (anti-spark resistor in female housing, recessed touch-safe live pin; pin 1 = fused pack +, pin 2 = board BAT+ and servo tee +; removable loop key is an XT90 male with both pins bridged by 12 AWG); black - bypasses the key socket straight from the pack XT90 - to the board XT60-F -"),
    ("key socket to the power board's BAT input", "12 AWG", "2 x 250", "XT60-F (female, mating with the V1.3 STEP's XT60PW-M male BAT header; verify on arrival); red + from XT90-S female socket pin 2, black - bypassed straight from the pack XT90 -"),
    ("power board PRE/DIS_R to the dump resistor, through the 3 A fuse holder", "14 AWG", "2 x 300", "ferrules at the board's screw terminals, ring or solder tags with M3 hardware (or direct solder to the HS100's pierced lugs, sleeved in Kapton/heat-shrink) at the resistor"),
    ("servo converter tee: bus, on the board side of the key, to the RSDW60G-12 through the 5 A fuse holder", "14 AWG", "2 x 250", "spliced at the BAT lead, ferrules at the carrier board's input terminal block; the holder lies on T04 beside the CAN hub"),
    ("servo converter output to the servo adapter's 12 V input", "18 AWG", "2 x 300", "ferrules at the carrier board's output terminal block and at the adapter's screw terminal"),
    ("power board 24 V output to the 24 V to 12 V converter", "18 AWG", "2 x 250", "a Micro-Fit 3.0 2-pin pigtail at the board (trimmed from the 500 mm halved board-plugs assembly), spliced; the converter's leads"),
    ("24 V to 12 V converter to the mini PC's barrel jack", "18 AWG", "2 x 300", "18 AWG (rated >= 5 A) 5.5 x 2.5 mm barrel plug pigtail"),
    ("24 V to 12 V converter to the phone's USB-C PD module, through a 3 A fuse holder", "20 AWG", "2 x 350", "spliced at the converter's output"),
    ("24 V to 12 V converter to the 12 V to 5 V converter, through a 3 A fuse holder", "20 AWG", "2 x 350", "spliced at the converter's output"),
    ("12 V to 5 V converter to the USB hub's 5 V input", "20 AWG", "2 x 250", "the hub's own DC plug, on its lead"),
    ("power board 5 V output to the RC receiver and the stop delay relay: the stop chain only (R4-PW-5)", "22 AWG", "2 x 2 x 300", "a Micro-Fit 3.0 2-pin pigtail at the board, a two-way splice, and a 3-pin 2.54 mm servo plug at the RC receiver's B/VCC header"),
    ("power board CAN LINK to the hub's can4 port: H and L; the hub's GND pins stay open in the robot unless C1 found its CAN side isolated (`docs/build.md` section 7)", "22 AWG twisted pair", "1 pair x 300", "a GH1.25 2-pin lead at the board, the hub's 3-position plug"),
    ("dump resistor cutoff 1 to the IMU bridge, GPIO 6 and GND", "22 AWG twisted pair", "1 pair x 600", "spliced onto ST2210005070XX's 70 mm XLPE leads off the resistor body (Kapton/high-temp sleeved); soldered at the bridge at C6"),
    ("IMU bridge pull-ups: 3.3 kohm from GPIO 4 to 3V3 and from GPIO 6 to 3V3, and 100 nF from each of the two pins to GND", "resistors and capacitors", "", "soldered on the SuperMini at C3b; they stay for the robot"),
    ("IMU bridge: BNO085 to the SuperMini, VIN to 3V3, GND, SDA to GPIO 8, SCL to GPIO 9", "four DuPont leads", "4 x 100", "the header pins soldered on both boards at C3b"),
    ("pack alarm on each pack's balance lead", "none", "", "plugs onto the pack's JST-XH balance plug"),
    ("speakerphone to the USB hub", "its own USB lead", "", "coiled and tied beside the mini PC, which the speakerphone lies on"),
    ("stop trigger loop: 5 V, e-stop NC 2, cutoff 2, RC relay COM and NO, the delay relay's trigger", "22 AWG", "4 x 400", "22 AWG bootlace ferrules at FRM01, RC relay, and e-stop screw terminals; spliced onto ST2210005070XX's 70 mm XLPE leads off the resistor body (Kapton/high-temp sleeved)"),
    ("FRM01 CH1 pull-down: 3.3 kohm from CH1 to DC- on the stop delay relay", "resistor", "", "soldered at the FRM01 terminals at C1 stage 3; stays for the robot so an open loop never floats high"),
    ("stop delay relay COM and NC to the power board's e-stop terminal", "22 AWG twisted pair", "1 pair x 300", "ferrules at the board's screw terminal"),
    ("RC receiver channel 5 to the RC relay; its lead to the bridge is a signal run above", "servo lead", "150", "JR/Futaba 3-pin servo Y-splitter on channel 5 (one leg to the RC relay signal pins, the other to the bridge signal run above with unused center +5 V de-pinned or cut back and heat-shrunk)"),
)
"""Leads that are not a limb trunk, a servo lead or a USB cable: (run, wire, length mm, ends). Lengths are for the
trays as `cad/torso.py` lays them out, each cut to fit with a service loop; the limb leads above are computed."""

BENCH_LEADS: tuple[tuple[str, str, str, str], ...] = (
    ("supply +V and -V to the fuse lead: the tether, with its 20 A fuse at the supply end", "12 AWG", "2 x 2000", "M3.5 (#6) ring/fork terminals (<= 9 mm wide, left off when making the tether and crimped only after threading bare leads through X13's PG7 glands; 0FHM0002ZXJ/0FHM0002ZXJM ships with two pre-cut 94 mm / 3.7 in 12 AWG GXL leads, so splice >= 200 mm of bare red 12 AWG on the supply side of the MINI holder and keep the butt splice outside X13's PG7 gland so only unspliced 12 AWG passes through PG7 and X13 clears pins 1 to 9 for crimping and meter checks), MINI holder, XT90 female"),
    ("fuse lead: 50 A MAXI holder to the XT90-S key socket", "12 AWG", "2 x 300", "at each of the holder's leads a 6 to 8 AWG and an 8 to 12-10 AWG step-down butt splice in series, joined by 50 mm of 8 AWG, crimped with the hex lug crimper, XT90 male (input); ONLY red + breaks through the XT90-S female socket (anti-spark resistor inside female housing; removable loop key is an XT90 male with both pins bridged by 12 AWG), while black - bypasses the key socket straight from the tether XT90 - to the board XT60-F -"),
    ("key socket to the power board's BAT input", "12 AWG", "2 x 250", "XT60-F (female, mating with the V1.3 STEP's XT60PW-M male BAT header; verify on arrival); red + from XT90-S female socket pin 2, black - bypassed straight from the tether XT90 -"),
    ("power board PRE/DIS_R to the dump resistor on its plate, through the 3 A fuse holder", "14 AWG", "2 x 400", "ferrules at the board's screw terminals, M3 ring or solder tags from order 1's wiring kit (or direct solder to the HS100's pierced lugs, sleeved in Kapton/heat-shrink) at the resistor"),
    ("power board CAN LINK to the hub's can4 port: H, L, and the hub's GND to the negative of the board's 5 V output", "22 AWG twisted pair and one 22 AWG", "1 pair + 1 x 500", "a GH1.25 2-pin lead at the board, the hub's 3-position plug"),
    ("CAN hub to the mini PC", "USB-C to USB-A data cable", "500", "the wiring kit's cable"),
    ("power board 5 V output to the stop delay relay and the RC receiver", "22 AWG", "2 x 2 x 300", "a Micro-Fit 3.0 2-pin pigtail at the board (the board-plugs line), spliced, and a 3-pin 2.54 mm servo plug at the RC receiver's B/VCC header"),
    ("stop trigger loop: 5 V, e-stop NC 2 in its box, cutoff 2 on the resistor, RC relay COM and NO, the delay relay's trigger", "22 AWG", "4 x 500", "22 AWG bootlace ferrules at FRM01, RC relay, and e-stop screw terminals; spliced onto ST2210005070XX's 70 mm XLPE leads off the resistor body (Kapton/high-temp sleeved)"),
    ("FRM01 CH1 pull-down: 3.3 kohm from CH1 to DC- on the stop delay relay", "resistor", "", "soldered at the FRM01 terminals at C1 stage 3; stays for the robot"),
    ("stop delay relay COM and NC to the power board's e-stop terminal", "22 AWG twisted pair", "1 pair x 300", "ferrules"),
    ("C1, branch-load lead for 0x8001 act-timing (one branch output through the >= 60 V DC, >= 15 A switch to the two parallel 8.2 ohm HS100 resistors on the 390 g plate)", "14 AWG", "2 x 400", "XT30 female (XT30U-F, matching the V1.3 STEP's XT30PW-M male branch headers; verify connector gender on the board at arrival check before soldering; mated with motor power off, never hot-plugged); open DC-rated switch in series with #10 (M5) blue 16 to 14 AWG insulated ring or fork terminals crimped on the 14 AWG leads for IEL1-1-51-20.0-01-V's #10-32 screw terminals; M3 ring/solder tags or direct solder (sleeved in Kapton/heat-shrink) at the parallel 8.2 ohm HS100 lugs"),
    ("one branch output to the actuator (RS02, RS06, RS00, EL05): power", "14 AWG", "2 x 600", "XT30U-F (female, mating with the V1.3 STEP's XT30PW-M male branch header) at the board; XT30(2+2)-F at the actuator"),
    ("hub can0 port to the actuator (RS02, RS06, RS00, EL05): CAN H and L, and the hub's GND to the branch negative", "22 AWG twisted pair and one 22 AWG", "1 pair + 1 x 600", "the hub's 3-position plug; the XT30(2+2)-F's signal pins"),
    ("120 ohm across CAN H and L at the actuator end (can0)", "resistor", "", "in the XT30(2+2)-F plug's splice (can0 is separate from the power board's can4; the hub's can0 DIP terminates the hub end only)"),
    ("RS03 bench adapter: power (plugs onto the bench lead's XT30(2+2)-F for RS03 in C3, C4, C4a, C4b)", "14 AWG", "2 x 100", "XT30(2+2)-M to XT30U-F"),
    ("RS03 bench adapter: CAN (plugs onto the bench lead's XT30(2+2)-F for RS03 in C3, C4, C4a, C4b)", "22 AWG twisted pair", "1 pair x 100", "XT30(2+2)-M signal pins to GH1.25 2-pin"),
    ("C3b, the bridge on the bench: e-stop NC 1 to GPIO 4 and GND, a second ST-22 cutoff to GPIO 6 and GND, receiver channel 5 (second leg of the JR/Futaba Y-splitter, unused center +5 V de-pinned or heat-shrunk) to GPIO 5 through its resistor and the receiver's ground to the bridge's GND", "DuPont jumpers", "", "header pins; the 3.3 kohm pull-ups and 100 nF on GPIO 4 and 6 are soldered on the SuperMini"),
    ("C4, the peak-hold on a branch cut: a tap between the board's branch header and the bench lead's XT30U-F, the UF4007, 2.2 ohm 2 W and 4.7 uF on its flying leads", "22 AWG", "2 x 100", "XT30-F (board end) to XT30-M (bench lead end); the parts soldered on and sleeved in heat-shrink, the meter on test clips"),
)
"""The bench hookup for C1 to C4 (order 1): (run, wire, length mm, ends). `docs/build.md` section 8 says which stage
adds which lead (R3-BP-12)."""


def lead_table(leads: tuple[tuple[str, str, str, str], ...]) -> list[str]:
    return ["| Run | Wire | Length | Ends |", "|---|---|---:|---|", *(f"| {' | '.join(lead)} |" for lead in leads)]


def render() -> str:
    rears = actuator_rears()
    trunk = trunk_segments(rears)
    lines = [
        "# Harness cut list",
        "",
        "Generated by `tools/harness.py` from the CAD. Lengths are in mm: the straight run in the standing pose",
        "times 1.4 for service loops, rounded up to 25 mm. A lead to a hand follows the arm trunk tap by tap and gets",
        "150 mm more for the hand's sweep; a lead up the neck gets 150 mm more for pan and tilt.",
        "",
        "## Limb trunks",
        "",
        "RobStride actuators have one connector set each, so nothing passes through them. Each limb is a trunk",
        "with a tap at every actuator. A trunk segment is a 14 AWG power pair and a 22 AWG twisted CAN pair with",
        "XT30(2+2) at both ends (upstream power/board side: recessed XT30(2+2)-F; downstream limb/actuator side:",
        "XT30(2+2)-M), so the limb unplugs safely at every joint with no live male pins exposed. At each tap a 100 mm",
        "stub, spliced and heat-shrunk onto the trunk, ends in the actuator's own plug. The first segment of each limb",
        "starts as a split lead: XT30U-F (female, matching the V1.3 STEP's XT30PW-M male branch headers) to its power",
        "board branch and a 3-pin plug to its CAN hub channel (length covers whichever of power board or CAN hub is",
        "further). Each leg trunk also breaks at the waist, under the battery tray, so the lower module unplugs with two",
        "connectors. The last tap of each limb gets a 120 ohm resistor across CAN H and L inside its splice.",
        "",
        "| Limb | Segment | Length | Stub plug |",
        "|---|---|---:|---|",
    ]
    lines += [f"| {code} | {name} | {length} | {plug} |" for code, name, length, plug in trunk]
    lines += ["", "## Servo and USB runs", "", "| Kind | Run | Length | Cable |", "|---|---|---:|---|"]
    lines += [f"| {kind} | {name} | {length} | {cable} |" for kind, name, length, cable in other_runs(rears)]
    total = sum(length for _, _, length, _ in trunk) / 1000.0
    lines += [
        "",
        f"Trunk total: {total:.1f} m of each conductor, plus {len(JOINTS)} stubs of 100 mm. Buy 1.5 times that.",
        "",
        "## Power and stop leads",
        "",
        "Everything in the torso that is not a limb trunk. Lengths are for the trays as the CAD lays them out: cut each",
        "to fit with a service loop. The stop loops are in `docs/build.md` section 7 and `docs/img/wiring.svg`.",
        "",
        *lead_table(POWER_LEADS),
        "",
        "## Bench hookup (order 1, C1 to C4)",
        "",
        "The leads the bench needs before any robot part exists. C1 stage 2 uses the first six (plus the switched 4.1 ohm",
        "branch-load lead for C1's direct 0x8001 act-timing proof), stage 3 adds the 5 V supply,",
        "stop trigger loop, FRM01 pull-down and delay output, C3 adds the XT30(2+2)-F actuator power, CAN and termination",
        "lead plus the RS03 bench adapter stub (XT30(2+2)-M to XT30U-F and GH1.25 2-pin), C3b adds",
        "the IMU bridge jumpers, and C4 adds the branch peak-hold tap. The hub and the board share no ground on the bench",
        "(the mini PC runs from its own adapter), so the hub's GND pin is wired here; in the robot it stays open unless C1 found its CAN",
        "side isolated (`docs/build.md` section 7).",
        "",
        *lead_table(BENCH_LEADS),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    OUT.write_text(text)
    total = sum(length for _, _, length, _ in trunk_segments()) / 1000.0
    print(OUT, f"{total:.1f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
