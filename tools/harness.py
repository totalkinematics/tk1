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
from spec.robot import DIMENSIONS, JOINTS, Joint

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
WAIST_PLUG = "none: XT30(2+2) pair at the waist disconnect"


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
    "RS03": "XT30UW-F for power and a GH1.25 2-pin for CAN (the RS03 has separate sockets)",
    "RS06": "XT30(2+2)-F",
    "RS02": "XT30(2+2)-F",
    "RS00": "XT30(2+2)-F",
    "EL05": "XT30(2+2)-F",
}
COMPUTE_TRAY = np.array([0.0, -73.0, 300.0])
"""Servo adapter and USB hub, mm in the base frame."""
PC = np.array([0.0, 0.0, 277.0])
IMU_BRIDGE = np.array([*torso.BRIDGE_CENTRE, torso.IMU_CARRIER_TOP])
"""The ESP32-C3 SuperMini on carrier T07, mm in the base frame (R3-SN-4)."""
ESTOP = np.array([-torso.HALF_DEPTH, 45.0, 350.0])
RC_RECEIVER = np.array([-24.5, -99.0, torso.TRAY_Z["compute"] + torso.TRAY_SHEET + 7.0])
USB_HUB = np.array([0.0, 85.0, torso.TRAY_Z["compute"] + torso.TRAY_SHEET + 10.0])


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
    """(limb, segment, length mm, stub plug) for every limb trunk, from the power board out."""
    rears = actuator_rears() if rears is None else rears
    chains: dict[str, list[Joint]] = {}
    for joint in JOINTS:
        chains.setdefault(joint.code[:2], []).append(joint)
    out = []
    for code, members in chains.items():
        previous, previous_name = POWER_BOARD, "power board and CAN hub"
        if code in WAIST_DISCONNECT:
            waist = WAIST_DISCONNECT[code]
            out.append((code, f"{previous_name} to the {code} waist disconnect", cut_length(previous, waist), WAIST_PLUG))
            previous, previous_name = waist, f"{code} waist disconnect"
        for joint in members:
            here = find(joint, rears)
            out.append(
                (code, f"{previous_name} to the {joint.code} tap", cut_length(previous, here), STUB[joint.actuator.model])
            )
            previous, previous_name = here, f"{joint.code} tap"
    return out


def other_runs() -> list[tuple[str, str, int, str]]:
    other = []
    for side in ("left", "right"):
        hand = point(f"{side}_hand", (0.0, 0.0, -60.0))
        other.append(
            (
                "servo",
                f"servo adapter to the {side} gripper servo",
                cut_length(COMPUTE_TRAY, hand) + 150,
                "Feetech 3-pin servo lead, extended",
            )
        )
        other.append(
            (
                "USB",
                f"{side} wrist camera to the USB hub",
                cut_length(COMPUTE_TRAY, hand) + 150,
                "USB 2.0 extension, thin and flexible, routed with the gripper lead",
            )
        )
    head = point("head", (0.0, 0.0, 40.0))
    other += [
        (
            "servo",
            "servo adapter to the neck pan servo",
            cut_length(COMPUTE_TRAY, point("neck")),
            "Feetech 3-pin servo lead",
        ),
        ("servo", "neck pan servo to the neck tilt servo", 150, "Feetech 3-pin servo lead"),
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
            "22 AWG twisted pair, DuPont at the bridge, through the thermal cutoff on the dump resistor",
        ),
        (
            "signal",
            "RC receiver channel 5 to the IMU bridge",
            cut_length(RC_RECEIVER, IMU_BRIDGE),
            "servo lead, signal and ground, DuPont at the bridge",
        ),
        ("USB", "IMU bridge USB to the USB hub", cut_length(IMU_BRIDGE, USB_HUB), "USB-C to USB-A data cable, thin"),
    ]
    return other


def render() -> str:
    trunk = trunk_segments()
    lines = [
        "# Harness cut list",
        "",
        "Generated by `tools/harness.py` from the CAD. Lengths are in mm: the straight run in the standing pose",
        "times 1.4 for service loops, rounded up to 25 mm. Arm leads get 150 mm more for the shoulder's travel.",
        "",
        "## Limb trunks",
        "",
        "RobStride actuators have one connector set each, so nothing passes through them. Each limb is a trunk",
        "with a tap at every actuator. A trunk segment is a 14 AWG power pair and a 22 AWG twisted CAN pair with",
        "XT30(2+2) at both ends, so the limb unplugs at every joint. At each tap a 100 mm stub, spliced and",
        "heat-shrunk onto the trunk, ends in the actuator's own plug. The first segment of each limb starts as a",
        "split lead: XT30 to its power board branch and a 3-pin plug to its CAN hub channel. Each leg trunk also",
        "breaks at the waist, under the battery tray, so the lower module unplugs with two connectors. The last",
        "tap of each limb gets a 120 ohm resistor across CAN H and L inside its splice.",
        "",
        "| Limb | Segment | Length | Stub plug |",
        "|---|---|---:|---|",
    ]
    lines += [f"| {code} | {name} | {length} | {plug} |" for code, name, length, plug in trunk]
    lines += ["", "## Servo and USB runs", "", "| Kind | Run | Length | Cable |", "|---|---|---:|---|"]
    lines += [f"| {kind} | {name} | {length} | {cable} |" for kind, name, length, cable in other_runs()]
    total = sum(length for _, _, length, _ in trunk) / 1000.0
    lines += [
        "",
        f"Trunk total: {total:.1f} m of each conductor, plus {len(JOINTS)} stubs of 100 mm. Buy 1.5 times that.",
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
