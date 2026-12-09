"""Draw the wiring diagram as SVG. Writes docs/img/wiring.svg.

The diagram is generated rather than hand-drawn so that CAN channels, IDs and joint codes come from
spec.robot and cannot disagree with the driver.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple
from xml.sax.saxutils import escape

from lowlevel.safety import LIMITS
from spec.robot import JOINTS, LIMBS

OUT = Path(__file__).resolve().parent.parent / "docs" / "img" / "wiring.svg"

POWER = "#c0392b"
POWER_24V = "#d35400"
POWER_12V = "#8d5524"
POWER_5V = "#b53471"
POWER_COLORS = frozenset({POWER, POWER_24V, POWER_12V, POWER_5V})
POWER_VOLTAGE_BANDS: dict[str, tuple[int, int]] = {
    POWER: (44, 56),
    POWER_24V: (24, 24),
    POWER_12V: (12, 12),
    POWER_5V: (5, 5),
}
CAN, USB, SIGNAL = "#2c6fbb", "#6b6b6b", "#8e44ad"
LEGEND_ENTRIES: tuple[tuple[str, str, str], ...] = (
    (POWER, "Red", "44 to 56 V bus"),
    (POWER_24V, "Orange", "24 V"),
    (POWER_12V, "Brown", "12 V"),
    (POWER_5V, "Rose", "5 V"),
    (CAN, "Blue", "CAN 1 Mbit/s"),
    (USB, "Grey", "USB"),
    (SIGNAL, "Purple", "signal (dashed: safety)"),
)


def legend_text() -> str:
    """Build the wiring diagram legend directly from LEGEND_ENTRIES."""
    return " ".join(f"{name}: {desc}." for _, name, desc in LEGEND_ENTRIES)


class Wire(NamedTuple):
    points: list[tuple[float, float]]
    color: str
    label: str
    dashed: bool = False


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.items: list[str] = []
        self.boxes: dict[str, tuple[float, float, float, float, tuple[str, ...]]] = {}
        """Title: x, y, width, height and the lines under the title. What the tests read."""
        self.wires: list[Wire] = []
        """Each wire's points, colour, label and dashed flag."""

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: tuple[str, ...] = (),
        fill: str = "#f7f7f5",
    ) -> None:
        self.boxes[title] = (x, y, w, h, lines)
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="#333" stroke-width="1.2"/>'
        )
        self.items.append(f'<text x="{x + 8}" y="{y + 18}" font-weight="600">{escape(title)}</text>')
        for i, line in enumerate(lines):
            self.items.append(
                f'<text x="{x + 8}" y="{y + 36 + 15 * i}" font-size="11.5" fill="#444">{escape(line)}</text>'
            )

    def wire(
        self,
        points: list[tuple[float, float]],
        color: str,
        label: str = "",
        dashed: bool = False,
        width: float = 2.2,
        label_pos: tuple[float, float] | None = None,
        label_size: float = 11,
    ) -> None:
        self.wires.append(Wire(points, color, label, dashed))
        path = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(points))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.items.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
        if label:
            if label_pos is None:
                (x0, y0), (x1, y1) = points[len(points) // 2 - 1], points[len(points) // 2]
                lx, ly = (x0 + x1) / 2 + 4, (y0 + y1) / 2 - 4
            else:
                lx, ly = label_pos
            self.items.append(
                f'<text x="{lx}" y="{ly}" font-size="{label_size:g}" fill="{color}">{escape(label)}</text>'
            )

    def text(
        self, x: float, y: float, value: str, size: float = 12, color: str = "#222", weight: str = "400"
    ) -> None:
        self.items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(value)}</text>'
        )

    def _junction_dots(self) -> list[str]:
        """Emit a filled junction dot at every wire endpoint landing strictly inside another wire's segment."""
        segs = [
            (idx, color, a, b)
            for idx, (pts, color, _, _) in enumerate(self.wires)
            for a, b in zip(pts, pts[1:], strict=False)
        ]
        dots: dict[tuple[float, float], str] = {}
        for idx, (pts, color, _, _) in enumerate(self.wires):
            for ex, ey in (pts[0], pts[-1]):
                for o_idx, o_color, (ox0, oy0), (ox1, oy1) in segs:
                    if o_idx == idx:
                        continue
                    on_h = oy0 == oy1 == ey and min(ox0, ox1) < ex < max(ox0, ox1)
                    on_v = ox0 == ox1 == ex and min(oy0, oy1) < ey < max(oy0, oy1)
                    if on_h or on_v:
                        if o_color != color:
                            raise ValueError(
                                f"cross-net T-junction at ({ex:g}, {ey:g}): {color} onto {o_color}"
                            )
                        dots[(ex, ey)] = color
        return [
            f'<circle cx="{x:g}" cy="{y:g}" r="3.8" fill="{color}"/>'
            for (x, y), color in sorted(dots.items())
        ]

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" font-family="Helvetica, Arial, sans-serif" font-size="13">'
            f'<rect width="100%" height="100%" fill="white"/>'
        )
        return head + "".join(self.items) + "".join(self._junction_dots()) + "</svg>\n"


def chains() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for joint in JOINTS:
        out.setdefault(joint.code[:2], []).append(f"{joint.code} id {joint.can_id} {joint.actuator.model}")
    return out


def diagram() -> Svg:
    s = Svg(1600, 1190)
    s.text(56, 30, "tk1 wiring", 20, weight="700")
    s.text(56, 52, legend_text(), 12, "#555")

    s.box(
        56,
        80,
        295,
        70,
        "Battery: two 6S 5000 mAh packs",
        ("in series, 44.4 V nominal, 50.4 V full", "XT90 series lead; a pack alarm on each"),
        "#fdecea",
    )
    s.box(
        56,
        175,
        295,
        62,
        "50 A pack fuse, on +",
        ("Class T JLLN050, 20 kA DC", "bench only: MAXI, 1 kA"),
        "#fdecea",
    )
    s.box(56, 260, 295, 55, "XT90-S power key", ("T06 panel: XT90-S F socket / M key (+ only)",), "#fdecea")
    s.wire([(203, 150), (203, 175)], POWER, "12 AWG", label_pos=(209, 167))
    s.wire([(203, 237), (203, 260)], POWER)
    s.box(
        456,
        80,
        375,
        330,
        "RobStride power board V1.3",
        (
            "BAT in: XT60PW-M (mate: XT60-F)",
            "PRE/DIS_R: 10 ohm 100 W resistor, 3 A fuse",
            "  pre-charges, then dumps regen above 56.4 V",
            "Branches AL, AR, LL, LR: XT30, 15 A each",
            "24 V out (4 A): PC converter",
            "12 V out (2 A): left empty, the dump needs it",
            "5 V out (2 A): the stop chain only",
            "E-stop terminal: closing it cuts all four",
            "  branches in 5 us (C1 tests power-clear/key)",
            "CAN LINK: can4, POWER_ID 0xAA, 120 ohm DIP on",
            "DIP MODE 00 (SEQ0/SEQ1; motors on 1 s after boot)",
            "Set at start by the driver: discharge 50.4 V,",
            f"  branch trip {LIMITS.branch_overcurrent_stand:g} A (legs {LIMITS.branch_overcurrent_legs:g}), RF remote off, reports on",
        ),
        "#fff6e5",
    )
    s.wire([(203, 315), (203, 338), (456, 338)], POWER, "12 AWG, XT90 to XT60", label_pos=(210, 333))
    s.box(
        56,
        360,
        295,
        70,
        "48 V to 12 V servo converter",
        ("Mean Well RSDW60G-12, 18 to 75 V in", "12 V 5 A. Tee after the key, 5 A fuse"),
        "#fdecea",
    )
    s.wire([(404, 338), (404, 395), (351, 395)], POWER, "14 AWG", label_pos=(356, 409))
    s.wire(
        [(56, 395), (14, 395), (14, 1060), (456, 1060)],
        POWER_12V,
        "12 V servo bus",
        label_pos=(260, 1054),
    )
    s.box(
        56,
        460,
        295,
        70,
        "Dump resistor, 10 ohm 100 W",
        ("3 A 58 V MINI fuse in series", "ST-22 cutoffs 1 & 2 strapped to body"),
        "#fdecea",
    )
    s.wire([(351, 488), (422, 488), (422, 385), (456, 385)], POWER)

    limb_y = {"LL": 80, "RL": 275, "LA": 470, "RA": 620}
    hub_channel = {code: f"can{bus - 1}" for code, (bus, _) in LIMBS.items()}
    for code, members in chains().items():
        y = limb_y[code]
        s.box(
            1176,
            y,
            300,
            30 + 15 * len(members),
            {"LL": "Left leg", "RL": "Right leg", "LA": "Left arm", "RA": "Right arm"}[code]
            + f": {hub_channel[code]}",
            tuple(members),
        )
        s.text(1486, y + 34 + 15 * (len(members) - 1), "120 ohm plug", 11, CAN)
        i = list(limb_y).index(code)
        branch = {"LL": "LL", "RL": "LR", "LA": "AL", "RA": "AR"}[code]
        x_turn = 1082 - 12 * i
        s.wire(
            [(831, 120 + 18 * i), (x_turn, 120 + 18 * i), (x_turn, y + 18), (1176, y + 18)],
            POWER,
            f"branch {branch}",
            label_pos=(841, 114.5 + 18 * i),
            label_size=10.5,
        )
    s.text(851, 240, "Each limb is one trunk:", 11, "#555")
    s.text(851, 255, "14 AWG power + CAN pair,", 11, "#555")
    s.text(851, 270, "XT30(2+2) between segments,", 11, "#555")
    s.text(851, 285, "100 mm stub per actuator", 11, "#555")
    s.text(851, 300, "(docs/harness.md).", 11, "#555")

    s.box(
        456,
        455,
        375,
        110,
        "RobStride USB-CAN hub",
        (
            "can0 to can3: limbs, can4: power board",
            "120 ohm DIP on for every channel",
            "USB to the PC's own port, not the hub",
            "GND pins: wired on the bench; robot: section 7",
        ),
        "#e8f0fb",
    )
    for i, code in enumerate(("LL", "RL", "LA", "RA")):
        s.wire(
            [
                (831, 475 + 20 * i),
                (1101 + 12 * i, 475 + 20 * i),
                (1101 + 12 * i, limb_y[code] + 32),
                (1176, limb_y[code] + 32),
            ],
            CAN,
        )
    s.wire([(670, 455), (670, 410)], CAN, "can4", label_pos=(676, 447))

    s.box(
        456,
        605,
        375,
        110,
        "Intel N100 mini PC, Ubuntu 24.04",
        (
            "12 V barrel from the 24 to 12 V converter",
            "USB 1: RealSense D435i (USB 3)",
            "USB 2: stereo camera   USB 3: CAN hub",
            "USB 4: 7-port USB hub",
        ),
        "#eef6ee",
    )
    s.box(56, 590, 295, 50, "24 V to 12 V converter", ("10 A, potted",), "#fdecea")
    s.wire([(526, 410), (526, 435), (438, 435), (438, 615), (351, 615)], POWER_24V, "24 V", label_pos=(490, 429))
    s.wire([(203, 640), (203, 670), (456, 670)], POWER_12V, "12 V", label_pos=(290, 664))
    s.box(
        56,
        715,
        295,
        82,
        "Head",
        (
            "RealSense D435i (depth)",
            "ELP stereo colour pair, 60 mm",
            "iPhone 16 Pro: face, rear LiDAR, USB-C PD",
        ),
        "#eef6ee",
    )
    s.wire([(351, 755), (410, 755), (410, 645), (456, 645)], USB)
    s.box(
        56,
        855,
        295,
        70,
        "USB-C PD module, 20 W: the phone",
        ("from the 24 to 12 V converter's output", "through a 3 A fuse, never the servo bus"),
        "#fdecea",
    )
    s.wire([(372, 670), (372, 890), (351, 890)], POWER_12V, "3 A fuse", label_pos=(315, 847))
    s.wire([(203, 855), (203, 797)], USB, "USB-C PD", label_pos=(209, 830))
    s.box(56, 960, 295, 50, "12 V to 5 V converter, 3 A", ("12 V rail, 3 A fuse: feeds the USB hub only",), "#fdecea")
    s.wire([(392, 670), (392, 985), (351, 985)], POWER_12V, "3 A fuse", label_pos=(332, 952))
    s.wire([(203, 1010), (203, 1030), (426, 1030), (426, 795), (456, 795)], POWER_5V, "5 V", label_pos=(290, 1025))
    s.wire([(626, 565), (626, 605)], USB, "USB", label_pos=(632, 589))
    s.box(
        456,
        755,
        375,
        78,
        "7-port USB hub, 5 V from its own converter",
        (
            "Wrist cameras, left and right",
            "USB speakerphone",
            "USB downstream: IMU bridge & servo adapter",
        ),
        "#eef6ee",
    )
    s.wire([(626, 715), (626, 755)], USB)
    s.box(
        456,
        875,
        375,
        80,
        "IMU bridge: ESP32-C3 + BNO085 (I2C)",
        (
            "GPIO 4: e-stop NC 1   GPIO 6: cutoff 1",
            "GPIO 5: RC receiver ch 5 (RUN ~2000 us)",
            "USB data from 7-port USB hub",
        ),
        "#eef6ee",
    )
    s.wire([(626, 833), (626, 875)], USB)
    s.box(
        456,
        1005,
        375,
        75,
        "Servo adapter (Waveshare, 12 V)",
        (
            "Neck pan 1, neck tilt 2, left gripper 3, right gripper 4",
            "12 V power from RSDW60G-12; USB data from hub",
        ),
        "#eef6ee",
    )
    s.wire([(456, 820), (438, 820), (438, 1028), (456, 1028)], USB)

    s.box(
        885,
        740,
        285,
        72,
        "Stop delay relay: FRM01, 5 V",
        ("on board's 5 V with RC receiver; T1 0.3 s", "CH1: 3.3 kohm pull-down to DC-"),
        "#f4ecf7",
    )
    s.box(
        885,
        890,
        305,
        92,
        "E-stop, 2NC (IDEC XW1E-BV402MFR)",
        (
            "NC 1: GPIO 4 to GND; cutoff 1: GPIO 6 to GND",
            "  each with 3.3 kohm to 3V3 and 100 nF to GND",
            "NC 2: board 5 V in, cutoff 2, RC relay COM",
            "No NO contact. Bench: C3b. Harness: C6",
        ),
        "#f4ecf7",
    )
    s.box(
        1215,
        890,
        365,
        92,
        "RC stop relay",
        (
            "RC receiver ch 5 (RUN ~2000 us, failsafe: stop); GPIO 5",
            "COM from cutoff 2, NO to delay relay trigger (fail-safe)",
            "NC contact: not used",
        ),
        "#f4ecf7",
    )

    # Power board 5 V stop-chain trunk + dotted tees to Stop delay relay, E-stop NC 2, and RC stop relay
    s.wire([(831, 395), (862, 395), (862, 912), (885, 912)], POWER_5V, "5 V", label_pos=(868, 405))
    s.wire([(862, 760), (885, 760)], POWER_5V)
    s.wire([(862, 830), (1235, 830), (1235, 890)], POWER_5V)

    # Hardware stop series loop: E-stop NC 2 -> Dump resistor cutoff 2 -> RC stop relay COM-NO -> Stop delay relay -> Power board
    s.wire(
        [(1038, 982), (1038, 1104), (42, 1104), (42, 515), (56, 515)],
        SIGNAL,
        "NC 2 -> cutoff 2",
        dashed=True,
        label_pos=(890, 1099),
    )
    s.wire(
        [(56, 500), (28, 500), (28, 1126), (1395, 1126), (1395, 982)],
        SIGNAL,
        "cutoff 2 -> RC COM",
        dashed=True,
        label_pos=(1160, 1121),
    )
    s.wire([(1270, 890), (1270, 775), (1170, 775)], SIGNAL, "", dashed=True)
    s.wire([(885, 790), (846, 790), (846, 425), (811, 425), (811, 410)], SIGNAL, "", dashed=True)

    # Software stop sense links to IMU bridge: E-stop NC 1 (GPIO 4), RC ch 5 (GPIO 5), Dump resistor cutoff 1 (GPIO 6)
    s.wire([(885, 938), (831, 938)], SIGNAL, "GPIO 4", dashed=True, label_pos=(838, 952))
    s.wire(
        [(1252, 890), (1252, 854), (770, 854), (770, 875)],
        SIGNAL,
        "ch 5 (GPIO 5)",
        dashed=True,
        label_pos=(910, 849),
    )
    s.wire(
        [(320, 530), (320, 558), (446, 558), (446, 915), (456, 915)],
        SIGNAL,
        "cutoff 1 (GPIO 6)",
        dashed=True,
        label_pos=(326, 552),
    )

    s.text(
        885,
        1144,
        "series loop: 5 V, e-stop NC 2, cutoff 2, RC COM-NO, 0.3 s off-delay relay",
        11,
        SIGNAL,
    )
    s.text(
        885,
        1158,
        "its NC output goes to the board's e-stop terminal",
        11,
        SIGNAL,
    )
    s.text(
        885,
        1172,
        "NC sense inputs to the IMU bridge: e-stop NC 1 and resistor cutoff 1, each on its own pin",
        11,
        SIGNAL,
    )

    return s


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(diagram().render())
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
