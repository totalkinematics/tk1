"""Draw the wiring diagram as SVG. Writes docs/img/wiring.svg.

The diagram is generated rather than hand-drawn so that CAN channels, IDs and joint codes come from
spec.robot and cannot disagree with the driver.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from lowlevel.safety import LIMITS
from spec.robot import JOINTS, LIMBS

OUT = Path(__file__).resolve().parent.parent / "docs" / "img" / "wiring.svg"

POWER, CAN, USB, SIGNAL = "#c0392b", "#2c6fbb", "#6b6b6b", "#8e44ad"


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.items: list[str] = []
        self.boxes: dict[str, tuple[float, float, float, float, tuple[str, ...]]] = {}
        """Title: x, y, width, height and the lines under the title. What the tests read."""
        self.wires: list[tuple[list[tuple[float, float]], str, str]] = []
        """Each wire's points, colour and label."""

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
    ) -> None:
        self.wires.append((points, color, label))
        path = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(points))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.items.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
        if label:
            if label_pos is None:
                (x0, y0), (x1, y1) = points[len(points) // 2 - 1], points[len(points) // 2]
                lx, ly = (x0 + x1) / 2 + 4, (y0 + y1) / 2 - 4
            else:
                lx, ly = label_pos
            self.items.append(f'<text x="{lx}" y="{ly}" font-size="11" fill="{color}">{escape(label)}</text>')

    def text(
        self, x: float, y: float, value: str, size: float = 12, color: str = "#222", weight: str = "400"
    ) -> None:
        self.items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(value)}</text>'
        )

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" font-family="Helvetica, Arial, sans-serif" font-size="13">'
            f'<rect width="100%" height="100%" fill="white"/>'
        )
        return head + "".join(self.items) + "</svg>\n"


def chains() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for joint in JOINTS:
        out.setdefault(joint.code[:2], []).append(f"{joint.code} id {joint.can_id} {joint.actuator.model}")
    return out


def diagram() -> Svg:
    s = Svg(1560, 1080)
    s.text(20, 30, "tk1 wiring", 20, weight="700")
    s.text(
        20,
        52,
        "Red: 44 to 50 V power. Blue: CAN at 1 Mbit/s. Grey: USB. Purple: low-voltage signal. Dashed: safety circuit.",
        12,
        "#555",
    )

    s.box(
        20,
        80,
        295,
        70,
        "Battery: two 6S 5000 mAh packs",
        ("in series, 44.4 V nominal, 50.4 V full", "XT90 series lead; a pack alarm on each"),
        "#fdecea",
    )
    s.box(
        20,
        185,
        295,
        62,
        "50 A pack fuse, on +",
        ("Class T JLLN050, 20 kA DC", "bench only: MAXI, 1 kA"),
        "#fdecea",
    )
    s.box(20, 270, 295, 55, "XT90-S power key", ("back panel. Pull it to switch off.",), "#fdecea")
    s.wire([(165, 150), (165, 185)], POWER, "12 AWG")
    s.wire([(165, 247), (165, 270)], POWER)
    s.box(
        420,
        80,
        375,
        330,
        "RobStride power board V1.3",
        (
            "BAT in: XT60",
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
    s.wire([(165, 325), (165, 360), (420, 360)], POWER, "12 AWG, XT90 to XT60")
    s.box(20, 380, 295, 55, "Dump resistor, 10 ohm 100 W", ("3 A 58 V MINI fuse in series",), "#fdecea")
    s.wire([(315, 400), (420, 400)], POWER)
    s.box(
        20,
        470,
        295,
        70,
        "48 V to 12 V servo converter",
        ("Mean Well RSDW60G-12, 18 to 75 V in", "12 V 5 A. Tee after the key, 5 A fuse"),
        "#fdecea",
    )
    s.wire([(370, 360), (370, 500), (315, 500)], POWER, "14 AWG")
    s.wire(
        [(165, 540), (165, 600), (405, 600), (405, 840), (420, 840)],
        POWER,
        "12 V servo bus",
        label_pos=(180, 594),
    )

    limb_y = {"LL": 80, "RL": 290, "LA": 500, "RA": 685}
    hub_channel = {code: f"can{bus - 1}" for code, (bus, _) in LIMBS.items()}
    for code, members in chains().items():
        y = limb_y[code]
        s.box(
            1140,
            y,
            300,
            30 + 15 * len(members),
            {"LL": "Left leg", "RL": "Right leg", "LA": "Left arm", "RA": "Right arm"}[code]
            + f": {hub_channel[code]}",
            tuple(members),
        )
        s.text(1450, y + 34 + 15 * (len(members) - 1), "120 ohm plug", 11, CAN)
        i = list(limb_y).index(code)
        branch = {"LL": "LL", "RL": "LR", "LA": "AL", "RA": "AR"}[code]
        s.wire(
            [(795, 120 + 18 * i), (1010 + 12 * i, 120 + 18 * i), (1010 + 12 * i, y + 18), (1140, y + 18)], POWER
        )
        s.text(805, 116 + 18 * i, f"branch {branch}", 10.5, POWER)
    s.text(815, 240, "Each limb is one trunk:", 11, "#555")
    s.text(815, 255, "14 AWG power + CAN pair,", 11, "#555")
    s.text(815, 270, "XT30(2+2) between segments,", 11, "#555")
    s.text(815, 285, "100 mm stub per actuator", 11, "#555")
    s.text(815, 300, "(docs/harness.md).", 11, "#555")

    s.box(
        420,
        470,
        375,
        120,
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
                (795, 490 + 20 * i),
                (1065 + 12 * i, 490 + 20 * i),
                (1065 + 12 * i, limb_y[code] + 32),
                (1140, limb_y[code] + 32),
            ],
            CAN,
        )
    s.wire([(490, 470), (490, 410)], CAN)
    s.text(496, 462, "can4", 11, CAN)

    s.box(
        420,
        640,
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
    s.box(20, 640, 295, 50, "24 V to 12 V converter", ("10 A, potted",), "#fdecea")
    s.wire([(590, 410), (590, 440), (355, 440), (355, 665), (315, 665)], POWER)
    s.text(555, 434, "24 V", 11, POWER)
    s.wire([(165, 690), (165, 720), (420, 720)], POWER, "12 V")
    s.box(
        20,
        870,
        295,
        70,
        "USB-C PD module, 20 W: the phone",
        ("from the 24 to 12 V converter's output", "through a 3 A fuse, never the servo bus"),
        "#fdecea",
    )
    s.wire([(332, 720), (332, 905), (315, 905)], POWER, "3 A fuse", label_pos=(278, 862))
    s.box(20, 965, 295, 50, "12 V to 5 V converter, 3 A", ("12 V rail, 3 A fuse: feeds the USB hub only",), "#fdecea")
    s.wire([(350, 720), (350, 990), (315, 990)], POWER, "3 A fuse", label_pos=(295, 957))
    s.wire([(165, 1015), (165, 1038), (395, 1038), (395, 930), (420, 930)], POWER, "5 V")
    s.wire([(590, 590), (590, 640)], USB, "USB")
    s.box(
        420,
        800,
        375,
        150,
        "7-port USB hub, 5 V from its own converter",
        (
            "IMU bridge: ESP32-C3 + BNO085 (I2C)",
            "Servo adapter: neck pan 1, neck tilt 2,",
            "  left gripper 3, right gripper 4",
            "Wrist cameras, left and right",
            "USB speakerphone",
        ),
        "#eef6ee",
    )
    s.wire([(650, 750), (650, 800)], USB)
    s.box(20, 770, 295, 70, "Head", ("RealSense D435i (depth)", "ELP stereo colour pair, 60 mm"), "#eef6ee")
    s.wire([(315, 800), (360, 800), (360, 700), (420, 700)], USB)

    s.box(
        835,
        875,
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
        1165,
        875,
        375,
        92,
        "RC stop relay",
        (
            "RC receiver ch 5 (RUN ~2000 us, failsafe: stop); GPIO 5",
            "COM from cutoff 2, NO to delay relay trigger (fail-safe)",
            "NC contact: not used",
        ),
        "#f4ecf7",
    )
    s.wire([(1140, 921), (1165, 921)], SIGNAL, "", dashed=True)
    s.wire([(1352, 875), (1352, 825), (977, 825), (977, 807)], SIGNAL, "", dashed=True)
    s.wire([(835, 775), (825, 775), (825, 430), (775, 430), (775, 410)], SIGNAL, "", dashed=True)
    s.wire([(795, 395), (810, 395), (810, 755), (835, 755)], POWER, "5 V", label_pos=(816, 405))
    s.text(
        835,
        846,
        "series loop: 5 V, e-stop NC 2, cutoff 2, RC COM-NO, 0.3 s off-delay relay",
        11,
        SIGNAL,
    )
    s.text(
        835,
        861,
        "its NC output goes to the board's e-stop terminal",
        11,
        SIGNAL,
    )
    s.box(
        835,
        735,
        285,
        72,
        "Stop delay relay: FRM01, 5 V",
        ("on board's 5 V with RC receiver; T1 0.3 s", "CH1: 3.3 kohm pull-down to DC-"),
        "#f4ecf7",
    )
    s.wire([(835, 935), (795, 935)], SIGNAL, "", dashed=True)
    s.text(
        835,
        995,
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
