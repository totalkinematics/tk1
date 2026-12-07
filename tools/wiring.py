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

    def _junction_dots(self) -> list[str]:
        """Emit a filled junction dot at every wire endpoint landing strictly inside another wire's segment."""
        segs = [
            (idx, color, a, b)
            for idx, (pts, color, _) in enumerate(self.wires)
            for a, b in zip(pts, pts[1:], strict=False)
        ]
        dots: dict[tuple[float, float], str] = {}
        for idx, (pts, color, _) in enumerate(self.wires):
            for ex, ey in (pts[0], pts[-1]):
                for o_idx, o_color, (ox0, oy0), (ox1, oy1) in segs:
                    if o_idx == idx:
                        continue
                    on_h = oy0 == oy1 == ey and min(ox0, ox1) < ex < max(ox0, ox1)
                    on_v = ox0 == ox1 == ex and min(oy0, oy1) < ey < max(oy0, oy1)
                    if on_h or on_v:
                        dots[(ex, ey)] = o_color if o_color == color else color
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
    s = Svg(1580, 1080)
    s.text(36, 30, "tk1 wiring", 20, weight="700")
    s.text(
        36,
        52,
        "Red: 44 to 56 V bus. Orange: 24 V. Brown: 12 V. Rose: 5 V. Blue: CAN 1 Mbit/s. Grey: USB. Purple: signal (dashed: safety).",
        12,
        "#555",
    )

    s.box(
        36,
        80,
        295,
        70,
        "Battery: two 6S 5000 mAh packs",
        ("in series, 44.4 V nominal, 50.4 V full", "XT90 series lead; a pack alarm on each"),
        "#fdecea",
    )
    s.box(
        36,
        175,
        295,
        62,
        "50 A pack fuse, on +",
        ("Class T JLLN050, 20 kA DC", "bench only: MAXI, 1 kA"),
        "#fdecea",
    )
    s.box(36, 260, 295, 55, "XT90-S power key", ("back panel. Pull it to switch off.",), "#fdecea")
    s.wire([(183, 150), (183, 175)], POWER, "12 AWG", label_pos=(189, 167))
    s.wire([(183, 237), (183, 260)], POWER)
    s.box(
        436,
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
    s.wire([(183, 315), (183, 338), (436, 338)], POWER, "12 AWG, XT90 to XT60", label_pos=(190, 333))
    s.box(
        36,
        360,
        295,
        70,
        "48 V to 12 V servo converter",
        ("Mean Well RSDW60G-12, 18 to 75 V in", "12 V 5 A. Tee after the key, 5 A fuse"),
        "#fdecea",
    )
    s.wire([(384, 338), (384, 395), (331, 395)], POWER, "14 AWG", label_pos=(336, 409))
    s.wire(
        [(36, 395), (16, 395), (16, 1058), (560, 1058), (560, 950)],
        POWER_12V,
        "12 V servo bus",
        label_pos=(420, 1052),
    )
    s.box(36, 460, 295, 55, "Dump resistor, 10 ohm 100 W", ("3 A 58 V MINI fuse in series",), "#fdecea")
    s.wire([(331, 488), (402, 488), (402, 385), (436, 385)], POWER)

    limb_y = {"LL": 80, "RL": 290, "LA": 500, "RA": 685}
    hub_channel = {code: f"can{bus - 1}" for code, (bus, _) in LIMBS.items()}
    for code, members in chains().items():
        y = limb_y[code]
        s.box(
            1156,
            y,
            300,
            30 + 15 * len(members),
            {"LL": "Left leg", "RL": "Right leg", "LA": "Left arm", "RA": "Right arm"}[code]
            + f": {hub_channel[code]}",
            tuple(members),
        )
        s.text(1466, y + 34 + 15 * (len(members) - 1), "120 ohm plug", 11, CAN)
        i = list(limb_y).index(code)
        branch = {"LL": "LL", "RL": "LR", "LA": "AL", "RA": "AR"}[code]
        x_turn = 1062 - 12 * i
        s.wire([(811, 120 + 18 * i), (x_turn, 120 + 18 * i), (x_turn, y + 18), (1156, y + 18)], POWER)
        s.text(821, 116 + 18 * i, f"branch {branch}", 10.5, POWER)
    s.text(831, 240, "Each limb is one trunk:", 11, "#555")
    s.text(831, 255, "14 AWG power + CAN pair,", 11, "#555")
    s.text(831, 270, "XT30(2+2) between segments,", 11, "#555")
    s.text(831, 285, "100 mm stub per actuator", 11, "#555")
    s.text(831, 300, "(docs/harness.md).", 11, "#555")

    s.box(
        436,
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
                (811, 490 + 20 * i),
                (1081 + 12 * i, 490 + 20 * i),
                (1081 + 12 * i, limb_y[code] + 32),
                (1156, limb_y[code] + 32),
            ],
            CAN,
        )
    s.wire([(650, 470), (650, 410)], CAN)
    s.text(656, 462, "can4", 11, CAN)

    s.box(
        436,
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
    s.box(36, 640, 295, 50, "24 V to 12 V converter", ("10 A, potted",), "#fdecea")
    s.wire([(506, 410), (506, 440), (418, 440), (418, 665), (331, 665)], POWER_24V)
    s.text(470, 434, "24 V", 11, POWER_24V)
    s.wire([(183, 690), (183, 720), (436, 720)], POWER_12V, "12 V", label_pos=(280, 714))
    s.box(
        36,
        870,
        295,
        70,
        "USB-C PD module, 20 W: the phone",
        ("from the 24 to 12 V converter's output", "through a 3 A fuse, never the servo bus"),
        "#fdecea",
    )
    s.wire([(352, 720), (352, 905), (331, 905)], POWER_12V, "3 A fuse", label_pos=(294, 862))
    s.box(36, 965, 295, 50, "12 V to 5 V converter, 3 A", ("12 V rail, 3 A fuse: feeds the USB hub only",), "#fdecea")
    s.wire([(372, 720), (372, 990), (331, 990)], POWER_12V, "3 A fuse", label_pos=(312, 957))
    s.wire([(183, 1015), (183, 1034), (410, 1034), (410, 930), (436, 930)], POWER_5V, "5 V", label_pos=(280, 1029))
    s.wire([(606, 590), (606, 640)], USB, "USB")
    s.box(
        436,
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
    s.wire([(666, 750), (666, 800)], USB)
    s.box(36, 770, 295, 70, "Head", ("RealSense D435i (depth)", "ELP stereo colour pair, 60 mm"), "#eef6ee")
    s.wire([(331, 800), (392, 800), (392, 700), (436, 700)], USB)

    s.box(
        851,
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
        1181,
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
    s.wire([(1156, 921), (1181, 921)], SIGNAL, "", dashed=True)
    s.wire([(1368, 875), (1368, 825), (993, 825), (993, 807)], SIGNAL, "", dashed=True)
    s.wire([(851, 775), (826, 775), (826, 430), (791, 430), (791, 410)], SIGNAL, "", dashed=True)
    s.wire([(811, 395), (842, 395), (842, 755), (851, 755)], POWER_5V, "5 V", label_pos=(848, 405))
    s.text(
        851,
        846,
        "series loop: 5 V, e-stop NC 2, cutoff 2, RC COM-NO, 0.3 s off-delay relay",
        11,
        SIGNAL,
    )
    s.text(
        851,
        861,
        "its NC output goes to the board's e-stop terminal",
        11,
        SIGNAL,
    )
    s.box(
        851,
        735,
        285,
        72,
        "Stop delay relay: FRM01, 5 V",
        ("on board's 5 V with RC receiver; T1 0.3 s", "CH1: 3.3 kohm pull-down to DC-"),
        "#f4ecf7",
    )
    s.wire([(851, 935), (811, 935)], SIGNAL, "", dashed=True)
    s.text(
        851,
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
