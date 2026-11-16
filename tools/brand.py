"""The Total Kinematics mark: the TK1 in a T-pose, drawn as a kinematic diagram from its own spec.

Every link length and joint position comes from spec.robot, so the mark is the robot, not a picture of a
robot. Joints are revolute rings, links are one stroke weight, and the stereo eyes carry the one accent.
The wordmark is Inter (SIL Open Font License), converted to outlines so it renders the same everywhere.

Usage: uv run --extra cad python -m tools.brand    writes assets/brand/
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

from spec.robot import DIMENSIONS as D

OUT = Path(__file__).resolve().parent.parent / "assets" / "brand"
FONT = Path.home() / "Library" / "Fonts" / "Inter-Regular.ttf"

INK = "#15171c"
ACCENT = "#2e5bff"
PAPER = "#ffffff"


@dataclass(frozen=True)
class Style:
    stroke: float
    ring: float
    """Outer radius of a joint ring."""
    detail: bool
    """False for small sizes: no elbow or wrist rings, no knee rings."""


FULL = Style(stroke=32.0, ring=0.0, detail=True)
SMALL = Style(stroke=62.0, ring=0.0, detail=False)


def skeleton() -> dict[str, object]:
    """Joint positions in mm, front view: x to the robot's left on the page's right, y up, origin between the hips."""
    mm = 1000.0
    shoulder_y = D.hip_to_shoulder * mm
    shoulder_x = D.shoulder_width * mm / 2.0
    elbow = shoulder_x + D.upper_arm * mm
    wrist = elbow + D.elbow_to_wrist * mm
    hand = elbow + D.elbow_to_grip * mm
    hip_x = D.hip_spacing * mm / 2.0
    knee_y = -D.thigh * mm
    ankle_y = knee_y - D.shin * mm
    sole_y = ankle_y - D.ankle_height * mm
    neck_y = (D.hip_to_shoulder + D.shoulder_to_neck) * mm
    tilt_y = neck_y + D.neck_to_tilt * mm
    return {
        "shoulder": (shoulder_x, shoulder_y),
        "elbow": (elbow, shoulder_y),
        "wrist": (wrist, shoulder_y),
        "hand": (hand, shoulder_y),
        "hip": (hip_x, 0.0),
        "knee": (hip_x, knee_y),
        "ankle": (hip_x, ankle_y),
        "sole": sole_y,
        "torso": (126.0, 60.0, shoulder_y + 50.0),
        "neck": neck_y,
        "head": (56.0, tilt_y + 5.0, tilt_y + 64.0),
        "eyes": (D.eye_baseline * mm / 2.0, tilt_y + D.eye_height * mm),
    }


def _fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _rounded_trapezoid(top_half: float, bottom_half: float, top: float, bottom: float, radius: float) -> str:
    """Path data for a trapezoid with circular-arc corners, page coordinates (y down), symmetric about x = 0."""
    corners = [(-top_half, -top), (top_half, -top), (bottom_half, -bottom), (-bottom_half, -bottom)]
    parts = []
    n = len(corners)
    for i in range(n):
        prev_, here, next_ = np.array(corners[i - 1]), np.array(corners[i]), np.array(corners[(i + 1) % n])
        a = here + (prev_ - here) / np.linalg.norm(prev_ - here) * radius
        b = here + (next_ - here) / np.linalg.norm(next_ - here) * radius
        parts.append(
            f"{'M' if i == 0 else 'L'}{_fmt(a[0])},{_fmt(a[1])} Q{_fmt(here[0])},{_fmt(here[1])} {_fmt(b[0])},{_fmt(b[1])}"
        )
    return " ".join(parts) + " Z"


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise (monotone chain)."""
    pts = sorted(map(tuple, points))

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def tapered(a: tuple[float, float], b: tuple[float, float], width_a: float, width_b: float, fill: str) -> str:
    """A link that narrows from `a` to `b`: the hull of two discs, page coordinates (y down)."""
    angles = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    pa = np.array([a[0], -a[1]]) + ring * width_a / 2
    pb = np.array([b[0], -b[1]]) + ring * width_b / 2
    hull = _hull(np.vstack([pa, pb]))
    d = "M" + " L".join(f"{_fmt(x)},{_fmt(y)}" for x, y in hull) + " Z"
    return f'<path d="{d}" fill="{fill}"/>'


def mark_elements(
    style: Style, ink: str, accent: str, paper: str
) -> tuple[list[str], tuple[float, float, float, float]]:
    """SVG elements of the mark in page coordinates, and its bounding box (x0, y0, x1, y1).

    The TK1 in a T-pose: a solid chassis, a head whose visor is the stereo eye band, and tapered links with a
    gap at every joint, standing on a ground line as wide as its reach. Proportions are the TK1's.
    """
    del paper
    s = skeleton()
    w = style.stroke
    gap = w * 0.7
    items: list[str] = []

    shoulder_y = s["shoulder"][1]
    elbow_x, hand_x = s["elbow"][0], s["hand"][0]
    hip_x = s["hip"][0]
    knee_y, sole = s["knee"][1], s["sole"]

    top = shoulder_y + w * 0.55
    bottom = 0.0
    top_half = s["torso"][0] * 0.94
    bottom_half = hip_x * 0.95
    items.append(
        f'<path d="{_rounded_trapezoid(top_half, bottom_half, top, bottom, w * 1.15)}" fill="{ink}"/>'
    )

    head_half, head_bottom, head_top = s["head"]
    head_h = (head_top - head_bottom) * 1.08
    head_bottom = top + gap * 1.1
    head_top = head_bottom + head_h
    head_half *= 1.08
    items.append(
        f'<rect x="{_fmt(-head_half)}" y="{_fmt(-head_top)}" width="{_fmt(2 * head_half)}" height="{_fmt(head_h)}" '
        f'rx="{_fmt(head_h * 0.42)}" fill="{ink}"/>'
    )
    visor_h = max(w * 0.3, 9.0)
    visor_w = head_half * 1.3
    visor_y = head_bottom + head_h * 0.55
    items.append(
        f'<rect x="{_fmt(-visor_w / 2)}" y="{_fmt(-visor_y - visor_h / 2)}" width="{_fmt(visor_w)}" height="{_fmt(visor_h)}" '
        f'rx="{_fmt(visor_h / 2)}" fill="{accent}"/>'
    )

    arm_y = shoulder_y
    leg_top = bottom - gap - w * 0.69
    ground = sole
    for side in (-1, 1):
        shoulder_end = top_half + gap + w * 0.5
        if style.detail:
            items.append(
                tapered(
                    (side * shoulder_end, arm_y),
                    (side * (elbow_x - gap / 2 - w * 0.42), arm_y),
                    w,
                    w * 0.84,
                    ink,
                )
            )
            items.append(
                tapered(
                    (side * (elbow_x + gap / 2 + w * 0.42), arm_y),
                    (side * (hand_x - w * 0.33), arm_y),
                    w * 0.84,
                    w * 0.66,
                    ink,
                )
            )
            items.append(
                tapered(
                    (side * hip_x, leg_top),
                    (side * hip_x, knee_y + gap / 2 + w * 0.6),
                    w * 1.38,
                    w * 1.1,
                    ink,
                )
            )
            items.append(
                tapered(
                    (side * hip_x, knee_y - gap / 2 - w * 0.55),
                    (side * hip_x, ground + gap + w * 0.45),
                    w * 1.1,
                    w * 0.88,
                    ink,
                )
            )
        else:
            items.append(
                tapered((side * shoulder_end, arm_y), (side * (hand_x - w * 0.4), arm_y), w, w * 0.8, ink)
            )
            items.append(
                tapered(
                    (side * hip_x, leg_top), (side * hip_x, ground + gap + w * 0.45), w * 1.05, w * 0.9, ink
                )
            )
    rule = max(w * 0.22, 6.0)
    items.append(
        f'<rect x="{_fmt(-hand_x)}" y="{_fmt(-ground - rule / 2)}" width="{_fmt(2 * hand_x)}" height="{_fmt(rule)}" '
        f'rx="{_fmt(rule / 2)}" fill="{ink}"/>'
    )

    pad = w
    box = (-hand_x - pad, -head_top - pad, hand_x + pad, -ground + pad)
    return items, box


def text_outline(text: str, size: float, tracking: float) -> tuple[str, float, float]:
    """SVG path data for `text` in Inter at `size` units, letters spaced by `tracking` em. Returns (d, width, cap height)."""
    font = FT2Font(str(FONT))
    font.set_size(size, 72)
    props = FontProperties(fname=str(FONT))
    pieces = []
    x = 0.0
    for char in text:
        glyph = font.load_char(ord(char))
        advance = glyph.linearHoriAdvance / 65536.0
        if char != " ":
            path = TextPath((x, 0.0), char, size=size, prop=props)
            for vertices, code in path.iter_segments(curves=True, simplify=False):
                points = vertices.reshape(-1, 2)
                coords = " ".join(f"{_fmt(px)},{_fmt(-py)}" for px, py in points)
                command = {
                    MplPath.MOVETO: "M",
                    MplPath.LINETO: "L",
                    MplPath.CURVE3: "Q",
                    MplPath.CURVE4: "C",
                    MplPath.CLOSEPOLY: "Z",
                }[code]
                pieces.append("Z" if command == "Z" else f"{command}{coords}")
        x += advance + tracking * size
    width = x - tracking * size
    cap = TextPath((0, 0), "H", size=size, prop=props).get_extents().height
    return " ".join(pieces), width, cap


def svg(
    width: float,
    height: float,
    body: list[str],
    background: str | None = None,
    viewbox: tuple[float, float, float, float] | None = None,
) -> str:
    x0, y0, w, h = viewbox if viewbox else (0.0, 0.0, width, height)
    bg = (
        f'<rect x="{_fmt(x0)}" y="{_fmt(y0)}" width="{_fmt(w)}" height="{_fmt(h)}" fill="{background}"/>'
        if background
        else ""
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{_fmt(x0)} {_fmt(y0)} {_fmt(w)} {_fmt(h)}" '
        f'width="{_fmt(width)}" height="{_fmt(height)}">{bg}{"".join(body)}</svg>\n'
    )


def mark_svg(
    style: Style, ink: str, accent: str, paper: str, background: str | None, square: bool = False
) -> str:
    items, (x0, y0, x1, y1) = mark_elements(style, ink, accent, paper)
    w, h = x1 - x0, y1 - y0
    if square:
        side = max(w, h) * 1.12
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (cx - side / 2, cy - side / 2, side, side)
        return svg(512, 512, items, background, box)
    return svg(w / 2, h / 2, items, background, (x0, y0, w, h))


def lockup(horizontal: bool, ink: str, accent: str, paper: str, background: str | None) -> str:
    items, (x0, y0, x1, y1) = mark_elements(FULL, ink, accent, paper)
    mark_w, mark_h = x1 - x0, y1 - y0
    words, words_w, cap = text_outline("TOTAL KINEMATICS", 150.0, 0.22)
    if horizontal:
        gap = 150.0
        scale = 0.3 * mark_h / cap
        tx = x1 + gap
        ty = (y0 + y1) / 2 + cap * scale / 2
        body = items + [
            f'<path transform="translate({_fmt(tx)},{_fmt(ty)}) scale({scale:.4f})" d="{words}" fill="{ink}"/>'
        ]
        pad = 60.0
        box = (x0 - pad, y0 - pad, mark_w + gap + words_w * scale + 2 * pad, mark_h + 2 * pad)
    else:
        scale = 0.92 * mark_w / words_w
        gap = 170.0
        tx = (x0 + x1) / 2 - words_w * scale / 2
        ty = y1 + gap + cap * scale
        body = items + [
            f'<path transform="translate({_fmt(tx)},{_fmt(ty)}) scale({scale:.4f})" d="{words}" fill="{ink}"/>'
        ]
        pad = 80.0
        box = (x0 - pad, y0 - pad, mark_w + 2 * pad, mark_h + gap + cap * scale + 2 * pad)
    return svg(box[2] / 3, box[3] / 3, body, background, box)


def product_label(ink: str, accent: str) -> str:
    """'TK1' set in the same typeface, for the robot's own documents."""
    d, width, cap = text_outline("TK1", 200.0, 0.12)
    pad = 20.0
    return svg(
        (width + 2 * pad) / 2,
        (cap + 2 * pad) / 2,
        [f'<path transform="translate({pad},{cap + pad})" d="{d}" fill="{ink}"/>'],
        None,
        (0, 0, width + 2 * pad, cap + 2 * pad),
    )


def main() -> int:
    if not FONT.exists():
        print(f"{FONT} is missing. Install Inter (rsms.me/inter) and run again.")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "tk-mark.svg": mark_svg(FULL, INK, ACCENT, PAPER, None),
        "tk-mark-reverse.svg": mark_svg(FULL, PAPER, ACCENT, INK, INK),
        "tk-icon.svg": mark_svg(SMALL, INK, ACCENT, PAPER, PAPER, square=True),
        "tk-icon-reverse.svg": mark_svg(SMALL, PAPER, ACCENT, INK, INK, square=True),
        "total-kinematics-horizontal.svg": lockup(True, INK, ACCENT, PAPER, None),
        "total-kinematics-horizontal-reverse.svg": lockup(True, PAPER, ACCENT, INK, INK),
        "total-kinematics-stacked.svg": lockup(False, INK, ACCENT, PAPER, None),
        "tk1.svg": product_label(INK, ACCENT),
    }
    for name, text in files.items():
        (OUT / name).write_text(text)
    import pymupdf

    for name in (
        "tk-mark.svg",
        "tk-icon.svg",
        "total-kinematics-horizontal.svg",
        "total-kinematics-stacked.svg",
        "tk-mark-reverse.svg",
    ):
        page = pymupdf.open(str(OUT / name))[0]
        zoom = 2048 / max(page.rect.width, page.rect.height)
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True).save(
            str(OUT / name.replace(".svg", ".png"))
        )
    print("\n".join(str(OUT / name) for name in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
