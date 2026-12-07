"""The Total Kinematics mark, the founder's sketch cleaned up: two strokes that cross twice.

Each stroke starts high on one side, bends once on the other side, and ends low on the side it started.
Crossed, the two close a diamond between their crossings. The mark is abstract. The cleanup is symmetry,
smooth curves, one stroke weight and round ends. The wordmark is Inter (SIL Open Font License), converted
to outlines so it renders the same everywhere.

Usage: uv run --extra cad python -m tools.brand    writes assets/brand/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

OUT = Path(__file__).resolve().parent.parent / "assets" / "brand"
FONT_ENV = "TK1_BRAND_FONT"
FONT_CANDIDATES: tuple[Path, ...] = (
    Path.home() / "Library" / "Fonts" / "Inter-Regular.ttf",
    Path("/Library/Fonts/Inter-Regular.ttf"),
    Path.home() / ".local" / "share" / "fonts" / "Inter-Regular.ttf",
    Path("/usr/share/fonts/truetype/inter/Inter-Regular.ttf"),
    Path("/usr/share/fonts/opentype/inter/Inter-Regular.otf"),
    Path("/usr/share/fonts/inter/Inter-Regular.ttf"),
)


def resolve_font(font: Path | None = None) -> Path | None:
    """Locate Inter-Regular across macOS/Linux font directories or TK1_BRAND_FONT (Audit 2026-12-07, TK1-SPEC-CAD-21)."""
    if font is not None:
        return font if font.exists() else None
    override = os.environ.get(FONT_ENV)
    if override:
        path = Path(override).expanduser()
        return path if path.exists() else None
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    try:
        found = Path(findfont(FontProperties(family="Inter"), fallback_to_default=False))
        if found.exists():
            return found
    except ValueError:
        pass
    return None


FONT = resolve_font() or FONT_CANDIDATES[0]

INK = "#15171c"
PAPER = "#ffffff"

STROKE = 20.0
ICON_STROKE = 36.0
"""Stroke widths for the mark and for the icon, which is shown small. The mark is about 400 units wide."""
BEND = 22.0
"""Radius over which each stroke's bend is rounded, as the pen rounded it."""

Quad = tuple[np.ndarray, np.ndarray, np.ndarray]
"""A quadratic Bezier curve: start, control, end."""


def _fmt(value: float) -> str:
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _point(curve: Quad, t: float | np.ndarray) -> np.ndarray:
    p0, p1, p2 = curve
    t = np.asarray(t, dtype=float)[..., None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def _split(curve: Quad, t: float) -> tuple[Quad, Quad]:
    p0, p1, p2 = curve
    a, b = p0 + t * (p1 - p0), p1 + t * (p2 - p1)
    m = a + t * (b - a)
    return (p0, a, m), (m, b, p2)


def _parameter_at(curve: Quad, centre: np.ndarray, radius: float) -> float:
    """The parameter where `curve` crosses the circle of `radius` about `centre`, one end inside it."""
    ts = np.linspace(0.0, 1.0, 4001)
    outside = np.linalg.norm(_point(curve, ts) - centre, axis=1) > radius
    return float(ts[np.flatnonzero(outside[1:] != outside[:-1])[0]])


def stroke(side: float) -> list[Quad]:
    """One of the mark's two strokes, y up, as three quadratic curves. side = 1 starts at the upper left.

    The points are a least-squares fit of a left-right symmetric pair of strokes to the ink in the sketch.
    The upper curve leaves its end level and runs nearly straight into the bend; the lower one leaves the
    bend shallow and steepens to its end.
    """
    top = np.array([-179.0 * side, 156.0])
    bend = np.array([122.0 * side, 0.0])
    end = np.array([-163.0 * side, -300.0])
    upper: Quad = (top, np.array([-137.0 * side, 170.0]), bend)
    lower: Quad = (bend, np.array([-82.0 * side, -142.0]), end)
    first, _ = _split(upper, _parameter_at(upper, bend, BEND))
    _, last = _split(lower, _parameter_at(lower, bend, BEND))
    return [first, (first[2], bend, last[0]), last]


def mark_elements(width: float, ink: str) -> tuple[list[str], tuple[float, float, float, float]]:
    """SVG elements of the mark in page coordinates (y down), and its bounding box (x0, y0, x1, y1)."""
    items, points = [], []
    for side in (1.0, -1.0):
        curves = stroke(side)
        flip = np.array([1.0, -1.0])
        d = f"M{_fmt(curves[0][0][0])},{_fmt(-curves[0][0][1])}"
        for _, control, end in curves:
            (cx, cy), (ex, ey) = control * flip, end * flip
            d += f" Q{_fmt(cx)},{_fmt(cy)} {_fmt(ex)},{_fmt(ey)}"
        items.append(
            f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="{_fmt(width)}" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )
        points += [_point(curve, np.linspace(0.0, 1.0, 64)) * flip for curve in curves]
    points = np.vstack(points)
    pad = width / 2.0
    (x0, y0), (x1, y1) = points.min(axis=0) - pad, points.max(axis=0) + pad
    return items, (float(x0), float(y0), float(x1), float(y1))


def text_outline(text: str, size: float, tracking: float, font_path: Path | None = None) -> tuple[str, float, float]:
    """SVG path data for `text` in Inter at `size` units, letters spaced by `tracking` em. Returns (d, width, cap height)."""
    resolved = resolve_font(font_path) or FONT
    font = FT2Font(str(resolved))
    font.set_size(size, 72)
    props = FontProperties(fname=str(resolved))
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


def mark_svg(width: float, ink: str, background: str | None, square: bool = False) -> str:
    items, (x0, y0, x1, y1) = mark_elements(width, ink)
    w, h = x1 - x0, y1 - y0
    if square:
        side = max(w, h) * 1.12
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (cx - side / 2, cy - side / 2, side, side)
        return svg(512, 512, items, background, box)
    return svg(w / 2, h / 2, items, background, (x0, y0, w, h))


def lockup(horizontal: bool, ink: str, background: str | None) -> str:
    items, (x0, y0, x1, y1) = mark_elements(STROKE, ink)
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


def product_label(ink: str) -> str:
    """'tk1' set in the same typeface, for the robot's own documents."""
    d, width, cap = text_outline("tk1", 200.0, 0.12)
    pad = 20.0
    return svg(
        (width + 2 * pad) / 2,
        (cap + 2 * pad) / 2,
        [f'<path transform="translate({pad},{cap + pad})" d="{d}" fill="{ink}"/>'],
        None,
        (0, 0, width + 2 * pad, cap + 2 * pad),
    )


def main() -> int:
    font_path = resolve_font()
    if font_path is None:
        print(f"Inter font not found (set {FONT_ENV} or install Inter from rsms.me/inter and run again).")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "tk-mark.svg": mark_svg(STROKE, INK, None),
        "tk-mark-reverse.svg": mark_svg(STROKE, PAPER, INK),
        "tk-icon.svg": mark_svg(ICON_STROKE, INK, PAPER, square=True),
        "tk-icon-reverse.svg": mark_svg(ICON_STROKE, PAPER, INK, square=True),
        "total-kinematics-horizontal.svg": lockup(True, INK, None),
        "total-kinematics-horizontal-reverse.svg": lockup(True, PAPER, INK),
        "total-kinematics-stacked.svg": lockup(False, INK, None),
        "tk1.svg": product_label(INK),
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
