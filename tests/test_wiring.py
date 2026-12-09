"""The wiring diagram is generated, and the stop paths it shows are the fail-safe series loops build.md describes."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from tools import wiring

# Adobe Core-14 Helvetica / Helvetica-Bold AFM advance widths (1000-unit em) for printable ASCII
# 0x20..0x7E (metric-compatible with Arial and Liberation Sans, matching wiring.svg's font-family).
_HELVETICA_AFM_REGULAR: tuple[int, ...] = (
    278, 278, 355, 556, 556, 889, 667, 222, 333, 333, 389, 584, 278, 333, 278, 278,  # 0x20..0x2F: space../
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,  # 0x30..0x3F: 0..?
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,  # 0x40..0x4F: @..O
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,  # 0x50..0x5F: P.._
    222, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,  # 0x60..0x6F: `..o
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,  # 0x70..0x7E: p..~
)
_HELVETICA_AFM_BOLD: tuple[int, ...] = (
    278, 333, 474, 556, 556, 889, 722, 278, 333, 333, 389, 584, 278, 333, 278, 278,  # 0x20..0x2F: space../
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,  # 0x30..0x3F: 0..?
    975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,  # 0x40..0x4F: @..O
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,  # 0x50..0x5F: P.._
    278, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,  # 0x60..0x6F: `..o
    611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,  # 0x70..0x7E: p..~
)
_PIL_UNIT_PX = 1000


@lru_cache(maxsize=2)
def _pil_helvetica(bold: bool):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    candidates = (
        ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            0,
        ),
        (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold
            else "/System/Library/Fonts/Supplemental/Arial.ttf",
            0,
        ),
    )
    for path, index in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, _PIL_UNIT_PX, index=index)
            except OSError:
                continue
    return None


def test_the_committed_diagram_matches_its_generator(tmp_path, monkeypatch) -> None:
    committed = wiring.OUT.read_text()
    monkeypatch.setattr(wiring, "OUT", tmp_path / "wiring.svg")
    assert wiring.main() == 0
    assert (tmp_path / "wiring.svg").read_text() == committed, "run tools.wiring and commit docs/img/wiring.svg"


def test_the_stop_trigger_is_one_series_loop_with_failsafe_rc_com_no() -> None:
    """The e-stop is 2NC (no NO contact) and the RC PWM relay uses fail-safe COM-NO matching rc_input.h (RUN ~2000 us)."""
    svg = wiring.OUT.read_text()
    assert "series loop: 5 V, e-stop NC 2, cutoff 2, RC COM-NO, 0.3 s off-delay relay" in svg
    assert "NC 1: GPIO 4 to GND" in svg and "cutoff 1: GPIO 6 to GND" in svg, "cutoff 1 has its own input (R3-PW-6)"
    assert "2NC" in svg and "No NO contact" in svg, "the e-stop is a 2NC part with no NO contact"
    assert "NC contact: not used" in svg, "the RC relay uses COM-NO (fail-safe); its NC is unused"
    assert "NO contact: not used" not in svg and "RC COM-NC" not in svg


def test_the_servos_have_their_own_converter_off_the_bus() -> None:
    """The board's 12 V output keeps the regen dump alive; the servos would overload it (PWR-06)."""
    svg = wiring.OUT.read_text()
    assert "RSDW60G-12" in svg and "DDR-60L-12" not in svg and "12 V servo bus" in svg and "5 A fuse" in svg
    assert "12 V out (2 A): servo bus" not in svg


def test_the_dump_resistor_has_its_fuse_in_series() -> None:
    """The board's e-stop cuts only the branches; the fuse is what ends a dump that will not stop (PWR-02)."""
    assert "3 A 58 V MINI fuse in series" in wiring.OUT.read_text()


def _text_bbox(
    x: float, y: float, size: float, weight: str, val: str, *, use_pil: bool = True
) -> tuple[float, float, float, float]:
    is_bold = weight == "bold" or (weight.isdigit() and int(weight) >= 600)
    table = _HELVETICA_AFM_BOLD if is_bold else _HELVETICA_AFM_REGULAR
    adv = 0
    for ch in val:
        code = ord(ch)
        if code < 32 or code > 126:
            raise ValueError(f"Unsupported glyph {ch!r} (U+{code:04X}) in SVG label {val!r}")
        adv += table[code - 32]
    x0 = x
    y0 = y - 0.8 * size
    x1 = x + adv * size / 1000.0
    y1 = y + 0.23 * size
    if use_pil and val:
        font = _pil_helvetica(is_bold)
        if font is not None:
            bbox = font.getbbox(val, anchor="ls")
            if bbox is not None:
                bx0, by0, bx1, by1 = bbox
                scale = size / _PIL_UNIT_PX
                x0 = min(x0, x + bx0 * scale)
                y0 = min(y0, y + by0 * scale)
                x1 = max(x1, x + bx1 * scale)
                y1 = max(y1, y + by1 * scale)
    return (x0, y0, x1, y1)


def _svg_layout_issues(svg_text: str, *, use_pil: bool = True) -> list[str]:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg_text)
    if "viewBox" in root.attrib:
        vb_x, vb_y, vb_w, vb_h = (float(v) for v in root.attrib["viewBox"].split())
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w, vb_h = float(root.attrib["width"]), float(root.attrib["height"])

    rects = []
    texts = []
    paths = []
    circles = []
    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "rect" and el.attrib.get("width") != "100%":
            rects.append(
                (float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["width"]), float(el.attrib["height"]))
            )
        elif tag == "text":
            anchor = el.attrib.get("text-anchor", "start")
            val = el.text or ""
            if anchor != "start":
                raise ValueError(f"Unsupported text-anchor {anchor!r} on SVG label {val!r}")
            x = float(el.attrib["x"])
            y = float(el.attrib["y"])
            size = float(el.attrib.get("font-size", 13))
            weight = el.attrib.get("font-weight", "400")
            x0, y0, x1, y1 = _text_bbox(x, y, size, weight, val, use_pil=use_pil)
            texts.append((x0, y0, x1, y1, val))
        elif tag == "path":
            pts = [tuple(float(v) for v in tok[1:].split(",")) for tok in el.attrib["d"].split()]
            paths.append((pts, float(el.attrib.get("stroke-width", 2.2)), el.attrib.get("stroke", "")))
        elif tag == "circle":
            circles.append((float(el.attrib["cx"]), float(el.attrib["cy"]), float(el.attrib["r"])))

    issues: list[str] = []

    # ViewBox containment for rects, texts, paths, and circles
    for rx, ry, rw, rh in rects:
        if rx < vb_x or ry < vb_y or rx + rw > vb_x + vb_w or ry + rh > vb_y + vb_h:
            issues.append(f"rect out of viewBox: ({rx},{ry},{rw},{rh})")
    for x0, y0, x1, y1, val in texts:
        if x0 < vb_x or y0 < vb_y or x1 > vb_x + vb_w or y1 > vb_y + vb_h:
            issues.append(f"text out of viewBox: {val!r} ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")
    for pts, stroke, _ in paths:
        half = stroke / 2.0
        for px, py in pts:
            if px - half < vb_x or py - half < vb_y or px + half > vb_x + vb_w or py + half > vb_y + vb_h:
                issues.append(f"wire point out of viewBox: ({px},{py})")
    for cx, cy, r in circles:
        if cx - r < vb_x or cy - r < vb_y or cx + r > vb_x + vb_w or cy + r > vb_y + vb_h:
            issues.append(f"circle out of viewBox: ({cx},{cy},r={r})")

    # Rect-vs-rect overlap
    for i, (ax, ay, aw, ah) in enumerate(rects):
        for bx, by, bw, bh in rects[i + 1 :]:
            if ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah:
                issues.append(f"rect overlap: ({ax},{ay},{aw},{ah}) <-> ({bx},{by},{bw},{bh})")

    for rx, ry, rw, rh in rects:
        for x0, y0, x1, y1, val in texts:
            if rx <= x0 <= rx + rw and ry <= (y0 + y1) / 2 <= ry + rh:
                if x1 > rx + rw - 4:
                    issues.append(f"right overflow ({x1 - (rx + rw):.1f}px): {val!r}")
                if y1 > ry + rh - 2:
                    issues.append(f"bottom overflow ({y1 - (ry + rh):.1f}px): {val!r}")

    for i, (ax0, ay0, ax1, ay1, aval) in enumerate(texts):
        for bx0, by0, bx1, by1, bval in texts[i + 1 :]:
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                issues.append(f"collision: {aval!r} <-> {bval!r}")

    for x0, y0, x1, y1, val in texts:
        for rx, ry, rw, rh in rects:
            starts_in = rx <= x0 <= rx + rw and ry <= (y0 + y1) / 2 <= ry + rh
            overlaps = x0 < rx + rw and rx < x1 and y0 < ry + rh and ry < y1
            if overlaps and not starts_in:
                issues.append(f"external text crosses box: {val!r}")

    all_segs: list[tuple[int, int, str, tuple[float, float], tuple[float, float]]] = []
    for p_idx, (pts, stroke, col) in enumerate(paths):
        half = stroke / 2.0
        for s_idx, ((px0, py0), (px1, py1)) in enumerate(zip(pts, pts[1:], strict=False)):
            sx0, sx1 = min(px0, px1), max(px0, px1)
            sy0, sy1 = min(py0, py1), max(py0, py1)
            assert px0 == px1 or py0 == py1, f"expected axis-aligned wire segment, got {(px0, py0)} -> {(px1, py1)}"
            all_segs.append((p_idx, s_idx, col, (px0, py0), (px1, py1)))
            for tx0, ty0, tx1, ty1, val in texts:
                if sx0 - half < tx1 and sx1 + half > tx0 and sy0 - half < ty1 and sy1 + half > ty0:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses {val!r}")
            for rx, ry, rw, rh in rects:
                if py0 == py1 and ry < py0 < ry + rh and sx0 < rx + rw and sx1 > rx:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses rect ({rx},{ry},{rw},{rh})")
                if px0 == px1 and rx < px0 < rx + rw and sy0 < ry + rh and sy1 > ry:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses rect ({rx},{ry},{rw},{rh})")

    # Collinear overlapping wire segments
    for i, (ap, a_s, _, (ax0, ay0), (ax1, ay1)) in enumerate(all_segs):
        for bp, b_s, _, (bx0, by0), (bx1, by1) in all_segs[i + 1 :]:
            if ay0 == ay1 == by0 == by1:
                if max(min(ax0, ax1), min(bx0, bx1)) < min(max(ax0, ax1), max(bx0, bx1)):
                    issues.append(
                        f"collinear wire overlap: wire {ap}[{a_s}] ({ax0},{ay0})->({ax1},{ay1}) "
                        f"<-> wire {bp}[{b_s}] ({bx0},{by0})->({bx1},{by1})"
                    )
            elif ax0 == ax1 == bx0 == bx1:
                if max(min(ay0, ay1), min(by0, by1)) < min(max(ay0, ay1), max(by0, by1)):
                    issues.append(
                        f"collinear wire overlap: wire {ap}[{a_s}] ({ax0},{ay0})->({ax1},{ay1}) "
                        f"<-> wire {bp}[{b_s}] ({bx0},{by0})->({bx1},{by1})"
                    )

    # Dangling wire endpoints: every start/end point must lie on a rect boundary or on another wire's segment
    def _on_rect_edge(px: float, py: float, rx: float, ry: float, rw: float, rh: float, tol: float = 0.5) -> bool:
        in_box = rx - tol <= px <= rx + rw + tol and ry - tol <= py <= ry + rh + tol
        return in_box and min(abs(px - rx), abs(px - (rx + rw)), abs(py - ry), abs(py - (ry + rh))) <= tol

    def _on_seg(px: float, py: float, a: tuple[float, float], b: tuple[float, float], tol: float = 0.5) -> bool:
        if abs(a[1] - b[1]) <= tol:
            return abs(py - a[1]) <= tol and min(a[0], b[0]) - tol <= px <= max(a[0], b[0]) + tol
        return abs(px - a[0]) <= tol and min(a[1], b[1]) - tol <= py <= max(a[1], b[1]) + tol

    for p_idx, (pts, _, col) in enumerate(paths):
        for end_name, (ex, ey) in (("start", pts[0]), ("end", pts[-1])):
            touches_rect = any(_on_rect_edge(ex, ey, rx, ry, rw, rh) for rx, ry, rw, rh in rects)
            touches_other_wire = any(
                _on_seg(ex, ey, a, b) for op, _, o_col, a, b in all_segs if op != p_idx and o_col == col
            )
            if not (touches_rect or touches_other_wire):
                issues.append(f"dangling wire endpoint: wire {p_idx} {end_name} ({ex},{ey})")

    return issues


def test_the_diagram_has_no_text_overflows_or_collisions() -> None:
    """tk1-power-bom-docs-16 / NEON-2 / CARBON-1 / R2 OPUS-2: no text element overflows its enclosing box,
    collides with another text, crosses a box, or is crossed by any wire segment; and no wire cuts through
    a box interior."""
    svg = wiring.OUT.read_text()
    for use_pil in (False, True):
        issues = _svg_layout_issues(svg, use_pil=use_pil)
        assert not issues, f"SVG layout collisions (use_pil={use_pil}):\n" + "\n".join(issues)


def test_diagram_collision_guard_catches_wires_crossing_wide_uppercase_labels() -> None:
    """R2 OPUS-2: the guard must measure wide uppercase/digit labels accurately (Adobe Helvetica AFM
    widths, plus PIL Helvetica.ttc glyph bbox when available) so wires crossing the right ink of
    '14 AWG', '12 AWG', or 'USB' are rejected even without macOS Helvetica, and unknown glyphs fail."""
    import xml.etree.ElementTree as ET

    import pytest

    base = wiring.OUT.read_text()
    root = ET.fromstring(base)
    labels = {
        (el.text or ""): (
            float(el.attrib["x"]),
            float(el.attrib["y"]),
            float(el.attrib.get("font-size", 13)),
            el.attrib.get("font-weight", "400"),
        )
        for el in root
        if el.tag.split("}")[-1] == "text" and (el.text or "") in ("14 AWG", "12 AWG", "USB")
    }
    assert set(labels) == {"14 AWG", "12 AWG", "USB"}
    for label in ("14 AWG", "12 AWG", "USB"):
        lx, ly, size, weight = labels[label]
        _, ty0, tx1, ty1 = _text_bbox(lx, ly, size, weight, label, use_pil=False)
        # Place a vertical wire grazing the last 2 px of the label's right-hand uppercase glyph ink
        wx = tx1 - 1.5
        wire_el = f'<path d="M{wx:.1f},{ty0 - 4:.1f} L{wx:.1f},{ty1 + 4:.1f}" stroke="#c0392b" stroke-width="2.2"/>'
        injected = base.replace("</svg>", f"{wire_el}</svg>")
        for use_pil in (False, True):
            issues = _svg_layout_issues(injected, use_pil=use_pil)
            assert any(f"crosses {label!r}" in msg for msg in issues), (
                f"guard missed injected wire crossing {label!r} (use_pil={use_pil}): {issues}"
            )

    with pytest.raises(ValueError, match="Unsupported glyph"):
        _text_bbox(0.0, 0.0, 11.0, "400", "10 \u03a9", use_pil=False)

    anchored = base.replace("</svg>", '<text x="100" y="100" text-anchor="middle">USB</text></svg>')
    with pytest.raises(ValueError, match="Unsupported text-anchor"):
        _svg_layout_issues(anchored, use_pil=False)


def _svg_topology_issues(svg_text: str) -> list[str]:
    """Check wire-vs-wire crossings, T-junction dot coverage, voltage-vs-colour legend parity, and dash styles."""
    import re
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg_text)
    paths: list[tuple[int, list[tuple[float, float]], str, str]] = []
    circles: dict[tuple[float, float], str] = {}
    texts: list[tuple[float, float, str, str]] = []

    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "path":
            pts = [tuple(float(v) for v in tok[1:].split(",")) for tok in el.attrib["d"].split()]
            paths.append((len(paths), pts, el.attrib.get("stroke", ""), el.attrib.get("stroke-dasharray", "")))
        elif tag == "circle":
            circles[(round(float(el.attrib["cx"]), 2), round(float(el.attrib["cy"]), 2))] = el.attrib.get("fill", "")
        elif tag == "text":
            texts.append(
                (float(el.attrib["x"]), float(el.attrib["y"]), el.attrib.get("fill", ""), el.text or "")
            )

    segs = [
        (idx, color, a, b)
        for idx, pts, color, _ in paths
        for a, b in zip(pts, pts[1:], strict=False)
    ]
    horiz = [s for s in segs if s[2][1] == s[3][1]]
    vert = [s for s in segs if s[2][0] == s[3][0]]

    issues: list[str] = []
    power_colors = wiring.POWER_COLORS

    # 1) No crossing between any two power wires, and no crossing between two wires of the same colour
    for h_idx, h_col, (hx0, hy), (hx1, _) in horiz:
        hlo, hhi = min(hx0, hx1), max(hx0, hx1)
        for v_idx, v_col, (vx, vy0), (_, vy1) in vert:
            if h_idx == v_idx:
                continue
            vlo, vhi = min(vy0, vy1), max(vy0, vy1)
            if hlo < vx < hhi and vlo < hy < vhi:
                if (h_col in power_colors and v_col in power_colors) or h_col == v_col:
                    issues.append(f"crossing at ({vx:g},{hy:g}): wire {h_idx} ({h_col}) x wire {v_idx} ({v_col})")

    # 2) Every T-junction (endpoint of one wire strictly inside a segment of another wire) must join
    #    two wires of the SAME colour/net and match the exact set of <circle> junction dots (R5 CARBON-1, OPUS-2).
    #    No wire endpoint may land on a vertex (endpoint or corner bend) of another wire.
    tees: dict[tuple[float, float], str] = {}
    for idx, pts, col, _ in paths:
        for ex, ey in (pts[0], pts[-1]):
            ep = (round(ex, 2), round(ey, 2))
            for o_idx, o_pts, o_col, _ in paths:
                if o_idx == idx:
                    continue
                for vx, vy in o_pts:
                    if ep == (round(vx, 2), round(vy, 2)):
                        issues.append(
                            f"vertex junction at ({ex:g},{ey:g}): wire {idx} ({col}) meets vertex of wire {o_idx} ({o_col})"
                        )
            for o_idx, o_col, (ox0, oy0), (ox1, oy1) in segs:
                if o_idx == idx:
                    continue
                on_h = oy0 == oy1 == ey and min(ox0, ox1) < ex < max(ox0, ox1)
                on_v = ox0 == ox1 == ex and min(oy0, oy1) < ey < max(oy0, oy1)
                if on_h or on_v:
                    if col != o_col:
                        issues.append(
                            f"cross-net T-junction at ({ex:g},{ey:g}): wire {idx} ({col}) onto wire {o_idx} ({o_col})"
                        )
                    else:
                        tees[ep] = col
    for (tx, ty), t_col in sorted(tees.items()):
        if (tx, ty) not in circles:
            issues.append(f"undotted T-junction at ({tx:g},{ty:g})")
        elif circles[(tx, ty)] != t_col:
            issues.append(f"wrong-colour T-junction dot at ({tx:g},{ty:g}): {circles[(tx, ty)]} != {t_col}")
    for (cx, cy) in sorted(circles):
        if (cx, cy) not in tees:
            issues.append(f"stray junction dot at ({cx:g},{cy:g})")

    # 3) Every voltage label drawn in a power colour must match that colour's declared voltage band
    bands = wiring.POWER_VOLTAGE_BANDS
    for x, y, fill, val in texts:
        if fill not in power_colors:
            continue
        lo, hi = bands[fill]
        for m in re.finditer(r"(\d+)\s*V\b", val):
            volts = int(m.group(1))
            if not (lo <= volts <= hi):
                issues.append(
                    f"voltage/colour mismatch at ({x:g},{y:g}): {val!r} ({volts} V) drawn in {fill} ({lo}-{hi} V)"
                )

    # 4) R6 NEON-3 / CARBON-R5-3: dash-style parity with legend ("Purple: signal (dashed: safety).")
    signal_dashed = 0
    for idx, _pts, col, dash in paths:
        if col == wiring.SIGNAL:
            if not dash:
                issues.append(f"undashed safety SIGNAL path {idx}")
            else:
                signal_dashed += 1
        elif dash:
            issues.append(f"unexpected stroke-dasharray={dash!r} on non-safety path {idx} ({col})")
    if signal_dashed != 7:
        issues.append(f"expected 7 dashed safety SIGNAL paths, got {signal_dashed}")
    return issues


EXPECTED_LEGEND = (
    "Red: 44 to 56 V bus. Orange: 24 V. Brown: 12 V. Rose: 5 V. "
    "Blue: CAN 1 Mbit/s. Grey: USB. Purple: signal (dashed: safety)."
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected 6-digit hex colour, got {hex_color!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _legend_color_issues(entries: tuple[tuple[str, str, str], ...]) -> list[str]:
    """R6 OPUS-2: tie every legend colour name to its visual HSV family and enforce pairwise RGB
    separation so swapping rail constants (W1) or near-duplicating a colour (W5) always fails."""
    import colorsys
    import math

    # (hue_ranges_deg, (s_min, s_max), (v_min, v_max))
    families: dict[str, tuple[tuple[tuple[float, float], ...], tuple[float, float], tuple[float, float]]] = {
        "Red": (((0.0, 14.0), (346.0, 360.0)), (0.55, 1.0), (0.55, 0.95)),
        "Orange": (((16.0, 38.0),), (0.85, 1.0), (0.72, 1.0)),
        "Brown": (((16.0, 42.0),), (0.40, 0.85), (0.30, 0.65)),
        "Rose": (((310.0, 345.0),), (0.45, 0.95), (0.50, 0.90)),
        "Blue": (((195.0, 235.0),), (0.50, 1.0), (0.50, 0.95)),
        "Grey": (((0.0, 360.0),), (0.0, 0.12), (0.25, 0.65)),
        "Purple": (((265.0, 305.0),), (0.35, 0.90), (0.45, 0.90)),
    }
    issues: list[str] = []
    rgbs: list[tuple[str, str, tuple[int, int, int]]] = []
    for color, name, _desc in entries:
        rgb = _hex_to_rgb(color)
        rgbs.append((name, color, rgb))
        h, s, v = colorsys.rgb_to_hsv(*(c / 255.0 for c in rgb))
        h_deg = h * 360.0
        if name not in families:
            issues.append(f"unmapped legend colour name {name!r}")
            continue
        hue_ranges, (s_lo, s_hi), (v_lo, v_hi) = families[name]
        in_hue = any(lo <= h_deg <= hi for lo, hi in hue_ranges)
        if not (in_hue and s_lo <= s <= s_hi and v_lo <= v <= v_hi):
            issues.append(
                f"legend colour {name!r} ({color}) out of visual family: H={h_deg:.1f} deg, S={s:.2f}, V={v:.2f}"
            )
    for i in range(len(rgbs)):
        for j in range(i + 1, len(rgbs)):
            n1, c1, rgb1 = rgbs[i]
            n2, c2, rgb2 = rgbs[j]
            dist = math.dist(rgb1, rgb2)
            if dist < 50.0:
                issues.append(f"legend colours {n1} ({c1}) and {n2} ({c2}) too close: RGB distance {dist:.1f} < 50")
    return issues


def test_diagram_has_no_power_crossings_dots_every_tee_and_matches_voltage_legend() -> None:
    """R4 OPUS-1 / R5 OPUS-2 / R6 OPUS-2: every power voltage rail uses a visually distinct, hue-verified
    legend-documented colour, the set of T-junctions equals the exact set of filled <circle> dots (no
    vertex junctions, no stray dots), no two power (or same-colour) wires cross, every safety SIGNAL wire
    (and only safety wires) renders dashed, and the rendered legend equals the colour table."""
    import re
    import xml.etree.ElementTree as ET

    svg = wiring.OUT.read_text()
    assert len(wiring.POWER_COLORS) == 4
    color_issues = _legend_color_issues(wiring.LEGEND_ENTRIES)
    assert not color_issues, "Legend colour issues:\n" + "\n".join(color_issues)
    issues = _svg_topology_issues(svg)
    assert not issues, "SVG topology/legend issues:\n" + "\n".join(issues)

    # Confirm the exact 5 real tees (48 V servo tee, 2x 12 V fuse tees, 2x 5 V stop tees) match rendered dots
    assert svg.count("<circle ") == 5

    # Confirm legend text in the SVG equals both the colour table's legend_text() and the canonical legend
    root = ET.fromstring(svg)
    rendered_texts = [el.text or "" for el in root if el.tag.split("}")[-1] == "text"]
    assert wiring.legend_text() == EXPECTED_LEGEND
    assert EXPECTED_LEGEND in rendered_texts, f"legend missing or altered; texts={rendered_texts[:5]}"
    assert "Red: 44 to 50 V power." not in svg
    # Cross-check LEGEND_ENTRIES voltage numbers against POWER_VOLTAGE_BANDS
    for color, _name, desc in wiring.LEGEND_ENTRIES:
        if color in wiring.POWER_VOLTAGE_BANDS:
            lo, hi = wiring.POWER_VOLTAGE_BANDS[color]
            nums = [int(n) for n in re.findall(r"\d+", desc)]
            assert nums and min(nums) == lo and max(nums) == hi, (color, desc, (lo, hi))


def test_diagram_topology_guard_catches_crossings_missing_dots_and_voltage_mismatch() -> None:
    """R4 OPUS-1 negative test: injecting a power crossing, stripping junction dots, or drawing a 12 V
    label in the 44-56 V bus colour must each be caught by _svg_topology_issues."""
    import re

    base = wiring.OUT.read_text()

    # 1) Inject two crossing 48 V wires in an empty area
    crossed = base.replace(
        "</svg>",
        f'<path d="M900,600 L960,600" fill="none" stroke="{wiring.POWER}" stroke-width="2.2"/>'
        f'<path d="M930,570 L930,630" fill="none" stroke="{wiring.POWER}" stroke-width="2.2"/></svg>',
    )
    assert any("crossing at (930,600)" in msg for msg in _svg_topology_issues(crossed))

    # 2) Strip all <circle .../> dots from the SVG -> undotted T-junction must be reported
    nodots = re.sub(r"<circle\b[^>]*/>", "", base)
    assert any("undotted T-junction" in msg for msg in _svg_topology_issues(nodots))

    # 3) Inject a 12 V label drawn in the 44-56 V red bus colour -> voltage/colour mismatch must be reported
    bad_v = base.replace("</svg>", f'<text x="900" y="650" font-size="11" fill="{wiring.POWER}">12 V</text></svg>')
    assert any("voltage/colour mismatch" in msg for msg in _svg_topology_issues(bad_v))

    # 4) R5 CARBON-1: cross-voltage T-junction (POWER_5V terminating on POWER_12V rail at (14, 970)) must fail
    #    both Svg.render() directly and the raw-SVG topology/layout guards even if a dot is manually added.
    import pytest

    bad_diag = wiring.diagram()
    bad_diag.wire([(56, 970), (14, 970)], wiring.POWER_5V)
    with pytest.raises(ValueError, match="cross-net T-junction"):
        bad_diag.render()

    shorted_svg = base.replace(
        "</svg>",
        f'<path d="M56,970 L14,970" fill="none" stroke="{wiring.POWER_5V}" stroke-width="2.2"/>'
        f'<circle cx="14" cy="970" r="3.8" fill="{wiring.POWER_5V}"/></svg>',
    )
    assert any("cross-net T-junction at (14,970)" in msg for msg in _svg_topology_issues(shorted_svg))
    assert any("dangling wire endpoint" in msg for msg in _svg_layout_issues(shorted_svg, use_pil=False))

    # 5) R6 NEON-3 / CARBON-R5-3: stripping stroke-dasharray from safety SIGNAL wires or dashing
    #    power/CAN/USB wires must fail _svg_topology_issues.
    undashed_signal = base.replace(' stroke-dasharray="6 4"', "")
    assert any("undashed safety SIGNAL" in msg for msg in _svg_topology_issues(undashed_signal))
    for col in (wiring.POWER, wiring.CAN, wiring.USB):
        dashed_non_signal = base.replace(f'stroke="{col}"', f'stroke="{col}" stroke-dasharray="6 4"', 1)
        assert any("unexpected stroke-dasharray" in msg for msg in _svg_topology_issues(dashed_non_signal)), col


def test_diagram_layout_guard_catches_rect_overlap_viewbox_collinear_and_dangling() -> None:
    """R4 CARBON-6: _svg_layout_issues must reject overlapping boxes, out-of-viewBox elements,
    collinear overlapping wire segments, and dangling wire endpoints."""
    base = wiring.OUT.read_text()

    # 1) Overlapping rect
    overlap_rect = base.replace(
        "</svg>",
        '<rect x="60" y="90" width="100" height="40" fill="#eee" stroke="#333"/></svg>',
    )
    assert any("rect overlap" in msg for msg in _svg_layout_issues(overlap_rect, use_pil=False))

    # 2) Out-of-viewBox element
    oob = base.replace(
        "</svg>",
        '<text x="1900" y="50" font-size="11" fill="#222">off canvas</text></svg>',
    )
    assert any("out of viewBox" in msg for msg in _svg_layout_issues(oob, use_pil=False))

    # 3) Collinear overlapping wire segments
    collinear = base.replace(
        "</svg>",
        '<path d="M900,600 L960,600" stroke="#2c6fbb" stroke-width="2.2"/>'
        '<path d="M930,600 L990,600" stroke="#2c6fbb" stroke-width="2.2"/></svg>',
    )
    assert any("collinear wire overlap" in msg for msg in _svg_layout_issues(collinear, use_pil=False))

    # 4) Dangling wire endpoint in empty space
    dangling = base.replace(
        "</svg>",
        '<path d="M900,600 L960,600" stroke="#2c6fbb" stroke-width="2.2"/></svg>',
    )
    assert any("dangling wire endpoint" in msg for msg in _svg_layout_issues(dangling, use_pil=False))


def _diagram_netlist_issues(drawn: wiring.Svg) -> list[str]:
    """R5 OPUS-2 & OPUS-3: build the full electrical netlist from `drawn.wires` and `drawn.boxes` and verify:
    - every connected wire net has one colour matching its source box's rail;
    - the exact 13 power nets (with servo feed teed strictly AFTER the XT90-S key, board 5 V touching only the
      stop chain, and no 12 V wire landing on the 5 V USB hub);
    - the exact 6 USB links (including USB-C PD -> Head in wiring.USB) and 5 CAN links;
    - the exact 7 SIGNAL edges (4-link hardware stop series loop + 3 GPIO sense links with labels cross-checked
      against IMU bridge and stop-component box text, with no extra E-stop -> RC bypass)."""
    from collections import Counter

    issues: list[str] = []

    box_prefixes = (
        "Battery",
        "50 A pack fuse",
        "XT90-S power key",
        "RobStride power board",
        "48 V to 12 V servo converter",
        "Dump resistor",
        "Left leg",
        "Right leg",
        "Left arm",
        "Right arm",
        "RobStride USB-CAN hub",
        "Intel N100 mini PC",
        "24 V to 12 V converter",
        "Head",
        "USB-C PD module",
        "12 V to 5 V converter",
        "7-port USB hub",
        "IMU bridge",
        "Servo adapter",
        "Stop delay relay",
        "E-stop, 2NC",
        "RC stop relay",
    )

    boxes_by_prefix: dict[str, tuple[float, float, float, float, tuple[str, ...]]] = {}
    for prefix in box_prefixes:
        matches = [t for t in drawn.boxes if t.startswith(prefix)]
        if len(matches) != 1:
            issues.append(f"expected 1 box matching {prefix!r}, got {matches}")
        else:
            boxes_by_prefix[prefix] = drawn.boxes[matches[0]]
    if issues:
        return issues

    def on_edge(pt: tuple[float, float], b: tuple) -> bool:
        bx, by, bw, bh, _ = b
        inside = bx - 0.5 <= pt[0] <= bx + bw + 0.5 and by - 0.5 <= pt[1] <= by + bh + 0.5
        return inside and min(abs(pt[0] - bx), abs(pt[0] - (bx + bw)), abs(pt[1] - by), abs(pt[1] - (by + bh))) < 0.5

    def box_at(pt: tuple[float, float]) -> str | None:
        hits = [prefix for prefix, b in boxes_by_prefix.items() if on_edge(pt, b)]
        if len(hits) > 1:
            issues.append(f"point {pt} lies on multiple boxes: {hits}")
        return hits[0] if hits else None

    def on_polyline(pt: tuple[float, float], pts: list[tuple[float, float]], *, strict_interior: bool = False) -> bool:
        for a, b in zip(pts, pts[1:], strict=False):
            if a[1] == b[1] == pt[1]:
                lo, hi = min(a[0], b[0]), max(a[0], b[0])
                if (lo < pt[0] < hi) if strict_interior else (lo <= pt[0] <= hi):
                    return True
            elif a[0] == b[0] == pt[0]:
                lo, hi = min(a[1], b[1]), max(a[1], b[1])
                if (lo < pt[1] < hi) if strict_interior else (lo <= pt[1] <= hi):
                    return True
        return False

    # 0) R6 NEON-3 / CARBON-R5-3: every wire in Svg.wires must carry its `dashed` flag (4-tuple),
    #    with all 7 safety SIGNAL wires dashed=True and all power/CAN/USB wires dashed=False.
    dashed_signals = 0
    for i, wire in enumerate(drawn.wires):
        if len(wire) != 4:
            issues.append(f"wire {i} missing dashed flag (expected 4-tuple, got len={len(wire)})")
            continue
        _, col, lbl, dashed = wire
        if col == wiring.SIGNAL:
            if not dashed:
                issues.append(f"safety SIGNAL wire {i} ({lbl!r}) is not dashed")
            else:
                dashed_signals += 1
        elif dashed:
            issues.append(f"non-safety wire {i} ({col}, {lbl!r}) must not be dashed")
    if issues:
        return issues
    if dashed_signals != 7:
        issues.append(f"expected 7 dashed safety SIGNAL wires, got {dashed_signals}")

    # Build connected components (nets) across ALL wires regardless of colour so cross-colour joins are caught
    n = len(drawn.wires)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        pts_i = drawn.wires[i][0]
        for j in range(i + 1, n):
            pts_j = drawn.wires[j][0]
            if any(on_polyline(end, pts_j) for end in (pts_i[0], pts_i[-1])) or any(
                on_polyline(end, pts_i) for end in (pts_j[0], pts_j[-1])
            ):
                union(i, j)

    components: dict[int, list[int]] = {}
    for i in range(n):
        components.setdefault(find(i), []).append(i)

    power_nets: Counter[tuple[str, frozenset[str]]] = Counter()
    power_wires: Counter[tuple[str, frozenset[str], str]] = Counter()
    usb_edges: Counter[tuple[frozenset[str], str]] = Counter()
    can_edges: Counter[tuple[frozenset[str], str]] = Counter()
    signal_edges: Counter[tuple[frozenset[str], str]] = Counter()

    for idxs in components.values():
        colors = {drawn.wires[i][1] for i in idxs}
        if len(colors) != 1:
            issues.append(f"multi-colour net across wires {idxs}: {sorted(colors)}")
            continue
        (col,) = colors
        touched = frozenset(b for i in idxs for end in (drawn.wires[i][0][0], drawn.wires[i][0][-1]) if (b := box_at(end)))
        if col in wiring.POWER_COLORS:
            power_nets[(col, touched)] += 1
            for i in idxs:
                pts, _, lbl, _ = drawn.wires[i]
                ends = frozenset(b for end in (pts[0], pts[-1]) if (b := box_at(end)))
                power_wires[(col, ends, lbl)] += 1
        elif col in (wiring.USB, wiring.CAN, wiring.SIGNAL):
            if len(idxs) != 1:
                issues.append(f"unexpected branched {col} net across wires {idxs} touching {sorted(touched)}")
            for i in idxs:
                pts, _, lbl, _ = drawn.wires[i]
                ba, bb = box_at(pts[0]), box_at(pts[-1])
                if ba is None or bb is None or ba == bb:
                    issues.append(f"wire {i} ({col}, {lbl!r}) does not connect two distinct boxes: {ba} -> {bb}")
                    continue
                edge = (frozenset({ba, bb}), lbl)
                if col == wiring.USB:
                    usb_edges[edge] += 1
                elif col == wiring.CAN:
                    can_edges[edge] += 1
                else:
                    signal_edges[edge] += 1
        else:
            issues.append(f"unknown wire colour {col!r} on wires {idxs}")

    # 1) Exact power netlist (every net has its source's colour and touches ONLY its expected boxes)
    expected_power_nets = Counter(
        [
            (wiring.POWER, frozenset({"Battery", "50 A pack fuse"})),
            (wiring.POWER, frozenset({"50 A pack fuse", "XT90-S power key"})),
            (wiring.POWER, frozenset({"XT90-S power key", "RobStride power board", "48 V to 12 V servo converter"})),
            (wiring.POWER, frozenset({"Dump resistor", "RobStride power board"})),
            (wiring.POWER, frozenset({"RobStride power board", "Left leg"})),
            (wiring.POWER, frozenset({"RobStride power board", "Right leg"})),
            (wiring.POWER, frozenset({"RobStride power board", "Left arm"})),
            (wiring.POWER, frozenset({"RobStride power board", "Right arm"})),
            (wiring.POWER_24V, frozenset({"RobStride power board", "24 V to 12 V converter"})),
            (
                wiring.POWER_12V,
                frozenset({"24 V to 12 V converter", "Intel N100 mini PC", "USB-C PD module", "12 V to 5 V converter"}),
            ),
            (wiring.POWER_12V, frozenset({"48 V to 12 V servo converter", "Servo adapter"})),
            (wiring.POWER_5V, frozenset({"12 V to 5 V converter", "7-port USB hub"})),
            (wiring.POWER_5V, frozenset({"RobStride power board", "Stop delay relay", "E-stop, 2NC", "RC stop relay"})),
        ]
    )
    if power_nets != expected_power_nets:
        missing = expected_power_nets - power_nets
        extra = power_nets - expected_power_nets
        if missing:
            issues.append(f"missing power nets: {[(c, sorted(bs)) for (c, bs) in missing.elements()]}")
        if extra:
            issues.append(f"unexpected power nets: {[(c, sorted(bs)) for (c, bs) in extra.elements()]}")

    # 1b) R6 NEON-3: exact power wire labels bound to their endpoint boxes (3 A fuse taps, branch LL/LR/AL/AR, etc.)
    expected_power_wires = Counter(
        [
            (wiring.POWER, frozenset({"Battery", "50 A pack fuse"}), "12 AWG"),
            (wiring.POWER, frozenset({"50 A pack fuse", "XT90-S power key"}), ""),
            (wiring.POWER, frozenset({"XT90-S power key", "RobStride power board"}), "12 AWG, XT90 to XT60"),
            (wiring.POWER, frozenset({"48 V to 12 V servo converter"}), "14 AWG"),
            (wiring.POWER, frozenset({"Dump resistor", "RobStride power board"}), ""),
            (wiring.POWER, frozenset({"RobStride power board", "Left leg"}), "branch LL"),
            (wiring.POWER, frozenset({"RobStride power board", "Right leg"}), "branch LR"),
            (wiring.POWER, frozenset({"RobStride power board", "Left arm"}), "branch AL"),
            (wiring.POWER, frozenset({"RobStride power board", "Right arm"}), "branch AR"),
            (wiring.POWER_24V, frozenset({"RobStride power board", "24 V to 12 V converter"}), "24 V"),
            (wiring.POWER_12V, frozenset({"24 V to 12 V converter", "Intel N100 mini PC"}), "12 V"),
            (wiring.POWER_12V, frozenset({"USB-C PD module"}), "3 A fuse"),
            (wiring.POWER_12V, frozenset({"12 V to 5 V converter"}), "3 A fuse"),
            (wiring.POWER_12V, frozenset({"48 V to 12 V servo converter", "Servo adapter"}), "12 V servo bus"),
            (wiring.POWER_5V, frozenset({"12 V to 5 V converter", "7-port USB hub"}), "5 V"),
            (wiring.POWER_5V, frozenset({"RobStride power board", "E-stop, 2NC"}), "5 V"),
            (wiring.POWER_5V, frozenset({"Stop delay relay"}), ""),
            (wiring.POWER_5V, frozenset({"RC stop relay"}), ""),
        ]
    )
    if power_wires != expected_power_wires:
        missing = expected_power_wires - power_wires
        extra = power_wires - expected_power_wires
        issues.append(
            f"power wire label mismatch: missing={[(c, sorted(bs), lbl) for c, bs, lbl in missing.elements()]}, "
            f"extra={[(c, sorted(bs), lbl) for c, bs, lbl in extra.elements()]}"
        )

    # 2) Servo converter 48 V feed must tee strictly onto the key -> power board wire (NEVER ahead of the key)
    key_to_board = [
        pts
        for pts, col, _, _ in drawn.wires
        if col == wiring.POWER and {box_at(pts[0]), box_at(pts[-1])} == {"XT90-S power key", "RobStride power board"}
    ]
    servo_feeds = [
        pts
        for pts, col, _, _ in drawn.wires
        if col == wiring.POWER and "48 V to 12 V servo converter" in (box_at(pts[0]), box_at(pts[-1]))
    ]
    if len(key_to_board) != 1 or len(servo_feeds) != 1:
        issues.append(
            f"expected 1 key->board wire and 1 servo 48 V feed wire, got {len(key_to_board)} and {len(servo_feeds)}"
        )
    else:
        sf = servo_feeds[0]
        tee_end = sf[0] if box_at(sf[-1]) == "48 V to 12 V servo converter" else sf[-1]
        if not on_polyline(tee_end, key_to_board[0], strict_interior=True):
            issues.append(f"servo converter 48 V feed at {tee_end} does not tee off the key -> power board wire")

    # 3) Exact USB and CAN links (USB-C PD -> Head must be wiring.USB, never POWER_12V; can4 bound to board link)
    expected_usb = Counter(
        [
            (frozenset({"Head", "Intel N100 mini PC"}), ""),
            (frozenset({"USB-C PD module", "Head"}), "USB-C PD"),
            (frozenset({"RobStride USB-CAN hub", "Intel N100 mini PC"}), "USB"),
            (frozenset({"Intel N100 mini PC", "7-port USB hub"}), ""),
            (frozenset({"7-port USB hub", "IMU bridge"}), ""),
            (frozenset({"7-port USB hub", "Servo adapter"}), ""),
        ]
    )
    if usb_edges != expected_usb:
        issues.append(
            f"USB edges mismatch: missing={list((expected_usb - usb_edges).elements())}, "
            f"extra={list((usb_edges - expected_usb).elements())}"
        )

    expected_can = Counter(
        [
            (frozenset({"RobStride USB-CAN hub", "Left leg"}), ""),
            (frozenset({"RobStride USB-CAN hub", "Right leg"}), ""),
            (frozenset({"RobStride USB-CAN hub", "Left arm"}), ""),
            (frozenset({"RobStride USB-CAN hub", "Right arm"}), ""),
            (frozenset({"RobStride USB-CAN hub", "RobStride power board"}), "can4"),
        ]
    )
    if can_edges != expected_can:
        issues.append(
            f"CAN edges mismatch: missing={list((expected_can - can_edges).elements())}, "
            f"extra={list((can_edges - expected_can).elements())}"
        )

    # 4) Exact SIGNAL stop-chain series loop & GPIO sense links (OPUS-3)
    expected_signal = Counter(
        [
            (frozenset({"E-stop, 2NC", "Dump resistor"}), "NC 2 -> cutoff 2"),
            (frozenset({"Dump resistor", "RC stop relay"}), "cutoff 2 -> RC COM"),
            (frozenset({"RC stop relay", "Stop delay relay"}), ""),
            (frozenset({"Stop delay relay", "RobStride power board"}), ""),
            (frozenset({"E-stop, 2NC", "IMU bridge"}), "GPIO 4"),
            (frozenset({"RC stop relay", "IMU bridge"}), "ch 5 (GPIO 5)"),
            (frozenset({"Dump resistor", "IMU bridge"}), "cutoff 1 (GPIO 6)"),
        ]
    )
    if signal_edges != expected_signal:
        issues.append(
            f"SIGNAL stop-chain/GPIO edges mismatch: missing={[(sorted(b), lbl) for b, lbl in (expected_signal - signal_edges).elements()]}, "
            f"extra={[(sorted(b), lbl) for b, lbl in (signal_edges - expected_signal).elements()]}"
        )

    # Cross-check GPIO sense wire labels and critical safety cues against box text (OPUS-3, R6 OPUS-2 W6/W7/W27)
    imu_text = " ".join(boxes_by_prefix["IMU bridge"][4])
    estop_text = " ".join(boxes_by_prefix["E-stop, 2NC"][4])
    rc_text = " ".join(boxes_by_prefix["RC stop relay"][4])
    dump_text = " ".join(boxes_by_prefix["Dump resistor"][4])
    servo_conv_text = " ".join(boxes_by_prefix["48 V to 12 V servo converter"][4])
    board_text = " ".join(boxes_by_prefix["RobStride power board"][4])
    for desc, present in (
        ("IMU bridge GPIO 4: e-stop NC 1", "GPIO 4: e-stop NC 1" in imu_text),
        ("IMU bridge GPIO 5: RC receiver ch 5", "GPIO 5: RC receiver ch 5" in imu_text),
        ("IMU bridge GPIO 6: cutoff 1", "GPIO 6: cutoff 1" in imu_text),
        ("E-stop NC 1: GPIO 4", "NC 1: GPIO 4 to GND" in estop_text),
        ("E-stop cutoff 1: GPIO 6", "cutoff 1: GPIO 6 to GND" in estop_text),
        ("E-stop NC 2 loop text", "NC 2: board 5 V in, cutoff 2, RC relay COM" in estop_text),
        ("RC stop relay GPIO 5 + COM-NO fail-safe", "GPIO 5" in rc_text and "COM from cutoff 2, NO to delay relay trigger (fail-safe)" in rc_text and "NC contact: not used" in rc_text),
        ("Dump resistor cutoffs 1 & 2", "cutoffs 1 & 2" in dump_text),
        ("Servo converter tee after key", "Tee after the key, 5 A fuse" in servo_conv_text),
        ("Power board XT30 15 A branch rating", "XT30, 15 A each" in board_text),
    ):
        if not present:
            issues.append(f"box text mismatch for {desc}")

    return issues


def test_diagram_connects_servo_bus_pd_output_5v_stop_tee_cutoffs_and_gpio5() -> None:
    """R4 CARBON-4 / R5 OPUS-2 & OPUS-3: full electrical netlist verification — every power, USB, CAN,
    and SIGNAL wire connects the right boxes in the right colour, the 48 V servo feed tees strictly AFTER
    the XT90-S key, the board 5 V net reaches only the stop chain, the 12 V servo bus never lands on the
    5 V USB hub, the stop chain is the exact 4-link series loop with no E-stop->RC bypass, and GPIO 4/5/6
    labels match the box text."""
    drawn = wiring.diagram()
    issues = _diagram_netlist_issues(drawn)
    assert not issues, "Wiring netlist / stop-chain issues:\n" + "\n".join(issues)

    # Confirm exact 5 tee dots rendered (not merely a lower bound)
    assert drawn.render().count("<circle ") == 5


def test_diagram_netlist_and_stop_chain_guards_reject_mutations() -> None:
    """R5 OPUS-2 & OPUS-3 / R6 NEON-3 & CARBON-R5-3 negative tests: mutations to power colours, servo
    tee placement (ahead of key), USB-C PD colour, legend entries, vertex junctions, extra board-5V/12V
    taps, FRM01 bypass, re-added E-stop->RC link, swapped GPIO 4/6 labels, undashed safety wires, dashed
    power wires, missing '3 A fuse'/'can4' labels, and swapped 'branch LL'/'branch LR' labels must fail."""
    # 1) M1: recolouring 48 V bus wires to POWER_5V fails netlist check
    d_m1 = wiring.diagram()
    d_m1.wires = [(pts, wiring.POWER_5V if col == wiring.POWER else col, lbl, d) for pts, col, lbl, d in d_m1.wires]
    assert _diagram_netlist_issues(d_m1)

    # 2) M2: recolouring servo-converter 48 V tee to POWER_12V fails netlist check
    d_m2 = wiring.diagram()
    d_m2.wires = [
        (pts, wiring.POWER_12V if lbl == "14 AWG" else col, lbl, d) for pts, col, lbl, d in d_m2.wires
    ]
    assert _diagram_netlist_issues(d_m2)

    # 3) M3: recolouring board 24 V output to POWER_12V fails netlist check
    d_m3 = wiring.diagram()
    d_m3.wires = [
        (pts, wiring.POWER_12V if col == wiring.POWER_24V else col, lbl, d) for pts, col, lbl, d in d_m3.wires
    ]
    assert _diagram_netlist_issues(d_m3)

    # 4) M4: recolouring 12 V fused feeds to POWER fails netlist check
    d_m4 = wiring.diagram()
    d_m4.wires = [
        (pts, wiring.POWER if lbl == "3 A fuse" else col, lbl, d) for pts, col, lbl, d in d_m4.wires
    ]
    assert _diagram_netlist_issues(d_m4)

    # 5) M14: recolouring USB-C PD -> Head lead to POWER_12V fails netlist check
    d_m14 = wiring.diagram()
    d_m14.wires = [
        (pts, wiring.POWER_12V if lbl == "USB-C PD" else col, lbl, d) for pts, col, lbl, d in d_m14.wires
    ]
    assert _diagram_netlist_issues(d_m14)

    # 6) M16: moving servo converter feed ahead of XT90-S key (onto fuse -> key wire) fails netlist check
    d_m16 = wiring.diagram()
    d_m16.wires = [
        ([(203, 250), (404, 250), (404, 395), (351, 395)], col, lbl, d) if lbl == "14 AWG" else (pts, col, lbl, d)
        for pts, col, lbl, d in d_m16.wires
    ]
    assert any("servo" in msg.lower() or "unexpected power nets" in msg for msg in _diagram_netlist_issues(d_m16))

    # 7) M12 & M12b: 5 V vertex junction or tee into IMU bridge fails both netlist and topology checks
    d_m12 = wiring.diagram()
    d_m12.wire([(862, 912), (831, 912)], wiring.POWER_5V)
    assert _diagram_netlist_issues(d_m12)
    assert any("vertex junction" in msg for msg in _svg_topology_issues(d_m12.render()))

    d_m12b = wiring.diagram()
    d_m12b.wire([(862, 900), (831, 900)], wiring.POWER_5V)
    assert _diagram_netlist_issues(d_m12b)

    # 8) Re-adding a 12 V link onto the 5 V USB hub fails netlist check
    d_hub12 = wiring.diagram()
    d_hub12.wire([(351, 615), (456, 780)], wiring.POWER_12V)
    assert _diagram_netlist_issues(d_hub12)

    # 9) M6: redirecting FRM01 output onto 5 V trunk instead of power board fails netlist check
    d_m6 = wiring.diagram()
    d_m6.wires = [
        ([(885, 790), (862, 790)], col, lbl, d)
        if pts == [(885, 790), (846, 790), (846, 425), (811, 425), (811, 410)]
        else (pts, col, lbl, d)
        for pts, col, lbl, d in d_m6.wires
    ]
    assert _diagram_netlist_issues(d_m6)

    # 10) M9: re-adding the removed E-stop -> RC stop relay bypass fails netlist check
    d_m9 = wiring.diagram()
    d_m9.wire([(1190, 960), (1215, 960)], wiring.SIGNAL, "", dashed=True)
    assert any("SIGNAL" in msg for msg in _diagram_netlist_issues(d_m9))

    # 11) M15: swapping GPIO 4 and cutoff 1 (GPIO 6) labels fails netlist check
    d_m15 = wiring.diagram()
    d_m15.wires = [
        (pts, col, "cutoff 1 (GPIO 6)" if lbl == "GPIO 4" else ("GPIO 4" if lbl == "cutoff 1 (GPIO 6)" else lbl), d)
        for pts, col, lbl, d in d_m15.wires
    ]
    assert any("SIGNAL" in msg for msg in _diagram_netlist_issues(d_m15))

    # 12) Stray junction dot fails _svg_topology_issues
    stray_dot = wiring.OUT.read_text().replace(
        "</svg>", f'<circle cx="950" cy="600" r="3.8" fill="{wiring.POWER}"/></svg>'
    )
    assert any("stray junction dot" in msg for msg in _svg_topology_issues(stray_dot))

    # 13) R6 NEON-3 / CARBON-R5-3: stripping dashed=True on safety wires or setting dashed=True on power fails
    d_undashed = wiring.diagram()
    d_undashed.wires = [
        (pts, col, lbl, False if col == wiring.SIGNAL else d) for pts, col, lbl, d in d_undashed.wires
    ]
    assert any("not dashed" in msg for msg in _diagram_netlist_issues(d_undashed))

    d_dashed_pwr = wiring.diagram()
    d_dashed_pwr.wires = [
        (pts, col, lbl, True if lbl == "12 AWG" else d) for pts, col, lbl, d in d_dashed_pwr.wires
    ]
    assert any("must not be dashed" in msg for msg in _diagram_netlist_issues(d_dashed_pwr))

    # 14) R6 NEON-3: deleting '3 A fuse', deleting 'can4', or swapping 'branch LL' <-> 'branch LR' fails
    d_no_fuse = wiring.diagram()
    d_no_fuse.wires = [(pts, col, "" if lbl == "3 A fuse" else lbl, d) for pts, col, lbl, d in d_no_fuse.wires]
    assert any("power wire label mismatch" in msg for msg in _diagram_netlist_issues(d_no_fuse))

    d_no_can4 = wiring.diagram()
    d_no_can4.wires = [(pts, col, "" if lbl == "can4" else lbl, d) for pts, col, lbl, d in d_no_can4.wires]
    assert any("CAN edges mismatch" in msg for msg in _diagram_netlist_issues(d_no_can4))

    d_swap_br = wiring.diagram()
    d_swap_br.wires = [
        (pts, col, "branch LR" if lbl == "branch LL" else ("branch LL" if lbl == "branch LR" else lbl), d)
        for pts, col, lbl, d in d_swap_br.wires
    ]
    assert any("power wire label mismatch" in msg for msg in _diagram_netlist_issues(d_swap_br))

    # 15) R6 OPUS-2 (W1, W5, W6, W7, W27): swapped rail colours, near-duplicate Rose/Red, and altered safety box text fail
    swapped_24_12 = tuple(
        (wiring.POWER_12V if c == wiring.POWER_24V else (wiring.POWER_24V if c == wiring.POWER_12V else c), n, desc)
        for c, n, desc in wiring.LEGEND_ENTRIES
    )
    assert any("Orange" in msg or "Brown" in msg for msg in _legend_color_issues(swapped_24_12))

    near_dup_5v = tuple(
        ("#c0392c" if c == wiring.POWER_5V else c, n, desc) for c, n, desc in wiring.LEGEND_ENTRIES
    )
    near_issues = _legend_color_issues(near_dup_5v)
    assert any("Rose" in msg for msg in near_issues) and any("too close" in msg for msg in near_issues)

    for old, new in (
        ("COM from cutoff 2, NO to delay relay trigger (fail-safe)", "COM from cutoff 2, NC to delay relay trigger"),
        ("Tee after the key, 5 A fuse", "Tee before the key, 5 A fuse"),
        ("XT30, 15 A each", "XT30, 40 A each"),
    ):
        d_box = wiring.diagram()
        d_box.boxes = {
            title: (x, y, w, h, tuple(line.replace(old, new) for line in lines))
            for title, (x, y, w, h, lines) in d_box.boxes.items()
        }
        assert any("box text mismatch" in msg for msg in _diagram_netlist_issues(d_box)), (old, new)


