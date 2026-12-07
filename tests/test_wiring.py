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
    rects = []
    texts = []
    paths = []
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
            paths.append((pts, float(el.attrib.get("stroke-width", 2.2))))

    issues: list[str] = []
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

    for pts, stroke in paths:
        half = stroke / 2.0
        for (px0, py0), (px1, py1) in zip(pts, pts[1:], strict=False):
            sx0, sx1 = min(px0, px1), max(px0, px1)
            sy0, sy1 = min(py0, py1), max(py0, py1)
            assert px0 == px1 or py0 == py1, f"expected axis-aligned wire segment, got {(px0, py0)} -> {(px1, py1)}"
            for tx0, ty0, tx1, ty1, val in texts:
                if sx0 - half < tx1 and sx1 + half > tx0 and sy0 - half < ty1 and sy1 + half > ty0:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses {val!r}")
            for rx, ry, rw, rh in rects:
                if py0 == py1 and ry < py0 < ry + rh and sx0 < rx + rw and sx1 > rx:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses rect ({rx},{ry},{rw},{rh})")
                if px0 == px1 and rx < px0 < rx + rw and sy0 < ry + rh and sy1 > ry:
                    issues.append(f"wire ({px0},{py0})->({px1},{py1}) crosses rect ({rx},{ry},{rw},{rh})")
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
    """Check wire-vs-wire crossings, T-junction dot coverage, and voltage-vs-colour legend parity."""
    import re
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg_text)
    paths: list[tuple[int, list[tuple[float, float]], str]] = []
    circles: set[tuple[float, float]] = set()
    texts: list[tuple[float, float, str, str]] = []

    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "path":
            pts = [tuple(float(v) for v in tok[1:].split(",")) for tok in el.attrib["d"].split()]
            paths.append((len(paths), pts, el.attrib.get("stroke", "")))
        elif tag == "circle":
            circles.add((round(float(el.attrib["cx"]), 2), round(float(el.attrib["cy"]), 2)))
        elif tag == "text":
            texts.append(
                (float(el.attrib["x"]), float(el.attrib["y"]), el.attrib.get("fill", ""), el.text or "")
            )

    segs = [
        (idx, color, a, b)
        for idx, pts, color in paths
        for a, b in zip(pts, pts[1:], strict=False)
    ]
    horiz = [s for s in segs if s[2][1] == s[3][1]]
    vert = [s for s in segs if s[2][0] == s[3][0]]

    issues: list[str] = []
    power_colors = getattr(wiring, "POWER_COLORS", {wiring.POWER})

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

    # 2) Every T-junction (endpoint of one wire strictly inside a segment of another wire) must have a <circle> dot
    tees: set[tuple[float, float]] = set()
    for idx, pts, _ in paths:
        for ex, ey in (pts[0], pts[-1]):
            for o_idx, _, (ox0, oy0), (ox1, oy1) in segs:
                if o_idx == idx:
                    continue
                if oy0 == oy1 == ey and min(ox0, ox1) < ex < max(ox0, ox1):
                    tees.add((round(ex, 2), round(ey, 2)))
                if ox0 == ox1 == ex and min(oy0, oy1) < ey < max(oy0, oy1):
                    tees.add((round(ex, 2), round(ey, 2)))
    for tx, ty in sorted(tees):
        if (tx, ty) not in circles:
            issues.append(f"undotted T-junction at ({tx:g},{ty:g})")

    # 3) Every voltage label drawn in a power colour must match that colour's declared voltage band
    bands: dict[str, tuple[int, int]] = getattr(
        wiring,
        "POWER_VOLTAGE_BANDS",
        {wiring.POWER: (44, 56)},
    )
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
    return issues


def test_diagram_has_no_power_crossings_dots_every_tee_and_matches_voltage_legend() -> None:
    """R4 OPUS-1: every power voltage rail uses its own legend-documented colour, every real T-junction
    carries a filled junction dot, and no two power (or same-colour) wires cross each other."""
    svg = wiring.OUT.read_text()
    assert hasattr(wiring, "POWER_COLORS") and len(wiring.POWER_COLORS) >= 4
    issues = _svg_topology_issues(svg)
    assert not issues, "SVG topology/legend issues:\n" + "\n".join(issues)

    # Confirm the 3 real power tees are actually rendered as filled <circle> dots
    assert svg.count("<circle ") >= 3
    # Confirm legend describes all 4 power rail voltage colours accurately
    assert "44 to 56 V" in svg and "24 V" in svg and "12 V" in svg and "5 V" in svg
    assert "Red: 44 to 50 V power." not in svg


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


