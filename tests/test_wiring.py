"""The wiring diagram is generated, and the stop paths it shows are the fail-safe series loops build.md describes."""

from __future__ import annotations

from tools import wiring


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


def test_the_diagram_has_no_text_overflows_or_collisions() -> None:
    """tk1-power-bom-docs-16: no text element overflows its enclosing box, collides with another text, or crosses a box."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(wiring.OUT.read_text())
    rects = []
    texts = []
    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "rect" and el.attrib.get("width") != "100%":
            rects.append(
                (float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["width"]), float(el.attrib["height"]))
            )
        elif tag == "text":
            x = float(el.attrib["x"])
            y = float(el.attrib["y"])
            size = float(el.attrib.get("font-size", 13))
            weight = el.attrib.get("font-weight", "400")
            val = el.text or ""
            cw = size * (0.58 if weight in ("600", "700") else 0.54)
            texts.append((x, y - 0.8 * size, x + len(val) * cw, y + 0.2 * size, val))

    for rx, ry, rw, rh in rects:
        for x0, y0, x1, y1, val in texts:
            if rx <= x0 <= rx + rw and ry <= (y0 + y1) / 2 <= ry + rh:
                assert x1 <= rx + rw - 4, f"right overflow ({x1 - (rx + rw):.1f}px): {val!r}"
                assert y1 <= ry + rh - 2, f"bottom overflow ({y1 - (ry + rh):.1f}px): {val!r}"

    for i, (ax0, ay0, ax1, ay1, aval) in enumerate(texts):
        for bx0, by0, bx1, by1, bval in texts[i + 1 :]:
            assert not (ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1), f"collision: {aval!r} <-> {bval!r}"

    for x0, y0, x1, y1, val in texts:
        for rx, ry, rw, rh in rects:
            starts_in = rx <= x0 <= rx + rw and ry <= (y0 + y1) / 2 <= ry + rh
            overlaps = x0 < rx + rw and rx < x1 and y0 < ry + rh and ry < y1
            assert not (overlaps and not starts_in), f"external text crosses box: {val!r}"

