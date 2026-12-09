"""Neon review 2026-12-02, tk1 minors: the harness table, the BOM's lines, C3, the wiring drawing and the test run."""

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "docs" / "build.md"


def _items() -> dict[str, dict]:
    return {item["key"]: item for item in yaml.safe_load((REPO / "bom" / "items.yaml").read_text())["items"]}


def test_each_bridge_lead_is_listed_once() -> None:
    """F12: the e-stop sense pair and receiver channel 5's lead to the bridge were each listed twice, at 375 and 2 x 600 mm
    and at 200 and 400 mm. The signal runs keep the lengths cad/torso.py's layout gives."""
    from tools import harness

    leads = [run for run, *_ in harness.POWER_LEADS]
    assert not any("NC 1" in run and "IMU bridge" in run for run in leads), leads
    assert not any("channel 5" in run and "IMU bridge" in run for run in leads), leads
    runs = {name: cable for _, name, _, cable in harness.other_runs()}
    assert "GPIO 4" in runs["e-stop sense pair to the IMU bridge"]
    assert "GPIO 5" in runs["RC receiver channel 5 to the IMU bridge"]
    assert "1 kohm" in runs["RC receiver channel 5 to the IMU bridge"]


def test_the_rs03_power_plug_is_the_cable_mount_part() -> None:
    """F12: Amass's XT30UW is the right-angle board-mount socket; the cable-mount plug is the XT30U-F."""
    from tools import harness

    assert "XT30UW" not in harness.render()
    assert "XT30U-F" in harness.render()


def test_a_sold_out_pack_is_not_priced_as_listed() -> None:
    """F13: the CNHL pack was sold out at every warehouse on 2026-11-18, yet its line counted toward the listed share."""
    battery = _items()["battery"]
    assert "sold out" in battery["notes"] and battery["basis"] != "listed"


def test_the_thermal_plates_name_their_hand() -> None:
    """F13: L03 and L08 are handed; the line and the cart said "one more L03 and one more L08"."""
    for text in (_items()["thermal-plates"]["name"], next(line for line in BUILD.read_text().splitlines() if "C4b's plates" in line)):
        assert "L03_L" in text and "L08_L" in text, text
    for part in ("L03_L", "L08_L"):
        assert (REPO / "cad" / "out" / "dxf" / f"{part}.dxf").exists()


def test_the_router_note_says_what_the_boards_5v_feeds() -> None:
    """F13: the hub moved to its own 12 V to 5 V converter (R4-PW-5); the router's note still put it on the board's 5 V."""
    assert "already feeds the USB hub" not in _items()["router"]["notes"]


def test_every_table_in_build_md_follows_a_blank_line() -> None:
    """F13: the order 2 cart table followed a paragraph with no blank line, so GitHub rendered it as text."""
    lines = BUILD.read_text().splitlines()
    for i, line in enumerate(lines[1:], 1):
        if line.startswith("|") and not lines[i - 1].startswith("|"):
            assert not lines[i - 1].strip(), f"docs/build.md line {i + 1}: a table right after text"


def _row(step: str) -> str:
    return next(line for line in BUILD.read_text().splitlines() if line.startswith(f"| {step} |"))


def test_c3_takes_the_order_1_rs03_and_reads_the_threads_before_bolting() -> None:
    """F14: C3's scope named only the three arm models in order 1, though C4 loads the legs' spare RS03 from order 1; and
    its angle check bolted the gauge bar to an output before the thread-depth check, which says it comes before anything
    is bolted to a new model's first unit."""
    c3 = _row("C3")
    assert "RS03" in c3.split(" | ")[1]
    assert c3.index("Output threads and pins") < c3.index("bolt the gauge bar")


def _on_edge(point: tuple[float, float], box: tuple) -> bool:
    (x, y), (bx, by, bw, bh, _) = point, box
    inside = bx - 0.5 <= x <= bx + bw + 0.5 and by - 0.5 <= y <= by + bh + 0.5
    return inside and min(abs(x - bx), abs(x - bx - bw), abs(y - by), abs(y - by - bh)) < 0.5


def test_the_wiring_drawing_feeds_both_3a_fuses_off_the_12v_rail_and_wires_the_delay_relay() -> None:
    """F15: the 12 V to 5 V converter's feed left the phone module's branch below its 3 A fuse label, so the two fuses
    read as in series, and the FRM01 box had no wire to the stop loop, the board or its 5 V."""
    from tools import wiring

    drawing = wiring.diagram()
    rail_y = next(points for points, _, label, _ in drawing.wires if label == "12 V")[-1][1]
    fused = [points for points, _, label, _ in drawing.wires if label == "3 A fuse"]
    assert len(fused) == 2 and all(points[0][1] == rail_y for points in fused), fused
    assert fused[0][0][0] != fused[1][0][0], "each feed has its own drop off the rail"
    relay = next(box for title, box in drawing.boxes.items() if title.startswith("Stop delay relay"))
    ends = [end for points, _, _, _ in drawing.wires for end in (points[0], points[-1])]
    assert sum(_on_edge(end, relay) for end in ends) >= 3, "trigger loop in, output to the board, 5 V"


def test_a_run_can_require_the_cad_tests() -> None:
    """Minor (tk1-cad-mechanical #8): without the cad extra, plain pytest skipped every CAD test module and exited 0.
    TK1_REQUIRE_CAD=1 makes a missing package stop the run instead."""
    from tests import conftest

    assert conftest.cad_problem(frozenset({"cadquery"}), {"TK1_REQUIRE_CAD": "1"})
    assert conftest.cad_problem(frozenset({"cadquery"}), {}) is None
    assert conftest.cad_problem(frozenset({"cadquery"}), {"TK1_REQUIRE_CAD": "0"}) is None
    assert conftest.cad_problem(frozenset(), {"TK1_REQUIRE_CAD": "1"}) is None


def test_the_build_guides_test_run_requires_the_cad_tests() -> None:
    """Minor (tk1-cad-mechanical #8): the conftest switch does nothing unless the gate sets it. Section 1's pytest line,
    run after `uv sync --extra cad`, now stops on a missing cad package instead of passing on skipped CAD tests."""
    section = BUILD.read_text().split("## 1.", 1)[1].split("## 2.", 1)[0]
    runs = [line for line in section.splitlines() if "uv run pytest" in line]
    assert runs and all(line.startswith("TK1_REQUIRE_CAD=1 uv run pytest") for line in runs), runs


def test_a_run_that_requires_the_cad_tests_stops_at_configure(monkeypatch) -> None:
    """Neon re-check 2026-12-02, tk1-hardware-2 R2-4: the hook itself, not only cad_problem, stops the run."""
    from tests import conftest

    monkeypatch.setattr(conftest, "MISSING", frozenset({"cadquery"}))
    monkeypatch.setenv(conftest.REQUIRE_CAD, "1")
    with pytest.raises(pytest.UsageError):
        conftest.pytest_configure(None)
    monkeypatch.setenv(conftest.REQUIRE_CAD, "0")
    conftest.pytest_configure(None)


def test_the_guides_test_lines_require_the_cad_tests() -> None:
    """R2-4: every workstation line that runs the whole suite or a CAD test sets TK1_REQUIRE_CAD=1."""
    for path, line in (("docs/software.md", "uv run pytest "), ("README.md", "uv run pytest "), ("CLAUDE.md", "pytest`")):
        text = (REPO / path).read_text()
        assert line in text, (path, line)
        assert all("TK1_REQUIRE_CAD=1" in row for row in text.splitlines() if line in row), path
    plan = (REPO / "docs" / "plan.md").read_text()
    for name in ("test_actuator_interfaces.py", "test_grasp.py", "test_bom.py"):
        assert f"TK1_REQUIRE_CAD=1 pytest tests/{name}" in plan, name


def _rows() -> dict[str, list[str]]:
    return {row.split("|")[1].strip(): row.split("|") for row in BUILD.read_text().splitlines() if row.startswith("| C")}


def test_the_grounds_section_7_rests_on_are_measured_before_they_carry_current() -> None:
    """R2-1, R2-2: section 7 branched on what C1 found of the hub's CAN side, which C1 never measured; the board's three
    negatives were assumed one; the buck converter's arrival check was only in the BOM's notes; the hub-to-pack check had
    no step; and channel 5's ground wire was measured only after C7's 30-minute run."""
    rows = _rows()
    stage_1 = rows["C1"][2].split("(2)")[0]
    assert "isolated" in stage_1 and "5 V output socket" in stage_1 and "BAT-" in stage_1
    build = BUILD.read_text()
    arrival = build[build.index("Order-2 arrival checks") : build.index("### Placing order 4")]
    assert "24 V to 12 V converter" in arrival and "under 1 ohm" in arrival
    assert "hub CAN GND pin to the board's BAT-" in rows["C5"][3]
    assert "its ground to the bridge's GND" in rows["C6"][3]
    assert "under 0.1 A" in rows["C6"][4]


def test_the_harness_names_c1s_finding_the_divider_and_the_bench_ground_jumper() -> None:
    """R2-2, R2-3."""
    from tools import harness

    text = harness.render()
    assert "stays open unless C1 found its CAN" in text
    assert "1 kohm over 2 kohm divider" in text
    assert "receiver's ground to the bridge's GND" in text
    assert (REPO / "docs" / "harness.md").read_text() == text
