"""The wiring diagram is generated, and the stop paths it shows are the fail-safe series loops build.md describes."""

from __future__ import annotations

from tools import wiring


def test_the_committed_diagram_matches_its_generator(tmp_path, monkeypatch) -> None:
    committed = wiring.OUT.read_text()
    monkeypatch.setattr(wiring, "OUT", tmp_path / "wiring.svg")
    assert wiring.main() == 0
    assert (tmp_path / "wiring.svg").read_text() == committed, "run tools.wiring and commit docs/img/wiring.svg"


def test_the_stop_trigger_is_one_series_loop_and_the_no_contacts_are_unused() -> None:
    svg = wiring.OUT.read_text()
    assert "series loop: 5 V, e-stop NC 2, RC COM-NC, 0.3 s off-delay relay" in svg
    assert "NC 1 + 100 C resistor cutoff: GPIO 4 to GND" in svg
    assert svg.count("NO contact: not used") == 2, "neither the e-stop NO nor the RC relay NO may be wired"
    assert "COM-NO is in" not in svg
