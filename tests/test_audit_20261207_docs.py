"""Regression and consistency tests for the 2026-12-07 tk1-power-bom-docs audit."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "docs" / "build.md"
HARNESS = REPO / "docs" / "harness.md"
WIRING_SVG = REPO / "docs" / "img" / "wiring.svg"
ITEMS = REPO / "bom" / "items.yaml"


def _row(step: str) -> str:
    return next(line for line in BUILD.read_text().splitlines() if line.startswith(f"| {step} |"))


def _section(number: int) -> str:
    text = BUILD.read_text()
    start = text.index(f"\n## {number}. ")
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else None]


# --- tk1-power-bom-docs-1: RC stop relay wired COM-NO (fail-safe, matching rc_input.h)


def test_rc_stop_relay_is_wired_com_no_matching_rc_input_polarity() -> None:
    """tk1-power-bom-docs-1: rc_input.h defines RUN as 1700-2200 us, which energizes the Flyingtech
    PWM relay (closing COM-NO and opening COM-NC). Wiring COM-NC in the active-HIGH FRM01 trigger
    loop both inverts RUN/STOP and fails dangerous on receiver/coil/signal loss."""
    rc_h = (REPO / "lowlevel" / "firmware" / "imu_bridge" / "rc_input.h").read_text()
    lo = int(re.search(r"RC_RUN_MIN_US\s*=\s*(\d+)", rc_h).group(1))
    hi = int(re.search(r"RC_RUN_MAX_US\s*=\s*(\d+)", rc_h).group(1))
    assert lo > 1500 and hi >= 2000, "sanity check: rc_input.h RUN is above 1500 us relay threshold"

    wiring_sec = " ".join(_section(7).split())
    assert "cutoff 2) and the RC relay's COM and NO" in wiring_sec
    assert "RC relay's COM and NC" not in wiring_sec
    assert "The RC relay's COM and NO are not used" not in wiring_sec
    assert "losing the transmitter closes the relay and cuts motor power" not in wiring_sec
    assert "opens the relay's NO contact" in wiring_sec

    svg = WIRING_SVG.read_text()
    assert "RC COM-NO" in svg and "RC COM-NC" not in svg
    assert "NC contact: not used" in svg and "NO contact: not used" not in svg

    harness = HARNESS.read_text()
    assert "RC relay COM and NO" in harness and "RC relay COM and NC" not in harness

    c1 = _row("C1")
    assert "boot protection" in c1 and "STOP then RUN" in c1

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    assert "COM-NO" in items["rc-relay"]["notes"]
    assert "NC as wired now" not in items["rc-relay"]["notes"]
