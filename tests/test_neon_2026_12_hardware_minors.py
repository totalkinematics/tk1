"""Neon review 2026-12-02, tk1 minors: the harness table, the BOM's lines, C3, the wiring drawing and the test run."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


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
