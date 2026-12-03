"""Neon re-check 2026-12-02, tk1-control-5: the walk arming's void, and the arrival check of the daemon's locked memory.

R5-1: a void raised its time line to the voided file's own time, so after a wall clock stepped back an operator's new
arming was refused until the clock caught up. The void now records the file it found by identity and sets the line to
the wall clock's now.
R5-2: a daemon started with an arming file in place voided it by time alone, so a file whose time lay ahead of a clock
stepped back counted on a fresh start. The start now voids the file in place the same way a trip does.
R5-3: the mini PC's arrival check never looked at whether the daemon's memory is locked.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from lowlevel import daemon as daemon_module
from tests.test_review_2026_12_daemon import _arm, _legs

ROOT = Path(__file__).resolve().parents[1]


def _arm_at(path: Path, made: float, seconds: float) -> None:
    """An arming renamed in whole, as arm-walk does, made at `made` on the wall clock."""
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(f"{made + seconds!r}\n")
    scratch.chmod(0o644)
    os.utime(scratch, (made, made))
    os.replace(scratch, path)


def test_a_new_arming_counts_at_once_after_a_clock_stepped_back(tmp_path, monkeypatch) -> None:
    arming = tmp_path / "walk-armed"
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        _arm(arming, 600)
        assert daemon.call("status", {})["walk_armed_until"] is not None
        stepped = time.time() - 30.0
        monkeypatch.setattr(daemon_module.time, "time", lambda: stepped)
        assert daemon.call("disarm_walk", {})["ok"]
        assert daemon.call("status", {})["walk_armed_until"] is None, "the disarmed file must not count"
        _arm_at(arming, stepped + 5.0, 600)  # the operator arms again, on the stepped-back clock
        assert daemon.call("status", {})["walk_armed_until"] is not None, daemon.call("status", {})["walk_not_armed"]
    finally:
        monkeypatch.undo()
        daemon.stop()


def test_a_daemon_started_beside_an_arming_from_a_clock_since_stepped_back_starts_disarmed(tmp_path) -> None:
    arming = tmp_path / "walk-armed"
    _arm_at(arming, time.time() + 30.0, 600)  # made before an NTP step set the clock back 30 s
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        status = daemon.call("status", {})
        assert status["walk_armed_until"] is None, "an arming made before the daemon started counts"
        _arm_at(arming, time.time(), 600)
        assert daemon.call("status", {})["walk_armed_until"] is not None, "a new arming must count"
    finally:
        daemon.stop()


def test_the_mini_pc_arrival_check_reads_the_daemons_locked_memory() -> None:
    build = (ROOT / "docs" / "build.md").read_text()
    check = build[build.index("- Mini PC, within Amazon's 30 days") : build.index("- CAN hub, the week it lands")]
    assert "VmLck" in check and "MainPID" in check
    software = (ROOT / "docs" / "software.md").read_text()
    assert "grep VmLck /proc/$(systemctl show -p MainPID --value tk1-timing)/status" in software, "the same block there"
