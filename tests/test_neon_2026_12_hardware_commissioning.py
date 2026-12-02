"""Neon review 2026-12-02, C8: docs/build.md's commissioning table, read top to bottom, must be safe to follow.

At 124bdaf it was not: C6 called `stand` (all ten arm actuators at working gain) before C7 zeroed a single arm
joint and before C6a read the IMU signs, C6 and C7 called `pick` before C7a tied the camera to the hand, C7 fitted the
2.2 kA packs before the tethered session that section 7 asks for on every new harness, and C9 stood and walked the
legs before C9a read their IMU signs and ran its hoisted frozen-daemon check after switching to the floor daemon.
Each test reads the steps in the order a builder does: row by row, and left to right inside a row.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "docs" / "build.md"

ARM_NUDGE = "sysid.bench nudge --channel <bus> --joint"


def _rows() -> list[tuple[str, str]]:
    """Section 8's commissioning rows, in table order, as (step, whole row)."""
    text = BUILD.read_text()
    start = text.index("## 8. Commissioning")
    section = text[start : text.index("\n## ", start + 1)]
    rows = [(line.split("|")[1].strip(), line) for line in section.splitlines() if line.startswith("| C")]
    return [(step, row) for step, row in rows if re.fullmatch(r"C\d+[a-z]?", step)]


def _row(step: str) -> str:
    return dict(_rows())[step]


def _index(step: str) -> int:
    return [name for name, _ in _rows()].index(step)


DAEMON_STARTS = ("run the daemon", "daemon `--real`", "systemctl start tk1-daemon")


def test_no_daemon_runs_the_arms_before_every_arm_joint_is_zeroed_and_nudged() -> None:
    """The daemon's `stand` enables all ten arm actuators at working gain (C3's mention of `stand` is prose about it)."""
    rows = _rows()
    first_nudge = next(i for i, (_, row) in enumerate(rows) if ARM_NUDGE in row)
    first_daemon = next(i for i, (_, row) in enumerate(rows) if any(start in row for start in DAEMON_STARTS))
    assert first_nudge < first_daemon, (
        f"{rows[first_daemon][0]} runs the daemon before {rows[first_nudge][0]} zeroes and nudges the arm joints"
    )
    row = rows[first_nudge][1]
    assert row.index("sysid.bench zero --channel <bus> --joint") < row.index(ARM_NUDGE)


TOP_HALF_POWER = ("servo-id", "20 key-ins", ARM_NUDGE)
"""What first puts current through the torso's harness: C5's servos run off the RSDW60G-12 that tees off the robot's
bus (order 2), and it takes 20 key-ins there; then the arm trunks at the first nudge."""


def test_top_half_first_power_is_isolation_checked_then_tethered() -> None:
    """Section 7: over 1 Mohm to T01 before power, and every new harness powered tethered first (18.75 A).

    At ad6333e the check and the tether opened C5a, after C5 had already run the servos and 20 key-ins on the torso's
    harness with no source named (Neon review 2026-12-02, C8 follow-up)."""
    rows = _rows()
    top = "\n".join(row for _, row in rows[_index("C5") :])
    first_power = min(top.index(phrase) for phrase in TOP_HALF_POWER)
    assert "1 Mohm" in top and "power_source: bench" in top
    assert top.index("1 Mohm") < top.index("power_source: bench") < first_power, (
        "the torso's harness carries current before it is metered and tethered"
    )
    first_nudge = next(i for i, (_, row) in enumerate(rows) if ARM_NUDGE in row)
    assert first_nudge < _index("C6")
    nudge_row = rows[first_nudge][1]
    assert "plug the arm trunks back in" in nudge_row
    assert nudge_row.index("plug the arm trunks back in") < nudge_row.index(ARM_NUDGE)


def test_packs_go_in_only_after_the_tethered_session() -> None:
    table = "\n".join(row for _, row in _rows())
    assert "logs/power/packs.csv" in table and "logs/power/tethered.csv" in table
    assert table.index("logs/power/tethered.csv") < table.index("logs/power/packs.csv"), (
        "the packs' arrival check and fitting come before the tethered first session"
    )
    c7 = _row("C7")
    tail = c7[c7.index("logs/power/packs.csv") :]
    assert "1 Mohm" in tail or "isolation check" in tail, "the isolation check is repeated before the packs go in"


def test_top_half_imu_signs_before_any_stand() -> None:
    c6 = _row("C6")
    assert "C6a" in c6 and "`stand`" in c6
    assert c6.index("C6a") < c6.index("`stand`"), "C6 calls `stand` before C6a's signs are read"
    assert c6.index("level-imu") < c6.index("`stand`")


def test_no_pick_before_the_camera_is_tied_to_the_hand() -> None:
    """C7a is 'camera to hand, before the first `pick`': a pick named earlier must send the builder through C7a first."""
    for step, row in _rows()[: _index("C7a")]:
        for word in ("`pick`", "Pick up the red block"):
            if word in row:
                assert "C7a" in row and row.index("C7a") < row.index(word), f"{step} picks before C7a"


def test_leg_power_is_isolation_checked_and_signs_read_before_the_first_leg_stand() -> None:
    c9 = _row("C9")
    assert "1 Mohm" in c9 or "isolation check" in c9
    check = c9.index("1 Mohm") if "1 Mohm" in c9 else c9.index("isolation check")
    assert check < c9.index("sysid.bench zero --channel <bus> --joint"), "the leg harness is powered before it is metered"
    assert "C9a" in c9 and c9.index("C9a") < c9.index("`stand`"), "C9 stands the legs before C9a reads the signs"
    assert _index("C9a") > _index("C9") or c9.index("C9a") < c9.index("`stand`")


def test_every_leg_joint_is_nudged_before_the_first_leg_stand() -> None:
    """The first leg alone on the hanger plate is nudged joint by joint; the second, mirrored, leg carries its own sign
    errors, so its joints are nudged too before the daemon stands both (C8 follow-up)."""
    c9 = _row("C9")
    both = c9.index("Both legs")
    assert "sysid.bench nudge" in c9[both : c9.index("`stand`", both)], "the second leg stands before it is nudged"


def test_frozen_daemon_check_runs_hoisted_before_the_floor_daemon() -> None:
    c9 = _row("C9")
    assert c9.index("c9_freeze.log") < c9.index("use `tk1-daemon` from then on"), (
        "the hoisted frozen-daemon check is written after the switch to the floor daemon"
    )
