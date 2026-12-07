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


def _items() -> dict[str, str]:
    import yaml

    return {item["key"]: str(item) for item in yaml.safe_load((REPO / "bom" / "items.yaml").read_text())["items"]}


def test_c1s_low_end_fuse_test_starts_from_48_v_on_a_cool_plate() -> None:
    """Neon re-check 2026-12-02, tk1-hardware-1 F1, F4: the 47.5 V fuse test followed the 52 V one with the supply left
    at 52 V, so a fresh fuse keyed in on a board that kept 45 V dumped at once, power-clamp-test refused the input, and the
    plate started hot with no abort rule; a fuse that failed had no smaller one in order 1."""
    c1 = _row("C1")
    first, low = c1.index("Then the fuse test"), c1.index("Then the low end")
    assert "outcome (c)" in c1[first:low], "the clamp write may act only after a key cycle"
    low_end = c1[low : c1.index("With the fuse open and before any key cycle")]
    assert low_end.index("back to 48.0 V") < low_end.index("run `power-clamp-test`")
    assert "under 35 C" in low_end and "Pull the key at once if the plate reaches 100 C" in low_end
    assert "0997002.WXN" in _items()["dump-fuse"]


def test_c4s_peak_hold_holds_its_peak_and_cuts_under_load() -> None:
    """F2: 0.47 uF into a 10 Mohm meter drooped 13 V a second at 60 V; the bar landed before the 0.3 s cut."""
    c4 = _row("C4")
    assert "a 0.47 uF" not in c4 and "4.7 uF" in c4 and "MIN/MAX" in c4
    assert "press the e-stop while it holds" in c4
    assert "4.7 uF" in _items()["bridge-bench"] and "tap pigtail" in _items()["bridge-bench"]
    assert "MIN/MAX" in _items()["meters"]


def test_nothing_says_the_class_t_clears_a_failed_minis_arc() -> None:
    """F3: an arc through a failed 5 A MINI takes most of the bus's 50 V and can leave the current under the Class T's."""
    build = (REPO / "docs" / "build.md").read_text()
    assert "the Class T\n  then clears it" not in build and "the Class T then clears it" not in build
    assert "the Class T behind it then clears the fault" not in _items()["servo-feed"]
    assert "UL 248-19" not in _items()["servo-feed"]


def test_the_leg_trunks_are_metered_to_the_metal_they_hang_from() -> None:
    """F5: on the plywood hanger plate the pelvis is apart from T01, so metering to T01 read open whatever the leg did."""
    c9 = _row("C9")
    first = c9.index("isolation check")
    assert "to P02" in c9[first : c9.index("sysid.bench zero --channel")]
    both = c9.index("Both legs")
    assert "both leg trunks to T01 and to P02" in c9[:both] and "second isolation check" in c9[both : both + 80]


def test_c7s_last_isolation_check_follows_the_pack_fuse_wiring() -> None:
    """F6: the check ran before the Class T block and the servo feed fuse were wired."""
    c7 = _row("C7")
    packs = c7[c7.index("Last, the packs") :]
    assert packs.index("LFT30060FBC") < packs.index("isolation check again") < packs.index("put the packs in")


def test_c4s_peak_hold_follows_the_cuts_transient_and_mates_where_it_is_fitted() -> None:
    """tk1-hardware-5 R5-1: 10 ohm and 10 uF took 100 us to charge and read a 65 V spike of 50 to 150 us as 58 V,
    the pass line ignored the UF4007's 1.7 V, and the XT30 tap did not mate the actuators' XT30(2+2)."""
    c4 = _row("C4")
    assert "2.2 ohm" in c4 and "4.7 uF" in c4 and "10 ohm resistor" not in c4
    assert "under 55 V" in c4 and "under 59 V" not in c4 and "diode's 0.7 V" not in c4
    assert "between the board's branch socket and the bench lead's XT30" in c4
    assert "heat-shrink" in c4 and "discharge the capacitor" in c4
    assert "2.2 ohm" in _items()["bridge-bench"] and "10 ohm resistor" not in _items()["bridge-bench"]
    harness = (REPO / "docs" / "harness.md").read_text()
    assert "C4, the peak-hold on a branch cut" in harness


def test_c7s_last_isolation_check_reads_the_class_t_block() -> None:
    """tk1-hardware-5 R5-2: with the key out the board's BAT+ is cut off from the Class T block, so metering it alone
    read a strand from the block to P04 as open."""
    c7 = _row("C7")
    check = c7[c7.index("isolation check again") : c7.index("put the packs in")]
    assert "fuse lead's pack-side XT90" in check and "to P04 and to T01" in check
    assert check.index("pack-side XT90") < check.index("key socket's board-side pin,")


def test_the_packs_wait_for_the_servo_feeds_fuse_everywhere() -> None:
    """tk1-hardware-5 R5-3: section 11 said the packs do not go in behind the 5 A MINI, while C7, order 2 and the BOM
    line left it an open choice."""
    c7 = _row("C7")
    assert "with the 5 A MINI still in it, stop here" in c7
    assert "the packs do not go in behind it" in BUILD.read_text()
    assert "the packs do not go in: C7 stops there" in _items()["servo-feed"]


def test_c1s_fuse_swaps_are_made_with_the_key_out_and_the_clamp_rewritten() -> None:
    """tk1-hardware-5 R5-4: after the low-end fuse opened the bus stayed over 47 V with the dump on, and the new fuse
    went in live; a retry after a key-out ran on a clamp outcome (b) had lost; the proof's dump ran on into the
    overcurrent test."""
    c1 = _row("C1")
    end = c1[c1.index("that is what a fuse opening mid-session looks like") :]
    assert end.index("pull the key") < end.index("fit a new fuse of the passing rating")
    retry = c1[c1.index("if it stops, pull the key") :]
    assert retry.index("power-clamp-test") < retry.index("4.75 A")
    proof = c1[c1.index("as the proof") : c1.index("The branch overcurrent trip")]
    assert "End a dump as before" in proof


def test_the_small_drift_the_hardware_5_recheck_found() -> None:
    """tk1-hardware-5 R5-5."""
    build = BUILD.read_text()
    assert "five 2 A to step down to" in build
    assert "Record all three each time" in _row("C9") and "Record both." not in _row("C9")
    assert "chassis plates" in _row("C8") and "unplugged" in _row("C8")
    assert "C4 needs the multimeter's MIN/MAX" in _items()["meters"]


def test_c1_meters_the_hubs_can_ground_to_its_usb_ground_not_its_shell() -> None:
    """tk1-hardware-4 R4-1: a USB-C shell may reach the hub's ground through a resistor and capacitor or not at all, so a
    hub whose CAN side shares the USB ground could read as isolated."""
    c1 = _row("C1")
    assert "pin 4 (ground)" in c1 and "to the shell of its USB-C socket" not in c1
    assert "anything else is a stop and a question" in c1


def test_section_4_says_x12_is_tapped_through() -> None:
    """tk1-hardware-4 R4-3: X12 is drilled and tapped through since tk1-hardware-3 R3-3."""
    build = BUILD.read_text()
    assert "X12's blind holes" not in build and "its blind thread holds" not in build
    assert "X12's are tapped through" in build


def test_c1s_clamp_test_swaps_its_fuse_before_the_write() -> None:
    """tk1-hardware-6 R6-1: read in order, the clamp test ran power-clamp-test and then pulled the key for the 20 A swap,
    a power cycle before the first 52 V check that read outcome (c) as (a) and (b) as (d); and a 52 V fuse test that
    failed left the supply at 52 V for the 2 A fuse to key in on."""
    c1 = _row("C1")
    clamp = c1[c1.index("The discriminating clamp test") : c1.index("as the proof")]
    assert clamp.index("spare 20 A MINI") < clamp.index("Then run `power-clamp-test`") < clamp.index("Trim the supply to 52 V")
    assert "do not pull the key again until the first 52 V check is done" in clamp
    failed = c1[c1.index("If it has not, pull the key") : c1.index("Then the low end")]
    assert failed.index("back to 48.0 V") < failed.index("under 35 C") < failed.index("Fit a 2 A") < failed.index("power-setup --source bench")
    assert "repeat the 20 key-ins and both fuse tests" in failed
    low = c1[c1.index("If not, pull the key") : c1.index("With the fuse open")]
    assert low.index("back to 48.0 V") < low.index("under 35 C") < low.index("power-setup --source bench")


def test_c1_meters_both_outer_usb_contacts() -> None:
    """tk1-hardware-6 R6-2: "pin 4, the outermost" fits pin 1, +5 V, as well, and which is which flips with the view."""
    c1 = _row("C1")
    assert "the outermost" not in c1
    assert "pin 1 (+5 V) and pin 4 (ground)" in c1 and "meter both" in c1 and "off the plug's metal shell" in c1


def test_c4s_peak_hold_survives_its_switch_on_and_says_what_it_misses() -> None:
    """tk1-hardware-6 R6-3: the 2.2 ohm carries about 21 A for 10 us at every branch switch-on, and the hold reads a
    peaked transient under 150 us several volts low, so 57 V passed 65 V spikes."""
    c4 = _row("C4")
    assert "2.2 ohm 2 W wirewound or metal-oxide" in c4 and "2 W" in _items()["bridge-bench"]
    rest = c4[c4.index("before the hold, read the meter") : c4.index("press the e-stop while it holds")]
    assert "0.3 to 1.5 V under the supply's 48.0 V" in rest and "VBUS" in rest
    assert "Only an oscilloscope proves such a peak under 60 V" in c4 and "follows the cut's transient" not in c4
    harness = (REPO / "docs" / "harness.md").read_text()
    assert "2.2 ohm 2 W" in harness


def test_order_4s_standoff_check_allows_for_the_screws_point() -> None:
    """tk1-hardware-6 R6-4: a screw turned in to a mark 10 mm from its tip proves only 8.6 mm of full thread, since its
    point lacks up to two pitches."""
    from cad.lib.build import PITCH, POINT_PITCHES
    from cad.lib.hardware import STANDOFF_THREAD

    build = BUILD.read_text()
    assert "marked with the paint pen 10 mm from its tip" not in build
    least = STANDOFF_THREAD + POINT_PITCHES * PITCH["M4"]
    assert f"its length less that is at least {least:.1f} mm" in build


def test_the_isolation_check_keeps_the_board_lead_in_the_reading() -> None:
    """tk1-hardware-6 R6-5: unplugging the XT60 to reach BAT+ leaves the key's lead and the servo feed's holder out of
    the reading, and section 7 still skipped the Class T block."""
    c7 = _row("C7")
    check = c7[c7.index("isolation check again") : c7.index("put the packs in")]
    assert "the XT60 left mated" in check and "servo feed's fuse holder" in check
    section7 = " ".join(BUILD.read_text().split("## 7.")[1].split("\n## ")[0].split())
    assert "the XT60 left mated" in section7 and "pack-side XT90" in section7 and "key socket's\n  board-side pin" not in section7 and "key socket's board-side pin," in section7


def test_c1s_clamp_test_trims_back_whether_or_not_it_dumped() -> None:
    """tk1-hardware-7 R7-1: the trim back to 48.0 V hung on ending a dump, so a board that acts only after a power cycle
    (no jump at the first 52 V) was keyed in again at 52 V with the 20 A fuse, and one that kept nothing went into
    power-setup at 52 V; the swap back to the 3 A before the key-ins had no key-out."""
    c1 = _row("C1")
    first = c1[c1.index("Trim the supply to 52 V: a 5.2 A jump") : c1.index("run `power-read-clamp`")]
    assert "Jump or none, trim back to 48.0 V" in first
    assert first.index("Jump or none") < first.index("Then pull the key for 5 s")
    proof = c1[c1.index("as the proof") : c1.index("The branch overcurrent trip")]
    assert "With no jump, trim straight back to 48.0 V" in proof
    assert "pull the key, swap the 20 A MINI back for a new 3 A fuse" in c1
    from pathlib import Path as _Path

    bench = (_Path(__file__).resolve().parent.parent / "sysid" / "bench.py").read_text()
    assert "Jump or none, trim back" in bench


def test_the_isolation_check_reads_the_negative_through_the_pack_side_xt90() -> None:
    """tk1-hardware-7 R7-2: the loop key breaks only +, so its socket has one board-side pin and no BAT-; section 7
    read the pack-side XT90 only after C7, and C5 still asked for BAT+ and BAT- with the XT60 free to come out."""
    section7 = " ".join(BUILD.read_text().split("## 7.")[1].split("\n## ")[0].split())
    assert "once C7 has fitted the Class T block" not in section7 and "breaks only the + side" in section7
    for step in ("C5", "C7"):
        row = _row(step)
        assert "the XT60 left mated" in row and "key socket's board-side pin" in row, step
        assert "the board's BAT+ and BAT- to T01" not in row, step
    assert "board-side pins" not in BUILD.read_text()


def test_order_4_rechecks_a_short_end_with_a_flat_point() -> None:
    """tk1-hardware-7 R7-3: most points are shorter than two pitches, so 11.4 mm could reject a good standoff."""
    build = BUILD.read_text()
    assert "filed flat back to its first full thread, which passes at 10.0 mm in" in build
