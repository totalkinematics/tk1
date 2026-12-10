"""Fable R4, fix batch 3: the build guide's procedures and gates that needed no hardware change.

The RobStride email, the order-2 and order-4 placement sequences, C2's byte order, the neck zero, the grounding
decision, the end of a session and the legs gate's lap rule. Numbers the guide quotes are read from where they live:
lowlevel/safety.py, spec.robot and the BOM.
"""

from __future__ import annotations

import math
import re
import struct

import pytest

from lowlevel.policy import DEFAULT_POLICY
from lowlevel.safety import LIMITS
from spec.robot import DIMENSIONS
from tests.test_review_r4_order2 import BUILD, PLAN, _flat, _rows, _section, needs_cad_out
from tools import bom


def test_c7a_zeroes_the_neck_at_the_cameras_own_pitch() -> None:
    """skills/vision.py adds DIMENSIONS.depth_pitch to the head's tilt for the depth camera, so at tilt zero the
    RealSense's face is that far from vertical. Zeroed at 90.0 degrees every `locate` at 0.5 m landed 0.23 m off."""
    pitch = math.degrees(DIMENSIONS.depth_pitch)
    row = _rows()["C7a"]
    assert f"front face reads {90.0 - pitch:.1f} degrees to it" in row
    assert f"pitched {pitch:.1f} degrees down" in row and "`depth_pitch`" in row
    assert "reads 90.0 degrees" not in row
    assert f"{0.5 * math.tan(DIMENSIONS.depth_pitch):.2f} m off" in row
    assert "leaning forward at the top" in row, "a gauge reads the same angle leaning either way"


@needs_cad_out
def test_order_2_is_placed_so_the_actuators_windows_cover_their_tests() -> None:
    text = BUILD.read_text()
    placing = text.split("### Placing order 2")[1].split("### Placing order 4")[0]
    table, checks = placing.split("Order-2 arrival checks")
    rows = [line for line in table.splitlines() if line.startswith("| ") and not line.startswith("| When | Seller")]
    missing = [seller for seller in bom.carts(bom.build(), 2) if not any(seller in row.split("|")[2] for row in rows)]
    assert not missing, f"the order-2 placement table has no row for {missing}"
    assert "Amazon (RobstrideDynamics)" in rows[-1].split("|")[2], "the actuators are ordered last"
    assert rows[-1].split("|")[1].strip().startswith("When JLCCNC's tracking shows the parcel shipped")
    day_0 = [row for row in rows if row.split("|")[1].strip().startswith("Day 0")]
    assert any("JLCCNC" in row.split("|")[2] for row in day_0) and any("RealSense reseller" in row.split("|")[2] for row in day_0)
    for check in ("C3 the week it lands", "C4b", "before day 30", "streaming at once for 10", "section 11's arrival check"):
        assert check in _flat(checks), check
    assert "cannot be held under load before their own windows close" in _flat(checks), "the order-1 RS00 and EL05"
    order_4 = _flat(text.split("### Placing order 4")[1].split("## 3.")[0])
    assert "When JLCCNC's parcel has shipped: the twelve actuators" in order_4
    assert "`logs/receiving.csv`" in text and "return window closes" in _flat(text)


def test_c2_records_the_voltage_byte_order_from_the_raw_log() -> None:
    row = _rows()["C2"]
    low_first = struct.pack("<H", round(48.0 * 100)).hex(" ")
    high_first = struct.pack(">H", round(48.0 * 100)).hex(" ")
    assert f"`{low_first}` is low byte first" in row and f"`{high_first}` is high byte first" in row
    assert "`logs/power/c1_raw.csv`" in row and "48.0 V" in row and "Record which" in row
    assert "`lowlevel.powerboard.VOLTS_ORDER`, which ships as low byte first" in row and "before C7 fits the packs" in row
    assert "It no longer guesses" in row and "_volts" not in row
    from lowlevel import powerboard

    assert powerboard.VOLTS_ORDER == "<H" and powerboard.VOLTS_ORDER_VERIFIED is False
    assert not hasattr(powerboard, "_volts")
    assert "That passes for either byte order at every voltage the bench supply can make" not in row
    assert "`VOLTS_ORDER_VERIFIED = True`" in row and "46.28 V <-> 51.38 V" in row
    assert "22 narrow bands" in row and "such as" in row
    wrong = struct.unpack("<H", struct.pack(">H", round(48.0 * 100)))[0] / 100.0
    assert f"with the constant wrong 48.0 V reads {wrong:.1f} V" in row
    assert f"reads 48.0 V as {wrong:.1f} V" in PLAN.read_text()
    assert "on one conductor of that actuator's branch lead" in row and "within 10% or 0.1 A" in row
    assert "The driver reads either byte order" not in PLAN.read_text()
    sw_text = (BUILD.parent / "software.md").read_text()
    assert "VOLTS_ORDER_VERIFIED" in sw_text and "voltage_untrusted" in sw_text and "0.8 s" in sw_text
    assert "22 narrow bands" in sw_text and "such as" in sw_text
    assert "shares that session proof" in row and "single status snapshot" in row
    assert "shares a running daemon's session proof" in sw_text and "single snapshot" in sw_text


def test_section_7_states_the_branch_overcurrent_setting(monkeypatch) -> None:
    from lowlevel import powerboard as pb

    wiring = _flat(_section("## 7. Wiring"))
    stand, legs = LIMITS.branch_overcurrent_stand, LIMITS.branch_overcurrent_legs
    for fact in (
        "parameter 0x8001",
        "ships at 80 A",
        f"{stand:g} A on the stand and {legs:g} A on legs",
        "The daemon writes the one for the body it found at every start, and again when the board restarts",
        f"`sysid.bench power-setup` writes the stand's {stand:g} A",
        "C1's `power-overcurrent-test`",
        "comes from C1's clamp test (0x8003)",
        "shows only whether the board stores and keeps 0x8001 across a key cycle, not when the trip takes effect",
    ):
        assert fact in wiring, fact
    assert "The driver does not write it yet" not in wiring
    assert "Whether the board acts on the write at once or only after a key cycle is C1's `power-overcurrent-test`" not in wiring
    row = _rows()["C1"]
    assert "`sysid.bench power-overcurrent-test --channel can4`" in row.split("|")[3]
    assert "`power-overcurrent-test` writes 10 A, the lowest the board takes, and reads it back" in row
    assert f"`power-setup --source bench` writes {stand:g} A again" in row
    assert "power every new or reworked harness tethered first" in wiring
    # R5 OPUS-1 / R6 NEON-1 & CARBON-R5-1: C1 must not call volatile 80 A fine without proving
    # 0x8001 immediate act-timing, must never leave TRIP_NEEDS_KEY_CYCLE=True on a volatile 80 A board,
    # and must never delete Section 12's key rule while TRIP_NEEDS_KEY_CYCLE remains True.
    assert "and either is fine because the daemon writes it at every start" not in row
    assert "either 0x8001 read-back (10 A or 80 A) is fine" not in row
    assert "Optional direct proof of 0x8001 act-timing" not in row
    assert "retention only, not when 0x8001 acts" in row
    out_a = row[row.index("(a) The write acts at once") : row.index("(b) At once")]
    out_b = row[row.index("(b) At once") : row.index("(c) Only after a power cycle")]
    out_c = row[row.index("(c) Only after a power cycle") : row.index("(d) Only after a cycle")]
    out_d = row[row.index("(d) Only after a cycle") : row.index("Direct proof of 0x8001 act-timing")]
    for label, text in (("(a)", out_a), ("(b)", out_b)):
        assert "CLAMP_NEEDS_KEY_CYCLE = False" in text and "trip_cycle_owed" in text, label
        assert "10 A (persistent)" in text and "80 A (volatile" in text, label
        assert "keep `TRIP_NEEDS_KEY_CYCLE = True`" in text, label
        assert "do not delete section 12's key rule while `TRIP_NEEDS_KEY_CYCLE` is `True`" in text, label
        assert "narrow section 12's key rule to 0x8001" in text, label
        assert "TRIP_NEEDS_KEY_CYCLE = False" in text, label
        assert "stop and ask before any pack session" in text, label
        # R6 OPUS-1 (D01/D02) / R7 OPUS-4: non-tautological assertions on BOTH persistent and volatile branches
        persistent_branch, volatile_branch = text.split("If 0x8001 read back 80 A", 1)
        assert "keep `TRIP_NEEDS_KEY_CYCLE = True`" in persistent_branch, label
        assert "set `TRIP_NEEDS_KEY_CYCLE = False`" in persistent_branch, label
        assert persistent_branch.index("keep `TRIP_NEEDS_KEY_CYCLE = True`") < persistent_branch.index(
            "set `TRIP_NEEDS_KEY_CYCLE = False`"
        ), label
        if label == "(a)":
            assert (
                "once RobStride or the >10 A branch-load test below proves 0x8001 also acts at once, "
                "set `TRIP_NEEDS_KEY_CYCLE = False`"
            ) in persistent_branch
        else:
            assert (
                "once 0x8001 immediate act-timing is proven on its own, set `TRIP_NEEDS_KEY_CYCLE = False`"
            ) in persistent_branch
        assert "if proven to act at once" in volatile_branch, label
        assert "both `CLAMP_NEEDS_KEY_CYCLE = False` and `TRIP_NEEDS_KEY_CYCLE = False`" in volatile_branch, label
        assert volatile_branch.index("if proven to act at once") < volatile_branch.index(
            "both `CLAMP_NEEDS_KEY_CYCLE = False` and `TRIP_NEEDS_KEY_CYCLE = False`"
        ), label
        assert "otherwise stop and ask before any pack session" in volatile_branch, label
        assert "both `CLAMP_NEEDS_KEY_CYCLE = False` and `TRIP_NEEDS_KEY_CYCLE = False`" not in persistent_branch, label
    # R6 OPUS-1 (D19): (c) must keep CLAMP_NEEDS_KEY_CYCLE=True, TRIP_NEEDS_KEY_CYCLE=True, and section 12's key rule
    assert "keep `CLAMP_NEEDS_KEY_CYCLE = True` and section 12's key rule" in out_c
    assert "keep `TRIP_NEEDS_KEY_CYCLE = True`" in out_c
    assert "only a 10 A read-back on 0x8001 is fine" in out_c
    assert "80 A" in out_c and "stop and ask before any pack session" in out_c
    assert "TRIP_NEEDS_KEY_CYCLE = False" in out_c
    assert "tethered or pack session" in out_d
    # R6 OPUS-1 (D18): section 12 must keep its bold 5 s key-pull rule
    sec12 = BUILD.read_text().split("## 12. Tethered mode", 1)[1]
    assert "**Pull the key for 5 s after a power-board setting changes.**" in sec12
    # R6 OPUS-4 (D17) / R7 NEON-1, CARBON-R6-1, OPUS-1: direct 0x8001 branch-load proof must establish a verified
    # >= 20 A active baseline (5 s key cycle + power-read-clamp never 10 A), fit the switched load with motor power
    # off (never closed during key-in soft-start, preventing the 10 ohm PRE/DIS_R divider -> 13.7 V bit 14 soft start
    # fault, and never hot-plugging bare pins/XT30), pass a 1 s negative control at >= 20 A (LED lit + clamp current +
    # power-status no fault), run power-overcurrent-test WITHOUT pulling the key for the before-cycle <= 1 s pulse,
    # require BOTH LRS-600-48 green LED lit AND power-status bit 12 ("branch overcurrent", NOT bit 14 "soft start
    # fault"), restrict the after-key-cycle leg to persistent boards only (volatile resets to 80 A), and restore 20 A
    # active (including a 5 s key cycle if 0x8001 persisted or TRIP_NEEDS_KEY_CYCLE stays True).
    direct_proof = row[row.index("Direct proof of 0x8001 act-timing") : row.index("If the read-back says no reply")]
    assert "mandatory before any pack session if 0x8001 read back 80 A" in direct_proof
    load_match = re.search(
        r"~?(\d+(?:\.\d+)?)\s*ohm,\s*~?(\d+(?:\.\d+)?)\s*A\s*/\s*(\d+(?:\.\d+)?)\s*W\s*at\s*48\.0\s*V",
        direct_proof,
    )
    assert load_match is not None, f"missing R/I/P numbers in direct 0x8001 load test: {direct_proof}"
    r_ohm, i_amp, p_watt = (float(load_match.group(k)) for k in (1, 2, 3))
    assert abs(48.0 / r_ohm - i_amp) <= 0.2, (r_ohm, i_amp)
    assert abs(48.0 * i_amp - p_watt) <= 10.0, (i_amp, p_watt)
    assert 10.0 < i_amp < 12.5, f"load current {i_amp} A must exceed 10 A trip and stay under 12.5 A supply rating"
    # Even at +/-5% resistor tolerance, load stays strictly above 10 A and under LRS-600-48's 12.5 A rating
    assert 48.0 / (r_ohm * 1.05) > 10.0, (r_ohm, 48.0 / (r_ohm * 1.05))
    assert 48.0 / (r_ohm * 0.95) < 12.5, (r_ohm, 48.0 / (r_ohm * 0.95))

    ordered_milestones = (
        "power-setup --channel can4 --source bench",
        "pull the key for 5 s",
        "power-read-clamp",
        "never 10 A",
        "--motor-power off",
        "open DC-rated switch",
        "--motor-power on --no-bridge",
        "negative control",
        "before-key-cycle check",
        "power-overcurrent-test",
        "do not pull the key",
        "branch overcurrent",
        "before the key cycle",
        "soft start fault",
        "after-key-cycle check",
        "persistent boards only",
        "volatile",
        "trips before the key cycle means 0x8001 acts at once",
        "trips only after the key cycle means 0x8001 acts only after a power cycle",
        "inconclusive, so stop and ask before any pack session",
        "finish with `power-setup --source bench`",
    )
    positions = []
    search_from = 0
    for phrase in ordered_milestones:
        idx = direct_proof.lower().find(phrase.lower(), search_from)
        assert idx >= 0, f"direct_proof missing ordered milestone {phrase!r} after offset {search_from}"
        positions.append((phrase, idx))
        search_from = idx + len(phrase)
    assert [idx for _, idx in positions] == sorted(idx for _, idx in positions)

    # Specific hazard & control checks
    assert "60 V DC" in direct_proof and "15 A" in direct_proof
    assert "bit 3" in direct_proof and "sampled overcurrent" in direct_proof
    assert "bit 12" in direct_proof and "bit 14" in direct_proof
    assert "only bit 12" not in direct_proof.lower(), "NEON-3: V1.3 manual allows bit 3 ('sampled overcurrent') or bit 12 ('branch overcurrent')"
    assert "no ~11.7 a draw on the clamp meter" not in direct_proof.lower(), "NEON-3: 30 ms trip beats UT210E 2-3 Sa/s refresh"
    assert "30 ms" in direct_proof and ("2 to 3" in direct_proof or "2-3" in direct_proof)
    # OPUS-4: Step 3 fallback must specify 'off at the wall' and never ask to raise 4.1 ohm slightly (impossible with kit)
    step3 = direct_proof[direct_proof.index("Step 3:") : direct_proof.index("Step 4:")]
    assert "off at the wall" in step3.lower(), "OPUS-4: LRS-600-48 note 9 requires AC off at the wall for ~4 minutes"
    assert "increase load resistance slightly" not in step3.lower(), "OPUS-4: kit has two fixed 8.2 ohm resistors"
    assert "13.7 V" in direct_proof or "PRE/DIS_R" in direct_proof
    assert "LED" in direct_proof and "OCP" in direct_proof
    assert "clamp meter" in direct_proof
    assert "release after 1 s" in direct_proof or "at most 1 s" in direct_proof
    assert "without hot-plugging" in direct_proof.lower() or "never hot-plug" in direct_proof.lower()
    # Exit must restore 20 A and key-cycle if 0x8001 persisted / TRIP_NEEDS_KEY_CYCLE stays True
    exit_tail = direct_proof[direct_proof.lower().index("finish with `power-setup --source bench`") :]
    assert "pull the key for 5 s" in exit_tail and "10 A" in exit_tail
    # Volatile wording must not demand an impossible "after a key cycle" leg at 10 A
    assert "(before and after a key cycle)" not in direct_proof
    # sysid/bench.py power-overcurrent-test output must put 'do NOT pull the key yet' before 'pull the key' and accept bit 3 or bit 12
    bench_src = (bom.REPO / "sysid" / "bench.py").read_text()
    oc_block = bench_src[bench_src.index('elif args.action == "power-overcurrent-test":') : bench_src.index('elif args.action == "power-read-clamp":')]
    assert "before pulling the key" in oc_block
    assert "do NOT pull the key yet" in oc_block
    assert oc_block.index("do NOT pull the key yet") < oc_block.index("pull the key for 5 s")
    assert "sampled overcurrent" in oc_block and "branch overcurrent" in oc_block and "soft start fault" in oc_block
    assert "pull the key for 5 s" in oc_block[oc_block.index("power-setup --channel {args.channel} --source bench") :]
    # R5 OPUS-1: vendor question list must include 0x8001
    email = _flat(BUILD.read_text()[BUILD.read_text().index("Email RobStride the day order 1 is placed") : BUILD.read_text().index("### Placing order 1")])
    assert "(0x6004, 0x8001, 0x8003)" in email
    # R5 OPUS-1: trip_cycle_owed must survive a clamp-only deletion (CLAMP_NEEDS_KEY_CYCLE = False)
    assert pb.CLAMP_NEEDS_KEY_CYCLE is True and pb.TRIP_NEEDS_KEY_CYCLE is True
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
    setup = pb.Setup(full_charge=48.0, stored=50.4, overcurrent=40.0, overcurrent_stored=80.0, input_volts=48.0)
    assert setup.clamp_cycle_owed is None
    assert setup.trip_cycle_owed is not None and "branch overcurrent trip was 80 A and 40 A was written" in setup.trip_cycle_owed
    assert setup.key_cycle_owed == setup.trip_cycle_owed
    assert "full-charge setting" not in setup.key_cycle_owed


def test_c3b_checks_cutoff_1_with_imu_log_and_the_config_says_where_the_imu_sits() -> None:
    """R4-PW-9 and R4-BP-10: the bench never showed the cutoff's flag, and the comment still hung the board under P04."""
    row = _rows()["C3b"]
    assert "`cutoff 1 hot flag set`" in row and "the CSV has a `hot` column" in row
    assert "the refusal names cutoff 1 and GPIO 6, not the e-stop" in row
    assert "The refusal names the e-stop and the transmitter" not in row
    config = (bom.REPO / "config" / "robot.yaml").read_text()
    assert "hangs upside down under P04" not in config
    assert "face down in the carrier T07 on top" in config and "battery tray P04" in config


def test_the_structure_floats_and_the_first_fault_is_looked_for() -> None:
    wiring = _flat(_section("## 7. Wiring"))
    assert "The structure floats." in wiring and "nothing bonds the structure to the pack negative" in wiring
    assert "Bonded to the negative, that first fault is a dead short" in wiring, "the reason is stated"
    assert "Every reading is over 1 Mohm" in wiring and "to T01" in wiring
    assert "whether a RobStride housing is connected to its supply negative inside" in wiring
    assert "meter from the housing to the negative power pin of its connector" in _rows()["C3"]


def test_a_session_ends_daemon_then_pc_then_key() -> None:
    text = BUILD.read_text()
    ending = text[text.index("**Ending a session.**") : text.index("## 9. Gates")]
    order = [ending.index(step) for step in ("`sudo systemctl stop tk1-daemon`", "`sudo shutdown now`", "Pull the XT90-S key")]
    assert order == sorted(order), "the daemon stops first, then the PC, then the key"
    assert "storage-charge" in ending
    assert "End the session then, in section 8's order (daemon, PC, key)" in _section("## 11. Battery rules")


def test_the_robstride_email_goes_with_order_1_and_asks_every_question() -> None:
    text = BUILD.read_text()
    email = _flat(text[text.index("Email RobStride the day order 1 is placed") : text.index("### Placing order 1")])
    assert "the email goes with order 1" in email
    asks = (
        "moment rating for all five models",
        "RS00's radial and tilting load rating",
        "EL05's torque scale",
        "already pressed at power-up latches the outputs",
        "(0x6004, 0x8001, 0x8003) take effect at once or only after a power cycle, and whether they survive one",
        "regen dump needs the 12 V output",
        "bit 22 of the status word",
        "byte order of the voltages in the status frame",
        "current field measures, in what unit and at what scale",
        "V1.5 board manual",
        "Rated and peak torque with the T-N curve and the stall table for the RS02, RS06, RS00 and EL05",
        "Backlash and torsional stiffness of all five models",
        "delay from a CAN command to torque",
        "A quote on the leg actuators",
    )
    for ask in asks:
        assert ask in email, f"the email does not ask: {ask}"


def test_the_legs_gate_stands_until_status_allows_walking() -> None:
    legs = _flat(_section("## 9. Gates").split("- **Legs gate")[1].split("- **Wheels gate")[0])
    assert "stand until `status` allows walking" in legs
    assert f"only with every joint at {LIMITS.overload_walk:g} or less" in legs
    assert f"damps the robot by itself at {LIMITS.overload_trip:g}" in legs
    assert "Never answer a refusal with `stop`" in legs
    assert "no walk runs longer than 60 s without a 30 s stand" not in legs and "standing 30 s between laps" not in legs
    plan = next(line for line in PLAN.read_text().splitlines() if line.startswith("| 3. Legs"))
    assert "until `status` allows the next walk" in plan and "30 s between laps" not in plan


@pytest.mark.slow
@pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")
def test_the_legs_gates_run_numbers_are_what_walk_eval_prints() -> None:
    """R4-AC-1: section 9 quoted a review's runs. `tools.walk_eval --long` prints these lines; the guide holds them."""
    import mujoco

    from spec.actuators import RS06
    from tools import walk_eval

    legs = _flat(_section("## 9. Gates").split("- **Legs gate")[1].split("- **Wheels gate")[0])
    assert "`python -m tools.walk_eval --long`" in legs
    continuous, rule, laps = walk_eval.clock_runs(DEFAULT_POLICY)
    kg = mujoco.mj_getTotalmass(walk_eval.standing(DEFAULT_POLICY).hardware.model)
    assert (
        f"At {kg:.2f} kg the right ankle pitch runs at {continuous.rms['right_ankle_pitch']:.1f} N·m RMS against the "
        f"RS06's {RS06.stall_torque:g} N·m standstill rating"
    ) in legs
    # The policy retrained at 21.75 kg walks every clock rule: the guide said where each tripped, now that none does
    assert continuous.ok and rule.ok and laps.ok and laps.walks == walk_eval.LAPS
    assert f"a continuous walk of {continuous.seconds:.0f} s ends without a trip" in legs
    assert (
        f"so do {walk_eval.RULE_WALK:.0f} s of walking with {walk_eval.RULE_STAND:.0f} s of standing and the laps with "
        f"{walk_eval.CLOCK_REST:.0f} s rests, none above {max(continuous.peak, rule.peak, laps.peak):.2f} of any joint's "
        "allowance"
    ) in legs
    rest, lap = walk_eval.lap_rest(DEFAULT_POLICY)
    assert lap.ok and f"{rest:.0f} s rests, the thermal model's own figure" in legs
    carried = {phase[2] for phase in walk_eval.gate_schedule() if len(phase) == 3}
    assert carried == {"left", "right"}, "the gate walks its bottle tries back with the bottle, in either hand"
    assert (
        f"It walks each try back with {walk_eval.CARRY_KG:g} kg in the hand and that arm in the carry pose, the left "
        "hand and the right in turn"
    ) in legs

    # OPUS-5: hold C4b's and docs/plan.md's quoted continuous + carrying RMS figures and retry gates to live walk_eval
    import re

    from spec.actuators import RS03

    carries = [
        walk_eval.endurance(
            f"carry {side}",
            walk_eval.standing(DEFAULT_POLICY),
            [((0.0, 0.0, 0.0), 4.0, side), ((walk_eval.LONG_SPEED, 0.0, 0.0), 20.0, side)],
        )
        for side in walk_eval.HANDS
    ]
    assert all(run.ok for run in carries)
    knee_cont = max(continuous.rms["left_knee"], continuous.rms["right_knee"])
    knee_carry = max(run.rms[j] for run in carries for j in ("left_knee", "right_knee"))
    ankle_r, ankle_l = continuous.rms["right_ankle_pitch"], continuous.rms["left_ankle_pitch"]
    ankle_carry = [run.rms[j] for run in carries for j in ("left_ankle_pitch", "right_ankle_pitch")]
    c4b = _rows()["C4b"]
    assert f"knee {knee_cont:.1f} N·m" in c4b and f"{knee_carry:.1f} N·m carrying" in c4b
    assert f"ankle pitch {ankle_r:.1f} N·m right / {ankle_l:.1f} N·m left" in c4b
    assert f"{min(ankle_carry):.1f} to {max(ankle_carry):.1f} N·m carrying" in c4b
    plan = PLAN.read_text()
    assert f"{ankle_r:.1f} N·m (right) to {ankle_l:.1f} N·m (left) RMS" in plan
    assert f"{min(ankle_carry):.1f} to {max(ankle_carry):.1f} N·m RMS carrying" in plan
    retries = [float(v) for v in re.findall(r"repeat at ([\d.]+) N·m", c4b)]
    assert len(retries) == 2, retries
    knee_retry, ankle_retry = retries
    assert max(knee_cont, knee_carry) < knee_retry < RS03.stall_torque, (knee_cont, knee_carry, knee_retry)
    assert max(ankle_r, ankle_l, max(ankle_carry)) < ankle_retry < RS06.stall_torque, (
        ankle_r,
        ankle_l,
        max(ankle_carry),
        ankle_retry,
    )


def test_c9_asks_for_a_check_that_can_be_commanded() -> None:
    row = _rows()["C9"]
    assert "Squat torques" not in row
    from tools import torque_check

    floor, share = torque_check.STANDING_BAND
    assert "inside the `from` and `to` that `python -m tools.torque_check` prints for it in its standing case" in row
    assert f"give or take the larger of {floor:g} N·m and {share:.0%}" in row
    assert "at or under the `held` column" not in row, "R4-BP-7: the held column is the worst of every pose"


@pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")
def test_the_simulated_robot_standing_passes_c9s_standing_torque_check(capsys) -> None:
    """R4-BP-7: C9 compares `status` with a case tools.torque_check prints, and the stand hold must be able to pass
    it. Against the `held` column the simulated knee, 4.40 N·m, already read over its 4.24."""
    import numpy as np

    from spec.robot import JOINTS, LEG_JOINTS
    from tools import torque_check, walk_eval

    case = torque_check.standing()
    assert set(case) == {j.name for j in LEG_JOINTS}
    assert torque_check.STANDING.angles == {j.name: j.default for j in JOINTS}, "the pose the stand hold holds"
    assert case["left_knee"][0] == pytest.approx(case["right_knee"][0], rel=0.02)
    knee, roll = case["left_knee"][0], case["left_ankle_roll"][0]
    assert 0.25 * knee > 1.0 > roll
    assert case["left_knee"][1:] == pytest.approx((0.75 * knee, 1.25 * knee)), "25% where that is over 1 N·m"
    assert case["left_ankle_roll"][1:] == pytest.approx((0.0, roll + 1.0)), "1 N·m elsewhere, and no size below zero"
    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.run(3.0)
    samples = {j.name: [] for j in LEG_JOINTS}
    for _ in range(250):
        loop.tick()
        for name, values in samples.items():
            values.append(loop.robot.states[name].torque)
    for name, (_, low, high) in case.items():
        assert low <= abs(float(np.mean(samples[name]))) <= high, (name, np.mean(samples[name]), low, high)
    torque_check.run(use_estimate=False)
    printed = capsys.readouterr().out
    failing = [row.split()[0] for row in printed.splitlines() if row.rstrip().endswith("FAIL")]
    assert failing in ([], ["left_hip_roll"]), failing  # the carried walk's hip roll: the owner's call (tk1-hardware-3 R3-1)
    line = next(row for row in printed.split("standing in the stand hold's pose")[1].splitlines() if "left_knee" in row)
    assert line.split()[2:] == [f"{v:.2f}" for v in case["left_knee"]], line


def test_section_6_stand_probe_matches_real_choose_body() -> None:
    """CARBON-R7-2: docs/build.md section 6 must match lowlevel/real.py:choose_body(), which probes
    one GET_ID per leg bus and refuses to start if powered legs answer under lower: stand."""
    sec6 = BUILD.read_text().split("### Changing the lower module", 1)[1].split("### Wheeled base", 1)[0]
    assert "Set to `stand` it never scans the leg" not in sec6
    assert "GET_ID" in sec6 and "refuses to start if fitted, powered" in sec6

