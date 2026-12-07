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
    # NEON-1 & OPUS-2: no leftover COM-NC boot-state claim; test COM-NO LOW->HIGH post-boot pull-in
    assert "loop is already closed when the board's 5 V comes up" not in c1
    stage2_proc = c1[c1.index("Stage 2, the boot latch") : c1.index("Stage 3 opens")]
    stage3_proc = c1[c1.index("Stage 3 opens") :]
    assert "RC relay's click" not in stage2_proc, "Stage 2 has no stop wiring or RC relay power yet"
    assert "apply 5 V to the module with CH1 open" in stage3_proc
    assert "wait about 1 s, then apply 5 V to CH1" in stage3_proc
    assert "relay must pull in" in stage3_proc
    # NEON-1 & OPUS-4: RC relay click stopwatch timing runs in Stage 3 after boot-protection check
    assert stage3_proc.index("boot protection") < stage3_proc.index("five key-ins")
    assert "RC relay's click" in stage3_proc and stage3_proc.index("boot protection") < stage3_proc.index("RC relay's click")
    # OPUS-4: recovery row and Section 12 switch-on apply the recorded boot-protection switch order
    recovery = next(line for line in BUILD.read_text().splitlines() if line.startswith("| E-stop, RC stop,"))
    assert "boot-protected" in recovery and "STOP then RUN" in recovery
    sec12 = " ".join(_section(12).split())
    assert "boot-protected" in sec12 and "STOP then RUN" in sec12

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    assert "COM-NO" in items["rc-relay"]["notes"]
    assert "NC as wired now" not in items["rc-relay"]["notes"]


# --- tk1-power-bom-docs-2: C1 Stage 2 DIP MODE 00 -> 11 power-off + SEQ0/SEQ1 labels


def test_c1_powers_off_before_switching_seq0_seq1_mode_dip_switches() -> None:
    """tk1-power-bom-docs-2: RobStride V1.3 p. 17 forbids switching modes live, and labels the
    DIP switches SEQ0/SEQ1 on silkscreen."""
    wiring_sec = " ".join(_section(7).split())
    assert "`SEQ0`" in wiring_sec and "`SEQ1`" in wiring_sec

    c1 = _row("C1")
    assert "SEQ0" in c1 and "SEQ1" in c1
    to_mode_11 = c1[c1.index("In DIP MODE 00") : c1.index("MODE 11 can be chosen")]
    assert "Pull the key" in to_mode_11 and to_mode_11.index("Pull the key") < to_mode_11.index("MODE 11")
    after_mode_11 = c1[c1.index("MODE 11 can be chosen") : c1.index("Stage 2, initial setup")]
    assert "Pull the key again" in after_mode_11 and "return `SEQ0` and `SEQ1` to 00" in after_mode_11


# --- tk1-power-bom-docs-3: C1 Stage 2 ordering & state fixes


def test_c1_stage_2_orders_power_setup_before_raw_and_clamp_persistence_and_fixes_commands() -> None:
    """tk1-power-bom-docs-3: power-setup must write 0x6004 and enable auto_report before power-raw
    and power-read-clamp; power-vmbus on needs --no-bridge; post-47.5 V refit must not overwrite a
    2 A step-down with a failed 3 A fuse; power-restart 24 V check belongs next to power-restart."""
    c1 = _row("C1")
    assert c1.index("power-setup --channel can4 --source bench` first") < c1.index("with `power-raw` running")
    assert c1.index("with `power-raw` running") < c1.index("The discriminating clamp test")
    restart_window = c1[c1.index("power-restart --channel can4 --no-bridge") : c1.index("Stage 2, initial setup")]
    assert "meter the board's 24 V output" in restart_window
    after_fuse = c1[c1.index("With the fuse open and before any key cycle") : c1.index("Stage 3 opens")]
    assert "power-vmbus --channel can4 --motor-power on --no-bridge" in after_fuse
    assert "fit a new fuse of the passing rating" in after_fuse
    assert "fit a new 3 A fuse" not in after_fuse
    # OPUS-3: no unconditional "fit a new 3 A fuse" anywhere after the first 2 A step-down instruction
    after_step_down = c1[c1.index("step down within the 58 V MINI family") : c1.index("Stage 3 opens")]
    assert "fit a new 3 A fuse" not in after_step_down
    assert "fit a new fuse of the rating under test (3 A, or 2 A after a step-down)" in after_step_down
    assert "238% of 2 A" in after_step_down


# --- tk1-power-bom-docs-4: Section 5 & C1 Stage 1/3 accessible & de-energized meter checks


def test_section_5_and_c1_meter_checks_are_accessible_and_deenergized() -> None:
    """tk1-power-bom-docs-4: pin 1..9 continuity must run before bolting X13; tether + to - open
    must run before bolting to LRS-600-48; e-stop NC 1/2 ohmmeter check must run before wiring live 5 V."""
    sec5 = " ".join(_section(5).split())
    mains = sec5[sec5.index("Wire it with the parts of the mains kit") :]
    assert mains.index("Before bolting the tether to the supply") < mains.index("bolt red to +V")
    assert mains.index("Before sliding X13 on") < mains.index("Slide X13 over the terminal end")
    assert "line pin to pin 1 open with the rocker off" in mains
    assert "neutral pin to pin 2" in mains
    assert mains.index("Slide X13 over the terminal end") < mains.index("Re-verify by meter")

    c1 = _row("C1")
    stage3 = c1[c1.index("Stage 3 opens") :]
    assert "Before wiring NC 2 into the live 5 V loop" in stage3
    assert stage3.index("both e-stop NC contacts") < stage3.index("Then wire the loop")


# --- tk1-power-bom-docs-5: C5 PC-safe 20 key-ins, isolated CAN-hub ground check, Section 11 PC shutdown


def test_c5_protects_mini_pc_handles_isolated_can_hub_and_section_11_shuts_down_pc() -> None:
    """tk1-power-bom-docs-5: C5 must not hard-power-cycle Ubuntu 20 times, must separate converter
    continuity from isolated CAN-hub checks, and Section 11 pack-alarm shutdown must shut the PC down."""
    c5 = _row("C5")
    assert "shut the mini PC down and unplug its 12 V barrel plug" in c5
    assert "20 key-ins" in c5 and "10 s between key-ins" in c5
    assert "if C1 found the CAN hub isolated" in c5
    assert "24 V to 12 V converter's output negative" in c5

    sec11 = " ".join(_section(11).split())
    alarm = sec11[sec11.index("When one sounds") : sec11.index("C7b checks")]
    assert "stop the daemon, shut the mini PC down, then pull the key" in alarm


# --- tk1-power-bom-docs-6: dump fuse pre-charge I2t verification at C7 and C9


def test_c7_and_c9_reverify_dump_fuse_precharge_with_actuators_connected() -> None:
    """tk1-power-bom-docs-6 / R2 OPUS-1 / R3 OPUS-1: C1 tests 0 actuators (bare board); C7 (10 arm
    actuators) and C9 (22 actuators) must re-verify 10 cold key-ins with the mini PC unplugged at
    its 12 V barrel, explicitly requiring energizing preconditions (e-stop released, transmitter on
    and at RUN, C1's power-up switch order including STOP then RUN if boot-protected, and C1's
    power-clear / two-stage power-up latch handling) plus branch-on verification on every key-in
    so key-ins whose branches stayed off cannot pass vacuously. Any dump-fuse failure must never
    refit a rating that already failed C1 and must go back to the bench to repeat C1's 20 key-ins,
    52 V (within 60 s), and 47.5 V (within 2 minutes, plate under 100 C) stuck-dump opening tests
    before keying on packs."""
    c7 = _row("C7")
    assert "Dump-fuse pre-charge on 10 actuators" in c7
    assert "10 cold key-ins" in c7
    c7_dump = c7[c7.index("Dump-fuse pre-charge on 10 actuators") :]
    assert "re-evaluate with a 3 A" not in c7_dump
    assert "10 x 38 mm" not in c7_dump
    assert "if a 2 A step-down fuse opens here" not in c7_dump
    assert "if the fitted dump fuse opens" in c7_dump
    assert "never refit a rating that already failed C1" in c7_dump

    c9 = _row("C9")
    assert "Dump-fuse pre-charge on all 22 actuators" in c9
    assert "10 cold key-ins" in c9
    c9_dump = c9[c9.index("Dump-fuse pre-charge on all 22 actuators") :]
    assert "re-evaluate with a 3 A" not in c9_dump
    assert "10 x 38 mm" not in c9_dump
    assert "if the fitted dump fuse opens" in c9_dump
    assert "never refit a rating that already failed C1" in c9_dump

    required_preconditions = (
        "e-stop released",
        "transmitter on and at RUN",
        "power-up switch order",
        "STOP then RUN",
        "boot-protected",
        "sysid.bench power-clear --channel can4 --no-bridge",
        "two-stage power-up",
        "came on",
        "energized",
        "bus voltage",
        "does not count toward the 10",
    )
    required_remedy = ("20 key-ins", "52 V", "60 s", "47.5 V", "2 minutes", "100 C", "owner decision")

    for label, text in (("C7", c7_dump), ("C9", c9_dump)):
        for phrase in required_preconditions:
            assert phrase in text, f"{label} dump-fuse check missing energizing precondition/verification {phrase!r}"
        for phrase in required_remedy:
            assert phrase in text, f"{label} dump-fuse remedy missing {phrase!r}"

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    notes = items["dump-fuse"]["notes"]
    assert "C7" in notes and "C9" in notes
    assert "If real dumps open it, step up within the 58 V MINI family" not in notes
    assert "never refit a rating that already failed C1" in notes
    assert "repeat C1's 20 key-ins" in notes and "52 V" in notes and "47.5 V" in notes


# --- tk1-power-bom-docs-12: C1 Stage 3 4.7 kohm LED load capacitance note


def test_c1_stage_3_notes_branch_output_capacitance_on_4k7_led_timing() -> None:
    """tk1-power-bom-docs-12: load-side electrolytic branch caps discharging through 4.7 kohm can
    slow-fade the LED for seconds and falsely fail the 0.25-0.45 s timing gate."""
    c1 = _row("C1")
    stage3 = c1[c1.index("Stage 3 opens") :]
    assert "load-side capacitance" in stage3 and "first frame the LED visibly dims" in stage3


# --- tk1-power-bom-docs-7: C7, C7b, C9 commissioning steps accurate and verifiable


def test_c7_c7b_c9_commissioning_steps_are_accurate_and_runnable() -> None:
    """tk1-power-bom-docs-7: C7 must not instruct two separate MCP clients to open the single
    RealSense simultaneously, must document config/stereo.yaml structure, and C7/C7b/C9 must give
    concrete runnable commands for phone thermal, EL05 pose (inside left_arm_yaw's 1.57 limit),
    and z16 unread depth share."""
    c7 = _row("C7")
    assert "from two clients" not in c7
    assert "only one process at a time may open the RealSense" in c7
    assert "create `config/stereo.yaml`" in c7 and "do not leave it empty" in c7
    assert "Phone(" in c7 and ".status()" in c7

    c7b = _row("C7b")
    assert "TcpLink" in c7b and "set_arms" in c7b
    assert "1.45" in c7b and "1.20" in c7b and "1.57" in c7b

    c9 = _row("C9")
    assert "RealCameras" in c9 and "np.isfinite" in c9


# --- tk1-power-bom-docs-8: C2 inspects raw 29-bit can_id hex in c1_raw.csv


def test_c2_inspects_raw_29bit_can_id_hex_in_c1_raw_csv() -> None:
    """tk1-power-bom-docs-8: V1.3 p. 10 puts POWER_ID 0xAA in bits 16..23 in its Size header and
    bits 0..7 in prose; C2 must inspect the 29-bit can_id hex directly in logs/power/c1_raw.csv."""
    c2 = _row("C2")
    assert "0x03AA____" in c2 and "can_id & 0xFFFF" in c2
    assert "0x03____AA" in c2 and "(can_id >> 8) & 0xFFFF" in c2
    assert "(can_id >> 16) & 0xFF" in c2


# --- tk1-power-bom-docs-11: C4b ankle-pitch RMS reconciled with Section 9 & docs/plan.md


def test_c4b_reconciles_ankle_pitch_rms_with_section_9_and_plan() -> None:
    """tk1-power-bom-docs-11 / OPUS-5 / NEON-3: C4b must quote live walk_eval per-joint RMS
    (knee 6.7 continuous / 7.5 carrying; ankle pitch 3.5 right / 4.1 left continuous and 3.2 to 4.4 carrying,
    0.00 overload), set both retry thresholds strictly above simulated peak carrying RMS (7.6 N·m on L03,
    4.5 N·m on L08), sync docs/plan.md, and docs/build.md must not claim forward walking uses up the ankle
    pitch's overload allowance in three minutes."""
    build = " ".join(BUILD.read_text().split())
    assert "uses up the ankle pitch's overload allowance" not in build

    c4b = _row("C4b")
    assert "Both torques are the top of the simulated walk's RMS" not in c4b
    assert "23% of the time above 8" not in c4b
    assert "knee 6.6 N·m" not in c4b and "failing 6.6 N·m" not in c4b
    assert "roughly 1.5x to 2x" not in c4b and "roughly 1.3x to 2x" in c4b
    assert "pre-retrain policy" in c4b
    assert "knee 6.7 N·m" in c4b and "7.5 N·m carrying 0.5 kg" in c4b
    assert "3.5 N·m right / 4.1 N·m left" in c4b and "3.2 to 4.4 N·m carrying 0.5 kg" in c4b and "0.00" in c4b
    assert "repeat at 7.6 N·m" in c4b and "repeat at 4.5 N·m" in c4b

    plan = (REPO / "docs" / "plan.md").read_text()
    assert "3.4 to 4.4 N·m RMS" not in plan
    assert "3.5 N·m (right) to 4.1 N·m (left) RMS" in plan and "3.2 to 4.4 N·m RMS carrying 0.5 kg" in plan


# --- tk1-power-bom-docs-9: Order 1 RC Y-splitter, 5 V servo plugs, and explicit wire lengths


def test_order_1_wiring_buys_rc_y_splitter_servo_plugs_and_sufficient_wire_lengths() -> None:
    """tk1-power-bom-docs-9: Order 1 wiring must include a JR/Futaba RC servo Y-splitter and
    3-pin 2.54 mm servo power pigtails for FS-iA6B, plus explicit lengths in metres covering the
    harness cut list (12 AWG, 14 AWG, 22 AWG twisted pair, 22 AWG single conductor)."""
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    wiring_item = items["wiring"]
    assert wiring_item["order"] == 1
    name = wiring_item["name"]
    assert "Y-splitter" in name and "servo power pigtail" in name
    m12 = re.search(r"(\d+)\s*m each of red and black 12 AWG", name)
    m14 = re.search(r"(\d+)\s*m each of red and black 14 AWG", name)
    m22p = re.search(r"(\d+)\s*m of 22 AWG twisted pair", name)
    m22s = re.search(r"(\d+)\s*m each of red and black 22 AWG", name)
    assert m12 and int(m12.group(1)) >= 2, name
    assert m14 and int(m14.group(1)) >= 13, name
    assert m22p and int(m22p.group(1)) >= 15, name
    assert m22s and int(m22s.group(1)) >= 6, name

    harness_text = HARNESS.read_text()
    assert "Y-splitter" in harness_text and "3-pin 2.54 mm servo plug" in harness_text


# --- tk1-power-bom-docs-10: harness can0 termination, FRM01 pull-down, chronology, and SVG geometry


def test_harness_fixes_can0_termination_frm01_pulldown_and_bench_chronology() -> None:
    """tk1-power-bom-docs-10: can0 is separate from power board's can4; FRM01 CH1 3.3 kohm pull-down
    must appear in Section 7, POWER_LEADS, BENCH_LEADS, and wiring.svg; C3b precedes C4 in BENCH_LEADS."""
    from tools import harness

    can0_rows = [row for row in harness.BENCH_LEADS if "120 ohm across CAN H and L" in row[0]]
    assert len(can0_rows) == 1
    assert "board's DIP switches on" not in can0_rows[0][3]
    assert "can0 is separate from the power board's can4" in can0_rows[0][3]

    assert any("FRM01 CH1 pull-down" in row[0] and "3.3 kohm" in row[0] for row in harness.POWER_LEADS)
    assert any("FRM01 CH1 pull-down" in row[0] and "3.3 kohm" in row[0] for row in harness.BENCH_LEADS)

    c3b_idx = next(i for i, row in enumerate(harness.BENCH_LEADS) if row[0].startswith("C3b,"))
    c4_idx = next(i for i, row in enumerate(harness.BENCH_LEADS) if row[0].startswith("C4,"))
    assert c3b_idx < c4_idx, "BENCH_LEADS must order C3b before C4"

    # Standardized conductor counts: no bare 12 AWG two-wire runs without "2 x"
    for table in (harness.POWER_LEADS, harness.BENCH_LEADS):
        for run, wire, length, _ in table:
            if wire == "12 AWG":
                assert length.startswith("2 x "), f"{run}: 12 AWG pair should state '2 x ...', got {length!r}"

    wiring_sec = " ".join(_section(7).split())
    assert "3.3 kohm pull-down resistor from CH1 to DC-" in wiring_sec

    svg = WIRING_SVG.read_text()
    assert "3.3 kohm pull-down" in svg
    assert "latched until power-off" not in svg


# --- tk1-power-bom-docs-13: tools/bom.py & docs/bom.md cart/shipping/category/link/date/design_quantity


def test_bom_generator_fixes_shipping_zero_carts_digikey_lead_category_and_design_qty() -> None:
    """tk1-power-bom-docs-13: no split Mouser/McMaster double-shipping, no $0 carts in cart tables,
    order-specific DigiKey lead note, truthful stop-delay-relay URL, planned vs all-orders category
    table, updated checked date, and accurate design_quantity('RS00', ...)."""
    from tools import bom

    data = yaml.safe_load(ITEMS.read_text())
    assert str(data["checked"]) >= "2026-12-02"

    items = {item["key"]: item for item in data["items"]}
    assert "Mouser and Amazon" not in data["landed"]["sellers"]
    assert "McMaster-Carr or Misumi" not in data["landed"]["sellers"]
    assert items["mains-kit"]["vendor"] == "Mouser"
    assert items["bearing"]["vendor"] == "McMaster-Carr"
    assert items["flanged-bearing"]["vendor"] == "McMaster-Carr"
    assert "amazon.com" in items["stop-delay-relay"]["url"]
    assert "phippselectronics.com" in items["stop-delay-relay"]["notes"]

    # design_quantity("RS00") must include the wheeled base's 2 RS00 drives (6 total, not 4)
    assert bom.design_quantity("RS00", bom._components()) == 6

    bom_md = (REPO / "docs" / "bom.md").read_text()
    order2_carts = bom_md.split("### Order 2 carts")[1].split("\n## ")[0]
    assert "| owner |" not in order2_carts
    assert "Already owned / shop-made (no cart): owner" in order2_carts
    assert "the IDEC e-stop showed 6 weeks" not in order2_carts

    order1_carts = bom_md.split("### Order 1 carts")[1].split("\n## ")[0]
    assert "the IDEC e-stop showed 6 weeks" in order1_carts
    assert "| Mouser and Amazon |" not in order1_carts

    order4_carts = bom_md.split("### Order 4 carts")[1].split("\n## ")[0]
    assert "| cut by hand |" not in order4_carts
    assert "| McMaster-Carr or Misumi |" not in order4_carts

    by_cat = bom_md.split("## By category")[1]
    assert "Planned (orders 1, 2, 4)" in by_cat and "All orders (incl. optional 3)" in by_cat


# --- tk1-power-bom-docs-17: factual Littelfuse datasheet figures updated while preserving owner decision


def test_littelfuse_datasheet_facts_are_updated_while_preserving_pack_stop() -> None:
    """tk1-power-bom-docs-17: record verified Littelfuse ratings (0FHM0002ZXJM = 58 V DC / 30 A,
    KLKD005 = 600 V DC / 50 kA DC) in notes and Section 11 without unilaterally changing BOM parts."""
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    assert "58 V DC" in items["tether"]["notes"] and "0FHM0002ZXJM" in items["tether"]["notes"]
    assert "50 kA DC" in items["servo-feed"]["notes"] and "600 V DC" in items["servo-feed"]["notes"]
    # NEON-5: docs/bom.md (rendered from item names) must not carry stale 'if its page gives 58 V, as the tether line says'
    bom_md = (REPO / "docs" / "bom.md").read_text()
    assert "if its page gives 58 V" not in bom_md
    assert "as the tether line says" not in bom_md
    for key in ("tether", "dump-fuse", "servo-feed"):
        assert "0FHM0002ZXJM is datasheet-verified 58 V DC / 30 A pending owner approval" in items[key]["name"], key
    sec11 = " ".join(_section(11).split())
    assert "50 kA DC" in sec11 and "0FHM0002ZXJM" in sec11
    assert "10 kA DC in distributor listings" not in sec11


# --- tk1-power-bom-docs-14, tk1-skills-mcp-20, CROSS-14: stale docs, CLI parity, fetch_vendor, ruff exclude


def test_stale_counts_cli_subcommands_formatting_and_claude_md_are_current() -> None:
    """tk1-power-bom-docs-14 & tk1-skills-mcp-20."""
    from tools import bom

    readme = (REPO / "README.md").read_text()
    assert "in three orders" not in readme
    assert "in four orders" in readme
    assert "service files" in readme and "About 140 checks" not in readme

    claude = (REPO / "CLAUDE.md").read_text()
    assert "Xometry" in claude
    assert "48 V nominal (12S LiPo)" not in claude and "44.4 V nominal" in claude
    assert "tools.wiring" in claude and "tools.fixtures" in claude
    assert "`tools/fetch_vendor`" not in claude

    software = (REPO / "docs" / "software.md").read_text()
    assert "about 100 checks" not in software
    for cmd in ("stand", "stop", "walk", "arm-walk", "level-imu"):
        assert cmd in software.split("### Running")[1].split("\n## ")[0], cmd
    for cmd in ("reach", "locate", "look", "phone-track", "coast"):
        assert cmd in software.split("### Running")[1].split("\n## ")[0], cmd

    build = BUILD.read_text()
    # NEON-5: Section 1 must list all generators including tools.wiring and tools.fixtures
    sec1 = _section(1)
    assert "python -m tools.wiring" in sec1 and "docs/img/wiring.svg" in sec1
    assert "python -m tools.fixtures" in sec1 and "docs/fixtures.md" in sec1
    intro = build.split("## 1.")[0]
    assert "`docs/img/wiring.svg`" in intro and "`docs/fixtures.md`" in intro

    lines = bom.build()
    planned_est = sum(line.total for line in lines if line.order in bom.PLANNED_ORDERS and line.basis != "listed")
    all_est = sum(line.total for line in lines if line.basis != "listed")
    assert f"${planned_est:,.0f}" in build and f"${all_est:,.0f}" in build
    assert "About $4,000 of the sellers' prices" not in build
    # Blank line before every ## heading
    build_lines = build.splitlines()
    for i, line in enumerate(build_lines[1:], 1):
        if line.startswith("## "):
            assert not build_lines[i - 1].strip(), f"docs/build.md line {i + 1}: missing blank line before {line!r}"


def test_fetch_vendor_drops_unused_discharge_module_and_cleans_up_part_files(tmp_path, monkeypatch) -> None:
    """tk1-power-bom-docs-14: no unused dischargeModule downloads and no orphan .part files on failure."""
    import pytest

    from tools import fetch_vendor

    paths = [repo_path for src in fetch_vendor.SOURCES for repo_path, _ in src.files]
    assert not any("discharge" in p.lower() for p in paths), paths

    monkeypatch.setattr(fetch_vendor, "VENDOR_ROOT", tmp_path)
    src = fetch_vendor.Source("test", "org/repo", "deadbeef", (("a/file.step", "0" * 64),))

    class _FailingResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            raise OSError("network dropped mid-transfer")

    # Simulate pre-existing partial file or failure during read/write
    partial = src.local_path("a/file.step").with_suffix(".step.part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"stale partial")
    monkeypatch.setattr(fetch_vendor.urllib.request, "urlopen", lambda *a, **k: _FailingResponse())

    with pytest.raises(OSError, match="network dropped"):
        fetch_vendor.fetch(src, "a/file.step", "0" * 64)
    assert not partial.exists(), "orphan .part file was left behind after failed download"


def test_pyproject_ruff_excludes_dot_claude() -> None:
    """CROSS-14: plain `ruff check .` must ignore .claude/ nested worktrees."""
    import tomllib

    config = tomllib.loads((REPO / "pyproject.toml").read_text())
    ruff = config["tool"]["ruff"]
    excluded = set(ruff.get("extend-exclude", [])) | set(ruff.get("exclude", []))
    assert ".claude" in excluded, ruff


# --- tk1-power-bom-docs-16: Automated consistency tests (CLI parity, orders, punctuation, config refs, wire budget)


def test_docs_software_lists_every_client_and_check_subcommand_dynamically() -> None:
    """tk1-power-bom-docs-16: inspect lowlevel.client and skills.check subparsers dynamically so
    newly added subcommands cannot silently drift from docs/software.md."""
    import argparse

    from lowlevel import client
    from skills import check

    def _subcommands(parser: argparse.ArgumentParser) -> set[str]:
        return {
            name
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
            for name in action.choices
        }

    running = (REPO / "docs" / "software.md").read_text().split("### Running")[1].split("\n## ")[0]
    missing_client = sorted(cmd for cmd in _subcommands(client.build_parser()) if cmd not in running)
    missing_check = sorted(cmd for cmd in _subcommands(check.build_parser()) if cmd not in running)
    assert not missing_client, f"docs/software.md ### Running omits lowlevel.client subcommands: {missing_client}"
    assert not missing_check, f"docs/software.md ### Running omits skills.check subcommands: {missing_check}"


def test_readme_order_count_matches_bom_order_names() -> None:
    """tk1-power-bom-docs-16: README.md order count must match len(tools.bom.ORDER_NAMES)."""
    from tools import bom

    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    expected = f"in {words[len(bom.ORDER_NAMES)]} orders"
    readme = (REPO / "README.md").read_text()
    assert expected in readme, f"README.md does not state {expected!r} (ORDER_NAMES has {len(bom.ORDER_NAMES)})"


def test_commissioning_table_has_no_missing_periods_before_sentences() -> None:
    """tk1-power-bom-docs-16: guard against missing-period concatenations in docs/build.md section 8
    (such as 'whole The ', 'CRC-8) Cameras', 'them Before ')."""
    sec8 = _section(8)
    starters = (
        "The|Before|After|Then|With|When|If|Do|Check|Run|Record|Pass|Fail|Cameras|"
        "Every|Both|Each|Once|Last|First|Next|Also|Only|Never"
    )
    pattern = re.compile(rf"(?<!\([0-9a-z])([a-z0-9)])\s+({starters})\b")
    bad = []
    for line in sec8.splitlines():
        if not line.startswith("| C"):
            continue
        step = line.split("|")[1].strip()
        for m in pattern.finditer(line):
            # Allow numbered/lettered list markers like "(1) Before" or "(a) The"
            if line[max(0, m.start() - 2) : m.start() + 1] in (
                "(1)", "(2)", "(3)", "(4)", "(a)", "(b)", "(c)", "(d)"
            ):
                continue
            bad.append(f"{step}: ...{line[max(0, m.start() - 20) : min(len(line), m.end() + 20)]}...")
    assert not bad, "Missing sentence periods in docs/build.md section 8:\n" + "\n".join(bad)


def test_build_doc_config_yaml_references_exist_or_are_explicitly_created() -> None:
    """tk1-power-bom-docs-16: every `config/*.yaml` referenced in docs/build.md must either exist in
    the repo or be explicitly marked as created by the builder."""
    build = BUILD.read_text()
    refs = sorted(set(re.findall(r"`(config/[^`]+\.yaml)`", build)))
    assert refs, "expected at least config/robot.yaml to be referenced in docs/build.md"
    missing = [
        ref for ref in refs if not (REPO / ref).exists() and f"create `{ref}`" not in build
    ]
    assert not missing, f"docs/build.md references nonexistent config files without 'create `...`': {missing}"


def test_order_1_wiring_lengths_cover_harness_cut_list() -> None:
    """tk1-power-bom-docs-16 / NEON-4: wire metre quantities bought in Order 1 `wiring` must cover
    the committed docs/harness.md cut list INCLUDING its stated 1.5x trunk+stub buy multiplier and
    per-colour (red vs black) 22 AWG single-conductor requirements without bench-lead reuse."""
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    name = items["wiring"]["name"]
    bought_12_each = int(re.search(r"(\d+)\s*m each of red and black 12 AWG", name).group(1))
    bought_14_each = int(re.search(r"(\d+)\s*m each of red and black 14 AWG", name).group(1))
    bought_22_pair = int(re.search(r"(\d+)\s*m of 22 AWG twisted pair", name).group(1))
    bought_22_each = int(re.search(r"(\d+)\s*m each of red and black 22 AWG", name).group(1))
    bought_22_single_total = 2 * bought_22_each

    harness_text = HARNESS.read_text()
    m_trunk = re.search(
        r"Trunk total:\s*([\d.]+)\s*m of each conductor,\s*plus\s*(\d+)\s*stubs of\s*(\d+)\s*mm\.\s*Buy\s*([\d.]+)\s*times that",
        harness_text,
    )
    assert m_trunk
    trunk_each_m = float(m_trunk.group(1)) + int(m_trunk.group(2)) * int(m_trunk.group(3)) / 1000.0
    buy_factor = float(m_trunk.group(4))
    assert buy_factor >= 1.5

    # Parse length columns from Power and stop leads + Bench hookup + Servo/signal runs
    req_12_each = 0.0
    req_14_each = trunk_each_m * buy_factor
    req_22_pair = trunk_each_m * buy_factor
    req_22_red = 0.0
    req_22_black = 0.0
    req_22_single_total = 0.0

    for line in harness_text.splitlines():
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| Run") or line.startswith("| Kind"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) != 4:
            continue
        c0, c1, c2, c3 = cols
        # Signal run in Servo and USB runs
        if c0 == "signal" and "22 AWG twisted pair" in c3:
            req_22_pair += float(c2) / 1000.0
            continue
        # Power/bench tables: (Run, Wire, Length, Ends)
        if not c2:
            continue
        if c1 == "12 AWG":
            # Bench tether (2 x 2000) is bought on the separate `tether` BOM line
            if "the tether" in c0:
                continue
            m = re.fullmatch(r"2 x (\d+)", c2)
            assert m, f"unexpected 12 AWG length format: {c2!r}"
            req_12_each += float(m.group(1)) / 1000.0
        elif c1 == "14 AWG":
            m = re.fullmatch(r"2 x (\d+)", c2)
            assert m, f"unexpected 14 AWG length format: {c2!r}"
            req_14_each += float(m.group(1)) / 1000.0
        elif c1 == "22 AWG twisted pair":
            m = re.fullmatch(r"1 pair x (\d+)", c2)
            assert m, f"unexpected 22 AWG pair length format: {c2!r}"
            req_22_pair += float(m.group(1)) / 1000.0
        elif c1 == "22 AWG twisted pair and one 22 AWG":
            m = re.fullmatch(r"1 pair \+ 1 x (\d+)", c2)
            assert m, f"unexpected mixed 22 AWG length format: {c2!r}"
            mm = float(m.group(1)) / 1000.0
            req_22_pair += mm
            req_22_black += mm  # single conductor is CAN hub GND
            req_22_single_total += mm
        elif c1 == "22 AWG":
            parts = [int(p.strip()) for p in c2.split("x")]
            prod = 1
            for p in parts:
                prod *= p
            total_m = prod / 1000.0
            req_22_single_total += total_m
            if "stop trigger loop" in c0:
                req_22_red += total_m  # positive 5 V series trigger loop segments
            else:
                # Paired + and - leads (5 V power feeds, C4 peak-hold flying leads)
                req_22_red += total_m / 2.0
                req_22_black += total_m / 2.0

    assert bought_12_each >= req_12_each, f"12 AWG: bought {bought_12_each} m each < required {req_12_each:.2f} m"
    assert bought_14_each >= req_14_each, (
        f"14 AWG (with {buy_factor}x trunk+stub margin): bought {bought_14_each} m each < required {req_14_each:.2f} m"
    )
    assert bought_22_pair >= req_22_pair, (
        f"22 AWG pair (with {buy_factor}x trunk+stub margin): bought {bought_22_pair} m < required {req_22_pair:.2f} m"
    )
    assert bought_22_each >= req_22_red, (
        f"22 AWG red: bought {bought_22_each} m < required {req_22_red:.2f} m (positive 5 V + stop trigger + peak-hold)"
    )
    assert bought_22_each >= req_22_black, (
        f"22 AWG black: bought {bought_22_each} m < required {req_22_black:.2f} m (5 V GND + bench CAN GND + peak-hold)"
    )
    assert bought_22_single_total >= req_22_single_total, (
        f"22 AWG single: bought {bought_22_single_total} m total < required {req_22_single_total:.2f} m"
    )


