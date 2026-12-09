"""Regression and consistency tests for the 2026-12-07 tk1-power-bom-docs audit."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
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
    """tk1-power-bom-docs-4 / R5 OPUS-4, OPUS-5, OPUS-8:
    - §5 splits cleanly into numbered steps 1..4; no step before 'Only then plug the cord in' plugs into the wall;
    - step 2 meters the tether lead on its own with its 20 A MINI fuse fitted before bolting to +V/-V;
    - step 3 runs with 'wall plug unplugged', nulls probe lead resistance (REL / R_leads) before the earth-bond
      <= 0.2 ohm-above-null check (never an unmeasurable '< 0.1 ohm' on a 0.1 ohm-resolution meter), checks both
      Line and Neutral poles of the 2-pole DD11 rocker OFF and ON, and returns the rocker back off;
    - step 4 slides X13 on, re-verifies with 'cord unplugged from the wall' including lead-null before earth-bond
      <= 0.2 ohm above null, and returns the rocker off before plugging into the wall;
    - C1 Stage 3 names its 5 V source and verifies both e-stop NC contacts before wiring the live 5 V loop."""
    sec5_raw = _section(5)
    mains_raw = sec5_raw[sec5_raw.index("Wire it with the parts of the mains kit") :]
    parts = re.split(r"(?m)^(\d+)\.\s+", mains_raw)
    preamble = " ".join(parts[0].split())
    steps = {int(parts[i]): " ".join(parts[i + 1].split()) for i in range(1, len(parts) - 1, 2)}
    assert sorted(steps) == [1, 2, 3, 4], f"expected numbered steps 1..4 in §5 mains section, got {sorted(steps)}"
    step1, step2, step3, step4 = steps[1], steps[2], steps[3], steps[4]

    assert "cord unplugged" in preamble

    # Step 1: DD11 + internal DIN 125 washers & M3 nyloc nuts + twin PG7 glands mounted while X13's back is open
    assert "Mount the Schurter DD11.0111.1111 inlet" in step1
    assert "DIN 125 washers and M3 nyloc nuts" in step1
    assert "PG7" in step1 and "leave the rocker off" in step1
    assert "PG9" not in mains_raw, "single PG9 (4-8 mm) cannot fit twin 12 AWG silicone leads (~9.0 mm)"

    # Step 2: tether continuity WITH 20 A MINI fuse fitted, bare leads threaded through PG7 BEFORE crimping M3.5 terminals (R6 OPUS-3)
    assert step2.index("Before bolting the tether to the supply") < step2.index("bolt red to +V")
    assert "20 A MINI fuse fitted" in step2, "OPUS-8: metering tether red->XT90+ requires the 20 A MINI fuse fitted"
    assert "+ to - reads open" in step2
    assert "leave the supply ends bare" in step2
    assert step2.index("thread each of the tether's two bare 12 AWG leads through its own loose PG7 gland") < step2.index(
        "crimp M3.5 (#6) ring or fork terminals"
    )
    harness_md = (REPO / "docs" / "harness.md").read_text()
    assert "crimped only after threading bare leads through X13's PG7 glands" in harness_md

    # R7 CARBON-R6-2: geometric length-budget proof for 0FHM0002ZXJ supply-side 12 AWG tail through X13's PG7 gland
    from cad import bench as cad_bench
    from tools import harness as harness_mod

    pg7_nut_ext_mm = 20.0
    vplus_screw_x_mm = 10.0
    crimp_strip_mm = 9.0
    clear_margin_mm = 25.0  # clearance past X13's COVER_OVERLAP side walls for crimping + probing
    closed_tail_mm = (cad_bench.COVER_REACH + cad_bench.COVER_WALL) + pg7_nut_ext_mm + vplus_screw_x_mm + crimp_strip_mm
    pullback_tail_mm = closed_tail_mm + (cad_bench.COVER_OVERLAP + clear_margin_mm)
    precut_lead_mm = 94.0  # Littelfuse 0FHM0002ZXJ / 0FHM0002ZXJM ships with two pre-cut 94 mm (3.7 in) leads (deep-w3 M4)
    assert precut_lead_mm < pullback_tail_mm, "sanity check: 94 mm pre-cut 0FHM0002ZXJ lead falls short of X13 pullback"
    m_doc_tail = re.search(r"at least\s+(\d+)\s*mm\s+of bare red 12 AWG on the supply side of the .*?MINI", step2)
    assert m_doc_tail, f"§5 Step 2 must specify minimum bare red 12 AWG tail on supply side of MINI holder: {step2}"
    assert float(m_doc_tail.group(1)) >= pullback_tail_mm, (float(m_doc_tail.group(1)), pullback_tail_mm)
    assert "splic" in step2 and "~254 mm" not in step2 and "94 mm" in step2
    tether_row = next(row for row in harness_mod.BENCH_LEADS if "the tether" in row[0])
    m_har_tail = re.search(r"(?:>=|at least)\s*(\d+)\s*mm\s+of bare red 12 AWG on the supply side of the MINI", tether_row[3])
    assert m_har_tail and float(m_har_tail.group(1)) >= pullback_tail_mm, tether_row[3]
    assert "~254 mm" not in tether_row[3] and "94 mm" in tether_row[3]
    assert f"{m_har_tail.group(1)} mm of bare red 12 AWG on the supply side of the MINI" in harness_md

    # Step 3: de-energized pre-cover meter checks, probe-lead null before <= 0.2 ohm threshold, 2-pole rocker OFF/ON, rocker back off
    assert step3.startswith("Before sliding X13 on")
    assert "with the cord plugged into the inlet only (wall plug unplugged):" in step3
    assert "under 0.1 ohm" not in step3, "OPUS-5: < 0.1 ohm without lead null equals the specified DMM's resolution"
    assert "REL" in step3 and "R_leads" in step3
    assert step3.index("short the meter probes") < step3.index("at most 0.2 ohm above the probe-lead null")
    assert "line pin to pin 1 open with the rocker off and under 1 ohm with the rocker on" in step3
    assert "neutral pin to pin 2 open with the rocker off and under 1 ohm with the rocker on" in step3
    assert "Switch the rocker back off." in step3
    assert step3.index("rocker on") < step3.index("Switch the rocker back off.")

    # Step 4: slide X13 on, re-verify unplugged with lead null, return rocker off, ONLY THEN plug into wall
    assert step4.startswith("Slide X13 over the terminal end")
    assert "screw the inlet into its end wall" not in step4, (
        "X13 is a sealed 5-sided cap; DD11 and its internal M3 nylocs cannot be mounted after sliding X13 on"
    )
    assert "Only then plug the cord in" in step4
    step4_before_mains, step4_after_mains = step4.split("Only then plug the cord in", 1)
    # R6 OPUS-3 (D15): PG7 glands must be tightened on the tether leads for strain relief
    assert "tighten both PG7 glands on their tether leads so a tug on the tether does not reach the terminals" in step4_before_mains
    assert "Re-verify by meter, cord unplugged from the wall:" in step4_before_mains
    assert "under 0.1 ohm" not in step4_before_mains
    assert "REL" in step4_before_mains and "R_leads" in step4_before_mains
    assert step4_before_mains.index("short the probes") < step4_before_mains.index(
        "at most 0.2 ohm above the probe-lead null"
    )
    assert "Switch the rocker off." in step4_before_mains
    assert step4_before_mains.index("rocker on") < step4_before_mains.index("Switch the rocker off.")
    assert "+48.0 V DC" in step4_after_mains

    # R5 OPUS-4: no step before 'Only then plug the cord in' may plug the cord into the wall or energize mains
    pre_live = " ".join((preamble, step1, step2, step3, step4_before_mains))
    assert not re.search(r"\binto the wall\b", pre_live, re.I), f"live wall plug appeared before Step 4 mains gate: {pre_live}"
    assert "(live)" not in pre_live.lower()

    c1 = _row("C1")
    stage3 = c1[c1.index("Stage 3 opens") :]
    assert "powered from 5 V, before it is wired to the board" not in stage3, "OPUS-8: name the 5 V source for Stage 3"
    assert "power board's metered 5 V output pigtail" in stage3
    assert "Before wiring NC 2 into the live 5 V loop" in stage3
    assert stage3.index("both e-stop NC contacts") < stage3.index("Then wire the loop")


def test_x13_uses_twin_pg7_glands_fitting_12awg_silicone_leads() -> None:
    """R5 NEON-R4-1: a single PG9 nylon gland (4.0-8.0 mm range) cannot fit or strain-relieve two
    12 AWG silicone tether leads (~4.5 mm OD each, ~9.0 mm combined width). X13, bom/items.yaml,
    and docs/build.md must use two dedicated PG7 (3.0-6.5 mm) cable glands — one per 12 AWG lead —
    with verified OD clamping range, end-wall locknut clearance, and two open bores in X13."""
    import pytest

    from cad import bench
    from cad.lib import build as b

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    kit = items["mains-kit"]
    assert "PG9" not in kit["name"] and "PG9" not in kit["notes"]
    assert "two PG7" in kit["name"] and "3.0 to 6.5 mm" in kit["name"]
    assert "one per 12 AWG tether lead" in kit["name"]

    # Numeric clamping-range proof: 12 AWG silicone nominal OD ~4.5 mm fits PG7 (3.0-6.5 mm) singly,
    # whereas twin leads side-by-side (~9.0 mm) exceed PG9's 8.0 mm max bore.
    wire_12awg_silicone_od_mm = 4.5
    pg7_min_mm, pg7_max_mm = 3.0, 6.5
    pg9_max_mm = 8.0
    assert pg7_min_mm <= wire_12awg_silicone_od_mm <= pg7_max_mm
    assert 2.0 * wire_12awg_silicone_od_mm > pg9_max_mm

    # CAD geometry proof on X13: two PG7 bores on the end wall, clear of DD11 flange, each other, and walls
    assert hasattr(bench, "GLAND_YS") and len(bench.GLAND_YS) == 2
    assert 12.5 <= bench.GLAND_HOLE <= 13.2, f"PG7 thread is 12.5 mm; unexpected GLAND_HOLE={bench.GLAND_HOLE}"
    y0, y1 = sorted(bench.GLAND_YS)
    inner_y = bench.PSU[1] / 2.0 + bench.COVER_GAP
    dd11_right_flange = bench.INLET_Y + 65.0 / 2.0
    pg7_nut_od = 19.0  # generous across-corners envelope for PG7 locknut / dome nut
    assert y0 - pg7_nut_od / 2.0 > dd11_right_flange + 2.0, "left PG7 nut clashes with DD11 flange"
    assert (y1 - y0) - pg7_nut_od >= 2.0, "adjacent PG7 nuts clash on X13 end wall"
    assert y1 + pg7_nut_od / 2.0 < inner_y - 2.0, "right PG7 nut clashes with X13 inner side wall"
    assert (y1 - y0) - bench.GLAND_HOLE >= 6.0, "insufficient PETG web between PG7 holes"

    pytest.importorskip("cadquery")
    part = bench.mains_cover()
    assert "PG9" not in " ".join(part.notes) and "two PG7" in " ".join(part.notes)
    wall_x = -bench.COVER_REACH - bench.COVER_WALL
    for gy in bench.GLAND_YS:
        probe = b.cylinder(
            (wall_x - 1.0, gy, bench.INLET_Z),
            (wall_x + bench.COVER_WALL + 1.0, gy, bench.INLET_Z),
            bench.GLAND_HOLE - 0.3,
        )
        assert part.solid.intersect(probe).Volume() < 1e-6, f"PG7 bore at y={gy} is not open in X13"
    web_probe = b.cylinder(
        (wall_x + 0.2, (y0 + y1) / 2.0, bench.INLET_Z),
        (wall_x + bench.COVER_WALL - 0.2, (y0 + y1) / 2.0, bench.INLET_Z),
        4.0,
    )
    assert part.solid.intersect(web_probe).Volume() > 25.0, "expected solid PETG web between the two PG7 bores"


def test_order_1_tether_mains_terminals_and_dump_resistor_tags_are_specified_in_order_1() -> None:
    """R5 NEON-R4-4: Order 1 tether must explicitly state '2 m each', both mains-kit and tether must
    specify M3.5 (#6) <= 9 mm wide terminals matching LRS-600-48's 9.5 mm terminal pitch, and
    Order 1 wiring must include dump-resistor ring/solder tags (not deferred to Order 2 torso-wiring)."""
    from tools import harness

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    kit = items["mains-kit"]
    tether = items["tether"]
    wiring_item = items["wiring"]

    # 1) Explicit "each" on 12 AWG tether wire (>= 3 m each to cover 2 m tether + >= 200 mm supply-side splice + margin)
    m_tether_len = re.search(r"(\d+)\s*m each of red and black 12 AWG silicone wire", tether["name"])
    assert m_tether_len and int(m_tether_len.group(1)) >= 3, tether["name"]

    # 2) LRS-600-48 M3.5 (#6) screw size and <= 9 mm width (inside 9.5 mm barrier pitch)
    for key, item in (("mains-kit", kit), ("tether", tether)):
        assert "M3.5 (#6)" in item["name"], f"{key} missing M3.5 (#6) terminal stud size: {item['name']}"
        m_w = re.search(r"at most (\d+(?:\.\d+)?)\s*mm wide", item["name"])
        assert m_w and float(m_w.group(1)) <= 9.0, f"{key} missing <= 9 mm terminal width: {item['name']}"

    # 3) Order 1 BENCH_LEADS dump-resistor tags bought in Order 1 (plus HS100 pierced-lug guidance)
    assert wiring_item["order"] == 1
    assert "ring or solder tags" in wiring_item["name"] and "dump resistor" in wiring_item["name"]
    assert "pierced" in wiring_item["name"].lower() and "HS100" in wiring_item["name"]
    bench_dump = next(row for row in harness.BENCH_LEADS if "PRE/DIS_R to the dump resistor" in row[0])
    assert "order 1" in bench_dump[3].lower() and "pierced" in bench_dump[3].lower()


def test_bench_leads_cover_both_xt30_2plus2_and_rs03_connector_families() -> None:
    """R5 CARBON-2: Order 1/2 bench tests exercise both XT30(2+2)-F actuators (RS02, RS06, RS00, EL05)
    and RS03 (separate XT30U-F power + GH1.25 2-pin CAN). BENCH_LEADS must list dedicated coverage for
    both connector styles (never multiplexing both onto one single ambiguous cable) and Order 1 wiring
    must cover every connector pair with spares."""
    from tools import harness

    rows = harness.BENCH_LEADS
    assert not any("or XT30 on the RS03" in row[3] or "or GH1.25 2-pin on the RS03" in row[3] for row in rows), (
        "BENCH_LEADS must not multiplex incompatible XT30(2+2) and RS03 connectors onto one single lead"
    )
    xt22_pwr = [row for row in rows if "XT30(2+2)-F" in row[3] and row[1] == "14 AWG"]
    xt22_can = [row for row in rows if "XT30(2+2)-F" in row[3] and "22 AWG twisted pair" in row[1]]
    rs03_pwr = [row for row in rows if "RS03" in row[0] and "XT30U-F" in row[3] and row[1] == "14 AWG"]
    rs03_can = [row for row in rows if "RS03" in row[0] and "GH1.25 2-pin" in row[3] and "22 AWG twisted pair" in row[1]]
    assert len(xt22_pwr) == 1 and len(xt22_can) == 1, (xt22_pwr, xt22_can)
    assert len(rs03_pwr) == 1 and len(rs03_can) == 1, (rs03_pwr, rs03_can)
    # Verify Order 1 wiring connector counts cover trunks + stubs + bench lead + RS03 bench adapter
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    w_name = items["wiring"]["name"]
    m_gh = re.search(r"(\d+)\s+GH1\.25 2-pin leads", w_name)
    assert m_gh and int(m_gh.group(1)) >= 8, f"need >= 8 GH1.25 leads (6 RS03 + 1 CAN LINK + 1 bench RS03): {w_name}"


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
    c7_cmd, c7_pass = c7.split("|")[3], c7.split("|")[4]
    # NEON-4: C7 must run its 10-actuator dump-fuse pre-charge check tethered BEFORE "Last, the packs",
    # and must never instruct handheld probing of bare XT30 pins (especially on packs).
    assert "dump-fuse pre-charge" in c7_cmd.lower()
    assert c7_cmd.lower().index("dump-fuse pre-charge") < c7_cmd.index("Last, the packs"), (
        "C7 Command must place the 10-actuator dump-fuse check tethered BEFORE fitting the packs"
    )
    c7_gate = c7_cmd[c7_cmd.index("c7_freeze.log") : c7_cmd.index("Last, the packs")]
    assert "still tethered" in c7_gate and "48.0 V bench supply" in c7_gate
    # R5 OPUS-4: pin the exact 10 cold key-ins count in C7 Command as well as Pass when
    assert "perform 10 cold key-ins" in c7_gate
    assert "Dump-fuse pre-charge on 10 actuators" in c7_pass
    assert "10 cold key-ins" in c7_pass
    c7_dump = c7_pass[c7_pass.index("Dump-fuse pre-charge on 10 actuators") :]
    # R5 OPUS-6: state the (50.4/48.0)^2 = 1.10x pack-voltage pre-charge energy margin over C7's 48.0 V check
    assert "1.10x" in c7_dump and "(50.4/48.0)^2" in c7_dump
    assert "metering bus voltage at an open leg branch XT30 socket with insulated probes" not in c7, (
        "C7 must not instruct bare-probe handheld metering of an open live XT30 socket"
    )
    assert "never probe bare" in c7_cmd.lower() and "never probe bare" in c7_dump.lower()
    assert "tap pigtail fitted key-out" in c7_dump
    assert "re-evaluate with a 3 A" not in c7_dump
    assert "10 x 38 mm" not in c7_dump
    assert "if a 2 A step-down fuse opens here" not in c7_dump
    assert "if the fitted dump fuse opens" in c7_dump
    assert "never refit a rating that already failed C1" in c7_dump

    c9 = _row("C9")
    c9_cmd, c9_pass = c9.split("|")[3], c9.split("|")[4]
    # R5 OPUS-6 / R6 NEON-2: C9's one-leg stage must explicitly name which trunks are plugged in (only that one
    # leg's trunk, both arm trunks and second leg branch unplugged) AND honestly qualify actuator-count ratios
    # (0.66x, 1.76x, 2.43x) as rough equal-capacitance lower-bound proxies — RobStride does not publish
    # per-model DC-link capacitance, and one leg carries larger RS03/RS06/RS02 drives (2.06x peak torque,
    # 1.29x mass vs 10 arm drives) — gating C9 explicitly on cold key-in dump-fuse checks with leg trunk(s) connected.
    from spec.robot import ARM_JOINTS, LEG_JOINTS

    one_leg_joints = [j for j in LEG_JOINTS if j.code.startswith("LL")]
    leg_torque_ratio = sum(j.actuator.peak_torque for j in one_leg_joints) / sum(
        j.actuator.peak_torque for j in ARM_JOINTS
    )
    leg_mass_ratio = sum(j.actuator.mass for j in one_leg_joints) / sum(j.actuator.mass for j in ARM_JOINTS)

    one_leg = c9_cmd[c9_cmd.index("One leg, each joint free in the hoist") : c9_cmd.index("Both legs:")]
    assert "plug in only that leg's trunk" in one_leg
    assert "leaving both arm trunks and the second leg branch unplugged" in one_leg
    assert one_leg.index("plug in only that leg's trunk") < one_leg.index("sysid.bench zero")
    assert "staying below C7's gate" not in one_leg, "actuator count != DC-link capacitance"
    assert "0.66x" in one_leg and "1.76x" in one_leg and "(50.4/48.0)^2" in one_leg
    assert (6 / 10) * (50.4 / 48.0) ** 2 < 1.0 < (16 / 10) * (50.4 / 48.0) ** 2
    assert "equal-capacitance lower-bound proxy" in one_leg
    assert "does not publish per-model DC-link capacitance" in one_leg
    assert f"{leg_torque_ratio:.2f}x" in one_leg and f"{leg_mass_ratio:.2f}x" in one_leg
    assert "RS03" in one_leg and "RS06" in one_leg and "RS02" in one_leg
    assert "cold key-in dump-fuse check" in one_leg
    assert one_leg.index("cold key-in dump-fuse check") < one_leg.index("sysid.bench zero")

    # NEON-4 / R5 OPUS-4: C9 must run its 22-actuator dump-fuse pre-charge check (10 cold key-ins + Once all 10)
    # after the second isolation check and BEFORE starting tk1-daemon-harness / standing / walking.
    assert "dump-fuse pre-charge" in c9_cmd.lower()
    assert "perform 10 cold key-ins" in c9_cmd
    assert "Once all 10 cold key-ins pass" in c9_cmd
    assert c9_cmd.index("perform 10 cold key-ins") < c9_cmd.index("Once all 10 cold key-ins pass")
    assert c9_cmd.index("second isolation check") < c9_cmd.lower().index("dump-fuse pre-charge") < c9_cmd.index(
        "tk1-daemon-harness"
    ), "C9 Command must run the 22-actuator dump-fuse check after the second isolation check and before the daemon"
    assert "Dump-fuse pre-charge on all 22 actuators" in c9_pass
    assert "10 cold key-ins" in c9_pass
    assert c9_pass.index("Dump-fuse pre-charge on all 22 actuators") < c9_pass.index("Standing on the floor"), (
        "C9 Pass when must place the 22-actuator dump-fuse gate before standing and walking"
    )
    assert c9_pass.index("Dump-fuse pre-charge on all 22 actuators") < c9_pass.index("Walks 5 m ten times"), (
        "C9 Pass when must not bury the 22-actuator dump-fuse check after ten walks"
    )
    c9_dump = c9_pass[c9_pass.index("Dump-fuse pre-charge on all 22 actuators") : c9_pass.index("Standing on the floor")]
    assert "2.43x total across 22 actuators" not in c9_dump
    assert "2.43x equal-capacitance lower-bound proxy" in c9_dump
    assert "does not publish per-model DC-link capacitance" in c9_dump
    assert "decisive qualification" in c9_dump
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
    """tk1-power-bom-docs-12 / R4 NEON-1: load-side electrolytic branch caps discharging through 4.7 kohm
    can slow-fade the LED; any bleeder specified in C1 Stage 3 must be BOM'd in Order 1 and safely power-derated
    (>= 2x margin at both 48.0 V nominal and 52.8 V max bench trim), never an unrated 100-220 ohm resistor that
    invites 77x overload of the 120 ohm 1/4 W CAN terminator."""
    c1 = _row("C1")
    stage3 = c1[c1.index("Stage 3 opens") :]
    assert "load-side capacitance" in stage3 and "first frame the LED visibly dims" in stage3
    assert "100 to 220 ohm bleeder" not in c1, "100-220 ohm across 48 V dissipates 10.5-23.0 W (77x overload on 1/4 W)"

    m_doc = re.search(r"(\d+(?:\.\d+)?)\s*kohm\s+(\d+(?:\.\d+)?)\s*W\s+(?:ceramic or wirewound|wirewound or ceramic)\s+bleeder", stage3)
    assert m_doc, "C1 Stage 3 must specify an explicit resistance and wattage for its bleeder resistor"
    r_ohm = float(m_doc.group(1)) * 1000.0
    p_rated = float(m_doc.group(2))

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    bb = items["bridge-bench"]
    assert bb["order"] == 1
    m_bom = re.search(r"(\d+(?:\.\d+)?)\s*kohm\s+(\d+(?:\.\d+)?)\s*W\s+(?:ceramic or wirewound|wirewound or ceramic)\s+bleeder", bb["name"])
    assert m_bom, f"Order 1 bridge-bench BOM line must include the rated bleeder resistor: {bb['name']}"
    assert float(m_bom.group(1)) * 1000.0 == r_ohm and float(m_bom.group(2)) == p_rated

    # Numeric power derating at 48.0 V nominal and 52.8 V max LRS-600-48 trim (>= 2x derating on both)
    p_48 = 48.0**2 / r_ohm
    p_52_8 = 52.8**2 / r_ohm
    assert p_rated / p_48 >= 2.0, f"Bleeder {r_ohm:.0f} ohm {p_rated:.1f} W dissipates {p_48:.2f} W at 48 V (< 2x derating)"
    assert p_rated / p_52_8 >= 2.0, f"Bleeder {r_ohm:.0f} ohm {p_rated:.1f} W dissipates {p_52_8:.2f} W at 52.8 V (< 2x derating)"
    # Effective parallel resistance with 4.7 kohm LED resistor meaningfully accelerates discharge (> 4x faster)
    r_eff = (r_ohm * 4700.0) / (r_ohm + 4700.0)
    assert r_eff < 4700.0 / 4.0, f"Parallel bleeder effective resistance {r_eff:.1f} ohm does not cut RC time by > 4x"
    # Explicit bench safety warning against grabbing the 1/4 W 120 ohm CAN terminator
    assert "1/4 W" in stage3 and "120 ohm" in stage3 and "19.2 W" in stage3


def test_order_1_mains_kit_includes_mandatory_schurter_fusedrawer_2() -> None:
    """R4 NEON-2: Schurter DD11.0111.1111 (1-pole fuseholder) ships WITHOUT a fuse drawer; Order 1 BOM,
    docs/bom.md, and docs/build.md must include the mandatory separate 1-pole Fusedrawer 2 (4301.1405 / 4301.1407)."""
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    kit = items["mains-kit"]
    assert kit["order"] == 1
    assert "DD11.0111.1111" in kit["name"]
    assert "4301.1405" in kit["name"] and "4301.1407" in kit["name"] and "Fusedrawer 2" in kit["name"]
    assert "1-pole" in kit["name"] and "without a drawer" in kit["name"].lower()

    bom_md = (REPO / "docs" / "bom.md").read_text()
    assert "4301.1405" in bom_md and "Fusedrawer 2" in bom_md

    build = BUILD.read_text()
    placing1 = build.split("### Placing order 1")[1].split("Arrival checks")[0]
    mouser_row = next(line for line in placing1.splitlines() if "| Mouser |" in line)
    assert "4301.1405" in mouser_row and "Fusedrawer 2" in mouser_row
    sec5 = " ".join(_section(5).split())
    assert "4301.1405" in sec5 and "Fusedrawer 2" in sec5


def test_order_1_bom_buys_mating_xt90_pair_for_tether_and_fuse_lead() -> None:
    """R4 NEON-5 / CARBON-2: Order 1 bench hookup requires a female XT90 on the tether output (matching
    the packs' series lead) AND a mating male XT90 on the Order-1 MAXI fuse lead input, AND Order 2's
    Class T pack-fuse lead requires a second mating male XT90 input (2 loose males + 1 loose female
    across Orders 1-2). Order 1 BOM must buy >= 3 full XT90 male/female pairs (leaving at least one
    spare male and spare female without unsoldering the bench MAXI fuse lead)."""
    from tools import harness

    tether_row = next(row for row in harness.BENCH_LEADS if "the tether" in row[0])
    bench_fuse_row = next(row for row in harness.BENCH_LEADS if row[0].startswith("fuse lead:"))
    pack_series_row = next(row for row in harness.POWER_LEADS if row[0].startswith("packs' series lead"))
    pack_fuse_row = next(row for row in harness.POWER_LEADS if row[0].startswith("fuse lead:"))
    assert "XT90 female" in tether_row[3], f"tether end must specify XT90 female: {tether_row[3]!r}"
    assert "XT90 male" in bench_fuse_row[3], f"bench fuse lead input must specify mating XT90 male: {bench_fuse_row[3]!r}"
    assert "mating male on fuse lead" in pack_series_row[3], pack_series_row[3]
    assert "XT90 male" in pack_fuse_row[3], f"pack fuse lead must specify mating XT90 male input: {pack_fuse_row[3]!r}"

    # Required loose XT90 counts across Order 1 (tether F + MAXI fuse lead M) and Order 2 (Class T fuse lead M)
    required_loose_females = 1
    required_loose_males = 2

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    order1_xt90_text = " ".join(
        item["name"] for item in items.values() if item.get("order") == 1 and "xt90" in item["name"].lower()
    )
    assert "an XT90 plug the same gender" not in order1_xt90_text, "only buys one XT90 half, omitting fuse-lead mate"
    m_pairs = re.search(r"(?:(two|three|four|five|\d+)\s+XT90\s+male/female\s+pairs)", order1_xt90_text, re.I)
    assert m_pairs, f"Order 1 BOM must buy explicit XT90 male/female pairs: {order1_xt90_text}"
    word_map = {"two": 2, "three": 3, "four": 4, "five": 5}
    raw = m_pairs.group(1).lower()
    pair_count = word_map[raw] if raw in word_map else int(raw)
    assert pair_count >= required_loose_males + 1, (
        f"expected >= {required_loose_males + 1} XT90 pairs (1 F tether + 2 M fuse leads + spare), got {pair_count}"
    )
    assert pair_count >= required_loose_females + 1
    assert "XT90" in items["pack-fuse"]["notes"] and "tether" in items["pack-fuse"]["notes"]


def test_order_1_rc_y_splitter_length_covers_harness_bridge_and_relay_runs() -> None:
    """R4 NEON-8 / CARBON-5: Order 1 wiring must buy at least two (1 fitted + 1 spare) JR/Futaba
    3-pin RC servo Y-splitters with a minimum length covering both RC_RECEIVER -> IMU_BRIDGE (200 mm)
    and the RC-relay leg (150 mm)."""
    from tools import harness

    bridge_mm = harness.cut_length(harness.RC_RECEIVER, harness.IMU_BRIDGE)
    relay_row = next(row for row in harness.POWER_LEADS if row[0].startswith("RC receiver channel 5 to the RC relay"))
    relay_mm = int(relay_row[2])
    needed_mm = max(bridge_mm, relay_mm)
    assert needed_mm >= 200

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    name = items["wiring"]["name"]
    m_len = re.search(
        r"(one|two|three|four|five|\d+)\s+(\d+)\s*mm\s*\(at least (\d+)\s*mm\)\s*JR/Futaba 3-pin RC servo Y-splitter",
        name,
        re.I,
    )
    assert m_len, f"Order 1 wiring must specify qty, length, and minimum on the JR/Futaba Y-splitter: {name}"
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    raw_qty = m_len.group(1).lower()
    qty = word_map[raw_qty] if raw_qty in word_map else int(raw_qty)
    nominal_mm, min_mm = int(m_len.group(2)), int(m_len.group(3))
    assert qty >= 2, f"expected >= 2 Y-splitters (1 fitted + 1 spare after cutting/soldering), got {qty}"
    assert min_mm >= needed_mm, f"Y-splitter minimum {min_mm} mm < required {needed_mm} mm"
    assert nominal_mm >= min_mm


def test_torque_check_and_timing_check_match_live_carry_retrain_policy() -> None:
    """R4 NEON-7: tools/torque_check.py and tools/timing_check.py must not report stale pre-retrain
    9.5/7.7 N·m carrying RMS or 205 s ankle-pitch overload claims that contradict walk_eval and build.md."""
    torque_src = (REPO / "tools" / "torque_check.py").read_text()
    assert "(knee 9.5 and ankle pitch 7.7 N·m carrying 0.5 kg)" not in torque_src
    assert "6.7 N·m" in torque_src and "7.4 N·m" in torque_src
    assert "3.4 to 4.5 N·m" in torque_src and "0.00" in torque_src
    assert "9.5 / 7.7 N·m" in torque_src and "7.5 / 4.6 N·m" in torque_src

    timing_src = (REPO / "tools" / "timing_check.py").read_text()
    assert "uses up the ankle pitch's overload allowance in 205 simulated seconds" not in timing_src
    assert "0.00" in timing_src


def test_c1_stage_references_agree_with_c1_stage_definitions() -> None:
    """R4 OPUS-3: C1 stage 2 has 'No actuator and no stop wiring yet' (stage 3 wires the bench stops);
    Day-0 DigiKey cart row and bom/items.yaml board-plugs notes must cite stage 3 for the stop chain."""
    c1 = _row("C1")
    c1_what = c1.split("|")[2]
    s2 = c1_what[c1_what.index("(2) Board alone:") : c1_what.index("(3) The bench stops:")]
    s3 = c1_what[c1_what.index("(3) The bench stops:") :]
    assert "No actuator and no stop wiring yet" in s2
    assert "stop" in s3.lower() and "timer relay's trigger loop" in s3

    build = BUILD.read_text()
    placing1 = build.split("### Placing order 1")[1].split("Arrival checks")[0]
    digikey_row = next(line for line in placing1.splitlines() if "| DigiKey |" in line)
    assert "C1 stage 2 wires the stop chain" not in digikey_row
    assert "C1 stage 2 wires the CAN hub's ground" in digikey_row
    assert "C1 stage 3 wires the stop chain" in digikey_row

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    bp_notes = items["board-plugs"]["notes"]
    assert "stage 2 wires the hub's ground and the stop chain" not in bp_notes
    assert "stage 2 wires the hub's ground" in bp_notes and "stage 3 wires the stop chain" in bp_notes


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
    assert "TcpLink" in c7b and "set_arms" in c7b and "set_payload" in c7b
    assert "1.30" in c7b and "1.10" in c7b and "1.50" in c7b
    assert "'left_arm_yaw': 1.45" not in c7b
    assert "8% low" not in c7b and "9% high" in c7b

    c9 = _row("C9")
    assert "RealCameras" in c9 and "np.isfinite" in c9


@pytest.mark.slow
def test_c7b_el05_torque_scale_procedure_stays_off_stop_and_distinguishes_6_vs_5p5_in_sim() -> None:
    """R4 CARBON-1: executing C7b's exact documented set_arms + set_payload command in live
    Daemon(SimRobot(body=STAND), OnnxPolicy()) must stay cleanly off the +1.57 rad left_arm_yaw stop,
    read within 5% of 0.5 * 9.81 * elbow_to_grip * sin(target) on a 6.0 N·m EL05, and read ~9% high
    (outside 5%, with zero stop contact or blocked-arm trip) when the actuator firmware encodes CAN
    torque at 5.5 N·m while spec/actuators.py decodes at 6.0 N·m."""
    import dataclasses
    import math

    import mujoco

    from lowlevel.daemon import Daemon
    from lowlevel.policy import OnnxPolicy
    from sim.world import SimRobot
    from spec.actuators import EL05
    from spec.robot import DIMENSIONS, STAND

    c7b = _row("C7b")
    m_angles = re.search(
        r"'left_shoulder_pitch':\s*([-0-9.]+),\s*'left_elbow':\s*([-0-9.]+),\s*'left_arm_yaw':\s*([-0-9.]+)",
        c7b,
    )
    assert m_angles, f"C7b missing set_arms pose angles: {c7b}"
    sp_cmd, el_cmd, yaw_target = (float(m_angles.group(i)) for i in (1, 2, 3))
    m_app = re.search(r"once from ([0-9.]+) and once from ([0-9.]+) rad", c7b)
    assert m_app, f"C7b missing left_arm_yaw approach angles: {c7b}"
    yaw_lo, yaw_hi = float(m_app.group(1)), float(m_app.group(2))
    use_set_payload = "set_payload" in c7b and "kg=0.5" in c7b

    def run_procedure(fw_torque_scale: float) -> tuple[float, float, list[str]]:
        means: dict[float, float] = {}
        max_pos = -math.inf
        faults: list[str] = []
        for payload in (0.0, 0.5):
            sim = SimRobot(body=STAND)
            if fw_torque_scale != EL05.can.torque:
                sim.actuators["left_arm_yaw"].actuator = dataclasses.replace(
                    EL05, can=dataclasses.replace(EL05.can, torque=fw_torque_scale)
                )
            if payload > 0.0:
                bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "left_hand")
                old_m = float(sim.model.body_mass[bid])
                grip_z = -(DIMENSIONS.elbow_to_grip - DIMENSIONS.elbow_to_wrist)
                new_m = old_m + payload
                sim.model.body_ipos[bid, 2] = (old_m * sim.model.body_ipos[bid, 2] + payload * grip_z) / new_m
                sim.model.body_mass[bid] = new_m
                mujoco.mj_setConst(sim.model, sim.data)
            daemon = Daemon(sim, OnnxPolicy())
            daemon.start(threaded=False)
            try:
                daemon.step(10)
                if not daemon.rpc_stand()["ok"]:
                    daemon.step(60)
                    assert daemon.rpc_stand()["ok"]
                daemon.step(500)
                if use_set_payload:
                    assert daemon.rpc_set_payload(side="left", kg=payload)["ok"]
                taus = []
                for start in (yaw_lo, yaw_hi):
                    assert daemon.rpc_set_arms(
                        angles={"left_shoulder_pitch": sp_cmd, "left_elbow": el_cmd, "left_arm_yaw": start}
                    )["ok"]
                    daemon.step(750)
                    assert daemon.rpc_set_arms(
                        angles={"left_shoulder_pitch": sp_cmd, "left_elbow": el_cmd, "left_arm_yaw": yaw_target}
                    )["ok"]
                    daemon.step(750)
                    st = daemon.loop.robot.states["left_arm_yaw"]
                    status = daemon.rpc_status()
                    max_pos = max(max_pos, st.position)
                    if status["safety"] != "running" or status["fault"]:
                        faults.append(f"kg={payload} from={start}: {status['safety']} {status['fault']}")
                    taus.append(st.torque)
                means[payload] = sum(taus) / len(taus)
            finally:
                daemon.stop()
        return abs(means[0.5] - means[0.0]), max_pos, faults

    expected = 0.5 * 9.81 * DIMENSIONS.elbow_to_grip * math.sin(yaw_target)

    # 1) Ideal 6.0 N·m EL05: clear of +1.57 rad stop, no fault, well within 5% tolerance
    delta_60, max_pos_60, faults_60 = run_procedure(6.0)
    assert not faults_60, f"C7b tripped safety at 6.0 N·m scale: {faults_60}"
    assert max_pos_60 < 1.50, f"left_arm_yaw sagged near/onto +1.57 rad stop: max_pos={max_pos_60:.4f}"
    err_60 = (delta_60 - expected) / expected
    assert abs(err_60) < 0.03, f"6.0 N·m EL05 delta={delta_60:.4f} vs expected={expected:.4f} ({err_60:+.2%})"

    # 2) Sample-code 5.5 N·m EL05 firmware decoded at 6.0 N·m: clear of stop, no trip, reads ~+9% high
    delta_55, max_pos_55, faults_55 = run_procedure(5.5)
    assert not faults_55, f"C7b tripped safety at 5.5 N·m scale: {faults_55}"
    assert max_pos_55 < 1.50, f"left_arm_yaw sagged near/onto +1.57 rad stop at 5.5 scale: max_pos={max_pos_55:.4f}"
    err_55 = (delta_55 - expected) / expected
    assert 0.06 <= err_55 <= 0.11, f"5.5 N·m firmware should read ~+9% high, got {err_55:+.2%} (delta={delta_55:.4f})"


def test_c1_2a_fuse_spare_math_and_c4_fitted_dump_fuse_wording() -> None:
    """R4 CARBON-6 / R5 OPUS-4 & OPUS-8: derive the 2 A fuse spare count dynamically from bom/items.yaml
    and C1's two destructive fuse tests (52 V and 47.5 V), verify C1 states 143 to 150% of 3 A (4.3 / 3.0),
    and verify C4 explicitly checks '(3 A, or 2 A if C1 stepped down)' rather than hardcoding 3 A."""
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    m_bought = re.search(r"\b(one|two|three|four|five|six|\d+)\s+0997002\.WXN 2 A\b", items["dump-fuse"]["name"])
    assert m_bought, items["dump-fuse"]["name"]
    bought_2a = words[m_bought.group(1)] if m_bought.group(1) in words else int(m_bought.group(1))

    c1 = _row("C1")
    # Count the two destructive stuck-dump opening tests in C1 (52 V within 60 s and 47.5 V within 2 minutes)
    opened_tests = [
        "hold the dump with no abort until the fuse opens or 60 s pass" in c1,
        "4.75 A, 158% of 3 A (238% of 2 A)" in c1 and "opens within 2 minutes" in c1,
    ]
    opened_in_c1 = sum(opened_tests)
    assert opened_in_c1 == 2
    fitted = 1
    m_spares = re.search(r"leaving (one|two|three|four|five|\d+) spares? after a step-down", c1)
    assert m_spares, "C1 missing 2 A spare count statement after step-down"
    spares_stated = words[m_spares.group(1)] if m_spares.group(1) in words else int(m_spares.group(1))
    assert bought_2a - opened_in_c1 - fitted == spares_stated, (bought_2a, opened_in_c1, fitted, spares_stated)
    assert "leaving one spare after a step-down" not in c1
    # R5 OPUS-8: 43 V / 10 ohm = 4.3 A = 143% of 3 A (not 144%)
    assert "144 to 150% of 3 A" not in c1
    assert "at 43 to 45 V it draws 143 to 150% of 3 A" in c1

    c4 = _row("C4")
    assert "check the 3 A dump fuse is whole" not in c4
    assert "check the fitted dump fuse (3 A, or 2 A if C1 stepped down)" in c4


def test_lower_module_swaps_and_section_12_require_0x8001_key_cycle_and_align_with_c1() -> None:
    """R6 NEON-1 / R8 OPUS-1: switching lower: (stand 20 A <-> legs/wheels 40 A) writes 0x8001;
    while TRIP_NEEDS_KEY_CYCLE is True, §6, C8, C9, and §12 must require the 5 s XT90-S key cycle
    UNCONDITIONALLY (never conditional on power_board.key_cycle_owed being non-null), acknowledge it
    via sysid.bench power-key-cycled, and never treat null alone as hardware proof of a key cycle."""
    build = BUILD.read_text()
    swap = " ".join(build.split("### Changing the lower module")[1].split("### ")[0].split())
    assert "0x8001" in swap and "TRIP_NEEDS_KEY_CYCLE" in swap
    assert "power_board.key_cycle_owed" in swap and "pull the XT90-S key for 5 s" in swap
    assert "power-key-cycled" in swap
    assert "if it is non-null" not in swap.lower() and "if non-null" not in swap.lower()
    assert "20 A" in swap and "40 A" in swap

    c8 = _row("C8")
    assert "0x8001" in c8 and "TRIP_NEEDS_KEY_CYCLE" in c8
    assert "power_board.key_cycle_owed" in c8 and "pull the XT90-S key for 5 s" in c8
    assert "power-key-cycled" in c8
    assert "if non-null" not in c8.lower() and "if it is non-null" not in c8.lower()

    c9 = _row("C9")
    c9_cmd = c9.split("|")[3]
    assert "power_board.key_cycle_owed" in c9_cmd and "0x8001" in c9_cmd
    assert "TRIP_NEEDS_KEY_CYCLE" in c9_cmd and "pull the XT90-S key for 5 s" in c9_cmd
    assert "power-key-cycled" in c9_cmd
    assert "if `power_board.key_cycle_owed` is non-null" not in c9_cmd.lower()
    assert c9_cmd.index("tk1-daemon-harness") < c9_cmd.index("power_board.key_cycle_owed") < c9_cmd.index("then `stand`")

    sec12 = " ".join(_section(12).split())
    assert "CLAMP_NEEDS_KEY_CYCLE" in sec12 and "TRIP_NEEDS_KEY_CYCLE" in sec12
    assert "0x8003" in sec12 and "0x8001" in sec12
    assert "stand" in sec12 and "legs" in sec12 and "wheels" in sec12
    assert "20 A" in sec12 and "40 A" in sec12 and "80 A" in sec12
    assert "power_board.key_cycle_owed" in sec12 and "pull the XT90-S key for 5 s" in sec12
    assert "power-key-cycled" in sec12 and "/var/lib/tk1/key-cycle-owed" in sec12
    assert "confirms it reads `null`" not in sec12
    assert "no write is pending in the record" in sec12

    # R9 OPUS-1: §12 Procedure must explicitly cover volatile 0x8001 boards reverting to 80 A while
    # TRIP_NEEDS_KEY_CYCLE is True, refusing stand/walk/set_arms until C1 Step 4 sets TRIP_NEEDS_KEY_CYCLE = False
    sec12_proc = sec12[sec12.index("**Procedure:**") :]
    assert "volatile" in sec12_proc.lower() and "80 A" in sec12_proc
    assert "refuses" in sec12_proc.lower() and "TRIP_NEEDS_KEY_CYCLE = False" in sec12_proc
    assert "C1" in sec12_proc and "step 4" in sec12_proc.lower()
    assert "without pulling the key" in sec12_proc.lower()

    # Service units and docs/software.md must provision /var/lib/tk1 for the persisted record
    for unit_name in ("tk1-daemon.service", "tk1-daemon-harness.service", "tk1-timing.service"):
        assert "StateDirectory=tk1" in (REPO / "config" / unit_name).read_text(), unit_name
    assert "/var/lib/tk1" in (REPO / "docs" / "software.md").read_text()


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
    (knee 6.7 continuous / 7.4 carrying; ankle pitch 3.5 right / 4.1 left continuous and 3.4 to 4.5 carrying,
    0.00 overload), set both retry thresholds strictly above simulated peak carrying RMS (7.5 N·m on L03,
    4.6 N·m on L08), sync docs/plan.md, and docs/build.md must not claim forward walking uses up the ankle
    pitch's overload allowance in three minutes."""
    build = " ".join(BUILD.read_text().split())
    assert "uses up the ankle pitch's overload allowance" not in build

    c4b = _row("C4b")
    assert "Both torques are the top of the simulated walk's RMS" not in c4b
    assert "23% of the time above 8" not in c4b
    assert "knee 6.6 N·m" not in c4b and "failing 6.6 N·m" not in c4b
    assert "roughly 1.5x to 2x" not in c4b and "roughly 1.3x to 2x" in c4b
    assert "pre-retrain policy" in c4b
    assert "knee 6.7 N·m" in c4b and "7.4 N·m carrying 0.5 kg" in c4b
    assert "3.5 N·m right / 4.1 N·m left" in c4b and "3.4 to 4.5 N·m carrying 0.5 kg" in c4b and "0.00" in c4b
    assert "repeat at 7.5 N·m" in c4b and "repeat at 4.6 N·m" in c4b

    plan = (REPO / "docs" / "plan.md").read_text()
    assert "3.4 to 4.4 N·m RMS" not in plan
    assert "3.5 N·m (right) to 4.1 N·m (left) RMS" in plan and "3.4 to 4.5 N·m RMS carrying 0.5 kg" in plan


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
    """tk1-power-bom-docs-16 / R6 CARBON-R5-4: inspect lowlevel.client, skills.check, and sysid.bench
    parsers dynamically so newly added subcommands cannot silently drift from docs/software.md or
    sysid/bench.py --help."""
    import argparse

    from lowlevel import client
    from skills import check
    from sysid import bench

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

    bench_parser = bench.build_parser()
    action_arg = next(action for action in bench_parser._actions if action.dest == "action")
    bench_doc = bench.__doc__ or ""
    bench_help = bench_parser.format_help()
    missing_bench_doc = sorted(cmd for cmd in action_arg.choices if f"bench {cmd}" not in bench_doc)
    missing_bench_help = sorted(cmd for cmd in action_arg.choices if f"bench {cmd}" not in bench_help)
    assert not missing_bench_doc, f"sysid/bench.py docstring omits actions: {missing_bench_doc}"
    assert not missing_bench_help, f"sysid/bench.py --help omits actions: {missing_bench_help}"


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


def _compute_harness_wire_requirements(
    trunk_segs: list[tuple[str, str, int, str]],
    other_runs: list[tuple[str, str, int, str]],
    power_leads: tuple[tuple[str, str, str, str], ...],
    bench_leads: tuple[tuple[str, str, str, str], ...],
    *,
    num_joints: int,
    buy_factor: float = 1.5,
) -> dict[str, float]:
    """Exhaustively classify EVERY harness row from tools.harness into exact metre requirements.

    Raises AssertionError on any unhandled row or wire gauge (no silent skips).
    """
    trunk_exact_m = sum(length for _, _, length, _ in trunk_segs) / 1000.0
    stubs_m = num_joints * 0.100
    trunk_with_margin = (trunk_exact_m + stubs_m) * buy_factor

    req: dict[str, float] = {
        "12 AWG tether each": 0.0,
        "12 AWG each": 0.0,
        "14 AWG each": trunk_with_margin,
        "16 AWG each": 0.0,
        "18 AWG each": 0.0,
        "20 AWG each": 0.0,
        "22 AWG pair": trunk_with_margin,
        "22 AWG red": 0.0,
        "22 AWG black": 0.0,
        "y_splitter_max_mm": 0.0,
        "dupont_100mm_count": 0.0,
        "can_hub_usb_mm": 0.0,
        # R5 NEON-R4-2: exhaustive servo-bus & USB cable / port-count tracking (zero silent skips)
        "servo_adapter_branches": 0.0,
        "servo_ext_count": 0.0,
        "servo_ext_max_mm": 0.0,
        "servo_neck_count": 0.0,
        "servo_neck_max_mm": 0.0,
        "servo_stock_150_count": 0.0,
        "servo_stock_150_max_mm": 0.0,
        "usb2_ext_count": 0.0,
        "usb2_ext_max_mm": 0.0,
        "usb3_realsense_mm": 0.0,
        "usb_imu_bridge_mm": 0.0,
        "usb_servo_adapter_mm": 0.0,
        "usb_phone_pd_mm": 0.0,
        "usb_stereo_included_count": 0.0,
        "usb_hub_upstream_count": 0.0,
    }

    for kind, run, length_mm, cable in other_runs:
        assert length_mm > 0, (kind, run, length_mm)
        if kind == "servo":
            if run.startswith("servo adapter to "):
                req["servo_adapter_branches"] += 1.0
            if "extended" in cable:
                req["servo_ext_count"] += 1.0
                req["servo_ext_max_mm"] = max(req["servo_ext_max_mm"], float(length_mm))
            elif "neck pan servo to the neck tilt servo" in run:
                req["servo_stock_150_count"] += 1.0
                req["servo_stock_150_max_mm"] = max(req["servo_stock_150_max_mm"], float(length_mm))
            elif "neck pan servo" in run:
                req["servo_neck_count"] += 1.0
                req["servo_neck_max_mm"] = max(req["servo_neck_max_mm"], float(length_mm))
            else:
                raise AssertionError(f"Unhandled other_runs servo row: {(kind, run, length_mm, cable)!r}")
        elif kind == "USB":
            if "wrist camera" in run:
                req["usb2_ext_count"] += 1.0
                req["usb2_ext_max_mm"] = max(req["usb2_ext_max_mm"], float(length_mm))
            elif "RealSense" in run:
                req["usb3_realsense_mm"] = max(req["usb3_realsense_mm"], float(length_mm))
            elif "stereo camera" in run and "camera's own lead" in cable:
                req["usb_stereo_included_count"] += 1.0
            elif "IMU bridge USB" in run:
                req["usb_imu_bridge_mm"] = max(req["usb_imu_bridge_mm"], float(length_mm))
            elif "CAN hub to the PC" in run:
                req["can_hub_usb_mm"] = max(req["can_hub_usb_mm"], float(length_mm))
            elif "servo adapter to the USB hub" in run:
                req["usb_servo_adapter_mm"] = max(req["usb_servo_adapter_mm"], float(length_mm))
            elif "USB hub to the PC" in run and "hub's own upstream lead" in cable:
                req["usb_hub_upstream_count"] += 1.0
            elif "phone to its USB-C PD module" in run:
                req["usb_phone_pd_mm"] = max(req["usb_phone_pd_mm"], float(length_mm))
            else:
                raise AssertionError(f"Unhandled other_runs USB row: {(kind, run, length_mm, cable)!r}")
        elif kind == "signal":
            if "22 AWG twisted pair" in cable:
                req["22 AWG pair"] += length_mm / 1000.0
            elif "Y-splitter" in cable:
                req["y_splitter_max_mm"] = max(req["y_splitter_max_mm"], float(length_mm))
            else:
                raise AssertionError(f"Unhandled other_runs signal row: {(kind, run, length_mm, cable)!r}")
        else:
            raise AssertionError(f"Unhandled other_runs kind {kind!r}: {(kind, run, length_mm, cable)!r}")

    for table_name, table in (("POWER_LEADS", power_leads), ("BENCH_LEADS", bench_leads)):
        for row in table:
            run, wire, length, ends = row
            if wire == "12 AWG":
                m = re.fullmatch(r"2 x (\d+)", length)
                assert m, f"{table_name}: unexpected 12 AWG length {length!r} on {run!r}"
                if "the tether" in run:
                    req["12 AWG tether each"] += float(m.group(1)) / 1000.0
                else:
                    req["12 AWG each"] += float(m.group(1)) / 1000.0
            elif wire in ("14 AWG", "16 AWG", "18 AWG", "20 AWG"):
                m = re.fullmatch(r"2 x (\d+)", length)
                assert m, f"{table_name}: unexpected {wire} length {length!r} on {run!r}"
                req[f"{wire} each"] += float(m.group(1)) / 1000.0
            elif wire == "22 AWG twisted pair":
                m = re.fullmatch(r"1 pair x (\d+)", length)
                assert m, f"{table_name}: unexpected 22 AWG pair length {length!r} on {run!r}"
                req["22 AWG pair"] += float(m.group(1)) / 1000.0
            elif wire == "22 AWG twisted pair and one 22 AWG":
                m = re.fullmatch(r"1 pair \+ 1 x (\d+)", length)
                assert m, f"{table_name}: unexpected mixed 22 AWG length {length!r} on {run!r}"
                mm = float(m.group(1)) / 1000.0
                req["22 AWG pair"] += mm
                req["22 AWG black"] += mm
            elif wire == "22 AWG":
                parts = [int(p.strip()) for p in length.split("x")]
                prod = 1
                for p in parts:
                    prod *= p
                total_m = prod / 1000.0
                if "stop trigger loop" in run:
                    req["22 AWG red"] += total_m
                else:
                    req["22 AWG red"] += total_m / 2.0
                    req["22 AWG black"] += total_m / 2.0
            elif wire == "servo lead":
                req["y_splitter_max_mm"] = max(req["y_splitter_max_mm"], float(int(length)))
            elif wire == "four DuPont leads":
                m = re.fullmatch(r"(\d+) x (\d+)", length)
                assert m and int(m.group(2)) == 100, f"{table_name}: unexpected DuPont length {length!r}"
                req["dupont_100mm_count"] += float(int(m.group(1)))
            elif wire == "USB-C to USB-A data cable":
                req["can_hub_usb_mm"] = max(req["can_hub_usb_mm"], float(int(length)))
            elif wire in ("resistor", "resistors and capacitors", "DuPont jumpers", "none", "its own USB lead"):
                assert length == "", f"{table_name}: expected empty length for {wire!r}, got {length!r}"
            else:
                raise AssertionError(f"{table_name}: unhandled wire kind {wire!r} in row {row!r}")
    return req


def _bom_wire_stock(items: dict[str, dict]) -> dict[str, float]:
    """Parse wire, servo-bus, and USB cable quantities bought across Orders 1-2."""
    from spec.robot import SERVO_JOINTS

    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

    def _qty(tok: str) -> float:
        low = tok.lower()
        return float(word_map[low] if low in word_map else int(low))

    wiring_name = items["wiring"]["name"]
    tether_name = items["tether"]["name"]
    torso_name = items["torso-wiring"]["name"]
    leads_name = items["leads"]["name"]
    bridge_name = items["bridge-bench"]["name"]
    phone_name = items["phone-power"]["name"]

    # R5 NEON-R4-4: require explicit "each" on 12 AWG tether wire (2 m red + 2 m black, not 2 m split)
    m_tether = re.search(r"(\d+)\s*m each of red and black 12 AWG", tether_name)
    m_12 = re.search(r"(\d+)\s*m each of red and black 12 AWG", wiring_name)
    m_14 = re.search(r"(\d+)\s*m each of red and black 14 AWG", wiring_name)
    m_16 = re.search(r"(\d+)\s*m each of red and black 16 AWG", wiring_name + " " + torso_name)
    m_18_20 = re.search(r"(\d+)\s*m each of red and black 18 AWG and 20 AWG", torso_name)
    m_22p = re.search(r"(\d+)\s*m of 22 AWG twisted pair", wiring_name)
    m_22s = re.search(r"(\d+)\s*m each of red and black 22 AWG", wiring_name)
    m_y = re.search(r"(\d+)\s*mm\s*\(at least (\d+)\s*mm\)\s*JR/Futaba", wiring_name)
    m_usb = re.search(r"([\d.]+)\s*m USB-C to USB-A data cable", wiring_name)
    assert m_tether and m_12 and m_14 and m_18_20 and m_22p and m_22s and m_y and m_usb

    # R5 NEON-R4-2: parse Order 2 `leads`, `servo`, `bridge-bench`, and `phone-power` cables + servo port count
    # Waveshare Bus Servo Adapter (A) has 2 parallel 3-pin Molex 5264 sockets and ships with 0 cables.
    # A 1-to-2 3-pin 5264 splitter (or 4-port passive hub) expands 2 ports to >= 3 usable branch sockets.
    servo_adapter_ports = 2.0
    if re.search(r"3-pin Molex 5264.*?(?:splitter|hub)", leads_name, re.I):
        servo_adapter_ports += 1.0  # minimum expansion (1-to-2 splitter: 2 - 1 + 2 = 3 ports; 4-port hub gives 4)

    m_servo_ext = re.search(r"(one|two|three|four|five|\d+)\s+([\d.]+)\s*m Feetech servo extension", leads_name, re.I)
    m_servo_neck = re.search(
        r"(one|two|three|four|five|a|\d+)\s+(\d+)\s*mm\s*\(at least (\d+)\s*mm\)\s*Feetech 3-pin Molex 5264",
        leads_name,
        re.I,
    )
    m_usb2_ext = re.search(r"(one|two|three|four|five|\d+)\s+([\d.]+)\s*m thin USB 2\.0 extension", leads_name, re.I)
    m_usb3 = re.search(r"([\d.]+)\s*m thin USB-C to A USB 3 cable", leads_name)
    m_usb_servo = re.search(r"([\d.]+)\s*m USB-C to USB-A data cable", leads_name)
    m_usb_imu = re.search(r"([\d.]+)\s*m USB-C to USB-A data cable", bridge_name)
    m_usb_phone = re.search(r"([\d.]+)\s*m right-angle USB-C cable", phone_name)

    servo_qty = len(SERVO_JOINTS) + int(items["servo"].get("spares", 0))
    # Each STS3215-C018 ships with one 150 mm F-F 3-pin 5264 cable
    neck_qty = 0.0
    neck_min_mm = 0.0
    if m_servo_neck:
        neck_qty = 1.0 if m_servo_neck.group(1).lower() == "a" else _qty(m_servo_neck.group(1))
        neck_min_mm = float(m_servo_neck.group(3))

    return {
        "12 AWG tether each": float(m_tether.group(1)),
        "12 AWG each": float(m_12.group(1)),
        "14 AWG each": float(m_14.group(1)),
        "16 AWG each": float(m_16.group(1)) if m_16 else 0.0,
        "18 AWG each": float(m_18_20.group(1)),
        "20 AWG each": float(m_18_20.group(1)),
        "22 AWG pair": float(m_22p.group(1)),
        "22 AWG red": float(m_22s.group(1)),
        "22 AWG black": float(m_22s.group(1)),
        "y_splitter_max_mm": float(m_y.group(2)),
        "dupont_100mm_count": 4.0 if "four 100 mm female-to-female DuPont leads" in torso_name else 0.0,
        "can_hub_usb_mm": float(m_usb.group(1)) * 1000.0,
        "servo_adapter_branches": servo_adapter_ports,
        "servo_ext_count": _qty(m_servo_ext.group(1)) if m_servo_ext else 0.0,
        "servo_ext_max_mm": float(m_servo_ext.group(2)) * 1000.0 if m_servo_ext else 0.0,
        "servo_neck_count": neck_qty,
        "servo_neck_max_mm": neck_min_mm,
        "servo_stock_150_count": float(servo_qty),
        "servo_stock_150_max_mm": 150.0,
        "usb2_ext_count": _qty(m_usb2_ext.group(1)) if m_usb2_ext else 0.0,
        "usb2_ext_max_mm": float(m_usb2_ext.group(2)) * 1000.0 if m_usb2_ext else 0.0,
        "usb3_realsense_mm": float(m_usb3.group(1)) * 1000.0 if m_usb3 else 0.0,
        "usb_imu_bridge_mm": float(m_usb_imu.group(1)) * 1000.0 if m_usb_imu else 0.0,
        "usb_servo_adapter_mm": float(m_usb_servo.group(1)) * 1000.0 if m_usb_servo else 0.0,
        "usb_phone_pd_mm": float(m_usb_phone.group(1)) * 1000.0 if m_usb_phone else 0.0,
        "usb_stereo_included_count": 1.0 if "stereo" in items else 0.0,
        "usb_hub_upstream_count": 1.0 if "usb-hub" in items else 0.0,
    }


def _assert_bom_covers_harness(req: dict[str, float], bought: dict[str, float]) -> None:
    for key, needed in req.items():
        have = bought[key]
        assert have >= needed, f"{key}: bought {have:.3f} < required {needed:.3f}"


def test_order_1_wiring_lengths_cover_harness_cut_list() -> None:
    """tk1-power-bom-docs-16 / NEON-4 / R4 OPUS-2: compute exact wire totals directly from
    tools.harness (5.225 m exact trunk total, not rounded 5.2 m), exhaustively account for EVERY
    row across all four harness tables with zero silent skips, and quantitatively verify 12, 14,
    16, 18, 20, and 22 AWG (pair + per-colour red/black) quantities against bom/items.yaml."""
    from spec.robot import JOINTS
    from tools import harness

    rears = harness.actuator_rears()
    trunk_segs = harness.trunk_segments(rears)
    other = harness.other_runs(rears)

    # Verify exact trunk sum (5325 mm with CAN_HUB anchor on RA/RL first hops; R11 deep-w3 M3)
    exact_trunk_mm = sum(length for _, _, length, _ in trunk_segs)
    assert exact_trunk_mm == 5325, f"expected 5325 mm exact trunk total, got {exact_trunk_mm} mm"

    # Verify committed docs/harness.md has the exact same row count across all 4 tables (0 unparsed rows)
    harness_md_rows = [
        line
        for line in HARNESS.read_text().splitlines()
        if line.startswith("|")
        and not line.startswith("|---")
        and not line.startswith("| Limb |")
        and not line.startswith("| Kind |")
        and not line.startswith("| Run |")
    ]
    expected_rows = len(trunk_segs) + len(other) + len(harness.POWER_LEADS) + len(harness.BENCH_LEADS)
    assert len(harness_md_rows) == expected_rows, (
        f"docs/harness.md row count {len(harness_md_rows)} != tools.harness total {expected_rows}"
    )

    req = _compute_harness_wire_requirements(
        trunk_segs, other, harness.POWER_LEADS, harness.BENCH_LEADS, num_joints=len(JOINTS), buy_factor=1.5
    )
    # Sanity-check exact quantitative requirements (including 18 AWG, 20 AWG, RS03 bench adapter, C1 branch-load lead, and servo bus)
    assert abs(req["14 AWG each"] - ((5.325 + 2.2) * 1.5 + 2.05)) < 1e-6
    assert abs(req["18 AWG each"] - 0.85) < 1e-6
    assert abs(req["20 AWG each"] - 0.95) < 1e-6
    assert abs(req["22 AWG pair"] - ((5.325 + 2.2) * 1.5 + 3.075)) < 1e-6
    assert abs(req["22 AWG red"] - 4.90) < 1e-6
    assert abs(req["22 AWG black"] - 2.40) < 1e-6
    assert req["servo_adapter_branches"] == 3.0
    assert req["servo_neck_max_mm"] == 225.0 and req["servo_stock_150_max_mm"] == 150.0

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    bought = _bom_wire_stock(items)
    _assert_bom_covers_harness(req, bought)

    # R5 NEON-R4-2: docs/build.md Section 7 must document the 3-branch servo bus splitter & 300 mm neck cable
    sec7 = " ".join(_section(7).split())
    assert "5264" in sec7 and ("splitter" in sec7 or "hub" in sec7) and "300 mm" in sec7


def test_wire_budget_guard_rejects_unhandled_or_short_gauges() -> None:
    """R4 OPUS-2 negative test: injecting an un-BOM'd 16 AWG lead or an unknown wire kind must fail."""
    import pytest

    from tools import harness

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    bought = _bom_wire_stock(items)

    # 1) Injecting a 16 AWG lead into POWER_LEADS must fail the quantitative stock check
    extra_16 = (*harness.POWER_LEADS, ("synthetic test lead", "16 AWG", "2 x 300", "test"))
    req_16 = _compute_harness_wire_requirements([], [], extra_16, (), num_joints=0)
    assert abs(req_16["16 AWG each"] - 0.30) < 1e-6
    with pytest.raises(AssertionError, match="16 AWG each"):
        _assert_bom_covers_harness(req_16, bought)

    # 2) Injecting excess 18 AWG or 20 AWG leads into POWER_LEADS must fail Order 2 torso-wiring stock
    extra_18 = (*harness.POWER_LEADS, ("synthetic 18 AWG", "18 AWG", "2 x 2000", "test"))
    req_18 = _compute_harness_wire_requirements([], [], extra_18, (), num_joints=0)
    with pytest.raises(AssertionError, match="18 AWG each"):
        _assert_bom_covers_harness(req_18, bought)

    extra_20 = (*harness.POWER_LEADS, ("synthetic 20 AWG", "20 AWG", "2 x 2000", "test"))
    req_20 = _compute_harness_wire_requirements([], [], extra_20, (), num_joints=0)
    with pytest.raises(AssertionError, match="20 AWG each"):
        _assert_bom_covers_harness(req_20, bought)

    # 3) Injecting an unrecognised wire kind must raise immediately via the else: branch (never skipped)
    extra_unknown = (*harness.POWER_LEADS, ("synthetic unknown", "19 AWG", "2 x 100", "test"))
    with pytest.raises(AssertionError, match="unhandled wire kind '19 AWG'"):
        _compute_harness_wire_requirements([], [], extra_unknown, (), num_joints=0)

    # 4) R5 NEON-R4-2 negative tests: removing the 3-pin 5264 splitter (leaving 2 adapter ports for 3 runs),
    #    omitting the >= 225 mm neck-pan cable, or adding an un-BOM'd USB/servo run must each fail —
    #    including end-to-end through _bom_wire_stock() parsing of bom/items.yaml.
    rears = harness.actuator_rears()
    other = harness.other_runs(rears)
    req_real = _compute_harness_wire_requirements([], other, (), (), num_joints=0)
    old_leads_items = {
        **items,
        "leads": {
            **items["leads"],
            "name": (
                "Arm and head leads: two 1.5 m Feetech servo extensions, two 1.5 m thin USB 2.0 extensions, "
                "a 1 m thin USB-C to A USB 3 cable, a 0.3 m USB-C to USB-A data cable"
            ),
        },
    }
    old_stock = _bom_wire_stock(old_leads_items)
    assert old_stock["servo_adapter_branches"] == 2.0 and old_stock["servo_neck_max_mm"] == 0.0
    with pytest.raises(AssertionError, match="servo_adapter_branches"):
        _assert_bom_covers_harness(req_real, old_stock)
    short_neck = {**bought, "servo_neck_max_mm": 150.0}
    with pytest.raises(AssertionError, match="servo_neck_max_mm"):
        _assert_bom_covers_harness(req_real, short_neck)
    extra_usb = (*other, ("USB", "synthetic mystery sensor to PC", 400, "mystery cable"))
    with pytest.raises(AssertionError, match="Unhandled other_runs USB row"):
        _compute_harness_wire_requirements([], extra_usb, (), (), num_joints=0)


def test_deep_w3_wiring_harness_bom_safety_and_anchor_invariants() -> None:
    """R11 deep-w3 verified hardware/wiring/harness/BOM invariants:
    - C1: XT90-S female panel socket on T06 + XT90 male loop key; breaks + only, - bypasses socket.
    - M2/m9: explicit connector genders (XT60-F on BAT, XT30U-F on branches, upstream XT30(2+2)-F /
      downstream XT30(2+2)-M on inline disconnects, XT30-F/XT30-M on C4 tap, 4 XT60-F, 8-9 GH1.25).
    - M3/m3: USB_HUB anchor for wrist cams, CAN_HUB anchor for limb first hops, PD_MODULE for phone PD,
      and adequate POWER_LEADS lengths for Class T fuse lead (350 mm) and 24 V lead (250 mm).
    - M6/M7/M8/m1/m2: 18 AWG >=5 A mini PC barrel pigtail, de-pin/insulate unused +5 V on ch-5 Y-splitter
      IMU-bridge leg, pre-wired 2.54 mm pigtails / screw plugs for CAN hub, ST2210005070XX 70 mm XLPE
      leads + 22 AWG ferrules + Kapton sleeving, 12 AWG ferrules in Class T LFT300601C box lugs."""
    from tools import harness

    items = {item["key"]: item for item in yaml.safe_load(ITEMS.read_text())["items"]}
    harness_md = HARNESS.read_text()
    svg = WIRING_SVG.read_text()

    # C1: XT90-S female socket / male loop key / breaks + only / - bypasses socket
    pw_name = items["power-wiring"]["name"]
    assert "XT90-S female" in pw_name and "XT90 male loop key" in pw_name and "breaks + only" in pw_name
    for table in (harness.POWER_LEADS, harness.BENCH_LEADS):
        fuse_row = next(r for r in table if r[0].startswith("fuse lead:"))
        bat_row = next(r for r in table if "BAT input" in r[0])
        assert "XT90-S female" in fuse_row[3] and "bypasses" in fuse_row[3].lower()
        assert "XT60-F" in bat_row[3] and "XT60PW-M" in bat_row[3]
    assert "+ only" in svg

    # M2 + m9: connector genders & counts
    assert "XT30(2+2)-F" in harness.WAIST_PLUG and "XT30(2+2)-M" in harness.WAIST_PLUG
    assert "upstream" in harness_md.lower() and "downstream" in harness_md.lower()
    bench_act = next(r for r in harness.BENCH_LEADS if "one branch output to the actuator" in r[0])
    assert "XT30U-F" in bench_act[3]
    c4_tap = next(r for r in harness.BENCH_LEADS if r[0].startswith("C4,"))
    assert "XT30-F" in c4_tap[3] and "XT30-M" in c4_tap[3]
    assert "4 XT60-F" in items["wiring"]["name"]

    # M3 + m3: CAD anchor accuracy
    rears = harness.actuator_rears()
    other = harness.other_runs(rears)
    rw_cam = next(length for kind, run, length, _ in other if run == "right wrist camera to the USB hub")
    lw_cam = next(length for kind, run, length, _ in other if run == "left wrist camera to the USB hub")
    phone_pd = next(length for kind, run, length, _ in other if "phone to its USB-C PD module" in run)
    assert rw_cam == harness.hand_run("right", rears, start=harness.USB_HUB) and rw_cam >= 1300
    assert lw_cam == harness.hand_run("left", rears, start=harness.USB_HUB) and lw_cam <= 1500
    assert phone_pd == harness.cut_length(harness.PD_MODULE, harness.phone_port()) + 150 and phone_pd >= 650
    trunk = harness.trunk_segments(rears)
    ra_first = next(length for limb, _, length, _ in trunk if limb == "RA")
    rl_first = next(length for limb, _, length, _ in trunk if limb == "RL")
    assert ra_first >= 300 and rl_first >= 225

    # M6: 18 AWG (>= 5 A) mini PC barrel pigtail
    assert "18 AWG" in items["torso-wiring"]["name"] and "5 A" in items["torso-wiring"]["name"]
    pc_row = next(r for r in harness.POWER_LEADS if "mini PC's barrel jack" in r[0])
    assert "18 AWG" in pc_row[3] and "5 A" in pc_row[3]

    # M7: de-pin / insulate unused +5 V on ch-5 Y-splitter IMU-bridge leg
    ch5_run = next(cable for _, run, _, cable in other if "RC receiver channel 5 to the IMU bridge" in run)
    assert "+5 V" in ch5_run and ("de-pin" in ch5_run.lower() or "heat-shrink" in ch5_run.lower())
    assert "+5 V" in items["wiring"]["notes"]

    # M8: CAN hub 2.54 mm plugs need no separate 2.54 mm crimper
    assert "pre-wired 2.54 mm" in items["wiring"]["name"]

    # m1 + m2: ST-22 70 mm XLPE leads + 22 AWG ferrules + Class T 12 AWG ferrules
    cutoff1_row = next(r for r in harness.POWER_LEADS if "dump resistor cutoff 1" in r[0])
    assert "solder tags" not in cutoff1_row[3].lower() and "70 mm" in cutoff1_row[3]
    for table in (harness.POWER_LEADS, harness.BENCH_LEADS):
        stop_row = next(r for r in table if r[0].startswith("stop trigger loop:"))
        assert stop_row[2].startswith("4 x "), stop_row
        assert "ferrules" in stop_row[3].lower() and "70 mm" in stop_row[3]
    pack_fuse_row = next(r for r in harness.POWER_LEADS if r[0].startswith("fuse lead:"))
    assert "ferrules" in pack_fuse_row[3].lower() and pack_fuse_row[2] == "2 x 350"



