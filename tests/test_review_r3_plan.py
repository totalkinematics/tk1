"""Fixes from Fable round 3, batch C: the build plan, the BOM and the docs (reports/fable-r3)."""

from __future__ import annotations

import csv
import math
import re

import pytest
import yaml

from lowlevel.hardware import ImuSample
from lowlevel.safety import Limits
from spec.actuators import ACTUATORS
from tools import bom

BUILD = bom.REPO / "docs" / "build.md"
PLAN = bom.REPO / "docs" / "plan.md"
needs_cad_out = pytest.mark.skipif(not bom.COMPONENTS_CSV.exists(), reason="run cad.export --files first")


def _items() -> dict[str, dict]:
    return {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}


def _rows() -> dict[str, str]:
    """build.md's commissioning rows by step name."""
    return {line.split("|")[1].strip(): line for line in BUILD.read_text().splitlines() if line.startswith("| C")}


def _section(title: str) -> str:
    text = BUILD.read_text()
    start = text.index(title)
    return text[start : text.index("\n## ", start + 1)]


# --- R3-BP-1: the placement table names every seller order 1 buys from


@needs_cad_out
def test_the_placement_table_names_every_order_one_seller() -> None:
    placing = BUILD.read_text().split("### Placing order 1")[1].split("Arrival checks")[0]
    sellers = sorted(bom.carts(bom.build(), 1))
    missing = [name for name in sellers if name not in placing]
    assert not missing, f"docs/build.md's placement table has no row for {missing}"
    assert f"Order 1 is {len(sellers)} carts" in placing
    generated = bom.BOM_MD.read_text().split("### Order 1 carts")[1].split("\n## ")[0]
    assert all(f"| {name} |" in generated for name in sellers)


def test_the_precharge_resistor_rides_with_the_fuses() -> None:
    """The board will not power on without it, and it came alone from Poland on a cart nobody was told to place."""
    items = _items()
    assert items["precharge"]["vendor"] == items["fuses-58v"]["vendor"] == "DigiKey"


# --- R3-BP-2, R3-PW-7: the stop chain's parts are named


def test_the_timer_relay_and_the_fuse_holders_are_named_parts() -> None:
    items = _items()
    relay = items["stop-delay-relay"]
    assert "FRM01" in relay["name"] and "function 10" in relay["name"] and relay["url"]
    assert "0.1 to 10 s" not in relay["name"], "0.3 s is 2% of a 10 s trimmer's travel"
    for key in ("tether", "dump-fuse", "servo-feed"):
        # The 0FHM0002ZXJ holder is a 32 V DC part: the 58 V fuse in it breaks the arc (review 2026-12-01, TKP-2).
        assert "0FHM0002ZXJ" in items[key]["name"] and "rated 32 V DC" in items[key]["name"], key
    assert "MAHC0001ZXJ" in items["power-wiring"]["name"] and "32 V" in items["power-wiring"]["notes"]


def test_c1_proves_the_timer_relays_mode_and_measures_its_delay() -> None:
    row = _rows()["C1"]
    assert "function 10" in row and "one-shot" in row and "0.25 to 0.45 s" in row
    assert Limits().stop_cut_timeout > 0.45, "the measured delay must stay under the wiring_fault cross-check"
    wiring = _section("## 7. Wiring")
    assert "FRM01" in wiring and "function 10" in wiring


def test_the_wiring_kit_has_connectors_for_the_harness_it_builds() -> None:
    name = _items()["wiring"]["name"]
    pairs = {kind: int(count) for count, kind in re.findall(r"(\d+) (XT30\(2\+2\)|XT30) pairs", name)}
    assert pairs["XT30(2+2)"] >= 36 + 4 and pairs["XT30"] >= 10 + 2, pairs
    assert "CAN LINK" in name


# --- R3-BP-3: consumables and hand tools


def test_every_consumable_and_tool_build_md_asks_for_is_bought() -> None:
    items = _items()
    bought = " ".join(item["name"] + " " + item.get("notes", "") for item in items.values()).lower()
    text = BUILD.read_text().lower()
    for thing in ("loctite 243", "thermal paste", "paint pen", "contact cement", "felt", "thermocouple", "dial indicator"):
        assert thing in text, f"build.md no longer mentions {thing}: drop it from this test"
        assert thing in bought, f"build.md asks for {thing}; no BOM line buys it"
    for thing in ("soldering iron", "wire strippers", "tap wrench", "5.5 mm drill", "file", "usb stick"):
        assert thing in bought, thing
    assert items["consumables"]["order"] == items["hand-tools"]["order"] == 1


# --- R3-BP-4, R3-PW-4: C1 fits the bench supply, and one fuse plan


def test_c1_asks_nothing_the_bench_supply_cannot_do() -> None:
    row = _rows()["C1"]
    assert "past its overvoltage limit" not in row, "the LRS-600-48 trims to 52.8 V; the actuator's limit is 60 V"
    assert "unproven" in row and "52.8 V" in row
    assert "20 A MINI" in row and "60 s pass" in row and "120 s" not in row and "fit a new" in row
    assert "48.0 V on the meter" in row
    assert "the clamp test's forced dump does" not in row


def test_enough_dump_fuses_are_bought_and_the_two_files_count_the_same_drops() -> None:
    fuse = _items()["dump-fuse"]
    assert "ten" in fuse["name"] and "10 bar drops" not in fuse["notes"] and "two bar drops" in fuse["notes"]
    assert "Run the drop twice" in _rows()["C4"]
    assert "three MINI" in _items()["fuses-58v"]["name"]


# --- R3-BP-5, R3-AC-8: the early RS03 counts before order 4


def test_the_spare_rs03_is_tested_in_order_one_and_gates_order_four() -> None:
    text = BUILD.read_text()
    assert "as soon as order 4 arrives" not in text
    assert "C4 on the RS02 and the RS03 before day 30" in text
    gates = _section("## 9. Gates")
    bench, top = gates.split("- **Top-half gate")[0], gates.split("- **Top-half gate")[1].split("- **Legs gate")[0]
    assert "for the RS02 and\n  for the RS03" in bench or "for the RS02 and for the RS03" in bench
    assert "powered and unpowered" in bench
    assert "RS03" in top and "C4b" in top and top.rstrip().endswith("Then place order 4.")
    assert "legs' spare RS03" in next(line for line in PLAN.read_text().splitlines() if line.startswith("| 1. Bench"))


# --- R3-BP-6: the landed total is computed, not quoted from a study


@needs_cad_out
def test_tools_bom_computes_the_landed_total_from_stated_estimates() -> None:
    data = yaml.safe_load(bom.ITEMS.read_text())
    lines = bom.build()
    planned = bom.planned_cost(lines, data)
    assert planned.sticker == pytest.approx(sum(line.total for line in lines if line.order in bom.PLANNED_ORDERS))
    assert planned.landed > planned.sticker and planned.duty > 0 and planned.shipping > 0
    assert planned.tax == pytest.approx(planned.landed * data["landed"]["sales_tax"])
    assert planned.budget == pytest.approx((planned.landed + planned.tax) * 1.15)
    rcdrone = bom.cost([line for line in lines if line.vendor == "RCDrone"], data, 1)
    assert rcdrone.duty == pytest.approx(rcdrone.sticker * 0.415) and rcdrone.shipping == 25
    text = bom.BOM_MD.read_text()
    assert "are estimates" in text and f"${planned.budget:,.0f}" in text and f"${planned.landed:,.0f}" in text


@needs_cad_out
def test_every_seller_has_stated_landed_rates_or_takes_the_default() -> None:
    data = yaml.safe_load(bom.ITEMS.read_text())
    used = {line.vendor for line in bom.build()}
    unknown = sorted(set(data["landed"]["sellers"]) - used)
    assert not unknown, f"bom/items.yaml gives landed rates for sellers no line buys from: {unknown}"
    for name in ("RCDrone", "JLCCNC"):
        assert bom.seller(name, data).duty > 0.4, name


@needs_cad_out
def test_the_bom_main_prints_the_landed_total(capsys, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bom, "BOM_CSV", tmp_path / "bom.csv")
    monkeypatch.setattr(bom, "BOM_MD", tmp_path / "bom.md")
    assert bom.main() == 0
    out = capsys.readouterr().out
    assert "landed" in out and "sales tax 7%" in out and "estimates" in out


# --- R3-BP-10: a fastener is bought with the part it holds


@pytest.mark.cad
def test_fasteners_are_bought_in_the_order_of_the_part_they_hold() -> None:
    from cad import assembly

    for fastener in assembly.everything().fasteners:
        named = [bom.part_order(part_id) for part_id in re.findall(r"\b[A-Z]\d\d\b", fastener.use)]
        if named and "one at a time" not in fastener.use:
            assert fastener.order == max(named), (fastener.use, fastener.order, named)


@needs_cad_out
def test_p02s_nuts_and_the_bench_rings_screws_come_with_their_parts() -> None:
    with bom.FASTENERS_CSV.open() as handle:
        rows = list(csv.DictReader(handle))

    def orders(use: str) -> list[int]:
        return [n for row in rows if use in row["used_for"] for n in (1, 2, 3, 4) if int(row[f"order_{n}"])]

    nuts = [row for row in rows if row["fastener"].startswith("PEM S-M4-0")]
    assert [sum(int(row[f"order_{n}"]) for row in nuts) for n in (1, 2, 3, 4)] == [4, 2, 4, 4], (
        "P02 is an order-4 part; order 2's two are P04's, for the pack fuse rail"
    )
    assert 4 in orders("T01 tabs into P02's clinch nuts") and 4 in orders("P02 to both hip yaw housings")
    for ring in ("X07", "X08", "X10", "X12"):
        assert bom.part_order(ring) == 2, ring
    sizes = bom.fastener_sizes()
    lines = {line.order: line for line in bom.build() if line.name.startswith("Screws, dowels")}
    assert {order: line.qty for order, line in lines.items()} == {order: n for order, n in sizes.items() if n}


# --- R3-BP-9, R3-BP-13 to R3-BP-16: text


def test_the_mains_fuse_is_not_said_to_end_a_12_a_draw() -> None:
    text = BUILD.read_text()
    assert "so the fuse is what ends it" not in text
    assert "480 W" in text and "C20" in text


def test_sendcutsend_settings_are_settled_before_paying() -> None:
    section = _section("## 3. Getting the custom parts made")
    assert "0.134 in" in section and "3.94 mm" in section and "stay on the drill press, S01's four and S02's four" in section


def test_c3_checks_an_unpowered_move_with_a_method_that_can_read_it() -> None:
    row = _rows()["C3"]
    assert "pull the key, turn the output a further 120 degrees" in row and "30 degree turn" in row
    assert "tape a pointer" not in row and "gauge bar" in row and "within 5 degrees" in row
    assert "steel rule" not in row, "R4-BP-12: an undrilled rule cannot be screwed across two output holes"
    smallest_alias = min(360.0 / a.gear_ratio for a in ACTUATORS.values())
    assert smallest_alias > 4 * 5, "the pass band must stay far inside one motor turn at the output"
    assert "RS00 and the EL05" in row and "sysid.fit" in row


def test_stale_text_is_gone() -> None:
    text = BUILD.read_text()
    fixtures = (bom.REPO / "docs" / "fixtures.md").read_text()
    assert "its two eye bolts" not in text and "two M8 eye bolts" not in fixtures
    assert "With the robot hanging in the harness and the arm hanging free" not in text
    assert "about a dozen carts" not in text and "HFS8-4040-<length>-HPW" not in text
    assert "HOTA D6 Pro class" not in bom.ITEMS.read_text()


@needs_cad_out
def test_the_bom_prints_the_columns_cut_length() -> None:
    with bom.PARTS_CSV.open() as handle:
        notes = {row["id"]: row["notes"] for row in csv.DictReader(handle)}
    length = re.search(r"Column cut to (\d+) mm", notes["S01"]).group(1)
    names = [line.name for line in bom.build()]
    assert any(f"HFS8-4040-{length}-HPW" in name for name in names)
    assert not any("<length>" in name for name in names)


# --- R3-AC-1: the legs gate rests, and an RS06 is tested before order 4


def test_the_legs_gate_rests_between_laps() -> None:
    """The rest was 30 s by the clock (R3-AC-1); since Fable R4 R4-AC-1 it is as long as the overload allowance in
    `status` asks, which tests/test_review_r4_order2.py holds to lowlevel/safety.py."""
    legs = _section("## 9. Gates").split("- **Legs gate")[1]
    assert "Between laps it stands" in legs and "`overload`" in legs
    assert "standing between laps" in next(line for line in PLAN.read_text().splitlines() if line.startswith("| 3. Legs"))


@needs_cad_out
def test_one_rs06_and_its_plates_come_before_the_legs() -> None:
    lines = bom.build()
    early = [line for line in lines if "RS06" in line.name and line.category == "actuators" and line.order == 2]
    legs = [line for line in lines if "RS06" in line.name and line.category == "actuators" and line.order == 4]
    assert [line.qty for line in early] == [1] and [line.qty for line in legs] == [1]
    assert _items()["thermal-plates"]["order"] == 2
    row = _rows()["C4b"]
    assert "L08" in row and "L03" in row and "--seconds 1800" in row
    for model, torque in re.findall(r"(knee|ankle pitch) ([\d.]+) N·m", row):
        actuator = ACTUATORS["RS03" if model == "knee" else "RS06"]
        assert float(torque) < actuator.stall_torque, "a 30-minute hold must sit under the standstill rating"


# --- R3-AC-4, R3-AC-5: proof-load, and a fixture that does not tip


@pytest.mark.cad
def test_the_proof_load_lever_bolts_to_the_rs03_output_and_stays_elastic() -> None:
    from cad import bench
    from spec.actuators import RS02, RS03

    lever = next(part for part in bench.build().parts if part.id == "X14")
    box = lever.solid.BoundingBox()
    assert sorted(round(v, 2) for v in (box.xlen, box.ylen, box.zlen)) == [bench.PLATE, bench.LEVER[0], bench.LEVER[1]]
    blank = bench.LEVER[0] * bench.LEVER[1] * bench.PLATE
    holes = len(RS03.geometry.output_bolts.points()) + len(RS02.geometry.output_bolts.points()) + 1
    assert blank - lever.solid.Volume() > holes * 60.0, "both outputs' holes and the hook hole are cut"
    modulus = bench.LEVER[0] * bench.PLATE**2 / 6.0
    assert 40.0e3 / modulus < 240.0 / 2.0, "40 N.m across the axis stays under half of 6061-T6's yield"
    assert bom.part_order("X14") == 1
    assert any(f.use == "X14 through X15 to the RS03 output" for f in bench.build().fasteners)
    assert 8.15 * 9.81 * bench.LEVER_ARM / 1000.0 == pytest.approx(20.0, abs=0.05)


def test_c4a_proof_loads_the_rs03_across_its_axis() -> None:
    row = _rows()["C4a"]
    assert "X14" in row and "8.15 kg" in row and "--seconds 1800" in row and "free play" in row
    assert "--loaded" in row and "no torque about the axis" in row, "CX-BSY-1: the load bends the bearing only"


def test_section_5_screws_the_fixture_down_and_gives_each_models_weight() -> None:
    section = _section("## 5. Bench fixture")
    assert "Screw both feet X03" in section and "foam block" in section and "200 mm from the axis" in section
    for model, mass in re.findall(r"\| (RS0\d) \| [\d.]+ N·m \| ([\d.]+) kg \|", section):
        assert float(mass) == pytest.approx(ACTUATORS[model].stall_torque / (9.81 * 0.2), abs=0.01), model
    assert len(re.findall(r"\| RS0\d \| [\d.]+ N·m \|", section)) == 4


def test_the_quote_email_asks_for_every_model_before_order_two() -> None:
    text = BUILD.read_text()
    assert "Before order 4, check that seven RS03s can ship at once, and email RobStride" not in text
    assert "before\norder 2" in text or "before order 2 buys" in text
    assert "all five models" in text and "all five models" in PLAN.read_text()


# --- R3-PW-3, R3-PW-5, R3-PW-8, R3-PW-9, R3-SN-8


def test_the_pack_alarms_sit_under_the_supervisors_trip() -> None:
    limits = Limits()
    alarm = float(re.search(r"set to ([\d.]+) V per cell", _items()["pack-alarms"]["name"]).group(1))
    assert alarm < limits.battery_trip / 12.0, "an alarm above the trip sounds on every run of healthy packs"
    rules = _section("## 11. Battery rules")
    assert f"{alarm} V per cell" in rules and "do not pull the key first" in rules


def test_the_frozen_daemon_check_allows_for_the_watchdog_itself() -> None:
    rows = _rows()
    for step in ("C7", "C9"):
        assert "0.15 s" in rows[step] and "within 0.1 s of" not in rows[step], step
    assert Limits().actuator_watchdog < 0.15
    assert "reset mode" in rows["C7"]


@pytest.mark.cad
def test_hand_leads_follow_the_arm_and_every_cable_bought_reaches() -> None:
    from tools import harness

    rears = harness.actuator_rears()
    runs = {name: length for _, name, length, _ in harness.other_runs(rears)}
    trunks = harness.trunk_segments(rears)
    for side, code in (("left", "LA"), ("right", "RA")):
        along = sum(length for limb, name, length, _ in trunks if limb == code and not name.startswith("power board"))
        for run in (f"servo adapter to the {side} gripper servo", f"{side} wrist camera to the USB hub"):
            assert runs[run] > along + harness.HAND_SWEEP, (run, runs[run], along)
            assert runs[run] <= 1500, "the leads line buys 1.5 m extensions"
    items = _items()
    assert "two 1.5 m Feetech servo extensions, two 1.5 m thin USB 2.0 extensions" in items["leads"]["name"]
    assert "1 m thin USB-C to A USB 3 cable" in items["leads"]["name"] and runs["RealSense D435i to the PC"] < 1000
    phone = runs["phone to its USB-C PD module on the compute tray"]
    assert 300 < phone < 1000 and "1 m right-angle USB-C cable" in items["phone-power"]["name"]


def test_harness_md_lists_the_power_leads_and_the_bench_hookup() -> None:
    text = (bom.REPO / "docs" / "harness.md").read_text()
    assert "## Power and stop leads" in text and "## Bench hookup (order 1, C1 to C4)" in text
    for lead in ("PRE/DIS_R", "CAN LINK", "e-stop terminal", "phone's USB-C PD module", "the tether"):
        assert lead in text, lead


def test_the_phone_charger_is_on_the_pc_rail_with_its_own_fuse() -> None:
    from tools import wiring

    svg = wiring.OUT.read_text()
    assert "USB-C PD module, 20 W" in svg and "3 A fuse" in svg and "never the servo bus" in svg
    item = _items()["phone-power"]
    assert "20 W" in item["name"] and "3 A fuse" in item["name"] and "24 V to 12 V converter" in item["notes"]
    assert "24 V to 12 V converter's output" in BUILD.read_text()


def test_every_powered_order_two_item_is_in_the_wiring_diagram() -> None:
    """The PW6 decision's test: nothing that draws power is left off the diagram to be wired to the nearest rail."""
    from tools import wiring

    svg = wiring.OUT.read_text()
    for drawn in ("servo converter", "24 V to 12 V converter", "USB-C PD module", "7-port USB hub", "mini PC", "RC stop relay"):
        assert drawn in svg, drawn


# --- R3-SN-3, R3-SN-6, R3-SN-9, R3-SN-10, R3-SN-11, R3-SN-14, R3-SW-3, R3-SN-1, R3-BP-11


def test_gravity_leans_the_way_the_body_does() -> None:
    """The signs C6a and C9a ask the builder to read: x ahead, y to the left, z up."""
    tip = math.radians(10.0)
    forward = ImuSample(0.0, (math.cos(tip / 2), 0.0, math.sin(tip / 2), 0.0), (0.0, 0.0, 0.0))
    left = ImuSample(0.0, (math.cos(tip / 2), -math.sin(tip / 2), 0.0, 0.0), (0.0, 0.0, 0.0))
    assert forward.gravity[0] == pytest.approx(0.17, abs=0.005) and forward.gravity[1] == pytest.approx(0.0)
    assert left.gravity[1] == pytest.approx(0.17, abs=0.005) and left.gravity[0] == pytest.approx(0.0)
    rows = _rows()
    for step in ("C6a", "C9a"):
        assert "`gravity[0]`" in rows[step] and "+0.17" in rows[step] and "`gravity[1]`" in rows[step], step
        assert "`gyro[1]`" in rows[step] and "positive" in rows[step], step


def test_c6a_heats_each_cutoff_alone() -> None:
    row = _rows()["C6a"]
    assert "cutoff 1 alone" in row and "cutoff 2 alone" in row and "`wiring_fault` null" in row


def test_c7a_ties_the_camera_to_the_hand_before_the_first_pick() -> None:
    row = _rows()["C7a"]
    assert "rs-enumerate-devices" in row and "`depth_left`" in row and "Neck zero" in row
    assert row.count("within 10 mm") == 2, "locate and the jaw tip each have a 10 mm number"
    assert list(_rows()).index("C7a") < list(_rows()).index("C8")


def test_c7b_measures_the_el05_torque_scale() -> None:
    row = _rows()["C7b"]
    assert "1.30 N·m" in row and "5.5" in row
    assert 0.5 * 9.81 * 0.265 == pytest.approx(1.30, abs=0.005)


def test_the_bench_ground_rule_is_written() -> None:
    wiring = _section("## 7. Wiring")
    assert "leave the CAN hub's GND pins open" in wiring and "On the bench" in wiring and "isolated" in wiring
    assert "GND pin wired" in _rows()["C1"]


def test_c3b_prep_is_in_the_bom_line() -> None:
    line = _items()["bridge-bench"]
    assert "1 kohm and 2 kohm" in line["name"] and "solder" in line["notes"]


def test_the_n100_check_is_the_timing_check_tool() -> None:
    """R4-BP-2: build.md walked forward at 0.2 m/s for 600 s by hand; the supervisor stops that walk at about 180 s.
    The check is tools.timing_check, run from the service unit, which turns in place."""
    text = BUILD.read_text()
    checks = text.split("Arrival checks")[1].split("## 3.")[0]
    assert "python -m tools.timing_check" in checks and "sudo systemctl start tk1-timing" in checks
    assert "walk --forward" not in _section("## 2. Orders"), "no forward walk anywhere in section 2"
    assert "systemd-run" not in checks and "loop_overloaded` false" not in checks
    # Round 3's vcan half of the check was a gate and was dropped (R3-SW-3). R4-SW-2 added a python-can cost line on
    # vcan0 that gates nothing: vcan may appear only as that line's setup command and the sentence saying so.
    vcan = [line.strip() for line in checks.splitlines() if "vcan" in line]
    setup = [line for line in vcan if line.endswith("# for the CAN cost line only")]
    said = [line for line in vcan if "the CAN cost line gates nothing" in line]
    assert setup and said and len(setup) + len(said) == len(vcan), f"vcan in section 2 only as the cost line: {vcan}"
    assert "ps -eLo tid,cls,rtprio,psr,comm" in checks and "thermal_zone" in checks and "85000" in checks
    software = (bom.REPO / "docs" / "software.md").read_text()
    block = software.split("```sh\nsudo cp config/tk1-timing.service")[1].split("```")[0]
    for line in block.strip().splitlines():
        assert line.strip() in checks, f"build.md's timing check lost software.md's line: {line.strip()}"
    assert "stress-ng" in software


def test_the_hub_carries_a_full_robots_traffic_before_order_four() -> None:
    """R4-BP-5: four senders on two jumpered buses loaded each to 79 to 97%, twice a leg bus. The gating run sends on
    can0 and can2 and listens on can1 and can3; the four-sender run is recorded and gates nothing."""
    text = BUILD.read_text()
    checks = text.split("Arrival checks")[1].split("## 3.")[0]
    assert "cangen can0 -e -L 8 -g 0.33" in checks and "udevadm" in checks
    assert "Send on can0 and can2 and listen on can1 and can3" in checks
    gap_ms = 0.33
    per_bus = int(1000.0 / gap_ms)
    assert f"{per_bus:,.0f} frames a second" in checks and f"{2 * per_bus:,.0f} sent and {2 * per_bus:,.0f} received" in checks
    assert per_bus == pytest.approx(6 * 2 * 250, rel=0.02), "a leg bus: 6 commands and 6 replies at 250 Hz"
    assert "can1's RX packets rose by exactly what can0's TX packets rose by" in checks, "frames are counted"
    assert "cangen can4" in checks and "one minute" in checks
    margin = checks.split("a margin run that gates nothing")[1]
    assert "all four" in margin and "79 to 97%" in margin and "go on whatever it shows" in margin
    assert 2 * per_bus * 131 / 1e6 == pytest.approx(0.79, abs=0.01) and 2 * per_bus * 160 / 1e6 == pytest.approx(0.97, abs=0.01)
    assert "full-traffic check" in _section("## 9. Gates")


def test_c3b_solders_the_headers_and_meters_channel_5_first() -> None:
    """R3-SN-10: the receiver's signal level is unknown, and the pin it drives carries the RC stop."""
    row = _rows()["C3b"]
    assert "solder the header strips" in row and "3.4 V" in row and "1 kohm over 2 kohm divider" in row
    assert row.index("meter its signal") < row.index("flash `lowlevel/firmware/imu_bridge`")


def test_c4_measures_the_el05_output_thread_before_order_two() -> None:
    """R3-ST-8: the EL05's 3.0 mm thread has no tolerance; its depth is measured before A03 and A07 are cut."""
    row = _rows()["C4"]
    assert "EL05 output thread" in row and "0.7 mm a turn" in row and "before order 2" in row
    assert "logs/bench/el05_thread.csv" in row


def test_the_timeline_puts_the_retrain_in_the_table() -> None:
    """Round-1 BP-12 and BP-13, still partly open in round 3: the table ended at weeks 22 to 25 and left out the
    retrain the plan itself calls the longest task."""
    text = PLAN.read_text()
    start = text.index("### Timeline")
    section = text[start : text.index("\n## ", start)]
    assert "| 4. Retrain" in section and "week 40 to 60" in section
    assert "weeks 22 to 25" not in section and "not in the table" not in section
    assert "10 hours a week" in section


def test_the_actuators_go_on_day_0_when_the_return_date_is_31_january() -> None:
    """R3-BP-14: Amazon's holiday rule makes November and December purchases returnable until 31 January, so holding
    the actuators back for the 30-day window only risks a stock-out."""
    orders = (bom.REPO / "docs" / "bom.md").read_text()
    assert "day 0 if the listing's return date is 31 January" in orders


def test_the_stand_step_bolts_s02_to_the_base_board() -> None:
    """R3-ST-6: the top half on S02 alone tipped at a 15 to 22 N push; the CAD (cad/stand.py) bolts S02 to a plywood
    board and the BOM buys the board instead of rubber feet, so the stand step must say so."""
    text = BUILD.read_text()
    start = text.index("### The stand (S01, S02)")
    step = text[start : text.index("\n### ", start + 1)]
    assert "base board" in step and "23/32 in plywood" in step and "cad/out/fasteners.csv" in step
    assert "rubber feet" not in step
    assert "30 N" in step


def test_the_hot_resistor_has_its_own_input_and_recovery_row() -> None:
    """R3-PW-6 docs part: cutoff 1 reads on its own bridge input and trips as `dump resistor hot`; cutoff 2 stays in the
    hardware loop. Each is heated alone at C6a, and the recovery table has a row for the first."""
    text = BUILD.read_text()
    assert "GPIO 6" in text and "`dump resistor hot`" in text and "`resistor_hot`" in text
    assert "in series with a 100 C thermal" not in text, "cutoff 1 no longer shares the e-stop's sense loop"
    assert "| Cutoff 1: the dump resistor hot |" in text
    row = _rows()["C6a"]
    assert "resistor_hot" in row and "cutoff 1" in row and "cutoff 2" in row
    assert row.index("cutoff 1") < row.index("cutoff 2"), "cutoff 1 is heated alone first"
    harness = (bom.REPO / "docs" / "harness.md").read_text()
    assert "cutoff 1 to the IMU bridge, GPIO 6 and GND" in harness


def test_the_loaded_proof_sweep_stays_inside_the_rs03_rating() -> None:
    """C4a: the 30-minute soak turns the output under the plates clamped to X14. The bench chirp to 8 Hz would ask
    about 380 N.m of that inertia; --loaded is one slow frequency (tests/test_bench.py runs it on the simulated drive)."""
    from spec.actuators import RS03
    from sysid import bench

    parser = bench.build_parser()
    args = parser.parse_args("sweep --channel can0 --id 14 --model RS03 --loaded --seconds 1800".split())
    bench.check_args(parser, args)
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args("sweep --id 14 --model RS03 --loaded --free-output".split()))
    inertia = 16.3 * 0.25**2 + 0.5 * 16.3 * 0.1**2
    dt, seconds = 1e-3, 1800.0
    samples = [bench.soak_angle(900.0 + i * dt, seconds) for i in range(5000)]
    accel = max(abs(samples[i + 1] - 2 * samples[i] + samples[i - 1]) / dt**2 for i in range(1, len(samples) - 1))
    assert inertia * accel < RS03.rated_torque / 4.0, inertia * accel
