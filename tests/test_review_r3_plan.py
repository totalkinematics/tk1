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

    nuts = next(row for row in rows if row["fastener"].startswith("PEM S-M4-0"))
    assert [int(nuts[f"order_{n}"]) for n in (1, 2, 3, 4)] == [4, 0, 4, 4], "P02 is an order-4 part"
    assert 4 in orders("T01 tabs into P02's clinch nuts") and 4 in orders("P02 to both hip yaw housings")
    for ring in ("X07", "X08", "X10", "X12"):
        assert bom.part_order(ring) == 2, ring
    sizes = bom.fastener_sizes()
    lines = {line.order: line for line in bom.build() if line.name.startswith("Screws, dowels")}
    assert {order: line.qty for order, line in lines.items()} == {order: n for order, n in sizes.items() if n}


def test_the_mains_fuse_is_not_said_to_end_a_12_a_draw() -> None:
    text = BUILD.read_text()
    assert "so the fuse is what ends it" not in text
    assert "480 W" in text and "C20" in text


def test_sendcutsend_settings_are_settled_before_paying() -> None:
    section = _section("## 3. Getting the custom parts made")
    assert "0.134 in" in section and "3.94 mm" in section and "S01's four stay on the drill press" in section


@needs_cad_out
def test_the_bom_prints_the_columns_cut_length() -> None:
    with bom.PARTS_CSV.open() as handle:
        notes = {row["id"]: row["notes"] for row in csv.DictReader(handle)}
    length = re.search(r"Column cut to (\d+) mm", notes["S01"]).group(1)
    names = [line.name for line in bom.build()]
    assert any(f"HFS8-4040-{length}-HPW" in name for name in names)
    assert not any("<length>" in name for name in names)


def test_the_pack_alarms_sit_under_the_supervisors_trip() -> None:
    limits = Limits()
    alarm = float(re.search(r"set to ([\d.]+) V per cell", _items()["pack-alarms"]["name"]).group(1))
    assert alarm < limits.battery_trip / 12.0, "an alarm above the trip sounds on every run of healthy packs"
    rules = _section("## 11. Battery rules")
    assert f"{alarm} V per cell" in rules and "do not pull the key first" in rules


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


def test_the_n100_check_runs_under_the_services_scheduling() -> None:
    text = BUILD.read_text()
    command = next(line for line in text.splitlines() if "systemd-run" in line and "lowlevel.daemon" in line)
    unit = (bom.REPO / "config" / "tk1-daemon.service").read_text()
    for key in ("User", "WorkingDirectory", "Nice", "LimitRTPRIO"):
        value = re.search(rf"^{key}=(.+)$", unit, re.M).group(1)
        assert f"-p {key}={value}" in command, f"the check must run with the unit's {key}"
    assert "--sim --body legs --realtime" in command
    checks = text.split("Arrival checks")[1].split("## 3.")[0]
    assert "vcan" not in checks and "loop_overloaded` false" not in checks
    assert "client walk --forward 0.2 --seconds 600" in checks and "--interval 0.02" in checks
    assert "stress-ng" in (bom.REPO / "docs" / "software.md").read_text()
