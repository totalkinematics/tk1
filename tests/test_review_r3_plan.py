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

    nuts = next(row for row in rows if row["fastener"].startswith("PEM S-M4-0"))
    assert [int(nuts[f"order_{n}"]) for n in (1, 2, 3, 4)] == [4, 0, 4, 4], "P02 is an order-4 part"
    assert 4 in orders("T01 tabs into P02's clinch nuts") and 4 in orders("P02 to both hip yaw housings")
    for ring in ("X07", "X08", "X10", "X12"):
        assert bom.part_order(ring) == 2, ring
    sizes = bom.fastener_sizes()
    lines = {line.order: line for line in bom.build() if line.name.startswith("Screws, dowels")}
    assert {order: line.qty for order, line in lines.items()} == {order: n for order, n in sizes.items() if n}
