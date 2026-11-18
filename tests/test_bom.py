"""The BOM pays for exactly what the design uses."""

from __future__ import annotations

from collections import Counter

import pytest
import yaml

from spec.robot import JOINTS, WHEEL_JOINTS
from tools import bom

pytestmark = pytest.mark.skipif(not bom.COMPONENTS_CSV.exists(), reason="run cad.export --files first")


def test_every_component_on_the_robot_has_a_bom_line() -> None:
    data = yaml.safe_load(bom.ITEMS.read_text())
    assert bom.uncovered(data, bom._components()) == []


def test_actuator_lines_buy_every_joint_plus_spares() -> None:
    lines = bom.build()
    bought = Counter()
    for line in lines:
        if line.category == "actuators":
            bought[line.name.split(" actuator")[0].split()[-1]] += line.qty
    needed = Counter(j.actuator.model for j in (*JOINTS, *WHEEL_JOINTS))
    data = yaml.safe_load(bom.ITEMS.read_text())
    spares = {item["key"]: item.get("spares", 0) for item in data["items"] if item["category"] == "actuators"}
    for model, count in needed.items():
        key = "05" if model == "EL05" else model
        assert bought[key] == count + spares[model], model


def test_order_one_can_run_the_bench_gate() -> None:
    """C1 to C4 need the supply, the power board, the CAN hub, a Linux host for SocketCAN, and the bench screws."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    order_one = {item["key"] for item in data["items"] if item.get("order") == 1}
    needed = {"bench-psu", "power-board", "can-hub", "mini-pc", "fasteners-bench"}
    assert needed <= order_one, f"order 1 is missing {sorted(needed - order_one)}"


def test_the_bench_actuators_have_their_mounting_screws() -> None:
    import csv

    with (bom.REPO / "cad" / "out" / "fasteners.csv").open() as handle:
        uses = [row["used_for"] for row in csv.DictReader(handle)]
    for use in (
        "RS03 body to X01",
        "RS02 body to X01",
        "X02 to the RS03 output",
        "X02 to the RS02 output",
        "RS06 body to X07",
        "RS00 body to X08",
        "X02 through X10 to the RS06 output",
        "X12 to the RS00 output",
        "X02 to X12",
    ):
        assert any(use in row for row in uses), f"no fastener listed for {use}"


def test_every_custom_part_is_priced_and_has_files() -> None:
    for line in bom.custom_lines(yaml.safe_load(bom.ITEMS.read_text())):
        assert line.qty > 0 and line.notes, line.name
