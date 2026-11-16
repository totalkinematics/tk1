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


def test_every_custom_part_is_priced_and_has_files() -> None:
    for line in bom.custom_lines(yaml.safe_load(bom.ITEMS.read_text())):
        assert line.qty > 0 and line.notes, line.name
