"""The workshop hoist: the robot clears it in every pose, its build doc is current, and the BOM pays for it."""

from __future__ import annotations

import pytest
import yaml

from tools import bom, fixtures

pytestmark = [pytest.mark.slow, pytest.mark.cad]


@pytest.fixture(scope="module")
def report() -> fixtures.Report:
    return fixtures.build()


def test_robot_clears_the_hoist_in_every_pose(report: fixtures.Report) -> None:
    assert report.problems == []


def test_fixtures_doc_is_current(report: fixtures.Report) -> None:
    assert fixtures.DOC.read_text() == fixtures.markdown(report), "run uv run python -m tools.fixtures"


def test_bom_pays_for_the_hoist(report: fixtures.Report) -> None:
    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    assert items["hoist"]["unit"] == pytest.approx(report.total), "copy the total from docs/fixtures.md"
