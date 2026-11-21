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


def test_the_pulley_is_rated_for_both_legs_of_the_rope() -> None:
    """The rope runs over the pulley and down both sides, so the pulley carries twice the catch. The guide asked for
    600 lb (2.7 kN) against the 3.2 kN a 1.6 kN catch puts on it (R4 batch 5 review)."""
    assert fixtures.PULLEY_RATING_LB * fixtures.LBF >= 2.0 * fixtures.DESIGN_LOAD
    doc = fixtures.DOC.read_text()
    assert f"rated {fixtures.PULLEY_RATING_LB} lb or more" in doc, "the shopping list buys a pulley that rating"
    assert f"the pulley needs {fixtures.PULLEY_RATING_LB} lb" in doc, "the load section states that rating"


def test_bom_pays_for_the_hoist(report: fixtures.Report) -> None:
    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    assert items["hoist"]["unit"] == pytest.approx(report.total), "copy the total from docs/fixtures.md"
