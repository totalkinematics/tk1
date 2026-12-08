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


def test_pack_respects_saw_kerf_boundaries_and_c9_pin_tolerates_plywood_swell(report: fixtures.Report) -> None:
    """Deep-W2 IMP-1: every packed 8 ft board respects (n - 1) * KERF <= STUD, and C9's 40 mm hip-yaw zero pin
    retains >= 4.0 mm grip even under +0.8 mm APA sheathing thickness swell."""
    from cad import leg, waist
    from cad.lib import build as b

    for stock, bins in report.boards.items():
        for idx, board in enumerate(bins, 1):
            used = sum(float(p.size) for p in board) + max(0, len(board) - 1) * fixtures.KERF
            assert used <= fixtures.STUD + 1e-6, f"{stock} #{idx}: {used:.2f} mm > {fixtures.STUD:.2f} mm"
    # Synthetic kerf boundary test: two pieces that fit without kerf but overflow with 1 kerf must take 2 boards.
    half = fixtures.STUD / 2.0
    p1 = fixtures.Piece("A", "2x4", half, report.frame[0].shape)
    p2 = fixtures.Piece("B", "2x4", half, report.frame[0].shape)
    assert len(fixtures.pack([p1, p2])["2x4"]) == 2
    p3 = fixtures.Piece("C", "2x4", half - fixtures.KERF / 2.0, report.frame[0].shape)
    p4 = fixtures.Piece("D", "2x4", half - fixtures.KERF / 2.0, report.frame[0].shape)
    assert len(fixtures.pack([p3, p4])["2x4"]) == 1

    # C9 zero pin grip under +0.8 mm plywood thickness swell + -0.5 mm ISO 2338 pin length tolerance.
    l01_floor = leg.FLANGE_Z + leg.FLANGE - leg.YAW_BLIND_DEPTH
    grip_swollen = l01_floor + leg.C9_YAW_ZERO_PIN.length - b.DOWEL_LENGTH_TOL - (waist.WAIST_Z + fixtures.PLY + 0.8)
    assert grip_swollen >= 4.0, f"C9 pin grip under +0.8 mm plywood swell is {grip_swollen:.2f} mm < 4.0 mm"
