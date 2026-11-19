"""Every hole in a bent part sits at least half SendCutSend's die width from each bend line (SR2-5).

Closer than that, the die pulls the hole out of round or the upload is rejected. The rule is read off the same flat
pattern the DXF is written from.
"""

from __future__ import annotations

import pytest

from cad import export
from cad.lib.sheet import SENDCUTSEND_DIE_5052, hole_bend_distances, plain_holes, unfold

pytestmark = pytest.mark.cad


def _bent_parts():
    return [part for part, _ in export._unique_parts() if part.sheet is not None and len(part.sheet.faces) > 1]


def test_every_bent_part_has_a_die_width() -> None:
    for part in _bent_parts():
        assert part.material == "5052-H32", f"{part.id}: bent parts are 5052"
        assert round(part.sheet.thickness, 3) in SENDCUTSEND_DIE_5052, (
            f"{part.id}: add SendCutSend's die width for {part.sheet.thickness:.3f} mm to SENDCUTSEND_DIE_5052"
        )


@pytest.mark.parametrize("part", _bent_parts(), ids=lambda p: p.id)
def test_no_hole_is_inside_the_bend_zone(part) -> None:
    rule = SENDCUTSEND_DIE_5052[round(part.sheet.thickness, 3)] / 2.0
    pattern = unfold(plain_holes(part.solid), part.sheet)
    close = [(round(d, 2), (round(x, 1), round(y, 1))) for d, (x, y) in hole_bend_distances(pattern) if d < rule]
    assert not close, f"{part.id}: holes closer than {rule:.2f} mm to a bend line: {close}"
