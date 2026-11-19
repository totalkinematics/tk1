"""Every hole in a bent part sits at least half SendCutSend's die width from each bend line (SR2-5).

Closer than that, the die pulls the hole out of round or the upload is rejected. The rule is read off the same flat
pattern the DXF is written from.
"""

from __future__ import annotations

import pytest

from cad import assembly, export
from cad.lib.build import volume
from cad.lib.part import mirrored
from cad.lib.sheet import SENDCUTSEND_DIE_5052, bend_keep_outs, hole_bend_distances, plain_holes, unfold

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


def _overlaps(a, c) -> bool:
    p, q = a.BoundingBox(), c.BoundingBox()
    return p.xmin < q.xmax and q.xmin < p.xmax and p.ymin < q.ymax and q.ymin < p.ymax and p.zmin < q.zmax and q.zmin < p.zmax


def test_every_flange_has_a_fillet_keep_out() -> None:
    side_pan = next(p for p in assembly.robot().parts if p.id == "T01")
    keep = bend_keep_outs(side_pan.solid, side_pan.sheet)
    assert len(keep) == 4, f"T01: two tabs, the top and the rear flange, got {len(keep)} keep-outs"
    r = side_pan.sheet.radius
    assert all(volume(k) > r * r * 10.0 for k in keep)


def test_nothing_sits_in_a_bend_fillet() -> None:
    """R3-ST-2: the folded model has sharp corners. At 0.125 in the real inside radius is 3.2 mm, and at bbffcd1 the
    trays' rear corners and T03 stood inside T01's fillets."""
    placed = assembly.placed_items()
    hits = []
    for part in assembly.robot().parts:
        if part.sheet is None or len(part.sheet.faces) < 2:
            continue
        keep = bend_keep_outs(part.solid, part.sheet)
        for link, flip in assembly._instances(part):
            for zone in (mirrored(k) if flip else k for k in keep):
                for item in placed:
                    if item.link != link or item.part_id == part.id or not _overlaps(zone, item.clash_solid):
                        continue
                    overlap = volume(zone.intersect(item.clash_solid))
                    if overlap > 1e-2:
                        hits.append((part.id, item.label, round(overlap, 2)))
    assert not hits, f"items inside a bend fillet (bent part, item, mm3): {hits}"
