"""Every hole in a bent part sits at least half SendCutSend's die width from each bend line (SR2-5).

Closer than that, the die pulls the hole out of round or the upload is rejected. The rule is read off the same flat
pattern the DXF is written from.
"""

from __future__ import annotations

import cadquery as cq
import numpy as np
import pytest

from cad import assembly, export
from cad.lib.build import volume
from cad.lib.part import mirrored
from cad.lib.sheet import (
    SENDCUTSEND_DIE_5052,
    bend_keep_outs,
    countersink_majors,
    hole_bend_distances,
    plain_holes,
    unfold,
)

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
    """A countersunk hole is measured at its cone's major edge, not its plain hole (R3-ST-4)."""
    rule = SENDCUTSEND_DIE_5052[round(part.sheet.thickness, 3)] / 2.0
    pattern = unfold(countersink_majors(part.solid, part.sheet.thickness), part.sheet)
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


@pytest.mark.parametrize("part", _bent_parts(), ids=lambda p: p.id)
def test_every_bend_end_has_full_relief(part) -> None:
    """R3-ST-3: beside each end of a bend, for half a thickness, no material within the relief depth of the bend
    line, on either side. At bbffcd1 T01 had 3.59 of 6.86 mm beside its tabs and the rear flange, and none at the top
    rear corner, where the two bend zones overlapped."""
    spec = part.sheet
    pattern = unfold(plain_holes(part.solid), spec)
    depth, width = spec.relief - 0.05, spec.thickness / 2.0
    found = []
    for a, c in pattern.bend_lines:
        a, c = np.array(a), np.array(c)
        along = (c - a) / np.linalg.norm(c - a)
        normal = np.array([-along[1], along[0]])
        for end, out in ((a, -along), (c, along)):
            corners = [end + out * s + normal * d for s, d in ((0.05, -depth), (width, -depth), (width, depth), (0.05, depth))]
            zone = cq.Face.makeFromWires(
                cq.Wire.makePolygon([cq.Vector(float(p[0]), float(p[1]), 0.0) for p in [*corners, corners[0]]])
            )
            area = pattern.outline.intersect(zone).Area()
            if area > 0.01:
                found.append(((round(float(end[0]), 1), round(float(end[1]), 1)), round(area, 2)))
    assert not found, f"{part.id}: material beside a bend end, inside {spec.relief:.2f} mm (end, mm2): {found}"


def test_both_waist_tabs_keep_their_full_root_in_the_flat_pattern() -> None:
    """R4-ST-10: `unfold` clipped the whole web at the rear bend's tangent, also below the rear flange, so the rear
    tab was cut on a 6.65 mm neck where the folded model, the clash check and the mass count showed 11 mm. The base
    is clipped at a bend's tangent only along that bend."""
    from cad import torso

    part = torso.side_pan()
    pattern = unfold(plain_holes(part.solid), part.sheet)
    tab_lines = sorted(line for line in pattern.bend_lines if abs(line[0][1] - line[1][1]) < 1e-6 and abs(line[0][0] - line[1][0]) < 20.0)
    assert len(tab_lines) == 2, pattern.bend_lines
    web_edge = -(torso.PELVIS_Z1 + torso.SHEET / 2 + part.sheet.relief_cut)

    def spans(y: float) -> list[tuple[float, float]]:
        corners = [cq.Vector(x, y + dy, 0.0) for x, dy in ((-300, -0.01), (300, -0.01), (300, 0.01), (-300, 0.01))]
        probe = cq.Face.makeFromWires(cq.Wire.makePolygon([*corners, corners[0]]))
        boxes = [face.BoundingBox() for face in pattern.outline.intersect(probe).Faces()]
        return sorted((box.xmin, box.xmax) for box in boxes)

    width = 2 * torso.TAB_HALF_WIDTH
    for line in tab_lines:
        y = line[0][1]
        for probe_y in (y - 1.0, (y + web_edge) / 2, web_edge + 0.2):
            widths = [x1 - x0 for x0, x1 in spans(probe_y) if x0 - 0.1 <= min(line[0][0], line[1][0]) and x1 + 0.1 >= max(line[0][0], line[1][0])]
            assert widths and min(widths) == pytest.approx(width, abs=0.05), (
                f"a tab is {widths} mm wide at flat y {probe_y:.2f}, between its bend and the web: {width} mm folded"
            )
    # below the rear flange the web runs to its folded rear edge
    ((x0, x1),) = spans(web_edge - 2.0)
    assert x0 == pytest.approx(-torso.HALF_DEPTH, abs=0.05) and x1 == pytest.approx(torso.HALF_DEPTH, abs=0.05)
