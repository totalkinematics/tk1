"""The Class T pack fuse has a place, a mount and a mass in the CAD (R3-PW-1, R3-BP-7).

At 5591f26 the torso still carried a 50 g MAXI holder in a 70 x 26 x 30 mm box, and P04 had two windows where the
block now stands. The Littelfuse LFT300601C block is 73.7 x 24.6 x 41.9 mm with a lug at each end, and snaps onto a
35 mm DIN rail, so it rides on a short piece of the rail the BOM already buys.
"""

from __future__ import annotations

import pytest

from cad import assembly, torso, waist
from cad.lib.sheet import plain_holes, unfold
from spec.kinematics import BASE

pytestmark = pytest.mark.cad


def _component(key: str):
    return next(c for c in torso.components() if c.key == key)


def _item(key: str):
    return next(i for i in assembly.placed_items() if i.link == BASE and i.label.startswith(key))


def test_the_fuse_is_the_class_t_block_at_its_datasheet_size_and_mass() -> None:
    assert torso.FUSE_BLOCK == (73.7, 24.6, 41.9), "Littelfuse LF series Class T datasheet, 300 V 60 A, one pole"
    fuse = _component("pack fuse")
    assert "JLLN050" in fuse.name and "LFT300601C" in fuse.name
    assert fuse.group == "electronics"
    assert fuse.mass == pytest.approx(torso.FUSE_BLOCK_MASS + torso.FUSE_MASS)
    assert not [c.name for c in torso.components() if "maxi" in c.name.lower()], "the MAXI holder is the bench's"
    length, width, height = torso.FUSE_BLOCK
    box = fuse.solid.BoundingBox()
    assert box.xlen == pytest.approx(length + 2 * torso.FUSE_LEAD), "a lead leaves each lug along the block"
    assert box.ylen == pytest.approx(width)
    assert box.zmax == pytest.approx(torso.TRAY_Z["battery"] + torso.TRAY_SHEET + torso.DIN_RAIL[1] + height), (
        "the datasheet does not say how far the base sits down over the rail, so the block stands wholly on top of it"
    )


def test_the_rail_piece_holds_the_block_between_two_end_clamps() -> None:
    rail = _component("fuse rail")
    assert rail.group == "electronics"
    clamps = 2 * torso.END_CLAMP[0]
    assert torso.FUSE_RAIL_LENGTH >= torso.FUSE_BLOCK[1] + clamps
    metres = torso.FUSE_RAIL_LENGTH / 1000.0
    assert rail.mass == pytest.approx(torso.DIN_RAIL_KG_PER_M * metres + 2 * torso.END_CLAMP_MASS)
    assert rail.solid.BoundingBox().ylen == pytest.approx(torso.FUSE_RAIL_LENGTH)


def test_nothing_but_the_tray_under_them_touches_the_block_its_leads_or_its_rail() -> None:
    """cad.check finds an overlap; this also refuses bare contact, with everything but P04, which they stand on."""
    own = ("pack fuse", "fuse rail", "P04")
    for key in own[:2]:
        mine = _item(key)
        hits = [
            other.label
            for other in assembly.placed_items()
            if other.link == BASE and not other.label.startswith(own)
            and mine.clash_solid.distance(other.clash_solid) <= 0.0
        ]
        assert not hits, f"{key} meets {hits}"


def test_p04_takes_the_rail_on_two_clinch_nuts_one_slot_pitch_apart() -> None:
    part = next(p for p in assembly.robot().parts if p.id == "P04")
    pattern = unfold(plain_holes(part.solid), part.sheet)
    holes = []
    for face in pattern.outline.Faces():
        for wire in face.innerWires():
            box = wire.BoundingBox()
            holes.append((box.center.x, box.center.y, box.xlen, box.ylen))
    (x0, y0), (x1, y1) = torso.FUSE_RAIL_SCREWS
    assert abs(y1 - y0) == pytest.approx(torso.DIN_SLOT_PITCH) and x0 == x1, "one screw in each of two slots"
    for x, y in torso.FUSE_RAIL_SCREWS:
        assert any(
            abs(hx - x) < 0.05 and abs(hy - y) < 0.05 and dx == pytest.approx(waist.NUT_HOLE, abs=0.02)
            for hx, hy, dx, _ in holes
        ), f"no clinch-nut hole at {x, y}"
    half_x = torso.FUSE_BLOCK[0] / 2 + torso.FUSE_LEAD
    half_y = torso.FUSE_RAIL_LENGTH / 2
    cx, cy = torso.FUSE_CENTRE
    under = [
        (round(hx, 1), round(hy, 1))
        for hx, hy, dx, dy in holes
        if abs(hx - cx) < half_x + dx / 2 and abs(hy - cy) < half_y + dy / 2
    ]
    assert sorted(under) == sorted((round(x, 1), round(y, 1)) for x, y in torso.FUSE_RAIL_SCREWS), (
        f"P04 is cut under the block, its lugs or its rail, where a dropped screw would fall through: {under}"
    )


def test_the_rail_screws_are_computed_and_stop_short_of_the_hip_yaw_housings() -> None:
    import re

    from cad.lib import build as b

    fasteners = torso.build().fasteners
    rail = [f for f in fasteners if f.use.startswith("pack fuse rail")]
    assert [(f.spec, f.count, f.on) for f in rail] == [(torso.FUSE_RAIL_SCREW, 2, "P04")], [f.use for f in fasteners]
    nuts = [f for f in fasteners if f.use.startswith("P04, for the pack fuse rail")]
    assert [(f.spec, f.count) for f in nuts] == [(waist.NUT, 2)]
    length = int(re.search(r"M4x(\d+)", torso.FUSE_RAIL_SCREW).group(1))
    grip = torso.DIN_RAIL[2] + torso.FUSE_RAIL_WASHERS * b.WASHER_THICKNESS["M4"]
    tip_below = length - grip - torso.TRAY_SHEET
    assert tip_below - b.length_tolerance(length) >= waist.NUT_BELOW - 1e-6, (
        f"{torso.FUSE_RAIL_SCREW} stops short of PEM S-M4-0 at -js15"
    )
    tip_worst = torso.TRAY_Z["battery"] - (tip_below + b.length_tolerance(length))
    housing = max(_item(key).clash_solid.BoundingBox().zmax for key in ("RS02 left hip yaw", "RS02 right hip yaw"))
    assert tip_worst - housing >= 1.0, (
        f"the rail screw's +js15 tip is {tip_worst - housing:.2f} mm above the hip yaw housing"
    )
    assert torso.DIN_SLOT[0] < 9.0, "a DIN 125 M4 washer spans the rail's slot"
