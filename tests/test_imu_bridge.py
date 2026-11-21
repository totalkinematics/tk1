"""The IMU bridge sits on a printed carrier outside the packs' footprint, on the board's own 2.5 mm holes, and is
reached without pulling the packs (R3-SN-4).

At bbffcd1 P04 had two M3 holes at x +-10, y 0, under the packs, for M3 standoffs that a BNO085 breakout's 2.5 mm
holes do not take; there was no carrier for the ESP32-C3 SuperMini and no harness run for the bridge's leads.
"""

from __future__ import annotations

import pytest

from cad import assembly, torso
from cad.lib import build as b
from cad.lib.sheet import plain_holes, unfold
from spec.kinematics import BASE

pytestmark = pytest.mark.cad


def _part(part_id: str):
    return next(p for p in assembly.robot().parts if p.id == part_id)


def _round_holes(part) -> list[tuple[float, float, float]]:
    """(x, y, diameter) of every round hole in a flat part's pattern, in the base frame's x and y."""
    pattern = unfold(plain_holes(part.solid), part.sheet)
    out = []
    for face in pattern.outline.Faces():
        for wire in face.innerWires():
            edges = wire.Edges()
            if len(edges) == 1 and edges[0].geomType() == "CIRCLE":
                centre = wire.Center()
                out.append((centre.x, centre.y, 2.0 * edges[0].radius()))
    return out


def test_no_round_hole_in_p04_lies_under_a_pack() -> None:
    half_x, half_y = torso.BATTERY[0] + 1.0, torso.BATTERY[1] / 2
    holes = _round_holes(_part("P04"))
    under = [(round(x, 1), round(y, 1)) for x, y, _ in holes if abs(x) <= half_x and abs(y) <= half_y]
    assert not under, f"P04 holes under a pack: {under}"
    for x, y in torso.IMU_CARRIER_SCREWS:
        assert any(abs(hx - x) < 0.05 and abs(hy - y) < 0.05 for hx, hy, _ in holes), f"no carrier hole at {x, y}"


def test_the_board_takes_m25_screws_into_the_carrier() -> None:
    fasteners = torso.build().fasteners
    board = [f for f in fasteners if f.use.startswith("BNO085 board to T07")]
    assert len(board) == 1 and board[0].count == 4, [f.use for f in fasteners]
    assert board[0].spec.startswith("ISO 4762 M2.5x"), board[0].spec
    assert b.thread_diameter("M2.5") <= torso.IMU_BOARD_HOLE
    assert not [f.use for f in fasteners if "standoff" in f.spec and "IMU" in f.use]


VENDOR_OUTLINE = (25.4, 22.86)
VENDOR_HOLES = ((2.54, 2.54), (22.86, 2.54), (2.54, 20.32), (22.86, 20.32))
"""Adafruit 4754, mm from the board's corner: the outline and the four MOUNTINGHOLE_2.5_PLATED of Adafruit_BNO08x.brd
(github.com/adafruit/Adafruit-BNO085-PCB), as the Fable R4 sensing review parsed it (R4-SN-1). Typed here a second
time on purpose: the carrier is measured against the vendor's file, not against cad/torso.py's own constants."""


def test_the_carrier_is_cut_for_adafruits_board_file() -> None:
    """At 200e578 the pocket was 20.9 mm wide for a 22.86 mm board and the bosses were 15.24 mm apart for holes
    17.78 mm apart: the board did not enter and its holes missed by 1.27 mm a side."""
    solid = _part("T07").solid
    cx, cy = torso.IMU_BOARD_CENTRE
    x0, y0 = cx - VENDOR_OUTLINE[0] / 2, cy - VENDOR_OUTLINE[1] / 2
    top = torso.IMU_CARRIER_TOP
    for hx, hy in VENDOR_HOLES:
        x, y = x0 + hx, y0 + hy
        screw = b.cylinder((x, y, top - 4.0), (x, y, top), b.thread_diameter("M2.5") - 0.5)
        assert b.volume(solid.intersect(screw)) < 1e-6, f"no pilot hole under the board's hole at {hx, hy}"
        ring = b.cut(b.cylinder((x, y, top - 1.0), (x, y, top), 4.5), [b.cylinder((x, y, top - 2.0), (x, y, top + 1.0), 3.0)])
        assert b.volume(solid.intersect(ring)) > 0.9 * b.volume(ring), f"no boss under the board at {hx, hy}"
    # The board's parts and solder joints hang into the pocket everywhere inside its outline but the four bosses.
    inside = b.box((x0 + 5.5, y0, top - 3.0), (x0 + VENDOR_OUTLINE[0] - 5.5, y0 + VENDOR_OUTLINE[1], top))
    assert b.volume(solid.intersect(inside)) < 1e-6, "the pocket is narrower than the board between its holes"
    span = {round(abs(a[i] - c[i]), 2) for a in torso.IMU_BOARD_HOLES for c in torso.IMU_BOARD_HOLES for i in (0, 1)}
    assert span == {0.0, 20.32, 17.78}, span
    assert torso.IMU_BOARD[:2] == VENDOR_OUTLINE and torso.IMU_BOARD_HOLE == 2.5


def test_the_board_screws_cut_their_thread_in_printed_pilots_not_inserts() -> None:
    """A 3.5 mm insert left 1.15 mm of wall in a boss the header rows keep under about 5.8 mm (R4-SN-1, R4-ST-8)."""
    fasteners = torso.build().fasteners
    assert not [f.spec for f in fasteners if "heat-set" in f.spec and f.on == "T07"]
    assert (torso.IMU_BOSS - b.SCREWS["M2.5"].tap_drill) / 2 >= 1.5, "wall around the pilot"
    assert torso.IMU_BOSS / 2 < 3.81 - 0.9, "a boss reaches the header row's solder joints, 3.81 mm from each hole"
    assert torso.IMU_CARRIER_T - torso.IMU_PILOT >= 1.5, "floor left under the pilot"


def test_a_key_reaches_each_carrier_screw_from_above_with_the_packs_in() -> None:
    """A short-arm hex key goes in under the power tray T04, which is solid over the screws: the whole gap from the
    carrier up to T04 must be clear, not only the first 40 mm (GE-DRI-7)."""
    top = torso.TRAY_Z["power"] - 0.5
    assert top - torso.IMU_CARRIER_TOP > 30.0, "room for the key's short arm and a turn"
    for x, y in torso.IMU_CARRIER_SCREWS:
        path = b.cylinder((x, y, torso.IMU_CARRIER_TOP + 0.5), (x, y, top), 8.0)
        hits = [i.label for i in assembly.placed_items() if i.link == BASE and path.distance(i.clash_solid) <= 0.0]
        assert not hits, f"the key path to the carrier screw at {x, y} meets {hits}"


def test_the_carrier_and_bridge_stay_out_of_the_packs_footprint() -> None:
    box = _part("T07").solid.BoundingBox()
    assert box.ymax < -torso.BATTERY[1] / 2 or box.ymin > torso.BATTERY[1] / 2, box


def test_the_harness_lists_the_bridges_three_leads() -> None:
    from tools import harness

    runs = [run[1] for run in harness.other_runs()]
    for lead in (
        "e-stop sense pair to the IMU bridge",
        "RC receiver channel 5 to the IMU bridge",
        "IMU bridge USB to the USB hub",
    ):
        assert lead in runs, runs
