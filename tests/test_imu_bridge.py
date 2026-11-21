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
