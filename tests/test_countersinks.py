"""Countersinks SendCutSend cuts are their own cone sizes, and the bench rings' heads sit flush (R3-ST-4).

SendCutSend cuts one cone per screw size (M3 6.0 mm, M4 8.0 mm, M8 16.0 mm), not the ISO 10642 cut sizes the CAD
used at bbffcd1 (6.9, 9.2, 17.9 mm). In a 6.0 mm cone an ISO 10642 M3 head (6.72 mm at its theoretical edge) stands
0.36 mm proud, so X09 stood on nine heads against X01.
"""

from __future__ import annotations

import re

import pytest

from cad import assembly, bench, export
from cad.lib import build as b
from cad.lib.sheet import countersinks

pytestmark = pytest.mark.cad


def _sendcutsend_parts() -> set[str]:
    """Part IDs whose countersinks docs/build.md's countersinking table gives to SendCutSend."""
    ids: set[str] = set()
    for line in (export.REPO / "docs" / "build.md").read_text().splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) == 3 and cells[1].startswith("SendCutSend") and re.fullmatch(r"[A-Z]\d\d(, [A-Z]\d\d)*", cells[0]):
            ids.update(cells[0].split(", "))
    return ids


def test_sendcutsend_cuts_only_its_own_cones() -> None:
    parts = {part.id: part for part in assembly.everything().parts}
    ids = _sendcutsend_parts()
    assert ids >= {"X01", "X07", "X08", "X09", "A05", "T01"}, ids
    wrong = []
    for part_id in sorted(ids):
        part = parts[part_id]
        for sink in countersinks(part.solid):
            cone = next((c for c in b.VENDOR_CONES.values() if abs(c.major - sink.rim) < 0.05), None)
            if cone is None:
                wrong.append((part_id, sink.thread, round(sink.rim, 2), "not a SendCutSend cone"))
            elif part.sheet is not None and cone.depth > 0.6 * part.sheet.thickness + 1e-6:
                wrong.append((part_id, sink.thread, round(sink.rim, 2), "deeper than 60% of the sheet"))
    assert not wrong, f"countersinks SendCutSend does not cut: {wrong}"


@pytest.mark.parametrize("model", ["RS02", "RS06", "RS00"])
def test_the_ring_heads_sit_at_or_under_the_face_that_meets_x01(model: str) -> None:
    ring = bench.adapter_ring(model)
    thread = bench.ADAPTERS[model].actuator.geometry.body_bolts.thread
    sinks = countersinks(ring.solid)
    assert sinks, ring.id
    for sink in sinks:
        assert any(abs(c.major - sink.rim) < 0.05 for c in b.VENDOR_CONES.values()), (
            f"{ring.id}: a {sink.rim:.2f} mm cone is not one SendCutSend cuts"
        )
    proud = [round(-b.head_seat(thread, s.rim), 2) for s in sinks if b.head_seat(thread, s.rim) < 0.0]
    bolts = bench.ADAPTERS[model].actuator.geometry.body_bolts
    in_the_bore = bolts.pcd + b.ISO_10642_HEAD[thread] < b.bracket_bore_diameter(bench.RS03) - 2.0
    assert not proud or in_the_bore, f"{ring.id}: {thread} heads stand {proud} mm proud of the face that meets X01"
    assert (model == "RS00") == bool(proud), "R4-ST-5: only the RS00's heads, inside X01's bore, may stand proud"


def test_a_proud_or_sunk_head_moves_the_screw_length() -> None:
    """Lengths stay computed: a head sunk 0.64 mm under the face takes the point 0.64 mm deeper."""
    seat = b.head_seat("M3", b.VENDOR_CONES["M4"].major)
    assert seat == pytest.approx((8.0 - b.ISO_10642_HEAD["M3"]) / 2)
    length = int(re.search(r"M3x(\d+)", b.body_screw(bench.RS02, bench.RING, cone="M4")).group(1))
    engagement = length - (bench.RING - seat)
    assert engagement <= bench.RS02.geometry.body_bolts.depth - 0.6 + 1e-6
