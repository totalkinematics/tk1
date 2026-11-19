"""A washer goes under a screw head only where it fits its seat (struct S-3).

A DIN 125 M4 washer is 9.0 mm across and a socket head counterbore 7.6 mm. A washer listed in a counterbore sits on its
rim, lifts the head and takes the screw's engagement with it, so the screw strips; without the washer the listed
length bottoms out before it clamps. Every counterbore therefore takes a screw computed with no washer.
"""

from __future__ import annotations

import re

import pytest

from cad import assembly, leg
from cad.lib import build as b
from spec.actuators import RS02, RS03

pytestmark = pytest.mark.cad

COUNTERBORED_OUTPUTS = (
    "L01 to hip yaw output",
    "L02 wall to hip roll output",
    "A07 to wrist roll output",
    "wheel discs and W06 to the RS00 outputs",
    "X12 to the RS00 output",
)
"""Every joint whose screw heads sit in an output_cutters counterbore."""


@pytest.mark.parametrize("thread", sorted(b.SCREWS))
def test_no_washer_fits_a_socket_head_counterbore(thread: str) -> None:
    assert not b.washer_fits(thread, b.SCREWS[thread].head), (
        f"a DIN 125 {thread} washer would be offered in a {b.SCREWS[thread].head} mm counterbore"
    )


def test_a_counterbored_screw_never_lists_a_washer() -> None:
    listed = {}
    for fastener in assembly.everything().fasteners:
        if fastener.use in COUNTERBORED_OUTPUTS:
            listed[fastener.use] = fastener.spec
    assert set(listed) == set(COUNTERBORED_OUTPUTS), f"missing: {sorted(set(COUNTERBORED_OUTPUTS) - set(listed))}"
    for use, spec in listed.items():
        assert "washer" not in spec, f"{use}: {spec} puts a washer in a counterbore it does not fit"


@pytest.mark.parametrize(
    ("use", "material", "bore", "actuator"),
    [
        ("L01 to hip yaw output", leg.YAW_BORE_MATERIAL, leg.YAW_BORE, RS02),
        ("L02 wall to hip roll output", leg.ROLL_BORE_MATERIAL, leg.ROLL_BORE, RS03),
    ],
)
def test_the_hip_counterbores_leave_a_legal_screw_without_a_washer(use, material, bore, actuator) -> None:
    bolts = actuator.geometry.output_bolts
    assert bore >= b.SCREWS[bolts.thread].head_height + 0.4 - 1e-6, "the head stands proud of the face"
    spec = next(f.spec for f in assembly.robot().fasteners if f.use == use)
    length = int(re.search(rf"{bolts.thread}x(\d+)", spec).group(1))
    engagement = length - (material - bore)
    assert engagement >= b.thread_diameter(bolts.thread) - 1e-6, f"{use}: {spec} engages {engagement:.2f} mm"
    assert engagement <= bolts.depth - 0.6 + 1e-6, f"{use}: {spec} bottoms out ({engagement:.2f} of {bolts.depth} mm)"
