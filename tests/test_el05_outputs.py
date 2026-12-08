"""The EL05's output thread is 3.0 mm deep (struct S-6): its screws engage as far as they may, and the torque matches.

No longer screw helps, since 2.4 mm is the most any screw may engage there at nominal (0.6 mm short of the bottom).
So the parts are sized so a stock length reaches exactly that far.

R3-ST-8: 2.4 mm is nominal. An ISO 4762 screw's length has a js15 tolerance (M4x8: 7.71 to 8.29 mm), the machined
stack has its own, and up to two pitches at the point are incomplete thread. So the longest screw on the thinnest stack
must still stop short of the bottom, the screws are sorted to their nominal length or longer, and the torque is set by
the full thread the shortest sorted screw on the thickest stack engages.
"""

from __future__ import annotations

import math
import re

import pytest

from cad import arm, assembly, export
from cad.lib import build as b
from spec.actuators import EL05

pytestmark = pytest.mark.cad

BOLTS = EL05.geometry.output_bolts
NUT_FACTOR = 0.2
"""K for a lubricated (Loctite 243) steel screw."""
THREAD_SHEAR_MPA = 186.0
"""Shear strength of the internal thread, taken as 6061-T6's: RobStride does not publish the output's material."""


def _stacks() -> dict[str, float]:
    return {
        "A03 to arm yaw output": arm.UPPER_ARM_TOP + arm.ROTOR_STEP,
        "A07 to wrist roll output": arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE,
    }


def _spec(use: str) -> str:
    return next(f.spec for f in assembly.robot().fasteners if f.use == use)


def _length(spec: str) -> int:
    return int(re.search(rf"{BOLTS.thread}x(\d+)", spec).group(1))


@pytest.mark.parametrize("use", sorted(_stacks()))
def test_el05_output_screws_engage_the_whole_usable_thread(use: str) -> None:
    spec = _spec(use)
    engagement = _length(spec) - _stacks()[use]
    assert engagement == pytest.approx(BOLTS.depth - b.BOTTOM_CLEARANCE, abs=1e-6), (
        f"{use}: {spec} engages {engagement:.2f} mm of the EL05's {BOLTS.depth} mm thread; size the part to "
        f"b.full_engagement_grips"
    )


@pytest.mark.parametrize("use", sorted(_stacks()))
def test_the_longest_screw_on_the_thinnest_stack_stops_short_of_the_bottom(use: str) -> None:
    length = _length(_spec(use))
    deepest = length + b.length_tolerance(length) - (_stacks()[use] - b.STACK_TOLERANCE)
    assert deepest <= BOLTS.depth - b.MIN_BOTTOM_GAP + 1e-6, (
        f"{use}: the longest M4x{length} on the thinnest stack reaches {deepest:.2f} of {BOLTS.depth} mm"
    )


@pytest.mark.parametrize("use", sorted(_stacks()))
def test_el05_output_screws_are_sorted_to_their_nominal_length(use: str) -> None:
    spec = _spec(use)
    assert f"sorted to {_length(spec)}.0 mm or longer" in spec, spec


def _worst_full_thread(use: str) -> float:
    """Full thread engaged by the shortest sorted screw on the thickest stack, its point's incomplete thread taken off."""
    return _length(_spec(use)) - (_stacks()[use] + b.STACK_TOLERANCE) - b.POINT_PITCHES * b.PITCH[BOLTS.thread]


@pytest.mark.parametrize("use", sorted(_stacks()))
def test_el05_output_torque_stays_under_half_the_worst_thread_strip_load(use: str) -> None:
    d = b.thread_diameter(BOLTS.thread)
    engagement = _worst_full_thread(use)
    assert engagement > 0.5, f"{use}: {engagement:.2f} mm of full thread at worst"
    preload = b.EL05_OUTPUT_TORQUE / (NUT_FACTOR * d / 1000.0)
    strip = 0.6 * math.pi * d * engagement * THREAD_SHEAR_MPA
    assert preload <= 0.5 * strip, (
        f"{use}: {b.EL05_OUTPUT_TORQUE} N.m preloads {preload:.0f} N against a {strip:.0f} N strip load on "
        f"{engagement:.2f} mm of full thread"
    )


@pytest.mark.parametrize("part_id", ["A03", "A07"])
def test_the_el05_stacks_are_toleranced_in_the_part_notes(part_id: str) -> None:
    import pymupdf

    part = next(p for p in assembly.robot().parts if p.id == part_id)
    assert any(f"±{b.STACK_TOLERANCE:g} mm" in note for note in part.notes), part.notes
    assert part.critical_callouts and part.tolerance_tier == f"±{b.STACK_TOLERANCE:.2f} mm"
    pdf_path = export.OUT / "drawings" / f"{part_id}.pdf"
    if pdf_path.exists():
        doc = pymupdf.open(str(pdf_path))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert "5.60 ±0.05" in text and "±0.05 mm" in text, f"{part_id}.pdf missing ±0.05 mm EL05 stack callout"


def test_build_md_states_the_el05_output_torque() -> None:
    text = " ".join((export.REPO / "docs" / "build.md").read_text().split())
    stated = re.search(r"EL05 output ([\d.]+) N·m", text)
    assert stated, "docs/build.md section 4 must give the EL05 output torque"
    assert float(stated.group(1)) == pytest.approx(b.EL05_OUTPUT_TORQUE), (
        f"docs/build.md says {stated.group(1)} N·m into an EL05 output, cad.lib.build.EL05_OUTPUT_TORQUE is "
        f"{b.EL05_OUTPUT_TORQUE}"
    )


PIN_TIP = 3.0
"""mm above the EL05's output face where its fixed pins' chamfered tips end, on the vendor model (Fable R4 structure
review, fix check of R3-ST-8). The spec's 2.7 mm is where the 4 mm cylinder ends."""


@pytest.mark.parametrize("part_id", ["A03", "A07"])
def test_the_fixed_pins_cannot_bottom_in_their_holes(part_id: str) -> None:
    """At 200e578 the holes were 3.2 mm deep, 0.2 mm past the pins' tips: a short hole from the machine shop holds the
    part off the output and takes the screws' 2.4 mm of thread with it."""
    depth = b.fixed_pin_hole_depth(EL05)
    assert depth - PIN_TIP >= 0.5, f"{depth} mm holes leave {depth - PIN_TIP:.2f} mm past the pins' tips"
    assert -EL05.geometry.output_pins.depth < PIN_TIP
    part = next(p for p in arm.build().parts if p.id == part_id)
    note = next(n for n in part.notes if "blind holes" in n)
    assert f"{depth:g} deep at least" in note, note
    bore = EL05.geometry.output_pins.diameter + 0.1
    rims = [e.Center() for e in part.solid.Edges() if e.geomType() == "CIRCLE" and abs(2.0 * e.radius() - bore) < 0.01]
    depths = [(a - c).Length for i, a in enumerate(rims) for c in rims[i + 1 :] if 1.0 < (a - c).Length < 6.0]
    assert len(depths) == 3 and min(depths) >= depth - 0.02, f"{part_id}: pin holes {sorted(depths)} mm deep"


def test_the_bench_el05_gauge_bar_clears_pin_tips_and_sorts_its_screws() -> None:
    """Audit 2026-12-07, tk1-spec-cad-8: the gauge bar stands on the 3.0 mm pin tips, not the 2.7 mm cylinder."""
    from cad import bench

    assert bench.EL05_PINS == pytest.approx(PIN_TIP)
    spec = next(f.spec for f in bench.build().fasteners if f.use.startswith("gauge bar to the EL05"))
    length = _length(spec)
    assert f"sorted to {length}.0 mm or longer" in spec, spec
    stack = bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM
    assert length + b.length_tolerance(length) - (stack - bench.BAR_TOL) <= BOLTS.depth - b.MIN_BOTTOM_GAP + 1e-6
    assert length - (stack + bench.BAR_TOL) - b.POINT_PITCHES * b.PITCH[BOLTS.thread] >= 0.5
