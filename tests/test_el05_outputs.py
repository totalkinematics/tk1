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

from cad import arm, assembly, bench, export
from cad.lib import build as b
from spec.actuators import EL05

pytestmark = pytest.mark.cad

BOLTS = EL05.geometry.output_bolts
NUT_FACTOR_STRIP = b.NUT_FACTOR_STRIP
"""Conservative lower-bound K for wet Loctite 243 / oiled black-oxide steel screws into 6061-T6 aluminum (strip check)."""
NUT_FACTOR_CLAMP = b.NUT_FACTOR_CLAMP
"""Conservative upper-bound K for minimum preload / bending-separation checks."""
THREAD_SHEAR_MPA = b.AL_THREAD_SHEAR_MPA
"""Shear strength of the internal thread, taken as 6061-T6's: RobStride does not publish the output's material."""


def _stacks() -> dict[str, float]:
    return {
        "A03 to arm yaw output": arm.UPPER_ARM_TOP + arm.ROTOR_STEP,
        "A07 to wrist roll output": arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE,
    }


def _all_el05_output_sites() -> dict[str, tuple[float, float, float]]:
    """Every EL05 output_screw() site across robot + bench: (stack, stack_tol, stated_torque_nm)."""
    return {
        "A03 to arm yaw output": (arm.UPPER_ARM_TOP + arm.ROTOR_STEP, b.STACK_TOLERANCE, b.EL05_OUTPUT_TORQUE),
        "A07 to wrist roll output": (arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE, b.STACK_TOLERANCE, b.EL05_OUTPUT_TORQUE),
        "gauge bar to the EL05 output, the bar resting on its three drive pins": (
            bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM,
            bench.BAR_TOL,
            bench.EL05_GAUGE_BAR_TORQUE,
        ),
    }


def _spec(use: str) -> str:
    return next(f.spec for f in assembly.everything().fasteners if f.use == use)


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
    stack, tol, _torque = _all_el05_output_sites()[use]
    return _length(_spec(use)) - (stack + tol) - b.POINT_PITCHES * b.PITCH[BOLTS.thread]


@pytest.mark.parametrize("use", sorted(_all_el05_output_sites()))
def test_el05_output_torque_stays_under_half_the_worst_thread_strip_load(use: str) -> None:
    """OPUS-R9-1 & OPUS-R10-2: every EL05 output_screw site (A03, A07, and bench C3 gauge bar) must stay <= 0.50x
    conservative 6061-T6 strip load at K_STRIP=0.14, and robot EL05 outputs must exceed 330 N bending tension at
    K_CLAMP=0.20."""
    d = b.thread_diameter(BOLTS.thread)
    _stack, _tol, torque_nm = _all_el05_output_sites()[use]
    engagement = _worst_full_thread(use)
    assert engagement >= 0.5 - 1e-6, f"{use}: {engagement:.2f} mm of full thread at worst"
    preload_strip = torque_nm / (NUT_FACTOR_STRIP * d / 1000.0)
    strip = 0.6 * math.pi * d * engagement * THREAD_SHEAR_MPA
    assert preload_strip <= 0.5 * strip + 1e-6, (
        f"{use}: {torque_nm} N·m at K_STRIP={NUT_FACTOR_STRIP} preloads {preload_strip:.0f} N against a {strip:.0f} N "
        f"strip load on {engagement:.2f} mm of full thread"
    )
    if use in _stacks():
        preload_clamp = torque_nm / (NUT_FACTOR_CLAMP * d / 1000.0)
        assert preload_clamp > 330.0, (
            f"{use}: {torque_nm} N·m at K_CLAMP={NUT_FACTOR_CLAMP} preloads only {preload_clamp:.0f} N <= 330 N bending"
        )


def test_all_el05_output_sites_are_audited() -> None:
    """OPUS-R9-1 & OPUS-R10-4: capture every b.output_screw(EL05, ...) call across assembly.everything() directly by
    wrapping b.output_screw (no brittle use-string substring matching) so no EL05 site can ever drop out of the audit."""
    recorded: list[tuple[float, float, float | None, b.FastenerSpec]] = []
    orig = b.output_screw

    def wrap_output(actuator, stack, *args, **kwargs):
        spec = orig(actuator, stack, *args, **kwargs)
        if actuator.model == "EL05":
            recorded.append((float(stack), float(kwargs.get("stack_tol", 0.0)), kwargs.get("torque_nm"), spec))
        return spec

    b.output_screw = wrap_output
    assembly.robot.cache_clear()
    assembly.fixtures.cache_clear()
    assembly.lower_modules.cache_clear()
    try:
        everything = assembly.everything()
    finally:
        b.output_screw = orig

    unique_calls = {(round(s, 4), round(t, 4), tq, str(sp)) for s, t, tq, sp in recorded}
    assert len(unique_calls) == len(_all_el05_output_sites()), (
        f"OPUS-R10-4: EL05 output_screw call count mismatch: calls={sorted(unique_calls)}"
    )
    recorded_specs = {sp for _, _, _, sp in recorded}
    el05_output_uses = {
        f.use
        for f in everything.fasteners
        if isinstance(f.spec, b.FastenerSpec) and f.spec in recorded_specs
    }
    assert el05_output_uses == set(_all_el05_output_sites())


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
    raw = (export.REPO / "docs" / "build.md").read_text()
    text = " ".join(raw.split())
    stated = re.search(r"EL05 output ([\d.]+) N·m", text)
    assert stated, "docs/build.md section 4 must give the EL05 output torque"
    assert float(stated.group(1)) == pytest.approx(b.EL05_OUTPUT_TORQUE), (
        f"docs/build.md says {stated.group(1)} N·m into an EL05 output, cad.lib.build.EL05_OUTPUT_TORQUE is "
        f"{b.EL05_OUTPUT_TORQUE}"
    )
    # NEON-R8-3, CARBON-R8-3, OPUS-R9-1 & OPUS-R10-2: docs/build.md section 4, arm steps 2 & 5, C3 gauge bar, and
    # A03/A07 part notes must state the mandatory EL05 screw length sorting and explicitly keep C3's gauge bar
    # finger-tight (never 0.35 N·m, which would reach 0.74x strip load at K_STRIP=0.14 on 0.60 mm full thread).
    t_str = f"{b.EL05_OUTPUT_TORQUE:g}"
    assert f"M4 into a robot EL05 output {t_str} N·m" in text
    assert "sort A03 and A07 M4x8 screws to 8.0 mm or longer" in text
    assert (
        f"C3's EL05 gauge-bar M4x12 screws are sorted to 12.0 mm or longer and fitted finger-tight only, never {t_str} N·m"
        in text
    )
    assert "C3's gauge-bar screws (RS02, RS00, and EL05): finger-tight only, no torque driver and no Loctite" in text
    arm_section = " ".join(raw.split("### Arm (A01 to A11) and gripper, twice")[1].split("\n### ")[0].split())
    assert (
        f"A07 to the wrist roll EL05 output first (six small-head M4x8 screws, dk 5.5 mm, sorted to 8.0 mm or longer, at {t_str} N·m)"
        in arm_section
    )
    assert f"A03 bolts to its output (six M4x8 socket heads, sorted to 8.0 mm or longer, at {t_str} N·m)" in arm_section
    c3_row = next(line for line in raw.splitlines() if line.startswith("| C3 |"))
    assert "M4x12 screws (sorted to 12.0 mm or longer)" in c3_row
    assert f"finger-tight only (no torque driver, at most ~0.2 N·m, never {t_str} N·m)" in c3_row
    for part_id in ("A03", "A07"):
        part = next(p for p in assembly.robot().parts if p.id == part_id)
        assert any("sorted to 8.0 mm or longer" in note for note in part.notes), (part_id, part.notes)


def test_el05_output_screw_enforces_washer_stack_and_min_full_thread() -> None:
    """CARBON-R8-3, NEON-R9-4, OPUS-R9-1, OPUS-R9-4, NEON-R10-1, CARBON-R10-2 & OPUS-R10-2: unified EL05
    output_screw() must account for spec.washers and ISO 7089 WASHER_TOL['M4'] (±0.10 mm), honor depth / least_depth /
    caller min_full_pitches, remain monotonic across counterbore and stack_tol, reject NaN/inf/non-positive torque_nm,
    and enforce <= 0.50x strip load at K_STRIP=0.14 (>= 0.891 mm full thread at default 0.35 N·m)."""
    from dataclasses import replace

    # At default 0.35 N·m and K_STRIP=0.14 (requiring >= 0.891 mm full thread):
    # stack=5.65 ±0.05 -> min_full = 8 - 5.70 - 1.40 = 0.90 mm >= 0.891 mm passes;
    # stack_tol=0.10 -> min_full = 0.85 mm < 0.891 mm raises;
    # 0.55 mm (5.95 ±0.10) and 0.60 mm (C3 gauge bar 9.85 ±0.15) stacks MUST raise at default 0.35 N·m (OPUS-R9-1).
    ok_spec = b.output_screw(EL05, 5.65, counterbore=True, stack_tol=0.05)
    assert ok_spec.length == 8 and ok_spec.washers == 0
    for too_thin in (
        (5.65, 0.10),
        (5.95, 0.10),
        (bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM, bench.BAR_TOL),
    ):
        with pytest.raises(ValueError, match="full thread"):
            b.output_screw(EL05, too_thin[0], counterbore=True, stack_tol=too_thin[1])

    # C3 gauge-bar stack passes at its explicit finger-tight torque_nm (0.2 N·m -> 0.42x strip at K_STRIP=0.14).
    gauge_ok = b.output_screw(
        EL05,
        bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM,
        counterbore=True,
        stack_tol=bench.BAR_TOL,
        torque_nm=bench.EL05_GAUGE_BAR_TORQUE,
    )
    assert gauge_ok.length == 12 and gauge_ok.washers == 0

    # Open-face stack where socket_head picks a DIN 125 / ISO 7089 M4 washer (0.8 ±0.10 mm):
    # stack=4.85 -> total=5.65 ±0.15 -> deepest=8.29-5.50=2.79 <= 2.80, min_full=8-5.80-1.40=0.80 mm.
    # At default 0.35 N·m (req 0.89 mm), 0.80 mm raises; at torque_nm=0.28 N·m (req 0.71 mm), it passes!
    # At stack=5.10 (min_full=0.55 mm), default 0.35 N·m raises; at stack=4.80, deepest=2.84 > 2.80 raises bottoming!
    washer_ok = b.output_screw(EL05, 4.85, torque_nm=0.28)
    assert washer_ok.length == 8 and washer_ok.washers == 1
    with pytest.raises(ValueError, match="full thread"):
        b.output_screw(EL05, 4.85)
    with pytest.raises(ValueError, match="full thread"):
        b.output_screw(EL05, 5.10)
    with pytest.raises(ValueError, match="bottoms"):
        b.output_screw(EL05, 4.80, torque_nm=0.28)

    # NEON-R9-4: explicit depth override (e.g. deeper measured EL05 thread at C3) must govern the bottoming check.
    deep_10 = b.output_screw(EL05, 5.6, depth=5.0)
    assert deep_10.size == "M4x10" and "sorted to 10.0 mm or longer" in deep_10
    deep_12 = b.output_screw(EL05, 7.6, depth=5.0)
    assert deep_12.size == "M4x12" and "sorted to 12.0 mm or longer" in deep_12

    # NEON-R10-1 (1): open-face vs counterbore monotonicity at depth=5.0 and depth=4.0.
    cb_5 = b.output_screw(EL05, 4.80, depth=5.0, counterbore=True, stack_tol=0.0, torque_nm=0.35)
    open_5 = b.output_screw(EL05, 4.80, depth=5.0, counterbore=False, stack_tol=0.0, torque_nm=0.35)
    assert cb_5.size == "M4x8" and open_5.size == "M4x8" and open_5.washers == 0
    cb_4 = b.output_screw(EL05, 5.82, depth=4.0, counterbore=True, stack_tol=0.0, torque_nm=0.28)
    open_4 = b.output_screw(EL05, 5.82, depth=4.0, counterbore=False, stack_tol=0.0, torque_nm=0.28)
    assert cb_4.size == "M4x8" and open_4.size == "M4x8" and open_4.washers == 0

    # NEON-R10-1 (2): explicit caller min_full_pitches must be honored on EL05, never silently dropped.
    with pytest.raises(ValueError, match="full thread"):
        b.output_screw(EL05, 5.6, counterbore=True, stack_tol=0.05, min_full_pitches=5.0)

    # NEON-R10-1 (3) & OPUS-R10-2: NaN / inf / non-positive torque_nm must raise ValueError immediately.
    for bad_tq in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
        with pytest.raises(ValueError):
            b.output_screw(EL05, 5.95, counterbore=True, stack_tol=0.10, torque_nm=bad_tq)

    # CARBON-R10-2 (a): stack_tol=0.0 and stack_tol=0.05 must agree and select legal washered M4x20 at depth=4.5.
    s_tol0 = b.output_screw(EL05, 16.12, depth=4.5, stack_tol=0.0)
    s_tol5 = b.output_screw(EL05, 16.12, depth=4.5, stack_tol=0.05)
    assert s_tol0 == s_tol5 and s_tol0.size == "M4x20" and s_tol0.washers == 1
    assert s_tol0.count("sorted to") == 1

    # CARBON-R10-2 (b): allow_drawing_depth=False must enforce bolts.least_depth when step_depth < depth.
    el05_step = replace(
        EL05,
        geometry=replace(EL05.geometry, output_bolts=replace(EL05.geometry.output_bolts, step_depth=2.63)),
    )
    with pytest.raises(ValueError, match="bottoms"):
        b.output_screw(el05_step, 18.0, counterbore=True, allow_drawing_depth=False, torque_nm=0.15)

    # CARBON-R10-2 (c): sort_length=True must apply inside screw_fit() so sorted M4x60 is not rejected for -js15.
    s_long = b.output_screw(EL05, 58.0, counterbore=True, stack_tol=0.05, torque_nm=0.15)
    assert s_long.size == "M4x60" and "sorted to 60.0 mm or longer" in s_long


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
