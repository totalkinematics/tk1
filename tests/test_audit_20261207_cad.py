"""Regression tests for the 2026-12-07 full audit (`tk1-cad-spec` + `CROSS-08`)."""

from __future__ import annotations

import pytest

from cad.lib import build as b
from cad.lib.fastener_mass import unit_mass
from spec.actuators import RS06

pytestmark = pytest.mark.cad


# --- TK1-SPEC-CAD-15, TK1-SPEC-CAD-20, CROSS-08: cad/lib/build.py fastener helpers ---


def test_screw_fit_guards_worst_case_bottoming() -> None:
    """TK1-SPEC-CAD-15: screw_fit must reject screws that bottom at longest js15 + stack_tol."""
    # X02 (6.0) + X10 (7.35) = 13.35 mm against RS06 STEP depth 4.7 mm with 0.40 mm print tolerance:
    # bare M4x18 engages 4.65 mm nominal and 5.40 mm worst-case (0.70 mm bottomed), so it must be rejected.
    with pytest.raises(ValueError):
        b.screw_fit("M4", 13.35, 4.7, washer_allowed=False, min_engagement_diameters=0.9, stack_tol=0.40)
    # On a DIN 125 washer (0.8 mm), M4x18 engages 3.85 mm nominal and 4.60 mm worst-case (<= 4.7 mm).
    length, washer = b.screw_fit("M4", 13.35, 4.7, washer_allowed=True, min_engagement_diameters=0.9, stack_tol=0.40)
    assert (length, washer) == (18, True)
    # Even with stack_tol=0.0, worst-case js15 reach must stay within depth - MIN_BOTTOM_GAP.
    length2, washer2 = b.screw_fit("M3", 20.55, 5.0, washer_allowed=True)
    stack = 20.55 + (b.WASHER_THICKNESS["M3"] if washer2 else 0.0)
    assert length2 + b.length_tolerance(length2) - stack <= 5.0 - b.MIN_BOTTOM_GAP + 1e-6


def test_output_screw_refuses_silent_fallback_to_drawing_depth() -> None:
    """TK1-SPEC-CAD-15: output_screw must not silently fall back from least_depth to drawing depth."""
    with pytest.raises(ValueError):
        b.output_screw(RS06, 7.628)
    spec = b.output_screw(RS06, 7.628, allow_drawing_depth=True)
    assert "M4x12" in spec


def test_dowel_fit_note_supports_located_and_three_pin() -> None:
    """TK1-SPEC-CAD-9: dowel_fit_note emits either 2-pin round+slot+free or 3-pin F7 callout."""
    located = b.dowel_fit_note(4.0, located=True)
    assert "4 F7" in located and "slot" in located and "takes no dowel" in located
    three_pin = b.dowel_fit_note(4.0, located=False)
    assert "4 F7" in three_pin and "all three dowel holes" in three_pin and "slot" not in three_pin


def test_computed_fastener_helpers_and_masses() -> None:
    """TK1-SPEC-CAD-1, TK1-SPEC-CAD-7, TK1-SPEC-CAD-20, CROSS-08."""
    cam = b.through_bolt("M2", 3.0 + 1.6, washer_under_nut=True, washer_under_head=True, head="pan", nut="plain")
    assert "M2x8" in cam and "M2 nut" in cam and "two DIN 125 washers" in cam
    assert unit_mass(cam) > 0.0

    foot = b.through_bolt("M5", 30.35, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc")
    assert "ISO 4762 M5x40" in foot and "M5 nyloc nut" in foot and "two DIN 125 washers" in foot
    assert unit_mass(foot) > 0.0

    st = b.self_tapping("M2", 3.0, min_depth=2.5, max_depth=5.0)
    assert st == "M2x6 self-tapping pan head"
    assert unit_mass(st) > 0.0

    axle = b.axle_screw("M6", 8.0, 6.35, 3.5)
    assert axle == "ISO 4762 M6x16 socket head, 12.9"
    with pytest.raises(ValueError):
        b.axle_screw("M6", 8.0, 6.35, 1.5)

    zpin = b.zero_pin(4.0, (11.825, 9.128, 11.925))
    assert zpin == "ISO 2338 dowel pin 4 h8 x 16, used as a removable zero pin"
    assert unit_mass(zpin) > 0.0

    nylon = b.nylon_pan_head("M3", 1.6, 5.0)
    assert nylon == "M3x6 nylon pan head"
    assert 0.0 < unit_mass(nylon) < 0.0005
