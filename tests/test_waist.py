"""The waist as a builder assembles it, measured on the built parts: each lower module's listed tab screw runs
through its clinch nut, the screw tips hit nothing, and SendCutSend can press the nuts where they are drawn."""

from __future__ import annotations

import re

import cadquery as cq
import pytest

from cad import assembly, check, leg, waist
from cad.lib import build as b
from cad.lib.part import Assembly, Part
from spec.kinematics import BASE
from tools import fixtures

pytestmark = pytest.mark.cad

TOP_PLATES = {"legs": "P02", "stand": "S01", "wheels": "W02"}


def _module(name: str) -> Assembly:
    return assembly.robot() if name == "legs" else assembly.lower_modules()[name]


def _plate(name: str) -> Part:
    return next(p for p in _module(name).parts if p.id == TOP_PLATES[name])


def _tip_below(name: str) -> float:
    """How far the module's listed tab screw reaches under its top plate, from the fastener list and the plate."""
    plate_id = TOP_PLATES[name]
    specs = [f.spec for f in _module(name).fasteners if f.use.startswith(f"T01 tabs into {plate_id}")]
    assert len(specs) == 1, f"the {name} module must list exactly one tab screw for {plate_id}, found {specs}"
    length = int(re.search(r"M4x(\d+)", specs[0]).group(1))
    washer = b.WASHER_THICKNESS["M4"] if "washer" in specs[0] else 0.0
    return length - waist.TAB - washer - _plate(name).solid.BoundingBox().zlen


@pytest.mark.parametrize("name", sorted(TOP_PLATES))
def test_the_listed_tab_screw_runs_through_the_whole_nut(name: str) -> None:
    tip = _tip_below(name)
    assert tip >= waist.NUT_BELOW, (
        f"the {name} tab screw ends {tip:.2f} mm under {TOP_PLATES[name]}, short of the nut's far end at "
        f"{waist.NUT_BELOW:.2f} mm: the torso would hang on part of a thread"
    )


@pytest.mark.parametrize("name", sorted(TOP_PLATES))
def test_the_tab_screw_tips_hit_nothing_under_the_plate(name: str) -> None:
    plate = _plate(name)
    box = plate.solid.BoundingBox()
    tip = _tip_below(name)
    items = assembly.placed_items() if name == "legs" else assembly.place(_module(name))
    below = [item for item in items if item.link == BASE and item.part_id != plate.id]
    for x, y in waist.SCREWS:
        screw = b.cylinder((x, y, box.zmin), (x, y, box.zmin - tip), 4.0)
        for item in below:
            gap = screw.distance(item.clash_solid)
            assert gap > 0.5, (
                f"the tab screw at ({x}, {y}) under {plate.id} comes {gap:.2f} mm from {item.label}"
            )


@pytest.mark.parametrize("name", sorted(TOP_PLATES))
def test_every_clinch_nut_sits_its_least_edge_distance_inside_the_plate(name: str) -> None:
    plate = _plate(name)
    top = max(plate.solid.Faces(), key=lambda face: face.Center().z)
    outline, z = top.outerWire(), top.Center().z
    for x, y in waist.SCREWS:
        edge = cq.Vertex.makeVertex(x, y, z).distance(outline)
        assert edge >= waist.NUT_EDGE, (
            f"the clinch nut at ({x}, {y}) is {edge:.2f} mm from {plate.id}'s edge; SendCutSend needs "
            f"{waist.NUT_EDGE:.2f} mm and rejects or bulges it closer"
        )


def test_the_nuts_and_tab_screw_tips_under_p02_clear_the_legs_over_the_hip_yaw_range() -> None:
    """cad.check sweeps the hip yaws against the nuts and tips under P02 (review 2026-12-01, TKM-2; check 2026-12-02,
    CRS-6), using the tip the legs are built around: that must be the listed tab screw's, and the leg hanger plate's
    screws must reach no further."""
    tip = _tip_below("legs")
    assert leg.WAIST_TIP == pytest.approx(tip), (
        f"L01 is hung for a {leg.WAIST_TIP:.2f} mm tip; the listed screw reaches {tip:.2f}"
    )
    hanger = fixtures.hanger_screw().tip_below(_plate("legs").solid.BoundingBox().zlen)
    assert hanger <= tip + 1e-6, (
        f"the leg hanger plate's screws reach {hanger:.2f} mm under P02, past the tab screws' {tip:.2f}"
    )
    assert check.waist_problems() == []


@pytest.mark.parametrize("name", ["legs", "stand", "wheels"])
def test_every_waist_tab_screw_meets_worst_case_engagement_tolerances(name: str) -> None:
    """NEON-R3-6 & OPUS-R4-2: Every lower module (P02, S01, W02) must satisfy worst-case -js15 screw tolerance,
    ASTM B209 sheet tolerances (TAB_TOL + PLATE_TOL + WASHER_TOL if washered), and PEM S-M4-0 T_max (2.25 mm) with
    >= 2.5 full pitches past a 2P point chamfer — no silent waiver on the legs module P02 that carries walking and
    hoist-catch loads."""
    plate_id = TOP_PLATES[name]
    plate = _plate(name)
    thickness = plate.solid.BoundingBox().zlen
    specs = [f.spec for f in _module(name).fasteners if f.use.startswith(f"T01 tabs into {plate_id}")]
    assert len(specs) == 1
    length = int(re.search(r"M4x(\d+)", specs[0]).group(1))
    has_washer = "washer" in specs[0]
    washer = b.WASHER_THICKNESS["M4"] if has_washer else 0.0
    washer_tol = b.WASHER_TOL["M4"] if has_washer else 0.0
    if name in ("stand", "wheels"):
        assert length == 14, f"NEON-R3-6: expected M4x14 on {plate_id} (6.35 mm), got {specs[0]}"
    assert hasattr(waist, "NUT_BELOW_MAX") and hasattr(waist, "TAB_TOL") and hasattr(waist, "PLATE_TOL")
    assert hasattr(waist, "plate_tol")
    ptol = waist.plate_tol(thickness)
    tip_min = (
        length
        - b.length_tolerance(length)
        - (waist.TAB + waist.TAB_TOL)
        - (washer + washer_tol)
        - (thickness + ptol)
    )
    assert tip_min >= waist.NUT_BELOW_MAX - 1e-6, (
        f"OPUS-R4-2: {specs[0]} on {plate_id} reaches only {tip_min:.3f} mm at worst case (< T_max {waist.NUT_BELOW_MAX})"
    )
    assert hasattr(waist, "NUT_BELOW_MIN") and hasattr(waist, "NUT_SHANK_MIN")
    full_threads = min(
        waist.NUT_SHANK_MIN + waist.NUT_BELOW_MIN,
        waist.NUT_SHANK_MIN + tip_min - b.POINT_PITCHES * b.PITCH["M4"],
    )
    assert full_threads >= 2.5 * b.PITCH["M4"] - 1e-6, (
        f"OPUS-R4-2/W4-IMPR-1: {specs[0]} on {plate_id} engages only {full_threads / b.PITCH['M4']:.2f} full pitches (< 2.5P)"
    )
