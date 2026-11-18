"""The dump resistor as the builder fits it: on the right side pan above the compute tray, far from the packs,
touching nothing but the pan, on solid sheet, with screws that run through their nuts."""

from __future__ import annotations

import math
import re

import pytest

from cad import assembly, torso
from cad.lib import build as b
from spec.kinematics import BASE

pytestmark = pytest.mark.cad

RESISTOR = "pre-charge resistor"


def _base_items() -> list:
    return [item for item in assembly.placed_items() if item.link == BASE]


def _resistor(items: list):
    found = [item for item in items if item.label.startswith(RESISTOR)]
    assert len(found) == 1, [item.label for item in found]
    return found[0]


def test_the_resistor_is_far_from_both_packs() -> None:
    items = _base_items()
    resistor = _resistor(items)
    packs = [item for item in items if item.label.startswith("battery")]
    assert len(packs) == 2
    for pack in packs:
        gap = resistor.clash_solid.distance(pack.clash_solid)
        assert gap >= 80.0, f"the dump resistor is {gap:.0f} mm from {pack.label}: it reaches 200 C at its hot spot"


def test_the_resistor_touches_nothing_but_its_side_pan() -> None:
    items = _base_items()
    resistor = _resistor(items)
    for item in items:
        if item is resistor or (item.part_id == "T01" and "right" in item.label):
            continue
        gap = resistor.clash_solid.distance(item.clash_solid)
        assert gap > 0.5, f"the dump resistor comes {gap:.2f} mm from {item.label}"


def test_the_side_pan_is_solid_under_the_resistor_flange() -> None:
    """The flange conducts its heat into the pan, so no lightening window may open under it."""
    pan = torso.side_pan().solid
    half = torso.RESISTOR_LENGTH / 2
    reach = torso.RESISTOR_FLANGE_WIDTH / 2
    slab = b.box((-half, torso.WEB_IN, torso.RESISTOR_Z - reach), (half, torso.WEB_OUT, torso.RESISTOR_Z + reach))
    holes = len(torso.RESISTOR_HOLES) * math.pi * (b.SCREWS["M3"].clearance / 2) ** 2 * torso.SHEET
    assert pan.intersect(slab).Volume() == pytest.approx(slab.Volume() - holes, rel=0.01)


def test_the_resistor_screws_run_through_their_nuts() -> None:
    specs = [f.spec for f in torso.build().fasteners if "dump resistor" in f.use]
    assert len(specs) == 1, specs
    length = int(re.search(r"M3x(\d+)", specs[0]).group(1))
    washer = b.WASHER_THICKNESS["M3"] if "washer" in specs[0] else 0.0
    beyond = length - torso.SHEET - torso.RESISTOR_FLANGE - washer - b.NYLOC_HEIGHT["M3"]
    assert beyond >= b.NUT_RUN_OUT * b.PITCH["M3"] - 1e-6, f"{specs[0]} stands only {beyond:.2f} mm past its nut"
