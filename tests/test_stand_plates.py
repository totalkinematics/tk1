"""The stand and wheeled-base corner brackets: their holes are cut in every column plate and their screws stay legal."""

from __future__ import annotations

import re

import pytest

from cad import stand, wheels
from cad.lib import build as b

pytestmark = pytest.mark.cad


def _open(solid, z0: float, z1: float, diameter: float = b.SCREWS["M8"].clearance - 0.1) -> bool:
    probes = [b.cylinder((x, y, z0), (x, y, z1), diameter) for x, y in stand.bracket_points()]
    return all(solid.intersect(p).Volume() < 1e-6 for p in probes)


def test_stand_and_wheeled_base_plates_have_the_bracket_holes() -> None:
    z1 = stand.waist.WAIST_Z
    assert _open(stand.top_plate(bracket_holes=True).solid, z1 - stand.PLATE - 0.5, z1 + 0.5)
    assert _open(stand.base_plate().solid, stand.S02_Z0 - 0.5, stand.S02_Z0 + stand.PLATE + 0.5)
    assert _open(
        stand.top_plate("W02", "Wheeled base top plate", bracket_holes="clearance").solid,
        z1 - stand.PLATE - 0.5,
        z1 + 0.5,
    )
    assert _open(wheels.chassis_plate().solid, wheels.CHASSIS_Z0 - 0.5, wheels.CHASSIS_Z1 + 0.5)
    uncut = stand.top_plate("S01", "Stand top plate", bracket_holes=False).solid
    probe = b.cylinder((0.0, stand.bracket_points()[0][1], z1 - 3.0), (0.0, stand.bracket_points()[0][1], z1 - 2.0), 1.0)
    assert uncut.intersect(probe).Volume() > 0.0, "bracket_holes=False must leave the plate uncut"


def test_the_bracket_holes_clear_the_waist_clinch_nuts_and_the_column() -> None:
    head = b.SCREWS["M8"].countersink / 2
    for x, y in stand.bracket_points():
        assert abs(y) - head >= stand.COLUMN / 2, "a countersink reaches the column"
        for sx, sy in stand.waist.SCREWS:
            gap = ((x - sx) ** 2 + (y - sy) ** 2) ** 0.5 - head - stand.waist.NUT_HOLE / 2
            assert gap >= 2.0, f"the bracket hole at ({x}, {y}) is {gap:.1f} mm from a clinch nut"


@pytest.mark.parametrize("builder", [stand.build, wheels.build])
def test_the_bracket_screws_run_through_their_nuts(builder) -> None:
    specs = [f.spec for f in builder().fasteners if "plate legs" in f.use]
    assert len(specs) == 1, specs
    assert "M8 nyloc nut" in specs[0], f"expected M8 nyloc through-bolt, got {specs[0]}"
    length = int(re.search(r"M8x(\d+)", specs[0]).group(1))
    washer = b.WASHER_THICKNESS["M8"] if "washer" in specs[0] else 0.0
    beyond = length - b.length_tolerance(length) - stand.PLATE - stand.BRACKET_WALL - washer - b.NYLOC_HEIGHT["M8"]
    assert beyond >= b.NUT_RUN_OUT * b.PITCH["M8"] - 1e-6, f"{specs[0]} stands only {beyond:.2f} mm past its nut"
