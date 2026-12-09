"""The lever bar a US store sells fits X02's slot, and its clamp screws are computed (R3-BP-8).

At bbffcd1 the slot was cut for a 25 x 6 mm metric bar at 25.3 mm, and the BOM bought it from a hardware store, which
in the US sells 1 x 1/4 in (25.4 x 6.35 mm). The clamp screws were typed in as M5x16.
"""

from __future__ import annotations

import re

import pytest
import yaml

from cad import bench
from cad.lib import build as b
from tools import bom

pytestmark = pytest.mark.cad

US_BAR = (25.4, 6.35)
"""1 x 1/4 in 6061 flat bar, mm."""


def _slot_width(x_at: float = 24.0) -> float:
    """Probe X02 across the slot at clamp-pedestal `x_at`, just under its top face."""
    solid = bench.lever_adapter().solid
    y = float(b.at(bench.F_MOUNT, (0.0, 0.0, bench.RS03.geometry.output_height + bench.ADAPTER))[1]) - 0.5
    width = 0.0
    for step in range(1, 400):
        dz = step * 0.05
        probe = b.box((x_at - 1.0, y - 0.1, bench.AXIS_Z - dz), (x_at + 1.0, y + 0.1, bench.AXIS_Z + dz))
        if solid.intersect(probe).Volume() > 1e-6:
            return width
        width = 2 * dz
    return width


def test_a_one_by_quarter_inch_bar_fits_the_slot() -> None:
    assert bench.BAR[0] >= US_BAR[0] - 1e-6 and bench.BAR[1] >= US_BAR[1] - 1e-6, bench.BAR
    for x_at in (-24.0, 24.0):
        width = _slot_width(x_at)
        assert US_BAR[0] + 0.2 <= width <= US_BAR[0] + 0.6, f"slot at x={x_at}: {width:.2f} mm for a {US_BAR[0]} mm bar"


def test_the_bom_buys_the_bar_the_slot_is_cut_for() -> None:
    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    assert "1 x 1/4 in" in items["lever-bar"]["name"], items["lever-bar"]["name"]


def test_the_bar_clamp_screws_are_computed() -> None:
    spec = next(f.spec for f in bench.build().fasteners if f.use == "flat bar to X02")
    assert spec == b.socket_head("M5", bench.BAR[1], bench.BAR_INSERT, min_engagement_diameters=0.5), spec
    length = int(re.search(r"M5x(\d+)", spec).group(1))
    washer = b.WASHER_THICKNESS["M5"] if "washer" in spec else 0.0
    engagement = length - bench.BAR[1] - washer
    assert 0.5 * 5.0 <= engagement <= bench.BAR_INSERT - b.BOTTOM_CLEARANCE + 1e-6, f"{spec}: {engagement:.2f} mm"
