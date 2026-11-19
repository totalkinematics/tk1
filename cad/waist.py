"""The waist: where the top module meets a lower module. Legs, the wheeled base and the stand all present it.

The torso's side pans end in four tabs that bolt down onto the lower module's top plate. Each lower module cuts
the same four holes, from here, for steel clinch nuts that SendCutSend presses in from below, so the threads outlast
many swaps. The top plates differ in thickness, so each module lists its own tab screws, computed here from its
plate and the nut. The plate whose top face is the waist plane carries the base frame at the height its module holds
it.
"""

from __future__ import annotations

from dataclasses import dataclass

from cad.lib import build as b
from cad.lib.part import Fastener
from spec.robot import DIMENSIONS

INCH = 25.4
WAIST_Z = DIMENSIONS.waist * 1000.0
"""The waist plane in the base frame, mm. tests/test_modules.py holds the pelvis plate's top face to it."""
SCREWS = tuple((x, side * y) for side in (1.0, -1.0) for x, y in ((44.5, 113.0), (-44.5, 113.0)))
"""Where the side pans' four tab screws land, mm in the base frame: 7.5 mm in from the top plates' front and back
edges, past the nut's least edge distance. tests/test_waist.py measures it on every plate."""
TAB = 0.125 * INCH
"""The side pans' sheet, mm, which their tabs are bent from: 0.125 in 5052 (struct S-7, S-11). cad.torso reads it."""

NUT_SKU = "PEM S-M4-0"
NUT = f"{NUT_SKU} self-clinching nut, installed by SendCutSend"
"""SendCutSend's M4 clinch nut for aluminium. The dimensions below are from their hardware catalog (2026-11-18)."""
NUT_HOLE = 0.212 * INCH
"""H, the hole it is pressed into."""
NUT_EDGE = 0.272 * INCH
"""K, the least distance from the hole's centre to a cut edge."""
NUT_BELOW = 0.079 * INCH
"""T, how far the nut stands out under the plate once pressed in from below. Its thread ends there."""


@dataclass(frozen=True)
class TabScrew:
    length: int
    stack: float
    """What the head clamps: the tab or hanger plate, and the washer if there is one."""
    washer: bool = False

    @property
    def spec(self) -> str:
        return f"ISO 4762 M4x{self.length} socket head, 12.9" + (
            ", on a DIN 125 washer" if self.washer else ""
        )

    def tip_below(self, plate: float) -> float:
        """How far the tip reaches under the underside of a `plate`-thick top plate, mm."""
        return self.length - self.stack - plate


def tab_screw(grip: float, plate: float, washer: bool = False) -> TabScrew:
    """The shortest standard M4 that clamps `grip` and runs out through the far end of the nut under `plate`.

    Running through the whole nut engages all of its thread, whatever the length of its shank, which the catalog
    does not give.
    """
    stack = grip + (b.WASHER_THICKNESS["M4"] if washer else 0.0)
    for length in b.STANDARD_LENGTHS:
        screw = TabScrew(length, stack, washer)
        if screw.tip_below(plate) >= NUT_BELOW:
            return screw
    raise ValueError(f"no standard M4 runs through a clinch nut under {plate} mm with {grip} mm of grip")


def fasteners(plate_id: str, plate: float) -> list[Fastener]:
    """The tab screws and clinch nuts of one lower module, whose top plate `plate_id` is `plate` mm thick."""
    return [
        Fastener(tab_screw(TAB, plate).spec, 4, f"T01 tabs into {plate_id}'s clinch nuts", sided=False, on=plate_id),
        Fastener(NUT, 4, f"{plate_id}, for the torso's tab screws", sided=False, on=plate_id),
    ]


def screw_holes(top: float, thickness: float) -> list:
    """The four clinch-nut holes, through a plate whose top face is at `top`."""
    return [
        b.through_hole((x, y, top - thickness - 0.5), (0.0, 0.0, 1.0), NUT_HOLE, reach=thickness + 1.0)
        for x, y in SCREWS
    ]
