"""The waist: where the top module meets a lower module. Legs, the wheeled base and the stand all present it.

The torso's side pans end in four tabs that bolt down onto the lower module's top plate. Each lower module cuts
the same four holes, from here, for PEM CLS-M4-2 steel clinch nuts, so the threads outlast many swaps. The plate
whose top face is the waist plane carries the base frame at the height its module holds it.
"""

from __future__ import annotations

from cad.lib import build as b
from spec.robot import DIMENSIONS

WAIST_Z = DIMENSIONS.waist * 1000.0
"""The waist plane in the base frame, mm. tests/test_modules.py holds the pelvis plate's top face to it."""
SCREWS = tuple((x, side * y) for side in (1.0, -1.0) for x, y in ((46.5, 113.0), (-46.5, 113.0)))
"""Where the side pans' four tab screws land, mm in the base frame."""
CLINCH_HOLE = 5.4
"""PEM CLS-M4-2 mounting hole. SendCutSend installs the nuts."""
SCREW = "ISO 7380 M4x8 button head, 10.9"
"""Through a side-pan tab (2 mm) into a clinch nut."""


def screw_holes(top: float, thickness: float) -> list:
    """The four clinch-nut holes, through a plate whose top face is at `top`."""
    return [
        b.through_hole((x, y, top - thickness - 0.5), (0.0, 0.0, 1.0), CLINCH_HOLE, reach=thickness + 1.0)
        for x, y in SCREWS
    ]
