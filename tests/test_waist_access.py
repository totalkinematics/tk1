"""The rear tab screws can be reached on every lower module (struct S-12).

On legs, each hip yaw RS02 stands inside the torso and closes the path from the front to the rear tab screws, so the
back stays open under the battery tray (torso.REAR_OPEN_Z). A 3 mm L-key goes in from behind: its short leg stands in
the screw's socket and its long leg runs out level through the slot. Nothing of the robot may be in that path.
"""

from __future__ import annotations

import cadquery as cq
import pytest

from cad import assembly, leg, torso, waist
from cad.lib import build as b

pytestmark = pytest.mark.cad

HEAD = 4.0
"""ISO 4762 M4 socket head height k, mm."""
KEY = 3.6
"""The envelope of a 3 mm hex key: 3.46 mm across corners, plus a little."""
SHORT_LEG = 18.0
"""How far the key's long leg runs above the head: the short leg of a 3 mm L-key is about 20 mm."""
OUTSIDE = 40.0
"""How far behind the torso the long leg reaches, where a hand holds it."""


def _head_top() -> float:
    washer = b.WASHER_THICKNESS["M4"] if leg.WAIST_SCREW.washer else 0.0
    return torso.PELVIS_Z1 + waist.TAB + washer + HEAD


def _key(x: float, y: float) -> cq.Shape:
    head_top = _head_top()
    rise = head_top + SHORT_LEG
    short = cq.Solid.makeCylinder(KEY / 2, SHORT_LEG, cq.Vector(x, y, head_top), cq.Vector(0, 0, 1))
    length = x - (-torso.HALF_DEPTH - OUTSIDE)
    long = cq.Solid.makeCylinder(KEY / 2, length, cq.Vector(x, y, rise), cq.Vector(-1, 0, 0))
    return short.fuse(long)


@pytest.mark.parametrize("screw", [s for s in waist.SCREWS if s[0] < 0], ids=lambda s: f"y{s[1]:+.0f}")
def test_a_hex_key_reaches_each_rear_tab_screw_from_behind_on_legs(screw: tuple[float, float]) -> None:
    key = _key(*screw)
    hits = []
    for item, shape in assembly.world_shapes({}):
        volume = key.intersect(shape).Volume()
        if volume > 1e-3:
            hits.append(f"{item.label} ({volume:.1f} mm3)")
    assert not hits, f"the key to the rear tab screw at {screw} hits {', '.join(hits)}"


def test_the_slot_is_under_the_battery_tray() -> None:
    head_top = _head_top()
    assert head_top + SHORT_LEG + KEY / 2 < torso.REAR_OPEN_Z < torso.TRAY_Z["battery"]
