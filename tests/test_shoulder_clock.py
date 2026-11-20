"""The shoulder pitch RS02 is clocked: socket rearward and down, no body screw at the top (R3-ST-11).

T01 and T03 are cut to the housing, so any angle is available. At bbffcd1 the socket faced up, 11 mm under T02 (round 2,
SR2-7), and one body screw sat at the top of the circle, under the lift screw's head (R3-ST-1). Round 2's renders put
every RobStride socket on the side of the rear cover, at the model's +X.
"""

from __future__ import annotations

import numpy as np
import pytest

from cad import assembly, torso
from cad.lib import build as b
from cad.lib.part import mirrored
from spec.actuators import RS02
from spec.kinematics import BASE

pytestmark = pytest.mark.cad


def test_the_socket_faces_rearward_and_down() -> None:
    socket = torso.F_SHOULDER[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert socket[0] < -0.3 and socket[2] < -0.5, f"socket points {np.round(socket, 2)} (x forward, z up)"


def test_no_body_screw_reaches_the_doubler_flat() -> None:
    cone = b.SCREWS["M3"].countersink
    tops = [float(p[2]) + cone / 2 for p in b.circle_points(torso.F_SHOULDER, RS02.geometry.body_bolts)]
    assert max(tops) < torso.T03_FLAT_Z, (
        f"a countersink reaches z {max(tops):.2f}, T03's flat is at {torso.T03_FLAT_Z:.2f}"
    )


def test_the_plug_keep_out_meets_nothing() -> None:
    """Both sides: the right pan carries the dump resistor, which the left does not."""
    left = torso.shoulder_plug_keep_out()
    hits = []
    for side, keep_out in (("left", left), ("right", mirrored(left))):
        for item in assembly.placed_items():
            if item.link != BASE or (item.component is not None and item.component.key == "RS02 shoulder pitch"):
                continue
            overlap = b.volume(keep_out.intersect(item.clash_solid))
            if overlap > 1e-3:
                hits.append((side, item.label, round(overlap, 1)))
    assert not hits, f"the shoulder plug's keep-out meets {hits}"
