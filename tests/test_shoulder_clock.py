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
from spec.actuators import RS02
from spec.kinematics import BASE

pytestmark = pytest.mark.cad


def test_the_socket_faces_rearward_and_down() -> None:
    left_socket = torso.F_SHOULDER[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert left_socket[0] < -0.3 and left_socket[2] < -0.5, f"left socket points {np.round(left_socket, 2)}"
    right_socket = torso.F_SHOULDER_RIGHT[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert right_socket[0] < -0.05 and right_socket[2] < -0.95, f"right socket points {np.round(right_socket, 2)}"
    # W4 MAJOR-1: both left and right shoulder frames are proper right-handed rotations (det = +1)
    # and all 9 asymmetric RS02 body bolts on the right side align with mirrored T01_R/T03_R to < 1e-6 mm.
    assert np.linalg.det(torso.F_SHOULDER[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    assert np.linalg.det(torso.F_SHOULDER_RIGHT[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    pts_l = b.circle_points(torso.F_SHOULDER, RS02.geometry.body_bolts)
    pts_l_mir = [(p[0], -p[1], p[2]) for p in pts_l]
    pts_r = b.circle_points(torso.F_SHOULDER_RIGHT, RS02.geometry.body_bolts)
    max_err = max(min(float(np.linalg.norm(np.subtract(pr, pl))) for pl in pts_l_mir) for pr in pts_r)
    assert max_err < 1e-6, f"W4 MAJOR-1: right real RS02 bolts miss T01_R by {max_err:.4f} mm"


def test_no_body_screw_reaches_the_doubler_flat() -> None:
    cone = b.SCREWS["M3"].countersink
    for frame in (torso.F_SHOULDER, torso.F_SHOULDER_RIGHT):
        tops = [float(p[2]) + cone / 2 for p in b.circle_points(frame, RS02.geometry.body_bolts)]
        assert max(tops) < torso.T03_FLAT_Z, (
            f"a countersink reaches z {max(tops):.2f}, T03's flat is at {torso.T03_FLAT_Z:.2f}"
        )


def test_the_plug_keep_out_meets_nothing() -> None:
    """Both sides use real right-handed SO(3) shoulder frames (213.9 deg left, 186.1 deg right; W4 MAJOR-1)."""
    hits = []
    for side_name, side in (("left", 1.0), ("right", -1.0)):
        keep_out = torso.shoulder_plug_keep_out(side)
        for item in assembly.placed_items():
            if item.link != BASE or (
                item.component is not None and item.component.key.startswith("RS02 shoulder pitch")
            ):
                continue
            overlap = b.volume(keep_out.intersect(item.clash_solid))
            if overlap > 1e-3:
                hits.append((side_name, item.label, round(overlap, 1)))
    assert not hits, f"the shoulder plug's keep-out meets {hits}"
