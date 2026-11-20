"""The top half on its stand takes a push at the shoulder (R3-ST-6), and the stand holds the waist at working height
with whatever it stands on counted (R3-ST-7).

At bbffcd1 the stand stood on four rubber feet at +-155 mm, modelled as a 0.1 mm box with no height: a 15 to 22 N push
at the shoulder tipped the top half over, and the feet lifted the waist above working_height.
"""

from __future__ import annotations

import cadquery as cq
import numpy as np
import pytest

from cad import assembly, stand, torso, waist
from cad.check import REACH_POSE, default_pose
from cad.lib import build as b
from spec.kinematics import link_transforms
from spec.robot import GRIP

pytestmark = pytest.mark.cad

G = 9.81
PUSH_N = 30.0
"""The least horizontal push at shoulder height, N, that may tip the top half on its stand."""
PAYLOAD_KG = 0.5
"""The heaviest object a skill grasps, in the left hand."""


def _centre(shape: cq.Shape) -> np.ndarray:
    solids = shape.Solids()
    if not solids:
        box = shape.BoundingBox()
        return np.array([(box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2, (box.zmin + box.zmax) / 2])
    volumes = [s.Volume() for s in solids]
    centres = [cq.Shape.centerOfMass(s) for s in solids]
    return sum(np.array([c.x, c.y, c.z]) * v for c, v in zip(centres, volumes, strict=True)) / sum(volumes)


def _stand():
    return assembly.lower_modules()["stand"]


def _mass_and_centre(angles) -> tuple[float, np.ndarray]:
    modules = (assembly.top(), _stand())
    items = tuple(item for module in modules for item in assembly.place(module))
    total, moment = 0.0, np.zeros(3)
    for item, shape in assembly.world_shapes(angles, items=items):
        total += item.mass
        moment += item.mass * _centre(shape)
    poses = link_transforms(angles)
    for module in modules:
        for fastener in assembly.fastener_masses(module):
            m = assembly.link_matrix_mm(poses[fastener.link])
            total += fastener.mass
            moment += fastener.mass * (m[:3, :3] @ np.array(fastener.point) + m[:3, 3])
    hand = assembly.link_matrix_mm(poses["left_hand"])
    grip = hand[:3, :3] @ (np.array(GRIP) * 1000.0) + hand[:3, 3]
    total += PAYLOAD_KG
    moment += PAYLOAD_KG * grip
    return total, moment / total


def _floor_contact() -> tuple[np.ndarray, np.ndarray]:
    """x and y extents of everything in the stand that rests on the floor."""
    boxes = [shape.BoundingBox() for _, shape in assembly.world_shapes({}, items=assembly.place(_stand()))]
    on_floor = [box for box in boxes if box.zmin <= stand.FLOOR_Z + 0.05]
    assert on_floor, "nothing in the stand rests on the floor"
    lo = np.array([min(box.xmin for box in on_floor), min(box.ymin for box in on_floor)])
    hi = np.array([max(box.xmax for box in on_floor), max(box.ymax for box in on_floor)])
    return lo, hi


@pytest.mark.parametrize("pose", ["arms down", "reach"])
def test_the_top_half_on_its_stand_takes_a_30_n_push_at_the_shoulder(pose: str) -> None:
    angles = default_pose() if pose == "arms down" else {**default_pose(), **REACH_POSE}
    mass, centre = _mass_and_centre(angles)
    lo, hi = _floor_contact()
    height = torso.SHOULDER_Z - stand.FLOOR_Z
    margins = {
        "forward": hi[0] - centre[0],
        "back": centre[0] - lo[0],
        "left": hi[1] - centre[1],
        "right": centre[1] - lo[1],
    }
    pushes = {name: mass * G * margin / height for name, margin in margins.items()}
    weak = {name: round(push, 1) for name, push in pushes.items() if push < PUSH_N}
    assert not weak, f"{pose}: {mass:.2f} kg tips under a push at the shoulder of (N) {weak}"


def test_the_stand_stands_on_the_floor_and_holds_the_waist_at_working_height() -> None:
    shapes = assembly.world_shapes({}, items=assembly.place(_stand()))
    assert min(shape.BoundingBox().zmin for _, shape in shapes) == pytest.approx(stand.FLOOR_Z, abs=0.05)
    s02 = next(part for part in _stand().parts if part.id == "S02")
    assert s02.solid.BoundingBox().zmin == pytest.approx(stand.FLOOR_Z + stand.BOARD, abs=0.05)
    assert stand.COLUMN_LENGTH == round(waist.WAIST_Z - stand.PLATE - (stand.FLOOR_Z + stand.BOARD + stand.PLATE))


def test_the_column_screw_head_clears_the_floor() -> None:
    """The M8 socket head under S02 stands 8 mm proud: the board is thicker, and its centre hole clears the head."""
    assert stand.BOARD >= b.SCREWS["M8"].head_height + 1.0
    assert stand.BOARD_HOLE >= b.SCREWS["M8"].head + 1.0
