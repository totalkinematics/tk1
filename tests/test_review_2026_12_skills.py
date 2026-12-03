"""walk_to's obstacle checks stand on the floor (review 2026-12-01, TKS-2 and TKS-4).

The old forward check took the 2nd percentile of the middle third of the depth image along the camera's axis: from
1 m up and 25 degrees down it never saw anything under about 0.75 m, the work table included. Backing up it read the
middle third of the phone's LiDAR, which looks level from the head: nothing under about 1 m, nothing with the head down.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.model import Prop
from sim.world import SimRobot
from skills.phone import rear_points
from skills.robot import (
    BACK_STEP,
    HEAD_TOLERANCE,
    LEVEL_TILT,
    OBSTACLE_DISTANCE,
    WATCH_TILT,
    Robot,
    in_the_way,
    watch_near,
)
from skills.vision import CameraUnavailable, Intrinsics, LinkCameras, base_to_pixel, pixel_to_base
from spec.robot import DIMENSIONS, STAND

FLOOR = -DIMENSIONS.working_height
TOE = DIMENSIONS.foot_toe
LEVEL = (0.0, 0.0, -1.0)


def _patch(x: tuple[float, float], y: tuple[float, float], height: float, step: float = 0.005) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(*x, step), np.arange(*y, step))
    return np.stack([xs, ys, np.full_like(xs, FLOOR + height)], axis=-1).reshape(-1, 3)


def test_a_low_box_and_a_table_edge_are_in_the_way_and_the_floor_is_not() -> None:
    floor = _patch((0.0, 1.5), (-0.6, 0.6), 0.0)
    box = _patch((0.35, 0.6), (-0.2, 0.2), 0.3)  # the top of a 0.3 m box
    table = _patch((0.3, 0.9), (-0.5, 0.5), 0.55)  # a 0.55 m table top, its edge 0.3 m ahead
    assert in_the_way(floor, LEVEL, TOE, TOE + OBSTACLE_DISTANCE) is None
    assert in_the_way(np.vstack([floor, box]), LEVEL, TOE, TOE + OBSTACLE_DISTANCE) == pytest.approx(0.35 - TOE, abs=0.01)
    assert in_the_way(np.vstack([floor, table]), LEVEL, TOE, TOE + OBSTACLE_DISTANCE) == pytest.approx(0.3 - TOE, abs=0.01)
    assert in_the_way(np.vstack([floor, table]), LEVEL, TOE, 0.25) is None, "beyond where the walk ends is not in the way"
    assert in_the_way(_patch((0.2, 0.5), (0.3, 0.6), 0.3), LEVEL, TOE, 1.0) is None, "outside the swept width"
    assert in_the_way(_patch((0.2, 0.5), (-0.2, 0.2), 0.02), LEVEL, TOE, 1.0) is None, "a cable on the floor"
    assert in_the_way(_patch((0.2, 0.5), (-0.2, 0.2), 1.2), LEVEL, TOE, 1.0) is None, "above the robot's height"
    gaps = np.full((10, 3), np.nan)
    assert in_the_way(np.vstack([floor, gaps]), LEVEL, TOE, 1.0) is None, "no reading is not an obstacle"


def test_a_body_leaning_in_its_gait_does_not_read_the_floor_as_an_obstacle() -> None:
    pitch = math.radians(5.0)  # nose down: in the body's frame the floor ahead rises 4 cm at 0.5 m
    turn = np.array([[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]])
    floor = _patch((0.0, 1.0), (-0.4, 0.4), 0.0) @ turn
    down = np.array(LEVEL) @ turn
    assert in_the_way(floor, LEVEL, TOE, 1.0) is not None, "unlevelled, the leaning floor would stop every walk"
    assert in_the_way(floor, down, TOE, 1.0) is None


def test_behind_is_looked_for_past_the_heels() -> None:
    wall = _patch((-0.5, -0.45), (-0.2, 0.2), 0.9, 0.002)
    heel = DIMENSIONS.foot_heel
    assert in_the_way(wall, LEVEL, heel, heel + OBSTACLE_DISTANCE, ahead=-1.0) == pytest.approx(0.45 - heel, abs=0.01)
    assert in_the_way(wall, LEVEL, TOE, 1.0) is None, "a thing behind is not ahead"


def test_base_to_pixel_undoes_pixel_to_base() -> None:
    intrinsics = Intrinsics.from_fov(640, 480, 42.5)
    servos = {"neck_pan": 0.3, "neck_tilt": 0.4}
    point = pixel_to_base(100.0, 400.0, 0.8, intrinsics, "depth", servos)
    assert base_to_pixel(point, intrinsics, "depth", servos) == pytest.approx((100.0, 400.0))
    grid = pixel_to_base(np.array([[100.0]]), np.array([[400.0]]), np.array([[0.8]]), intrinsics, "depth", servos)
    assert grid.shape == (1, 1, 3) and np.allclose(grid[0, 0], point), "arrays give a point per pixel"


def test_from_full_tilt_the_real_colour_stream_sees_the_floor_band_it_checks() -> None:
    """The D435i colour image locate reads is about 42.5 degrees high, +-3: from the neck's full tilt the floor is seen
    from 0.235 m ahead of the hips. Level, the floor nearer than about 1 m is out of view, so walk_to tilts the head first.
    The band starts where the unit's own field sees it with the head HEAD_TOLERANCE short (check 2026-12-02, CRS-5)."""
    for fov in (39.5, 42.5, 45.5):
        intrinsics = Intrinsics.from_fov(640, 480, fov)
        near = watch_near(intrinsics)
        corners = [np.array([x, y, FLOOR]) for x in (near, TOE + OBSTACLE_DISTANCE) for y in (-0.25, 0.25)]

        def seen(tilt: float, intrinsics=intrinsics, corners=corners) -> bool:
            pixels = [base_to_pixel(c, intrinsics, "depth", {"neck_pan": 0.0, "neck_tilt": tilt}) for c in corners]
            return all(p is not None and 0 <= p[0] < 640 and 0 <= p[1] < 480 for p in pixels)

        assert 0.22 < near < 0.3, near
        assert seen(WATCH_TILT) and seen(WATCH_TILT - HEAD_TOLERANCE + 0.001), fov
        assert not seen(0.0)


def test_rear_points_put_a_reading_straight_behind_the_head() -> None:
    depth = np.full((3, 3), 1.0)
    intrinsics = Intrinsics(3, 3, 2.0, 2.0, 1.0, 1.0)
    points = rear_points(depth, intrinsics, {"neck_pan": 0.0, "neck_tilt": 0.0})
    centre = points[1, 1]
    assert centre[0] < -0.9 and abs(centre[2] - points[0, 1][2]) > 0.1, "the middle reading is 1 m behind"
    assert points[0, 1][2] > points[2, 1][2], "the top row of the image is up"


class _Walking:
    """A legs robot standing ready to walk, whose daemon refuses walk once the skill has prepared."""

    def __init__(self, tilt: float = 0.0) -> None:
        self.time = 0.0
        self.servos = {"neck_pan": 0.0, "neck_tilt": tilt}
        self.calls: list[tuple[str, dict]] = []

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            return {
                "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {}, "joints": {},
                "servos": dict(self.servos), "yaw": 0.0,
            }  # fmt: skip
        self.calls.append((method, params))
        if method == "set_servos":
            self.servos.update(params["angles"])
            return {"ok": True, "reason": "", "applied": params["angles"]}
        if method == "walk":
            return {"ok": False, "reason": "test: no walking here"}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


class _Empty:
    """A depth camera that reads a wall 8 m off everywhere: open space. One that reads nothing is no look at all
    (Neon review 2026-12-02, C13)."""

    def depth(self):
        return np.full((480, 640), 8.0), Intrinsics.from_fov(640, 480, 42.5)


def test_walking_forward_first_looks_level_then_tilts_the_head_to_watch_the_floor() -> None:
    link = _Walking()
    Robot(link, cameras=_Empty()).walk_to(1.0)  # type: ignore[arg-type]
    heads = [params["angles"]["neck_tilt"] for method, params in link.calls if method == "set_servos"]
    assert heads == [LEVEL_TILT, WATCH_TILT], heads
    assert [method for method, _ in link.calls].index("walk") > 1, "both looks come before the walk"
    already = _Walking(WATCH_TILT)
    Robot(already, cameras=_Empty()).walk_to(0.0, 0.1)  # type: ignore[arg-type]
    assert "set_servos" not in [method for method, _ in already.calls], "a head already there is left alone"
    short = _Walking(WATCH_TILT - 0.03)  # within the old 0.05, where a 39.5 degree field lost the floor's corners
    Robot(short, cameras=_Empty()).walk_to(0.0, 0.1)  # type: ignore[arg-type]
    assert ("set_servos", {"angles": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}}) in short.calls


def test_backing_up_more_than_a_step_levels_the_head_for_the_phone() -> None:
    link = _Walking(WATCH_TILT)
    Robot(link, phone=object()).walk_to(-0.5)  # type: ignore[arg-type]
    assert ("set_servos", {"angles": {"neck_pan": 0.0, "neck_tilt": 0.0}}) in link.calls
    # A step back levels the head too, or the rear LiDAR looks at the ceiling (Neon review 2026-12-02, minor);
    # without the phone there is nothing to look with, and the head stays where it is.
    step = _Walking(WATCH_TILT)
    Robot(step, phone=object()).walk_to(-BACK_STEP)  # type: ignore[arg-type]
    assert ("set_servos", {"angles": {"neck_pan": 0.0, "neck_tilt": 0.0}}) in step.calls
    blind = _Walking(WATCH_TILT)
    Robot(blind).walk_to(-BACK_STEP)
    assert "set_servos" not in [method for method, _ in blind.calls], "without the phone the head stays where it is"


@pytest.fixture
def scene(request):
    sim = SimRobot(body=STAND, props=request.param)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link))
    assert robot.stand().ok
    yield robot
    daemon.stop()
    sim.close()


BOX = Prop("box", "box", (0.1, 0.4, 0.15), (TOE + 0.25 + 0.1, 0.0, 0.15), 10.0, fixed=True)
"""0.3 m high, its face 0.25 m past the toes."""
TABLE = Prop("table", "box", (0.2, 0.5, 0.275), (TOE + 0.2 + 0.2, 0.0, 0.275), 20.0, fixed=True)
"""0.55 m high, the work table's height, its edge 0.2 m past the toes."""


@pytest.mark.slow
@pytest.mark.parametrize(("scene", "gap"), [((), None), ((BOX,), 0.25), ((TABLE,), 0.2)], indirect=["scene"])
def test_the_depth_camera_sees_a_low_box_and_the_table_edge_in_simulation(scene: Robot, gap: float | None) -> None:
    robot = scene
    assert robot.point_head(0.0, math.degrees(WATCH_TILT)).ok
    found = robot._path_blocked(robot.status(), 1.0)
    if gap is None:
        assert found is None, f"an empty floor read as something {found} m ahead"
    else:
        assert found == pytest.approx(gap, abs=0.04)
    assert robot.point_head(0.0, 0.0).ok
    with pytest.raises(CameraUnavailable, match="out of the depth camera's view"):
        robot._path_blocked(robot.status(), 1.0)
