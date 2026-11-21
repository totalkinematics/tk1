"""The UVC cameras (stereo pair, wrists) give a look the scene as it is now, in the format and size asked for.

Perception P4: the capture stays open between looks, OpenCV's V4L2 backend keeps four frames queued, and the driver
fills them straight after a read, so the next `look` showed the scene from just after the previous one, possibly
minutes old. P5: left alone, OpenCV asks the wrist cameras for YUYV, which two of them cannot both have on one hub.
No camera is needed for either: the capture here queues frames the way cap_v4l.cpp does.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skills import vision

CONSTANTS = {
    "CAP_V4L2": 200,
    "CAP_PROP_FRAME_WIDTH": 3,
    "CAP_PROP_FRAME_HEIGHT": 4,
    "CAP_PROP_FPS": 5,
    "CAP_PROP_FOURCC": 6,
    "CAP_PROP_BUFFERSIZE": 38,
    "COLOR_BGR2RGB": 4,
}
"""The OpenCV names skills/vision.py uses, with OpenCV's values, so these tests run without the `vision` extra."""
MJPG = 1196444237.0


def _fourcc(*letters: str) -> float:
    return float(sum(ord(letter) << (8 * i) for i, letter in enumerate(letters)))


class Camera:
    """One UVC camera behind OpenCV's V4L2 capture (modules/videoio/src/cap_v4l.cpp, grabFrame).

    The capture owns `buffers` frame buffers. A grab hands the one it holds back to the driver, which fills it with
    what the camera sees then, and takes the oldest filled one. While every buffer is full the driver drops what the
    camera sends, so buffers left full hold the scene from when they were filled."""

    def __init__(self, world: SimpleNamespace, device: object, api: int) -> None:
        self.world, self.device, self.api = world, device, api
        self.sets: list[tuple[int, float]] = []
        self.buffers = 4  # DEFAULT_V4L_BUFFERS
        self.size = [640, 480]  # OpenCV's default when no size is asked for
        self.filled: deque[np.ndarray] = deque()
        self.held: np.ndarray | None = None

    def set(self, prop: int, value: float) -> bool:
        self.sets.append((prop, value))
        if prop == CONSTANTS["CAP_PROP_BUFFERSIZE"] and self.world.honours_buffersize:
            self.buffers = int(value)
        if prop in (CONSTANTS["CAP_PROP_FRAME_WIDTH"], CONSTANTS["CAP_PROP_FRAME_HEIGHT"]) and self.world.honours_size:
            self.size[prop - CONSTANTS["CAP_PROP_FRAME_WIDTH"]] = int(value)
        return True

    def _frame(self) -> np.ndarray:
        frame = np.full((self.size[1], self.size[0], 3), self.world.scene, dtype=np.uint8)
        frame[:, self.size[0] // 2 :, 0] = 255 - self.world.scene  # the right half differs, in the blue channel (BGR)
        return frame

    def grab(self) -> bool:
        if self.held is None:  # the first grab starts the stream: every buffer is queued and filled
            self.filled.extend(self._frame() for _ in range(self.buffers))
        else:
            self.filled.append(self._frame())
        self.held = self.filled.popleft()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.grab()
        return True, self.held


@pytest.fixture
def world(monkeypatch):
    """What the cameras look at, and RealCameras built over fakes of OpenCV and librealsense."""
    world = SimpleNamespace(scene=10, honours_buffersize=False, honours_size=True, opened=[])

    def open_capture(device: object, api: int) -> Camera:
        world.opened.append(Camera(world, device, api))
        return world.opened[-1]

    cv2 = SimpleNamespace(
        **CONSTANTS, VideoCapture=open_capture, VideoWriter_fourcc=_fourcc, cvtColor=lambda frame, code: frame[..., ::-1]
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "pyrealsense2", MagicMock())
    world.cameras = vision.RealCameras()
    return world


@pytest.mark.parametrize("honours_buffersize", [False, True])
@pytest.mark.parametrize("name", ["left_wrist", "right_wrist", "head", "eye_right"])
def test_a_look_shows_the_scene_as_it_is_now_not_the_frames_queued_since_the_last_look(world, name, honours_buffersize) -> None:
    world.honours_buffersize = honours_buffersize
    for scene in (10, 200, 90):  # look, then the head turns or the hand moves, and look again, twice
        world.scene = scene
        image = world.cameras.color(name)
        assert image.shape == (480, 640, 3)
        assert set(np.unique(image[..., 1])) == {scene}, f"{name} showed scene {image[0, 0, 1]} when the camera saw {scene}"
    assert len(world.opened) == 1, "the capture stays open between looks"


def test_the_eyes_are_the_two_halves_of_the_stereo_boards_frame(world) -> None:
    left, right = world.cameras.color("eye_left"), world.cameras.color("eye_right")
    assert left.shape == right.shape == (480, 640, 3)
    assert left[0, 0, 2] == 10 and right[0, 0, 2] == 245, "left half and right half, blue last after BGR to RGB"
    assert np.array_equal(world.cameras.color("head"), left)


@pytest.mark.parametrize(("name", "device"), [("left_wrist", "left_wrist"), ("right_wrist", "right_wrist"), ("head", "stereo")])
def test_each_uvc_camera_is_asked_for_mjpg_before_its_size(world, name, device) -> None:
    world.cameras.color(name)
    (camera,) = world.opened
    assert camera.api == CONSTANTS["CAP_V4L2"], "the queue and the format are V4L2's: no other backend may take the device"
    props = [prop for prop, _ in camera.sets]
    asked = dict(camera.sets)
    assert asked[CONSTANTS["CAP_PROP_FOURCC"]] == MJPG == _fourcc(*"MJPG")
    width, height = vision.UVC_SIZE[device]
    assert (asked[CONSTANTS["CAP_PROP_FRAME_WIDTH"]], asked[CONSTANTS["CAP_PROP_FRAME_HEIGHT"]]) == (width, height)
    assert asked[CONSTANTS["CAP_PROP_FPS"]] == 30 and asked[CONSTANTS["CAP_PROP_BUFFERSIZE"]] == 1
    first_size = min(props.index(CONSTANTS[key]) for key in ("CAP_PROP_FRAME_WIDTH", "CAP_PROP_FRAME_HEIGHT", "CAP_PROP_FPS"))
    assert props.index(CONSTANTS["CAP_PROP_FOURCC"]) < first_size, "the sizes a camera offers depend on the format"
    assert vision.UVC_SIZE["stereo"] == (1280, 480) and vision.UVC_SIZE["left_wrist"] == vision.UVC_SIZE["right_wrist"]


def test_a_camera_that_delivers_another_size_fails_the_look_by_name(world) -> None:
    """A stereo board that answers 640 x 480 would otherwise be cut down the middle of one eye."""
    world.honours_size = False
    with pytest.raises(RuntimeError, match=r"camera 'stereo' delivers 640 x 480, not the 1280 x 480 asked for"):
        world.cameras.color("eye_left")
    assert world.cameras.color("left_wrist").shape == (480, 640, 3), "640 x 480 is what a wrist is asked for"


def test_the_look_drops_as_many_frames_as_opencv_queues() -> None:
    assert vision.UVC_QUEUE == Camera(SimpleNamespace(), 0, 0).buffers == 4


def test_the_opencv_names_and_values_used_here_are_opencvs() -> None:
    if importlib.util.find_spec("cv2") is None:
        pytest.skip("needs the vision extra")
    import cv2

    for name, value in CONSTANTS.items():
        assert getattr(cv2, name) == value, name
    assert cv2.VideoWriter_fourcc(*"MJPG") == MJPG
