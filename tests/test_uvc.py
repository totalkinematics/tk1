"""The UVC cameras (stereo pair, wrists) give a look the scene as it is now, in the format and size asked for.

Perception P4: the capture stays open between looks, OpenCV's V4L2 backend keeps four frames queued, and the driver
fills them straight after a read, so the next `look` showed the scene from just after the previous one, possibly
minutes old. P5: left alone, OpenCV asks the wrist cameras for YUYV, which two of them cannot both have on one hub.
No camera is needed for either: the capture here queues frames the way cap_v4l.cpp does.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import shlex
import sys
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skills import check, speech, vision
from tests.test_review_r4_order2 import PLAN, _rows
from tools import bom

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

    def release(self) -> None:
        self.held = None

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


def test_the_cameras_open_at_the_paths_config_stereo_yaml_names(world, tmp_path) -> None:
    """Perception P3: the defaults are /dev/video0, 2 and 4, numbers the RealSense's own nodes can take on any boot.
    C7 has the builder write each camera's by-path name under `devices:`."""
    paths = {name: f"/dev/v4l/by-path/pci-0000:00:14.0-usb-0:4.{port}:1.0-video-index0" for port, name in enumerate(vision.UVC_SIZE, 1)}
    config = tmp_path / "stereo.yaml"
    config.write_text("devices:\n" + "".join(f"  {name}: {path}\n" for name, path in paths.items()))
    world.opened.clear()
    cameras = vision.RealCameras(config)
    for name in ("head", "left_wrist", "right_wrist"):
        assert cameras.color(name).shape == (480, 640, 3)
    assert [camera.device for camera in world.opened] == [paths["stereo"], paths["left_wrist"], paths["right_wrist"]]
    assert set(vision.RealCameras()._devices) == set(vision.UVC_SIZE), "the names C7 writes are the ones the code reads"


def test_c7_checks_the_cameras_names_their_bandwidth_and_the_ssh_session() -> None:
    """Fable R4 sensing, missing: perception P3, P4 and P5 and software SW9 were deferred to top-half bring-up in round
    1, and no commissioning step mentioned any of them."""
    _, _, _, command, passes, _ = _rows()["C7"].split("|")
    # P3: stable names, written where RealCameras reads them, and proof that each name is on the right camera
    assert "`ls -l /dev/v4l/by-path/`" in command and "`devices:` in `config/stereo.yaml`" in command
    assert vision.STEREO_CONFIG == bom.REPO / "config" / "stereo.yaml"
    for name in vision.UVC_SIZE:
        assert f"`{name}`" in command, f"C7 does not say to name {name}"
    assert "only `left_wrist`'s brightness falls" in passes and "swap the two paths" in passes
    # SW9: over SSH, as the MCP server runs
    assert "in an SSH session as `robot`" in command and "`video` and `audio` groups" in command
    assert "usermod -aG dialout,video,audio robot" in (bom.REPO / "docs" / "software.md").read_text()
    assert "`arecord -l` and `aplay -l`" in command and "each list the speakerphone" in passes
    source = inspect.getsource(speech)
    assert '"arecord"' in source and '"aplay"' in source, "the programs the speech skill runs"
    # every camera in one process, by the command that does it
    (look,) = (shlex.split(c) for c in re.findall(r"`uv run --frozen python -m skills\.check (look[^`]*)`", command))
    assert check.build_parser().parse_args(look).camera == list(check.CAMERAS)
    assert "`look` prints six lines" in passes and len(check.CAMERAS) == 6
    for name in check.CAMERAS:
        assert f"`{name}`" in passes, name
    width, height = vision.UVC_SIZE["left_wrist"]
    assert vision.UVC_SIZE["stereo"] == (2 * width, height) and f"at {width} x {height}" in passes
    # P5: what the hub running out of bandwidth looks like, and that it is a stop
    assert "`lsusb -t`" in command and "`lsusb -t` shows" in passes
    assert "`No space left on device` in `dmesg`" in passes and "stop and ask" in passes
    fresh = inspect.getsource(vision.RealCameras._fresh)
    for quoted in ("returned no frame", "delivers"):
        assert f"`{quoted}`" in passes and quoted in fresh, f"C7 quotes a message the code does not print: {quoted}"
    assert "MJPEG at the size asked for" in passes
    # P4: on the robot, through the server that keeps the capture open
    assert "cover the lens, and `look` again at once. The second photo is dark" in passes
    plan = next(line for line in PLAN.read_text().splitlines() if line.startswith("| USB bandwidth"))
    assert "asked for MJPEG" in plan and "Fallback: wrist cameras" not in plan, "the fallback is what the code now asks for"


def test_real_cameras_accepts_empty_or_comment_only_stereo_yaml_and_rejects_non_mapping(
    world, tmp_path, monkeypatch
) -> None:
    """NEON-R29-7: empty or comment-only config/stereo.yaml (yaml.safe_load -> None) falls back cleanly to defaults,
    and non-mapping YAML raises ValueError before starting the RealSense pipeline."""
    for label, content in (("empty", ""), ("comments", "# calibration not yet written\n\n")):
        cfg = tmp_path / f"{label}.yaml"
        cfg.write_text(content, encoding="utf-8")
        cams = vision.RealCameras(cfg)
        assert cams._devices == {"stereo": 0, "left_wrist": 2, "right_wrist": 4}
        assert cams._stereo_intrinsics == vision.Intrinsics.from_fov(640, 480, 62.0)

    rs_mock = MagicMock()
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs_mock)
    for label, content in (("list", "- stereo\n- left_wrist\n"), ("scalar", "42\n")):
        cfg = tmp_path / f"bad_{label}.yaml"
        cfg.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="YAML mapping"):
            vision.RealCameras(cfg)
        assert not rs_mock.pipeline.return_value.start.called, label

