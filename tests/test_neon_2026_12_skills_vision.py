"""What the 2026-12-02 Gemini 4 Neon review found in the camera classes (M11): a failed simulated camera read raised a
bare KeyError past walk_to's stop, the real cameras were shared unlocked between a tool and an abandoned one, a camera
that failed after it opened was never reopened, and the RealSense read used whatever frame was queued."""

from __future__ import annotations

import sys
import threading
import time
from unittest import mock

import numpy as np
import pytest

from skills.vision import CameraUnavailable, Intrinsics, LazyCameras, LinkCameras, RealCameras


class _Refusing:
    def call(self, method: str, **params):
        return {"ok": False, "reason": "render failed: the GL context is gone"}


def test_a_simulated_camera_that_fails_says_so_in_words_walk_to_catches() -> None:
    """walk_to stops on CameraUnavailable; a KeyError went past it and left the legs walking out their hold."""
    with pytest.raises(CameraUnavailable, match="render failed"):
        LinkCameras(_Refusing()).depth()  # type: ignore[arg-type]


class _Overlapping:
    """A camera that notes when two calls are inside it at once, as the RealSense pipeline must never be."""

    inside = 0
    overlapped = False

    def depth(self):
        type(self).inside += 1
        type(self).overlapped |= type(self).inside > 1
        time.sleep(0.05)
        type(self).inside -= 1
        return np.zeros((2, 2)), Intrinsics.from_fov(2, 2, 60.0)


def test_the_real_cameras_serve_one_caller_at_a_time() -> None:
    """A walk abandoned by a cancelled tool keeps reading depth on its thread while the next tool looks."""
    cameras = LazyCameras(_Overlapping)
    threads = [threading.Thread(target=cameras.depth) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not _Overlapping.overlapped


class _Unplugged:
    made: list[_Unplugged] = []

    def __init__(self) -> None:
        self.closed = False
        type(self).made.append(self)

    def depth(self):
        if len(type(self).made) == 1:
            raise RuntimeError("Frame didn't arrive within 200")
        return np.zeros((2, 2)), Intrinsics.from_fov(2, 2, 60.0)

    def close(self) -> None:
        self.closed = True


def test_a_camera_that_fails_after_it_opened_is_opened_again() -> None:
    """The docstring promised that plugging the camera back in recovers, but only a failed open was retried."""
    cameras = LazyCameras(_Unplugged)
    with pytest.raises(CameraUnavailable):
        cameras.depth()
    cameras.depth()
    assert len(_Unplugged.made) == 2 and _Unplugged.made[0].closed


class _Frame:
    def __init__(self, value: float) -> None:
        self.value = value

    def __bool__(self) -> bool:
        return True

    def get_data(self):
        return np.full((2, 2), self.value, dtype=np.uint16)


class _Frames:
    def __init__(self, value: float | None) -> None:
        self.value = value

    def __bool__(self) -> bool:
        return self.value is not None

    def get_depth_frame(self):
        return _Frame(self.value)

    def get_color_frame(self):
        return _Frame(self.value)


class _Pipeline:
    """A RealSense pipeline holding one frameset taken before the head moved; the next one is taken after."""

    def __init__(self) -> None:
        self.queued = [_Frames(100.0)]

    def poll_for_frames(self):
        return self.queued.pop(0) if self.queued else _Frames(None)

    def wait_for_frames(self, timeout_ms: int = 5000):
        return self.queued.pop(0) if self.queued else _Frames(2000.0)


def test_the_depth_camera_reads_a_frame_taken_after_the_call() -> None:
    """A look after the head moved read the frameset queued before it moved."""
    cameras = RealCameras.__new__(RealCameras)
    cameras._pipeline = _Pipeline()
    cameras._align = type("Align", (), {"process": staticmethod(lambda frames: frames)})()
    cameras._depth_scale = 0.001
    cameras._depth_intrinsics = Intrinsics.from_fov(2, 2, 60.0)
    depth, _ = cameras.depth()
    assert np.allclose(depth, 2.0), depth


class _WristGone:
    made = 0

    def __init__(self) -> None:
        type(self).made += 1
        self.closed = False

    def color(self, name: str):
        raise RuntimeError(f"camera '{name}' returned no frame")

    def depth(self):
        return np.zeros((2, 2)), Intrinsics.from_fov(2, 2, 60.0)

    def close(self) -> None:
        self.closed = True


def test_a_wrist_camera_that_fails_leaves_the_depth_camera_open() -> None:
    """Closing every camera on any failure restarted the RealSense when a wrist camera or a bad name failed, and a walk's
    next depth read waited out the restart."""
    cameras = LazyCameras(_WristGone)
    with pytest.raises(CameraUnavailable):
        cameras.color("left_wrist")
    cameras.depth()
    assert _WristGone.made == 1


class _Capture:
    def __init__(self) -> None:
        self.released = False

    def grab(self) -> bool:
        return False

    def read(self):
        return False, None

    def release(self) -> None:
        self.released = True


def test_a_uvc_camera_that_fails_is_opened_again_on_the_next_look() -> None:
    cameras = RealCameras.__new__(RealCameras)
    capture = _Capture()
    cameras._captures = {"left_wrist": capture}
    with pytest.raises(RuntimeError):
        cameras._fresh("left_wrist")
    assert capture.released and "left_wrist" not in cameras._captures


def test_a_simulated_render_that_raises_stops_a_walk_like_any_camera_failure() -> None:
    """The daemon answers a render that raised with an error the link raises, never with ok False: a lost GL context
    went past walk_to's stop for CameraUnavailable, and the legs walked out their hold (Neon re-check 2026-12-02,
    tk1-skills-3 F1)."""
    from lowlevel.client import DirectLink
    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)

    def lost(*args, **kwargs):
        raise RuntimeError("GL context lost")

    sim.render = lost  # type: ignore[method-assign]
    try:
        with pytest.raises(CameraUnavailable, match="GL context lost"):
            LinkCameras(DirectLink(daemon)).depth()
    finally:
        sim.close()


class _Gone:
    def call(self, method: str, **params):
        from lowlevel.client import DaemonNotAnswering

        raise DaemonNotAnswering("the daemon is not answering: connection reset")


class _Garbled:
    def call(self, method: str, **params):
        return {"data": "not base64!", "dtype": "float32", "height": 2, "width": 2, "fovy_degrees": 60.0}


def test_a_lost_daemon_is_not_a_lost_camera_and_a_garbled_frame_is() -> None:
    from lowlevel.client import DaemonNotAnswering

    with pytest.raises(DaemonNotAnswering):
        LinkCameras(_Gone()).depth()  # type: ignore[arg-type]
    with pytest.raises(CameraUnavailable, match="does not decode"):
        LinkCameras(_Garbled()).depth()  # type: ignore[arg-type]


def test_a_realsense_that_fails_to_start_streaming_is_stopped(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Nothing closes cameras that never opened, and the started pipeline kept the device busy for every later open
    (Neon re-check 2026-12-02, tk1-skills-3 F3)."""
    rs = mock.MagicMock()
    rs.pipeline.return_value.wait_for_frames.side_effect = RuntimeError("Frame didn't arrive within 5000")
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    with pytest.raises(RuntimeError, match="didn't arrive"):
        RealCameras(tmp_path / "none.yaml")
    assert rs.pipeline.return_value.stop.called


class _Stuck(_Capture):
    def release(self) -> None:
        raise RuntimeError("device gone")


def test_closing_releases_every_camera_though_one_fails_to() -> None:
    cameras = RealCameras.__new__(RealCameras)
    cameras._pipeline = mock.MagicMock()
    other = _Capture()
    cameras._captures = {"left_wrist": _Stuck(), "right_wrist": other}
    cameras.close()
    assert other.released and cameras._pipeline.stop.called and not cameras._captures


class _Unplugging(_Capture):
    def grab(self) -> bool:
        raise OSError("No such device")


def test_a_uvc_camera_that_raises_mid_read_is_opened_again_on_the_next_look() -> None:
    """Only a read that returned no frame dropped the capture; one that raised stayed and failed every later look."""
    cameras = RealCameras.__new__(RealCameras)
    capture = _Unplugging()
    cameras._captures = {"left_wrist": capture}
    with pytest.raises(OSError):
        cameras._fresh("left_wrist")
    assert capture.released and "left_wrist" not in cameras._captures
