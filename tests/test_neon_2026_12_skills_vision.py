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
        RealCameras(tmp_path / "none.yaml").depth()
    assert rs.pipeline.return_value.stop.called


class _Stuck(_Capture):
    def release(self) -> None:
        raise RuntimeError("device gone")


def test_closing_releases_every_camera_though_one_fails_to() -> None:
    cameras = RealCameras.__new__(RealCameras)
    pipeline = mock.MagicMock()
    cameras._pipeline = pipeline
    cameras._depth_intrinsics = Intrinsics.from_fov(640, 480, 60.0)
    other = _Capture()
    cameras._captures = {"left_wrist": _Stuck(), "right_wrist": other}
    cameras.close()
    assert other.released and pipeline.stop.called and not cameras._captures
    assert cameras._pipeline is None and cameras._depth_intrinsics is None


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


def test_an_in_process_render_error_of_any_kind_stops_a_walk() -> None:
    """mujoco.FatalError is not a RuntimeError, and over DirectLink and SteppingLink it reached walk_to as raised; a
    zero field of view raised ZeroDivisionError in the decode (Neon re-check 2026-12-02, tk1-skills-5 R5-1)."""
    mujoco = pytest.importorskip("mujoco")
    from lowlevel.client import DirectLink
    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)

    def lost(*args, **kwargs):
        raise mujoco.FatalError("mjr_makeContext failed")

    sim.render = lost  # type: ignore[method-assign]
    try:
        with pytest.raises(CameraUnavailable, match="mjr_makeContext"):
            LinkCameras(DirectLink(daemon)).depth()
    finally:
        sim.close()

    class Blind:
        def call(self, method: str, **params):
            data = __import__("base64").b64encode(np.zeros(4, dtype=np.float32).tobytes()).decode()
            return {"data": data, "dtype": "float32", "height": 2, "width": 2, "fovy_degrees": 0.0}

    with pytest.raises(CameraUnavailable, match="does not decode"):
        LinkCameras(Blind()).depth()  # type: ignore[arg-type]


def test_a_realsense_that_fails_to_stop_still_shows_why_it_failed_to_start(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """tk1-skills-5 R5-3: the cleanup's own error replaced the one that stopped the start."""
    rs = mock.MagicMock()
    rs.pipeline.return_value.wait_for_frames.side_effect = RuntimeError("Frame didn't arrive within 5000")
    rs.pipeline.return_value.stop.side_effect = RuntimeError("device disconnected")
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    with pytest.raises(RuntimeError, match="didn't arrive"):
        RealCameras(tmp_path / "none.yaml").depth()


def test_a_uvc_camera_is_released_whatever_part_of_a_look_fails() -> None:
    """tk1-skills-5 R5-3: a set() that raised left the capture open, and a None frame or a failed colour conversion ran
    outside the guard that drops it."""
    cameras = RealCameras.__new__(RealCameras)
    cameras._devices = {"left_wrist": "/dev/null"}
    opened = _Capture()
    cv2 = mock.MagicMock()
    cv2.VideoCapture.return_value = opened
    opened.set = mock.MagicMock(side_effect=OSError("VIDIOC_S_FMT"))  # type: ignore[attr-defined]
    cameras._cv2 = cv2
    cameras._captures = {}
    with pytest.raises(OSError):
        cameras._capture("left_wrist")
    assert opened.released and not cameras._captures

    class Nothing(_Capture):
        def read(self):
            return True, None

    nothing = Nothing()
    cameras._captures = {"left_wrist": nothing}
    with pytest.raises(RuntimeError, match="no frame"):
        cameras._fresh("left_wrist")
    assert nothing.released and not cameras._captures

    from skills.vision import UVC_SIZE

    width, height = UVC_SIZE["left_wrist"]

    class Sized(_Capture):
        def read(self):
            return True, np.zeros((height, width, 3), dtype=np.uint8)

    sized = Sized()
    cv2.cvtColor.side_effect = ValueError("bad frame")
    cameras._captures = {"left_wrist": sized}
    with pytest.raises(ValueError):
        cameras._fresh("left_wrist")
    assert sized.released and not cameras._captures


def test_r17_link_cameras_frame_validation_and_strict_decode() -> None:
    """CARBON-R16-3 + NEON-R16-3 + OPUS-R16-2: LinkCameras.frame rejects bool dimensions, out-of-range/underflowing
    fovy_degrees, dtype=None, non-uint8 RGB dtypes, non-float depth dtypes, non-numeric dtypes, and corrupted base64;
    and LinkCameras no longer keeps a redundant _frame wrapper."""
    import base64

    assert not hasattr(LinkCameras, "_frame")

    class _ReplyLink:
        def __init__(self, reply: dict) -> None:
            self._reply = reply

        def call(self, method: str, **params):
            return self._reply

    valid_rgb_b64 = base64.b64encode(np.zeros((2, 2, 3), dtype=np.uint8).tobytes()).decode()
    valid_rgb_1x2_b64 = base64.b64encode(np.zeros((2, 1, 3), dtype=np.uint8).tobytes()).decode()
    valid_depth_b64 = base64.b64encode(np.ones((2, 2), dtype=np.float32).tobytes()).decode()
    valid_depth_1x2_b64 = base64.b64encode(np.ones((2, 1), dtype=np.float32).tobytes()).decode()
    valid_depth_f64_b64 = base64.b64encode(np.ones((2, 2), dtype=np.float64).tobytes()).decode()

    # Positive controls: valid RGB uint8 and depth float32 succeed via color(), depth(), and intrinsics().
    rgb_cams = LinkCameras(
        _ReplyLink({"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": 60.0})  # type: ignore[arg-type]
    )
    img = rgb_cams.color("eye_left")
    intr = rgb_cams.intrinsics("eye_left")
    assert img.shape == (2, 2, 3) and img.dtype == np.uint8 and intr.fx > 0.0

    depth_cams = LinkCameras(
        _ReplyLink({"data": valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": 60.0})  # type: ignore[arg-type]
    )
    d_arr, d_intr = depth_cams.depth()
    assert d_arr.shape == (2, 2) and d_arr.dtype == np.float32 and d_intr.fx > 0.0

    # Bool dimensions must fail at the explicit dimension guard (not accidentally downstream in reshape).
    for reply in (
        {"data": valid_rgb_1x2_b64, "dtype": "uint8", "width": True, "height": 2, "fovy_degrees": 60.0},
        {"data": valid_rgb_1x2_b64, "dtype": "uint8", "width": 2, "height": True, "fovy_degrees": 60.0},
    ):
        with pytest.raises(CameraUnavailable, match="invalid camera dimensions"):
            LinkCameras(_ReplyLink(reply)).color("eye_left")  # type: ignore[arg-type]
    with pytest.raises(CameraUnavailable, match="invalid camera dimensions"):
        LinkCameras(
            _ReplyLink({"data": valid_depth_1x2_b64, "dtype": "float32", "width": True, "height": 2, "fovy_degrees": 60.0})  # type: ignore[arg-type]
        ).depth()

    # Invalid RGB (depth=False) replies must all raise CameraUnavailable.
    bad_rgb_replies = [
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": True},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": np.bool_(True)},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": np.timedelta64(45, "s")},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": np.timedelta64(45, "ns")},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": float("nan")},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": -60.0},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": 180.0},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": 540.0},
        {"data": valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": 1e-320},
        {"data": valid_rgb_b64, "dtype": None, "width": 2, "height": 2, "fovy_degrees": 60.0},
        {
            "data": base64.b64encode(np.zeros((2, 2, 3), dtype=np.float32).tobytes()).decode(),
            "dtype": "float32",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2, 3), dtype=bool).tobytes()).decode(),
            "dtype": "bool",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2, 3), dtype=np.complex64).tobytes()).decode(),
            "dtype": "complex64",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2, 3), dtype="timedelta64[s]").tobytes()).decode(),
            "dtype": "timedelta64[s]",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {"data": "!!!!" + valid_rgb_b64, "dtype": "uint8", "width": 2, "height": 2, "fovy_degrees": 60.0},
    ]
    for reply in bad_rgb_replies:
        with pytest.raises(CameraUnavailable):
            LinkCameras(_ReplyLink(reply)).color("eye_left")  # type: ignore[arg-type]

    # Invalid depth (depth=True) replies must all raise CameraUnavailable.
    # Note: 32-byte float64 payload for dtype=None matches np.dtype(None) -> float64 so only `isinstance(raw_dtype, str)` catches it.
    bad_depth_replies = [
        {"data": valid_depth_1x2_b64, "dtype": "float32", "width": True, "height": 2, "fovy_degrees": 60.0},
        {"data": valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": np.timedelta64(45, "ns")},
        {"data": valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": 180.0},
        {"data": valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": 540.0},
        {"data": valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": 1e-320},
        {"data": valid_depth_f64_b64, "dtype": None, "width": 2, "height": 2, "fovy_degrees": 60.0},
        {
            "data": base64.b64encode(np.zeros((2, 2), dtype=np.uint8).tobytes()).decode(),
            "dtype": "uint8",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2), dtype=bool).tobytes()).decode(),
            "dtype": "bool",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2), dtype=np.complex64).tobytes()).decode(),
            "dtype": "complex64",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {
            "data": base64.b64encode(np.zeros((2, 2), dtype="timedelta64[s]").tobytes()).decode(),
            "dtype": "timedelta64[s]",
            "width": 2,
            "height": 2,
            "fovy_degrees": 60.0,
        },
        {"data": "!!!!" + valid_depth_b64, "dtype": "float32", "width": 2, "height": 2, "fovy_degrees": 60.0},
    ]
    for reply in bad_depth_replies:
        with pytest.raises(CameraUnavailable):
            LinkCameras(_ReplyLink(reply)).depth()  # type: ignore[arg-type]


def test_r27_lazy_and_link_cameras_close_idempotently_and_safely() -> None:
    """NEON-R26-1 + CARBON-R26-1 + OPUS-R26-1: LazyCameras.close() closes any lazily opened camera pipeline
    idempotently under its lock and clears the cached handle even when close() raises; LinkCameras.close()
    is a safe idempotent no-op that never closes its borrowed daemon link."""
    # 1. Closing LazyCameras before first open is a no-op and never invokes the factory.
    opened_instances: list[object] = []

    class _FakeInner:
        def __init__(self, fail_close: bool = False) -> None:
            self.fail_close = fail_close
            self.closed = 0
            self.in_call = threading.Event()
            self.release_call = threading.Event()
            self.in_close = threading.Event()
            self.release_close = threading.Event()
            self.pause_call = False
            self.pause_close = False
            opened_instances.append(self)

        def color(self, name: str) -> np.ndarray:
            if self.pause_call:
                self.in_call.set()
                self.release_call.wait(2.0)
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def depth(self) -> tuple[np.ndarray, Intrinsics]:
            return np.ones((2, 2), dtype=np.float32), Intrinsics.from_fov(2, 2, 60.0)

        def intrinsics(self, name: str) -> Intrinsics:
            return Intrinsics.from_fov(2, 2, 60.0)

        def close(self) -> None:
            if self.pause_close:
                self.in_close.set()
                self.release_close.wait(2.0)
            self.closed += 1
            if self.fail_close:
                raise RuntimeError("RealSense device disconnected")

    lazy = LazyCameras(_FakeInner)
    lazy.close()
    lazy.close()
    assert opened_instances == []

    # 2. First open + close closes the underlying instance once, clears the handle, and allows clean reopen.
    lazy.color("depth")
    assert len(opened_instances) == 1
    first = opened_instances[0]
    assert isinstance(first, _FakeInner)
    lazy.close()
    lazy.close()
    assert first.closed == 1
    assert lazy._cameras is None

    lazy.color("depth")
    assert len(opened_instances) == 2
    second = opened_instances[1]
    assert isinstance(second, _FakeInner)
    assert second is not first

    # 3. If inner close() raises RuntimeError, the cached handle is still cleared so repeated close() is a no-op
    #    and a subsequent look reopens cleanly.
    second.fail_close = True
    with pytest.raises(RuntimeError, match="disconnected"):
        lazy.close()
    assert second.closed == 1
    assert lazy._cameras is None
    lazy.close()
    assert second.closed == 1
    lazy.color("depth")
    assert len(opened_instances) == 3

    # 4. LazyCameras.close() serializes under _lock against an active _call() and blocks reopen until close() finishes.
    third = opened_instances[2]
    assert isinstance(third, _FakeInner)
    third.pause_call = True
    third.pause_close = True
    events: list[str] = []

    def _run_call() -> None:
        lazy.color("depth")
        events.append("call_done")

    def _run_close() -> None:
        lazy.close()
        events.append("close_done")

    def _run_reopen() -> None:
        lazy.color("depth")
        events.append("reopen_done")

    t_call = threading.Thread(target=_run_call)
    t_call.start()
    assert third.in_call.wait(2.0)

    t_close = threading.Thread(target=_run_close)
    t_close.start()
    time.sleep(0.03)
    assert not third.in_close.is_set(), "close() must wait for active _call() holding _lock"
    third.release_call.set()
    assert third.in_close.wait(2.0)

    t_reopen = threading.Thread(target=_run_reopen)
    t_reopen.start()
    time.sleep(0.03)
    assert len(opened_instances) == 3, "reopen must wait until inner close() releases _lock"
    third.release_close.set()

    for thread in (t_call, t_close, t_reopen):
        thread.join(timeout=3.0)
    assert events == ["call_done", "close_done", "reopen_done"], events
    assert third.closed == 1 and len(opened_instances) == 4
    lazy.close()

    # 5. LinkCameras.close() is idempotent and does not close its borrowed link.
    class _BorrowedLink:
        def __init__(self) -> None:
            self.closed = 0

        def call(self, method: str, **params):
            return {}

        def close(self) -> None:
            self.closed += 1

    borrowed = _BorrowedLink()
    link_cams = LinkCameras(borrowed)  # type: ignore[arg-type]
    link_cams.close()
    link_cams.close()
    assert borrowed.closed == 0


def test_r29_realsense_and_uvc_base_exception_rollback_and_close_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """NEON-R28-1 + CARBON-R28-1 + NEON-R28-I1 + OPUS-R28-5:
    1. RealCameras removes dead `_maps` and stops the RealSense pipeline on BaseException during startup.
    2. RealCameras._capture() never caches a half-configured VideoCapture and releases it on BaseException.
    3. RealCameras._fresh() drops and releases the capture on BaseException during grab()/read().
    4. RealCameras.close() isolates Exception and BaseException across every UVC capture and `_pipeline.stop()`,
       re-raising the first non-Exception BaseException after all handles have closed."""
    # 1a. Healthy init has no dead _maps attribute.
    rs_ok = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs_ok)
    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    cams_ok = RealCameras(tmp_path / "none.yaml")
    assert not hasattr(cams_ok, "_maps")
    cams_ok.close()

    # 1b. wait_for_frames() raising KeyboardInterrupt stops the started RealSense pipeline.
    rs_ki = mock.MagicMock()
    rs_ki.pipeline.return_value.wait_for_frames.side_effect = KeyboardInterrupt("ctrl-c in wait_for_frames")
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs_ki)
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in wait_for_frames"):
        RealCameras(tmp_path / "none.yaml").intrinsics("depth")
    assert rs_ki.pipeline.return_value.stop.called

    # 1c. wait_for_frames() KeyboardInterrupt still propagates if pipeline.stop() raises RuntimeError.
    rs_ki2 = mock.MagicMock()
    rs_ki2.pipeline.return_value.wait_for_frames.side_effect = KeyboardInterrupt("ctrl-c in start")
    rs_ki2.pipeline.return_value.stop.side_effect = RuntimeError("device already gone")
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs_ki2)
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in start"):
        RealCameras(tmp_path / "none.yaml").intrinsics("depth")
    assert rs_ki2.pipeline.return_value.stop.called

    # 2. _capture() releases and never caches VideoCapture on KeyboardInterrupt during capture.set().
    cameras = RealCameras.__new__(RealCameras)
    cameras._devices = {"left_wrist": "/dev/null"}
    opened = _Capture()
    cv2_mock = mock.MagicMock()
    cv2_mock.VideoCapture.return_value = opened
    opened.set = mock.MagicMock(side_effect=KeyboardInterrupt("ctrl-c in set"))  # type: ignore[attr-defined]
    cameras._cv2 = cv2_mock
    cameras._captures = {}
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in set"):
        cameras._capture("left_wrist")
    assert opened.released and "left_wrist" not in cameras._captures

    #    Even if release() raises RuntimeError during BaseException cleanup, KeyboardInterrupt still propagates.
    broken_rel = _Stuck()
    broken_rel.set = mock.MagicMock(side_effect=KeyboardInterrupt("ctrl-c in set 2"))  # type: ignore[attr-defined]
    cv2_mock.VideoCapture.return_value = broken_rel
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in set 2"):
        cameras._capture("left_wrist")
    assert "left_wrist" not in cameras._captures

    # 3. _fresh() drops and releases capture on KeyboardInterrupt in grab() and read().
    class _KiGrab(_Capture):
        def grab(self) -> bool:
            raise KeyboardInterrupt("ctrl-c in grab")

    ki_grab = _KiGrab()
    cameras._captures = {"left_wrist": ki_grab}
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in grab"):
        cameras._fresh("left_wrist")
    assert ki_grab.released and "left_wrist" not in cameras._captures

    class _KiRead(_Capture):
        def read(self):
            raise KeyboardInterrupt("ctrl-c in read")

    ki_read = _KiRead()
    cameras._captures = {"left_wrist": ki_read}
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in read"):
        cameras._fresh("left_wrist")
    assert ki_read.released and "left_wrist" not in cameras._captures

    # 4a. close() isolates BaseException in first capture.release(), releasing remaining captures and stopping pipeline.
    class _KiRelease(_Capture):
        def __init__(self, msg: str) -> None:
            super().__init__()
            self.msg = msg

        def release(self) -> None:
            self.released = True
            raise KeyboardInterrupt(self.msg)

    cap_a = _KiRelease("first cap interrupt")
    cap_b = _Capture()
    pipe_a = mock.MagicMock()
    cameras._pipeline = pipe_a
    cameras._captures = {"left_wrist": cap_a, "right_wrist": cap_b}
    with pytest.raises(KeyboardInterrupt, match="first cap interrupt"):
        cameras.close()
    assert cap_a.released and cap_b.released
    assert pipe_a.stop.called and cameras._pipeline is None and not cameras._captures

    # 4b. close() with BaseException in both captures and pipeline.stop() closes all and re-raises the FIRST.
    cap_1 = _KiRelease("first interrupt")
    cap_2 = _KiRelease("second interrupt")
    pipe_b = mock.MagicMock()
    pipe_b.stop.side_effect = KeyboardInterrupt("third interrupt")
    cameras._pipeline = pipe_b
    cameras._captures = {"left_wrist": cap_1, "right_wrist": cap_2}
    with pytest.raises(KeyboardInterrupt, match="first interrupt"):
        cameras.close()
    assert cap_1.released and cap_2.released
    assert pipe_b.stop.called and cameras._pipeline is None and not cameras._captures

    # 4c. close() preserves capture BaseException even if pipeline.stop() raises RuntimeError.
    cap_c = _KiRelease("cap interrupt")
    pipe_c = mock.MagicMock()
    pipe_c.stop.side_effect = RuntimeError("pipeline gone")
    cameras._pipeline = pipe_c
    cameras._captures = {"left_wrist": cap_c}
    with pytest.raises(KeyboardInterrupt, match="cap interrupt"):
        cameras.close()
    assert pipe_c.stop.called and cameras._pipeline is None and not cameras._captures

    # 4d. close() propagates pipeline.stop() BaseException and suppresses pipeline.stop() RuntimeError (idempotent).
    pipe_d1 = mock.MagicMock()
    pipe_d1.stop.side_effect = KeyboardInterrupt("pipeline interrupt")
    cameras._pipeline = pipe_d1
    cameras._captures = {}
    with pytest.raises(KeyboardInterrupt, match="pipeline interrupt"):
        cameras.close()
    assert pipe_d1.stop.called and cameras._pipeline is None

    pipe_d2 = mock.MagicMock()
    pipe_d2.stop.side_effect = RuntimeError("already stopped")
    cameras._pipeline = pipe_d2
    cameras._captures = {}
    cameras.close()
    assert pipe_d2.stop.called and cameras._pipeline is None


