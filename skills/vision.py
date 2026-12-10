"""Cameras as the skills see them, and the geometry that turns a pixel into a point in the robot's frame.

Head cameras: the colour stereo pair ('eye_left', 'eye_right') and the RealSense D435i ('depth', with its
own colour stream). `locate` and `walk_to`'s forward obstacle check use the RealSense depth.
"""

from __future__ import annotations

import base64
import contextlib
import math
import os
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

from lowlevel.client import DaemonNotAnswering, RobotLink
from spec.kinematics import link_transforms
from spec.robot import DIMENSIONS

STEREO_CONFIG = Path(__file__).resolve().parent.parent / "config" / "stereo.yaml"


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"intrinsics '{name}' must be a positive int, got {val!r}")
        for name in ("fx", "fy"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"intrinsics '{name}' must be a finite positive number, got {val!r}")
        for name in ("cx", "cy"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"intrinsics '{name}' must be a finite number, got {val!r}")

    @staticmethod
    def from_fov(width: int, height: int, fovy_degrees: float) -> Intrinsics:
        focal = height / 2.0 / math.tan(math.radians(fovy_degrees) / 2.0)
        return Intrinsics(width, height, focal, focal, width / 2.0, height / 2.0)


class Cameras(Protocol):
    def color(self, name: str) -> np.ndarray:
        """RGB image, height x width x 3, uint8."""
        ...

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        """Depth in metres along the optical axis, aligned to the 'depth' camera, with that camera's intrinsics."""
        ...

    def intrinsics(self, name: str) -> Intrinsics: ...


def camera_offset(name: str) -> np.ndarray:
    """Optical centre in the head frame, metres."""
    d = DIMENSIONS
    if name == "depth":
        return np.array([d.eye_forward, d.depth_left, d.eye_height + d.depth_above_eyes])
    if name in ("head", "eye_left"):
        return np.array([d.eye_forward, d.eye_baseline / 2, d.eye_height])
    if name == "eye_right":
        return np.array([d.eye_forward, -d.eye_baseline / 2, d.eye_height])
    raise ValueError(f"unknown head camera {name!r}: expected 'depth', 'head', 'eye_left', or 'eye_right'")


def pixel_to_base(
    u: float | np.ndarray,
    v: float | np.ndarray,
    range_m: float | np.ndarray,
    intrinsics: Intrinsics,
    camera: str,
    servo_angles: dict[str, float],
) -> np.ndarray:
    """A pixel and its depth to a point in the robot's base frame. Arrays of pixels give a point each, shape (..., 3).

    Cameras look along the head's +X, image right is -Y; the depth camera is pitched down by DIMENSIONS.depth_pitch.
    """
    forward = np.asarray(range_m, dtype=float)
    left = -(u - intrinsics.cx) / intrinsics.fx * forward
    up = -(v - intrinsics.cy) / intrinsics.fy * forward
    pitch = DIMENSIONS.depth_pitch if camera == "depth" else 0.0
    c, s = np.cos(pitch), np.sin(pitch)
    in_head = np.stack([c * forward + s * up, left, -s * forward + c * up], axis=-1) + camera_offset(camera)
    head = link_transforms(servo_angles)["head"]
    return in_head @ head[:3, :3].T + head[:3, 3]


def base_to_pixel(
    point: np.ndarray, intrinsics: Intrinsics, camera: str, servo_angles: dict[str, float]
) -> tuple[float, float] | None:
    """Where a point in the base frame appears in a camera's image, (u, v): pixel_to_base backwards. None behind it."""
    head = link_transforms(servo_angles)["head"]
    x, left, z = head[:3, :3].T @ (np.asarray(point, dtype=float) - head[:3, 3]) - camera_offset(camera)
    pitch = DIMENSIONS.depth_pitch if camera == "depth" else 0.0
    c, s = np.cos(pitch), np.sin(pitch)
    forward, up = c * x - s * z, s * x + c * z
    if forward <= 0.0:
        return None
    return intrinsics.cx - left / forward * intrinsics.fx, intrinsics.cy - up / forward * intrinsics.fy


class CameraUnavailable(RuntimeError):
    """A camera could not be opened or read. Only the tool that needed it fails."""


REAL_CAMERA_NAMES = ("depth", "head", "eye_left", "eye_right", "left_wrist", "right_wrist")
"""Camera names supported by RealCameras and LazyCameras."""


class LazyCameras:
    """Opens the real cameras on first use, so a camera fault fails only the tools that need a camera, never stop,
    status or the head. A failed open is retried on the next call, and a RealSense that fails after opening is reset
    and started again on the next call, so plugging the camera back in recovers.

    Per-device locking: a walk abandoned by a cancelled tool keeps reading depth on its thread while the next tool
    looks, and neither the RealSense pipeline nor any single UVC capture may be entered twice (Neon review 2026-12-02,
    M11), while slow UVC reads must not stall RealSense depth reads (tk1-skills-mcp-8)."""

    def __init__(self, factory: Callable[[], Cameras], names: tuple[str, ...] = REAL_CAMERA_NAMES) -> None:
        self._factory = factory
        self._names = names
        self._cameras: Cameras | None = None
        self._init_lock = threading.Lock()
        self._rs_lock = threading.Lock()
        self._uvc_locks: dict[str, threading.Lock] = {name: threading.Lock() for name in UVC_SIZE}
        for cam_name in names:
            if cam_name != "depth" and cam_name not in ("head", "eye_left", "eye_right"):
                self._uvc_locks.setdefault(cam_name, threading.Lock())

    def _device_lock(self, name: str) -> threading.Lock:
        if name not in self._names:
            raise CameraUnavailable(
                f"the robot has no camera '{name}'. It has: {', '.join(self._names)}, and 'rear', the phone's"
            )
        if name == "depth":
            return self._rs_lock
        key = "stereo" if name in ("head", "eye_left", "eye_right") else name
        return self._uvc_locks[key]

    def _call(
        self, what: str, use: Callable[[Cameras], object], lock: threading.Lock, reopen: bool = True
    ):
        """`reopen`: a failure resets the RealSense (or closes a generic Cameras instance) to open afresh next call.
        Only the RealSense's: a wrist camera or a bad name must never close the RealSense."""
        with lock:
            with self._init_lock:
                if self._cameras is None:
                    try:
                        self._cameras = self._factory()
                    except Exception as error:
                        raise CameraUnavailable(
                            f"the cameras did not open: {type(error).__name__}: {error}"
                        ) from error
                cameras = self._cameras
            try:
                return use(cameras)
            except Exception as error:
                if not reopen:
                    raise CameraUnavailable(f"{what} failed: {type(error).__name__}: {error}") from error
                reset = getattr(cameras, "reset_depth", None)
                if callable(reset):
                    try:
                        reset()
                    except Exception:
                        pass  # a device already gone may not stop cleanly; the next call opens afresh either way
                else:
                    with self._init_lock:
                        if self._cameras is cameras:
                            self._cameras = None
                    try:
                        getattr(cameras, "close", lambda: None)()
                    except Exception:
                        pass
                raise CameraUnavailable(f"{what} failed: {type(error).__name__}: {error}") from error

    def color(self, name: str) -> np.ndarray:
        return self._call(
            f"camera '{name}'", lambda cameras: cameras.color(name), self._device_lock(name), reopen=name == "depth"
        )

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        return self._call("the depth camera", lambda cameras: cameras.depth(), self._rs_lock)

    def intrinsics(self, name: str) -> Intrinsics:
        return self._call(
            f"camera '{name}'", lambda cameras: cameras.intrinsics(name), self._device_lock(name), reopen=False
        )

    def close(self) -> None:
        """Close the opened Cameras instance if any, acquiring device locks in fixed order before `_init_lock`."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(self._rs_lock)
            for key in sorted(self._uvc_locks):
                stack.enter_context(self._uvc_locks[key])
            with self._init_lock:
                cameras = self._cameras
                self._cameras = None
            if cameras is not None:
                close = getattr(cameras, "close", None)
                if callable(close):
                    close()

    def __enter__(self) -> LazyCameras:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class LinkCameras:
    """Cameras rendered by a simulated robot, fetched over the daemon link."""

    NAMES = ("depth", "head", "eye_left", "eye_right", "phone_rear")
    """The cameras the simulated robot has. It has no wrist cameras, which the robot's `look` also offers."""

    def __init__(self, link: RobotLink) -> None:
        self._link = link

    def frame(self, name: str, depth: bool = False) -> tuple[np.ndarray, Intrinsics]:
        if name not in self.NAMES:  # by name, with what there is: the daemon's own error names neither (R4-SW-11)
            raise CameraUnavailable(
                f"the simulated robot has no camera '{name}'. It has: {', '.join(self.NAMES)}, and 'rear', the phone's"
            )
        name = "eye_left" if name == "head" else name
        try:
            reply = self._link.call("camera", name=name, depth=depth)
        except DaemonNotAnswering:
            raise  # the link itself is gone, not the camera: the skill's stop for a lost daemon takes it
        except Exception as error:
            # The daemon answers a render that raised with an error, which the link raises: it went past walk_to's
            # stop for CameraUnavailable. In process (DirectLink, SteppingLink) the render's own error arrives as it
            # was raised, and mujoco.FatalError is not a RuntimeError (Neon re-check 2026-12-02, tk1-skills-3 F1,
            # tk1-skills-5 R5-1)
            raise CameraUnavailable(f"the simulated camera '{name}' gave no frame: {error}") from error
        if not isinstance(reply, dict) or reply.get("ok") is False or "data" not in reply:
            # a KeyError here went past walk_to's stop for CameraUnavailable (Neon review 2026-12-02, M11)
            reason = reply.get("reason") if isinstance(reply, dict) else None
            raise CameraUnavailable(f"the simulated camera '{name}' gave no frame: {reason or reply!r}")
        try:
            width, height = reply["width"], reply["height"]
            fovy = reply["fovy_degrees"]
            if (
                type(width) is not int
                or type(height) is not int
                or width <= 0
                or height <= 0
                or isinstance(fovy, (bool, np.bool_, np.timedelta64))
                or not isinstance(fovy, (int, float, np.integer, np.floating))
                or not (0.0 < float(fovy) < 180.0)
            ):
                raise ValueError(f"invalid camera dimensions/fov: {width!r} x {height!r}, fovy={fovy!r}")
            raw_dtype = reply["dtype"]
            if not isinstance(raw_dtype, str):
                raise ValueError(f"invalid camera dtype: {raw_dtype!r}")
            dtype = np.dtype(raw_dtype)
            if depth:
                if dtype.kind != "f":
                    raise ValueError(f"invalid depth camera dtype: {raw_dtype!r}")
            elif dtype != np.dtype("uint8"):
                raise ValueError(f"invalid color camera dtype: {raw_dtype!r}")
            raw_data = reply["data"]
            if not isinstance(raw_data, (str, bytes, bytearray)):
                raise ValueError("invalid camera payload")
            raw = np.frombuffer(base64.b64decode(raw_data, validate=True), dtype=dtype)
            shape = (height, width) if depth else (height, width, 3)
            intrinsics = Intrinsics.from_fov(width, height, float(fovy))
            if not (
                math.isfinite(intrinsics.fx)
                and intrinsics.fx > 0.0
                and math.isfinite(intrinsics.fy)
                and intrinsics.fy > 0.0
            ):
                raise ValueError("non-finite camera intrinsics")
            return raw.reshape(shape), intrinsics
        except Exception as error:  # a field of the wrong kind, or a zero field of view
            raise CameraUnavailable(f"the simulated camera '{name}' sent a frame that does not decode: {error}") from error

    def color(self, name: str) -> np.ndarray:
        return self.frame(name, depth=False)[0]

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        return self.frame("depth", depth=True)

    def intrinsics(self, name: str) -> Intrinsics:
        return self.frame(name, depth=False)[1]

    def close(self) -> None:
        """LinkCameras borrows its daemon link and holds no local camera pipelines to close (idempotent)."""


UVC_QUEUE = 4
"""Frames OpenCV's V4L2 capture keeps queued (DEFAULT_V4L_BUFFERS, modules/videoio/src/cap_v4l.cpp). The capture stays
open between looks, so the driver fills the queue within 0.13 s of a read and drops everything after. The next read,
however much later, then returned the picture from just after the previous look: the scene before the head turned or
the hand moved (perception P4). A look drops this many frames first, which empties the queue whatever it held."""
UVC_SIZE = {"stereo": (1280, 480), "left_wrist": (640, 480), "right_wrist": (640, 480)}
"""Width and height asked of each UVC camera, pixels. The stereo board sends its two eyes side by side."""


FRAME_WAIT_MS = 200
"""How long a read waits for the RealSense's next frame, milliseconds: six frame periods at 30 fps. Left at
pyrealsense2's 5 s, one late frame mid-walk stalled walk_to past the daemon's velocity hold (review 2026-12-01, TKS-3);
a miss now fails the read, and walk_to stops because it cannot check the way."""


class RealCameras:
    """The robot's cameras: RealSense D435i through pyrealsense2, the stereo pair and wrist cameras through UVC.

    Optional `config/stereo.yaml` keys:
      - `devices`: maps `'stereo'`, `'left_wrist'`, `'right_wrist'` to non-negative V4L2 indices or non-empty paths.
      - `intrinsics`: optional calibrated stereo/UVC `Intrinsics` returned by `intrinsics(name)` for non-depth cameras
        (`'depth'` intrinsics always come from the live RealSense stream and are what `locate` and `walk_to` use).
    """

    NAMES = REAL_CAMERA_NAMES
    DEFAULT_DEVICES: dict[str, int | str] = {"stereo": 0, "left_wrist": 2, "right_wrist": 4}

    def __init__(self, config: Path = STEREO_CONFIG) -> None:
        import cv2

        self._cv2 = cv2
        self._rs: object | None = None
        loaded = yaml.safe_load(config.read_text()) if config.exists() else {}
        if loaded is None:
            settings: dict[str, object] = {}
        elif isinstance(loaded, dict):
            settings = loaded
        else:
            raise ValueError(f"{config}: expected a YAML mapping, got {type(loaded).__name__}")
        unknown_top = sorted((k for k in settings if k not in {"devices", "intrinsics"}), key=str)
        if unknown_top:
            raise ValueError(
                f"{config}: unknown setting(s) {', '.join(repr(k) for k in unknown_top)}; "
                "expected only 'devices' and/or 'intrinsics'"
            )
        raw_devices = settings.get("devices")
        self._device_errors: dict[str, str] = {}
        if raw_devices is None:
            self._devices: dict[str, int | str] = dict(self.DEFAULT_DEVICES)
        elif isinstance(raw_devices, dict):
            explicit: dict[str, int | str] = {}
            known_devices = set(UVC_SIZE)
            for key, value in raw_devices.items():
                if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (int, str)):
                    raise ValueError(
                        f"{config}: 'devices' entries must map string names to int or str, got {key!r}: {value!r}"
                    )
                if key not in known_devices:
                    raise ValueError(
                        f"{config}: unknown camera device {key!r}; expected one of {', '.join(sorted(known_devices))}"
                    )
                if isinstance(value, int) and value < 0:
                    raise ValueError(f"{config}: device {key!r} index must be non-negative, got {value!r}")
                if isinstance(value, str):
                    stripped = value.strip()
                    if not stripped:
                        raise ValueError(f"{config}: device {key!r} path must be non-empty, got {value!r}")
                    value = stripped
                explicit[key] = value
            # Deduplicate explicit entries with pure POSIX os.path.realpath (never normpath first, NEON-R5-5).
            seen_targets: dict[str, str] = {}
            for name, dev in explicit.items():
                raw_target = f"/dev/video{dev}" if isinstance(dev, int) else dev
                canonical = os.path.realpath(raw_target)
                if canonical in seen_targets:
                    raise ValueError(
                        f"{config}: duplicate V4L2 device {dev!r} (resolves to {canonical!r}) assigned to both "
                        f"{seen_targets[canonical]!r} and {name!r}"
                    )
                seen_targets[canonical] = name
            # Merge non-colliding defaults; a colliding unconfigured default in a partial `devices:` block is
            # deferred to that UVC camera only so RealSense depth() and explicit cameras keep working (OPUS-R5-9).
            devices = dict(explicit)
            for name, dev in self.DEFAULT_DEVICES.items():
                if name in devices:
                    continue
                canonical = os.path.realpath(f"/dev/video{dev}")
                if canonical in seen_targets:
                    owner = seen_targets[canonical]
                    msg = (
                        f"{config}: default {name!r} (/dev/video{dev}) collides with explicit {owner!r} "
                        f"({explicit[owner]!r} -> {canonical!r}); configure {name!r} explicitly in {config}"
                    )
                    self._device_errors[name] = msg
                    warnings.warn(msg, UserWarning, stacklevel=2)
                else:
                    devices[name] = dev
                    seen_targets[canonical] = name
            self._devices = devices
        else:
            raise ValueError(f"{config}: 'devices' must be a YAML mapping, got {type(raw_devices).__name__}")
        raw_intr = settings.get("intrinsics")
        if raw_intr is None:
            self._stereo_intrinsics = Intrinsics.from_fov(640, 480, 62.0)
        elif isinstance(raw_intr, dict):
            try:
                self._stereo_intrinsics = Intrinsics(**raw_intr)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{config}: invalid 'intrinsics' mapping: {error}") from error
        else:
            raise ValueError(f"{config}: 'intrinsics' must be a YAML mapping, got {type(raw_intr).__name__}")
        self._captures: dict[str, object] = {}
        self._pipeline: object | None = None
        self._depth_intrinsics: Intrinsics | None = None

    def _start_realsense(self) -> None:
        if self._rs is None:
            import pyrealsense2 as rs

            self._rs = rs
        rs = self._rs
        pipeline = rs.pipeline()
        config_rs = rs.config()
        config_rs.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config_rs.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        profile = pipeline.start(config_rs)
        try:
            self._align = rs.align(rs.stream.color)
            self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self._depth_intrinsics = Intrinsics(
                int(intr.width), int(intr.height), float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy)
            )
            pipeline.wait_for_frames()  # the streams' start takes longer than FRAME_WAIT_MS
            self._pipeline = pipeline
        except BaseException:
            # Nothing will call close on cameras that never opened, and a started pipeline left running holds the
            # device, so the next open finds it busy (Neon re-check 2026-12-02, tk1-skills-3 F3; NEON-R28-1)
            self._pipeline = None
            self._depth_intrinsics = None
            try:
                pipeline.stop()
            except Exception:
                pass  # a device gone mid-start may not stop cleanly; the error that stopped the start is the one to see
            raise

    def reset_depth(self) -> None:
        """Stop only the RealSense pipeline so the next depth read restarts it without disturbing open UVC captures."""
        pipeline = self._pipeline
        self._pipeline = None
        self._depth_intrinsics = None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    def _capture(self, device: str):
        err = getattr(self, "_device_errors", {}).get(device)
        if err is not None:
            raise ValueError(err)
        if device not in self._captures:
            cv2 = self._cv2
            capture = cv2.VideoCapture(self._devices[device], cv2.CAP_V4L2)
            try:
                # The format first: the sizes and rates a camera offers depend on it. Left alone OpenCV asks for YUYV,
                # at which two wrist cameras and the speakerphone do not fit the hub's one USB 2 upstream (P5).
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                width, height = UVC_SIZE[device]
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, 30)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # a driver may not honour it, so _fresh drops a queue too
            except BaseException:
                # Released and never cached half set up (Neon re-check 2026-12-02, tk1-skills-5 R5-3; NEON-R28-1)
                try:
                    capture.release()
                except Exception:
                    pass
                raise
            self._captures[device] = capture
        return self._captures[device]

    def _fresh(self, device: str) -> np.ndarray:
        """An RGB frame the camera took after this call began, at the size asked for."""
        capture = self._capture(device)
        width, height = UVC_SIZE[device]
        try:
            for _ in range(UVC_QUEUE):
                capture.grab()
            ok, frame = capture.read()
            if ok and frame is not None and frame.shape[:2] == (height, width):
                return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        except BaseException:
            # A camera unplugged or interrupted mid-read can raise rather than return no frame; kept, the broken
            # capture answered every later look the same (Neon re-check 2026-12-02, tk1-skills-3 F3, R5-3; NEON-R28-1)
            self._drop(device)
            raise
        self._drop(device)  # opened afresh on the next look, so plugging the camera back in recovers
        if not ok or frame is None:
            raise RuntimeError(f"camera '{device}' returned no frame")
        raise RuntimeError(
            f"camera '{device}' delivers {frame.shape[1]} x {frame.shape[0]}, not the {width} x {height} asked for"
        )

    def color(self, name: str) -> np.ndarray:
        if name not in self.NAMES:
            raise ValueError(
                f"the robot has no camera '{name}'. It has: {', '.join(self.NAMES)}, and 'rear', the phone's"
            )
        if name in ("head", "eye_left", "eye_right"):
            frame = self._fresh("stereo")
            half = frame.shape[1] // 2
            return frame[:, half:] if name == "eye_right" else frame[:, :half]
        if name == "depth":
            color = self._frames().get_color_frame()
            if not color:
                raise RuntimeError("the RealSense gave no colour frame")
            return np.asanyarray(color.get_data()).copy()
        return self._fresh(name)

    def _frames(self):
        """A frameset the RealSense took after this call began, aligned to colour. What the pipeline had queued is
        dropped first: a look right after the head moved could read the frames from before it moved (Neon review
        2026-12-02, M11). Costs up to one frame period, 33 ms."""
        if self._pipeline is None:
            self._start_realsense()
        assert self._pipeline is not None
        for _ in range(UVC_QUEUE):
            if not self._pipeline.poll_for_frames():
                break
        return self._align.process(self._pipeline.wait_for_frames(FRAME_WAIT_MS))

    def _drop(self, device: str) -> None:
        capture = self._captures.pop(device, None)
        if capture is None:
            return
        try:
            capture.release()
        except Exception:
            pass  # a device already gone may not release cleanly; it is forgotten either way

    def close(self) -> None:
        """Stop the RealSense and release the UVC cameras, clearing pipeline state so a later read can reopen cleanly.
        Each on its own: one that failed to release left the others and the RealSense held (Neon re-check 2026-12-02,
        tk1-skills-3 F3; OPUS-R2-9). Regular Exceptions are suppressed; non-Exception BaseExceptions are deferred
        until every remaining capture and the RealSense pipeline have been closed, then the first is re-raised."""
        pending: BaseException | None = None
        for device in list(self._captures):
            try:
                self._drop(device)
            except BaseException as exc:
                if pending is None:
                    pending = exc
        try:
            self.reset_depth()
        except BaseException as exc:
            if pending is None:
                pending = exc
        if pending is not None:
            raise pending

    def __enter__(self) -> RealCameras:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        frame = self._frames().get_depth_frame()
        if not frame:
            raise RuntimeError("the RealSense gave no depth frame")
        assert self._depth_intrinsics is not None
        raw = np.asanyarray(frame.get_data()).astype(np.float32) * self._depth_scale
        raw[raw == 0.0] = np.nan
        return raw, self._depth_intrinsics

    def intrinsics(self, name: str) -> Intrinsics:
        """Camera intrinsics: live stream intrinsics for 'depth', or validated config/stereo.yaml `intrinsics:` for
        stereo/UVC cameras."""
        if name not in self.NAMES:
            raise ValueError(
                f"the robot has no camera '{name}'. It has: {', '.join(self.NAMES)}, and 'rear', the phone's"
            )
        if name == "depth":
            if self._depth_intrinsics is None:
                self._start_realsense()
            assert self._depth_intrinsics is not None
            return self._depth_intrinsics
        return self._stereo_intrinsics
