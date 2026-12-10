"""The iPhone on top of the tk1's head: its face, and eyes behind it. Optional: the robot runs without it.

The phone runs ios/TK1Face, which listens on TCP port 8766 and answers one JSON line per request (see
ios/TK1Face/RobotLink.swift). Its screen faces forward and shows the expressions the driving model chooses; its
front camera sees the people in front of it. Its rear cameras and LiDAR look backward over the robot's shoulders:
a rear view, depth behind the robot, and ARKit's tracking of where the phone is, which gives the robot measured
odometry.
"""

from __future__ import annotations

import base64
import contextlib
import io
import itertools
import json
import math
import socket
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from typing import Any, Protocol

import numpy as np

from lowlevel.client import DaemonNotAnswering
from skills.vision import Intrinsics, LinkCameras
from spec.kinematics import link_transforms
from spec.robot import PHONE

PORT = 8766
EXPRESSIONS = ("neutral", "happy", "thinking", "surprised", "sleepy", "listening")
STATUS_MOUNTS = frozenset({"head", "face"})
THERMAL_STATES = frozenset({"nominal", "fair", "serious", "critical", "unknown"})
CAPTION_MAX = 120
"""Characters of a caption: about three lines under the eyes. The app cuts a connection whose request runs past
ios/TK1Face's Lines.requestMax, and a cut costs the robot its pose reads for QUIET seconds (Neon review 2026-12-02, M12)."""


def _status_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("expected finite number")
    return number


def _caption(expression: str, text: str) -> None:
    if not isinstance(expression, str) or expression not in EXPRESSIONS:
        raise ValueError(f"expression must be one of {', '.join(EXPRESSIONS)}")
    if not isinstance(text, str):
        raise ValueError("caption must be a string")
    if len(text) > CAPTION_MAX:
        raise ValueError(f"a caption takes at most {CAPTION_MAX} characters, not {len(text)}")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("caption must be valid UTF-8") from error


class PhoneLike(Protocol):
    def face(self, expression: str, text: str = "") -> None: ...

    def photo(self) -> tuple[np.ndarray, Intrinsics]: ...

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        """Metres per pixel from the rear LiDAR, looking behind the robot."""
        ...

    def pose(self) -> np.ndarray | None:
        """The rear camera's 4x4 pose in ARKit's world, or None unless tracking is normal."""
        ...

    def new_origin(self) -> None:
        """Let the next pose come from any ARKit world, and later ones only from that world (SESSION)."""
        ...

    def status(self) -> dict[str, Any]: ...


FROM_ARKIT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
"""ARKit's world (y up, z toward the viewer) to a z-up world: (x, y, z) there is (x, -z, y) here."""


PHOTO_MAX_PIXELS = 3840 * 2880
"""The largest image ARKit's video formats give (its 4K format); the app sends its default, 1920 x 1440. A JPEG's
header sets how much memory decoding it takes, on the computer the control loop runs on (Neon review 2026-12-02, M12)."""


_REAL_NUMERIC = (int, float, np.integer, np.floating)
_NON_REAL_SCALAR = (bool, np.bool_, np.timedelta64)
_MAX_ARRAY_DIMS = 64
_MAX_ARRAY_ELEMENTS = PHOTO_MAX_PIXELS


def _as_real_float_array(
    raw: Any,
    name: str,
    *,
    max_dims: int = _MAX_ARRAY_DIMS,
    max_elements: int = _MAX_ARRAY_ELEMENTS,
) -> np.ndarray:
    """Validate an exact numpy ndarray of real numeric dtype and return a fresh float64 copy."""
    if type(raw) is not np.ndarray:
        raise ValueError(f"{name} must be a numpy ndarray of real numbers")
    if (
        raw.ndim > max_dims
        or raw.size > max_elements
        or any(dim > max_elements for dim in raw.shape)
        or raw.dtype.kind not in ("i", "u", "f")
    ):
        raise ValueError(f"{name} must be a numpy ndarray of real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.array(raw, dtype=np.float64, copy=True)


def _valid_intrinsics(intrinsics: Intrinsics) -> tuple[float, float, float, float]:
    values: list[float] = []
    for field in ("fx", "fy", "cx", "cy"):
        try:
            raw = getattr(intrinsics, field)
        except AttributeError as error:
            raise ValueError(f"intrinsics missing {field!r}") from error
        if isinstance(raw, _NON_REAL_SCALAR) or not isinstance(raw, _REAL_NUMERIC):
            raise ValueError(f"intrinsics.{field} must be a finite real number, got {raw!r}")
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"intrinsics.{field} must be a finite real number, got {raw!r}") from error
        if not math.isfinite(val):
            raise ValueError(f"intrinsics.{field} must be finite, got {raw!r}")
        values.append(val)
    fx, fy, cx, cy = values
    if not (fx > 0.0 and fy > 0.0):
        raise ValueError(f"intrinsics fx and fy must be positive, got fx={fx!r}, fy={fy!r}")
    return fx, fy, cx, cy


def _clean_neck_servos(servos: Mapping[str, float]) -> dict[str, float]:
    """Validate and extract finite real neck pan/tilt angles (rejecting bool, strings, complex, non-finite, overflow)."""
    if not isinstance(servos, Mapping):
        raise ValueError(f"servos must be a mapping, got {type(servos).__name__}")
    clean: dict[str, float] = {}
    for name in ("neck_pan", "neck_tilt"):
        if name not in servos:
            clean[name] = 0.0
            continue
        raw = servos[name]
        if isinstance(raw, _NON_REAL_SCALAR) or not isinstance(raw, _REAL_NUMERIC):
            raise ValueError(f"servo {name!r} angle must be a finite real number, got {raw!r}")
        try:
            angle = float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"servo {name!r} angle must be a finite real number, got {raw!r}") from error
        if not math.isfinite(angle):
            raise ValueError(f"servo {name!r} angle must be finite, got {raw!r}")
        clean[name] = angle
    return clean


def base_on_floor(camera_pose: np.ndarray, servos: Mapping[str, float]) -> tuple[float, float, float]:
    """The robot base's position (x, y) and heading on the floor, from the phone's rear-camera ARKit pose.

    ARKit's visual-inertial tracking maps the room as the phone moves and keeps a gravity-aligned world, whichever way
    the camera faces. Through the head's pan and tilt (`servos`) and the fixed mount, the camera's pose gives the
    base's: the robot's own odometry, measured rather than assumed. The world's origin and heading are wherever
    tracking started, so use differences.
    """
    pose = _as_real_float_array(camera_pose, "camera_pose", max_dims=2, max_elements=16)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("camera_pose must be a finite 4x4 transform")
    rear = _rear_camera(servos)
    camera = np.eye(4)
    with np.errstate(over="ignore", invalid="ignore"):
        camera[:3, :3] = FROM_ARKIT @ pose[:3, :3]
        camera[:3, 3] = FROM_ARKIT @ pose[:3, 3]
        base = camera @ np.linalg.inv(rear)
        result = (float(base[0, 3]), float(base[1, 3]), float(np.arctan2(base[1, 0], base[0, 0])))
    if not all(math.isfinite(v) for v in result):
        raise ValueError("base_on_floor produced a non-finite pose")
    return result


def _rear_camera(servos: Mapping[str, float]) -> np.ndarray:
    """The rear camera's 4x4 pose in the base frame, through the head's pan and tilt and the fixed mount."""
    mount = np.eye(4)
    mount[:3, :3] = np.array(PHONE.rear_camera_axes()).T
    mount[:3, 3] = PHONE.rear_camera
    head = link_transforms(_clean_neck_servos(servos))[PHONE.link]
    return head @ mount


def rear_points(depth: np.ndarray, intrinsics: Intrinsics, servos: Mapping[str, float]) -> np.ndarray:
    """Each reading of the rear LiDAR's depth map as a point in the base frame, shape (rows, columns, 3), NaN where it
    has none (zero, negative, NaN or infinite). The camera looks along its -z with x to the image's right and y up, as
    ARKit's and MuJoCo's do."""
    depth_arr = _as_real_float_array(depth, "depth", max_dims=2, max_elements=PHOTO_MAX_PIXELS)
    if depth_arr.ndim != 2:
        raise ValueError(f"depth must be a 2-D array, got shape {depth_arr.shape}")
    fx, fy, cx, cy = _valid_intrinsics(intrinsics)
    pose = _rear_camera(servos)
    if depth_arr.size == 0:
        return np.empty((*depth_arr.shape, 3), dtype=float)
    v, u = np.indices(depth_arr.shape)
    d = np.where(np.isfinite(depth_arr) & (depth_arr > 0.0), depth_arr, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        camera = np.stack([(u - cx) / fx * d, -(v - cy) / fy * d, -d], axis=-1)
        points = camera @ pose[:3, :3].T + pose[:3, 3]
    valid = np.isfinite(points).all(axis=-1, keepdims=True)
    return np.where(valid, points, np.nan)


def _intrinsics(reply: dict[str, Any]) -> Intrinsics:
    raw_intrinsics = reply["intrinsics"]
    if not isinstance(raw_intrinsics, list) or len(raw_intrinsics) != 4:
        raise ValueError("invalid intrinsics")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_intrinsics):
        raise ValueError("invalid intrinsics")
    raw_width, raw_height = reply["width"], reply["height"]
    if type(raw_width) is not int or type(raw_height) is not int:
        raise ValueError("invalid dimensions")
    fx, fy, cx, cy = (float(v) for v in raw_intrinsics)
    width, height = raw_width, raw_height
    if not (np.isfinite([fx, fy, cx, cy]).all() and fx > 0.0 and fy > 0.0 and width > 0 and height > 0):
        raise RuntimeError(f"the phone sent a camera model it cannot have ({width} x {height}, {fx}, {fy}, {cx}, {cy})")
    if width * height > PHOTO_MAX_PIXELS:
        raise RuntimeError(f"the phone sent a {width} x {height} image, more than its camera gives")
    return Intrinsics(width, height, fx, fy, cx, cy)


@contextlib.contextmanager
def _decoding(op: str) -> Iterator[None]:
    """A reply short of a field, or with one of the wrong kind, as a RuntimeError, which walk_to catches, in words of its
    own: the KeyError and TypeError decoding raised escaped walk_to and ended a walk past its own stop, and a
    ValueError's text carried the reply's own words to the model (Neon review 2026-12-02, M12)."""
    from PIL import Image

    try:
        yield
    except (KeyError, TypeError, ValueError, IndexError, OSError, OverflowError, Image.DecompressionBombError) as error:
        raise RuntimeError(
            f"the phone's {op} reply is malformed: update the TK1Face app, or find what else answers on port 8766"
        ) from error


UPSIDE_DOWN = "the phone is upside down in its frame: its USB-C end goes on the robot's left"


def _camera_pose(transform: Any) -> np.ndarray | None:
    """The 4x4 rear camera pose in a reply's column-major 16 numbers, or None if it is not 16 finite numbers: a NaN pose
    steered walk_to toward nowhere (Neon review 2026-12-02, M12)."""
    if not isinstance(transform, (list, tuple)) or len(transform) != 16:
        return None
    if any(
        isinstance(v, _NON_REAL_SCALAR) or not isinstance(v, _REAL_NUMERIC)
        for v in transform
    ):
        return None
    try:
        values = np.array([float(v) for v in transform], dtype=float)
    except (TypeError, ValueError, OverflowError):  # an integer past a float's range (re-check tk1-skills-2 R2-3)
        return None
    if values.shape != (16,) or not np.isfinite(values).all():
        return None
    return values.reshape(4, 4).T


def _upright(camera_pose: np.ndarray) -> bool:
    """Whether the rear camera's image up points up in ARKit's world (y up), as with the phone mounted as spec.robot.PHONE
    says. ARKit's axes are the phone's own whichever way the app draws its face, so upside down in its frame (turned 180
    degrees about the way the camera looks) the base's heading read twice the head's pan off, a turn moved its position
    0.57 m, and the rear depth put a thing on the left on the right and 0.34 m higher. Over the neck's range and 20
    degrees of body pitch this up component is at least 0.58 mounted right and at most -0.58 upside down (Neon review
    2026-12-02, M12)."""
    return bool(camera_pose[1, 1] > 0.0)


FRAME_MAX_AGE = 0.2
"""Seconds. An ARKit frame older than this is not used: a paused session (the app left the foreground, a call, a
system sheet, the camera taken for heat) keeps answering from its last frame, still 'tracking normal', and a frozen
pose reads as 'not moved' (Fable R3 R3-SN-7). ARKit runs at 60 frames a second, so a live frame is under 0.02 s old."""


def _stale(reply: dict[str, Any], what: str) -> str | None:
    """Why the frame behind `reply` must not be used, or None. A reply with no age is from an app that does not date its
    frames, so it fails closed too. So does an age of false (a bool is an int in Python) or one dated ahead of the phone's
clock (Neon review 2026-12-02, M12)."""
    age = reply.get("age")
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        return f"the phone's {what} carries no frame age: update the TK1Face app"
    try:
        age = float(age)  # JSON's integers have no bound: np.isfinite raised TypeError on one past a float's range
    except OverflowError:
        age = math.inf
    if not math.isfinite(age):
        return f"the phone's {what} carries no frame age: update the TK1Face app"
    if age < -FRAME_SKEW:
        return f"the phone's {what} is dated {-age:.2f} s ahead of its clock: the app is not one this robot knows"
    if age > FRAME_MAX_AGE:
        return f"the phone's {what} is {age:.2f} s old: its camera session has stopped"
    return None
FRAME_SKEW = 0.02
"""Seconds a frame's age may read below zero: ARKit dates a frame and the app reads the clock as it answers, on the
same uptime clock, so a live age is never negative by more than a rounding."""

REPLY_MAX = 16 << 20
"""Bytes a reply may hold before it ends. A full rear photo is about 1 MB as base64: a stream with no newline is not the
app, and it grew the buffer until the computer ran out of memory (Neon review 2026-12-02, M12)."""

REASONS = frozenset(
    {
        "the camera session is interrupted",
        "no camera frame yet",
        "no LiDAR depth yet",
        "the phone's reply held a number that is not finite",
        "the phone could not encode its reply",
        "the request is not a JSON object",
        "the app has no such expression",
    }
)
"""Every reason ios/TK1Face refuses with, besides "unknown op <op>". Port 8766 answers anyone on the robot's network, so
a reason that is not one of these is not passed on: the model driving the robot reads tool failures, and a reply
written by something else could tell it what to do (Neon review 2026-12-02, C14)."""

QUIET = 10.0
"""After the phone fails to answer, calls fail at once for this long, so a missing phone never stalls the robot."""
PHOTO_TIMEOUT = 2.0
"""Seconds a photo may take: the app encodes a full rear frame, which the 0.5 s of the small replies does not allow
for. A photo that still times out does not start the QUIET wait: the phone is slow with one picture, not gone, and
walk_to's pose reads go on."""


LOOKUP_WAIT = 0.1
"""Seconds the first call to find a name lookup running waits for it. A name lookup has no timeout of its own (Avahi
gives up on a missing .local name after 5 s), so it runs on a thread of its own, once, and a call that finds it
unfinished fails: a lookup inside walk_to's loop stalled the walk past the daemon's velocity hold (review 2026-12-01,
TKS-3). Later calls fail at once until it ends: each waited 0.1 s, so for those 5 s every pose read in walk_to's loop
did (Neon review 2026-12-02, M12). It starts when the Phone is made, and a call that finds it still running costs no
QUIET wait: the first call used to start it, and a phone whose first mDNS answer took more than 0.1 s counted as missing
for 10 s (check 2026-12-02, CRS-8)."""


class _Resolving(ConnectionError):
    """The phone's name is still being looked up."""


SESSION = (
    "Each ARKit session has a world of its own, which the app names in a reply's \"session\", and walk_to differences "
    "every pose from the one it started on: a session that restarted mid-walk moved the origin and the walk steered on "
    "the jump (Neon review 2026-12-02, M12). A Phone takes poses from the first world it sees after new_origin, which "
    "walk_to and phone-track call before their first read, and from no other until new_origin is called again. A reply "
    "that names no world gives no pose. A timer stood in for new_origin: a first read that was not a pose kept every "
    "later one out for as long as reads came less than 2 s apart, and a pause of 2 s mid-walk let the new world in "
    "(re-check tk1-skills-2 R2-1, R2-2)."
)

LOCK_WAIT = 0.1
"""Seconds a pose read waits for another call's reply before it gives up, with no QUIET wait. The small replies take a
few milliseconds; a photo can take PHOTO_TIMEOUT, and walk_to must not wait that long for a pose: it has to renew its
velocity request every 0.5 s (lowlevel.daemon.VELOCITY_HOLD), so it steers on dead reckoning for those reads. Foreground
calls (face, status, depth, photo) wait up to max(PHOTO_TIMEOUT, timeout) + self.timeout in strict FIFO order so healthy
rear photos never fail them and concurrent callers never starve."""


class _FifoLock:
    """Non-reentrant fair FIFO mutex: waiters acquire strictly in arrival order, waking only the next waiter."""

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._held = False
        self._waiters: deque[threading.Condition] = deque()

    def acquire(self, timeout: float | None = None) -> bool:
        with self._mutex:
            if not self._held and not self._waiters:
                self._held = True
                return True
            if timeout is not None and (math.isnan(timeout) or timeout <= 0.0):
                return False
            waiter = threading.Condition(self._mutex)
            self._waiters.append(waiter)
            deadline = None if timeout is None or math.isinf(timeout) else time.monotonic() + timeout
            queued = True
            try:
                while self._held or self._waiters[0] is not waiter:
                    if deadline is None:
                        waiter.wait()
                    else:
                        remaining = deadline - time.monotonic()
                        if not (remaining > 0.0):
                            return False
                        waiter.wait(remaining)
                self._waiters.popleft()
                queued = False
                self._held = True
                return True
            finally:
                if queued:
                    was_head = bool(self._waiters) and self._waiters[0] is waiter
                    self._waiters.remove(waiter)
                    if was_head and not self._held and self._waiters:
                        self._waiters[0].notify()

    def release(self) -> None:
        with self._mutex:
            if not self._held:
                raise RuntimeError("cannot release an unacquired lock")
            self._held = False
            if self._waiters:
                self._waiters[0].notify()


class Phone:
    def __init__(self, host: str = "tk1-face.local", port: int = PORT, timeout: float = 0.5) -> None:
        self.address, self.timeout = (host, port), timeout
        self._resolved: list[tuple[int, Any]] | None = None
        self._lookup = threading.Thread()
        self._waited: threading.Thread | None = None
        """The lookup a call has already waited LOOKUP_WAIT for."""
        self._socket: socket.socket | None = None
        self._buffer = b""
        self._closed = False
        self._sock_lock = threading.Lock()
        """Serializes _closed/_socket publication, shutdown, and close; always ordered inside _lock, never held across I/O."""
        self._ids = itertools.count(1)
        self._quiet_until = 0.0
        self._world: str | None = None
        """The ARKit session the poses returned come from, or None until the first pose after new_origin (SESSION)."""
        self._lock = _FifoLock()
        """One request and its reply at a time, served in FIFO arrival order. walk_to reads the pose on its own thread
        while a tool asks for a rear view or shows a face; two requests on the one socket read each other's replies,
        and every pose read then failed for QUIET seconds (Fable R1 S11, R4 R4-SN-11)."""
        self._look_up()

    def __enter__(self) -> Phone:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _close_socket(self) -> None:
        """Close and clear the live socket under _sock_lock (always called while holding _lock)."""
        with self._sock_lock:
            sock = self._socket
            self._socket = None
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
        self._buffer = b""

    def _close_socket_if_closed(self) -> None:
        """Close and clear the live socket when close() has been requested (always called while holding _lock)."""
        with self._sock_lock:
            if not self._closed:
                return
            sock = self._socket
            self._socket = None
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
        self._buffer = b""

    def close(self) -> None:
        """Close any open socket and reject further calls cleanly (idempotent)."""
        pending: BaseException | None = None
        with self._sock_lock:
            self._closed = True
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                except BaseException as exc:
                    pending = exc
        try:
            self._lock.acquire()
            try:
                self._close_socket()
            finally:
                self._lock.release()
        except BaseException as exc:
            if pending is None:
                pending = exc
        if pending is not None:
            raise pending

    def _call(
        self,
        op: str,
        timeout: float | None = None,
        *,
        lock_wait: float | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        """`timeout` is for a reply that takes longer than the rest; running out of it costs no QUIET wait."""
        with self._sock_lock:
            if self._closed:
                raise ConnectionError("the phone client is closed")
        effective_timeout = self.timeout if timeout is None else timeout
        wait = max(PHOTO_TIMEOUT, effective_timeout) + self.timeout if lock_wait is None else lock_wait
        if not self._lock.acquire(timeout=wait):
            with self._sock_lock:
                if self._closed:
                    raise ConnectionError("the phone client is closed")
            raise ConnectionError("the phone is busy with another request")
        try:
            with self._sock_lock:
                closed = self._closed
            if closed:
                raise ConnectionError("the phone client is closed")
            if time.monotonic() < self._quiet_until:
                raise ConnectionError("the phone is not answering")
            completed = False
            try:
                reply = self._exchange(op, params, effective_timeout)
                completed = True
            except (OSError, ValueError, RecursionError) as failure:
                with self._sock_lock:
                    closed = self._closed
                if closed:
                    raise ConnectionError("the phone client is closed") from failure
                if not isinstance(failure, _Resolving) and (timeout is None or not isinstance(failure, TimeoutError)):
                    self._quiet_until = time.monotonic() + QUIET
                raise ConnectionError(f"the phone is not answering: {failure}") from failure
            finally:
                if not completed:
                    self._close_socket()
        finally:
            try:
                self._close_socket_if_closed()
            finally:
                self._lock.release()
        ok = reply.get("ok")
        if ok is not True:
            if ok is not False:
                raise RuntimeError(
                    f"the phone's {op} reply is malformed: update the TK1Face app, or find what else answers on port 8766"
                )
            reason = reply.get("reason")
            if not isinstance(reason, str) or (reason not in REASONS and reason != f"unknown op {op}"):
                reason = (
                    "the phone refused with a reason the TK1Face app does not send, so it is not shown: update the app,"
                    " or find what else answers on port 8766"
                )
            raise RuntimeError(reason)
        return reply

    def _resolve(self) -> None:
        host, port = self.address
        with contextlib.suppress(OSError, UnicodeError):
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            # Each whole address: an IPv6 link-local one needs its scope id (Neon review 2026-12-02, M12).
            self._resolved = [(family, address) for family, _, _, _, address in found] or None

    def _look_up(self) -> None:
        with self._sock_lock:
            if self._closed:
                return
            lookup = threading.Thread(target=self._resolve, daemon=True)
            self._lookup = lookup
            lookup.start()

    def _connect(self, deadline: float | None = None) -> socket.socket:
        if self._resolved is None:
            if self._waited is not self._lookup:
                self._waited = self._lookup
                self._lookup.join(LOOKUP_WAIT)
            if self._lookup.is_alive():
                raise _Resolving(f"{self.address[0]} does not resolve yet: set TK1_PHONE to the phone's IP address")
            if self._resolved is None:
                self._look_up()  # it found nothing: look again while the QUIET wait runs
                raise ConnectionError(f"{self.address[0]} does not resolve: set TK1_PHONE to the phone's IP address")
        now = time.monotonic()
        budget = self.timeout if deadline is None else min(self.timeout, max(deadline - now, 0.0))
        connect_deadline = now + budget
        failure: OSError = ConnectionError("the phone has no address")
        addrs = list(self._resolved)
        for index, (family, address) in enumerate(addrs):  # split budget across addresses so a blackhole never starves fallback
            with self._sock_lock:
                if self._closed:
                    raise ConnectionError("the phone client is closed")
            left = connect_deadline - time.monotonic()
            if left <= 0.0:
                break
            per_addr = left / (len(addrs) - index)
            connection = socket.socket(family, socket.SOCK_STREAM)
            try:
                connection.settimeout(max(per_addr, 1e-3))
                connection.connect(address)
                if index > 0:
                    self._resolved = [addrs[index], *addrs[:index], *addrs[index + 1 :]]
                return connection
            except OSError as error:
                with contextlib.suppress(OSError):
                    connection.close()
                failure = error
            except BaseException:
                with contextlib.suppress(OSError):
                    connection.close()
                raise
        self._resolved = None
        self._look_up()  # the phone may have a new address
        raise failure

    def _exchange(self, op: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        if self._socket is None:
            sock = self._connect(deadline)
            with self._sock_lock:
                if self._closed:
                    with contextlib.suppress(OSError):
                        sock.close()
                    raise ConnectionError("the phone client is closed")
                self._socket = sock
        else:
            sock = self._socket
        left = deadline - time.monotonic()
        if left <= 0.0:
            raise TimeoutError(f"the phone's reply did not end within {timeout:.1f} s")
        sock.settimeout(left)
        request_id = next(self._ids)
        sock.sendall((json.dumps({"op": op, "id": request_id, **params}) + "\n").encode())
        while b"\n" not in self._buffer:
            # The timeout is for the whole reply: a peer that sent a byte at a time never ran out of a per-read one.
            left = deadline - time.monotonic()
            if left <= 0.0:
                raise TimeoutError(f"the phone's reply did not end within {timeout:.1f} s")
            if len(self._buffer) > REPLY_MAX:
                raise ConnectionError(f"the phone's reply ran past {REPLY_MAX >> 20} MB without ending")
            sock.settimeout(left)
            chunk = sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("the phone closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        reply = json.loads(line)
        if not isinstance(reply, dict):  # a list or null raised AttributeError, past walk_to (Neon review 2026-12-02)
            raise ValueError("the phone's reply is not a JSON object")
        reply_id = reply.get("id")
        if type(reply_id) is not int or reply_id != request_id:  # bool is an int subclass: True == 1 (NEON-R12-5)
            raise ConnectionError(f"the phone's reply carries another request's id, not {request_id}")
        return reply

    def face(self, expression: str, text: str = "") -> None:
        _caption(expression, text)
        self._call("face", expression=expression, text=text)

    def photo(self) -> tuple[np.ndarray, Intrinsics]:
        from PIL import Image

        reply = self._call("photo", timeout=PHOTO_TIMEOUT)
        stale = _stale(reply, "photo")
        if stale:
            raise RuntimeError(stale)
        with _decoding("photo"):
            intrinsics = _intrinsics(reply)
            raw_jpeg = reply["jpeg"]
            if not isinstance(raw_jpeg, str):
                raise ValueError("invalid jpeg")
            image = Image.open(io.BytesIO(base64.b64decode(raw_jpeg, validate=True)))  # reads the header: the size, no pixels
            if image.size != (intrinsics.width, intrinsics.height):
                raise RuntimeError(
                    f"the phone's photo is {image.width} x {image.height}, not the {intrinsics.width} x "
                    f"{intrinsics.height} its reply says"
                )
            return np.asarray(image.convert("RGB")), intrinsics

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        reply = self._call("depth")
        stale = _stale(reply, "depth")
        if stale:
            raise RuntimeError(stale)
        with _decoding("depth"):
            raw_depth = reply["depth"]
            if not isinstance(raw_depth, str):
                raise ValueError("invalid depth")
            values = np.frombuffer(base64.b64decode(raw_depth, validate=True), dtype="<f4")
            intrinsics = _intrinsics(reply)
        camera = _camera_pose(reply.get("transform"))
        if camera is None:  # its pose says which way up the frame is
            raise RuntimeError("the phone's depth carries no pose: update the TK1Face app")
        if not _upright(camera):
            raise RuntimeError(UPSIDE_DOWN)
        if values.size != intrinsics.width * intrinsics.height:
            raise RuntimeError(f"the phone's depth holds {values.size} readings, not {intrinsics.width} x {intrinsics.height}")
        return values.reshape(intrinsics.height, intrinsics.width), intrinsics

    def new_origin(self) -> None:
        """A walk or a track starts: its first pose may come from any ARKit world, and the rest from that one (SESSION)."""
        self._world = None

    def pose(self) -> np.ndarray | None:
        reply = self._call("pose", lock_wait=LOCK_WAIT)
        self.last_pose = {key: reply.get(key) for key in ("tracking", "age")}  # why a pose was refused: skills.check
        if reply.get("tracking") != "normal" or _stale(reply, "pose"):
            return None  # an old frame is lost tracking: walk_to falls back to dead reckoning
        camera = _camera_pose(reply.get("transform"))
        if camera is None:
            return None  # a malformed or NaN pose is lost tracking too: walk_to dead-reckons
        if not _upright(camera):
            self.last_pose["tracking"] = f"normal, but {UPSIDE_DOWN}"
            return None
        world = reply.get("session")
        if not isinstance(world, str) or not world:
            self.last_pose["tracking"] = "normal, but the reply names no ARKit session: update the TK1Face app"
            return None
        if self._world is None:
            self._world = world
        elif world != self._world:  # its origin is in the old world
            self.last_pose["tracking"] = (
                "normal, but the phone's tracking restarted since this walk's first pose; its poses count from the next"
            )
            return None
        return camera

    def status(self) -> dict[str, Any]:
        reply = self._call("status")
        with _decoding("status"):
            mount = reply["mount"]
            if not isinstance(mount, str) or mount not in STATUS_MOUNTS:
                raise ValueError("invalid mount")
            battery = _status_float(reply["battery"])
            if battery != -1.0 and not (0.0 <= battery <= 1.0):
                raise ValueError("invalid battery")
            thermal = reply["thermal"]
            if not isinstance(thermal, str) or thermal not in THERMAL_STATES:
                raise ValueError("invalid thermal")
            raw_faces = reply["faces"]
            if not isinstance(raw_faces, list):
                raise ValueError("invalid faces")
            faces: list[list[float]] = []
            for item in raw_faces:
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError("invalid face")
                faces.append([_status_float(coord) for coord in item])
            return {"mount": mount, "battery": battery, "thermal": thermal, "faces": faces}


class SimPhone:
    """The simulated robot's phone: its rear camera on the head, rendered by the daemon, and a face that is remembered."""

    def __init__(self, link: Any) -> None:
        self._link = link
        self.expression, self.text = "neutral", ""

    def face(self, expression: str, text: str = "") -> None:
        _caption(expression, text)
        self.expression, self.text = expression, text

    def photo(self) -> tuple[np.ndarray, Intrinsics]:
        return LinkCameras(self._link).frame("phone_rear", depth=False)

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        return LinkCameras(self._link).frame("phone_rear", depth=True)

    def pose(self) -> np.ndarray | None:
        try:
            raw = self._link.call("phone_pose")
        except DaemonNotAnswering:
            raise
        except Exception as error:
            raise RuntimeError(f"the simulated phone's pose failed: {error}") from error
        return _camera_pose(raw)

    def close(self) -> None:
        """The simulated phone holds no socket of its own."""

    def new_origin(self) -> None:
        """The simulated phone has one world."""

    def status(self) -> dict[str, Any]:
        return {
            "mount": "head",
            "battery": 1.0,
            "thermal": "nominal",
            "faces": [],
            "showing": self.expression,
        }
