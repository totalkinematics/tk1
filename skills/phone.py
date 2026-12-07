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
from collections.abc import Iterator, Mapping
from typing import Any, Protocol

import numpy as np

from lowlevel.client import DaemonNotAnswering
from skills.vision import Intrinsics
from spec.kinematics import link_transforms
from spec.robot import PHONE

PORT = 8766
EXPRESSIONS = ("neutral", "happy", "thinking", "surprised", "sleepy", "listening")
CAPTION_MAX = 120
"""Characters of a caption: about three lines under the eyes. The app cuts a connection whose request runs past
ios/TK1Face's REQUEST_MAX, and a cut costs the robot its pose reads for QUIET seconds (Neon review 2026-12-02, M12)."""


def _caption(expression: str, text: str) -> None:
    if expression not in EXPRESSIONS:
        raise ValueError(f"expression must be one of {', '.join(EXPRESSIONS)}")
    if len(text) > CAPTION_MAX:
        raise ValueError(f"a caption takes at most {CAPTION_MAX} characters, not {len(text)}")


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


def base_on_floor(camera_pose: np.ndarray, servos: Mapping[str, float]) -> tuple[float, float, float]:
    """The robot base's position (x, y) and heading on the floor, from the phone's rear-camera ARKit pose.

    ARKit's visual-inertial tracking maps the room as the phone moves and keeps a gravity-aligned world, whichever way
    the camera faces. Through the head's pan and tilt (`servos`) and the fixed mount, the camera's pose gives the
    base's: the robot's own odometry, measured rather than assumed. The world's origin and heading are wherever
    tracking started, so use differences.
    """
    camera = np.eye(4)
    camera[:3, :3] = FROM_ARKIT @ camera_pose[:3, :3]
    camera[:3, 3] = FROM_ARKIT @ camera_pose[:3, 3]
    base = camera @ np.linalg.inv(_rear_camera(servos))
    return float(base[0, 3]), float(base[1, 3]), float(np.arctan2(base[1, 0], base[0, 0]))


def _rear_camera(servos: Mapping[str, float]) -> np.ndarray:
    """The rear camera's 4x4 pose in the base frame, through the head's pan and tilt and the fixed mount."""
    mount = np.eye(4)
    mount[:3, :3] = np.array(PHONE.rear_camera_axes()).T
    mount[:3, 3] = PHONE.rear_camera
    head = link_transforms({name: servos.get(name, 0.0) for name in ("neck_pan", "neck_tilt")})[PHONE.link]
    return head @ mount


def rear_points(depth: np.ndarray, intrinsics: Intrinsics, servos: Mapping[str, float]) -> np.ndarray:
    """Each reading of the rear LiDAR's depth map as a point in the base frame, shape (rows, columns, 3), NaN where it
    has none (zero, negative, NaN or infinite). The camera looks along its -z with x to the image's right and y up, as
    ARKit's and MuJoCo's do."""
    v, u = np.indices(depth.shape)
    d = np.where(np.isfinite(depth) & (depth > 0.0), depth, np.nan)
    camera = np.stack([(u - intrinsics.cx) / intrinsics.fx * d, -(v - intrinsics.cy) / intrinsics.fy * d, -d], axis=-1)
    pose = _rear_camera(servos)
    return camera @ pose[:3, :3].T + pose[:3, 3]


PHOTO_MAX_PIXELS = 3840 * 2880
"""The largest image ARKit's video formats give (its 4K format); the app sends its default, 1920 x 1440. A JPEG's
header sets how much memory decoding it takes, on the computer the control loop runs on (Neon review 2026-12-02, M12)."""


def _intrinsics(reply: dict[str, Any]) -> Intrinsics:
    fx, fy, cx, cy = (float(v) for v in reply["intrinsics"])
    width, height = int(reply["width"]), int(reply["height"])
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
    try:
        values = np.array(transform, dtype=float)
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
"""Seconds a call waits for another call's reply before it gives up, with no QUIET wait. The small replies take a few
milliseconds; a photo can take PHOTO_TIMEOUT, and walk_to must not wait that long for a pose: it has to renew its
velocity request every 0.5 s (lowlevel.daemon.VELOCITY_HOLD), so it steers on dead reckoning for those reads."""


class Phone:
    def __init__(self, host: str = "tk1-face.local", port: int = PORT, timeout: float = 0.5) -> None:
        self.address, self.timeout = (host, port), timeout
        self._resolved: list[tuple[int, Any]] | None = None
        self._lookup = threading.Thread()
        self._waited: threading.Thread | None = None
        """The lookup a call has already waited LOOKUP_WAIT for."""
        self._socket: socket.socket | None = None
        self._buffer = b""
        self._ids = itertools.count(1)
        self._quiet_until = 0.0
        self._world: str | None = None
        """The ARKit session the poses returned come from, or None until the first pose after new_origin (SESSION)."""
        self._lock = threading.Lock()
        """One request and its reply at a time. walk_to reads the pose on its own thread while a tool asks for a rear
        view or shows a face; two requests on the one socket read each other's replies, and every pose read then
        failed for QUIET seconds (Fable R1 S11, R4 R4-SN-11)."""
        self._look_up()

    def _call(self, op: str, timeout: float | None = None, **params: Any) -> dict[str, Any]:
        """`timeout` is for a reply that takes longer than the rest; running out of it costs no QUIET wait."""
        if not self._lock.acquire(timeout=LOCK_WAIT):
            raise ConnectionError("the phone is busy with another request")
        try:
            if time.monotonic() < self._quiet_until:
                raise ConnectionError("the phone is not answering")
            try:
                reply = self._exchange(op, params, timeout or self.timeout)
            except (OSError, ValueError) as failure:
                if self._socket is not None:
                    self._socket.close()  # each failure left its socket open; a phone that kept failing used them up
                self._socket, self._buffer = None, b""  # a late reply would be read as the next request's
                if not isinstance(failure, _Resolving) and (timeout is None or not isinstance(failure, TimeoutError)):
                    self._quiet_until = time.monotonic() + QUIET
                raise ConnectionError(f"the phone is not answering: {failure}") from failure
        finally:
            self._lock.release()
        if not reply.get("ok"):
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
        with contextlib.suppress(OSError):
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            # Each whole address: an IPv6 link-local one needs its scope id (Neon review 2026-12-02, M12).
            self._resolved = [(family, address) for family, _, _, _, address in found] or None

    def _look_up(self) -> None:
        self._lookup = threading.Thread(target=self._resolve, daemon=True)
        self._lookup.start()

    def close(self) -> None:
        """Close any open TCP connection to the phone."""
        with self._lock:
            if self._socket is not None:
                with contextlib.suppress(OSError):
                    self._socket.close()
                self._socket = None
                self._buffer = b""

    def __enter__(self) -> Phone:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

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
                connection.close()
                failure = error
        self._resolved = None
        self._look_up()  # the phone may have a new address
        raise failure

    def _exchange(self, op: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        if self._socket is None:
            self._socket = self._connect(deadline)
        left = deadline - time.monotonic()
        if left <= 0.0:
            raise TimeoutError(f"the phone's reply did not end within {timeout:.1f} s")
        self._socket.settimeout(left)
        request_id = next(self._ids)
        self._socket.sendall((json.dumps({"op": op, "id": request_id, **params}) + "\n").encode())
        while b"\n" not in self._buffer:
            # The timeout is for the whole reply: a peer that sent a byte at a time never ran out of a per-read one.
            left = deadline - time.monotonic()
            if left <= 0.0:
                raise TimeoutError(f"the phone's reply did not end within {timeout:.1f} s")
            if len(self._buffer) > REPLY_MAX:
                raise ConnectionError(f"the phone's reply ran past {REPLY_MAX >> 20} MB without ending")
            self._socket.settimeout(left)
            chunk = self._socket.recv(1 << 20)
            if not chunk:
                raise ConnectionError("the phone closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        reply = json.loads(line)
        if not isinstance(reply, dict):  # a list or null raised AttributeError, past walk_to (Neon review 2026-12-02)
            raise ValueError("the phone's reply is not a JSON object")
        if reply.get("id") != request_id:  # its id is not echoed: it is the peer's own words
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
            image = Image.open(io.BytesIO(base64.b64decode(reply["jpeg"])))  # reads the header: the size, no pixels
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
            values = np.frombuffer(base64.b64decode(reply["depth"]), dtype="<f4")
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
        reply = self._call("pose")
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
            mount, battery, thermal, faces = reply["mount"], reply["battery"], reply["thermal"], reply["faces"]
            if not isinstance(mount, str) or not isinstance(thermal, str):
                raise ValueError("mount and thermal must be strings")
            if isinstance(battery, bool) or not isinstance(battery, (int, float)):
                raise ValueError("battery must be a number")
            battery_val = float(battery)
            if not math.isfinite(battery_val):
                raise ValueError("battery must be finite")
            if not isinstance(faces, list):
                raise ValueError("faces must be a list")
            return {"mount": mount, "battery": battery_val, "thermal": thermal, "faces": faces}


class SimPhone:
    """The simulated robot's phone: its rear camera on the head, rendered by the daemon, and a face that is remembered."""

    def __init__(self, link: Any) -> None:
        self._link = link
        self.expression, self.text = "neutral", ""

    def face(self, expression: str, text: str = "") -> None:
        _caption(expression, text)
        self.expression, self.text = expression, text

    def _camera(self, depth: bool) -> tuple[np.ndarray, Intrinsics]:
        what = "depth" if depth else "photo"
        try:
            reply = self._link.call("camera", name="phone_rear", depth=depth)
        except DaemonNotAnswering:
            raise
        except Exception as error:
            raise RuntimeError(f"the simulated phone's {what} failed: {error}") from error
        if not isinstance(reply, dict) or reply.get("ok") is False or "data" not in reply:
            reason = reply.get("reason") if isinstance(reply, dict) else None
            raise RuntimeError(f"the simulated phone's {what} gave no frame: {reason or reply!r}")
        try:
            raw = np.frombuffer(base64.b64decode(reply["data"]), dtype=reply["dtype"])
            shape = (reply["height"], reply["width"]) if depth else (reply["height"], reply["width"], 3)
            return raw.reshape(shape), Intrinsics.from_fov(reply["width"], reply["height"], reply["fovy_degrees"])
        except Exception as error:
            raise RuntimeError(f"the simulated phone's {what} sent a frame that does not decode: {error}") from error

    def photo(self) -> tuple[np.ndarray, Intrinsics]:
        return self._camera(depth=False)

    def depth(self) -> tuple[np.ndarray, Intrinsics]:
        return self._camera(depth=True)

    def pose(self) -> np.ndarray | None:
        try:
            raw = self._link.call("phone_pose")
        except DaemonNotAnswering:
            raise
        except Exception as error:
            raise RuntimeError(f"the simulated phone's pose failed: {error}") from error
        try:
            return np.array(raw, dtype=float).reshape(4, 4).T
        except Exception as error:
            raise RuntimeError(f"the simulated phone's pose did not decode: {error}") from error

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
