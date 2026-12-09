"""The iPhone on the head: the robot speaks the app's protocol, sees behind itself, and knows where it is."""

from __future__ import annotations

import base64
import io
import json
import socketserver
import threading
import time

import numpy as np
import pytest
from PIL import Image

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.phone import Phone, SimPhone, base_on_floor
from skills.robot import Robot
from spec.robot import STAND


class FakeApp(socketserver.StreamRequestHandler):
    """Answers as ios/TK1Face/RobotLink.swift does."""

    shown: list[tuple[str, str]] = []
    age = 0.01
    """Seconds since the ARKit frame the app answers from was captured."""
    photo_delay = 0.0
    """Seconds the app takes to encode a photo."""

    def handle(self) -> None:
        for line in self.rfile:
            request = json.loads(line)
            reply = {"id": request["id"], "ok": True}
            if request["op"] == "face":
                FakeApp.shown.append((request["expression"], request["text"]))
            elif request["op"] == "photo":
                time.sleep(FakeApp.photo_delay)
                buffer = io.BytesIO()
                Image.new("RGB", (64, 48), (200, 30, 30)).save(buffer, format="JPEG")
                reply |= {
                    "width": 64,
                    "height": 48,
                    "intrinsics": [50.0, 50.0, 32.0, 24.0],
                    "jpeg": base64.b64encode(buffer.getvalue()).decode(),
                    "age": FakeApp.age,
                }
            elif request["op"] == "depth":
                depth = np.full((4, 6), 1.25, dtype="<f4")
                reply |= {
                    "width": 6,
                    "height": 4,
                    "intrinsics": [5.0, 5.0, 3.0, 2.0],
                    "depth": base64.b64encode(depth.tobytes()).decode(),
                    "transform": [float(v) for v in np.eye(4).T.reshape(-1)],
                    "age": FakeApp.age,
                }
            elif request["op"] == "pose":
                reply |= {
                    "tracking": "normal",
                    "transform": [float(v) for v in np.eye(4).T.reshape(-1)],
                    "age": FakeApp.age,
                    "session": "world-1",
                }
            elif request["op"] == "status":
                reply |= {"mount": "face", "battery": 0.8, "thermal": "nominal", "faces": [[0.0, 0.1, 0.6]]}
            self.wfile.write((json.dumps(reply) + "\n").encode())


@pytest.fixture
def app():
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeApp)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    phone = Phone("127.0.0.1", server.server_address[1])
    try:
        yield phone
    finally:
        phone.close()
        server.shutdown()
        server.server_close()


def test_the_robot_speaks_the_phone_app_protocol(app: Phone) -> None:
    app.face("happy", "Hello")
    assert FakeApp.shown[-1] == ("happy", "Hello")
    image, intrinsics = app.photo()
    assert image.shape == (48, 64, 3) and image[24, 32, 0] > 150
    assert intrinsics.fx == 50.0
    depth, _ = app.depth()
    assert depth.shape == (4, 6) and float(depth[0, 0]) == pytest.approx(1.25)
    assert app.status()["faces"] == [[0.0, 0.1, 0.6]]
    assert np.allclose(app.pose(), np.eye(4))
    with pytest.raises(ValueError):
        app.face("angry")


def test_a_stale_phone_frame_counts_as_lost_tracking(app: Phone) -> None:  # R3-SN-7
    FakeApp.age = 0.5  # the session was interrupted: the app still answers from its last frame
    try:
        assert app.pose() is None, "an old pose reads as not moved, so walk_to would walk on"
        with pytest.raises(RuntimeError, match="old"):
            app.depth()
        with pytest.raises(RuntimeError, match="old"):
            app.photo()
    finally:
        FakeApp.age = 0.01
    assert app.pose() is not None, "a fresh frame is used again"


def test_the_phone_app_dates_every_frame_and_refuses_while_interrupted() -> None:  # R3-SN-7
    from pathlib import Path

    source = (Path(__file__).parents[1] / "ios" / "TK1Face" / "Sensors.swift").read_text()
    assert "sessionWasInterrupted" in source and "sessionInterruptionEnded" in source
    assert source.count('"age"') >= 3, "photo, depth and pose each carry their frame's age"
    assert "systemUptime" in source, "age is on ARFrame.timestamp's clock"


@pytest.mark.slow
def test_the_simulated_robot_shows_a_face_and_sees_behind_itself() -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, phone=SimPhone(link))
    assert robot.show_face("thinking", "Planning").ok
    image = robot.look("rear")
    daemon.stop()
    assert image.ndim == 3 and image.shape[2] == 3 and image.std() > 1.0


@pytest.mark.slow
def test_the_phones_tracking_gives_the_bases_place_on_the_floor() -> None:
    import math

    import mujoco

    from spec.robot import WHEELS

    sim = SimRobot(body=WHEELS)
    sim.data.qpos[0:2] = [0.7, -0.3]
    sim.data.qpos[3:7] = [math.cos(0.3), 0.0, 0.0, math.sin(0.3)]
    servos = {"neck_pan": 0.5, "neck_tilt": -0.3}
    for name, angle in servos.items():
        sim.data.qpos[sim.model.joint(name).qposadr[0]] = angle
    mujoco.mj_forward(sim.model, sim.data)
    pose = np.array(sim.phone_pose()).reshape(4, 4).T
    sim.close()
    assert base_on_floor(pose, servos) == pytest.approx((0.7, -0.3, 0.6), abs=1e-6)


def test_a_missing_phone_fails_fast_and_then_stays_quiet() -> None:
    import socket
    import time

    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    phone = Phone("127.0.0.1", silent.getsockname()[1], timeout=0.3)
    try:
        started = time.monotonic()
        with pytest.raises(ConnectionError):
            phone.status()
        first = time.monotonic() - started
        started = time.monotonic()
        with pytest.raises(ConnectionError):
            phone.pose()
        second = time.monotonic() - started
    finally:
        phone.close()
        silent.close()
    assert first < 1.0, "a phone that never answers costs one short timeout"
    assert second < 0.01, "then calls fail at once instead of waiting again"


@pytest.mark.slow
def test_the_robot_walks_by_dead_reckoning_when_its_phone_is_missing() -> None:
    import time

    from spec.robot import WHEELS

    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    phone = Phone("127.0.0.1", 9, timeout=0.3)
    try:
        robot = Robot(SteppingLink(daemon), phone=phone)
        assert robot.stand().ok
        started = time.monotonic()
        outcome = robot.walk_to(-0.2)  # a step: further back needs the phone's LiDAR (review 2026-12-01, TKS-4)
        far = robot.walk_to(-0.5)
    finally:
        phone.close()
        daemon.stop()
        sim.close()
    assert outcome.ok and "dead reckoning" in outcome.detail, outcome.detail
    assert not far.ok and "backs up at most 0.2 m" in far.detail, far.detail
    assert time.monotonic() - started < 60.0


def test_a_name_that_takes_long_to_resolve_does_not_stall_a_call(monkeypatch) -> None:
    """Review 2026-12-01, TKS-3: the connect's 0.5 s timeout does not bound the name lookup before it, and a lookup of
    a phone that is not there takes 5 s; walk_to read the pose inside its loop, so the walk stalled that long."""
    import socket

    from skills import phone as module

    real = socket.getaddrinfo

    def slow(host, *args, **kwargs):
        if host == "tk1-face.local":
            time.sleep(2.0)
            raise socket.gaierror("no such name")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(module.socket, "getaddrinfo", slow)
    started = time.monotonic()
    with Phone() as phone, pytest.raises(ConnectionError, match="TK1_PHONE"):
        phone.pose()
    assert time.monotonic() - started < module.LOOKUP_WAIT + 0.2


def test_the_name_is_looked_up_from_the_start_and_a_slow_answer_is_waited_for(app: Phone, monkeypatch) -> None:
    """Check 2026-12-02, CRS-8: the first call started the lookup and waited 0.1 s for it, and its failure started the
    10 s QUIET wait, so a phone whose first mDNS answer took longer counted as missing for 10 s."""
    import socket

    from skills import phone as module

    def slow(host, *args, **kwargs):
        time.sleep(0.3)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", app.address[1]))]

    monkeypatch.setattr(module.socket, "getaddrinfo", slow)
    with Phone("tk1-face.local", app.address[1]) as phone:
        with pytest.raises(ConnectionError, match="does not resolve yet"):
            phone.pose()
        time.sleep(0.4)
        assert phone.pose() is not None, "the answer came: the phone is there"

    def missing(host, *args, **kwargs):
        raise socket.gaierror("no such name")

    monkeypatch.setattr(module.socket, "getaddrinfo", missing)
    with Phone("tk1-face.local", app.address[1]) as gone:
        with pytest.raises(ConnectionError, match="does not resolve:"):
            gone.pose()
        with pytest.raises(ConnectionError, match="not answering"):
            gone.pose()  # a name that found nothing is a missing phone: the QUIET wait holds


def test_two_tools_on_the_phone_at_once_both_get_their_own_answers(app: Phone) -> None:
    """R1 S11, R4 R4-SN-11: walk_to polls the pose on its thread while a tool asks the phone something else. With no
    lock the two read each other's replies: 100 of 100 pose reads failed, and every one after for 10 s."""
    failures: list[str] = []

    def many(call, count: int) -> None:
        for _ in range(count):
            try:
                call()
            except (ConnectionError, RuntimeError) as failure:
                failures.append(str(failure))

    threads = [
        threading.Thread(target=many, args=(app.pose, 300)),
        threading.Thread(target=many, args=(app.status, 300)),
        threading.Thread(target=many, args=(lambda: app.face("happy"), 300)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert not failures, f"{len(failures)} of 900 calls failed, first: {failures[0]}"


def test_a_slow_photo_neither_blocks_the_pose_reads_nor_blinds_the_phone(app: Phone, monkeypatch) -> None:
    """A rear photo takes longer than the small replies. walk_to must not wait on it, and a photo that times out is
    one slow picture, not a phone that has gone: no 10 s of failing calls after it."""
    from skills import phone as module

    monkeypatch.setattr(FakeApp, "photo_delay", 0.6)
    assert module.PHOTO_TIMEOUT == 2.0 and module.LOCK_WAIT < 0.5, "under the daemon's velocity hold"
    taken: list = []
    photo = threading.Thread(target=lambda: taken.append(app.photo()))
    photo.start()
    time.sleep(0.1)  # the photo is in flight
    started = time.monotonic()
    with pytest.raises(ConnectionError, match="busy with another request"):
        app.pose()
    assert time.monotonic() - started < 0.3, "the pose read gives up quickly: walk_to dead-reckons this one"
    photo.join(timeout=5.0)
    assert taken and taken[0][0].shape == (48, 64, 3), "0.6 s is inside the photo's own 2 s"
    assert app.pose() is not None, "and the next pose read is answered"

    monkeypatch.setattr(module, "PHOTO_TIMEOUT", 0.2)
    with pytest.raises(ConnectionError, match="not answering"):
        app.photo()
    assert app.pose() is not None, "a photo that timed out starts no quiet period"
    assert app.status()["mount"] == "face"


@pytest.mark.slow
def test_walk_to_says_how_much_of_the_walk_was_dead_reckoned() -> None:
    """R4-SN-11: the outcome said 'measured by the phone's tracking' whenever the walk began on it."""
    from spec.robot import WHEELS

    class Dropping(SimPhone):
        """Tracking that is lost for a stretch of the walk."""

        reads = 0

        def pose(self):
            self.reads += 1
            return None if 4 <= self.reads < 12 else super().pose()

    def walk(phone_class):
        sim = SimRobot(body=WHEELS)
        daemon = Daemon(sim, policy=None)
        daemon.start(threaded=False)
        link = SteppingLink(daemon)
        robot = Robot(link, phone=phone_class(link))
        assert robot.stand().ok
        outcome = robot.walk_to(1.0)
        daemon.stop()
        return outcome

    steady = walk(SimPhone)
    assert steady.ok and "measured by the phone's tracking, and stands still" in steady.detail, steady.detail
    assert steady.data["dead_reckoned_seconds"] == 0.0
    dropped = walk(Dropping)
    assert dropped.ok, dropped.detail
    blind = dropped.data["dead_reckoned_seconds"]
    assert 1.0 < blind < 4.0, f"eight pose reads in a row gave nothing: {dropped.data}"
    assert f"by the phone's tracking except for {blind:.1f} s by dead reckoning" in dropped.detail, dropped.detail


def test_phone_fair_fifo_lock_prevents_starvation_and_serves_foreground_calls_during_rear_photo(
    app: Phone, monkeypatch
) -> None:
    """CARBON-R24-1:
    1. Phone._lock serves waiters in strict FIFO order without barging or starvation across 30 threads x 30 calls.
    2. Foreground calls (Robot.show_face, Phone.depth / backward walk_to _behind_blocked) wait cleanly through a
       healthy 0.25 s look('rear') photo, while Phone.pose() still times out quickly (< 0.3 s) so walk_to dead-reckons.
    3. A genuinely over-budget holder still causes queued foreground calls to raise 'the phone is busy with another request'."""
    from skills import phone as module

    # 1. Strict FIFO arrival ordering on Phone._lock (verified on app._lock directly).
    assert isinstance(app._lock, module._FifoLock)
    assert app._lock.acquire()
    order: list[int] = []
    ready = [threading.Event() for _ in range(5)]

    def _fifo_waiter(idx: int) -> None:
        ready[idx].set()
        assert app._lock.acquire(timeout=5.0)
        try:
            order.append(idx)
        finally:
            app._lock.release()

    waiters = [threading.Thread(target=_fifo_waiter, args=(i,)) for i in range(5)]
    for i, t in enumerate(waiters):
        t.start()
        ready[i].wait(2.0)
        # Wait until this waiter is actually queued behind earlier waiters.
        deadline = time.monotonic() + 2.0
        while len(app._lock._waiters) <= i and time.monotonic() < deadline:
            time.sleep(0.001)
    app._lock.release()
    for t in waiters:
        t.join(timeout=5.0)
    assert order == [0, 1, 2, 3, 4], order

    # 2. High contention (30 threads x 30 calls = 900 calls) completes with zero starvation/failures.
    failures: list[str] = []

    def _burst(idx: int) -> None:
        for step in range(30):
            try:
                choice = (idx + step) % 3
                if choice == 0:
                    app.status()
                elif choice == 1:
                    app.face("happy")
                else:
                    depth, _ = app.depth()
                    assert depth.shape == (4, 6)
            except (ConnectionError, RuntimeError) as exc:
                failures.append(str(exc))

    burst_threads = [threading.Thread(target=_burst, args=(i,)) for i in range(30)]
    for t in burst_threads:
        t.start()
    for t in burst_threads:
        t.join(timeout=30.0)
    assert not failures, f"{len(failures)} of 900 concurrent calls failed, first: {failures[0]}"

    # 3. Healthy 0.25 s look('rear') photo in flight: show_face() and rear LiDAR depth/_behind_blocked succeed,
    #    while pose() still gives up quickly (< 0.3 s) with 'the phone is busy with another request'.
    class _StubLink:
        def call(self, _method: str, **_params):
            return {}

    robot = Robot(_StubLink(), phone=app)  # type: ignore[arg-type]
    monkeypatch.setattr(FakeApp, "photo_delay", 0.25)

    photo_results: list[np.ndarray] = []
    face_results: list[object] = []
    depth_results: list[float | None] = []
    pose_errors: list[tuple[float, str]] = []

    photo_thread = threading.Thread(target=lambda: photo_results.append(robot.look("rear")))
    photo_thread.start()
    time.sleep(0.05)  # photo is actively holding the phone socket

    def _run_face() -> None:
        face_results.append(robot.show_face("listening", "Behind you"))

    def _run_behind() -> None:
        status = {"servos": {"neck_pan": 0.0, "neck_tilt": 0.0}, "gravity": [0.0, 0.0, -9.81]}
        depth_results.append(robot._behind_blocked(status, behind=0.5, required=True))

    def _run_pose() -> None:
        t0 = time.monotonic()
        try:
            app.pose()
        except ConnectionError as exc:
            pose_errors.append((time.monotonic() - t0, str(exc)))

    face_thread = threading.Thread(target=_run_face)
    behind_thread = threading.Thread(target=_run_behind)
    pose_thread = threading.Thread(target=_run_pose)
    for t in (face_thread, behind_thread, pose_thread):
        t.start()
    for t in (photo_thread, face_thread, behind_thread, pose_thread):
        t.join(timeout=10.0)

    assert len(photo_results) == 1 and photo_results[0].shape == (48, 64, 3)
    assert len(face_results) == 1 and face_results[0].ok, face_results
    assert len(depth_results) == 1, depth_results
    assert len(pose_errors) == 1, pose_errors
    assert "the phone is busy with another request" in pose_errors[0][1]
    assert pose_errors[0][0] < 0.3, pose_errors[0]

    # 4. A genuinely over-budget holder still triggers 'the phone is busy with another request' for foreground calls.
    monkeypatch.setattr(module, "PHOTO_TIMEOUT", 0.1)
    with Phone("127.0.0.1", app.address[1], timeout=0.1) as tight:
        assert tight.status()["mount"] == "face"
        assert tight._lock.acquire()
        try:
            t0 = time.monotonic()
            with pytest.raises(ConnectionError, match="the phone is busy with another request"):
                tight.face("thinking")
            elapsed = time.monotonic() - t0
            assert 0.15 <= elapsed < 0.8, elapsed
            assert tight._quiet_until == 0.0, "busy lock refusal must not arm QUIET"
        finally:
            tight._lock.release()
        assert tight.status()["mount"] == "face"


def test_phone_close_and_context_manager_leave_zero_resource_warnings() -> None:
    """CARBON-R24-2: Phone.close() is idempotent, closes its socket cleanly, unblocks in-flight calls,
    supports context-manager usage, and emits zero ResourceWarnings on GC."""
    import gc
    import warnings

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeApp)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ResourceWarning)

            # 1. Context manager closes the live socket cleanly and rejects further calls.
            with Phone("127.0.0.1", port) as phone:
                assert phone.status()["mount"] == "face"
                sock = phone._socket
                assert sock is not None and sock.fileno() != -1
            assert sock.fileno() == -1
            assert phone._socket is None
            phone.close()  # idempotent second close
            with pytest.raises(ConnectionError, match="closed"):
                phone.status()
            with pytest.raises(ConnectionError, match="closed"):
                phone.pose()

            # 2. Closing while a slow photo() is blocked in recv unblocks it promptly and leaks no socket.
            old_delay = FakeApp.photo_delay
            FakeApp.photo_delay = 1.5
            try:
                busy_phone = Phone("127.0.0.1", port, timeout=1.0)
                assert busy_phone.status()["mount"] == "face"
                in_flight_err: list[BaseException] = []
                queued_err: list[BaseException] = []

                def _call_photo(target: Phone) -> None:
                    try:
                        target.photo()
                    except BaseException as exc:
                        in_flight_err.append(exc)

                def _call_status(target: Phone) -> None:
                    try:
                        target.status()
                    except BaseException as exc:
                        queued_err.append(exc)

                t_photo = threading.Thread(target=_call_photo, args=(busy_phone,))
                t_photo.start()
                time.sleep(0.05)
                t_status = threading.Thread(target=_call_status, args=(busy_phone,))
                t_status.start()
                time.sleep(0.02)

                t0 = time.monotonic()
                busy_phone.close()
                close_elapsed = time.monotonic() - t0
                t_photo.join(timeout=5.0)
                t_status.join(timeout=5.0)
                assert close_elapsed < 0.5, close_elapsed
                assert busy_phone._socket is None
                assert len(in_flight_err) == 1 and isinstance(in_flight_err[0], ConnectionError)
                assert len(queued_err) == 1 and isinstance(queued_err[0], ConnectionError)
            finally:
                FakeApp.photo_delay = old_delay

            del phone, sock, busy_phone
            gc.collect()
    finally:
        server.shutdown()
        server.server_close()
