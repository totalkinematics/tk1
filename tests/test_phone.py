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

    # 1b. Anti-barging: a newcomer arriving after release() while a queued waiter is waking MUST NOT steal the lock.
    fair_lock = module._FifoLock()
    assert fair_lock.acquire()
    woke = threading.Event()
    allow_restore = threading.Event()
    real_condition = module.threading.Condition
    waiter_got_lock = threading.Event()

    class _PausingCondition(real_condition):
        def __init__(self, lock=None):
            super().__init__(lock)
            self._is_target = lock is fair_lock._mutex

        def _acquire_restore(self, state):
            if self._is_target:
                woke.set()
                allow_restore.wait(2.0)
            return super()._acquire_restore(state)

    monkeypatch.setattr(module.threading, "Condition", _PausingCondition)
    try:
        def _queued_first() -> None:
            assert fair_lock.acquire(timeout=2.0)
            try:
                waiter_got_lock.set()
            finally:
                fair_lock.release()

        t_first = threading.Thread(target=_queued_first)
        t_first.start()
        deadline = time.monotonic() + 2.0
        while len(fair_lock._waiters) < 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert len(fair_lock._waiters) == 1
        fair_lock.release()
        assert woke.wait(2.0), "queued waiter did not wake on release"
        # At this exact instant _held is False while _waiters still holds the notified head waiter.
        assert not fair_lock.acquire(timeout=0.0), "newcomer must not barge ahead of a notified FIFO waiter"
        allow_restore.set()
        t_first.join(timeout=2.0)
    finally:
        monkeypatch.setattr(module.threading, "Condition", real_condition)
    assert waiter_got_lock.is_set()
    assert not fair_lock._held and not fair_lock._waiters

    # 1c. Head-waiter exception hand-off: if the notified head raises out of wait(), the next waiter is notified promptly.
    handoff_lock = module._FifoLock()
    assert handoff_lock.acquire()
    head_exc: list[BaseException] = []
    second_acquired: list[tuple[bool, float]] = []
    head_armed = [False]

    class _InterruptingCondition(real_condition):
        def __init__(self, lock=None):
            super().__init__(lock)
            self._is_target = lock is handoff_lock._mutex and not head_armed[0]
            if self._is_target:
                head_armed[0] = True

        def wait(self, timeout=None):
            result = super().wait(timeout)
            if self._is_target:
                raise KeyboardInterrupt("head waiter interrupted after notify")
            return result

    monkeypatch.setattr(module.threading, "Condition", _InterruptingCondition)
    try:
        def _head_waiter() -> None:
            try:
                handoff_lock.acquire(timeout=5.0)
            except BaseException as exc:
                head_exc.append(exc)

        t_head = threading.Thread(target=_head_waiter)
        t_head.start()
        deadline = time.monotonic() + 2.0
        while len(handoff_lock._waiters) < 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert len(handoff_lock._waiters) == 1
    finally:
        monkeypatch.setattr(module.threading, "Condition", real_condition)

    def _second_waiter() -> None:
        t0 = time.monotonic()
        got = handoff_lock.acquire(timeout=1.5)
        elapsed = time.monotonic() - t0
        second_acquired.append((got, elapsed))
        if got:
            handoff_lock.release()

    t_second = threading.Thread(target=_second_waiter)
    t_second.start()
    deadline = time.monotonic() + 2.0
    while len(handoff_lock._waiters) < 2 and time.monotonic() < deadline:
        time.sleep(0.001)
    assert len(handoff_lock._waiters) == 2

    handoff_lock.release()
    t_head.join(timeout=3.0)
    t_second.join(timeout=3.0)
    assert len(head_exc) == 1 and isinstance(head_exc[0], KeyboardInterrupt)
    assert len(second_acquired) == 1 and second_acquired[0][0] is True, second_acquired
    assert second_acquired[0][1] < 0.5, f"head exception failed to hand off promptly: {second_acquired}"
    assert not handoff_lock._held and not handoff_lock._waiters
    assert handoff_lock.acquire(timeout=0.5)
    handoff_lock.release()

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

                connect_after_close = 0
                orig_connect = busy_phone._connect

                def _counting_connect(deadline: float | None = None):
                    nonlocal connect_after_close
                    connect_after_close += 1
                    return orig_connect(deadline)

                busy_phone._connect = _counting_connect  # type: ignore[method-assign]

                t0 = time.monotonic()
                busy_phone.close()
                close_elapsed = time.monotonic() - t0
                t_photo.join(timeout=5.0)
                t_status.join(timeout=5.0)
                assert close_elapsed < 0.5, close_elapsed
                assert busy_phone._socket is None
                assert busy_phone._quiet_until == 0.0, "closing an in-flight call must not arm QUIET"
                assert connect_after_close == 0, "queued callers must not reconnect after close()"
                assert (
                    len(in_flight_err) == 1
                    and isinstance(in_flight_err[0], ConnectionError)
                    and "closed" in str(in_flight_err[0])
                ), in_flight_err
                assert (
                    len(queued_err) == 1
                    and isinstance(queued_err[0], ConnectionError)
                    and "closed" in str(queued_err[0])
                ), queued_err
                assert not busy_phone._lock._held and not busy_phone._lock._waiters
            finally:
                FakeApp.photo_delay = old_delay

            del phone, sock, busy_phone
            gc.collect()
    finally:
        server.shutdown()
        server.server_close()


def test_phone_close_connect_race_and_keyboard_interrupt_cleanup(monkeypatch) -> None:
    """NEON-R25-1 & CARBON-R25-2:
    1. Phone.close() racing _connect() publication never transmits an RPC, never returns success, serializes on _lock,
       and unblocks promptly without arming QUIET or leaking sockets.
    2. KeyboardInterrupt in _connect() closes the unconnected socket with zero ResourceWarnings.
    3. KeyboardInterrupt during _exchange() closes and resets the desynchronized socket without arming QUIET so the
       next call reconnects cleanly."""
    import gc
    import linecache
    import socket
    import sys
    import warnings

    from skills import phone as module

    reply_gate = threading.Event()
    reply_delay = [0.0]
    received_requests = [0]

    class _ControlledApp(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for line in self.rfile:
                request = json.loads(line)
                received_requests[0] += 1
                if reply_delay[0] > 0.0:
                    time.sleep(reply_delay[0])
                reply_gate.wait(2.0)
                reply = {
                    "id": request["id"],
                    "ok": True,
                    "mount": "face",
                    "battery": 0.8,
                    "thermal": "nominal",
                    "faces": [],
                }
                self.wfile.write((json.dumps(reply) + "\n").encode())

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _ControlledApp)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ResourceWarning)

            def _run_cases() -> None:
                # 1. close() arrives after _connect() finishes and before _exchange() checks _closed under _sock_lock.
                reply_gate.set()
                reply_delay[0] = 0.8
                received_requests[0] = 0
                race_phone = Phone("127.0.0.1", port, timeout=1.0)
                connected = threading.Event()
                allow_return = threading.Event()
                created_socks: list[socket.socket] = []
                orig_connect = race_phone._connect

                def _paused_connect(deadline: float | None = None) -> socket.socket:
                    sock = orig_connect(deadline)
                    created_socks.append(sock)
                    connected.set()
                    allow_return.wait(2.0)
                    return sock

                race_phone._connect = _paused_connect  # type: ignore[method-assign]
                call_results: list[object] = []
                call_errs: list[BaseException] = []
                close_elapsed: list[float] = []

                def _run_call() -> None:
                    try:
                        call_results.append(race_phone.status())
                    except BaseException as exc:
                        call_errs.append(exc)

                def _run_close() -> None:
                    t0 = time.monotonic()
                    race_phone.close()
                    close_elapsed.append(time.monotonic() - t0)

                t_call = threading.Thread(target=_run_call)
                t_call.start()
                assert connected.wait(2.0)

                t_close = threading.Thread(target=_run_close)
                t_close.start()
                deadline = time.monotonic() + 2.0
                while not race_phone._closed and time.monotonic() < deadline:
                    time.sleep(0.001)
                assert race_phone._closed
                time.sleep(0.03)
                assert t_close.is_alive(), "close() must serialize behind an in-flight call holding _lock"

                allow_return.set()
                t_call.join(timeout=3.0)
                t_close.join(timeout=3.0)
                assert call_results == [], f"closed phone must not return success: {call_results}"
                assert received_requests[0] == 0, "closed phone must not transmit an RPC"
                assert len(call_errs) == 1 and isinstance(call_errs[0], ConnectionError) and "closed" in str(call_errs[0])
                assert len(close_elapsed) == 1 and close_elapsed[0] < 0.4, close_elapsed
                assert race_phone._socket is None and race_phone._quiet_until == 0.0
                assert len(created_socks) == 1 and created_socks[0].fileno() == -1

                # 2. close() racing directly at the `self._socket = sock` publication point in _exchange() (NEON-R25-1).
                pub_phone = Phone("127.0.0.1", port, timeout=1.0)
                at_publish = threading.Event()
                resume_publish = threading.Event()
                pub_results: list[object] = []
                pub_errs: list[BaseException] = []
                pub_close_elapsed: list[float] = []

                def _trace_publish(frame, event, _arg):
                    if (
                        event == "line"
                        and frame.f_code.co_name == "_exchange"
                        and not at_publish.is_set()
                        and linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip() == "self._socket = sock"
                    ):
                        at_publish.set()
                        resume_publish.wait(2.0)
                        sys.settrace(None)
                        return None
                    return _trace_publish

                def _run_pub_call() -> None:
                    sys.settrace(_trace_publish)
                    try:
                        pub_results.append(pub_phone.status())
                    except BaseException as exc:
                        pub_errs.append(exc)
                    finally:
                        sys.settrace(None)

                def _run_pub_close() -> None:
                    t0 = time.monotonic()
                    pub_phone.close()
                    pub_close_elapsed.append(time.monotonic() - t0)

                t_pub = threading.Thread(target=_run_pub_call)
                t_pub.start()
                assert at_publish.wait(2.0), "trace did not pause at _exchange socket publication"
                t_pub_close = threading.Thread(target=_run_pub_close)
                t_pub_close.start()
                time.sleep(0.05)
                resume_publish.set()
                t_pub.join(timeout=3.0)
                t_pub_close.join(timeout=3.0)
                assert pub_results == [], f"close() racing socket publication must not succeed: {pub_results}"
                assert len(pub_errs) == 1 and isinstance(pub_errs[0], ConnectionError) and "closed" in str(pub_errs[0])
                assert len(pub_close_elapsed) == 1 and pub_close_elapsed[0] < 0.4, pub_close_elapsed
                assert pub_phone._socket is None and pub_phone._quiet_until == 0.0

                # 3. KeyboardInterrupt inside _connect() closes the socket without ResourceWarning or arming QUIET.
                interrupted_socks: list[socket.socket] = []
                real_socket = socket.socket

                class _InterruptConnectSocket(real_socket):
                    def connect(self, address):
                        if address == ("127.0.0.1", port):
                            interrupted_socks.append(self)
                            raise KeyboardInterrupt("ctrl-c in connect")
                        return super().connect(address)

                monkeypatch.setattr(module.socket, "socket", _InterruptConnectSocket)
                try:
                    with Phone("127.0.0.1", port, timeout=1.0) as int_phone:
                        with pytest.raises(KeyboardInterrupt, match="ctrl-c in connect"):
                            int_phone.status()
                        assert len(interrupted_socks) == 1 and interrupted_socks[0].fileno() == -1
                        assert int_phone._socket is None and int_phone._quiet_until == 0.0
                finally:
                    monkeypatch.setattr(module.socket, "socket", real_socket)

                # 4. KeyboardInterrupt during recv() after sendall() closes the desynchronized socket without arming QUIET.
                reply_delay[0] = 0.0
                reply_gate.set()
                with Phone("127.0.0.1", port, timeout=1.0) as recv_phone:
                    assert recv_phone.status()["mount"] == "face"
                    real_sock = recv_phone._socket
                    assert real_sock is not None
                    reply_gate.clear()

                    class _InterruptRecvSocket:
                        def __getattr__(self, name: str):
                            return getattr(real_sock, name)

                        def recv(self, size: int) -> bytes:
                            reply_gate.set()
                            time.sleep(0.02)
                            raise KeyboardInterrupt("ctrl-c in recv")

                    recv_phone._socket = _InterruptRecvSocket()  # type: ignore[assignment]
                    with pytest.raises(KeyboardInterrupt, match="ctrl-c in recv"):
                        recv_phone.status()
                    assert real_sock.fileno() == -1, "interrupted socket must be closed"
                    assert recv_phone._socket is None and recv_phone._buffer == b""
                    assert recv_phone._quiet_until == 0.0, "KeyboardInterrupt must not arm QUIET"
                    assert recv_phone.status()["mount"] == "face", "next call must reconnect cleanly without stale reply"

            _run_cases()
            gc.collect()
    finally:
        reply_gate.set()
        server.shutdown()
        server.server_close()


def test_phone_resolve_invalid_idna_and_close_during_connect_race(monkeypatch) -> None:
    """CARBON-R26-2:
    1. Phone._resolve() suppresses UnicodeError (in addition to OSError) so invalid IDNA / surrogateescape
       TK1_PHONE hostnames emit zero unhandled thread exceptions and fail cleanly naming TK1_PHONE.
    2. Phone._call() checks _closed before acquiring _lock (and on lock-acquire timeout) so callers racing
       close() during an in-flight _connect() fail immediately with 'closed' rather than stalling for
       LOCK_WAIT and raising 'busy'.
    3. Phone._look_up() skips spawning lookup threads once _closed is True, on both failed-connect and
       failed-resolve paths during a concurrent close()."""
    import socket

    from skills import phone as module

    # 1. Invalid IDNA and surrogateescape hostnames raise UnicodeError inside socket.getaddrinfo;
    #    _resolve() must suppress it with zero unhandled thread exceptions.
    unhandled: list[threading.ExceptHookArgs] = []
    orig_excepthook = threading.excepthook
    monkeypatch.setattr(threading, "excepthook", unhandled.append)
    try:
        for bad_host in ("\udcff.local", "..é.local", "a" * 64 + ".é.local"):
            with Phone(bad_host, port=8766, timeout=0.1) as phone:
                phone._lookup.join(timeout=2.0)
                with pytest.raises(ConnectionError, match="does not resolve: set TK1_PHONE"):
                    phone.status()
                phone._lookup.join(timeout=2.0)
        assert unhandled == [], f"unexpected unhandled thread exceptions: {unhandled}"
    finally:
        monkeypatch.setattr(threading, "excepthook", orig_excepthook)

    # 2a. Pre-lock fast-path: close() begins while Request 1 is paused inside _connect(); a concurrent pose()
    #     must fail immediately (< 0.05 s, well under LOCK_WAIT = 0.1 s) with 'closed', never 'busy'.
    connect_entered = threading.Event()
    connect_release = threading.Event()
    p_fast = Phone("127.0.0.1", port=1, timeout=0.5)
    p_fast._lookup.join(timeout=2.0)

    def _blocking_connect_fast(deadline: float | None = None) -> socket.socket:
        connect_entered.set()
        connect_release.wait(2.0)
        raise OSError("simulated connect failure")

    p_fast._connect = _blocking_connect_fast  # type: ignore[method-assign]
    req1_errs: list[BaseException] = []
    t_req1 = threading.Thread(target=lambda: _capture_error(p_fast.status, req1_errs))
    t_req1.start()
    assert connect_entered.wait(2.0)

    t_close = threading.Thread(target=p_fast.close)
    t_close.start()
    deadline = time.monotonic() + 2.0
    while not p_fast._closed and time.monotonic() < deadline:
        time.sleep(0.001)
    assert p_fast._closed
    time.sleep(0.02)
    assert t_close.is_alive(), "close() must still be blocked on _lock while _connect() holds it"

    t0 = time.monotonic()
    with pytest.raises(ConnectionError, match="closed"):
        p_fast.pose()
    fast_elapsed = time.monotonic() - t0
    assert fast_elapsed < 0.05, f"pre-lock fast-path stalled for {fast_elapsed:.3f}s"

    connect_release.set()
    t_req1.join(timeout=3.0)
    t_close.join(timeout=3.0)
    assert len(req1_errs) == 1 and isinstance(req1_errs[0], ConnectionError) and "closed" in str(req1_errs[0])
    assert p_fast._quiet_until == 0.0

    # 2b. Post-acquire-timeout closed check: pose() enters _lock.acquire(timeout=LOCK_WAIT) BEFORE close() begins,
    #     then close() sets _closed = True while Request 1 holds _lock past LOCK_WAIT; pose() must still raise 'closed'.
    connect_entered2 = threading.Event()
    connect_release2 = threading.Event()
    p_timeout = Phone("127.0.0.1", port=1, timeout=0.5)
    p_timeout._lookup.join(timeout=2.0)

    def _blocking_connect_timeout(deadline: float | None = None) -> socket.socket:
        connect_entered2.set()
        connect_release2.wait(2.0)
        raise OSError("simulated connect failure")

    p_timeout._connect = _blocking_connect_timeout  # type: ignore[method-assign]
    req_t_errs: list[BaseException] = []
    pose_errs: list[BaseException] = []
    t_req_t = threading.Thread(target=lambda: _capture_error(p_timeout.status, req_t_errs))
    t_req_t.start()
    assert connect_entered2.wait(2.0)

    t_pose = threading.Thread(target=lambda: _capture_error(p_timeout.pose, pose_errs))
    t_pose.start()
    wait_deadline = time.monotonic() + 2.0
    while not p_timeout._lock._waiters and time.monotonic() < wait_deadline:
        time.sleep(0.001)
    assert len(p_timeout._lock._waiters) == 1, "pose() must be queued on _FifoLock before close() begins"

    t_close2 = threading.Thread(target=p_timeout.close)
    t_close2.start()
    close_deadline = time.monotonic() + 2.0
    while not p_timeout._closed and time.monotonic() < close_deadline:
        time.sleep(0.001)
    assert p_timeout._closed

    t_pose.join(timeout=2.0)
    assert not t_pose.is_alive(), "pose() should time out after LOCK_WAIT while Request 1 holds _lock"
    assert len(pose_errs) == 1 and isinstance(pose_errs[0], ConnectionError) and "closed" in str(pose_errs[0]), pose_errs

    connect_release2.set()
    t_req_t.join(timeout=3.0)
    t_close2.join(timeout=3.0)
    assert len(req_t_errs) == 1 and isinstance(req_t_errs[0], ConnectionError) and "closed" in str(req_t_errs[0])
    assert p_timeout._quiet_until == 0.0

    # 3a. Post-close _connect() failure (socket.connect raises OSError after close() set _closed=True)
    #     must NOT spawn a fresh lookup thread.
    real_socket = socket.socket
    sock_entered = threading.Event()
    sock_release = threading.Event()

    class _PausedFailSocket(real_socket):
        def connect(self, address):
            if address == ("127.0.0.1", 1):
                sock_entered.set()
                sock_release.wait(2.0)
                raise OSError("connection refused")
            return super().connect(address)

    p_conn_fail = Phone("127.0.0.1", port=1, timeout=0.5)
    p_conn_fail._lookup.join(timeout=2.0)
    assert p_conn_fail._resolved is not None
    initial_lookup = p_conn_fail._lookup
    resolve_calls_after_close = 0
    orig_resolve = p_conn_fail._resolve

    def _counting_resolve() -> None:
        nonlocal resolve_calls_after_close
        resolve_calls_after_close += 1
        orig_resolve()

    p_conn_fail._resolve = _counting_resolve  # type: ignore[method-assign]
    monkeypatch.setattr(module.socket, "socket", _PausedFailSocket)
    try:
        conn_errs: list[BaseException] = []
        t_conn = threading.Thread(target=lambda: _capture_error(p_conn_fail.status, conn_errs))
        t_conn.start()
        assert sock_entered.wait(2.0)

        t_close3 = threading.Thread(target=p_conn_fail.close)
        t_close3.start()
        d3 = time.monotonic() + 2.0
        while not p_conn_fail._closed and time.monotonic() < d3:
            time.sleep(0.001)
        assert p_conn_fail._closed

        sock_release.set()
        t_conn.join(timeout=3.0)
        t_close3.join(timeout=3.0)
    finally:
        monkeypatch.setattr(module.socket, "socket", real_socket)

    assert p_conn_fail._lookup is initial_lookup, "failed _connect() after close() must not spawn a new lookup thread"
    assert resolve_calls_after_close == 0
    assert len(conn_errs) == 1 and isinstance(conn_errs[0], ConnectionError) and "closed" in str(conn_errs[0])
    assert p_conn_fail._quiet_until == 0.0

    # 3b. Post-close failed resolution (_resolved stays None after close() set _closed=True)
    #     must NOT spawn a fresh lookup thread.
    lookup_joined = threading.Event()
    lookup_release = threading.Event()

    class _DoneLookup:
        def join(self, timeout: float | None = None) -> None:
            lookup_joined.set()
            lookup_release.wait(2.0)

        def is_alive(self) -> bool:
            return False

    p_res_fail = Phone("127.0.0.1", port=1, timeout=0.5)
    p_res_fail._lookup.join(timeout=2.0)
    p_res_fail._resolved = None
    fake_lookup = _DoneLookup()
    p_res_fail._lookup = fake_lookup  # type: ignore[assignment]
    p_res_fail._waited = None
    res_resolve_calls = 0

    def _counting_resolve2() -> None:
        nonlocal res_resolve_calls
        res_resolve_calls += 1

    p_res_fail._resolve = _counting_resolve2  # type: ignore[method-assign]
    res_errs: list[BaseException] = []
    t_res = threading.Thread(target=lambda: _capture_error(p_res_fail.status, res_errs))
    t_res.start()
    assert lookup_joined.wait(2.0)

    t_close4 = threading.Thread(target=p_res_fail.close)
    t_close4.start()
    d4 = time.monotonic() + 2.0
    while not p_res_fail._closed and time.monotonic() < d4:
        time.sleep(0.001)
    assert p_res_fail._closed

    lookup_release.set()
    t_res.join(timeout=3.0)
    t_close4.join(timeout=3.0)
    assert p_res_fail._lookup is fake_lookup, "failed resolve after close() must not spawn a new lookup thread"
    assert res_resolve_calls == 0
    assert len(res_errs) == 1 and isinstance(res_errs[0], ConnectionError) and "closed" in str(res_errs[0])
    assert p_res_fail._quiet_until == 0.0


def _capture_error(fn, errors: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:
        errors.append(exc)


def test_phone_lookup_lock_multi_addr_abort_and_interrupted_close_no_socket_leak(monkeypatch) -> None:
    """NEON-R27-3 + CARBON-R27-2:
    1. _look_up() creates, publishes, and starts the lookup thread while holding _sock_lock (zero post-close TOCTOU).
    2. Multi-address _connect() aborts before opening sockets for remaining addresses once close() sets _closed=True.
    3. Interrupting Phone.close() with KeyboardInterrupt at _lock.acquire() never leaks an open socket FD or _FifoLock
       state across pre-exchange (closed / _quiet_until) and post-exchange (completed=True) _call() exits."""
    import gc
    import socket
    import warnings

    from skills import phone as module

    # 1. _look_up() holds _sock_lock across Thread construction and start(), preventing post-close thread spawn.
    p_lk = Phone("127.0.0.1", port=1, timeout=0.05)
    p_lk._lookup.join(timeout=2.0)
    entered, resume = threading.Event(), threading.Event()
    locked_during_create: list[bool] = []
    locked_during_start: list[bool] = []
    real_thread = module.threading.Thread
    real_sock_lock = p_lk._sock_lock

    class _HookLock:
        def __init__(self, inner: threading.Lock) -> None:
            self._inner = inner
            self.hook = False

        def locked(self) -> bool:
            return self._inner.locked()

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *args):
            res = self._inner.__exit__(*args)
            if self.hook:
                entered.set()
                resume.wait(2.0)
            return res

    class _CheckingThread(real_thread):
        def __init__(self, *args, **kwargs):
            locked_during_create.append(real_sock_lock.locked())
            super().__init__(*args, **kwargs)

        def start(self) -> None:
            locked_during_start.append(real_sock_lock.locked())
            super().start()

    hl = _HookLock(real_sock_lock)
    p_lk._sock_lock = hl  # type: ignore[assignment]
    hl.hook = True
    monkeypatch.setattr(module.threading, "Thread", _CheckingThread)
    try:
        t_lk = real_thread(target=p_lk._look_up)
        t_lk.start()
        assert entered.wait(2.0)
        hl.hook = False
        p_lk.close()
        lookup_after_close = p_lk._lookup
        resume.set()
        t_lk.join(timeout=2.0)
        p_lk._lookup.join(timeout=2.0)
    finally:
        monkeypatch.setattr(module.threading, "Thread", real_thread)

    assert p_lk._closed is True
    assert p_lk._lookup is lookup_after_close, "post-close _look_up() resumption spawned a new thread"
    assert locked_during_create == [True], locked_during_create
    assert locked_during_start == [True], locked_during_start

    # 2. Multi-address _connect() aborts before opening sockets for addresses 2 & 3 once close() sets _closed=True.
    real_socket = socket.socket
    attempted: list[object] = []
    opened_count = 0
    addr1_entered = threading.Event()
    addr1_release = threading.Event()

    class _MultiAddrSocket(real_socket):
        def __init__(self, *args, **kwargs):
            nonlocal opened_count
            opened_count += 1
            super().__init__(*args, **kwargs)

        def connect(self, address):
            attempted.append(address)
            if address == ("127.0.0.1", 1):
                addr1_entered.set()
                addr1_release.wait(2.0)
            raise OSError(f"refused {address}")

    p_multi = Phone("127.0.0.1", port=1, timeout=0.5)
    p_multi._lookup.join(timeout=2.0)
    p_multi._resolved = [
        (socket.AF_INET, ("127.0.0.1", 1)),
        (socket.AF_INET, ("127.0.0.1", 2)),
        (socket.AF_INET, ("127.0.0.1", 3)),
    ]
    monkeypatch.setattr(module.socket, "socket", _MultiAddrSocket)
    try:
        multi_errs: list[BaseException] = []
        t_call = threading.Thread(target=lambda: _capture_error(p_multi.status, multi_errs))
        t_call.start()
        assert addr1_entered.wait(2.0)

        t_close = threading.Thread(target=p_multi.close)
        t_close.start()
        d = time.monotonic() + 2.0
        while not p_multi._closed and time.monotonic() < d:
            time.sleep(0.001)
        assert p_multi._closed

        addr1_release.set()
        t_call.join(timeout=3.0)
        t_close.join(timeout=3.0)
    finally:
        monkeypatch.setattr(module.socket, "socket", real_socket)

    assert attempted == [("127.0.0.1", 1)], f"expected abort after address 1, got {attempted}"
    assert opened_count == 1, f"opened {opened_count} sockets instead of 1"
    assert len(multi_errs) == 1 and isinstance(multi_errs[0], ConnectionError) and "closed" in str(multi_errs[0])

    # 3. Interrupted Phone.close() at _lock.acquire() never leaks an open socket FD or _FifoLock state.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        def _make_interrupting_close(phone: Phone) -> None:
            orig_acquire = phone._lock.acquire

            def _ki_acquire(timeout: float | None = None) -> bool:
                if timeout is None:
                    raise KeyboardInterrupt("ctrl-c while close() waited on _lock")
                return orig_acquire(timeout=timeout)

            phone._lock.acquire = _ki_acquire  # type: ignore[method-assign]

        # 3a. Post-exchange completed=True path with a real loopback socket.
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeApp)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            p_post = Phone("127.0.0.1", port=server.server_address[1], timeout=1.0)
            p_post._lookup.join(timeout=2.0)
            assert p_post.status()["mount"] == "face"
            live_sock = p_post._socket
            assert live_sock is not None and live_sock.fileno() != -1

            _make_interrupting_close(p_post)
            orig_exchange = p_post._exchange

            def _exchange_then_interrupted_close(op: str, params: dict[str, object], timeout: float) -> dict[str, object]:
                reply = orig_exchange(op, params, timeout)
                with pytest.raises(KeyboardInterrupt, match="ctrl-c while close"):
                    p_post.close()
                return reply

            p_post._exchange = _exchange_then_interrupted_close  # type: ignore[method-assign]
            assert p_post.status()["mount"] == "face"
            assert p_post._closed is True
            assert p_post._socket is None
            assert live_sock.fileno() == -1
            assert not p_post._lock._held and not p_post._lock._waiters

            # 3b. Pre-exchange closed path (close() interrupted right after _call() acquires _lock).
            p_pre_closed = Phone("127.0.0.1", port=server.server_address[1], timeout=1.0)
            p_pre_closed._lookup.join(timeout=2.0)
            assert p_pre_closed.status()["mount"] == "face"
            pre_sock = p_pre_closed._socket
            assert pre_sock is not None and pre_sock.fileno() != -1

            orig_acq = p_pre_closed._lock.acquire

            def _acq_then_interrupt_close(timeout: float | None = None) -> bool:
                if timeout is None:
                    raise KeyboardInterrupt("ctrl-c in close")
                got = orig_acq(timeout=timeout)
                if got:
                    with pytest.raises(KeyboardInterrupt, match="ctrl-c in close"):
                        p_pre_closed.close()
                return got

            p_pre_closed._lock.acquire = _acq_then_interrupt_close  # type: ignore[method-assign]
            with pytest.raises(ConnectionError, match="closed"):
                p_pre_closed.status()
            assert p_pre_closed._closed is True
            assert p_pre_closed._socket is None
            assert pre_sock.fileno() == -1
            assert not p_pre_closed._lock._held and not p_pre_closed._lock._waiters

            # 3c. Pre-exchange _quiet_until path (close() interrupted while _quiet_until rejects the call).
            p_quiet = Phone("127.0.0.1", port=server.server_address[1], timeout=1.0)
            p_quiet._lookup.join(timeout=2.0)
            assert p_quiet.status()["mount"] == "face"
            quiet_sock = p_quiet._socket
            assert quiet_sock is not None and quiet_sock.fileno() != -1
            p_quiet._quiet_until = time.monotonic() + 60.0

            orig_monotonic = module.time.monotonic
            triggered = [False]

            def _monotonic_trigger() -> float:
                now = orig_monotonic()
                if not triggered[0]:
                    triggered[0] = True
                    _make_interrupting_close(p_quiet)
                    with pytest.raises(KeyboardInterrupt, match="ctrl-c while close"):
                        p_quiet.close()
                return now

            monkeypatch.setattr(module.time, "monotonic", _monotonic_trigger)
            try:
                with pytest.raises(ConnectionError, match="not answering"):
                    p_quiet.status()
            finally:
                monkeypatch.setattr(module.time, "monotonic", orig_monotonic)
            assert p_quiet._closed is True
            assert p_quiet._socket is None
            assert quiet_sock.fileno() == -1
            assert not p_quiet._lock._held and not p_quiet._lock._waiters
        finally:
            server.shutdown()
            server.server_close()

        gc.collect()
        res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        assert res_warnings == [], [str(w.message) for w in res_warnings]


def test_phone_close_still_closes_socket_when_shutdown_raises_base_exception() -> None:
    """NEON-R28-I2: if socket.shutdown(SHUT_RDWR) raises KeyboardInterrupt while idle, Phone.close() still
    closes and clears the socket under _lock before propagating the BaseException."""
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeApp)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        phone = Phone("127.0.0.1", port=server.server_address[1], timeout=1.0)
        phone._lookup.join(timeout=2.0)
        assert phone.status()["mount"] == "face"
        real_sock = phone._socket
        assert real_sock is not None and real_sock.fileno() != -1

        class _KiShutdownSocket:
            def shutdown(self, how: int) -> None:
                raise KeyboardInterrupt("ctrl-c in socket.shutdown")

            def close(self) -> None:
                real_sock.close()

        phone._socket = _KiShutdownSocket()  # type: ignore[assignment]
        with pytest.raises(KeyboardInterrupt, match="ctrl-c in socket.shutdown"):
            phone.close()
        assert phone._closed is True
        assert phone._socket is None
        assert real_sock.fileno() == -1
        assert not phone._lock._held and not phone._lock._waiters
    finally:
        server.shutdown()
        server.server_close()

