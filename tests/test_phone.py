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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Phone("127.0.0.1", server.server_address[1])
    server.shutdown()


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
    started = time.monotonic()
    with pytest.raises(ConnectionError):
        phone.status()
    first = time.monotonic() - started
    started = time.monotonic()
    with pytest.raises(ConnectionError):
        phone.pose()
    second = time.monotonic() - started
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
    robot = Robot(SteppingLink(daemon), phone=Phone("127.0.0.1", 9, timeout=0.3))
    assert robot.stand().ok
    started = time.monotonic()
    outcome = robot.walk_to(-0.2)  # a step: further back needs the phone's LiDAR (review 2026-12-01, TKS-4)
    far = robot.walk_to(-0.5)
    daemon.stop()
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
    with pytest.raises(ConnectionError, match="TK1_PHONE"):
        Phone().pose()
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
    phone = Phone("tk1-face.local", app.address[1])
    with pytest.raises(ConnectionError, match="does not resolve yet"):
        phone.pose()
    time.sleep(0.4)
    assert phone.pose() is not None, "the answer came: the phone is there"

    def missing(host, *args, **kwargs):
        raise socket.gaierror("no such name")

    monkeypatch.setattr(module.socket, "getaddrinfo", missing)
    gone = Phone("tk1-face.local", app.address[1])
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
