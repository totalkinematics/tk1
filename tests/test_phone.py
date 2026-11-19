"""The iPhone on the head: the robot speaks the app's protocol, sees behind itself, and knows where it is."""

from __future__ import annotations

import base64
import io
import json
import socketserver
import threading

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

    def handle(self) -> None:
        for line in self.rfile:
            request = json.loads(line)
            reply = {"id": request["id"], "ok": True}
            if request["op"] == "face":
                FakeApp.shown.append((request["expression"], request["text"]))
            elif request["op"] == "photo":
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
                    "age": FakeApp.age,
                }
            elif request["op"] == "pose":
                reply |= {
                    "tracking": "normal",
                    "transform": [float(v) for v in np.eye(4).T.reshape(-1)],
                    "age": FakeApp.age,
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
    outcome = robot.walk_to(-0.5)
    daemon.stop()
    assert outcome.ok and "dead reckoning" in outcome.detail, outcome.detail
    assert time.monotonic() - started < 60.0
