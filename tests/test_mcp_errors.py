"""A tool that raises tells the model why, and leaves a line in the call log (Fable R4 R4-SW-11).

The MCP SDK turns any exception but its own ToolError into "Error executing tool <name>" and keeps the cause. With
the daemon stopped, every tool answered that one sentence, stop and get_status included, and nothing was logged."""

from __future__ import annotations

import json

import anyio
import pytest

from lowlevel.client import DaemonNotAnswering, SteppingLink
from lowlevel.daemon import Daemon
from mcp_server import server
from sim.world import SimRobot
from skills.robot import Robot
from skills.vision import CameraUnavailable, LinkCameras
from spec.robot import STAND

REFUSED = "the daemon is not answering at 127.0.0.1:8765: [Errno 61] Connection refused"


class Dead:
    """A link to a daemon that is not running."""

    def call(self, method: str, **params):
        raise DaemonNotAnswering(REFUSED)

    def pause(self, seconds: float) -> None:
        pass


def call(tool: str, arguments: dict | None = None) -> tuple[bool, str]:
    """`tool` through the server's own dispatch: whether the SDK flagged an error, and the text the model reads."""
    result = anyio.run(server.server.call_tool, tool, arguments or {})
    return bool(result.is_error), " ".join(getattr(item, "text", "") for item in result.content)


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(server, "LOG", path)
    return lambda: [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_every_tool_over_a_dead_link_names_the_daemon_and_how_to_start_it(monkeypatch, log) -> None:
    monkeypatch.setattr(server, "_robot", Robot(Dead()))
    calls = {
        "get_status": {},
        "stop": {},
        "stand": {},
        "look": {"camera": "depth"},
        "locate": {"u": 320.0, "v": 240.0},
        "walk_to": {"forward": 0.5},
        "point_head": {"pan_degrees": 10.0},
        "show_face": {"expression": "happy"},
    }
    for tool, arguments in calls.items():
        _, text = call(tool, arguments)
        assert text.startswith("Failed: "), (tool, text)
        if tool not in ("look", "locate", "show_face"):  # these three need no daemon to fail: no camera, no phone
            assert "not answering at 127.0.0.1:8765" in text and "sudo systemctl start tk1-daemon" in text, (tool, text)
        assert "Error executing tool" not in text, (tool, text)
    lines = log()
    assert [line["tool"] for line in lines] == list(calls), "one log line per failed call"
    assert all(line["result"]["ok"] is False for line in lines)
    assert lines[2]["result"]["error"].startswith("DaemonNotAnswering: "), lines[2]
    assert lines[5]["arguments"] == {"forward": 0.5, "left": 0.0, "heading_degrees": 0.0}


def test_a_motion_tool_that_raised_frees_the_motion_lock(monkeypatch, log) -> None:
    monkeypatch.setattr(server, "_robot", Robot(Dead()))
    for _ in range(2):
        _, text = call("stand")
        assert "not answering" in text and "is still running" not in text, text


def test_any_other_exception_reaches_the_model_with_its_own_text(monkeypatch, log) -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        monkeypatch.setattr(server, "_robot", Robot(SteppingLink(daemon)))  # no cameras, no phone
        assert call("look", {"camera": "depth"})[1] == "Failed: no cameras are attached"
        assert call("look", {"camera": "rear"})[1] == "Failed: no phone is on the head"
        assert json.loads(call("get_status")[1])["body"] == "stand", "a tool that works is untouched"
        assert log()[-1]["tool"] == "get_status" and "error" not in log()[-1]["result"]
    finally:
        daemon.stop()


def test_the_simulated_cameras_refuse_an_unknown_name_and_list_what_there_is(monkeypatch, log) -> None:
    """`look` offers the wrist cameras, and the simulated robot has none: a KineBench model that tried one spent a
    call and learned nothing."""
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        cameras = LinkCameras(link)
        with pytest.raises(CameraUnavailable, match="no camera 'left_wrist'. It has: depth, head, eye_left"):
            cameras.color("left_wrist")
        import mujoco

        in_model = {mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(sim.model.ncam)}
        assert set(LinkCameras.NAMES) - {"head"} == in_model, "the list is the simulated model's own cameras"
        assert cameras.color("head").shape == (480, 640, 3)
        monkeypatch.setattr(server, "_robot", Robot(link, cameras))
        _, text = call("look", {"camera": "right_wrist"})
        assert text.startswith("Failed: the simulated robot has no camera 'right_wrist'. It has: depth, head"), text
    finally:
        daemon.stop()
        sim.close()
