"""What the 2026-12-02 Gemini 4 Neon review found in the MCP server (M12): what a model reads and what is logged."""

from __future__ import annotations

import json
import math

import anyio
import numpy as np
import pytest

from mcp_server import server
from skills.robot import Outcome, Robot


class _Link:
    """A daemon that answers status with `fields` and takes every command."""

    def __init__(self, **fields: object) -> None:
        self.time, self.sent, self.fields = 0.0, [], fields

    def call(self, method: str, **params):
        self.sent.append(method)
        if method == "status":
            self.time += 0.1
            return {
                "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": {}, "joints": {},
                "servos": {}, "yaw": 0.0, "tilt_degrees": 1.0, "emergency_stop": False,
                "hottest_joint": {"name": "LA1", "celsius": 30.0}, **self.fields,
            }  # fmt: skip
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def _call(tool: str, arguments: dict | None = None) -> str:
    result = anyio.run(server.server.call_tool, tool, arguments or {})
    return " ".join(getattr(item, "text", "") for item in result.content)


def _strict(text: str) -> object:
    """JSON as the standard has it: NaN and Infinity are not numbers there."""

    def refuse(constant: str) -> None:
        raise ValueError(f"{constant} is not JSON")

    return json.loads(text, parse_constant=refuse)


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(server, "LOG", path)
    return lambda: [_strict(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_stop_says_done_when_the_call_log_cannot_be_written(tmp_path, monkeypatch) -> None:  # M12
    """The stop reached the daemon and every actuator was damped, but a log that could not be written (a full disk, a
    file where its folder should be) raised in _report, again in _failed, and the model read that the stop had failed."""
    blocker = tmp_path / "logs"
    blocker.write_text("a file where the log's folder should be")
    monkeypatch.setattr(server, "LOG", blocker / "mcp_calls.jsonl")
    monkeypatch.setattr(server, "_log_error", None)
    link = _Link()
    monkeypatch.setattr(server, "_robot", Robot(link))
    assert _call("stop") == "Done: every actuator is damped"
    assert link.sent == ["stop"]
    summary = _strict(_call("get_status"))
    assert summary["body"] == "stand" and "mcp_calls.jsonl" in summary["call_log_error"], summary


def test_a_value_that_is_not_a_number_reads_as_null_not_nan(monkeypatch, log) -> None:  # M12
    """json.dumps writes NaN and Infinity, which are not JSON: a strict reader of get_status or of the call log fails."""
    monkeypatch.setattr(server, "_robot", Robot(_Link(battery_volts=math.nan, tilt_degrees=math.inf)))
    summary = _strict(_call("get_status"))
    assert summary["battery_volts"] is None and summary["tilt_degrees"] is None
    assert log()[-1]["result"]["battery_volts"] is None


def test_a_result_json_cannot_write_is_logged_not_failed(log) -> None:  # M12
    """A numpy array in an outcome's data made json.dumps raise, so a skill that worked answered 'Failed'."""
    outcome = Outcome(True, "walked 1.00 m", {"position": np.array([1.0, np.nan]), "seconds": np.float32(2.5)})
    assert server._report("walk_to", {"forward": 1.0}, outcome) == "Done: walked 1.00 m"
    assert log()[-1]["result"]["data"] == {"position": [1.0, None], "seconds": 2.5}
