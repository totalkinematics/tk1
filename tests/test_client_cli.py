"""The operator's command line: `python -m lowlevel.client status [--watch] | stand | stop | walk` against the running
daemon, the same link the skills use (Fable R2 BP2-09)."""

from __future__ import annotations

import io
import json
import re
import shlex
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from lowlevel import client
from lowlevel.daemon import Daemon, Server
from sim.world import SimRobot
from spec.robot import STAND
from tests.test_client import _serve

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def served():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(5)
    server = Server(daemon, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield daemon, server.server_address[1]
    server.shutdown()
    server.server_close()
    daemon.stop()


def _run(port: int, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    code = client.main(["--port", str(port), *args], out=out)
    return code, out.getvalue()


def test_status_prints_every_key(served):
    daemon, port = served
    code, text = _run(port, "status")
    assert code == 0
    shown = json.loads(text)
    assert set(shown) == set(daemon.call("status", {})), "all keys, not the MCP tool's six"
    for key in ("wiring_fault", "loop_error", "loop_overruns", "log_dropped_chunks", "tick_gap_max_ms"):
        assert key in shown


def test_status_watch_prints_one_line_per_read_with_the_keys_asked(served):
    _, port = served
    code, text = _run(port, "status", "--watch", "--interval", "0.01", "--count", "3", "--keys", "safety,loop_overruns")
    assert code == 0
    lines = text.splitlines()
    assert len(lines) == 3
    assert all(set(json.loads(line)) == {"safety", "loop_overruns"} for line in lines)


def test_an_unknown_key_is_named(served, capsys):
    _, port = served
    code, _ = _run(port, "status", "--keys", "safety,no_such_key")
    assert code == 2 and "no_such_key" in capsys.readouterr().err


def test_stand_then_stop(served):
    daemon, port = served
    code, text = _run(port, "stand")
    assert (code, text.strip()) == (0, "standing")
    assert daemon.call("status", {})["safety"] == "running"
    code, text = _run(port, "stop")
    assert code == 0 and "damped" in text
    status = daemon.call("status", {})
    assert status["safety"] == "damping" and status["stop_count"] == 1


def test_a_refused_walk_prints_the_reason_and_exits_1(served):
    _, port = served
    assert _run(port, "stand")[0] == 0
    code, text = _run(port, "walk")
    assert code == 1 and text.startswith("refused: "), text


def test_walk_refreshes_the_velocity_then_sends_zero():
    calls: list[tuple[str, dict]] = []

    def answer(request: dict) -> dict:
        calls.append((request["method"], request.get("params", {})))
        result = {"ok": True, "reason": ""}
        if request["method"] == "set_velocity":
            result["applied"] = [request["params"].get("forward", 0.0), 0.0, 0.0]
        return {"id": request["id"], "result": result}

    server = _serve(answer)
    try:
        code, text = _run(server.server_address[1], "walk", "--forward", "0.2", "--seconds", "0.5")
    finally:
        server.shutdown()
        server.server_close()
    assert code == 0, text
    assert calls[0][0] == "walk"
    driving = [params for method, params in calls[1:-1] if method == "set_velocity"]
    assert len(driving) >= 2 and all(params["forward"] == 0.2 for params in driving), calls
    assert calls[-1] == ("set_velocity", {}), "it ends on a zero velocity"


def test_no_daemon_exits_2_and_says_so(capsys):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code, _ = _run(port, "status")
    assert code == 2 and "not answering" in capsys.readouterr().err


def test_the_module_runs_as_a_command():
    done = subprocess.run(
        [sys.executable, "-m", "lowlevel.client", "--help"], capture_output=True, text=True, cwd=REPO, timeout=60
    )
    assert done.returncode == 0, done.stderr
    for command in ("status", "stand", "stop", "walk"):
        assert command in done.stdout


DOCUMENTED = re.compile(r"lowlevel\.client ([a-z][^`|\n]*)")


def test_every_documented_client_command_parses():
    sources = [REPO / "lowlevel" / "client.py", REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]
    commands = sorted({m.group(1).strip() for p in sources for m in DOCUMENTED.finditer(p.read_text())})
    assert any(c.startswith("status") for c in commands), "the extractor found no status command"
    parser = client.build_parser()
    broken = []
    for command in commands:
        try:
            parser.parse_args(shlex.split(command))
        except SystemExit:
            broken.append(command)
    assert not broken, f"these lowlevel.client commands in the docs no longer parse: {broken}"


def test_malformed_idna_host_exits_2_and_says_not_answering(capsys) -> None:
    """CARBON-R28-3: `lowlevel.client --host .. status` catches UnicodeError and exits 2."""
    code = client.main(["--host", "..", "status"], out=io.StringIO())
    assert code == 2 and "not answering" in capsys.readouterr().err


def test_level_and_walk_reject_non_finite_and_invalid_arguments() -> None:
    """NEON-R28-6: `_level` never loops on `--seconds nan` and `_walk` never silently skips on non-finite args."""
    import math

    class SpyLink:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            self.calls.append((method, params))
            if len(self.calls) > 5:
                raise AssertionError(f"infinite poll loop: {len(self.calls)} calls")
            return {"ok": True, "gravity": None, "imu_trim": [0.0, 0.0]}

        def pause(self, seconds: float) -> None:
            pass

    for bad_seconds in ("nan", "inf", "-inf", "-1", "0"):
        link = SpyLink()
        out = io.StringIO()
        args = client.build_parser().parse_args(["level-imu", f"--seconds={bad_seconds}"])
        assert client._run(link, args, out) == 1
        assert "refused" in out.getvalue(), (bad_seconds, out.getvalue())
        assert link.calls == [], (bad_seconds, link.calls)

    for bad_seconds in ("nan", "inf", "-inf", "-1"):
        link = SpyLink()
        out = io.StringIO()
        args = client.build_parser().parse_args(["walk", "--forward", "0.2", f"--seconds={bad_seconds}"])
        assert client._run(link, args, out) == 1
        assert "refused" in out.getvalue(), (bad_seconds, out.getvalue())
        assert link.calls == [], (bad_seconds, link.calls)

    for flag in ("--forward", "--sideways", "--turn"):
        for bad_vel in (math.nan, math.inf, -math.inf):
            link = SpyLink()
            out = io.StringIO()
            args = client.build_parser().parse_args(["walk", f"{flag}={bad_vel}", "--seconds", "0.5"])
            assert client._run(link, args, out) == 1
            assert "refused" in out.getvalue(), (flag, bad_vel, out.getvalue())
            assert link.calls == [], (flag, bad_vel, link.calls)


def test_status_rejects_invalid_interval_and_count() -> None:
    """NEON-R29-3: `_status` refuses non-finite, negative, or overflowing `--interval` and non-positive `--count`
    with exit 1 before polling (no OverflowError, no 0-sleep busy spin)."""

    class SpyLink:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            self.calls.append((method, params))
            return {"safety": "running", "loop_overruns": 0}

        def pause(self, seconds: float) -> None:
            pass

    for bad_interval in ("nan", "inf", "-inf", "-1", "-0.001", "1e20"):
        link = SpyLink()
        out = io.StringIO()
        args = client.build_parser().parse_args(
            ["status", "--watch", f"--interval={bad_interval}", "--count", "2"]
        )
        assert client._run(link, args, out) == 1
        assert "refused" in out.getvalue(), (bad_interval, out.getvalue())
        assert link.calls == [], (bad_interval, link.calls)

    for bad_count in ("0", "-1", "-5"):
        link = SpyLink()
        out = io.StringIO()
        args = client.build_parser().parse_args(["status", "--watch", "--interval=0.01", f"--count={bad_count}"])
        assert client._run(link, args, out) == 1
        assert "refused" in out.getvalue(), (bad_count, out.getvalue())
        assert link.calls == [], (bad_count, link.calls)

    # Valid --interval 0 with positive --count succeeds cleanly.
    link = SpyLink()
    out = io.StringIO()
    args = client.build_parser().parse_args(["status", "--watch", "--interval=0", "--count=2"])
    assert client._run(link, args, out) == 0
    assert len(out.getvalue().splitlines()) == 2 and len(link.calls) == 2


