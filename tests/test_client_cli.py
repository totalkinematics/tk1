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


def test_opus_r6_cli1_keyboard_interrupt_mid_rpc_drops_socket_and_recovers() -> None:
    """Audit CLI-1: KeyboardInterrupt between writing a request and reading its reply must drop the socket so the
    next call (e.g. a finally zero-velocity) reconnects cleanly instead of reading the stale reply and replacing
    KeyboardInterrupt with DaemonNotAnswering (exit 2 instead of 130)."""
    import time

    from lowlevel.client import TcpLink

    release = threading.Event()
    calls: list[tuple[str, dict]] = []

    def answer(request: dict) -> dict:
        calls.append((request["method"], request.get("params", {})))
        if request["method"] == "slow_step":
            release.wait(0.2)
        return {"id": request["id"], "result": {"ok": True, "reason": "", "applied": [0.0, 0.0, 0.0]}}

    server = _serve(answer)
    link = TcpLink(port=server.server_address[1], timeout=2.0)
    try:
        # 1. Direct TcpLink test: KeyboardInterrupt raised during readline() after request write/flush
        orig_file = link._main._file

        class _InterruptingFile:
            def __init__(self, inner):
                self._inner = inner
                self.closed = False

            def write(self, data):
                return self._inner.write(data)

            def flush(self):
                return self._inner.flush()

            def readline(self):
                release.set()
                time.sleep(0.05)  # ensure server has written the reply onto the socket
                raise KeyboardInterrupt

            def close(self):
                self.closed = True
                self._inner.close()

        wrapper = _InterruptingFile(orig_file)
        link._main._file = wrapper
        with pytest.raises(KeyboardInterrupt):
            link.call("slow_step")
        assert wrapper.closed and link._main._file is None and link._main._socket is None
        # Next call reconnects cleanly on a fresh socket and receives its own reply (no stale reply / id mismatch)
        reply = link.call("set_velocity")
        assert reply["ok"] is True
        assert any(m == "set_velocity" for m, _ in calls)
    finally:
        release.set()
        link.close()
        server.shutdown()
        server.server_close()


def test_w2_major2_level_imu_rejects_stale_imu_and_non_finite_seconds() -> None:
    """Deep W2 MAJOR-2: level-imu must refuse non-finite/non-positive --seconds without looping, and must ignore
    frozen/stale gravity readings whose imu_age_ms exceeds LIMITS.imu_timeout * 1000."""
    from lowlevel.safety import LIMITS

    class _NoCallLink:
        def call(self, method: str, **params):
            raise AssertionError(f"must reject invalid --seconds before calling {method}")

        def pause(self, seconds: float) -> None:
            pass

    for bad in ("nan", "inf", "-inf", "0", "-2"):
        out = io.StringIO()
        args = client.build_parser().parse_args(["level-imu", f"--seconds={bad}"])
        assert client._run(_NoCallLink(), args, out) == 1, bad
        assert "refused" in out.getvalue(), (bad, out.getvalue())

    class _StaleImuLink:
        def __init__(self, age_ms: float) -> None:
            self.age_ms = age_ms

        def call(self, method: str, **params):
            return {
                "gravity": [0.0, 0.0, -1.0],
                "imu_trim": [0.0, 0.0],
                "imu_age_ms": self.age_ms,
                "imu_hz": 0.0,
            }

        def pause(self, seconds: float) -> None:
            pass

    out_stale = io.StringIO()
    args_ok = client.build_parser().parse_args(["level-imu", "--seconds", "0.02"])
    stale_ms = LIMITS.imu_timeout * 1000.0 + 50.0
    assert client._run(_StaleImuLink(stale_ms), args_ok, out_stale) == 1
    assert "refused" in out_stale.getvalue() and "imu_trim:" not in out_stale.getvalue(), out_stale.getvalue()

    out_fresh = io.StringIO()
    assert client._run(_StaleImuLink(5.0), args_ok, out_fresh) == 0
    assert "PASS" in out_fresh.getvalue() and "imu_trim: [0.00, 0.00]" in out_fresh.getvalue(), out_fresh.getvalue()


def test_w2_major6_client_validates_floats_before_walk_and_status_watch() -> None:
    """Deep W2 MAJOR-6: client walk must reject NaN/Inf/negative seconds and sub-MIN_COMMAND speeds BEFORE sending
    RPC `walk`; status --watch must reject NaN/Inf/negative --interval before polling."""

    class _NoCallLink:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def call(self, method: str, **params):
            self.calls.append(method)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    for argv in (
        ["walk", "--forward", "0.2", "--seconds", "nan"],
        ["walk", "--forward", "0.2", "--seconds", "inf"],
        ["walk", "--forward", "0.2", "--seconds", "-1"],
        ["walk", "--forward", "nan", "--seconds", "1"],
        ["walk", "--sideways", "inf", "--seconds", "1"],
        ["walk", "--turn=-inf", "--seconds", "1"],
        ["walk", "--forward", "0.05", "--seconds", "2"],
        ["status", "--watch", "--interval", "nan", "--count", "1"],
        ["status", "--watch", "--interval", "inf", "--count", "1"],
        ["status", "--watch", "--interval", "-0.5", "--count", "1"],
    ):
        link = _NoCallLink()
        out = io.StringIO()
        args = client.build_parser().parse_args(argv)
        assert client._run(link, args, out) == 1, (argv, out.getvalue())
        assert link.calls == [], f"{argv} called daemon before rejecting invalid CLI args: {link.calls}"
        assert "refused" in out.getvalue(), (argv, out.getvalue())


def test_neon_r7_5_level_imu_keeps_fresh_samples_rejects_negative_or_none_age_and_walk_tiny_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R7-5:
    1. _level must NOT discard already-collected fresh IMU samples when a final poll crosses `end` as stale.
    2. _level must reject negative `imu_age_ms`, booleans, non-finite values, and explicit `"imu_age_ms": None`.
    3. _walk with a tiny positive `--seconds` must send at least one `set_velocity`, check `ok`, send zero in
       finally, and never print `at None`."""
    from lowlevel.safety import LIMITS

    # 1. 3 fresh readings + 1 stale reading crossing `end` -> succeeds with 3 readings
    now = [0.0]
    monkeypatch.setattr(client.time, "monotonic", lambda: now[0])

    class _FreshThenStaleLink:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, method: str, **params):
            self.calls += 1
            if self.calls <= 3:
                return {"gravity": [0.0, 0.0, -1.0], "imu_trim": [0.0, 0.0], "imu_age_ms": 5.0}
            now[0] = 0.06  # crosses end=0.05 during final poll
            return {
                "gravity": [0.0, 0.0, -1.0],
                "imu_trim": [0.0, 0.0],
                "imu_age_ms": LIMITS.imu_timeout * 1000.0 + 50.0,
            }

        def pause(self, seconds: float) -> None:
            now[0] += 0.01

    out_keep = io.StringIO()
    args_lvl = client.build_parser().parse_args(["level-imu", "--seconds", "0.05"])
    assert client._run(_FreshThenStaleLink(), args_lvl, out_keep) == 0, out_keep.getvalue()
    assert "over 3 readings: PASS" in out_keep.getvalue() and "imu_trim: [0.00, 0.00]" in out_keep.getvalue(), (
        out_keep.getvalue()
    )

    # 2. Negative, explicit None, boolean, and non-finite imu_age_ms are rejected; 0.0 and absent key pass
    class _FixedAgeLink:
        def __init__(self, age: object, *, include_key: bool = True) -> None:
            self.age = age
            self.include_key = include_key

        def call(self, method: str, **params):
            now[0] += 0.02
            reply: dict[str, object] = {"gravity": [0.0, 0.0, -1.0], "imu_trim": [0.0, 0.0]}
            if self.include_key:
                reply["imu_age_ms"] = self.age
            return reply

        def pause(self, seconds: float) -> None:
            now[0] += 0.02

    args_short = client.build_parser().parse_args(["level-imu", "--seconds", "0.02"])
    for bad_age in (-1.0, -0.01, None, False, True, float("nan"), float("inf")):
        now[0] = 0.0
        out_bad = io.StringIO()
        assert client._run(_FixedAgeLink(bad_age), args_short, out_bad) == 1, (bad_age, out_bad.getvalue())
        assert "refused" in out_bad.getvalue() and "imu_trim:" not in out_bad.getvalue(), (bad_age, out_bad.getvalue())

    for label, link_ok in (("zero_age", _FixedAgeLink(0.0)), ("no_key", _FixedAgeLink(None, include_key=False))):
        now[0] = 0.0
        out_ok = io.StringIO()
        assert client._run(link_ok, args_short, out_ok) == 0, (label, out_ok.getvalue())
        assert "PASS" in out_ok.getvalue(), (label, out_ok.getvalue())

    # 3. _walk with tiny positive --seconds sends >=1 set_velocity, checks ok, zeroes in finally, never prints "at None"
    class _WalkLink:
        def __init__(self, *, vel_ok: bool) -> None:
            self.vel_ok = vel_ok
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            self.calls.append((method, dict(params)))
            if method == "set_velocity" and params:
                if not self.vel_ok:
                    return {"ok": False, "reason": "not walking"}
                return {"ok": True, "reason": "", "applied": [params["forward"], params["sideways"], params["turn"]]}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    # Clock jumps past end immediately on second monotonic() read, reproducing --seconds 1e-9 deterministically
    ticks = iter([10.0, 10.001, 10.002, 10.003])
    monkeypatch.setattr(client.time, "monotonic", lambda: next(ticks))
    walk_ok = _WalkLink(vel_ok=True)
    out_wok = io.StringIO()
    args_tiny = client.build_parser().parse_args(["walk", "--forward", "0.2", "--seconds", "1e-9"])
    assert client._run(walk_ok, args_tiny, out_wok) == 0, out_wok.getvalue()
    assert "at None" not in out_wok.getvalue() and "at [0.2, 0.0, 0.0]" in out_wok.getvalue(), out_wok.getvalue()
    assert walk_ok.calls == [
        ("walk", {}),
        ("set_velocity", {"forward": 0.2, "sideways": 0.0, "turn": 0.0}),
        ("set_velocity", {}),
    ]

    ticks_fail = iter([20.0, 20.001, 20.002])
    monkeypatch.setattr(client.time, "monotonic", lambda: next(ticks_fail))
    walk_fail = _WalkLink(vel_ok=False)
    out_wfail = io.StringIO()
    assert client._run(walk_fail, args_tiny, out_wfail) == 1, out_wfail.getvalue()
    assert "stopped: not walking" in out_wfail.getvalue() and "at None" not in out_wfail.getvalue(), out_wfail.getvalue()
    assert walk_fail.calls == [
        ("walk", {}),
        ("set_velocity", {"forward": 0.2, "sideways": 0.0, "turn": 0.0}),
        ("set_velocity", {}),
    ]


def test_r11_carbon_r10_1_clear_parked_cli_clears_daemon_record(served) -> None:
    """CARBON-R10-1: `lowlevel.client clear-parked --side left|right` clears the daemon's parked record so an
    operator on a non-walking stand can recover once the obstruction is physically cleared."""
    daemon, port = served
    assert daemon.call("stand", {})["ok"]
    assert daemon.call(
        "set_parked",
        {"side": "left", "spot": [0.22, 0.04, 0.25], "width": 0.04, "height": 0.45},
    )["ok"]
    assert "left" in daemon.call("status", {})["parked"]

    code, text = _run(port, "clear-parked", "--side", "left")
    assert code == 0 and "cleared parked record for the left arm" in text, (code, text)
    assert daemon.call("status", {})["parked"] == {}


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


