"""The mini PC's arrival check (Fable R3 R3-SW-3, R3-SN-1, R3-BP-11): it runs under the service unit's limits, times
a loop that is really walking, and counts tick gaps from the run's start."""

from __future__ import annotations

import configparser
import io
import time
from pathlib import Path

import pytest

from lowlevel.client import DirectLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from lowlevel.realtime import Scheduling
from sim.world import SimRobot
from tests.test_scheduling import FakeOs
from tools import timing_check

REPO = Path(__file__).resolve().parent.parent


def unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment]
    parser.read(REPO / "config" / name)
    return parser


DAEMON = "/home/robot/robot/.venv/bin/python -m lowlevel.daemon"


def test_the_timing_and_harness_units_run_under_the_daemon_units_own_limits() -> None:
    real = dict(unit("tk1-daemon.service")["Service"])
    assert real.pop("ExecStart") == f"{DAEMON} --real"
    for name, arguments in (
        ("tk1-timing.service", "--sim --body legs --realtime"),
        ("tk1-daemon-harness.service", "--real --harness"),  # C9's hanging walk (Fable R4 R4-SW-3)
    ):
        other = dict(unit(name)["Service"])
        assert other.pop("ExecStart") == f"{DAEMON} {arguments}"
        assert other == real, f"{name} must run with the user, priority and limits the robot's daemon gets"
        assert "Install" not in unit(name), f"{name} must never start at boot"
        assert "Conflicts" not in unit(name)["Unit"], f"{name} would stop a running daemon (Neon review 2026-12-02, C9)"
    assert int(real["LimitRTPRIO"]) >= Scheduling().priority


def test_a_stop_signals_the_daemon_once() -> None:
    """Fable R4 R4-SW-1: under `uv run`, systemd's SIGTERM reached python twice, from systemd and forwarded by uv."""
    for name in ("tk1-daemon.service", "tk1-timing.service", "tk1-daemon-harness.service"):
        service = unit(name)["Service"]
        assert service["KillMode"] == "mixed", name
        assert service["ExecStart"].startswith(f"{service['WorkingDirectory']}/.venv/bin/python "), name
        assert "uv " not in service["ExecStart"], name


class FakeDaemon:
    """A daemon's replies on a fake clock. `events` maps a status read's number to status keys that change then."""

    def __init__(self, scheduling="ok", events: dict[int, dict] | None = None, body: str = "legs", **start) -> None:
        self.time = 0.0
        self.reads = 0
        self.events = events or {}
        self.velocities: list[dict] = []
        ok = {"control_core": 3, "priority": 40, "error": None}
        self.state = {
            "body": body,
            "max_speed": [0.3, 0.15, 0.6] if body == "legs" else [0.0, 0.0, 0.0],
            "behaviour": "idle",
            "safety": "damping",
            "fault": "not started",
            "scheduling": ok if scheduling == "ok" else scheduling,
            "tick_gap_max_ms": 4.2,
            "tick_gap_p999_ms": 4.1,
            "tick_gaps_over_6ms": 0,
            "tick_gaps_over_20ms": 0,
            "tick_busy_p99_ms": 0.9,
            "pace_resyncs": 0,
        } | start

    def clock(self) -> float:
        return self.time

    def pause(self, seconds: float) -> None:
        self.time += seconds

    def call(self, method: str, **params):
        if method == "status":
            self.reads += 1
            self.state.update(self.events.get(self.reads, {}))
            return dict(self.state, time=self.time)
        if method == "stand":
            self.state.update(behaviour="stand", safety="running", fault="")
        elif method == "walk":
            self.state.update(behaviour="walk")
        elif method == "set_velocity":
            self.velocities.append(params)
        return {"ok": True, "reason": ""}


def measured(fake: FakeDaemon, seconds: float = 30.0):
    return timing_check.measure(fake, seconds, clock=fake.clock, pause=fake.pause, celsius=lambda: 61.0)


def test_a_clean_run_passes_and_polls_at_the_skills_rate_while_the_robot_steps() -> None:
    fake = FakeDaemon()
    run = measured(fake)
    assert run.judge() == [], run.judge()
    assert run.polls == pytest.approx(30.0 / timing_check.POLL, rel=0.02), "50 status reads a second"
    assert fake.state["behaviour"] == "walk"
    turning = [v for v in fake.velocities if v]
    assert len(turning) >= 30.0 / 0.25 and all(v == {"turn": timing_check.START_TURN} for v in turning)
    assert fake.velocities[-1] == {}, "it ends on a zero command, so the loop takes the stand hold"
    assert run.cpu_c == 61.0


def test_a_start_up_outlier_before_the_run_does_not_fail_it() -> None:
    """The daemon's maximum is since it started: one 31 ms gap while it loaded failed 'under 8' for the whole run."""
    run = measured(FakeDaemon(tick_gap_max_ms=31.0, tick_gaps_over_6ms=3, tick_gaps_over_20ms=1))
    assert run.judge() == []
    assert run.gap_max_ms <= 6.0 and not run.gap_max_exact
    assert run.gaps_over_6ms == 0 and run.gaps_over_20ms == 0, "counted from the run's start"
    assert "longest at most 6.00 ms" in run.report()


def test_a_long_gap_during_the_run_fails_it() -> None:
    late = {400: {"tick_gap_max_ms": 9.4, "tick_gaps_over_6ms": 1}}
    run = measured(FakeDaemon(events=late))
    assert run.gap_max_exact and run.gap_max_ms == 9.4
    assert any("longest tick gap 9.4 ms" in problem for problem in run.judge())
    stall = {400: {"tick_gaps_over_6ms": 4, "tick_gaps_over_20ms": 2}}
    run = measured(FakeDaemon(events=stall, tick_gap_max_ms=31.0, tick_gaps_over_6ms=3, tick_gaps_over_20ms=1))
    assert run.gaps_over_20ms == 1 and any("over 20 ms" in problem for problem in run.judge())
    assert any("at most 31.0 ms" in problem for problem in run.judge()), "bounded by the old maximum, and over the limit"
    slow = measured(FakeDaemon(tick_gap_p999_ms=5.6))
    assert any("99.9%" in problem for problem in slow.judge())
    behind = measured(FakeDaemon(events={300: {"pace_resyncs": 2}}))
    assert any("fell behind" in problem for problem in behind.judge())


def test_refused_real_time_scheduling_fails_and_names_the_unit() -> None:
    refused = {"control_core": 3, "priority": 40, "error": "SCHED_FIFO 40 on core 3 was refused: [Errno 1]"}
    run = measured(FakeDaemon(scheduling=refused))
    assert any("tk1-timing" in problem and "never from a shell" in problem for problem in run.judge())
    none = measured(FakeDaemon(scheduling=None))
    assert isinstance(none, str) and "tk1-timing" in none
    stand = measured(FakeDaemon(body="stand"))
    assert isinstance(stand, str) and "--body legs" in stand


def test_a_robot_that_stops_stepping_makes_the_run_inconclusive() -> None:
    trip = {200: {"safety": "damping", "behaviour": "idle", "fault": "RL5 right_ankle_pitch: overload allowance used up"}}
    run = measured(FakeDaemon(events=trip))
    assert run.stopped and run.seconds < 10.0
    assert any(problem.startswith("inconclusive") and "RL5" in problem for problem in run.judge())
    hot = measured(FakeDaemon())
    hot.cpu_c = 91.0
    assert any("CPU reached 91 C" in problem for problem in hot.judge())


def test_main_prints_one_verdict_and_its_exit_code() -> None:
    out = io.StringIO()
    fake = FakeDaemon()
    code = timing_check.main(["--seconds", "0.01"], link=fake, out=out, can_cost=lambda: ("CAN cost: 1.00 ms", 1.0))
    can, budget, verdict = out.getvalue().strip().splitlines()[-3:]
    assert code == 0 and verdict == "PASS" and can.startswith("CAN cost"), out.getvalue()
    assert budget.startswith("Tick budget: 0.90 ms of the daemon's own work + 1.00 ms of CAN = 1.90 ms"), budget
    out = io.StringIO()
    code = timing_check.main(["--seconds", "0.01"], link=FakeDaemon(scheduling=None), out=out)
    assert code == 1 and out.getvalue().startswith("FAIL, nothing measured")


def test_cpu_temperature_is_the_hottest_zone_and_none_without_any(tmp_path) -> None:
    assert timing_check.cpu_celsius(tmp_path) is None
    for index, milli in enumerate((48000, 67500)):
        zone = tmp_path / f"thermal_zone{index}"
        zone.mkdir()
        (zone / "temp").write_text(f"{milli}\n")
    assert timing_check.cpu_celsius(tmp_path) == 67.5


@pytest.mark.slow
@pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")
def test_the_check_times_a_loop_that_is_walking_on_its_policy() -> None:
    """R3-SW-3: the old check never called stand or walk, so the policy never inferred and no skill polled."""
    sim = SimRobot(realtime=True)
    daemon = Daemon(
        sim,
        OnnxPolicy(DEFAULT_POLICY),
        wall=time.thread_time,
        scheduling=Scheduling(required=False),
        sched_os=FakeOs(),
    )
    daemon.start()
    try:
        yaw = daemon.call("status", {})["yaw"]
        run = timing_check.measure(DirectLink(daemon), 6.0)
        after = daemon.call("status", {})
    finally:
        daemon.stop()
        sim.close()
    assert not isinstance(run, str), run
    assert run.stopped is None and run.scheduling_error is None, run
    assert run.polls > 150, "status polled through the run"
    assert daemon.loop.locomotion._policy_time is not None, "the walking policy inferred"
    assert abs(after["yaw"] - yaw) > 0.5, "the robot turned in place for the run"
    assert 0.0 < run.gap_max_ms < 1000.0, "a gap was measured"  # R4-SW-5: the old second half could not fail
    assert run.busy_p99_ms is not None and 0.0 < run.busy_p99_ms < 4.0, "each tick's own work was timed (TKC-4)"


def test_the_setup_guide_installs_what_the_check_needs_and_runs_it_from_the_unit() -> None:
    text = (REPO / "docs" / "software.md").read_text()
    install = next(line for line in text.splitlines() if line.startswith("sudo apt install -y git"))
    assert "stress-ng" in install, "the check's load generator was on no install line (R3-BP-11)"
    assert "sudo systemctl start tk1-timing" in text and "python -m tools.timing_check" in text
    assert "ip link add vcan0 type vcan" in text, "the CAN cost line needs the virtual interface (Fable R4 R4-SW-2)"


class Wire:
    """A virtual CAN interface: every socket opened on it hears what the others send, as on vcan0."""

    def __init__(self) -> None:
        self.sockets: list[Wire.Socket] = []

    class Socket:
        def __init__(self, wire: Wire) -> None:
            self.wire, self.inbox, self.sent, self.closed = wire, [], 0, False
            wire.sockets.append(self)

        def send(self, frame) -> None:
            self.sent += 1
            for other in self.wire.sockets:
                if other is not self:
                    other.inbox.append(frame)

        def receive(self) -> list:
            frames, self.inbox = self.inbox, []
            return frames

        def close(self) -> None:
            self.closed = True


def test_the_can_cost_times_22_sends_and_their_replies_a_tick_and_counts_in_the_tick_budget() -> None:  # TKC-4
    wire = Wire()
    ticks = iter(range(10_000))
    line, p99 = timing_check.vcan_cost(
        open_bus=lambda channel: Wire.Socket(wire), platform="linux", ticks=50, clock=lambda: next(ticks) * 0.0001
    )
    host, robot = wire.sockets
    assert host.sent == robot.sent == 50 * 22, "one command and one reply per leg actuator per tick"
    assert host.closed and robot.closed
    assert "0.20 ms a tick" in line and p99 == pytest.approx(0.2), line  # two clock steps of 0.1 ms are timed per tick

    def no_interface(channel: str):
        raise OSError(19, "No such device")

    skipped, none = timing_check.vcan_cost(open_bus=no_interface, platform="linux")
    assert "skipped" in skipped and "ip link add vcan0 type vcan" in skipped and none is None
    assert timing_check.vcan_cost(platform="darwin")[1] is None
    assert timing_check.BUSY_LIMIT_MS == pytest.approx(3.0), "0.75 of the 4 ms period"
    for can, busy, passes, word in (
        (2.0, 0.9, True, ""),
        (2.2, 0.9, False, "a tick takes 3.10 ms (0.90 own work + 2.20 CAN), limit 3.0 ms"),
        (None, 0.9, False, "inconclusive: the CAN cost (bring vcan0 up) not measured"),
        (1.0, None, False, "inconclusive: the daemon's tick_busy_p99_ms not measured"),
    ):
        out = io.StringIO()
        fake = FakeDaemon(tick_busy_p99_ms=busy)
        code = timing_check.main(["--seconds", "0.01"], link=fake, out=out, can_cost=lambda c=can: ("CAN cost: line", c))
        verdict = out.getvalue().strip().splitlines()[-1]
        assert (code == 0) == passes and word in verdict, out.getvalue()
