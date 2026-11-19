"""The actuators' own CAN watchdog is longer than the supervisor's command timeout and is read back before a stand,
and a control period that starts late trips 'no command' (Fable R2 R2-8)."""

from __future__ import annotations

import pytest

from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.safety import LIMITS
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def test_the_actuator_watchdog_leaves_the_supervisor_room_to_damp_first():
    assert LIMITS.actuator_watchdog >= 2 * LIMITS.command_timeout


@pytest.mark.slow
def test_every_actuator_reports_its_watchdog(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    watchdogs = daemon.loop.robot._io.watchdogs
    assert set(watchdogs) == {j.name for j in sim.body.joints}
    assert all(value == pytest.approx(LIMITS.actuator_watchdog) for value in watchdogs.values()), watchdogs


@pytest.mark.slow
def test_an_actuator_that_ignores_the_watchdog_write_stops_the_stand(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    sim.estop = True
    sim.power_latched = True
    daemon.step(50)
    sim.estop = False
    sim.power_latched = False  # power-clear: the actuators come back in reset with no watchdog
    daemon.step(10)
    name, node = next(iter(sim.actuators.items()))
    original = node.handle

    def ignores_writes(frame):
        if rs.split_identifier(frame.can_id)[0] == rs.Type.WRITE_PARAM:
            return [node._feedback()]
        return original(frame)

    node.handle = ignores_writes
    code = next(j.code for j in sim.body.joints if j.name == name)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "watchdog" in refused["reason"] and code in refused["reason"], refused


@pytest.mark.slow
def test_a_late_period_trips_no_command_before_the_actuators_drop_out(rig, monkeypatch):
    sim, daemon, robot = rig
    assert robot.stand().ok
    original = sim.sleep_until
    monkeypatch.setattr(sim, "sleep_until", lambda until: original(until + 0.06))  # a 60 ms stall
    daemon.step(1)
    monkeypatch.setattr(sim, "sleep_until", original)
    supervisor = daemon.loop.robot.supervisor
    assert supervisor.tripped and "no command" in supervisor.reason, supervisor.reason
    assert all(node.mode == rs.Mode.RUN for node in sim.actuators.values()), (
        "the actuators' own watchdog did not fire first: the supervisor damped them"
    )


@pytest.mark.slow
def test_a_frozen_daemon_leaves_every_joint_limp_within_the_watchdog(rig):
    """kill -STOP on the daemon: nothing is sent, and each actuator's own watchdog drops it to reset within 0.1 s.
    kill -CONT: the supervisor damps on the gap, and stand recovers with no restart (Fable R2 PWR-09, C7 and C9)."""
    sim, daemon, robot = rig
    assert robot.stand().ok
    frozen = sim.now()
    sim.sleep_until(frozen + LIMITS.actuator_watchdog - 0.01)  # physics runs on; the frozen daemon sends nothing
    assert all(node.mode == rs.Mode.RUN for node in sim.actuators.values()), "an actuator dropped out early"
    sim.sleep_until(frozen + LIMITS.actuator_watchdog + 0.01)
    holding = [name for name, node in sim.actuators.items() if node.mode != rs.Mode.RESET or node.applied_torque]
    assert not holding, f"still holding past the watchdog: {holding}"
    daemon.step(5)
    status = daemon.call("status", {})
    assert status["safety"] == "damping" and status["loop_error"] is None, status
    assert robot.stand().ok, "stand must recover from a frozen daemon without a restart"
    assert all(node.mode == rs.Mode.RUN for node in sim.actuators.values())


def test_c7_and_c9_freeze_the_daemon() -> None:
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "docs" / "build.md").read_text()
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| C")}
    limit = f"limp within {LIMITS.frozen_daemon_limp:g} s"
    for step in ("C7", "C9"):
        assert "kill -STOP" in rows[step] and "kill -CONT" in rows[step], step
        # Fable R3 R3-PW-5: the watchdog itself is 0.100 s, so "within 0.1 s" failed a robot that works
        assert limit in rows[step] and "limp within 0.1 s" not in rows[step], step


def test_the_frozen_daemon_limit_passes_a_working_watchdog_and_fails_a_wrong_one() -> None:
    """What the video shows: the watchdog runs from the last frame, sent up to a control period before the freeze; a
    limp arm takes about 35 ms to move a visible degree; the prompt appears up to one display frame (17 ms) late,
    which shortens the reading."""
    period, visible, display = 0.004, 0.035, 0.017
    earliest = LIMITS.actuator_watchdog - period + visible - display
    latest = LIMITS.actuator_watchdog + visible
    assert LIMITS.actuator_watchdog < earliest < latest < LIMITS.frozen_daemon_limp
    assert LIMITS.frozen_daemon_limp < 2 * LIMITS.actuator_watchdog, "a watchdog twice as long must fail the check"
