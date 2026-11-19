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
