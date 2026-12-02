"""Neon review 2026-12-02, M5: how a stand wakes the actuators, and the legs' targets and lean.

(1) A watchdog read-back lost at start was never asked for again: the joint was enabled and answering, so `reenable`
skipped it, and every later stand refused for want of it until the daemon restarted.
(2) A brownout cleared at stand left the joint's last report holding "undervoltage" until its next frame arrived, so a
reply slower than the pacing failed the stand by that fault instead of answering WAKING.
(3) The pacing `reenable` sleeps through runs under the daemon's lock, and the next period counted that wait as missed
periods: two stands in a second could set loop_overloaded and refuse walking.
(4) After a bus refused a frame, `reenable` kept sending to it for every later joint.
(5) `Legs.begin_walking` kept the last walk's targets, which a first non-finite action rides out on; `Legs.stand` read a
NaN gravity as -pi/2 of lean, full torque into the ankle stops, and leaned on the IMU in the hoist, where tilt is
ignored.
"""

from __future__ import annotations

import math

import pytest

from lowlevel.bus import BusError
from lowlevel.client import SteppingLink
from lowlevel.control import LEG_JOINTS, Legs
from lowlevel.daemon import Daemon
from lowlevel.hardware import ImuSample
from lowlevel.safety import LIMITS, WAKING
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import LEGS, STAND

NAN = math.nan


@pytest.fixture
def stand_rig():
    sim = SimRobot(body=STAND, floating=False)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def _cut_and_clear(sim, daemon, faults=()) -> None:
    sim.estop = True
    sim.power_latched = True
    daemon.step(50)
    for node in sim.actuators.values():
        node.faults.update(faults)
    sim.estop = False
    sim.power_latched = False
    daemon.step(10)


def test_a_watchdog_reply_lost_at_start_is_asked_for_again_at_the_next_stand(stand_rig) -> None:
    sim, daemon, robot = stand_rig
    assert robot.stand().ok
    name = STAND.joints[0].name
    daemon.loop.robot._io.watchdogs.pop(name)  # its READ_PARAM reply was lost on the bus
    daemon.call("stop", {})
    daemon.step(5)
    outcome = robot.stand()
    assert outcome.ok, outcome.detail
    assert daemon.loop.robot._io.watchdogs[name] == pytest.approx(LIMITS.actuator_watchdog)


def test_a_cleared_brownout_reads_waking_until_the_actuators_reply(stand_rig) -> None:
    sim, daemon, robot = stand_rig
    assert robot.stand().ok
    _cut_and_clear(sim, daemon, {"undervoltage"})
    nodes = list(sim.actuators.values())
    handles = [node.handle for node in nodes]
    for node, handle in zip(nodes, handles, strict=True):  # frames reach the drives; their replies are still on the way
        node.handle = lambda frame, handle=handle: (handle(frame), [])[1]
    reply = daemon.call("stand", {})
    assert not reply["ok"] and reply["reason"].startswith(WAKING), reply
    for node, handle in zip(nodes, handles, strict=True):
        node.handle = handle
    outcome = robot.stand()
    assert outcome.ok, outcome.detail


def test_a_stand_that_wakes_the_legs_counts_no_missed_periods() -> None:
    sim = SimRobot(body=LEGS, floating=False)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        _cut_and_clear(sim, daemon)
        missed = daemon.loop.missed_periods
        pace = sim.pace

        def takes_time(until: float) -> None:  # on the robot the wake's pacing takes real time; the simulator's none
            while sim.now() < until - 1e-9:
                sim.step()

        sim.pace = takes_time
        reply = daemon.call("stand", {})
        sim.pace = pace
        daemon.step(3)
        assert reply["ok"] or reply["reason"].startswith(WAKING), reply
        assert daemon.loop.missed_periods == missed, "the wake's own pacing is not a loop that fell behind"
        assert "no command" not in daemon.loop.robot.supervisor.reason
    finally:
        daemon.stop()


def test_reenable_stops_sending_to_a_bus_once_it_refuses(stand_rig) -> None:
    sim, daemon, robot = stand_rig
    assert robot.stand().ok
    _cut_and_clear(sim, daemon)
    io = daemon.loop.robot._io
    bus_index = STAND.joints[0].can_bus
    bus = sim.buses[bus_index]
    tries = []

    def refuse(frame):
        tries.append(frame)
        raise BusError("No buffer space available")

    bus.send = refuse
    io.reenable(LIMITS.actuator_watchdog, LIMITS.feedback_timeout)
    assert bus_index in io.bus_faults
    assert len(tries) == 1, f"{len(tries)} frames offered to a bus that had refused"


def test_a_new_walk_starts_from_the_default_targets_not_the_last_walks() -> None:
    legs = Legs(policy=object())
    joint = LEG_JOINTS[0]
    legs._targets[joint.name] = joint.default + 0.9
    assert legs.begin_walking() is None
    assert legs._targets == {j.name: j.default for j in LEG_JOINTS}


def test_a_nan_gravity_reading_is_no_lean() -> None:
    legs = Legs(policy=None)
    level = legs.stand(1.0, {}, (0.0, 0.0, -1.0))
    for gravity in ((NAN, 0.0, -1.0), (math.inf, 0.0, -1.0)):
        assert legs.stand(1.0, {}, gravity) == level


def test_the_hoisted_legs_do_not_lean_on_the_imu() -> None:
    sim = SimRobot(body=LEGS, floating=False)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert Robot(SteppingLink(daemon)).stand().ok
        loop = daemon.loop
        now = sim.now()
        level = loop._lower_commands(now)
        loop.robot.imu = ImuSample(now, (0.9659, 0.0, 0.2588, 0.0), (0.0, 0.0, 0.0))  # pitched 30 degrees
        assert loop._lower_commands(now) == level, "harness: tilt means nothing, so no lean"
    finally:
        daemon.stop()
