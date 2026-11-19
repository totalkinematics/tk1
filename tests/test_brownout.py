"""After a real cut, a brown-out fault from the cut itself does not need a daemon restart, whichever way the firmware
behaves; any other fault still blocks the stand (Fable R2 R2-4)."""

from __future__ import annotations

import dataclasses

import pytest

from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND

pytestmark = pytest.mark.slow


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def _cut(sim, daemon) -> None:
    sim.estop = True
    sim.power_latched = True
    daemon.step(50)


def _clear(sim, daemon) -> None:
    sim.estop = False
    sim.power_latched = False
    daemon.step(10)


def test_fw2_a_stale_undervoltage_bit_and_silent_reset_firmware(rig):
    """The last frames before the cut carried the undervoltage bit, and actuators in reset answer nothing until ENABLE."""
    sim, daemon, robot = rig
    assert robot.stand().ok
    for node in sim.actuators.values():
        node.answers_in_reset = False
    _cut(sim, daemon)
    states = daemon.loop.robot._io.states
    for name, state in list(states.items()):
        states[name] = dataclasses.replace(state, faults=("undervoltage",))
    _clear(sim, daemon)
    outcome = robot.stand()
    assert outcome.ok, outcome.detail
    assert all(node.mode == rs.Mode.RUN for node in sim.actuators.values())


def test_fw4_an_undervoltage_bit_that_survives_the_power_cycle(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut(sim, daemon)
    for node in sim.actuators.values():
        node.faults.add("undervoltage")
    _clear(sim, daemon)
    outcome = robot.stand()
    assert outcome.ok, outcome.detail
    assert all(not node.faults and node.mode == rs.Mode.RUN for node in sim.actuators.values())


def test_undervoltage_beside_another_fault_is_not_cleared(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut(sim, daemon)
    node = next(iter(sim.actuators.values()))
    node.faults.update({"undervoltage", "overtemperature"})
    _clear(sim, daemon)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "fault" in refused["reason"], refused
    assert node.faults == {"undervoltage", "overtemperature"} and node.mode == rs.Mode.RESET


def test_undervoltage_is_not_cleared_while_motor_power_is_off(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut(sim, daemon)
    node = next(iter(sim.actuators.values()))
    node.faults.add("undervoltage")
    sim.estop = False  # the stop is released but the board still latches the cut
    daemon.step(10)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "motor power is off" in refused["reason"], refused
    assert node.faults == {"undervoltage"}
