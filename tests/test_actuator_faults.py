"""An actuator fault that only the fault frame (type 21) carries, such as overvoltage, reaches the supervisor and is
named, instead of reading as 'not enabled' and then 'waking' (Fable R2 PWR-10)."""

from __future__ import annotations

import struct

import pytest

from lowlevel import robstride as rs
from lowlevel.bus import Frame
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import HOST_CAN_ID, STAND


def test_a_fault_frame_is_read_as_the_manual_lays_it_out() -> None:
    # RS03 manual 4.1.8: type 0x15, motor id in bits 15..8, host in 7..0; bytes 0..3 faults, 4..7 warnings
    frame = Frame((0x15 << 24) | (13 << 8) | HOST_CAN_ID, struct.pack("<II", (1 << 3) | (1 << 1), 1))
    report = rs.parse_fault_frame(frame)
    assert report.motor_id == 13
    assert report.faults == ("driver chip fault", "overvoltage")
    assert report.warnings == ("overtemperature warning",)


def test_an_unnamed_fault_bit_still_counts_as_a_fault() -> None:
    frame = Frame((0x15 << 24) | (13 << 8) | HOST_CAN_ID, struct.pack("<II", 1 << 11, 0))
    assert rs.parse_fault_frame(frame).faults == ("fault bit 11",)


def test_fault_frames_round_trip() -> None:
    faults = ("overtemperature", "undervoltage", "overvoltage", "stall overload")
    report = rs.parse_fault_frame(rs.fault_frame(HOST_CAN_ID, 21, faults))
    assert report.motor_id == 21 and set(report.faults) == set(faults) and report.warnings == ()


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def test_an_overvoltage_fault_is_named_and_the_joint_stays_down(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    name, node = next(iter(sim.actuators.items()))
    code = next(j.code for j in sim.body.joints if j.name == name)
    node.faults.add("overvoltage")  # the bus rose past 60 V: the firmware drops to reset with this bit set
    node.mode = rs.Mode.RESET
    daemon.step(5)
    status = daemon.call("status", {})
    assert status["safety"] == "damping"
    assert "overvoltage" in status["fault"] and code in status["fault"], status["fault"]
    assert "overvoltage" in daemon.loop.robot.states[name].faults
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "overvoltage" in refused["reason"], refused
    assert "waking" not in refused["reason"], "a faulted joint is not reported as waking"
    assert node.mode == rs.Mode.RESET and "overvoltage" in node.faults, "the fault was not cleared behind the operator"


def test_a_joint_running_again_drops_the_fault_frame_faults(rig):
    sim, daemon, robot = rig
    assert robot.stand().ok
    name, node = next(iter(sim.actuators.items()))
    node.faults.add("driver chip fault")
    node.mode = rs.Mode.RESET
    daemon.step(5)
    assert "driver chip fault" in daemon.loop.robot.states[name].faults
    node._faults_sent = frozenset(node.faults)  # firmware that never sends an all-clear fault frame
    node.faults.clear()
    node.mode = rs.Mode.RUN
    daemon.step(5)
    assert daemon.loop.robot.states[name].faults == (), "run mode means the firmware holds no fault"
