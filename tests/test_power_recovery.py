"""After a real branch cut, stand names the latched power board, not the CAN fault the cut causes, and a power board
that restarts is set up again (Fable R2 PWR-05)."""

from __future__ import annotations

import struct

import pytest

from lowlevel import powerboard as pb
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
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


@pytest.mark.slow
def test_after_a_real_cut_stand_names_the_latched_board_not_the_can_bus(rig):
    """The report's E1 sequence: on a real bus the cut also takes every acknowledgement away."""
    sim, daemon, robot = rig
    assert robot.stand().ok
    sim.estop = True
    sim.power_latched = True
    sim.buses[3].fail_sends = True  # unpowered actuators acknowledge nothing: the transmit queue fills
    daemon.step(50)
    status = daemon.call("status", {})
    assert status["safety"] == "damping" and status["loop_error"] is None
    pressed = daemon.call("stand", {})
    assert not pressed["ok"] and pressed["reason"].startswith("emergency stop pressed"), pressed
    sim.estop = False  # released, but the board holds the cut
    daemon.step(10)
    refused = daemon.call("stand", {})
    assert not refused["ok"] and refused["reason"].startswith("motor power is off"), refused
    assert "power-clear" in refused["reason"], "the refusal carries the recovery instruction"
    assert "CAN bus 3" in refused["reason"] and "follows from it" in refused["reason"], refused
    sim.power_latched = False  # power-clear: the actuators answer again
    sim.buses[3].fail_sends = False
    daemon.step(10)
    assert robot.stand().ok


def test_status_carries_the_power_board_report(rig):
    _, daemon, _ = rig
    assert daemon.call("status", {})["power_board"] == {
        "faults": [],
        "restarts": 0,
        "setup_error": None,
        "key_cycle_owed": None,
    }


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time


class FakeBoard:
    """A power board bus: reports queue until read, sent frames are kept."""

    def __init__(self) -> None:
        self.sent: list[pb.Frame] = []
        self.pending: list[pb.Frame] = []

    def report(self, volts: float, motor_power: bool = True, faults: tuple[str, ...] = ()) -> None:
        self.pending.append(pb.status_frame(pb.Status(volts, volts, 1.0, 30.0, motor_power, faults)))

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)

    def receive(self) -> list[pb.Frame]:
        frames, self.pending = self.pending, []
        return frames

    def close(self) -> None:
        pass

    def of_type(self, kind: pb.Type) -> list[pb.Frame]:
        return [f for f in self.sent if f.can_id >> 24 == kind]

    def full_charge_writes(self) -> list[float]:
        return [
            struct.unpack("<f", f.data[4:8])[0] for f in self.of_type(pb.Type.WRITE_PARAM) if f.data[:2] == b"\x03\x80"
        ]


def test_a_board_that_comes_back_after_a_silence_is_set_up_again():
    board, clock = FakeBoard(), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0)
    for step in range(1, 6):  # reports every second: nothing to send
        clock.time = float(step)
        board.report(46.0)
        assert monitor.poll().status.battery_voltage == pytest.approx(46.0)
    assert board.sent == []
    clock.time = 8.5  # 3.5 s silent: the board may have restarted with auto-report off
    monitor.poll()
    assert len(board.of_type(pb.Type.QUERY)) == 1, "a silent board is asked for its status"
    clock.time = 8.7
    monitor.poll()
    assert len(board.of_type(pb.Type.QUERY)) == 1, "queries are spaced, not sent every tick"
    clock.time = 9.0
    board.report(46.0)
    assert monitor.poll().time == 9.0
    assert board.full_charge_writes() == [pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK])]
    assert len(board.of_type(pb.Type.AUTO_REPORT)) == 1, "auto-report is switched back on"
    assert monitor.restarts == 1 and monitor.setup_error is None
    clock.time = 10.0
    board.report(46.0)
    monitor.poll()
    assert monitor.restarts == 1, "a report on time sends nothing"


def test_a_restarted_board_on_a_full_pack_gets_the_pack_clamp_even_when_set_to_bench():
    board, clock = FakeBoard(), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.BENCH, clock.now, silence=3.0)
    clock.time = 5.0
    board.report(50.0)  # above the bench limit: a pack is fitted
    monitor.poll()
    assert board.full_charge_writes() == [pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK])]
    assert monitor.setup_error is not None and "bench" in monitor.setup_error


def test_real_hardware_reports_the_boards_own_faults():
    from lowlevel import real

    board, clock = FakeBoard(), Clock()
    hardware = object.__new__(real.RealHardware)
    hardware._power = board
    hardware._board = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0)
    clock.time = 0.5
    board.report(46.0, motor_power=False, faults=("board overtemperature", "branch overcurrent"))
    battery = hardware.battery()
    assert battery is not None and battery.volts == pytest.approx(46.0) and battery.time == 0.5
    power = hardware.motor_power()
    assert power is not None and power.on is False
    assert hardware.board_report() == {
        "faults": ["board overtemperature", "branch overcurrent"],
        "restarts": 0,
        "setup_error": None,
        "key_cycle_owed": None,
    }
