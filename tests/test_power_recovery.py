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
    monitor = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0, overcurrent=40.0)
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


def _reports_with_one_lost(query_after: float | None) -> tuple[FakeBoard, pb.Monitor, list[str]]:
    """Six seconds of control periods against a board that reports every 2 s, loses the report due at 4 s, and
    answers a status query 20 ms after it is asked. Returns the faults the supervisor's battery rule raised."""
    from lowlevel.hardware import BatteryReading
    from lowlevel.safety import LIMITS, Supervisor

    board, clock = FakeBoard(), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.PACK, clock.now, LIMITS.battery_timeout, query_after=query_after, overcurrent=40.0)
    supervisor = Supervisor(joints=())  # the battery rules alone
    faults, answer_at = [], None
    for period in range(round(6.5 / 0.004)):
        clock.time = now = period * 0.004
        if period % 500 == 0 and period != 1000:  # 0 s, 2 s, (4 s lost), 6 s
            board.report(46.0)
        asked = len(board.of_type(pb.Type.QUERY))
        report = monitor.poll()
        if len(board.of_type(pb.Type.QUERY)) > asked:
            answer_at = now + 0.02
        if answer_at is not None and now >= answer_at:
            board.report(46.0)
            answer_at = None
        battery = None if report is None else BatteryReading(report.status.battery_voltage, report.time)
        fault = supervisor.reset(now, {}, None, False, False, battery)
        if fault is not None:
            faults.append(fault)
    return board, monitor, faults


def test_a_board_that_skips_one_report_is_asked_once_and_the_robot_is_not_damped():
    """Fable R4 R4-SW-10: the board was asked only once the silence had already tripped the battery rule."""
    from lowlevel.safety import LIMITS

    assert 2.0 < LIMITS.battery_query_after < LIMITS.battery_timeout
    board, monitor, faults = _reports_with_one_lost(LIMITS.battery_query_after)
    assert len(board.of_type(pb.Type.QUERY)) == 1, "one query for the one lost report"
    assert faults == [], "the query's answer arrived before the battery rule's silence"
    assert monitor.restarts == 0, "a board that answers inside the silence is not set up again"
    _, _, faults = _reports_with_one_lost(None)  # asked only at the trip, as before
    assert faults and "no battery reading for" in faults[0]


def test_the_robots_monitor_asks_before_the_battery_rule_trips(monkeypatch):
    from lowlevel import real
    from lowlevel.safety import LIMITS

    built = {}

    class Recording(pb.Monitor):
        def __init__(self, *args, **kwargs) -> None:
            built.update(silence=args[3], **kwargs)

    monkeypatch.setattr(real, "SocketCanBus", lambda channel: FakeBoard())
    monkeypatch.setattr(real, "claim_actuators", lambda: 0)
    monkeypatch.setattr(real, "release_actuators", lambda fd: None)
    monkeypatch.setattr(real.powerboard, "read_status", lambda *a: None)
    monkeypatch.setattr(
        real.powerboard,
        "configure",
        lambda *a, **k: (
            built.update(configured=k)
            or pb.Setup(
                full_charge=50.4,
                stored=50.4,
                overcurrent=k["overcurrent"],
                overcurrent_stored=k["overcurrent"],
                input_volts=48.0,
            )
        ),
    )
    monkeypatch.setattr(real.powerboard, "Monitor", Recording)
    monkeypatch.setattr(real, "SerialReader", lambda port, clock: None)
    monkeypatch.setattr(real, "ServoBus", lambda port, mounts: None)
    real.RealHardware(real.RealConfig(lower="stand"))
    assert built["silence"] == LIMITS.battery_timeout and built["query_after"] == LIMITS.battery_query_after
    # R4-PW-6: the branch overcurrent trip is written from the body, at start and again after a board restart
    assert built["configured"] == {"overcurrent": LIMITS.branch_overcurrent_stand, "channel": "can4"}
    assert built["overcurrent"] == LIMITS.branch_overcurrent_stand
    assert built["channel"] == "can4"


def test_the_branch_overcurrent_trip_is_set_from_the_body_and_sent_with_every_setup():
    """R4-PW-6: the board ships at 80 A over 14 AWG trunks and XT30 plugs; nothing wrote parameter 0x8001."""
    from lowlevel.safety import LIMITS
    from spec.robot import LEGS, STAND, WHEELS

    assert (LIMITS.branch_overcurrent_stand, LIMITS.branch_overcurrent_legs) == (20.0, 40.0)
    assert pb.overcurrent_setting(STAND) == 20.0 and pb.overcurrent_setting(LEGS) == 40.0
    assert pb.overcurrent_setting(WHEELS) == 40.0, "no measurement of its own: the legs' figure"

    def trips(frames) -> list[float]:
        return [
            struct.unpack_from("<f", f.data, 4)[0]
            for f in frames
            if f.can_id >> 24 == pb.Type.WRITE_PARAM and struct.unpack_from("<H", f.data)[0] == pb.Param.OVERCURRENT
        ]

    board, clock = FakeBoard(), Clock()

    def sleep(seconds: float) -> None:
        clock.time += seconds

    pb.configure(board, pb.PowerSource.PACK, clock.now, sleep, overcurrent=40.0)
    assert trips(board.sent) == [40.0]
    monitor = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0, overcurrent=40.0)
    del board.sent[:]
    clock.time += 5.0  # silent past the limit: the board restarted and holds 80 A again
    board.report(48.0)
    monitor.poll()
    assert trips(board.sent) == [40.0], "a restarted board is back at its 80 A default until this goes out"
    for outside in (9.9, 80.1):
        with pytest.raises(ValueError, match="10 to 80 A"):
            pb.configure(FakeBoard(), pb.PowerSource.PACK, clock.now, sleep, overcurrent=outside)
    with pytest.raises(TypeError):
        pb.configure(FakeBoard(), pb.PowerSource.PACK, clock.now, sleep)  # type: ignore[call-arg]


def test_a_restarted_board_on_a_full_pack_gets_the_pack_clamp_even_when_set_to_bench():
    board, clock = FakeBoard(), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.BENCH, clock.now, silence=3.0, overcurrent=20.0)
    clock.time = 5.0
    board.report(50.0)  # above the bench limit: blocked while confirming across BENCH_REGEN_WINDOW
    monitor.poll()
    assert board.full_charge_writes() == []
    assert monitor.setup_error is not None and "bench" in monitor.setup_error
    for step in (5.2, 5.4, 5.6, 5.8):
        clock.time = step
        board.report(50.0)
        monitor.poll()
    assert board.full_charge_writes() == [pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK])]
    assert monitor.setup_error is not None and "bench" in monitor.setup_error


def test_real_hardware_reports_the_boards_own_faults():
    from lowlevel import real

    board, clock = FakeBoard(), Clock()
    hardware = object.__new__(real.RealHardware)
    hardware._power = board
    hardware._board = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0, overcurrent=40.0)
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
