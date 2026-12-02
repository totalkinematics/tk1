"""Neon review 2026-12-02, M9 (tk1-imu-power-sysid #5, #6, #10): the power board's helpers.

read_status returned the oldest status queued, so a command that slept before reading (power-clear 0.5 s,
power-restart 2 s, about 400 auto-reports) printed the board as it was before the command. clear_faults asked the
stops before a status read that can take a second, so a stop pressed in that second still let the frame out.
power-vmbus on and power-restart switched motor power on without the flat-pack check. The monitor gave up setting a
restarted board up again after one failed send, and never read back the overcurrent trip. A short status frame
raised in the control loop."""

from __future__ import annotations

import struct

import pytest

from lowlevel import powerboard as pb
from lowlevel.bus import BusError
from sysid import bench

CHARGED, FLAT = 48.0, pb.PACK_LOW - 2.0


class Board:
    """A power board that answers a status query with its present state, after anything already queued, and keeps
    every frame it is sent."""

    def __init__(self, volts: float = CHARGED, motor_power: bool = False) -> None:
        self.volts, self.motor_power = volts, motor_power
        self.sent: list[pb.Frame] = []
        self.pending: list[pb.Frame] = []
        self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: pb.FULL_CHARGE[pb.PowerSource.PACK], pb.Param.OVERCURRENT: 40.0}
        self.time = 0.0
        self.refuse_sends = 0
        self.switch: tuple[float, bool] | None = None
        """When a power frame takes effect, and what it asks for: the board's branches switch after the frame."""

    def status(self) -> pb.Frame:
        return pb.status_frame(pb.Status(self.volts, self.volts, 0.5, 30.0, self.motor_power, ()))

    def send(self, frame: pb.Frame) -> None:
        if self.refuse_sends:
            self.refuse_sends -= 1
            raise BusError("can4: No buffer space available")
        self.sent.append(frame)
        kind = frame.can_id >> 24
        if kind == pb.Type.QUERY:
            self.pending.append(self.status())
        elif kind == pb.Type.CONTROL:
            self.switch = (self.time + 0.05, frame.data[1] == pb.ON)
        elif kind == pb.Type.READ_PARAM:
            index = struct.unpack_from("<H", frame.data)[0]
            self.pending.append(pb.Frame((pb.Type.READ_PARAM << 24) | pb.POWER_ID, struct.pack("<H2xf", index, self.params[index])))

    def receive(self) -> list[pb.Frame]:
        frames, self.pending = self.pending, []
        return frames

    def close(self) -> None:
        pass

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * 200))):  # auto-report at 200 Hz while the caller sleeps
            self.time += seconds / max(1, round(seconds * 200))
            if self.switch is not None and self.time >= self.switch[0]:
                self.motor_power, self.switch = self.switch[1], None
            self.pending.append(self.status())

    def controls(self) -> list[pb.Frame]:
        return [frame for frame in self.sent if frame.can_id >> 24 == pb.Type.CONTROL]


def test_a_status_read_answers_with_the_board_now_not_a_report_queued_before_it() -> None:
    board = Board(motor_power=False)
    board.sleep(0.5)  # a hundred reports of motor power off wait in the queue
    board.motor_power = True
    status = pb.read_status(board, board.now, board.sleep)
    assert status is not None and status.motor_power_on, "the oldest queued report came back"


def test_a_status_read_takes_the_newest_status_in_a_batch() -> None:
    class InFlight(Board):
        def send(self, frame: pb.Frame) -> None:  # an auto-report already on the wire arrives with the answer
            if frame.can_id >> 24 == pb.Type.QUERY:
                old, self.motor_power = self.motor_power, True
                self.pending.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.5, 30.0, old, ())))
            super().send(frame)

    board = InFlight(motor_power=False)
    status = pb.read_status(board, board.now, board.sleep)
    assert status is not None and status.motor_power_on


def test_power_clear_reads_what_the_clear_did() -> None:
    board = Board(motor_power=False)
    status = pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: True)
    assert status is not None and status.motor_power_on, "power-clear told the operator to pull the key for nothing"


def test_a_stop_pressed_during_the_status_read_sends_no_power_frame() -> None:
    board = Board()
    answers = iter([True, False])  # released when asked first, pressed while the board's status is read
    with pytest.raises(pb.StopActive):
        pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: next(answers))
    assert board.controls() == []


@pytest.mark.parametrize(
    "argv",
    [["power-vmbus", "--motor-power", "on"], ["power-restart"]],
    ids=["power-vmbus on", "power-restart"],
)
def test_every_command_that_switches_motor_power_on_refuses_a_flat_pack(monkeypatch, capsys, argv) -> None:
    board = Board(volts=FLAT)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: board)
    monkeypatch.setattr(bench, "stop_check", lambda imu, no_bridge: (lambda: True, lambda: None))
    monkeypatch.setattr(bench.time, "sleep", board.sleep)
    monkeypatch.setattr(bench.time, "monotonic", board.now)
    monkeypatch.setattr("sys.argv", ["bench", *argv, "--channel", "can4"])
    with pytest.raises(SystemExit, match="refused, nothing sent: the pack reads"):
        bench.main()
    assert board.controls() == []
    board.volts = CHARGED
    bench.main()
    assert len(board.controls()) == 1 and board.controls()[0].data[1] == pb.ON
    assert "motor_power_on=True" in capsys.readouterr().out


def test_every_command_that_switches_motor_power_on_asks_the_stops(monkeypatch) -> None:
    for argv in (["power-vmbus", "--motor-power", "on"], ["power-restart"], ["power-clear"]):
        board = Board()
        monkeypatch.setattr(bench, "claim_actuators", lambda: None)
        monkeypatch.setattr(bench, "SocketCanBus", lambda channel, board=board: board)
        monkeypatch.setattr(bench, "stop_check", lambda imu, no_bridge: (lambda: False, lambda: None))
        monkeypatch.setattr(bench.time, "sleep", board.sleep)
        monkeypatch.setattr(bench.time, "monotonic", board.now)
        monkeypatch.setattr("sys.argv", ["bench", *argv])
        with pytest.raises(SystemExit, match="refused, nothing sent"):
            bench.main()
        assert board.sent == [], argv


def test_a_restarted_board_whose_setup_could_not_be_sent_is_set_up_when_the_bus_takes_it() -> None:
    board = Board()
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0)
    board.time = 5.0  # silent since start: the board restarted at its defaults
    board.pending.append(board.status())
    board.refuse_sends = 1  # the setup's first frame finds the transmit queue full
    monitor.poll()
    assert monitor.restarts == 0 and "could not be sent" in monitor.setup_error
    for step in range(1, 9):  # reports every 0.25 s from now on: no new silence
        board.time = 5.0 + 0.25 * step
        board.pending.append(board.status())
        monitor.poll()
    assert monitor.restarts == 1 and monitor.setup_error is None, "a board left at its 80 A default"
    writes = [f for f in board.sent if f.can_id >> 24 == pb.Type.WRITE_PARAM]
    assert {struct.unpack_from("<H", f.data)[0] for f in writes} >= {pb.Param.DISCHARGE_VOLTAGE, pb.Param.OVERCURRENT}
    sends = len(board.sent)
    board.time += 1.5
    board.pending.append(board.status())
    monitor.poll()
    assert len(board.sent) == sends, "a board set up again is not set up once more"


def test_a_failed_setup_is_retried_once_a_second_not_every_period() -> None:
    board = Board()
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0)
    board.time = 5.0
    board.pending.append(board.status())
    board.refuse_sends = 1000
    attempts = 0
    for step in range(250):  # one second of control periods, each with a report
        board.time = 5.0 + step / 250
        board.pending.append(board.status())
        before = board.refuse_sends
        monitor.poll()
        attempts += before != board.refuse_sends
    assert attempts == 1


def test_the_monitor_reads_back_the_overcurrent_trip_a_restarted_board_held() -> None:
    board = Board()
    board.params[pb.Param.OVERCURRENT] = 80.0  # the factory trip, which a restart may have brought back
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0)
    board.time = 5.0
    board.pending.append(board.status())
    monitor.poll()
    assert monitor.restarts == 1
    board.time = 5.004
    monitor.poll()  # the replies to the reads
    assert monitor.key_cycle_owed is not None
    assert "branch overcurrent trip was 80 A and 40 A was written" in monitor.key_cycle_owed


def test_a_short_status_frame_is_not_a_status() -> None:
    short = pb.Frame((pb.Type.STATUS << 24) | pb.POWER_ID, b"\x10\x12")
    assert pb.parse_status(short) is None
    board = Board()
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0)
    board.pending.append(short)
    assert monitor.poll() is None, "the control loop's power read raised"
