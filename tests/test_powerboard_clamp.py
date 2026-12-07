"""C1's discriminating clamp test and the board's restart byte (Fable R2 BP2-05, PWR-01)."""

from __future__ import annotations

import struct

import pytest

from lowlevel import powerboard as pb


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class Board:
    """A power board on a bus: answers status queries and parameter reads, keeps every frame sent to it."""

    def __init__(self, input_volts: float, stores_writes: bool = True) -> None:
        self.input_volts, self.stores_writes = input_volts, stores_writes
        self.sent: list[pb.Frame] = []
        self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 20.0}
        self.pending: list[pb.Frame] = []

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)
        kind = frame.can_id >> 24
        if kind == pb.Type.QUERY:
            status = pb.Status(self.input_volts, self.input_volts, 0.2, 30.0, True, ())
            self.pending.append(pb.status_frame(status))
        elif kind == pb.Type.WRITE_PARAM and self.stores_writes:
            index = struct.unpack_from("<H", frame.data)[0]
            self.params[index] = struct.unpack_from("<f", frame.data, 4)[0]
        elif kind == pb.Type.READ_PARAM:
            index = struct.unpack_from("<H", frame.data)[0]
            reply = struct.pack("<H2xf", index, self.params[index])
            self.pending.append(pb.Frame((pb.Type.READ_PARAM << 24) | pb.POWER_ID, reply))

    def receive(self) -> list[pb.Frame]:
        frames, self.pending = self.pending, []
        return frames

    def writes(self) -> list[pb.Frame]:
        return [f for f in self.sent if f.can_id >> 24 == pb.Type.WRITE_PARAM]


def test_the_clamp_test_writes_its_value_and_reads_it_back():
    board, clock = Board(input_volts=48.0), Clock()
    result = pb.clamp_test(board, clock.now, clock.sleep)
    assert result.written == pb.CLAMP_TEST_FULL_CHARGE
    assert result.read_back == pytest.approx(pb.CLAMP_TEST_FULL_CHARGE)
    assert result.took


def test_a_write_the_board_ignored_shows_in_the_read_back():
    board, clock = Board(input_volts=48.0, stores_writes=False), Clock()
    result = pb.clamp_test(board, clock.now, clock.sleep)
    assert result.read_back == pytest.approx(50.4)
    assert not result.took, "the old value came back: the write did not take, or takes only after a power cycle"


def test_the_clamp_test_refuses_with_a_pack_fitted_and_writes_nothing():
    """At 45 V the dump would start at 51 V, inside a full pack's regen range: a bench-only test."""
    board, clock = Board(input_volts=50.2), Clock()
    with pytest.raises(pb.PowerSetupRefused, match="bench"):
        pb.clamp_test(board, clock.now, clock.sleep)
    assert board.writes() == []


def test_the_clamp_test_refuses_without_a_status_and_writes_nothing():
    class Silent(Board):
        def send(self, frame: pb.Frame) -> None:
            self.sent.append(frame)

    board, clock = Silent(input_volts=48.0), Clock()
    with pytest.raises(pb.PowerSetupRefused):
        pb.clamp_test(board, clock.now, clock.sleep)
    assert board.writes() == []


def test_no_read_reply_reads_as_unknown():
    class Mute(Board):
        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 != pb.Type.READ_PARAM:
                super().send(frame)

    board, clock = Mute(input_volts=48.0), Clock()
    assert pb.read_discharge_voltage(board, clock.now, clock.sleep) is None


def test_the_restart_byte_is_the_control_frames_fourth():
    assert pb.control(motor_power=True, restart=True).data[3] == pb.ON
    assert pb.control(motor_power=True).data[3] == pb.OFF


# Fable R3 R3-SW-11, R3-PW-10: the clamp is read before it is written, so a changed setting is reported


def test_configure_reads_the_clamp_before_it_writes_and_reports_a_change():
    board, clock = Board(input_volts=48.0), Clock()  # holds the pack setting, 50.4 V, from the last pack session
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    kinds = [(f.can_id >> 24, struct.unpack_from("<H", f.data)[0]) for f in board.sent]
    read = kinds.index((pb.Type.READ_PARAM, pb.Param.DISCHARGE_VOLTAGE))
    assert read < kinds.index((pb.Type.WRITE_PARAM, pb.Param.DISCHARGE_VOLTAGE))
    assert setup.stored == pytest.approx(50.4) and setup.full_charge == pytest.approx(48.0)
    assert "pull the XT90-S key for 5 s" in setup.key_cycle_owed


def test_an_unchanged_clamp_or_an_unanswered_read_owes_no_key_cycle():
    board, clock = Board(input_volts=50.2), Clock()
    assert pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=20.0).key_cycle_owed is None

    class Mute(Board):
        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 != pb.Type.READ_PARAM:
                super().send(frame)

    board = Mute(input_volts=48.0)
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    assert setup.stored is None and setup.key_cycle_owed is None, "no reply is unknown, not changed"


def test_configure_reads_the_overcurrent_trip_before_it_writes_and_reports_a_change():
    """R4-PW-6: read back at start, as the clamp is. A factory board holds 80 A."""
    board, clock = Board(input_volts=50.2), Clock()
    board.params[pb.Param.OVERCURRENT] = 80.0
    setup = pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=40.0)
    kinds = [(f.can_id >> 24, struct.unpack_from("<H", f.data)[0]) for f in board.sent]
    assert kinds.index((pb.Type.READ_PARAM, pb.Param.OVERCURRENT)) < kinds.index((pb.Type.WRITE_PARAM, pb.Param.OVERCURRENT))
    assert setup.overcurrent_stored == pytest.approx(80.0) and setup.overcurrent == 40.0
    assert board.params[pb.Param.OVERCURRENT] == pytest.approx(40.0)
    assert "branch overcurrent trip was 80 A and 40 A was written" in setup.key_cycle_owed
    assert "pull the XT90-S key for 5 s" in setup.key_cycle_owed
    again = pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=40.0)
    assert again.overcurrent_stored == pytest.approx(40.0) and again.key_cycle_owed is None


def test_c1s_overcurrent_test_writes_the_lowest_trip_and_reads_it_back():
    board, clock = Board(input_volts=48.0), Clock()
    board.params[pb.Param.OVERCURRENT] = 80.0
    result = pb.overcurrent_test(board, clock.now, clock.sleep)
    assert result.written == pb.OVERCURRENT_TEST == 10.0 and result.took
    ignored = Board(input_volts=48.0, stores_writes=False)
    ignored.params[pb.Param.OVERCURRENT] = 80.0
    result = pb.overcurrent_test(ignored, clock.now, clock.sleep)
    assert result.read_back == pytest.approx(80.0) and not result.took


def test_the_monitor_reports_a_clamp_a_restarted_board_lost():
    board, clock = Board(input_volts=48.0), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.BENCH, clock.now, silence=3.0, overcurrent=20.0)
    assert monitor.key_cycle_owed is None
    clock.time = 5.0  # silent since start: the board restarted and holds its default again
    board.send(pb.query_status())
    monitor.poll()  # the report arrives; the read and the setup go out, nothing is waited for
    assert monitor.restarts == 1 and monitor.key_cycle_owed is None
    clock.time = 5.004
    monitor.poll()  # the reply to the read
    assert "pull the XT90-S key for 5 s" in monitor.key_cycle_owed
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)


def test_power_read_clamp_only_reads():
    from sysid import bench

    args = bench.build_parser().parse_args(["power-read-clamp", "--channel", "can4"])
    assert args.action == "power-read-clamp"
    assert "power-read-clamp" not in bench.CLAIMS, "it writes nothing, so it runs beside the daemon"


def test_disabling_clamp_key_cycle_keeps_trip_cycle_owed_in_setup_and_monitor(monkeypatch):
    """R5 OPUS-1: C1 outcomes (a)/(b) prove 0x8003 acts at once, not 0x8001; deleting only the clamp
    half (CLAMP_NEEDS_KEY_CYCLE = False) must keep trip_cycle_owed active in both Setup and Monitor."""
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
    board, clock = Board(input_volts=48.0), Clock()
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    board.params[pb.Param.OVERCURRENT] = 80.0
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    assert setup.clamp_cycle_owed is None
    assert setup.trip_cycle_owed is not None and "80 A and 20 A was written" in setup.trip_cycle_owed
    assert setup.key_cycle_owed == setup.trip_cycle_owed

    # Monitor restart re-setup: clamp changed (50.4 -> 48.0) is silenced, trip changed (80 -> 20) still warns
    board2, clock2 = Board(input_volts=48.0), Clock()
    board2.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    board2.params[pb.Param.OVERCURRENT] = 80.0
    monitor = pb.Monitor(board2, pb.PowerSource.BENCH, clock2.now, silence=3.0, overcurrent=20.0)
    clock2.time = 5.0
    board2.send(pb.query_status())
    monitor.poll()
    clock2.time = 5.004
    monitor.poll()
    assert monitor.key_cycle_owed is not None
    assert "branch overcurrent trip was 80 A and 20 A was written" in monitor.key_cycle_owed
    assert "full-charge setting" not in monitor.key_cycle_owed

    # Docstring accuracy checks (R5 OPUS-1 & OPUS-8)
    assert "retention" in (pb.overcurrent_test.__doc__ or "").lower()
    pb_src = (pb.__file__ and open(pb.__file__).read()) or ""
    assert "54.2 V" not in pb_src and "54.0 V" in pb_src

