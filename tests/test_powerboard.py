"""Power board frames: the request layouts from the manual, and status parsing that tolerates its ambiguities."""

from __future__ import annotations

import struct

import pytest

from lowlevel import powerboard as pb


def test_request_frames_follow_the_manual() -> None:
    frame = pb.control(motor_power=False)
    assert frame.can_id == (1 << 24) | 0xAA
    assert frame.data[:5] == bytes([0xA1, 0xA0, 0xA1, 0xA0, 0xA0])
    assert pb.query_status().can_id >> 24 == 2 and pb.query_branch_currents().data[0] == 0xCA


def test_discharge_voltage_is_written_as_a_little_endian_float() -> None:
    frame = pb.write_param(pb.Param.DISCHARGE_VOLTAGE, 50.4)
    assert frame.can_id >> 24 == 8
    assert frame.data[:2] == bytes([0x03, 0x80])
    assert struct.unpack("<f", frame.data[4:8])[0] == pytest.approx(50.4)
    assert pb.write_param(pb.Param.REMOTE_CONTROL, 1).data == bytes([0x04, 0x60, 0, 0, 1, 0, 0, 0])


def test_status_round_trip() -> None:
    status = pb.Status(46.85, 46.7, 12.34, 38.0, True, ("motor bus undervoltage",))
    parsed = pb.parse_status(pb.status_frame(status))
    assert parsed == status


def test_voltage_byte_order_is_detected_from_the_valid_range() -> None:
    little = pb.Frame((3 << 24) | 0xFD, struct.pack("<HH", 4440, 4430) + bytes(4))
    big = pb.Frame((3 << 24) | 0xFD, struct.pack(">HH", 4440, 4430) + bytes(4))
    assert pb.parse_status(little).battery_voltage == pytest.approx(44.4)
    assert pb.parse_status(big).battery_voltage == pytest.approx(44.4)


def test_other_frames_are_not_status() -> None:
    assert pb.parse_status(pb.query_status()) is None


class Board:
    """A power board that answers a status query with a fixed input voltage, or never answers."""

    def __init__(self, input_volts: float | None) -> None:
        self.input_volts = input_volts
        self.sent: list[pb.Frame] = []
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)

    def receive(self) -> list[pb.Frame]:
        if self.input_volts is None or not self.sent:
            return []
        return [pb.status_frame(pb.Status(self.input_volts, self.input_volts, 0.5, 30.0, False, ()))]

    def full_charge_written(self) -> float:
        writes = [f for f in self.sent if f.can_id >> 24 == pb.Type.WRITE_PARAM and f.data[:2] == b"\x03\x80"]
        assert len(writes) == 1
        return struct.unpack("<f", writes[0].data[4:8])[0]


def test_clearing_faults_asks_for_motor_power_and_reads_the_status_back() -> None:
    board = Board(48.0)
    status = pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: True)
    controls = [f for f in board.sent if f.can_id >> 24 == pb.Type.CONTROL]
    assert len(controls) == 1
    assert controls[0].data[1] == pb.ON, "motor power on"
    assert controls[0].data[4] == pb.ON, "clear faults"
    assert status is not None and status.battery_voltage == pytest.approx(48.0)


def test_clearing_faults_sends_nothing_while_a_stop_is_active() -> None:
    board = Board(48.0)
    with pytest.raises(pb.StopActive):
        pb.clear_faults(board, board.now, board.sleep, stops_released=lambda: False)
    assert board.sent == [], "no clear or motor-power frame may go out during a stop"


def test_the_stop_check_is_required() -> None:
    board = Board(48.0)
    with pytest.raises(TypeError):
        pb.clear_faults(board, board.now, board.sleep)  # type: ignore[call-arg]
    assert board.sent == []


def test_the_pack_gets_the_full_pack_clamp() -> None:
    board = Board(50.3)
    assert pb.configure(board, pb.PowerSource.PACK, board.now, board.sleep).full_charge == pytest.approx(50.4)
    assert board.full_charge_written() == pytest.approx(50.4)


def test_the_bench_supply_gets_a_clamp_under_its_lowest_overvoltage_trip() -> None:
    board = Board(48.0)
    full_charge = pb.configure(board, pb.PowerSource.BENCH, board.now, board.sleep).full_charge
    assert board.full_charge_written() == pytest.approx(full_charge)
    assert full_charge + pb.DUMP_START < pb.SUPPLY_LOWEST_TRIP, "a braking arm would latch the supply off"


@pytest.mark.parametrize("input_volts", [50.4, 49.5, None])
def test_bench_is_refused_when_a_pack_may_be_fitted(input_volts: float | None) -> None:
    board = Board(input_volts)
    with pytest.raises(pb.PowerSetupRefused):
        pb.configure(board, pb.PowerSource.BENCH, board.now, board.sleep)
    assert board.full_charge_written() == pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK]), (
        "the safe setting must be written even when refusing"
    )


def test_bench_never_accepts_an_input_that_would_hold_a_dump_on() -> None:
    """A dump stops only once the bus falls under the setting plus DUMP_STOP. Whatever holds the input keeps the
    bus there, so an input at or above that point keeps the resistor dumping until the pack is flat."""
    full_pack = 12 * 4.2
    assert pb.discharge_setting(pb.PowerSource.BENCH, full_pack)[1] is not None, (
        "a full 12S pack must be refused"
    )
    for tenths in range(400, 520):
        volts = tenths / 10
        full_charge, refused = pb.discharge_setting(pb.PowerSource.BENCH, volts)
        if refused is None:
            assert volts < full_charge + pb.DUMP_STOP, f"bench accepted at {volts} V: a dump would never stop"
