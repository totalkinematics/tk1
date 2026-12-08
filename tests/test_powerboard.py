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


@pytest.mark.parametrize("order", ["<H", ">H"])
def test_the_status_voltages_are_read_in_the_one_order_the_constant_names(order: str, monkeypatch) -> None:
    """R4-PW-3: the parser tried both orders and kept whichever gave 15 to 70 V. Every voltage the bench supply makes
    reads right in both, and on a pack a high-first board read 38.6 V as 41 to 69 V."""
    assert pb.VOLTS_ORDER == "<H", "low byte first until C2 records otherwise (docs/build.md)"
    monkeypatch.setattr(pb, "VOLTS_ORDER", order)
    other = ">H" if order == "<H" else "<H"

    def frame(byte_order: str, battery: int, motor: int) -> pb.Frame:
        return pb.Frame((3 << 24) | 0xFD, struct.pack(byte_order + "H", battery, motor) + bytes(4))

    right = pb.parse_status(frame(order, 4440, 4430))
    assert (right.battery_voltage, right.motor_voltage) == pytest.approx((44.4, 44.3))
    wrong = pb.parse_status(frame(other, 4800, 4800))
    assert wrong.battery_voltage == pytest.approx(491.7), "48.0 V in the other order is read as sent, not guessed at"
    assert wrong.motor_voltage == pytest.approx(491.7)
    # the band the guess got wrong: 38.6 V sent high byte first passed the old range test as 41 to 69 V
    assert pb.parse_status(frame(order, 3860, 3860)).battery_voltage == pytest.approx(38.6)
    status = pb.Status(46.85, 46.7, 12.34, 38.0, True, ())
    assert pb.status_frame(status).data[:2] == struct.pack(order, 4685), "the simulated board sends the same order"
    assert pb.parse_status(pb.status_frame(status)) == status


def test_a_voltage_no_supply_makes_points_at_the_byte_order() -> None:
    """With the constant wrong, C1's power-setup would refuse the bench setting with advice about a fitted pack."""
    full_charge, refused = pb.discharge_setting(pb.PowerSource.BENCH, 491.7)
    assert full_charge == pb.FULL_CHARGE[pb.PowerSource.PACK]
    assert "lowlevel.powerboard.VOLTS_ORDER" in refused and "power-raw" in refused and "a pack is fitted" not in refused
    assert "a pack is fitted" in pb.discharge_setting(pb.PowerSource.BENCH, 50.4)[1]
    assert "VOLTS_ORDER" in pb.discharge_setting(pb.PowerSource.BENCH, 12.98)[1], "46.13 V, bytes swapped"


def test_other_frames_are_not_status() -> None:
    assert pb.parse_status(pb.query_status()) is None


@pytest.mark.parametrize(
    "raw_float",
    [
        b"\xff\xff\xff\xff",  # erased flash -> NaN
        struct.pack("<f", float("nan")),
        struct.pack("<f", float("inf")),
        struct.pack("<f", float("-inf")),
    ],
)
@pytest.mark.parametrize("param", [pb.Param.DISCHARGE_VOLTAGE, pb.Param.OVERCURRENT, pb.Param.REPORT_INTERVAL])
def test_parse_param_rejects_non_finite_float_readbacks(param: pb.Param, raw_float: bytes) -> None:
    """R9 NEON-2: erased flash (0xFFFFFFFF -> NaN) or ±inf CAN float replies must be rejected."""
    frame = pb.Frame((pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD, struct.pack("<H2x", param) + raw_float)
    assert pb.parse_param(frame, param) is None


def test_parse_param_rejects_request_echo_and_out_of_range_values() -> None:
    """R13 OPUS-R12-2: outgoing READ_PARAM request frames echoed by another local SocketCAN socket
    (e.g. power-read-clamp beside the daemon) must NEVER decode as 0.0 V / 0 A / 0 board replies,
    and out-of-range register values must be rejected as None."""
    # 1) Every outgoing read_param(p) request frame must be rejected as None
    for param in pb.Param:
        assert pb.parse_param(pb.read_param(param), param) is None, f"echo of read_param({param.name}) was accepted"
        # Even if another local process puts a host_id in bits 15..8 while still targeting POWER_ID in bits 7..0
        req_with_host = pb.Frame((pb.Type.READ_PARAM << 24) | (0xFD << 8) | pb.POWER_ID, pb.read_param(param).data)
        assert pb.parse_param(req_with_host, param) is None

    # 2) Valid board-to-host replies (target != POWER_ID) parse cleanly for all parameters including REMOTE_CONTROL=0
    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.DISCHARGE_VOLTAGE, 48.0)), pb.Param.DISCHARGE_VOLTAGE) == pytest.approx(48.0)
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.OVERCURRENT, 20.0)), pb.Param.OVERCURRENT) == pytest.approx(20.0)
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.REPORT_INTERVAL, 0.005)), pb.Param.REPORT_INTERVAL) == pytest.approx(0.005)
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xI", pb.Param.REMOTE_CONTROL, 0)), pb.Param.REMOTE_CONTROL) == 0
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xI", pb.Param.REMOTE_CONTROL, 1)), pb.Param.REMOTE_CONTROL) == 1
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xI", pb.Param.POWER_ID, pb.POWER_ID)), pb.Param.POWER_ID) == pb.POWER_ID

    # 3) Impossible/out-of-range register values are rejected even with a board reply CAN ID
    for bad_v in (0.0, -1.0, pb.VOLTS_RANGE[0] - 0.1, pb.VOLTS_RANGE[1] + 0.1):
        assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.DISCHARGE_VOLTAGE, bad_v)), pb.Param.DISCHARGE_VOLTAGE) is None
    for bad_a in (0.0, -5.0, pb.OVERCURRENT_RANGE[0] - 0.1, pb.OVERCURRENT_RANGE[1] + 0.1):
        assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.OVERCURRENT, bad_a)), pb.Param.OVERCURRENT) is None
    for bad_dt in (0.0, -0.01):
        assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xf", pb.Param.REPORT_INTERVAL, bad_dt)), pb.Param.REPORT_INTERVAL) is None
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xI", pb.Param.REMOTE_CONTROL, 2)), pb.Param.REMOTE_CONTROL) is None
    assert pb.parse_param(pb.Frame(reply_id, struct.pack("<H2xI", pb.Param.POWER_ID, 0)), pb.Param.POWER_ID) is None

    # 4) read_setting() with a request echo queued ahead of the real reply returns the real value
    class EchoBus:
        def __init__(self, param: pb.Param, value: float | int) -> None:
            self.param, self.value = param, value
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 == pb.Type.READ_PARAM:
                # Queue a local-socket echo of the outgoing request AHEAD of the real board reply
                self.rx.append(pb.read_param(self.param))
                fmt = "<H2xf" if self.param in pb.FLOAT_PARAMS else "<H2xI"
                self.rx.append(pb.Frame(reply_id, struct.pack(fmt, self.param, self.value)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    t = [0.0]
    for param, expected in (
        (pb.Param.DISCHARGE_VOLTAGE, 48.0),
        (pb.Param.OVERCURRENT, 20.0),
        (pb.Param.REMOTE_CONTROL, 1),
        (pb.Param.REMOTE_CONTROL, 0),
    ):
        bus = EchoBus(param, expected)
        got = pb.read_setting(bus, param, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s))
        assert got == pytest.approx(expected) if isinstance(expected, float) else got == expected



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
    assert pb.configure(board, pb.PowerSource.PACK, board.now, board.sleep, overcurrent=20.0).full_charge == pytest.approx(50.4)
    assert board.full_charge_written() == pytest.approx(50.4)


def test_the_bench_supply_gets_a_clamp_under_its_lowest_overvoltage_trip() -> None:
    board = Board(48.0)
    full_charge = pb.configure(board, pb.PowerSource.BENCH, board.now, board.sleep, overcurrent=20.0).full_charge
    assert board.full_charge_written() == pytest.approx(full_charge)
    assert full_charge + pb.DUMP_START < pb.SUPPLY_LOWEST_TRIP, "a braking arm would latch the supply off"


@pytest.mark.parametrize("input_volts", [50.4, 49.5, None])
def test_bench_is_refused_when_a_pack_may_be_fitted(input_volts: float | None) -> None:
    board = Board(input_volts)
    with pytest.raises(pb.PowerSetupRefused):
        pb.configure(board, pb.PowerSource.BENCH, board.now, board.sleep, overcurrent=20.0)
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
