"""The codec against the worked examples in the RobStride manual, and against itself."""

from __future__ import annotations

import math

import pytest

from lowlevel import robstride as rs
from lowlevel.bus import Frame
from spec.actuators import ACTUATORS, RS03


def test_read_param_matches_manual_example() -> None:
    """Manual 4.1.14: reading loc_kp from motor 0x7F as host 0xFD."""
    frame = rs.read_param(0xFD, 0x7F, rs.Param.LOC_KP)
    assert frame.can_id >> 24 == 0x11
    assert (frame.can_id >> 8) & 0xFFFF == 0x00FD
    assert frame.can_id & 0xFF == 0x7F
    assert frame.data == bytes.fromhex("1e70000000000000")


def test_param_reply_matches_manual_example() -> None:
    """Manual 4.1.14: the reply carries 30.0 as little-endian IEEE-754 in bytes 4..7."""
    reply = Frame((0x11 << 24) | (0x007F << 8) | 0xFD, bytes.fromhex("1e7000000000f041"))
    motor_id, param, value = rs.parse_param(reply)
    assert (motor_id, param) == (0x7F, rs.Param.LOC_KP)
    assert value == pytest.approx(30.0)


def test_a_failed_read_reply_raises_instead_of_reading_as_zero() -> None:
    """Review 2026-12-01, TKC-9. Manual 4.1.6: in a read reply, identifier bits 23..16 are 00 for a good read and 01
    for a failed one. A failed read of the watchdog read as 0 ms."""
    failed = Frame((0x11 << 24) | (0x017F << 8) | 0xFD, bytes.fromhex("2870000000000000"))
    with pytest.raises(rs.ReadFailed, match="actuator 127 answered that its read of parameter 0x7028 failed") as info:
        rs.parse_param(failed)
    assert (info.value.motor_id, info.value.index) == (0x7F, rs.Param.CAN_TIMEOUT)
    assert rs.parse_param(rs.read_param(0xFD, 0x7F, rs.Param.CAN_TIMEOUT))[1] == rs.Param.CAN_TIMEOUT, "a request"


def test_version_read_matches_the_manual() -> None:
    """RS02 and RS03 manuals, the version number read frame after 4.1.4: type 4, Byte0 0x00, Byte1 0xC4; the reply is
    type 2 with Byte0 0x00, Byte1 0xC4, Byte2 0x56 and the version in Bytes 3 to 6, high to low (TKP-3)."""
    frame = rs.version_request(0xFD, 0x0B)
    assert frame.can_id == (4 << 24) | (0xFD << 8) | 0x0B and frame.data[:2] == b"\x00\xc4"
    reply = Frame((2 << 24) | (0x0B << 8) | 0xFD, bytes.fromhex("00c4560002031a00"))
    assert rs.parse_version(reply) == (0x0B, bytes([0, 2, 3, 26]))
    assert rs.parse_version(rs.stop(0xFD, 0x0B)) is None


def test_write_run_mode_matches_manual_example() -> None:
    """Manual 3.3.5: 'AT 90 07 e8 0c 08 05 70 00 00 01 00 00 00' is type 18 from host 0xFD to motor 1."""
    frame = rs.write_param(0xFD, 0x01, rs.Param.RUN_MODE, 1)
    serial_id = int.from_bytes(bytes.fromhex("9007e80c"), "big")
    assert frame.can_id == serial_id >> 3
    assert frame.data == bytes.fromhex("0570000001000000")


def test_enable_and_stop_identifiers() -> None:
    assert rs.enable(0xFD, 0x0B).can_id == (3 << 24) | (0xFD << 8) | 0x0B
    stop = rs.stop(0xFD, 0x0B, clear_faults=True)
    assert stop.can_id == (4 << 24) | (0xFD << 8) | 0x0B and stop.data[0] == 1


@pytest.mark.parametrize("actuator", ACTUATORS.values(), ids=ACTUATORS.keys())
def test_control_round_trip_within_one_count(actuator) -> None:
    scaling = actuator.can
    command = rs.Command(
        position=0.7, velocity=-1.3, kp=0.4 * scaling.kp, kd=0.3 * scaling.kd, torque=0.5 * scaling.torque
    )
    decoded = rs.parse_control(rs.control(0x15, command, scaling), scaling)
    assert decoded.position == pytest.approx(command.position, abs=8 * math.pi / 65535)
    assert decoded.velocity == pytest.approx(command.velocity, abs=2 * scaling.velocity / 65535)
    assert decoded.kp == pytest.approx(command.kp, abs=scaling.kp / 65535)
    assert decoded.kd == pytest.approx(command.kd, abs=scaling.kd / 65535)
    assert decoded.torque == pytest.approx(command.torque, abs=2 * scaling.torque / 65535)


def test_control_clamps_to_the_wire_range() -> None:
    frame = rs.control(1, rs.Command(position=99.0, velocity=0.0, kp=1e9, kd=0.0, torque=-1e9), RS03.can)
    decoded = rs.parse_control(frame, RS03.can)
    assert decoded.position == pytest.approx(4 * math.pi)
    assert decoded.kp == pytest.approx(RS03.can.kp)
    assert decoded.torque == pytest.approx(-RS03.can.torque)


def test_feedback_round_trip_with_faults() -> None:
    state = rs.Feedback(0x16, 1.25, -3.0, 12.5, 41.3, rs.Mode.RUN, ("overtemperature", "uncalibrated"))
    decoded = rs.parse_feedback(rs.feedback(0xFD, state, RS03.can), RS03.can)
    assert decoded.motor_id == 0x16 and decoded.mode == rs.Mode.RUN
    assert decoded.faults == ("overtemperature", "uncalibrated")
    assert decoded.position == pytest.approx(1.25, abs=1e-3)
    assert decoded.torque == pytest.approx(12.5, abs=2e-3)
    assert decoded.temperature == pytest.approx(41.3)


def test_feedback_frame_layout_matches_manual() -> None:
    """Manual 4.1.2: motor id in bits 8..15, faults in 16..21, mode in 22..23, host id in the low byte."""
    frame = rs.feedback(
        0xFD, rs.Feedback(0x21, 0.0, 0.0, 0.0, 25.0, rs.Mode.RUN, ("undervoltage",)), RS03.can
    )
    assert frame.can_id >> 24 == 2
    assert (frame.can_id >> 8) & 0xFF == 0x21
    assert (frame.can_id >> 16) & 0x3F == 0b000001
    assert (frame.can_id >> 22) & 0x3 == 2
    assert frame.can_id & 0xFF == 0xFD
    assert frame.data[6:8] == (250).to_bytes(2, "big")


def test_can_timeout_units() -> None:
    assert rs.can_timeout_ticks(1.0) == 20000
    frame = rs.write_param(0xFD, 0x0B, rs.Param.CAN_TIMEOUT, rs.can_timeout_ticks(0.05))
    assert int.from_bytes(frame.data[4:8], "little") == 1000


def test_deep_bus_m1_m6_m7_closed_socket_write_param_and_set_can_id_guards() -> None:
    """Deep W2 m1, m6, m7:
    - SocketCanBus.send/receive convert ValueError (closed socket fd -1) into BusError;
    - rs.write_param refuses non-finite floats, bools, and negative LIMIT_* values;
    - rs.set_can_id refuses host_id outside 0..255 or new_id outside 1..127."""
    import types

    import pytest

    from lowlevel.bus import BusError, Frame, SocketCanBus

    # m1: closed socket raises ValueError from select.select(-1) -> BusError
    bus = object.__new__(SocketCanBus)
    bus.channel = "can0"
    bus.error_frames = 0
    bus._can = types.SimpleNamespace(CanError=RuntimeError, Message=lambda **kw: kw)
    bus._bus = types.SimpleNamespace(
        send=lambda _msg: (_ for _ in ()).throw(ValueError("file descriptor cannot be a negative integer (-1)")),
        recv=lambda timeout=0.0: (_ for _ in ()).throw(ValueError("file descriptor cannot be a negative integer (-1)")),
    )
    with pytest.raises(BusError):
        bus.send(Frame(0x100, b"\x00"))
    with pytest.raises(BusError):
        bus.receive()

    # m6: write_param refuses NaN, inf, bool, and negative LIMIT_*
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            rs.write_param(0xFD, 11, rs.Param.LIMIT_TORQUE, bad)
    for limit_param in (rs.Param.LIMIT_TORQUE, rs.Param.LIMIT_SPD, rs.Param.LIMIT_CUR):
        with pytest.raises(ValueError):
            rs.write_param(0xFD, 11, limit_param, -0.1)

    # m7: set_can_id validates host_id and new_id bounds
    for host_id, new_id in ((0xFD, 0), (0xFD, 128), (0xFD, -1), (0x100, 11), (-1, 11)):
        with pytest.raises(ValueError):
            rs.set_can_id(host_id, 11, new_id)
    assert rs.split_identifier(rs.set_can_id(0xFD, 127, 11).can_id) == (rs.Type.SET_CAN_ID, (11 << 8) | 0xFD, 127)
