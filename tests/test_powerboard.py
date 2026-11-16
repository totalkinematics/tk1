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
