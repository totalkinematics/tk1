"""Wire formats of the IMU bridge and the servo bus."""

from __future__ import annotations

import math

import pytest

from lowlevel import feetech, imu
from lowlevel.hardware import ImuSample


def test_imu_packet_round_trip_and_size() -> None:
    packet = imu.Packet(7, True, (0.5, 0.5, -0.5, 0.5), (0.1, -0.2, 0.3))
    raw = imu.encode(packet)
    assert len(raw) == imu.PACKET_SIZE == 34
    (decoded,) = imu.Parser().feed(raw)
    assert decoded.sequence == 7 and decoded.estop
    assert decoded.quaternion == pytest.approx(packet.quaternion)
    assert decoded.gyro == pytest.approx(packet.gyro)


def test_imu_parser_resynchronizes_and_drops_corrupt_packets() -> None:
    good = imu.encode(imu.Packet(1, False, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    corrupt = bytearray(good)
    corrupt[10] ^= 0xFF
    parser = imu.Parser()
    stream = b"\x00\xaa" + bytes(corrupt) + good[:11]
    assert parser.feed(stream) == []
    packets = parser.feed(good[11:] + good)
    assert [p.sequence for p in packets] == [1, 1] and parser.dropped == 1


def test_crc_matches_the_standard_check_value() -> None:
    assert imu.crc16(b"123456789") == 0x29B1


def test_gravity_points_down_when_upright_and_follows_a_roll() -> None:
    assert ImuSample(0.0, (1.0, 0.0, 0.0, 0.0), (0, 0, 0)).gravity == pytest.approx((0.0, 0.0, -1.0))
    rolled = ImuSample(0.0, (math.cos(0.25), math.sin(0.25), 0.0, 0.0), (0, 0, 0)).gravity
    assert rolled == pytest.approx((0.0, -math.sin(0.5), -math.cos(0.5)))


def test_imu_mount_correction_recovers_the_base_orientation() -> None:
    mount = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    assert imu.rotate(mount, mount) == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert imu.rotate_vector(mount, (1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0))


def test_feetech_goal_packet_layout() -> None:
    """FF FF, id, length, WRITE, address 42, position, time, speed, then the inverted byte sum.

    This pins the layout the driver emits. It has not been checked against a physical servo:
    commissioning step C4 does that.
    """
    assert feetech.goal_packet(1, 2048, 1000).hex() == "ffff0109032a00080000e803d5"


def test_feetech_reply_checksum_and_angle_mapping() -> None:
    body = bytes([1, 4, 0, 0x00, 0x08])
    reply = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
    assert feetech.parse_reply(reply, 2) == b"\x00\x08"
    assert feetech.parse_reply(reply[:-1] + b"\x00", 2) is None
    mount = feetech.ServoMount(3, direction=-1.0, zero_counts=2100)
    assert mount.counts(0.0) == 2100
    assert mount.angle(mount.counts(0.5)) == pytest.approx(0.5, abs=1e-3)
    assert mount.counts(0.5) < 2100
