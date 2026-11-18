"""Wire formats of the IMU bridge and the servo bus."""

from __future__ import annotations

import math

import pytest

from lowlevel import feetech, imu
from lowlevel.hardware import ImuSample


def test_imu_packet_round_trip_and_size() -> None:
    packet = imu.Packet(7, True, False, (0.5, 0.5, -0.5, 0.5), (0.1, -0.2, 0.3))
    raw = imu.encode(packet)
    assert len(raw) == imu.PACKET_SIZE == 34
    (decoded,) = imu.Parser().feed(raw)
    assert decoded.sequence == 7 and decoded.estop and not decoded.rc_run
    assert decoded.quaternion == pytest.approx(packet.quaternion)
    assert decoded.gyro == pytest.approx(packet.gyro)


def test_imu_parser_resynchronizes_and_drops_corrupt_packets() -> None:
    good = imu.encode(imu.Packet(1, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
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
    commissioning step C5 does that.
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


class _FakeSerial:
    """Stands in for pyserial: records writes, answers every read with a position of 2048."""

    def __init__(self, *args, **kwargs) -> None:
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))

    def reset_input_buffer(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        last = self.writes[-1]
        body = bytes([last[2], 4, 0, 0x00, 0x08])
        return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])

    def close(self) -> None:
        pass


def test_servo_bus_writes_a_target_once_and_never_blocks_the_caller(monkeypatch) -> None:
    import sys
    import time
    import types

    fake = types.ModuleType("serial")
    fake.Serial = _FakeSerial
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null", {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)}, period=0.001
    )
    started = time.monotonic()
    for _ in range(500):
        bus.set_angle("neck_pan", 0.3)
    assert time.monotonic() - started < 0.05, "set_angle must only record the target"
    time.sleep(0.05)
    goals = [w for w in bus._serial.writes if w[4] == feetech.WRITE and w[5] == feetech.ADDR_GOAL_POSITION]
    bus.close()
    assert len(goals) == 1, "an unchanged target is written once"
    assert bus.angles()["neck_pan"] == pytest.approx(0.0, abs=1e-3)


class _OneServo:
    """A single STS3215 on the bus: answers position reads at its id and honours the EEPROM lock."""

    def __init__(self, servo_id: int) -> None:
        self.id, self.locked, self._reply = servo_id, True, b""

    def write(self, data: bytes) -> None:
        servo, instruction, address = data[2], data[4], data[5]
        self._reply = b""
        if servo != self.id:
            return
        if instruction == feetech.READ:
            body = bytes([self.id, 4, 0, 0x00, 0x08])
            self._reply = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        elif address == feetech.ADDR_LOCK:
            self.locked = bool(data[6])
        elif address == feetech.ADDR_ID and not self.locked:
            self.id = data[6]

    def reset_input_buffer(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        reply, self._reply = self._reply, b""
        return reply


def test_a_lone_servo_gets_its_new_id_and_is_locked_again() -> None:
    servo = _OneServo(1)
    assert feetech.find_servos(servo) == [1]
    assert feetech.set_servo_id(servo, 3, settle=0.0) == 1
    assert servo.id == 3 and servo.locked
    assert feetech.find_servos(servo) == [3]


def test_setting_an_id_refuses_unless_exactly_one_servo_answers() -> None:
    class Silent(_OneServo):
        def read(self, size: int) -> bytes:
            return b""

    with pytest.raises(ValueError, match="exactly one servo"):
        feetech.set_servo_id(Silent(1), 3, settle=0.0)
    with pytest.raises(ValueError, match="0 to 253"):
        feetech.set_servo_id(_OneServo(1), 254, settle=0.0)


def test_the_grippers_get_torque_and_current_limits_at_start(monkeypatch) -> None:
    import sys
    import types

    fake = types.ModuleType("serial")
    fake.Serial = _FakeSerial
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null", {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)}, period=0.001
    )
    bus.close()
    writes = [w for w in bus._serial.writes if w[4] == feetech.WRITE]

    def wrote(servo: int, address: int) -> list[bytes]:
        return [w[6:-1] for w in writes if w[2] == servo and w[5] == address]

    assert wrote(3, feetech.ADDR_MAX_TORQUE) == [bytes([0xF4, 0x01])], "500: half torque"
    assert wrote(3, feetech.ADDR_PROTECTION_CURRENT) == [bytes([0xFA, 0x00])], "250 counts"
    assert wrote(3, feetech.ADDR_OVERLOAD_TORQUE) == [bytes([25])]
    assert wrote(3, feetech.ADDR_LOCK) == [b"\x00", b"\x01"], "unlocked for the writes, then locked again"
    order = [w[5] for w in writes if w[2] == 3]
    assert order.index(feetech.ADDR_LOCK) < order.index(feetech.ADDR_MAX_TORQUE) < order.index(
        feetech.ADDR_TORQUE_ENABLE
    )
    assert wrote(1, feetech.ADDR_MAX_TORQUE) == [] and wrote(1, feetech.ADDR_LOCK) == [], "the neck keeps full torque"


def test_the_robot_counts_as_stopped_unless_the_transmitter_says_run() -> None:
    reader = imu.SerialReader.__new__(imu.SerialReader)
    import threading

    reader._lock = threading.Lock()
    reader._clock = lambda: 10.0
    reader._latest = None
    assert reader.estop(), "no bridge data yet"
    upright = ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    reader._latest = (9.95, imu.Packet(1, False, True, *upright))
    assert not reader.estop()
    reader._latest = (9.95, imu.Packet(1, False, False, *upright))
    assert reader.estop(), "transmitter off, unbound or out of range"
    reader._latest = (9.95, imu.Packet(1, True, True, *upright))
    assert reader.estop(), "button pressed"
    reader._latest = (9.5, imu.Packet(1, False, True, *upright))
    assert reader.estop(), "the bridge went quiet"
