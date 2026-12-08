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
    """Stands in for pyserial: records writes, answers a READ with a position of 2048 and a WRITE with a status packet,
    as an STS3215 at its default response level does."""

    def __init__(self, *args, **kwargs) -> None:
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))

    def reset_input_buffer(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        last = self.writes[-1]
        body = bytes([last[2], 4, 0, 0x00, 0x08]) if last[4] == feetech.READ else bytes([last[2], 2, 0])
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


class _RegisterServos:
    """STS3215 servos on one bus, modelled by their register tables. Reads answer with the requested bytes from the
    asked servo, EEPROM (addresses below 40) takes writes only while unlocked, and `drop` loses chosen packets."""

    def __init__(self, *ids: int, drop=lambda data: False) -> None:
        self.servos: dict[int, bytearray] = {}
        for servo_id in ids:
            regs = bytearray(256)
            regs[feetech.ADDR_ID] = servo_id
            regs[16:18] = (1000).to_bytes(2, "little")
            regs[28:30] = (511).to_bytes(2, "little")
            regs[36] = 80
            regs[feetech.ADDR_LOCK] = 1
            regs[56:58] = (2048).to_bytes(2, "little")
            self.servos[servo_id] = regs
        self.drop = drop
        self.writes: list[bytes] = []
        self._reply = b""

    def write(self, data: bytes) -> None:
        data = bytes(data)
        self.writes.append(data)
        self._reply = b""
        if self.drop(data):
            return
        servo, instruction, address = data[2], data[4], data[5]
        regs = self.servos.get(servo)
        if regs is None:
            return
        if instruction == feetech.READ:
            length = data[6]
            body = bytes([servo, length + 2, 0]) + bytes(regs[address : address + length])
            self._reply = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        elif instruction == feetech.WRITE:
            values = data[6:-1]
            body = bytes([servo, 2, 0])
            self._reply = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])  # every unicast write is answered
            if address < 40 and regs[feetech.ADDR_LOCK]:
                return
            regs[address : address + len(values)] = values
            if address == feetech.ADDR_ID:
                self.servos[values[0]] = self.servos.pop(servo)

    def reset_input_buffer(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        reply, self._reply = self._reply, b""
        return reply

    def close(self) -> None:
        pass

    def register(self, servo_id: int, address: int, size: int) -> int:
        return int.from_bytes(self.servos[servo_id][address : address + size], "little")


def _once(match):
    """A drop rule that loses only the first packet matching `match`."""
    dropped: list[bytes] = []

    def drop(data: bytes) -> bool:
        if not dropped and match(data):
            dropped.append(data)
            return True
        return False

    return drop


def _writes(address: int):
    return lambda data: data[4] == feetech.WRITE and data[5] == address


def test_a_lone_servo_gets_its_new_id_and_is_locked_again() -> None:
    port = _RegisterServos(1)
    assert feetech.find_servos(port) == [1]
    assert feetech.set_servo_id(port, 3, settle=0.0) == 1
    assert feetech.find_servos(port) == [3]
    assert port.register(3, feetech.ADDR_LOCK, 1) == 1


def test_setting_an_id_refuses_unless_exactly_one_servo_answers() -> None:
    with pytest.raises(ValueError, match="exactly one servo"):
        feetech.set_servo_id(_RegisterServos(1, 2), 3, settle=0.0)
    with pytest.raises(ValueError, match="exactly one servo"):
        feetech.set_servo_id(_RegisterServos(), 3, settle=0.0)
    with pytest.raises(ValueError, match="0 to 253"):
        feetech.set_servo_id(_RegisterServos(1), 254, settle=0.0)


def test_a_lost_id_write_or_relock_is_reported_and_the_servo_is_left_locked() -> None:
    port = _RegisterServos(1, drop=_writes(feetech.ADDR_ID))
    with pytest.raises(ValueError, match="did not take"):
        feetech.set_servo_id(port, 3, settle=0.0)
    assert feetech.find_servos(port) == [1] and port.register(1, feetech.ADDR_LOCK, 1) == 1
    relock = lambda data: _writes(feetech.ADDR_LOCK)(data) and data[6] == 1  # noqa: E731
    port = _RegisterServos(1, drop=relock)
    with pytest.raises(ValueError, match="did not relock"):
        feetech.set_servo_id(port, 3, settle=0.0)
    assert feetech.find_servos(port) == [3]


def test_a_reply_from_another_servo_is_ignored() -> None:
    body = bytes([7, 4, 0, 0x00, 0x08])
    reply = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
    assert feetech.parse_reply(reply, 2, 7) == b"\x00\x08"
    assert feetech.parse_reply(reply, 2, 3) is None


def test_gripper_limits_are_written_only_where_they_differ_and_read_back() -> None:
    port = _RegisterServos(3)
    assert feetech.ensure_gripper_limits(port, 3, settle=0.0) is None
    assert port.register(3, feetech.ADDR_MAX_TORQUE, 2) == 500
    assert port.register(3, feetech.ADDR_PROTECTION_CURRENT, 2) == 250
    assert port.register(3, feetech.ADDR_OVERLOAD_TORQUE, 1) == 25
    assert port.register(3, feetech.ADDR_LOCK, 1) == 1
    before = len(port.writes)
    assert feetech.ensure_gripper_limits(port, 3, settle=0.0) is None
    assert not [w for w in port.writes[before:] if w[4] == feetech.WRITE], "limits already right: no EEPROM wear"


def test_a_lost_limit_write_is_caught_and_a_lost_relock_is_retried() -> None:
    port = _RegisterServos(3, drop=_writes(feetech.ADDR_MAX_TORQUE))
    problem = feetech.ensure_gripper_limits(port, 3, settle=0.0)
    assert problem is not None and "address 16" in problem
    assert port.register(3, feetech.ADDR_LOCK, 1) == 1, "left locked even when a write failed"
    port = _RegisterServos(3, drop=_once(lambda d: _writes(feetech.ADDR_LOCK)(d) and d[6] == 1))
    assert feetech.ensure_gripper_limits(port, 3, settle=0.0) is None
    assert port.register(3, feetech.ADDR_LOCK, 1) == 1


@pytest.mark.parametrize("broken", [False, True])
def test_a_gripper_whose_limits_cannot_be_verified_stays_limp(monkeypatch, broken: bool) -> None:
    import sys
    import types

    lost = lambda d: broken and d[2] == 3 and _writes(feetech.ADDR_MAX_TORQUE)(d)  # noqa: E731
    port = _RegisterServos(1, 3, drop=lost)
    fake = types.ModuleType("serial")
    fake.Serial = lambda *args, **kwargs: port
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null",
        {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)},
        period=0.001,
        eeprom_settle=0.0,
    )
    bus.close()
    assert ("left_gripper" in bus.faults) is broken and "neck_pan" not in bus.faults
    assert port.register(3, feetech.ADDR_TORQUE_ENABLE, 1) == (0 if broken else 1)
    assert port.register(1, feetech.ADDR_TORQUE_ENABLE, 1) == 1, "the neck runs either way"
    assert port.register(1, feetech.ADDR_MAX_TORQUE, 2) == 1000, "the neck keeps full torque"


def _servo_bus(monkeypatch, port):
    import sys
    import types

    fake = types.ModuleType("serial")
    fake.Serial = lambda *args, **kwargs: port
    monkeypatch.setitem(sys.modules, "serial", fake)
    mounts = {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)}
    return feetech.ServoBus("/dev/null", mounts, period=0.001, eeprom_settle=0.0), mounts


def test_servo_angles_are_real_readings_from_the_start(monkeypatch) -> None:  # Fable R2 R2-3
    port = _RegisterServos(1, 3)
    port.servos[1][56:58] = (2500).to_bytes(2, "little")
    port.servos[3][56:58] = (1700).to_bytes(2, "little")
    bus, mounts = _servo_bus(monkeypatch, port)
    try:
        angles = bus.angles()
        assert angles["neck_pan"] == pytest.approx(mounts["neck_pan"].angle(2500), abs=1e-3)
        assert angles["left_gripper"] == pytest.approx(mounts["left_gripper"].angle(1700), abs=1e-3)
    finally:
        bus.close()


def test_a_servo_that_never_answers_has_no_angle(monkeypatch) -> None:  # R2-3: never a guessed 0.0
    port = _RegisterServos(1, 3, drop=lambda d: d[2] == 1 and d[4] == feetech.READ)
    bus, _ = _servo_bus(monkeypatch, port)
    try:
        assert "neck_pan" not in bus.angles()
        assert "left_gripper" in bus.angles()
    finally:
        bus.close()


def test_a_reading_expires_when_the_servo_goes_quiet(monkeypatch) -> None:  # R2-3
    import time

    silent = {"on": False}
    port = _RegisterServos(1, 3, drop=lambda d: silent["on"] and d[2] == 1 and d[4] == feetech.READ)
    bus, _ = _servo_bus(monkeypatch, port)
    try:
        assert "neck_pan" in bus.angles()
        silent["on"] = True
        time.sleep(feetech.READING_TTL + 0.15)
        assert "neck_pan" not in bus.angles()
        assert "left_gripper" in bus.angles(), "the other servo keeps reporting"
    finally:
        bus.close()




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


def test_a_servo_port_that_dies_names_every_servo_and_is_reopened(monkeypatch) -> None:
    """Fable R4 R4-SW-8: a serial error ended the servo thread in silence. Readings expired, no fault was reported and
    set_servos kept answering ok while nothing moved, until the daemon was restarted."""
    import sys
    import time
    import types

    opened: list[_FakeSerial] = []

    class Unplugged(_FakeSerial):
        """The adapter: its first port breaks when told to, as a pulled USB cable does; the next one opened works."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.broken = False
            opened.append(self)

        def write(self, data: bytes) -> None:
            if self.broken:
                raise OSError(5, "Input/output error")
            super().write(data)

    fake = types.ModuleType("serial")
    fake.Serial = Unplugged
    monkeypatch.setitem(sys.modules, "serial", fake)
    monkeypatch.setattr(feetech, "REOPEN_SECONDS", 0.2)
    mounts = {
        name: feetech.ServoMount(index)
        for index, name in enumerate(("neck_pan", "neck_tilt", "left_gripper", "right_gripper"), start=1)
    }
    bus = feetech.ServoBus("/dev/tk1-servos-fake", mounts, period=0.001, eeprom_settle=0.0)
    try:
        before = dict(bus.faults)  # this fake answers every read alike, so the grippers' limits never verify
        assert set(before) == {"left_gripper", "right_gripper"} and set(bus.angles()) == set(mounts)
        opened[0].broken = True
        deadline = time.monotonic() + 0.15
        while bus.faults == before and time.monotonic() < deadline:
            time.sleep(0.002)
        assert set(bus.faults) == set(mounts), "every servo is named while the port is gone"
        assert all(reason.startswith(feetech.BUS_DOWN) and "Input/output error" in reason for reason in bus.faults.values())
        deadline = time.monotonic() + 2.0
        while bus.faults != before and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bus.faults == before and len(opened) == 2, "the port was opened again and checked as at start"
        bus.set_angle("neck_pan", 0.3)
        time.sleep(0.05)
        assert any(w[5] == feetech.ADDR_GOAL_POSITION for w in opened[1].writes if w[4] == feetech.WRITE)
        assert set(bus.angles()) == set(mounts)
    finally:
        bus.close()


def test_opus_r5_2_servo_port_termios_error_on_hangup_sets_bus_down_and_reopens(monkeypatch) -> None:
    """OPUS-R5-2: On Linux, unplugging a USB-serial adapter hangs up the tty so `reset_input_buffer()` (termios.tcflush)
    raises `termios.error(5, 'Input/output error')`, which is NOT an OSError. ServoBus must catch it (and any
    unexpected exception), mark every mount BUS_DOWN so `rpc_set_servos` refuses, stay alive, and reopen once back."""
    import sys
    import termios
    import time
    import types

    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    opened: list[_FakeSerial] = []

    class HungUpOnFlush(_FakeSerial):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.mode: str = "ok"
            opened.append(self)

        def reset_input_buffer(self) -> None:
            if self.mode == "termios":
                raise termios.error(5, "Input/output error")
            if self.mode == "unexpected":
                raise RuntimeError("driver exploded")
            super().reset_input_buffer()

        def write(self, data: bytes) -> None:
            if self.mode != "ok":
                raise OSError(5, "Input/output error")
            super().write(data)

    fake = types.ModuleType("serial")
    fake.Serial = HungUpOnFlush
    monkeypatch.setitem(sys.modules, "serial", fake)
    monkeypatch.setattr(feetech, "REOPEN_SECONDS", 0.08)
    mounts = {
        name: feetech.ServoMount(index)
        for index, name in enumerate(("neck_pan", "neck_tilt", "left_gripper", "right_gripper"), start=1)
    }
    bus = feetech.ServoBus("/dev/tk1-servos-fake", mounts, period=0.001, eeprom_settle=0.0)
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    monkeypatch.setattr(sim, "servo_faults", lambda: dict(bus.faults), raising=False)
    try:
        before = dict(bus.faults)
        assert set(bus.angles()) == set(mounts)

        # 1. Linux USB-serial hangup raises termios.error(5) in reset_input_buffer()
        opened[0].mode = "termios"
        deadline = time.monotonic() + 0.15
        while bus.faults == before and time.monotonic() < deadline:
            time.sleep(0.002)
        assert bus._thread.is_alive(), "servo thread died silently on termios.error"
        assert set(bus.faults) == set(mounts), f"expected all mounts BUS_DOWN, got {bus.faults}"
        assert all(reason.startswith(feetech.BUS_DOWN) for reason in bus.faults.values()), bus.faults
        reply = daemon.rpc_set_servos({"neck_pan": 0.1})
        assert not reply["ok"] and feetech.BUS_DOWN in reply["reason"], reply

        # Adapter returns on second open -> recovers cleanly
        deadline = time.monotonic() + 1.5
        while (bus.faults != before or len(opened) < 2) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(opened) == 2 and bus.faults == before and bus._thread.is_alive()
        assert set(bus.angles()) == set(mounts)

        # 2. Last-resort unexpected exception also sets BUS_DOWN and recovers instead of killing thread silently
        opened[1].mode = "unexpected"
        deadline = time.monotonic() + 0.15
        while bus.faults == before and time.monotonic() < deadline:
            time.sleep(0.002)
        assert bus._thread.is_alive(), "servo thread died on unexpected exception"
        assert set(bus.faults) == set(mounts) and all(r.startswith(feetech.BUS_DOWN) for r in bus.faults.values())
        deadline = time.monotonic() + 1.5
        while (bus.faults != before or len(opened) < 3) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(opened) == 3 and bus.faults == before and bus._thread.is_alive()
    finally:
        bus.close()
        sim.close()
