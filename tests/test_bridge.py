"""A silent IMU bridge damps the robot and says so; it never latches a false wiring fault, and the reader survives a
serial error (review finding F5)."""

from __future__ import annotations

import time

import pytest

from lowlevel import imu
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


@pytest.mark.slow
def test_a_silent_bridge_damps_names_itself_and_latches_no_wiring_fault():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    try:
        assert robot.stand().ok
        sim.bridge_connected = False  # motor power stays on: nothing was pressed
        daemon.step(750)  # 3 s, past the 0.6 s stop-cut window
        status = daemon.call("status", {})
        assert status["safety"] == "damping"
        assert "IMU bridge silent" in status["fault"]
        assert status["wiring_fault"] is None
        refused = daemon.call("stand", {})
        assert not refused["ok"] and "IMU bridge silent" in refused["reason"]
        sim.bridge_connected = True
        daemon.step(10)
        assert robot.stand().ok, "no restart needed once the bridge talks again"
    finally:
        daemon.stop()


def test_the_reader_reopens_the_port_after_a_serial_error(monkeypatch):
    serial = pytest.importorskip("serial")

    class Flaky:
        opened = 0
        in_waiting = 0

        def __init__(self, port, baud, timeout, **kwargs):
            type(self).opened += 1
            self.broken = type(self).opened == 1
            self.sequence = 0

        def read(self, size):
            if self.broken:
                raise serial.SerialException("device disconnected")
            time.sleep(0.005)
            self.sequence += 1
            return imu.encode(imu.Packet(self.sequence & 0xFF, False, True, UPRIGHT, (0.0, 0.0, 0.0)))

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Flaky)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        deadline = time.monotonic() + 2.0
        while not reader.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reader.alive()
        assert reader.reopens >= 1
        assert not reader.estop()
    finally:
        reader.close()


# Fable R3 R3-SN-13: how the IMU is arriving, in status


def _slow_crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def test_the_fast_crc_is_the_same_crc():
    packet = imu.encode(imu.Packet(7, True, False, UPRIGHT, (0.1, -0.2, 0.3)))
    for body in (b"", b"123456789", bytes(range(256)), packet):
        assert imu.crc16(body) == _slow_crc16(body)
    assert imu.crc16(b"123456789") == 0x29B1, "CRC-16/CCITT-FALSE check value"


def _packet(sequence: int) -> imu.Packet:
    return imu.Packet(sequence & 0xFF, False, True, UPRIGHT, (0.0, 0.0, 0.0))


def test_link_stats_count_packets_gaps_and_rate_across_the_sequence_wrap():
    stats = imu.LinkStats()
    now = 0.0
    sequence = 251  # the first packet counts no gap, wherever the bridge's counter stands
    for batch in range(100):  # 2 s of four-packet batches every 20 ms
        packets = []
        for _ in range(4):
            if sequence % 10 != 0:  # every tenth packet is lost on the way
                packets.append(_packet(sequence))
            sequence += 1
        now = batch * 0.02
        stats.note(now, packets)
    assert stats.packets == 360
    # One missing sequence number per lost packet, through the wraps of the u8 counter. The fortieth loss is the last
    # packet of the run: no later packet has shown it yet.
    assert stats.gaps == 39
    assert stats.rate(now) == pytest.approx(180.0, abs=4.0)
    assert stats.rate(now + 5.0) == 0.0, "a silent link reads zero, not its last rate"
    stats.restart()  # the port was reopened: the bridge may have reset its counter
    stats.note(now + 5.0, [_packet(3)])
    assert stats.gaps == 39


def test_the_reader_reports_rate_gaps_crc_drops_and_reopens(monkeypatch):
    serial = pytest.importorskip("serial")

    class Lossy:
        in_waiting = 0

        def __init__(self, port, baud, timeout, **kwargs):
            self.sequence = 0

        def read(self, size):
            time.sleep(0.005)
            data = b""
            for _ in range(2):
                self.sequence += 1
                if self.sequence % 10 == 0:
                    continue  # lost
                packet = bytearray(imu.encode(_packet(self.sequence)))
                if self.sequence % 25 == 0:
                    packet[10] ^= 0xFF  # corrupted on the way: the CRC fails
                data += bytes(packet)
            return data

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Lossy)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        time.sleep(1.3)
        report = reader.report()
    finally:
        reader.close()
    assert set(report) == {"imu_hz", "imu_gaps", "imu_crc_drops", "imu_reopens", "imu_arrival_gap_max_ms"}
    assert 100.0 < report["imu_hz"] < 400.0
    assert report["imu_gaps"] > 10 and report["imu_crc_drops"] > 3 and report["imu_reopens"] == 0


def test_status_says_how_old_the_imu_sample_is():
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    assert 0.0 <= status["imu_age_ms"] <= 8.0
    for key in ("imu_hz", "imu_gaps", "imu_crc_drops", "imu_reopens", "imu_arrival_gap_max_ms"):
        assert key in status


def test_the_link_keeps_the_longest_gap_between_arrivals():
    """R4-SN-4: a 45 ms stall followed by its backlog left imu_hz at 200 and imu_gaps at 0; nothing showed it."""
    stats = imu.LinkStats()
    packet = lambda s: imu.Packet(s, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # noqa: E731
    for index in range(10):
        stats.note(0.005 * index, [packet(index)])
    assert stats.max_arrival_gap == pytest.approx(0.005)
    stats.note(0.045 + 0.045, [packet(10 + index) for index in range(9)])  # nine packets at once, none lost
    assert stats.gaps == 0 and stats.max_arrival_gap == pytest.approx(0.045)
    stats.note(0.095, [packet(19)])
    assert stats.max_arrival_gap == pytest.approx(0.045), "the longest since start, not the latest"
    stats.restart()  # the port was reopened a second later: counted in imu_reopens, not as an arrival gap
    stats.note(1.2, [packet(0)])
    assert stats.max_arrival_gap == pytest.approx(0.045)


# Fable R4 R4-SW-5: the two halves of GE-DRI-3 had no test that failed without them


def test_one_unplug_counts_one_reopen_however_many_attempts_it_took(monkeypatch):
    serial = pytest.importorskip("serial")

    class Replugged:
        """Unplugged after its first port opens; the next two attempts to open it fail; the fourth works."""

        opened = 0
        in_waiting = 0

        def __init__(self, port, baud, timeout, **kwargs):
            type(self).opened += 1
            if type(self).opened in (2, 3):
                raise serial.SerialException("could not open port: No such file or directory")
            self.broken = type(self).opened == 1
            self.sequence = 0

        def read(self, size):
            if self.broken:
                raise serial.SerialException("device disconnected")
            time.sleep(0.005)
            self.sequence += 1
            return imu.encode(_packet(self.sequence))

        def close(self):
            self.broken = True  # a closed port raises on the next read, as pyserial's does

    monkeypatch.setattr(serial, "Serial", Replugged)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        deadline = time.monotonic() + 2.0
        while not reader.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reader.alive() and Replugged.opened == 4
        assert reader.reopens == 1, "the counter is serial errors survived, not attempts made"
        assert reader.report()["imu_reopens"] == 1
    finally:
        reader.close()


def test_half_a_packet_left_from_before_an_unplug_does_not_cost_the_first_packet_after_it(monkeypatch):
    serial = pytest.importorskip("serial")

    class CutMidPacket:
        """The first port delivers half a packet and dies; the second delivers whole packets from sequence 10."""

        opened = 0
        in_waiting = 0

        def __init__(self, port, baud, timeout, **kwargs):
            type(self).opened += 1
            self.first = type(self).opened == 1
            self.reads = 0

        def read(self, size):
            self.reads += 1
            if self.first:
                if self.reads == 1:
                    return imu.encode(_packet(1))[: imu.PACKET_SIZE // 2]
                raise serial.SerialException("device disconnected")
            time.sleep(0.005)
            return imu.encode(_packet(9 + self.reads))

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", CutMidPacket)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        got: list[int] = []
        deadline = time.monotonic() + 2.0
        while len(got) < 3 and time.monotonic() < deadline:
            got += [packet.sequence for _, packet in reader.take_all()]
            time.sleep(0.005)
        report = reader.report()
    finally:
        reader.close()
    assert got[:3] == [10, 11, 12], "the first packet after the reopen parses"
    assert report["imu_crc_drops"] == 0 and report["imu_gaps"] == 0, report
    assert report["imu_reopens"] == 1


def test_deep_bus_a1_imu_unplug_over_1s_closed_port_and_termios_error(monkeypatch):
    """Deep W2 A1: pyserial 3.5's `in_waiting` calls `fcntl.ioctl(None, TIOCINQ)` on a closed port, raising TypeError
    (not OSError), and `tcflush`/`open` on a hung-up tty raise `termios.error`. An unplug lasting > REOPEN_SECONDS
    (multiple failed reopens) must NOT kill the IMU reader thread."""
    import termios

    serial = pytest.importorskip("serial")

    class PySerial35Unplug:
        """Models real pyserial 3.5: closed port sets is_open=False and raises TypeError from in_waiting."""

        opened = 0

        def __init__(self, port, baud, timeout, **kwargs):
            type(self).opened += 1
            attempt = type(self).opened
            if attempt == 2:
                raise termios.error(5, "Input/output error")
            if attempt == 3:
                raise serial.SerialException("could not open port: No such file or directory")
            self.is_open = True
            self.broken = attempt == 1
            self.sequence = 0

        @property
        def in_waiting(self):
            if not self.is_open:
                raise TypeError("argument must be an int, or have a fileno() method.")
            return 0

        def reset_input_buffer(self):
            if self.broken:
                raise termios.error(5, "Input/output error")

        def read(self, size):
            if self.broken:
                raise serial.SerialException("device disconnected")
            time.sleep(0.005)
            self.sequence += 1
            return imu.encode(_packet(self.sequence))

        def close(self):
            self.is_open = False

    # _flush must also swallow termios.error without crashing
    class _BadFlush:
        def reset_input_buffer(self):
            raise termios.error(5, "Input/output error")

    imu._flush(_BadFlush())

    monkeypatch.setattr(serial, "Serial", PySerial35Unplug)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        deadline = time.monotonic() + 2.0
        while not reader.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reader._thread.is_alive(), "IMU reader thread died on closed-port TypeError or termios.error"
        assert reader.alive() and PySerial35Unplug.opened == 4
        assert reader.reopens == 1
    finally:
        reader.close()
