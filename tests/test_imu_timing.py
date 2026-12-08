"""The IMU reaches the control loop one packet at a time, each stamped when it was sent (Fable R1 S7).

The reader blocked in read(256) under a 20 ms timeout. At 6.8 kB/s that returns every 20 ms with about four packets,
all stamped with the read's arrival time, so the loop saw orientation in 20 ms batches whose true age the stamp hid;
training saw 0 to 8 ms. It now reads what is waiting under a 2 ms timeout, stamps the newest packet of a read on
arrival and each earlier one a bridge period before the packet after it."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from lowlevel import imu

FIRMWARE = Path(__file__).resolve().parents[1] / "lowlevel" / "firmware" / "imu_bridge" / "imu_bridge.ino"
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
STILL = (0.0, 0.0, 0.0)
PERIOD = 0.005
STREAMED = 120
"""Packets the fake bridge sends: 0.6 s, short of the u8 sequence wrap."""


def _packet(sequence: int) -> imu.Packet:
    return imu.Packet(sequence & 0xFF, False, True, UPRIGHT, STILL)


class Stream:
    """A bridge sending one packet every PERIOD from the moment the port opens, behind pyserial's read rule: read(n)
    returns once n bytes are waiting or the timeout has passed, with what is waiting."""

    opened: list[Stream] = []

    def __init__(self, port, baud, timeout, **kwargs) -> None:
        self.timeout = timeout
        self.start = time.monotonic()
        self.data = b"".join(imu.encode(_packet(k)) for k in range(STREAMED))
        self.read_to = 0
        type(self).opened.append(self)

    def _arrived(self) -> int:
        return min(STREAMED, int((time.monotonic() - self.start) / PERIOD) + 1) * imu.PACKET_SIZE

    @property
    def in_waiting(self) -> int:
        return self._arrived() - self.read_to

    def read(self, size: int) -> bytes:
        deadline = time.monotonic() + self.timeout
        while self.in_waiting < size and time.monotonic() < deadline:
            time.sleep(0.0002)
        end = min(self.read_to + size, self._arrived())
        chunk, self.read_to = self.data[self.read_to : end], end
        return chunk

    def close(self) -> None:
        pass


def test_a_streaming_bridge_reaches_the_loop_within_one_period(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(Stream, "opened", [])
    monkeypatch.setattr(serial, "Serial", Stream)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    taken: list[tuple[float, float, int]] = []
    try:
        deadline = time.monotonic() + (STREAMED - 10) * PERIOD
        while time.monotonic() < deadline:
            got = reader.take()
            if got is not None:
                taken.append((time.monotonic(), got[0], got[1].sequence))
            time.sleep(0.0005)
        report = reader.report()
    finally:
        reader.close()
    (port,) = Stream.opened
    assert len(taken) >= 0.8 * (STREAMED - 10), f"only {len(taken)} of about {STREAMED - 10} packets reached the loop"
    delays = sorted(seen - (port.start + sequence * PERIOD) for seen, _, sequence in taken)
    late = delays[int(0.9 * len(delays))]
    assert late < PERIOD, f"the slowest tenth of packets took {late * 1000:.1f} ms or more to reach the loop"
    stamps = [stamp for _, stamp, _ in taken]
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:], strict=False)), "distinct, increasing stamps"
    assert port.timeout == imu.SERIAL_TIMEOUT == 0.002
    # a clean stream: no gaps, drops or reopens (packets in pieces, bad CRCs and gaps are tested below)
    assert report["imu_gaps"] == 0 and report["imu_crc_drops"] == 0 and report["imu_reopens"] == 0, report
    # under a second of streaming, so the 1 s rate window holds every packet read so far
    delivered = port.read_to // imu.PACKET_SIZE
    assert report["imu_hz"] == pytest.approx(delivered / imu.RATE_WINDOW, abs=5.0), (report, delivered)


class Burst:
    """A bridge whose four packets sat in the USB buffer and arrive in one read, then nothing."""

    def __init__(self, port, baud, timeout, **kwargs) -> None:
        self.timeout = timeout
        self.waiting = b"".join(imu.encode(_packet(k)) for k in range(4))

    @property
    def in_waiting(self) -> int:
        return len(self.waiting)

    def read(self, size: int) -> bytes:
        if not self.waiting:
            time.sleep(self.timeout)
            return b""
        chunk, self.waiting = self.waiting[:size], self.waiting[size:]
        return chunk

    def close(self) -> None:
        pass


def test_a_burst_is_stamped_back_from_its_arrival_by_the_bridge_period(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(serial, "Serial", Burst)
    reader = imu.SerialReader("/dev/tk1-imu-fake", lambda: 50.0)
    got: list[tuple[float, imu.Packet]] = []
    try:
        deadline = time.monotonic() + 2.0
        while not got and time.monotonic() < deadline:
            got = reader.take_all()
            time.sleep(0.001)
        assert reader.take() is None, "take_all handed them on"
        report = reader.report()
    finally:
        reader.close()
    assert imu.PACKET_PERIOD == PERIOD
    assert [packet.sequence for _, packet in got] == [0, 1, 2, 3]
    assert [stamp for stamp, _ in got] == pytest.approx([50.0 - 3 * PERIOD, 50.0 - 2 * PERIOD, 50.0 - PERIOD, 50.0])
    assert report == {"imu_hz": 4.0, "imu_gaps": 0, "imu_crc_drops": 0, "imu_reopens": 0, "imu_arrival_gap_max_ms": 0.0}


def test_the_reopened_port_keeps_the_short_timeout(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    timeouts: list[float] = []

    class Unplugged(Stream):
        def __init__(self, port, baud, timeout, **kwargs) -> None:
            super().__init__(port, baud, timeout, **kwargs)
            timeouts.append(timeout)
            self.broken = len(timeouts) == 1

        def read(self, size: int) -> bytes:
            if self.broken:
                raise serial.SerialException("device disconnected")
            return super().read(size)

        @property
        def in_waiting(self) -> int:  # an unplugged port raises here too (GE-DRI-6)
            if self.broken:
                raise serial.SerialException("device disconnected")
            return super().in_waiting

    monkeypatch.setattr(Stream, "opened", [])
    monkeypatch.setattr(serial, "Serial", Unplugged)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        deadline = time.monotonic() + 2.0
        while not reader.alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert reader.alive() and reader.reopens >= 1
    finally:
        reader.close()
    assert len(timeouts) >= 2 and set(timeouts) == {imu.SERIAL_TIMEOUT}


def test_the_period_is_the_one_the_firmware_sends_at() -> None:
    (report_us,) = re.findall(r"const uint32_t REPORT_US = (\d+);", FIRMWARE.read_text())
    assert imu.PACKET_PERIOD == pytest.approx(int(report_us) / 1e6)


class Scripted:
    """A port whose reads return given bytes, each at a given clock time, then nothing."""

    now = [0.0]
    script: list[tuple[float, bytes]] = []

    def __init__(self, port, baud, timeout, **kwargs) -> None:
        self.timeout = timeout
        self.left = list(type(self).script)

    @property
    def in_waiting(self) -> int:
        return len(self.left[0][1]) if self.left else 0

    def read(self, size: int) -> bytes:
        if not self.left:
            time.sleep(self.timeout)
            return b""
        at, data = self.left.pop(0)
        type(self).now[0] = at
        return data

    def close(self) -> None:
        pass


def _run_script(monkeypatch, script: list[tuple[float, bytes]]) -> tuple[list[tuple[float, imu.Packet]], dict]:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(Scripted, "script", script)
    monkeypatch.setattr(Scripted, "now", [0.0])
    monkeypatch.setattr(serial, "Serial", Scripted)
    reader = imu.SerialReader("/dev/tk1-imu-fake", lambda: Scripted.now[0])
    try:
        deadline = time.monotonic() + 2.0
        while reader._serial.left and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(0.02)
        return reader.take_all(), reader.report()
    finally:
        reader.close()


def test_a_burst_right_after_a_read_is_never_stamped_before_it(monkeypatch) -> None:
    """GE-DRI-1: three packets arriving 2 ms after a read would be stamped back to 10 ms before their arrival, 8 ms
    before the packet already stamped. take_all feeds the C6 packet-interval log, which must not run backward."""
    first = imu.encode(_packet(0))
    burst = b"".join(imu.encode(_packet(k)) for k in (1, 2, 3))
    got, _ = _run_script(monkeypatch, [(50.0, first), (50.002, burst)])
    assert [packet.sequence for _, packet in got] == [0, 1, 2, 3]
    stamps = [stamp for stamp, _ in got]
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:], strict=False)), stamps
    assert stamps[0] == 50.0 and stamps[-1] == pytest.approx(50.002)


def test_the_counters_count_packets_that_arrive_in_pieces(monkeypatch) -> None:
    """GE-DRI-5: packets split across 7-byte reads, one with a broken CRC and two sequence numbers missing."""
    good = [imu.encode(_packet(k)) for k in (0, 1, 2, 3, 5)]
    bad = bytearray(good[3])
    bad[-1] ^= 0xFF  # packet 3 with a broken CRC
    stream = good[0] + good[1] + good[2] + bytes(bad) + good[4]
    pieces = [(50.0 + 0.0001 * i, stream[i : i + 7]) for i in range(0, len(stream), 7)]
    got, report = _run_script(monkeypatch, pieces)
    assert [packet.sequence for _, packet in got] == [0, 1, 2, 5]
    assert report["imu_crc_drops"] == 1 and report["imu_gaps"] == 2, report
