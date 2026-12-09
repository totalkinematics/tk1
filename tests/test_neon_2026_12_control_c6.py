"""Neon review 2026-12-02, C6: a fresh or reopened IMU bridge reader read an open dump-resistor cutoff as cool.

The reader counts LIMITS.resistor_hot_packets open packets in a row before it calls the resistor hot, so one sample of
noise cannot damp the robot. But a reader that has just opened the port has no count behind it: with cutoff 1 open on
every packet, `resistor_hot()` said False for the first 45 ms, and `sysid.bench.bridge_released` (power-clear,
power-vmbus on, power-restart with no daemon) returned True on its first poll and switched motor power on into a hot
resistor. The same window opened in the daemon after `_reopen()`. Until a packet with the cutoff closed has arrived
since the port opened, an open packet now reads hot at once; the firmware starts the flag hot and clears it after
three closed samples, so a cool bridge reads cool within 15 ms of boot."""

from __future__ import annotations

import time

import pytest

from lowlevel import imu, powerboard
from lowlevel.safety import LIMITS
from sysid import bench
from tests.test_resistor_hot import _reader_after

UPRIGHT = (1.0, 0.0, 0.0, 0.0)
STILL = (0.0, 0.0, 0.0)


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


def test_a_fresh_reader_reads_an_open_cutoff_as_hot_on_its_first_packet(monkeypatch) -> None:
    assert _reader_after(monkeypatch, "h").resistor_hot(), "no closed packet yet: nothing says it is cool"
    assert _reader_after(monkeypatch, "hhh").resistor_hot()


def test_after_one_closed_packet_the_count_filters_noise_again(monkeypatch) -> None:
    assert not _reader_after(monkeypatch, "c" + "h").resistor_hot(), "one open sample after a closed one is noise"
    assert not _reader_after(monkeypatch, "hhc" + "h" * (LIMITS.resistor_hot_packets - 1)).resistor_hot()
    assert _reader_after(monkeypatch, "c" + "h" * LIMITS.resistor_hot_packets).resistor_hot()
    assert not _reader_after(monkeypatch, "hhc").resistor_hot(), "the bridge's boot flag clears to cool"


def test_power_clear_from_the_bridge_refuses_an_open_cutoff_from_the_first_packet(monkeypatch) -> None:
    clock = Clock()
    with pytest.raises(powerboard.ResistorHot):
        bench.bridge_released(_reader_after(monkeypatch, "h"), clock.now, clock.sleep)
    clock = Clock()
    assert bench.bridge_released(_reader_after(monkeypatch, "hhc"), clock.now, clock.sleep), "a cool bridge clears"


class Port:
    """A serial port whose reads take items from one list shared by every instance, so a reopen continues it: bytes are
    returned, an exception is raised."""

    feed: list = []

    def __init__(self, port, baud, timeout, **kwargs) -> None:
        self.timeout = timeout

    @property
    def in_waiting(self) -> int:
        return 0

    def read(self, size: int) -> bytes:
        if not Port.feed:
            time.sleep(self.timeout)
            return b""
        item = Port.feed.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        pass


def _packet(sequence: int, hot: bool) -> bytes:
    return imu.encode(imu.Packet(sequence, False, True, UPRIGHT, STILL, resistor_hot=hot))


def _drain() -> None:
    deadline = time.monotonic() + 3.0
    while Port.feed and time.monotonic() < deadline:
        time.sleep(0.001)
    time.sleep(0.05)


def test_a_reopened_port_reads_an_open_cutoff_as_hot_until_a_closed_packet(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(serial, "Serial", Port)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    monkeypatch.setattr(Port, "feed", [_packet(0, False), _packet(1, True), _packet(2, True), _packet(3, True)])
    reader = imu.SerialReader("/dev/tk1-imu-fake", lambda: 50.0)
    try:
        _drain()
        assert not reader.resistor_hot(), "three open packets after a closed one: still counting"
        Port.feed.extend([OSError("unplugged"), _packet(4, True)])
        _drain()
        assert reader.report()["imu_reopens"] == 1
        assert reader.resistor_hot(), "after a reopen nothing says the cutoff closed: an open packet is hot"
    finally:
        reader.close()
