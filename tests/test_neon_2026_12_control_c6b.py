"""Neon re-check 2026-12-02, tk1-control-1 F1, on C6's fix: a fresh port could still be handed packets the USB layer held
from before it opened, and one of those that said the cutoff was closed switched the reader to counting, so the next 9
open packets read cool and bridge_released switched motor power on at its first cool poll. A bridge silent past QUIET
and back (a reboot without a reopen) kept the old count. The reader now flushes the port at every open and starts its
guard again after a silence, and bridge_released wants the release to last RELEASE_HOLD."""

from __future__ import annotations

import time

import pytest

from lowlevel import imu, powerboard
from lowlevel.safety import LIMITS
from sysid import bench
from tests.test_neon_2026_12_control_c6 import Clock, Port, _drain, _packet


class StaleThenHot:
    """Both stops released; the cutoff reads closed for the first polls (packets from before the open), then open."""

    def __init__(self, stale_polls: int) -> None:
        self.polls = 0
        self.stale = stale_polls

    def estop(self) -> bool:
        return False

    def resistor_hot(self) -> bool:
        self.polls += 1
        return self.polls > self.stale


def test_a_cool_reading_that_does_not_last_does_not_release_motor_power() -> None:
    assert bench.RELEASE_HOLD > LIMITS.resistor_hot_packets * imu.PACKET_PERIOD
    for stale in (1, 3, 9):
        clock = Clock()
        with pytest.raises(powerboard.ResistorHot):
            bench.bridge_released(StaleThenHot(stale), clock.now, clock.sleep)
    clock = Clock()
    assert bench.bridge_released(StaleThenHot(10**6), clock.now, clock.sleep), "a cutoff that stays closed releases"


def test_a_bridge_back_from_silence_reads_an_open_cutoff_as_hot_at_once(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(serial, "Serial", Port)
    now = [50.0]
    monkeypatch.setattr(Port, "feed", [_packet(0, False)])
    reader = imu.SerialReader("/dev/tk1-imu-fake", lambda: now[0])
    try:
        _drain()
        assert not reader.resistor_hot()
        now[0] += imu.QUIET + 0.05
        Port.feed.append(_packet(1, True))
        _drain()
        assert reader.resistor_hot(), "after a silence nothing says the cutoff is still closed"
    finally:
        reader.close()


class FlushedPort(Port):
    flushes = 0

    def reset_input_buffer(self) -> None:
        FlushedPort.flushes += 1


def test_the_port_is_flushed_at_every_open(monkeypatch) -> None:
    serial = pytest.importorskip("serial")
    monkeypatch.setattr(serial, "Serial", FlushedPort)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    monkeypatch.setattr(FlushedPort, "flushes", 0)
    monkeypatch.setattr(Port, "feed", [_packet(0, False), OSError("unplugged"), _packet(1, False)])
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        _drain()
        assert reader.report()["imu_reopens"] == 1
        assert FlushedPort.flushes == 2
    finally:
        reader.close()
