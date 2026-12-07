"""power-clear asks the power board for motor power only once both stops read released: through the daemon, the IMU
bridge, or (before C6) the operator's word. Anything else sends nothing."""

from __future__ import annotations

import pytest

from lowlevel import client
from lowlevel import powerboard as pb
from lowlevel.client import DaemonNotAnswering
from sysid import bench


class Link:
    def __init__(self, reply) -> None:
        self.reply = reply
        self.closed = False

    def call(self, method: str, **params):
        assert method == "status"
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def close(self) -> None:
        self.closed = True


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class Reader:
    """An IMU bridge whose estop() readings run through a list and then hold the last one."""

    def __init__(self, readings: list[bool]) -> None:
        self.readings = list(readings)

    def estop(self) -> bool:
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]

    def resistor_hot(self) -> bool:
        return False


class Bus:
    def __init__(self) -> None:
        self.sent: list[pb.Frame] = []

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)

    def receive(self) -> list[pb.Frame]:
        return []


@pytest.mark.parametrize(
    "reply, released",
    [
        ({"emergency_stop": False, "resistor_hot": False}, True),
        ({"emergency_stop": False, "resistor_hot": None}, False),
        ({"emergency_stop": False}, False),
        ({"emergency_stop": True, "resistor_hot": False}, False),
        ({}, False),
        (DaemonNotAnswering("down"), False),
        (RuntimeError("error reply"), False),
    ],
)
def test_the_daemon_check_reads_released_only_from_an_explicit_false(reply, released: bool) -> None:
    assert bench.daemon_released(Link(reply))() is released


def test_the_bridge_check_waits_for_released_and_a_pressed_or_quiet_bridge_is_a_stop() -> None:
    clock = Clock()
    assert bench.bridge_released(Reader([True, True, False]), clock.now, clock.sleep)
    clock = Clock()
    assert not bench.bridge_released(Reader([True]), clock.now, clock.sleep)
    assert clock.time >= 1.0, "it gave up before its wait"


@pytest.mark.parametrize("answer, confirmed", [("released", True), (" Released\n", True), ("y", False), ("", False)])
def test_the_operator_must_type_the_word(answer: str, confirmed: bool) -> None:
    assert bench.operator_confirms(lambda prompt: answer) is confirmed


def test_a_stop_seen_by_the_daemon_sends_nothing_to_the_board() -> None:
    bus, clock = Bus(), Clock()
    check = bench.daemon_released(Link({"emergency_stop": True}))
    with pytest.raises(pb.StopActive):
        pb.clear_faults(bus, clock.now, clock.sleep, stops_released=check)
    assert bus.sent == []


def test_a_running_daemon_is_asked_even_with_no_bridge(monkeypatch) -> None:
    link = Link({"emergency_stop": True})
    monkeypatch.setattr(client, "TcpLink", lambda *a, **k: link)
    check, close = bench.stop_check("/nonexistent/tk1-imu", no_bridge=True)
    assert check() is False, "the daemon's stop must win over --no-bridge"
    close()
    assert link.closed


def _no_daemon(*args, **kwargs):
    raise DaemonNotAnswering("down")


def test_without_a_daemon_no_bridge_falls_to_the_operator(monkeypatch) -> None:
    monkeypatch.setattr(client, "TcpLink", _no_daemon)
    asked = []
    monkeypatch.setattr(bench, "operator_confirms", lambda: asked.append(1) or True)
    check, _ = bench.stop_check("/nonexistent/tk1-imu", no_bridge=True)
    assert check() and check() and asked == [1], "the operator types the word once per command (tk1-control-3 R3-2)"


def test_without_a_daemon_or_a_bridge_it_refuses(monkeypatch) -> None:
    monkeypatch.setattr(client, "TcpLink", _no_daemon)
    with pytest.raises(SystemExit, match="nothing sent"):
        bench.stop_check("/nonexistent/tk1-imu", no_bridge=False)
