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


class _StatusBus(Bus):
    """A power-board bus answering status queries with fixed input voltage and fault tuple."""

    def __init__(self, volts: float, faults: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.volts = volts
        self.faults = faults

    def receive(self) -> list[pb.Frame]:
        if not self.sent:
            return []
        return [pb.status_frame(pb.Status(self.volts, 0.0, 0.0, 35.0, False, self.faults))]

    def controls(self) -> list[pb.Frame]:
        return [frame for frame in self.sent if frame.can_id >> 24 == pb.Type.CONTROL]


@pytest.mark.parametrize("clear", [False, True])
def test_power_on_refuses_overvoltage_above_safety_limit_without_sending_control(clear: bool) -> None:
    """NEON-R1-7: power_on() must refuse > LIMITS.battery_overvoltage (58 V, e.g. 62 V > 60 V actuator rating)."""
    bus, clock = _StatusBus(62.0), Clock()
    with pytest.raises(pb.PowerRefused, match="58\\.0 V|overvoltage"):
        pb.power_on(bus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=clear)
    assert bus.controls() == []


@pytest.mark.parametrize("fault", ["board overtemperature", "power chip overtemperature"])
@pytest.mark.parametrize("clear", [False, True])
def test_power_on_refuses_active_thermal_faults_even_with_clear_faults(fault: str, clear: bool) -> None:
    """NEON-R1-7: live board/chip overtemperature is not cooled by clearing faults; motor power stays off."""
    bus, clock = _StatusBus(48.0, (fault,)), Clock()
    with pytest.raises(pb.PowerRefused, match="overtemperature"):
        pb.power_on(bus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=clear)
    assert bus.controls() == []


def test_power_on_without_clear_refuses_active_board_trip_faults_while_clear_faults_allows_latched_recovery() -> None:
    """NEON-R1-7: power-vmbus on (clear_faults=False) refuses active BOARD_TRIP_FAULTS; power-clear may clear non-thermal
    latched faults once voltage and temperature are safe."""
    bus_vmbus, clock = _StatusBus(48.0, ("branch overcurrent",)), Clock()
    with pytest.raises(pb.PowerRefused, match="branch overcurrent"):
        pb.power_on(bus_vmbus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=False)
    assert bus_vmbus.controls() == []

    bus_clear, clock2 = _StatusBus(48.0, ("branch overcurrent",)), Clock()
    pb.clear_faults(bus_clear, clock2.now, clock2.sleep, stops_released=lambda: True)
    assert len(bus_clear.controls()) == 1 and bus_clear.controls()[0].data[1] == pb.ON
