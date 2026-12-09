"""Neon review 2026-12-02, M7: choose_body, RealHardware's cleanup, the CAN bus reader and the RobStride parsers.

lower: stand with a power board that gave no status skipped the fitted-legs check TKC-10 added. RealHardware left
every CAN socket and the IMU reader's thread open when a later part of its start failed, and a close that raised
skipped the rest. SocketCanBus.receive passed remote frames, dropped error frames uncounted and drained without
bound. The RobStride parsers raised struct.error on a short frame, and the bench drivers had no guard for it."""

from __future__ import annotations

import types

import pytest

from lowlevel import bus as bus_module
from lowlevel import powerboard as pb
from lowlevel import real
from lowlevel import robstride as rs
from lowlevel.bus import Frame, LocalBus
from spec.actuators import RS03
from spec.robot import LEGS
from sysid import bench
from tests.test_bench import Rig
from tests.test_modules import _buses, _no_wait


def test_lower_stand_with_no_power_status_still_refuses_fitted_legs() -> None:
    legs = _buses(LEGS.joints)
    with pytest.raises(RuntimeError, match="lower: stand, but the legs answer"):
        real.choose_body(legs, "stand", None, _no_wait)


class Closes:
    def __init__(self, *args, fail: bool = False, **kwargs) -> None:
        self.closed, self.fail = False, fail
        opened.append(self)

    def send(self, frame) -> None:  # the leg buses are asked, and nothing answers: the stand
        pass

    def receive(self) -> list:
        return []

    def close(self) -> None:
        self.closed = True
        if self.fail:
            raise OSError("close failed")


opened: list[Closes] = []


def _patched(monkeypatch, servos_fail: bool) -> None:
    opened.clear()
    monkeypatch.setattr(real, "claim_actuators", lambda: 7)
    released.clear()
    monkeypatch.setattr(real, "release_actuators", lambda fd: released.append(fd))
    monkeypatch.setattr(real, "SocketCanBus", lambda channel: Closes(fail=channel == "can0"))
    monkeypatch.setattr(real.powerboard, "read_status", lambda *a: None)
    monkeypatch.setattr(
        real.powerboard,
        "configure",
        lambda *a, **k: pb.Setup(
            full_charge=50.4,
            stored=50.4,
            overcurrent=k["overcurrent"],
            overcurrent_stored=k["overcurrent"],
            input_volts=48.0,
        ),
    )
    monkeypatch.setattr(real.powerboard, "Monitor", lambda *a, **k: None)
    monkeypatch.setattr(real, "SerialReader", lambda port, clock: Closes())

    def servos(port, mounts):
        if servos_fail:
            raise OSError("/dev/tk1-servos: no such device")
        return Closes()

    monkeypatch.setattr(real, "ServoBus", servos)


released: list[int] = []


def test_a_start_that_fails_part_way_closes_what_it_opened(monkeypatch) -> None:
    _patched(monkeypatch, servos_fail=True)
    with pytest.raises(OSError, match="tk1-servos"):
        real.RealHardware(real.RealConfig(lower="stand"))
    assert opened and all(part.closed for part in opened), "CAN sockets and the IMU reader's thread left open"
    assert released == [7]


def test_a_close_that_raises_still_closes_the_rest(monkeypatch) -> None:
    _patched(monkeypatch, servos_fail=False)
    hardware = real.RealHardware(real.RealConfig(lower="stand"))
    with pytest.raises(OSError, match="close failed"):
        hardware.close()
    assert all(part.closed for part in opened) and released == [7]


class Message:
    def __init__(self, can_id: int, data: bytes = bytes(8), *, remote: bool = False, error: bool = False) -> None:
        self.arbitration_id, self.data = can_id, data
        self.is_extended_id, self.is_remote_frame, self.is_error_frame = True, remote, error


class Socket:
    def __init__(self, messages) -> None:
        self.messages = iter(messages)

    def recv(self, timeout: float):
        return next(self.messages, None)


def socket_bus(messages) -> bus_module.SocketCanBus:
    reader = object.__new__(bus_module.SocketCanBus)
    reader._can = types.SimpleNamespace(CanError=RuntimeError, Message=Message)
    reader._bus, reader.channel, reader.error_frames = Socket(messages), "can0", 0
    return reader


def test_the_bus_reader_skips_remote_frames_and_counts_error_frames() -> None:
    feedback = Message((rs.Type.FEEDBACK << 24) | (11 << 8) | 0xFD)
    reader = socket_bus([Message(0x1234, b"", remote=True), Message(0x20000080, error=True), feedback])
    frames = reader.receive()
    assert [frame.can_id for frame in frames] == [feedback.arbitration_id]
    assert reader.error_frames == 1


def test_the_bus_reader_returns_after_a_bounded_number_of_frames() -> None:
    babbling = (Message(0x0100_0000 | 0x7F) for _ in range(100_000))  # a node that never stops, as far as one call sees
    frames = socket_bus(babbling).receive()
    assert len(frames) == getattr(bus_module, "RECEIVE_MAX", None)


def test_the_robstride_parsers_name_a_short_frame_and_a_non_finite_value() -> None:
    short = Frame((rs.Type.FEEDBACK << 24) | (11 << 8) | 0xFD, bytes(4))
    with pytest.raises(ValueError, match="8 data bytes"):
        rs.parse_feedback(short, RS03.can)
    with pytest.raises(ValueError, match="8 data bytes"):
        rs.parse_param(Frame((rs.Type.READ_PARAM << 24) | (11 << 8) | 0xFD, bytes(2)))
    assert rs.parse_version(Frame((rs.Type.FEEDBACK << 24) | (11 << 8) | 0xFE, b"\x00\xc4\x56\x01")) is None
    undefined_mode = Frame((rs.Type.FEEDBACK << 24) | ((11 | (3 << 14)) << 8) | 0xFD, bytes(8))
    with pytest.raises(ValueError, match="mode 3"):
        rs.parse_feedback(undefined_mode, RS03.can)
    with pytest.raises(ValueError, match="not finite"):
        rs.control(11, rs.Command(float("nan"), 0.0, 0.0, 0.0, 0.0), RS03.can)


def test_a_bench_profile_reads_past_a_frame_it_cannot_parse() -> None:
    rig = Rig(14)

    class Garbles:
        def __init__(self) -> None:
            self.send, self.sent, self.done = rig.bus.send, rig.bus.sent, False

        def receive(self) -> list:
            frames = rig.bus.receive()
            if rig.time > 0.5 and not self.done:
                self.done = True
                frames.insert(0, Frame((rs.Type.FEEDBACK << 24) | (14 << 8) | 0xFD, bytes(3)))
            return frames

    rows = bench.run_profile(Garbles(), 14, RS03, bench.hold_profile(RS03, 5.0, 2.0), 2.0, rig.now, rig.sleep_until)
    assert rows[-1][0] > 1.9


def test_a_status_read_drains_a_backlog_longer_than_one_receive() -> None:
    class Bounded:
        def __init__(self) -> None:
            stale = pb.status_frame(pb.Status(48.0, 48.0, 0.5, 30.0, False, ()))
            self.pending = [stale] * 1000
            self.sent: list = []

        def send(self, frame) -> None:
            self.sent.append(frame)
            self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.5, 30.0, True, ())))

        def receive(self) -> list:
            frames, self.pending = self.pending[: bus_module.RECEIVE_MAX], self.pending[bus_module.RECEIVE_MAX :]
            return frames

    board, clock = Bounded(), [0.0]
    status = pb.read_status(board, lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s))
    assert status is not None and status.motor_power_on


def test_local_bus_is_unchanged() -> None:
    assert LocalBus([]).receive() == []
