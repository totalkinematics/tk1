"""Neon review 2026-12-02, M6 and the feetech minors: the servo bus on its half-duplex wire.

Every unicast WRITE to an STS3215 gets a 6-byte status reply (its default response level). The driver never read
them, so the next packet went out while the last reply was still on the wire: back-to-back goals and torque enables
collided and were lost, and a lost goal was never sent again because it was recorded as sent. The reply's error byte
(voltage, sensor, overheat, current, overload) was never looked at. A reopen that failed part way left the port open
and every servo named BUS_DOWN for good, the record of goals sent survived a reopen, and loads() never expired."""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

from lowlevel import feetech, real


def _status(servo: int, error: int, params: bytes = b"") -> bytes:
    body = bytes([servo, len(params) + 2, error]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


class HalfDuplex:
    """STS3215 servos on one half-duplex wire: every packet to a servo gets a status reply, and a packet sent while a
    reply is still unread collides with it, losing both. Limits verify; a goal switches torque on."""

    def __init__(self, *ids: int, errors: dict[int, int] | None = None, fail_reads: int = 0) -> None:
        self.servos: dict[int, bytearray] = {}
        for servo_id in ids:
            regs = bytearray(256)
            regs[16:18] = feetech.GRIPPER_MAX_TORQUE.to_bytes(2, "little")
            regs[28:30] = feetech.GRIPPER_PROTECTION_CURRENT.to_bytes(2, "little")
            regs[36] = feetech.GRIPPER_OVERLOAD_TORQUE
            regs[48:50] = feetech.GRIPPER_MAX_TORQUE.to_bytes(2, "little")
            regs[feetech.ADDR_LOCK] = 1
            regs[56:58] = (2048).to_bytes(2, "little")
            regs[60:62] = (300 | 0x400).to_bytes(2, "little")
            self.servos[servo_id] = regs
        self.errors = errors or {}
        self.fail_reads = fail_reads
        self.writes: list[bytes] = []
        self.collisions = 0
        self.closed = False
        self._reply = b""

    def write(self, data: bytes) -> None:
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        data = bytes(data)
        self.writes.append(data)
        if self._reply:  # the last reply is still on the wire
            self._reply = b"\x00" * len(self._reply)
            self.collisions += 1
            return
        servo, instruction, address = data[2], data[4], data[5]
        regs = self.servos.get(servo)
        if regs is None:
            return
        error = self.errors.get(servo, 0)
        if instruction == feetech.READ:
            length = data[6]
            self._reply = _status(servo, error, bytes(regs[address : address + length]))
        elif instruction == feetech.WRITE:
            values = data[6:-1]
            if not (address < 40 and regs[feetech.ADDR_LOCK]):
                regs[address : address + len(values)] = values
                if address == feetech.ADDR_GOAL_POSITION:
                    regs[feetech.ADDR_TORQUE_ENABLE] = 1
            self._reply = _status(servo, error)

    def reset_input_buffer(self) -> None:
        self._reply = (
            b""  # what has arrived; a reply still being sent is not dropped by the host, but nothing is
        )

    def read(self, size: int) -> bytes:
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        if self.fail_reads:
            self.fail_reads -= 1
            raise OSError(5, "Input/output error")
        reply, self._reply = self._reply[:size], self._reply[size:]
        return reply

    def close(self) -> None:
        self.closed = True

    def register(self, servo_id: int, address: int, size: int) -> int:
        return int.from_bytes(self.servos[servo_id][address : address + size], "little")


MOUNTS = {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3, direction=-1.0)}


def _bus(monkeypatch, *ports: HalfDuplex) -> feetech.ServoBus:
    queue = list(ports)
    fake = types.ModuleType("serial")
    fake.Serial = lambda *args, **kwargs: queue.pop(0) if len(queue) > 1 else queue[0]
    monkeypatch.setitem(sys.modules, "serial", fake)
    monkeypatch.setattr(feetech, "REOPEN_SECONDS", 0.05)
    return feetech.ServoBus("/dev/null", dict(MOUNTS), period=0.001, eeprom_settle=0.0)


def _until(check, seconds: float = 1.0) -> bool:
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.002)
    return check()


def test_goals_and_torque_enables_reach_every_servo_on_a_half_duplex_wire(monkeypatch) -> None:
    port = HalfDuplex(1, 3)
    bus = _bus(monkeypatch, port)
    try:
        assert (
            port.register(1, feetech.ADDR_TORQUE_ENABLE, 1)
            == port.register(3, feetech.ADDR_TORQUE_ENABLE, 1)
            == 1
        )
        bus.set_angle("neck_pan", 0.3)
        bus.set_angle("left_gripper", 0.2)
        want = {1: MOUNTS["neck_pan"].counts(0.3), 3: MOUNTS["left_gripper"].counts(0.2)}
        assert _until(
            lambda: all(port.register(s, feetech.ADDR_GOAL_POSITION, 2) == c for s, c in want.items())
        ), f"a goal was lost to a collision and never sent again ({port.collisions} collisions)"
    finally:
        bus.close()
    assert port.collisions == 0


def test_a_servos_error_byte_is_reported_without_stopping_its_goals(monkeypatch) -> None:
    port = HalfDuplex(1, 3, errors={3: 0x20})
    bus = _bus(monkeypatch, port)
    try:
        assert _until(lambda: "left_gripper" in bus.errors)
        assert "overload" in bus.errors["left_gripper"] and "neck_pan" not in bus.errors
        assert "left_gripper" not in bus.faults, "an overloaded gripper must still be able to open"
    finally:
        bus.close()


def test_a_reopen_that_fails_part_way_is_tried_again_and_resends_the_goals(monkeypatch) -> None:
    first, failing, third = HalfDuplex(1, 3), HalfDuplex(1, 3, fail_reads=1), HalfDuplex(1, 3)
    bus = _bus(monkeypatch, first, failing, third)
    try:
        bus.set_angle("neck_pan", 0.3)
        assert _until(
            lambda: first.register(1, feetech.ADDR_GOAL_POSITION, 2) == MOUNTS["neck_pan"].counts(0.3)
        )
        first.close()  # the adapter is unplugged; the next port opened fails part way through its checks
        assert _until(lambda: bool(bus.faults))
        assert _until(lambda: not bus.faults, 2.0), f"wedged: {bus.faults}"
        assert failing.closed, "the port of the failed reopen was left open"
        assert _until(
            lambda: third.register(1, feetech.ADDR_GOAL_POSITION, 2) == MOUNTS["neck_pan"].counts(0.3)
        ), "the goal was not sent again after the reopen"
    finally:
        bus.close()


def test_loads_expire_and_follow_the_mounts_direction(monkeypatch) -> None:
    port = HalfDuplex(1, 3)
    bus = _bus(monkeypatch, port)
    try:
        assert _until(lambda: "left_gripper" in bus.loads())
        assert bus.loads()["left_gripper"] == pytest.approx(0.3), "raw -0.3 on a mount with direction -1"
    finally:
        bus.close()
    time.sleep(feetech.READING_TTL + 0.05)
    assert bus.loads() == {}, "a load with no reading behind it"


def test_a_gripper_that_does_not_answer_gets_no_eeprom_writes() -> None:
    port = HalfDuplex(1)  # nothing at id 3
    problem = feetech.ensure_gripper_limits(port, 3, settle=0.0)
    assert problem is not None and "did not answer" in problem
    assert not [w for w in port.writes if w[2] == 3 and w[4] == feetech.WRITE]


def test_a_goal_speed_out_of_range_is_clamped() -> None:
    assert feetech.goal_packet(1, 100, speed=-5)[-3:-1] == bytes(2)
    assert feetech.goal_packet(1, 100, speed=70000)[-3:-1] == (0x7FFF).to_bytes(2, "little")


def test_a_bus_with_no_servos_runs_without_an_error(monkeypatch) -> None:
    raised: list = []
    monkeypatch.setattr(threading, "excepthook", lambda args: raised.append(args.exc_type))
    fake = types.ModuleType("serial")
    fake.Serial = lambda *args, **kwargs: HalfDuplex()
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus("/dev/null", {}, period=0.001)
    time.sleep(0.02)
    bus.close()
    assert raised == []


def test_servo_errors_reach_the_daemons_status_and_do_not_refuse_the_servo() -> None:
    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    hardware = object.__new__(real.RealHardware)
    hardware._servos = types.SimpleNamespace(errors={"left_gripper": "overload"})
    assert hardware.servo_errors() == {"left_gripper": "overload"}

    sim = SimRobot(body=STAND)
    sim.servo_errors = lambda: {"left_gripper": "overload"}
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("status", {})["servo_errors"] == {"left_gripper": "overload"}
        assert daemon.call("set_servos", {"angles": {"left_gripper": 0.6}})["ok"], (
            "an overloaded gripper still opens"
        )
    finally:
        daemon.stop()
