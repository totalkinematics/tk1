"""Neon review 2026-12-02, C10: the gripper's torque cap and a faulted gripper's torque.

(1) `ensure_gripper_limits` wrote the SO-101 gripper's 50 % cap to EEPROM address 16 only. The STS3215 copies 16 into
its working torque limit, RAM address 48, at power-on, so a new or swapped gripper whose EEPROM was just written ran the
whole session at full torque, the squeeze the cap exists to stop. Address 48 is now written and read back at every
open, which is right whether or not the servo also copies 16 at once.
(2) A gripper whose limits could not be verified was left with torque off only by not switching it on: one still on
from an earlier run stayed on, and `_pass` wrote its goal like any other, which on a servo that switches torque on
with a goal energises it at an unverified torque. A faulted servo is now switched off at open and never sent a goal.
The fake below takes the worse answer on both: 48 follows 16 only at power-on, and a goal switches torque on.
"""

from __future__ import annotations

import sys
import time
import types

import pytest

from lowlevel import feetech

ADDR_TORQUE_LIMIT = 48


class Sts3215Bus:
    """STS3215 servos on one bus by their register tables, the way the worse answer goes: EEPROM (below 40) takes writes
    only while unlocked, RAM 48 is copied from EEPROM 16 at power-on only, a goal write switches torque on."""

    def __init__(self, *ids: int, torque_on: bool = False, drop=lambda data: False) -> None:
        self.servos: dict[int, bytearray] = {}
        for servo_id in ids:
            regs = bytearray(256)
            regs[feetech.ADDR_ID] = servo_id
            regs[16:18] = (1000).to_bytes(2, "little")
            regs[28:30] = (511).to_bytes(2, "little")
            regs[36] = 80
            regs[feetech.ADDR_LOCK] = 1
            regs[feetech.ADDR_TORQUE_ENABLE] = int(torque_on)
            regs[56:58] = (2048).to_bytes(2, "little")
            self.servos[servo_id] = regs
            self.power_on(servo_id)
        self.drop = drop
        self.writes: list[bytes] = []
        self._reply = b""

    def power_on(self, servo_id: int) -> None:
        regs = self.servos[servo_id]
        regs[ADDR_TORQUE_LIMIT : ADDR_TORQUE_LIMIT + 2] = regs[16:18]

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
            if address == feetech.ADDR_GOAL_POSITION:
                regs[feetech.ADDR_TORQUE_ENABLE] = 1

    def reset_input_buffer(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        reply, self._reply = self._reply, b""
        return reply

    def close(self) -> None:
        pass

    def register(self, servo_id: int, address: int, size: int) -> int:
        return int.from_bytes(self.servos[servo_id][address : address + size], "little")


def _bus(monkeypatch, port) -> feetech.ServoBus:
    fake = types.ModuleType("serial")
    fake.Serial = lambda *args, **kwargs: port
    monkeypatch.setitem(sys.modules, "serial", fake)
    mounts = {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)}
    return feetech.ServoBus("/dev/null", mounts, period=0.001, eeprom_settle=0.0)


def _lost_cap(data: bytes) -> bool:
    return data[2] == 3 and data[4] == feetech.WRITE and data[5] == feetech.ADDR_MAX_TORQUE


def test_a_new_gripper_runs_its_first_session_at_the_cap_not_full_torque(monkeypatch) -> None:
    port = Sts3215Bus(1, 3)
    bus = _bus(monkeypatch, port)
    bus.close()
    assert port.register(3, feetech.ADDR_MAX_TORQUE, 2) == feetech.GRIPPER_MAX_TORQUE
    assert port.register(3, ADDR_TORQUE_LIMIT, 2) == feetech.GRIPPER_MAX_TORQUE, "the working limit, not only EEPROM"
    assert port.register(1, ADDR_TORQUE_LIMIT, 2) == 1000, "the neck keeps full torque"
    assert "left_gripper" not in bus.faults


def test_a_gripper_whose_eeprom_is_right_but_working_limit_is_not_is_capped(monkeypatch) -> None:
    port = Sts3215Bus(1, 3)
    for address, value, size in feetech.GRIPPER_LIMITS:
        port.servos[3][address : address + size] = value.to_bytes(size, "little")
    bus = _bus(monkeypatch, port)
    bus.close()
    assert port.register(3, ADDR_TORQUE_LIMIT, 2) == feetech.GRIPPER_MAX_TORQUE


def test_a_lost_working_limit_write_leaves_the_gripper_faulted_and_limp(monkeypatch) -> None:
    lost = lambda d: d[2] == 3 and d[4] == feetech.WRITE and d[5] == ADDR_TORQUE_LIMIT  # noqa: E731
    port = Sts3215Bus(1, 3, drop=lost)
    bus = _bus(monkeypatch, port)
    bus.close()
    assert "address 48" in bus.faults["left_gripper"]
    assert port.register(3, feetech.ADDR_TORQUE_ENABLE, 1) == 0


def test_a_faulted_gripper_left_on_by_an_earlier_run_is_switched_off(monkeypatch) -> None:
    port = Sts3215Bus(1, 3, torque_on=True, drop=_lost_cap)
    bus = _bus(monkeypatch, port)
    bus.close()
    assert "left_gripper" in bus.faults
    assert port.register(3, feetech.ADDR_TORQUE_ENABLE, 1) == 0
    assert port.register(1, feetech.ADDR_TORQUE_ENABLE, 1) == 1


def test_a_faulted_gripper_is_never_sent_a_goal(monkeypatch) -> None:
    port = Sts3215Bus(1, 3, drop=_lost_cap)
    bus = _bus(monkeypatch, port)
    bus.set_angle("left_gripper", 0.3)
    bus.set_angle("neck_pan", 0.2)
    time.sleep(0.05)
    bus.close()
    goals = {w[2] for w in port.writes if w[4] == feetech.WRITE and w[5] == feetech.ADDR_GOAL_POSITION}
    assert goals == {1}, "only the healthy neck gets its goal"
    assert port.register(3, feetech.ADDR_TORQUE_ENABLE, 1) == 0, "a goal would have switched it on"


def test_an_unknown_servo_name_is_refused_at_the_call_not_in_the_thread(monkeypatch) -> None:
    port = Sts3215Bus(1, 3)
    bus = _bus(monkeypatch, port)
    with pytest.raises(KeyError, match="no_such_servo"):
        bus.set_angle("no_such_servo", 0.1)
    bus.set_angle("neck_pan", 0.2)
    time.sleep(0.05)
    alive = bus._thread.is_alive()
    bus.close()
    assert alive
    assert any(w[2] == 1 and w[4] == feetech.WRITE and w[5] == feetech.ADDR_GOAL_POSITION for w in port.writes)
