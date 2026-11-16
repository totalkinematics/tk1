"""RobStride power board on its own CAN bus (the CAN hub's fifth channel).

Source: power board manual V1.3, chapter 7. Identifier layout as for the actuators:
bits 28..24 type, 23..8 data area 2, 7..0 target address (the board's POWER_ID, 0xAA from the factory).

Two details the manual leaves ambiguous are handled defensively and checked at commissioning step C2:
the byte order of the status voltages (read whichever order gives a voltage inside the board's 20..65 V
range), and the scale of the total current in data area 2 (taken as 0.01 A per count).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

from lowlevel.bus import Frame

POWER_ID = 0xAA
ON, OFF = 0xA1, 0xA0
FULL_CHARGE_12S = 50.4


class Type(IntEnum):
    CONTROL = 1
    QUERY = 2
    STATUS = 3
    BRANCH_CURRENTS = 4
    VERSION = 5
    AUTO_REPORT = 6
    READ_PARAM = 7
    WRITE_PARAM = 8


class Param(IntEnum):
    REMOTE_CONTROL = 0x6004
    """1 disables the board's own RF remote, 0 enables it."""
    POWER_ID = 0x6006
    OVERCURRENT = 0x8001
    DISCHARGE_VOLTAGE = 0x8003
    """The pack's full-charge voltage. The board dumps into its resistor above this plus 6 V, and stops at plus 2 V."""
    REPORT_INTERVAL = 0x8004


FAULTS = (
    "power chip overcurrent",
    "power chip overtemperature",
    "board overtemperature",
    "sampled overcurrent",
    "input overvoltage",
    "input undervoltage",
    "motor bus overvoltage",
    "motor bus undervoltage",
    "24 V overvoltage",
    "24 V undervoltage",
    "12 V overvoltage",
    "12 V undervoltage",
    "branch overcurrent",
    "current sensor fault",
    "soft start fault",
)


@dataclass(frozen=True)
class Status:
    battery_voltage: float
    motor_voltage: float
    current: float
    temperature: float
    motor_power_on: bool
    faults: tuple[str, ...]


def _frame(kind: Type, data: bytes, target: int = POWER_ID) -> Frame:
    return Frame((kind << 24) | target, data.ljust(8, b"\x00"))


def control(
    motor_power: bool, rail_12v: bool = True, rail_24v: bool = True, clear_faults: bool = False
) -> Frame:
    flag = lambda on: ON if on else OFF  # noqa: E731
    return _frame(
        Type.CONTROL,
        bytes([flag(rail_12v), flag(motor_power), flag(rail_24v), OFF, ON if clear_faults else OFF]),
    )


def query_status() -> Frame:
    return _frame(Type.QUERY, b"\x00")


def query_branch_currents() -> Frame:
    return _frame(Type.QUERY, b"\xca")


def auto_report(on: bool) -> Frame:
    return _frame(Type.AUTO_REPORT, bytes([1 if on else 0]))


def write_param(param: Param, value: float | int) -> Frame:
    if param in (Param.OVERCURRENT, Param.DISCHARGE_VOLTAGE, Param.REPORT_INTERVAL):
        packed = struct.pack("<f", float(value))
    else:
        packed = struct.pack("<I", int(value))
    return _frame(Type.WRITE_PARAM, struct.pack("<H2x", param) + packed)


def setup_frames(full_charge: float = FULL_CHARGE_12S) -> list[Frame]:
    """Sent once at start: clamp regen just above a full pack, disable the board's RF remote, stream status."""
    return [
        write_param(Param.DISCHARGE_VOLTAGE, full_charge),
        write_param(Param.REMOTE_CONTROL, 1),
        auto_report(True),
    ]


def _volts(raw: bytes) -> float:
    for order in ("<H", ">H"):
        value = struct.unpack(order, raw)[0] / 100.0
        if 15.0 <= value <= 70.0:
            return value
    return struct.unpack("<H", raw)[0] / 100.0


def parse_status(frame: Frame) -> Status | None:
    kind = (frame.can_id >> 24) & 0x1F
    if kind != Type.STATUS:
        return None
    data = frame.data
    fault_bits = int.from_bytes(data[5:8], "little")
    return Status(
        battery_voltage=_volts(data[0:2]),
        motor_voltage=_volts(data[2:4]),
        current=((frame.can_id >> 8) & 0xFFFF) / 100.0,
        temperature=float(data[4]),
        motor_power_on=bool(fault_bits & (1 << 22)),
        faults=tuple(name for bit, name in enumerate(FAULTS) if fault_bits & (1 << bit)),
    )


def status_frame(status: Status) -> Frame:
    """The frame the board sends. Used by the simulated robot and tests."""
    fault_bits = sum(1 << FAULTS.index(name) for name in status.faults) | (
        (1 << 22) if status.motor_power_on else 0
    )
    data = struct.pack("<HH", round(status.battery_voltage * 100), round(status.motor_voltage * 100))
    data += bytes([round(status.temperature)]) + fault_bits.to_bytes(3, "little")
    current = round(status.current * 100) & 0xFFFF
    return Frame((Type.STATUS << 24) | (current << 8) | 0xFD, data)
