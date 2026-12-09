"""RobStride private CAN protocol: build and parse frames. Pure functions, no I/O.

Source: RS03 user manual 261013, chapter 4, the same for every model except the ranges in
`spec.actuators.CanScaling`. A frame's 29-bit identifier is

    bits 28..24  communication type
    bits 23..8   data area 2
    bits  7..0   destination address

Operation-control frames (type 1) and feedback frames (type 2) carry big-endian 16-bit fields scaled
onto a range. Parameter frames (types 17 and 18) carry a little-endian index and value.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum

from lowlevel.bus import Frame
from spec.actuators import CanScaling


class Type(IntEnum):
    GET_ID = 0
    CONTROL = 1
    FEEDBACK = 2
    ENABLE = 3
    STOP = 4
    SET_ZERO = 6
    SET_CAN_ID = 7
    READ_PARAM = 17
    WRITE_PARAM = 18
    FAULT = 21
    SAVE = 22
    ACTIVE_REPORT = 24


class Param(IntEnum):
    RUN_MODE = 0x7005
    IQ_REF = 0x7006
    SPD_REF = 0x700A
    LIMIT_TORQUE = 0x700B
    """Drive-side torque limit (N·m). Open owner decision tk1-ctrl-16 (OPUS-5 / OPUS-R2-5): C4 bench enforcement
    (`sysid.bench hold --clamped --drive-limit <L> --torque >= max(1.5 * L, L + 2.5 * max(0.15, 0.10 * L))`) must
    confirm MIT Type.CONTROL actually clamps torque to 0x700B (RAM echo via `limit-torque-test` alone does not prove
    enforcement) before arming writes joint.torque_limit (Option B)."""
    LOC_REF = 0x7016
    LIMIT_SPD = 0x7017
    LIMIT_CUR = 0x7018
    MECH_POS = 0x7019
    IQF = 0x701A
    MECH_VEL = 0x701B
    VBUS = 0x701C
    LOC_KP = 0x701E
    CAN_TIMEOUT = 0x7028
    ZERO_STA = 0x7029
    """0: positions 0..2 pi after power-up (factory). 1: -pi..pi, which the driver needs. Persist with SAVE."""


PARAM_FORMAT: dict[Param, str] = {
    Param.RUN_MODE: "<B",
    Param.CAN_TIMEOUT: "<I",
    Param.ZERO_STA: "<B",
}
"""Parameters that are not 32-bit floats."""
CAN_TIMEOUT_TICKS_PER_SECOND = 20000


class Mode(IntEnum):
    RESET = 0
    CALIBRATION = 1
    RUN = 2


FAULT_BITS: dict[int, str] = {
    0: "undervoltage",
    1: "three-phase overcurrent",
    2: "overtemperature",
    3: "magnetic encoder fault",
    4: "stall overload",
    5: "uncalibrated",
}
"""Bits 16..21 of a feedback frame's identifier, lowest first."""

FAULT_FRAME_BITS: dict[int, str] = {
    0: "overtemperature",
    1: "driver chip fault",
    2: "undervoltage",
    3: "overvoltage",
    4: "phase B overcurrent",
    5: "phase C overcurrent",
    7: "uncalibrated",
    8: "hardware identification fault",
    9: "position initialization fault",
    14: "stall overload",
    16: "phase A overcurrent",
}
"""Bits of a fault frame's (type 21) fault value, bytes 0..3: RS03 manual 261013 section 4.1.8, and 3.3.7 for
parameter 0x3022. Bits a feedback frame also carries keep their FAULT_BITS names. Overvoltage (motor bus over 60 V)
and the driver chip fault appear only here, so without this frame the joint just reads 'not enabled' (Fable R2
PWR-10). The manual does not give the byte order of the value; it is read low byte first, as the manual gives
parameter values in the same protocol. Confirm at commissioning."""
WARNING_BITS: dict[int, str] = {0: "overtemperature warning"}
"""Bits of a fault frame's warning value, bytes 4..7. Bit 0: winding over 135 C by default."""


@dataclass(frozen=True)
class Command:
    """One operation-control setpoint. The actuator applies kp*(position - q) + kd*(velocity - dq) + torque."""

    position: float
    velocity: float
    kp: float
    kd: float
    torque: float


@dataclass(frozen=True)
class Feedback:
    motor_id: int
    position: float
    velocity: float
    torque: float
    temperature: float
    mode: Mode
    faults: tuple[str, ...]


def _to_u16(value: float, low: float, high: float) -> int:
    if not math.isfinite(value):  # min and max pass NaN through; say so here rather than in round (M7)
        raise ValueError(f"{value} is not finite: no frame can carry it")
    clamped = min(max(value, low), high)
    return round((clamped - low) / (high - low) * 65535)


def _from_u16(raw: int, low: float, high: float) -> float:
    return low + raw / 65535 * (high - low)


def _identifier(kind: Type, data2: int, destination: int) -> int:
    return (kind << 24) | ((data2 & 0xFFFF) << 8) | (destination & 0xFF)


def split_identifier(can_id: int) -> tuple[int, int, int]:
    """(communication type, data area 2, destination) of a 29-bit identifier."""
    return (can_id >> 24) & 0x1F, (can_id >> 8) & 0xFFFF, can_id & 0xFF


def control(motor_id: int, command: Command, scaling: CanScaling) -> Frame:
    torque = _to_u16(command.torque, -scaling.torque, scaling.torque)
    data = struct.pack(
        ">HHHH",
        _to_u16(command.position, -scaling.position, scaling.position),
        _to_u16(command.velocity, -scaling.velocity, scaling.velocity),
        _to_u16(command.kp, 0.0, scaling.kp),
        _to_u16(command.kd, 0.0, scaling.kd),
    )
    return Frame(_identifier(Type.CONTROL, torque, motor_id), data)


def _eight_bytes(frame: Frame, what: str) -> None:
    """A short frame raised struct.error, which callers do not expect from a parser (Neon review 2026-12-02, M7)."""
    if len(frame.data) != 8:
        raise ValueError(f"a {what} frame carries 8 data bytes, not {len(frame.data)}")


def parse_control(frame: Frame, scaling: CanScaling) -> Command:
    _eight_bytes(frame, "control")
    _, torque, _ = split_identifier(frame.can_id)
    position, velocity, kp, kd = struct.unpack(">HHHH", frame.data)
    return Command(
        position=_from_u16(position, -scaling.position, scaling.position),
        velocity=_from_u16(velocity, -scaling.velocity, scaling.velocity),
        kp=_from_u16(kp, 0.0, scaling.kp),
        kd=_from_u16(kd, 0.0, scaling.kd),
        torque=_from_u16(torque, -scaling.torque, scaling.torque),
    )


def feedback(host_id: int, state: Feedback, scaling: CanScaling) -> Frame:
    """The frame an actuator sends. Used by the simulated actuator and by tests."""
    fault_bits = sum(1 << bit for bit, name in FAULT_BITS.items() if name in state.faults)
    data2 = state.motor_id | (fault_bits << 8) | (int(state.mode) << 14)
    data = struct.pack(
        ">HHHH",
        _to_u16(state.position, -scaling.position, scaling.position),
        _to_u16(state.velocity, -scaling.velocity, scaling.velocity),
        _to_u16(state.torque, -scaling.torque, scaling.torque),
        min(max(round(state.temperature * 10), 0), 65535),
    )
    return Frame(_identifier(Type.FEEDBACK, data2, host_id), data)


def parse_feedback(frame: Frame, scaling: CanScaling) -> Feedback:
    kind, data2, _ = split_identifier(frame.can_id)
    if kind != Type.FEEDBACK:
        raise ValueError(f"communication type {kind} is not a feedback frame")
    _eight_bytes(frame, "feedback")
    mode = (data2 >> 14) & 0x3
    if mode not in Mode._value2member_map_:
        raise ValueError(f"mode {mode} is not one the manual defines")
    position, velocity, torque, temperature = struct.unpack(">HHHH", frame.data)
    fault_bits = (data2 >> 8) & 0x3F
    return Feedback(
        motor_id=data2 & 0xFF,
        position=_from_u16(position, -scaling.position, scaling.position),
        velocity=_from_u16(velocity, -scaling.velocity, scaling.velocity),
        torque=_from_u16(torque, -scaling.torque, scaling.torque),
        temperature=temperature / 10.0,
        mode=Mode(mode),
        faults=tuple(name for bit, name in FAULT_BITS.items() if fault_bits & (1 << bit)),
    )


@dataclass(frozen=True)
class FaultReport:
    """A fault frame (type 21). A bit the manual does not name is reported as 'fault bit N', so it still trips."""

    motor_id: int
    faults: tuple[str, ...]
    warnings: tuple[str, ...]


def _bit_names(value: int, names: dict[int, str], unknown: str) -> tuple[str, ...]:
    return tuple(names.get(bit, f"{unknown} {bit}") for bit in range(32) if value & (1 << bit))


def fault_frame(
    host_id: int, motor_id: int, faults: tuple[str, ...], warnings: tuple[str, ...] = ()
) -> Frame:
    """The fault frame an actuator sends. Used by the simulated actuator and by tests. Names with no bit are left out."""
    value = sum(1 << bit for bit, name in FAULT_FRAME_BITS.items() if name in faults)
    warning = sum(1 << bit for bit, name in WARNING_BITS.items() if name in warnings)
    return Frame(_identifier(Type.FAULT, motor_id, host_id), struct.pack("<II", value, warning))


def parse_fault_frame(frame: Frame) -> FaultReport:
    kind, data2, _ = split_identifier(frame.can_id)
    if kind != Type.FAULT:
        raise ValueError(f"communication type {kind} is not a fault frame")
    _eight_bytes(frame, "fault")
    value, warning = struct.unpack("<II", frame.data)
    return FaultReport(
        motor_id=data2 & 0xFF,
        faults=_bit_names(value, FAULT_FRAME_BITS, "fault bit"),
        warnings=_bit_names(warning, WARNING_BITS, "warning bit"),
    )


def feedback_motor_id(frame: Frame) -> int | None:
    """The sender of a feedback frame, or None if the frame is something else."""
    kind, data2, _ = split_identifier(frame.can_id)
    return data2 & 0xFF if kind == Type.FEEDBACK else None


def _host_frame(kind: Type, host_id: int, motor_id: int, data: bytes = bytes(8)) -> Frame:
    return Frame(_identifier(kind, host_id, motor_id), data)


def enable(host_id: int, motor_id: int) -> Frame:
    return _host_frame(Type.ENABLE, host_id, motor_id)


def version_request(host_id: int, motor_id: int) -> Frame:
    """The manuals' version number read frame (RS02 and RS03, after 4.1.4): a type 4 frame with bytes 0 and 1 0x00 and
    0xC4. It is a STOP: a running actuator drops to reset mode."""
    return _host_frame(Type.STOP, host_id, motor_id, bytes([0x00, 0xC4, 0, 0, 0, 0, 0, 0]))


def parse_version(frame: Frame) -> tuple[int, bytes] | None:
    """(motor id, the four version bytes, high to low) from the reply to `version_request`, None for any other frame.
    The reply is a type 2 frame whose bytes 0 to 2 are 0x00, 0xC4 and 0x56, the version in bytes 3 to 6."""
    kind, data2, _ = split_identifier(frame.can_id)
    if kind != Type.FEEDBACK or len(frame.data) < 7 or bytes(frame.data[:3]) != b"\x00\xc4\x56":
        return None
    return data2 & 0xFF, bytes(frame.data[3:7])


def relaxed(motor_id: int, scaling: CanScaling) -> Frame:
    """An operation-control frame that asks for no torque: kp, kd and torque 0, position and speed at mid-scale. Sent
    before and after ENABLE and before a bench profile's closing STOP: the manual does not say whether STOP clears the
    last setpoint, and a drive that kept one would act on it, unclamped, from ENABLE until the first command (review
    2026-12-01, TKC-3)."""
    return control(motor_id, Command(0.0, 0.0, 0.0, 0.0, 0.0), scaling)


def stop(host_id: int, motor_id: int, clear_faults: bool = False) -> Frame:
    return _host_frame(Type.STOP, host_id, motor_id, bytes([1 if clear_faults else 0, 0, 0, 0, 0, 0, 0, 0]))


def set_zero(host_id: int, motor_id: int) -> Frame:
    return _host_frame(Type.SET_ZERO, host_id, motor_id, bytes([1, 0, 0, 0, 0, 0, 0, 0]))


def get_id(host_id: int, motor_id: int) -> Frame:
    return _host_frame(Type.GET_ID, host_id, motor_id)


_NONNEG_PARAMS = frozenset({Param.LIMIT_TORQUE, Param.LIMIT_SPD, Param.LIMIT_CUR})


def set_can_id(host_id: int, motor_id: int, new_id: int) -> Frame:
    if isinstance(host_id, bool) or not isinstance(host_id, int) or not 0 <= host_id <= 0xFF:
        raise ValueError(f"host CAN id must be an integer in 0..255, not {host_id!r}")
    if isinstance(new_id, bool) or not isinstance(new_id, int) or not 1 <= new_id <= 0x7F:
        raise ValueError(f"new actuator CAN id must be an integer in 1..127, not {new_id!r}")
    return Frame(_identifier(Type.SET_CAN_ID, (new_id << 8) | host_id, motor_id), bytes(8))


def save(host_id: int, motor_id: int) -> Frame:
    return _host_frame(Type.SAVE, host_id, motor_id, bytes(range(1, 9)))


def read_param(host_id: int, motor_id: int, param: Param) -> Frame:
    return _host_frame(Type.READ_PARAM, host_id, motor_id, struct.pack("<H6x", param))


def write_param(host_id: int, motor_id: int, param: Param, value: float | int) -> Frame:
    if isinstance(value, bool):
        raise ValueError(f"parameter {param.name} value must be numeric, not {value!r}")
    layout = PARAM_FORMAT.get(param, "<f")
    if layout == "<f":
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"parameter {param.name} value must be finite, not {value!r}")
        if param in _NONNEG_PARAMS and fval < 0.0:
            raise ValueError(f"parameter {param.name} value must be non-negative, not {value!r}")
        packed = struct.pack(layout, fval).ljust(4, b"\x00")
    else:
        packed = struct.pack(layout, int(value)).ljust(4, b"\x00")
    return _host_frame(Type.WRITE_PARAM, host_id, motor_id, struct.pack("<H2x", param) + packed)


class ReadFailed(ValueError):
    """A read-parameter reply whose identifier bits 23..16 are not 0: the actuator says the read failed (manual 4.1.6:
    00 read, 01 failed). Its value field means nothing (review 2026-12-01, TKC-9)."""

    def __init__(self, motor_id: int, index: int) -> None:
        super().__init__(f"actuator {motor_id} answered that its read of parameter {index:#06x} failed")
        self.motor_id, self.index = motor_id, index


def parse_param(frame: Frame) -> tuple[int, Param, float | int]:
    """(motor id, parameter, value) from a read-parameter reply or a write-parameter request. ReadFailed for a reply
    that says the read failed."""
    kind, data2, destination = split_identifier(frame.can_id)
    if kind not in (Type.READ_PARAM, Type.WRITE_PARAM):
        raise ValueError(f"communication type {kind} carries no parameter")
    _eight_bytes(frame, "parameter")
    index = struct.unpack_from("<H", frame.data)[0]
    if kind == Type.READ_PARAM and data2 >> 8:
        raise ReadFailed(data2 & 0xFF, index)
    param = Param(index)
    layout = PARAM_FORMAT.get(param, "<f")
    value = struct.unpack_from(layout, frame.data, 4)[0]
    motor_id = data2 & 0xFF if kind == Type.READ_PARAM else destination
    return motor_id, param, value


def can_timeout_ticks(seconds: float) -> int:
    """Value for Param.CAN_TIMEOUT. The actuator drops to reset mode after this long without a frame. 0 is the
    firmware's watchdog off, and only 0 s gives it: a short positive time rounded to 0 and switched the watchdog off,
    so it is at least one tick now, and a negative or non-finite time is refused (Neon review 2026-12-02, minor). 0 s
    is refused too: nothing the PC writes may switch the watchdog off, and a Limits or start() given 0 would have, with
    a read-back that agreed (Neon re-check 2026-12-02, tk1-control-4 R4-1). A simulated actuator in reset reports 0
    itself."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"a CAN timeout of {seconds} s is not a time the watchdog can hold")
    return min(max(1, round(seconds * CAN_TIMEOUT_TICKS_PER_SECOND)), 0xFFFFFFFF)
