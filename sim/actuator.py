"""A RobStride actuator as the bus sees it, for simulation and tests.

It keeps the state the real firmware keeps (mode, last setpoint, CAN timeout, faults) and answers the
same frames. The physics side reads `output_torque` and writes `position` and `velocity` every step,
all in the actuator's own sense of rotation.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from lowlevel import robstride as rs
from lowlevel.bus import Frame
from spec.actuators import Actuator

AMBIENT_C = 25.0


@dataclass
class SimActuator:
    motor_id: int
    actuator: Actuator
    host_id: int = 0xFD
    position: float = 0.0
    velocity: float = 0.0
    temperature: float = AMBIENT_C
    mode: rs.Mode = rs.Mode.RESET
    command: rs.Command = rs.Command(0.0, 0.0, 0.0, 0.0, 0.0)
    can_timeout: float = 0.0
    """Seconds without a frame before the firmware drops to reset mode. Zero disables the watchdog."""
    faults: set[str] = field(default_factory=set)
    now: float = 0.0
    last_frame_time: float = 0.0
    applied_torque: float = 0.0
    zero_offset: float = 0.0
    zero_sta: int = 0
    """Parameter 0x7029 as last written: 0 reports 0..2 pi after power-up, 1 reports -pi..pi."""
    torque_limit: float | None = None
    """Parameter 0x700B (LIMIT_TORQUE), N·m. None defaults to actuator.peak_torque."""
    bus_voltage: float = 48.0
    strength: float = 1.0
    """Torque actually produced per torque asked for. Domain randomization varies it."""
    powered: bool = True
    """False while the power board has cut the motor branches. An unpowered actuator is silent, and it comes back in
    reset mode with its unsaved CAN watchdog setting gone, as after a real branch cut."""
    answers_in_reset: bool = True
    """Whether control frames get a reply in reset mode. The manual does not say; False models firmware that stays
    silent until ENABLE (Fable R2 R2-4, case FW2)."""
    _faults_sent: frozenset[str] = field(default_factory=frozenset, init=False, repr=False)
    """The fault set last reported in a fault frame (type 21). A change goes out with the next reply."""

    def __post_init__(self) -> None:
        if self.torque_limit is None:
            self.torque_limit = self.actuator.peak_torque

    def _feedback(self) -> Frame:
        state = rs.Feedback(
            self.motor_id,
            self.position - self.zero_offset,
            self.velocity,
            self.applied_torque,
            self.temperature,
            self.mode,
            tuple(sorted(self.faults)),
        )
        return rs.feedback(self.host_id, state, self.actuator.can)

    def handle(self, frame: Frame) -> list[Frame]:
        """Answer a frame. When the fault set has changed since the last fault frame, a fault frame follows the reply,
        so faults a feedback frame cannot carry (overvoltage, driver chip) reach the host, as on the real firmware."""
        replies = self._answer(frame)
        if replies and frozenset(self.faults) != self._faults_sent:
            self._faults_sent = frozenset(self.faults)
            replies.append(rs.fault_frame(self.host_id, self.motor_id, tuple(sorted(self.faults))))
        return replies

    def _state_finite(self) -> bool:
        pos = self.position - self.zero_offset
        return all(
            math.isfinite(v)
            for v in (pos, self.velocity, self.applied_torque, self.temperature, self.temperature * 10.0)
        )

    def _feedback_reply(self) -> list[Frame]:
        if not self._state_finite():
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return []
        try:
            return [self._feedback()]
        except (OverflowError, ValueError, struct.error):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return []

    def _answer(self, frame: Frame) -> list[Frame]:
        kind, data2, destination = rs.split_identifier(frame.can_id)
        if destination != self.motor_id or not self.powered:
            return []
        if math.isfinite(self.now):
            self.last_frame_time = self.now
        if kind == rs.Type.CONTROL:
            if self.mode != rs.Mode.RUN and not self.answers_in_reset:
                return []
            try:
                command = rs.parse_control(frame, self.actuator.can)
            except (ValueError, struct.error):
                return []
            if self.mode == rs.Mode.RUN:
                self.command = command
            return self._feedback_reply()
        if kind == rs.Type.ENABLE:
            if not self._state_finite():
                self.mode = rs.Mode.RESET
                self.applied_torque = 0.0
                return []
            if not self.faults:
                self.mode = rs.Mode.RUN
                self.command = rs.Command(self.position - self.zero_offset, 0.0, 0.0, 0.0, 0.0)
            return self._feedback_reply()
        if kind == rs.Type.STOP:
            self.mode = rs.Mode.RESET
            if len(frame.data) >= 1 and frame.data[0] == 1:
                self.faults.clear()
            return self._feedback_reply()
        if kind == rs.Type.SET_ZERO:
            if math.isfinite(self.position):
                self.zero_offset = self.position
            return self._feedback_reply()
        if kind == rs.Type.WRITE_PARAM:
            try:
                _, param, value = rs.parse_param(frame)
            except (ValueError, struct.error):
                return []
            if param == rs.Param.CAN_TIMEOUT and math.isfinite(float(value)) and float(value) >= 0.0:
                self.can_timeout = float(value) / rs.CAN_TIMEOUT_TICKS_PER_SECOND
            if param == rs.Param.ZERO_STA:
                self.zero_sta = int(value)
            if param == rs.Param.LIMIT_TORQUE and math.isfinite(float(value)):
                self.torque_limit = min(max(0.0, float(value)), self.actuator.peak_torque)
            return self._feedback_reply()
        if kind == rs.Type.READ_PARAM:
            if len(frame.data) < 2:
                return []
            index = struct.unpack_from("<H", frame.data)[0]
            values = {
                rs.Param.LIMIT_TORQUE: self.actuator.peak_torque if self.torque_limit is None else self.torque_limit,
                rs.Param.MECH_POS: self.position - self.zero_offset,
                rs.Param.MECH_VEL: self.velocity,
                rs.Param.VBUS: self.bus_voltage,
                rs.Param.ZERO_STA: self.zero_sta,
            }
            param = rs.Param(index) if index in set(rs.Param) else None
            try:
                if param == rs.Param.CAN_TIMEOUT:
                    if not math.isfinite(self.can_timeout) or self.can_timeout < 0.0:
                        self.mode = rs.Mode.RESET
                        self.applied_torque = 0.0
                        return []
                    # 0 is the watchdog off, as a drive in reset holds it; the PC can never write it (R4-1)
                    values[param] = 0 if self.can_timeout == 0.0 else rs.can_timeout_ticks(self.can_timeout)
                value = values.get(param, 0.0) if param is not None else 0.0
                if not math.isfinite(float(value)):
                    self.mode = rs.Mode.RESET
                    self.applied_torque = 0.0
                    return []
                layout = rs.PARAM_FORMAT.get(param, "<f") if param is not None else "<f"
                packed = struct.pack(layout, value if layout == "<f" else int(value)).ljust(4, b"\x00")
            except (OverflowError, ValueError, struct.error):
                self.mode = rs.Mode.RESET
                self.applied_torque = 0.0
                return []
            identifier = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | self.host_id
            return [Frame(identifier, struct.pack("<H2x", index) + packed)]
        if kind == rs.Type.GET_ID:
            return [
                Frame(
                    (rs.Type.GET_ID << 24) | (self.motor_id << 8) | 0xFE, self.motor_id.to_bytes(8, "little")
                )
            ]
        return []

    def restart(self) -> None:
        """Back to the state it is built in: reset mode, no setpoint, no CAN watchdog, no faults, at ambient, its clocks
        at zero. What a test set to model the part itself (strength, answers_in_reset, bus_voltage) is kept."""
        self.mode = rs.Mode.RESET
        self.command = rs.Command(0.0, 0.0, 0.0, 0.0, 0.0)
        self.can_timeout = 0.0
        self.faults = set()
        self.now = self.last_frame_time = 0.0
        self.applied_torque = 0.0
        self.temperature = AMBIENT_C
        self.zero_offset = 0.0
        self.zero_sta = 0
        self.torque_limit = self.actuator.peak_torque
        self.powered = True
        self._faults_sent = frozenset()

    def output_torque(self, now: float) -> float:
        """Torque at the output for the current state. Also runs the firmware watchdog."""
        if not math.isfinite(now):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return 0.0
        self.now = now
        if not self.powered:
            self.mode = rs.Mode.RESET
            self.can_timeout = 0.0
            self.torque_limit = self.actuator.peak_torque
            self.applied_torque = 0.0
            return 0.0
        if (
            not math.isfinite(self.can_timeout)
            or self.can_timeout < 0.0
            or (
                self.mode == rs.Mode.RUN
                and self.can_timeout > 0.0
                and (not math.isfinite(self.last_frame_time) or now - self.last_frame_time > self.can_timeout)
            )
        ):
            self.mode = rs.Mode.RESET
        if self.mode != rs.Mode.RUN:
            self.applied_torque = 0.0
            return 0.0
        c = self.command
        pos = self.position - self.zero_offset
        peak = self.actuator.peak_torque
        torque_limit = peak if self.torque_limit is None else self.torque_limit
        if not all(
            math.isfinite(v)
            for v in (
                pos,
                self.velocity,
                self.temperature,
                c.position,
                c.velocity,
                c.kp,
                c.kd,
                c.torque,
                self.strength,
                torque_limit,
                self.bus_voltage,
            )
        ):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return 0.0
        wanted = c.kp * (c.position - pos) + c.kd * (c.velocity - self.velocity) + c.torque
        if not math.isfinite(wanted):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return 0.0
        limit = min(peak, max(0.0, torque_limit))
        scaled = self.strength * min(max(wanted, -limit), limit)
        if not math.isfinite(scaled):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return 0.0
        self.applied_torque = min(max(scaled, -peak), peak)
        return self.applied_torque

    def heat(self, dt: float) -> None:
        """First-order winding temperature: continuous torque settles at 110 C, with a 120 s time constant."""
        if not (
            math.isfinite(dt)
            and dt >= 0.0
            and math.isfinite(self.applied_torque)
            and math.isfinite(self.temperature)
        ):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return
        try:
            ratio = (self.applied_torque / self.actuator.stall_torque) ** 2
            target = AMBIENT_C + 85.0 * ratio
            next_temp = self.temperature + (target - self.temperature) * dt / 120.0
        except OverflowError:
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return
        if not math.isfinite(next_temp):
            self.mode = rs.Mode.RESET
            self.applied_torque = 0.0
            return
        self.temperature = next_temp
        if self.temperature > self.actuator.over_temperature:
            self.faults.add("overtemperature")
            self.mode = rs.Mode.RESET
