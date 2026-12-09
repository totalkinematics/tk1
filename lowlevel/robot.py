"""Joint-level view of the body's actuators: commands go out and states come back in joint coordinates.

This module converts between a joint's angle and its actuator's angle (the sign from spec.robot) and
keeps the newest feedback per joint. It applies no limits. Only lowlevel.safety.SafeRobot may call
`RobotIO.write`, and tests/test_safety_boundary.py enforces that.
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

from lowlevel import robstride as rs
from lowlevel.bus import Bus, BusError, Frame
from lowlevel.hardware import Hardware
from spec.robot import BODIES, HOST_CAN_ID, STAND, Body, Joint


@dataclass(frozen=True)
class JointCommand:
    """Setpoint in joint coordinates. The actuator applies kp*(position - q) + kd*(velocity - dq) + torque."""

    position: float
    kp: float
    kd: float
    velocity: float = 0.0
    torque: float = 0.0


@dataclass(frozen=True)
class JointState:
    position: float
    velocity: float
    torque: float
    temperature: float
    enabled: bool
    faults: tuple[str, ...]
    time: float
    """When this feedback arrived. -inf until the first frame."""


NEVER = float("-inf")
ARM_PACE = 0.002
"""Seconds between one joint's arming frames and the next joint's on the same bus. Arming a joint takes up to six
frames, each answered, the kernel's transmit queue holds 10 (config/80-can.network), and at 1 Mbit/s the wire carries
about 7 frames a millisecond, so one joint's frames and replies take about 1.7 ms. Sent back to back, a leg's 36 frames
overflow the queue and the refused frames are the last joints' ENABLE. Raising the queue instead would delay the
dead-bus error the driver relies on."""
UNKNOWN = JointState(0.0, 0.0, 0.0, 0.0, False, (), NEVER)


def pace_arm(hardware: Hardware, *, best_effort: bool = False) -> None:
    """Wait ARM_PACE on `hardware` when its clock yields a finite deadline.

    With `best_effort=True` (emergency damping / stop paths), clock or pacing errors are suppressed so damping
    and STOP frames always go out to the actuators (NEON-R12-2).
    """
    try:
        target = hardware.now() + ARM_PACE
        if math.isfinite(target):
            hardware.pace(target)
    except Exception:
        if not best_effort:
            raise


class RobotIO:
    def __init__(self, hardware: Hardware, joints: tuple[Joint, ...], host_id: int = HOST_CAN_ID) -> None:
        self.hardware = hardware
        self.joints = joints
        self.host_id = host_id
        self.states: dict[str, JointState] = {joint.name: UNKNOWN for joint in joints}
        self._by_address = {(joint.can_bus, joint.can_id): joint for joint in joints}
        self.bus_faults: dict[int, str] = {}
        """Buses whose last send failed, with the error. A bus leaves this only when a later send to it succeeds."""
        self.bad_frames = 0
        """Feedback frames dropped because they could not be read: a mode value the manual does not define, or fewer
        than 8 data bytes (Fable R3 R3-SW-10). A joint that sends nothing else goes stale and is named for that."""
        self.watchdogs: dict[str, float] = {}
        """Each joint's CAN watchdog in seconds as the actuator last reported it after a write (R2-8)."""
        self.warnings: dict[str, tuple[str, ...]] = {}
        """Each joint's warnings from its last fault frame (type 21), such as the 135 C overtemperature warning."""
        self._reported: dict[str, tuple[str, ...]] = {joint.name: () for joint in joints}
        """Fault bits from each joint's last feedback frame (type 2)."""
        self._frame_faults: dict[str, tuple[str, ...]] = {joint.name: () for joint in joints}
        """Faults from each joint's last fault frame (type 21). Held until the joint reports run mode (the firmware
        refuses ENABLE while a fault is set) or its faults are cleared: overvoltage and the driver chip fault appear
        nowhere else (Fable R2 PWR-10)."""

    def start(self, can_timeout: float) -> None:
        """Clear faults, arm each actuator's own CAN watchdog, and enable. Mechanical zero is left alone.

        A bus that refuses a frame is recorded in `bus_faults` and left alone: motor power is usually off at start
        (the stop is in), unpowered actuators acknowledge nothing, and the caller then starts damped and names the bus
        instead of dying on a traceback (Fable R3 R3-SW-1)."""
        for joints in self._paced(self.joints):
            for joint in joints:
                if joint.can_bus in self.bus_faults:
                    continue
                try:
                    self._arm(joint, can_timeout)
                except BusError as error:
                    self.bus_faults[joint.can_bus] = str(error)
        self.read()

    def _paced(self, joints: Iterable[Joint]) -> Iterable[list[Joint]]:
        """`joints` in rounds of one joint per bus. After each round ARM_PACE passes before the buses are read, so no
        bus is ever handed more than one joint's frames at once and every round's replies (including the final round)
        have time to arrive and be drained (Fable R3 R3-SN-5, Audit 2026-12-07 tk1-ctrl-3)."""
        queues: dict[int, list[Joint]] = {}
        for joint in joints:
            queues.setdefault(joint.can_bus, []).append(joint)
        for index in range(max((len(queue) for queue in queues.values()), default=0)):
            yield [queue[index] for queue in queues.values() if index < len(queue)]
            pace_arm(self.hardware)
            self.read()

    def _arm(self, joint: Joint, can_timeout: float) -> None:
        bus = self.hardware.buses[joint.can_bus]
        bus.send(rs.stop(self.host_id, joint.can_id, clear_faults=True))
        self._frame_faults[joint.name] = ()
        self._write_watchdog(bus, joint, can_timeout)
        self._enable(bus, joint)

    def _enable(self, bus: Bus, joint: Joint) -> None:
        """ENABLE between two frames that ask for no torque, so the drive never runs on a setpoint left from before
        its STOP: a nudge's target, or a stand hold's after a crash (review 2026-12-01, TKC-3)."""
        relaxed = rs.relaxed(joint.can_id, joint.actuator.can)
        bus.send(relaxed)
        bus.send(rs.enable(self.host_id, joint.can_id))
        try:
            bus.send(relaxed)
        except BusError:
            # ENABLE is queued and the frame that takes its torque away was refused: the drive would run on a setpoint
            # left from before until the next period. Let the queue drain and send it again; failing that, a STOP
            # (Neon review 2026-12-02, minor). The caller still sees the bus refuse.
            pace_arm(self.hardware, best_effort=True)
            try:
                bus.send(relaxed)
            except BusError:
                pace_arm(self.hardware, best_effort=True)  # the queue was full a moment ago: let it drain
                try:
                    bus.send(rs.stop(self.host_id, joint.can_id))
                except BusError:
                    pass
            raise

    def _merged_faults(self, name: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self._reported[name] + self._frame_faults[name]))

    def _fault_report(self, bus_index: int, frame: Frame, now: float) -> None:
        try:
            report = rs.parse_fault_frame(frame)
        except (ValueError, struct.error):
            self.bad_frames += 1
            return
        joint = self._by_address.get((bus_index, report.motor_id))
        if joint is None:
            return
        self.warnings[joint.name] = report.warnings
        self._frame_faults[joint.name] = report.faults
        state = self.states[joint.name]
        # A fault frame proves the actuator answers, so a faulted joint is named for its fault, not as silent
        self.states[joint.name] = replace(
            state, faults=self._merged_faults(joint.name), time=now if report.faults else state.time
        )

    def _write_watchdog(self, bus: Bus, joint: Joint, can_timeout: float) -> None:
        """Write the actuator's CAN watchdog and ask for it back; the reply lands in `watchdogs`."""
        self.watchdogs.pop(joint.name, None)
        bus.send(
            rs.write_param(self.host_id, joint.can_id, rs.Param.CAN_TIMEOUT, rs.can_timeout_ticks(can_timeout))
        )
        bus.send(rs.read_param(self.host_id, joint.can_id, rs.Param.CAN_TIMEOUT))

    def _param_reply(self, bus_index: int, frame: Frame) -> None:
        try:
            motor_id, param, value = rs.parse_param(frame)
        except rs.ReadFailed:
            return
        except (ValueError, struct.error):
            self.bad_frames += 1
            return
        joint = self._by_address.get((bus_index, motor_id))
        if joint is not None and param == rs.Param.CAN_TIMEOUT:
            self.watchdogs[joint.name] = float(value) / rs.CAN_TIMEOUT_TICKS_PER_SECOND

    def reenable(self, can_timeout: float, feedback_timeout: float, clear_brownout: bool = False) -> list[str]:
        """Arm and enable again every joint that is in reset mode or silent and reports no fault.

        After a branch cut the actuators power up in reset and forget the unsaved CAN watchdog, so standing after a
        power-clear needs this, not a daemon restart. A joint with a fault is left down for the supervisor to name.
        Returns the joints it sent to; a bus that refuses a frame is recorded in `bus_faults`.
        """
        self.read()  # decide from what the actuators report now, not from before the cut
        now = self.hardware.now()
        wake = []
        for joint in self.joints:
            state = self.states[joint.name]
            age = now - state.time
            fresh = math.isfinite(state.time) and math.isfinite(age) and 0.0 <= age <= feedback_timeout
            if state.enabled and fresh:
                if joint.name not in self.watchdogs:
                    # Its watchdog read-back was lost: ask again, or every stand refuses for want of it until the
                    # daemon restarts (Neon review 2026-12-02, M5). Running, it is not enabled again.
                    wake.append((joint, None))
                continue
            brownout = fresh and set(state.faults) == {"undervoltage"}
            if state.faults and fresh and not brownout:
                continue  # a fault the actuator reports now stays down for the supervisor to name
            # A fault in a stale state is not known to be there now (R2-4: the last frames before a cut can carry the
            # undervoltage bit), so ENABLE goes out and the reply decides: the firmware refuses ENABLE while a fault is
            # set, so a fault that appeared while the actuator was silent stays set and the supervisor names it.
            wake.append((joint, brownout and clear_brownout))
        clear = {joint.name for joint, cleared in wake if cleared}
        query_only = {joint.name for joint, cleared in wake if cleared is None}
        names = []
        if wake:  # the tick just before queued a frame for every joint on each bus: let those leave first
            pace_arm(self.hardware)
        for joints in self._paced(joint for joint, _ in wake):  # paced as start is: up to 6 frames a joint
            for joint in joints:
                if joint.can_bus in self.bus_faults:
                    continue  # it refused a frame in an earlier round: the stand names it, as start does (Neon M5)
                bus = self.hardware.buses[joint.can_bus]
                try:
                    if joint.name in clear:
                        # The cut's own brown-out, with motor power back on: clear exactly that, nothing else is set
                        bus.send(rs.stop(self.host_id, joint.can_id, clear_faults=True))
                        self._forget_faults(joint)
                    self._write_watchdog(bus, joint, can_timeout)
                    if joint.name not in query_only:
                        # As at start: a drive that ignores frames in reset kept the setpoint from before the cut, the
                        # stand hold for a limb that has since fallen (check 2026-12-02, CRC-3)
                        self._enable(bus, joint)
                except BusError as error:
                    self.bus_faults[joint.can_bus] = str(error)
                    continue
                names.append(joint.name)
        return names

    def _forget_faults(self, joint: Joint) -> None:
        """After a clear: no fault is known until the actuator's next frame says, so a reply slower than the pacing reads
        as not answered yet (WAKING), not as the fault just cleared (Neon review 2026-12-02, M5)."""
        self._frame_faults[joint.name] = ()
        self._reported[joint.name] = ()
        self.states[joint.name] = replace(self.states[joint.name], faults=(), enabled=False)

    def stop(self) -> None:
        """Best effort: an actuator whose bus refuses the frame drops to reset on its own CAN watchdog. Its callers sent
        damping a moment before, a frame for every joint on each bus: those leave first, or 6 more went into a 10-frame
        queue and the last ones were refused (Neon review 2026-12-02, minor)."""
        pace_arm(self.hardware, best_effort=True)
        for joint in self.joints:
            try:
                self.hardware.buses[joint.can_bus].send(rs.stop(self.host_id, joint.can_id))
            except BusError:
                continue

    def read(self) -> dict[str, JointState]:
        """Drain every bus and return the newest state per joint."""
        now = self.hardware.now()
        for bus_index, bus in self.hardware.buses.items():
            try:
                frames = bus.receive()
            except BusError as error:
                # One bus failing must not stop the others draining (review RC-1). Its joints go stale, and the
                # supervisor's feedback timeout damps the robot and names them.
                self.bus_faults[bus_index] = str(error)
                continue
            for frame in frames:
                kind = rs.split_identifier(frame.can_id)[0]
                if kind == rs.Type.READ_PARAM:
                    self._param_reply(bus_index, frame)
                    continue
                if kind == rs.Type.FAULT:
                    self._fault_report(bus_index, frame, now)
                    continue
                motor_id = rs.feedback_motor_id(frame)
                joint = self._by_address.get((bus_index, motor_id)) if motor_id is not None else None
                if joint is None:
                    continue
                try:
                    feedback = rs.parse_feedback(frame, joint.actuator.can)
                except (ValueError, struct.error):
                    self.bad_frames += 1  # as parameter and fault frames are guarded: never a loop error
                    continue
                enabled = feedback.mode == rs.Mode.RUN
                if enabled:
                    self._frame_faults[joint.name] = ()  # running, so no fault is set in the firmware
                self._reported[joint.name] = feedback.faults
                self.states[joint.name] = JointState(
                    position=joint.sign * feedback.position,
                    velocity=joint.sign * feedback.velocity,
                    torque=joint.sign * feedback.torque,
                    temperature=feedback.temperature,
                    enabled=enabled,
                    faults=self._merged_faults(joint.name),
                    time=now,
                )
        return self.states

    def write(self, commands: Mapping[str, JointCommand]) -> dict[int, str]:
        """Send each joint's command. A bus that refuses a frame is skipped for the rest of this call, so the other
        buses still get theirs, and is recorded in `bus_faults`. Returns the buses that failed in this call."""
        failed: dict[int, str] = {}
        for joint in self.joints:
            command = commands.get(joint.name)
            if command is None or joint.can_bus in failed:
                continue
            wire = rs.Command(
                position=joint.sign * command.position,
                velocity=joint.sign * command.velocity,
                kp=command.kp,
                kd=command.kd,
                torque=joint.sign * command.torque,
            )
            try:
                self.hardware.buses[joint.can_bus].send(rs.control(joint.can_id, wire, joint.actuator.can))
            except BusError as error:
                failed[joint.can_bus] = str(error)
            else:
                self.bus_faults.pop(joint.can_bus, None)
        self.bus_faults.update(failed)
        return failed


def scan(
    bus: Bus, sleep: Callable[[float], None] = time.sleep, ids: Iterable[int] = range(1, 128)
) -> list[int]:
    """CAN ids that answer on this bus. Raises BusError if the bus refuses a frame."""
    for motor_id in ids:
        bus.send(rs.get_id(HOST_CAN_ID, motor_id))
        sleep(0.002)
    sleep(0.05)
    found = set()
    for frame in bus.receive():
        kind, data2, destination = rs.split_identifier(frame.can_id)
        if kind == rs.Type.GET_ID and destination == 0xFE:
            found.add(data2 & 0xFF)
    return sorted(found)


def detect_body(buses: Mapping[int, Bus], sleep: Callable[[float], None] = time.sleep) -> Body:
    """The body whose lower module answers on the CAN buses. Nothing answering means the stand.

    Every lower module's actuators have their own CAN ids, so the answers name the module. Some but not all
    of one module's actuators answering is a wiring fault, and so is more than one module answering.
    """
    lower = [joint for body in BODIES.values() for joint in body.lower_joints]
    found = set()
    for bus in sorted({j.can_bus for j in lower}):
        try:
            answered = scan(buses[bus], sleep, {j.can_id for j in lower if j.can_bus == bus})
        except BusError:
            continue  # nothing acknowledges on this bus, so no module is on it (R3-SW-1): the stand, or a pulled trunk
        found.update((bus, can_id) for can_id in answered)
    matches = []
    for body in BODIES.values():
        present = [j for j in body.lower_joints if (j.can_bus, j.can_id) in found]
        if present and len(present) < len(body.lower_joints):
            missing = ", ".join(j.code for j in body.lower_joints if j not in present)
            raise RuntimeError(f"the {body.lower} module is only partly answering: no reply from {missing}")
        if present:
            matches.append(body)
    if len(matches) > 1:
        raise RuntimeError(f"more than one lower module answers: {', '.join(b.lower for b in matches)}")
    return matches[0] if matches else STAND
