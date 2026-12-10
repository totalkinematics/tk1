"""Single-actuator bench tools: everything done to an actuator before it goes into the robot.

One actuator is bolted to the bench plate X01, alone on a CAN bus. This talks to it directly, without the
safety supervisor, because there is no robot yet. Torque is capped here at the actuator's rated value.

`step`, `hold` and the free-output `sweep` are for X01 only. An actuator that is in the robot gets `nudge`: its joint's
range and gains from the spec, a torque cap and a speed limit from lowlevel/safety.py (Fable R3 R3-AC-2).

  uv run python -m sysid.bench scan --channel can0
  uv run python -m sysid.bench set-id --channel can0 --from 127 --to 14
  uv run python -m sysid.bench version --channel can0 --id 14   (C3: the firmware version it reports)
  uv run python -m sysid.bench zero --channel can0 --id 14      (on X01; add --model for non-joint IDs; in the robot: zero --channel can3 --joint LA1)
  uv run python -m sysid.bench step --channel can0 --id 14 --model RS03 --out logs/bench/LL4_step.csv
  uv run python -m sysid.bench sweep --channel can0 --id 14 --model RS03 --free-output --out logs/bench/LL4_sweep.csv
  uv run python -m sysid.bench nudge --channel can3 --joint LA1      (first motion in the robot: +/-0.1 rad, slowly)
  uv run python -m sysid.bench hold --channel can0 --id 14 --model RS03 --torque 13 --seconds 600
  uv run python -m sysid.bench hold --channel can0 --id 14 --model RS03 --torque 9.5 --seconds 1800 --clamped   (C4b: the bar against a stop)
  uv run python -m sysid.bench sweep --channel can0 --id 14 --model RS03 --loaded --seconds 1800   (C4a: 0.5 Hz soak under the proof-load)
  uv run python -m sysid.bench power-setup --channel can4 --source bench     (bench on the bench supply, pack on the packs)
  uv run python -m sysid.bench power-status --channel can4
  uv run python -m sysid.bench power-clear --channel can4      (after a stop, both stops released: motor power back on)
  uv run python -m sysid.bench power-clear --channel can4 --no-bridge    (before C6 fits the IMU bridge: you confirm the stops)
  uv run python -m sysid.bench power-log --channel can4 --seconds 1800 --out logs/power/tethered.csv
  uv run python -m sysid.bench servo-id --port /dev/tk1-servos --to 3      (one bus servo alone on the adapter)
  uv run python -m sysid.bench servo-scan --port /dev/tk1-servos
  uv run python -m sysid.bench power-vmbus --channel can4 --motor-power off
  uv run python -m sysid.bench power-raw --channel can4 --seconds 60 --out logs/power/raw.csv
  uv run python -m sysid.bench power-clamp-test --channel can4   (C1, board alone on the bench supply: write 45 V, read back)
  uv run python -m sysid.bench power-overcurrent-test --channel can4   (C1, board alone: write 10 A to 0x8001, read back)
  uv run python -m sysid.bench power-read-clamp --channel can4   (reads 0x8003, 0x6004 and 0x8001 without writing)
  uv run python -m sysid.bench power-key-cycled --channel can4   (verifies boot ID changed and 0x8003/0x8001 readbacks after a 5 s XT90-S key pull and clears the pending record)
  uv run python -m sysid.bench power-key-cycled --channel can4 --wait-cycle   (on the Order-1 wall-powered bench PC or if the PC is powered ahead of the key: witnesses >= 5 s of board silence on CAN while you pull the key)
  uv run python -m sysid.bench power-key-cycled --channel can4 --reset-corrupt   (recovers a corrupt /var/lib/tk1/key-cycle-owed regular file: with --wait-cycle clears after >= 5 s witnessed silence; without --wait-cycle stages a clean boot-ID-verified pending record before reboot)
  uv run python -m sysid.bench power-restart --channel can4      (C1: the control frame's restart byte, stops released)
  uv run python -m sysid.bench read-param --channel can0 --id 12 --param CAN_TIMEOUT      (reads one actuator parameter)
  uv run python -m sysid.bench limit-torque-test --channel can0 --id 33 --model EL05 --torque 3  (C4: volatile 0x700B write/read-back check)
  uv run python -m sysid.bench hold --channel can0 --id 31 --model RS02 --torque 4.5 --seconds 10 --clamped --drive-limit 3.0  (C4: MIT 0x700B enforcement check on X01+X02)
  uv run python -m sysid.bench imu-log --imu /dev/tk1-imu --seconds 1800 --out logs/bench/imu.csv  (the IMU bridge alone)
"""

from __future__ import annotations

import argparse
import csv
import math
import struct
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lowlevel import imu as imu_link
from lowlevel import powerboard
from lowlevel import robstride as rs
from lowlevel.bus import ActuatorsBusy, Bus, BusError, Frame, SocketCanBus, claim_actuators
from lowlevel.robot import ARM_PACE, scan
from lowlevel.safety import FIRST_MOTION, LIMITS, allowed_seconds
from lowlevel.serial_port import is_serial_busy, open_exclusive
from spec.actuators import ACTUATORS, Actuator
from spec.robot import HOST_CAN_ID, JOINT_BY_CODE, JOINTS, WHEEL_JOINTS, Joint

JOINT_BY_CAN_ID: dict[int, Joint] = {j.can_id: j for j in (*JOINTS, *WHEEL_JOINTS)}
"""Every robot joint (legs, arms, and wheels) indexed by its assigned CAN id."""

RATE_HZ = 500.0
FACTORY_ID = 127
Clock = Callable[[], float]


def set_id(bus: Bus, old: int, new: int) -> None:
    if not 1 <= old <= 127:
        raise ValueError(f"CAN ids run from 1 to 127, not {old}")
    if not 1 <= new <= 127:
        raise ValueError(f"CAN ids run from 1 to 127, not {new}")
    bus.send(rs.set_can_id(HOST_CAN_ID, old, new))


ZERO_GAP = 0.005
"""Seconds between zero's frames: SAVE writes flash."""
SAVE_SETTLE = 0.1
"""Seconds after SAVE before zero reads back: a flash write blocks a microcontroller for tens of milliseconds, and a
read sent 5 ms after it could be lost and fail a good zero (Neon review 2026-12-02, M9 #11)."""
ZERO_TOLERANCE = 0.01
"""rad. After SET_ZERO and SAVE the actuator must read its angle back this close to 0."""


class ZeroFailed(RuntimeError):
    """`set_zero` could not confirm the zero: no answer, no read-back, or a read-back that is not zero."""


def answered(bus: Bus, motor_id: int, now: Clock, sleep: Callable[[float], None]) -> bool:
    """Whether `motor_id` sends a feedback frame within ANSWER_WAIT: its reply to the frame just sent to it."""
    deadline = now() + ANSWER_WAIT
    while not any(rs.feedback_motor_id(frame) == motor_id for frame in bus.receive()):
        if now() >= deadline:
            return False
        sleep(1.0 / RATE_HZ)
    return True


def read_version(
    bus: Bus, motor_id: int, now: Clock = time.monotonic, sleep: Callable[[float], None] = time.sleep
) -> bytes | None:
    """The firmware version an actuator reports, four bytes high to low, or None without a reply in ANSWER_WAIT. The
    request is a STOP, so it is sent to an actuator that is not running (review 2026-12-01, TKP-3: C3 named
    RobStride's OTA.py, which only flashes)."""
    bus.send(rs.version_request(HOST_CAN_ID, motor_id))
    deadline = now() + ANSWER_WAIT
    while True:
        for frame in bus.receive():
            reply = rs.parse_version(frame)
            if reply is not None and reply[0] == motor_id:
                return reply[1]
        if now() >= deadline:
            return None
        sleep(1.0 / RATE_HZ)


def set_zero(
    bus: Bus,
    motor_id: int,
    now: Clock = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    *,
    actuator: Actuator | None = None,
) -> tuple[float, float]:
    """Make the current position the mechanical zero, report positions in -pi..pi, and store both. Returns the angle
    (0x7019, rad) the actuator read before and reads back after.

    The firmware's default reports 0..2 pi after power-up, so a joint resting at -0.2 rad would read 6.1 and
    the supervisor would refuse to stand. Do this with the joint held by its zero pin, then power-cycle.

    Nothing is written unless the actuator answers its STOP, and ZeroFailed is raised unless zero_sta reads back 1 and
    the angle within ZERO_TOLERANCE of 0. Sent blind, a zero to a mistyped id, a dead trunk or an unpowered actuator
    printed success (review 2026-12-01, TKC-2). When `actuator` is given (or inferred from `JOINT_BY_CAN_ID`), also
    resets Param.LIMIT_TORQUE (0x700B) to `actuator.peak_torque` (the spec assumption; C3 records factory 0x700B first)
    and verifies read-back before sending SAVE so a prior volatile limit-torque check cannot be persisted to flash
    (CARBON-R2-4, OPUS-R3-3).
    """
    bus.send(rs.stop(HOST_CAN_ID, motor_id))
    if not answered(bus, motor_id, now, sleep):
        raise ZeroFailed(f"actuator {motor_id} did not answer, nothing zeroed. Check the id, the channel and motor power")
    before = read_parameter(bus, motor_id, rs.Param.MECH_POS, now, sleep)
    if before is None or not math.isfinite(before):
        raise ZeroFailed(f"actuator {motor_id} did not answer with a finite angle (0x7019), nothing zeroed")
    if actuator is None and motor_id in JOINT_BY_CAN_ID:
        actuator = JOINT_BY_CAN_ID[motor_id].actuator
    sleep(ZERO_GAP)
    bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.ZERO_STA, 1))
    if actuator is not None:
        sleep(ZERO_GAP)
        bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.LIMIT_TORQUE, actuator.peak_torque))
        sleep(ZERO_GAP)
        try:
            limit_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
        except rs.ReadFailed as error:
            raise ZeroFailed(
                f"actuator {motor_id} could not read back LIMIT_TORQUE (0x700B) after reset ({error}); "
                "SAVE not sent. Power-cycle the actuator before running zero again"
            ) from None
        limit_got = _finite_nonneg(limit_raw)
        if limit_got is None or not math.isclose(limit_got, actuator.peak_torque, abs_tol=0.05):
            raise ZeroFailed(
                f"actuator {motor_id} did not accept LIMIT_TORQUE (0x700B) = {actuator.peak_torque:g} N·m "
                f"(read back {limit_raw!r}); SAVE not sent. Power-cycle the actuator before running zero again"
            )
    # SAVE stores the whole settings block: without this, a bench profile's 0.1 s watchdog run earlier in the same
    # power session was kept for good. 0 is the factory value; the daemon arms its own at each start (TKC-7)
    for frame in (
        rs.write_param(HOST_CAN_ID, motor_id, rs.Param.CAN_TIMEOUT, 0),
        rs.set_zero(HOST_CAN_ID, motor_id),
        rs.save(HOST_CAN_ID, motor_id),
    ):
        sleep(ZERO_GAP)
        bus.send(frame)
    sleep(SAVE_SETTLE)
    after = read_parameter(bus, motor_id, rs.Param.MECH_POS, now, sleep)
    flag = read_parameter(bus, motor_id, rs.Param.ZERO_STA, now, sleep)
    if after is None or flag != 1 or not (abs(after) <= ZERO_TOLERANCE):
        angle = "no reply" if after is None else f"{after:+.4f} rad"
        raise ZeroFailed(
            f"actuator {motor_id} read {before:+.4f} rad before. After SET_ZERO and SAVE its angle reads {angle} and "
            f"zero_sta {'no reply' if flag is None else flag}, not 0 within {ZERO_TOLERANCE} rad and 1. Run zero again "
            "with the joint at its zero; if it fails twice, stop: the zero is not stored"
        )
    return before, after


def feedback_from(frame: Frame, motor_id: int, actuator: Actuator) -> rs.Feedback | None:
    """`motor_id`'s feedback in `frame`, or None for any other frame, one that cannot be read included: a short or
    garbled frame raised out of a 30-minute hold and lost its log (Neon review 2026-12-02, M7)."""
    if rs.feedback_motor_id(frame) != motor_id:
        return None
    try:
        return rs.parse_feedback(frame, actuator.can)
    except ValueError:
        return None


def fault_frame_from(frame: Frame, motor_id: int) -> tuple[str, ...] | None:
    """Fault names in a Type 21 fault frame from `motor_id`, or None for any other or unreadable frame."""
    if rs.split_identifier(frame.can_id)[0] != rs.Type.FAULT:
        return None
    try:
        report = rs.parse_fault_frame(frame)
    except (ValueError, struct.error):
        return None
    return report.faults if report.motor_id == motor_id and report.faults else None


def _enable_relaxed(
    bus: Bus, motor_id: int, actuator: Actuator, *, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Send ENABLE between two no-torque CONTROL frames so a drive that ignores CONTROL in RESET never executes a
    stale pre-STOP setpoint while awaiting Mode.RUN (TKC-3, CRC-3, NEON-R2-4). Pauses ARM_PACE before falling back to
    STOP if post-ENABLE relaxed fails to send, and attaches a note if STOP also fails (OPUS-R5-4)."""
    relaxed = rs.relaxed(motor_id, actuator.can)
    bus.send(relaxed)
    bus.send(rs.enable(HOST_CAN_ID, motor_id))
    try:
        bus.send(relaxed)
    except BaseException as error:
        try:
            sleep(ARM_PACE)
            bus.send(rs.stop(HOST_CAN_ID, motor_id))
        except Exception as stop_error:
            error.add_note(
                f"STOP after the failed post-ENABLE frame also failed ({stop_error}); "
                "only the 0.1 s CAN watchdog stops the drive"
            )
        raise


def _format_bus_error(error: BaseException) -> str:
    """Format a BusError including any attached notes (such as a failed fallback STOP, OPUS-R5-4)."""
    notes = getattr(error, "__notes__", None)
    return f"{error}; {'; '.join(notes)}" if notes else str(error)


def _stop_after_run(bus: Bus, motor_id: int, actuator: Actuator) -> str | None:
    """Send relaxed + STOP after a bench run, isolating BusError so neither skips STOP nor masks recorded rows
    (M9, CARBON-R4-2)."""
    errors: list[str] = []
    try:
        try:
            bus.send(rs.relaxed(motor_id, actuator.can))  # no setpoint left for the next ENABLE (TKC-3)
        except BusError as error:
            errors.append(f"relaxed failed ({error})")
    finally:
        try:
            bus.send(rs.stop(HOST_CAN_ID, motor_id))  # sent even when the frame before it failed (M9)
        except BusError as error:
            errors.append(f"stop failed ({error})")
    return f"closing CAN stop error: {'; '.join(errors)}" if errors else None


class ProfileStopped(RuntimeError):
    """run_profile stopped early: a measured torque above its limit, a drive fault, Ctrl-C, or no answer at the start.
    `rows` holds what was recorded until then, so the log is still written (R4-AC-10: a 30-minute hold that ended on
    an over-temperature fault lost the temperature history that was its result)."""

    def __init__(self, reason: str, rows: list) -> None:
        super().__init__(reason)
        self.rows = rows


def run_profile(
    bus: Bus,
    motor_id: int,
    actuator: Actuator,
    command: Callable[[float], rs.Command],
    seconds: float,
    now: Clock = time.monotonic,
    sleep_until: Callable[[float], None] | None = None,
    torque_stop: float | None = None,
    about_start: bool = False,
    start_within: float | None = None,
) -> list[tuple[float, float, float, float, float, float]]:
    """Drive `command(t)` at 500 Hz and record (t, commanded torque, position, velocity, torque, temperature).

    Only the feed-forward is capped at rated torque; the drive's own position loop is not. With `torque_stop`, a
    measured torque above it stops the actuator and raises ProfileStopped with the rows so far: a sweep whose lever
    snags would otherwise be pushed toward the drive's peak torque (cross-family review CX-BSY-1). A drive fault, a
    temperature over the supervisor's limit, FEEDBACK_QUIET without feedback and Ctrl-C end the run the same way, rows
    kept: it once drove a 30-minute soak blind when feedback stopped (Neon review 2026-12-02, M9).

    Nothing is enabled until the actuator answers. With `about_start` the command's positions are offsets from the
    angle it reads then, as `nudge` does: commanded about the stored zero, an output that C3 had left 120 degrees away
    was driven back at the stop's torque in the first frame (R4-AC-2). With `start_within`, an angle further than that
    from the stored zero refuses the run instead.

    One row per period, from the newest feedback: a burst of frames that arrived together carried one timestamp, and
    the fit divides by the spacing of the timestamps (M9). Every frame is still checked for a fault and the torque stop.
    """
    sec_val = _finite_float(seconds, "seconds")
    if not (0.0 < sec_val <= MAX_BENCH_SECONDS):
        raise ValueError(f"seconds must be finite in (0, {MAX_BENCH_SECONDS:g}], not {seconds!r}")
    if torque_stop is not None:
        torque_stop = _finite_float(torque_stop, "torque_stop")
        if torque_stop <= 0.0:
            raise ValueError(f"torque_stop must be finite and positive, not {torque_stop!r}")
    if start_within is not None:
        start_within = _finite_float(start_within, "start_within")
        if start_within < 0.0:
            raise ValueError(f"start_within must be finite and non-negative, not {start_within!r}")
    seconds = sec_val
    wait = sleep_until or (lambda until: time.sleep(max(0.0, until - time.monotonic())))
    limit = actuator.rated_torque
    stopped: str | None = None
    try:
        bus.send(rs.stop(HOST_CAN_ID, motor_id, clear_faults=True))
        asked = now()
        answer = None
        while answer is None and now() - asked < ANSWER_WAIT:
            wait(now() + 1.0 / RATE_HZ)
            for frame in bus.receive():
                answer = feedback_from(frame, motor_id, actuator) or answer
        if answer is None:
            raise ProfileStopped(f"actuator {motor_id} did not answer on this channel. Nothing was enabled", [])
        if not (
            math.isfinite(answer.position)
            and math.isfinite(answer.velocity)
            and math.isfinite(answer.torque)
        ):
            raise ProfileStopped(
                f"actuator {motor_id} returned non-finite feedback "
                f"(position={answer.position!r}, velocity={answer.velocity!r}, torque={answer.torque!r}). "
                "Nothing was enabled",
                [],
            )
        if start_within is not None and abs(answer.position) > start_within:
            raise ProfileStopped(
                f"actuator {motor_id} reads {answer.position:+.3f} rad, more than {start_within:.3f} from its stored zero: "
                "the position loop would push the bar there at once. Zero it with the bar level (zero --id). Nothing was "
                "enabled",
                [],
            )
        hot = overheated(answer.temperature)
        if hot is not None:
            raise ProfileStopped(f"{hot}. Nothing was enabled", [])
        offset = answer.position if about_start else 0.0
        watchdog_ticks = rs.can_timeout_ticks(0.1)
        bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.CAN_TIMEOUT, watchdog_ticks))
        try:
            got_watchdog = read_parameter(
                bus, motor_id, rs.Param.CAN_TIMEOUT, now, lambda s: wait(now() + s), wait=ANSWER_WAIT
            )
        except rs.ReadFailed as error:
            raise ProfileStopped(f"{error}. Nothing was enabled", []) from None
        if got_watchdog != watchdog_ticks:
            raise ProfileStopped(
                f"actuator {motor_id} did not confirm its CAN watchdog (0x7028 read {got_watchdog}, expected "
                f"{watchdog_ticks}). Nothing was enabled",
                [],
            )
    except BusError as error:
        raise ProfileStopped(f"CAN bus error before enable ({_format_bus_error(error)}). Nothing was enabled", []) from None
    try:
        _enable_relaxed(bus, motor_id, actuator, sleep=lambda s: wait(now() + s))
    except BusError as error:
        raise ProfileStopped(f"CAN bus error during enable ({_format_bus_error(error)})", []) from None
    rows = []
    elapsed = 0.0
    try:
        # Drain relaxed()'s pre-ENABLE Mode.RESET reply and confirm Mode.RUN before step 0 (NEON-R1-5).
        armed_at = now()
        enabled_state = None
        while enabled_state is None and now() - armed_at < ANSWER_WAIT:
            for frame in bus.receive():
                frame_faults = fault_frame_from(frame, motor_id)
                if frame_faults:
                    stopped = f"actuator fault: {', '.join(frame_faults)} during enable"
                    break
                state = feedback_from(frame, motor_id, actuator)
                if state is None:
                    continue
                if state.faults:
                    stopped = f"actuator fault: {', '.join(state.faults)} during enable"
                    break
                if not (
                    math.isfinite(state.position)
                    and math.isfinite(state.velocity)
                    and math.isfinite(state.torque)
                ):
                    stopped = (
                        f"actuator {motor_id} returned non-finite feedback during enable "
                        f"(position={state.position!r}, velocity={state.velocity!r}, torque={state.torque!r})"
                    )
                    break
                hot = overheated(state.temperature)
                if hot is not None:
                    stopped = f"{hot} during enable"
                    break
                if torque_stop is not None and abs(state.torque) > torque_stop:
                    stopped = f"measured torque {state.torque:+.1f} N·m passed {torque_stop:g} N·m during enable"
                    break
                if state.mode == rs.Mode.RUN:
                    enabled_state = state
            if stopped is not None or enabled_state is not None:
                break
            wait(now() + 1.0 / RATE_HZ)
        if stopped is None and enabled_state is None:
            stopped = f"actuator {motor_id} did not enter RUN mode within {ANSWER_WAIT:g} s"
        start = heard = now()
        step = 0
        while stopped is None and (elapsed := now() - start) < seconds:
            wanted = command(elapsed)
            capped = rs.Command(
                offset + wanted.position, wanted.velocity, wanted.kp, wanted.kd, min(max(wanted.torque, -limit), limit)
            )
            bus.send(rs.control(motor_id, capped, actuator.can))
            step += 1
            wait(start + step / RATE_HZ)
            newest = None
            for frame in bus.receive():
                frame_faults = fault_frame_from(frame, motor_id)
                if frame_faults:
                    stopped = f"actuator fault: {', '.join(frame_faults)} at {elapsed:.2f} s"
                    break
                state = feedback_from(frame, motor_id, actuator)
                if state is None:
                    continue
                if state.faults:
                    stopped = f"actuator fault: {', '.join(state.faults)} at {elapsed:.2f} s"
                    break
                if not (
                    math.isfinite(state.position)
                    and math.isfinite(state.velocity)
                    and math.isfinite(state.torque)
                ):
                    stopped = (
                        f"actuator {motor_id} returned non-finite feedback "
                        f"(position={state.position!r}, velocity={state.velocity!r}, torque={state.torque!r}) "
                        f"at {elapsed:.2f} s"
                    )
                    break
                if not math.isfinite(state.temperature):
                    stopped = f"{overheated(state.temperature)} at {elapsed:.2f} s"
                    break
                newest = state
                if torque_stop is not None and abs(state.torque) > torque_stop:
                    stopped = f"measured torque {state.torque:+.1f} N·m passed {torque_stop:g} N·m at {elapsed:.2f} s"
                    break
            if newest is not None:
                heard = now()
                if math.isfinite(newest.temperature) and math.isfinite(capped.torque):
                    rows.append((elapsed, capped.torque, newest.position, newest.velocity, newest.torque, newest.temperature))
                if stopped is None and newest.mode != rs.Mode.RUN:
                    stopped = f"actuator {motor_id} left RUN mode ({newest.mode.name}) at {elapsed:.2f} s"
                hot = overheated(newest.temperature)
                if hot is not None and stopped is None:
                    stopped = f"{hot} at {elapsed:.2f} s"
            elif stopped is None and now() - heard > FEEDBACK_QUIET:
                stopped = f"actuator {motor_id} stopped answering at {elapsed:.2f} s"
            if stopped is not None:
                break
    except KeyboardInterrupt:
        stopped = f"interrupted at {elapsed:.1f} s"
    except BusError as error:
        stopped = f"CAN bus error ({error}) at {elapsed:.2f} s"
    finally:
        cleanup_error = _stop_after_run(bus, motor_id, actuator)
        if cleanup_error is not None:
            stopped = cleanup_error if stopped is None else f"{stopped}; {cleanup_error}"
    if stopped is not None:
        raise ProfileStopped(stopped, rows)
    return rows


STEP_LEVELS = (0.05, 0.1, 0.2, 0.3)
"""The step test's torque steps, as shares of rated torque."""
STEP_SPEED_SHARE = 0.5
"""The commanded damping lets the largest step settle at this share of the no-load speed on a frictionless output."""


def step_damping(actuator: Actuator) -> float:
    """Damping gain for the step test, N·m·s/rad: light, so the free output stays bounded but still takes tens of
    milliseconds to settle. A fixed share of the frame's kd range gave the RS03 and RS06 2 N·m·s/rad: the output
    settled in 10 ms, five samples, and the fit had nothing to read the inertia from (Fable R3 R3-SW-13)."""
    return min(STEP_LEVELS[-1] * actuator.rated_torque / (STEP_SPEED_SHARE * actuator.no_load_speed), actuator.can.kd)


def step_profile(actuator: Actuator) -> Callable[[float], rs.Command]:
    """Torque steps of rising size, each followed by a rest, with light damping so the free output stays bounded."""
    damping = step_damping(actuator)

    def command(t: float) -> rs.Command:
        t_val = _finite_float(t, "step time")
        if t_val < 0.0:
            raise ValueError(f"step time must be finite and non-negative, not {t}")
        index, phase = divmod(t_val, 2.0)
        level = STEP_LEVELS[int(index) % len(STEP_LEVELS)] * actuator.rated_torque
        torque = level if phase < 0.5 else (-level if 1.0 <= phase < 1.5 else 0.0)
        return rs.Command(0.0, 0.0, 0.0, damping, torque)

    return command


SWEEP_AMPLITUDE = 0.3
"""Radians each side of where it starts that a sweep or soak commands."""
MIN_SWEEP_SECONDS = 0.1
"""Shortest duration (s) accepted for a position chirp sweep (50 samples at 500 Hz; rejects sub-5 ms durations before
enabling any actuator, Audit BEN-1)."""
MAX_BENCH_SECONDS = 7200.0
"""Longest duration (s, 2 h) accepted for a timed bench run (covers 30 min C4a/C4b soaks with headroom while rejecting
huge durations that would lose chirp precision or run indefinitely, Audit BEN-1)."""
SOAK_HZ = 0.5
"""C4a's loaded soak turns the lever at this one frequency. It soaks a bearing, it does not measure a response: 16.3 kg
clamped at 250 mm is about 1.1 kg.m2 about the axis, and 0.3 rad at 0.5 Hz needs about 3.3 N.m of it. The chirp to
1 Hz it replaces ran through a hung weight's own swing (R4-AC-3)."""
SOAK_RAMP = 5.0
"""Seconds over which the soak's swing grows at the start and dies at the end, so the load is never jerked."""


def _finite_float(value: Any, name: str) -> float:
    """Convert numeric `value` to a finite float, rejecting booleans, non-numbers, overflow ints, and NaN/Inf
    (CARBON-R7-5)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number, not {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, not {value}")
    return number


def sweep_angle(t: float, seconds: float, top: float = 8.0) -> float:
    """The sweep's target at time `t` in `[0, seconds]`: a chirp from 0.2 Hz to `top` Hz about zero."""
    t_val = _finite_float(t, "sweep time")
    sec_val = _finite_float(seconds, "sweep duration")
    top_val = _finite_float(top, "sweep top frequency")
    if sec_val <= 0.0:
        raise ValueError(f"sweep duration must be finite and positive, not {seconds}")
    if top_val <= 0.0:
        raise ValueError(f"sweep top frequency must be finite and positive, not {top}")
    if not (0.0 <= t_val <= sec_val):
        raise ValueError(f"sweep time must be in [0, {sec_val:g}], not {t}")
    k = (math.log(top_val) - math.log(0.2)) / sec_val
    if not math.isfinite(k):
        raise ValueError(f"sweep duration {seconds} overflows chirp rate for top frequency {top}")
    kt = k * t_val
    if not math.isfinite(kt) or kt > 700.0:
        raise ValueError(f"sweep time {t} exceeds numerical range for duration {seconds}")
    # Asymptotic limit expm1(kt) / k = t * (1 + kt/2 + O(kt^2)) avoids subnormal k*t underflow to 0.0 (CARBON-R7-5).
    if abs(kt) < 1e-8:
        phase = 2.0 * math.pi * 0.2 * t_val * (1.0 + 0.5 * kt)
    else:
        phase = 2.0 * math.pi * 0.2 * math.expm1(kt) / k
    if not math.isfinite(phase):
        raise ValueError(f"sweep phase overflows numerical range for time {t} and duration {seconds}")
    return SWEEP_AMPLITUDE * math.sin(phase)


def sweep_profile(actuator: Actuator, seconds: float, top: float = 8.0) -> Callable[[float], rs.Command]:
    """Position chirp from 0.2 to 8 Hz through the actuator's own position loop. Free output on X01 only: the gains
    are a fraction of the frame's range (200 N·m/rad on an RS03), and nothing here knows a joint's range. Run it with
    `about_start`, so the chirp is about where the output rests."""
    sec_val = _finite_float(seconds, "sweep duration")
    top_val = _finite_float(top, "sweep top frequency")
    if not (MIN_SWEEP_SECONDS <= sec_val <= MAX_BENCH_SECONDS):
        raise ValueError(
            f"sweep duration must be finite in [{MIN_SWEEP_SECONDS:g}, {MAX_BENCH_SECONDS:g}] s, not {seconds}"
        )
    if top_val <= 0.0:
        raise ValueError(f"sweep top frequency must be finite and positive, not {top}")

    def command(t: float) -> rs.Command:
        return rs.Command(sweep_angle(t, sec_val, top_val), 0.0, 0.04 * actuator.can.kp, 0.04 * actuator.can.kd, 0.0)

    return command


def free_sweep_stop(actuator: Actuator) -> float:
    """The measured torque that ends a free-output sweep, N·m: twice rated, and never over 0.8 of peak. Nothing can
    snag a free output, and at rated torque the stop ended a healthy RS02's sweep near its loop resonance, where the
    chirp alone asks for 6 N·m of the simulator's inertia (R4-AC-2)."""
    return min(2.0 * actuator.rated_torque, 0.8 * actuator.peak_torque)


def soak_angle(t: float, seconds: float) -> float:
    """The loaded soak's offset from the start angle at time `t`: a 0.5 Hz sine whose swing ramps in and out."""
    t_val = _finite_float(t, "soak time")
    sec_val = _finite_float(seconds, "soak duration")
    if sec_val <= 0.0:
        raise ValueError(f"soak duration must be finite and positive, not {seconds}")
    phase = 2.0 * math.pi * SOAK_HZ * t_val
    if not math.isfinite(phase):
        raise ValueError(f"soak time {t} exceeds numerical range")
    ramp = min(SOAK_RAMP, sec_val / 2.0)
    share = 1.0 if ramp <= 0.0 else max(0.0, min(1.0, t_val / ramp, (sec_val - t_val) / ramp))
    return share * SWEEP_AMPLITUDE * math.sin(phase)


def soak_profile(actuator: Actuator, seconds: float) -> Callable[[float], rs.Command]:
    """C4a: the sweep's gains at one slow frequency, for a lever with the proof-load clamped to it. Run it with
    `about_start` and a torque stop at the rated torque."""
    sec_val = _finite_float(seconds, "soak duration")
    if not (0.0 < sec_val <= MAX_BENCH_SECONDS):
        raise ValueError(f"soak duration must be finite in (0, {MAX_BENCH_SECONDS:g}] s, not {seconds}")

    def command(t: float) -> rs.Command:
        return rs.Command(soak_angle(t, sec_val), 0.0, 0.04 * actuator.can.kp, 0.04 * actuator.can.kd, 0.0)

    return command


@dataclass(frozen=True)
class Guard:
    """What a profile may do to an actuator that is in the robot. Every number comes from spec/ or lowlevel/safety.py."""

    joint: Joint
    torque: float
    """N·m. The most the drive is asked for, position term, damping term and feed-forward together."""
    speed: float
    """rad/s. Measured faster than this, the profile stops."""

    @property
    def lower(self) -> float:
        return self.joint.lower + LIMITS.position_margin

    @property
    def upper(self) -> float:
        return self.joint.upper - LIMITS.position_margin

    def refuses(self, low: float, high: float) -> str | None:
        """Why a profile that asks for joint angles from `low` to `high` may not start, or None."""
        joint = self.joint
        try:
            lo_val = _finite_float(low, "low")
            hi_val = _finite_float(high, "high")
        except ValueError:
            return f"{joint.code} {joint.name} profile range ({low!r} to {high!r}) must be finite numbers"
        if lo_val > hi_val:
            return f"{joint.code} {joint.name} profile range ({lo_val:+.2f} to {hi_val:+.2f}) is inverted"
        if lo_val < self.lower or hi_val > self.upper:
            return (
                f"{joint.code} {joint.name} may be commanded from {self.lower:+.2f} to {self.upper:+.2f} rad, and this "
                f"asks for {lo_val:+.2f} to {hi_val:+.2f}. Use nudge, which stays inside the range"
            )
        return None

    def stops(self, position: float, velocity: float) -> str | None:
        """Why the profile must stop now, from the joint's measured angle and speed, or None."""
        joint = self.joint
        try:
            pos_val = _finite_float(position, "position")
        except ValueError:
            return f"{joint.code} {joint.name} position reading is not finite ({position!r})"
        if not joint.lower - LIMITS.overtravel <= pos_val <= joint.upper + LIMITS.overtravel:
            return (
                f"{joint.code} {joint.name} reads {pos_val:+.2f} rad, outside its range {joint.lower:+.2f} to "
                f"{joint.upper:+.2f}. Zero it at its zero position first (docs/build.md section 6)"
            )
        try:
            vel_val = _finite_float(velocity, "velocity")
        except ValueError:
            return f"{joint.code} {joint.name} velocity reading is not finite ({velocity!r})"
        if abs(vel_val) > self.speed:
            return f"{joint.code} {joint.name} moved at {vel_val:+.1f} rad/s, over the {self.speed:.1f} rad/s limit"
        return None

    def target(self, wanted: float, position: float, velocity: float) -> float:
        """`wanted` held inside the joint's range and close enough to the measured angle that the drive's own loop,
        kp * (target - position) - kd * velocity, asks for no more than `torque`. Capping the feed-forward term alone
        would leave the position loop free to ask for the actuator's peak.

        The range wins over the torque: a joint moving fast toward a stop needs more than `torque` of braking, and
        holding its braking to `torque` put the target past the stop (Neon review 2026-12-02, M9). Clamped back to
        the range, the drive brakes harder instead, and `stops` ends the run on the speed."""
        joint = self.joint
        wanted = _finite_float(wanted, "wanted target")
        position = _finite_float(position, "measured position")
        velocity = _finite_float(velocity, "measured velocity")
        wanted = min(max(wanted, self.lower), self.upper)
        low = position + (joint.kd * velocity - self.torque) / joint.kp
        high = position + (joint.kd * velocity + self.torque) / joint.kp
        return min(max(min(max(wanted, low), high), self.lower), self.upper)


SWEEP_SPAN = (-SWEEP_AMPLITUDE, SWEEP_AMPLITUDE)
"""A sweep's offsets from its start angle."""


def nudge_guard(joint: Joint) -> Guard:
    """First motion: the standstill rating and FIRST_MOTION's speed limit."""
    return Guard(joint, joint.actuator.stall_torque, FIRST_MOTION.max_speed)


def sweep_guard(joint: Joint) -> Guard:
    """A sweep on a joint: what the supervisor itself would allow."""
    return Guard(joint, joint.torque_limit, LIMITS.speed_fraction * joint.actuator.no_load_speed)


def nudge_angle(t: float, start: float) -> float:
    """First motion: one slow sine about where the joint rests."""
    t_val = _finite_float(t, "nudge time")
    start_val = _finite_float(start, "nudge start")
    phase = 2.0 * math.pi * FIRST_MOTION.frequency * t_val
    if not math.isfinite(phase):
        raise ValueError(f"nudge time {t} exceeds numerical range")
    out = start_val + FIRST_MOTION.amplitude * math.sin(phase)
    if not math.isfinite(out):
        raise ValueError(f"nudge target overflows numerical range for start {start}")
    return out


ANSWER_WAIT = 0.5
"""Seconds to wait for an actuator's first feedback frame before a profile gives up."""
FEEDBACK_QUIET = 0.1
"""Seconds without feedback before a profile stops: a guarded one steers on the measured angle, and every one stops
on the measured torque and temperature."""


def overheated(temperature: float) -> str | None:
    """Why a profile must stop on the actuator's reported temperature, or None: the supervisor's own limit. The bench
    relied on the drive's fault at 135 to 145 C (Neon review 2026-12-02, M9)."""
    limit = LIMITS.temperature_trip
    if not math.isfinite(temperature):
        return f"temperature reading is not finite ({temperature})"
    if temperature > limit:
        return f"temperature {temperature:.0f} C, over the supervisor's {limit:.0f} C limit"
    return None


def run_guarded(
    bus: Bus,
    guard: Guard,
    wanted: Callable[[float, float], float],
    seconds: float,
    now: Clock = time.monotonic,
    sleep_until: Callable[[float], None] | None = None,
    span: tuple[float, float] | None = None,
) -> tuple[list[tuple[float, float, float, float, float, float]], str | None]:
    """Drive one joint that is in the robot toward `wanted(t, start angle)` for `seconds`, inside `guard`.

    Everything is in joint coordinates. The rows are (t, torque asked for, angle, speed, torque, temperature); the
    second value is why it stopped early, or None. It reads the joint's angle before it enables anything and refuses
    a joint that reads outside its range, or, with `span`, one whose range cannot take the profile's offsets from
    that angle (`guard.refuses`). Each tick steers on the newest feedback: the target is clamped by
    `Guard.target`, and `Guard.stops` ends the run. The actuator is stopped when it returns, however it returns.
    """
    sec_val = _finite_float(seconds, "seconds")
    if not (0.0 < sec_val <= MAX_BENCH_SECONDS):
        raise ValueError(f"seconds must be finite in (0, {MAX_BENCH_SECONDS:g}], not {seconds!r}")
    seconds = sec_val
    if span is not None:
        if isinstance(span, (str, bytes)) or not isinstance(span, Sequence) or len(span) != 2:
            raise ValueError(f"span must be a 2-tuple (low, high), not {span!r}")
        lo_s = _finite_float(span[0], "span[0]")
        hi_s = _finite_float(span[1], "span[1]")
        if lo_s > hi_s:
            raise ValueError(f"span lower bound {lo_s:g} exceeds upper bound {hi_s:g}")
        span = (lo_s, hi_s)
    wait = sleep_until or (lambda until: time.sleep(max(0.0, until - time.monotonic())))
    joint, actuator, sign = guard.joint, guard.joint.actuator, guard.joint.sign
    motor_id = joint.can_id

    def poll_all() -> tuple[list[rs.Feedback], tuple[str, ...]]:
        frames: list[rs.Feedback] = []
        faults: list[str] = []
        for frame in bus.receive():
            frame_faults = fault_frame_from(frame, motor_id)
            if frame_faults:
                faults.extend(frame_faults)
            fb = feedback_from(frame, motor_id, actuator)
            if fb is not None:
                if fb.faults:
                    faults.extend(fb.faults)
                frames.append(fb)
        return frames, tuple(dict.fromkeys(faults))

    def poll() -> tuple[rs.Feedback | None, tuple[str, ...]]:
        frames, faults = poll_all()
        return (frames[-1] if frames else None), faults

    try:
        bus.send(rs.stop(HOST_CAN_ID, motor_id, clear_faults=True))
        asked = now()
        state, _ = poll()
        while state is None and now() - asked < ANSWER_WAIT:
            wait(now() + 1.0 / RATE_HZ)
            state, _ = poll()
        if state is None:
            return [], f"actuator {motor_id} ({joint.code}) did not answer on this channel. Nothing was enabled"
        start_angle = sign * state.position
        refused = guard.stops(start_angle, sign * state.velocity) or overheated(state.temperature)
        if refused is None and not math.isfinite(state.torque):
            refused = f"{joint.code} {joint.name} torque reading is not finite ({state.torque!r})"
        if refused is None and span is not None:
            refused = guard.refuses(start_angle + span[0], start_angle + span[1])
        if refused is not None:
            return [], f"{refused}. Nothing was enabled"
        watchdog_ticks = rs.can_timeout_ticks(0.1)
        bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.CAN_TIMEOUT, watchdog_ticks))
        try:
            got_watchdog = read_parameter(
                bus, motor_id, rs.Param.CAN_TIMEOUT, now, lambda s: wait(now() + s), wait=ANSWER_WAIT
            )
        except rs.ReadFailed as error:
            return [], f"{error}. Nothing was enabled"
        if got_watchdog != watchdog_ticks:
            return [], (
                f"actuator {motor_id} ({joint.code}) did not confirm its CAN watchdog (0x7028 read {got_watchdog}, "
                f"expected {watchdog_ticks}). Nothing was enabled"
            )
    except BusError as error:
        return [], f"CAN bus error before enable ({_format_bus_error(error)}). Nothing was enabled"
    try:
        _enable_relaxed(bus, motor_id, actuator, sleep=lambda s: wait(now() + s))
    except BusError as error:
        return [], f"CAN bus error during enable ({_format_bus_error(error)})"
    rows = []
    elapsed = 0.0
    stopped: str | None = None
    try:
        # Drain relaxed()'s pre-ENABLE Mode.RESET reply and confirm Mode.RUN before step 0 (NEON-R1-5, NEON-R13-3,
        # CARBON-R13-1): check every feedback frame against guard.stops, overheated, and finite torque before sending
        # any active Type.CONTROL frame.
        armed_at = now()
        enabled_state = None
        while enabled_state is None and now() - armed_at < ANSWER_WAIT:
            frames, faults = poll_all()
            if faults:
                stopped = f"actuator fault: {', '.join(faults)}"
                break
            for fresh in frames:
                stopped = guard.stops(sign * fresh.position, sign * fresh.velocity) or overheated(fresh.temperature)
                if stopped is None and not math.isfinite(fresh.torque):
                    stopped = f"{joint.code} {joint.name} torque reading is not finite ({fresh.torque!r})"
                if stopped is not None:
                    break
                if fresh.mode == rs.Mode.RUN:
                    enabled_state = fresh
            if stopped is not None or enabled_state is not None:
                break
            wait(now() + 1.0 / RATE_HZ)
        if stopped is None and enabled_state is None:
            stopped = f"{joint.code} {joint.name} did not enter RUN mode within {ANSWER_WAIT:g} s"
        if stopped is None:
            assert enabled_state is not None
            state = enabled_state
            start = heard = now()
            step = 0
            while (elapsed := now() - start) < seconds:
                angle, speed = sign * state.position, sign * state.velocity
                target = guard.target(wanted(elapsed, start_angle), angle, speed)
                bus.send(rs.control(motor_id, rs.Command(sign * target, 0.0, joint.kp, joint.kd, 0.0), actuator.can))
                step += 1
                wait(start + step / RATE_HZ)
                frames, faults = poll_all()
                if faults:
                    stopped = f"actuator fault: {', '.join(faults)}"
                    break
                if not frames:
                    if now() - heard > FEEDBACK_QUIET:
                        stopped = f"{joint.code} {joint.name} stopped answering"
                        break
                    continue
                heard = now()
                newest: rs.Feedback | None = None
                for fb in frames:
                    if fb.mode != rs.Mode.RUN:
                        stopped = f"{joint.code} {joint.name} left RUN mode ({fb.mode.name})"
                        break
                    fb_angle, fb_speed = sign * fb.position, sign * fb.velocity
                    fb_stop = guard.stops(fb_angle, fb_speed) or overheated(fb.temperature)
                    if fb_stop is None and not math.isfinite(fb.torque):
                        fb_stop = f"{joint.code} {joint.name} torque reading is not finite ({fb.torque!r})"
                    newest = fb
                    if fb_stop is not None:
                        stopped = fb_stop
                        break
                if newest is None:
                    break
                state = newest
                angle, speed = sign * state.position, sign * state.velocity
                asked_torque = joint.kp * (target - angle) - joint.kd * speed
                if stopped is not None:
                    if (
                        math.isfinite(asked_torque)
                        and math.isfinite(angle)
                        and math.isfinite(speed)
                        and math.isfinite(state.torque)
                        and math.isfinite(state.temperature)
                    ):
                        rows.append((elapsed, asked_torque, angle, speed, sign * state.torque, state.temperature))
                    break
                rows.append((elapsed, asked_torque, angle, speed, sign * state.torque, state.temperature))
    except KeyboardInterrupt:
        stopped = f"interrupted at {elapsed:.1f} s"
    except BusError as error:
        stopped = f"CAN bus error ({error}) at {elapsed:.2f} s"
    finally:
        cleanup_error = _stop_after_run(bus, motor_id, actuator)
        if cleanup_error is not None:
            stopped = cleanup_error if stopped is None else f"{stopped}; {cleanup_error}"
    return rows, stopped


def hold_profile(
    actuator: Actuator, torque: float, seconds: float, clamped: bool = False
) -> Callable[[float], rs.Command]:
    """Hold the lever level against its weights: feed-forward torque plus a position loop.

    With `clamped` the bar is held against a stop (C4b) and there is no position loop, only the feed-forward and
    damping. A bar that cannot turn takes whatever the position loop asks: 1 degree off the stored zero added 3.5 N·m
    at the RS03's 200 N·m/rad, and an actuator that was not zeroed pushed at the drive's peak (R4-AC-5).

    If a weight slips off, the position loop catches the bar within torque / kp radians instead of letting
    the feed-forward spin it up. Zero the actuator with the bar level before running this.

    Raises ValueError for a hold longer than the vendor's standstill overload curve allows at that torque (capped
    at rated, as `run_profile` caps it): the drive would fault part way and the test could never pass. The stall
    torque holds indefinitely.

    The feed-forward ramps up over the first `HOLD_RAMP` seconds and down over the last, inside `seconds`: the run
    starts with the loaded bar resting on its block and ends by laying it back there, instead of `run_profile`'s
    closing stop dropping the weights (R3-AC-5).
    """
    torque_val = _finite_float(torque, "hold torque")
    sec_val = _finite_float(seconds, "hold duration")
    if sec_val <= 0.0:
        raise ValueError(f"hold duration must be finite and positive, not {seconds}")
    applied = min(abs(torque_val), actuator.rated_torque)
    allowed = allowed_seconds(actuator, applied)
    if sec_val > allowed:
        raise ValueError(
            f"{actuator.model} may hold {applied:.1f} N·m for {allowed:.0f} s at standstill, not {sec_val:.0f} s. "
            f"For a long hold use its stall torque, {actuator.stall_torque} N·m"
        )
    kp = 0.0 if clamped else hold_gain(actuator)
    ramp = min(HOLD_RAMP, sec_val / 2.0)
    ramped = math.copysign(applied, torque_val)  # the capped torque, so the ramp is not cut short by run_profile's cap (M9)

    def command(t: float) -> rs.Command:
        t_val = _finite_float(t, "hold time")
        share = 1.0 if ramp <= 0.0 else max(0.0, min(1.0, t_val / ramp, (sec_val - t_val) / ramp))
        return rs.Command(0.0, 0.0, kp, 0.02 * actuator.can.kd, ramped * share)

    return command


def hold_gain(actuator: Actuator) -> float:
    """The position gain of a hold with the weights hung, N·m/rad: 200 on the RS03."""
    return 0.04 * actuator.can.kp


def hold_start_limit(actuator: Actuator) -> float:
    """How far from the stored zero, rad, a hold with the weights hung may start: where its position loop asks for rated
    torque in the first frame. On the RS03 that is 0.1 rad, past the 0.03 rad of a 36 in bar resting on its block 15 mm
    below level (docs/build.md, C4); an actuator 30 degrees off its zero was asked for its peak at once (M9)."""
    return actuator.rated_torque / hold_gain(actuator)


HOLD_RAMP = 2.0
"""Seconds over which a hold's feed-forward torque rises at the start and falls at the end."""
THERMAL_MINUTES = 15.0
"""The time constant of X01 with an RS03 on it, about: at 10 minutes the plate is about half way to its final
temperature (R3-AC-6). A temperature rising at s C a minute has s x 15 C still to come."""
CLAMPED_STOP = 1.2
"""A clamped hold stops when the measured torque passes this many times the torque asked for."""


def settle_verdict(temperature: float, slope: float) -> str:
    """Whether a hold's temperature can be judged yet: where it is heading, the reported temperature plus the slope
    times THERMAL_MINUTES, against the supervisor's limit. A slope under 0.5 C a minute alone called a hold settled at
    104 C with 7.5 C still to come (R4-AC-10)."""
    limit = LIMITS.temperature_trip
    heading = temperature + max(slope, 0.0) * THERMAL_MINUTES
    if heading < limit:
        return f"settled: heading for {heading:.0f} C, under the {limit:.0f} C limit"
    if temperature >= limit:
        return f"FAIL: {temperature:.0f} C is at or over the {limit:.0f} C limit"
    return f"still rising: heading for {heading:.0f} C, over the {limit:.0f} C limit. Run to 30 minutes before judging"


def temperature_slope(rows: list[tuple[float, ...]], window: float = 120.0) -> float | None:
    """Reported temperature's rise over the last `window` seconds of a run, in C per minute: a least-squares line
    through the samples. None for a run shorter than the window."""
    if not rows or rows[-1][0] - rows[0][0] < window:
        return None
    recent = [(row[0], row[5]) for row in rows if row[0] >= rows[-1][0] - window]
    mean_t = sum(t for t, _ in recent) / len(recent)
    mean_c = sum(c for _, c in recent) / len(recent)
    spread = sum((t - mean_t) ** 2 for t, _ in recent)
    if spread == 0.0:
        return None
    return 60.0 * sum((t - mean_t) * (c - mean_c) for t, c in recent) / spread


HOLD_TOLERANCE = 0.10
"""C4: the torque the actuator reports while it holds the hanging weight must match the weight's moment this closely."""


def hold_summary(rows: list[tuple[float, ...]], torque: float, seconds: float, clamped: bool = False) -> str:
    """Reported torque over the later half of a hold's level stretch against the weight's moment, `--torque`. The bar
    is level because the actuator balances the weight, so its mean reported torque is its own estimate of that moment:
    a wrong torque constant shows here and nowhere in the step fit, which sees only reported torque (Fable R3 R3-AC-3).
    The ramps at each end are left out: with the ramp down in it a 20 s hold read 10% low (R4-AC-10).

    A `clamped` hold has no weight to compare with: the line then says how closely the drive applied what was asked."""
    ramp = min(HOLD_RAMP, seconds / 2.0)
    level = [abs(row[4]) for row in rows if ramp <= row[0] <= seconds - ramp]
    settled = level[len(level) // 2 :]
    if not settled or torque == 0.0:
        return "applied torque: no samples to judge" if clamped else "torque constant: no samples to judge"
    ratio = sum(settled) / len(settled) / abs(torque)
    verdict = "PASS" if abs(ratio - 1.0) <= HOLD_TOLERANCE else "FAIL"
    if clamped:
        return (
            f"{verdict} applied torque: the drive reported {ratio * abs(torque):.2f} N·m against the {abs(torque):.2f} "
            f"asked for, ratio {ratio:.2f} ({HOLD_TOLERANCE:.0%} allowed). The bar is clamped, so this says the drive "
            "applied its command; it does not check the torque constant"
        )
    return (
        f"{verdict} torque constant: reported {ratio * abs(torque):.2f} N·m against the weight's {abs(torque):.2f}, "
        f"ratio {ratio:.2f} ({HOLD_TOLERANCE:.0%} allowed). Valid only with the weights hung for exactly --torque "
        "and the bar level"
    )


def log_power(
    bus: Bus, seconds: float, now: Clock, sleep: Callable[[float], None]
) -> list[tuple[float, powerboard.Status]]:
    """Every status report the power board sends for `seconds`. It only listens, so it runs beside the daemon."""
    start = now()
    samples: list[tuple[float, powerboard.Status]] = []
    while (elapsed := now() - start) < seconds:
        for frame in bus.receive():
            status = powerboard.parse_status(frame)
            if status is not None:
                samples.append((elapsed, status))
        sleep(0.01)
    return samples


def power_summary(samples: list[tuple[float, powerboard.Status]], *, channel: str = "can4") -> str:
    if not samples:
        return (
            f"no status from the power board. Run `sysid.bench power-setup --channel {channel} --source bench` "
            f"(or `--source pack`) first, and check {channel} and its 120 ohm DIP."
        )
    statuses = [status for _, status in samples]
    volts = [s.battery_voltage for s in statuses]
    bus = [s.motor_voltage for s in statuses]
    amps = [s.current for s in statuses]
    faults = sorted({fault for s in statuses for fault in s.faults})
    return (
        f"{len(samples)} reports over {samples[-1][0]:.0f} s. Input {min(volts):.1f} to {max(volts):.1f} V, "
        f"motor bus {min(bus):.1f} to {max(bus):.1f} V. Current mean {sum(amps) / len(amps):.1f} A, "
        f"peak {max(amps):.1f} A. Faults: {', '.join(faults) or 'none'}"
    )


def write_power_log(samples: list[tuple[float, powerboard.Status]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["time", "input_volts", "motor_volts", "current", "temperature", "motor_power_on", "faults"]
        )
        for t, s in samples:
            writer.writerow(
                [
                    f"{t:.3f}",
                    s.battery_voltage,
                    s.motor_voltage,
                    s.current,
                    s.temperature,
                    int(s.motor_power_on),
                    ";".join(s.faults),
                ]
            )


def write_log(rows: list[tuple[float, ...]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "torque_command", "position", "velocity", "torque", "temperature"])
        writer.writerows(rows)


def read_parameter(
    bus: Bus, motor_id: int, param: rs.Param, now: Clock, sleep: Callable[[float], None], wait: float = 0.5
) -> float | int | None:
    """Ask one actuator for one parameter. Its reply's value, or None if it does not answer within `wait` seconds;
    rs.ReadFailed if it answers that the read failed. It only reads: C4 uses it to read the watchdog (0x7028) back
    after a power cut and VBUS (0x701C) through one."""
    bus.send(rs.read_param(HOST_CAN_ID, motor_id, param))
    deadline = now() + wait
    while now() < deadline:
        for frame in bus.receive():
            if rs.split_identifier(frame.can_id)[0] != rs.Type.READ_PARAM:
                continue
            try:
                who, got, value = rs.parse_param(frame)
            except rs.ReadFailed as failed:
                if (failed.motor_id, failed.index) == (motor_id, param):
                    raise
                continue
            except ValueError:
                continue
            if who == motor_id and got == param:
                return value
        sleep(0.005)
    return None


@dataclass(frozen=True)
class LimitTorqueCheck:
    """Result of C4's volatile RAM write/read-back echo check of Param.LIMIT_TORQUE (0x700B) in Mode.RESET
    (tk1-ctrl-16, CARBON-7, CARBON-R2-4, OPUS-R2-4). Passing only confirms the RAM register echoes the write, NOT
    that MIT Type.CONTROL enforces 0x700B."""

    before: float | None
    written: float
    read_back: float | None

    @property
    def took(self) -> bool:
        return (
            self.read_back is not None
            and math.isfinite(self.read_back)
            and math.isclose(self.read_back, self.written, abs_tol=0.05)
        )


class LimitNotRestored(RuntimeError):
    """Param.LIMIT_TORQUE (0x700B) could not be confirmed restored to its prior value (OPUS-R3-2)."""

    def __init__(self, reason: str, rows: list | None = None) -> None:
        super().__init__(reason)
        self.rows = list(rows) if rows else []


def _finite_nonneg(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) and val >= 0.0 else None


def _restore_limit_torque(
    bus: Bus,
    motor_id: int,
    before: float,
    now: Clock,
    sleep: Callable[[float], None],
) -> None:
    """Restore Param.LIMIT_TORQUE (0x700B) to `before` and verify read-back; raise loudly on any failure."""
    advice = f"Power-cycle actuator {motor_id} before running zero (SAVE would persist the test cap)"
    try:
        bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.LIMIT_TORQUE, before))
        sleep(ZERO_GAP)
        restored_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
    except KeyboardInterrupt:
        print(
            f"actuator {motor_id} LIMIT_TORQUE (0x700B) NOT RESTORED (restore interrupted while restoring "
            f"{before:g} N·m). {advice}",
            file=sys.stderr,
        )
        raise
    except BaseException as error:
        raise LimitNotRestored(
            f"actuator {motor_id} LIMIT_TORQUE (0x700B) NOT RESTORED (restore failed while restoring "
            f"{before:g} N·m: {type(error).__name__}: {error}). {advice}"
        ) from error
    restored = _finite_nonneg(restored_raw)
    if restored is None or not math.isclose(restored, before, abs_tol=0.05):
        raise LimitNotRestored(
            f"actuator {motor_id} LIMIT_TORQUE (0x700B) NOT RESTORED (restore failed: wrote {before:g} N·m, "
            f"read back {restored_raw!r}). {advice}"
        )


def check_limit_torque(
    bus: Bus,
    motor_id: int,
    actuator: Actuator,
    limit: float,
    now: Clock = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> LimitTorqueCheck:
    """C4 bench helper (tk1-ctrl-16, CARBON-7, CARBON-R2-4, OPUS-R2-4, OPUS-R3-8): confirm actuator answers STOP,
    verify a finite non-negative initial Param.LIMIT_TORQUE (0x700B) before writing anything, refuse a vacuous write
    equal to the current 0x700B, write volatile `limit` (never SAVE), read back RAM echo, and restore the exact prior
    `before` value with verified read-back.

    NOTE: This tests volatile RAM register read-back in Mode.RESET only. Proving whether MIT Type.CONTROL actually
    clamps output torque to 0x700B requires running `hold --clamped --drive-limit <L> --torque >=
    max(1.5 * L, L + 2.5 * max(0.15, 0.10 * L))` (via `run_drive_limit_hold`). Production arming does not write 0x700B
    automatically until C4 bench testing settles owner decision tk1-ctrl-16.
    """
    limit_val = _finite_float(limit, "limit torque")
    if not (0.0 < limit_val <= actuator.peak_torque):
        raise ValueError(
            f"limit torque must be finite in (0, {actuator.peak_torque:g}] N·m for {actuator.model}, not {limit}"
        )
    bus.send(rs.stop(HOST_CAN_ID, motor_id))
    if not answered(bus, motor_id, now, sleep):
        raise RuntimeError(f"actuator {motor_id} did not answer on this channel, nothing written")
    before_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
    before = _finite_nonneg(before_raw)
    if before is None:
        raise RuntimeError(
            f"actuator {motor_id} did not return a valid initial LIMIT_TORQUE (0x700B: {before_raw!r}); nothing written"
        )
    if math.isclose(limit_val, before, abs_tol=0.05):
        raise ValueError(
            f"nothing written: pick a --torque different from the current 0x700B ({before:g} N·m)"
        )
    bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.LIMIT_TORQUE, limit_val))
    try:
        sleep(ZERO_GAP)
        after_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
        read_back = _finite_nonneg(after_raw)
    finally:
        _restore_limit_torque(bus, motor_id, before, now, sleep)
    return LimitTorqueCheck(before, limit_val, read_back)


MIN_DRIVE_LIMIT_SECONDS = 2.0 * HOLD_RAMP + 1.0
"""Minimum duration (s) for `hold --clamped --drive-limit`: two ramps plus >= 1 s steady-state plateau (CARBON-R3-3)."""


def _drive_limit_tol(drive_limit: float) -> float:
    """Acceptance band (N·m) around `drive_limit` when judging MIT 0x700B enforcement."""
    return max(0.15, HOLD_TOLERANCE * drive_limit)


DRIVE_LIMIT_TORQUE_RULE = "max(1.5 * L, L + 2.5 * max(0.15, 0.10 * L))"
"""Documented and enforced minimum effective `--torque` (N·m) for `hold --clamped --drive-limit L` (OPUS-R4-5)."""


def _min_drive_limit_torque(drive_limit: float) -> float:
    """Minimum effective commanded torque (N·m) needed to separate clamped output from an unclamped drive
    with up to HOLD_TOLERANCE torque-constant error (NEON-R3-2)."""
    return max(1.5 * drive_limit, drive_limit + 2.5 * _drive_limit_tol(drive_limit))


NO_CLAMPED_ADAPTER = frozenset({"EL05"})
"""Actuator models with no X01+X02 clamped-bar bench adapter (`cad/bench.py`, `docs/build.md` C4)."""


def _fmt_drive_limit_torque(value: float) -> str:
    """Format a minimum torque threshold by rounding UP at 1e-6 N·m without `:g` 6-sig-fig truncation so the printed
    threshold is never below the enforced minimum (OPUS-R4-5, OPUS-R5-7)."""
    rounded = math.ceil(value * 1_000_000.0 - 1e-6) / 1_000_000.0
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def _fmt_torque_exact(value: float) -> str:
    """Format a torque value up to 6 decimals without `:g` 6-sig-fig truncation."""
    return f"{round(value, 6):.6f}".rstrip("0").rstrip(".")


def _max_testable_drive_limit(rated: float) -> float:
    """Largest `--drive-limit` L (rounded down to 0.01 N·m) whose `_min_drive_limit_torque(L) <= rated` (OPUS-R5-5)."""
    raw = rated / 1.5 if rated >= 1.125 else max(0.0, rated - 0.375)
    return math.floor(raw * 100.0 + 1e-9) / 100.0


def _drive_limit_advice(limit: float) -> str:
    """Recommended `hold --clamped --drive-limit` command with exact minimum `--torque` for `limit` (OPUS-R4-5)."""
    return (
        f"hold --clamped --drive-limit {_fmt_torque_exact(limit)} "
        f"--torque >={_fmt_drive_limit_torque(_min_drive_limit_torque(limit))}"
    )


def _limit_torque_followup(check: LimitTorqueCheck, actuator: Actuator) -> str:
    """Honest follow-up guidance after `limit-torque-test`: prints a runnable `hold --clamped --drive-limit` command
    only when the write took, the model has a clamped-bar adapter, and the required minimum torque fits within
    `actuator.rated_torque` (OPUS-R5-5)."""
    if not check.took:
        return "restored; register did not echo the write, so no clamped MIT hold follow-up"
    if actuator.model in NO_CLAMPED_ADAPTER:
        return (
            f"restored; {actuator.model} has no clamped-bar bench adapter (cad/bench.py), "
            "so no clamped hold follow-up at C4"
        )
    min_torque = _min_drive_limit_torque(check.written)
    fmt_min = _fmt_drive_limit_torque(min_torque)
    if float(fmt_min) > actuator.rated_torque + 1e-9:
        max_l = _max_testable_drive_limit(actuator.rated_torque)
        return (
            f"restored; no clamped hold follow-up at {_fmt_torque_exact(check.written)} N·m because "
            f"{actuator.model} rated torque is {actuator.rated_torque:g} N·m < {fmt_min} N·m required "
            f"(largest testable --drive-limit is <= {max_l:g} N·m)"
        )
    return f"restored; run `{_drive_limit_advice(check.written)}` to test MIT clamping"


def drive_limit_summary(rows: list[tuple[float, ...]], asked: float, drive_limit: float, seconds: float) -> str:
    """Judge whether MIT Type.CONTROL actually enforced volatile Param.LIMIT_TORQUE (0x700B) during a clamped hold
    commanding >= max(1.5 * drive_limit, drive_limit + 2.5 * tol) against the stop (tk1-ctrl-16, OPUS-R2-5, NEON-R3-2)."""
    tol = _drive_limit_tol(drive_limit)
    if abs(asked) <= drive_limit + 2.0 * tol:
        return (
            f"INCONCLUSIVE MIT 0x700B enforcement: commanded torque {abs(asked):.2f} N·m is too close to "
            f"limit {drive_limit:g} N·m (tol +/-{tol:.2f} N·m) to separate clamped from unclamped"
        )
    ramp = min(HOLD_RAMP, seconds / 2.0)
    level = [abs(row[4]) for row in rows if ramp <= row[0] <= seconds - ramp]
    settled = level[len(level) // 2 :]
    if not settled:
        return "INCONCLUSIVE MIT 0x700B enforcement: no level samples to judge"
    mean_torque = sum(settled) / len(settled)
    peak_torque = max(level)
    if peak_torque <= drive_limit + tol and mean_torque >= drive_limit - tol:
        return (
            f"ENFORCED MIT 0x700B: reported torque held at mean {mean_torque:.2f} N·m (peak {peak_torque:.2f}, "
            f"limit {drive_limit:g} +/-{tol:.2f} N·m) while commanding {abs(asked):.2f} N·m. "
            "Confirm the external scale/load moment tops out at the same limit"
        )
    if peak_torque > drive_limit + tol:
        return (
            f"NOT ENFORCED MIT 0x700B: reported torque reached peak {peak_torque:.2f} N·m (mean {mean_torque:.2f}) "
            f"past limit {drive_limit:g} N·m while commanding {abs(asked):.2f} N·m"
        )
    return (
        f"INCONCLUSIVE MIT 0x700B enforcement: reported torque reached mean {mean_torque:.2f} N·m "
        f"(peak {peak_torque:.2f}), below limit {drive_limit:g} N·m — check bar stop / clamping"
    )


def run_drive_limit_hold(
    bus: Bus,
    motor_id: int,
    actuator: Actuator,
    torque: float,
    drive_limit: float,
    seconds: float,
    now: Clock = time.monotonic,
    sleep_until: Callable[[float], None] | None = None,
) -> tuple[list[tuple[float, float, float, float, float, float]], str]:
    """C4 MIT Type.CONTROL enforcement test for Param.LIMIT_TORQUE (0x700B, tk1-ctrl-16, OPUS-R2-5, NEON-R3-2,
    CARBON-R3-3): confirm prior 0x700B, write volatile `drive_limit` (never SAVE), confirm read-back, run a clamped
    hold commanding >= _min_drive_limit_torque(drive_limit) against the stop, ALWAYS restore prior 0x700B with verified
    read-back (never masking ProfileStopped or losing partial rows), and return (rows, verdict)."""
    drive_limit_val = _finite_float(drive_limit, "drive limit")
    if not (0.0 < drive_limit_val <= actuator.peak_torque):
        raise ValueError(
            f"drive limit must be finite in (0, {actuator.peak_torque:g}] N·m for {actuator.model}, not {drive_limit}"
        )
    torque_val = _finite_float(torque, "hold torque")
    seconds_val = _finite_float(seconds, "drive-limit hold duration")
    if seconds_val < MIN_DRIVE_LIMIT_SECONDS - 1e-9:
        raise ValueError(
            f"drive-limit hold needs --seconds >= {MIN_DRIVE_LIMIT_SECONDS:g} s "
            f"(two {HOLD_RAMP:g} s ramps plus >= 1 s steady plateau), not {seconds}"
        )
    asked = min(abs(torque_val), actuator.rated_torque)
    min_torque = _min_drive_limit_torque(drive_limit_val)
    if asked < min_torque - 1e-9:
        raise ValueError(
            f"commanded hold torque ({_fmt_torque_exact(asked)} N·m, capped at rated {actuator.rated_torque:g}) must be at least "
            f"{_fmt_drive_limit_torque(min_torque)} N·m for --drive-limit {_fmt_torque_exact(drive_limit_val)} N·m "
            f"(tol +/-{_drive_limit_tol(drive_limit_val):.2f} N·m) to separate clamped from unclamped"
        )
    profile = hold_profile(actuator, torque_val, seconds_val, clamped=True)
    wait = sleep_until or (lambda until: time.sleep(max(0.0, until - time.monotonic())))

    def sleep(dt: float) -> None:
        wait(now() + dt)

    bus.send(rs.stop(HOST_CAN_ID, motor_id))
    if not answered(bus, motor_id, now, sleep):
        raise RuntimeError(f"actuator {motor_id} did not answer on this channel, nothing written")
    before_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
    before = _finite_nonneg(before_raw)
    if before is None:
        raise RuntimeError(
            f"actuator {motor_id} did not return a valid initial LIMIT_TORQUE (0x700B: {before_raw!r}); nothing written"
        )
    if before <= max(drive_limit_val, asked) + 0.05:
        raise ValueError(
            f"nothing written: current 0x700B ({before:g} N·m) is already at or below the test torque "
            f"({asked:g} N·m) / --drive-limit ({drive_limit_val:g} N·m); power-cycle the actuator to clear any "
            "stale 0x700B cap or pick a lower --drive-limit and --torque"
        )
    bus.send(rs.write_param(HOST_CAN_ID, motor_id, rs.Param.LIMIT_TORQUE, drive_limit_val))
    rows: list[tuple[float, float, float, float, float, float]] = []
    stopped_exc: ProfileStopped | None = None
    primary_exc: BaseException | None = None
    try:
        sleep(ZERO_GAP)
        after_raw = read_parameter(bus, motor_id, rs.Param.LIMIT_TORQUE, now, sleep)
        read_back = _finite_nonneg(after_raw)
        if read_back is None or not math.isclose(read_back, drive_limit_val, abs_tol=0.05):
            raise RuntimeError(
                f"actuator {motor_id} did not accept LIMIT_TORQUE (0x700B) = {drive_limit_val:g} N·m "
                f"(read back {after_raw!r}); nothing enabled"
            )
        rows = run_profile(
            bus,
            motor_id,
            actuator,
            profile,
            seconds_val,
            now=now,
            sleep_until=wait,
            torque_stop=CLAMPED_STOP * asked,
        )
    except ProfileStopped as exc:
        stopped_exc = exc
    except BaseException as exc:
        primary_exc = exc
    try:
        _restore_limit_torque(bus, motor_id, before, now, sleep)
    except KeyboardInterrupt as interrupted:
        kept = stopped_exc.rows if stopped_exc is not None else rows
        if kept:
            interrupted.rows = kept  # type: ignore[attr-defined]
        if stopped_exc is not None:
            print(f"STOPPED: {stopped_exc}", file=sys.stderr)
        raise
    except BaseException as restore_err:
        if stopped_exc is not None:
            raise ProfileStopped(f"{stopped_exc}; ALSO {restore_err}", stopped_exc.rows) from None
        if primary_exc is not None:
            raise LimitNotRestored(f"{primary_exc}; ALSO {restore_err}", rows=rows) from primary_exc
        if isinstance(restore_err, LimitNotRestored):
            raise LimitNotRestored(str(restore_err), rows=rows) from restore_err.__cause__
        raise LimitNotRestored(str(restore_err), rows=rows) from restore_err
    if stopped_exc is not None:
        raise stopped_exc
    if primary_exc is not None:
        raise primary_exc
    return rows, drive_limit_summary(rows, asked, drive_limit_val, seconds_val)


IMU_PERIOD = 0.005
"""Seconds between the bridge's packets: 200 Hz (lowlevel/imu.py)."""
IMU_RATE = (195.0, 205.0)
"""Packets per second C3b accepts."""
IMU_READ_TIMEOUT = 0.002
"""Serial read timeout for imu-log, under half a packet period, so a read never spans two packets' arrivals."""
IMU_GAP_USUAL = 0.008
"""A gap between packets longer than this is a late or missing packet: the period is 5 ms and a lost packet makes 10."""
IMU_GAP_LIMIT = 0.020
"""C3b fails on any gap longer than this: three packets missing in a row, or the bridge stalled."""
IMU_USUAL_SHARE = 0.999
"""C3b needs at least this share of the arrival gaps under IMU_GAP_USUAL."""
IMU_BURST = 2
"""A read that completes more packets than this is a burst: a backlog delivered at once after a stall. Two in one
read is ordinary scheduling jitter."""
IMU_GYRO_SHARE = 0.95
"""C3b, with the board turned by hand: at least this share of packets carry a gyro reading that differs from the
packet before. A gyro report lost or late in the bridge repeats the last one (Fable R4 R4-SN-5)."""


def read_arrived(port) -> bytes:
    """What the port holds now; with nothing waiting, the next byte or nothing after the port's timeout. A read of a
    fixed 256 bytes waits out its whole timeout at 6,800 bytes a second, so every packet in it got one late stamp."""
    return port.read(max(1, port.in_waiting))


def stamp_packets(
    packets: list[imu_link.Packet], arrival: float, previous: float | None
) -> list[tuple[float, imu_link.Packet]]:
    """One time per packet. The newest in a read arrived at `arrival`; each one before it in the same read is put one
    packet period earlier, but never at or before `previous`, the stamp of the packet before this read."""
    stamps = [arrival - IMU_PERIOD * (len(packets) - 1 - index) for index in range(len(packets))]
    for index, stamp in enumerate(stamps):
        floor = previous if index == 0 else stamps[index - 1]
        if floor is not None and stamp <= floor:
            stamps[index] = min(arrival, floor + 1.0e-4)
    return list(zip(stamps, packets, strict=True))


Arrivals = list[tuple[float, int]]
"""When each read that completed a packet returned, and how many packets it completed."""


def log_imu(port, seconds: float, now: Clock) -> tuple[list[tuple[float, imu_link.Packet]], int, Arrivals]:
    """Every packet the IMU bridge sends for `seconds`, each with its own stamp; how many failed their CRC; and the
    arrivals. `port` is an open serial port with a timeout of IMU_READ_TIMEOUT.

    The stamps put the packets of one read a period apart, which is right for their ages and hides a stall: a 45 ms
    hole followed by its backlog stamped as nine packets 5 ms apart and logged 'longest gap 5 ms'. The arrivals are
    what the gap line is judged on (Fable R4 R4-SN-4)."""
    parser = imu_link.Parser()
    start = now()
    samples: list[tuple[float, imu_link.Packet]] = []
    arrivals: Arrivals = []
    while now() - start < seconds:
        data = read_arrived(port)
        packets = parser.feed(data) if data else []
        if packets:
            arrived = now() - start
            arrivals.append((arrived, len(packets)))
            samples += stamp_packets(packets, arrived, samples[-1][0] if samples else None)
    return samples, parser.dropped, arrivals


def arrival_stats(arrivals: Arrivals) -> tuple[float, float, int]:
    """The longest time between two reads that completed a packet, the share of those gaps under IMU_GAP_USUAL, and
    the number of bursts."""
    gaps = [b - a for (a, _), (b, _) in zip(arrivals, arrivals[1:], strict=False)]
    if not gaps:
        return 0.0, 1.0, 0
    usual = sum(1 for gap in gaps if gap < IMU_GAP_USUAL) / len(gaps)
    return max(gaps), usual, sum(1 for _, count in arrivals if count > IMU_BURST)


def turned(samples: list[tuple[float, imu_link.Packet]]) -> tuple[float, float]:
    """Radians the board turned over the log, counted two ways: the angle between each quaternion and the next,
    summed, and the gyro's speed times each packet's interval, summed. They agree when the gyro is the one that
    belongs to its quaternion."""
    by_quaternion = by_gyro = 0.0
    for (t0, a), (t1, b) in zip(samples, samples[1:], strict=False):
        dot = abs(sum(x * y for x, y in zip(a.quaternion, b.quaternion, strict=True)))
        by_quaternion += 2.0 * math.acos(min(1.0, dot))
        by_gyro += math.sqrt(sum(v * v for v in b.gyro)) * (t1 - t0)
    return by_quaternion, by_gyro


def imu_passes(samples: list[tuple[float, imu_link.Packet]], dropped: int, arrivals: Arrivals) -> bool:
    """C3b's 30-minute line, as docs/build.md gives it: rate, nothing lost, and the arrival gaps."""
    span = samples[-1][0] - samples[0][0] if samples else 0.0
    if len(samples) < 2 or span <= 0.0:  # packets stamped at one instant divided by zero (M9 #14)
        return False
    rate = (len(samples) - 1) / span
    lost = sum((b.sequence - a.sequence - 1) % 256 for (_, a), (_, b) in zip(samples, samples[1:], strict=False))
    longest, usual, bursts = arrival_stats(arrivals)
    return (
        IMU_RATE[0] <= rate <= IMU_RATE[1]
        and lost == 0
        and dropped == 0
        and longest < IMU_GAP_LIMIT
        and usual >= IMU_USUAL_SHARE
        and bursts == 0
    )


def imu_summary(samples: list[tuple[float, imu_link.Packet]], dropped: int, arrivals: Arrivals) -> str:
    if len(samples) < 2:
        return "no packets from the IMU bridge: check the port, the flash and the udev rule (docs/software.md)"
    times = [t for t, _ in samples]
    span = times[-1] - times[0]
    if span <= 0.0:
        return f"FAIL: {len(samples)} packets, all stamped at {times[0]:.3f} s: too short a log to judge. Log for longer"
    lost = sum((b.sequence - a.sequence - 1) % 256 for (_, a), (_, b) in zip(samples, samples[1:], strict=False))
    longest, usual, bursts = arrival_stats(arrivals)
    pressed = sum(1 for _, p in samples if p.estop)
    running = sum(1 for _, p in samples if p.rc_run)
    hot = sum(1 for _, p in samples if p.resistor_hot)
    moved = sum(1 for (_, a), (_, b) in zip(samples, samples[1:], strict=False) if a.gyro != b.gyro) / (len(samples) - 1)
    by_quaternion, by_gyro = turned(samples)
    return (
        f"{'PASS' if imu_passes(samples, dropped, arrivals) else 'FAIL'}: {len(samples)} packets over {span:.1f} s, "
        f"{(len(samples) - 1) / span:.0f} per second, {lost} lost by sequence, {dropped} failed CRC, "
        f"longest arrival gap {longest * 1000:.0f} ms, {usual:.2%} of arrival gaps under {IMU_GAP_USUAL * 1000:.0f} ms, "
        f"{bursts} bursts (reads that completed more than {IMU_BURST} packets), e-stop flag set in {pressed}, "
        f"run flag set in {running}, cutoff 1 hot flag set in {hot}. Gyro changed in {moved:.1%} of packets ({IMU_GYRO_SHARE:.0%} needed "
        f"while the board is turned by hand); turned "
        f"{math.degrees(by_quaternion):.0f} degrees by the quaternion and {math.degrees(by_gyro):.0f} by the gyro"
    )


def write_imu_log(samples: list[tuple[float, imu_link.Packet]], path: Path, arrivals: Arrivals) -> None:
    """`time` is each packet's own stamp; `arrived` is when the read that completed it returned, the same for every
    packet of one read."""
    arrived = [time for time, count in arrivals for _ in range(count)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["time", "arrived", "sequence", "estop", "rc_run", "hot", "qw", "qx", "qy", "qz", "gx", "gy", "gz"]
        )
        for (t, p), came in zip(samples, arrived, strict=True):
            flags = [int(p.estop), int(p.rc_run), int(p.resistor_hot)]
            writer.writerow([f"{t:.4f}", f"{came:.4f}", p.sequence, *flags, *p.quaternion, *p.gyro])


def log_board_frames(
    bus: Bus, seconds: float, now: Clock, sleep: Callable[[float], None]
) -> list[tuple[float, Frame]]:
    """Every frame on the power board's channel for `seconds`, raw. It only listens."""
    start = now()
    samples: list[tuple[float, Frame]] = []
    while (elapsed := now() - start) < seconds:
        samples += [(elapsed, frame) for frame in bus.receive()]
        sleep(0.002)
    return samples


def status_bits(frame: Frame) -> int | None:
    """Bytes 5 to 7 of a status report as one number, low byte first, as parse_status assumes. None for other frames."""
    if (frame.can_id >> 24) & 0x1F != powerboard.Type.STATUS:
        return None
    return int.from_bytes(frame.data[5:8], "little")


def bit_changes(samples: list[tuple[float, Frame]]) -> list[tuple[float, int, bool]]:
    """(time, bit, new value) for every status bit that flips between consecutive reports: which raw bit follows
    VMBUS off and on, and whether the same bit follows an e-stop cut (build.md C1)."""
    changes = []
    last = None
    for t, frame in samples:
        bits = status_bits(frame)
        if bits is None:
            continue
        if last is not None:
            changes += [(t, bit, bool(bits >> bit & 1)) for bit in range(24) if (bits ^ last) >> bit & 1]
        last = bits
    return changes


def board_summary(samples: list[tuple[float, Frame]], *, channel: str = "can4") -> str:
    reports = sum(1 for _, frame in samples if status_bits(frame) is not None)
    if not reports:
        return (
            f"no status reports from the power board. Run `sysid.bench power-setup --channel {channel} --source bench` "
            f"(or `--source pack`) first, and check {channel} and its 120 ohm DIP."
        )
    flips = ", ".join(f"bit {bit} {'on' if value else 'off'} at {t:.2f} s" for t, bit, value in bit_changes(samples))
    return f"{len(samples)} frames, {reports} status reports. Status bits that changed: {flips or 'none'}"


def write_board_log(samples: list[tuple[float, Frame]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "type", "can_id", "data", "status_bits_23_to_0"])
        for t, frame in samples:
            bits = status_bits(frame)
            kind = (frame.can_id >> 24) & 0x1F
            shown = "" if bits is None else f"{bits:024b}"
            writer.writerow([f"{t:.4f}", kind, f"{frame.can_id:08X}", frame.data.hex(), shown])


STOPS_RELEASED_WORD = "released"


class _DaemonReleased:
    """Stop check through a running daemon, carrying its live session `VOLTS_ORDER` proof for `powerboard.power_on`."""

    def __init__(self, link) -> None:
        self._link = link
        self.volts_order_verified = False

    def __call__(self) -> bool:
        self.volts_order_verified = False
        try:
            status = self._link.call("status")
        except RuntimeError:
            return False
        if status.get("emergency_stop") is not False:
            return False
        if status.get("resistor_hot") is True:
            raise powerboard.ResistorHot
        battery_cut = status.get("battery_cut")
        if battery_cut:
            raise powerboard.PackLow(str(battery_cut))
        board = status.get("power_board")
        if isinstance(board, Mapping):
            raw_volts = status.get("battery_volts")
            raw_age = status.get("battery_age")
            volts = float(raw_volts) if powerboard.is_finite_number(raw_volts) else None
            age = float(raw_age) if powerboard.is_finite_number(raw_age) else None
            fresh = age is not None and 0.0 <= age <= LIMITS.battery_timeout
            if board.get("telemetry_latched") is True:
                raise powerboard.PackLow(
                    "daemon reports untrusted battery telemetry: power-board VOLTS_ORDER fault is latched "
                    "for this session. Motor power stays off"
                )
            if board.get("voltage_untrusted") is True:
                reason = board.get("voltage_untrusted_reason")
                if reason:
                    raise powerboard.PackLow(
                        f"daemon reports untrusted battery telemetry: {reason}. Motor power stays off"
                    )
                if (
                    board.get("volts_order_unproven") is not False
                    and fresh
                    and volts is not None
                    and powerboard.PACK_LOW <= volts <= powerboard.VOLTS_RANGE[1]
                ):
                    swapped = powerboard.swapped_low_voltage(volts, powerboard.PACK_LOW)
                    if swapped is None:
                        return status.get("resistor_hot") is False
                    raise powerboard.PackLow(
                        f"daemon reports untrusted battery telemetry: pack reads {volts:.1f} V, which matches a "
                        f"byte-swapped {swapped:.1f} V input (under {powerboard.PACK_LOW:.1f} V) before "
                        "VOLTS_ORDER is confirmed. Motor power stays off"
                    )
                raise powerboard.PackLow(
                    "daemon reports untrusted battery telemetry: "
                    "power-board voltage telemetry is untrusted (VOLTS_ORDER unconfirmed). Motor power stays off"
                )
            if (
                board.get("volts_order_unproven") is not True
                and fresh
                and volts is not None
                and powerboard.VOLTS_RANGE[0] <= volts <= powerboard.VOLTS_RANGE[1]
            ):
                self.volts_order_verified = True
        return status.get("resistor_hot") is False


def daemon_released(link) -> Callable[[], bool]:
    """The stop check through a running daemon. It owns the IMU bridge's port, so its `status` is the one reader of
    the e-stop and RC flags. No answer, or no flag, counts as a stop. A hot dump resistor (cutoff 1, its own flag since
    Fable R3 R3-PW-6), a latched `battery_cut`, or untrusted power-board voltage telemetry (session latch, active OOR
    recovery, stale/missing reading, or an unproven byte-swap alias below `PACK_LOW`) also holds the clear. When the
    daemon reports trusted, fresh, in-range telemetry, the returned checker exposes `volts_order_verified=True` so
    `powerboard.power_on` shares the daemon's active session `VOLTS_ORDER` proof across `< PACK_LOW` swap aliases."""
    return _DaemonReleased(link)


# How long the bridge must read released before motor power may come on: twice the packets the reader counts before
# it calls the cutoff hot. A fresh port may hand over packets the USB layer held from before it opened; one that says
# cool cannot hold this long against an open cutoff (Neon re-check 2026-12-02, tk1-control-1 F1).
RELEASE_HOLD = 2 * LIMITS.resistor_hot_packets * imu_link.PACKET_PERIOD


def bridge_released(reader, now: Callable[[], float], sleep: Callable[[float], None], wait: float = 1.0) -> bool:
    """With no daemon: True once the bridge has reported the e-stop released, the transmitter at run and the dump
    resistor's cutoff 1 closed (Fable R3 R3-PW-6) for RELEASE_HOLD without a break, within `wait` seconds. A bridge
    that has gone quiet reads as a stop (`SerialReader.estop`). With both stops released and only the cutoff open it
    raises ResistorHot, so the refusal names the cutoff (Fable R4 R4-PW-9)."""
    deadline = now() + wait
    since = None
    while now() < deadline:
        if not reader.estop() and not reader.resistor_hot():
            since = now() if since is None else since
            if now() - since >= RELEASE_HOLD:
                return True
        else:
            since = None
        sleep(0.01)
    if not reader.estop() and reader.resistor_hot():
        raise powerboard.ResistorHot
    return False


def refusal(stop: powerboard.StopActive) -> str:
    """What a power command prints when a stop check refuses it: the stop, and the advice that fits that stop."""
    advice = "" if isinstance(stop, powerboard.ResistorHot) else (
        " Release the e-stop, switch the transmitter on and to run, then run it again."
    )
    return f"refused, nothing sent: {stop}.{advice}"


def switch_on(
    bus: Bus,
    imu_port: str,
    no_bridge: bool,
    *,
    clear_faults: bool = False,
    restart: bool = False,
    settle: float = 0.5,
    channel: str = "can4",
) -> powerboard.Status | None:
    """power-clear, power-vmbus on and power-restart: powerboard.power_on behind the stop check, exiting with the
    refusal. power-vmbus on and power-restart once asked the stops here and then sent their frame without the
    flat-pack check (Neon review 2026-12-02, M9)."""
    stops_released, close = stop_check(imu_port, no_bridge)
    try:
        return powerboard.power_on(
            bus,
            time.monotonic,
            time.sleep,
            stops_released=stops_released,
            clear_faults=clear_faults,
            restart=restart,
            settle=settle,
            channel=channel,
        )
    except powerboard.StopActive as stop:
        raise SystemExit(refusal(stop)) from None
    except powerboard.PowerRefused as refused:
        raise SystemExit(f"refused, nothing sent: {refused}.") from None
    finally:
        close()


def operator_confirms(ask: Callable[[str], str] = input) -> bool:
    """Before C6 there is no bridge to read: the operator checks both stops by eye and types the word."""
    answer = ask(
        f"Is the e-stop released and the transmitter on and at run? Type '{STOPS_RELEASED_WORD}' to clear: "
    )
    return answer.strip().lower() == STOPS_RELEASED_WORD


def confirmed_once(ask: Callable[[], bool]) -> Callable[[], bool]:
    """The operator's word for one command: power_on asks the stops twice, which a live reader answers fresh each time,
    but the operator was asked to type the word twice in a row and piped input ran out (Neon re-check 2026-12-02,
    tk1-control-3 R3-2). A refusal is not remembered."""
    said = False

    def check() -> bool:
        nonlocal said
        said = said or ask()
        return said

    return check


def stop_check(imu_port: str, no_bridge: bool) -> tuple[Callable[[], bool], Callable[[], None]]:
    """The check power-clear runs before it sends anything, and how to close what it opened. A running daemon first,
    because it holds the bridge's port and a second reader would split its bytes; then the bridge itself; the
    operator's word only with --no-bridge."""
    from lowlevel.client import DaemonNotAnswering, TcpLink

    try:
        link = TcpLink()
    except DaemonNotAnswering:
        pass
    else:
        return daemon_released(link), link.close
    if no_bridge:
        return confirmed_once(operator_confirms), lambda: None
    from lowlevel.imu import SerialReader

    try:
        reader = SerialReader(imu_port, time.monotonic)
    except OSError as error:
        if is_serial_busy(error):
            raise SystemExit(
                f"refused, nothing sent: IMU port {imu_port} is busy (held by another process, such as a daemon "
                f"still starting or imu-log: {error}). Stop that process and retry"
            ) from None
        raise SystemExit(
            f"refused, nothing sent: no daemon and no IMU bridge at {imu_port} ({error}), so the stops cannot be "
            "read. Before C6, check both stops by eye and add --no-bridge"
        ) from None
    return (lambda: bridge_released(reader, time.monotonic, time.sleep)), reader.close


@dataclass(frozen=True)
class BenchRun:
    """What `main` runs for `step`, an unguarded `sweep` and `hold` on X01."""

    profile: Callable[[float], rs.Command]
    torque_stop: float | None
    """N·m. A measured torque above it stops the actuator; None for no stop."""
    about_start: bool
    """Positions are offsets from the angle read before anything is enabled."""
    asked: float | None
    """A hold's torque as run_profile applies it, capped at rated; None for the other actions."""
    start_within: float | None = None
    """Radians from the stored zero past which the run is refused before anything is enabled; None for no limit."""


def bench_run(args: argparse.Namespace, actuator: Actuator) -> BenchRun:
    """The profile, torque stop and centring for the command line's action, so the commands C4 to C4b type are the
    ones the tests run: a free sweep about its start with the free-output stop, the loaded soak about its start at
    rated, a clamped hold stopped at CLAMPED_STOP times the torque asked for (R4-AC-2, R4-AC-5). Raises ValueError for
    a hold the overload curve refuses."""
    if args.action == "step":
        return BenchRun(step_profile(actuator), None, False, None)
    if args.action == "sweep":  # no joint guard here: it stops on the measured torque instead (CX-BSY-1)
        if getattr(args, "loaded", False):
            return BenchRun(soak_profile(actuator, args.seconds), actuator.rated_torque, True, None)
        return BenchRun(sweep_profile(actuator, args.seconds), free_sweep_stop(actuator), True, None)
    clamped = getattr(args, "clamped", False)
    asked = min(abs(args.torque), actuator.rated_torque)
    profile = hold_profile(actuator, args.torque, args.seconds, clamped=clamped)
    if clamped:
        return BenchRun(profile, CLAMPED_STOP * asked, False, asked)
    # A hold asks for at most rated, so the free sweep's stop (twice rated, never over 0.8 of peak) ends only a position
    # loop fighting something; it had none, and a bar off its zero was pushed at the drive's peak (M9)
    return BenchRun(profile, free_sweep_stop(actuator), False, asked, hold_start_limit(actuator))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "action",
        choices=[
            "scan",
            "set-id",
            "zero",
            "version",
            "step",
            "sweep",
            "nudge",
            "hold",
            "power-setup",
            "power-status",
            "power-log",
            "power-clear",
            "servo-scan",
            "servo-id",
            "read-param",
            "limit-torque-test",
            "imu-log",
            "power-vmbus",
            "power-raw",
            "power-clamp-test",
            "power-overcurrent-test",
            "power-restart",
            "power-read-clamp",
            "power-key-cycled",
        ],
    )
    parser.add_argument("--channel", default="can0")
    parser.add_argument(
        "--id", type=int, default=None, help="required for step, hold and a free-output sweep, and for zero and version on X01; --joint names its own"
    )
    parser.add_argument(
        "--joint",
        choices=sorted(JOINT_BY_CODE),
        default=None,
        help="the joint code of an actuator that is in the robot, such as LA1: required for nudge, and for a sweep "
        "there. Its id, model, range and gains come from the spec",
    )
    parser.add_argument(
        "--free-output",
        action="store_true",
        help="sweep without --joint: you confirm the actuator is on X01 with nothing bolted to its output",
    )
    parser.add_argument("--from", dest="old", type=int, default=FACTORY_ID)
    parser.add_argument("--to", dest="new", type=int)
    parser.add_argument(
        "--model", choices=sorted(ACTUATORS), default=None, help="required for step, hold and a free-output sweep"
    )
    parser.add_argument("--torque", type=float, default=None, help="required for hold, N·m")
    parser.add_argument("--motor-power", choices=["on", "off"], default=None, help="required for power-vmbus")
    parser.add_argument("--param", choices=[p.name for p in rs.Param], default=None, help="required for read-param")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--source", choices=[s.value for s in powerboard.PowerSource], default="pack")
    parser.add_argument("--port", default="/dev/tk1-servos", help="the bus servo adapter, for servo-scan and servo-id")
    parser.add_argument("--imu", default="/dev/tk1-imu", help="the IMU bridge, read by power-clear when no daemon runs")
    parser.add_argument(
        "--no-bridge",
        action="store_true",
        help="power-clear before C6: no IMU bridge yet, so you check both stops by eye and confirm",
    )
    parser.add_argument(
        "--loaded",
        action="store_true",
        help=f"sweep with the proof-load clamped to the lever X14 (C4a): a {SOAK_HZ:g} Hz soak about the start angle "
        "instead of the chirp, stopped at the rated torque",
    )
    parser.add_argument(
        "--clamped",
        action="store_true",
        help="hold with the bar against a stop (C4b): feed-forward and damping only, no position loop, stopped at "
        f"{CLAMPED_STOP:g} times --torque",
    )
    parser.add_argument(
        "--wait-cycle",
        action="store_true",
        help="power-key-cycled on the Order-1 wall-powered bench PC or when the mini PC is powered ahead of the "
        f"XT90-S key (so its boot ID does not change): watch CAN for >= {powerboard.KEY_CYCLE_MIN_SILENCE:g} s of "
        "power-board silence followed by the board answering again before reading back 0x8003 and 0x8001",
    )
    parser.add_argument(
        "--reset-corrupt",
        action="store_true",
        help="power-key-cycled only: recover a corrupt or malformed regular /var/lib/tk1/key-cycle-owed file "
        "(with --wait-cycle, clears it after witnessing >= 5 s of CAN silence and valid register readbacks; "
        "without --wait-cycle, replaces it with a clean pending record stamped with the current boot ID so a "
        "reboot + power-key-cycled clears it cleanly). Refuses valid records and symlinks/non-regular files",
    )
    parser.add_argument(
        "--drive-limit",
        type=float,
        default=None,
        help="hold --clamped only (C4, tk1-ctrl-16): write volatile Param.LIMIT_TORQUE (0x700B) = L N·m before ENABLE, "
        f"verify whether MIT Type.CONTROL clamps torque at L (command --torque >= {DRIVE_LIMIT_TORQUE_RULE}), "
        "and restore 0x700B after STOP",
    )
    return parser


NEEDS = {
    "step": ("id", "model"),
    "nudge": ("joint",),
    "hold": ("id", "model", "torque"),
    "servo-id": ("new",),
    "read-param": ("id", "param"),
    "limit-torque-test": ("id", "model", "torque"),
    "power-vmbus": ("motor_power",),
}
"""Flags an action must be given. No defaults: a default id talks to nobody once C3 has set the real one, and a
default model scales every torque wrongly for any other actuator."""

CLAIMS = frozenset(
    {
        "set-id",
        "zero",
        "version",
        "step",
        "sweep",
        "nudge",
        "hold",
        "limit-torque-test",
        "imu-log",
        "servo-scan",
        "servo-id",
        "power-setup",
        "power-vmbus",
        "power-clamp-test",
        "power-overcurrent-test",
        "power-key-cycled",
        "power-restart",
    }
)
"""Actions that move or stop an actuator, rewrite a setting, or open the IMU/servo serial ports exclusively: they
take the actuator lock and refuse beside a running daemon (SW7, CARBON-R2-5). version's request is a STOP. scan,
power-status and power-log only read CAN; power-clear runs beside the daemon in the stop recovery."""


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if getattr(args, "loaded", False) and (args.free_output or args.joint is not None):
        parser.error("--loaded is for the proof-load clamped to the lever X14 on X01: not with --free-output or --joint")
    if getattr(args, "clamped", False) and args.action != "hold":
        parser.error("--clamped is for hold, with the bar against a stop")
    if getattr(args, "loaded", False) and args.action != "sweep":
        parser.error("--loaded is for sweep, C4a's soak under the proof-load")
    if getattr(args, "wait_cycle", False) and args.action != "power-key-cycled":
        parser.error("--wait-cycle is for power-key-cycled, to witness a 5 s key pull without rebooting the PC")
    if getattr(args, "reset_corrupt", False) and args.action != "power-key-cycled":
        parser.error("--reset-corrupt is for power-key-cycled, to recover a corrupt /var/lib/tk1/key-cycle-owed file")
    flag = {"new": "to", "motor_power": "motor-power"}
    missing = [f"--{flag.get(name, name)}" for name in NEEDS.get(args.action, ()) if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.action} needs {' and '.join(missing)}, so it tests the actuator you mean")
    if args.id is not None and not 1 <= args.id <= 127:
        parser.error(f"--id must be a CAN id from 1 to 127, not {args.id}")
    if args.joint is not None:
        if args.action not in ("sweep", "nudge", "zero", "version"):
            joint = JOINT_BY_CODE[args.joint]
            parser.error(
                f"--joint is only for sweep, nudge, zero and version, not {args.action} "
                f"(use --id {joint.can_id} on X01 instead)"
            )
        joint = JOINT_BY_CODE[args.joint]
        if args.free_output:
            parser.error("--free-output and --joint contradict each other: a joint's output is not free")
        if args.id not in (None, joint.can_id):
            parser.error(f"{joint.code} {joint.name} is CAN id {joint.can_id}, not {args.id}")
        if args.model not in (None, joint.actuator.model):
            parser.error(f"{joint.code} {joint.name} is an {joint.actuator.model}, not an {args.model}")
    if args.id is not None:
        known = JOINT_BY_CAN_ID.get(args.id)
        if known is not None and args.model not in (None, known.actuator.model):
            parser.error(
                f"CAN id {args.id} ({known.code} {known.name}) is an {known.actuator.model}, not an {args.model}"
            )
    if args.action == "set-id":
        if args.new is None:
            parser.error("set-id needs --to")
        if not 1 <= args.old <= 127:
            parser.error(f"--from must be a CAN id from 1 to 127, not {args.old}")
        if not 1 <= args.new <= 127:
            parser.error(f"--to must be a CAN id from 1 to 127, not {args.new}")
    if args.action in ("step", "sweep", "nudge", "hold", "power-log", "power-raw", "imu-log"):
        if not math.isfinite(args.seconds) or args.seconds <= 0.0:
            parser.error(f"--seconds must be a finite positive number, not {args.seconds}")
        if args.seconds > MAX_BENCH_SECONDS:
            parser.error(f"--seconds must be at most {MAX_BENCH_SECONDS:g} s, not {args.seconds}")
        if args.action == "sweep" and args.seconds < MIN_SWEEP_SECONDS:
            parser.error(f"sweep needs --seconds >= {MIN_SWEEP_SECONDS:g} s, not {args.seconds}")
    if args.action == "hold" and not math.isfinite(args.torque):
        parser.error(f"--torque must be a finite number, not {args.torque}")
    if getattr(args, "drive_limit", None) is not None:
        if args.action != "hold" or not getattr(args, "clamped", False):
            parser.error("--drive-limit is only for hold --clamped (C4 MIT 0x700B enforcement test)")
        if args.seconds < MIN_DRIVE_LIMIT_SECONDS - 1e-9:
            parser.error(
                f"hold --clamped --drive-limit needs --seconds >= {MIN_DRIVE_LIMIT_SECONDS:g} s "
                f"(two {HOLD_RAMP:g} s ramps plus >= 1 s steady plateau), not {args.seconds}"
            )
        act = ACTUATORS[args.model]
        if not math.isfinite(args.drive_limit) or not (0.0 < args.drive_limit <= act.peak_torque):
            parser.error(
                f"--drive-limit for {args.model} must be finite in (0, {act.peak_torque:g}] N·m, not {args.drive_limit}"
            )
        asked = min(abs(args.torque), act.rated_torque)
        min_torque = _min_drive_limit_torque(args.drive_limit)
        if asked < min_torque - 1e-9:
            parser.error(
                f"hold --clamped --drive-limit needs effective --torque ({_fmt_torque_exact(asked)} N·m, capped at rated "
                f"{act.rated_torque:g}) >= {_fmt_drive_limit_torque(min_torque)} N·m for --drive-limit "
                f"{_fmt_torque_exact(args.drive_limit)} N·m (tol +/-{_drive_limit_tol(args.drive_limit):.2f} N·m)"
            )
    if args.action == "limit-torque-test":
        peak = ACTUATORS[args.model].peak_torque
        if not math.isfinite(args.torque) or not (0.0 < args.torque <= peak):
            parser.error(f"--torque for {args.model} must be finite in (0, {peak:g}] N·m, not {args.torque}")
    if args.action == "sweep" and args.joint is None and not ((args.free_output or args.loaded) and args.id and args.model):
        parser.error(
            "sweep is a +/-0.3 rad chirp to 8 Hz at bench gains. On X01 with nothing on the output, give --id, --model "
            "and --free-output. For an actuator that is in the robot use nudge --joint <code>; sweep --joint <code> "
            "runs only where the joint's range takes it"
        )
    if args.action in ("zero", "version") and args.joint is None and args.id is None:
        parser.error(f"{args.action} needs --joint <code> for an actuator in the robot, or --id on the bench plate X01")
    if args.action == "zero" and args.joint is None and args.id is not None:
        if args.id not in JOINT_BY_CAN_ID and args.model is None:
            parser.error(
                f"zero --id {args.id} is not a robot joint CAN id; pass --model so LIMIT_TORQUE (0x700B) is reset "
                "to peak torque before SAVE"
            )


def alone_on_bus(bus: Bus, channel: str, nothing: str = "nothing sent") -> list[int]:
    """Exit unless exactly one actuator answers on `bus`: --id is for X01. In the robot a mistyped --id that exists on
    the same limb zeroed that joint (check 2026-12-02, CRC-7); set-id, step, hold and the free sweep took --id on any
    bus the same way (Neon review 2026-12-02, M9 #11)."""
    try:
        found = scan(bus)
    except BusError as error:
        raise SystemExit(f"refused, {nothing}: no actuator acknowledges on {channel} ({error})") from None
    if not found:  # another node's acknowledgement let the scan pass; set-id then sent blind (tk1-control-3 R3-4)
        raise SystemExit(f"refused, {nothing}: no actuator answers on {channel}")
    if len(found) > 1:
        raise SystemExit(
            f"refused, {nothing}: actuators {', '.join(map(str, found))} answer on {channel}. --id is for X01 with one "
            "actuator on the bus; in the robot, use --joint <code>"
        )
    return found


def guarded_profile(action: str, joint: Joint, seconds: float) -> tuple[Guard, Callable[[float, float], float]]:
    """The guard and target for `nudge` or `sweep` on a joint in the robot. ValueError if the range cannot take it."""
    sec_val = _finite_float(seconds, "duration")
    if sec_val <= 0.0 or sec_val > MAX_BENCH_SECONDS:
        raise ValueError(f"duration must be finite in (0, {MAX_BENCH_SECONDS:g}] s, not {seconds}")
    if action == "nudge":
        return nudge_guard(joint), nudge_angle
    if sec_val < MIN_SWEEP_SECONDS:
        raise ValueError(
            f"sweep duration must be finite in [{MIN_SWEEP_SECONDS:g}, {MAX_BENCH_SECONDS:g}] s, not {seconds}"
        )
    guard = sweep_guard(joint)
    refused = guard.refuses(*SWEEP_SPAN)
    if refused is not None:
        raise ValueError(refused)
    # About where the joint rests, as nudge is: about 0 a joint resting at 1 rad was sent to 0 at its full torque limit
    # in the first period (Neon review 2026-12-02, M9 #11). run_guarded(span=SWEEP_SPAN) refuses a start the range
    # cannot take
    return guard, lambda t, start: _finite_float(start, "sweep start") + sweep_angle(t, sec_val)


def _open_bench_serial(path: str, baudrate: int, *, timeout: float):
    """Open a bench serial port exclusively, separating lock contention from missing/permission open failures
    (NEON-R4-3)."""
    import serial

    try:
        return open_exclusive(path, baudrate, timeout=timeout)
    except (serial.SerialException, OSError) as error:
        if is_serial_busy(error):
            raise SystemExit(
                f"refused, nothing sent: {path} is busy (locked by another process: {error})"
            ) from None
        raise SystemExit(f"refused, nothing sent: could not open {path} ({error})") from None


def _bus_refusal(channel: str, error: BusError, *, after_write: str | None = None) -> SystemExit:
    """Clean CLI exit when a power-board CAN command hits BusError (e.g. ENOBUFS with key out or ENETDOWN)."""
    if after_write is not None:
        lead = f"FAILED ({after_write}): CAN error on {channel} ({error})."
    else:
        lead = f"refused: CAN error on {channel} ({error})."
    return SystemExit(
        f"{lead} Check that the XT90-S key is in, the power board is powered, "
        f"CAN H/L and the 120 ohm DIP are set, then reset the queue with "
        f"`sudo ip link set {channel} down && sudo ip link set {channel} up`."
    )


def _print_bus_error_warnings(error: BusError, *, channel: str = "can4") -> None:
    owed = powerboard.load_key_cycle_owed(channel=channel)
    if owed is not None:
        print(f"NOTE: {owed}", flush=True)
    readback_lost = powerboard.readback_lost_of(error)
    if readback_lost is not None:
        print(f"WARNING: {readback_lost}", flush=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    check_args(parser, args)
    if args.action in CLAIMS:
        try:
            claim_actuators()  # held until this command exits
        except ActuatorsBusy as busy:
            raise SystemExit(f"refused, nothing sent: {busy}") from None
    if args.action == "imu-log":
        port = _open_bench_serial(args.imu, 921600, timeout=IMU_READ_TIMEOUT)
        with port:
            samples, dropped, arrivals = log_imu(port, args.seconds, time.monotonic)
        if args.out:
            write_imu_log(samples, args.out, arrivals)
        print(imu_summary(samples, dropped, arrivals))
        return
    if args.action in ("servo-scan", "servo-id"):
        from lowlevel import feetech

        port = _open_bench_serial(args.port, 1_000_000, timeout=0.005)
        with port:
            if args.action == "servo-scan":
                print("servos found:", feetech.find_servos(port) or "none")
            else:
                try:
                    old = feetech.set_servo_id(port, args.new)
                except ValueError as refused:
                    raise SystemExit(f"refused: {refused}") from None
                print(f"servo {old} is now {args.new}. Label it with its joint name.")
        return
    bus = SocketCanBus(args.channel)
    actuator = ACTUATORS[args.model] if args.model is not None else None
    try:
        if args.action == "power-setup":
            source = powerboard.PowerSource(args.source)
            try:
                # The stand's trip, the lower of the robot's two: the bench carries one or two actuators, and the
                # daemon writes the body's own figure at every start
                setup = powerboard.configure(
                    bus,
                    source,
                    time.monotonic,
                    time.sleep,
                    overcurrent=LIMITS.branch_overcurrent_stand,
                    channel=args.channel,
                )
            except powerboard.PowerSetupRefused as refused:
                owed = powerboard.load_key_cycle_owed(channel=args.channel)
                if owed is not None:
                    print(f"NOTE: {owed}", flush=True)
                if refused.readback_lost is not None:
                    print(f"WARNING: {refused.readback_lost}", flush=True)
                raise SystemExit(f"refused: {refused}. The pack setting was written instead.") from None
            except BusError as error:
                _print_bus_error_warnings(error, channel=args.channel)
                after = (
                    "one or more setup frames were already sent before the CAN error"
                    if isinstance(error, powerboard.PowerSetupFailed) and error.write_sent
                    else None
                )
                raise _bus_refusal(args.channel, error, after_write=after) from None
            except OSError as error:
                raise SystemExit(f"refused: {error}") from None
            full_charge = setup.full_charge
            if setup.input_volts is None:  # the pack setting goes out unchecked, so only a status says the board heard it
                owed = powerboard.merge_key_cycle_owed(
                    powerboard.load_key_cycle_owed(channel=args.channel), setup.key_cycle_owed
                )
                if owed is not None:
                    print(f"NOTE: {owed}", flush=True)
                if setup.readback_lost is not None:
                    print(f"WARNING: {setup.readback_lost}", flush=True)
                retry_cmd = (
                    f"`sysid.bench power-setup --channel {args.channel} --source bench`"
                    if source is powerboard.PowerSource.BENCH
                    else f"`sysid.bench power-setup --channel {args.channel} --source pack`"
                )
                if setup.stored is not None or setup.overcurrent_stored is not None:
                    raise SystemExit(
                        "FAILED: no status from the power board in 1 s, though it answered parameter read-back (the "
                        f"pack setting was sent). Check its CAN channel and status reporting, then run {retry_cmd} again"
                    )
                raise SystemExit(
                    "FAILED: no status from the power board in 1 s, so nothing says it took the setup (the pack setting "
                    f"was sent). Check its CAN channel and its 120 ohm DIP, then run {retry_cmd} again"
                )
            owed = powerboard.merge_key_cycle_owed(
                powerboard.load_key_cycle_owed(channel=args.channel), setup.key_cycle_owed
            )
            if owed is not None:
                print(f"NOTE: {owed}")
            if setup.readback_lost is not None:
                print(f"WARNING: {setup.readback_lost}")
            print(
                f"power board: regen dump from {full_charge + powerboard.DUMP_START:.1f} V, "
                f"branch overcurrent trip {setup.overcurrent:g} A, RF remote off, status reports on"
            )
        elif args.action == "power-status":
            try:
                status = powerboard.read_status(bus, time.monotonic, time.sleep)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            print(
                status or "no status from the power board in 1 s. Check its CAN channel and its 120 ohm DIP."
            )
        elif args.action == "power-clear":
            try:
                status = switch_on(bus, args.imu, args.no_bridge, clear_faults=True, channel=args.channel)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            if status is None:
                print("no status from the power board in 1 s. Check its CAN channel and its 120 ohm DIP.")
            else:
                print(
                    f"motor power {'on' if status.motor_power_on else 'OFF'}; "
                    f"faults: {', '.join(status.faults) or 'none'}"
                )
                if not status.motor_power_on:
                    print("still off: release the stop, then cycle the XT90-S key (docs/build.md section 8)")
        elif args.action == "power-log":
            try:
                samples = log_power(bus, args.seconds, time.monotonic, time.sleep)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            if args.out:
                write_power_log(samples, args.out)
            print(power_summary(samples, channel=args.channel))
        elif args.action == "power-vmbus":
            try:
                if args.motor_power == "on":
                    status = switch_on(bus, args.imu, args.no_bridge, channel=args.channel)
                else:
                    bus.send(powerboard.control(motor_power=False))
                    time.sleep(0.5)
                    status = powerboard.read_status(bus, time.monotonic, time.sleep)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            print(status or "no status from the power board in 1 s")
        elif args.action == "power-clamp-test":
            try:
                result = powerboard.clamp_test(bus, time.monotonic, time.sleep, channel=args.channel)
            except BusError as error:
                _print_bus_error_warnings(error, channel=args.channel)
                after = (
                    f"{powerboard.CLAMP_TEST_FULL_CHARGE:.1f} V test write was already sent before the read-back CAN error"
                    if isinstance(error, powerboard.PowerSetupFailed) and error.write_sent
                    else None
                )
                raise _bus_refusal(args.channel, error, after_write=after) from None
            except (powerboard.PowerSetupRefused, OSError) as refused:
                raise SystemExit(f"refused, nothing written: {refused}") from None
            if result.read_back is None:
                read = "no reply"
            elif not powerboard.is_valid_discharge_voltage(result.read_back):
                lo, hi = powerboard.VOLTS_RANGE
                val = f"{result.read_back:.2f} V" if powerboard.is_finite_number(result.read_back) else repr(result.read_back)
                read = f"INVALID / out of range ({val}; expected {lo:g} to {hi:g} V)"
            else:
                read = f"{result.read_back:.2f} V"
            if result.readback_lost is not None:
                print(f"WARNING: {result.readback_lost}")
            print(f"wrote full charge {result.written:.1f} V, read back {read}: {'took' if result.took else 'NOT TAKEN'}")
            print(
                "Trim the supply to 52 V with the clamp meter on the tether: a jump of about 5 A means the clamp "
                "is live. End a dump by trimming to 45.6 V, or abort with the key after 10 s. Jump or none, trim back "
                "to 48.0 V before the key comes out: a board that acts only after a power cycle dumps at once if keyed "
                f"in at 52 V. Then power-cycle, run `sysid.bench power-read-clamp --channel {args.channel}` to see "
                f"whether the board kept the write, and run `sysid.bench power-setup --channel {args.channel} --source bench` "
                f"(followed by `sysid.bench power-key-cycled --channel {args.channel} --wait-cycle` "
                "while pulling the key for 5 s on the wall-powered bench PC if either *_NEEDS_KEY_CYCLE flag remains True)."
            )
        elif args.action == "power-overcurrent-test":
            try:
                result = powerboard.overcurrent_test(bus, time.monotonic, time.sleep, channel=args.channel)
            except BusError as error:
                _print_bus_error_warnings(error, channel=args.channel)
                after = (
                    f"{powerboard.OVERCURRENT_TEST:g} A test write was already sent before the read-back CAN error"
                    if isinstance(error, powerboard.PowerSetupFailed) and error.write_sent
                    else None
                )
                raise _bus_refusal(args.channel, error, after_write=after) from None
            except (powerboard.PowerSetupRefused, OSError) as refused:
                raise SystemExit(f"refused, nothing written: {refused}") from None
            if result.read_back is None:
                read = "no reply"
            elif not powerboard.is_valid_overcurrent(result.read_back):
                lo, hi = powerboard.OVERCURRENT_RANGE
                val = f"{result.read_back:g} A" if powerboard.is_finite_number(result.read_back) else repr(result.read_back)
                read = f"INVALID / out of range ({val}; expected {lo:g} to {hi:g} A)"
            else:
                read = f"{result.read_back:g} A"
            if result.readback_lost is not None:
                print(f"WARNING: {result.readback_lost}")
            print(
                f"wrote branch overcurrent trip {result.written:g} A (0x8001), read back {read}: "
                f"{'took' if result.took else 'NOT TAKEN'}"
            )
            print(
                "Direct act-timing proof (C1 Step 4, after establishing a key-cycled >= 20 A baseline and passing Step 3's "
                "1 s negative control): do NOT pull the key yet — apply the switched <= 1 s branch load "
                "before pulling the key, confirm the supply LED stays lit and "
                f"`sysid.bench power-status --channel {args.channel}` reports motor_power_on=False "
                "with either 'sampled overcurrent' (bit 3) or 'branch overcurrent' (bit 12; record which bit fired; "
                "reject 'soft start fault' bit 14, undervoltage bits 5/7, or a dark supply LED). A ~30 ms cut beats a "
                "2-3 Sa/s UT210E clamp meter, so seeing ~11.7 A is required only on a non-tripping 1 s pulse. On persistent "
                "boards only, repeat after a 5 s key cycle (load switch open across key-in) if it did not trip before the cycle. "
                "Retention-only check (if running C1's retention check instead of Step 4): pull the key for 5 s and run "
                f"`sysid.bench power-read-clamp --channel {args.channel}` (10 A means the board keeps the write through a power cycle, 80 A that it went back to "
                "its default; checks retention only, not act-timing). If 0x8001 reads 80 A (in any clamp outcome (a)-(d)), "
                "stop and ask before any pack session unless RobStride or C1's >10 A branch-load test confirms 0x8001 acts "
                "at once on its own (if proven immediate and volatile, set TRIP_NEEDS_KEY_CYCLE = False so pulling the key "
                "does not reset it in a loop; in clamp outcome (d) stop before any tethered or pack session regardless). "
                "First update CLAMP_NEEDS_KEY_CYCLE and TRIP_NEEDS_KEY_CYCLE in lowlevel/powerboard.py per the proven C1 "
                f"verdict, then finish with `sysid.bench power-setup --channel {args.channel} --source bench` "
                f"(writes {LIMITS.branch_overcurrent_stand:g} A): if either *_NEEDS_KEY_CYCLE flag remains True, "
                f"start `sysid.bench power-key-cycled --channel {args.channel} --wait-cycle`, then pull the key for 5 s and key back in "
                "while it watches CAN so 10 A is not left active (on the wall-powered bench PC the Linux boot ID does not "
                f"change; followed by one final `sysid.bench power-setup --channel {args.channel} --source bench` without pulling the key if the other register is "
                "volatile); if both flags are now False (including proven-immediate volatile 0x8001), "
                f"do NOT pull the key after `sysid.bench power-setup --channel {args.channel} --source bench` — run `sysid.bench power-key-cycled --channel {args.channel}` "
                "to clear any leftover pending record while keeping 48.0 V and 20 A live."
            )
        elif args.action == "power-read-clamp":
            # Reads only: after C1's power cycle this says whether the board kept the write (Fable R3 R3-SW-11)
            try:
                stored = powerboard.read_discharge_voltage(bus, time.monotonic, time.sleep, validate=False)
                remote = powerboard.read_setting(
                    bus, powerboard.Param.REMOTE_CONTROL, time.monotonic, time.sleep, validate=False
                )
                trip = powerboard.read_setting(
                    bus, powerboard.Param.OVERCURRENT, time.monotonic, time.sleep, validate=False
                )
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            if stored is None:
                print(
                    f"no reply to the read of 0x8003 in 1 s. Check the channel; "
                    f"`sysid.bench power-raw --channel {args.channel}` logs what the board sends."
                )
            elif not powerboard.is_valid_discharge_voltage(stored):
                lo, hi = powerboard.VOLTS_RANGE
                val = f"{stored:.2f} V" if powerboard.is_finite_number(stored) else repr(stored)
                print(f"full charge setting (0x8003): INVALID / out of range ({val}; expected {lo:g} to {hi:g} V)")
            else:
                print(f"full charge setting {stored:.2f} V: regen dump from {stored + powerboard.DUMP_START:.1f} V")
            # C1 records whether both settings power-setup writes survive a key cycle (R4-PW-7)
            shown = {
                None: "no reply",
                0: "0, the RF remote is enabled: the board did not keep the daemon's write",
                1: "1, the RF remote is off",
            }
            remote_text = shown[remote] if remote in shown else f"INVALID / out of range ({remote!r}; expected 0 or 1)"
            print(f"RF remote setting (0x6004): {remote_text}")
            if trip is None:
                trip_text = "no reply"
            elif not powerboard.is_valid_overcurrent(trip):
                lo, hi = powerboard.OVERCURRENT_RANGE
                val = f"{trip:g} A" if powerboard.is_finite_number(trip) else repr(trip)
                trip_text = f"INVALID / out of range ({val}; expected {lo:g} to {hi:g} A)"
            else:
                trip_text = f"{trip:g} A"
            print(f"branch overcurrent trip (0x8001): {trip_text}")
        elif args.action == "power-key-cycled":
            if (
                args.reset_corrupt
                and not args.wait_cycle
                and (powerboard.CLAMP_NEEDS_KEY_CYCLE or powerboard.TRIP_NEEDS_KEY_CYCLE)
            ):
                try:
                    clamp_v, trip_a = powerboard.stage_corrupt_key_cycle_recovery(
                        bus, time.monotonic, time.sleep, channel=args.channel
                    )
                except BusError as error:
                    raise _bus_refusal(args.channel, error) from None
                except (powerboard.PowerSetupRefused, OSError) as refused:
                    raise SystemExit(f"refused: {refused}") from None
                print(
                    f"replaced corrupt key-cycle record with a clean pending record (full-charge {clamp_v:.2f} V, "
                    f"branch overcurrent trip {trip_a:g} A; current boot ID recorded). "
                    f"Next: optionally run `sysid.bench power-setup --channel {args.channel} --source bench` "
                    "(or `--source pack`), then shut the mini PC down, pull the XT90-S key for 5 s, put it back, "
                    f"and run `sysid.bench power-key-cycled --channel {args.channel}` after reboot "
                    f"(or run `sysid.bench power-key-cycled --channel {args.channel} --wait-cycle` now and pull the "
                    "key for 5 s if the PC stays powered)."
                )
            else:
                if args.wait_cycle:
                    print(
                        f"watching {args.channel} for >= {powerboard.KEY_CYCLE_MIN_SILENCE:g} s of power-board silence: "
                        "pull the XT90-S key for at least 5 s, then put it back...",
                        flush=True,
                    )
                try:
                    ack = powerboard.acknowledge_key_cycle(
                        bus,
                        time.monotonic,
                        time.sleep,
                        wait_for_cycle=args.wait_cycle,
                        reset_corrupt=args.reset_corrupt,
                        channel=args.channel,
                    )
                except BusError as error:
                    raise _bus_refusal(args.channel, error) from None
                except (powerboard.PowerSetupRefused, OSError) as refused:
                    raise SystemExit(f"refused: {refused}") from None
                clamp_v, trip_a, had_record = ack
                state_msg = "pending key-cycle record cleared" if had_record else "no pending key-cycle record was set"
                evidence_msg = f" ({ack.evidence})" if ack.evidence else ""
                print(
                    f"power-board registers read: full-charge {clamp_v:.2f} V "
                    f"(regen dump from {clamp_v + powerboard.DUMP_START:.1f} V), "
                    f"branch overcurrent trip {trip_a:g} A{evidence_msg}; {state_msg}"
                )
                if args.reset_corrupt:
                    print(
                        f"NOTE: after recovering a corrupt key-cycle record, run "
                        f"`sysid.bench power-setup --channel {args.channel} --source bench` (or `--source pack` / "
                        "restart the daemon) to confirm live settings match your power source and body."
                    )
                volatile_defaults = []
                if (
                    not powerboard.CLAMP_NEEDS_KEY_CYCLE
                    and clamp_v > powerboard.FULL_CHARGE[powerboard.PowerSource.PACK] + powerboard.CLAMP_TOLERANCE
                ):
                    volatile_defaults.append(f"0x8003={clamp_v:.1f} V")
                if (
                    not powerboard.TRIP_NEEDS_KEY_CYCLE
                    and trip_a > LIMITS.branch_overcurrent_legs + powerboard.CLAMP_TOLERANCE
                ):
                    volatile_defaults.append(f"0x8001={trip_a:g} A")
                if volatile_defaults:
                    print(
                        f"NOTE: volatile register(s) reverted to factory default ({', '.join(volatile_defaults)}) across "
                        f"the key cycle; run `sysid.bench power-setup --channel {args.channel} --source bench` (or `--source pack` "
                        "on packs) without pulling the key again so the live setting is active before bench tests."
                    )
        elif args.action == "power-restart":
            try:
                status = switch_on(bus, args.imu, args.no_bridge, restart=True, settle=2.0, channel=args.channel)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            print(status or "no status from the power board in 1 s after the restart")
        elif args.action == "power-raw":
            try:
                samples = log_board_frames(bus, args.seconds, time.monotonic, time.sleep)
            except BusError as error:
                raise _bus_refusal(args.channel, error) from None
            if args.out:
                write_board_log(samples, args.out)
            print(board_summary(samples, channel=args.channel))
        elif args.action == "read-param":
            try:
                value = read_parameter(bus, args.id, rs.Param[args.param], time.monotonic, time.sleep)
            except rs.ReadFailed as failed:
                raise SystemExit(f"{failed}: its value is not known") from None
            print(f"actuator {args.id} {args.param}: {value if value is not None else 'no reply in 0.5 s'}")
        elif args.action == "limit-torque-test":
            alone_on_bus(bus, args.channel)
            try:
                check = check_limit_torque(bus, args.id, actuator, args.torque)
            except (RuntimeError, ValueError, BusError, rs.ReadFailed) as failed:
                raise SystemExit(f"FAILED actuator {args.id}: {_format_bus_error(failed)}") from None
            before = "no reply" if check.before is None else f"{check.before:g} N·m"
            read = "no reply" if check.read_back is None else f"{check.read_back:g} N·m"
            verdict = "register accepted (does not show MIT enforcement)" if check.took else "NOT TAKEN"
            print(
                f"actuator {args.id} LIMIT_TORQUE (0x700B) volatile RAM echo: wrote {check.written:g} N·m "
                f"(was {before}), read back {read}: {verdict} "
                f"({_limit_torque_followup(check, actuator)})"
            )
        elif args.action == "scan":
            try:
                print("actuators found:", scan(bus) or "none")
            except BusError as error:  # nothing acknowledges: 127 frames do not fit a 10-frame queue (R3-SW-1)
                raise SystemExit(
                    f"no actuator acknowledges on {args.channel} ({error}). Check motor power, CAN H and L, and the "
                    f"120 ohm resistor; then `sudo ip link set {args.channel} down` and `up` to empty its queue."
                ) from None
        elif args.action == "set-id":
            found = alone_on_bus(bus, args.channel)
            if args.old not in found:
                raise SystemExit(f"refused, nothing sent: id {args.old} does not answer on {args.channel}; {found[0]} does")
            set_id(bus, args.old, args.new)
            answering = scan(bus, ids=sorted({args.old, args.new}))
            if answering != [args.new]:
                raise SystemExit(
                    f"FAILED: the id write did not take: answering on {answering or 'no id'}. "
                    "Power-cycle the actuator and run scan to check its id"
                )
            print(f"id {args.old} is now {args.new}. Write the joint code on the housing.")
        elif args.action == "version":
            joint = JOINT_BY_CODE[args.joint] if args.joint else None
            motor_id = joint.can_id if joint else args.id
            version = read_version(bus, motor_id)
            if version is None:
                raise SystemExit(f"actuator {motor_id}: no version reply in {ANSWER_WAIT:g} s")
            print(f"actuator {motor_id}: firmware {'.'.join(str(b) for b in version)} (bytes {version.hex(' ')})")
        elif args.action == "zero":
            joint = JOINT_BY_CODE[args.joint] if args.joint else None
            motor_id = joint.can_id if joint else args.id
            named = f"{joint.code} {joint.name}, actuator {motor_id}" if joint else f"actuator {motor_id}"
            zero_actuator = (
                joint.actuator
                if joint is not None
                else actuator
                if actuator is not None
                else JOINT_BY_CAN_ID[motor_id].actuator
                if motor_id in JOINT_BY_CAN_ID
                else None
            )
            if joint is None:  # in the robot a mistyped --id that exists on the same limb zeroed it (check 2026-12-02, CRC-7)
                alone_on_bus(bus, args.channel, "nothing zeroed")
            try:
                before, after = set_zero(bus, motor_id, actuator=zero_actuator)
            except (ZeroFailed, rs.ReadFailed) as failed:
                raise SystemExit(f"FAILED {named}: {failed}") from None
            print(f"{named}: read {before:+.4f} rad before, {after:+.4f} rad after. Zero set and saved, zero_sta 1")
        elif args.action in ("sweep", "nudge") and args.joint is not None:
            joint = JOINT_BY_CODE[args.joint]
            try:
                guard, wanted = guarded_profile(args.action, joint, args.seconds)
            except ValueError as refused:
                raise SystemExit(f"refused, nothing sent: {refused}") from None
            rows, stopped = run_guarded(
                bus, guard, wanted, args.seconds, span=SWEEP_SPAN if args.action == "sweep" else None
            )
            if args.out and rows:
                write_log(rows, args.out)
            if rows:
                print(
                    f"{joint.code} {joint.name}: {len(rows)} samples, {min(r[2] for r in rows):+.2f} to "
                    f"{max(r[2] for r in rows):+.2f} rad, peak torque {max(abs(r[4]) for r in rows):.1f} N·m, "
                    f"peak speed {max(abs(r[3]) for r in rows):.1f} rad/s"
                )
            if stopped is not None:
                raise SystemExit(f"STOPPED: {stopped}")
        elif args.action == "hold" and getattr(args, "drive_limit", None) is not None:
            alone_on_bus(bus, args.channel)
            try:
                rows, verdict = run_drive_limit_hold(
                    bus, args.id, actuator, args.torque, args.drive_limit, args.seconds
                )
            except ProfileStopped as stopped:
                if args.out and stopped.rows:
                    write_log(stopped.rows, args.out)
                    print(f"{len(stopped.rows)} samples written to {args.out}")
                raise SystemExit(f"STOPPED: {stopped}") from None
            except LimitNotRestored as failed:
                if args.out and failed.rows:
                    write_log(failed.rows, args.out)
                    print(f"{len(failed.rows)} samples written to {args.out}")
                raise SystemExit(f"FAILED actuator {args.id}: {failed}") from None
            except KeyboardInterrupt as interrupted:
                kept = getattr(interrupted, "rows", None)
                if args.out and kept:
                    write_log(kept, args.out)
                    print(f"{len(kept)} samples written to {args.out}")
                raise
            except (RuntimeError, ValueError, BusError, rs.ReadFailed) as failed:
                raise SystemExit(f"FAILED actuator {args.id}: {_format_bus_error(failed)}") from None
            if args.out:
                write_log(rows, args.out)
            if rows:
                print(
                    f"{len(rows)} samples, temperature {rows[0][5]:.1f} to {rows[-1][5]:.1f} C, "
                    f"peak torque {max(abs(r[4]) for r in rows):.1f} N·m"
                )
            print(verdict)
            slope = temperature_slope(rows)
            if slope is not None:
                print(
                    f"temperature {rows[-1][5]:.1f} C, slope over the last 2 minutes {slope:+.2f} C per minute, "
                    f"{settle_verdict(rows[-1][5], slope)}"
                )
        else:
            try:
                chosen = bench_run(args, actuator)
            except ValueError as refused:
                raise SystemExit(f"refused: {refused}") from None
            alone_on_bus(bus, args.channel)
            try:
                rows = run_profile(
                    bus,
                    args.id,
                    actuator,
                    chosen.profile,
                    args.seconds,
                    torque_stop=chosen.torque_stop,
                    about_start=chosen.about_start,
                    start_within=chosen.start_within,
                )
            except ProfileStopped as stopped:
                if args.out and stopped.rows:
                    write_log(stopped.rows, args.out)
                    print(f"{len(stopped.rows)} samples written to {args.out}")
                raise SystemExit(f"STOPPED: {stopped}") from None
            if args.out:
                write_log(rows, args.out)
            if rows:
                print(
                    f"{len(rows)} samples, temperature {rows[0][5]:.1f} to {rows[-1][5]:.1f} C, peak torque {max(abs(r[4]) for r in rows):.1f} N·m"
                )
            if args.action == "hold":
                print(hold_summary(rows, chosen.asked, args.seconds, clamped=args.clamped))
            slope = temperature_slope(rows) if args.action == "hold" else None
            if slope is not None:
                print(
                    f"temperature {rows[-1][5]:.1f} C, slope over the last 2 minutes {slope:+.2f} C per minute, "
                    f"{settle_verdict(rows[-1][5], slope)}"
                )
    except BusError as error:
        raise SystemExit(
            f"FAILED: CAN bus error on {args.channel} ({_format_bus_error(error)}). "
            f"Check motor power, CAN H and L, and the 120 ohm resistor; then `sudo ip link set {args.channel} down` and `up`."
        ) from None
    finally:
        bus.close()


if __name__ == "__main__":
    main()
