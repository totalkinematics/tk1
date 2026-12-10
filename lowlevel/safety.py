"""The safety supervisor: the only path from a controller to the actuators.

Every command passes through `SafeRobot.command`, which clamps it to the limits below and, when
anything looks wrong, replaces it with damping and latches until `reset`. The limits are frozen at
import from the spec. Nothing upstream, the MCP server included, has a way to change them.

Behind this sits a second line that needs no software at all: each actuator's own CAN watchdog
drops it to reset mode if frames stop, and the emergency stop cuts bus power about 0.3 s after the supervisor
starts damping. `Supervisor.check_stop_path` latches a fault if that cut does not happen.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

from lowlevel.hardware import BatteryReading, Hardware, ImuSample, MotorPowerReading
from lowlevel.robot import NEVER, JointCommand, JointState, RobotIO, pace_arm
from spec.actuators import Actuator
from spec.robot import ARM_JOINTS, JOINTS, Joint


@dataclass(frozen=True)
class Limits:
    command_timeout: float = 0.050
    """Seconds without a fresh command before the robot is damped."""
    actuator_watchdog: float = 0.100
    """Each actuator's own CAN watchdog (parameter 0x7028), read back before every stand. Longer than command_timeout,
    so the supervisor damps first; the actuators drop to reset on their own only if the daemon stops sending
    altogether (Fable R2 R2-8)."""
    frozen_daemon_limp: float = 0.15
    """The pass limit of C7's and C9's frozen-daemon check (docs/build.md section 8): seconds from the prompt
    returning after `kill -STOP` to every joint limp on the phone video. Not the watchdog itself: that runs 0.100 s
    from the last frame, and a limp arm then takes about 35 ms to move a visible degree, so a correct robot reads
    0.11 to 0.14 s and "within 0.1 s" failed it (Fable R3 R3-PW-5). It still fails a watchdog that is off or twice
    as long."""
    feedback_timeout: float = 0.050
    imu_timeout: float = 0.050
    max_tilt: float = math.radians(45.0)
    position_margin: float = 0.02
    """Commands stay this far inside each joint's range."""
    overtravel: float = 0.10
    """A joint measured this far outside its range trips the supervisor."""
    temperature_trip: float = 110.0
    """Winding temperature, C. The actuator's own fault is at 135 to 145."""
    speed_fraction: float = 0.9
    """Trip above this fraction of the actuator's no-load speed."""
    gain_headroom: float = 3.0
    """A command may ask for at most this multiple of the joint's default kp and kd."""
    overload_trip: float = 0.8
    """Fraction of the vendor's standstill overload time a joint may use up."""
    overload_walk: float = 0.5
    """Fraction above which no new walk starts: `walk` refuses and says how long to stand first. A walk begun with
    less left than this can trip part way, and on legs a trip is a fall into the hoist (Fable R4 R4-AC-1). `status`
    carries every joint's fraction, so it can be read after each lap."""
    cooling_time: float = 600.0
    """Seconds for a used-up overload allowance to drain with the joint unloaded. Under load it drains slower, in
    proportion to 1 - (torque / stall torque)^2, the heat margin left, so a joint held just under its stall rating
    barely recovers. Actuator housings cool over minutes, not seconds."""
    battery_trip: float = 40.8
    """Pack volts, 3.4 V per cell under load. Below this the robot is damped before the pack is damaged."""
    battery_low: float = 43.2
    """3.6 V per cell. Below this the robot will not start standing or walking."""
    battery_min: float = 15.0
    battery_max: float = 70.0
    """No supply or pack on this robot reads outside this range. With the wrong VOLTS_ORDER, 48.0 V reads 491.7 V,
    which must never clear the low-battery stand or cut checks."""
    battery_overvoltage: float = 58.0
    """Above regen dump onset (56.4 V) and below the 60 V actuator rating. Higher readings trip damping and block stand."""

    @property
    def battery_volts_range(self) -> tuple[float, float]:
        """Plausible power-board input window. Outside it (e.g. 491.7 V from wrong VOLTS_ORDER) is corrupt telemetry."""
        return (self.battery_min, self.battery_max)
    battery_timeout: float = 3.0
    """Seconds without a power board report before the battery rules count as blind and the robot is damped. The board's
    auto-report interval is parameter 0x8004: 5 ms by default, settable from 5 ms to 2 s (manual). The daemon leaves the
    default, so the board reports about 200 times a second on can4; 2 s is the slowest any setting allows (review
    2026-12-01, TKP-10)."""
    battery_query_after: float = 2.2
    """Seconds without a power board report after which the board is asked for its status. Later than the 2 s the
    slowest report interval allows, earlier than battery_timeout: one report lost or late (a USB stall on the hub) is then answered by the
    query before the silence damps a walking robot. Asked only at battery_timeout, the query went out in the same
    control period as the trip (Fable R4 R4-SW-10)."""
    branch_overcurrent_stand: float = 20.0
    branch_overcurrent_legs: float = 40.0
    """Amps the power board's overcurrent trip (parameter 0x8001) is set to at every start: the first on the stand, the
    second on a body that walks or drives. The board's manual names it the "Total Branch Circuit Overcurrent Protection
    Point": a total over all four branches, not a figure per branch, so 20 A is what the top half's ten actuators may
    draw between them, and a trip latches all four branches off until power is reapplied (review 2026-12-01, TKP-7).
    The board ships at 80 A over 14 AWG trunks and XT30 plugs good for about 15 A: a trunk shorting through 1 ohm at a
    joint draws 48 A, under that trip and under the 50 A pack fuse, and nothing opened (Fable R4 R4-PW-6). No datasheet
    current bounds the top half's peak under 20 A (one RS02 at peak torque can draw near it from the bus): the branch
    currents logged under load settle it, and the legs' figure stands until C9's power-log gives their real peak."""
    battery_cut_after: float = 60.0
    """Seconds after the first reading under battery_trip at which motor power is switched off at the power board,
    unless a charged pack (battery_low or more) is seen first. Damping alone leaves the computer, cameras and servo
    converter draining about 30 W, and the board's own cutoff is 20 V, so the operator is told to pull the key (Fable
    R2 PWR-07). A reading back above battery_trip does not end the count: a pack rebounds 0.5 to 1.5 V once damping
    removes the load (Fable R3 R3-PW-2)."""
    battery_cut_retry: float = 2.0
    """Seconds between cuts sent while the cut is latched and the board still reports motor power on: a lost frame, or
    a power-clear on a flat pack (Fable R3 R3-SW-8). The board reports at least every 2 s at any 0x8004 setting."""
    stop_cut_timeout: float = 0.6
    """Seconds after a stop reads pressed by which the power board must report motor power off. The hardware path cuts
    after its delay relay, about 0.3 s; a later report still saying on means that path failed."""
    bridge_debounce_samples: int = 3
    """Samples in a row, one per packet, that the IMU bridge's firmware needs before it changes the e-stop flag or the
    cutoff 1 flag in either direction: 15 ms, against a contact that lifts for one 5 ms sample. The sketch holds the
    same number and tests/test_bridge_rc.py compares them (Fable R4 R4-SN-9)."""
    bridge_gyro_stale_periods: int = 3
    """Report periods, 5 ms each, after which the bridge's firmware stops sending packets if no new gyro report has
    come: the bridge goes silent and the robot damps, instead of walking on an angular velocity of unknown age. The
    sketch's reports.h holds the same number and tests/test_bridge_rc.py compares them (Fable R4 R4-SN-5)."""
    resistor_hot_packets: int = 10
    """Bridge packets in a row, 50 ms at 200 a second, that must say cutoff 1 is open before the dump resistor counts
    as hot. The lead is 600 mm of pair strapped to a resistor switching about 5 A, and one false sample used to damp
    the robot and switch motor power off (Fable R4 R4-PW-2). Nothing is lost by the wait: the cutoff reads a body near
    100 C with a time constant of tens of seconds."""
    resistor_cut_after: float = 2.0
    """Seconds of damping between cutoff 1 reading open and motor power being switched off at the power board, if it
    still reads open. Cut in the same control period, arms held level fell at 2.96 m/s; after 2 s of damping they come
    down at 0.55 m/s. Two more seconds of a full dump are 56.4 V^2 / 10 ohm x 2 s = 0.64 kJ, about 2 K on the
    resistor and its plate; cutoff 2 in the hardware loop and the 3 A fuse stay as they are (Fable R4 R4-PW-2)."""
    resistor_cut_retry: float = 2.0
    """Seconds between motor power cuts sent while the dump resistor's cutoff 1 reads open and the board still reports
    motor power on: a lost frame, or a power-clear before the resistor cooled (Fable R3 R3-PW-6)."""
    still_timeout: float = 3.0
    """Seconds after the last velocity command by which a walking robot must have come still and taken the stand hold
    (lowlevel.control: SETTLE_SECONDS of zero command, then every lower-module joint under STILL_SPEED for
    STILL_SECONDS). Past it `stand` fails naming the stillness gate. The robot is left on the walking policy,
    stepping in place: a stiff hold taken mid-swing drops it. In simulation the hold is taken 1.00 to 1.78 s after
    the last command for every command type; what the real legs need is C9's record (`status`: settle_last)."""
    overload_missed: int = 5
    """Missed control periods within overload_window above which the loop counts as overloaded: walking is refused and
    a walk in progress is brought to a stop. A loop that cannot keep its period holds each policy target longer than
    training ever did (Fable R2 SN2-3)."""
    overload_window: float = 1.0
    """Seconds over which missed control periods are summed for overload_missed."""
    arm_lag_share: float = 0.5
    """Share of an arm joint's reach clamp (torque_limit / kp: 0.3 rad at the shoulder, 0.25 at the elbow) its measured
    angle may trail its command by before the joint counts as held back. Tracking at ARM_SPEED trails by kd / kp x 1.5
    = 0.075 rad. Beyond it the control loop stops moving that joint's target on, and the supervisor times the stall."""
    arm_stall_seconds: float = 0.5
    arm_stall_speed: float = 0.2
    """An arm joint trailing its command by more than arm_lag_share of its reach, slower than arm_stall_speed rad/s,
    for longer than arm_stall_seconds is blocked: by the table, the stand, its own torso or a person. Without this rule
    only the overload allowance ended the push, after 125 s at the shoulder's 9 N·m (review 2026-12-01, TKC-1)."""
    arm_speed_trip: float = 4.5
    """rad/s, 3 x lowlevel.control.ARM_SPEED. An arm joint measured faster than this is not following its target: it
    was knocked, or let go of something that held it back. The general speed rule is 0.9 of no-load speed, 30 to
    40 rad/s on an arm (TKC-1)."""
    walk_arm_minutes: float = 30.0
    walk_arm_max_minutes: float = 60.0
    """Minutes an operator's arm-walk lasts by default, and at most. On the robot a legs body walks only while an
    arming lasts: the workshop hoist carries it on every walk until a fall test passes on hardware, and a model
    driving it cannot know whether it hangs from the rope (review 2026-12-01, TKS-5)."""
    imu_trim_max: float = 2.0
    """Degrees of pitch or roll config/robot.yaml's imu_trim may hold; beyond it the board is not seated in its carrier
    T07: reseat it. A trim taken with the torso tipped nose up leaves a level robot reading that much nose down: from
    rest the legs stand with 2 or 3 degrees of it and fall backward over the heels with 4 (check 2026-12-02, CRC-5)."""


LIMITS = Limits()


@dataclass(frozen=True)
class FirstMotion:
    """Limits for the first time a joint is powered in the robot, by `sysid.bench nudge`, before the daemon and so
    without the supervisor (Fable R3 R3-AC-2). The gains are the joint's own from the spec, the target stays
    LIMITS.position_margin inside its range, and the torque asked for stays under the actuator's standstill rating."""

    amplitude: float = 0.1
    """Radians each side of where the joint rests."""
    frequency: float = 0.2
    """Hz. One slow sine: at this amplitude the joint is asked for 0.13 rad/s at most."""
    max_speed: float = 2.0
    """rad/s. A joint measured faster than this is stopped: something is loose, mis-zeroed or turning the wrong way."""


FIRST_MOTION = FirstMotion()

DAMPING_KD: dict[str, float] = {"RS03": 5.0, "RS06": 3.0, "RS02": 2.0, "RS00": 1.5, "EL05": 0.8}
"""Damping gain while tripped: firm enough to lower the robot slowly, inside every model's kd range."""
COAST_KD = 0.05
"""Damping gain for a wheel while tripped. A wheel braked at DAMPING_KD would stop the robot hard enough to tip it."""


class Mode(Enum):
    RUNNING = "running"
    DAMPING = "damping"


BRIDGE_SILENT = (
    "IMU bridge silent: no packet for 0.1 s. Check its USB cable and that the BNO085 answers; the stop circuit itself "
    "was not tested by this"
)


TELEMETRY_FAILED = "telemetry read failed"
SIMULATION_DIVERGED = "simulation diverged: restart the daemon"
CUT_REFUSED = "The power board did not take the cut"
"""The start of the reason when the stops or the power board could not be read; the error follows."""

def resistor_hot_reason(channel: str = "can4") -> str:
    return (
        "dump resistor hot: its thermal cutoff 1 reads open, or its lead to the bridge's GPIO 6 is open. The robot damped, "
        f"and motor power is switched off at the power board if it still reads open {LIMITS.resistor_cut_after:g} s later. "
        "Let it cool and find why it dumped so long (a wrong clamp setting, a full pack, long braking), or mend the lead, "
        f"then run sysid.bench power-clear --channel {channel} if motor power went off, and stand"
    )


RESISTOR_HOT = resistor_hot_reason()
"""Cutoff 1 has its own bridge input, so a hot resistor is this stop, not a press with motor power left on and a
latched wiring fault (Fable R3 R3-PW-6)."""

NOT_STILL = (
    f"the legs did not come still within {LIMITS.still_timeout:g} s of the last velocity command (the stillness gate: "
    "every lower-module joint slower than 1 rad/s for 40 ms). The robot is still stepping in place on the walking "
    "policy and has not taken the stand hold. Call stand again to wait once more; if it never comes still, take its "
    "weight on the hoist and call stop"
)
"""What `stand` answers once a walking robot has gone still_timeout without taking the stand hold."""

WAKING = "waking the actuators after a power cut: their replies have not arrived yet. Call stand again"
"""The start of the reason; the joints not yet answering follow in brackets."""
WAKE_SECONDS = 1.0
"""How long stand reports WAKING for a re-armed joint that does not answer. After that the supervisor names the
missing feedback, so a broken lead is not reported as waking forever (M-1, C-2-NEW)."""
WAKE_RETRY = 10.0
"""A stand this long after the first silent one starts a new waking window."""
"""Returned by SafeRobot.reset when it re-armed actuators that have not answered yet. The stand skill retries on it."""


def _swapped_volts(volts: float) -> float | None:
    """Voltage decoded by swapping the two bytes of a 16-bit centivolt status word, or None if invalid."""
    if not math.isfinite(volts):
        return None
    raw = round(volts * 100.0)
    if not 0 <= raw <= 0xFFFF:
        return None
    return (((raw & 0xFF) << 8) | (raw >> 8)) / 100.0


def _swapped_low_voltage(volts: float, limit: float) -> float | None:
    """Return the byte-swapped centivolt reading when it falls below `limit` (including sub-15 V inputs such as a
    browned-out rail or BMS trip that alias into the operating range under the wrong `VOLTS_ORDER`), or None."""
    swapped = _swapped_volts(volts)
    return swapped if swapped is not None and swapped < limit else None


def _is_volts_order_unproven(
    voltage_untrusted: bool,
    voltage_untrusted_reason: str | None,
    volts_order_unproven: bool | None,
) -> bool:
    """True while `VOLTS_ORDER` has not been proven in this session. Defaults to
    `voltage_untrusted and voltage_untrusted_reason is None` for direct unit-caller compatibility."""
    if not voltage_untrusted:
        return False
    if volts_order_unproven is not None:
        return volts_order_unproven
    return voltage_untrusted_reason is None


def non_finite_command(commands: Mapping[str, JointCommand]) -> str | None:
    """Why a command set must not be sent, or None. NaN passes every min/max clamp, so it is refused here by name
    instead of relying on the CAN encoder to raise."""
    for name, command in commands.items():
        values = (command.position, command.kp, command.kd, command.velocity, command.torque)
        if not all(math.isfinite(value) for value in values):
            return f"{name}: the controller sent a non-finite command"
    return None


def quaternion_valid(quaternion: tuple[float, float, float, float]) -> bool:
    """Whether `quaternion` has finite components and is within 0.1 of unit length (a valid rotation)."""
    return all(math.isfinite(value) for value in quaternion) and abs(math.hypot(*quaternion) - 1.0) < 0.1


def imu_valid(imu: ImuSample) -> bool:
    """A finite sample whose quaternion is a rotation. min(1.0, nan) is 1.0, so a NaN sample would read as upright,
    and so would an all-zero quaternion."""
    return quaternion_valid(imu.quaternion) and all(math.isfinite(value) for value in imu.gyro)


def sensor_age_valid(now: float, stamp: float, timeout: float) -> bool:
    """Whether a sensor timestamp `stamp` is finite and within `[now - timeout, now]` (neither stale nor future-dated)."""
    if not math.isfinite(now) or not math.isfinite(stamp):
        return False
    age = now - stamp
    return math.isfinite(age) and 0.0 <= age <= timeout


def arm_lag_limit(joint: Joint, limits: Limits = LIMITS) -> float:
    """Radians an arm joint may trail its command before it counts as held back (Limits.arm_lag_share)."""
    return limits.arm_lag_share * joint.torque_limit / joint.kp


ARM_NAMES = frozenset(joint.name for joint in ARM_JOINTS)

BOARD_TRIP_FAULTS: frozenset[str] = frozenset(
    {
        "power chip overcurrent",
        "power chip overtemperature",
        "board overtemperature",
        "sampled overcurrent",
        "input overvoltage",
        "motor bus overvoltage",
        "24 V overvoltage",
        "12 V overvoltage",
        "branch overcurrent",
        "current sensor fault",
        "soft start fault",
    }
)
"""Power-board fault bits that trip damping and block standing. Undervoltage bits are handled by the battery rules
or expected while motor power is switched off after a stop."""


def _board_hardware_fault(report: Mapping | None) -> str | None:
    """Critical power-board hardware faults that must damp the robot and refuse standing regardless of mode."""
    if not isinstance(report, Mapping):
        return None
    faults = [fault for fault in (report.get("faults") or ()) if fault in BOARD_TRIP_FAULTS]
    if faults:
        return f"power board fault: {', '.join(faults)}"
    return None


def _board_fault(report: Mapping | None) -> str | None:
    """Why the power board's own report must damp the robot and refuse standing, or None."""
    if not isinstance(report, Mapping):
        return None
    setup_error = report.get("setup_error")
    if setup_error:
        return f"power board setup error: {setup_error}"
    return _board_hardware_fault(report)


def allowed_seconds(actuator: Actuator, torque: float) -> float:
    """How long the actuator may hold `torque` at standstill, from the vendor's overload curve. inf if continuous. A
    non-finite torque gets the curve's shortest time: compared with NaN every branch below was False, and the search
    raised StopIteration before the damping frames went out (Neon review 2026-12-02, M2)."""
    torque = abs(torque)
    curve = actuator.stall_curve
    if not math.isfinite(torque):
        return curve[-1].seconds
    if torque <= actuator.stall_torque:
        return math.inf
    if torque >= curve[-1].torque:
        return curve[-1].seconds
    if torque <= curve[0].torque:
        low_t, low_s = actuator.stall_torque * 1.02, 3600.0
        high_t, high_s = curve[0].torque, curve[0].seconds
    else:
        index = next(i for i, point in enumerate(curve) if point.torque >= torque)
        low_t, low_s = curve[index - 1].torque, curve[index - 1].seconds
        high_t, high_s = curve[index].torque, curve[index].seconds
    if torque <= low_t:
        return low_s
    blend = (math.log(torque) - math.log(low_t)) / (math.log(high_t) - math.log(low_t))
    return math.exp(math.log(low_s) + blend * (math.log(high_s) - math.log(low_s)))


def _finite_or_zero(value: float) -> float:
    return value if math.isfinite(value) else 0.0


class Supervisor:
    """Pure decision logic. It never touches hardware, so every rule is unit-tested without a robot."""

    def __init__(self, limits: Limits = LIMITS, joints: tuple[Joint, ...] = JOINTS) -> None:
        self.limits = limits
        self.joints = joints
        self.mode = Mode.DAMPING
        self.reason = "not started"
        self.overload: dict[str, float] = {joint.name: 0.0 for joint in joints}
        self._last_update = NEVER
        self.tripped = False
        """True from a trip until a successful reset. False while merely not started."""
        self.epoch = 0
        """Changes on every trip and every successful reset. A skill that sees it change while it runs gives up: the
        robot it was moving is no longer in the state it planned for."""
        self._stop_since: float | None = None
        self.wiring_fault: str | None = None
        """Set when the two stop paths disagree. Latched until the daemon restarts: reset refuses while it is set."""
        self._misses: deque[tuple[float, int]] = deque()
        self.loop_overloaded = False
        """More than overload_missed control periods missed within the last overload_window seconds."""
        self._low_since: float | None = None
        """When a fresh reading first fell under battery_trip. Only a fresh reading of battery_low or more clears it."""
        self.battery_cut: str | None = None
        """Set when motor power was switched off after a battery trip. Latched until a fresh reading shows a charged
        pack (battery_low or more); `SafeRobot.reset` refuses with it meanwhile."""
        self._cut_sent = NEVER
        self._resistor_hot_since: float | None = None
        """When cutoff 1 began to read open, or None while it reads closed."""
        self._resistor_cut_sent: float | None = None
        """When motor power was last cut for a hot dump resistor, or None before the first cut."""
        self._stalled_since: dict[str, float] = {}
        """When each arm joint began trailing its command while stalled (TKC-1). Emptied by every successful reset."""

    def note_timing(self, now: float, missed: int) -> None:
        """Record one control period's missed-period count (from next_period) and update loop_overloaded."""
        if not math.isfinite(now):
            return
        while self._misses and not sensor_age_valid(now, self._misses[0][0], self.limits.overload_window):
            self._misses.popleft()
        while self._misses and not sensor_age_valid(now, self._misses[-1][0], self.limits.overload_window):
            self._misses.pop()
        if missed > 0:
            self._misses.append((now, missed))
        self.loop_overloaded = sum(count for _, count in self._misses) > self.limits.overload_missed

    def overloaded(self) -> str | None:
        """Why walking is refused for timing, or None."""
        if not self.loop_overloaded:
            return None
        return (
            f"the control loop is overloaded: it missed more than {self.limits.overload_missed} control periods in "
            f"{self.limits.overload_window:g} s, so the gait cannot keep time. Walking is refused until it keeps its "
            "period again; status shows tick_gap_max_ms and loop_missed_periods"
        )

    def walk_rest(self, states: Mapping[str, JointState]) -> str | None:
        """Why no walk may start for the overload allowance, with the seconds of standing that bring the worst joint
        back to overload_walk at its present torque, or None. The same cooling rule as `_track_overload`."""
        limits = self.limits
        worst, wait = None, 0.0
        for joint in self.joints:
            used = self.overload[joint.name]
            if not math.isfinite(used):
                seconds = math.inf
            else:
                over = used - limits.overload_walk
                if over <= 0.0:
                    continue
                torque = abs(states[joint.name].torque)
                if not math.isfinite(torque) or torque >= joint.actuator.stall_torque:
                    margin = 0.0
                else:
                    margin = max(0.0, 1.0 - (torque / joint.actuator.stall_torque) ** 2)
                seconds = over * limits.cooling_time / margin if margin > 0.0 else math.inf
            if worst is None or seconds > wait:
                worst, wait = joint, seconds
        if worst is None:
            return None
        used = self.overload[worst.name]
        rest = (
            f"stand for about {math.ceil(wait)} s first"
            if math.isfinite(wait)
            else "it does not recover at the torque it holds now: stop, or take the load off it"
        )
        return (
            f"{worst.code} {worst.name} has used {used:.2f} of its overload allowance (a new walk needs "
            f"{limits.overload_walk:g} or less, the trip is at {limits.overload_trip:g}): {rest}"
        )

    def _fault(
        self,
        now: float,
        command_time: float,
        states: Mapping[str, JointState],
        imu: ImuSample | None,
        estop: bool,
        balancing: bool,
        battery: BatteryReading | None,
        *,
        voltage_untrusted: bool = False,
        voltage_untrusted_reason: str | None = None,
        volts_order_unproven: bool | None = None,
    ) -> str | None:
        limits = self.limits
        if estop:
            return "emergency stop pressed"
        if not math.isfinite(now):
            return "clock is not finite"
        stale = self.battery_missing(now, battery)
        if stale is not None:
            return stale
        out_of_range = self._battery_out_of_range(battery)
        if out_of_range is not None:
            return out_of_range
        if battery.volts < limits.battery_trip:
            return (
                f"battery at {battery.volts:.1f} V: pull the XT90-S key and charge both packs. Motor power is switched "
                f"off at the power board {limits.battery_cut_after:.0f} s after this trip"
            )
        if _is_volts_order_unproven(voltage_untrusted, voltage_untrusted_reason, volts_order_unproven):
            swapped = _swapped_low_voltage(battery.volts, limits.battery_trip)
            if swapped is not None:
                return (
                    f"battery reads {battery.volts:.1f} V, which matches a byte-swapped {swapped:.1f} V input "
                    f"(below {limits.battery_trip:.1f} V) before VOLTS_ORDER is confirmed: verify power-board "
                    "voltage byte order (docs/build.md, C2) or charge both packs"
                )
        if battery.volts > limits.battery_overvoltage:
            return (
                f"battery overvoltage at {battery.volts:.1f} V (limit {limits.battery_overvoltage:.1f} V): "
                "check the regen clamp and pack voltage"
            )
        if not math.isfinite(command_time):
            return "command time is not finite"
        command_age = now - command_time
        if not math.isfinite(command_age):
            return f"no command for {command_age * 1000:.0f} ms"
        if command_age < -limits.command_timeout:
            return f"no command (timestamp {-command_age * 1000:.0f} ms ahead of clock)"
        if command_age > limits.command_timeout:
            return f"no command for {command_age * 1000:.0f} ms"
        for joint in self.joints:
            state = states[joint.name]
            if not math.isfinite(state.time):
                return f"{joint.code} {joint.name}: no feedback (timestamp is not finite)"
            if not sensor_age_valid(now, state.time, limits.feedback_timeout):
                feedback_age = now - state.time
                if math.isfinite(feedback_age) and feedback_age < 0.0:
                    return (
                        f"{joint.code} {joint.name}: no feedback "
                        f"(timestamp {-feedback_age * 1000:.0f} ms ahead of clock)"
                    )
                return f"{joint.code} {joint.name}: no feedback for {feedback_age * 1000:.0f} ms"
            if state.faults:
                return f"{joint.code} {joint.name}: actuator fault {', '.join(state.faults)}"
            if not state.enabled:
                return f"{joint.code} {joint.name}: actuator is not enabled"
            if not all(map(math.isfinite, (state.position, state.velocity, state.torque, state.temperature))):
                # NaN compares False against every limit below (Neon review 2026-12-02, M2)
                return f"{joint.code} {joint.name}: a reading is not a number"
            if state.temperature > limits.temperature_trip:
                return f"{joint.code} {joint.name}: {state.temperature:.0f} C"
            if not joint.lower - limits.overtravel <= state.position <= joint.upper + limits.overtravel:
                return f"{joint.code} {joint.name}: at {state.position:+.2f} rad, outside its range"
            if abs(state.velocity) > limits.speed_fraction * joint.actuator.no_load_speed:
                return f"{joint.code} {joint.name}: {state.velocity:+.1f} rad/s"
            if not math.isfinite(self.overload[joint.name]) or self.overload[joint.name] > limits.overload_trip:
                return f"{joint.code} {joint.name}: overload allowance used up"
        if balancing:
            if imu is None or not sensor_age_valid(now, imu.time, limits.imu_timeout):
                return "no IMU data"
            if not imu_valid(imu):
                return "IMU sample is not finite or not a unit rotation"
            tilt = math.acos(max(-1.0, min(1.0, -imu.gravity[2])))
            if tilt > limits.max_tilt:
                return f"tilted {math.degrees(tilt):.0f} degrees"
        return None

    def _arm_blocked(
        self, now: float, commands: Mapping[str, JointCommand], states: Mapping[str, JointState]
    ) -> str | None:
        """Why an arm joint is not following its command while running, or None (TKC-1). The legs keep the rules they
        were trained with."""
        if not math.isfinite(now):
            return "clock is not finite"
        limits = self.limits
        for joint in self.joints:
            if joint.name not in ARM_NAMES or joint.name not in commands:
                continue
            state = states[joint.name]
            if not all(map(math.isfinite, (state.position, state.velocity, commands[joint.name].position))):
                return f"{joint.code} {joint.name}: a reading is not a number"
            if abs(state.velocity) > limits.arm_speed_trip:
                return (
                    f"{joint.code} {joint.name}: {state.velocity:+.1f} rad/s, faster than an arm is ever moved "
                    f"({limits.arm_speed_trip:g}): knocked, or let go of something that held it"
                )
            # From the target the arm is let go to: one past the joint's range is clamped there, and its arm resting at
            # the range's end read as blocked (Neon review 2026-12-02, minor)
            target = min(
                max(commands[joint.name].position, joint.lower + limits.position_margin),
                joint.upper - limits.position_margin,
            )
            lag = target - state.position
            if abs(lag) <= arm_lag_limit(joint, limits) or abs(state.velocity) >= limits.arm_stall_speed:
                self._stalled_since.pop(joint.name, None)
                continue
            since = self._stalled_since.get(joint.name)
            if since is None or not math.isfinite(since):
                since = self._stalled_since[joint.name] = now
            if now - since > limits.arm_stall_seconds:
                return (
                    f"{joint.code} {joint.name}: blocked, {lag:+.2f} rad short of its target and not moving for "
                    f"{now - since:.1f} s. Something is in the arm's way: clear it, then stand"
                )
        return None

    def _track_overload(self, now: float, states: Mapping[str, JointState]) -> None:
        if not math.isfinite(now):
            return
        if self._last_update == NEVER or not math.isfinite(self._last_update):
            dt = 0.0
        else:
            delta = now - self._last_update
            dt = max(0.0, min(delta, 0.1)) if math.isfinite(delta) else 0.1 if delta > 0.0 else 0.0
        self._last_update = now
        for joint in self.joints:
            state = states[joint.name]
            if not (now - state.time <= self.limits.feedback_timeout) or not math.isfinite(state.torque):
                continue
            torque = state.torque if state.enabled else 0.0
            allowed = allowed_seconds(joint.actuator, torque)
            if math.isinf(allowed):
                margin = max(0.0, 1.0 - (torque / joint.actuator.stall_torque) ** 2)
                current = self.overload[joint.name]
                if math.isfinite(current):
                    self.overload[joint.name] = max(0.0, current - margin * dt / self.limits.cooling_time)
            else:
                self.overload[joint.name] += dt / allowed

    def _clamp(self, joint: Joint, command: JointCommand, state: JointState) -> JointCommand:
        limits = self.limits
        kp = min(max(command.kp, 0.0), joint.kp * limits.gain_headroom, joint.actuator.can.kp)
        kd = min(max(command.kd, 0.0), joint.kd * limits.gain_headroom, joint.actuator.can.kd)
        position = min(
            max(command.position, joint.lower + limits.position_margin), joint.upper - limits.position_margin
        )
        torque = min(max(command.torque, -joint.torque_limit), joint.torque_limit)
        if kp > 0.0:
            reach = joint.torque_limit / kp
            position = min(max(position, state.position - reach), state.position + reach)
            # The drive adds the two: kp * (position - q) + torque stays inside the limit too (review 2026-12-01, TKC-6)
            low, high = (-joint.torque_limit - torque) / kp, (joint.torque_limit - torque) / kp
            position = min(max(position, state.position + low), state.position + high)
        speed = limits.speed_fraction * joint.actuator.no_load_speed
        velocity = min(max(command.velocity, -speed), speed)
        if kd > 0.0:
            # The drive adds kd * velocity as well: what the command asks stays inside the limit with it. The measured
            # speed's own term, -kd * q', opposes the motion and is left to the drive (Neon review 2026-12-02, minor).
            # Owner decision tk1-ctrl-16 (OPUS-5): at q' = -4 rad/s (below arm_speed_trip = 4.5 rad/s) an EL05's 3.0 N·m
            # cap plus -kd*q' reaches 5.0 N·m at the drive. Option B writes Param.LIMIT_TORQUE (0x700B) = joint.torque_limit
            # in RobotIO._arm()/reenable() once C4/C7 bench testing confirms MIT Type 1 enforces 0x700B; guarded by a
            # strict xfail in tests/test_audit_20261207_ctrl_skills.py.
            base = kp * (position - state.position) + torque
            velocity = min(max(velocity, (-joint.torque_limit - base) / kd), (joint.torque_limit - base) / kd)
        return JointCommand(position, kp, kd, velocity, torque)

    def damping(self, states: Mapping[str, JointState]) -> dict[str, JointCommand]:
        """Velocity damping on every joint. With kp 0 the position is ignored, so a reading that is not a number goes
        out as 0: carried as read, no frame can encode it and the joints after it got none (Neon re-check 2026-12-02,
        tk1-control-2 F1)."""
        return {
            joint.name: JointCommand(
                _finite_or_zero(states[joint.name].position),
                0.0,
                COAST_KD if math.isinf(joint.upper) else DAMPING_KD[joint.actuator.model],
            )
            for joint in self.joints
        }

    def filter(
        self,
        now: float,
        commands: Mapping[str, JointCommand] | None,
        command_time: float,
        states: Mapping[str, JointState],
        imu: ImuSample | None,
        estop: bool,
        balancing: bool,
        battery: BatteryReading | None,
        *,
        voltage_untrusted: bool = False,
        voltage_untrusted_reason: str | None = None,
        volts_order_unproven: bool | None = None,
    ) -> dict[str, JointCommand]:
        """What may be sent to the actuators right now. Damping when tripped or when there is nothing valid to send."""
        self._track_overload(now, states)
        fault = self._fault(
            now,
            command_time,
            states,
            imu,
            estop,
            balancing,
            battery,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=voltage_untrusted_reason,
            volts_order_unproven=volts_order_unproven,
        )
        if fault is None and commands is not None:
            fault = non_finite_command(commands)
        if fault is None and commands is not None and self.mode == Mode.RUNNING:
            fault = self._arm_blocked(now, commands, states)
        if fault is not None and self.mode == Mode.RUNNING:
            self.mode, self.reason = Mode.DAMPING, fault
            self.tripped = True
            self.epoch += 1
        if self.mode == Mode.DAMPING or commands is None:
            return self.damping(states)
        hold = self.damping(states)
        return {
            joint.name: self._clamp(joint, commands[joint.name], states[joint.name])
            if joint.name in commands
            else hold[joint.name]
            for joint in self.joints
        }

    def reset(
        self,
        now: float,
        states: Mapping[str, JointState],
        imu: ImuSample | None,
        estop: bool,
        balancing: bool,
        battery: BatteryReading | None,
        *,
        voltage_untrusted: bool = False,
        voltage_untrusted_reason: str | None = None,
        volts_order_unproven: bool | None = None,
    ) -> str | None:
        """Leave damping if the robot is healthy. Returns the reason it cannot, or None on success."""
        blocked = self.blocked(
            battery,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=voltage_untrusted_reason,
            volts_order_unproven=volts_order_unproven,
        )
        if blocked is not None:
            return blocked
        fault = self._fault(
            now,
            now,
            states,
            imu,
            estop,
            balancing,
            battery,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=voltage_untrusted_reason,
            volts_order_unproven=volts_order_unproven,
        )
        if fault is None:
            self._stalled_since.clear()
            self._low_since = None  # valid charged pack (>= battery_low) just verified: prevent cutting a RUNNING robot (Deep W3 m1)
            self.tripped = False
            self.mode, self.reason = Mode.RUNNING, ""
            self.epoch += 1
        return fault

    def battery_missing(self, now: float, battery: BatteryReading | None) -> str | None:
        """Why there is no battery reading to go by: none, too old, not a number, or implausible. None if valid."""
        if not math.isfinite(now):
            return "clock is not finite"
        if battery is None:
            return "no battery reading from the power board: check its CAN channel and its 120 ohm DIP"
        if not math.isfinite(battery.time):
            return "no battery reading: power board telemetry lost (timestamp is not finite)"
        if not sensor_age_valid(now, battery.time, self.limits.battery_timeout):
            age = now - battery.time
            if math.isfinite(age) and age < 0.0:
                return f"no battery reading: power board telemetry timestamp is {-age:.1f} s ahead of clock"
            return f"no battery reading for {age:.1f} s: power board telemetry lost"
        if not math.isfinite(battery.volts):
            return "the battery reading is not a number: power board telemetry is corrupt"
        low, high = self.limits.battery_volts_range
        if not low <= battery.volts <= high:
            return (
                f"battery reads {battery.volts:.1f} V, outside {low:g} to {high:g} V: "
                "power board telemetry is corrupt (check VOLTS_ORDER)"
            )
        return None

    def _battery_out_of_range(self, battery: BatteryReading | None) -> str | None:
        if battery is not None and not self.limits.battery_min <= battery.volts <= self.limits.battery_max:
            return (
                f"battery reads {battery.volts:.1f} V, outside {self.limits.battery_min:g} to "
                f"{self.limits.battery_max:g} V: power board voltage is corrupt or VOLTS_ORDER is wrong"
            )
        return None

    def blocked(
        self,
        battery: BatteryReading | None,
        key_cycle_owed: str | None = None,
        setup_error: str | None = None,
        *,
        voltage_untrusted: bool = False,
        voltage_untrusted_reason: str | None = None,
        volts_order_unproven: bool | None = None,
    ) -> str | None:
        """Why the robot may not leave damping whatever its joints say: a latched wiring fault, a corrupt/out-of-range,
        overvoltage or low pack reading, an unproven byte-swap alias whose swapped voltage is below `battery_low` (or
        pending out-of-range recovery), a power-board setup error or pending re-setup, or a power-board setting change
        whose key cycle has not happened yet."""
        if self.wiring_fault is not None:
            return self.wiring_fault
        if battery is not None and not math.isfinite(battery.volts):
            return "the battery reading is not a number: power board telemetry is corrupt"
        if setup_error:
            return setup_error
        out_of_range = self._battery_out_of_range(battery)
        if out_of_range is not None:
            return out_of_range
        if battery is not None and battery.volts > self.limits.battery_overvoltage:
            return (
                f"battery overvoltage at {battery.volts:.1f} V (limit {self.limits.battery_overvoltage:.1f} V): "
                "check the regen clamp and pack voltage"
            )
        if battery is not None and battery.volts < self.limits.battery_low:
            return (
                f"battery at {battery.volts:.1f} V, charge it before standing: pull the XT90-S key and charge both "
                f"packs to {self.limits.battery_low:.1f} V or more"
            )
        if battery is not None and voltage_untrusted:
            order_unproven = (
                voltage_untrusted_reason is None if volts_order_unproven is None else volts_order_unproven
            )
            if order_unproven:
                swapped = _swapped_low_voltage(battery.volts, self.limits.battery_low)
                if swapped is not None:
                    return (
                        f"battery reads {battery.volts:.1f} V, which matches a byte-swapped {swapped:.1f} V input "
                        f"(below {self.limits.battery_low:.1f} V) before VOLTS_ORDER is confirmed: verify power-board "
                        "voltage byte order (docs/build.md, C2) or charge both packs before standing"
                    )
            if voltage_untrusted_reason is not None:
                return f"battery reads {battery.volts:.1f} V while {voltage_untrusted_reason}"
        if key_cycle_owed:
            return key_cycle_owed
        return None

    def bridge_silent(self) -> None:
        """The IMU bridge stopped sending. While running, trip with the bridge's name. Already damped, rename a fault the
        silence caused (the 50 ms IMU timeout fires before the bridge counts as silent). A robot that was never started
        is left untripped, so its servos stay free; reset refuses with the bridge's name anyway."""
        if self.mode == Mode.RUNNING:
            self.trip(BRIDGE_SILENT)
        elif self.tripped and self.reason in ("no IMU data", "emergency stop pressed"):
            self.reason = BRIDGE_SILENT

    def battery_cut_due(
        self,
        now: float,
        battery: BatteryReading | None,
        power: MotorPowerReading | None = None,
        *,
        voltage_untrusted: bool,
        voltage_untrusted_reason: str | None = None,
        volts_order_unproven: bool | None = None,
        latched_raw_volts: float | None = None,
    ) -> bool:
        """True when the caller must switch motor power off at the board now.

        The count starts at the first fresh reading under battery_trip and runs for battery_cut_after seconds. Only a
        fresh, trusted reading of battery_low or more, a charged pack, ends it and the latch that follows: the rebound
        of an unloaded pack does not, nor does an untrusted/byte-swap-aliased reading (`voltage_untrusted=True`). A
        missing or stale reading neither ends the count nor fires the cut. While latched, the cut is due again every
        battery_cut_retry seconds for as long as a report newer than the last cut says motor power is on."""
        limits = self.limits
        if not math.isfinite(now):
            return False
        if battery is None or not sensor_age_valid(now, battery.time, limits.battery_timeout):
            return False
        order_unproven = _is_volts_order_unproven(voltage_untrusted, voltage_untrusted_reason, volts_order_unproven)
        in_range_volts: float | None = None
        if limits.battery_min <= battery.volts <= limits.battery_max:
            in_range_volts = battery.volts
        elif (
            order_unproven
            and latched_raw_volts is not None
            and limits.battery_min <= latched_raw_volts <= limits.battery_max
        ):
            in_range_volts = latched_raw_volts
        if in_range_volts is not None:
            effective_volts = in_range_volts
            if order_unproven:
                swapped_low = _swapped_low_voltage(in_range_volts, limits.battery_low)
                if swapped_low is not None:
                    effective_volts = min(in_range_volts, swapped_low)
        elif order_unproven:
            swapped = _swapped_volts(battery.volts)
            if swapped is None or not limits.battery_min <= swapped <= limits.battery_max:
                return False
            effective_volts = swapped
        else:
            return False  # corrupt or out-of-range on a proven board: neither ends the count nor starts it
        if limits.battery_low <= effective_volts <= limits.battery_overvoltage:
            if voltage_untrusted:
                return False  # never let an aliased/untrusted reading clear a low-battery cut latch
            self._low_since = self.battery_cut = None
            return False
        if effective_volts > limits.battery_overvoltage:
            return False
        if self._low_since is None:
            if effective_volts >= limits.battery_trip:
                return False
            self._low_since = now
        if self.battery_cut is None:
            if now - self._low_since < limits.battery_cut_after:
                return False
            self.battery_cut = (
                f"battery under {limits.battery_trip:.1f} V {limits.battery_cut_after:.0f} s ago and not charged "
                "since: motor power switched off at the power board. Pull the XT90-S key now and charge both packs "
                "(docs/build.md section 11). power-clear is refused until the pack reads "
                f"{limits.battery_low:.1f} V or more"
            )
            self.trip(self.battery_cut)
            if self.reason != SIMULATION_DIVERGED:
                self.reason = self.battery_cut
            self._cut_sent = now
            return True
        if (
            power is not None
            and power.on
            and math.isfinite(power.time)
            and self._cut_sent < power.time <= now
            and now - self._cut_sent >= limits.battery_cut_retry
        ):
            self._cut_sent = now
            return True
        return False

    def resistor_cut_due(self, now: float, hot: bool, power: MotorPowerReading | None) -> bool:
        """True when the caller must switch motor power off at the board now because the dump resistor is hot.

        `hot` is the debounced reading (resistor_hot_packets in a row). The robot damps as soon as it is true; the cut
        is due once it has stayed true for resistor_cut_after seconds, so the arms are lowered on damping first, and
        then again every resistor_cut_retry seconds for as long as it stays open and a report newer than the last cut
        says motor power is on (a lost frame, or a power-clear before it cooled). A reading that closes again inside
        resistor_cut_after cuts nothing. Kept out of check_stop_path: the daemon makes this cut itself, so no hardware
        path is being proved (Fable R3 R3-PW-6, R4 R4-PW-2)."""
        if not hot:
            self._resistor_hot_since = self._resistor_cut_sent = None
            return False
        if not math.isfinite(now):
            return False
        if self._resistor_hot_since is None:
            self._resistor_hot_since = now
        if self._resistor_cut_sent is None:
            if now - self._resistor_hot_since < self.limits.resistor_cut_after:
                return False
            self._resistor_cut_sent = now
            return True
        if (
            power is not None
            and power.on
            and math.isfinite(power.time)
            and self._resistor_cut_sent < power.time <= now
            and now - self._resistor_cut_sent >= self.limits.resistor_cut_retry
        ):
            self._resistor_cut_sent = now
            return True
        return False

    def trip(self, reason: str, *, force_reason: bool = False) -> None:
        """Latch damping for a fault found outside `filter`: a bus that refuses frames, or a control loop that
        raised. Keeps the first reason if already tripped unless `force_reason` is set for an unrecoverable latch
        such as simulation divergence; a robot never started takes this reason, not 'not started'."""
        if not self.tripped:
            self.epoch += 1  # once per trip: a fault met again on every tick is still the same stop
            self.mode, self.reason = Mode.DAMPING, reason
        elif force_reason and self.reason != reason:
            self.mode = Mode.DAMPING
            self.reason = reason
        self.tripped = True

    def check_stop_path(
        self, now: float, estop: bool, power: MotorPowerReading | None, *, bridge_alive: bool = True
    ) -> None:
        """Cross-check the two stop paths. The software path (the bridge's normally closed loop) is fail-safe; the
        hardware path (the power board's normally open input) is not. A power board report that arrived more than
        stop_cut_timeout after the stop began and still says motor power is on latches a wiring fault."""
        if not estop or not bridge_alive:
            # a silent bridge reads as pressed (fail-safe) but nobody pressed anything: it says nothing about the relay
            self._stop_since = None
            return
        if not math.isfinite(now):
            return
        if self._stop_since is None:
            self._stop_since = now
        if power is None or not power.on or not math.isfinite(power.time) or power.time > now or self.wiring_fault is not None:
            return
        if power.time - self._stop_since > self.limits.stop_cut_timeout:
            self.wiring_fault = (
                "the stop reads pressed but motor power stayed on: the hardware stop path failed (the timer relay, "
                "its output wire to the power board, or its trigger loop). Fix it, then restart the daemon"
            )
            self.trip(self.wiring_fault)


class SafeRobot:
    """The robot as controllers see it: read state, send commands, and nothing else."""

    def __init__(self, hardware: Hardware, limits: Limits = LIMITS) -> None:
        self.hardware = hardware
        self.supervisor = Supervisor(limits, hardware.body.joints)
        self._io = RobotIO(hardware, hardware.body.joints)
        self.states: Mapping[str, JointState] = self._io.states
        self.imu: ImuSample | None = None
        self.balancing = True
        """False while the robot hangs in the harness or sits on the bench, where tilt means nothing."""
        self._codes = {j.name: j.code for j in hardware.body.joints}
        self._waking_since: float | None = None
        """When stand first found re-armed joints silent; WAKING is reported for WAKE_SECONDS after it."""
        self.telemetry_error: str | None = None
        """Why the last control period could not read the stops or the power board, or None if it could."""
        self._hot = False
        """The last cutoff 1 reading, kept through a period whose read raised."""

    @property
    def _power_channel(self) -> str:
        return str(getattr(self.hardware, "power_channel", "can4"))

    @property
    def bad_frames(self) -> int:
        """Feedback frames dropped because they could not be read."""
        return self._io.bad_frames

    def check_diverged(self) -> str | None:
        """Trip the supervisor immediately if simulated hardware has latched numerical divergence or a non-finite clock."""
        diverged = bool(getattr(self.hardware, "diverged", False))
        if not diverged:
            now_fn = getattr(self.hardware, "now", None)
            if callable(now_fn):
                now = float(now_fn())
                diverged = (not math.isfinite(now)) or bool(getattr(self.hardware, "diverged", False))
        if diverged:
            self.supervisor.trip(SIMULATION_DIVERGED, force_reason=True)
            return SIMULATION_DIVERGED
        return None

    def start(self) -> None:
        """Arm and enable the actuators. A bus that refused its frames leaves the robot damped with the bus named, and
        `stand` enables its joints once it carries frames again (Fable R3 R3-SW-1)."""
        self._io.start(self.supervisor.limits.actuator_watchdog)
        if self._io.bus_faults:
            bus, error = min(self._io.bus_faults.items())
            self.supervisor.trip(f"CAN bus {bus}: {error}")
        self.read()

    def read(self) -> Mapping[str, JointState]:
        self.states = self._io.read()
        sample = self.hardware.read_imu()
        if sample is not None:
            self.imu = sample
        return self.states

    def imu_is_fresh(self, now: float | None = None) -> bool:
        """Whether `self.imu` carries a finite timestamp within `[0, limits.imu_timeout]` of `now`."""
        imu = self.imu
        if imu is None:
            return False
        if now is None:
            now = self.hardware.now()
        return sensor_age_valid(now, imu.time, self.supervisor.limits.imu_timeout)

    def fresh_imu(self, now: float | None = None) -> ImuSample | None:
        """Return `self.imu` only when it is fresh (`<= imu_timeout`) and passes `imu_valid()`, else `None`."""
        imu = self.imu
        if imu is None or not self.imu_is_fresh(now) or not imu_valid(imu):
            return None
        return imu

    def command(
        self, commands: Mapping[str, JointCommand] | None, command_time: float | None = None
    ) -> dict[str, JointCommand]:
        """Send `commands` through the supervisor. Pass None to send damping. Returns what was actually sent."""
        # A telemetry channel going down must not stop the damping frames (R2-7). Each is read alone, so one that
        # raises leaves the others' rules running: read together, a failed battery read passed hot=False on and
        # restarted the dump resistor's cut count (Neon review 2026-12-02, M2).
        failed: list[str] = []
        bridge = self._telemetry("bridge_alive", True, failed)
        estop = self._telemetry("estop_pressed", False, failed)
        hot = self._telemetry("resistor_hot", self._hot, failed)  # an unread cutoff stays as last read
        power = self._telemetry("motor_power", None, failed)
        battery = self._telemetry("battery", None, failed)
        board = self._telemetry("board_report", None, failed) if hasattr(self.hardware, "board_report") else None
        voltage_untrusted, untrusted_reason, order_unproven, latched_raw = self._board_untrusted(board, failed)
        self._hot = hot
        self.telemetry_error = f"{TELEMETRY_FAILED}: {'; '.join(failed)}" if failed else None
        # Sample now AFTER telemetry reads so fresh power-board reports stamped during poll() never read as future-dated.
        now = self.hardware.now()
        # Trip immediately on simulation divergence regardless of body/balancing/CAN joint count (OPUS-R6-1)
        if not math.isfinite(now):
            self.supervisor.trip(SIMULATION_DIVERGED, force_reason=True)
        self.check_diverged()
        if not bridge:
            self.supervisor.bridge_silent()  # before filter, so the fault names the bridge, not the button
        if hot:
            self.supervisor.trip(resistor_hot_reason(self._power_channel))  # its own stop, outside the cross-check below (Fable R3 R3-PW-6)
        hw_fault = _board_hardware_fault(board)
        if hw_fault is not None:
            self.supervisor.trip(hw_fault)
        if self.telemetry_error is not None:
            self.supervisor.trip(self.telemetry_error)
        setup_error, owed = self._board_reasons(board)
        if (setup_error or owed) is not None and self.supervisor.mode == Mode.RUNNING:
            self.supervisor.trip(f"power board setup error: {setup_error}" if setup_error else owed)
        if not any(channel.startswith(("bridge_alive", "estop_pressed", "motor_power")) for channel in failed):
            self.supervisor.check_stop_path(now, estop, power, bridge_alive=bridge)
        sent = self.supervisor.filter(
            now,
            commands,
            now if command_time is None else command_time,
            self.states,
            self.imu,
            estop,
            self.balancing,
            battery,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=untrusted_reason,
            volts_order_unproven=order_unproven,
        )
        was_running = self.supervisor.mode == Mode.RUNNING
        failed = self._io.write(sent)
        if failed:
            bus, error = min(failed.items())
            self.supervisor.trip(f"CAN bus {bus}: {error}")
            if was_running:
                # The healthy buses took a full set of frames a moment ago: let them leave first, or the damping
                # frames find the 10-frame queue full (Neon review 2026-12-02, minor, NEON-R12-2)
                pace_arm(self.hardware, best_effort=True)
                sent = self.supervisor.damping(self.states)
                self._io.write(sent)
        battery_due = self.supervisor.battery_cut_due(
            now,
            battery,
            power,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=untrusted_reason,
            volts_order_unproven=order_unproven,
            latched_raw_volts=latched_raw,
        )
        resistor_due = self.supervisor.resistor_cut_due(now, hot, power)  # both run every period: each keeps its count
        if battery_due or resistor_due:
            try:
                self.hardware.cut_motor_power()
            except Exception as error:  # damping already went out; the key is the disconnect that cannot fail
                # Once: the cut is tried again every retry period, and each failure grew the reason (Neon minor)
                if CUT_REFUSED not in self.supervisor.reason:
                    self.supervisor.reason += f". {CUT_REFUSED} ({type(error).__name__}: {error}): pull the key"
        return sent

    def _telemetry(self, channel: str, fallback, failed: list[str]):
        try:
            return getattr(self.hardware, channel)()
        except Exception as error:
            failed.append(f"{channel}: {type(error).__name__}: {error}")
            return fallback

    @staticmethod
    def _board_untrusted(board: object, failed: Iterable[str] = ()) -> tuple[bool, str | None, bool, float | None]:
        if any(ch.startswith("board_report:") for ch in failed):
            return True, "power-board status report failed", False, None
        if isinstance(board, Mapping) and bool(board.get("voltage_untrusted", False)):
            reason = board.get("voltage_untrusted_reason")
            reason_str = str(reason) if reason else None
            order_unproven = (
                bool(board["volts_order_unproven"]) if "volts_order_unproven" in board else reason_str is None
            )
            raw = board.get("latched_raw_volts")
            latched_raw = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None
            return True, reason_str, order_unproven, latched_raw
        return False, None, False, None

    @staticmethod
    def _board_reasons(board: object) -> tuple[str | None, str | None]:
        if not isinstance(board, Mapping):
            return None, None
        setup_error = board.get("setup_error")
        owed = board.get("key_cycle_owed")
        return (setup_error if setup_error else None), (owed if owed else None)

    def board_block(self) -> str | None:
        """Non-null while the power board has a setup error, pending re-setup/read-back, or owed key cycle."""
        try:
            board = getattr(self.hardware, "board_report", lambda: None)()
        except Exception as error:
            return f"{TELEMETRY_FAILED}: {type(error).__name__}: {error}"
        setup_error, owed = self._board_reasons(board)
        return setup_error or owed

    def reset(self) -> str | None:
        if (diverged := self.check_diverged()) is not None:
            return diverged
        try:  # read once: a channel that errors is the refusal, not an exception for the caller (Fable R3 R3-SW-9)
            bridge = self.hardware.bridge_alive()
            estop = self.hardware.estop_pressed()
            hot = self.hardware.resistor_hot()
            power = self.hardware.motor_power()
            battery = self.hardware.battery()
            board = getattr(self.hardware, "board_report", lambda: None)()
        except Exception as error:
            return f"{TELEMETRY_FAILED}: {type(error).__name__}: {error}"
        if not bridge:
            return BRIDGE_SILENT
        if hot:
            return resistor_hot_reason(self._power_channel)  # no stand, and no wake, until cutoff 1 closes again (Fable R3 R3-PW-6)
        voltage_untrusted, untrusted_reason, order_unproven, _ = self._board_untrusted(board)
        if self.supervisor.battery_cut is not None:
            if (
                battery is not None
                and self.supervisor.limits.battery_low <= battery.volts <= self.supervisor.limits.battery_max
                and voltage_untrusted
            ):
                if untrusted_reason is not None:
                    return (
                        f"{self.supervisor.battery_cut} (currently reads {battery.volts:.1f} V, "
                        f"but the cut stays latched because {untrusted_reason})"
                    )
                if order_unproven:
                    swapped = _swapped_volts(battery.volts)
                    assert swapped is not None
                    if swapped < self.supervisor.limits.battery_low:
                        return (
                            f"{self.supervisor.battery_cut} (currently reads {battery.volts:.1f} V, which could be a "
                            f"byte-swapped {swapped:.1f} V below {self.supervisor.limits.battery_low:.1f} V before "
                            "VOLTS_ORDER is confirmed; waiting for a non-alias reading)"
                        )
                    if swapped <= self.supervisor.limits.battery_max:
                        return (
                            f"{self.supervisor.battery_cut} (currently reads {battery.volts:.1f} V, in a byte-swap "
                            "alias band before VOLTS_ORDER is confirmed; waiting for a non-alias reading)"
                        )
                return (
                    f"{self.supervisor.battery_cut} (currently reads {battery.volts:.1f} V, "
                    "but voltage telemetry is currently untrusted)"
                )
            return self.supervisor.battery_cut  # our own cut, not a stop: latched until a charged pack is seen
        setup_error, owed = self._board_reasons(board)
        blocked = self.supervisor.blocked(
            battery,
            key_cycle_owed=owed,
            setup_error=setup_error,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=untrusted_reason,
            volts_order_unproven=order_unproven,
        )
        if blocked is not None:
            # Before the latched stop: a flat pack is why motor power is off after a restart, and "run power-clear"
            # would put its load back on (Fable R3 R3-SW-8). Never wake actuators for a robot that may not stand.
            return blocked
        board_fault = _board_fault(board)
        if board_fault is not None:
            return board_fault
        now = self.hardware.now()
        if not math.isfinite(now):
            return self.check_diverged() or "clock is not finite"
        missing = self.supervisor.battery_missing(now, battery)
        if missing is not None:  # an old report says nothing about motor power now: wake nothing on it (Neon M2)
            return missing
        if power is not None and not sensor_age_valid(now, power.time, self.supervisor.limits.battery_timeout):
            power = None
        if power is not None and not power.on:
            # Before bus_faults: on a real bus, unpowered actuators acknowledge nothing, so every branch cut also reads as
            # a CAN fault. The cut is the cause; the bus fault is named as its effect (Fable R2 PWR-05).
            effect = ""
            if self._io.bus_faults:
                bus, error = min(self._io.bus_faults.items())
                effect = f". The CAN bus {bus} fault ({error}) follows from it: unpowered actuators acknowledge nothing"
            if estop:
                return f"emergency stop pressed: motor power is off{effect}"
            channel = self._power_channel
            return (
                f"motor power is off: the power board latched the stop. Run sysid.bench power-clear --channel {channel}, "
                f"or follow 'Recovering from a stop' in docs/build.md section 8{effect}"
            )
        if self._io.bus_faults:
            bus, error = min(self._io.bus_faults.items())
            return f"CAN bus {bus}: {error}"
        if not estop and (power is None or power.on):
            limits = self.supervisor.limits
            woken = self._io.reenable(
                limits.actuator_watchdog,
                limits.feedback_timeout,
                clear_brownout=power is not None and power.on,  # only once the board reports motor power on (R2-4)
            )
            self.states = self._io.states
            if self._io.bus_faults:
                bus, error = min(self._io.bus_faults.items())
                return f"CAN bus {bus}: {error}"
            now = self.hardware.now()
            if not math.isfinite(now):
                return self.check_diverged() or "clock is not finite"
            expected, watchdogs = limits.actuator_watchdog, self._io.watchdogs
            wrong = [
                f"{self._codes[name]} {name} reads {watchdogs[name] * 1000:.0f} ms"
                for name in self._codes
                if name in watchdogs
                and (not math.isfinite(watchdogs[name]) or abs(watchdogs[name] - expected) > 1e-4)
            ]
            if wrong:  # R2-8: an actuator that kept another watchdog would not drop out when the daemon stops
                return (
                    f"the actuators' CAN watchdog is not {expected * 1000:.0f} ms ({'; '.join(wrong)}). "
                    "Restart the daemon; if it stays wrong, check the actuator firmware"
                )
            silent = [
                name
                for name in woken
                if not self.states[name].faults
                and not (
                    self.states[name].enabled
                    and sensor_age_valid(now, self.states[name].time, limits.feedback_timeout)
                )
            ]
            unverified = [
                name
                for name in self._codes
                if name not in watchdogs and name not in silent and not self.states[name].faults
            ]
            pending = silent + unverified
            if not pending:
                self._waking_since = None
            else:
                if (
                    self._waking_since is None
                    or not math.isfinite(self._waking_since)
                    or now - self._waking_since > WAKE_RETRY
                ):
                    self._waking_since = now
                if now - self._waking_since < WAKE_SECONDS:
                    # CAN replies are asynchronous on real buses; the stand skill asks again
                    names = ", ".join(f"{self._codes[name]} {name}" for name in pending)
                    return f"{WAKING} (not answered yet: {names})"
                if unverified:
                    names = ", ".join(f"{self._codes[name]} {name}" for name in unverified)
                    return f"no CAN watchdog read-back (parameter 0x7028) from {names}: the robot will not stand without it"
                # still silent after WAKE_SECONDS: a broken lead or an unpowered branch. The supervisor names it.
        try:
            sample = self.hardware.read_imu()
        except Exception as error:
            return f"{TELEMETRY_FAILED}: read_imu: {type(error).__name__}: {error}"
        if sample is not None:
            self.imu = sample
        reset_now = self.hardware.now()
        if not math.isfinite(reset_now):
            return self.check_diverged() or "clock is not finite"
        return self.supervisor.reset(
            reset_now,
            self.states,
            self.imu,
            estop,
            self.balancing,
            battery,
            voltage_untrusted=voltage_untrusted,
            voltage_untrusted_reason=untrusted_reason,
            volts_order_unproven=order_unproven,
        )

    def shutdown(self) -> None:
        self._io.stop()
