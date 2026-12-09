"""The control loop: one tick reads the robot, runs the active behaviour, and sends through the supervisor.

Behaviours are small objects that turn the robot's state into joint commands. The loop owns timing and
the mode switch. It runs the same on `sim.world.SimRobot` and on the real hardware.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

from lowlevel.gravity import MAX_PAYLOAD_KG, ArmGravity
from lowlevel.hardware import Hardware, ImuSample
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import NOT_STILL, SafeRobot, Supervisor, arm_lag_limit
from lowlevel.safety import Mode as SafetyMode
from spec.robot import (
    ARM_JOINTS,
    CONTROL_RATE_HZ,
    DIMENSIONS,
    LEG_JOINTS,
    POLICY_RATE_HZ,
    SERVO_JOINTS,
    WHEEL_JOINTS,
    Body,
    Joint,
)


def _finite_servo(value: object) -> float | None:
    """`value` as a finite float, or None for None, booleans, non-numbers, overflow ints, NaN or Inf (NEON-R3-3, NEON-R12-6)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        angle = float(value)
    except OverflowError:
        return None
    return angle if math.isfinite(angle) else None


RAMP_SECONDS = 2.0
ARM_SPEED = 1.5
"""rad/s. Arm targets move toward their goal no faster than this."""
SERVO_SPEED = 2.0
"""rad/s. Neck and gripper targets move no faster than this, so a closing jaw meets an object gently."""
STAND_STIFFNESS = 3.0
"""Leg gains while standing without a policy, as a multiple of the policy gains.

Two ankles at the policy gain give 80 N·m/rad. A 19.5 kg robot with its mass 0.51 m up needs more than
98 N·m/rad just to not fall over, so a plain position hold has to be stiffer than the policy's gains.
"""
STAND_PITCH_GAIN = 1.0
"""Radians of ankle pitch per radian of base pitch the IMU reads, added to the stand hold.

A position hold alone rolls the robot back over its heels when it starts from a lean: at the 0.125 in torso (base
6.04 kg) a 2.6 degree lean from idle went to 51 degrees, and the 5.75 kg base peaked at 12 degrees before it
recovered. With this term the same start peaks at 7 degrees and settles near 2. It applies only to a stand called
from idle or a stop. The hold the loop takes over from the walking policy (ControlLoop._settle) stays plain: the policy
hands over a balanced robot, and the term there tipped it at every gait phase tests/test_settle.py tries."""
MAX_SPEED = (0.3, 0.15, 0.6)
"""Hard caps on commanded forward m/s, sideways m/s and turn rad/s. The MCP layer cannot raise them."""
MIN_COMMAND = 0.1
"""Commands shorter than this (as a vector of m/s and rad/s) are zero. Training never shows the policy one."""
START_SPEED = 0.15
START_TURN = 0.3
"""Slowest walking speed (m/s) and turn in place (rad/s) the policy starts from standing still.

Between MIN_COMMAND and these the policy may keep standing. Skills send nothing slower, and
`tools.walk_eval` starts the robot from rest at each of them in both directions.
"""
SETTLE_SECONDS = 1.0
"""A stand from walking waits until the velocity command has been zero this long.

Legs: the policy finishes its last steps first. A stand within 0.3 s of a walk fell at every gait phase tried; at
0.6 s it held (Fable R2 R2-5). Wheels: their ramp down from full speed takes 1.0 s, and the stand pose zeroes the
wheel speeds at once.
"""
STEPPING = (
    "the robot is still stepping. Send a zero velocity: it takes the stand hold by itself once both feet are down, "
    "then call stand again"
)
RAMPING = "stand first, and wait for the stand ramp to finish"
STILL_SPEED = 1.0
"""rad/s. The walking policy steps in place at zero command; the stand hold is taken only while every lower-module
joint is slower than this, both feet down. Taken on a time alone it fell at 2 of 20 gait phases: the joints of a leg in
swing were moving at 7 to 14 rad/s at the switch, against at most 6 in every phase that held."""
STILL_SECONDS = 0.04
"""How long the joints must stay under STILL_SPEED, so a joint passing through zero mid-swing does not count."""
GRIP_REACHED = 0.01
"""Radians. A held hand's gripper this close to a closing target has nothing between its jaws: the object slipped
out. skills.robot.grip_holds draws the same line. This is a simulation figure: the simulated jaw has no friction and rests within
0.001 rad of its target. An STS3215's dead zone, one count (0.0015 rad) either side of its goal in Feetech's STS memory
table, is where it stops correcting, a lower bound on where a real jaw rests, not a measurement of it; free play and
friction can leave an empty jaw further off, and a jaw resting outside this line reads as holding. C5 measures both
gaps on the real grippers and this number is set from them before C7 (re-check 2026-12-02, RR2). An object holds the
jaws off by what is left of the squeeze. At 0.05, half the squeeze, jaws that crept into an object still in them were
called empty (check 2026-12-02, CRS-1). Something that gives the whole squeeze, about 6 mm, reads as dropped."""
DROP_SECONDS = 0.2
"""How long a held gripper must stay at its closing target before the loop forgets the object, so one stray servo
reading drops nothing."""


class Behaviour(Enum):
    IDLE = "idle"
    STAND = "stand"
    WALK = "walk"


class Policy(Protocol):
    """A walking policy: observation in, twelve leg joint offsets out."""

    def act(self, observation: np.ndarray) -> np.ndarray: ...


@dataclass
class Targets:
    """What the layers above ask for. Everything here is a request, limited again before it is used."""

    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    arms: dict[str, float] = field(default_factory=dict)
    servos: dict[str, float] = field(default_factory=dict)
    payload: dict[str, float] = field(default_factory=dict)
    """kg each hand holds at GRIP, by side, for the arm feed-forward (AR2-6). Kept through a stop: a holding gripper keeps
    its squeeze. Dropped with held when the object slips out (ControlLoop.dropped)."""
    held: dict[str, float] = field(default_factory=dict)
    """Width in metres of the object each hand has closed on, by side; a side left out holds nothing. Kept here, not in
    the skills process, so a failed pick, a stop or an MCP server restart does not forget an object still in the hand
    (Fable R3 R3-SW-6). Kept through a stop, like payload."""
    held_heights: dict[str, float] = field(default_factory=dict)
    """Optional total height in metres of each held object, by side, so walk_to checks the carried object's bottom
    clearance against work tables rather than assuming its centre clears (Audit 2026-12-07, OPUS-3)."""
    held_up: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    """Optional unit world-up vector in the hand frame at grasp time (`R_grasp^T @ [0, 0, 1]`), by side, so `place()`
    tracks exact in-hand tilt even across skill/MCP client restarts (OPUS-R11-2)."""
    parked: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Empty arms parked beside an un-retractable obstacle, by side: `{"spot": [x, y, z], "width": float | None,
    "height": float | None}`. Kept in the daemon alongside `held` so MCP/client reconnects never lose parked-arm
    protection (CARBON-R9-1, OPUS-R9-1, NEON-R9-1)."""


def default_commands(body: Body) -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in body.joints}


ACTION_SCALE = 0.25
GAIT_PERIOD = 0.7
"""Seconds per stride. The policy sees a clock with this period and is trained to step in time with it."""
OBSERVATION_SIZE = 3 + 3 + 3 + 3 * len(LEG_JOINTS) + 2


def observation(
    velocity: tuple[float, float, float],
    imu: ImuSample,
    states: Mapping[str, JointState],
    last_action: np.ndarray,
    phase: float,
) -> np.ndarray:
    """The policy input, the same layout in training and on the robot.

    Command, gyro, gravity, leg q, leg dq, last action, then the gait clock as sin and cos of its phase.
    """
    q = [states[j.name].position - j.default for j in LEG_JOINTS]
    dq = [states[j.name].velocity for j in LEG_JOINTS]
    clock = [np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase)]
    return np.concatenate([velocity, imu.gyro, imu.gravity, q, dq, last_action, clock]).astype(np.float32)


class WalkRobot(Protocol):
    """Robot state view required by `Legs.walk`: supervisor, joint states, and freshness-checked IMU."""

    supervisor: Supervisor
    states: Mapping[str, JointState]

    def fresh_imu(self, now: float | None = None) -> ImuSample | None: ...


class Locomotion(Protocol):
    """How a lower module moves the robot. The control loop asks it for its joints' commands each tick."""

    joints: tuple[Joint, ...]
    max_speed: tuple[float, float, float]
    """Caps on forward m/s, sideways m/s and turn rad/s. Zero where the module cannot move that way."""

    def begin_walking(self) -> str | None:
        """Get ready to move. Returns the reason if this module cannot."""
        ...

    def stand(
        self,
        blend: float,
        ramp_from: Mapping[str, float],
        gravity: tuple[float, float, float] | None = None,
    ) -> dict[str, JointCommand]:
        """Hold still. `blend` runs 0 to 1 over the stand ramp, from the positions in `ramp_from`. `gravity` is the
        IMU's unit gravity in the base frame, or None without an IMU reading."""
        ...

    def walk(
        self, velocity: tuple[float, float, float], robot: SafeRobot, now: float
    ) -> dict[str, JointCommand]: ...


POLICY_PERIOD = 1.0 / POLICY_RATE_HZ
TIME_EPSILON = 1e-6
"""Seconds of float rounding allowed when a policy period comes due."""


class Legs:
    """Walking: the learned policy at POLICY_RATE_HZ, and a stiff position hold while standing.

    The policy and its gait clock run on time, not on tick count: it acts when a policy period is due on the hardware
    clock, and the phase advances by the time elapsed. Counting ticks, a loop that could not keep its period ran the
    policy at 40 to 47 Hz with every stride 5 to 20 % long (Fable R2 SN2-3).
    """

    joints = LEG_JOINTS
    max_speed = MAX_SPEED
    BAD_ACTION_LIMIT = 2
    """Non-finite policy actions in a row that are ridden out on the last finite one before the supervisor trips."""

    def __init__(self, policy: Policy | None) -> None:
        self.policy = policy
        self._bad_actions = 0
        self._next_policy: float | None = None
        """When the policy is next due. None until the first action after walking begins."""
        self._policy_time: float | None = None
        """When the policy last acted."""
        self._targets = {j.name: j.default for j in LEG_JOINTS}
        self._last_action = np.zeros(len(LEG_JOINTS), dtype=np.float32)
        self._phase = 0.0

    def begin_walking(self) -> str | None:
        if self.policy is None:
            return "no walking policy is loaded"
        self._last_action[:] = 0.0
        self._phase = 0.0
        self._next_policy = self._policy_time = None
        self._bad_actions = 0
        # Zero action, not the last walk's mid-stride pose, is what a first non-finite action rides out on (Neon M5)
        self._targets = {j.name: j.default for j in LEG_JOINTS}
        return None

    def stand(
        self,
        blend: float,
        ramp_from: Mapping[str, float],
        gravity: tuple[float, float, float] | None = None,
    ) -> dict[str, JointCommand]:
        # max(-1.0, nan) is -1.0: a NaN reading was -pi/2 of lean, full torque into the ankle stops (Neon M5)
        lean = 0.0 if gravity is None or not math.isfinite(gravity[0]) else math.asin(min(1.0, max(-1.0, gravity[0])))
        commands = {}
        for joint in LEG_JOINTS:
            start = ramp_from.get(joint.name, joint.default)
            target = start + blend * (joint.default - start)
            if joint.name.endswith("ankle_pitch"):
                target += STAND_PITCH_GAIN * lean
            commands[joint.name] = JointCommand(
                target, joint.kp * STAND_STIFFNESS, joint.kd * STAND_STIFFNESS
            )
        return commands

    def walk(
        self, velocity: tuple[float, float, float], robot: WalkRobot, now: float
    ) -> dict[str, JointCommand]:
        assert self.policy is not None
        due = self._next_policy is None or now >= self._next_policy - TIME_EPSILON
        imu = robot.fresh_imu(now)
        if due and imu is not None:
            if self._policy_time is not None:
                self._phase = (self._phase + (now - self._policy_time) / GAIT_PERIOD) % 1.0
            self._policy_time = now
            start = now if self._next_policy is None else self._next_policy
            self._next_policy, _ = next_period(start, now, POLICY_PERIOD)  # late: resume on the grid, no burst
            action = self.policy.act(
                observation(velocity, imu, robot.states, self._last_action, self._phase)
            )
            raw = np.asarray(action, dtype=np.float32)
            if np.all(np.isfinite(raw)):  # np.clip keeps NaN, so it is checked, not clipped
                self._bad_actions = 0
                self._last_action = np.clip(raw, -4.0, 4.0)
                for joint, offset in zip(LEG_JOINTS, self._last_action, strict=True):
                    self._targets[joint.name] = joint.default + ACTION_SCALE * float(offset)
            else:
                self._bad_actions += 1
                if self._bad_actions > self.BAD_ACTION_LIMIT:
                    robot.supervisor.trip("the walking policy returned a non-finite action")
        return {j.name: JointCommand(self._targets[j.name], j.kp, j.kd) for j in LEG_JOINTS}


class Fixed:
    """A lower module that cannot move the robot: the stand."""

    joints: tuple[Joint, ...] = ()
    max_speed = (0.0, 0.0, 0.0)

    def begin_walking(self) -> str | None:
        return "the robot is on its stand and cannot move"

    def stand(
        self,
        blend: float,
        ramp_from: Mapping[str, float],
        gravity: tuple[float, float, float] | None = None,
    ) -> dict[str, JointCommand]:
        return {}

    def walk(
        self, velocity: tuple[float, float, float], robot: SafeRobot, now: float
    ) -> dict[str, JointCommand]:
        return {}


class Wheels:
    """Driving: a differential drive. Forward speed and turn rate become the two wheel speeds.

    Requests are ramped at ACCELERATION and TURN_ACCELERATION, so no command can lurch the robot hard enough to tip
    it over its casters. The wheels run in velocity mode: no position gain, a damping gain toward the wheel speed.
    """

    joints = WHEEL_JOINTS
    max_speed = (0.5, 0.0, 1.0)
    ACCELERATION = 0.5
    TURN_ACCELERATION = 1.5
    GAIN = 1.0
    """N·m per rad/s of wheel speed error."""

    def __init__(self) -> None:
        self._forward = 0.0
        self._turn = 0.0
        self._at: float | None = None
        """When walk last ran. The ramps run on the time that passed: one period per call stretched a ramp down over
        every missed period, so the wheels coasted further (Neon review 2026-12-02, minor)."""

    def begin_walking(self) -> str | None:
        self._forward = self._turn = 0.0
        self._at = None
        return None

    def stand(
        self,
        blend: float,
        ramp_from: Mapping[str, float],
        gravity: tuple[float, float, float] | None = None,
    ) -> dict[str, JointCommand]:
        self._forward = self._turn = 0.0
        self._at = None
        return self._command(0.0, 0.0, ramp_from)

    def walk(
        self, velocity: tuple[float, float, float], robot: SafeRobot, now: float
    ) -> dict[str, JointCommand]:
        dt = 1.0 / CONTROL_RATE_HZ if self._at is None else min(max(now - self._at, 0.0), 0.1)
        self._at = now
        self._forward += float(
            np.clip(velocity[0] - self._forward, -self.ACCELERATION * dt, self.ACCELERATION * dt)
        )
        self._turn += float(
            np.clip(velocity[2] - self._turn, -self.TURN_ACCELERATION * dt, self.TURN_ACCELERATION * dt)
        )
        return self._command(self._forward, self._turn, {n: s.position for n, s in robot.states.items()})

    def _command(
        self, forward: float, turn: float, positions: Mapping[str, float]
    ) -> dict[str, JointCommand]:
        half_track, radius = DIMENSIONS.wheel_track / 2, DIMENSIONS.wheel_radius
        speeds = {
            "left_wheel": (forward - turn * half_track) / radius,
            "right_wheel": (forward + turn * half_track) / radius,
        }
        return {
            j.name: JointCommand(positions.get(j.name, 0.0), 0.0, self.GAIN, velocity=speeds[j.name])
            for j in WHEEL_JOINTS
        }


def locomotion(body: Body, policy: Policy | None) -> Locomotion:
    return {"legs": lambda: Legs(policy), "wheels": Wheels, "stand": Fixed}[body.lower]()


class ControlLoop:
    def __init__(self, hardware: Hardware, policy: Policy | None = None, balancing: bool = True) -> None:
        self.hardware = hardware
        self.body = hardware.body
        self.robot = SafeRobot(hardware)
        self.robot.balancing = balancing
        self._lean_hold = False
        """True while the stand hold came from a stand call (from idle or a stop), so it adds STAND_PITCH_GAIN."""
        self.locomotion = locomotion(self.body, policy)
        self.behaviour = Behaviour.IDLE
        self.targets = Targets()
        self.dt = 1.0 / CONTROL_RATE_HZ
        self._ramp_start = 0.0
        self._ramp_from: dict[str, float] = {}
        self._stepping_at = 0.0
        """Last time the robot walked with a nonzero velocity command, or began walking."""
        self._moving_at = 0.0
        """Last time a lower-module joint moved faster than STILL_SPEED while walking, or walking began."""
        self.settle_last: float | None = None
        """Seconds the last walk took from its last velocity command to the stand hold: SETTLE_SECONDS plus however
        long the stillness gate waited. None until a walk has settled. C9 records it against Limits.still_timeout."""
        self._arm_joints = tuple(j for j in self.body.joints if j in ARM_JOINTS)
        self._arm_goal = {j.name: j.default for j in self._arm_joints}
        self._arm_now = dict(self._arm_goal)
        self._next_time = 0.0
        self._servo_now: dict[str, float] = {}
        self._gravity = ArmGravity(joints=self._arm_joints)
        self.sent: dict[str, JointCommand] = {}
        self._servos_frozen = False
        self._frozen: set[str] = set()
        """Servos frozen during the current lock."""
        self.overruns = 0
        """Ticks that started more than one period late."""
        self.missed_periods = 0
        """Periods skipped by those ticks."""
        self.dropped: set[str] = set()
        """Sides whose object slipped out: the gripper reached its closing target while held. held and payload lost
        the side; it leaves this set when held is set for that side again (TKS-1)."""
        self._grip_contact: dict[str, float] = {}
        """Each held hand's gripper angle when held was set. A gripper target below it is a closing one."""
        self._empty_since: dict[str, float] = {}
        self._open_since: dict[str, float] = {}
        self._servo_upper: dict[str, float] = {servo.name: servo.upper for servo in SERVO_JOINTS}

    def _is_closing_squeeze(self, side: str, target: float) -> bool:
        """Whether `target` is an active closing squeeze on `side`'s held object (with `GRIP_REACHED` hysteresis
        below `_grip_contact` so 1-tick encoder jitter or a zero-squeeze freeze is never misclassified, NEON-R6-1)."""
        name = f"{side}_gripper"
        contact = self._grip_contact.get(side)
        if contact is not None:
            return contact - target >= GRIP_REACHED - 1e-9
        now_angle = _finite_servo(self._servo_now.get(name))
        if now_angle is not None and now_angle - target < GRIP_REACHED - 1e-9:
            return False
        if target >= self._servo_upper.get(name, 1.4) - 0.1:
            return False
        return True

    def _holding_grippers(self) -> set[str]:
        """Gripper servo names actively holding a closing squeeze on a held object (TKC-8, W4-PP-C2, NEON-R6-1).

        A held hand with no target or without an active closing squeeze (opening target or frozen near contact)
        is not squeezing and must be frozen on stop/trip rather than left opening."""
        squeezing: set[str] = set()
        for side in self.targets.held:
            name = f"{side}_gripper"
            target = _finite_servo(self.targets.servos.get(name))
            if target is None or not self._is_closing_squeeze(side, target):
                continue
            squeezing.add(name)
        return squeezing

    def check_diverged(self) -> str | None:
        """Latch damping and drop to IDLE immediately if simulated hardware reports numerical divergence."""
        diverged = self.robot.check_diverged()
        if diverged is not None:
            self.behaviour = Behaviour.IDLE
        return diverged

    def servo_lock(self) -> str | None:
        """Why the neck and grippers may not move now, or None. Their 12 V rail is not cut by the e-stop, so software
        stops them: a gripper still closing during a stop would pinch the hand that pressed it."""
        diverged = self.check_diverged()
        if diverged is not None:
            return diverged
        try:
            pressed = self.hardware.estop_pressed()
        except Exception:  # a stop that cannot be read counts as pressed: the servos hold (R2-7)
            pressed = True
        if pressed:
            return "emergency stop pressed"
        if self.robot.supervisor.tripped:
            return f"the robot is stopped: {self.robot.supervisor.reason}. Call stand first"
        return None

    def freeze_servos(self) -> None:
        """Hold the neck and grippers where they are now. Each servo is frozen once per lock, and only once its angle
        has really been read: at boot the servo driver may have read nothing yet, and a guessed angle written back as a
        goal would snap the grippers shut. A servo that answers later is frozen then. A gripper holding an object keeps
        its goal: it is closed on the object, so there is no pinch to stop, and its goal at the jaw's own angle would ask
        for no squeeze and let the object slip (review 2026-12-01, TKC-8)."""
        if self._servos_frozen:
            return
        holding = self._holding_grippers()
        # Drop any non-holding target not yet frozen from a live reading BEFORE reading hardware so a physical E-stop
        # or trip during a servo read outage (or a raising servo_angles()) can never replay stale pre-stop servo goals
        # after stand() (TKC-8, CARBON-R5-1).
        for name in list(self.targets.servos):
            if name not in self._frozen and name not in holding:
                del self.targets.servos[name]
                self._servo_now.pop(name, None)
        for name in list(self._servo_now):
            if name not in self._frozen and name not in holding:
                del self._servo_now[name]
        for name, raw in self.hardware.servo_angles().items():
            if name in self._frozen:
                continue
            angle = _finite_servo(raw)
            if angle is None:
                continue
            self._frozen.add(name)
            if name in holding:
                continue
            self.targets.servos[name] = angle
            self._servo_now[name] = angle
            self.hardware.set_servo(name, angle)
        self._servos_frozen = all(servo.name in self._frozen for servo in SERVO_JOINTS)

    def set_held(
        self,
        side: str,
        width: float | None,
        height: float | None = None,
        held_up: Sequence[float] | None = None,
    ) -> str | None:
        """Record that `side`'s hand closed on an object `width` metres wide (and optionally `height` metres tall and
        in-hand world-up vector `held_up`), or with None that it holds nothing. Either way the side leaves `dropped`.
        Returns why it was refused, or None.

        A jaw already resting at its target has nothing between its jaws, and recorded as holding, its contact was the
        target itself, so no closing target was ever below it and the hand never read as dropped: it is refused. The
        jaw is read before anything is recorded, so a read that raises leaves no held hand that nothing watches (Neon
        review 2026-12-02, M11)."""
        if side not in ("left", "right"):
            return f"no hand '{side}': left or right"
        if width is None:
            self._forget(side)
            self.targets.held.pop(side, None)
            self.targets.held_heights.pop(side, None)
            self.targets.held_up.pop(side, None)
            return None
        w_val = _finite_servo(width)
        if w_val is None:
            return "object width must be a finite number"
        if w_val <= 0.0:
            self._forget(side)
            self.targets.held.pop(side, None)
            self.targets.held_heights.pop(side, None)
            self.targets.held_up.pop(side, None)
            return None
        h_val: float | None = None
        if height is not None:
            h_val = _finite_servo(height)
            if h_val is None or h_val <= 0.0:
                return "object height must be finite and positive"
        up_val: tuple[float, float, float] | None = None
        if held_up is not None:
            if (
                isinstance(held_up, (str, bytes))
                or not isinstance(held_up, (Sequence, np.ndarray))
                or getattr(held_up, "ndim", 1) != 1
                or len(held_up) != 3
            ):
                return "held_up must be a 3-element [ux, uy, uz] unit vector"
            comps: list[float] = []
            for comp in held_up:
                val = _finite_servo(comp)
                if val is None:
                    return "held_up coordinates must be finite numbers"
                comps.append(val)
            scale = max(abs(c) for c in comps)
            if scale == 0.0:
                return "held_up must be a non-zero vector"
            scaled = (comps[0] / scale, comps[1] / scale, comps[2] / scale)
            norm_s = math.hypot(*scaled)
            if not math.isfinite(norm_s) or norm_s <= 0.0 or (scale < 1e-6 and scale * norm_s < 1e-6):
                return "held_up must be a non-zero vector"
            up_val = (scaled[0] / norm_s, scaled[1] / norm_s, scaled[2] / norm_s)
        name = f"{side}_gripper"
        angle = _finite_servo(self.hardware.servo_angles().get(name))
        target = _finite_servo(self.targets.servos.get(name))
        # One-sided, as the drop watch and skills.robot.grip_holds: a jaw that closed past its target with nothing in
        # it was recorded as holding, its contact under the target, and the drop watch never saw it (Neon re-check
        # 2026-12-02, tk1-control-4 R4-2)
        if None not in (angle, target) and angle - target < GRIP_REACHED:
            return f"the {side} gripper is at or past its target, {angle:.3f} rad, so it holds nothing"
        self._forget(side)
        self.targets.parked.pop(side, None)
        self.targets.held[side] = w_val
        if h_val is not None:
            self.targets.held_heights[side] = h_val
        else:
            self.targets.held_heights.pop(side, None)
        if up_val is not None:
            self.targets.held_up[side] = up_val
        else:
            self.targets.held_up.pop(side, None)
        if angle is not None:  # not read yet: _watch_grips takes its first reading as the contact
            self._grip_contact[side] = angle
        return None

    def set_parked(
        self,
        side: str,
        spot: Sequence[float] | None,
        width: float | None = None,
        height: float | None = None,
    ) -> str | None:
        """Record that `side`'s empty arm is parked beside an obstacle at `spot` (base frame) of `(width, height)`,
        or clear the record when `spot` is None. Returns why it was refused, or None (CARBON-R9-1, NEON-R10-7)."""
        if side not in ("left", "right"):
            return f"no hand '{side}': left or right"
        if spot is None:
            self.targets.parked.pop(side, None)
            return None
        if side in self.targets.held:
            return f"the {side} hand holds something and cannot be marked parked"
        if (
            isinstance(spot, (str, bytes))
            or not isinstance(spot, (Sequence, np.ndarray))
            or getattr(spot, "ndim", 1) != 1
            or len(spot) != 3
        ):
            return "parked obstacle spot must be a 3-element [x, y, z] sequence"
        coords: list[float] = []
        for coord in spot:
            val = _finite_servo(coord)
            if val is None:
                return "parked obstacle spot coordinates must be finite numbers"
            coords.append(val)
        w_val: float | None = None
        if width is not None:
            w_val = _finite_servo(width)
            if w_val is None or w_val <= 0.0:
                return "parked obstacle width must be finite and positive"
        h_val: float | None = None
        if height is not None:
            h_val = _finite_servo(height)
            if h_val is None or h_val <= 0.0:
                return "parked obstacle height must be finite and positive"
        self.targets.parked[side] = {"spot": coords, "width": w_val, "height": h_val}
        return None

    def _forget(self, side: str) -> None:
        self.dropped.discard(side)
        self._empty_since.pop(side, None)
        self._open_since.pop(side, None)
        self._grip_contact.pop(side, None)

    def _watch_grips(self, now: float) -> None:
        """Forget an object that slipped out of a held hand (closing target reached, TKS-1) or was explicitly
        opened past contact without a caller clearing held/payload (W4-PP-C2, NEON-R7-6)."""
        if not self.targets.held or not math.isfinite(now):
            return
        angles = self.hardware.servo_angles()
        for side in list(self.targets.held):
            name = f"{side}_gripper"
            target = _finite_servo(self.targets.servos.get(name))
            angle = _finite_servo(angles.get(name))
            contact = self._grip_contact.get(side)
            if contact is None and angle is not None:  # first read after set_held; at its target it holds nothing (M11)
                at_target = target is not None and angle - target < GRIP_REACHED  # or past it (R4-2)
                contact = self._grip_contact[side] = math.inf if at_target else angle
            cmd = _finite_servo(self._servo_now.get(name))
            # While the slew climbs from GRIP_CLOSED up to a relaxed squeeze target, the servo is still commanding
            # `cmd < target`; judge drop against the actual closing command `min(target, cmd)` so a held object
            # compressed below `target` during that 0.4 s ramp is not falsely declared dropped.
            effective = target if target is None or cmd is None else min(target, cmd)
            squeezing = target is not None and contact is not None and contact - target >= GRIP_REACHED - 1e-9
            empty = squeezing and None not in (effective, angle) and angle - effective < GRIP_REACHED
            upper_open = self._servo_upper.get(name, 1.4) - 0.1
            opened = (
                None not in (target, angle, contact)
                and not squeezing
                and target >= contact + 0.05
                and target >= min(contact + 0.1, upper_open)
                and angle >= contact + 0.05
                and angle >= min(contact + 0.15, upper_open)
            )
            if empty:
                self._open_since.pop(side, None)
                if now - self._empty_since.setdefault(side, now) >= DROP_SECONDS:
                    del self.targets.held[side]
                    self.targets.held_heights.pop(side, None)
                    self.targets.held_up.pop(side, None)
                    self.targets.payload.pop(side, None)
                    self._grip_contact.pop(side, None)
                    self._empty_since.pop(side, None)
                    self.dropped.add(side)
            elif opened:
                self._empty_since.pop(side, None)
                if now - self._open_since.setdefault(side, now) >= DROP_SECONDS:
                    del self.targets.held[side]
                    self.targets.held_heights.pop(side, None)
                    self.targets.held_up.pop(side, None)
                    self.targets.payload.pop(side, None)
                    self._grip_contact.pop(side, None)
                    self._open_since.pop(side, None)
            else:
                self._empty_since.pop(side, None)
                self._open_since.pop(side, None)

    def start(self) -> None:
        self.robot.start()
        self._next_time = self.hardware.now()

    def stand(self) -> str | None:
        """Leave damping and ramp to the standing pose. Returns the reason if the supervisor refuses.

        Already standing, it changes nothing: the arm keeps its goal, so a stand while holding something does not drop
        it. Leaving damping, after a stop or on a daemon's first stand, the arms hold where they rest, not at a goal
        from before the stop and not at the hanging pose: a straight move from where an arm fell to either can sweep
        through a table, and a daemon that stopped left its arms wherever they fell (Fable R3 R3-SW-2). A caller
        that wants the hanging pose asks for it with set_arms.

        From walking it always refuses (STEPPING): the loop itself takes the stand hold once the command has been zero
        for SETTLE_SECONDS and both feet are down (see _lower_commands). Switching mid-swing drops the robot.
        """
        diverged = self.check_diverged()
        if diverged is not None:
            return diverged
        supervisor = self.robot.supervisor
        blocked = self.robot.board_block()
        if blocked is not None:
            if supervisor.mode == SafetyMode.RUNNING:
                supervisor.trip(blocked)
                self.behaviour = Behaviour.IDLE
            return blocked
        if self.behaviour == Behaviour.STAND and supervisor.mode == SafetyMode.RUNNING:
            return None
        if self.behaviour == Behaviour.WALK and supervisor.mode == SafetyMode.RUNNING:
            waited = self.settle_wait()
            if waited is not None and waited >= supervisor.limits.still_timeout:
                return NOT_STILL  # by name, so an unbounded wait on hardware is not reported as 'still stepping' for ever
            return STEPPING
        was_tripped = supervisor.tripped
        refused = self.robot.reset()
        # A wake paces the actuators for up to 14 ms under the daemon's lock: the next period starts from now, so that
        # wait is not counted as missed periods or as a late command (Neon review 2026-12-02, M5)
        self._next_time = max(self._next_time, self.hardware.now())
        if refused is not None:
            return refused
        self.targets.arms.clear()
        self.targets.arms.update({j.name: self.robot.states[j.name].position for j in self._arm_joints})
        holding = self._holding_grippers()
        if was_tripped:
            # Never replay pre-stop non-holding servo goals after a trip/E-stop even if servos were unreadable
            # or moved while stopped; holding grippers keep their squeeze (TKC-8, CARBON-R5-1).
            self.targets.servos = {
                name: goal for name, goal in self.targets.servos.items() if name in holding
            }
            # Any held side excluded from `holding` (stopped mid-open, now frozen at zero squeeze) has no closing
            # target left for `_watch_grips` to monitor: clear its hold/payload rather than entering RUNNING with
            # phantom held/payload and a blind drop-watch (NEON-R6-1).
            for side in list(self.targets.held):
                if f"{side}_gripper" not in holding:
                    self._forget(side)
                    self.targets.held.pop(side, None)
                    self.targets.held_heights.pop(side, None)
                    self.targets.held_up.pop(side, None)
                    self.targets.payload.pop(side, None)
        for name in list(self._servo_now):
            if name not in holding:
                del self._servo_now[name]
        self._ramp_start = self.hardware.now()
        self._ramp_from = {name: state.position for name, state in self.robot.states.items()}
        self._arm_now = {j.name: self.robot.states[j.name].position for j in self._arm_joints}
        self._lean_hold = True
        self.behaviour = Behaviour.STAND
        return None

    def walk(self) -> str | None:
        diverged = self.check_diverged()
        if diverged is not None:
            return diverged
        if self.robot.supervisor.mode != SafetyMode.RUNNING:
            return f"the robot is stopped: {self.robot.supervisor.reason}. Call stand first"
        blocked = self.robot.board_block()
        if blocked is not None:
            self.robot.supervisor.trip(blocked)
            self.behaviour = Behaviour.IDLE
            return blocked
        overloaded = self.robot.supervisor.overloaded()
        if overloaded is not None:
            return overloaded
        if self.behaviour != Behaviour.STAND or self.hardware.now() - self._ramp_start < RAMP_SECONDS:
            return RAMPING
        rest = self.robot.supervisor.walk_rest(self.robot.states)
        if rest is not None:
            return rest
        refused = self.locomotion.begin_walking()
        if refused is not None:
            return refused
        self._stepping_at = self._moving_at = self.hardware.now()
        self.behaviour = Behaviour.WALK
        return None

    def _settle(self, now: float) -> None:
        """Walking with no command for SETTLE_SECONDS: take the stand hold from where the legs are. No supervisor reset,
        so the epoch does not move. The legs never wait braced in the gait stance after a failed or cancelled walk_to,
        or a client that stopped refreshing its velocity (AR2-7, review RS-2 and RS-3)."""
        self.settle_last = now - self._stepping_at
        self._ramp_start = now
        self._lean_hold = False
        self._ramp_from = {name: state.position for name, state in self.robot.states.items()}
        self.behaviour = Behaviour.STAND

    def idle(self) -> None:
        self.behaviour = Behaviour.IDLE

    def _limited_velocity(self) -> tuple[float, float, float]:
        caps = self.locomotion.max_speed
        limited = tuple(
            float(np.clip(v, -cap, cap)) for v, cap in zip(self.targets.velocity, caps, strict=True)
        )
        return limited if float(np.linalg.norm(limited)) >= MIN_COMMAND else (0.0, 0.0, 0.0)

    def _walk_velocity(self) -> tuple[float, float, float]:
        """The velocity the lower module walks on. Overloaded: zero, so the settle takes the stand hold once both
        feet are down. The target itself is dropped, not hidden: an overload that cleared inside the velocity hold
        walked on again on the old command with no new one sent (Neon review 2026-12-02, minor)."""
        if self.robot.supervisor.loop_overloaded:
            self.targets.velocity = (0.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0)
        return self._limited_velocity()

    def settle_wait(self) -> float | None:
        """Seconds a walking robot has gone without a velocity command and without taking the stand hold yet. None
        while it is commanded or not walking. Past Limits.still_timeout, `stand` fails by name."""
        if self.behaviour != Behaviour.WALK or any(self._walk_velocity()):
            return None
        return self.hardware.now() - self._stepping_at

    def _arm_commands(self, now: float | None = None) -> dict[str, JointCommand]:
        if not self._arm_joints:
            return {}
        measured = {name: state.position for name, state in self.robot.states.items()}
        max_step = ARM_SPEED * self.dt
        for side in ("left", "right"):
            side_joints = [j for j in self._arm_joints if j.name.startswith(f"{side}_")]
            deltas: dict[str, float] = {}
            for joint in side_joints:
                goal = self.targets.arms.get(joint.name, self._arm_goal[joint.name])
                goal = min(max(goal, joint.lower), joint.upper)
                deltas[joint.name] = goal - self._arm_now[joint.name]
            largest = max((abs(d) for d in deltas.values()), default=0.0)
            scale = min(1.0, max_step / largest) if largest > 0.0 else 0.0
            for joint in side_joints:
                step = deltas[joint.name] * scale
                behind = self._arm_now[joint.name] - measured[joint.name]
                if abs(behind) > arm_lag_limit(joint, self.robot.supervisor.limits) and step * behind > 0.0:
                    continue  # TKC-1: a held-back joint's target waits for it, so a blocked arm is not pushed at the limit
                self._arm_now[joint.name] += step
        imu = self.robot.fresh_imu(now)
        down = None if imu is None else np.array(imu.gravity)
        payload = {side: min(max(kg, 0.0), MAX_PAYLOAD_KG) for side, kg in self.targets.payload.items()}
        hold = self._gravity.torques(measured, down, payload)
        return {
            j.name: JointCommand(self._arm_now[j.name], j.kp, j.kd, torque=hold[j.name]) for j in self._arm_joints
        }

    def weigh(self, side: str) -> float:
        """The mass at `side`'s grip that the arm's measured torques imply, kg, unclamped. Valid with the arm still."""
        states = self.robot.states
        angles = {name: state.position for name, state in states.items()}
        torques = {name: state.torque for name, state in states.items()}
        imu = self.robot.fresh_imu()
        down = None if imu is None else np.array(imu.gravity)
        return self._gravity.weigh(side, angles, torques, down)  # type: ignore[arg-type]

    def _lower_commands(self, now: float) -> dict[str, JointCommand]:
        if self.behaviour == Behaviour.WALK:
            velocity = self._walk_velocity()
            states = self.robot.states
            if any(abs(states[j.name].velocity) >= STILL_SPEED for j in self.locomotion.joints):
                self._moving_at = now
            if any(velocity):
                self._stepping_at = now
            elif now - self._stepping_at >= SETTLE_SECONDS and now - self._moving_at >= STILL_SECONDS:
                self._settle(now)  # only with both feet down: the stiff hold taken mid-swing drops the robot
            if self.behaviour == Behaviour.WALK:
                return self.locomotion.walk(velocity, self.robot, now)
        blend = min(1.0, (now - self._ramp_start) / RAMP_SECONDS)
        # In the hoist tilt means nothing (the harness ignores it), so the stand does not lean on it (Neon M5)
        imu = self.robot.fresh_imu(now)
        leans = imu is not None and self._lean_hold and self.robot.balancing
        gravity = imu.gravity if leans else None
        return self.locomotion.stand(0.5 - 0.5 * math.cos(math.pi * blend), self._ramp_from, gravity)

    def wait(self) -> None:
        """Wait on the wall clock for the next period to start, touching no state. The daemon calls this outside its
        lock, so RPC callers get in while the loop sleeps."""
        if math.isfinite(self._next_time):
            self.hardware.pace(self._next_time)

    def tick(self) -> None:
        """One control period: wait for its start, read, decide, send."""
        scheduled = self._next_time
        if math.isfinite(scheduled):
            self.hardware.sleep_until(scheduled)
        now = self.hardware.now()
        if math.isfinite(now):
            self._next_time, missed = next_period(scheduled, now, self.dt)
            if missed:
                self.overruns += 1
                self.missed_periods += missed
            self.robot.supervisor.note_timing(now, missed)  # the overload rule reads the counters (SN2-3)
        else:
            self.check_diverged()
        self.robot.read()
        self.check_diverged()
        # Sample post-read clock so real-hardware IMU/CAN packets stamped during robot.read() never read as future-dated.
        read_now = self.hardware.now()
        if not math.isfinite(read_now):
            self.check_diverged()
        if self.robot.supervisor.mode == SafetyMode.DAMPING:
            self.behaviour = Behaviour.IDLE
        if self.behaviour == Behaviour.IDLE:
            commands = None
        else:
            commands = self._lower_commands(read_now) | self._arm_commands(read_now)
        # The period's scheduled start is when this command was due: a tick that starts more than command_timeout late
        # trips 'no command' (R2-8; before, the rule could never fire)
        self.sent = self.robot.command(commands, scheduled)
        if self.robot.supervisor.mode == SafetyMode.DAMPING:
            # Again after the command, where most trips happen: else the loop says STAND or WALK on a damping robot
            # until the next period, and walk answers ok (Neon review 2026-12-02, M3)
            self.behaviour = Behaviour.IDLE
        if self.servo_lock() is not None:
            self._empty_since.clear()
            self._open_since.clear()
            self.freeze_servos()
            return
        self._watch_grips(read_now)
        self._servos_frozen = False
        self._frozen.clear()
        if not self.targets.servos:
            self._servo_now.clear()
            return
        step = SERVO_SPEED * self.dt
        faulted = getattr(self.hardware, "servo_faults", dict)()
        measured = self.hardware.servo_angles()
        for servo in SERVO_JOINTS:
            if servo.name in faulted:
                # Pause and drop slew state while faulted/BUS_DOWN so reconnect re-seeds from live angle (CARBON-R5-1, Deep W2 m4).
                self._servo_now.pop(servo.name, None)
                continue
            live = _finite_servo(measured.get(servo.name))
            if live is None:
                self._servo_now.pop(servo.name, None)
                continue
            if servo.name not in self.targets.servos:
                self._servo_now.pop(servo.name, None)
                continue
            raw_goal = _finite_servo(self.targets.servos[servo.name])
            if raw_goal is None:
                continue
            goal = min(max(raw_goal, servo.lower), servo.upper)
            current = self._servo_now.get(servo.name)
            if current is None or not math.isfinite(current):
                # R3-SW-7 / CARBON-R5-1: the first goal after a clean start, stop, or bus outage slews from where the
                # servo is. The driver sends goals at the servo's full speed, so starting at a stale angle would swing
                # the head or jaw at 2.4x SERVO_SPEED.
                current = live
            if not servo.lower - 0.15 <= current <= servo.upper + 0.15:
                # Deep W2 M2 defense-in-depth: never slew from an out-of-range/aliased reading (e.g. wrapped encoder
                # or slipped horn), which would drive the servo the long way into its hard stop.
                self._servo_now.pop(servo.name, None)
                continue
            next_angle = current + min(max(goal - current, -step), step)
            if not math.isfinite(next_angle):
                continue
            self._servo_now[servo.name] = next_angle
            self.hardware.set_servo(servo.name, next_angle)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * CONTROL_RATE_HZ)):
            self.tick()


_MAX_MISSED_PERIODS = 1_000_000_000
"""Upper bound on a single call's reported missed periods when a clock jump exceeds float64 sub-period precision."""


def _resync_next(now: float, dt: float) -> float:
    """Return a finite next period strictly after `now` when representable, else fall back safely to `now`."""
    candidate = now + dt
    if math.isfinite(candidate) and candidate > now:
        return candidate
    if not math.isfinite(candidate) and now < sys.float_info.max:
        return sys.float_info.max
    nxt = math.nextafter(now, math.inf)
    return nxt if math.isfinite(nxt) else now


def next_period(scheduled: float, now: float, dt: float) -> tuple[float, int]:
    """The start of the period after the one scheduled at `scheduled`, and how many periods were skipped.

    A tick that starts more than one period late skips to the next period boundary. Running the missed periods back
    to back would burst CAN frames and run the policy several times in a row, which training never saw.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        return (now if math.isfinite(now) else scheduled), 0
    if not math.isfinite(now):
        return now, 0
    if not math.isfinite(scheduled):
        return _resync_next(now, dt), 0
    late = now - scheduled
    if not math.isfinite(late):
        missed = _MAX_MISSED_PERIODS if now > scheduled else 0
        return _resync_next(now, dt), missed
    if late < -dt:
        return _resync_next(now, dt), 0
    if max(abs(scheduled), abs(now), abs(late)) * sys.float_info.epsilon >= dt:
        if late >= dt:
            quotient = late // dt
            missed = (
                _MAX_MISSED_PERIODS
                if not math.isfinite(quotient) or quotient >= _MAX_MISSED_PERIODS
                else int(quotient)
            )
        else:
            missed = 0
        return _resync_next(now, dt), missed
    if late >= dt:
        quotient = late // dt
        if not math.isfinite(quotient) or quotient >= _MAX_MISSED_PERIODS:
            return _resync_next(now, dt), _MAX_MISSED_PERIODS
        missed = int(quotient)
    else:
        missed = 0
    next_time = scheduled + (missed + 1) * dt
    if not math.isfinite(next_time):
        return _resync_next(now, dt), min(missed, _MAX_MISSED_PERIODS)
    for _ in range(2):  # at most 2 rounding-adjustment steps; if still <= now, resync in O(1)
        if next_time > now:
            return next_time, missed
        candidate = next_time + dt
        if not math.isfinite(candidate) or candidate <= next_time:
            break
        next_time = candidate
        missed += 1
    if next_time <= now:
        return _resync_next(now, dt), min(missed, _MAX_MISSED_PERIODS)
    return next_time, missed
