"""The control loop: one tick reads the robot, runs the active behaviour, and sends through the supervisor.

Behaviours are small objects that turn the robot's state into joint commands. The loop owns timing and
the mode switch. It runs the same on `sim.world.SimRobot` and on the real hardware.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np

from lowlevel.hardware import Hardware, ImuSample
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import Mode as SafetyMode
from lowlevel.safety import SafeRobot
from spec.robot import ARM_JOINTS, CONTROL_RATE_HZ, JOINTS, LEG_JOINTS, POLICY_RATE_HZ, SERVO_JOINTS

RAMP_SECONDS = 2.0
ARM_SPEED = 1.5
"""rad/s. Arm targets move toward their goal no faster than this."""
STAND_STIFFNESS = 3.0
"""Leg gains while standing without a policy, as a multiple of the policy gains.

Two ankles at the policy gain give 80 N·m/rad. A 19.5 kg robot with its mass 0.51 m up needs more than
98 N·m/rad just to not fall over, so a plain position hold has to be stiffer than the policy's gains.
"""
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


def default_commands() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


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


class ControlLoop:
    def __init__(self, hardware: Hardware, policy: Policy | None = None, balancing: bool = True) -> None:
        self.hardware = hardware
        self.robot = SafeRobot(hardware)
        self.robot.balancing = balancing
        self.policy = policy
        self.behaviour = Behaviour.IDLE
        self.targets = Targets()
        self.dt = 1.0 / CONTROL_RATE_HZ
        self._decimation = round(CONTROL_RATE_HZ / POLICY_RATE_HZ)
        self._tick = 0
        self._ramp_start = 0.0
        self._ramp_from: dict[str, float] = {}
        self._arm_goal = {j.name: j.default for j in ARM_JOINTS}
        self._arm_now = dict(self._arm_goal)
        self._leg_targets = {j.name: j.default for j in LEG_JOINTS}
        self._last_action = np.zeros(len(LEG_JOINTS), dtype=np.float32)
        self._phase = 0.0
        self._next_time = 0.0
        self.sent: dict[str, JointCommand] = {}

    def start(self) -> None:
        self.robot.start()
        self._next_time = self.hardware.now()

    def stand(self) -> str | None:
        """Leave damping and ramp to the standing pose. Returns the reason if the supervisor refuses."""
        refused = self.robot.reset()
        if refused is not None:
            return refused
        self._ramp_start = self.hardware.now()
        self._ramp_from = {name: state.position for name, state in self.robot.states.items()}
        self._arm_now = {j.name: self.robot.states[j.name].position for j in ARM_JOINTS}
        self.behaviour = Behaviour.STAND
        return None

    def walk(self) -> str | None:
        if self.policy is None:
            return "no walking policy is loaded"
        if self.behaviour != Behaviour.STAND or self.hardware.now() - self._ramp_start < RAMP_SECONDS:
            return "stand first, and wait for the stand ramp to finish"
        self._last_action[:] = 0.0
        self._phase = 0.0
        self.behaviour = Behaviour.WALK
        return None

    def idle(self) -> None:
        self.behaviour = Behaviour.IDLE

    def _limited_velocity(self) -> tuple[float, float, float]:
        limited = tuple(
            float(np.clip(v, -cap, cap)) for v, cap in zip(self.targets.velocity, MAX_SPEED, strict=True)
        )
        return limited if float(np.linalg.norm(limited)) >= MIN_COMMAND else (0.0, 0.0, 0.0)

    def _arm_commands(self) -> dict[str, JointCommand]:
        for joint in ARM_JOINTS:
            goal = self.targets.arms.get(joint.name, self._arm_goal[joint.name])
            goal = min(max(goal, joint.lower), joint.upper)
            step = ARM_SPEED * self.dt
            self._arm_now[joint.name] += min(max(goal - self._arm_now[joint.name], -step), step)
        return {j.name: JointCommand(self._arm_now[j.name], j.kp, j.kd) for j in ARM_JOINTS}

    def _stand_commands(self, now: float) -> dict[str, JointCommand]:
        blend = min(1.0, (now - self._ramp_start) / RAMP_SECONDS)
        blend = 0.5 - 0.5 * math.cos(math.pi * blend)
        commands = {}
        for joint in LEG_JOINTS:
            start = self._ramp_from.get(joint.name, joint.default)
            target = start + blend * (joint.default - start)
            commands[joint.name] = JointCommand(
                target, joint.kp * STAND_STIFFNESS, joint.kd * STAND_STIFFNESS
            )
        return commands

    def _walk_commands(self) -> dict[str, JointCommand]:
        assert self.policy is not None
        if self._tick % self._decimation == 0 and self.robot.imu is not None:
            action = self.policy.act(
                observation(
                    self._limited_velocity(),
                    self.robot.imu,
                    self.robot.states,
                    self._last_action,
                    self._phase,
                )
            )
            self._phase = (self._phase + 1.0 / (POLICY_RATE_HZ * GAIT_PERIOD)) % 1.0
            self._last_action = np.clip(np.asarray(action, dtype=np.float32), -4.0, 4.0)
            for joint, offset in zip(LEG_JOINTS, self._last_action, strict=True):
                self._leg_targets[joint.name] = joint.default + ACTION_SCALE * float(offset)
        return {j.name: JointCommand(self._leg_targets[j.name], j.kp, j.kd) for j in LEG_JOINTS}

    def tick(self) -> None:
        """One control period: wait for its start, read, decide, send."""
        self.hardware.sleep_until(self._next_time)
        self._next_time += self.dt
        now = self.hardware.now()
        self.robot.read()
        if self.robot.supervisor.mode == SafetyMode.DAMPING:
            self.behaviour = Behaviour.IDLE
        if self.behaviour == Behaviour.IDLE:
            commands = None
        else:
            legs = self._walk_commands() if self.behaviour == Behaviour.WALK else self._stand_commands(now)
            commands = legs | self._arm_commands()
        self.sent = self.robot.command(commands)
        for servo in SERVO_JOINTS:
            if servo.name in self.targets.servos:
                angle = min(max(self.targets.servos[servo.name], servo.lower), servo.upper)
                self.hardware.set_servo(servo.name, angle)
        self._tick += 1

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * CONTROL_RATE_HZ)):
            self.tick()
