"""Batched walking environment for the policy trainer, stepped across CPU threads by mujoco.rollout.

Observation, action scale and joint order are imported from lowlevel.control, the module that runs
the policy on the robot, so training and deployment cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from lowlevel.control import ACTION_SCALE, GAIT_PERIOD, MIN_COMMAND, OBSERVATION_SIZE
from sim.model import TRAINING_TIMESTEP, build_mjcf
from sim.world import default_bodies
from spec.robot import JOINTS, LEG_JOINTS, POLICY_RATE_HZ

DT = 1.0 / POLICY_RATE_HZ
SUBSTEPS = round(DT / TRAINING_TIMESTEP)
EPISODE_STEPS = round(20.0 / DT)
COMMAND_STEPS = round(4.0 / DT)
PUSH_STEPS = round(6.0 / DT)
AIR_TIME_TARGET = 0.35
PRIVILEGED_SIZE = OBSERVATION_SIZE + 3 + 2
SWING_CLEARANCE = 0.05


def clock(phase: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase)], axis=1)


def expected_swing(phase: np.ndarray) -> np.ndarray:
    """(n, 2): whether each foot should be in the air. Left swings early in the stride, right late, with double support between."""
    return np.stack([(phase > 0.05) & (phase < 0.45), (phase > 0.55) & (phase < 0.95)], axis=1)


@dataclass(frozen=True)
class Rewards:
    track_linear: float = 2.0
    track_angular: float = 1.0
    vertical_velocity: float = -0.5
    roll_pitch_rate: float = -0.05
    flat_orientation: float = -2.0
    action_rate: float = -0.01
    torque: float = -4.0e-5
    joint_acceleration: float = -2.5e-7
    joint_limit: float = -2.0
    air_time: float = 1.0
    gait_contact: float = 1.0
    """Per foot: down when the clock says stance, up when it says swing. Both down while standing."""
    swing_height: float = 1.0
    """Per foot in swing: sole height, saturating at SWING_CLEARANCE."""
    foot_slide: float = -0.2
    hip_deviation: float = -0.6
    ankle_roll_deviation: float = -0.4
    stand_still: float = -0.4
    base_height: float = -20.0
    torque_over_budget: float = -0.3
    """Per N·m above each joint's budget: 90% of what tools.walk_eval allows, peak torque / 1.2."""
    termination: float = -200.0
    alive: float = 0.5
    planted: float = -1.0
    """Both feet down for more than 0.4 s while a move is commanded: the policy must step, not lean."""


@dataclass(frozen=True)
class Ranges:
    forward: tuple[float, float] = (-0.3, 0.6)
    sideways: tuple[float, float] = (-0.2, 0.2)
    turn: tuple[float, float] = (-0.8, 0.8)
    standing_share: float = 0.15
    friction: tuple[float, float] = (0.5, 1.2)
    base_mass: tuple[float, float] = (-1.0, 2.0)
    gain: tuple[float, float] = (0.85, 1.15)
    armature: tuple[float, float] = (0.7, 1.5)
    friction_loss: tuple[float, float] = (0.5, 2.0)
    encoder_offset: float = 0.02
    push: float = 0.4
    delay_substeps: tuple[int, int] = (0, 2)


def _rotate_inverse(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors into the body frames given by w, x, y, z quaternions."""
    w, xyz = quaternion[:, :1], quaternion[:, 1:]
    cross = np.cross(xyz, vector)
    return vector - 2.0 * w * cross + 2.0 * np.cross(xyz, cross)


class WalkEnv:
    def __init__(
        self,
        num_envs: int,
        threads: int,
        seed: int = 0,
        variants: int = 32,
        rewards: Rewards = Rewards(),
        ranges: Ranges = Ranges(),
    ) -> None:
        self.n = num_envs
        self.rewards, self.ranges = rewards, ranges
        self.rng = np.random.default_rng(seed)
        xml = build_mjcf(default_bodies(), training=True)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self._variants = [self._randomized(xml) for _ in range(variants)]
        self._models = [self._variants[i % variants] for i in range(num_envs)]
        self._data = [mujoco.MjData(self.model) for _ in range(threads)]
        self._pool = rollout.Rollout(nthread=threads)
        self._nstate = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        m = self.model
        self.nq, self.nv, self.nu = m.nq, m.nv, m.nu
        self._leg_ctrl = np.array([m.actuator(j.name).id for j in LEG_JOINTS])
        self._leg_q = np.array([m.joint(j.name).qposadr[0] for j in LEG_JOINTS])
        self._leg_v = np.array([m.joint(j.name).dofadr[0] for j in LEG_JOINTS])
        self._default = np.array([j.default for j in LEG_JOINTS])
        self._lower = np.array([j.lower for j in LEG_JOINTS])
        self._upper = np.array([j.upper for j in LEG_JOINTS])
        self._kp = np.array([j.kp for j in LEG_JOINTS])
        self._kd = np.array([j.kd for j in LEG_JOINTS])
        self._limit = np.array([j.torque_limit for j in LEG_JOINTS])
        self._budget = np.array([0.9 * j.actuator.peak_torque / 1.2 for j in LEG_JOINTS])
        names = [j.name for j in LEG_JOINTS]
        self._hip_index = np.array([i for i, n in enumerate(names) if "hip_yaw" in n or "hip_roll" in n])
        self._ankle_roll_index = np.array([i for i, n in enumerate(names) if "ankle_roll" in n])
        self._ctrl_default = np.zeros(self.nu)
        for joint in JOINTS:
            self._ctrl_default[m.actuator(joint.name).id] = joint.default

        data = mujoco.MjData(m)
        for joint in JOINTS:
            data.qpos[m.joint(joint.name).qposadr[0]] = joint.default
        mujoco.mj_forward(m, data)
        soles = [data.site(f"{side}_sole").xpos[2] for side in ("left", "right")]
        data.qpos[2] -= min(soles) - 0.002
        self.stand_height = float(data.qpos[2])
        self._initial_qpos = data.qpos.copy()
        self._sensor = {
            name: (m.sensor(name).adr[0], m.sensor(name).dim[0])
            for name in (
                "left_contact",
                "right_contact",
                "left_sole_velocity",
                "right_sole_velocity",
                "left_sole_position",
                "right_sole_position",
            )
        }

        self.state = np.zeros((num_envs, self._nstate))
        self.command = np.zeros((num_envs, 3))
        self.last_action = np.zeros((num_envs, len(LEG_JOINTS)))
        self.previous_ctrl = np.tile(self._ctrl_default, (num_envs, 1))
        self.last_leg_velocity = np.zeros((num_envs, len(LEG_JOINTS)))
        self.air_time = np.zeros((num_envs, 2))
        self.contact_time = np.zeros((num_envs, 2))
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.encoder_offset = np.zeros((num_envs, len(LEG_JOINTS)))
        self.delay = np.zeros(num_envs, dtype=np.int64)
        self.noise = True
        self._reset(np.arange(num_envs))
        self.steps[:] = self.rng.integers(0, EPISODE_STEPS, num_envs)

    def _randomized(self, xml: str) -> mujoco.MjModel:
        m = mujoco.MjModel.from_xml_string(xml)
        r, rng = self.ranges, self.rng
        m.geom_friction[:, 0] = rng.uniform(*r.friction)
        m.body_mass[m.body("base").id] += rng.uniform(*r.base_mass)
        for joint in JOINTS:
            index = m.actuator(joint.name).id
            scale = rng.uniform(*r.gain)
            m.actuator_gainprm[index, 0] = joint.kp * scale
            m.actuator_biasprm[index, 1] = -joint.kp * scale
            m.actuator_biasprm[index, 2] = -joint.kd * rng.uniform(*r.gain)
            dof = m.joint(joint.name).dofadr[0]
            m.dof_armature[dof] *= rng.uniform(*r.armature)
            m.dof_frictionloss[dof] *= rng.uniform(*r.friction_loss)
        return m

    def _reset(self, ids: np.ndarray) -> None:
        if ids.size == 0:
            return
        rng, k = self.rng, ids.size
        qpos = np.tile(self._initial_qpos, (k, 1))
        qpos[:, self._leg_q] += rng.uniform(-0.05, 0.05, (k, len(LEG_JOINTS)))
        yaw = rng.uniform(-np.pi, np.pi, k)
        qpos[:, 3], qpos[:, 4:6], qpos[:, 6] = np.cos(yaw / 2), 0.0, np.sin(yaw / 2)
        qpos[:, 2] += 0.01
        qvel = np.zeros((k, self.nv))
        qvel[:, :2] = rng.uniform(-0.2, 0.2, (k, 2))
        qvel[rng.random(k) < 0.5, :2] = 0.0
        self.state[ids, 0] = 0.0
        self.state[ids, 1 : 1 + self.nq] = qpos
        self.state[ids, 1 + self.nq : 1 + self.nq + self.nv] = qvel
        self.last_action[ids] = 0.0
        self.previous_ctrl[ids] = self._ctrl_default
        self.last_leg_velocity[ids] = 0.0
        self.air_time[ids] = 0.0
        self.contact_time[ids] = 0.0
        self.steps[ids] = 0
        self.encoder_offset[ids] = rng.uniform(
            -self.ranges.encoder_offset, self.ranges.encoder_offset, (k, len(LEG_JOINTS))
        )
        self.delay[ids] = rng.integers(self.ranges.delay_substeps[0], self.ranges.delay_substeps[1] + 1, k)
        self._sample_commands(ids)

    def _sample_commands(self, ids: np.ndarray) -> None:
        r, rng, k = self.ranges, self.rng, ids.size
        command = np.stack(
            [rng.uniform(*r.forward, k), rng.uniform(*r.sideways, k), rng.uniform(*r.turn, k)], axis=1
        )
        command[np.linalg.norm(command, axis=1) < MIN_COMMAND] = 0.0
        command[rng.random(k) < r.standing_share] = 0.0
        self.command[ids] = command

    @property
    def phase(self) -> np.ndarray:
        return (self.steps * DT / GAIT_PERIOD) % 1.0

    def _split(self) -> tuple[np.ndarray, np.ndarray]:
        return self.state[:, 1 : 1 + self.nq], self.state[:, 1 + self.nq : 1 + self.nq + self.nv]

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """(policy observation, critic observation). The critic also sees true base velocity and foot contacts."""
        qpos, qvel = self._split()
        quaternion = qpos[:, 3:7]
        gravity = _rotate_inverse(quaternion, np.tile([0.0, 0.0, -1.0], (self.n, 1)))
        gyro = qvel[:, 3:6]
        q = qpos[:, self._leg_q] - self._default + self.encoder_offset
        dq = qvel[:, self._leg_v]
        if self.noise:
            rng = self.rng
            gyro = gyro + rng.uniform(-0.2, 0.2, gyro.shape)
            gravity = gravity + rng.uniform(-0.05, 0.05, gravity.shape)
            q = q + rng.uniform(-0.01, 0.01, q.shape)
            dq = dq + rng.uniform(-1.0, 1.0, dq.shape)
        policy = np.concatenate([self.command, gyro, gravity, q, dq, self.last_action, clock(self.phase)], axis=1).astype(
            np.float32
        )
        velocity = _rotate_inverse(quaternion, qvel[:, :3])
        critic = np.concatenate(
            [policy, velocity, (self.contact_time > 0).astype(np.float32)], axis=1
        ).astype(np.float32)
        return policy, critic

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance every environment one policy period. Returns policy obs, critic obs, reward, done, timed-out."""
        action = np.clip(action, -4.0, 4.0)
        target = np.clip(
            self._default + ACTION_SCALE * action - self.encoder_offset, self._lower, self._upper
        )
        ctrl = np.tile(self._ctrl_default, (self.n, 1))
        ctrl[:, self._leg_ctrl] = target
        control = np.repeat(ctrl[:, None, :], SUBSTEPS, axis=1)
        for delay in range(1, self.ranges.delay_substeps[1] + 1):
            late = self.delay >= delay
            control[late, delay - 1, :] = self.previous_ctrl[late]
        states, sensors = self._pool.rollout(self._models, self._data, self.state, control, nstep=SUBSTEPS)
        self.previous_ctrl = ctrl
        self.state = np.ascontiguousarray(states[:, -1, :])
        sensor = sensors[:, -1, :]
        self.steps += 1

        qpos, qvel = self._split()
        quaternion = qpos[:, 3:7]
        gravity = _rotate_inverse(quaternion, np.tile([0.0, 0.0, -1.0], (self.n, 1)))
        velocity = _rotate_inverse(quaternion, qvel[:, :3])
        gyro = qvel[:, 3:6]
        q = qpos[:, self._leg_q]
        dq = qvel[:, self._leg_v]
        torque = np.clip(self._kp * (target - q) - self._kd * dq, -self._limit, self._limit)

        def read(name: str) -> np.ndarray:
            start, size = self._sensor[name]
            return sensor[:, start : start + size]

        contact = np.concatenate([read("left_contact"), read("right_contact")], axis=1) > 1.0
        slide = np.stack(
            [np.linalg.norm(read(f"{s}_sole_velocity")[:, :2], axis=1) for s in ("left", "right")], axis=1
        )
        self.air_time = np.where(contact, 0.0, self.air_time + DT)
        self.contact_time = np.where(contact, self.contact_time + DT, 0.0)
        moving = np.linalg.norm(self.command, axis=1) > 0.05
        swing = expected_swing((self.steps - 1) * DT / GAIT_PERIOD % 1.0)
        swing[~moving] = False
        gait_match = np.sum(contact == ~swing, axis=1)
        sole_height = np.stack([read("left_sole_position")[:, 2], read("right_sole_position")[:, 2]], axis=1)
        clearance = np.sum(np.clip(sole_height, 0.0, SWING_CLEARANCE) / SWING_CLEARANCE * swing, axis=1)
        single = contact.sum(axis=1) == 1
        in_mode = np.where(contact, self.contact_time, self.air_time)
        air_reward = np.clip(in_mode.min(axis=1), 0.0, AIR_TIME_TARGET) * single * moving

        w = self.rewards
        linear_error = np.sum((self.command[:, :2] - velocity[:, :2]) ** 2, axis=1)
        angular_error = (self.command[:, 2] - gyro[:, 2]) ** 2
        over = np.clip(self._lower + 0.05 - q, 0.0, None) + np.clip(q - (self._upper - 0.05), 0.0, None)
        deviation = np.abs(q - self._default)
        fallen = (gravity[:, 2] > -0.7) | (qpos[:, 2] < 0.28)
        reward = (
            w.track_linear * np.exp(-linear_error / 0.03)
            + w.track_angular * np.exp(-angular_error / 0.03)
            + w.planted * (contact.all(axis=1) & (self.contact_time.min(axis=1) > 0.4) & moving)
            + w.vertical_velocity * velocity[:, 2] ** 2
            + w.roll_pitch_rate * np.sum(gyro[:, :2] ** 2, axis=1)
            + w.flat_orientation * np.sum(gravity[:, :2] ** 2, axis=1)
            + w.action_rate * np.sum((action - self.last_action) ** 2, axis=1)
            + w.torque * np.sum(torque**2, axis=1)
            + w.joint_acceleration * np.sum(((dq - self.last_leg_velocity) / DT) ** 2, axis=1)
            + w.joint_limit * np.sum(over, axis=1)
            + w.air_time * air_reward
            + w.gait_contact * gait_match
            + w.swing_height * clearance
            + w.foot_slide * np.sum(slide * contact, axis=1)
            + w.hip_deviation * np.sum(deviation[:, self._hip_index], axis=1)
            + w.ankle_roll_deviation * np.sum(deviation[:, self._ankle_roll_index], axis=1)
            + w.stand_still * np.sum(deviation, axis=1) * ~moving
            + w.base_height * (qpos[:, 2] - self.stand_height) ** 2
            + w.torque_over_budget * np.sum(np.clip(np.abs(torque) - self._budget, 0.0, None), axis=1)
            + w.alive
        ) * DT + w.termination * fallen * DT
        self.last_action = action.copy()
        self.last_leg_velocity = dq.copy()

        timed_out = self.steps >= EPISODE_STEPS
        done = fallen | timed_out
        resample = np.flatnonzero((self.steps % COMMAND_STEPS == 0) & ~done)
        self._sample_commands(resample)
        pushed = np.flatnonzero((self.steps % PUSH_STEPS == 0) & ~done)
        if pushed.size and self.noise:
            self.state[pushed, 1 + self.nq : 3 + self.nq] += self.rng.uniform(
                -self.ranges.push, self.ranges.push, (pushed.size, 2)
            )
        self._reset(np.flatnonzero(done))
        policy, critic = self.observe()
        return policy, critic, reward.astype(np.float32), done, timed_out & ~fallen

    def close(self) -> None:
        self._pool.close()
