"""Batched walking environment for the policy trainer, stepped across CPU threads by mujoco.rollout.

Observation, action scale and joint order are imported from lowlevel.control, the module that runs
the policy on the robot, so training and deployment cannot drift apart.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from lowlevel.control import ACTION_SCALE, GAIT_PERIOD, MIN_COMMAND, OBSERVATION_SIZE
from sim.model import TRAINING_TIMESTEP, body_inertial, build_mjcf, set_hand_payload
from sim.world import default_bodies
from skills.robot import carry_pose
from spec.robot import JOINTS, LEG_JOINTS, POLICY_RATE_HZ
from tools.walk_eval import PEAK_MARGIN, RATED_MARGIN

DT = 1.0 / POLICY_RATE_HZ
SUBSTEPS = round(DT / TRAINING_TIMESTEP)
EPISODE_STEPS = round(20.0 / DT)
COMMAND_STEPS = round(4.0 / DT)
PUSH_STEPS = round(6.0 / DT)
AIR_TIME_TARGET = 0.35
PRIVILEGED_SIZE = OBSERVATION_SIZE + 3 + 2
SWING_CLEARANCE = 0.05
RMS_WINDOW = 4.0
"""Seconds: time constant of the running mean square torque that torque_over_rating reads."""
RMS_HEADROOM, PEAK_HEADROOM = 0.8, 0.9
"""Share of what tools.walk_eval allows, rated / RATED_MARGIN and peak / PEAK_MARGIN, that training budgets for."""
CLOSING_STEPS = round(GAIT_PERIOD / DT)
"""Policy steps after a command goes to zero in which gait_contact pays whatever the feet do: one stride, to bring
the feet side by side. Paid only for both feet down, the policy stopped where the stride was, feet 2 to 5 cm
staggered, and the stiff hold, which leans back about 4 degrees, rolled over its heels from 3.4 cm."""
SIDES = ("left", "right")
"""The hand that carries the payload: SIDES[variant % 2], half the variants each."""
MAX_REWARD_WEIGHT = 1.0e6
"""Absolute cap on CLI --reward weights so weighted float64 rewards cannot overflow float32."""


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
    torque_rating: float = -0.1
    """Per joint: mean square torque over the square of the RMS tools.walk_eval allows it, rated / RATED_MARGIN. The
    plain torque term weighs a knee N·m like an ankle roll N·m, and the ankle roll has a quarter of the rating."""
    torque_over_rating: float = -10.0
    """Per joint: how far its running RMS torque (RMS_WINDOW) over that allowance sits above RMS_HEADROOM."""
    joint_acceleration: float = -2.5e-7
    joint_limit: float = -2.0
    target_range: float = -5.0
    """Per radian a commanded target lies outside its joint's range. The target is clipped to the range, so past it
    an action changes nothing and no other term has a gradient: two policies stood at zero command with the hip
    pitch and knee targets 0.15 and 0.35 rad past the stops, and stand_still could not pull them back."""
    air_time: float = 1.0
    gait_contact: float = 1.0
    """Per foot: down when the clock says stance, up when it says swing. Both down while standing."""
    swing_height: float = 1.0
    """Per foot in swing: sole height, saturating at SWING_CLEARANCE."""
    foot_slide: float = -0.2
    hip_deviation: float = -0.6
    ankle_roll_deviation: float = -0.4
    stand_still: float = -3.0
    """Per radian off the default pose with no move commanded. lowlevel.control hands a stopped walk to a stiff hold
    that ramps every joint to its default: at -0.4 a retrain stopped hunched, hip pitch 0.55 rad off, and the hold
    tipped; at -1.5 with target_range at -2 it stayed there."""
    stance: float = -80.0
    """Per metre that the feet, in the heading frame, stand off the default stance (left sole minus right sole) with
    no move commanded. The hold ramps the joints to default with the feet where the policy left them: 4 to 6 cm
    narrow, it held hip roll and ankle roll above their standstill ratings (tests/test_settle.py)."""
    base_height: float = -20.0
    torque_over_budget: float = -2.0
    """Per N·m that the largest torque of any physics step is above PEAK_HEADROOM of what tools.walk_eval allows."""
    termination: float = -200.0
    alive: float = 0.5
    planted: float = -1.0
    """Both feet down for more than 0.4 s while a move is commanded: the policy must step, not lean."""


@dataclass(frozen=True)
class Ranges:
    forward: tuple[float, float] = (-0.3, 0.6)
    sideways: tuple[float, float] = (-0.2, 0.2)
    turn: tuple[float, float] = (-0.8, 0.8)
    standing_share: float = 0.25
    friction: tuple[float, float] = (0.5, 1.2)
    base_mass: tuple[float, float] = (-1.0, 2.0)
    gain: tuple[float, float] = (0.85, 1.15)
    armature: tuple[float, float] = (0.7, 1.5)
    friction_loss: tuple[float, float] = (0.5, 2.0)
    encoder_offset: float = 0.02
    push: float = 0.4
    delay_substeps: tuple[int, int] = (0, 2)
    payload: tuple[float, float] = (0.0, 0.6)
    """kg in one hand per model variant, in the episodes that carry it. tools.walk_eval.carry walks with 0.5 kg in each
    hand in turn."""
    carry_share: float = 0.5
    """Share of episodes with the payload's arm folded to skills.robot.carry_pose, as walk_to carries. The others walk
    with both arms hanging and both hands empty: walk_to folds any arm whose hand holds something (Neon review
    2026-12-02, M13: the payload stayed in the hanging hand)."""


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
        variants: int = 64,
        rewards: Rewards = Rewards(),
        ranges: Ranges = Ranges(),
    ) -> None:
        self.n = num_envs
        self.rewards, self.ranges = rewards, ranges
        self.rng = np.random.default_rng(seed)
        xml = build_mjcf(default_bodies(), training=True)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self._variants = [self._randomized(xml, SIDES[i % 2]) for i in range(variants)]
        """(hanging, carrying) per variant: one randomized model, without and with its payload in one hand."""
        self._variant = np.arange(num_envs) % variants
        self._models = [self._variants[v][0] for v in self._variant]
        """Each environment's model, its variant's carrying one in an episode that carries (set at each reset)."""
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
        self._kp = np.array([self._variants[v][0].actuator_gainprm[self._leg_ctrl, 0] for v in self._variant])
        self._kd = np.array([-self._variants[v][0].actuator_biasprm[self._leg_ctrl, 2] for v in self._variant])
        """(envs, legs): each environment's own randomized gains, which its physics applies. The torque terms used the
        spec's, and a variant at 1.15 times them passed its budgets by up to 15% unseen (Neon review 2026-12-02, M13)."""
        self._limit = np.array([j.torque_limit for j in LEG_JOINTS])
        self._budget = np.array([PEAK_HEADROOM * j.actuator.peak_torque / PEAK_MARGIN for j in LEG_JOINTS])
        self._rating = np.array([j.actuator.rated_torque / RATED_MARGIN for j in LEG_JOINTS])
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
        soles = [data.site(f"{side}_sole").xpos[2] for side in SIDES]
        self._stance = (data.site("left_sole").xpos[:2] - data.site("right_sole").xpos[:2]).copy()
        data.qpos[2] -= min(soles) - 0.002
        self.stand_height = float(data.qpos[2])
        self._initial_qpos = data.qpos.copy()
        self._carry_ctrl = np.tile(self._ctrl_default, (num_envs, 1))
        self._carry_qpos = np.tile(self._initial_qpos, (num_envs, 1))
        for i in range(num_envs):
            for name, angle in carry_pose(SIDES[(i % variants) % 2]).items():
                self._carry_ctrl[i, m.actuator(name).id] = angle
                self._carry_qpos[i, m.joint(name).qposadr[0]] = angle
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
        self.carrying = np.zeros(num_envs, dtype=bool)
        self.command_offset = np.zeros(num_envs, dtype=np.int64)
        """Steps into the episode of its first command change, so commands change at every gait phase."""
        self.torque_square = np.zeros((num_envs, len(LEG_JOINTS)))
        self.still_steps = np.zeros(num_envs, dtype=np.int64)
        """Policy steps since a move was last commanded."""
        self.diverged = np.zeros(num_envs, dtype=bool)
        """Environments that diverged on the most recent step()."""
        self.noise = True
        self._reset(np.arange(num_envs))
        self.steps[:] = self.rng.integers(0, EPISODE_STEPS, num_envs)

    def _randomized(self, xml: str, side: str) -> tuple[mujoco.MjModel, mujoco.MjModel]:
        """One variant: (hanging, carrying), the same model without and with its payload in the `side` hand."""
        m = mujoco.MjModel.from_xml_string(xml)
        r, rng = self.ranges, self.rng
        m.geom_friction[:, 0] = rng.uniform(*r.friction)
        m.body_mass[m.body("base").id] += rng.uniform(*r.base_mass)
        payload = rng.uniform(*r.payload)
        for joint in JOINTS:
            index = m.actuator(joint.name).id
            scale = rng.uniform(*r.gain)
            m.actuator_gainprm[index, 0] = joint.kp * scale
            m.actuator_biasprm[index, 1] = -joint.kp * scale
            m.actuator_biasprm[index, 2] = -joint.kd * rng.uniform(*r.gain)
            dof = m.joint(joint.name).dofadr[0]
            m.dof_armature[dof] *= rng.uniform(*r.armature)
            m.dof_frictionloss[dof] *= rng.uniform(*r.friction_loss)
        mujoco.mj_setConst(m, mujoco.MjData(m))
        carrying = copy.copy(m)
        set_hand_payload(carrying, None, side, payload, bare=body_inertial(m, f"{side}_hand"))
        return m, carrying

    def _reset(self, ids: np.ndarray) -> None:
        if ids.size == 0:
            return
        rng, k = self.rng, ids.size
        self.carrying[ids] = rng.random(k) < self.ranges.carry_share
        for i in ids:
            self._models[i] = self._variants[self._variant[i]][int(self.carrying[i])]
        qpos = np.where(self.carrying[ids, None], self._carry_qpos[ids], self._initial_qpos)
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
        self.previous_ctrl[ids] = np.where(self.carrying[ids, None], self._carry_ctrl[ids], self._ctrl_default)
        self.last_leg_velocity[ids] = 0.0
        self.air_time[ids] = 0.0
        self.contact_time[ids] = 0.0
        self.torque_square[ids] = 0.0
        self.still_steps[ids] = CLOSING_STEPS  # an episode that starts standing has no stride to close
        self.command_offset[ids] = rng.integers(0, COMMAND_STEPS, k)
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
        policy = np.concatenate(
            [self.command, gyro, gravity, q, dq, self.last_action, clock(self.phase)], axis=1
        ).astype(np.float32)
        velocity = _rotate_inverse(quaternion, qvel[:, :3])
        critic = np.concatenate(
            [policy, velocity, (self.contact_time > 0).astype(np.float32)], axis=1
        ).astype(np.float32)
        return policy, critic

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance every environment one policy period. Returns policy obs, critic obs, reward, done, timed-out."""
        raw_action = np.asarray(action, dtype=np.float64)
        bad_action = ~np.isfinite(raw_action).all(axis=1)
        action = np.clip(np.where(np.isfinite(raw_action), raw_action, 0.0), -4.0, 4.0)
        asked = self._default + ACTION_SCALE * action - self.encoder_offset
        target = np.clip(asked, self._lower, self._upper)
        ctrl = np.where(self.carrying[:, None], self._carry_ctrl, self._ctrl_default)
        ctrl[:, self._leg_ctrl] = target
        control = np.repeat(ctrl[:, None, :], SUBSTEPS, axis=1)
        for delay in range(1, self.ranges.delay_substeps[1] + 1):
            late = self.delay >= delay
            control[late, delay - 1, :] = self.previous_ctrl[late]
        bad_control = ~np.isfinite(control).all(axis=(1, 2))
        if bad_control.any():
            control = np.where(np.isfinite(control), control, 0.0)
        before = self.state
        before_time = self.state[:, 0].copy()
        states, sensors = self._pool.rollout(self._models, self._data, self.state, control, nstep=SUBSTEPS)
        # Detect non-finite action/control, silent MuJoCo auto-reset or early substep warning abort,
        # and non-finite intermediate/final states or sensors (OPUS-R5-1, NEON-R6-2, CARBON-R6-2).
        diverged = (
            bad_action
            | bad_control
            | ~np.isfinite(before_time)
            | (states[:, -1, 0] < before_time + DT - 0.5 * TRAINING_TIMESTEP)
            | ~np.isfinite(states).all(axis=(1, 2))
            | ~np.isfinite(sensors).all(axis=(1, 2))
        )
        # Each physics step's actuator torque, from the state that step starts in. tools.walk_eval judges the torque
        # of every physics step, and a knee spike from a new target lasts one: read once per policy period, as this
        # was, no penalty ever saw it (Fable R4 R4-AC-6).
        begin = np.concatenate([before[:, None, :], states[:, :-1, :]], axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            torque = self._torque(control, begin)
            mean_square, peak = np.mean(torque**2, axis=1), np.abs(torque).max(axis=1)
            self.torque_square += (mean_square - self.torque_square) * (DT / RMS_WINDOW)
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
            self.still_steps = np.where(moving, 0, self.still_steps + 1)
            gait_match = np.where(~moving & (self.still_steps <= CLOSING_STEPS), 2, np.sum(contact == ~swing, axis=1))
            sole_height = np.stack([read("left_sole_position")[:, 2], read("right_sole_position")[:, 2]], axis=1)
            clearance = np.sum(np.clip(sole_height, 0.0, SWING_CLEARANCE) / SWING_CLEARANCE * swing, axis=1)
            single = contact.sum(axis=1) == 1
            in_mode = np.where(contact, self.contact_time, self.air_time)
            air_reward = np.clip(in_mode.min(axis=1), 0.0, AIR_TIME_TARGET) * single * moving

            yaw = np.arctan2(
                2.0 * (quaternion[:, 0] * quaternion[:, 3] + quaternion[:, 1] * quaternion[:, 2]),
                1.0 - 2.0 * (quaternion[:, 2] ** 2 + quaternion[:, 3] ** 2),
            )
            apart = read("left_sole_position")[:, :2] - read("right_sole_position")[:, :2]
            c, s = np.cos(yaw), np.sin(yaw)
            stance = np.stack([c * apart[:, 0] + s * apart[:, 1], c * apart[:, 1] - s * apart[:, 0]], axis=1)
            over_rating = np.clip(np.sqrt(self.torque_square) / self._rating - RMS_HEADROOM, 0.0, None)

            w = self.rewards
            linear_error = np.sum((self.command[:, :2] - velocity[:, :2]) ** 2, axis=1)
            angular_error = (self.command[:, 2] - gyro[:, 2]) ** 2
            over = np.clip(self._lower + 0.05 - q, 0.0, None) + np.clip(q - (self._upper - 0.05), 0.0, None)
            deviation = np.abs(q - self._default)
            fallen = ((gravity[:, 2] > -0.7) | (qpos[:, 2] < 0.28)) & ~diverged
            self.terms = {
                "track_linear": np.exp(-linear_error / 0.03),
                "track_angular": np.exp(-angular_error / 0.03),
                "planted": (contact.all(axis=1) & (self.contact_time.min(axis=1) > 0.4) & moving),
                "vertical_velocity": velocity[:, 2] ** 2,
                "roll_pitch_rate": np.sum(gyro[:, :2] ** 2, axis=1),
                "flat_orientation": np.sum(gravity[:, :2] ** 2, axis=1),
                "action_rate": np.sum((action - self.last_action) ** 2, axis=1),
                "torque": np.sum(mean_square, axis=1),
                "torque_rating": np.sum(mean_square / self._rating**2, axis=1),
                "torque_over_rating": np.sum(over_rating, axis=1),
                "joint_acceleration": np.sum(((dq - self.last_leg_velocity) / DT) ** 2, axis=1),
                "joint_limit": np.sum(over, axis=1),
                "target_range": np.sum(np.abs(asked - target), axis=1),
                "air_time": air_reward,
                "gait_contact": gait_match,
                "swing_height": clearance,
                "foot_slide": np.sum(slide * contact, axis=1),
                "hip_deviation": np.sum(deviation[:, self._hip_index], axis=1),
                "ankle_roll_deviation": np.sum(deviation[:, self._ankle_roll_index], axis=1),
                "stand_still": np.sum(deviation, axis=1) * ~moving,
                "stance": np.sum(np.abs(stance - self._stance), axis=1) * ~moving,
                "base_height": (qpos[:, 2] - self.stand_height) ** 2,
                "torque_over_budget": np.sum(np.clip(peak - self._budget, 0.0, None), axis=1),
                "alive": 1.0,
                "termination": fallen,
            }
            """Each reward term before its weight, by its name in Rewards. Kept for diagnosis."""
            assert self.terms.keys() == w.__dataclass_fields__.keys()
            reward = sum(getattr(w, name) * value for name, value in self.terms.items()) * DT
            reward_f32 = np.asarray(reward, dtype=np.float32)
        diverged = (
            diverged
            | ~np.isfinite(reward)
            | ~np.isfinite(reward_f32)
            | ~np.isfinite(self.torque_square).all(axis=1)
        )
        self.diverged = diverged.copy()
        fallen = fallen & ~diverged
        if diverged.any():
            for name, value in self.terms.items():
                zero = False if np.asarray(value).dtype == bool else 0.0
                self.terms[name] = np.where(diverged, zero, value)
        self.last_action = action.copy()
        self.last_leg_velocity = dq.copy()

        reward = np.where(diverged, 0.0, reward)
        timed_out = (self.steps >= EPISODE_STEPS) | diverged
        done = fallen | timed_out
        resample = np.flatnonzero(((self.steps - self.command_offset) % COMMAND_STEPS == 0) & ~done)
        self._sample_commands(resample)
        pushed = np.flatnonzero((self.steps % PUSH_STEPS == 0) & ~done)
        if pushed.size and self.noise:
            self.state[pushed, 1 + self.nq : 3 + self.nq] += self.rng.uniform(
                -self.ranges.push, self.ranges.push, (pushed.size, 2)
            )
        self._reset(np.flatnonzero(done))
        policy, critic = self.observe()
        return policy, critic, reward.astype(np.float32), done, timed_out & ~fallen

    def _torque(self, control: np.ndarray, begin: np.ndarray) -> np.ndarray:
        """(n, steps, legs): each leg actuator's torque in each physics step, from the state the step starts in."""
        return np.clip(
            self._kp[:, None, :] * (control[:, :, self._leg_ctrl] - begin[:, :, 1 + self._leg_q])
            - self._kd[:, None, :] * begin[:, :, 1 + self.nq + self._leg_v],
            -self._limit,
            self._limit,
        )

    def close(self) -> None:
        self._pool.close()
