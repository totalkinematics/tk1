"""The training environment penalises what tools.walk_eval judges (carry retrain; Fable R4 R4-AC-6, R4-AC-7)."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from sim.train.env import SIDES, Ranges, WalkEnv
from spec.robot import LEG_JOINTS
from tools import walk_eval

KNEE = [i for i, j in enumerate(LEG_JOINTS) if j.name.endswith("knee")]


@pytest.fixture(scope="module")
def env():
    made = WalkEnv(8, 2, seed=1, variants=4, ranges=dataclasses.replace(Ranges(), standing_share=1.0))
    made.noise = False
    yield made
    made.close()


def test_half_the_variants_carry_in_each_hand_up_to_the_gates_payload(env) -> None:
    hands = {side: env.model.body(f"{side}_hand").id for side in SIDES}
    for index, (hanging, carrying) in enumerate(env._variants):
        full, empty = SIDES[index % 2], SIDES[1 - index % 2]
        added = carrying.body_mass[hands[full]] - env.model.body_mass[hands[full]]
        assert 0.0 <= added <= env.ranges.payload[1] and env.ranges.payload[1] >= walk_eval.CARRY_KG
        assert carrying.body_mass[hands[empty]] == env.model.body_mass[hands[empty]]
        for side in SIDES:
            assert hanging.body_mass[hands[side]] == env.model.body_mass[hands[side]], "a hanging arm's hand is empty"
        assert np.array_equal(hanging.actuator_gainprm, carrying.actuator_gainprm), "one variant, with and without"
        assert np.array_equal(hanging.geom_friction, carrying.geom_friction)


def test_a_hand_holds_the_payload_only_in_an_episode_that_carries_it(env) -> None:
    """Neon review 2026-12-02, M13: each variant's payload stayed in its hand in the half of the episodes that walk with
    the arms hanging, where on the robot a hand that holds something is always folded to the carry pose first."""
    hands = {side: env.model.body(f"{side}_hand").id for side in SIDES}
    seen = set()
    for _ in range(3):
        env._reset(np.arange(env.n))
        for i in range(env.n):
            mass = {side: env._models[i].body_mass[hands[side]] - env.model.body_mass[hands[side]] for side in SIDES}
            full = SIDES[(i % len(env._variants)) % 2]
            assert mass[SIDES[1 - SIDES.index(full)]] == 0.0, i
            assert mass[full] == 0.0 if not env.carrying[i] else mass[full] > 0.0, (i, bool(env.carrying[i]), mass)
            seen.add(bool(env.carrying[i]))
    assert seen == {True, False}


def test_the_torque_charged_is_the_torque_each_variant_applies(env) -> None:
    """Neon review 2026-12-02, M13: the torque terms used the spec's gains while each variant's actuators run 0.85 to
    1.15 times them, so a stiff variant passed its budgets by up to 15% unseen."""
    env._reset(np.arange(env.n))
    rng = np.random.default_rng(3)
    control = np.tile(env._ctrl_default, (env.n, 1, 1))
    asked = control[:, 0, env._leg_ctrl] + rng.uniform(-0.3, 0.3, (env.n, len(LEG_JOINTS)))
    control[:, 0, env._leg_ctrl] = np.clip(asked, env._lower, env._upper)  # as step() clips a target
    charged = env._torque(control, env.state[:, None, :])[:, 0]
    data = mujoco.MjData(env.model)
    for i in range(env.n):
        model = env._models[i]
        mujoco.mj_setState(model, data, env.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        data.ctrl[:] = control[i, 0]
        mujoco.mj_forward(model, data)
        assert charged[i] == pytest.approx(data.actuator_force[env._leg_ctrl], abs=1e-6), i


def test_standing_in_the_default_pose_costs_no_stance_and_no_target_range(env) -> None:
    env._reset(np.arange(env.n))
    env.state[:, 1 : 1 + env.nq] = env._initial_qpos  # a reset jitters each leg joint by up to 0.05 rad
    env.step(np.zeros((env.n, len(LEG_JOINTS))))
    assert np.all(env.terms["stance"] < 0.01), "the default pose is the default stance"
    assert np.all(env.terms["target_range"] == 0.0)
    assert np.all(env.terms["torque_over_budget"] == 0.0)


def test_a_knee_target_moved_in_one_step_is_charged_at_its_first_physics_step(env) -> None:
    """R4-AC-6: the old policy's knee spike lasted one physics step. Read at the end of the policy period, as the
    torque terms were, the knee has moved toward the target and the spike is gone."""
    env._reset(np.arange(env.n))
    action = np.zeros((env.n, len(LEG_JOINTS)))
    action[:, KNEE] = 3.4  # 0.85 rad in one policy step: 51 N·m at the knee's 60 N·m/rad
    env.step(action)
    qpos, qvel = env._split()
    target = env._default + 0.25 * action - env.encoder_offset
    after = np.abs(env._kp * (target - qpos[:, env._leg_q]) - env._kd * qvel[:, env._leg_v])[:, KNEE]
    assert np.all(after < env._budget[KNEE]), "at the end of the period the torque is back under the budget"
    assert np.all(env.terms["torque_over_budget"] > 1.0), "the first physics step's torque is what is charged"


def test_a_target_past_the_joints_range_is_charged_by_how_far(env) -> None:
    """Clipped to the range, such a target changes nothing, so nothing else can pull the policy back from it."""
    env._reset(np.arange(env.n))
    action = np.zeros((env.n, len(LEG_JOINTS)))
    action[:, KNEE] = -4.0  # the knee's default 0.4 rad less 1.0: 0.6 rad past its lower stop at 0
    env.step(action)
    assert env.terms["target_range"] == pytest.approx(2 * 0.6, abs=2 * env.ranges.encoder_offset + 1e-9)


def test_diverged_rollout_truncates_with_zero_reward_and_finite_observations() -> None:
    """OPUS-R6-2: a physics blow-up (mid-episode NaN qvel, or t=0 huge qvel=1e12 right after reset) must truncate
    only the affected env with zero reward and finite observations, never passing MuJoCo's auto-reset pose as a
    normal transition to PPO."""
    local_env = WalkEnv(4, 1, seed=0, variants=2)
    try:
        zeros = np.zeros((4, len(LEG_JOINTS)), dtype=np.float32)

        # 1. Mid-episode NaN qvel on env 0 only
        local_env._reset(np.arange(4))
        local_env.step(zeros)
        local_env.state[0, 1 + local_env.nq :] = np.nan
        obs, critic, reward, done, timed_out = local_env.step(zeros)
        assert done[0] and timed_out[0] and reward[0] == 0.0 and not done[1:].any(), (done, timed_out, reward)
        assert np.isfinite(obs).all() and np.isfinite(critic).all() and np.isfinite(reward).all()

        # 2. First-step blow-up (t=0 right after reset) with qvel=1e12 on env 0 only
        local_env._reset(np.arange(4))
        assert np.all(local_env.state[:, 0] == 0.0)
        local_env.state[0, 1 + local_env.nq :] = 1e12
        obs2, critic2, reward2, done2, timed_out2 = local_env.step(zeros)
        assert done2[0] and timed_out2[0] and reward2[0] == 0.0 and not done2[1:].any(), (done2, timed_out2, reward2)
        assert np.isfinite(obs2).all() and np.isfinite(critic2).all() and np.isfinite(reward2).all()

        # 3. Subsequent normal step remains finite with no leaked NaNs
        obs3, critic3, reward3, done3, _ = local_env.step(zeros)
        assert np.isfinite(obs3).all() and np.isfinite(critic3).all() and np.isfinite(reward3).all()
        assert not done3.any(), done3
    finally:
        local_env.close()


def test_opus_r9_4_diverged_episodes_logged_and_do_not_deflate_fall_share(tmp_path, monkeypatch) -> None:
    """OPUS-R9-4: WalkEnv exposes per-step diverged mask, train.py records diverged and diverged_share in
    progress.csv, and diverged episodes are excluded from fall_share's denominator and episode_seconds."""
    import csv

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import train
    from sim.train.env import EPISODE_STEPS, PRIVILEGED_SIZE
    from sim.train.ppo import ActorCritic, Config

    # 1. WalkEnv.diverged tracks exactly which envs diverged on the latest step
    local_env = WalkEnv(4, 1, seed=0, variants=2)
    try:
        zeros = np.zeros((4, len(LEG_JOINTS)), dtype=np.float32)
        local_env._reset(np.arange(4))
        local_env.step(zeros)
        assert local_env.diverged.shape == (4,) and not local_env.diverged.any(), local_env.diverged

        # Force env 0 to diverge (NaN qvel), env 1 to fall (90 deg tilted torso -> gravity_z ~ 0 > -0.7),
        # and env 2 to time out normally.
        local_env.state[0, 1 + local_env.nq :] = np.nan
        local_env.state[1, 1 + 3 : 1 + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
        local_env.steps[2] = EPISODE_STEPS - 1  # normal timeout on next step
        _obs, _priv, _rew, done, timed_out = local_env.step(zeros)
        assert list(local_env.diverged) == [True, False, False, False], local_env.diverged
        assert done[0] and timed_out[0]
        assert done[1] and not timed_out[1]
        assert done[2] and timed_out[2]
        assert not done[3]

        # 2. Through collect() + RolloutStats: diverged episode raises diverged/diverged_share and leaves fall_share
        #    identical to the same non-diverged episodes (1 fall + 1 normal timeout -> fall_share == 0.5).
        torch.manual_seed(0)
        model = ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        local_env._reset(np.arange(4))
        obs_np, priv_np = local_env.observe()
        obs_t, priv_t = torch.from_numpy(obs_np), torch.from_numpy(priv_np)
        # Inject one divergence, one fall, one normal timeout right before collect's single step
        local_env.state[0, 1 + local_env.nq :] = np.nan
        local_env.state[1, 1 + 3 : 1 + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
        local_env.steps[2] = EPISODE_STEPS - 1
        _batch, _obs_t, _priv_t, outcomes = train.collect(local_env, model, obs_t, priv_t, steps=1, gamma=0.99)
        assert len(outcomes) == 1 and len(outcomes[0]) == 4

        stats_with_div = train.RolloutStats(4)
        stats_with_div.record(outcomes)
        assert stats_with_div.diverged == 1
        assert stats_with_div.ended == 2
        assert stats_with_div.falls == 1
        assert stats_with_div.fall_share == pytest.approx(0.5), stats_with_div.fall_share
        assert stats_with_div.diverged_share == pytest.approx(round(1 / 3, 3)), stats_with_div.diverged_share

        # Compare against the exact same outcomes without any divergence: fall_share must be unchanged
        rew, done_o, to_o, _div_o = outcomes[0]
        stats_no_div = train.RolloutStats(3)
        stats_no_div.record([(rew[1:], done_o[1:], to_o[1:], np.zeros(3, dtype=bool))])
        assert stats_with_div.fall_share == stats_no_div.fall_share
        assert stats_with_div.episode_seconds == stats_no_div.episode_seconds
    finally:
        local_env.close()

    # 3. End-to-end train.main() writes diverged & diverged_share into progress.csv without deflating fall_share
    orig_collect = train.collect
    injected = [False]

    def collect_with_divergence(env, model, observation, privileged, steps, gamma):
        if not injected[0]:
            injected[0] = True
            env._reset(np.arange(env.n))
            env.state[0, 1 + env.nq :] = np.nan
            env.state[1, 1 + 3 : 1 + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
            env.steps[2] = EPISODE_STEPS - 1
        return orig_collect(env, model, observation, privileged, steps, gamma)

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "collect", collect_with_divergence)
    monkeypatch.setattr(
        train,
        "Config",
        lambda **kw: Config(steps_per_env=2, epochs=1, minibatches=1, **kw),
    )
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
    train.main(["--run", "opus_r9_4", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])

    csv_path = tmp_path / "logs" / "train" / "opus_r9_4" / "progress.csv"
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1, rows
    row = rows[0]
    assert "diverged" in row and "diverged_share" in row, row
    assert int(row["diverged"]) >= 1, row
    assert float(row["diverged_share"]) > 0.0, row
    assert float(row["fall_share"]) == pytest.approx(0.5), row
