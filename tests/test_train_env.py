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
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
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


def test_r11_opus_r10_1_resume_migrates_legacy_8col_progress_csv(tmp_path, monkeypatch) -> None:
    """OPUS-R10-1 & CARBON-R10-3: resuming into an older 8-column progress.csv migrates the header and pads old rows
    before appending new 10-column rows so csv.DictReader aligns every column with zero PyTorch UserWarnings."""
    import csv
    import warnings

    pytest.importorskip("torch")
    from sim.train import train
    from sim.train.ppo import Config

    run_dir = tmp_path / "logs" / "train" / "resume_8col"
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "progress.csv"
    csv_path.write_text(
        "iteration,seconds,reward_per_step,episode_seconds,fall_share,std,learning_rate,kl\n"
        "1999,2600.0,0.0123,9.5,0.04,0.15,1.00e-04,0.0071\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "Config",
        lambda **kw: Config(steps_per_env=2, epochs=1, minibatches=1, **kw),
    )
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        train.main(["--run", "resume_8col", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])

    with csv_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.reader(handle))
    assert raw_rows[0] == list(train.PROGRESS_COLUMNS), raw_rows[0]
    assert [len(r) for r in raw_rows] == [len(train.PROGRESS_COLUMNS)] * 3, raw_rows

    with csv_path.open(newline="", encoding="utf-8") as handle:
        dict_rows = list(csv.DictReader(handle))
    assert len(dict_rows) == 2, dict_rows
    assert all(None not in row for row in dict_rows), dict_rows
    # Legacy row preserved with accurate column mapping and empty padding for new columns
    old_row = dict_rows[0]
    assert old_row["iteration"] == "1999"
    assert old_row["fall_share"] == "0.04"
    assert old_row["diverged"] == ""
    assert old_row["diverged_share"] == ""
    assert old_row["std"] == "0.15"
    assert old_row["learning_rate"] == "1.00e-04"
    assert old_row["kl"] == "0.0071"
    # Appended row aligned accurately under 10-column header
    new_row = dict_rows[1]
    assert new_row["iteration"] == "0"
    assert int(new_row["diverged"]) >= 0
    assert float(new_row["diverged_share"]) >= 0.0
    assert float(new_row["std"]) > 0.0
    assert "e" in new_row["learning_rate"]
    assert float(new_row["kl"]) >= 0.0

    # A second resume on an already-migrated 10-column file appends cleanly without duplicating the header.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        train.main(["--run", "resume_8col", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "1"])
    with csv_path.open(newline="", encoding="utf-8") as handle:
        dict_rows_2 = list(csv.DictReader(handle))
    assert len(dict_rows_2) == 3 and all(None not in row for row in dict_rows_2), dict_rows_2

    # An incompatible CSV with unknown columns is rotated aside cleanly instead of corrupting the new log.
    alien_dir = tmp_path / "logs" / "train" / "resume_alien"
    alien_dir.mkdir(parents=True, exist_ok=True)
    alien_csv = alien_dir / "progress.csv"
    alien_csv.write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        train.main(["--run", "resume_alien", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])
    with alien_csv.open(newline="", encoding="utf-8") as handle:
        alien_new = list(csv.DictReader(handle))
    assert len(alien_new) == 1 and None not in alien_new[0]
    rotated = list(alien_dir.glob("progress.legacy*.csv"))
    assert len(rotated) == 1 and "epoch,loss" in rotated[0].read_text(encoding="utf-8")


def test_r12_carbon_r11_4_cli_validation_and_finite_checkpoint_guard(tmp_path, monkeypatch) -> None:
    """CARBON-R11-4: train.main() refuses non-finite/invalid CLI hyperparameters with non-zero exit before training,
    and refuses to overwrite existing model.pt/learner.pt/<run>.onnx when weights or normalizers become non-finite."""
    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "Config",
        lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw),
    )
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)

    # 1. Invalid CLI flags must fail fast via parser.error (SystemExit != 0) without creating ONNX or checkpoints.
    bad_cli_cases = [
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "inf"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "-inf"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "nan"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "0"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "-0.2"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "1e40"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", "1e-45"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--symmetry", "nan"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--symmetry", "inf"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--symmetry", "-0.1"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--minutes", "nan"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--minutes", "0"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--minutes", "-1"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--minutes", "-inf"],
        ["--run", "bad", "--iterations", "0", "--envs", "4", "--threads", "1"],
        ["--run", "bad", "--iterations", "1", "--envs", "0", "--threads", "1"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "0"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "alive=nan"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "alive=inf"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "malformed"],
        ["--run", "bad", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "no_such_term=1.0"],
    ]
    for argv in bad_cli_cases:
        with pytest.raises(SystemExit) as exc:
            train.main(argv)
        assert exc.value.code != 0, argv
    assert not (tmp_path / "assets" / "policies" / "bad.onnx").exists()
    assert not (tmp_path / "logs" / "train" / "bad" / "model.pt").exists()

    # 2. Direct export_onnx refuses non-finite actor weights or normalizer buffers without overwriting existing ONNX.
    sentinel_onnx = tmp_path / "assets" / "policies" / "guarded.onnx"
    sentinel_onnx.parent.mkdir(parents=True, exist_ok=True)
    sentinel_onnx.write_bytes(b"GOOD_ONNX_SENTINEL")

    bad_actor = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    with torch.no_grad():
        bad_actor.actor[0].weight.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        ppo.export_onnx(bad_actor, sentinel_onnx, OBSERVATION_SIZE)
    assert sentinel_onnx.read_bytes() == b"GOOD_ONNX_SENTINEL"

    bad_norm = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    bad_norm.actor_norm.mean.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="non-finite"):
        ppo.export_onnx(bad_norm, sentinel_onnx, OBSERVATION_SIZE)
    assert sentinel_onnx.read_bytes() == b"GOOD_ONNX_SENTINEL"

    # 3. train.main() refuses to overwrite existing model.pt / learner.pt / <run>.onnx if weights go NaN mid-run.
    run_dir = tmp_path / "logs" / "train" / "guarded"
    run_dir.mkdir(parents=True, exist_ok=True)
    sentinel_model = run_dir / "model.pt"
    sentinel_learner = run_dir / "learner.pt"
    sentinel_model.write_bytes(b"GOOD_MODEL_SENTINEL")
    sentinel_learner.write_bytes(b"GOOD_LEARNER_SENTINEL")

    orig_update = ppo.Learner.update

    def poison_update(self, batch, last_value):
        stats = orig_update(self, batch, last_value)
        with torch.no_grad():
            self.model.actor[0].weight[0, 0] = float("nan")
        return stats

    monkeypatch.setattr(ppo.Learner, "update", poison_update)
    with pytest.raises(RuntimeError, match="non-finite"):
        train.main(["--run", "guarded", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])
    assert sentinel_model.read_bytes() == b"GOOD_MODEL_SENTINEL"
    assert sentinel_learner.read_bytes() == b"GOOD_LEARNER_SENTINEL"
    assert sentinel_onnx.read_bytes() == b"GOOD_ONNX_SENTINEL"


def test_r12_opus_r11_1_and_carbon_r11_4_progress_csv_rotates_mixed_width_and_corrupt(tmp_path, monkeypatch) -> None:
    """OPUS-R11-1 & CARBON-R11-4: _prepare_progress_csv() rotates aside pre-R11 mixed-width [8, 8, 10] files,
    truncated rows under a 10-column header, invalid UTF-8, and CSV errors (NUL bytes) to progress.legacy*.csv
    instead of silently mislabelling columns or crashing."""
    import csv

    pytest.importorskip("torch")
    from sim.train import train
    from sim.train.ppo import Config

    # 1. Pre-R11 mixed file: 8-col header + one 8-field row + one 10-field row ([8, 8, 10]) -> rotate aside intact.
    mixed_dir = tmp_path / "logs" / "train" / "mixed_r10"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    mixed_csv = mixed_dir / "progress.csv"
    legacy_hdr = "iteration,seconds,reward_per_step,episode_seconds,fall_share,std,learning_rate,kl"
    mixed_content = (
        f"{legacy_hdr}\n"
        "1999,2600.0,0.0123,9.5,0.04,0.15,1.00e-04,0.0071\n"
        "0,1.5,0.0123,2.0,0.1,3,0.25,0.8,1.00e-03,0.0071\n"
    )
    mixed_csv.write_text(mixed_content, encoding="utf-8")

    train._prepare_progress_csv(mixed_csv)
    assert not mixed_csv.exists(), "mixed-width [8, 8, 10] progress.csv must be rotated aside, not mislabelled"
    legacy_backup = mixed_dir / "progress.legacy.csv"
    assert legacy_backup.exists() and legacy_backup.read_text(encoding="utf-8") == mixed_content

    # End-to-end resume after rotation creates a clean 10-column file with no misfiled rows.
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "Config",
        lambda **kw: Config(steps_per_env=2, epochs=1, minibatches=1, **kw),
    )
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
    train.main(["--run", "mixed_r10", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])
    with mixed_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and None not in rows[0], rows

    # 2. 10-column header with a crash-truncated 5-field row ([10, 10, 5]) -> rotated aside cleanly.
    trunc_dir = tmp_path / "trunc_10col"
    trunc_dir.mkdir()
    trunc_csv = trunc_dir / "progress.csv"
    trunc_content = (
        ",".join(train.PROGRESS_COLUMNS)
        + "\n"
        + "0,1.0,0.1,2.0,0.0,0,0.0,0.8,1.00e-03,0.005\n"
        + "1,2.0,0.2,3.0,0.0"
    )
    trunc_csv.write_text(trunc_content, encoding="utf-8")
    train._prepare_progress_csv(trunc_csv)
    assert not trunc_csv.exists()
    assert (trunc_dir / "progress.legacy.csv").read_text(encoding="utf-8") == trunc_content

    # 3. Invalid UTF-8 bytes (UnicodeDecodeError) -> rotated aside without crashing.
    bad_utf8_dir = tmp_path / "corrupt_utf8"
    bad_utf8_dir.mkdir()
    bad_utf8 = bad_utf8_dir / "progress.csv"
    bad_utf8.write_bytes(b"\xff\xfe\x00corrupt")
    train._prepare_progress_csv(bad_utf8)
    assert not bad_utf8.exists()
    assert (bad_utf8_dir / "progress.legacy.csv").read_bytes() == b"\xff\xfe\x00corrupt"

    # 4. Valid UTF-8 containing NUL byte -> rotated aside without crashing.
    bad_nul_dir = tmp_path / "corrupt_nul"
    bad_nul_dir.mkdir()
    bad_nul = bad_nul_dir / "progress.csv"
    bad_nul.write_bytes(b"iteration,std\n0,0.5\x00\n")
    train._prepare_progress_csv(bad_nul)
    assert not bad_nul.exists()
    assert (bad_nul_dir / "progress.legacy.csv").read_bytes() == b"iteration,std\n0,0.5\x00\n"

    # 5. Malformed CSV quoting (csv.Error under strict=True) -> rotated aside without crashing.
    bad_csv_dir = tmp_path / "corrupt_csv"
    bad_csv_dir.mkdir()
    bad_csv = bad_csv_dir / "progress.csv"
    bad_csv.write_text('iteration,std\n0,"unclosed\n', encoding="utf-8")
    train._prepare_progress_csv(bad_csv)
    assert not bad_csv.exists()
    assert (bad_csv_dir / "progress.legacy.csv").read_text(encoding="utf-8") == 'iteration,std\n0,"unclosed\n'


def test_r13_carbon_r12_2_and_opus_r12_1_atomic_checkpoints_and_full_save_resume_validation(
    tmp_path, monkeypatch
) -> None:
    """CARBON-R12-2 & OPUS-R12-1:
    1. assert_finite_model rejects float32 log_std overflow/underflow and non-positive RunningNorm.count.
    2. assert_finite_learner / _save_checkpoint / --resume reject NaN exp_avg, negative/non-finite exp_avg_sq,
       and invalid learning_rate before writing or mutating state.
    3. _save_checkpoint and record_trained_on write atomically via temp file + flush/fsync + os.replace so mid-write
       ENOSPC leaves existing model.pt, learner.pt, and .trained_*.json byte-identical, loadable by --resume, and free
       of leftover temp files."""
    import errno
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim import model as sim_model
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    # 1. assert_finite_model rejects float32 log_std overflow/underflow and RunningNorm.count <= 0.
    for bad_log_std in (100.0, 45.0, -105.0, -60.0):
        m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        with torch.no_grad():
            m.log_std.fill_(bad_log_std)
        with pytest.raises(RuntimeError, match="log_std"):
            ppo.assert_finite_model(m)

    for norm_name in ("actor_norm", "critic_norm"):
        for bad_count in (0.0, -24.0):
            m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
            getattr(m, norm_name).count.fill_(bad_count)
            with pytest.raises(RuntimeError, match="count"):
                ppo.assert_finite_model(m)

    # 2. Build a real model + learner with one Adam step so optimizer state has real exp_avg / exp_avg_sq tensors.
    torch.manual_seed(0)
    cfg = ppo.Config(steps_per_env=2, epochs=1, minibatches=1)
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), cfg.initial_std)
    learner = ppo.Learner(model, cfg)
    loss = model.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean() + model.value(
        torch.zeros(2, PRIVILEGED_SIZE)
    ).pow(2).mean() + model.log_std.pow(2).mean()
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()
    assert len(learner.optimizer.state_dict()["state"]) > 0

    out = tmp_path / "logs" / "train" / "atomic_run"
    out.mkdir(parents=True, exist_ok=True)
    policy_path = tmp_path / "assets" / "policies" / "atomic_run.onnx"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))

    # First good save (real model.pt, learner.pt, ONNX, and .trained_*.json sidecars).
    train._save_checkpoint(model, learner, out, policy_path)
    sim_model.record_trained_on(policy_path)
    good_model_bytes = (out / "model.pt").read_bytes()
    good_learner_bytes = (out / "learner.pt").read_bytes()
    good_onnx_bytes = policy_path.read_bytes()
    trained_on_path = policy_path.with_suffix(".trained_on.json")
    trained_model_path = policy_path.with_suffix(".trained_model.json")
    good_trained_on_bytes = trained_on_path.read_bytes()
    good_trained_model_bytes = trained_model_path.read_bytes()

    # 3. Poisoned optimizer state (NaN exp_avg, negative/Inf exp_avg_sq) is rejected on _save_checkpoint.
    first_param = next(iter(learner.optimizer.state))
    orig_exp_avg = learner.optimizer.state[first_param]["exp_avg"].clone()
    orig_exp_avg_sq = learner.optimizer.state[first_param]["exp_avg_sq"].clone()

    learner.optimizer.state[first_param]["exp_avg"].fill_(float("nan"))
    with pytest.raises(RuntimeError, match="optimizer"):
        train._save_checkpoint(model, learner, out, policy_path)
    assert (out / "model.pt").read_bytes() == good_model_bytes
    assert (out / "learner.pt").read_bytes() == good_learner_bytes
    learner.optimizer.state[first_param]["exp_avg"].copy_(orig_exp_avg)

    for bad_sq in (-1e-3, float("inf")):
        learner.optimizer.state[first_param]["exp_avg_sq"].fill_(bad_sq)
        with pytest.raises(RuntimeError, match="optimizer"):
            train._save_checkpoint(model, learner, out, policy_path)
        assert (out / "model.pt").read_bytes() == good_model_bytes
        assert (out / "learner.pt").read_bytes() == good_learner_bytes
    learner.optimizer.state[first_param]["exp_avg_sq"].copy_(orig_exp_avg_sq)

    # 4. Simulated full disk (ENOSPC) during 1st or 2nd torch.save preserves BOTH prior model.pt & learner.pt intact.
    orig_torch_save = torch.save
    for fail_on_call in (1, 2):
        calls = [0]

        def failing_save(obj, f, *args, _fail=fail_on_call, _calls=calls, **kwargs):
            _calls[0] += 1
            if _calls[0] == _fail:
                if hasattr(f, "write"):
                    f.write(b"PARTIAL_TRUNCATED_CHECKPOINT")
                    f.flush()
                else:
                    Path(f).write_bytes(b"PARTIAL_TRUNCATED_CHECKPOINT")
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_torch_save(obj, f, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch, "save", failing_save)
            with pytest.raises(OSError) as exc:
                train._save_checkpoint(model, learner, out, policy_path)
            assert exc.value.errno == errno.ENOSPC
        assert (out / "model.pt").read_bytes() == good_model_bytes, fail_on_call
        assert (out / "learner.pt").read_bytes() == good_learner_bytes, fail_on_call
        assert policy_path.read_bytes() == good_onnx_bytes, fail_on_call
        assert list(out.glob(".*.tmp*")) == [], list(out.glob(".*.tmp*"))
        assert isinstance(torch.load(out / "model.pt"), dict)
        assert isinstance(torch.load(out / "learner.pt"), dict)

    # Resuming from the preserved checkpoint succeeds cleanly.
    with monkeypatch.context() as patch:
        patch.setattr(train, "export_onnx", lambda *_a, **_k: None)
        patch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
        train.main(
            [
                "--run",
                "atomic_resume_ok",
                "--resume",
                str(out / "model.pt"),
                "--iterations",
                "1",
                "--envs",
                "4",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert (tmp_path / "logs" / "train" / "atomic_resume_ok" / "model.pt").exists()

    # 5. Simulated ENOSPC during record_trained_on preserves both prior .trained_*.json sidecars with zero leftover tmps.
    orig_fsync = sim_model.os.fsync
    for fail_on_call in (1, 2):
        fsync_calls = [0]

        def failing_fsync(fd, _fail=fail_on_call, _calls=fsync_calls):
            _calls[0] += 1
            if _calls[0] == _fail:
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_fsync(fd)

        with monkeypatch.context() as patch:
            patch.setattr(sim_model.os, "fsync", failing_fsync)
            with pytest.raises(OSError) as exc:
                sim_model.record_trained_on(policy_path)
            assert exc.value.errno == errno.ENOSPC
        assert trained_on_path.read_bytes() == good_trained_on_bytes, fail_on_call
        assert trained_model_path.read_bytes() == good_trained_model_bytes, fail_on_call
        assert list(policy_path.parent.glob(".*.tmp*")) == [], list(policy_path.parent.glob(".*.tmp*"))


def test_r13_opus_r12_2_revert_killing_guards_for_onnx_csv_newline_and_resume(tmp_path, monkeypatch) -> None:
    """OPUS-R12-2 & CARBON-R12-2:
    1. Failing torch.onnx.export mid-write leaves prior <run>.onnx byte-identical and cleans up temp file (kills P2, P6).
    2. Resuming into a 10-column progress.csv missing a trailing newline repairs the newline so rows stay 10 wide (kills T13).
    3. --resume from a checkpoint with NaN weights, overflowing/underflowing log_std, non-positive RunningNorm.count,
       or poisoned learner.pt optimizer tensors raises RuntimeError before creating logs/train/<run> or ONNX (kills T12)."""
    import csv
    import errno
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))

    # 1. Atomic ONNX export under ENOSPC mid-write preserves prior ONNX and deletes temp file (kills P2 & P6).
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    onnx_path = tmp_path / "assets" / "policies" / "onnx_atomic.onnx"
    ppo.export_onnx(model, onnx_path, OBSERVATION_SIZE)
    original_onnx = onnx_path.read_bytes()
    assert len(original_onnx) > 0

    def failing_onnx_export(_mod, _args, target, *args, **kwargs):
        Path(target).write_bytes(b"PARTIAL_ONNX_WRITE")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(torch.onnx, "export", failing_onnx_export)
        with pytest.raises(OSError) as exc:
            ppo.export_onnx(model, onnx_path, OBSERVATION_SIZE)
        assert exc.value.errno == errno.ENOSPC
    assert onnx_path.exists() and onnx_path.read_bytes() == original_onnx
    assert list(onnx_path.parent.glob(".*.tmp*")) == [], list(onnx_path.parent.glob(".*.tmp*"))

    # 2. CSV newline repair when exact-header progress.csv lacks trailing newline (kills T13).
    nl_dir = tmp_path / "logs" / "train" / "no_trailing_nl"
    nl_dir.mkdir(parents=True, exist_ok=True)
    nl_csv = nl_dir / "progress.csv"
    nl_csv.write_bytes(
        (",".join(train.PROGRESS_COLUMNS) + "\n0,1.0,0.1,2.0,0.0,0,0.0,0.8,1.00e-03,0.005").encode("utf-8")
    )
    with monkeypatch.context() as patch:
        patch.setattr(train, "export_onnx", lambda *_a, **_k: None)
        patch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
        train.main(["--run", "no_trailing_nl", "--iterations", "1", "--envs", "4", "--threads", "1", "--seed", "0"])
    with nl_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert [len(r) for r in rows] == [len(train.PROGRESS_COLUMNS)] * 3, rows

    # 3. --resume refuses poisoned model.pt / learner.pt before writing anything under logs/train/<run> or assets/policies.
    def make_bad_model_case(case_name: str, mutate) -> Path:
        cdir = tmp_path / "bad_ckpts" / case_name
        cdir.mkdir(parents=True, exist_ok=True)
        bad_m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        mutate(bad_m)
        ckpt = cdir / "model.pt"
        torch.save(bad_m.state_dict(), ckpt)
        return ckpt

    bad_model_cases = [
        ("nan_weight", lambda m: m.actor[0].weight.data.fill_(float("nan"))),
        ("log_std_overflow", lambda m: m.log_std.data.fill_(100.0)),
        ("log_std_underflow", lambda m: m.log_std.data.fill_(-105.0)),
        ("log_std_var_underflow", lambda m: m.log_std.data.fill_(-60.0)),
        ("count_negative", lambda m: m.actor_norm.count.fill_(-24.0)),
        ("count_zero", lambda m: m.critic_norm.count.fill_(0.0)),
    ]
    for case_name, mutate in bad_model_cases:
        ckpt = make_bad_model_case(case_name, mutate)
        run_name = f"never_created_{case_name}"
        with pytest.raises(RuntimeError):
            train.main(
                ["--run", run_name, "--resume", str(ckpt), "--iterations", "1", "--envs", "4", "--threads", "1"]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), case_name
        assert not (tmp_path / "assets" / "policies" / f"{run_name}.onnx").exists(), case_name

    # Poisoned learner.pt alongside a valid model.pt must also fail before creating output directory.
    good_m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    good_l = ppo.Learner(good_m, ppo.Config())
    loss = good_m.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean()
    good_l.optimizer.zero_grad()
    loss.backward()
    good_l.optimizer.step()
    opt_sd = good_l.optimizer.state_dict()
    first_key = next(iter(opt_sd["state"]))

    for label, poison_lr, mutator in (
        ("nan_exp_avg", 1e-3, lambda s: s["state"][first_key]["exp_avg"].fill_(float("nan"))),
        ("neg_exp_avg_sq", 1e-3, lambda s: s["state"][first_key]["exp_avg_sq"].fill_(-1e-3)),
        ("bad_lr", float("nan"), lambda _s: None),
    ):
        cdir = tmp_path / "bad_learner" / label
        cdir.mkdir(parents=True, exist_ok=True)
        torch.save(good_m.state_dict(), cdir / "model.pt")
        bad_opt = good_l.optimizer.state_dict()
        mutator(bad_opt)
        torch.save({"optimizer": bad_opt, "learning_rate": poison_lr}, cdir / "learner.pt")
        run_name = f"never_created_learner_{label}"
        with pytest.raises(RuntimeError):
            train.main(
                [
                    "--run",
                    run_name,
                    "--resume",
                    str(cdir / "model.pt"),
                    "--iterations",
                    "1",
                    "--envs",
                    "4",
                    "--threads",
                    "1",
                ]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label
        assert not (tmp_path / "assets" / "policies" / f"{run_name}.onnx").exists(), label


def test_r13_carbon_r12_3_train_cli_validates_seed_and_run(tmp_path, monkeypatch) -> None:
    """CARBON-R12-3: train.main() validates --seed (0 <= seed < 2**63) and --run (safe non-empty slug, no path
    traversal or '.'/'..') via parser.error (SystemExit(2)) before touching disk or spawning MuJoCo envs."""
    pytest.importorskip("torch")
    from sim.train import train

    monkeypatch.setattr(train, "REPO", tmp_path)

    bad_cases = [
        ["--run", "ok", "--seed", "-1", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "ok", "--seed", str(2**63), "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "ok", "--seed", str(2**64), "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "ok", "--seed", str(2**65), "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", ".", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "..", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "../escape", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "a/b", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", r"a\b", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
        ["--run", "bad run", "--seed", "0", "--iterations", "1", "--envs", "1", "--threads", "1"],
    ]
    for argv in bad_cases:
        with pytest.raises(SystemExit) as exc:
            train.main(argv)
        assert exc.value.code == 2, (argv, exc.value.code)
    assert list(tmp_path.iterdir()) == []


def test_r13_neon_r12_3_std_and_log_std_enforce_safe_normal_float32_bounds(tmp_path, monkeypatch) -> None:
    """NEON-R12-3: train.main() rejects --std values whose float32 variance overflows Normal.log_prob/KL (1e19,
    1.5e19, 5e18) or falls into float32 subnormals (1e-22, 1e-19), assert_finite_model() enforces the matching
    log_std bounds, and safe normal endpoints (1e-6, 1e6) train cleanly with finite weights and finite KL."""
    import csv
    import math

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)

    bad_stds = ("1e19", "1.5e19", "5e18", "1e-22", "1e-19", "1e7", "1e-7")
    for raw_std in bad_stds:
        with pytest.raises(SystemExit) as exc:
            train.main(["--run", "bad_std", "--iterations", "1", "--envs", "4", "--threads", "1", "--std", raw_std])
        assert exc.value.code == 2, (raw_std, exc.value.code)

        model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        with torch.no_grad():
            model.log_std.fill_(float(math.log(float(raw_std))))
        with pytest.raises(RuntimeError, match="log_std"):
            ppo.assert_finite_model(model)

    assert list(tmp_path.iterdir()) == []

    for label, good_std in (("std_lo", "1e-6"), ("std_hi", "1e6")):
        train.main(
            [
                "--run",
                label,
                "--iterations",
                "1",
                "--envs",
                "4",
                "--threads",
                "1",
                "--seed",
                "0",
                "--std",
                good_std,
            ]
        )
        csv_path = tmp_path / "logs" / "train" / label / "progress.csv"
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1, (label, rows)
        assert math.isfinite(float(rows[0]["kl"])), (label, rows[0])
        assert math.isfinite(float(rows[0]["std"])), (label, rows[0])


def test_r14_neon_r13_5_assert_finite_learner_validates_adam_hyperparams_numpy_scalars_and_overflow() -> None:
    """NEON-R13-5: assert_finite_learner() validates Adam betas ([0, 1)), eps (> 0), weight_decay (>= 0),
    rejects bool/np.bool_ everywhere, validates np.floating/np.integer state scalars, and turns huge-int
    step OverflowError into RuntimeError."""
    import copy

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo
    from sim.train.env import PRIVILEGED_SIZE

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    loss = model.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean()
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()

    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    first_key = next(iter(base["optimizer"]["state"]))
    ppo.assert_finite_learner(base)

    # Valid finite numpy scalars in learning_rate, state, and param_groups are accepted.
    good_np = copy.deepcopy(base)
    good_np["learning_rate"] = np.float64(1e-3)
    good_np["optimizer"]["state"][first_key]["step"] = np.int64(2)
    good_np["optimizer"]["param_groups"][0]["lr"] = np.float32(1e-3)
    good_np["optimizer"]["param_groups"][0]["betas"] = (np.float32(0.9), np.float64(0.999))
    good_np["optimizer"]["param_groups"][0]["eps"] = np.float64(1e-8)
    good_np["optimizer"]["param_groups"][0]["weight_decay"] = np.float64(0.0)
    ppo.assert_finite_learner(good_np)

    # Invalid cases must ALL raise RuntimeError (never pass, never raise OverflowError).
    bad_mutations = [
        ("lr_np_bool", lambda d: d.__setitem__("learning_rate", np.bool_(True))),
        ("group_lr_np_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("lr", np.bool_(True))),
        ("betas_nan", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (float("nan"), 0.999))),
        ("betas_inf", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9, float("inf")))),
        ("betas_one", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (1.0, 0.999))),
        ("betas_neg", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (-0.1, 0.999))),
        ("betas_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (False, 0.999))),
        ("betas_np_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9, np.bool_(False)))),
        ("betas_len1", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9,))),
        ("betas_not_seq", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", 0.9)),
        ("eps_zero", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 0.0)),
        ("eps_neg", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", -1e-8)),
        ("eps_nan", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", float("nan"))),
        ("eps_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", True)),
        ("eps_np_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", np.bool_(True))),
        ("wd_neg", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", -0.01)),
        ("wd_nan", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", float("nan"))),
        ("wd_inf", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", float("inf"))),
        ("wd_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", False)),
        ("wd_np_bool", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", np.bool_(False))),
        ("state_np_nan", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", np.float32("nan"))),
        ("state_np_neg", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", np.float32(-1.0))),
        ("state_bool", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", True)),
        ("state_np_bool", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", np.bool_(True))),
        ("state_bool_tensor", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(True))),
        ("state_str_step", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", "nan")),
        ("state_huge_int", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", 10**400)),
    ]
    for label, mutate in bad_mutations:
        bad = copy.deepcopy(base)
        mutate(bad)
        with pytest.raises(RuntimeError, match="refusing") as exc:
            ppo.assert_finite_learner(bad)
        assert exc.value, label


def test_r14_opus_r13_1_cli_bounds_env_float32_overflow_and_early_nonfinite_abort(
    tmp_path, monkeypatch, capsys
) -> None:
    """OPUS-R13-1:
    1. train.main() rejects float32-unsafe --symmetry (e.g. 1e39, 1e7) and --reward weights (e.g. 1e300, -1e7)
       via parser.error (SystemExit(2)) naming the flag in stderr before constructing WalkEnv or touching disk.
    2. WalkEnv.step() detects rewards that are finite in float64 but overflow float32 as diverged (returning 0.0).
    3. Learner.update() raises immediately on non-finite loss (e.g. huge Config.symmetry) and train.main() aborts
       on iteration 0 if the model becomes non-finite instead of burning up to 100 iterations and writing NaN rows."""
    import csv

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE, Rewards

    monkeypatch.setattr(train, "REPO", tmp_path)

    def forbid_walk_env(*_args, **_kwargs):
        raise AssertionError("WalkEnv must never be constructed on invalid CLI bounds")

    with monkeypatch.context() as patch:
        patch.setattr(train, "WalkEnv", forbid_walk_env)
        for flag, argv in (
            ("--symmetry", ["--run", "bad_sym", "--iterations", "1", "--envs", "4", "--threads", "1", "--symmetry", "1e39"]),
            ("--symmetry", ["--run", "bad_sym", "--iterations", "1", "--envs", "4", "--threads", "1", "--symmetry", "1e7"]),
            (
                "--reward",
                ["--run", "bad_rew", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "track_linear=1e300"],
            ),
            (
                "--reward",
                ["--run", "bad_rew", "--iterations", "1", "--envs", "4", "--threads", "1", "--reward", "termination=-1e7"],
            ),
        ):
            with pytest.raises(SystemExit) as exc:
                train.main(argv)
            assert exc.value.code == 2, (argv, exc.value.code)
            err = capsys.readouterr().err
            assert flag in err, (flag, err)
            assert "Traceback" not in err, err
    assert list(tmp_path.iterdir()) == []

    # 2. WalkEnv.step() catches float64-finite reward that overflows float32 as diverged (finite float32 0.0).
    overflow_env = WalkEnv(2, 1, seed=0, variants=1, rewards=Rewards(alive=1e300))
    try:
        obs, priv, rew, done, timed_out = overflow_env.step(np.zeros((2, len(LEG_JOINTS)), dtype=np.float32))
        assert overflow_env.diverged.all(), overflow_env.diverged
        assert done.all() and timed_out.all(), (done, timed_out)
        assert rew.dtype == np.float32 and np.isfinite(rew).all() and np.all(rew == 0.0), rew
        assert np.isfinite(obs).all() and np.isfinite(priv).all()
    finally:
        overflow_env.close()

    # 3. Learner.update() raises immediately when loss becomes non-finite (before corrupting model weights).
    torch.manual_seed(0)
    m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(m, ppo.Config(steps_per_env=2, epochs=1, minibatches=1, symmetry=1e39))
    obs_b = torch.randn(2, 4, OBSERVATION_SIZE)
    priv_b = torch.randn(2, 4, PRIVILEGED_SIZE)
    with torch.no_grad():
        dist = m.distribution(obs_b)
        act_b = dist.sample()
        val_b = m.value(priv_b)
        batch = {
            "observation": obs_b,
            "privileged": priv_b,
            "action": act_b,
            "log_prob": dist.log_prob(act_b).sum(-1),
            "value": val_b,
            "reward": torch.zeros(2, 4),
            "done": torch.zeros(2, 4),
            "mean": dist.mean,
            "std": dist.stddev.expand_as(act_b),
        }
        last_val = torch.zeros(4)
    with pytest.raises(RuntimeError, match="non-finite PPO loss"):
        learner.update(batch, last_val)
    # Model weights remain finite because update refused before backward/step.
    ppo.assert_finite_model(m)

    # 4. train.main() with --iterations 5 stops immediately on iteration 0 if model goes non-finite,
    #    without running iteration 1..4 or writing NaN rows to progress.csv.
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
    calls = [0]
    orig_update = ppo.Learner.update

    def poison_iter0(self, b, lv):
        calls[0] += 1
        stats = orig_update(self, b, lv)
        with torch.no_grad():
            self.model.log_std.fill_(float("nan"))
        return stats

    with monkeypatch.context() as patch:
        patch.setattr(ppo.Learner, "update", poison_iter0)
        with pytest.raises(RuntimeError, match="non-finite"):
            train.main(["--run", "abort_early", "--iterations", "5", "--envs", "4", "--threads", "1", "--seed", "0"])
    assert calls[0] == 1, f"expected abort after iteration 0, ran {calls[0]} iterations"
    progress_csv = tmp_path / "logs" / "train" / "abort_early" / "progress.csv"
    with progress_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 1, f"no NaN data row should be written after failed iteration 0: {rows}"


def test_r14_opus_r13_3_train_mutant_killers_norm_var_lr_scalars_and_param_groups(
    tmp_path, monkeypatch
) -> None:
    """OPUS-R13-3 (kills T26, T29, T30, T31, T34, T35, T36):
    - assert_finite_model rejects negative actor_norm.var and critic_norm.var (T26).
    - assert_finite_learner rejects bool/0/negative/non-finite learning_rate (T29, T30, T31),
      non-finite or negative Python scalar optimizer step/exp_avg_sq (T34, T35), and non-list param_groups (T36).
    - train.main(--resume) refuses negative learning_rate=-1e-3 before creating output dir or training."""
    import copy

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    # T26: negative RunningNorm.var in actor_norm and critic_norm
    for norm_name in ("actor_norm", "critic_norm"):
        m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        getattr(m, norm_name).var[0] = -1e-6
        with pytest.raises(RuntimeError, match="variance"):
            ppo.assert_finite_model(m)

    # Prepare valid learner state dict with Adam step
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    loss = model.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean()
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    first_key = next(iter(base["optimizer"]["state"]))

    bad_cases = [
        # T29: Python bool learning_rate
        ("lr_true", lambda d: d.__setitem__("learning_rate", True)),
        ("lr_false", lambda d: d.__setitem__("learning_rate", False)),
        # T30: zero and negative learning_rate
        ("lr_zero", lambda d: d.__setitem__("learning_rate", 0.0)),
        ("lr_neg", lambda d: d.__setitem__("learning_rate", -1e-3)),
        # T31: non-finite learning_rate
        ("lr_nan", lambda d: d.__setitem__("learning_rate", float("nan"))),
        ("lr_inf", lambda d: d.__setitem__("learning_rate", float("inf"))),
        ("lr_ninf", lambda d: d.__setitem__("learning_rate", float("-inf"))),
        # T34: non-finite Python float optimizer scalars
        ("step_inf", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", float("inf"))),
        ("step_ninf", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", float("-inf"))),
        ("step_nan", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", float("nan"))),
        ("exp_avg_sq_inf", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg_sq", float("inf"))),
        # T35: negative Python int/float scalar step and exp_avg_sq
        ("step_neg_int", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", -1)),
        ("step_neg_float", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", -1.0)),
        ("exp_avg_sq_neg_float", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg_sq", -0.5)),
        # T36: non-list param_groups
        ("param_groups_dict", lambda d: d["optimizer"].__setitem__("param_groups", {})),
        ("param_groups_tuple", lambda d: d["optimizer"].__setitem__("param_groups", ())),
        ("param_groups_none", lambda d: d["optimizer"].__setitem__("param_groups", None)),
    ]
    for label, mutate in bad_cases:
        bad = copy.deepcopy(base)
        mutate(bad)
        with pytest.raises(RuntimeError, match="refusing") as exc:
            ppo.assert_finite_learner(bad)
        assert exc.value, label

    # Resume path rejects negative learning_rate=-1e-3 before touching output dirs or WalkEnv
    ckpt_dir = tmp_path / "neg_lr_ckpt"
    ckpt_dir.mkdir()
    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    neg_learner = copy.deepcopy(base)
    neg_learner["learning_rate"] = -1e-3
    torch.save(neg_learner, ckpt_dir / "learner.pt")
    monkeypatch.setattr(train, "REPO", tmp_path)
    with pytest.raises(RuntimeError, match="learning_rate"):
        train.main(
            [
                "--run",
                "never_neg_lr",
                "--resume",
                str(ckpt_dir / "model.pt"),
                "--iterations",
                "1",
                "--envs",
                "4",
                "--threads",
                "1",
            ]
        )
    assert not (tmp_path / "logs" / "train" / "never_neg_lr").exists()


def test_r15_resume_refuses_adam_direction_and_freeze_flags(tmp_path, monkeypatch) -> None:
    """OPUS-R14-1, NEON-R16-1, CARBON-R16-1, OPUS-R16-1: assert_finite_learner() and train.main(--resume) refuse
    Adam direction/freeze flags, out-of-range lr/eps/betas (including float32-saturated betas > 0.9999),
    missing param_groups/state keys, non-scalar step tensors, shape mismatches, scalar overflows, and complex
    values BEFORE WalkEnv construction, Learner.update, or creating logs/train/<run>."""
    import copy
    import math

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    loss = model.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean()
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}

    # Upper/lower valid boundaries are accepted (both with and without model check).
    for mutate_ok in (
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-3),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-12),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9, 0.999)),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9, 0.9999)),
        lambda d: (d.__setitem__("learning_rate", 1e-5), d["optimizer"]["param_groups"][0].__setitem__("lr", 1e-5)),
        lambda d: (d.__setitem__("learning_rate", 1e-2), d["optimizer"]["param_groups"][0].__setitem__("lr", 1e-2)),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", False),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", None),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", False),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", True),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", None),
    ):
        ok_state = copy.deepcopy(base)
        mutate_ok(ok_state)
        ppo.assert_finite_learner(ok_state)
        ppo.assert_finite_learner(ok_state, model=model)

    first_key = next(iter(base["optimizer"]["state"]))
    bad_cases = [
        ("maximize_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", True)),
        ("maximize_np_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", np.bool_(True))),
        ("maximize_np_false", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", np.bool_(False))),
        ("maximize_int_zero", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", 0)),
        ("maximize_int_one", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", 1)),
        ("amsgrad_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("amsgrad", True)),
        ("amsgrad_np_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("amsgrad", np.bool_(True))),
        ("capturable_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("capturable", True)),
        ("capturable_np_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("capturable", np.bool_(True))),
        ("differentiable_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("differentiable", True)),
        ("differentiable_int_zero", lambda d: d["optimizer"]["param_groups"][0].__setitem__("differentiable", 0)),
        ("decoupled_wd_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("decoupled_weight_decay", True)),
        ("decoupled_wd_bad", lambda d: d["optimizer"]["param_groups"][0].__setitem__("decoupled_weight_decay", "bad")),
        ("fused_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", True)),
        ("fused_int_zero", lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", 0)),
        ("fused_np_false", lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", np.bool_(False))),
        (
            "fused_and_differentiable",
            lambda d: d["optimizer"]["param_groups"][0].update({"fused": True, "differentiable": True}),
        ),
        ("foreach_bad_str", lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", "bad")),
        ("foreach_int_one", lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", 1)),
        ("foreach_np_true", lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", np.bool_(True))),
        ("beta1_near_one_1e8", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (1.0 - 1e-8, 0.999))),
        ("beta1_near_one_1e9", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (1.0 - 1e-9, 0.999))),
        ("beta1_near_one_1e12", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (1.0 - 1e-12, 0.999))),
        (
            "beta1_nextafter_one",
            lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (math.nextafter(1.0, 0.0), 0.999)),
        ),
        ("beta2_near_one_1e8", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (0.9, 1.0 - 1e-8))),
        ("empty_param_groups", lambda d: d["optimizer"].__setitem__("param_groups", [])),
        ("empty_param_groups_and_state", lambda d: d["optimizer"].update({"param_groups": [], "state": {}})),
        ("missing_params", lambda d: d["optimizer"]["param_groups"][0].pop("params")),
        ("empty_params", lambda d: d["optimizer"]["param_groups"][0].__setitem__("params", [])),
        ("bool_in_params", lambda d: d["optimizer"]["param_groups"][0].__setitem__("params", [True])),
        ("missing_lr", lambda d: d["optimizer"]["param_groups"][0].pop("lr")),
        ("missing_betas", lambda d: d["optimizer"]["param_groups"][0].pop("betas")),
        ("missing_eps", lambda d: d["optimizer"]["param_groups"][0].pop("eps")),
        ("missing_wd", lambda d: d["optimizer"]["param_groups"][0].pop("weight_decay")),
        ("missing_state_step", lambda d: d["optimizer"]["state"][first_key].pop("step")),
        ("missing_state_exp_avg", lambda d: d["optimizer"]["state"][first_key].pop("exp_avg")),
        ("missing_state_exp_avg_sq", lambda d: d["optimizer"]["state"][first_key].pop("exp_avg_sq")),
        ("unknown_state_param_id", lambda d: d["optimizer"]["state"].__setitem__(999999, {})),
        ("nonscalar_step_2", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor([1.0, 2.0]))),
        ("nonscalar_step_1", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor([1.0]))),
        ("wrong_shape_exp_avg", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", torch.zeros(1))),
        ("scalar_exp_avg", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", 0.0)),
        ("step_overflow_1e39", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", 1e39)),
        ("step_overflow_1e40", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", 1e40)),
        ("complex_scalar_exp_avg", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", 1 + 2j)),
        ("complex_scalar_extra", lambda d: d["optimizer"]["state"][first_key].__setitem__("extra", 1 + 2j)),
        (
            "complex_np_extra",
            lambda d: d["optimizer"]["state"][first_key].__setitem__("extra", np.complex64(1 + 2j)),
        ),
        ("eps_freeze_1e30", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e30)),
        ("eps_above_bound", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-2)),
        ("eps_underflow_1e-40", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-40)),
        ("eps_underflow_1e-46", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-46)),
        ("eps_underflow_1e-50", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-50)),
        ("eps_below_min", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-13)),
        ("lr_above_max_5", lambda d: d.__setitem__("learning_rate", 5.0)),
        ("lr_below_min_1e-12", lambda d: d.__setitem__("learning_rate", 1e-12)),
        ("lr_overflow_1e39", lambda d: d.__setitem__("learning_rate", 1e39)),
        ("lr_overflow_1e40", lambda d: d.__setitem__("learning_rate", 1e40)),
        ("lr_overflow_1e308", lambda d: d.__setitem__("learning_rate", 1e308)),
        ("group_lr_above_max", lambda d: d["optimizer"]["param_groups"][0].__setitem__("lr", 5.0)),
        ("group_lr_below_min", lambda d: d["optimizer"]["param_groups"][0].__setitem__("lr", 1e-12)),
        ("group_lr_overflow_1e40", lambda d: d["optimizer"]["param_groups"][0].__setitem__("lr", 1e40)),
        ("wd_nonzero_1e3", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e3)),
        ("wd_overflow_1e40", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e40)),
        ("wd_overflow_1e308", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e308)),
        (
            "complex64_exp_avg",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", d["optimizer"]["state"][first_key]["exp_avg"].to(torch.complex64)
            ),
        ),
        (
            "complex64_exp_avg_sq",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg_sq", d["optimizer"]["state"][first_key]["exp_avg_sq"].to(torch.complex64)
            ),
        ),
        (
            "float64_overflow_exp_avg",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", torch.full_like(d["optimizer"]["state"][first_key]["exp_avg"], 1e40, dtype=torch.float64)
            ),
        ),
    ]
    for label, mutate in bad_cases:
        bad = copy.deepcopy(base)
        mutate(bad)
        with pytest.raises(RuntimeError, match="refusing") as exc:
            ppo.assert_finite_learner(bad)
        assert exc.value, label

    # Model-compatibility checks: wrong moment shapes on both tensors and mismatched param count.
    both_wrong = copy.deepcopy(base)
    both_wrong["optimizer"]["state"][first_key]["exp_avg"] = torch.zeros(1)
    both_wrong["optimizer"]["state"][first_key]["exp_avg_sq"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="refusing"):
        ppo.assert_finite_learner(both_wrong, model=model)
    short_params = copy.deepcopy(base)
    short_params["optimizer"]["param_groups"][0]["params"].pop()
    with pytest.raises(RuntimeError, match="refusing"):
        ppo.assert_finite_learner(short_params, model=model)

    # End-to-end: train.main(["--resume", ...]) raises BEFORE WalkEnv construction, Learner.update,
    # or creating logs/train/<run>.
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not be constructed on invalid resume")),
    )
    update_calls = [0]
    orig_update = ppo.Learner.update

    def spy_update(self, b, lv):
        update_calls[0] += 1
        return orig_update(self, b, lv)

    monkeypatch.setattr(ppo.Learner, "update", spy_update)

    resume_bad_cases = (
        ("refuse_maximize", lambda d: d["optimizer"]["param_groups"][0].__setitem__("maximize", True)),
        ("refuse_eps_freeze", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e30)),
        ("refuse_eps_1e-50", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-50)),
        ("refuse_eps_1e-46", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-46)),
        ("refuse_eps_1e-40", lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-40)),
        ("refuse_lr_5", lambda d: d.__setitem__("learning_rate", 5.0)),
        ("refuse_lr_1e-12", lambda d: d.__setitem__("learning_rate", 1e-12)),
        ("refuse_lr_1e40", lambda d: d.__setitem__("learning_rate", 1e40)),
        ("refuse_wd_1e3", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e3)),
        ("refuse_wd_1e40", lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e40)),
        ("refuse_decoupled_wd", lambda d: d["optimizer"]["param_groups"][0].__setitem__("decoupled_weight_decay", True)),
        ("refuse_differentiable", lambda d: d["optimizer"]["param_groups"][0].__setitem__("differentiable", True)),
        ("refuse_fused", lambda d: d["optimizer"]["param_groups"][0].__setitem__("fused", True)),
        ("refuse_foreach_bad", lambda d: d["optimizer"]["param_groups"][0].__setitem__("foreach", "bad")),
        ("refuse_beta1_1e9", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (1.0 - 1e-9, 0.999))),
        (
            "refuse_beta1_nextafter",
            lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", (math.nextafter(1.0, 0.0), 0.999)),
        ),
        ("refuse_empty_groups", lambda d: d["optimizer"].__setitem__("param_groups", [])),
        ("refuse_empty_groups_and_state", lambda d: d["optimizer"].update({"param_groups": [], "state": {}})),
        ("refuse_missing_betas", lambda d: d["optimizer"]["param_groups"][0].pop("betas")),
        ("refuse_missing_eps", lambda d: d["optimizer"]["param_groups"][0].pop("eps")),
        ("refuse_missing_wd", lambda d: d["optimizer"]["param_groups"][0].pop("weight_decay")),
        ("refuse_missing_step", lambda d: d["optimizer"]["state"][first_key].pop("step")),
        ("refuse_missing_exp_avg", lambda d: d["optimizer"]["state"][first_key].pop("exp_avg")),
        ("refuse_missing_exp_avg_sq", lambda d: d["optimizer"]["state"][first_key].pop("exp_avg_sq")),
        ("refuse_nonscalar_step", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor([1.0, 2.0]))),
        ("refuse_wrong_shape_exp_avg", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", torch.zeros(1))),
        (
            "refuse_both_wrong_shape",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}),
        ),
        ("refuse_step_overflow_1e39", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", 1e39)),
        (
            "refuse_complex_state",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg_sq", d["optimizer"]["state"][first_key]["exp_avg_sq"].to(torch.complex64)
            ),
        ),
    )
    for run_name, mutate in resume_bad_cases:
        ckpt_dir = tmp_path / f"ckpt_{run_name}"
        ckpt_dir.mkdir()
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        bad_learner = copy.deepcopy(base)
        mutate(bad_learner)
        torch.save(bad_learner, ckpt_dir / "learner.pt")
        with pytest.raises(RuntimeError, match="refusing"):
            train.main(
                [
                    "--resume",
                    str(ckpt_dir / "model.pt"),
                    "--run",
                    run_name,
                    "--iterations",
                    "2",
                    "--envs",
                    "2",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert update_calls[0] == 0, (run_name, update_calls[0])
        assert not (tmp_path / "logs" / "train" / run_name).exists()


def test_r15_neon_r14_1_carbon_r14_5_ppo_kl_and_grad_norm_revert_killers() -> None:
    """NEON-R14-1 + CARBON-R14-5: deterministically kills revert mutants at sim/train/ppo.py:322-323 (KL check)
    and sim/train/ppo.py:361-364 (grad_norm check with optimizer.zero_grad() and preserved finite weights)."""
    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo
    from sim.train.env import PRIVILEGED_SIZE

    def _make_batch(model: ppo.ActorCritic, reward: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        obs_b = torch.randn(2, 4, OBSERVATION_SIZE)
        priv_b = torch.randn(2, 4, PRIVILEGED_SIZE)
        with torch.no_grad():
            dist = model.distribution(obs_b)
            act_b = dist.sample()
            val_b = model.value(priv_b)
            batch = {
                "observation": obs_b,
                "privileged": priv_b,
                "action": act_b,
                "log_prob": dist.log_prob(act_b).sum(-1),
                "value": val_b,
                "reward": reward,
                "done": torch.zeros(2, 4),
                "mean": dist.mean,
                "std": dist.stddev.expand_as(act_b),
            }
            last_val = torch.zeros(4)
        return batch, last_val

    # 1. Non-finite KL guard (ppo.py:322-323): old_std == 0 yields kl == +inf while PPO loss stays finite.
    torch.manual_seed(0)
    m_kl = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner_kl = ppo.Learner(m_kl, ppo.Config(steps_per_env=2, epochs=1, minibatches=1))
    before_kl = {k: v.detach().clone() for k, v in m_kl.state_dict().items()}
    batch_kl, last_val_kl = _make_batch(m_kl, torch.zeros(2, 4))
    batch_kl["std"] = torch.zeros_like(batch_kl["std"])
    with pytest.raises(RuntimeError, match="non-finite PPO KL"):
        learner_kl.update(batch_kl, last_val_kl)
    ppo.assert_finite_model(m_kl)
    for k, v in m_kl.state_dict().items():
        assert torch.equal(v, before_kl[k]), f"weight {k} mutated despite non-finite KL"

    # 2. Non-finite grad_norm guard (ppo.py:361-364): huge positive log_prob shift on positive-advantage sample
    #    yields ratio=+inf with finite clipped loss (passing line 353), yet backward produces grad_norm=nan.
    torch.manual_seed(1)
    m_gn = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner_gn = ppo.Learner(m_gn, ppo.Config(steps_per_env=2, epochs=1, minibatches=1))
    before_gn = {k: v.detach().clone() for k, v in m_gn.state_dict().items()}
    reward_gn = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    batch_gn, last_val_gn = _make_batch(m_gn, reward_gn)
    # Pick an entry with positive advantage so torch.min(inf * pos_adv, 1.2 * pos_adv) stays finite.
    batch_gn["log_prob"][0, 1] -= 100.0
    batch_gn["log_prob"][1, 1] -= 100.0
    with pytest.raises(RuntimeError, match="non-finite PPO gradient norm"):
        learner_gn.update(batch_gn, last_val_gn)
    ppo.assert_finite_model(m_gn)
    for k, v in m_gn.state_dict().items():
        assert torch.equal(v, before_gn[k]), f"weight {k} mutated despite non-finite grad_norm"
    for p in m_gn.parameters():
        assert p.grad is None or bool((p.grad == 0.0).all()), "optimizer.zero_grad() must clear non-finite grads"


def test_r17_carbon_r16_1_running_norm_float64_update_compat_and_model_bounds(tmp_path) -> None:
    """CARBON-R16-1: RunningNorm.update() computes Chan's parallel update in float64 using normalized weights
    (never overflowing float32 var*count), keeps float64 count resolution past 2**24, loads legacy float32
    count checkpoints cleanly, and assert_finite_model() rejects out-of-range mean/var/count buffers."""
    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo
    from sim.train.env import PRIVILEGED_SIZE

    # 1. No float32 overflow when var and count are near float32 max (3.4e38).
    norm = ppo.RunningNorm(4)
    norm.var.fill_(3.4e38)
    norm.count.fill_(3.4e38)
    norm.update(torch.zeros(8, 4))
    assert bool(torch.isfinite(norm.var).all()), norm.var
    assert bool(torch.isfinite(norm.mean).all()), norm.mean
    assert bool(torch.isfinite(norm.count).all()), norm.count

    # 2. float64 count preserves integer resolution past 2**24 (16,777,216).
    hi = ppo.RunningNorm(3)
    assert hi.count.dtype == torch.float64
    hi.count.fill_(float(2**24))
    hi.update(torch.ones(1, 3))
    assert float(hi.count) == float(2**24 + 1)

    # 3. Exact parallel Chan mean/variance accuracy across two batches.
    acc = ppo.RunningNorm(3)
    acc.mean.zero_()
    acc.var.zero_()
    acc.count.zero_()
    b1 = torch.tensor([[1.0, 10.0, -5.0], [3.0, 20.0, -1.0], [5.0, 30.0, 3.0]])
    b2 = torch.tensor([[7.0, 40.0, 9.0], [9.0, 50.0, 15.0]])
    acc.update(b1)
    acc.update(b2)
    combined = torch.cat([b1, b2], dim=0).double()
    assert torch.allclose(acc.mean.double(), combined.mean(0), atol=1e-5)
    assert torch.allclose(acc.var.double(), combined.var(0, unbiased=False), atol=1e-5)
    assert float(acc.count) == 5.0

    # 4. Backwards compatibility: loading a legacy checkpoint with float32 count succeeds and exports ONNX.
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    legacy_sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy_sd["actor_norm.count"] = torch.tensor(128.0, dtype=torch.float32)
    legacy_sd["critic_norm.count"] = torch.tensor(128.0, dtype=torch.float32)
    model.load_state_dict(legacy_sd)
    assert model.actor_norm.count.dtype == torch.float64
    assert float(model.actor_norm.count) == 128.0
    ppo.assert_finite_model(model)
    ppo.export_onnx(model, tmp_path / "legacy_compat.onnx", OBSERVATION_SIZE)
    assert (tmp_path / "legacy_compat.onnx").stat().st_size > 0

    # 5. assert_finite_model() rejects out-of-range normalizer mean, var, and count buffers.
    for norm_name in ("actor_norm", "critic_norm"):
        for field, bad_val in (
            ("mean", 1e31),
            ("mean", -1e31),
            ("mean", 3.4e38),
            ("var", 1e31),
            ("var", 3.4e38),
            ("count", 1e31),
        ):
            bad_m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
            getattr(getattr(bad_m, norm_name), field).fill_(bad_val)
            with pytest.raises(RuntimeError, match="refusing"):
                ppo.assert_finite_model(bad_m)


def test_r18_opus_r17_1_train_main_writes_trained_on_once_per_checkpoint(tmp_path, monkeypatch) -> None:
    """OPUS-R17-1 + OPUS-R18-2: train.main() calls record_trained_on(policy_path) directly inside the
    checkpoint block (keeping test_bench.py green), writes .trained_on.json / .trained_model.json
    immediately after _save_checkpoint on EVERY checkpoint (tested across >= 2 checkpoints at
    iterations 100 and 101 so moving it after the loop or running it every iteration both fail),
    and never writes them if _save_checkpoint / export_onnx fails."""
    pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim import model as sim_model
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from sysid import fit as fitting

    measured = tmp_path / "actuator_models.json"
    measured_fit = fitting.Fit(
        armature=sim_model.ARMATURE["RS03"] * 2.5,
        damping=sim_model.JOINT_DAMPING["RS03"] * 1.2,
        friction_loss=sim_model.FRICTION_LOSS["RS03"] * 1.4,
        residual=0.0,
        samples=100,
    )
    fitting.save("RS03", measured_fit, measured)
    monkeypatch.setattr(sim_model, "ACTUATOR_MODELS_JSON", measured)
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=1, epochs=1, minibatches=1, **kw))

    class _FastFakeWalkEnv:
        def __init__(self, envs: int, _threads: int, seed: int = 0, rewards=None) -> None:
            self._envs = envs
            self.diverged = np.zeros(envs, dtype=bool)

        def observe(self) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.zeros((self._envs, OBSERVATION_SIZE), dtype=np.float32),
                np.zeros((self._envs, PRIVILEGED_SIZE), dtype=np.float32),
            )

        def step(
            self, _action: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            obs, priv = self.observe()
            return (
                obs,
                priv,
                np.zeros(self._envs, dtype=np.float32),
                np.zeros(self._envs, dtype=bool),
                np.zeros(self._envs, dtype=bool),
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(train, "WalkEnv", _FastFakeWalkEnv)

    def fake_export(_model, path, _obs_size):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ONNX_PLACEHOLDER")

    monkeypatch.setattr(train, "export_onnx", fake_export)

    events: list[tuple[str, int, str]] = []
    record_calls: list[tuple[int, str]] = []
    orig_save = train._save_checkpoint
    orig_record = sim_model.record_trained_on
    progress_csv = tmp_path / "logs" / "train" / "rec_multi" / "progress.csv"

    def _logged_iterations() -> int:
        if not progress_csv.exists():
            return 0
        lines = [line for line in progress_csv.read_text(encoding="utf-8").splitlines() if line]
        return max(0, len(lines) - 1)

    def spy_save(model, learner, out, policy_path):
        events.append(("save", _logged_iterations(), str(policy_path)))
        return orig_save(model, learner, out, policy_path)

    def spy_record(path):
        completed = _logged_iterations()
        events.append(("record", completed, str(path)))
        record_calls.append((completed, str(path)))
        return orig_record(path)

    monkeypatch.setattr(train, "_save_checkpoint", spy_save)
    monkeypatch.setattr(train, "record_trained_on", spy_record)

    # 101 iterations exercises two checkpoints: iteration 99 (100 logged rows) and iteration 100 (101 logged rows).
    train.main(["--run", "rec_multi", "--iterations", "101", "--envs", "2", "--threads", "1", "--seed", "0"])
    policy_path = tmp_path / "assets" / "policies" / "rec_multi.onnx"
    record_path = policy_path.with_suffix(".trained_on.json")
    assert record_calls == [(100, str(policy_path)), (101, str(policy_path))], (
        f"expected record_trained_on at checkpoints 100 and 101 only, got {record_calls}"
    )
    assert events == [
        ("save", 100, str(policy_path)),
        ("record", 100, str(policy_path)),
        ("save", 101, str(policy_path)),
        ("record", 101, str(policy_path)),
    ], events
    assert record_path.exists() and policy_path.with_suffix(".trained_model.json").exists()
    assert fitting.trained_on("RS03", record_path) == (
        measured_fit.armature,
        measured_fit.friction_loss,
        measured_fit.damping,
    )

    # If export_onnx fails inside _save_checkpoint, record_trained_on must NOT be called.
    events.clear()
    record_calls.clear()
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: (_ for _ in ()).throw(OSError("export boom")))
    with pytest.raises(OSError, match="export boom"):
        train.main(["--run", "rec_fail", "--iterations", "1", "--envs", "2", "--threads", "1", "--seed", "0"])
    assert record_calls == [], record_calls
    assert not (tmp_path / "assets" / "policies" / "rec_fail.trained_on.json").exists()


def test_r18_neon_carbon_r17_1_opus_r17_3_optimizer_tensor_guards_and_param_ids(tmp_path, monkeypatch) -> None:
    """NEON-R17-1, CARBON-R17-1, OPUS-R17-3:
    1. assert_finite_learner() rejects non-strided (sparse_coo, sparse_csr, nested), non-CPU (meta, mps),
       non-float32/float64 (uint8, int8, int16, int32, int64, float16, bfloat16) optimizer tensors,
       out-of-range step (> STEP_MAX), and timedelta64[ns] step scalars.
    2. assert_finite_learner() rejects duplicate and negative param_group param IDs even when state keys match.
    3. train.main(--resume) refuses every bad case BEFORE WalkEnv construction or logs/train/<run> creation."""
    import copy
    import warnings

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    loss = model.mean(torch.zeros(2, OBSERVATION_SIZE)).pow(2).mean()
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    first_key = next(iter(base["optimizer"]["state"]))
    two_d_key = next(k for k, v in base["optimizer"]["state"].items() if v["exp_avg"].ndim == 2)

    # Valid float32/float64 step and moment tensors (with foreach=True/False/None) remain accepted.
    for fv in (None, False, True):
        for dt in (torch.float32, torch.float64):
            ok_state = copy.deepcopy(base)
            ok_state["optimizer"]["param_groups"][0]["foreach"] = fv
            ok_state["optimizer"]["state"][first_key]["step"] = torch.tensor(2.0, dtype=dt)
            ok_state["optimizer"]["state"][first_key]["exp_avg"] = ok_state["optimizer"]["state"][first_key]["exp_avg"].to(dt)
            ppo.assert_finite_learner(ok_state)
            ppo.assert_finite_learner(ok_state, model=model)

    def _dup_param_id(d: dict) -> None:
        params = d["optimizer"]["param_groups"][0]["params"]
        dropped = params[1]
        params[1] = params[0]
        d["optimizer"]["state"].pop(dropped, None)

    def _neg_param_id(d: dict) -> None:
        params = d["optimizer"]["param_groups"][0]["params"]
        old = params[0]
        params[0] = -1
        if old in d["optimizer"]["state"]:
            d["optimizer"]["state"][-1] = d["optimizer"]["state"].pop(old)

    def _make_nested() -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.nested.nested_tensor([torch.tensor([1.0, 2.0])])

    def _make_sparse_csr(t: torch.Tensor) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return t.to_sparse_csr()

    bad_cases: list[tuple[str, object]] = [
        # OPUS-R17-3: duplicate and negative param IDs (with state kept consistent so only ppo.py:250 catches them).
        ("dup_param_id", _dup_param_id),
        ("neg_param_id", _neg_param_id),
        # NEON-R17-1 / CARBON-R17-1: integer & half-precision step tensors (default and foreach=True).
        ("step_uint8_255", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(255, dtype=torch.uint8))),
        ("step_int8_127", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(127, dtype=torch.int8))),
        ("step_int16_32767", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(32767, dtype=torch.int16))),
        ("step_int32_max", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(2**31 - 1, dtype=torch.int32))),
        ("step_int64_1", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1, dtype=torch.int64))),
        (
            "step_int64_1_foreach",
            lambda d: (
                d["optimizer"]["param_groups"][0].__setitem__("foreach", True),
                d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1, dtype=torch.int64)),
            ),
        ),
        ("step_int64_max", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(2**63 - 1, dtype=torch.int64))),
        ("step_float16", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1.0, dtype=torch.float16))),
        (
            "step_float16_foreach",
            lambda d: (
                d["optimizer"]["param_groups"][0].__setitem__("foreach", True),
                d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1.0, dtype=torch.float16)),
            ),
        ),
        ("step_bfloat16", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(256.0, dtype=torch.bfloat16))),
        ("step_tensor_over_max", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1e31, dtype=torch.float32))),
        ("step_scalar_over_max", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", 1e31)),
        ("step_timedelta_ns", lambda d: d["optimizer"]["state"][first_key].__setitem__("step", np.timedelta64(1, "ns"))),
        # Non-float32/float64 moments.
        (
            "exp_avg_float16",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", d["optimizer"]["state"][first_key]["exp_avg"].to(torch.float16)
            ),
        ),
        (
            "exp_avg_bfloat16",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", d["optimizer"]["state"][first_key]["exp_avg"].to(torch.bfloat16)
            ),
        ),
        (
            "exp_avg_int64",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", torch.zeros_like(d["optimizer"]["state"][first_key]["exp_avg"], dtype=torch.int64)
            ),
        ),
        (
            "exp_avg_sq_uint8",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg_sq", torch.zeros_like(d["optimizer"]["state"][first_key]["exp_avg_sq"], dtype=torch.uint8)
            ),
        ),
        # Sparse, nested, and meta tensors.
        (
            "exp_avg_sparse_coo",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", d["optimizer"]["state"][first_key]["exp_avg"].to_sparse()
            ),
        ),
        (
            "exp_avg_sparse_csr",
            lambda d: d["optimizer"]["state"][two_d_key].__setitem__(
                "exp_avg", _make_sparse_csr(d["optimizer"]["state"][two_d_key]["exp_avg"])
            ),
        ),
        ("exp_avg_nested", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", _make_nested())),
        (
            "step_meta",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "step", torch.empty((), dtype=torch.float32, device="meta")
            ),
        ),
        (
            "exp_avg_meta",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", torch.empty_like(d["optimizer"]["state"][first_key]["exp_avg"], device="meta")
            ),
        ),
    ]
    if torch.backends.mps.is_available():
        bad_cases.extend(
            [
                (
                    "step_mps_foreach",
                    lambda d: (
                        d["optimizer"]["param_groups"][0].__setitem__("foreach", True),
                        d["optimizer"]["state"][first_key].__setitem__("step", torch.tensor(1.0, device="mps")),
                    ),
                ),
                (
                    "exp_avg_mps",
                    lambda d: d["optimizer"]["state"][first_key].__setitem__(
                        "exp_avg", d["optimizer"]["state"][first_key]["exp_avg"].to("mps")
                    ),
                ),
            ]
        )

    for label, mutate in bad_cases:
        bad = copy.deepcopy(base)
        mutate(bad)
        with pytest.raises(RuntimeError, match="refusing") as exc1:
            ppo.assert_finite_learner(bad)
        assert exc1.value, label
        with pytest.raises(RuntimeError, match="refusing") as exc2:
            ppo.assert_finite_learner(bad, model=model)
        assert exc2.value, label

    # End-to-end: train.main(["--resume", ...]) refuses every case BEFORE WalkEnv or logs/train/<run> creation.
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not be constructed on bad learner.pt")),
    )
    resume_cases = [
        (label, fn)
        for label, fn in bad_cases
        if label
        in {
            "dup_param_id",
            "neg_param_id",
            "step_uint8_255",
            "step_int8_127",
            "step_int16_32767",
            "step_int64_1_foreach",
            "step_float16_foreach",
            "step_bfloat16",
            "step_tensor_over_max",
            "step_scalar_over_max",
            "exp_avg_sparse_coo",
            "step_meta",
            "step_mps_foreach",
        }
    ]
    for label, mutate in resume_cases:
        ckpt = tmp_path / f"ckpt_r18_{label}"
        ckpt.mkdir()
        torch.save(model.state_dict(), ckpt / "model.pt")
        bad_learner = copy.deepcopy(base)
        mutate(bad_learner)
        torch.save(bad_learner, ckpt / "learner.pt")
        with pytest.raises(RuntimeError, match="refusing"):
            train.main(
                [
                    "--resume",
                    str(ckpt / "model.pt"),
                    "--run",
                    f"r18_{label}",
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / f"r18_{label}").exists(), label


def test_r19_neon_carbon_r18_1_optimizer_contiguity_aliasing_inference_and_moment_bounds(
    tmp_path, monkeypatch
) -> None:
    """NEON-R18-1 + CARBON-R18-1:
    1. assert_finite_learner() and train.main(--resume) reject zero-stride/non-contiguous/overlapping strided
       tensors, storage-aliased/overlapping optimizer state tensors (within a slot, across slots, shared step,
       numpy-backed overlapping slices, and model-parameter aliasing), inference-mode tensors, and out-of-range
       moments (> MOMENT_MAX / > MOMENT_SQ_MAX) BEFORE WalkEnv or logs/train/<run> creation.
    2. Valid real Adam checkpoints (including disk-roundtripped and disjoint slices of a shared buffer) pass.
    3. Learner.update() validates assert_finite_model() immediately after optimizer.step() so an extreme
       post-step log_std raises RuntimeError rather than PyTorch's Normal ValueError on the next minibatch."""
    import copy
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    torch.manual_seed(0)
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    loss = (
        model.mean(torch.ones(4, OBSERVATION_SIZE) * 0.5).pow(2).mean()
        + model.value(torch.ones(4, PRIVILEGED_SIZE) * 0.5).pow(2).mean()
        + model.log_std.pow(2).mean()
    )
    learner.optimizer.zero_grad()
    loss.backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}

    # Pick concrete 1-D (log_std / bias) and 2-D weight slots for targeted mutations.
    state_keys = list(base["optimizer"]["state"].keys())
    one_d_key = next(k for k in state_keys if base["optimizer"]["state"][k]["exp_avg"].ndim == 1 and base["optimizer"]["state"][k]["exp_avg"].numel() > 1)
    two_d_key = next(k for k in state_keys if base["optimizer"]["state"][k]["exp_avg"].ndim == 2)
    other_key = next(k for k in state_keys if k != one_d_key)

    # Positive controls: real disk-roundtripped Adam checkpoint + disjoint slices of one buffer both pass.
    valid_path = tmp_path / "valid_learner.pt"
    torch.save(base, valid_path)
    reloaded = torch.load(valid_path)
    ppo.assert_finite_learner(reloaded)
    ppo.assert_finite_learner(reloaded, model=model)

    disjoint = copy.deepcopy(base)
    n_one_d = disjoint["optimizer"]["state"][one_d_key]["exp_avg"].numel()
    shared_buf = torch.zeros(2 * n_one_d, dtype=torch.float32)
    disjoint["optimizer"]["state"][one_d_key]["exp_avg"] = shared_buf[:n_one_d]
    disjoint["optimizer"]["state"][one_d_key]["exp_avg_sq"] = shared_buf[n_one_d:]
    ppo.assert_finite_learner(disjoint)
    ppo.assert_finite_learner(disjoint, model=model)

    # Helpers for disk-persistent and in-memory bad cases.
    def _overlap_same_slot(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        t = torch.zeros_like(slot["exp_avg"])
        slot["exp_avg"] = t
        slot["exp_avg_sq"] = t

    def _partial_overlap_same_storage(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        n = slot["exp_avg"].numel()
        big = torch.zeros(n + 4, dtype=torch.float32)
        slot["exp_avg"] = big[:n].view_as(slot["exp_avg"])
        slot["exp_avg_sq"] = big[2 : n + 2].view_as(slot["exp_avg_sq"])

    def _cross_slot_alias(d: dict) -> None:
        s1 = d["optimizer"]["state"][one_d_key]
        s2 = d["optimizer"]["state"][other_key]
        n1 = s1["exp_avg"].numel()
        n2 = s2["exp_avg"].numel()
        big = torch.zeros(max(n1, n2), dtype=torch.float32)
        s1["exp_avg"] = big[:n1].view_as(s1["exp_avg"])
        s2["exp_avg"] = big[:n2].view_as(s2["exp_avg"])

    def _shared_step_across_slots(d: dict) -> None:
        shared_step = torch.tensor(1.0, dtype=torch.float32)
        d["optimizer"]["state"][one_d_key]["step"] = shared_step
        d["optimizer"]["state"][other_key]["step"] = shared_step

    def _step_aliases_exp_avg(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        slot["step"] = slot["exp_avg"].reshape(-1)[0]

    def _as_strided_overlap(d: dict) -> None:
        slot = d["optimizer"]["state"][two_d_key]
        r, c = slot["exp_avg"].shape
        raw = torch.zeros(r + c, dtype=torch.float32)
        slot["exp_avg"] = raw.as_strided((r, c), (1, 1))

    def _transposed_noncontig(d: dict) -> None:
        slot = d["optimizer"]["state"][two_d_key]
        r, c = slot["exp_avg"].shape
        slot["exp_avg"] = torch.zeros((c, r), dtype=torch.float32).t()

    def _numpy_overlap(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        n = slot["exp_avg"].numel()
        buf = np.zeros(n + 4, dtype=np.float32)
        slot["exp_avg"] = torch.from_numpy(buf[:n]).view_as(slot["exp_avg"])
        slot["exp_avg_sq"] = torch.from_numpy(buf[2 : n + 2]).view_as(slot["exp_avg_sq"])

    def _inference_exp_avg(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        with torch.inference_mode():
            slot["exp_avg"] = torch.zeros_like(slot["exp_avg"])

    def _inference_step(d: dict) -> None:
        slot = d["optimizer"]["state"][one_d_key]
        with torch.inference_mode():
            slot["step"] = torch.tensor(1.0, dtype=torch.float32)

    disk_bad_cases: list[tuple[str, object]] = [
        # (a) Zero-stride / overlapping strided / non-contiguous tensors.
        (
            "exp_avg_1d_expand_0_stride",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg", torch.zeros(1).expand_as(d["optimizer"]["state"][one_d_key]["exp_avg"])
            ),
        ),
        (
            "exp_avg_2d_expand_0_stride",
            lambda d: d["optimizer"]["state"][two_d_key].__setitem__(
                "exp_avg", torch.zeros(1).expand_as(d["optimizer"]["state"][two_d_key]["exp_avg"])
            ),
        ),
        (
            "exp_avg_sq_expand_0_stride",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg_sq", torch.zeros(1).expand_as(d["optimizer"]["state"][one_d_key]["exp_avg_sq"])
            ),
        ),
        ("exp_avg_as_strided_overlap", _as_strided_overlap),
        ("exp_avg_transposed_noncontig", _transposed_noncontig),
        # (b) Storage-aliased / overlapping optimizer state tensors.
        ("same_slot_aliased_moments", _overlap_same_slot),
        ("partial_overlap_same_storage", _partial_overlap_same_storage),
        ("cross_slot_aliased_moments", _cross_slot_alias),
        ("shared_step_across_slots", _shared_step_across_slots),
        ("step_aliases_exp_avg", _step_aliases_exp_avg),
        # (d) Extreme float32/float64 moment bounds.
        (
            "exp_avg_3_4e38",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg", torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg"], 3.4e38)
            ),
        ),
        (
            "exp_avg_neg_3_4e38",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg", torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg"], -3.4e38)
            ),
        ),
        (
            "exp_avg_over_moment_max",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg", torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg"], ppo.MOMENT_MAX * 2.0)
            ),
        ),
        (
            "exp_avg_over_moment_max_f64",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg",
                torch.full_like(
                    d["optimizer"]["state"][one_d_key]["exp_avg"], ppo.MOMENT_MAX * 2.0, dtype=torch.float64
                ),
            ),
        ),
        (
            "exp_avg_sq_3_4e38",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg_sq", torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg_sq"], 3.4e38)
            ),
        ),
        (
            "exp_avg_sq_over_moment_sq_max",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg_sq", torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg_sq"], ppo.MOMENT_SQ_MAX * 2.0)
            ),
        ),
        (
            "max_exp_avg_sq_over_moment_sq_max",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "max_exp_avg_sq",
                torch.full_like(d["optimizer"]["state"][one_d_key]["exp_avg_sq"], ppo.MOMENT_SQ_MAX * 2.0),
            ),
        ),
    ]

    in_memory_bad_cases: list[tuple[str, object]] = [
        ("inference_exp_avg", _inference_exp_avg),
        ("inference_step", _inference_step),
        ("numpy_backed_partial_overlap", _numpy_overlap),
        (
            "exp_avg_neg_view",
            lambda d: d["optimizer"]["state"][one_d_key].__setitem__(
                "exp_avg", torch._neg_view(d["optimizer"]["state"][one_d_key]["exp_avg"])
            ),
        ),
    ]

    for label, mutate in disk_bad_cases + in_memory_bad_cases:
        bad = copy.deepcopy(base)
        mutate(bad)
        with pytest.raises(RuntimeError, match="refusing") as exc1:
            ppo.assert_finite_learner(bad)
        assert exc1.value, label
        with pytest.raises(RuntimeError, match="refusing") as exc2:
            ppo.assert_finite_learner(bad, model=model)
        assert exc2.value, label

    # Model-parameter storage aliasing is rejected when model is supplied.
    alias_model_param = copy.deepcopy(base)
    log_std_key = next(
        k
        for k, p in zip(base["optimizer"]["param_groups"][0]["params"], model.parameters(), strict=True)
        if p is model.log_std
    )
    alias_model_param["optimizer"]["state"][log_std_key]["exp_avg"] = model.log_std.detach()
    with pytest.raises(RuntimeError, match="aliasing model parameter"):
        ppo.assert_finite_learner(alias_model_param, model=model)

    # End-to-end: train.main(["--resume", ...]) rejects EVERY disk case AND inference-mode tensors
    # BEFORE WalkEnv construction or logs/train/<run> creation.
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not be constructed on bad learner.pt")),
    )
    for label, mutate in disk_bad_cases:
        ckpt = tmp_path / f"ckpt_r19_{label}"
        ckpt.mkdir()
        torch.save(model.state_dict(), ckpt / "model.pt")
        bad_learner = copy.deepcopy(base)
        mutate(bad_learner)
        torch.save(bad_learner, ckpt / "learner.pt")
        with pytest.raises(RuntimeError, match="refusing"):
            train.main(
                [
                    "--resume",
                    str(ckpt / "model.pt"),
                    "--run",
                    f"r19_{label}",
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / f"r19_{label}").exists(), label

    # Inference-mode tensor delivered via torch.load on --resume is also refused pre-WalkEnv / pre-log.
    orig_torch_load = train.torch.load
    for label, mutate in (("inference_exp_avg", _inference_exp_avg), ("inference_step", _inference_step)):
        ckpt = tmp_path / f"ckpt_r19_{label}"
        ckpt.mkdir()
        torch.save(model.state_dict(), ckpt / "model.pt")
        torch.save(base, ckpt / "learner.pt")
        bad_inf = copy.deepcopy(base)
        mutate(bad_inf)
        monkeypatch.setattr(
            train.torch,
            "load",
            lambda path, *a, _bad=bad_inf, _ckpt=ckpt, **kw: _bad
            if Path(path) == _ckpt / "learner.pt"
            else orig_torch_load(path, *a, **kw),
        )
        with pytest.raises(RuntimeError, match="refusing inference-mode"):
            train.main(
                [
                    "--resume",
                    str(ckpt / "model.pt"),
                    "--run",
                    f"r19_{label}",
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / f"r19_{label}").exists(), label
    monkeypatch.setattr(train.torch, "load", orig_torch_load)

    # CARBON-R18-1 (2): Learner.update() checks assert_finite_model() right after optimizer.step(),
    # raising RuntimeError rather than PyTorch's Normal ValueError on minibatch 2 when log_std blows up.
    m_post = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    l_post = ppo.Learner(m_post, ppo.Config(steps_per_env=2, epochs=1, minibatches=2))
    # Prime Adam state, then inject an in-bounds exp_avg on log_std with zero exp_avg_sq so step 1
    # drives log_std far below _LOG_STD_MIN_F32 (log_std.exp() == 0.0 -> Normal would raise ValueError).
    obs_b = torch.randn(2, 4, OBSERVATION_SIZE)
    priv_b = torch.randn(2, 4, PRIVILEGED_SIZE)
    with torch.no_grad():
        dist = m_post.distribution(obs_b)
        act_b = dist.sample()
        val_b = m_post.value(priv_b)
        batch = {
            "observation": obs_b,
            "privileged": priv_b,
            "action": act_b,
            "log_prob": dist.log_prob(act_b).sum(-1),
            "value": val_b,
            "reward": torch.ones(2, 4),
            "done": torch.zeros(2, 4),
            "mean": dist.mean,
            "std": dist.stddev.expand_as(act_b),
        }
        last_val = torch.zeros(4)
    l_post.optimizer.zero_grad()
    (m_post.mean(obs_b).pow(2).mean() + m_post.value(priv_b).pow(2).mean() + m_post.log_std.pow(2).mean()).backward()
    l_post.optimizer.step()
    l_post.optimizer.state[m_post.log_std]["exp_avg"].fill_(1.0e14)
    l_post.optimizer.state[m_post.log_std]["exp_avg_sq"].zero_()
    with pytest.raises(RuntimeError, match="refusing"):
        ppo.assert_finite_learner(l_post)
    with pytest.raises(RuntimeError, match="refusing invalid model log_std"):
        l_post.update(batch, last_val)


def test_r20_neon_r19_3_carbon_r19_2_opus_r19_2_model_bounds_distribution_buffer_aliasing_and_moments(
    tmp_path, monkeypatch
) -> None:
    """NEON-R19-3, CARBON-R19-2, OPUS-R19-2:
    1. ActorCritic.distribution() raises RuntimeError (never PyTorch Normal ValueError or +inf samples)
       when mean or scale is non-finite or scale underflows to 0.
    2. assert_finite_model() enforces PARAM_MAX on actor./critic. tensors AND verifies a zero-observation
       forward pass under torch.no_grad(), rejecting +-1e20 / +1e10 weights and overflowing norm+weight combos
       pre-WalkEnv on --resume and post-step in Learner.update().
    3. assert_finite_learner() enforces tightened MOMENT_MAX / MOMENT_SQ_MAX and Adam carry-step consistency
       (rejecting 1e9, +-1e14, and inconsistent exp_avg=1.0/exp_avg_sq=0 pre-WalkEnv and pre-logs/train/<run>
       on --resume while accepting real training checkpoints).
    4. assert_finite_learner() validates both model.parameters() and model.buffers() (catching aliasing of
       actor_norm/critic_norm mean/var/count, non-contiguous buffers, and non-contiguous model parameters)."""
    import copy

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    torch.manual_seed(0)

    # 1. ActorCritic.distribution() never leaks Normal ValueError or samples +inf actions.
    obs_one = torch.ones(2, OBSERVATION_SIZE)
    for mutate_dist in (
        lambda m: [p.data.fill_(1.0e10) for p in m.actor.parameters()],
        lambda m: [
            (p.data.view(-1).__setitem__(slice(0, None, 2), 1.0e20), p.data.view(-1).__setitem__(slice(1, None, 2), -1.0e20))
            for p in m.actor.parameters()
        ],
        lambda m: m.log_std.data.fill_(100.0),
        lambda m: m.log_std.data.fill_(-105.0),
        lambda m: m.log_std.data.fill_(float("nan")),
    ):
        m_dist = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        mutate_dist(m_dist)
        with pytest.raises(RuntimeError, match="non-finite policy distribution parameters"):
            m_dist.distribution(obs_one)

    # Even with in-bounds PARAM_MAX weights (1e6), an extreme observation overflowing mean raises RuntimeError.
    m_ovf = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    with torch.no_grad():
        for p in m_ovf.actor.parameters():
            p.fill_(1.0e6 if p.ndim == 2 else 0.0)
    ppo.assert_finite_model(m_ovf)
    with pytest.raises(RuntimeError, match="non-finite policy distribution parameters"):
        m_ovf.distribution(torch.full((1, OBSERVATION_SIZE), 1.0e10))

    # 2. assert_finite_model() rejects out-of-range actor/critic weights AND zero-obs forward overflow
    #    (and train.main(--resume) refuses every one BEFORE WalkEnv or logs/train/<run> creation).
    def _set_alternating(module: torch.nn.Module, mag: float) -> None:
        with torch.no_grad():
            for p in module.parameters():
                flat = p.view(-1)
                flat[0::2] = mag
                flat[1::2] = -mag

    def _set_const(module: torch.nn.Module, val: float) -> None:
        with torch.no_grad():
            for p in module.parameters():
                p.fill_(val)

    def _set_forward_overflow(norm: ppo.RunningNorm, net: torch.nn.Module) -> None:
        with torch.no_grad():
            norm.mean.fill_(-ppo.NORM_MEAN_MAX)
            norm.var.zero_()
            for p in net.parameters():
                p.fill_(1.0e5 if p.ndim == 2 else 0.0)

    bad_model_cases = [
        ("actor_pm_1e20", lambda m: _set_alternating(m.actor, 1.0e20), "out-of-range"),
        ("actor_pos_1e10", lambda m: _set_const(m.actor, 1.0e10), "out-of-range"),
        ("actor_over_param_max", lambda m: _set_const(m.actor, ppo.PARAM_MAX * 2.0), "out-of-range"),
        ("critic_pm_1e20", lambda m: _set_alternating(m.critic, 1.0e20), "out-of-range"),
        ("critic_pos_1e10", lambda m: _set_const(m.critic, 1.0e10), "out-of-range"),
        ("actor_zero_fwd_overflow", lambda m: _set_forward_overflow(m.actor_norm, m.actor), "non-finite forward"),
        ("critic_zero_fwd_overflow", lambda m: _set_forward_overflow(m.critic_norm, m.critic), "non-finite forward"),
    ]

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not be constructed on invalid resume")),
    )
    for label, mutate, expected_msg in bad_model_cases:
        bad_m = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        mutate(bad_m)
        with pytest.raises(RuntimeError, match=expected_msg):
            ppo.assert_finite_model(bad_m)
        ckpt = tmp_path / f"ckpt_r20_model_{label}"
        ckpt.mkdir()
        torch.save(bad_m.state_dict(), ckpt / "model.pt")
        run_name = f"r20_model_{label}"
        with pytest.raises(RuntimeError, match=expected_msg):
            train.main(
                [
                    "--resume",
                    str(ckpt / "model.pt"),
                    "--run",
                    run_name,
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # Learner.update() also catches +-1e14 actor exp_avg on minibatch 1 via post-step assert_finite_model
    # (raising RuntimeError rather than PyTorch Normal ValueError on minibatch 2).
    m_upd = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    l_upd = ppo.Learner(m_upd, ppo.Config(steps_per_env=2, epochs=1, minibatches=2))
    obs_b = torch.randn(2, 4, OBSERVATION_SIZE)
    priv_b = torch.randn(2, 4, PRIVILEGED_SIZE)
    with torch.no_grad():
        dist = m_upd.distribution(obs_b)
        act_b = dist.sample()
        val_b = m_upd.value(priv_b)
        batch = {
            "observation": obs_b,
            "privileged": priv_b,
            "action": act_b,
            "log_prob": dist.log_prob(act_b).sum(-1),
            "value": val_b,
            "reward": torch.ones(2, 4),
            "done": torch.zeros(2, 4),
            "mean": dist.mean,
            "std": dist.stddev.expand_as(act_b),
        }
        last_val = torch.zeros(4)
    l_upd.optimizer.zero_grad()
    (m_upd.mean(obs_b).sum() + m_upd.value(priv_b).sum() + m_upd.log_std.sum()).backward()
    l_upd.optimizer.step()
    for p in m_upd.actor.parameters():
        flat = l_upd.optimizer.state[p]["exp_avg"].view(-1)
        flat[0::2] = 1.0e14
        flat[1::2] = -1.0e14
        l_upd.optimizer.state[p]["exp_avg_sq"].zero_()
    with pytest.raises(RuntimeError, match="refusing"):
        ppo.assert_finite_learner(l_upd)
    with pytest.raises(RuntimeError, match="refusing out-of-range model tensor"):
        l_upd.update(batch, last_val)

    # 3. Tightened MOMENT_MAX / MOMENT_SQ_MAX and Adam consistency check reject 1e9, +-1e14, and
    #    inconsistent zero-variance moments pre-WalkEnv and pre-logs/train/<run> on --resume.
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    (
        model.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + model.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + model.log_std.pow(2).mean()
    ).backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    ppo.assert_finite_learner(base, model=model)

    param_ids = base["optimizer"]["param_groups"][0]["params"]
    actor_ids = [
        pid for pid, p in zip(param_ids, model.parameters(), strict=True) if any(p is ap for ap in model.actor.parameters())
    ]
    actor0_id = actor_ids[0]

    def _poison_actor_pm_1e14(d: dict) -> None:
        for pid in actor_ids:
            flat = d["optimizer"]["state"][pid]["exp_avg"].view(-1)
            flat[0::2] = 1.0e14
            flat[1::2] = -1.0e14
            d["optimizer"]["state"][pid]["exp_avg_sq"].zero_()

    def _poison_actor0_1e9(d: dict) -> None:
        d["optimizer"]["state"][actor0_id]["exp_avg"].fill_(1.0e9)
        d["optimizer"]["state"][actor0_id]["exp_avg_sq"].zero_()

    def _poison_inconsistent_unit(d: dict) -> None:
        d["optimizer"]["state"][actor0_id]["exp_avg"].fill_(1.0)
        d["optimizer"]["state"][actor0_id]["exp_avg_sq"].zero_()

    def _poison_only_moment_max(d: dict) -> None:
        # exp_avg > MOMENT_MAX (1e2) while exp_avg_sq == MOMENT_SQ_MAX (1e4) and carry_step << 1.0:
        # isolates the MOMENT_MAX guard independently of MOMENT_SQ_MAX and ADAM_STEP_MAX.
        d["optimizer"]["state"][actor0_id]["exp_avg"].fill_(150.0)
        d["optimizer"]["state"][actor0_id]["exp_avg_sq"].fill_(1.0e4)

    def _poison_consistent_over_max(d: dict) -> None:
        # Concrete literal > MOMENT_MAX (1e2) with consistent v = m^2 so only MOMENT_MAX/MOMENT_SQ_MAX rejects it.
        d["optimizer"]["state"][actor0_id]["exp_avg"].fill_(1.0e4)
        d["optimizer"]["state"][actor0_id]["exp_avg_sq"].fill_(1.0e8)

    def _poison_sq_over_max(d: dict) -> None:
        # Concrete literal > MOMENT_SQ_MAX (1e4) with exp_avg=0 so only MOMENT_SQ_MAX rejects it.
        d["optimizer"]["state"][actor0_id]["exp_avg"].zero_()
        d["optimizer"]["state"][actor0_id]["exp_avg_sq"].fill_(1.0e8)

    assert ppo.MOMENT_MAX <= 1.0e3 and ppo.MOMENT_SQ_MAX <= 1.0e6

    moment_bad_cases = (
        ("actor_pm_1e14", _poison_actor_pm_1e14),
        ("actor0_1e9", _poison_actor0_1e9),
        ("inconsistent_m1_v0", _poison_inconsistent_unit),
        ("only_over_moment_max", _poison_only_moment_max),
        ("consistent_over_moment_max", _poison_consistent_over_max),
        ("sq_over_moment_sq_max", _poison_sq_over_max),
    )
    for label, mutate in moment_bad_cases:
        bad_l = copy.deepcopy(base)
        mutate(bad_l)
        with pytest.raises(RuntimeError, match="refusing"):
            ppo.assert_finite_learner(bad_l)
        with pytest.raises(RuntimeError, match="refusing"):
            ppo.assert_finite_learner(bad_l, model=model)

        ckpt = tmp_path / f"ckpt_r20_mom_{label}"
        ckpt.mkdir()
        torch.save(model.state_dict(), ckpt / "model.pt")
        torch.save(bad_l, ckpt / "learner.pt")
        run_name = f"r20_mom_{label}"
        with pytest.raises(RuntimeError, match="refusing"):
            train.main(
                [
                    "--resume",
                    str(ckpt / "model.pt"),
                    "--run",
                    run_name,
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # 4. NEON-R19-3 + CARBON-R19-2: model.buffers() aliasing & non-contiguous model parameter/buffer guards.
    log_std_key = next(
        pid for pid, p in zip(param_ids, model.parameters(), strict=True) if p is model.log_std
    )
    n_act = model.log_std.numel()

    for buf_label, buf_slice in (
        ("actor_norm_mean", model.actor_norm.mean[:n_act]),
        ("actor_norm_var", model.actor_norm.var[:n_act]),
        ("critic_norm_mean", model.critic_norm.mean[:n_act]),
        ("critic_norm_var", model.critic_norm.var[:n_act]),
    ):
        aliased = copy.deepcopy(base)
        aliased["optimizer"]["state"][log_std_key]["exp_avg"] = buf_slice
        with pytest.raises(RuntimeError, match="aliasing model buffer") as exc:
            ppo.assert_finite_learner(aliased, model=model)
        assert exc.value, buf_label

    # Also catch in-memory Learner whose optimizer state aliases actor_norm.mean / actor_norm.var directly.
    m_buf_alias = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    l_buf_alias = ppo.Learner(m_buf_alias, ppo.Config())
    (m_buf_alias.mean(obs_one).pow(2).mean() + m_buf_alias.log_std.pow(2).mean()).backward()
    l_buf_alias.optimizer.step()
    l_buf_alias.optimizer.state[m_buf_alias.log_std]["exp_avg"] = m_buf_alias.actor_norm.mean[:n_act]
    with pytest.raises(RuntimeError, match="aliasing model buffer"):
        ppo.assert_finite_learner(l_buf_alias)

    # Catch optimizer step aliasing 0-D scalar buffer actor_norm.count.
    alias_count = copy.deepcopy(base)
    alias_count["optimizer"]["state"][log_std_key]["step"] = model.actor_norm.count
    with pytest.raises(RuntimeError, match="aliasing model buffer"):
        ppo.assert_finite_learner(alias_count, model=model)

    # Catch optimizer state aliasing a non-contiguous model buffer via exact strided byte span.
    m_nc_buf = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    buf_backing = torch.zeros(OBSERVATION_SIZE * 2, dtype=torch.float32)
    m_nc_buf.actor_norm.mean = buf_backing[::2]
    nc_buf_alias = copy.deepcopy(base)
    nc_buf_alias["optimizer"]["state"][log_std_key]["exp_avg"] = buf_backing[:n_act]
    with pytest.raises(RuntimeError, match="aliasing model buffer"):
        ppo.assert_finite_learner(nc_buf_alias, model=m_nc_buf)

    # Catch optimizer state aliasing a non-contiguous model parameter, AND reject non-contiguous model param alone.
    m_nc_param = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    param_backing = torch.zeros(n_act * 2, dtype=torch.float32)
    m_nc_param.log_std = torch.nn.Parameter(param_backing[::2])
    nc_param_alias = copy.deepcopy(base)
    nc_param_alias["optimizer"]["state"][log_std_key]["exp_avg"] = param_backing[:n_act]
    with pytest.raises(RuntimeError, match="aliasing model parameter"):
        ppo.assert_finite_learner(nc_param_alias, model=m_nc_param)

    nc_param_clean = copy.deepcopy(base)
    with pytest.raises(RuntimeError, match="non-contiguous model parameter"):
        ppo.assert_finite_learner(nc_param_clean, model=m_nc_param)

    # Reject non-CPU / inference-mode / negated model parameter or buffer.
    m_neg_buf = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m_neg_buf.actor_norm.mean = torch._neg_view(m_neg_buf.actor_norm.mean)
    with pytest.raises(RuntimeError, match="negated or conjugated model buffer"):
        ppo.assert_finite_learner(base, model=m_neg_buf)

    m_meta_buf = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m_meta_buf.actor_norm.mean = torch.empty(OBSERVATION_SIZE, device="meta")
    with pytest.raises(RuntimeError, match="non-CPU model buffer"):
        ppo.assert_finite_learner(base, model=m_meta_buf)

    # Positive control: real training checkpoint stays far below MOMENT_MAX/MOMENT_SQ_MAX/ADAM_STEP_MAX
    # and resumes cleanly end-to-end.
    with monkeypatch.context() as patch:
        patch.setattr(train, "WalkEnv", WalkEnv)
        patch.setattr(train, "REPO", tmp_path)
        patch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=2, minibatches=2, **kw))
        patch.setattr(train, "export_onnx", lambda *_a, **_k: None)
        patch.setattr(train, "record_trained_on", lambda *_a, **_k: None)
        train.main(["--run", "r20_real_ok", "--iterations", "2", "--envs", "4", "--threads", "1", "--seed", "0"])
        saved_ckpt = torch.load(tmp_path / "logs" / "train" / "r20_real_ok" / "learner.pt")
        max_m = max(float(s["exp_avg"].abs().max()) for s in saved_ckpt["optimizer"]["state"].values())
        max_v = max(float(s["exp_avg_sq"].max()) for s in saved_ckpt["optimizer"]["state"].values())
        assert max_m <= 1.0 + 1e-5 and max_v <= 1.0 + 1e-5, (max_m, max_v)
        train.main(
            [
                "--resume",
                str(tmp_path / "logs" / "train" / "r20_real_ok" / "model.pt"),
                "--run",
                "r20_real_resumed",
                "--iterations",
                "1",
                "--envs",
                "4",
                "--threads",
                "1",
                "--seed",
                "1",
            ]
        )
        assert (tmp_path / "logs" / "train" / "r20_real_resumed" / "model.pt").exists()


def test_r21_carbon_r20_2_opus_r20_4_model_state_dict_self_aliasing_buffer_contiguity_and_log_std(
    tmp_path, monkeypatch
) -> None:
    """CARBON-R20-2 & OPUS-R20-4:
    1. validate_model_state_dict() and train.main(--resume) reject bool, int64, complex(0+nan*1j),
       non-tensor, missing/extra keys, mismatched shapes, and non-Mapping model.pt BEFORE load_state_dict(),
       WalkEnv(), or logs/train/<run> creation, without ComplexWarning.
    2. Both assert_finite_model() and assert_finite_learner() reject self-aliased model parameters/buffers
       (e.g. actor_norm.mean/var sharing storage) AND non-contiguous / stride==0 expanded model buffers.
    3. ActorCritic.distribution() validates self.log_std via is_valid_log_std() (raising RuntimeError naming
       log_std for {-100, -60, 50, 60, 88}), and ActorCritic.__init__ validates initial_std with the same predicate."""
    import copy
    import warnings

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE

    torch.manual_seed(0)

    # 1. CARBON-R20-2: pre-load_state_dict validation of model.pt (zero WalkEnv calls, zero logs/train/<run>, no warnings).
    m0 = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    good_sd = {k: v.clone() for k, v in m0.state_dict().items()}
    ppo.validate_model_state_dict(good_sd, m0)

    sd_bool = copy.deepcopy(good_sd)
    sd_bool["actor.0.weight"] = torch.ones_like(m0.actor[0].weight, dtype=torch.bool)

    sd_int = copy.deepcopy(good_sd)
    sd_int["actor.0.weight"] = torch.ones_like(m0.actor[0].weight, dtype=torch.int64)

    sd_complex_nan = copy.deepcopy(good_sd)
    sd_complex_nan["log_std"] = torch.complex(
        torch.zeros_like(m0.log_std), torch.full_like(m0.log_std, float("nan"))
    )

    sd_non_tensor = copy.deepcopy(good_sd)
    sd_non_tensor["log_std"] = [0.0] * len(LEG_JOINTS)  # type: ignore[assignment]

    sd_missing = {k: v for k, v in good_sd.items() if k != "log_std"}
    sd_extra = dict(good_sd, extra_tensor=torch.zeros(1))
    sd_bad_shape = copy.deepcopy(good_sd)
    sd_bad_shape["log_std"] = torch.zeros(len(LEG_JOINTS) + 1)

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not be constructed on invalid model.pt")),
    )
    for label, raw_payload in (
        ("bool_weight", sd_bool),
        ("int64_weight", sd_int),
        ("complex_nan_imag", sd_complex_nan),
        ("non_tensor_entry", sd_non_tensor),
        ("missing_key", sd_missing),
        ("extra_key", sd_extra),
        ("bad_shape", sd_bad_shape),
        ("list_payload", [1, 2, 3]),
        ("int_payload", 42),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeError, match="refusing"):
                ppo.validate_model_state_dict(raw_payload, m0)
            ckpt = tmp_path / f"r21_bad_{label}"
            ckpt.mkdir()
            torch.save(raw_payload, ckpt / "model.pt")
            run_name = f"r21_run_{label}"
            with pytest.raises(RuntimeError, match="refusing"):
                train.main(
                    [
                        "--resume",
                        str(ckpt / "model.pt"),
                        "--run",
                        run_name,
                        "--iterations",
                        "1",
                        "--envs",
                        "1",
                        "--threads",
                        "1",
                        "--seed",
                        "0",
                    ]
                )
            assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # 2. CARBON-R20-2: self-aliased buffers/params & stride==0 / strided model buffers caught by BOTH guards.
    m_base = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    l_base = ppo.Learner(m_base, ppo.Config())
    (m_base.mean(torch.ones(2, OBSERVATION_SIZE)).sum() + m_base.log_std.sum()).backward()
    l_base.optimizer.step()
    saved_learner = {"optimizer": l_base.optimizer.state_dict(), "learning_rate": l_base.learning_rate}

    # Self-aliased actor_norm.mean and actor_norm.var
    m_alias = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    shared = torch.ones(OBSERVATION_SIZE)
    m_alias.actor_norm.mean = shared
    m_alias.actor_norm.var = shared
    with pytest.raises(RuntimeError, match="aliased model buffer"):
        ppo.assert_finite_model(m_alias)
    with pytest.raises(RuntimeError, match="aliased model buffer"):
        ppo.assert_finite_learner(saved_learner, model=m_alias)

    # Stride == 0 expanded actor_norm.mean
    m_exp = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m_exp.actor_norm.mean = torch.zeros(1).expand(OBSERVATION_SIZE)
    with pytest.raises(RuntimeError, match="non-contiguous model buffer"):
        ppo.assert_finite_model(m_exp)
    with pytest.raises(RuntimeError, match="non-contiguous model buffer"):
        ppo.assert_finite_learner(saved_learner, model=m_exp)

    # Non-contiguous strided actor_norm.mean (clean optimizer state, no aliasing)
    m_strided = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m_strided.actor_norm.mean = torch.zeros(OBSERVATION_SIZE * 2)[::2]
    with pytest.raises(RuntimeError, match="non-contiguous model buffer"):
        ppo.assert_finite_model(m_strided)
    with pytest.raises(RuntimeError, match="non-contiguous model buffer"):
        ppo.assert_finite_learner(saved_learner, model=m_strided)

    # 3. OPUS-R20-4: distribution() uses is_valid_log_std() and names log_std; ActorCritic validates initial_std.
    obs = torch.zeros(2, OBSERVATION_SIZE)
    for bad_ls in (-100.0, -60.0, 50.0, 60.0, 88.0):
        m_ls = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        m_ls.log_std.data.fill_(bad_ls)
        with pytest.raises(RuntimeError, match="log_std"):
            m_ls.distribution(obs)

    for bad_init_std in (1.0e-7, 1.0e7, 0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="initial_std"):
            ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), bad_init_std)  # type: ignore[arg-type]




