"""Neon review 2026-12-02, M13: the simulated robot, the policy trainer and KineBench's scoring."""

from __future__ import annotations

import base64
import dataclasses

import numpy as np
import pytest

from lowlevel import robstride as rs
from lowlevel.control import OBSERVATION_SIZE
from sim.actuator import AMBIENT_C, SimActuator
from sim.train.env import PRIVILEGED_SIZE, WalkEnv
from sim.train.symmetry import mirror_observation
from sim.world import SimRobot
from spec.robot import HOST_CAN_ID, LEG_JOINTS, STAND

# --- SimRobot.reset and render (M13-1) ----------------------------------------------------------------------------


def test_reset_starts_the_clock_and_every_actuator_afresh() -> None:
    """reset() set the clock back to 0 and left the IMU's last sample time at the old clock, so read_imu() answered
    None until simulated time passed it again, and every actuator kept its mode, setpoint, watchdog, faults and heat."""
    sim = SimRobot(body=STAND)
    try:
        for _ in range(10):
            sim.step()
        assert sim.read_imu() is not None
        node = sim.actuators["left_elbow"]
        node.mode = rs.Mode.RUN
        node.command = rs.Command(0.3, 5.0, 0.2, 0.0, 0.0)
        node.can_timeout = 0.1
        node.faults.add("overtemperature")
        node.temperature = 99.0
        node.applied_torque = 3.0
        node.zero_offset = 0.4
        node.strength = 0.85  # a test's model of a weaker part is kept
        sim.power_latched = True
        sim.reset()
        sample = sim.read_imu()
        assert sample is not None and sample.time == 0.0, "the IMU reads at once after a reset"
        fresh = SimActuator(node.motor_id, node.actuator, HOST_CAN_ID, strength=0.85)
        fresh.position, fresh.velocity = node.position, node.velocity
        assert dataclasses.asdict(node) == dataclasses.asdict(fresh)
        assert node.mode == rs.Mode.RESET and not node.faults and node.temperature == AMBIENT_C
        assert not sim.power_latched, "the board starts again with motor power allowed"
    finally:
        sim.close()


def test_a_realtime_reset_does_not_count_the_time_before_it_as_lag() -> None:
    sim = SimRobot(body=STAND, realtime=True)
    try:
        sim._wall_start -= 1.0  # the wall clock a second past simulated time, as after a slow start
        sim.reset()
        sim.sleep_until(0.02)
        assert sim.resyncs == 0
    finally:
        sim.close()


@pytest.mark.parametrize(("name", "width", "height", "channels", "size"), [
    ("depth", 320, 240, 1, 4),
    ("eye_left", 160, 120, 3, 1),
    ("eye_left", 640, 480, 3, 1),
])
def test_a_frame_is_the_size_it_says(name: str, width: int, height: int, channels: int, size: int) -> None:
    """render() drew every frame at 640 x 480 and labelled it with the size asked for, so a reader that reshapes by
    the label failed on any other size."""
    sim = SimRobot(body=STAND)
    try:
        frame = sim.render(name, width=width, height=height)
        again = sim.render(name)  # and the default size after another one
    finally:
        sim.close()
    assert (frame["width"], frame["height"]) == (width, height)
    assert len(base64.b64decode(frame["data"])) == width * height * channels * size
    assert (again["width"], again["height"]) == (640, 480)
    assert len(base64.b64decode(again["data"])) == 640 * 480 * channels * size


def test_a_frame_larger_than_the_models_buffer_is_refused() -> None:
    sim = SimRobot(body=STAND)
    try:
        with pytest.raises(ValueError, match="framebuffer"):
            sim.render("eye_left", width=1280, height=960)
        assert sim.render("eye_left", width=320, height=240)["width"] == 320, "the render thread lives on"
    finally:
        sim.close()


# --- the policy trainer (M13-3) -----------------------------------------------------------------------------------


def _rollout_batch(model, steps: int = 4, envs: int = 16) -> dict:
    """A batch as a rollout stores it, drawn from `model` itself: before any step the update recomputes the same."""
    import torch

    torch.manual_seed(1)
    observation, privileged = torch.randn(steps, envs, OBSERVATION_SIZE), torch.randn(steps, envs, PRIVILEGED_SIZE)
    with torch.no_grad():
        distribution = model.distribution(observation)
        action = distribution.sample()
        value = model.value(privileged)
    return {
        "observation": observation,
        "privileged": privileged,
        "action": action,
        "log_prob": distribution.log_prob(action).sum(-1),
        "value": value,
        "reward": torch.randn(steps, envs),
        "done": torch.zeros(steps, envs),
        "mean": distribution.mean,
        "std": distribution.stddev.expand_as(action),
    }


@pytest.mark.parametrize(("learning_rate", "epochs", "after"), [(1.0e-3, 1, 1.0e-3), (1.0e-4, 3, 1.0e-4 * 1.5**2)])
def test_the_learning_rate_moves_only_on_a_kl_measured_after_a_step(learning_rate, epochs, after) -> None:
    """The adaptive schedule read the KL of the first minibatch before the update had taken any step, found it 0 and
    raised the learning rate by 1.5 at the start of every update. RSL-RL, which this follows, skips a KL of 0; this
    skips the measurement no step has moved, which also covers one only rounding moves."""
    torch = pytest.importorskip("torch")
    from sim.train.ppo import ActorCritic, Config, Learner

    torch.manual_seed(0)
    model = ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = Learner(model, Config(epochs=epochs, minibatches=1, learning_rate=learning_rate))
    stats = learner.update(_rollout_batch(model), torch.zeros(16))
    assert stats["learning_rate"] == pytest.approx(after)


def test_a_rollout_stores_what_the_update_recomputes_before_its_first_step() -> None:
    """The normalizers took each rollout step's observations before acting on them, so the log probabilities stored
    early in a rollout came from other statistics than the update's: on a fresh model the ratios before any step ran
    from 0.70 to 1.53, 6% of them outside the clip."""
    torch = pytest.importorskip("torch")
    from sim.train.ppo import ActorCritic
    from sim.train.train import collect, warm_up

    torch.manual_seed(0)
    env = WalkEnv(8, 2, seed=2, variants=2)
    try:
        model = ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
        observation, privileged = (torch.from_numpy(x) for x in env.observe())
        observation, privileged = warm_up(env, model, observation, privileged, 6, 1.0)  # as main does
        batch, observation, privileged, outcomes = collect(env, model, observation, privileged, 6, 0.99)
    finally:
        env.close()
    assert batch["observation"].shape == (6, 8, OBSERVATION_SIZE) and len(outcomes) == 6
    with torch.no_grad():
        again = model.distribution(batch["observation"]).log_prob(batch["action"]).sum(-1)
    assert torch.allclose(again, batch["log_prob"], atol=1.0e-4)


def test_with_the_symmetry_loss_on_the_actors_statistics_are_mirror_invariant() -> None:
    """The actor's normalizer saw only the observations, never their mirror images, so its statistics were lopsided
    (up to 0.26 between a channel's mean and its mirror's on a short rollout) and the symmetry loss asked the network to
    undo the scaling as well."""
    torch = pytest.importorskip("torch")
    from sim.train.ppo import ActorCritic, update_normalizers

    torch.manual_seed(0)
    model = ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    observation = torch.randn(5, 7, OBSERVATION_SIZE) * 2.0 + 1.0
    update_normalizers(model, observation, torch.randn(5, 7, PRIVILEGED_SIZE), symmetry=True)
    mean, var = model.actor_norm.mean.numpy(), model.actor_norm.var.numpy()
    assert np.allclose(mirror_observation(mean), mean, atol=1.0e-5)
    assert np.allclose(np.abs(mirror_observation(var)), var, atol=1.0e-5)
    assert model.critic_norm.count > 1.0, "the critic's statistics are kept too"


def test_training_holds_the_normalizers_still_through_each_rollout_and_update() -> None:
    pytest.importorskip("torch")
    import inspect

    from sim.train import train

    source = inspect.getsource(train.main)
    assert "collect(" in source and ".update(observation)" not in source and ".update(privileged)" not in source
    assert source.index("learner.update(") < source.index("update_normalizers(model, batch")
