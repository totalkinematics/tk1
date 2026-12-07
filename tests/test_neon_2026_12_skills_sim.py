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
        fresh = SimActuator(node.motor_id, node.actuator, HOST_CAN_ID, strength=0.85, bus_voltage=sim.battery_volts)
        fresh.position, fresh.velocity = node.position, node.velocity
        assert dataclasses.asdict(node) == dataclasses.asdict(fresh)
        assert node.mode == rs.Mode.RESET and not node.faults and node.temperature == AMBIENT_C
        assert not sim.power_latched, "the board starts again with motor power allowed"
    finally:
        sim.close()


def test_a_realtime_reset_does_not_count_the_time_before_it_as_lag() -> None:
    sim = SimRobot(body=STAND, realtime=True)
    try:
        sim.resyncs = 3  # the run before resynced (re-check tk1-skills-4 R4)
        sim._wall_start -= 1.0  # the wall clock a second past simulated time, as after a slow start
        sim.reset()
        sim.sleep_until(0.02)
        assert sim.resyncs == 0
    finally:
        sim.close()


def test_a_reset_forgets_queued_replies_and_a_pressed_stop_still_holds_power_off() -> None:
    """Neon re-check 2026-12-02, tk1-skills-4 R1: a reset left the run before's replies queued on each bus, a fault frame
    among them for the next run's first read, and powered every actuator even with the e-stop pressed, so an enable sent
    before the next step put a drive in run mode under a pressed stop."""
    sim = SimRobot(body=STAND)
    try:
        node = sim.actuators["left_elbow"]
        bus = next(b for b in sim.buses.values() if node in b.nodes)
        node.faults.add("overtemperature")
        bus.send(rs.enable(HOST_CAN_ID, node.motor_id))
        sim.estop = True
        sim.step()
        assert not node.powered
        sim.reset()
        assert bus.receive() == [] and len(bus.sent) == 0, "a reply from before the reset"
        assert not node.powered, "a reset powered the branches with the e-stop pressed"
        bus.send(rs.enable(HOST_CAN_ID, node.motor_id))
        assert node.mode != rs.Mode.RUN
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


# --- what the walking policy was trained on (M13-4) ---------------------------------------------------------------


def test_training_records_the_whole_model_beside_the_policy(tmp_path) -> None:
    """walk.trained_on.json held the actuators' dynamics only. Training now also writes the masses, the inertia table's
    hash, the training physics and options and the evaluation options, and a fresh record matches the model."""
    import json

    from sim import model as sim_model

    path = sim_model.record_trained_on(tmp_path / "walk.onnx")
    assert set(json.loads(path.read_text())) == set(sim_model.ARMATURE), "sysid.fit's record keeps its shape"
    record = tmp_path / "walk.trained_model.json"
    written = json.loads(record.read_text())
    assert written["body_mass_kg"]["left_hip_yaw_link"] > 0.0 and 15.0 < written["total_mass_kg"] < 30.0
    assert written["training_options"]["timestep"] == str(sim_model.TRAINING_TIMESTEP)
    assert "noslip_iterations" in written["evaluation_options"]
    assert sim_model.trained_model_drift(record) == []


def test_a_policy_trained_on_another_model_is_reported(tmp_path) -> None:
    import json

    from sim import model as sim_model

    now = sim_model.trained_model()
    old = json.loads(json.dumps(now))
    old["body_mass_kg"]["left_hip_yaw_link"] -= 0.005
    old["total_mass_kg"] -= 0.005
    old["inertials_sha256"] = "0" * 64
    del old["evaluation_options"]["noslip_iterations"]
    old["training_physics_sha256"] = "0" * 64
    record = tmp_path / "walk.trained_model.json"
    record.write_text(json.dumps(old))
    drift = sim_model.trained_model_drift(record, now)
    assert any(line.startswith("left_hip_yaw_link:") for line in drift), drift
    assert any(line.startswith("total mass") for line in drift)
    assert "assets/inertials.json differs from the table the policy was trained on" in drift
    assert "evaluation option noslip_iterations: unset when trained, 10 now" in drift
    assert sim_model.trained_model_drift(tmp_path / "none.json", now)[0].startswith("none.json is missing")
    assert "the training model's physics differ (geometry, joints, actuators or contacts)" in drift, (
        "a physics change was hidden by the other changes listed (re-check tk1-skills-4 R2)"
    )
    physics_only = json.loads(json.dumps(now))
    physics_only["training_physics_sha256"] = "0" * 64
    physics_only["evaluation_physics_sha256"] = "0" * 64
    record.write_text(json.dumps(physics_only))
    assert sim_model.trained_model_drift(record, now) == [
        "the training model's physics differ (geometry, joints, actuators or contacts)",
        "the evaluation model's physics differ (geometry, joints, actuators or contacts)",
    ]
    del physics_only["evaluation_physics_sha256"]
    record.write_text(json.dumps(physics_only))
    assert "the evaluation model's physics are not recorded" in sim_model.trained_model_drift(record, now)


def test_a_mass_change_alone_does_not_read_as_a_physics_change_and_bodies_passed_in_name_no_file() -> None:
    """R2: masses, inertias and options are compared on their own, so the physics hashes leave them out; bodies passed
    in came from no file, and recorded the default table's hash as if they had."""
    from sim import model as sim_model

    bodies = sim_model.load_inertials()
    heavier = dict(bodies)
    name = next(iter(heavier))
    heavier[name] = dataclasses.replace(heavier[name], mass=heavier[name].mass + 0.1)
    now, moved = sim_model.trained_model(bodies), sim_model.trained_model(heavier)
    assert moved["training_physics_sha256"] == now["training_physics_sha256"]
    assert moved["evaluation_physics_sha256"] == now["evaluation_physics_sha256"]
    assert now["inertials_sha256"] is None


def test_the_shipped_policy_is_reported_trained_on_an_older_model() -> None:
    """walk.onnx was last trained at ecdeea8. Its record, rebuilt from that commit's inertia table and evaluation options,
    says what has moved since: the evaluation model's noslip pass (4f91aa3), and the masses (e17975f's RealSense screws
    and 3d9168f's hip yaw links, 21.754 kg then). After a retrain on the current model this list is empty and this test
    goes, as the owner decides (retraining costs CPU hours)."""
    from sim import model as sim_model

    drift = sim_model.trained_model_drift()
    assert "evaluation option noslip_iterations: unset when trained, 10 now" in drift, drift
    assert any(line.startswith("total mass 21.754 kg when trained") for line in drift), drift
