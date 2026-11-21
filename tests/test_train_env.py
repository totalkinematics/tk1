"""The training environment penalises what tools.walk_eval judges (carry retrain; Fable R4 R4-AC-6, R4-AC-7)."""

from __future__ import annotations

import dataclasses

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
    for index, variant in enumerate(env._variants):
        full, empty = SIDES[index % 2], SIDES[1 - index % 2]
        added = variant.body_mass[hands[full]] - env.model.body_mass[hands[full]]
        assert 0.0 <= added <= env.ranges.payload[1] and env.ranges.payload[1] >= walk_eval.CARRY_KG
        assert variant.body_mass[hands[empty]] == env.model.body_mass[hands[empty]]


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
