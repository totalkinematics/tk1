"""The mirror map used to train a symmetric gait."""

from __future__ import annotations

import numpy as np

from lowlevel.control import OBSERVATION_SIZE
from sim.train.symmetry import mirror_action, mirror_observation
from spec.robot import JOINT_BY_NAME, LEG_JOINTS


def test_mirror_is_an_involution() -> None:
    rng = np.random.default_rng(0)
    observation = rng.normal(size=(5, OBSERVATION_SIZE))
    assert np.allclose(mirror_observation(mirror_observation(observation)), observation)


def test_mirrored_roll_flips_sign_and_pitch_keeps_it() -> None:
    action = np.zeros(len(LEG_JOINTS))
    names = [j.name for j in LEG_JOINTS]
    action[names.index("left_hip_roll")] = 0.3
    action[names.index("left_knee")] = 0.5
    mirrored = mirror_action(action)
    assert mirrored[names.index("right_hip_roll")] == -0.3
    assert mirrored[names.index("right_knee")] == 0.5
    assert JOINT_BY_NAME["right_hip_roll"].lower == -JOINT_BY_NAME["left_hip_roll"].upper, (
        "the spec mirrors roll limits the same way"
    )


def test_a_sideways_command_mirrors_to_the_other_side() -> None:
    observation = np.zeros(OBSERVATION_SIZE)
    observation[:3] = (0.2, 0.1, 0.4)
    assert np.allclose(mirror_observation(observation)[:3], (0.2, -0.1, -0.4))
