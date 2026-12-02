"""Neon review 2026-12-02: KineBench task setups (C15)."""

from __future__ import annotations

import numpy as np
import pytest

from kinebench.tasks import _hanging, _nearest_setup
from skills.kinematics import grip_point


def test_nearest_hand_sets_up_on_every_seed() -> None:
    """C15: a distractor's side was drawn once, outside the spot search, so a target far out on its side left no
    spot 4 cm farther from the hand on that side and the setup raised on 15 of seeds 0 to 199."""
    crashed = []
    for seed in range(200):
        try:
            _nearest_setup(np.random.default_rng(seed))
        except RuntimeError:
            crashed.append(seed)
    assert crashed == []


@pytest.mark.parametrize("seed", [0, 1, 6, 26, 49, 51, 75, 100])
def test_the_target_is_nearest_the_hanging_grip_point(seed: int) -> None:
    """The answer is judged from the real grip point of a hanging arm, not the setup's rounded hand position."""
    setup = _nearest_setup(np.random.default_rng(seed))
    target = setup.truth["target"]
    side = "left" if target.xy[1] > 0.0 else "right"
    hand = grip_point(side, _hanging(side))[:2]
    near = float(np.linalg.norm(np.array(target.xy) - hand))
    for item in setup.truth["items"]:
        if item is not target:
            assert float(np.linalg.norm(np.array(item.xy) - hand)) > near + 0.01
