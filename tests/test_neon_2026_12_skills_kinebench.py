"""Neon review 2026-12-02: KineBench task setups (C15), episodes and scoring (M13)."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from kinebench.episode import Episode
from kinebench.tasks import TASKS, _hanging, _nearest_setup
from mcp_server import server as mcp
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


@pytest.mark.slow
def test_two_episodes_each_answer_from_their_own_robot() -> None:
    """M13: an episode attached its robot to the MCP server once, when made, so a call to an episode made earlier was
    answered by the later one's robot (a stand episode's get_status said legs), and a closed episode's robot stayed
    served."""
    first = Episode(TASKS["count"], 0)
    second = Episode(TASKS["walk-to-ball"], 0)
    try:
        for episode in (first, second, first):
            status = json.loads(episode.call("get_status", {})[0].text)
            assert status["body"] == episode.setup.body.lower, (status["body"], episode.setup.body.lower)
    finally:
        second.close()
        first.close()
    reply = asyncio.run(mcp.server.call_tool("get_status", {})).content[0].text
    assert "no KineBench episode is serving the robot" in reply, "nothing answers from a closed episode's robot"
