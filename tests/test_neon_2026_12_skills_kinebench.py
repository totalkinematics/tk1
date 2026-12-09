"""Neon review 2026-12-02: KineBench task setups (C15), episodes and scoring (M13)."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from kinebench.episode import Episode
from kinebench.tasks import TABLE_TOP, TASKS, _base, _hanging, _nearest_setup, _pick, _start
from mcp_server import server as mcp
from skills.kinematics import grip_point
from skills.robot import place_plan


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


@pytest.mark.slow
def test_a_target_left_standing_on_another_object_is_not_held() -> None:
    """M13: the pick scorer asked only whether the target was 3 cm above its resting height, so a target picked and set
    down on another object scored 'holding' with both hands empty (8 of 26 seeds tried, seed 7 among them)."""
    task = TASKS["pick-named"]
    episode = Episode(task, 7)
    try:
        target = episode.setup.truth["target"]
        target_h = 2.0 * target.kind.half_height
        under = next(
            item
            for item in episode.setup.truth["items"][1:]
            if np.sign(item.xy[1]) == np.sign(target.xy[1])
            and place_plan(
                "left" if item.xy[1] >= 0.0 else "right",
                np.array(
                    [
                        *item.xy,
                        TABLE_TOP + 2 * item.kind.half_height + target.kind.half_height + 0.01 - episode.setup.body.base_height,
                    ]
                ),
                target.kind.width,
                _hanging("left" if item.xy[1] >= 0.0 else "right"),
                height=target_h,
            )
            is not None
        )
        _start(episode)
        px, py, pz = _base(episode, target.xy, TABLE_TOP + target.kind.half_height)
        episode.call("pick", {"x": px, "y": py, "z": pz, "width": target.kind.width, "height": target_h})
        top = TABLE_TOP + 2 * under.kind.half_height + target.kind.half_height
        x, y, z = _base(episode, under.xy, top)
        assert "released" in episode.call("place", {"x": x, "y": y, "z": z})[0].text
        episode.call("finish", {"answer": "done"})
        score = task.score(episode)
        still_up = episode.sim.prop_position(target.name)[2] > TABLE_TOP + target.kind.half_height + 0.03
    finally:
        episode.close()
    assert still_up, "it stands on the other object"
    assert not score.success and score.score == 0.0 and "resting on" in score.detail, score.detail


@pytest.mark.slow
def test_an_item_set_on_its_pad_but_still_in_the_hand_is_not_placed() -> None:
    """M13: the place scorer asked only whether the item stood on the pad, so one lowered onto it and never let go
    scored 1.0 (seeds 0 to 2)."""
    task = TASKS["place-on-pad"]
    episode = Episode(task, 0)
    try:
        item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
        _start(episode)
        _pick(episode, item)
        held = episode.robot.status()["held"]
        side = next(iter(held))
        x, y, z = _base(episode, pad.xy, pad.top + item.kind.half_height)
        above, down = place_plan(
            side,
            np.array([x, y, z + 0.005]),
            float(held[side]),
            episode.robot._arm_angles(side),
            held_up=episode.robot._held_up.get(side),
        )
        episode.robot._move_arm(side, above)  # place's own moves, without its letting go
        episode.robot._move_arm(side, down, 1.5)
        episode.call("finish", {"answer": "done"})
        score = task.score(episode)
    finally:
        episode.close()
    assert not score.success and "still in the hand" in score.detail, score.detail


def test_the_settling_after_an_episode_is_not_the_agents_time() -> None:
    """Neon re-check 2026-12-02, tk1-skills-4 R3: the second a scorer lets the scene settle ran on the episode's clock,
    so an end_turn within 1 s of the limit was recorded as a time-out and robot_seconds passed the task's limit."""
    episode = Episode(TASKS["pick-named"], 0)
    try:
        episode.think(episode.task.robot_seconds - 0.5)
        before = episode.robot_time
        assert episode.stop({"stop": "end_turn"}, None) == "end_turn"
        episode.settle(1.0)
        assert episode.robot_time > before + 0.9
        assert episode.stop({"stop": "end_turn"}, None) == "end_turn"
        assert episode.episode_time == before
    finally:
        episode.close()
