"""A hand holding something walks with its arm folded to the body (Fable R1 actuation re-run, R1L-1)."""

from __future__ import annotations

import pytest

from lowlevel.control import ARM_JOINTS
from skills.robot import TUCK, TUCK_BACK_PITCH, Robot, carry_pose

ARM = [j.name for j in ARM_JOINTS]


class _Holding:
    """A standing legs robot whose daemon refuses walk, so walk_to ends right after it has prepared."""

    def __init__(
        self,
        held: dict[str, float],
        joints: dict[str, float] | None = None,
        held_heights: dict[str, float] | None = None,
    ) -> None:
        self.time = 0.0
        self.calls: list[tuple[str, dict]] = []
        self.held = held
        self.held_heights = dict(held) if held_heights is None else dict(held_heights)
        self.joints = joints or {name: (0.4 if name.endswith("wrist_roll") else 0.0) for name in ARM}

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            return {
                "time": self.time,
                "stop_count": 0,
                "epoch": 1,
                "safety": "running",
                "behaviour": "stand",
                "fault": "",
                "body": "legs",
                "max_speed": [0.3, 0.15, 0.6],
                "held": dict(self.held),
                "held_heights": dict(self.held_heights),
                "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                "servos": {},
                "yaw": 0.0,
            }
        self.calls.append((method, params))
        if method == "walk":
            return {"ok": False, "reason": "test: no walking here"}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_the_holding_arm_folds_to_the_body_before_the_first_step():
    link = _Holding({"left": 0.04})
    Robot(link).walk_to(1.0)
    methods = [method for method, _ in link.calls]
    assert "set_arms" in methods and methods.index("set_arms") < methods.index("walk"), methods
    arm_moves = [dict(params["angles"]) for method, params in link.calls[: methods.index("walk")] if method == "set_arms"]
    assert len(arm_moves) >= 3, f"hanging held arm should pull shoulder back and fold elbow before pitching forward: {arm_moves}"
    assert arm_moves[0]["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert arm_moves[0]["left_elbow"] == pytest.approx(0.0)
    assert arm_moves[0]["left_wrist_roll"] == pytest.approx(0.4)
    assert arm_moves[1]["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert arm_moves[1]["left_elbow"] == pytest.approx(TUCK["elbow"])
    angles = arm_moves[-1]
    assert angles["left_elbow"] == pytest.approx(TUCK["elbow"])
    assert angles["left_shoulder_pitch"] == pytest.approx(TUCK["shoulder_pitch"])
    assert angles["left_wrist_roll"] == pytest.approx(0.4), "the wrist keeps the grasp's roll, so the object stays upright"
    assert not any(name.startswith("right_") for name in angles), "the empty hand is left alone"


def test_empty_hands_walk_without_moving_an_arm():
    link = _Holding({})
    Robot(link).walk_to(1.0)
    assert "set_arms" not in [method for method, _ in link.calls]


def test_an_arm_already_folded_is_not_moved_again():
    joints = {name: 0.0 for name in ARM} | carry_pose("right", 0.2)
    link = _Holding({"right": 0.05}, joints)
    Robot(link).walk_to(1.0)
    assert "set_arms" not in [method for method, _ in link.calls]
    # OPUS-R13-2: when height is unknown (held_heights={}), plain carry_pose folds up to a height-cleared carry pose
    link_unk = _Holding({"right": 0.05}, joints, held_heights={})
    Robot(link_unk).walk_to(1.0)
    assert "set_arms" in [method for method, _ in link_unk.calls]


def test_the_carry_pose_mirrors_left_and_right():
    left, right = carry_pose("left"), carry_pose("right")
    for name in ("shoulder_pitch", "elbow"):
        assert left[f"left_{name}"] == right[f"right_{name}"]
    for name in ("shoulder_roll", "arm_yaw"):
        assert left[f"left_{name}"] == -right[f"right_{name}"]
