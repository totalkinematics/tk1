"""What the 2026-12-02 Gemini 4 Neon review found in pick, place and the drop check (M11)."""

from __future__ import annotations

import pytest

from lowlevel.control import ARM_JOINTS
from skills import kinematics
from skills.robot import GRIP_CLOSED, GRIP_OPEN, TUCK_BACK_PITCH, Robot, carry_pose
from tests.test_review_2026_12_skills_grip import _Hand


class _Air(_Hand):
    """Nothing between the jaws: they close to their target. The daemon refuses to record a hold on a jaw that is at
    its target (the control fixer's M11 change), as the jaws closed on nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.contact = GRIP_CLOSED

    def call(self, method: str, **params):
        if method == "set_held" and "width" in params and abs(self.grip() - self.target) < 0.01:
            self.calls.append((method, params))
            return {"ok": False, "reason": "the left jaws are at their target, so they hold nothing"}
        return super().call(method, **params)


def test_a_pick_that_closes_on_air_says_so_opens_the_jaws_and_does_not_lift() -> None:
    """The jaws closed all the way, the hand was recorded as holding something and lifted; the daemon now refuses that
    record, and the pick stopped at its refusal with the jaws shut."""
    link = _Air()
    outcome = Robot(link).pick(0.25, 0.13, 0.105, width=0.04)  # type: ignore[arg-type]
    assert not outcome.ok and "nothing between the jaws" in outcome.detail, outcome.detail
    assert not [p for m, p in link.calls if m == "set_held" and "width" in p], "no hold recorded for an empty hand"
    closed = max(i for i, (m, p) in enumerate(link.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_CLOSED)
    opened = next(i for i, (m, p) in enumerate(link.calls[closed:], start=closed) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN)
    assert not [m for m, _ in link.calls[closed:opened] if m == "set_arms"], "the empty hand is not lifted with closed jaws"
    assert not [m for m, _ in link.calls[closed:] if m == "set_payload"], "no payload weigh on empty jaws"
    assert link.target == GRIP_OPEN
    assert all(abs(link.joints[k] - v) < 1e-4 for k, v in carry_pose("left").items()), "empty arm retracts to tuck"


class _Edge(_Hand):
    """The jaws stop just short enough of their target to pass pick's check on the status's rounded angle, and the
    daemon, judging the live angle, refuses the hold."""

    def call(self, method: str, **params):
        if method == "set_held" and "width" in params:
            self.calls.append((method, params))
            return {"ok": False, "reason": "the left jaws are at their target, so they hold nothing"}
        return super().call(method, **params)


def test_a_hold_the_daemon_refuses_at_the_edge_opens_the_jaws() -> None:
    """The refusal ended the pick with the jaws shut on nothing (Neon re-check 2026-12-02, tk1-skills-3 F4)."""
    link = _Edge()
    outcome = Robot(link).pick(0.25, 0.13, 0.105, width=0.04)  # type: ignore[arg-type]
    assert not outcome.ok and "would not count the hand as holding" in outcome.detail, outcome.detail
    assert link.target == GRIP_OPEN
    closed = max(i for i, (m, p) in enumerate(link.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_CLOSED)
    opened = next(i for i, (m, p) in enumerate(link.calls[closed:], start=closed) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN)
    assert not [m for m, _ in link.calls[closed:opened] if m == "set_arms"], "the empty hand is not lifted with closed jaws"
    assert not [m for m, _ in link.calls[closed:] if m == "set_payload"], "no payload weigh on empty jaws"
    assert all(abs(link.joints[k] - v) < 1e-4 for k, v in carry_pose("left").items()), "empty arm retracts to tuck"


class _SlipsOnLift(_Hand):
    """The jaws close on the object and it slides out as the arm lifts."""

    def call(self, method: str, **params):
        if method == "set_arms" and self.held:
            self.slipped = True
        return super().call(method, **params)


def test_a_pick_whose_object_slips_out_in_the_lift_forgets_its_grip_target() -> None:
    """The branch for an empty hand after the lift cleared the daemon's record but not the grip target, which the next
    walk's drop check then read against whatever the jaws were doing."""
    link = _SlipsOnLift()
    robot = Robot(link)  # type: ignore[arg-type]
    outcome = robot.pick(0.25, 0.13, 0.105, width=0.04)
    assert not outcome.ok and "holds nothing" in outcome.detail, outcome.detail
    assert not hasattr(robot, "_grip_targets") and "left" not in link.held


def test_place_with_both_hands_full_uses_the_hand_on_the_side_of_the_spot() -> None:
    """place always took the left hand when both held something, and a spot on the right was out of its reach."""
    link = _Hand(held={"left": 0.04, "right": 0.04}, held_heights={"left": 0.08, "right": 0.08})
    link.joints.update(carry_pose("left") | carry_pose("right"))  # as a walk leaves them
    outcome = Robot(link).place(0.25, -0.13, 0.105)  # type: ignore[arg-type]
    assert outcome.ok and "right" in outcome.detail, outcome.detail
    moved = {name for m, p in link.calls if m == "set_arms" for name in p["angles"]}
    assert moved and all(name.startswith("right_") for name in moved), moved


def test_place_from_a_hand_hanging_below_the_spot_raises_it_first() -> None:
    """A hand left hanging (a stop during a pick keeps the daemon's record of what it holds) went straight out to above
    the spot from below the table's top, sweeping what it held through the table's edge on the way, as pick's empty
    hand would without its tuck. The simulation has no contact at the arms, so this checks the order of the moves."""
    import numpy as np

    from skills.robot import _carry_pose_for_held, _unknown_height, grasp_plan

    spot = np.array([0.25, 0.13, 0.105])
    gp = grasp_plan("left", spot, 0.04, carry_pose("left"))
    assert gp is not None
    u = (kinematics._arm_poses("left", gp[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])).tolist()
    wr = gp[-2]["left_wrist_roll"]
    target_carry = _carry_pose_for_held("left", wr, 0.04, _unknown_height(spot), held_up=np.array(u))
    assert target_carry is not None
    link = _Hand(held={"left": 0.04}, held_up={"left": u})
    link.joints["left_wrist_roll"] = wr
    assert kinematics.grip_point("left", {n: a for n, a in link.joints.items() if n.startswith("left")})[2] < 0.105
    Robot(link).place(0.25, 0.13, 0.105)  # type: ignore[arg-type]
    arm_moves = [p["angles"] for m, p in link.calls if m == "set_arms"]
    assert arm_moves[0]["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert arm_moves[0]["left_elbow"] == 0.0
    assert arm_moves[1]["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert arm_moves[1]["left_elbow"] == pytest.approx(target_carry["left_elbow"])
    assert arm_moves[2] == target_carry, arm_moves[:3]


class _Carrying:
    """A legs robot walking with the left hand holding something, which it drops 2 s in."""

    def __init__(self) -> None:
        self.time, self.behaviour = 0.0, "stand"
        self.held, self.dropped = {"left": 0.04}, []
        self.joints = {j.name: 0.0 for j in ARM_JOINTS}
        self.calls: list[tuple[str, dict]] = []

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            if self.time > 2.0 and self.held:
                self.held, self.dropped = {}, ["left"]
            return {
                "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": self.behaviour,
                "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                "dropped": list(self.dropped), "payload": {},
                "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                "servos": {"neck_pan": 0.0, "neck_tilt": 0.0, "left_gripper": 0.3}, "yaw": 0.0,
                "gravity": [0.0, 0.0, -1.0], "velocity_command": [0.0, 0.0, 0.0],
            }  # fmt: skip
        self.calls.append((method, params))
        if method in ("walk", "stand"):
            self.behaviour = method
        if method == "set_arms":
            self.joints.update(params["angles"])
        if method == "set_velocity":
            applied = [params.get("forward", 0.0), params.get("sideways", 0.0), params.get("turn", 0.0)]
            return {"ok": True, "reason": "", "applied": applied}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_a_walk_stops_when_a_hand_drops_what_it_held() -> None:
    """The drop was looked for only once the walk ended, so a robot that dropped something 0.2 m into a 1.5 m walk
    walked on away from it, and with the hand no longer holding, the stop line loosened from 0.1 m to 2 cm."""
    link = _Carrying()
    outcome = Robot(link).walk_to(1.5)  # type: ignore[arg-type]
    assert not outcome.ok and "left hand dropped it" in outcome.detail, outcome.detail
    assert outcome.detail.count("dropped") == 1, outcome.detail
    assert outcome.data["travelled"][0] < 0.8, outcome.data
