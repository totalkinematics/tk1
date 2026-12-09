"""A hand that loses what it holds says so (review 2026-12-01, TKS-1).

With the jaw friction a printed jaw has, KineBench's 0.15 kg block was back on the table 2.5 s after pick answered
"holding it", and status kept held and payload for the empty hand; walk_to and place never looked again.
"""

from __future__ import annotations

import itertools

from lowlevel.control import ARM_JOINTS
from skills.robot import GRIP_OPEN, Robot

CONTACT = 0.6
"""Where the jaws stop on the object, rad."""


class _Hand:
    """A standing robot whose left jaws close on an object that slips out once the arm takes its weight: from then the
    gripper reaches whatever target it is given."""

    def __init__(
        self,
        held: dict[str, float] | None = None,
        slips: bool = True,
        held_heights: dict[str, float] | None = None,
        held_up: dict[str, list[float]] | None = None,
    ) -> None:
        self.time = 0.0
        self.calls: list[tuple[str, dict]] = []
        self.held = dict(held or {})
        self.held_heights = dict(held_heights or {})
        self.held_up = {k: list(v) for k, v in (held_up or {}).items()}
        self.payload: dict[str, float] = {}
        self.dropped: list[str] = []
        self.target = GRIP_OPEN
        self.right_target = GRIP_OPEN
        self.slipped = False
        self.slips = slips
        self.contact = CONTACT
        self.joints = {j.name: 0.0 for j in ARM_JOINTS}

    def grip(self) -> float:
        if self.target >= self.contact or self.slipped:
            return self.target
        return self.contact

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.05
            return {
                "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": dict(self.held),
                "held_heights": dict(self.held_heights), "held_up": {k: list(v) for k, v in self.held_up.items()},
                "payload": dict(self.payload), "dropped": list(self.dropped),
                "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                "servos": {"left_gripper": self.grip(), "right_gripper": self.right_target, "neck_pan": 0.0, "neck_tilt": 0.0},
                "yaw": 0.0,
            }  # fmt: skip
        self.calls.append((method, params))
        if method == "set_servos":
            self.target = params["angles"].get("left_gripper", self.target)
            self.right_target = params["angles"].get("right_gripper", self.right_target)
            return {"ok": True, "reason": "", "applied": params["angles"]}
        if method == "set_arms":
            self.joints.update(params["angles"])
        if method == "set_held":
            if "width" in params:
                self.held[params["side"]] = params["width"]
                if "height" in params:
                    self.held_heights[params["side"]] = params["height"]
                if "held_up" in params:
                    self.held_up[params["side"]] = list(params["held_up"])
            else:
                self.held.pop(params["side"], None)
                self.held_heights.pop(params["side"], None)
                self.held_up.pop(params["side"], None)
        if method == "set_payload":
            kg = params.get("kg", 0.15)
            self.payload[params["side"]] = kg
            self.slipped = self.slips and kg > 0.0
            return {"ok": True, "reason": "", "applied": kg}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        self.time += seconds


def test_pick_reads_the_grip_again_after_the_arm_takes_the_weight() -> None:
    link = _Hand()
    outcome = Robot(link).pick(0.25, 0.13, 0.105, width=0.04)
    assert not outcome.ok and "slipped out" in outcome.detail, outcome.detail
    assert link.held == {} and link.payload == {"left": 0.0}, "no record or feed-forward for an empty hand"


def test_a_pick_that_keeps_its_grip_still_holds() -> None:
    link = _Hand(slips=False)
    outcome = Robot(link).pick(0.25, 0.13, 0.105, width=0.04)
    assert outcome.ok and "holding it" in outcome.detail, outcome.detail
    assert link.held == {"left": 0.04}


def test_walk_to_and_place_say_which_hand_dropped_it_when_the_jaws_closed() -> None:
    link = _Hand(slips=False)
    robot = Robot(link)
    assert robot.pick(0.25, 0.13, 0.105, width=0.04).ok
    # Daemon's debounced _watch_grips sees the jaws close during the walk and clears held/payload
    reads = 0

    def call(method, _call=link.call, **params):
        nonlocal reads
        reply = _call(method, **params)
        if method == "status":
            reads += 1
            if reads == 2:
                link.held, link.payload, link.dropped = {}, {"left": 0.0}, ["left"]
        return reply

    link.call = call  # type: ignore[method-assign]
    walked = robot.walk_to(0.5)
    assert not walked.ok and "the left hand dropped it" in walked.detail, walked.detail
    assert link.held == {} and link.payload == {"left": 0.0}
    placed = robot.place(0.25, 0.0, 0.1)
    assert not placed.ok and "neither hand holds anything" in placed.detail, placed.detail

    again = _Hand(slips=False)
    robot = Robot(again)
    assert robot.pick(0.25, 0.13, 0.105, width=0.04).ok
    again.held, again.payload, again.dropped = {}, {"left": 0.0}, ["left"]
    before_place = len(again.calls)
    placed = robot.place(0.25, 0.0, 0.1)
    assert not placed.ok and "the left hand dropped it" in placed.detail, placed.detail
    assert "set_arms" not in [m for m, _ in again.calls[before_place:]], "place does not move an empty hand to the spot"


def test_walk_to_and_place_pass_on_the_daemons_own_drop() -> None:
    """The daemon clears held and payload and lists the side in status 'dropped' once a held hand's jaws reach their
    target: a skill that never saw the pick (another server, a restart) still names it."""
    link = _Hand(held={"right": 0.05}, slips=False)

    reads = []

    def call(method, _call=link.call, **params):
        reply = _call(method, **params)
        reads.append(method)
        if reads.count("status") == 2:  # the daemon notices the drop once walk_to has seen the hand holding
            link.held, link.dropped = {}, ["right"]
        return reply

    link.call = call  # type: ignore[method-assign]
    robot = Robot(link)
    walked = robot.walk_to(0.5)
    assert not walked.ok and "the right hand dropped it" in walked.detail, walked.detail
    placed = robot.place(0.25, 0.0, 0.1)
    assert not placed.ok and "the right hand dropped it" in placed.detail, placed.detail


def test_jaws_that_creep_toward_their_target_still_hold() -> None:
    """Jaws that close 0.07 of the 0.1 rad squeeze into an object still in them hold it: at 0.05 rad from the target
    the hand was called empty, place refused it and the arm lost its feed-forward (check 2026-12-02, CRS-1)."""
    link = _Hand(slips=False)
    robot = Robot(link)
    assert robot.pick(0.25, 0.13, 0.105, width=0.04).ok
    link.contact = link.target + 0.03
    placed = robot.place(0.25, 0.1, 0.1)
    assert placed.ok, placed.detail


def test_a_gripper_with_no_steady_reading_after_the_lift_still_holds_its_object() -> None:
    """No steady reading after the lift was answered 'it slipped out' and the hand's record was cleared with the jaws still
    closed on what they held (check 2026-12-02, CRS-9)."""
    link = _Hand(slips=False)
    steady, creep = link.grip, itertools.count()
    link.grip = lambda: steady() + (0.02 * next(creep) if link.payload else 0.0)  # type: ignore[method-assign]
    outcome = Robot(link).pick(0.25, 0.13, 0.105, width=0.04)
    assert not outcome.ok and "did not settle after the lift" in outcome.detail, outcome.detail
    assert link.held == {"left": 0.04} and link.target != GRIP_OPEN, "the hand keeps its record and its grip"
