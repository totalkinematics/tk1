"""A model learns that walking on legs waits for the hoist and an operator (review 2026-12-01, TKS-5)."""

from __future__ import annotations

from mcp_server import server
from skills.robot import Robot

UNARMED = (
    "walking on legs needs an operator to arm it at the robot, with the robot in the hoist: on the robot's computer, "
    "uv run --frozen python -m lowlevel.client arm-walk --minutes 30"
)


class _Unarmed:
    """A standing legs robot whose daemon refuses to walk until an operator arms it."""

    def __init__(self) -> None:
        self.time = 0.0

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            return {
                "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {}, "joints": {},
                "servos": {}, "yaw": 0.0,
            }  # fmt: skip
        if method == "walk":
            return {"ok": False, "reason": UNARMED}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_walk_to_and_turn_pass_the_daemons_refusal_on_unchanged() -> None:
    robot = Robot(_Unarmed())
    assert robot.walk_to(1.0).detail == UNARMED
    assert robot.turn(30.0).detail == UNARMED


def test_the_tool_texts_say_walking_waits_for_an_operator_and_the_hoist() -> None:
    for tool in (server.walk_to, server.turn):
        text = " ".join((getattr(tool, "fn", tool).__doc__ or "").split())
        assert "operator at the robot arms" in text and "hoist" in text, tool
    assert "operator at the robot arms walking" in (server.server.instructions or "")
