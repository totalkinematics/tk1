"""The model's stop damps at once, freezes the neck and grippers, ends a running skill, and leaves nothing for the
next stand to replay (review findings F2 and ST3)."""

from __future__ import annotations

import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import ARM_JOINTS
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND

ARM = ARM_JOINTS[0]


@pytest.fixture
def rig():
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    yield daemon, Robot(SteppingLink(daemon))
    daemon.stop()


@pytest.mark.slow
def test_stop_damps_before_it_returns_and_freezes_the_servos(rig):
    daemon, robot = rig
    assert robot.stand().ok
    assert daemon.call("stop", {})["ok"]
    supervisor = daemon.loop.robot.supervisor
    assert supervisor.tripped and supervisor.mode.value == "damping"
    assert daemon.loop.sent == supervisor.damping(daemon.loop.robot.states), "damping went out inside the call"
    assert daemon.call("set_servos", {"angles": {"neck_pan": 0.3}})["ok"] is False
    assert daemon.call("status", {})["stop_count"] == 1


@pytest.mark.slow
def test_stand_after_a_stop_holds_the_arms_where_they_rest(rig):
    daemon, robot = rig
    assert daemon.call("set_arms", {"angles": {ARM.name: ARM.default}})["ok"] is False, "not standing yet"
    assert robot.stand().ok
    goal = min(ARM.upper, ARM.default + 0.5)
    assert daemon.call("set_arms", {"angles": {ARM.name: goal}})["ok"]
    daemon.call("stop", {})
    assert daemon.loop.targets.arms == {}
    assert daemon.call("set_arms", {"angles": {ARM.name: goal}})["ok"] is False
    daemon.step(250)  # the arms settle, damped, wherever they fell
    states = daemon.loop.robot.states
    rest = {j.name: states[j.name].position for j in ARM_JOINTS}
    assert robot.stand().ok  # waits 2.5 s
    daemon.step(125)  # 3 s in all, round 1's bound for F2
    moved = {name: abs(states[name].position - angle) for name, angle in rest.items()}
    assert max(moved.values()) < 0.05, f"stand after a stop swung the arm: {moved}"


@pytest.mark.slow
def test_a_second_stand_while_standing_changes_nothing(rig):  # Fable R2 R2-1
    daemon, robot = rig
    assert robot.stand().ok
    goal = min(ARM.upper, ARM.default + 0.3)
    assert daemon.call("set_arms", {"angles": {ARM.name: goal}})["ok"]
    daemon.step(500)  # the arm reaches its goal
    ramp = daemon.loop._ramp_start
    assert daemon.call("stand", {})["ok"]
    assert daemon.loop.targets.arms[ARM.name] == goal, "the arm goal survives a second stand"
    assert daemon.loop._ramp_start == ramp, "no new stand ramp"
    daemon.step(250)
    assert abs(daemon.loop.robot.states[ARM.name].position - goal) < 0.05


class _StopMidway:
    """A link whose daemon reports a stop after the skill's first status read."""

    def __init__(self) -> None:
        self.reads = 0
        self.time = 0.0

    def call(self, method: str, **params):
        if method == "status":
            self.reads += 1
            self.time += 0.5
            return {"time": self.time, "stop_count": 0 if self.reads == 1 else 1}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_a_skill_running_when_stop_arrives_gives_up():
    link = _StopMidway()
    robot = Robot(link)
    outcome = robot.stand()
    assert not outcome.ok and "stop" in outcome.detail
    assert robot.status()["stop_count"] == 1, "status outside a skill is never refused"
