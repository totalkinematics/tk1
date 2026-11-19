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
def test_arm_targets_are_refused_while_stopped_and_dropped_by_stand(rig):
    daemon, robot = rig
    assert daemon.call("set_arms", {"angles": {ARM.name: ARM.default}})["ok"] is False, "not standing yet"
    assert robot.stand().ok
    goal = min(ARM.upper, ARM.default + 0.5)
    assert daemon.call("set_arms", {"angles": {ARM.name: goal}})["ok"]
    daemon.call("stop", {})
    assert daemon.loop.targets.arms == {}
    assert daemon.call("set_arms", {"angles": {ARM.name: goal}})["ok"] is False
    assert robot.stand().ok
    assert daemon.loop.targets.arms == {}, "stand after a stop must not head for the old goal"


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
