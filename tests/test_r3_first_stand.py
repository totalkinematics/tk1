"""The first stand after a daemon start holds the arms where they rest (Fable R3 R3-SW-2).

A daemon that stops drops the arms where they are, on a table if one is there. The next daemon is damping but not
tripped, and its first stand used to ramp the arms to the hanging pose: 98 N on the table in the review's run.
"""

from __future__ import annotations

import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import ARM_JOINTS
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND

ARM = ARM_JOINTS[0]


@pytest.mark.slow
def test_the_first_stand_of_a_new_daemon_holds_the_arms_where_they_rest():
    sim = SimRobot(body=STAND)
    first = Daemon(sim, policy=None, balancing=False)
    first.start(threaded=False)
    assert Robot(SteppingLink(first)).stand().ok
    goal = min(ARM.upper, ARM.default + 0.5)
    assert first.call("set_arms", {"angles": {ARM.name: goal}})["ok"]
    first.step(250)
    first.stop()  # what stopping the service does: the arms fall limp
    sim.sleep_until(sim.now() + 3.0)

    second = Daemon(sim, policy=None, balancing=False)
    second.start(threaded=False)
    try:
        second.step(5)
        assert not second.loop.robot.supervisor.tripped, "a fresh daemon is damping, not tripped"
        states = second.loop.robot.states
        rest = {j.name: states[j.name].position for j in ARM_JOINTS}
        assert Robot(SteppingLink(second)).stand().ok  # waits 2.5 s
        second.step(125)  # 3 s in all
        moved = {name: abs(states[name].position - angle) for name, angle in rest.items()}
        assert max(moved.values()) < 0.05, f"the first stand swung the arm: {moved}"
    finally:
        second.stop()
