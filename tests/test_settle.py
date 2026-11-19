"""A stand right after walking waits for the last steps to finish, and walk_to ends standing (Fable R2 R2-5, AR2-7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import STEPPING
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.world import SimRobot
from skills.robot import Robot
from spec.actuators import RS00


class _Stepping:
    """The daemon refuses the first stand because the robot is still stepping."""

    def __init__(self) -> None:
        self.time = 0.0
        self.calls: list[str] = []
        self.stands = 0

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            stood = self.stands >= 2  # a successful stand resets the supervisor, which moves the epoch
            return {
                "time": self.time,
                "stop_count": 0,
                "epoch": 2 if stood else 1,
                "safety": "running",
                "behaviour": "stand" if stood else "walk",
            }
        self.calls.append(method)
        if method == "stand":
            self.stands += 1
            if self.stands == 1:
                return {"ok": False, "reason": STEPPING, "epoch": 1}
            return {"ok": True, "reason": "", "epoch": 2}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_stand_waits_out_the_last_steps_instead_of_failing():  # R2-5
    link = _Stepping()
    outcome = Robot(link).stand()
    assert outcome.ok, outcome.detail
    assert link.calls[:3] == ["stand", "set_velocity", "stand"], link.calls


legs_policy = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no trained policy")


@pytest.fixture
def legs():
    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    yield daemon, sim
    daemon.stop()


def _walking(daemon: Daemon, seconds: float = 2.0) -> None:
    for _ in range(round(seconds / 0.1)):
        assert daemon.call("set_velocity", {"forward": 0.3})["ok"]
        daemon.step(round(0.1 / daemon.loop.dt))


@pytest.mark.slow
@legs_policy
@pytest.mark.parametrize("delay", [0.0, 0.1, 0.3])
def test_a_stand_mid_walk_is_refused_and_the_skill_stand_stays_upright(legs, delay):  # R2-5, report check I3
    daemon, sim = legs
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    assert daemon.call("walk", {})["ok"]
    _walking(daemon)
    daemon.step(round(delay / daemon.loop.dt))
    reply = daemon.call("stand", {})
    assert not reply["ok"] and reply["reason"] == STEPPING, reply
    assert robot.stand().ok
    worst = 0.0
    for _ in range(40):  # 4 s
        daemon.step(round(0.1 / daemon.loop.dt))
        worst = max(worst, sim.tilt())
    status = daemon.call("status", {})
    assert status["safety"] == "running" and status["behaviour"] == "stand", status.get("fault")
    assert math.degrees(worst) < 10.0, f"tilted {math.degrees(worst):.1f} degrees"


@pytest.mark.slow
@legs_policy
def test_walk_to_ends_standing_with_the_ankle_rolls_inside_their_rating(legs):  # AR2-7
    daemon, sim = legs
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    outcome = robot.walk_to(0.5)
    assert outcome.ok, outcome.detail
    assert daemon.call("status", {})["behaviour"] == "stand"
    samples = {"left_ankle_roll": [], "right_ankle_roll": []}
    for _ in range(round(2.0 / daemon.loop.dt)):
        daemon.step()
        for name, values in samples.items():
            values.append(sim.joint_torque(name))
    rms = {name: float(np.sqrt(np.mean(np.square(v)))) for name, v in samples.items()}
    print("ankle roll rms after walk_to: " + ", ".join(f"{name} {value:.2f}" for name, value in rms.items()))
    held = RS00.stall_torque / 1.3  # a standing joint is held to its standstill rating / 1.3 (R3-AC-9)
    assert all(value < held for value in rms.values()), (rms, held)


@pytest.mark.slow
@legs_policy
def test_walking_with_no_command_settles_into_the_stand_hold(legs):  # review RS-2, RS-3
    daemon, sim = legs
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    before = daemon.call("status", {})["epoch"]
    assert daemon.call("walk", {})["ok"]
    _walking(daemon)
    worst = 0.0
    for _ in range(40):  # 4 s with no command: a failed or cancelled walk_to; nothing calls stand
        daemon.step(round(0.1 / daemon.loop.dt))
        worst = max(worst, sim.tilt())
    status = daemon.call("status", {})
    assert status["safety"] == "running" and status["behaviour"] == "stand", status.get("fault")
    assert status["epoch"] == before, "settling is not a stand: no reset, no epoch change"
    assert math.degrees(worst) < 10.0, f"tilted {math.degrees(worst):.1f} degrees"
    outcome = robot.walk_to(0.3)  # inside the stand ramp: walk_to waits it out instead of failing
    assert outcome.ok, outcome.detail


PHASES = sorted({round(i * 0.07, 2) for i in range(10)} | {0.44, 0.48, 0.52})
"""Across one 0.7 s gait period, plus the phases where a stand on a time alone fell."""


@pytest.mark.slow
@legs_policy
@pytest.mark.parametrize("extra", PHASES)
def test_a_stand_after_a_walk_holds_at_every_gait_phase(legs, extra):  # R2-5 at every phase, not one timing
    daemon, sim = legs
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    assert daemon.call("walk", {})["ok"]
    _walking(daemon)
    ticks = round(extra / daemon.loop.dt)
    if ticks:
        daemon.call("set_velocity", {"forward": 0.3})
        daemon.step(ticks)
    outcome = robot.stand()
    assert outcome.ok, outcome.detail
    worst = sim.tilt()
    for _ in range(30):  # 3 s more
        daemon.step(round(0.1 / daemon.loop.dt))
        worst = max(worst, sim.tilt())
    status = daemon.call("status", {})
    assert status["safety"] == "running" and status["behaviour"] == "stand", status.get("fault")
    assert math.degrees(worst) < 10.0, f"tilted {math.degrees(worst):.1f} degrees"
