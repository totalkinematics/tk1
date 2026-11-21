"""A stand right after walking waits for the last steps to finish, and walk_to ends standing (Fable R2 R2-5, AR2-7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lowlevel import control
from lowlevel.client import SteppingLink
from lowlevel.control import STEPPING
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from lowlevel.safety import LIMITS, NOT_STILL
from sim.world import SimRobot
from skills.robot import Robot
from spec.actuators import RS00
from spec.robot import WHEELS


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


COMMANDS = {
    "forward 0.3": (0.3, 0.0, 0.0),
    "forward 0.15": (0.15, 0.0, 0.0),
    "back 0.3": (-0.3, 0.0, 0.0),
    "sideways 0.15": (0.0, 0.15, 0.0),
    "turn 0.6": (0.0, 0.0, 0.6),
    "turn 0.3": (0.0, 0.0, 0.3),
    "forward 0.2 with turn 0.3": (0.2, 0.0, 0.3),
}
"""Every kind of command a walk can end on. The tests above end forward walks only."""


@pytest.mark.slow
@legs_policy
@pytest.mark.parametrize("command", COMMANDS.values(), ids=COMMANDS.keys())
def test_every_kind_of_walk_comes_still_inside_the_limit_and_status_reports_the_wait(legs, command):
    """Fable R4, missing entirely: the stillness gate waited without limit and nothing reported how long. In
    simulation the hold is taken 1.00 to 1.78 s after the last command; the limit is the stand skill's 3.0 s."""
    daemon, sim = legs
    forward, sideways, turn = command
    assert Robot(SteppingLink(daemon)).stand().ok
    assert daemon.call("status", {})["settle_last"] is None
    assert daemon.call("walk", {})["ok"]
    for _ in range(20):  # 2 s
        assert daemon.call("set_velocity", {"forward": forward, "sideways": sideways, "turn": turn})["ok"]
        daemon.step(round(0.1 / daemon.loop.dt))
        assert daemon.call("status", {})["settle_wait"] is None, "commanded: nothing is waiting"
    daemon.call("set_velocity", {})
    worst, waits = 0.0, []
    for _ in range(round((LIMITS.still_timeout + 2.0) / daemon.loop.dt)):
        daemon.step()
        worst = max(worst, sim.tilt())
        status = daemon.call("status", {})
        if status["behaviour"] == "walk":
            waits.append(status["settle_wait"])
    assert status["safety"] == "running" and status["behaviour"] == "stand", status.get("fault")
    assert waits == sorted(waits) and waits[0] < 0.01, "the wait counts up from the last command"
    assert status["settle_wait"] is None
    assert control.SETTLE_SECONDS <= status["settle_last"] < status["still_timeout"] == LIMITS.still_timeout
    assert status["settle_last"] == pytest.approx(waits[-1], abs=0.01)
    assert math.degrees(worst) < 10.0, f"tilted {math.degrees(worst):.1f} degrees"
    print(f"settled {status['settle_last']:.2f} s after the last command, worst tilt {math.degrees(worst):.1f} degrees")


def test_a_robot_that_never_comes_still_fails_stand_by_name_and_keeps_walking(monkeypatch):
    """What the limit is for: on hardware nobody has measured how long the legs keep moving. Past the limit the stand
    skill names the stillness gate, and the robot is left on the walking policy, never given the stiff hold mid-swing."""
    monkeypatch.setattr(control, "STILL_SPEED", 0.0)  # no joint is ever slower than this
    daemon = Daemon(SimRobot(body=WHEELS), policy=None)
    daemon.start(threaded=False)
    try:
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        daemon.step(round(control.RAMP_SECONDS / daemon.loop.dt))
        assert daemon.call("walk", {})["ok"]
        daemon.step(round((LIMITS.still_timeout - 0.5) / daemon.loop.dt))
        reply = daemon.call("stand", {})
        assert not reply["ok"] and reply["reason"] == STEPPING, "inside the limit it is only still stepping"
        outcome = robot.stand()  # waits out the limit, then asks again
        assert not outcome.ok and "stillness gate" in outcome.detail and NOT_STILL in outcome.detail, outcome.detail
        status = daemon.call("status", {})
        assert status["behaviour"] == "walk" and status["safety"] == "running", "left on the walking policy"
        assert status["settle_wait"] >= LIMITS.still_timeout and status["settle_last"] is None
    finally:
        daemon.stop()


def test_c9_records_the_wait_against_the_supervisors_limit():
    from pathlib import Path

    guide = (Path(__file__).resolve().parent.parent / "docs" / "build.md").read_text()
    (row,) = [line for line in guide.splitlines() if line.startswith("| C9 |")]
    assert "`settle_last`" in row and f"under {LIMITS.still_timeout:g} s" in row and "`still_timeout`" in row
    assert f"did not come still within {LIMITS.still_timeout:g} s" in row and f"within {LIMITS.still_timeout:g} s" in NOT_STILL
    assert "`overload`" in row and f"above {LIMITS.overload_walk:g}" in row and f"at {LIMITS.overload_trip:g}" in row


CARRY_STAND = (
    "Fable R4 R4-AC-7, at 21.75 kg (batch 5's mass): standing with 0.5 kg in the {} hand after a {} s walk, the {} "
    "ankle roll holds {} N.m RMS against the RS00's 3.6 / 1.3 = 2.77.{} The cure is the carry retrain's stance reward."
)


HIP_ROLL_NOW_OVER = (
    " New at this mass: hip roll is over its standstill rating too, 10.08 N.m on the right after 4 s, 11.41 left and "
    "11.70 right after 6.3 s, against the RS03's 13 / 1.3 = 10.0 (it peaked at 9.46 at 20.91 kg, and the ankle roll was "
    "2.95 after 6.3 s, now 2.79)."
)


@pytest.mark.slow
@legs_policy
@pytest.mark.parametrize(
    "side",
    [
        pytest.param("left", marks=pytest.mark.xfail(strict=True, reason=CARRY_STAND.format("left", 4, "left", 2.90, " It was 2.93 at 20.91 kg."))),
        pytest.param(
            "right", marks=pytest.mark.xfail(strict=True, reason=CARRY_STAND.format("right", 4, "right", 3.00, HIP_ROLL_NOW_OVER))
        ),
    ],
)
def test_the_stand_after_a_carry_holds_every_leg_joint_inside_its_rating(side):  # R4-AC-7
    """The robot stands holding the object for as long as the task takes. Two walk lengths, since the torque the
    stand settles at depends on where in the stride the walk ended."""
    from skills.robot import carry_pose
    from spec.robot import LEG_JOINTS
    from tools import walk_eval

    over = []
    for seconds in (4.0, 6.3):
        sim = SimRobot()
        sim.model.body_mass[sim.model.body(f"{side}_hand").id] += walk_eval.CARRY_KG
        loop = control.ControlLoop(sim, OnnxPolicy(DEFAULT_POLICY))
        loop.start()
        assert not loop.stand()
        loop.targets.arms.update(carry_pose(side))
        loop.targets.payload[side] = walk_eval.CARRY_KG
        loop.run(4.0)
        assert walk_eval.begin_walking(loop) is None
        loop.targets.velocity = (walk_eval.LONG_SPEED, 0.0, 0.0)
        loop.run(seconds)
        rms = walk_eval.standing_torque(loop, 5.0)
        over += [
            f"{joint.name} {rms[joint.name]:.2f} N.m after {seconds:g} s"
            for joint in LEG_JOINTS
            if rms[joint.name] >= joint.actuator.stall_torque / 1.3
        ]
    assert not over, over
