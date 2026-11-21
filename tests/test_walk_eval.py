"""The walking gate is itself tested, so it cannot go red unseen (Fable R3 R3-AC-10)."""

from __future__ import annotations

import dataclasses

import pytest

from lowlevel.control import Behaviour
from lowlevel.policy import DEFAULT_POLICY
from lowlevel.safety import LIMITS
from spec.robot import LEG_JOINTS
from tools import walk_eval

pytestmark = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")


@pytest.mark.slow
def test_the_walking_gate_passes_on_the_shipped_policy(capsys) -> None:
    code = walk_eval.main(["--stress"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "MISS" not in printed and "FELL" not in printed, printed


def test_a_segment_after_a_stand_walks_again() -> None:
    """R3-AC-10: the loop takes the stand hold a second into a zero command; the gate must ask to walk again."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    assert walk_eval.begin_walking(loop) is None
    loop.run(2.0)  # zero command: the loop settles into the stand hold
    assert loop.behaviour == Behaviour.STAND
    assert walk_eval.begin_walking(loop) is None, "it must wait out the stand ramp, then walk"
    assert loop.behaviour == Behaviour.WALK


def test_the_long_run_reads_the_overload_tally_and_fails_on_a_trip() -> None:
    """R3-AC-1: the long-run mode ends at the supervisor's trip, names it, and gives each joint's allowance slope."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    resting = walk_eval.endurance("short", loop, [((0.3, 0.0, 0.0), 4.0), ((0.0, 0.0, 0.0), 3.0)])
    assert resting.ok and resting.seconds == pytest.approx(7.0, abs=0.01)
    assert loop.behaviour == Behaviour.STAND, "a zero-command phase is a rest in the stand hold"
    assert set(resting.allowance) == {j.name for j in LEG_JOINTS}
    assert all(resting.slope(name) >= 0.0 for name in resting.allowance)
    spent = max(resting.allowance, key=resting.allowance.get)
    assert resting.allowance[spent] > 0.0, "walking at 0.3 m/s uses some joint's allowance on the shipped policy"
    assert resting.seconds_to_trip(spent) == pytest.approx(LIMITS.overload_trip / resting.slope(spent))

    loop = walk_eval.standing(DEFAULT_POLICY)
    supervisor = loop.robot.supervisor
    supervisor.overload[spent] = LIMITS.overload_trip - 0.5 * resting.allowance[spent]
    refused = walk_eval.endurance("nearly spent", loop, [((0.3, 0.0, 0.0), 20.0)])
    assert not refused.ok and refused.seconds == 0.0, "above the walk limit no walk starts (Fable R4 R4-AC-1)"
    assert f"{spent} has used" in refused.tripped and "stand for about" in refused.tripped, refused.tripped
    # a walk that began under the walk limit and uses the allowance up on the way still ends at the trip
    supervisor.limits = dataclasses.replace(LIMITS, overload_walk=LIMITS.overload_trip)
    tripped = walk_eval.endurance("nearly spent", loop, [((0.3, 0.0, 0.0), 20.0)])
    assert not tripped.ok and "overload allowance used up" in tripped.tripped, tripped
    assert tripped.seconds < 20.0, "the run ends at the trip"


def test_the_lap_schedule_is_the_legs_gate() -> None:
    schedule = walk_eval.lap_schedule(rest=30.0)
    assert len(schedule) == 20
    walked = sum(seconds * command[0] for command, seconds in schedule)
    assert walked == pytest.approx(50.0), "ten laps of 5 m"
    assert all(seconds == 30.0 for command, seconds in schedule if not any(command))


def test_the_rest_between_laps_is_what_the_thermal_model_needs_to_drain_one_lap() -> None:  # R3-AC-1
    import math

    ankle = next(j for j in LEG_JOINTS if j.name == "right_ankle_pitch")
    cooling = LIMITS.cooling_time
    assert walk_eval.thermal_rest({}, {}) == 0.0, "a lap that uses no allowance needs no rest"
    assert walk_eval.thermal_rest({ankle.name: 0.1}, {ankle.name: 0.0}) == pytest.approx(math.ceil(0.1 * cooling))
    half = 0.5 * ankle.actuator.stall_torque
    assert walk_eval.thermal_rest({ankle.name: 0.1}, {ankle.name: half}) == pytest.approx(
        math.ceil(0.1 * cooling / 0.75)
    ), "a loaded joint drains slower, by 1 - (torque / stall)^2, as lowlevel.safety does"
    above = 1.1 * ankle.actuator.stall_torque
    assert math.isinf(walk_eval.thermal_rest({ankle.name: 0.1}, {ankle.name: above})), "standing above its rating"
    assert math.isinf(walk_eval.thermal_rest({ankle.name: LIMITS.overload_trip}, {})), "one lap alone trips"


def test_the_long_run_names_the_hottest_joint() -> None:  # R3-AC-1
    loop = walk_eval.standing(DEFAULT_POLICY)
    result = walk_eval.endurance("short", loop, [((0.3, 0.0, 0.0), 3.0)])
    name, celsius = result.hottest
    assert name in {j.name for j in loop.body.joints}
    assert celsius == pytest.approx(max(loop.robot.states[j.name].temperature for j in loop.body.joints), abs=0.5)


@pytest.mark.slow
def test_paced_laps_rest_as_the_thermal_model_allows_and_do_not_build_up() -> None:  # R3-AC-1
    rest, result = walk_eval.paced_laps(DEFAULT_POLICY, laps=3, metres=1.0)
    assert 0.0 <= rest < 120.0, rest
    assert result.ok, result.tripped
    assert "thermal model" in result.name
    walked = 3 * 1.0 / walk_eval.LONG_SPEED
    assert result.seconds == pytest.approx(walked + 3 * rest, abs=1.0)
    worst = max(result.allowance, key=result.allowance.get)
    assert result.allowance[worst] < 0.5 * LIMITS.overload_trip, "rests that drain each lap keep the tally flat"


@pytest.mark.slow
def test_walking_with_a_full_hand_in_the_carry_pose_passes_every_joint() -> None:  # Fable R1 actuation, R1L-1
    failures, summary = walk_eval.carry(DEFAULT_POLICY, seconds=20.0)
    print(summary)
    assert failures == [], summary + "; " + "; ".join(failures)
