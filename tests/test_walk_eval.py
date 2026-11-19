"""The walking gate is itself tested, so it cannot go red unseen (Fable R3 R3-AC-10)."""

from __future__ import annotations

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
    loop.robot.supervisor.overload[spent] = LIMITS.overload_trip - 0.5 * resting.allowance[spent]
    tripped = walk_eval.endurance("nearly spent", loop, [((0.3, 0.0, 0.0), 20.0)])
    assert not tripped.ok and "overload allowance used up" in tripped.tripped, tripped
    assert tripped.seconds < 20.0, "the run ends at the trip"


def test_the_lap_schedule_is_the_legs_gate() -> None:
    schedule = walk_eval.lap_schedule(rest=30.0)
    assert len(schedule) == 20
    walked = sum(seconds * command[0] for command, seconds in schedule)
    assert walked == pytest.approx(50.0), "ten laps of 5 m"
    assert all(seconds == 30.0 for command, seconds in schedule if not any(command))
