"""The walking gate is itself tested, so it cannot go red unseen (Fable R3 R3-AC-10)."""

from __future__ import annotations

import contextlib
import dataclasses
import io

import pytest

from lowlevel.control import Behaviour
from lowlevel.policy import DEFAULT_POLICY
from lowlevel.safety import LIMITS
from spec.robot import LEG_JOINTS
from tools import walk_eval

pytestmark = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")


@pytest.fixture(scope="module")
def gate() -> tuple[int, str]:
    """One run of the whole gate, read by every test below."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = walk_eval.main(["--stress"])
    return code, printed.getvalue()


KNEE = "Fable R4 R4-AC-6: read every physics step at 21.75 kg (batch 5's mass), the left knee peaks at {} N.m on the first step out of the stand, {} with the gate's 1.2 against the RS03's 60.{} No gate is weakened; the cure is the carry retrain."


@pytest.mark.slow
def test_the_shipped_policy_walks_starts_and_survives_disturbance(gate) -> None:
    code, printed = gate
    assert "MISS" not in printed and "FELL" not in printed and "CLASH" not in printed, printed
    assert " 0 clash(es)" in printed, printed
    for side in walk_eval.HANDS:
        assert f"in the {side} hand" in printed, "the gate carries in each hand (R4-AC-7)"


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason=KNEE.format(51.9, 62.3, " At 20.91 kg it was 50.4 and 60.5. New at this mass: the right knee, 50.6 and 60.7."))
def test_every_leg_joint_passes_the_torque_gate(gate) -> None:
    assert "TORQUE" not in gate[1], gate[1]


@pytest.mark.slow
@pytest.mark.parametrize(
    "side",
    [
        pytest.param("left", marks=pytest.mark.xfail(strict=True, reason=KNEE.format(51.0, 61.2, " At 20.91 kg it was 52.6 and 63.1. New at this mass: the right ankle roll runs 3.91 N.m RMS, 5.08 with the gate's 1.3 against the RS00's 5 rated.") + " Carry, left hand.")),
        pytest.param(
            "right",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Fable R4 R4-AC-7: at 21.75 kg (batch 5's mass), with 0.5 kg in the right hand the left ankle roll "
                "runs 3.88 N.m RMS, 5.04 with the gate's 1.3 against the RS00's 5 rated (right ankle pitch 8.21 N.m "
                "RMS); 3.86, 5.02 and 8.08 at 20.91 kg. The cure is the carry retrain.",
            ),
        ),
    ],
)
def test_walking_with_a_full_hand_in_the_carry_pose_passes_every_joint(gate, side) -> None:  # R1L-1, R4-AC-7
    assert f"CARRY {side} hand" not in gate[1], gate[1]


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="Fable R4 R4-AC-6 and R4-AC-7: the three torque failures above")
def test_the_walking_gate_passes_on_the_shipped_policy(gate) -> None:
    assert gate[0] == 0, gate[1]


def test_torque_is_read_after_every_physics_step_of_walking() -> None:  # R4-AC-6
    loop = walk_eval.standing(DEFAULT_POLICY)
    torques = walk_eval.Torques(loop, LEG_JOINTS)
    loop.run(0.5)
    assert not any(torques.samples.values()), "the stand hold is left out, as before (R3-AC-10)"
    assert walk_eval.begin_walking(loop) is None
    loop.targets.velocity = (0.3, 0.0, 0.0)
    fed_back = []
    for _ in range(100):
        loop.tick()
        fed_back.append(abs(loop.robot.states["left_knee"].torque))
    steps = round(loop.dt / loop.hardware.model.opt.timestep)
    assert steps == 2, "the physics steps twice per control period"
    assert len(torques.samples["left_knee"]) == 100 * steps
    assert torques.peak()["left_knee"] > max(fed_back) + 1.0, "the first step's knee spike falls between two readings"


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

    # A real trip: the walk starts at the walk limit, as the supervisor allows, and uses the allowance up on the way
    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.robot.supervisor.overload[spent] = LIMITS.overload_walk
    tripped = walk_eval.endurance("from the walk limit", loop, [((0.3, 0.0, 0.0), 90.0)])
    assert not tripped.ok and not tripped.refused and tripped.walks == 1
    assert "overload allowance used up" in tripped.tripped and spent in tripped.tripped, tripped
    assert 20.0 < tripped.seconds < 90.0, "the run ends at the trip"
    assert tripped.peak == pytest.approx(LIMITS.overload_trip, abs=0.01)
    assert tripped.rms[spent] > 0.0, "the long runs read each joint's walking RMS torque too"


def test_a_walk_above_the_walk_limit_is_refused_or_stood_out() -> None:
    """R4-AC-1: a fixed schedule ends at the walk the supervisor refuses. The legs gate's run stands until `walk`
    allows it, as docs/build.md section 9 tells a person to, and then walks."""
    over = LIMITS.overload_walk + 0.01

    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.robot.supervisor.overload["right_ankle_pitch"] = over
    refused = walk_eval.endurance("by the clock", loop, [((0.3, 0.0, 0.0), 2.0)])
    assert not refused.ok and refused.refused and refused.walks == 0 and refused.seconds == 0.0
    assert "right_ankle_pitch has used" in refused.tripped and "stand for about" in refused.tripped, refused.tripped

    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.robot.supervisor.overload["right_ankle_pitch"] = over
    waited = walk_eval.endurance("until allowed", loop, [((0.3, 0.0, 0.0), 2.0)], wait=True)
    assert waited.ok and waited.walks == 1, waited.tripped
    assert 5.0 < waited.longest_wait < 60.0, "0.01 of the allowance drains in about 10 s of standing"
    assert waited.seconds == pytest.approx(waited.longest_wait + 2.0, abs=0.1)

    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.robot.supervisor.overload["right_ankle_pitch"] = over
    loop.robot.supervisor.limits = dataclasses.replace(LIMITS, cooling_time=float("inf"))  # nothing drains
    stuck = walk_eval.endurance("never allowed", loop, [((0.3, 0.0, 0.0), 2.0)], wait=True)
    assert stuck.refused and stuck.seconds < 5.0, "a stand that drains nothing is given up on, not waited out"


def test_the_gate_schedule_is_the_laps_then_the_bottle_tries() -> None:
    schedule = walk_eval.gate_schedule()
    walked = [seconds * command[0] for command, seconds in schedule if any(command)]
    assert walked[: walk_eval.LAPS] == pytest.approx([walk_eval.LAP_METRES] * walk_eval.LAPS)
    tries = walked[walk_eval.LAPS :]
    assert len(tries) == 4 * walk_eval.BOTTLE_TRIES and sum(tries) == pytest.approx(6.0 * walk_eval.BOTTLE_TRIES)
    assert all(any(a) != any(b) for (a, _), (b, _) in zip(schedule, schedule[1:], strict=False)), "every walk ends in a stand"


@pytest.mark.slow
def test_the_long_runs_gate_only_the_legs_gate(monkeypatch, capsys) -> None:
    """R4-AC-1: the continuous walk trips by design, so it is printed and gates nothing; a trip in the gate's runs
    fails the command."""
    quick = walk_eval.Result(True, "", (), {j.name: 0.0 for j in LEG_JOINTS}, {j.name: 0.0 for j in LEG_JOINTS})
    monkeypatch.setattr(walk_eval, "run", lambda *a, **k: quick)
    monkeypatch.setattr(walk_eval, "starts", lambda *a, **k: [])
    monkeypatch.setattr(walk_eval, "carry", lambda *a, **k: ([], "skipped"))
    short = walk_eval.endurance("x", walk_eval.standing(DEFAULT_POLICY), [((0.3, 0.0, 0.0), 1.0)])
    trip = dataclasses.replace(short, tripped="tripped by the clock")
    monkeypatch.setattr(walk_eval, "clock_runs", lambda *a, **k: [trip])
    monkeypatch.setattr(walk_eval, "gate_runs", lambda *a, **k: [short])
    assert walk_eval.main(["--long"]) == 0, capsys.readouterr().out
    monkeypatch.setattr(walk_eval, "gate_runs", lambda *a, **k: [trip])
    assert walk_eval.main(["--long"]) == 1
    assert "TRIP after" in capsys.readouterr().out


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
    assert rest == walk_eval.lap_rest(DEFAULT_POLICY, metres=1.0)[0]
    assert 0.0 <= rest < 120.0, rest
    assert result.ok, result.tripped
    assert "thermal model" in result.name
    walked = 3 * 1.0 / walk_eval.LONG_SPEED
    assert result.seconds == pytest.approx(walked + 3 * rest, abs=1.0)
    worst = max(result.allowance, key=result.allowance.get)
    assert result.allowance[worst] < 0.5 * LIMITS.overload_trip, "rests that drain each lap keep the tally flat"
