"""The walking gate is itself tested, so it cannot go red unseen (Fable R3 R3-AC-10)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os

import pytest

from lowlevel.control import RAMP_SECONDS, Behaviour, ControlLoop
from lowlevel.policy import DEFAULT_POLICY
from lowlevel.safety import LIMITS
from spec.robot import LEG_JOINTS
from tests import conftest
from tools import walk_eval
from tools.fetch_vendor import SOURCES as VENDOR_SOURCES

pytestmark = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="no walking policy is shipped")

VENDOR_STEPS_PRESENT = all(
    source.local_path(repo_path).exists()
    for source in VENDOR_SOURCES
    for repo_path, _ in source.files
    if repo_path.lower().endswith((".stp", ".step"))
)
CAD = "cadquery" not in conftest.MISSING and (
    os.environ.get(conftest.REQUIRE_CAD, "") not in ("", "0") or VENDOR_STEPS_PRESENT
)
"""Only the gate's replay of the walking poses through cad.check needs the `cad` extra and the gitignored vendor STEP
models (CARBON-R10-4). Without them (unless TK1_REQUIRE_CAD is set) the replay alone is left out, so the 5 MuJoCo
walking, torque and carry gate tests still run and only test_no_walking_pose_clashes_in_the_cad is skipped."""


@pytest.fixture(scope="module")
def gate(request: pytest.FixtureRequest) -> tuple[int, str]:
    """One run of the whole gate, read by every test below."""
    run_cad = CAD and any(
        item.get_closest_marker("cad") is not None
        for item in request.session.items
        if getattr(item, "path", None) == request.path
    )
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        if not run_cad:
            patch.setattr(walk_eval, "gait_clashes", lambda poses: [])
        code = walk_eval.main(["--stress"])
    return code, printed.getvalue()


@pytest.mark.slow
def test_the_shipped_policy_walks_starts_and_survives_disturbance(gate) -> None:
    code, printed = gate
    assert "MISS" not in printed and "FELL" not in printed, printed
    for side in walk_eval.HANDS:
        assert f"in the {side} hand" in printed, "the gate carries in each hand (R4-AC-7)"


@pytest.mark.cad
@pytest.mark.slow
@pytest.mark.skipif(
    not CAD, reason="needs cadquery and vendor STEP files: uv sync --extra cad && uv run python -m tools.fetch_vendor"
)
def test_no_walking_pose_clashes_in_the_cad(gate) -> None:
    assert " 0 clash(es)" in gate[1] and "CLASH" not in gate[1], gate[1]


@pytest.mark.slow
def test_every_leg_joint_passes_the_torque_gate(gate) -> None:
    assert "TORQUE" not in gate[1], gate[1]


@pytest.mark.slow
@pytest.mark.parametrize("side", walk_eval.HANDS)
def test_walking_with_a_full_hand_in_the_carry_pose_passes_every_joint(gate, side) -> None:  # R1L-1, R4-AC-7
    assert f"CARRY {side} hand" not in gate[1], gate[1]


@pytest.mark.slow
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
        fed_back.append(loop.robot.states["left_knee"].torque)
    steps = round(loop.dt / loop.hardware.model.opt.timestep)
    assert steps == 2, "the physics steps twice per control period"
    first, second = torques.samples["left_knee"][0::2], torques.samples["left_knee"][1::2]
    assert len(first) == len(second) == 100
    # The loop reads the torque of each period's second step. The first, where a new target acts, is never fed back:
    # the old policy's 51.9 N·m knee spike sat there. The retrained one has no spike, so the steps are compared.
    assert fed_back[1:] == pytest.approx(second[:-1], abs=0.01)
    assert max(abs(a - b) for a, b in zip(first, second, strict=True)) > 1.0, "the feedback misses the first step"


def test_a_segment_after_a_stand_walks_again() -> None:
    """R3-AC-10: the loop takes the stand hold a second into a zero command; the gate must ask to walk again."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    assert walk_eval.begin_walking(loop) is None
    loop.run(2.0)  # zero command: the loop settles into the stand hold
    assert loop.behaviour == Behaviour.STAND
    assert walk_eval.begin_walking(loop) is None, "it must wait out the stand ramp, then walk"
    assert loop.behaviour == Behaviour.WALK


def _overloaded() -> ControlLoop:
    """A standing robot with 8 kg more torso, so a walk works a joint above its standstill rating. At the robot's own
    mass the shipped policy uses no allowance in 600 s of walking, and these tests are of the tally and the trip."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    loop.hardware.model.body_mass[loop.hardware.model.body("base").id] += 8.0
    return loop


def test_the_long_run_reads_the_overload_tally_and_fails_on_a_trip() -> None:
    """R3-AC-1: the long-run mode ends at the supervisor's trip, names it, and gives each joint's allowance slope."""
    loop = _overloaded()
    resting = walk_eval.endurance("short", loop, [((0.3, 0.0, 0.0), 4.0), ((0.0, 0.0, 0.0), 3.0)])
    assert resting.ok and resting.seconds == pytest.approx(7.0, abs=0.01)
    assert loop.behaviour == Behaviour.STAND, "a zero-command phase is a rest in the stand hold"
    assert set(resting.allowance) == {j.name for j in LEG_JOINTS}
    assert all(resting.slope(name) >= 0.0 for name in resting.allowance)
    spent = max(resting.allowance, key=resting.allowance.get)
    assert resting.allowance[spent] > 0.0, "walking at 0.3 m/s with 8 kg on the torso uses some joint's allowance"
    assert resting.seconds_to_trip(spent) == pytest.approx(LIMITS.overload_trip / resting.slope(spent))

    # A real trip: the walk starts at the walk limit, as the supervisor allows, and uses the allowance up on the way
    loop = _overloaded()
    loop.robot.supervisor.overload[spent] = LIMITS.overload_walk
    tripped = walk_eval.endurance("from the walk limit", loop, [((0.3, 0.0, 0.0), 180.0)])
    assert not tripped.ok and not tripped.refused and tripped.walks == 1
    assert "overload allowance used up" in tripped.tripped and spent in tripped.tripped, tripped
    assert 20.0 < tripped.seconds < 180.0, "the run ends at the trip"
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
    walked = [seconds * command[0] for command, seconds, *_ in schedule if any(command)]
    assert walked[: walk_eval.LAPS] == pytest.approx([walk_eval.LAP_METRES] * walk_eval.LAPS)
    tries = walked[walk_eval.LAPS :]
    assert len(tries) == 4 * walk_eval.BOTTLE_TRIES and sum(tries) == pytest.approx(6.0 * walk_eval.BOTTLE_TRIES)
    assert all(not any(b[0]) for a, b in zip(schedule, schedule[1:], strict=False) if any(a[0])), "every walk ends in a stand"
    assert not any(schedule[-1][0])


def test_the_bottle_tries_walk_back_with_the_bottle_in_each_hand_in_turn() -> None:
    """The gate's tries walked back empty-handed until the retrain at 21.75 kg passed `carry`. pick takes the hand on
    the bottle's side, so both hands carry."""
    schedule = walk_eval.gate_schedule()
    laps, tries = schedule[: 2 * walk_eval.LAPS], schedule[2 * walk_eval.LAPS :]
    assert all(len(phase) == 2 for phase in laps), "the laps carry nothing"
    assert sum(seconds for _, seconds, *_ in tries) == pytest.approx(
        walk_eval.BOTTLE_TRIES * (6.0 / walk_eval.LONG_SPEED + 50.0)
    ), "a try still stands 5 s at each look and 20 s at the pick and at the hand-over"
    each = len(tries) // walk_eval.BOTTLE_TRIES
    hands = []
    for number in range(walk_eval.BOTTLE_TRIES):
        one = tries[number * each : (number + 1) * each]
        carried = [phase for phase in one if len(phase) == 3]
        assert len({hand for *_, hand in carried}) == 1, "one hand holds the bottle through a try"
        hands.append(carried[0][2])
        first = one.index(carried[0])
        assert one[first : first + len(carried)] == carried, "it is picked once and handed over once"
        assert sum(seconds * command[0] for command, seconds, _ in carried) == pytest.approx(3.0), "the walk back"
        assert sum(seconds * command[0] for command, seconds, *_ in one[:first]) == pytest.approx(3.0), "the walk out"
        # The bottle comes into the hand and leaves it in the stand hold, never mid-stride
        assert not any(carried[0][0]) and carried[0][1] >= LIMITS.still_timeout
        assert not any(carried[-1][0]) and carried[-1][1] >= LIMITS.still_timeout
        assert not any(one[first - 1][0]) and len(one[-1]) == 2
    assert hands == ["left", "right"] * (walk_eval.BOTTLE_TRIES // 2)


def test_a_phase_that_names_a_hand_is_walked_with_the_bottle_in_it() -> None:
    """endurance loads the hand as `carry` does: the mass, the carry pose and the feed-forward. Then it empties it."""
    from skills.robot import carry_pose

    loop = walk_eval.standing(DEFAULT_POLICY)
    model = loop.hardware.model
    hands = {side: model.body(f"{side}_hand").id for side in walk_eval.HANDS}
    empty = {side: float(model.body_mass[body]) for side, body in hands.items()}
    hanging = {name: loop.robot.states[name].position for side in walk_eval.HANDS for name in carry_pose(side)}
    walk, stand = (walk_eval.LONG_SPEED, 0.0, 0.0), (0.0, 0.0, 0.0)
    for side, other in (("right", "left"), ("left", "right")):
        held = walk_eval.endurance("carrying", loop, [(stand, 4.0, side), (walk, 2.0, side), (stand, 4.0, side)])
        assert held.ok and held.walks == 1, held.tripped
        assert model.body_mass[hands[side]] == pytest.approx(empty[side] + walk_eval.CARRY_KG)
        assert model.body_mass[hands[other]] == pytest.approx(empty[other]), "the hand before it was emptied"
        assert loop.targets.payload[side] == walk_eval.CARRY_KG and not loop.targets.payload.get(other)
        for name, angle in carry_pose(side).items():
            assert loop.robot.states[name].position == pytest.approx(angle, abs=0.05), name
    done = walk_eval.endurance("handed over", loop, [(stand, 4.0)])
    assert done.ok
    assert [model.body_mass[body] for body in hands.values()] == pytest.approx(list(empty.values()))
    assert not any(loop.targets.payload.values())
    for name, angle in hanging.items():
        assert loop.robot.states[name].position == pytest.approx(angle, abs=0.05), name


@pytest.mark.slow
def test_the_shipped_policy_brings_the_bottle_back_in_either_hand() -> None:
    """Two of the gate's tries, one a hand, through the shipped supervisor. `--long` runs all ten after the laps."""
    result = walk_eval.endurance(
        "two tries", walk_eval.standing(DEFAULT_POLICY), walk_eval.gate_schedule(laps=0, tries=2), wait=True
    )
    assert result.ok and result.walks == 8, result.tripped
    assert result.peak < LIMITS.overload_walk, "no walk back is refused for the allowance"


@pytest.mark.slow
def test_the_long_runs_gate_only_the_legs_gate(monkeypatch, capsys) -> None:
    """R4-AC-1: the continuous walk trips by design, so it is printed and gates nothing; a trip in the gate's runs
    fails the command."""
    quick = walk_eval.Result(True, "", (), {j.name: 0.0 for j in LEG_JOINTS}, {j.name: 0.0 for j in LEG_JOINTS})
    monkeypatch.setattr(walk_eval, "run", lambda *a, **k: quick)
    monkeypatch.setattr(walk_eval, "starts", lambda *a, **k: [])
    monkeypatch.setattr(walk_eval, "carry", lambda *a, **k: ([], "skipped"))
    monkeypatch.setattr(walk_eval, "gait_clashes", lambda poses: [])  # no poses to replay, and no CadQuery needed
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
    # A rest shorter than a stand takes is stretched to one: the next walk waits out the settle and the stand ramp
    longest = max(rest, LIMITS.still_timeout + RAMP_SECONDS)
    assert walked + 3 * rest - 1.0 <= result.seconds <= walked + 3 * longest + 1.0
    worst = max(result.allowance, key=result.allowance.get)
    assert result.allowance[worst] < 0.5 * LIMITS.overload_trip, "rests that drain each lap keep the tally flat"


def test_walk_eval_fails_closed_on_nan_and_rejects_short_seconds(monkeypatch, capsys) -> None:
    """CARBON-R2-4: Segment.ok, Start.ok, Result.torque_failures, and carry() must fail closed on non-finite values,
    Odometer.velocity() must guard duration <= 0 without RuntimeWarning, and short/invalid --seconds must be rejected."""
    import math
    import warnings

    from sim.world import SimRobot

    # 1. Segment.ok rejects NaN and +/-Inf achieved speeds (both commanded != 0 and stand == 0)
    assert not walk_eval.Segment("stand", (0.0, 0.0, 0.0), (math.nan, 0.0, 0.0)).ok
    assert not walk_eval.Segment("forward", (0.3, 0.0, 0.0), (math.nan, 0.0, 0.0)).ok
    assert not walk_eval.Segment("forward", (0.3, 0.0, 0.0), (math.inf, 0.0, 0.0)).ok
    assert not walk_eval.Segment("forward", (0.3, 0.0, 0.0), (-math.inf, 0.0, 0.0)).ok
    assert not walk_eval.Segment("stand", (0.0, 0.0, 0.0), (0.0, math.nan, 0.0)).ok

    # 2. Start.ok rejects NaN and +Inf achieved speed
    assert not walk_eval.Start((0.2, 0.0, 0.0), math.nan, "").ok
    assert not walk_eval.Start((0.2, 0.0, 0.0), math.inf, "").ok

    # 3. Result.torque_failures fails closed on NaN / Inf RMS or peak
    base_rms = {j.name: 1.0 for j in LEG_JOINTS}
    base_peak = {j.name: 2.0 for j in LEG_JOINTS}
    nan_rms = walk_eval.Result(True, "", (), {**base_rms, "left_knee": math.nan}, base_peak)
    assert any("left_knee" in f and "RMS" in f for f in nan_rms.torque_failures), nan_rms.torque_failures
    nan_peak = walk_eval.Result(True, "", (), base_rms, {**base_peak, "right_hip_pitch": math.nan})
    assert any("right_hip_pitch" in f and "peak" in f for f in nan_peak.torque_failures), nan_peak.torque_failures
    inf_rms = walk_eval.Result(True, "", (), {**base_rms, "left_ankle_pitch": math.inf}, base_peak)
    assert any("left_ankle_pitch" in f for f in inf_rms.torque_failures), inf_rms.torque_failures

    # 4. Odometer.velocity() with zero duration returns NaN cleanly without RuntimeWarning
    sim = SimRobot()
    try:
        odometer = walk_eval.Odometer(sim)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vel = odometer.velocity()
        assert all(math.isnan(v) for v in vel)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        sim.close()

    # 5. Short / non-positive / non-finite seconds rejected cleanly by run(), carry(), and main()
    for bad in (0.0, 0.05, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.run(DEFAULT_POLICY, bad)
    for bad in (0.0, 0.001, -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.carry(DEFAULT_POLICY, seconds=bad)

    assert walk_eval.main(["--seconds", "0.0"]) == 2
    assert walk_eval.main(["--seconds", "0.05"]) == 2
    assert walk_eval.main(["--seconds", "nan"]) == 2
    capsys.readouterr()

    # 6. carry() fails closed if recorded torques contain NaN
    monkeypatch.setattr(
        walk_eval.Torques,
        "rms",
        lambda self: {name: (math.nan if name == "left_knee" else 0.0) for name in self.samples},
    )
    monkeypatch.setattr(walk_eval.Torques, "peak", lambda self: {name: 0.0 for name in self.samples})
    failures, _summary = walk_eval.carry(DEFAULT_POLICY, seconds=0.1, side="left")
    assert any("left_knee" in f for f in failures), failures


def test_walk_eval_stress_validates_seconds_and_stalls_and_main_validates_rest(monkeypatch, capsys) -> None:
    """CARBON-R3-4: stress() must reject seconds < 1.0 or non-finite, fail closed on stalled < 2.0 s runs, and
    main()/lap_schedule() must reject negative or non-finite --rest."""
    import math

    import numpy as np

    # 1. stress() rejects non-positive, short (< 1.0 s), and non-finite seconds
    for bad in (0.0, -1.0, 0.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.stress(DEFAULT_POLICY, walk_eval.Stress("bad"), seconds=bad)

    # 2. stress() fails closed on a stalled short (< 2.0 s) run instead of returning (True, 'walked 0.0 m...')
    with monkeypatch.context() as patch:
        patch.setattr(walk_eval.SimRobot, "base_position", lambda self: np.array([0.0, 0.0, 0.5]))
        ok, detail = walk_eval.stress(DEFAULT_POLICY, walk_eval.Stress("stalled"), seconds=1.5)
        assert not ok and "stalled" in detail.lower(), (ok, detail)

    # 3. lap_schedule() and main() reject negative and non-finite --rest with exit code 2
    for bad_rest in (-5.0, -0.01, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="rest"):
            walk_eval.lap_schedule(bad_rest)

    for raw in ("nan", "inf", "-inf", "-5"):
        assert walk_eval.main(["--long", f"--rest={raw}"]) == 2, raw
    assert walk_eval.main(["--long", "--rest", "-5"]) == 2
    capsys.readouterr()


def test_walk_eval_thermal_rest_and_endurance_fail_closed_on_non_finite(capsys) -> None:
    """NEON-R4-2 & CARBON-R4-4: thermal_rest(), Endurance.ok/slope/seconds_to_trip, endurance() peak,
    and report_endurance() must fail closed on NaN/+Inf/-Inf instead of reporting 0 s rest, ok=True,
    or 'trips after: never'."""
    import math

    ankle = next(j for j in LEG_JOINTS if j.name == "right_ankle_pitch")
    non_finite = (math.nan, math.inf, -math.inf)

    # 1. thermal_rest() returns inf on non-finite gained allowance or non-finite torque
    for bad in non_finite:
        assert math.isinf(walk_eval.thermal_rest({ankle.name: bad}, {})), bad
        assert math.isinf(walk_eval.thermal_rest({ankle.name: 0.1}, {ankle.name: bad})), bad
        assert math.isinf(walk_eval.thermal_rest({ankle.name: 0.0}, {ankle.name: bad})), bad
    # Finite net cooling (used <= 0) still needs 0 s rest
    assert walk_eval.thermal_rest({ankle.name: -0.01}, {ankle.name: 0.0}) == 0.0

    # 2. Endurance.ok, slope(), seconds_to_trip(), and report_endurance() fail closed on NaN/Inf
    finite_map = {j.name: 0.0 for j in LEG_JOINTS}
    for bad in non_finite:
        e_allow = walk_eval.Endurance(
            "bad-allow",
            10.0,
            "",
            {**finite_map, "left_knee": bad},
            rms=finite_map,
        )
        assert not e_allow.ok, bad
        assert math.isnan(e_allow.slope("left_knee")), bad
        assert math.isnan(e_allow.seconds_to_trip("left_knee")), bad
        walk_eval.report_endurance(e_allow)
        out = capsys.readouterr().out
        assert "ok, " not in out, out
        knee_line = next(line for line in out.splitlines() if "left_knee" in line)
        assert "never" not in knee_line, knee_line

        e_rms = walk_eval.Endurance(
            "bad-rms",
            10.0,
            "",
            finite_map,
            rms={**finite_map, "left_knee": bad},
        )
        assert not e_rms.ok, bad

        e_secs = walk_eval.Endurance("bad-secs", bad, "", finite_map, rms=finite_map)
        assert not e_secs.ok and math.isnan(e_secs.slope("left_knee")) and math.isnan(e_secs.seconds_to_trip("left_knee"))

        e_peak = walk_eval.Endurance("bad-peak", 10.0, "", finite_map, peak=bad, rms=finite_map)
        assert not e_peak.ok, bad

        e_wait = walk_eval.Endurance("bad-wait", 10.0, "", finite_map, longest_wait=bad, rms=finite_map)
        assert not e_wait.ok, bad

        e_hot = walk_eval.Endurance("bad-hot", 10.0, "", finite_map, hottest=("left_knee", bad), rms=finite_map)
        assert not e_hot.ok, bad

    # 3. endurance() must propagate NaN into result.peak (not let max(0.0, nan) drop it) and fail result.ok
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop.robot.supervisor.overload["left_knee"] = math.nan
        res = walk_eval.endurance("nan-overload", loop, [((0.0, 0.0, 0.0), 0.1)])
        assert not res.ok, res
        assert math.isnan(res.peak), res.peak
    finally:
        loop.hardware.close()

    # 4. OPUS-R5-2: direct _hottest() call must detect a non-first NaN joint temperature (not let max() hide it)
    from types import SimpleNamespace

    stub_joints = [SimpleNamespace(name="left_hip_yaw"), SimpleNamespace(name="left_knee"), SimpleNamespace(name="left_ankle_pitch")]
    stub_loop = SimpleNamespace(
        body=SimpleNamespace(joints=stub_joints),
        robot=SimpleNamespace(
            states={
                "left_hip_yaw": SimpleNamespace(temperature=35.0),
                "left_knee": SimpleNamespace(temperature=math.nan),
                "left_ankle_pitch": SimpleNamespace(temperature=40.0),
            }
        ),
    )
    hot = walk_eval._hottest(stub_loop)  # type: ignore[arg-type]
    assert hot[0] == "left_knee" and math.isnan(hot[1]), hot
    assert not walk_eval.Endurance("hot-nan", 10.0, "", finite_map, hottest=hot, rms=finite_map).ok


def test_walk_eval_r5_overflow_nan_wait_standing_trip_and_negative_seconds(monkeypatch) -> None:
    """NEON-R5-3 & CARBON-R5-4:
    1. thermal_rest() returns inf without OverflowError on huge finite torque (1e200 / -1e200).
    2. begin_walking(wait=True) breaks cleanly instead of looping infinitely on persistent NaN overload.
    3. standing_torque() and lap_rest() fail closed (nan torque / inf rest) when supervisor trips during settle.
    4. Endurance.slope() / seconds_to_trip() return nan on negative seconds, zero seconds with non-zero usage, or
       overflow, and Endurance.ok rejects refused=True or missing leg joints in allowance."""
    import math

    # 1. thermal_rest() does not raise OverflowError on huge finite torque
    for huge in (1e200, -1e200):
        assert math.isinf(walk_eval.thermal_rest({"right_ankle_pitch": 0.1}, {"right_ankle_pitch": huge})), huge

    # 2. begin_walking(wait=True) breaks cleanly on persistent NaN overload (first joint and later joint)
    for joint_name in ("left_hip_yaw", "right_ankle_pitch"):
        loop = walk_eval.standing(DEFAULT_POLICY)
        try:
            loop.robot.supervisor.overload[joint_name] = math.nan
            orig_run, calls = loop.run, [0]

            def guarded_run(s, orig=orig_run, c=calls, lp=loop, jn=joint_name):
                c[0] += 1
                if c[0] > 2:
                    raise RuntimeError("infinite loop in begin_walking on persistent NaN overload")
                orig(s)
                lp.robot.supervisor.overload[jn] = math.nan

            loop.run = guarded_run
            refused = walk_eval.begin_walking(loop, wait=True)
            assert refused is not None, joint_name
            assert calls[0] <= 2, (joint_name, calls[0])
        finally:
            loop.hardware.close()

    # 3. standing_torque() fails closed on tripped supervisor so thermal_rest() returns inf (not finite 61 s)
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop.hardware.estop = True
        st = walk_eval.standing_torque(loop, seconds=0.2)
        assert all(math.isnan(v) for v in st.values()), st
        assert math.isinf(walk_eval.thermal_rest({"right_ankle_pitch": 0.1}, st))
    finally:
        loop.hardware.close()

    # 4. lap_rest() fails closed (inf rest + tripped lap) if supervisor trips during walk-to-stand settle
    orig_standing_torque = walk_eval.standing_torque

    def tripped_standing_torque(lp, seconds: float = 2.0):
        lp.hardware.estop = True
        return orig_standing_torque(lp, seconds=0.2)

    with monkeypatch.context() as patch:
        patch.setattr(walk_eval, "standing_torque", tripped_standing_torque)
        rest, lap = walk_eval.lap_rest(DEFAULT_POLICY, metres=0.5)
    assert math.isinf(rest) and not lap.ok and lap.tripped, (rest, lap)

    # 5. Endurance.slope() / seconds_to_trip() / ok fail closed on negative seconds, 0s with nonzero used, overflow,
    #    refused=True, and incomplete allowance
    finite_map = {j.name: 0.5 for j in LEG_JOINTS}
    e_neg = walk_eval.Endurance("neg", -5.0, "", finite_map, rms=finite_map)
    assert not e_neg.ok
    assert math.isnan(e_neg.slope("left_knee"))
    assert math.isnan(e_neg.seconds_to_trip("left_knee"))

    e_zero_used = walk_eval.Endurance("zero-used", 0.0, "", finite_map, rms=finite_map)
    assert math.isnan(e_zero_used.slope("left_knee"))
    assert math.isnan(e_zero_used.seconds_to_trip("left_knee"))

    zero_map = {j.name: 0.0 for j in LEG_JOINTS}
    e_zero_clean = walk_eval.Endurance("zero-clean", 0.0, "", zero_map, rms=zero_map)
    assert e_zero_clean.ok
    assert e_zero_clean.slope("left_knee") == 0.0
    assert math.isinf(e_zero_clean.seconds_to_trip("left_knee"))

    e_overflow = walk_eval.Endurance("overflow", 1e-308, "", {**zero_map, "left_knee": 1e308}, rms=zero_map)
    assert math.isnan(e_overflow.slope("left_knee"))
    assert math.isnan(e_overflow.seconds_to_trip("left_knee"))

    e_refused = walk_eval.Endurance("refused", 10.0, "", zero_map, refused=True, rms=zero_map)
    assert not e_refused.ok

    e_empty = walk_eval.Endurance("empty", 10.0, "", {}, rms=zero_map)
    assert not e_empty.ok


def test_walk_eval_r6_fails_closed_on_late_sim_divergence(monkeypatch) -> None:
    """NEON-R6-3 & CARBON-R6-3: standing_torque sampling loop, carry, run, starts, stress, lap_rest, standing, and
    endurance must fail closed immediately on sim.diverged even within the 50 ms Supervisor timeout window."""
    import math

    from sim.world import SimRobot

    orig_step = SimRobot.step

    def inject_at(trigger_time: float):
        def stepped(self):
            if self.now() >= trigger_time and not self.diverged:
                self.data.qvel[0] = 1e12
            orig_step(self)

        return stepped

    # 1. standing_torque sampling loop: divergence on sampling tick 1 (< 50 ms window) returns all-NaN torques
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        trigger = loop.hardware.now() + RAMP_SECONDS + 0.008
        with monkeypatch.context() as patch:
            patch.setattr(SimRobot, "step", inject_at(trigger))
            st = walk_eval.standing_torque(loop, seconds=0.04)
        assert loop.hardware.diverged is True
        assert all(math.isnan(v) for v in st.values()), st
        assert math.isinf(walk_eval.thermal_rest({"right_ankle_pitch": 0.1}, st))
    finally:
        loop.hardware.close()

    # 2. carry: divergence within the final 20 ms of a short walk fails closed
    with monkeypatch.context() as patch:
        patch.setattr(SimRobot, "step", inject_at(4.020))
        failures, _summary = walk_eval.carry(DEFAULT_POLICY, seconds=0.04, side="left")
    assert failures and any("simulation diverged" in f for f in failures), failures

    # 3. run: divergence in the final 20 ms of a 1.0 s run fails closed (survived=False)
    with monkeypatch.context() as patch:
        patch.setattr(SimRobot, "step", inject_at(3.985))
        res = walk_eval.run(DEFAULT_POLICY, seconds=1.0)
    assert not res.survived and "simulation diverged" in res.fault, res

    # 4. starts: divergence in the final 20 ms of the 4.0 s odometer window fails closed
    with monkeypatch.context() as patch:
        patch.setattr(walk_eval, "START_GRID", (walk_eval.START_GRID[0],))
        patch.setattr(SimRobot, "step", inject_at(8.485))
        started = walk_eval.starts(DEFAULT_POLICY)
    assert len(started) == 1 and not started[0].ok and "simulation diverged" in started[0].fell, started

    # 5. stress: divergence in the final 20 ms of a 1.0 s run fails closed
    with monkeypatch.context() as patch:
        patch.setattr(SimRobot, "step", inject_at(3.985))
        ok, detail = walk_eval.stress(DEFAULT_POLICY, walk_eval.Stress("late-div"), seconds=1.0)
    assert not ok and "simulation diverged" in detail, (ok, detail)

    # 6. lap_rest: divergence during standing_torque sampling fails closed with inf rest and tripped lap
    orig_st = walk_eval.standing_torque

    def diverged_st(lp, seconds: float = 2.0):
        def stepped_in_sample(self):
            if lp.behaviour == Behaviour.STAND and self.now() >= lp._ramp_start + RAMP_SECONDS + 0.008 and not self.diverged:
                self.data.qvel[0] = 1e12
            orig_step(self)

        with monkeypatch.context() as p:
            p.setattr(SimRobot, "step", stepped_in_sample)
            return orig_st(lp, seconds=0.04)

    with monkeypatch.context() as patch:
        patch.setattr(walk_eval, "standing_torque", diverged_st)
        rest, lap = walk_eval.lap_rest(DEFAULT_POLICY, metres=0.5)
    assert math.isinf(rest) and not lap.ok and "simulation diverged" in lap.tripped, (rest, lap)

    # 7. standing: divergence in the final 20 ms of stand settle raises RuntimeError
    with monkeypatch.context() as patch:
        patch.setattr(SimRobot, "step", inject_at(2.985))
        with pytest.raises(RuntimeError, match="simulation diverged"):
            walk_eval.standing(DEFAULT_POLICY)

    # 8. endurance: pre-existing divergence fails closed even on a 0 s phase or empty schedule
    loop2 = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop2.hardware.data.qvel[0] = 1e12
        loop2.hardware.step()
        assert loop2.hardware.diverged is True
        e_empty_div = walk_eval.endurance("pre-div-empty", loop2, [])
        assert not e_empty_div.ok and "simulation diverged" in e_empty_div.tripped, e_empty_div
        e_zero_div = walk_eval.endurance("pre-div-zero", loop2, [((0.3, 0.0, 0.0), 0.0)])
        assert not e_zero_div.ok and not e_zero_div.refused and "simulation diverged" in e_zero_div.tripped, e_zero_div
    finally:
        loop2.hardware.close()


def test_walk_eval_opus_r6_2_endurance_and_standing_torque_report_simulation_diverged() -> None:
    """OPUS-R6-2: walk_eval.endurance() must immediately report tripped == 'simulation diverged' (not 'no IMU data')
    on physics divergence, and standing_torque() must exit immediately without advancing the full 2 s ramp."""
    import math

    # 1. Opus R6 P11 recipe: NaN qvel before endurance() reports exact 'simulation diverged' immediately
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop.run(0.5)
        loop.hardware.data.qvel[:] = math.nan
        res = walk_eval.endurance("diverge-p11", loop, [((0.0, 0.0, 0.0), 1.0)])
        assert not res.ok and res.tripped == "simulation diverged", res
        assert res.seconds <= 0.02, res.seconds

        # 2. Pre-diverged standing_torque() exits immediately with 0.0 s clock advance and all-NaN torques
        t0 = loop.hardware.now()
        st = walk_eval.standing_torque(loop, seconds=0.2)
        assert all(math.isnan(v) for v in st.values()), st
        assert loop.hardware.now() == t0, (loop.hardware.now(), t0)
    finally:
        loop.hardware.close()

    # 3. Direct pre-tick divergence (sim.diverged=True while supervisor is still RUNNING):
    #    both endurance() and standing_torque() must fail closed with 0.0 s elapsed (kills dropping _diverged checks)
    loop_pre = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop_pre.run(0.5)
        loop_pre.hardware.data.qvel[:] = math.nan
        loop_pre.hardware.step()
        assert loop_pre.hardware.diverged is True
        t_pre = loop_pre.hardware.now()
        st_pre = walk_eval.standing_torque(loop_pre, seconds=0.2)
        assert all(math.isnan(v) for v in st_pre.values()), st_pre
        assert loop_pre.hardware.now() == t_pre, (loop_pre.hardware.now(), t_pre)
        res_pre = walk_eval.endurance("pre-tick-div", loop_pre, [((0.0, 0.0, 0.0), 1.0)])
        assert not res_pre.ok and res_pre.tripped == "simulation diverged", res_pre
        assert res_pre.seconds == 0.0, res_pre.seconds
    finally:
        loop_pre.hardware.close()

    # 4. Fresh NaN qvel right before standing_torque() exits on the first ramp tick (not after the full 2 s ramp)
    loop2 = walk_eval.standing(DEFAULT_POLICY)
    try:
        loop2.run(0.5)
        t_start = loop2.hardware.now()
        loop2.hardware.data.qvel[:] = math.nan
        st2 = walk_eval.standing_torque(loop2, seconds=0.2)
        assert all(math.isnan(v) for v in st2.values()), st2
        assert loop2.hardware.diverged is True
        assert loop2.hardware.now() - t_start <= 0.02, loop2.hardware.now() - t_start
    finally:
        loop2.hardware.close()


def test_walk_eval_opus_r9_3_bounds_huge_seconds_rest_and_guards_clock_runs_standing(monkeypatch, capsys) -> None:
    """OPUS-R9-3: --seconds and --rest enforce finite upper bounds (preventing OverflowError/hang with exit 2 and no
    simulation, and ValueError for library callers), and standing() failures in clock_runs/gate_runs return a tripped
    Endurance so the legs gate and verdict still print."""
    import math
    from types import SimpleNamespace

    # 1. CLI rejects huge --seconds / --rest with exit code 2 without starting any simulation
    def must_not_run(*_a, **_k):
        raise AssertionError("simulation must not start for out-of-range CLI arguments")

    with monkeypatch.context() as patch:
        patch.setattr(walk_eval, "run", must_not_run)
        patch.setattr(walk_eval, "clock_runs", must_not_run)
        patch.setattr(walk_eval, "gate_runs", must_not_run)
        assert walk_eval.main(["--seconds", "1e308"]) == 2
        assert walk_eval.main(["--seconds", "1e9"]) == 2
        assert walk_eval.main(["--rest", "1e308", "--long"]) == 2
        assert walk_eval.main(["--rest", "1e9", "--long"]) == 2
    err = capsys.readouterr().err
    assert "--seconds" in err and "--rest" in err

    # 2. Library entry points reject huge finite durations with ValueError (never OverflowError)
    dummy_loop = SimpleNamespace(
        hardware=SimpleNamespace(diverged=False, now=lambda: 0.0),
        robot=SimpleNamespace(supervisor=SimpleNamespace(mode=None, overload={})),
    )
    for huge in (1e308, 1e9, walk_eval.MAX_SECONDS + 1.0):
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.run(DEFAULT_POLICY, huge)
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.stress(DEFAULT_POLICY, walk_eval.Stress("huge"), seconds=huge)
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.carry(DEFAULT_POLICY, seconds=huge)
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.standing_torque(dummy_loop, seconds=huge)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="seconds"):
            walk_eval.endurance("huge", dummy_loop, [((0.0, 0.0, 0.0), huge)])  # type: ignore[arg-type]
    for huge_rest in (1e308, 1e9, walk_eval.MAX_REST + 1.0):
        with pytest.raises(ValueError, match="rest"):
            walk_eval.lap_schedule(huge_rest)
        with pytest.raises(ValueError, match="rest"):
            walk_eval.clock_runs(DEFAULT_POLICY, rest=huge_rest)

    # 3. standing() raising RuntimeError during the first clock_run does not abort before legs gate & verdict print
    quick = walk_eval.Result(
        True, "", (), {j.name: 0.0 for j in LEG_JOINTS}, {j.name: 0.0 for j in LEG_JOINTS}
    )
    ok_endurance = walk_eval.Endurance(
        "ok",
        1.0,
        "",
        {j.name: 0.0 for j in LEG_JOINTS},
        rms={j.name: 0.0 for j in LEG_JOINTS},
    )
    fail_endurance = dataclasses.replace(ok_endurance, name="legs gate fail", tripped="tripped in gate")

    calls = [0]

    def stand_first_raises(_policy_path):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("the simulated robot diverged while standing: simulation diverged")
        return SimpleNamespace(hardware=SimpleNamespace(close=lambda: None))

    with monkeypatch.context() as patch:
        patch.setattr(walk_eval, "run", lambda *a, **k: quick)
        patch.setattr(walk_eval, "starts", lambda *a, **k: [])
        patch.setattr(walk_eval, "carry", lambda *a, **k: ([], "skipped"))
        patch.setattr(walk_eval, "gait_clashes", lambda poses: [])
        patch.setattr(walk_eval, "standing", stand_first_raises)
        patch.setattr(walk_eval, "endurance", lambda name, *_a, **_k: dataclasses.replace(ok_endurance, name=name))
        patch.setattr(walk_eval, "gate_runs", lambda _p: [fail_endurance])
        code = walk_eval.main(["--long"])
    out = capsys.readouterr().out
    assert code == 1, out
    assert "simulation diverged" in out, out
    assert "the legs gate (any trip or refusal fails):" in out, out
    assert "legs gate fail" in out and "NOT passing" in out, out

    # 4. clock_runs() directly returns a tripped Endurance for failed standing() and report_endurance handles it cleanly
    with monkeypatch.context() as patch:
        patch.setattr(
            walk_eval,
            "standing",
            lambda _p: (_ for _ in ()).throw(RuntimeError("stand exploded")),
        )
        results = walk_eval.clock_runs(DEFAULT_POLICY, rest=10.0)
        assert len(results) == 3
        for item in results:
            assert not item.ok and item.tripped == "stand exploded", item
            walk_eval.report_endurance(item)
        # gate_runs() also fails closed cleanly without uncaught traceback when standing() raises
        gate_results = walk_eval.gate_runs(DEFAULT_POLICY)
        assert len(gate_results) == 2
        for item in gate_results:
            assert not item.ok and item.tripped == "stand exploded", item
            assert math.isnan(item.peak)
            walk_eval.report_endurance(item)
    capsys.readouterr()
