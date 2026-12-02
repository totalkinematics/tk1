"""First motion of a joint that is in the robot (Fable R3 R3-AC-2).

`sysid.bench` talks to actuators without the supervisor. On X01 the output is free and nothing can be hit. In the robot
the same chirp drove seven of eleven joints out of their range, so a joint there gets `nudge`, and `sweep` refuses a
joint whose range cannot take it. These run the tool's own profiles on the simulated robot hanging with its base
pinned, every other joint limp, as at C7 and C9.
"""

from __future__ import annotations

import pytest

from lowlevel.safety import FIRST_MOTION, LIMITS
from sim.world import SimRobot
from spec.robot import JOINT_BY_CODE, JOINTS
from sysid import bench

SWEEP_REFUSED = {"hip_yaw", "hip_roll", "knee", "shoulder_roll", "elbow"}
"""Joints whose range ends inside the +/-0.3 rad the sweep commands (the five the review names)."""


def hanging() -> SimRobot:
    """The robot with its base pinned in the air and every joint limp, settled."""
    sim = SimRobot(floating=False)
    sim.sleep_until(sim.now() + 2.0)
    return sim


def drive(sim: SimRobot, joint, action: str, seconds: float):
    guard, wanted = bench.guarded_profile(action, joint, seconds)
    return guard, bench.run_guarded(sim.buses[joint.can_bus], guard, wanted, seconds, sim.now, sim.sleep_until)


@pytest.mark.slow
@pytest.mark.parametrize("joint", JOINTS, ids=lambda j: j.code)
def test_nudge_stays_in_range_under_the_standstill_torque_and_the_speed_limit(joint) -> None:
    sim = hanging()
    start = sim.joint_angle(joint.name)
    guard, (rows, stopped) = drive(sim, joint, "nudge", 1.0 / FIRST_MOTION.frequency)
    assert stopped is None, stopped
    assert len(rows) > 2000
    angles, speeds, torques = ([row[i] for row in rows] for i in (2, 3, 4))
    assert joint.lower <= min(angles) and max(angles) <= joint.upper, (min(angles), max(angles))
    assert max(abs(v) for v in speeds) < FIRST_MOTION.max_speed
    assert max(abs(t) for t in torques) <= joint.actuator.stall_torque + 0.05, "measured torque over the standstill rating"
    assert max(abs(row[1]) for row in rows) <= joint.actuator.stall_torque + 1e-6, "torque asked for"
    moved = max(angles) - min(angles)
    assert moved > 0.5 * FIRST_MOTION.amplitude, f"the joint barely moved: {moved:.3f} rad"
    assert max(abs(a - start) for a in angles) < FIRST_MOTION.amplitude + 0.12
    assert sim.actuators[joint.name].mode.name == "RESET", "the actuator is stopped when the profile ends"


@pytest.mark.parametrize("joint", JOINTS, ids=lambda j: j.code)
def test_sweep_on_a_joint_refuses_where_its_range_cannot_take_the_chirp(joint) -> None:
    kind = joint.name.split("_", 1)[1]
    if kind in SWEEP_REFUSED:
        with pytest.raises(ValueError, match="Use nudge"):
            bench.guarded_profile("sweep", joint, 10.0)
    else:
        guard, _ = bench.guarded_profile("sweep", joint, 10.0)
        assert guard.torque == joint.torque_limit
        assert guard.speed == pytest.approx(LIMITS.speed_fraction * joint.actuator.no_load_speed)


@pytest.mark.slow
def test_a_sweep_on_a_joint_never_leaves_what_the_supervisor_allows() -> None:
    joint = JOINT_BY_CODE["LA1"]
    sim = hanging()
    guard, (rows, stopped) = drive(sim, joint, "sweep", 10.0)
    angles, speeds, torques = ([row[i] for row in rows] for i in (2, 3, 4))
    assert joint.lower - LIMITS.overtravel <= min(angles) and max(angles) <= joint.upper + LIMITS.overtravel
    assert max(abs(t) for t in torques) <= joint.torque_limit + 0.05
    over = [abs(v) for v in speeds if abs(v) > guard.speed]
    assert len(over) <= 1 and (stopped is not None) == bool(over), "the first sample over the speed limit ends it"
    assert sim.actuators[joint.name].mode.name == "RESET"


def test_the_torque_cap_covers_the_drives_own_position_loop() -> None:
    """Capping the feed-forward term alone left kp * error free: 200 N·m/rad times 0.3 rad on an RS03."""
    joint = JOINT_BY_CODE["LL4"]
    guard = bench.nudge_guard(joint)
    for position, velocity in ((0.5, 0.0), (0.5, 1.5), (0.5, -1.5), (1.9, 0.0)):
        for wanted in (-5.0, 0.4, 5.0):
            target = guard.target(wanted, position, velocity)
            assert abs(joint.kp * (target - position) - joint.kd * velocity) <= joint.actuator.stall_torque + 1e-9
            assert joint.lower + LIMITS.position_margin <= target <= joint.upper - LIMITS.position_margin or (
                abs(target - wanted) > 0.0
            )


def test_a_guarded_profile_refuses_a_joint_that_reads_outside_its_range_or_does_not_answer() -> None:
    joint = JOINT_BY_CODE["LL4"]
    sim = SimRobot(floating=False)
    sim.actuators[joint.name].zero_offset = 1.0  # zeroed in the wrong place: the knee reads -0.6 rad
    sim.actuators[joint.name].position = joint.sign * 0.4
    sent_before = len(sim.buses[joint.can_bus].sent)
    guard, wanted = bench.guarded_profile("nudge", joint, 5.0)
    rows, stopped = bench.run_guarded(sim.buses[joint.can_bus], guard, wanted, 5.0, sim.now, lambda _until: None)
    assert rows == [] and "outside its range" in stopped and "Nothing was enabled" in stopped
    assert sim.actuators[joint.name].mode.name == "RESET"
    assert len(sim.buses[joint.can_bus].sent) - sent_before == 1, "only the stop frame that asks for its angle"

    clock = iter(x * 0.01 for x in range(1000))
    other = JOINT_BY_CODE["LA1"]  # not on the legs' bus: nobody answers
    guard, wanted = bench.guarded_profile("nudge", other, 5.0)
    rows, stopped = bench.run_guarded(sim.buses[joint.can_bus], guard, wanted, 5.0, lambda: next(clock), lambda _until: None)
    assert rows == [] and "did not answer" in stopped


def test_a_joint_moving_fast_is_stopped() -> None:
    joint = JOINT_BY_CODE["LA1"]
    guard = bench.nudge_guard(joint)
    assert guard.stops(0.0, FIRST_MOTION.max_speed - 0.01) is None
    assert "rad/s" in guard.stops(0.0, FIRST_MOTION.max_speed + 0.01)
    assert "outside its range" in guard.stops(joint.upper + LIMITS.overtravel + 0.01, 0.0)


def test_sweep_needs_a_free_output_or_a_joint_and_nudge_needs_a_joint() -> None:
    parser = bench.build_parser()
    for argv in (
        ["sweep", "--id", "14", "--model", "RS03"],
        ["sweep", "--id", "14", "--free-output"],
        ["sweep", "--joint", "LL4", "--free-output"],
        ["nudge", "--id", "14", "--model", "RS03"],
        ["nudge", "--joint", "LL4", "--id", "15"],
        ["nudge", "--joint", "LL4", "--model", "RS02"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))
    for argv in (
        ["sweep", "--id", "14", "--model", "RS03", "--free-output"],
        ["sweep", "--joint", "LA1"],
        ["nudge", "--joint", "LL4"],
        ["nudge", "--joint", "LL4", "--id", "14", "--model", "RS03"],
    ):
        bench.check_args(parser, parser.parse_args(argv))


def test_the_first_motion_steps_in_build_md_use_nudge_not_the_chirp() -> None:
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "docs" / "build.md").read_text()
    for step in ("C5a", "C9"):  # the arms' first motion moved from C7 to C5a (Neon review 2026-12-02, C8)
        row = next(line for line in text.splitlines() if line.startswith(f"| {step} "))
        assert "sysid.bench nudge" in row and "sysid.bench sweep" not in row, f"{step} must use nudge for first motion"
    c4 = next(line for line in text.splitlines() if line.startswith("| C4 "))
    assert "--free-output" in c4, "C4's sweep is the free-output one"
