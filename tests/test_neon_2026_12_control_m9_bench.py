"""Neon review 2026-12-02, M9 (tk1-imu-power-sysid #3, #4, #7, #17): the bench profiles.

Guard.target let a joint's own damping push its target past the range: a joint moving fast toward a stop was sent a
target beyond it. run_profile drove blind: no first answer for step and hold, no stop when feedback went quiet, no
temperature stop, and an unclamped hold ran its 200 N·m/rad position loop with no torque stop on a bar that had not
been zeroed. A burst of feedback frames was recorded with one timestamp for all, which the fit divides by. A send that
failed in a profile's closing frames skipped the STOP after it. hold_profile's ramp ran into run_profile's cap."""

from __future__ import annotations

import pytest

from lowlevel import robstride as rs
from lowlevel.bus import BusError, LocalBus
from lowlevel.safety import LIMITS
from sim.actuator import SimActuator
from spec.actuators import RS03
from sysid import bench
from tests.test_bench import Rig


def kinds(bus: LocalBus) -> list[int]:
    return [frame.can_id >> 24 for frame in bus.sent]


def test_a_guarded_target_never_leaves_the_range_even_when_damping_would_ask_for_more() -> None:
    joint = bench.JOINT_BY_CODE["LL4"]
    guard = bench.sweep_guard(joint)
    fast = 2.0 * (guard.torque + joint.kp * 0.05) / joint.kd  # damping alone asks for more than the guard allows
    target = guard.target(guard.upper, guard.upper - 0.01, fast)
    assert guard.lower <= target <= guard.upper, f"target {target:+.3f} past the upper limit {guard.upper:+.3f}"
    target = guard.target(guard.lower, guard.lower + 0.01, -fast)
    assert guard.lower <= target <= guard.upper, f"target {target:+.3f} past the lower limit {guard.lower:+.3f}"


class GoesQuiet:
    """A rig's bus that stops delivering feedback at `at` seconds while it still takes what is sent."""

    def __init__(self, rig: Rig, at: float) -> None:
        self.rig, self.at = rig, at
        self.send, self.sent = rig.bus.send, rig.bus.sent

    def receive(self) -> list:
        frames = self.rig.bus.receive()
        return [] if self.rig.time >= self.at else frames


def test_a_profile_stops_when_feedback_goes_quiet() -> None:
    rig = Rig(14)
    with pytest.raises(bench.ProfileStopped, match="stopped answering") as stopped:
        bench.run_profile(
            GoesQuiet(rig, 1.0), 14, RS03, bench.hold_profile(RS03, 5.0, 10.0), 10.0, rig.now, rig.sleep_until
        )
    assert rig.time < 1.0 + 2 * bench.FEEDBACK_QUIET, "it drove on blind"
    assert stopped.value.rows and rig.node.mode == rs.Mode.RESET


def test_step_and_hold_enable_nothing_without_a_first_answer() -> None:
    rig = Rig(14)
    for profile in (bench.step_profile(RS03), bench.hold_profile(RS03, 5.0, 4.0)):
        bus = LocalBus([])  # a mistyped id, a dead trunk, or motor power off
        with pytest.raises(bench.ProfileStopped, match="did not answer"):
            bench.run_profile(bus, 14, RS03, profile, 4.0, rig.now, rig.sleep_until)
        assert rs.Type.ENABLE not in kinds(bus)


def test_a_profile_stops_at_the_supervisors_temperature_limit() -> None:
    rig = Rig(14)

    class Heats(GoesQuiet):
        def receive(self) -> list:
            if self.rig.time >= 1.0:
                self.rig.node.temperature = LIMITS.temperature_trip + 1.0
            return self.rig.bus.receive()

    with pytest.raises(bench.ProfileStopped, match="temperature") as stopped:
        bench.run_profile(Heats(rig, 0.0), 14, RS03, bench.hold_profile(RS03, 5.0, 10.0), 10.0, rig.now, rig.sleep_until)
    assert rig.time < 1.1 and stopped.value.rows


def test_a_guarded_profile_stops_at_the_supervisors_temperature_limit() -> None:
    joint = bench.JOINT_BY_CODE["LA1"]
    node = SimActuator(joint.can_id, joint.actuator)
    node.temperature = LIMITS.temperature_trip + 1.0
    clock = [0.0]
    rows, stopped = bench.run_guarded(
        LocalBus([node]), bench.nudge_guard(joint), bench.nudge_angle, 1.0, lambda: clock[0], lambda t: clock.__setitem__(0, t)
    )
    assert stopped is not None and "temperature" in stopped and clock[0] < 0.1


def test_a_burst_of_feedback_is_one_row() -> None:
    class Bursts(GoesQuiet):
        """Delivers feedback three ticks at a time, as a stalled USB-CAN adapter does."""

        held: list

        def receive(self) -> list:
            self.held = getattr(self, "held", []) + self.rig.bus.receive()
            if round(self.rig.time * bench.RATE_HZ) % 3:
                return []
            frames, self.held = self.held, []
            return frames

    rig = Rig(14)
    rows = bench.run_profile(Bursts(rig, 99.0), 14, RS03, bench.step_profile(RS03), 1.0, rig.now, rig.sleep_until)
    times = [row[0] for row in rows]
    assert len(times) == len(set(times)), "one timestamp for three samples: the fit divides by their spacing"


def test_an_unclamped_hold_refuses_a_bar_far_from_its_zero_and_stops_on_torque(monkeypatch) -> None:
    """At 200 N·m/rad, 0.5 rad from the stored zero asks for the drive's peak in the first frame."""
    node = SimActuator(14, RS03)
    node.position = 0.5
    bus = LocalBus([node])
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: bus)
    monkeypatch.setattr("sys.argv", "bench hold --channel can0 --id 14 --model RS03 --torque 9.5 --seconds 0.5".split())
    with pytest.raises(SystemExit, match="Nothing was enabled"):
        bench.main()
    assert rs.Type.ENABLE not in kinds(bus)
    args = bench.build_parser().parse_args("hold --id 14 --model RS03 --torque 9.5 --seconds 1800".split())
    plain = bench.bench_run(args, RS03)
    assert plain.torque_stop is not None and plain.torque_stop <= 0.8 * RS03.peak_torque
    assert plain.start_within is not None and plain.start_within * 0.04 * RS03.can.kp <= RS03.rated_torque


def test_the_closing_stop_goes_out_even_when_the_frame_before_it_fails() -> None:
    rig = Rig(14)

    class Refuses(GoesQuiet):
        def send_frame(self, frame) -> None:
            if self.rig.time >= 0.5 and frame.can_id >> 24 == rs.Type.CONTROL:
                raise BusError("can0: No buffer space available")
            self.rig.bus.send(frame)

    bus = Refuses(rig, 99.0)
    bus.send = bus.send_frame
    with pytest.raises(bench.ProfileStopped, match="No buffer space available") as stopped:
        bench.run_profile(bus, 14, RS03, bench.hold_profile(RS03, 5.0, 4.0), 4.0, rig.now, rig.sleep_until)
    assert stopped.value.rows, "rows recorded before BusError must be preserved (CARBON-R4-2)"
    assert kinds(rig.bus)[-1] == rs.Type.STOP and rig.node.mode == rs.Mode.RESET


def test_a_hold_over_rated_ramps_over_its_whole_ramp() -> None:
    profile = bench.hold_profile(RS03, 1.5 * RS03.rated_torque, 20.0)
    assert profile(bench.HOLD_RAMP / 2).torque == pytest.approx(RS03.rated_torque / 2)
    assert bench.hold_profile(RS03, -1.5 * RS03.rated_torque, 20.0)(bench.HOLD_RAMP / 2).torque == pytest.approx(-RS03.rated_torque / 2)
