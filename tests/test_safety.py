"""The supervisor's rules, each exercised without a robot, then once more on the simulated one."""

from __future__ import annotations

import math
import threading
from dataclasses import replace

import pytest

from lowlevel import powerboard as pb
from lowlevel.daemon import Daemon
from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor, allowed_seconds
from sim.world import SimRobot
from spec.actuators import RS03
from spec.robot import JOINT_BY_NAME, JOINTS, STAND

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def healthy(now: float = 1.0) -> dict[str, JointState]:
    return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}


def hold() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


def charged(now: float = 1.0, volts: float = 46.0) -> BatteryReading:
    return BatteryReading(volts, now)


def running(now: float = 1.0) -> Supervisor:
    supervisor = Supervisor()
    imu = ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0))
    assert supervisor.reset(now, healthy(now), imu, False, True, charged(now)) is None
    return supervisor


def run(supervisor: Supervisor, now: float = 1.0, **changes) -> dict[str, JointCommand]:
    args = dict(
        commands=hold(),
        command_time=now,
        states=healthy(now),
        imu=ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)),
        estop=False,
        balancing=True,
        battery=charged(now),
    )
    args.update(changes)
    return supervisor.filter(now, **args)


def is_damping(sent: dict[str, JointCommand]) -> bool:
    return all(c.kp == 0.0 and c.torque == 0.0 and c.kd > 0.0 for c in sent.values())


def test_starts_damped_and_passes_commands_once_reset() -> None:
    fresh = Supervisor()
    assert is_damping(run(fresh))
    sent = run(running())
    assert sent["left_knee"].kp == JOINT_BY_NAME["left_knee"].kp
    assert sent["left_knee"].position == pytest.approx(JOINT_BY_NAME["left_knee"].default)


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({"estop": True}, "emergency stop"),
        ({"command_time": 1.0 - LIMITS.command_timeout - 0.01}, "no command"),
        ({"imu": None}, "IMU"),
        ({"imu": ImuSample(1.0 - LIMITS.imu_timeout - 0.01, UPRIGHT, (0, 0, 0))}, "IMU"),
        ({"imu": ImuSample(1.0, (math.cos(0.45), math.sin(0.45), 0.0, 0.0), (0, 0, 0))}, "tilted"),
    ],
)
def test_trips_to_damping(changes: dict, word: str) -> None:
    supervisor = running()
    assert is_damping(run(supervisor, **changes))
    assert supervisor.mode == Mode.DAMPING and word in supervisor.reason


@pytest.mark.parametrize(
    ("field", "value", "word"),
    [
        ("time", 1.0 - LIMITS.feedback_timeout - 0.01, "no feedback"),
        ("faults", ("overtemperature",), "actuator fault"),
        ("enabled", False, "not enabled"),
        ("temperature", LIMITS.temperature_trip + 1.0, " C"),
        ("position", JOINT_BY_NAME["left_knee"].upper + LIMITS.overtravel + 0.05, "outside its range"),
        ("velocity", RS03.no_load_speed, "rad/s"),
    ],
)
def test_one_bad_joint_trips_everything(field: str, value, word: str) -> None:
    supervisor = running()
    states = healthy()
    states["left_knee"] = replace(states["left_knee"], **{field: value})
    assert is_damping(run(supervisor, states=states))
    assert "LL4" in supervisor.reason and word in supervisor.reason


def test_trip_latches_until_reset_and_reset_refuses_while_unhealthy() -> None:
    supervisor = running()
    run(supervisor, estop=True)
    assert is_damping(run(supervisor)), "a trip must not clear by itself when the cause goes away"
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    assert "emergency stop" in (supervisor.reset(1.0, healthy(), imu, True, True, charged()) or "")
    assert supervisor.reset(1.0, healthy(), imu, False, True, charged()) is None
    assert not is_damping(run(supervisor))


def test_low_battery_blocks_standing_and_a_flat_battery_trips() -> None:
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    fresh = Supervisor()
    assert "battery" in (
        fresh.reset(1.0, healthy(), imu, False, True, charged(volts=LIMITS.battery_low - 0.1)) or ""
    )
    supervisor = running()
    assert not is_damping(run(supervisor, battery=charged(volts=LIMITS.battery_low - 0.5))), (
        "a low pack still finishes the current motion"
    )
    assert is_damping(run(supervisor, battery=charged(volts=LIMITS.battery_trip - 0.1)))
    assert "battery" in supervisor.reason


def test_a_silent_power_board_blocks_standing_and_trips() -> None:
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    assert "no battery reading" in (Supervisor().reset(1.0, healthy(), imu, False, True, None) or ""), (
        "with no telemetry the low-battery rules are blind, so the robot must not stand"
    )
    supervisor = running()
    assert is_damping(run(supervisor, battery=None))
    assert "no battery reading" in supervisor.reason


def test_a_stale_battery_reading_trips() -> None:
    supervisor = running()
    recent = charged(now=1.0 - LIMITS.battery_timeout + 0.1)
    assert not is_damping(run(supervisor, battery=recent))
    assert is_damping(run(supervisor, battery=charged(now=1.0 - LIMITS.battery_timeout - 0.1)))
    assert "telemetry lost" in supervisor.reason


def test_the_simulated_robot_will_not_stand_without_power_board_telemetry() -> None:
    sim = SimRobot(floating=False)
    sim.battery_volts = None
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert "no battery reading" in (robot.reset() or "")


def test_an_arm_joint_is_limited_well_under_its_actuators_peak() -> None:
    """R4-AC-9: at the peak the shoulder's reach clamp was 17 / 30 = 0.57 rad, and a hand that met the table was
    pushed with 38 N across the arm yaw EL05's bearing."""
    from spec.robot import ARM_JOINTS, ARM_TORQUE_LIMIT, DIMENSIONS, LEG_JOINTS

    assert ARM_TORQUE_LIMIT == {"RS02": 9.0, "RS00": 5.0, "EL05": 3.0}
    for joint in ARM_JOINTS:
        assert joint.torque_limit == ARM_TORQUE_LIMIT[joint.actuator.model] <= 0.6 * joint.actuator.peak_torque
    assert all(joint.torque_limit == joint.actuator.peak_torque for joint in LEG_JOINTS), "the policy trained on the peak"
    supervisor = running()
    shoulder = JOINT_BY_NAME["left_shoulder_pitch"]
    wild = hold() | {shoulder.name: JointCommand(position=shoulder.lower, kp=shoulder.kp, kd=shoulder.kd, torque=1e3)}
    sent = run(supervisor, commands=wild)[shoulder.name]
    assert sent.torque == pytest.approx(9.0)
    assert abs(sent.position - shoulder.default) == pytest.approx(9.0 / shoulder.kp) and 9.0 / shoulder.kp <= 0.3
    reach = DIMENSIONS.upper_arm + DIMENSIONS.elbow_to_grip
    assert shoulder.torque_limit / reach < 21.0, "newtons at the hand from the position loop, against 38 at the peak"


def test_tilt_is_ignored_on_the_harness() -> None:
    supervisor = running()
    tipped = ImuSample(1.0, (math.cos(0.6), math.sin(0.6), 0.0, 0.0), (0, 0, 0))
    assert not is_damping(run(supervisor, imu=tipped, balancing=False))


def test_commands_are_clamped_to_range_gain_and_torque() -> None:
    supervisor = running()
    knee = JOINT_BY_NAME["left_knee"]
    wild = hold() | {"left_knee": JointCommand(position=9.0, kp=1e6, kd=1e6, velocity=1e3, torque=1e3)}
    sent = run(supervisor, commands=wild)["left_knee"]
    assert sent.kp == pytest.approx(min(knee.kp * LIMITS.gain_headroom, knee.actuator.can.kp))
    assert sent.kd == pytest.approx(min(knee.kd * LIMITS.gain_headroom, knee.actuator.can.kd))
    assert sent.torque == pytest.approx(knee.torque_limit)
    assert sent.kp * abs(sent.position - knee.default) <= knee.torque_limit + 1e-9
    assert abs(sent.velocity) <= knee.actuator.no_load_speed
    far = hold() | {"left_knee": JointCommand(position=9.0, kp=1.0, kd=0.1)}
    assert run(supervisor, commands=far)["left_knee"].position == pytest.approx(
        knee.upper - LIMITS.position_margin
    )


def test_missing_joint_command_is_damped_not_dropped() -> None:
    supervisor = running()
    partial = {name: command for name, command in hold().items() if name != "left_knee"}
    sent = run(supervisor, commands=partial)
    assert sent["left_knee"].kp == 0.0 and sent["left_knee"].kd > 0.0
    assert sent["right_knee"].kp > 0.0


def test_allowed_seconds_follows_the_vendor_curve() -> None:
    assert math.isinf(allowed_seconds(RS03, RS03.stall_torque))
    assert allowed_seconds(RS03, 20.0) == pytest.approx(190.0)
    assert allowed_seconds(RS03, 60.0) == pytest.approx(1.0)
    assert allowed_seconds(RS03, 99.0) == pytest.approx(1.0)
    assert 25.0 < allowed_seconds(RS03, 25.0) < 190.0
    assert allowed_seconds(RS03, 15.0) > 190.0


def test_sustained_overload_trips_and_recovers_by_cooling() -> None:
    supervisor = running()
    states = healthy()
    for step in range(1, 4000):
        now = 1.0 + step * 0.05
        states = healthy(now)
        states["left_knee"] = replace(states["left_knee"], torque=30.0)
        run(supervisor, now=now, states=states)
        if supervisor.mode == Mode.DAMPING:
            break
    held = now - 1.0
    assert "overload" in supervisor.reason
    assert held == pytest.approx(LIMITS.overload_trip * 25.0, rel=0.1), "30 N·m is allowed 25 s at standstill"
    for step in range(1, round(1.2 * LIMITS.cooling_time / 0.1)):
        cool = now + step * 0.1
        run(supervisor, now=cool, states=healthy(cool))
    assert supervisor.overload["left_knee"] < 0.1


def load_left_knee(supervisor: Supervisor, pattern: list[tuple[float, float]]) -> float | None:
    """Hold the left knee at each (torque, seconds) in turn. Returns the time the supervisor tripped, or None."""
    now = 1.0
    for torque, seconds in pattern:
        for _ in range(round(seconds / 0.1)):
            now += 0.1
            states = healthy(now)
            states["left_knee"] = replace(states["left_knee"], torque=torque)
            run(supervisor, now=now, states=states)
            if supervisor.mode == Mode.DAMPING:
                return now
    return None


def test_a_duty_cycle_just_under_stall_does_not_reset_the_overload_allowance() -> None:
    stall = JOINT_BY_NAME["left_knee"].actuator.stall_torque
    supervisor = running()
    tripped = load_left_knee(supervisor, [(30.0, 18.0), (0.99 * stall, 90.0)] * 3)
    assert tripped is not None and "overload" in supervisor.reason, (
        "18 s at 30 N·m uses 72% of the allowance; 90 s just under stall must not give it back"
    )


def test_holding_just_under_stall_never_trips() -> None:
    stall = JOINT_BY_NAME["left_knee"].actuator.stall_torque
    supervisor = running()
    assert load_left_knee(supervisor, [(0.99 * stall, 600.0)]) is None
    assert supervisor.overload["left_knee"] == 0.0


def test_simulated_robot_drops_to_damping_when_a_bus_is_unplugged() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    for _ in range(20):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    assert robot.supervisor.mode == Mode.RUNNING
    sim.buses[1].connected = False
    for _ in range(40):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    assert robot.supervisor.mode == Mode.DAMPING and "no feedback" in robot.supervisor.reason
    assert sim.actuators["left_knee"].mode.name == "RESET", (
        "the unplugged actuators' own watchdog must also fire"
    )
    assert sim.actuators["right_knee"].command.kp == 0.0


def test_simulated_estop_latches() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.estop = True
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    assert is_damping(robot.command(hold()))
    sim.estop = False
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    assert is_damping(robot.command(hold()))
    assert robot.reset() is None
    assert not is_damping(robot.command(hold()))


def test_a_bus_that_refuses_frames_damps_the_robot_and_blocks_standing() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    for _ in range(20):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    sim.buses[3].fail_sends = True
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    sent = robot.command(hold())
    assert robot.supervisor.mode == Mode.DAMPING and "CAN bus 3" in robot.supervisor.reason
    assert is_damping(sent)
    assert sim.actuators["right_knee"].command.kp == 0.0, "the other buses must get damping in the same period"
    assert "CAN bus 3" in (robot.reset() or "")
    sim.buses[3].fail_sends = False
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command(None)
    assert robot.reset() is None


@pytest.mark.slow
def test_the_daemon_reports_a_bus_fault_and_refuses_to_stand() -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(5)
    assert daemon.call("stand", {})["ok"]
    daemon.step(40)
    assert daemon.call("status", {})["safety"] == "running"
    sim.buses[3].fail_sends = True
    daemon.step(2)
    status = daemon.call("status", {})
    assert status["safety"] == "damping" and "CAN bus 3" in status["fault"]
    assert status["loop_error"] is None, "a bus fault is handled, not a crash"
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "CAN bus 3" in refused["reason"]
    daemon.stop()


@pytest.mark.slow
def test_an_exception_in_the_control_loop_damps_and_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(5)
    assert daemon.call("stand", {})["ok"]
    daemon.step(20)
    real_tick = daemon.loop.tick

    def broken() -> None:
        real_tick()
        raise RuntimeError("injected")

    monkeypatch.setattr(daemon.loop, "tick", broken)
    daemon.step(1)
    status = daemon.call("status", {})
    assert status["safety"] == "damping"
    assert "injected" in status["loop_error"] and "injected" in status["fault"]
    assert not daemon.call("stand", {})["ok"]
    monkeypatch.undo()
    daemon.step(5)
    assert daemon.call("status", {})["safety"] == "damping"
    assert not daemon.call("walk", {})["ok"]
    daemon.stop()


@pytest.mark.slow
def test_status_reports_a_live_control_thread_only_when_one_runs() -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(5)
    status = daemon.call("status", {})
    assert status["loop_threaded"] is False and status["loop_alive"] is False
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    daemon._thread = finished
    status = daemon.call("status", {})
    assert status["loop_threaded"] is True and status["loop_alive"] is False
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "control thread has stopped" in refused["reason"]
    daemon._thread = None
    daemon.stop()


@pytest.mark.slow
def test_rpc_answers_within_a_control_period_while_the_loop_runs() -> None:
    """The control thread sleeps outside the daemon's lock, so a client waits at most about one period, not seconds."""
    import time

    daemon = Daemon(SimRobot(body=STAND, realtime=True), policy=None, balancing=False)
    daemon.start()
    try:
        time.sleep(0.2)
        assert daemon.call("stand", {})["ok"]
        waits = []
        for _ in range(50):
            begin = time.perf_counter()
            daemon.call("status", {})
            waits.append(time.perf_counter() - begin)
            time.sleep(0.01)
        waits.sort()
        assert waits[len(waits) // 2] < 0.010, f"median RPC wait {waits[len(waits) // 2] * 1000:.1f} ms"
        assert waits[-1] < 0.100, f"worst RPC wait {waits[-1] * 1000:.1f} ms"
    finally:
        daemon.stop()


@pytest.mark.slow
def test_the_neck_and_grippers_freeze_while_the_robot_is_stopped() -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(5)
    assert daemon.call("set_servos", {"angles": {"left_gripper": 1.2}})["ok"], "free before the first stand"
    assert daemon.call("stand", {})["ok"]
    daemon.step(40)
    assert daemon.call("set_servos", {"angles": {"left_gripper": 0.05}})["ok"]
    daemon.step(10)
    sim.estop = True
    daemon.step(2)
    frozen = sim.servo_angles()["left_gripper"]
    refused = daemon.call("set_servos", {"angles": {"left_gripper": 0.05}})
    assert not refused["ok"] and "emergency stop" in refused["reason"]
    daemon.step(100)
    assert sim.servo_angles()["left_gripper"] == pytest.approx(frozen, abs=0.05), (
        "a gripper closing when the stop was pressed must stop where it is"
    )
    sim.estop = False
    daemon.step(2)
    assert not daemon.call("set_servos", {"angles": {"left_gripper": 1.2}})["ok"], "still tripped until stand"
    assert daemon.call("stand", {})["ok"]
    assert daemon.call("set_servos", {"angles": {"left_gripper": 1.2}})["ok"]
    daemon.step(5)
    daemon.stop()


def test_a_stop_that_does_not_cut_motor_power_latches_a_wiring_fault() -> None:
    supervisor = running()
    supervisor.check_stop_path(1.0, True, MotorPowerReading(True, 1.0))
    supervisor.check_stop_path(1.3, True, MotorPowerReading(True, 1.3))
    assert supervisor.wiring_fault is None, "the delay relay cuts about 0.3 s after the press"
    supervisor.check_stop_path(2.5, True, MotorPowerReading(True, 1.3))
    assert supervisor.wiring_fault is None, "a report from inside the window proves nothing, however late it is read"
    late = 1.0 + LIMITS.stop_cut_timeout + 0.1
    supervisor.check_stop_path(2.6, True, MotorPowerReading(True, late))
    assert "motor power stayed on" in (supervisor.wiring_fault or "")
    assert "trigger loop" in supervisor.wiring_fault
    assert "cutoff" not in supervisor.wiring_fault, "cutoff 1 has its own bridge input and cannot cause this (4aab924)"
    assert supervisor.mode == Mode.DAMPING
    imu = ImuSample(3.0, UPRIGHT, (0.0, 0.0, 0.0))
    assert "motor power stayed on" in (supervisor.reset(3.0, healthy(3.0), imu, False, True, charged(3.0)) or ""), (
        "latched until the daemon restarts, even with the stop released"
    )


def test_standing_is_refused_until_the_power_board_restores_motor_power() -> None:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.power_latched = True
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    assert "motor power is off" in (robot.reset() or "")
    sim.power_latched = False
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command(None)
    assert robot.reset() is None


def test_a_stop_that_cuts_motor_power_is_not_a_fault() -> None:
    supervisor = running()
    for step in range(30):
        now = 1.0 + 0.1 * step
        supervisor.check_stop_path(now, True, MotorPowerReading(now < 1.3, now))
    assert supervisor.wiring_fault is None


def test_the_simulated_robot_latches_a_stop_whose_hardware_path_is_broken() -> None:
    sim = SimRobot(floating=False)
    sim.stop_wiring_broken = True
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    sim.estop = True
    for _ in range(250):
        sim.sleep_until(sim.now() + 0.004)
        robot.read()
        robot.command(hold())
    sim.estop = False
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command(None)
    assert "motor power stayed on" in (robot.reset() or "")


def test_key_cycle_owed_blocks_standing_and_walking_until_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    """R7 OPUS-3: non-null power_board.key_cycle_owed must refuse stand and walk with the owed text
    (never waking actuators), and allow both once cleared to None."""
    owed = "the power board's branch overcurrent trip was 80 A and 40 A was written. pull the XT90-S key for 5 s"

    # 1) Supervisor.blocked refuses non-null key_cycle_owed and passes None
    sup = Supervisor()
    assert sup.blocked(charged(), key_cycle_owed=owed) == owed
    assert sup.blocked(charged(), key_cycle_owed=None) is None

    # 2) SafeRobot.reset refuses without waking any actuator while key_cycle_owed is non-null
    sim = SimRobot(body=STAND, floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    report = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": owed}
    monkeypatch.setattr(sim, "board_report", lambda: dict(report))
    woken: list[dict] = []
    real_reenable = robot._io.reenable
    monkeypatch.setattr(robot._io, "reenable", lambda *a, **k: woken.append(k) or real_reenable(*a, **k))
    assert robot.reset() == owed
    assert woken == [], "SafeRobot.reset must not wake actuators while a key cycle is owed"
    report["key_cycle_owed"] = None
    assert robot.reset() is None

    # 3) Daemon rpc_stand and rpc_walk both refuse while key_cycle_owed is non-null
    sim2 = SimRobot(body=STAND)
    state = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": owed}
    monkeypatch.setattr(sim2, "board_report", lambda: dict(state))
    daemon = Daemon(sim2, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        refused_stand = daemon.call("stand", {})
        assert not refused_stand["ok"] and refused_stand["reason"] == owed
        state["key_cycle_owed"] = None
        assert daemon.call("stand", {})["ok"]
        daemon.step(10)
        # If the power board silently restarts while standing and owes a key cycle, walk must refuse too
        state["key_cycle_owed"] = owed
        refused_walk = daemon.call("walk", {})
        assert not refused_walk["ok"] and refused_walk["reason"] == owed
        state["key_cycle_owed"] = None
        after_clear = daemon.call("walk", {})
        assert after_clear["reason"] != owed
    finally:
        daemon.stop()


def test_monitor_read_window_and_delayed_key_cycle_owed_trip_standing_and_block_arms(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8 NEON-1: unread re-setup READ_PARAM replies must block stand() during the read-in-flight
    window (with a bounded timeout so lost replies never deadlock), and key_cycle_owed transitioning
    to non-null while standing must immediately refuse stand()/set_arms()/walk() and trip SafeRobot
    to Mode.DAMPING / Behaviour.IDLE (while preserving free servos before first start)."""
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.control import Behaviour

    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "key-cycle-owed")

    class QueuedBoard:
        """A CAN power-board bus whose READ_PARAM replies can be released on demand."""

        def __init__(self, *, clamp: float = 50.4, trip: float = 80.0, hold_reads: bool = True) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.hold_reads = hold_reads
            self.pending: list[pb.Frame] = []
            self.held_replies: list[pb.Frame] = []
            self.sent: list[pb.Frame] = []

        def push_status(self, volts: float = 48.0, motor_power: bool = True) -> None:
            self.pending.append(pb.status_frame(pb.Status(volts, volts, 0.2, 30.0, motor_power, ())))

        def release_reads(self) -> None:
            self.pending.extend(self.held_replies)
            self.held_replies.clear()

        def send(self, frame: pb.Frame) -> None:
            self.sent.append(frame)
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                reply = pb.param_reply_frame(pb.Param(idx), self.params[idx])
                (self.held_replies if self.hold_reads else self.pending).append(reply)
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    def wire(sim: SimRobot, monitor: pb.Monitor) -> None:
        def battery():
            r = monitor.poll()
            return None if r is None else BatteryReading(r.status.battery_voltage, r.time)

        def motor_power():
            r = monitor.poll()
            return None if r is None else MotorPowerReading(r.status.motor_power_on, r.time)

        monkeypatch.setattr(sim, "battery", battery)
        monkeypatch.setattr(sim, "motor_power", motor_power)
        monkeypatch.setattr(sim, "board_report", monitor.report)

    # A1: Read-in-flight window after answered=False must block stand() until READ_PARAM replies arrive
    sim = SimRobot(body=STAND)
    board = QueuedBoard(clamp=50.4, trip=80.0, hold_reads=True)
    monitor = pb.Monitor(
        board, pb.PowerSource.BENCH, sim.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False
    )
    wire(sim, monitor)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        # Confirm 0.8 s continuous 48.0 V so both 0x8001 (baseline) and 0x8003 (confirmed clamp) are sent with
        # READ_PARAM replies still held in flight.
        for _ in range(205):
            board.push_status(48.0)
            daemon.step(1)
        assert len(monitor._reads) == 2, "READ_PARAM replies for 0x8003 and 0x8001 must still be in flight"
        in_flight = daemon.call("stand", {})
        assert not in_flight["ok"], f"stand() must refuse while READ_PARAM replies are in flight: {in_flight}"
        assert daemon.loop.robot.supervisor.mode == Mode.DAMPING
        assert not daemon.loop.robot.supervisor.tripped, "never started: servos remain free"

        # Now deliver replies -> key_cycle_owed becomes non-null -> stand() still refuses with owed text
        board.release_reads()
        board.push_status(48.0)
        daemon.step(2)
        assert monitor.key_cycle_owed is not None
        assert "50.4 V" in monitor.key_cycle_owed and "80 A" in monitor.key_cycle_owed
        after_replies = daemon.call("stand", {})
        assert not after_replies["ok"] and after_replies["reason"] == monitor.key_cycle_owed
        assert not daemon.loop.robot.supervisor.tripped, "still never started: servos remain free"
    finally:
        daemon.stop()

    # A2: Delayed key_cycle_owed arriving while ALREADY standing must immediately refuse stand()/set_arms()/walk()
    # AND trip SafeRobot.command() to Mode.DAMPING / Behaviour.IDLE on the next control tick.
    owed = "the power board's full-charge setting was 50.4 V and 48.0 V was written. pull the XT90-S key for 5 s"
    for trigger in ("tick", "stand", "set_arms"):
        sim2 = SimRobot(body=STAND)
        report_state = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}
        monkeypatch.setattr(sim2, "board_report", lambda state=report_state: dict(state))
        d = Daemon(sim2, policy=None, balancing=False)
        d.start(threaded=False)
        try:
            d.step(5)
            assert d.call("stand", {})["ok"]
            d.step(5)
            assert d.loop.behaviour == Behaviour.STAND and d.loop.robot.supervisor.mode == Mode.RUNNING
            report_state["key_cycle_owed"] = owed
            if trigger == "tick":
                d.step(1)
                assert d.loop.robot.supervisor.mode == Mode.DAMPING
                assert d.loop.behaviour == Behaviour.IDLE
                assert d.loop.robot.supervisor.reason == owed
                assert not d.call("set_arms", {"angles": {"left_shoulder_pitch": 0.4}})["ok"]
                assert not d.call("stand", {})["ok"]
                assert not d.call("walk", {})["ok"]
            elif trigger == "stand":
                res = d.call("stand", {})
                assert not res["ok"] and res["reason"] == owed
                assert d.loop.robot.supervisor.mode == Mode.DAMPING
                assert d.loop.behaviour == Behaviour.IDLE
            else:
                res = d.call("set_arms", {"angles": {"left_shoulder_pitch": 0.4}})
                assert not res["ok"] and res["reason"] == owed
                assert d.loop.robot.supervisor.mode == Mode.DAMPING
                assert d.loop.behaviour == Behaviour.IDLE
        finally:
            d.stop()

    # A3: Lost READ_PARAM reply times out after READ_REPLY_TIMEOUT so a mute board never deadlocks,
    # leaves no stale key-cycle record (unknown per policy), and surfaces a visible readback_lost warning
    clock = [0.0]
    mute_state = tmp_path / "mute-key-cycle-owed"
    mute = QueuedBoard(clamp=50.4, trip=80.0, hold_reads=True)
    mon_mute = pb.Monitor(
        mute,
        pb.PowerSource.BENCH,
        lambda: clock[0],
        LIMITS.battery_timeout,
        overcurrent=20.0,
        answered=False,
        state_file=mute_state,
    )
    for step_t in (0.5, 0.7, 0.9, 1.1, 1.3):
        clock[0] = step_t
        mute.push_status(48.0)
        mon_mute.poll()
    assert mon_mute.setup_pending() is not None
    assert "readback_lost" not in mon_mute.report()
    clock[0] = 1.3 + pb.READ_REPLY_TIMEOUT + 0.05
    mute.push_status(48.0)
    mon_mute.poll()
    assert mon_mute.setup_pending() is None and not mon_mute._reads
    assert not mute_state.exists(), "lost read-backs must not fabricate a stale key-cycle record"
    assert mon_mute.key_cycle_owed is None and mon_mute.setup_error is None
    report_mute = mon_mute.report()
    assert "readback_lost" in report_mute and report_mute["readback_lost"]
    assert "0x8003" in report_mute["readback_lost"] and "0x8001" in report_mute["readback_lost"]

    # Daemon status surfaces readback_lost visibly under power_board without deadlocking stand
    sim_mute = SimRobot(body=STAND)
    monkeypatch.setattr(sim_mute, "board_report", mon_mute.report)
    d_mute = Daemon(sim_mute, policy=None, balancing=False)
    d_mute.start(threaded=False)
    try:
        status_mute = d_mute.call("status", {})
        assert status_mute["power_board"]["readback_lost"] == report_mute["readback_lost"]
        d_mute.step(5)
        assert d_mute.call("stand", {})["ok"]
    finally:
        d_mute.stop()


def test_setup_error_and_out_of_range_battery_voltage_block_and_trip(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8 NEON-2: Monitor.setup_error (BusError during _set_up_again() or wrong VOLTS_ORDER 491.7 V)
    must block stand()/walk()/set_arms() and trip a running robot, and Supervisor must reject
    battery voltages outside VOLTS_RANGE (15..70 V) independently."""
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError
    from lowlevel.control import Behaviour

    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "key-cycle-owed")

    # Scenario B: BusError during Monitor._set_up_again() leaves setup_error non-null and _setup_owed True
    class FailingSetupBus:
        def __init__(self) -> None:
            self.pending: list[pb.Frame] = []

        def push_status(self, volts: float = 48.0) -> None:
            self.pending.append(pb.status_frame(pb.Status(volts, volts, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            raise BusError("ENOBUFS")

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    sim_b = SimRobot(body=STAND)
    bus_b = FailingSetupBus()
    mon_b = pb.Monitor(
        bus_b, pb.PowerSource.PACK, sim_b.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False
    )
    monkeypatch.setattr(
        sim_b, "battery", lambda: (None if (r := mon_b.poll()) is None else BatteryReading(r.status.battery_voltage, r.time))
    )
    monkeypatch.setattr(
        sim_b, "motor_power", lambda: (None if (r := mon_b.poll()) is None else MotorPowerReading(r.status.motor_power_on, r.time))
    )
    monkeypatch.setattr(sim_b, "board_report", mon_b.report)
    daemon_b = Daemon(sim_b, policy=None, balancing=False)
    daemon_b.start(threaded=False)
    try:
        bus_b.push_status(48.0)
        daemon_b.step(1)
        assert mon_b.setup_error is not None and "ENOBUFS" in mon_b.setup_error
        res_b = daemon_b.call("stand", {})
        assert not res_b["ok"] and "ENOBUFS" in res_b["reason"]
        assert daemon_b.loop.robot.supervisor.mode == Mode.DAMPING
    finally:
        daemon_b.stop()

    # Scenario C: wrong-endian 48.0 V status frame (0x12 0xC0 -> 491.7 V) after answered=False
    class WrongEndianBus:
        def __init__(self) -> None:
            self.pending: list[pb.Frame] = []

        def push_big_endian_48v(self) -> None:
            fault_bits = (1 << 22).to_bytes(3, "little")
            data = struct.pack(">HH", 4800, 4800) + bytes([30]) + fault_bits
            self.pending.append(pb.Frame((pb.Type.STATUS << 24) | 0xFD, data))

        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    sim_c = SimRobot(body=STAND)
    bus_c = WrongEndianBus()
    mon_c = pb.Monitor(
        bus_c, pb.PowerSource.PACK, sim_c.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False
    )
    monkeypatch.setattr(
        sim_c, "battery", lambda: (None if (r := mon_c.poll()) is None else BatteryReading(r.status.battery_voltage, r.time))
    )
    monkeypatch.setattr(
        sim_c, "motor_power", lambda: (None if (r := mon_c.poll()) is None else MotorPowerReading(r.status.motor_power_on, r.time))
    )
    monkeypatch.setattr(sim_c, "board_report", mon_c.report)
    daemon_c = Daemon(sim_c, policy=None, balancing=False)
    daemon_c.start(threaded=False)
    try:
        bus_c.push_big_endian_48v()
        daemon_c.step(1)
        assert mon_c.latest is not None and mon_c.latest.status.battery_voltage == pytest.approx(491.7)
        assert mon_c.setup_error is not None and "VOLTS_ORDER" in mon_c.setup_error
        res_c = daemon_c.call("stand", {})
        assert not res_c["ok"] and "VOLTS_ORDER" in res_c["reason"]
        assert daemon_c.loop.robot.supervisor.mode == Mode.DAMPING
    finally:
        daemon_c.stop()

    # Independent Supervisor VOLTS_RANGE (15..70 V) guard: out-of-range voltage blocks stand, trips running,
    # and NEVER clears an active low-battery cut latch.
    sup = Supervisor()
    for bad_v in (491.7, 70.1, 14.9, 0.0):
        reason = sup.blocked(charged(volts=bad_v))
        assert reason is not None and "VOLTS_ORDER" in reason, (bad_v, reason)
    sup_run = running()
    assert is_damping(run(sup_run, battery=charged(volts=491.7)))
    assert sup_run.mode == Mode.DAMPING and "VOLTS_ORDER" in sup_run.reason
    sup_cut = Supervisor()
    assert not sup_cut.battery_cut_due(0.0, charged(0.0, volts=LIMITS.battery_trip - 0.5), voltage_untrusted=False)
    assert sup_cut.battery_cut_due(
        LIMITS.battery_cut_after,
        charged(LIMITS.battery_cut_after, volts=LIMITS.battery_trip - 0.5),
        voltage_untrusted=False,
    )
    assert sup_cut.battery_cut is not None
    assert not sup_cut.battery_cut_due(
        LIMITS.battery_cut_after + 1.0,
        charged(LIMITS.battery_cut_after + 1.0, volts=491.7),
        voltage_untrusted=False,
    )
    assert sup_cut.battery_cut is not None, "491.7 V wrong-endian reading must never clear battery_cut latch"

    # setup_error appearing while running trips immediately and blocks stand/walk/set_arms
    sim_d = SimRobot(body=STAND)
    state_d = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}
    monkeypatch.setattr(sim_d, "board_report", lambda: dict(state_d))
    daemon_d = Daemon(sim_d, policy=None, balancing=False)
    daemon_d.start(threaded=False)
    try:
        daemon_d.step(5)
        assert daemon_d.call("stand", {})["ok"]
        daemon_d.step(5)
        state_d["setup_error"] = "the power board came back but its setup could not be sent (ENOBUFS)"
        daemon_d.step(1)
        assert daemon_d.loop.robot.supervisor.mode == Mode.DAMPING
        assert daemon_d.loop.behaviour == Behaviour.IDLE
        assert "ENOBUFS" in daemon_d.loop.robot.supervisor.reason
        assert not daemon_d.call("stand", {})["ok"]
        assert not daemon_d.call("set_arms", {"angles": {"left_shoulder_pitch": 0.3}})["ok"]
    finally:
        daemon_d.stop()


def test_key_cycle_owed_persists_across_failed_starts_restarts_and_bench_writes(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R8 OPUS-1: key_cycle_owed must persist on disk BEFORE _setup_frames are sent so it survives
    (a) a shell-typed --real start refused real-time scheduling, (b) a RealHardware start failing
    after configure (e.g. missing /dev/tk1-imu), (c) a plain daemon restart without a key cycle,
    and (d) sysid.bench power-setup / power-overcurrent-test writes; and clear ONLY via explicit
    power-key-cycled acknowledgement after verifying both registers."""
    import struct
    from types import SimpleNamespace

    from lowlevel import bus as bus_mod
    from lowlevel import daemon as daemon_mod
    from lowlevel import powerboard as pb
    from lowlevel import real
    from lowlevel.realtime import Scheduling, SchedulingRefused
    from tests.test_scheduling import FakeOs

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(bus_mod, "ACTUATOR_LOCK", tmp_path / "actuators.lock")

    class PersistentCycleOnlyBoard:
        def __init__(self, volts: float = 48.0, clamp: float = 50.4, trip: float = 20.0) -> None:
            self.volts = volts
            self.motor_power_on = True
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.active_clamp = clamp
            self.active_trip = trip
            self.pending: list[pb.Frame] = []
            self.sent: list[pb.Frame] = []

        def power_cycle(self) -> None:
            self.active_clamp = self.params[pb.Param.DISCHARGE_VOLTAGE]
            self.active_trip = self.params[pb.Param.OVERCURRENT]

        def send(self, frame: pb.Frame) -> None:
            self.sent.append(frame)
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(
                    pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, self.motor_power_on, ()))
                )
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    class DummyBus:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

        def close(self) -> None:
            pass

    RealHardwareCls = real.RealHardware

    def make_real_hardware(
        board: PersistentCycleOnlyBoard, *, imu_fail: bool = False, lower: str = "stand", motor_power: bool = True
    ):
        board.motor_power_on = motor_power
        monkeypatch.setattr(real, "SocketCanBus", lambda ch: board if ch == "can4" else DummyBus())
        if imu_fail:
            def fail_imu(port, clock):
                raise FileNotFoundError(f"could not open port {port}")

            monkeypatch.setattr(real, "SerialReader", fail_imu)
        else:
            monkeypatch.setattr(real, "SerialReader", lambda port, clock: SimpleNamespace(close=lambda: None))
        monkeypatch.setattr(real, "ServoBus", lambda port, mounts: SimpleNamespace(close=lambda: None))
        return RealHardwareCls(real.RealConfig(lower=lower, power_source=pb.PowerSource.BENCH))

    # (a) Start 1 succeeds RealHardware(), writes 48 V / 20 A over 50.4 V / 20 A, then SchedulingRefused!
    board_a = PersistentCycleOnlyBoard(volts=48.0, clamp=50.4, trip=20.0)
    hw1 = make_real_hardware(board_a, lower="stand")
    try:
        assert state_file.exists(), "configure() must persist key-cycle-owed before sending setup frames"
        assert hw1.board_report()["key_cycle_owed"] is not None
        d1 = Daemon(hw1, policy=None, balancing=False, scheduling=Scheduling(required=True), sched_os=FakeOs(refuse=True))
        with pytest.raises(SchedulingRefused):
            d1.start(threaded=True)
    finally:
        hw1.close()

    # Start 2 (service start, no key cycle): board now reports stored==wanted, yet RealHardware MUST still report owed!
    hw2 = make_real_hardware(board_a, lower="stand")
    try:
        owed2 = hw2.board_report()["key_cycle_owed"]
        assert owed2 is not None and "50.4 V and 48.0 V" in owed2
        assert Supervisor().blocked(charged(), key_cycle_owed=owed2) == owed2
    finally:
        hw2.close()

    # Verify daemon.main() prints WARNING: key_cycle_owed even when daemon.start() raises SchedulingRefused
    OrigDaemon = daemon_mod.Daemon
    with monkeypatch.context() as mp:
        mp.setattr(real, "RealHardware", lambda: make_real_hardware(board_a, lower="stand"))
        mp.setattr(daemon_mod, "Daemon", lambda *a, **kw: OrigDaemon(*a, sched_os=FakeOs(refuse=True), **kw))
        mp.setattr("sys.argv", ["daemon", "--real", "--port", "0"])
        with pytest.raises(SystemExit, match="real-time scheduling refused"):
            daemon_mod.main()
    printed = capsys.readouterr().out
    assert "WARNING:" in printed and "50.4 V and 48.0 V" in printed

    # Clear via explicit acknowledge_key_cycle after a real key cycle (host reboot changes Linux boot_id)
    board_a.power_cycle()
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000002\n", encoding="utf-8")
    t = [0.0]
    pb.acknowledge_key_cycle(board_a, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), state_file=state_file)
    assert not state_file.exists()

    # (b) Start 1 fails inside RealHardware() AFTER configure() (missing IMU port) -> Start 2 still owes key cycle!
    # motor_power=False matches real boot with stop pressed where config/robot.yaml names `lower: legs`
    board_b = PersistentCycleOnlyBoard(volts=48.0, clamp=48.0, trip=20.0)
    with pytest.raises(FileNotFoundError, match="/dev/tk1-imu"):
        make_real_hardware(board_b, imu_fail=True, lower="legs", motor_power=False)
    assert state_file.exists()
    hw_b2 = make_real_hardware(board_b, imu_fail=False, lower="legs", motor_power=False)
    try:
        owed_b2 = hw_b2.board_report()["key_cycle_owed"]
        assert owed_b2 is not None and "20 A and 40 A" in owed_b2
    finally:
        hw_b2.close()
    board_b.power_cycle()
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000003\n", encoding="utf-8")
    pb.acknowledge_key_cycle(board_b, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), state_file=state_file)
    assert not state_file.exists()

    # (c) sysid.bench power-setup write -> subsequent daemon Monitor MUST still owe key cycle!
    boot_c = ["boot-c-1"]
    with monkeypatch.context() as mp_boot:
        mp_boot.setattr(pb, "_read_boot_id", lambda: boot_c[0])
        board_c = PersistentCycleOnlyBoard(volts=48.0, clamp=50.4, trip=80.0)
        pb.configure(board_c, pb.PowerSource.BENCH, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), overcurrent=20.0)
        assert state_file.exists()
        mon_c = pb.Monitor(board_c, pb.PowerSource.BENCH, lambda: t[0], LIMITS.battery_timeout, overcurrent=20.0)
        assert mon_c.key_cycle_owed is not None and "50.4 V and 48.0 V" in mon_c.key_cycle_owed
        assert "80 A and 20 A" in mon_c.key_cycle_owed

        # acknowledge_key_cycle refuses if volatile board reverted to 80 A!
        board_c.params[pb.Param.OVERCURRENT] = 80.0
        with pytest.raises(pb.PowerSetupRefused, match="80 A"):
            pb.acknowledge_key_cycle(board_c, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), state_file=state_file)
        assert state_file.exists(), "must not clear pending record when board register disagrees with wanted value"

        # R9 OPUS-4: matching register readbacks BEFORE power_cycle() (same boot_id) MUST refuse!
        board_c.params[pb.Param.OVERCURRENT] = 20.0
        assert board_c.active_trip == pytest.approx(80.0)
        with pytest.raises(pb.PowerSetupRefused, match="boot ID"):
            pb.acknowledge_key_cycle(board_c, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), state_file=state_file)
        assert state_file.exists(), "must not clear pending record when boot_id is unchanged"

        # After a real power cycle (board_c.power_cycle() + new Linux boot_id), ack clears with active_trip == 20 A
        board_c.power_cycle()
        boot_c[0] = "boot-c-2"
        ack_c = pb.acknowledge_key_cycle(board_c, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), state_file=state_file)
        assert ack_c.evidence == "boot ID changed since write"
        assert board_c.active_trip == pytest.approx(20.0) and board_c.active_clamp == pytest.approx(48.0)
        assert not state_file.exists()
        mon_c2 = pb.Monitor(board_c, pb.PowerSource.BENCH, lambda: t[0], LIMITS.battery_timeout, overcurrent=20.0)
        assert mon_c2.key_cycle_owed is None

    # (d) power-overcurrent-test (writing 10 A over 20 A) also persists key-cycle-owed!
    pb.overcurrent_test(board_c, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s))
    assert state_file.exists()
    mon_oc = pb.Monitor(board_c, pb.PowerSource.BENCH, lambda: t[0], LIMITS.battery_timeout, overcurrent=20.0)
    assert mon_oc.key_cycle_owed is not None and "10 A" in mon_oc.key_cycle_owed

    # (e) Corrupt state file fails closed!
    state_file.write_text("{not valid json")
    mon_bad = pb.Monitor(board_c, pb.PowerSource.BENCH, lambda: t[0], LIMITS.battery_timeout, overcurrent=20.0)
    assert mon_bad.key_cycle_owed is not None and "power-key-cycled" in mon_bad.key_cycle_owed


def test_acknowledge_key_cycle_and_state_reject_non_finite_and_malformed_values(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9 NEON-2: NaN/inf CAN readbacks (e.g. 0xFFFFFFFF erased flash), out-of-range readbacks,
    and malformed/bool/NaN/null wanted entries must fail closed without deleting key-cycle-owed,
    and _write_state()/record_key_cycle_owed() must never emit non-standard NaN JSON."""
    import json
    import struct

    from lowlevel import powerboard as pb

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    t = [0.0]

    def now() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += s

    class RawReplyBoard:
        def __init__(self, clamp_bytes: bytes, trip_bytes: bytes) -> None:
            self.replies = {pb.Param.DISCHARGE_VOLTAGE: clamp_bytes, pb.Param.OVERCURRENT: trip_bytes}
            self.pending: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                payload = struct.pack("<H2x", idx) + self.replies[idx]
                self.pending.append(pb.Frame((pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID, payload))

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    # 1) _write_state() and record_key_cycle_owed() must reject NaN / inf / bool
    with pytest.raises(ValueError):
        pb._write_state(state_file, {"clamp": {"stored": float("nan"), "wanted": 48.0, "reason": "x"}})
    assert not state_file.exists()
    with pytest.raises(ValueError):
        pb.record_key_cycle_owed(clamp=(float("nan"), 48.0, "owed"), state_file=state_file)
    with pytest.raises(ValueError):
        pb.record_key_cycle_owed(trip=(80.0, float("inf"), "owed"), state_file=state_file)
    with pytest.raises(ValueError):
        pb.record_key_cycle_owed(clamp=(50.4, True, "owed"), state_file=state_file)  # type: ignore[arg-type]
    assert not state_file.exists()

    # 2) configure() receiving 0xFFFFFFFF (NaN) CAN readbacks must persist a valid strict RFC-8259 JSON
    #    key-cycle-owed record (omitting "stored", never writing NaN) and block motion (R15 NEON-R14-1)
    import math

    nan_board = RawReplyBoard(b"\xff\xff\xff\xff", b"\xff\xff\xff\xff")
    setup = pb.configure(nan_board, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    assert setup.stored is not None and math.isnan(setup.stored)
    assert setup.overcurrent_stored is not None and math.isnan(setup.overcurrent_stored)
    assert setup.answered and setup.key_cycle_owed is not None
    assert state_file.exists()
    parsed_nan = json.loads(state_file.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
    assert pb._inspect_state(state_file) == (parsed_nan, None, False)
    assert "stored" not in parsed_nan["clamp"] and "stored" not in parsed_nan["trip"]
    assert pb.load_key_cycle_owed(state_file=state_file) is not None
    state_file.unlink()

    # 3) acknowledge_key_cycle() refuses 0xFFFFFFFF (NaN), +inf, -inf, and out-of-range readbacks and keeps state file
    pb.record_key_cycle_owed(
        clamp=(50.4, 48.0, "clamp owed"),
        trip=(80.0, 20.0, "trip owed"),
        state_file=state_file,
    )
    assert state_file.exists()
    for bad_clamp, bad_trip in (
        (b"\xff\xff\xff\xff", struct.pack("<f", 20.0)),
        (struct.pack("<f", 48.0), b"\xff\xff\xff\xff"),
        (struct.pack("<f", float("inf")), struct.pack("<f", 20.0)),
        (struct.pack("<f", 48.0), struct.pack("<f", float("-inf"))),
        (struct.pack("<f", 5.0), struct.pack("<f", 20.0)),  # below VOLTS_RANGE
        (struct.pack("<f", 95.0), struct.pack("<f", 20.0)),  # above VOLTS_RANGE
        (struct.pack("<f", 48.0), struct.pack("<f", 5.0)),  # below OVERCURRENT_RANGE
        (struct.pack("<f", 48.0), struct.pack("<f", 99.0)),  # above OVERCURRENT_RANGE
    ):
        board = RawReplyBoard(bad_clamp, bad_trip)
        with pytest.raises(pb.PowerSetupRefused):
            pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file)
        assert state_file.exists(), "state file must be kept when readback is non-finite or out of range"

    # Also test direct non-finite return from read_discharge_voltage / read_setting (defense in depth)
    good_board = RawReplyBoard(struct.pack("<f", 48.0), struct.pack("<f", 20.0))
    with monkeypatch.context() as mp:
        mp.setattr(pb, "read_discharge_voltage", lambda *a, **kw: float("nan"))
        with pytest.raises(pb.PowerSetupRefused):
            pb.acknowledge_key_cycle(good_board, now, sleep, state_file=state_file)
        assert state_file.exists()
    with monkeypatch.context() as mp:
        mp.setattr(pb, "read_setting", lambda *a, **kw: float("inf"))
        with pytest.raises(pb.PowerSetupRefused):
            pb.acknowledge_key_cycle(good_board, now, sleep, state_file=state_file)
        assert state_file.exists()

    # 4) Malformed wanted entries (NaN, Infinity, true/bool, null, missing, non-dict, corrupt JSON) all refuse & keep file
    malformed_payloads = [
        '{"clamp": {"stored": 50.4, "wanted": NaN, "reason": "owed"}}',
        '{"trip": {"stored": 80.0, "wanted": Infinity, "reason": "owed"}}',
        json.dumps({"clamp": {"stored": 50.4, "wanted": True, "reason": "owed"}}),
        json.dumps({"trip": {"stored": 80.0, "wanted": False, "reason": "owed"}}),
        json.dumps({"clamp": {"stored": 50.4, "wanted": None, "reason": "owed"}}),
        json.dumps({"trip": {"stored": 80.0, "reason": "missing wanted"}}),
        json.dumps({"clamp": "not-a-dict"}),
        "{corrupt json",
    ]
    for raw in malformed_payloads:
        state_file.write_text(raw)
        assert pb.load_key_cycle_owed(state_file=state_file) is not None, f"load must fail closed for {raw!r}"
        with pytest.raises(pb.PowerSetupRefused):
            pb.acknowledge_key_cycle(good_board, now, sleep, state_file=state_file)
        assert state_file.exists(), f"acknowledge_key_cycle must preserve malformed state file {raw!r}"


def test_key_cycle_state_never_wedges_on_failed_send_or_dropped_write(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9 CARBON-R8-2: a pre-send BusError must roll back never-sent obligations (while keeping any
    earlier write frame that DID go out), and a subsequent configure()/Monitor re-setup writing a
    value already equal to stored must reconcile any stale wanted target so power-key-cycled clears."""
    import json
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    t = [0.0]

    def now() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += s

    class FlakyBoard:
        def __init__(self, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.stores_writes = True
            self.fail_write_param: pb.Param | None = None
            self.pending: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.fail_write_param is not None and idx == self.fail_write_param:
                    raise BusError("ENOBUFS")
                if self.stores_writes and idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    # Probe 2A: clamp_test write ignored (stores_writes=False) -> configure(BENCH, 20.0) where stored==48.0 -> ack clears after reboot!
    board_a = FlakyBoard(clamp=48.0, trip=20.0)
    board_a.stores_writes = False
    res_clamp = pb.clamp_test(board_a, now, sleep, state_file=state_file)
    assert not res_clamp.took and state_file.exists()
    board_a.stores_writes = True
    pb.configure(board_a, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000010\n", encoding="utf-8")
    clamp_v, trip_a, had = pb.acknowledge_key_cycle(board_a, now, sleep, state_file=state_file)
    assert had and clamp_v == pytest.approx(48.0) and trip_a == pytest.approx(20.0)
    assert not state_file.exists()

    # Probe 2A-trip: overcurrent_test write ignored -> configure(BENCH, 20.0) where stored==20.0 -> ack clears after reboot!
    board_a.stores_writes = False
    res_oc = pb.overcurrent_test(board_a, now, sleep, state_file=state_file)
    assert not res_oc.took and state_file.exists()
    board_a.stores_writes = True
    pb.configure(board_a, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000011\n", encoding="utf-8")
    clamp_v, trip_a, had = pb.acknowledge_key_cycle(board_a, now, sleep, state_file=state_file)
    assert had and clamp_v == pytest.approx(48.0) and trip_a == pytest.approx(20.0)
    assert not state_file.exists()

    # Probe 2B-frame0 (OPUS-R13-4 M11): configure() BusError on DISCHARGE_VOLTAGE (frame 0) rolls back cleanly
    # both when no prior state file existed AND when a prior record already existed on disk!
    board_f0 = FlakyBoard(clamp=50.4, trip=80.0)
    board_f0.fail_write_param = pb.Param.DISCHARGE_VOLTAGE
    with pytest.raises(BusError, match="ENOBUFS"):
        pb.configure(board_f0, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    assert not state_file.exists(), "BusError on frame 0 must remove never-sent obligations when no prior record existed"
    pb.record_key_cycle_owed(trip=(80.0, 40.0, "PRIOR_TRIP_OWED"), state_file=state_file)
    with pytest.raises(BusError, match="ENOBUFS"):
        pb.configure(board_f0, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    restored = json.loads(state_file.read_text(encoding="utf-8"))
    assert set(restored) == {"trip"} and restored["trip"]["reason"] == "PRIOR_TRIP_OWED"
    assert restored["trip"]["wanted"] == pytest.approx(40.0)
    state_file.unlink()

    # Probe 2B: configure(BENCH, 40.0) raises BusError on OVERCURRENT write -> never-sent 40 A does not wedge state!
    board_b = FlakyBoard(clamp=48.0, trip=20.0)
    board_b.fail_write_param = pb.Param.OVERCURRENT
    with pytest.raises(BusError, match="ENOBUFS"):
        pb.configure(board_b, pb.PowerSource.BENCH, now, sleep, overcurrent=40.0, state_file=state_file)
    assert not state_file.exists(), "BusError before sending OVERCURRENT must roll back never-sent trip record"
    board_b.fail_write_param = None
    pb.configure(board_b, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    pb.acknowledge_key_cycle(board_b, now, sleep, state_file=state_file)
    assert not state_file.exists()

    # Probe 2B-partial: clamp write SUCCEEDS (50.4 -> 48.0), then OVERCURRENT write raises BusError -> clamp KEPT, trip rolled back!
    board_p = FlakyBoard(clamp=50.4, trip=20.0)
    board_p.fail_write_param = pb.Param.OVERCURRENT
    with pytest.raises(BusError, match="ENOBUFS"):
        pb.configure(board_p, pb.PowerSource.BENCH, now, sleep, overcurrent=40.0, state_file=state_file)
    assert state_file.exists()
    owed_p = pb.load_key_cycle_owed(state_file=state_file)
    assert owed_p is not None and "50.4 V and 48.0 V" in owed_p and "40 A" not in owed_p
    board_p.fail_write_param = None
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000012\n", encoding="utf-8")
    pb.acknowledge_key_cycle(board_p, now, sleep, state_file=state_file)
    assert not state_file.exists()

    # Probe 2B-test: clamp_test / overcurrent_test BusError on send rolls back never-sent test target
    board_t = FlakyBoard(clamp=48.0, trip=20.0)
    board_t.fail_write_param = pb.Param.DISCHARGE_VOLTAGE
    with pytest.raises(BusError):
        pb.clamp_test(board_t, now, sleep, state_file=state_file)
    assert not state_file.exists()
    board_t.fail_write_param = pb.Param.OVERCURRENT
    with pytest.raises(BusError):
        pb.overcurrent_test(board_t, now, sleep, state_file=state_file)
    assert not state_file.exists()

    # Probe 2C: Monitor._read_reply() reconciles stale wanted (40 A) when re-setup writes 20 A matching stored 20 A
    board_m = FlakyBoard(clamp=48.0, trip=20.0)
    pb.record_key_cycle_owed(trip=(20.0, 40.0, "stale 40 A write"), state_file=state_file)
    mon = pb.Monitor(board_m, pb.PowerSource.BENCH, now, silence=3.0, overcurrent=20.0, state_file=state_file)
    assert mon.key_cycle_owed is not None
    t[0] += 5.0
    board_m.send(pb.query_status())
    mon.poll()  # sends reads + setup frames (48.0 V, 20.0 A)
    t[0] += 0.01
    mon.poll()  # receives READ_PARAM replies (stored == 48.0 V, 20.0 A) and reconciles stale wanted 40 A -> 20 A
    pb.BOOT_ID_PATH.write_text("00000000-0000-4000-8000-000000000013\n", encoding="utf-8")
    clamp_v, trip_a, had = pb.acknowledge_key_cycle(board_m, now, sleep, state_file=state_file)
    assert had and trip_a == pytest.approx(20.0)
    assert not state_file.exists()


def test_safe_robot_exposes_board_block_not_dead_key_cycle_owed() -> None:
    """R9 NEON-4: SafeRobot.board_block() is the single safety gate; dead SafeRobot.key_cycle_owed() is removed."""
    assert hasattr(SafeRobot, "board_block")
    assert not hasattr(SafeRobot, "key_cycle_owed")


@pytest.mark.parametrize("source", [pb.PowerSource.BENCH, pb.PowerSource.PACK])
def test_monitor_preserves_persist_setup_error_and_documents_async_read_reply(
    source: pb.PowerSource, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9 OPUS-2 + R27 OPUS-R26-1: Monitor._set_up_again() must NEVER overwrite a sticky persist OSError
    recorded in Monitor._read_reply() (even across subsequent BusError or clean re-setup retries) on BOTH
    PowerSource.BENCH and production PowerSource.PACK (config/robot.yaml:15), immediately refreshing
    mon.setup_error, mon.report()["setup_error"], and SafeRobot.board_block() right after the poll that
    parses the pre-write replies (killing mutant M34), and KEY_CYCLE_STATE's docstring must honestly
    distinguish synchronous pre-send persistence from Monitor._read_reply()'s asynchronous parse-time
    persistence."""
    import struct
    from pathlib import Path

    from lowlevel.bus import BusError

    pb_src = (Path(__file__).resolve().parents[1] / "lowlevel" / "powerboard.py").read_text()
    state_doc = pb_src[pb_src.index("KEY_CYCLE_STATE = DEFAULT_KEY_CYCLE_STATE") : pb_src.index("READ_REPLY_TIMEOUT =")]
    assert "BEFORE `_setup_frames` go out in `configure()`, `clamp_test()`, `overcurrent_test()`, and" not in state_doc
    assert "Monitor._read_reply()" in state_doc
    assert "READ_REPLY_TIMEOUT" in state_doc and "readback_lost" in state_doc

    clock = [0.0]
    volts = 48.0 if source is pb.PowerSource.BENCH else 49.0

    class RestartBoard:
        def __init__(self) -> None:
            init_clamp = 48.0 if source is pb.PowerSource.BENCH else 60.0
            self.params = {pb.Param.DISCHARGE_VOLTAGE: init_clamp, pb.Param.OVERCURRENT: 80.0}
            self.pending: list[pb.Frame] = []
            self.fail_send = False

        def push_status(self, v: float = volts) -> None:
            self.pending.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_send:
                raise BusError("ENOBUFS")
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    board = RestartBoard()
    mon = pb.Monitor(
        board,
        source,
        lambda: clock[0],
        silence=3.0,
        overcurrent=20.0,
        state_file=tmp_path / f"key-cycle-owed-{source.value}",
    )
    sim = SimRobot(body=STAND)
    monkeypatch.setattr(sim, "board_report", mon.report)
    safe = SafeRobot(sim, LIMITS)

    # First restart: READ_PARAM reply triggers record_key_cycle_owed(), which fails with OSError
    def fail_persist(*args, **kwargs):
        raise PermissionError("read-only /var/lib/tk1")

    monkeypatch.setattr(pb, "record_key_cycle_owed", fail_persist)
    clock[0] = 5.0
    board.push_status()
    mon.poll()  # sends READ_PARAM + setup/baseline frames
    clock[0] = 5.01
    mon.poll()  # parses READ_PARAM reply (80 A != 20 A / 60 V != 50.4 V), persist raises PermissionError
    assert mon.setup_error is not None and "could not persist" in mon.setup_error
    assert "read-only /var/lib/tk1" in mon.setup_error
    rep_after_parse = mon.report()
    assert rep_after_parse["setup_error"] is not None and "could not persist" in rep_after_parse["setup_error"]
    block_after_parse = safe.board_block()
    assert block_after_parse is not None and "could not persist" in block_after_parse
    if source is pb.PowerSource.PACK:
        # On production PACK there is no bench-confirm per-poll refresh: _persist_record()'s own refresh
        # must immediately populate setup_error, report()["setup_error"], and lead SafeRobot.board_block()!
        assert mon.setup_error.startswith("could not persist")
        assert rep_after_parse["setup_error"].startswith("could not persist")
        assert block_after_parse.startswith("could not persist")

    # Second restart with BusError -> persist error must STILL be preserved alongside BusError
    board.fail_send = True
    clock[0] = 10.0
    board.push_status()
    mon.poll()
    assert mon.setup_error is not None and "could not persist" in mon.setup_error
    assert "ENOBUFS" in mon.setup_error

    # Clean retry after BusError clears -> _set_up_again() succeeds (refused=None), persist error MUST survive
    # and lead the block text on both BENCH and PACK!
    board.fail_send = False
    clock[0] = 12.0
    board.push_status()
    mon.poll()
    if source is pb.PowerSource.BENCH:
        for step in range(1, 18):
            clock[0] = round(12.0 + step * 0.05, 3)
            board.push_status()
            mon.poll()
    assert mon.setup_error is not None and mon.setup_error.startswith("could not persist")
    rep_final = mon.report()
    assert rep_final["setup_error"] is not None and rep_final["setup_error"].startswith("could not persist")
    final_block = safe.board_block()
    assert final_block is not None and final_block.startswith("could not persist")


def test_acknowledge_key_cycle_verifies_boot_id_or_witnessed_silence_and_honest_cli(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R9 OPUS-4: acknowledge_key_cycle() must record and verify Linux boot_id (or witness >= 5 s
    continuous power-board CAN silence via --wait-cycle when the PC is powered ahead of the key),
    allow clearing leftover records without a key pull when both *_NEEDS_KEY_CYCLE flags are False,
    reject malformed boot_id JSON fail-closed, and print honest evidence in sysid.bench power-key-cycled
    (never claiming 'confirmed after key cycle' from readbacks alone)."""
    import json
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError
    from sysid import bench

    state_file = tmp_path / "key-cycle-owed"
    boot_file = tmp_path / "boot_id"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(pb, "BOOT_ID_PATH", boot_file)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)

    # 1) _read_boot_id() returns None when file absent, and trimmed UUID string when present
    assert pb._read_boot_id() is None
    boot_file.write_text("11111111-2222-3333-4444-555555555555\n")
    assert pb._read_boot_id() == "11111111-2222-3333-4444-555555555555"

    t = [0.0]

    def now() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += s

    class CycleWitnessBoard:
        def __init__(self, clamp: float = 50.4, trip: float = 80.0) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.active_clamp = clamp
            self.active_trip = trip
            self.pending: list[pb.Frame] = []
            self.off_window: tuple[float, float] | None = None
            self.raise_bus_error_while_off = False
            self._cycled_window = False

        def _is_off(self) -> bool:
            if self.off_window is None:
                return False
            start, end = self.off_window
            if start <= t[0] < end:
                return True
            if t[0] >= end and not self._cycled_window:
                self._cycled_window = True
                self.active_clamp = self.params[pb.Param.DISCHARGE_VOLTAGE]
                self.active_trip = self.params[pb.Param.OVERCURRENT]
            return False

        def send(self, frame: pb.Frame) -> None:
            if self._is_off():
                if self.raise_bus_error_while_off:
                    raise BusError("ENOBUFS")
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            if self._is_off():
                self.pending.clear()
                return []
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    board = CycleWitnessBoard(clamp=50.4, trip=80.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr(bench.time, "monotonic", now)
    monkeypatch.setattr(bench.time, "sleep", sleep)

    pb.configure(board, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    raw = json.loads(state_file.read_text())
    assert raw["clamp"]["boot_id"] == "11111111-2222-3333-4444-555555555555"
    assert raw["trip"]["boot_id"] == "11111111-2222-3333-4444-555555555555"

    # 2) Same boot_id without --wait-cycle refuses via CLI even though registers already read 48.0 V / 20 A
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_same:
        bench.main()
    assert "boot ID" in str(exc_same.value) and "--wait-cycle" in str(exc_same.value)
    assert state_file.exists() and board.active_trip == pytest.approx(80.0)

    # 3) --wait-cycle refuses when board never goes silent (or goes silent for < 5 s)
    with pytest.raises(pb.PowerSetupRefused, match="silence"):
        pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file, wait_for_cycle=True, cycle_timeout=6.0)
    assert state_file.exists()

    board.off_window = (t[0] + 0.5, t[0] + 3.5)  # only 3.0 s silence (< 5.0 s)
    board._cycled_window = False
    with pytest.raises(pb.PowerSetupRefused, match="silence"):
        pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file, wait_for_cycle=True, cycle_timeout=8.0)
    assert state_file.exists()

    # 4) --wait-cycle succeeds when >= 5 s silence (even with BusError during power-off) is witnessed, same boot_id!
    board.active_trip = 80.0
    board.off_window = (t[0] + 0.5, t[0] + 6.0)  # 5.5 s silence >= 5.0 s
    board.raise_bus_error_while_off = True
    board._cycled_window = False
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--wait-cycle"])
    bench.main()
    out_wait = capsys.readouterr().out
    assert "confirmed after key cycle" not in out_wait
    assert ">= 5 s board silence witnessed" in out_wait
    assert "pending key-cycle record cleared" in out_wait
    assert not state_file.exists() and board.active_trip == pytest.approx(20.0)

    # 5) Boot ID changed -> CLI reports '(boot ID changed since write)' and never 'confirmed after key cycle'
    board.off_window = None
    board.params[pb.Param.OVERCURRENT] = 80.0
    pb.configure(board, pb.PowerSource.BENCH, now, sleep, overcurrent=20.0, state_file=state_file)
    boot_file.write_text("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n")
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    bench.main()
    out_boot = capsys.readouterr().out
    assert "confirmed after key cycle" not in out_boot
    assert "boot ID changed since write" in out_boot
    assert "pending key-cycle record cleared" in out_boot
    assert not state_file.exists()

    # 6) C1 Step 5 volatile-board case: both *_NEEDS_KEY_CYCLE flags False -> clears leftover record on SAME boot_id!
    pb.record_key_cycle_owed(trip=(80.0, 20.0, "leftover trip"), state_file=state_file)
    with monkeypatch.context() as mp_flags:
        mp_flags.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
        mp_flags.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
        monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
        bench.main()
    out_vol = capsys.readouterr().out
    assert "confirmed after key cycle" not in out_vol
    assert "no active key-cycle flag owed" in out_vol
    assert "pending key-cycle record cleared" in out_vol
    assert not state_file.exists()

    # 7) Non-Linux host (boot_id unavailable) -> honest operator-confirmed wording
    boot_file.unlink()
    pb.record_key_cycle_owed(trip=(80.0, 20.0, "trip owed"), state_file=state_file)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    bench.main()
    out_os = capsys.readouterr().out
    assert "confirmed after key cycle" not in out_os
    assert "operator-confirmed; boot ID unavailable on this OS" in out_os
    assert "pending key-cycle record cleared" in out_os
    assert not state_file.exists()

    # 8) Malformed boot_id in JSON fails closed without deleting state file
    for bad_boot in (123, True, "", "   "):
        state_file.write_text(json.dumps({"trip": {"stored": 80.0, "wanted": 20.0, "reason": "owed", "boot_id": bad_boot}}))
        assert pb.load_key_cycle_owed(state_file=state_file) is not None
        with pytest.raises(pb.PowerSetupRefused):
            pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file)
        assert state_file.exists()


def test_corrupt_key_cycle_state_never_clobbered_never_wastes_cycle_and_recovers_safely(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R10 NEON-2 / OPUS-2:
    1. record_key_cycle_owed() must NEVER silently clobber a corrupt, malformed, or symlink state file.
    2. acknowledge_key_cycle(..., wait_for_cycle=True) must validate entry schema BEFORE witness_power_cycle(),
       so a malformed entry fails immediately in 0 s instead of wasting a 5 s physical key pull.
    3. Corrupt/malformed regular files emit actionable --reset-corrupt recovery guidance (never prescribing
       plain power-key-cycled that always refuses).
    4. Verified recovery clears corrupt regular files via BOTH:
       (a) --wait-cycle --reset-corrupt (witnessed >= 5 s silence + finite in-range readbacks), and
       (b) --reset-corrupt staging a clean pending record with current boot_id -> reboot -> power-key-cycled.
    5. --reset-corrupt refuses valid records (cannot bypass a real mismatch) and refuses symlinks/non-regular files."""
    import json
    import struct

    from lowlevel import powerboard as pb
    from sysid import bench

    state_file = tmp_path / "key-cycle-owed"
    boot_file = tmp_path / "boot_id"
    boot_file.write_text("boot-recover-1\n", encoding="utf-8")
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(pb, "BOOT_ID_PATH", boot_file)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)

    t = [0.0]

    def now() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += s

    class RecoveryBoard:
        def __init__(self) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: 48.0, pb.Param.OVERCURRENT: 20.0}
            self.pending: list[pb.Frame] = []
            self.off_window: tuple[float, float] | None = None

        def _is_off(self) -> bool:
            return self.off_window is not None and self.off_window[0] <= t[0] < self.off_window[1]

        def send(self, frame: pb.Frame) -> None:
            if self._is_off():
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            if self._is_off():
                self.pending.clear()
                return []
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    board = RecoveryBoard()
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr(bench.time, "monotonic", now)
    monkeypatch.setattr(bench.time, "sleep", sleep)

    # 1) record_key_cycle_owed() refuses to clobber corrupt JSON OR malformed entry (Probe 6!)
    for bad_raw in ("{corrupt", json.dumps({"clamp": {"wanted": None, "reason": "r"}})):
        state_file.write_text(bad_raw, encoding="utf-8")
        with pytest.raises(OSError, match="corrupt|malformed|invalid"):
            pb.record_key_cycle_owed(trip=(20.0, 40.0, "trip changed"), state_file=state_file)
        assert state_file.read_text(encoding="utf-8") == bad_raw, "corrupt state file must NOT be overwritten"

    # 2) Malformed entry with wait_for_cycle=True refuses IMMEDIATELY before witness_power_cycle (Probe 2b!)
    state_file.write_text(json.dumps({"clamp": {"wanted": None, "reason": "r"}}), encoding="utf-8")
    t_before = t[0]
    board.off_window = (t[0] + 0.5, t[0] + 6.0)
    with pytest.raises(pb.PowerSetupRefused, match="--reset-corrupt"):
        pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file, wait_for_cycle=True)
    assert t[0] == t_before, "malformed entry must be rejected BEFORE witness_power_cycle (0 s elapsed)"
    assert state_file.exists()
    board.off_window = None

    # 3) Corrupt JSON load_key_cycle_owed() error message names --reset-corrupt (never dead-end advice)
    state_file.write_text("{corrupt", encoding="utf-8")
    err_msg = pb.load_key_cycle_owed(state_file=state_file)
    assert err_msg is not None and "--reset-corrupt" in err_msg

    # 4a) Single-step verified recovery via CLI `--wait-cycle --reset-corrupt`
    board.off_window = (t[0] + 0.5, t[0] + 6.0)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--wait-cycle", "--reset-corrupt"])
    bench.main()
    out_wait = capsys.readouterr().out
    assert "corrupt record cleared" in out_wait and ">= 5 s board silence witnessed" in out_wait
    assert not state_file.exists()
    assert pb.load_key_cycle_owed(state_file=state_file) is None
    board.off_window = None

    # 4b) Two-step reboot-verified recovery on 24 V-powered robot: `--reset-corrupt` -> reboot -> `power-key-cycled`
    state_file.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--reset-corrupt"])
    bench.main()
    out_stage = capsys.readouterr().out
    assert "replaced corrupt key-cycle record" in out_stage
    assert state_file.exists()
    staged = json.loads(state_file.read_text(encoding="utf-8"))
    assert staged["clamp"]["boot_id"] == "boot-recover-1" and staged["trip"]["boot_id"] == "boot-recover-1"
    # Same boot still refuses plain power-key-cycled!
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    with pytest.raises(SystemExit, match="boot ID"):
        bench.main()
    assert state_file.exists()
    # After shutdown + key pull + reboot (new boot_id), plain power-key-cycled clears cleanly!
    boot_file.write_text("boot-recover-2\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    bench.main()
    out_done = capsys.readouterr().out
    assert "boot ID changed since write" in out_done and "pending key-cycle record cleared" in out_done
    assert not state_file.exists()
    assert pb.load_key_cycle_owed(state_file=state_file) is None

    # 5) --reset-corrupt refuses valid records AND refuses symlinks (never follows/deletes symlink targets!)
    pb.record_key_cycle_owed(trip=(80.0, 20.0, "real pending obligation"), state_file=state_file)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--wait-cycle", "--reset-corrupt"])
    with pytest.raises(SystemExit, match="not corrupt"):
        bench.main()
    assert state_file.exists()
    state_file.unlink()

    victim = tmp_path / "victim.txt"
    victim.write_text("do not delete", encoding="utf-8")
    state_file.symlink_to(victim)
    with pytest.raises(OSError):
        pb.record_key_cycle_owed(trip=(80.0, 20.0, "x"), state_file=state_file)
    with pytest.raises(pb.PowerSetupRefused, match="symlink|regular"):
        pb.acknowledge_key_cycle(board, now, sleep, state_file=state_file, wait_for_cycle=True, reset_corrupt=True)
    assert state_file.is_symlink() and victim.read_text(encoding="utf-8") == "do not delete"


def test_witness_power_cycle_handles_bus_error_on_receive_and_drain() -> None:
    """R10 NEON-3: witness_power_cycle() must catch BusError raised by bus.receive() (and _drain) while
    the interface bounces or is down during a key pull, treating it as expected silence until status returns."""
    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError

    t = [0.0]

    def now() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += s

    class BouncingBus:
        def send(self, frame: pb.Frame) -> None:
            if t[0] < 5.8:
                raise BusError("can4: Network is down")

        def receive(self) -> list[pb.Frame]:
            if t[0] < 5.8:
                raise BusError("can4: Network is down")
            return [pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ()))]

    silence = pb.witness_power_cycle(BouncingBus(), now, sleep, min_silence=5.0, timeout=15.0)
    assert silence >= 5.0


def test_fifo_key_cycle_state_fails_closed_immediately_without_blocking(tmp_path) -> None:
    """R11 NEON-1 / R12 NEON-R11-3 & CARBON-R11-1,3: _inspect_state() must open with O_NONBLOCK before
    fstat/S_ISREG so a FIFO at the key-cycle state path never deadlocks Daemon.lock or bench CLI calls,
    an AF_UNIX socket returns the non-regular-file refusal (never chown/chmod advice), refusal recovery
    text cites only valid executable commands (no non-existent --body flag or arms body), and every helper
    fails closed immediately without modifying or unlinking the non-regular file."""
    import os
    import signal
    import socket
    import stat
    import tempfile
    from pathlib import Path

    from lowlevel import powerboard as pb

    if not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo unavailable on this platform")

    fifo = tmp_path / "key-cycle-owed"
    os.mkfifo(fifo)

    class _DummyBus:
        def send(self, frame) -> None:
            raise AssertionError("FIFO must be rejected before any CAN I/O")

        def receive(self) -> list:
            return []

    class _BlockedError(BaseException):
        pass

    def _timeout_handler(signum, frame) -> None:
        raise _BlockedError("blocked opening FIFO in key-cycle state inspection (missing O_NONBLOCK)")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(2)
    try:
        data, err, recoverable = pb._inspect_state(fifo)
        assert data is None and err is not None and "not a regular file" in err and recoverable is False
        assert "shut the PC down" in err and "tk1-daemon" in err
        assert "sysid.bench power-setup --channel can4 --source bench" in err
        assert "--body" not in err and "arms" not in err

        sym = tmp_path / "key-cycle-owed-link"
        sym.symlink_to(tmp_path / "target.json")
        s_data, s_err, s_rec = pb._inspect_state(sym)
        assert s_data is None and s_err is not None and "is a symlink" in s_err and s_rec is False
        assert "shut the PC down" in s_err and "tk1-daemon" in s_err
        assert "sysid.bench power-setup --channel can4 --source bench" in s_err
        assert "--body" not in s_err and "arms" not in s_err

        # CARBON-R11-3: AF_UNIX socket raises EOPNOTSUPP (macOS) or ENXIO (Linux) on os.open()
        # Use a short /tmp dir to stay well under the 104-byte macOS sun_path limit.
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="tk1s-") as sock_dir:
            sock_path = Path(sock_dir) / "k"
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.bind(str(sock_path))
                k_data, k_err, k_rec = pb._inspect_state(sock_path)
                assert k_data is None and k_err is not None and k_rec is False
                assert "not a regular file" in k_err
                assert "chown" not in k_err and "chmod" not in k_err
                assert "--body" not in k_err and "arms" not in k_err
                assert stat.S_ISSOCK(os.lstat(sock_path).st_mode), "socket must not be removed or replaced"
            finally:
                sock.close()

        loaded = pb.load_key_cycle_owed(state_file=fifo)
        assert loaded is not None and "not a regular file" in loaded

        with pytest.raises(OSError, match="not a regular file"):
            pb.record_key_cycle_owed(trip=(80.0, 20.0, "trip changed"), state_file=fifo)

        with pytest.raises(pb.PowerSetupRefused, match="not a regular file"):
            pb.stage_corrupt_key_cycle_recovery(_DummyBus(), lambda: 0.0, lambda _s: None, state_file=fifo)

        with pytest.raises(pb.PowerSetupRefused, match="not a regular file"):
            pb.acknowledge_key_cycle(
                _DummyBus(),
                lambda: 0.0,
                lambda _s: None,
                state_file=fifo,
                reset_corrupt=True,
                wait_for_cycle=True,
            )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    assert stat.S_ISFIFO(os.lstat(fifo).st_mode), "FIFO must not be removed or replaced"


def test_powerboard_and_bench_embedded_cli_commands_parse_cleanly(tmp_path) -> None:
    """R12 NEON-R11-3 & CARBON-R11-1: every backticked `sysid.bench ...` command embedded in
    lowlevel/powerboard.py and sysid/bench.py (as well as live _inspect_state() symlink/FIFO/socket
    refusals) must parse cleanly under sysid.bench.build_parser() + check_args()."""
    import ast
    import itertools
    import os
    import re
    import shlex
    import socket
    import tempfile
    from pathlib import Path

    from lowlevel import powerboard as pb
    from sysid import bench

    repo = Path(__file__).resolve().parents[1]
    parser = bench.build_parser()

    def expand_choices(argv: list[str]) -> list[list[str]]:
        options: list[list[str]] = []
        for tok in argv:
            m = re.fullmatch(r"<([^<>|]+(?:\|[^<>|]+)+)>", tok)
            if m:
                options.append(m.group(1).split("|"))
            else:
                options.append([tok])
        return [list(combo) for combo in itertools.product(*options)]

    def assert_valid_commands(label: str, text: str) -> int:
        matches = re.findall(r"`(sysid\.bench [^`]+)`", text)
        for cmd in matches:
            normalized = cmd.replace("{args.channel}", "can4").replace("{channel}", "can4")
            argv = shlex.split(normalized)[1:]
            for concrete in expand_choices(argv):
                try:
                    parsed = parser.parse_args(concrete)
                    bench.check_args(parser, parsed)
                except SystemExit as exc:
                    raise AssertionError(
                        f"invalid sysid.bench command in {label}: `{cmd}` (expanded: {concrete!r}) -> exit {exc.code}"
                    ) from None
        return len(matches)

    def ast_strings(source: str) -> list[str]:
        tree = ast.parse(source)
        out: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                parts = [
                    v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "can4"
                    for v in node.values
                ]
                out.append("".join(parts))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                out.append(node.value)
        return out

    total = 0
    for rel in ("lowlevel/powerboard.py", "sysid/bench.py"):
        src = (repo / rel).read_text(encoding="utf-8")
        # Validate both AST-concatenated string literals and raw source lines
        for literal in ast_strings(src):
            assert_valid_commands(f"{rel} (ast)", literal)
        total += assert_valid_commands(rel, src)
    assert total >= 30, f"expected >= 30 embedded sysid.bench commands, found {total}"

    # Also validate live refusal strings returned by _inspect_state() for symlink, FIFO, and AF_UNIX socket
    sym = tmp_path / "sym-state"
    sym.symlink_to(tmp_path / "missing.json")
    _, sym_err, _ = pb._inspect_state(sym)
    assert sym_err is not None and assert_valid_commands("symlink refusal", sym_err) >= 1
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo-state"
        os.mkfifo(fifo)
        _, fifo_err, _ = pb._inspect_state(fifo)
        assert fifo_err is not None and assert_valid_commands("FIFO refusal", fifo_err) >= 1
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="tk1s-") as sock_dir:
        sock_path = Path(sock_dir) / "k"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(sock_path))
            _, sock_err, _ = pb._inspect_state(sock_path)
            assert sock_err is not None and assert_valid_commands("socket refusal", sock_err) >= 1
        finally:
            sock.close()


def test_battery_cut_requires_voltage_untrusted_and_saferobot_fails_closed_on_board_report_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R28-2 + NEON-R28-4 (M19/M09/S02): battery_cut_due() requires an explicit voltage_untrusted keyword, and
    SafeRobot.command() fails closed when board_report() raises while battery_cut is latched."""
    from sim.world import SimRobot
    from spec.robot import STAND

    sup = Supervisor(LIMITS)
    with pytest.raises(TypeError):
        sup.battery_cut_due(0.0, BatteryReading(48.0, 0.0))  # type: ignore[call-arg]

    sim = SimRobot(body=STAND)
    now = 60.0
    monkeypatch.setattr(sim, "now", lambda: now)
    safe = SafeRobot(sim, LIMITS)
    assert not safe.supervisor.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
    assert safe.supervisor.battery_cut_due(60.0, BatteryReading(40.0, 60.0), voltage_untrusted=False)
    assert safe.supervisor.battery_cut is not None

    # Failing board_report() with an in-range >= battery_low voltage MUST preserve the latched battery_cut!
    report_state: dict[str, object] = {"raise": True, "volts": 48.0}

    def flaky_report() -> dict[str, object]:
        if report_state["raise"]:
            raise RuntimeError("board report glitch")
        return {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}

    monkeypatch.setattr(sim, "battery", lambda: BatteryReading(float(report_state["volts"]), now))
    monkeypatch.setattr(sim, "motor_power", lambda: MotorPowerReading(False, now))
    monkeypatch.setattr(sim, "board_report", flaky_report)

    for v_test in (48.0, 46.23):
        now += 0.1
        report_state["volts"] = v_test
        safe.command(None)
        assert safe.supervisor.battery_cut is not None, f"board_report() exception let {v_test} V clear battery_cut!"
        assert safe.telemetry_error is not None and "board_report" in safe.telemetry_error

    # Once board_report() recovers cleanly without voltage_untrusted, genuine 48.0 V clears the cut.
    now += 0.1
    report_state["raise"] = False
    report_state["volts"] = 48.0
    safe.command(None)
    assert safe.supervisor.battery_cut is None


def test_r17_carbon_r16_4_note_timing_evicts_future_and_backward_clock_timestamps() -> None:
    """CARBON-R16-4: Supervisor.note_timing() uses sensor_age_valid so future-dated entries and
    backward clock steps (including 1e308 -> -1e308) are evicted instead of latching loop_overloaded."""
    sup = Supervisor()
    sup.note_timing(10.0, LIMITS.overload_missed + 1)
    assert sup.loop_overloaded
    sup.note_timing(5.0, 0)
    assert not sup.loop_overloaded and len(sup._misses) == 0

    sup.note_timing(1e308, LIMITS.overload_missed + 1)
    assert sup.loop_overloaded
    sup.note_timing(-1e308, 0)
    assert not sup.loop_overloaded and len(sup._misses) == 0

    # Partial backward jump inside the window evicts future entries at the tail while retaining valid older ones.
    sup.note_timing(1.0, 2)
    sup.note_timing(1.8, LIMITS.overload_missed + 1)
    assert sup.loop_overloaded
    sup.note_timing(1.5, 0)
    assert not sup.loop_overloaded
    assert list(sup._misses) == [(1.0, 2)]



def test_deep_safety_m1_reset_clears_low_since_so_battery_cut_never_drops_running_robot() -> None:
    """Deep W3 m1: Supervisor.reset() observes a fresh charged pack (>= battery_low) and must clear _low_since so a
    subsequent sag into [battery_trip, battery_low) 60+ s later never cuts motor power on a RUNNING robot with zero
    damping period."""
    supervisor = running()
    imu = ImuSample(10.0, UPRIGHT, (0.0, 0.0, 0.0))
    # Pack trips low at t=0.0 -> _low_since = 0.0
    supervisor.filter(0.0, hold(), 0.0, healthy(0.0), ImuSample(0.0, UPRIGHT, (0.0, 0.0, 0.0)), False, True, BatteryReading(40.0, 0.0))
    assert supervisor.tripped and supervisor.mode == Mode.DAMPING
    assert not supervisor.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
    assert supervisor._low_since == 0.0

    # Pack rebounds >= battery_low and operator calls reset() before any command() tick runs battery_cut_due
    assert supervisor.reset(10.0, healthy(10.0), imu, False, True, BatteryReading(44.0, 10.0)) is None
    assert supervisor.mode == Mode.RUNNING and not supervisor.tripped

    # 70 s later, pack sags to 42.0 V (above battery_trip=40.8 V, below battery_low=43.2 V): must NOT cut while RUNNING!
    later = 70.0
    assert not supervisor.battery_cut_due(later, BatteryReading(42.0, later), MotorPowerReading(True, later), voltage_untrusted=False)
    assert supervisor.mode == Mode.RUNNING and supervisor.battery_cut is None
def test_supervisor_blocked_refuses_untrusted_low_pack_alias_and_allows_non_alias_or_high_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R29-1 (S7c): Supervisor.blocked() refuses unproven byte-swap aliases whose swapped voltage is a flat pack
    in [battery_min, battery_low), without falsely blocking proven readings, high-swapped aliases, or non-aliases."""
    from sim.world import SimRobot
    from spec.robot import STAND

    sup = Supervisor(LIMITS)
    # None battery with voltage_untrusted=True does not raise or block via alias check
    assert sup.blocked(None, voltage_untrusted=True) is None
    # Proven reading (voltage_untrusted=False) in alias band is allowed
    assert sup.blocked(BatteryReading(46.23, 0.0), voltage_untrusted=False) is None
    # Unproven alias 46.23 V <-> 38.58 V (< 43.2 V) and 48.80 V <-> 41.15 V (< 43.2 V) MUST block
    ref_4623 = sup.blocked(BatteryReading(46.23, 0.0), voltage_untrusted=True)
    assert ref_4623 is not None and "VOLTS_ORDER" in ref_4623 and "38.6 V" in ref_4623
    ref_4880 = sup.blocked(BatteryReading(48.80, 0.0), voltage_untrusted=True)
    assert ref_4880 is not None and "VOLTS_ORDER" in ref_4880 and "41.1 V" in ref_4880
    # Unproven alias whose swapped voltage is >= battery_low (46.27 V <-> 48.82 V) is allowed
    assert sup.blocked(BatteryReading(46.27, 0.0), voltage_untrusted=True) is None
    # Unproven sub-15 V aliases (46.08 V = 0x1200 <-> 0.18 V, 51.25 V = 0x1405 <-> 13.00 V) MUST also block (OPUS-R30-1)
    ref_4608 = sup.blocked(BatteryReading(46.08, 0.0), voltage_untrusted=True)
    assert ref_4608 is not None and "VOLTS_ORDER" in ref_4608 and "0.2 V" in ref_4608
    ref_5125 = sup.blocked(BatteryReading(51.25, 0.0), voltage_untrusted=True)
    assert ref_5125 is not None and "VOLTS_ORDER" in ref_5125 and "13.0 V" in ref_5125
    # Non-alias (48.00 V = 0x12C0 <-> 491.70 V >= battery_low) is allowed when untrusted without an OOR reason
    assert sup.blocked(BatteryReading(48.00, 0.0), voltage_untrusted=True) is None

    # End-to-end SafeRobot.reset() forwards board_report()["voltage_untrusted"] to Supervisor.blocked()
    sim = SimRobot(body=STAND)
    monkeypatch.setattr(sim, "battery", lambda: BatteryReading(46.23, sim.now()))
    monkeypatch.setattr(sim, "motor_power", lambda: MotorPowerReading(True, sim.now()))
    monkeypatch.setattr(
        sim,
        "board_report",
        lambda: {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None, "voltage_untrusted": True},
    )
    safe = SafeRobot(sim, LIMITS)
    safe.balancing = False
    safe.read()
    refused = safe.reset()
    assert refused is not None and "VOLTS_ORDER" in refused and "38.6 V" in refused


def test_r31_supervisor_untrusted_live_fault_cut_reset_and_wording(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """R31 NEON-R30-1 + OPUS-R30-1(b) + OPUS-R30-2(2):
    - Supervisor._fault(), Supervisor.filter(), Supervisor.battery_cut_due(), and direct Supervisor.reset() enforce
      voltage_untrusted byte-swap checks consistently with Supervisor.blocked() across all 10 flat-pack BE alias bands
      (15.53..38.67 V) and sub-15 V aliases (e.g. 13.00 V -> 51.25 V).
    - Proven-order OOR recovery (`voltage_untrusted_reason` set) refuses stand without blaming VOLTS_ORDER (B4),
      preserves a latched battery_cut, and does not falsely start _low_since on 46.23 V.
    - SafeRobot.reset() explains untrusted >= 43.2 V readings when battery_cut is latched (B3)."""
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.safety import _swapped_low_voltage, _swapped_volts
    from sim.world import SimRobot
    from spec.robot import STAND

    # Helper boundary & non-finite/OOR checks (kills _swapped_volts / _swapped_low_voltage guards)
    assert _swapped_volts(math.nan) is None and _swapped_volts(-1.0) is None and _swapped_volts(700.0) is None
    assert _swapped_low_voltage(math.nan, LIMITS.battery_low) is None
    assert _swapped_low_voltage(700.0, LIMITS.battery_low) is None
    assert _swapped_low_voltage(46.23, LIMITS.battery_low) == pytest.approx(38.58)
    assert _swapped_low_voltage(51.25, LIMITS.battery_trip) == pytest.approx(13.00)
    assert _swapped_low_voltage(48.00, LIMITS.battery_low) is None

    # Direct Supervisor.reset() accepts and enforces voltage_untrusted & voltage_untrusted_reason
    sim_d = SimRobot(body=STAND)
    states_d = {j.name: JointState(0.0, 0.0, 0.0, 25.0, True, (), 1.0) for j in STAND.joints}
    sup_d = Supervisor(LIMITS, STAND.joints)
    ref_direct = sup_d.reset(1.0, states_d, None, False, False, BatteryReading(46.23, 1.0), voltage_untrusted=True)
    assert ref_direct is not None and "VOLTS_ORDER" in ref_direct and "38.6 V" in ref_direct
    assert sup_d.mode == Mode.DAMPING
    ref_oor = sup_d.reset(
        1.0,
        states_d,
        None,
        False,
        False,
        BatteryReading(46.23, 1.0),
        voltage_untrusted=True,
        voltage_untrusted_reason="recent out-of-range reading confirming recovery",
    )
    assert ref_oor is not None and "recent out-of-range" in ref_oor and "VOLTS_ORDER" not in ref_oor
    assert sup_d.reset(1.0, states_d, None, False, False, BatteryReading(46.23, 1.0), voltage_untrusted=False) is None
    assert sup_d.mode == Mode.RUNNING
    # Proven-order OOR recovery in _fault() does NOT falsely blame VOLTS_ORDER on 46.23 V
    sup_d.filter(
        1.01,
        None,
        1.01,
        states_d,
        None,
        False,
        False,
        BatteryReading(46.23, 1.01),
        voltage_untrusted=True,
        voltage_untrusted_reason="recent out-of-range reading confirming recovery",
    )
    assert sup_d.mode == Mode.RUNNING and not sup_d.tripped

    # battery_cut_due(): rebound to 41.15 V BE (48.80 V LE) continues countdown; 38.56 V <-> 41.11 V keeps min();
    # proven-order OOR recovery (voltage_untrusted_reason set) preserves cut without starting a false cut on 46.23 V!
    sup_c = Supervisor(LIMITS)
    assert not sup_c.battery_cut_due(0.0, BatteryReading(46.23, 0.0), voltage_untrusted=True)  # swap 38.58 < 40.8 starts
    assert not sup_c.battery_cut_due(30.0, BatteryReading(48.80, 30.0), voltage_untrusted=True)  # swap 41.15 continues
    assert sup_c.battery_cut_due(60.0, BatteryReading(48.80, 60.0), voltage_untrusted=True)
    assert sup_c.battery_cut is not None
    # Sub-15 V alias 51.25 V (swap 13.00 < 40.8) also starts & fires cut when untrusted
    sup_sub = Supervisor(LIMITS)
    assert not sup_sub.battery_cut_due(0.0, BatteryReading(51.25, 0.0), voltage_untrusted=True)
    assert sup_sub.battery_cut_due(60.0, BatteryReading(51.25, 60.0), voltage_untrusted=True)
    # 38.56 V (< 40.8) whose swap is 41.11 V (>= 40.8, < 43.2) MUST still start _low_since (kills dropping min())
    sup_min = Supervisor(LIMITS)
    assert not sup_min.battery_cut_due(0.0, BatteryReading(38.56, 0.0), voltage_untrusted=True)
    assert sup_min.battery_cut_due(60.0, BatteryReading(38.56, 60.0), voltage_untrusted=True)
    # Proven-order OOR recovery does NOT start a false cut on 46.23 V, yet preserves an existing cut on 44.0 V
    sup_prov = Supervisor(LIMITS)
    assert not sup_prov.battery_cut_due(
        0.0, BatteryReading(46.23, 0.0), voltage_untrusted=True, voltage_untrusted_reason="recent OOR recovery"
    )
    assert not sup_prov.battery_cut_due(
        65.0, BatteryReading(46.23, 65.0), voltage_untrusted=True, voltage_untrusted_reason="recent OOR recovery"
    )
    assert sup_prov.battery_cut is None
    sup_prov.battery_cut = "latched cut"
    assert not sup_prov.battery_cut_due(
        66.0, BatteryReading(44.0, 66.0), voltage_untrusted=True, voltage_untrusted_reason="recent OOR recovery"
    )
    assert sup_prov.battery_cut == "latched cut"

    # End-to-end NEON-R30-1 Probe T: SafeRobot + Monitor stands on BE 43.70 V (LE 46.25 V, vu=True),
    # then steps to BE 38.58 V (LE 46.23 V, vu=True) -> trips immediately and cuts motor power at 60 s!
    class ProbeBus:
        def __init__(self) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.cuts = 0

        def emit_be(self, volts: float) -> None:
            b2 = struct.pack(">H", round(volts * 100))
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    bus_t = ProbeBus()
    mon_t = pb.Monitor(
        bus_t, pb.PowerSource.PACK, lambda: bus_t.now, LIMITS.battery_timeout,
        overcurrent=40.0, answered=True, state_file=tmp_path / "r31-probe-t", verify_every=None,
    )
    sim_t = SimRobot(body=STAND)
    monkeypatch.setattr(sim_t, "now", lambda: bus_t.now)
    monkeypatch.setattr(
        sim_t, "battery", lambda: None if (r := mon_t.poll()) is None else BatteryReading(r.status.battery_voltage, r.time)
    )
    monkeypatch.setattr(
        sim_t, "motor_power", lambda: None if (r := mon_t.poll()) is None else MotorPowerReading(r.status.motor_power_on, r.time)
    )
    monkeypatch.setattr(sim_t, "board_report", mon_t.report)
    cuts = [0]
    monkeypatch.setattr(sim_t, "cut_motor_power", lambda: cuts.__setitem__(0, cuts[0] + 1))
    safe_t = SafeRobot(sim_t, LIMITS)
    safe_t.balancing = False
    safe_t.start()
    bus_t.now = 0.05
    bus_t.emit_be(43.70)  # LE 46.25 V, vu=True -> reset() admits
    safe_t.read()
    assert safe_t.reset() is None and safe_t.supervisor.mode == Mode.RUNNING
    # Step into flat-pack BE alias band 38.58 V (LE 46.23 V, vu=True)
    bus_t.now = 0.10
    bus_t.emit_be(38.58)
    safe_t.read()
    safe_t.command(None)
    assert safe_t.supervisor.mode == Mode.DAMPING and safe_t.supervisor.tripped
    assert "VOLTS_ORDER" in safe_t.supervisor.reason and "38.6 V" in safe_t.supervisor.reason
    for step in range(1, 65):
        bus_t.now = round(0.10 + step * 1.0, 3)
        bus_t.emit_be(38.58)
        safe_t.read()
        safe_t.command(None)
    assert safe_t.supervisor.battery_cut is not None and cuts[0] >= 1

    # Verify all 10 contiguous flat-pack BE alias bands (< 40.8 V -> LE >= 43.2 V) trip _fault() when untrusted
    for raw_be in range(1500, 4080):
        raw_le = ((raw_be & 0xFF) << 8) | (raw_be >> 8)
        v_le = raw_le / 100.0
        if LIMITS.battery_low <= v_le <= LIMITS.battery_max:
            fault = sup_d._fault(
                1.0, 1.0, states_d, None, False, False, BatteryReading(v_le, 1.0), voltage_untrusted=True
            )
            assert fault is not None and "VOLTS_ORDER" in fault, (raw_be / 100.0, v_le, fault)

    # OPUS-R30-2 B3: SafeRobot.reset() explains untrusted >= 43.2 V readings while battery_cut is latched
    sim_b3 = SimRobot(body=STAND)
    rep_b3: dict[str, object] = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None, "voltage_untrusted": True}
    volts_b3 = [48.80]
    monkeypatch.setattr(sim_b3, "battery", lambda: BatteryReading(volts_b3[0], sim_b3.now()))
    monkeypatch.setattr(sim_b3, "motor_power", lambda: MotorPowerReading(True, sim_b3.now()))
    monkeypatch.setattr(sim_b3, "board_report", lambda: dict(rep_b3))
    safe_b3 = SafeRobot(sim_b3, LIMITS)
    safe_b3.supervisor.battery_cut = "battery under 40.8 V 60 s ago: power-clear is refused until the pack reads 43.2 V or more"
    # Alias reading 48.80 V (swap 41.15 V) with VOLTS_ORDER unconfirmed
    msg_alias = safe_b3.reset()
    assert msg_alias is not None and "currently reads 48.8 V" in msg_alias and "41.1 V" in msg_alias and "non-alias" in msg_alias
    # Non-alias 48.00 V with OOR untrusted_reason
    volts_b3[0] = 48.00
    rep_b3["voltage_untrusted_reason"] = "recent out-of-range power-board voltage reading is still confirming recovery (0.8 s of unbroken in-range telemetry required)"
    msg_oor = safe_b3.reset()
    assert msg_oor is not None and "currently reads 48.0 V" in msg_oor and "recent out-of-range" in msg_oor and "VOLTS_ORDER" not in msg_oor
    # Non-alias 48.00 V untrusted without untrusted_reason
    rep_b3.pop("voltage_untrusted_reason")
    msg_gen = safe_b3.reset()
    assert msg_gen is not None and "currently reads 48.0 V" in msg_gen and "currently untrusted" in msg_gen
    # Out-of-range 491.7 V (> battery_max) does NOT emit the in-range alias note
    volts_b3[0] = 491.7
    assert safe_b3.reset() == safe_b3.supervisor.battery_cut
    del sim_d


def test_r32_alias_trip_boundary_40_8_vs_43_2_and_proven_alias_cut() -> None:
    """R32 OPUS-R31-3 (B02) + CARBON-R31-4 #1:
    - Alias readings whose swapped voltage lies in [40.8, 43.2) V (43.68 -> 41.13, 46.24 -> 41.14, 48.80 -> 41.15)
      refuse standing in blocked() without tripping _fault() (kills B02); control 46.20 -> 30.90 trips _fault().
    - Proven (voltage_untrusted=False) alias-band reading 46.23 V (swap 38.58 < 40.8) NEVER starts battery_cut
      and clears an existing battery_cut latch (kills safety.py:704 [AND->True] voltage_untrusted).
    - Explicit volts_order_unproven overrides voltage_untrusted_reason inference across _fault/blocked/cut."""
    from spec.robot import STAND

    states = {j.name: JointState(0.0, 0.0, 0.0, 25.0, True, (), 1.0) for j in STAND.joints}
    sup = Supervisor(LIMITS, STAND.joints)

    # OPUS-R31-3 (kills B02: battery_trip -> battery_low at safety.py:410)
    for v_le in (43.68, 46.24, 48.80):
        bat = BatteryReading(v_le, 1.0)
        assert sup._fault(1.0, 1.0, states, None, False, False, bat, voltage_untrusted=True) is None
        ref = sup.blocked(bat, voltage_untrusted=True)
        assert ref is not None and "VOLTS_ORDER" in ref
    ctrl = sup._fault(1.0, 1.0, states, None, False, False, BatteryReading(46.20, 1.0), voltage_untrusted=True)
    assert ctrl is not None and "VOLTS_ORDER" in ctrl and "30.9 V" in ctrl

    # Orthogonal volts_order_unproven=True + voltage_untrusted_reason set:
    # - 46.20 V (swap 30.90 < 40.8) STILL trips _fault() and names VOLTS_ORDER in blocked()
    # - 48.83 V (swap 48.83 >= 43.2) does NOT trip _fault(), but STILL blocks in blocked() via OOR reason!
    reason = "recent out-of-range power-board voltage reading is still confirming recovery"
    f_both = sup._fault(
        1.0, 1.0, states, None, False, False, BatteryReading(46.20, 1.0),
        voltage_untrusted=True, voltage_untrusted_reason=reason, volts_order_unproven=True,
    )
    assert f_both is not None and "VOLTS_ORDER" in f_both
    b_both_low = sup.blocked(
        BatteryReading(46.23, 1.0),
        voltage_untrusted=True, voltage_untrusted_reason=reason, volts_order_unproven=True,
    )
    assert b_both_low is not None and "VOLTS_ORDER" in b_both_low
    b_both_hi = sup.blocked(
        BatteryReading(48.83, 1.0),
        voltage_untrusted=True, voltage_untrusted_reason=reason, volts_order_unproven=True,
    )
    assert b_both_hi is not None and reason in b_both_hi and "VOLTS_ORDER" not in b_both_hi
    # Proven OOR recovery (volts_order_unproven=False) at 46.20 V neither trips _fault() nor blames VOLTS_ORDER
    assert sup._fault(
        1.0, 1.0, states, None, False, False, BatteryReading(46.20, 1.0),
        voltage_untrusted=True, voltage_untrusted_reason=reason, volts_order_unproven=False,
    ) is None
    b_prov_oor = sup.blocked(
        BatteryReading(46.23, 1.0),
        voltage_untrusted=True, voltage_untrusted_reason=reason, volts_order_unproven=False,
    )
    assert b_prov_oor is not None and reason in b_prov_oor and "VOLTS_ORDER" not in b_prov_oor
    # Proven (voltage_untrusted=False) never trips or cuts even if volts_order_unproven=True is passed directly
    assert sup._fault(
        1.0, 1.0, states, None, False, False, BatteryReading(46.20, 1.0),
        voltage_untrusted=False, volts_order_unproven=True,
    ) is None

    # CARBON-R31-4 #1: proven (voltage_untrusted=False) 46.23 V NEVER starts battery_cut and clears existing latch!
    sup_p = Supervisor(LIMITS)
    assert not sup_p.battery_cut_due(0.0, BatteryReading(46.23, 0.0), voltage_untrusted=False)
    assert not sup_p.battery_cut_due(65.0, BatteryReading(46.23, 65.0), voltage_untrusted=False)
    assert sup_p.battery_cut is None and sup_p._low_since is None
    sup_p.battery_cut = "old cut"
    assert not sup_p.battery_cut_due(66.0, BatteryReading(46.23, 66.0), voltage_untrusted=False)
    assert sup_p.battery_cut is None


def test_r32_latched_volts_order_and_oor_swapped_battery_cut(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """R32 OPUS-R31-2:
    - Wrong-order (>H) PACK readings decoded out of range (e.g. 39.00 V -> 153.75 V, 38/35/30/20/38.41 V)
      start the 60 s countdown and cut motor power even after session VOLTS_ORDER latches.
    - Session-latched Monitor masking an in-range flat pack (e.g. <H 38.45 V or >H 38.58 V = 46.23 V LE
      behind _oor_latched_volts = 491.7 V) still cuts motor power at 60 s via latched_raw_volts.
    - Healthy swapped OOR (48.00 V -> 491.7 V), corrupt OOR (0x0000/0xFFFF/0x0001/NaN/+inf), and proven-board
      OOR (153.75 V with voltage_untrusted=False) never start a false cut or clear an existing latch."""
    import struct

    from lowlevel import powerboard as pb
    from sim.world import SimRobot
    from spec.robot import STAND

    # 1) Direct Supervisor.battery_cut_due() checks on OOR & latched_raw_volts
    for real_be in (39.00, 38.00, 35.00, 30.00, 20.00, 38.41):
        v_le = struct.unpack("<H", struct.pack(">H", round(real_be * 100)))[0] / 100.0
        sup = Supervisor(LIMITS)
        assert not sup.battery_cut_due(0.0, BatteryReading(v_le, 0.0), voltage_untrusted=True)
        assert not sup.battery_cut_due(59.9, BatteryReading(v_le, 59.9), voltage_untrusted=True)
        assert sup.battery_cut_due(60.0, BatteryReading(v_le, 60.0), voltage_untrusted=True)
        assert sup.battery_cut is not None
        # Proven board (voltage_untrusted=False) MUST NOT start cut on OOR reading
        sup_ok = Supervisor(LIMITS)
        assert not sup_ok.battery_cut_due(0.0, BatteryReading(v_le, 0.0), voltage_untrusted=False)
        assert not sup_ok.battery_cut_due(65.0, BatteryReading(v_le, 65.0), voltage_untrusted=False)
        assert sup_ok.battery_cut is None

    # Healthy 48.00 V BE (491.70 V LE) and corrupt OOR (0.0, 655.35, 0.01, NaN, +inf) never start false cut
    for bad_v in (491.70, 0.00, 655.35, 0.01, math.nan, math.inf):
        sup_b = Supervisor(LIMITS)
        assert not sup_b.battery_cut_due(0.0, BatteryReading(bad_v, 0.0), voltage_untrusted=True)
        assert not sup_b.battery_cut_due(65.0, BatteryReading(bad_v, 65.0), voltage_untrusted=True)
        assert sup_b.battery_cut is None
    # Healthy 491.70 V BE NEVER clears an existing battery_cut latch
    sup_hold = Supervisor(LIMITS)
    sup_hold.battery_cut = "latched"
    assert not sup_hold.battery_cut_due(0.0, BatteryReading(491.70, 0.0), voltage_untrusted=True)
    assert sup_hold.battery_cut == "latched"
    # Direct out-of-range latched_raw_volts falls back cleanly to swapped battery.volts (153.75 -> 39.00 V)
    for bad_raw in (0.0, math.nan, 80.0):
        sup_fb = Supervisor(LIMITS)
        assert not sup_fb.battery_cut_due(
            0.0, BatteryReading(153.75, 0.0), voltage_untrusted=True, latched_raw_volts=bad_raw
        )
        assert sup_fb.battery_cut_due(
            60.0, BatteryReading(153.75, 60.0), voltage_untrusted=True, latched_raw_volts=bad_raw
        )
    # Proven board (voltage_untrusted=False) ignores latched_raw_volts on an OOR reading
    sup_ign = Supervisor(LIMITS)
    assert not sup_ign.battery_cut_due(
        0.0, BatteryReading(491.7, 0.0), voltage_untrusted=False, latched_raw_volts=38.5
    )
    assert not sup_ign.battery_cut_due(
        65.0, BatteryReading(491.7, 65.0), voltage_untrusted=False, latched_raw_volts=38.5
    )
    assert sup_ign.battery_cut is None

    # 2) End-to-end Monitor(PACK) + SafeRobot: >H flat pack 39.00 V (153.75 V OOR) latches VOLTS_ORDER at 0.8 s
    #    AND cuts motor power at 60 s!
    class _CutBus:
        def __init__(self) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []

        def emit_le(self, v: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.0, 25.0, True, ())))

        def emit_be(self, v: float) -> None:
            b2 = struct.pack(">H", round(v * 100))
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")))

        def send(self, f: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def _run_e2e(name: str, setup_fn, hold_fn) -> tuple[SafeRobot, pb.Monitor, int]:
        bus = _CutBus()
        mon = pb.Monitor(
            bus, pb.PowerSource.PACK, lambda: bus.now, LIMITS.battery_timeout,
            overcurrent=40.0, answered=True, state_file=tmp_path / name, verify_every=None,
        )
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: bus.now)
        monkeypatch.setattr(
            sim, "battery", lambda: None if (r := mon.poll()) is None else BatteryReading(r.status.battery_voltage, r.time)
        )
        monkeypatch.setattr(
            sim, "motor_power", lambda: None if (r := mon.poll()) is None else MotorPowerReading(r.status.motor_power_on, r.time)
        )
        monkeypatch.setattr(sim, "board_report", mon.report)
        cuts = [0]
        monkeypatch.setattr(sim, "cut_motor_power", lambda: cuts.__setitem__(0, cuts[0] + 1))
        safe = SafeRobot(sim, LIMITS)
        safe.balancing = False
        safe.start()
        setup_fn(bus, safe)
        for _step in range(1, 66):
            bus.now = round(bus.now + 1.0, 3)
            hold_fn(bus)
            safe.read()
            safe.command(None)
        return safe, mon, cuts[0]

    # Scenario A: >H PACK at 39.00 V (153.75 V OOR) from t=0 -> latched at 0.8 s and cuts by 61 s!
    def _setup_be39(bus: _CutBus, safe: SafeRobot) -> None:
        for k in range(1, 20):
            bus.now = round(k * 0.05, 3)
            bus.emit_be(39.00)
            safe.read()
            safe.command(None)

    safe_a, mon_a, cuts_a = _run_e2e("r32-cut-be39", _setup_be39, lambda b: b.emit_be(39.00))
    assert mon_a._oor_latched_volts == pytest.approx(153.75)
    assert safe_a.supervisor.battery_cut is not None and cuts_a >= 1

    # Scenario B1: <H PACK latched at 491.7 V by pre-proof glitch, then real pack drops to 38.45 V -> cuts by 61 s!
    def _setup_latch491(bus: _CutBus, safe: SafeRobot) -> None:
        for k in range(1, 20):
            bus.now = round(k * 0.05, 3)
            bus.emit_be(48.00)  # 491.7 V latches session
            safe.read()
            safe.command(None)

    safe_b1, mon_b1, cuts_b1 = _run_e2e("r32-cut-le3845", _setup_latch491, lambda b: b.emit_le(38.45))
    assert mon_b1._oor_latched_volts == pytest.approx(491.7)
    assert safe_b1.supervisor.battery_cut is not None and cuts_b1 >= 1

    # Scenario B2: >H PACK latched at 491.7 V, then pack drops to 38.58 V (46.23 V LE alias) -> cuts by 61 s!
    safe_b2, mon_b2, cuts_b2 = _run_e2e("r32-cut-be3858", _setup_latch491, lambda b: b.emit_be(38.58))
    assert mon_b2._oor_latched_volts == pytest.approx(491.7)
    assert safe_b2.supervisor.battery_cut is not None and cuts_b2 >= 1

    # Scenario B3 control: latched at 491.7 V, real pack healthy at 48.00 V -> NO false cut!
    safe_b3, mon_b3, cuts_b3 = _run_e2e("r32-cut-ok48", _setup_latch491, lambda b: b.emit_le(48.00))
    assert mon_b3._oor_latched_volts == pytest.approx(491.7)
    assert safe_b3.supervisor.battery_cut is None and cuts_b3 == 0


def test_r32_saferobot_reset_latched_cut_bounds_and_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    """R32 NEON-R31-4 (SF_A1) + CARBON-R31-4 #2 + CARBON-R31-2:
    - SafeRobot.reset() with battery_cut latched returns bare battery_cut for < battery_low readings
      (38.0 V, 0.0 V, -1.0 V) with voltage_untrusted=True (both with and without reason) (kills SF_A1).
    - Returns bare battery_cut when voltage_untrusted=False even at 46.23 V / 48.80 V (kills safety.py:965).
    - Distinguishes low-swap (< 43.2 V) aliases from byte-symmetric / high-swap (>= 43.2 V) aliases."""
    from sim.world import SimRobot
    from spec.robot import STAND

    sim = SimRobot(body=STAND)
    rep: dict[str, object] = {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}
    volts = [38.0]
    monkeypatch.setattr(sim, "battery", lambda: BatteryReading(volts[0], sim.now()))
    monkeypatch.setattr(sim, "motor_power", lambda: MotorPowerReading(True, sim.now()))
    monkeypatch.setattr(sim, "board_report", lambda: dict(rep))
    safe = SafeRobot(sim, LIMITS)
    safe.supervisor.battery_cut = "battery under 40.8 V 60 s ago: power-clear is refused until the pack reads 43.2 V or more"

    # SF_A1: < battery_low readings (38.0 V, 0.0 V, -1.0 V) and None battery with voltage_untrusted=True return bare battery_cut
    for low_v in (38.0, 0.0, -1.0):
        volts[0] = low_v
        rep["voltage_untrusted"] = True
        rep.pop("voltage_untrusted_reason", None)
        assert safe.reset() == safe.supervisor.battery_cut
        rep["voltage_untrusted_reason"] = "recent out-of-range recovery"
        assert safe.reset() == safe.supervisor.battery_cut
    with monkeypatch.context() as mp:
        mp.setattr(sim, "battery", lambda: None)
        assert safe.reset() == safe.supervisor.battery_cut
        mp.setattr(sim, "board_report", lambda: None)
        assert safe.reset() == safe.supervisor.battery_cut

    # CARBON-R31-4 #2: voltage_untrusted=False at >= 43.2 V alias readings returns bare battery_cut
    rep["voltage_untrusted"] = False
    rep.pop("voltage_untrusted_reason", None)
    for trusted_v in (46.23, 48.80, 48.00):
        volts[0] = trusted_v
        assert safe.reset() == safe.supervisor.battery_cut

    # CARBON-R31-2: untrusted low-swap vs high/symmetric alias wording
    rep["voltage_untrusted"] = True
    volts[0] = 48.80  # swap 41.15 < 43.2
    msg_low = safe.reset()
    assert msg_low is not None and "byte-swapped 41.1 V below 43.2 V before VOLTS_ORDER is confirmed" in msg_low
    for sym_v in (46.26, 46.27, 48.83):  # swapped 46.26 / 48.82 / 48.83 >= 43.2
        volts[0] = sym_v
        msg_sym = safe.reset()
        assert msg_sym is not None and "in a byte-swap alias band before VOLTS_ORDER is confirmed" in msg_sym
        assert "which could be a byte-swapped" not in msg_sym


def test_r33_safety_order_unproven_reset_latched_raw_type_and_exact_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R33 NEON-R32-2, NEON-R32-3 (SF_17), CARBON-R32-3 (SF_18..21), CARBON-R32-4:
    - SafeRobot.reset() only blames VOLTS_ORDER on latched battery_cut when order_unproven is True.
    - SafeRobot._board_untrusted() rejects non-numeric/bool latched_raw_volts and accepts int/float cleanly.
    - Exact inclusive 40.80 V and 43.20 V boundaries are pinned across _fault(), blocked(), and battery_cut_due()."""
    from sim.world import SimRobot
    from spec.robot import STAND

    # 1) NEON-R32-2 / CARBON-R32-4: SafeRobot.reset() honors order_unproven=False without blaming VOLTS_ORDER
    sim = SimRobot(body=STAND)
    rep: dict[str, object] = {"voltage_untrusted": True, "volts_order_unproven": False}
    volts = [46.23]
    monkeypatch.setattr(sim, "battery", lambda: BatteryReading(volts[0], sim.now()))
    monkeypatch.setattr(sim, "motor_power", lambda: MotorPowerReading(True, sim.now()))
    monkeypatch.setattr(sim, "board_report", lambda: dict(rep))
    safe = SafeRobot(sim, LIMITS)
    safe.supervisor.battery_cut = "latched battery cut"

    for alias_v in (46.23, 48.83):
        volts[0] = alias_v
        msg = safe.reset()
        assert msg is not None and "but voltage telemetry is currently untrusted" in msg
        assert "VOLTS_ORDER" not in msg and "byte-swapped" not in msg and "alias band" not in msg

    # Control: with volts_order_unproven=True, alias readings blame VOLTS_ORDER while non-alias 48.00 V falls through
    rep["volts_order_unproven"] = True
    volts[0] = 46.23
    msg_unp = safe.reset()
    assert msg_unp is not None and "VOLTS_ORDER" in msg_unp and "38.6 V" in msg_unp
    volts[0] = 48.00
    msg_non = safe.reset()
    assert msg_non is not None and "but voltage telemetry is currently untrusted" in msg_non
    assert "VOLTS_ORDER" not in msg_non

    # 2) SF_17: SafeRobot._board_untrusted() latched_raw_volts type guard (rejects str/bool, accepts int/float)
    for bad_raw in ("38.0", True, False, None, [38.0]):
        untrusted, reason, unproven, raw = SafeRobot._board_untrusted(
            {"voltage_untrusted": True, "latched_raw_volts": bad_raw}
        )
        assert untrusted is True and reason is None and unproven is True and raw is None
    assert SafeRobot._board_untrusted({"voltage_untrusted": True, "latched_raw_volts": 38})[3] == 38.0
    assert isinstance(SafeRobot._board_untrusted({"voltage_untrusted": True, "latched_raw_volts": 38})[3], float)
    assert SafeRobot._board_untrusted({"voltage_untrusted": True, "latched_raw_volts": 38.5})[3] == 38.5
    # End-to-end SafeRobot.command() with malformed latched_raw_volts never crashes battery_cut_due()
    for bad_raw in ("38.0", True):
        rep.clear()
        rep.update({"voltage_untrusted": True, "volts_order_unproven": True, "latched_raw_volts": bad_raw})
        volts[0] = 491.7
        safe.read()
        safe.command(None)

    # 3) CARBON-R32-3 (SF_18..SF_21): exact inclusive 40.80 V (0x0FF0) and 43.20 V (0x10E0) thresholds
    states = {j.name: JointState(0.0, 0.0, 0.0, 25.0, True, (), 1.0) for j in STAND.joints}
    sup = Supervisor(LIMITS, STAND.joints)

    # SF_18: Supervisor._fault() allows exact 40.80 V, trips at 40.79 V
    assert sup._fault(1.0, 1.0, states, None, False, False, BatteryReading(40.80, 1.0)) is None
    assert sup._fault(
        1.0, 1.0, states, None, False, False, BatteryReading(40.80, 1.0), voltage_untrusted=True
    ) is None
    f_low = sup._fault(1.0, 1.0, states, None, False, False, BatteryReading(40.79, 1.0))
    assert f_low is not None and "40.8 V" in f_low

    # SF_19: Supervisor.blocked() allows exact 43.20 V, refuses at 43.19 V
    assert sup.blocked(BatteryReading(43.20, 1.0)) is None
    assert sup.blocked(BatteryReading(43.20, 1.0), voltage_untrusted=True) is None
    b_low = sup.blocked(BatteryReading(43.19, 1.0))
    assert b_low is not None and "43.2 V" in b_low

    # SF_20: Supervisor.battery_cut_due() clears latched battery_cut at exact 43.20 V, holds at 43.19 V
    sup_clear = Supervisor(LIMITS)
    sup_clear.battery_cut = "latched"
    sup_clear._low_since = 0.0
    assert not sup_clear.battery_cut_due(10.0, BatteryReading(43.19, 10.0), voltage_untrusted=False)
    assert sup_clear.battery_cut == "latched" and sup_clear._low_since == 0.0
    assert not sup_clear.battery_cut_due(11.0, BatteryReading(43.20, 11.0), voltage_untrusted=False)
    assert sup_clear.battery_cut is None and sup_clear._low_since is None

    # SF_21: Supervisor.battery_cut_due() does NOT start countdown at exact 40.80 V, starts & cuts at 40.79 V
    sup_trip = Supervisor(LIMITS)
    assert not sup_trip.battery_cut_due(0.0, BatteryReading(40.80, 0.0), voltage_untrusted=False)
    assert not sup_trip.battery_cut_due(65.0, BatteryReading(40.80, 65.0), voltage_untrusted=False)
    assert sup_trip._low_since is None and sup_trip.battery_cut is None
    assert not sup_trip.battery_cut_due(100.0, BatteryReading(40.79, 100.0), voltage_untrusted=False)
    assert sup_trip._low_since == 100.0
    assert sup_trip.battery_cut_due(160.0, BatteryReading(40.79, 160.0), voltage_untrusted=False)
    assert sup_trip.battery_cut is not None





