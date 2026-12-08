"""The supervisor's rules, each exercised without a robot, then once more on the simulated one."""

from __future__ import annotations

import math
import threading
from dataclasses import replace

import pytest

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

