"""Regression tests for 2026-12-07 full audit (slice: tk1-control-skills)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from lowlevel import powerboard as pb
from lowlevel import robstride as rs
from lowlevel.bus import Frame
from lowlevel.hardware import BatteryReading, ImuSample
from lowlevel.robot import JointCommand, JointState, RobotIO
from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
from sim.world import SimRobot
from spec.robot import JOINT_BY_NAME, JOINTS, STAND

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def _healthy(now: float = 1.0) -> dict[str, JointState]:
    return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}


def _hold() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


def _charged(now: float = 1.0, volts: float = 48.0) -> BatteryReading:
    return BatteryReading(volts, now)


def _running(now: float = 1.0) -> Supervisor:
    supervisor = Supervisor()
    imu = ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0))
    assert supervisor.reset(now, _healthy(now), imu, False, True, _charged(now)) is None
    return supervisor


# --- TK1-CTRL-1: Stale frozen torque / NaN must not accumulate overload while silent/unpowered ---


def test_tk1_ctrl_1_stale_high_torque_during_estop_does_not_charge_overload() -> None:
    supervisor = _running(1.0)
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    states = _healthy(1.0)
    states["left_ankle_pitch"] = replace(states["left_ankle_pitch"], torque=25.0, time=1.0)
    # Run one tick loaded, then cut power/feedback and freeze states at t=1.0 for 60 s at 250 Hz
    supervisor.filter(1.0, _hold(), 1.0, states, imu, False, True, _charged(1.0))
    before = supervisor.overload["left_ankle_pitch"]
    for step in range(1, 60 * 250 + 1):
        now = 1.0 + step * 0.004
        supervisor.filter(now, None, now, states, ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)), True, True, _charged(now))
    assert supervisor.overload["left_ankle_pitch"] < 0.05, (
        f"stale silent torque charged overload from {before:.3f} to {supervisor.overload['left_ankle_pitch']:.3f}"
    )
    # Power returns with fresh zero-torque feedback: reset() must succeed
    now = 62.0
    assert supervisor.reset(now, _healthy(now), ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)), False, True, _charged(now)) is None


def test_tk1_ctrl_1_stale_nan_torque_does_not_charge_overload_and_disabled_joint_cools() -> None:
    supervisor = _running(1.0)
    states = _healthy(1.0)
    states["left_knee"] = replace(states["left_knee"], torque=math.nan, time=1.0)
    for step in range(1, 250):
        now = 1.0 + step * 0.004
        supervisor.filter(now, None, now, states, ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)), False, True, _charged(now))
    assert supervisor.overload["left_knee"] == 0.0

    # A joint with fresh feedback in Mode.RESET (enabled=False) cools as zero torque even if torque is nonzero
    supervisor.overload["left_knee"] = 0.5
    for step in range(1, 101):
        now = 2.0 + step * 0.1
        fresh = _healthy(now)
        fresh["left_knee"] = replace(fresh["left_knee"], enabled=False, torque=30.0)
        supervisor.filter(now, None, now, fresh, ImuSample(now, UPRIGHT, (0.0, 0.0, 0.0)), False, True, _charged(now))
    assert supervisor.overload["left_knee"] < 0.5


# --- TK1-CTRL-2: Upper battery voltage check + Monitor.setup_error & power-board faults ---


def test_tk1_ctrl_2_out_of_range_and_overvoltage_battery_never_clears_cut_and_trips() -> None:
    supervisor = _running(1.0)
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    hold = LIMITS.battery_cut_after
    assert not supervisor.battery_cut_due(1.0, BatteryReading(LIMITS.battery_trip - 1.0, 1.0))
    assert supervisor.battery_cut_due(1.0 + hold, BatteryReading(LIMITS.battery_trip - 1.0, 1.0 + hold))
    assert supervisor.battery_cut is not None

    # Wrong VOLTS_ORDER (491.7 V) must NOT clear battery_cut, must block reset(), and must fail battery_missing()
    bad_order = BatteryReading(491.7, 2.0 + hold)
    assert not supervisor.battery_cut_due(2.0 + hold, bad_order)
    assert supervisor.battery_cut is not None
    assert supervisor.blocked(bad_order) is not None
    assert supervisor.battery_missing(2.0 + hold, bad_order) is not None
    assert supervisor.reset(2.0 + hold, _healthy(2.0 + hold), imu, False, False, bad_order) is not None

    # Overvoltage within VOLTS_RANGE (e.g. 62.0 V > 58.0 V limit) must also trip, block reset, and not clear cut
    over = BatteryReading(62.0, 3.0 + hold)
    assert not supervisor.battery_cut_due(3.0 + hold, over)
    assert supervisor.battery_cut is not None
    assert supervisor.blocked(over) is not None
    sup2 = _running(1.0)
    sup2.filter(1.0, _hold(), 1.0, _healthy(1.0), imu, False, True, BatteryReading(62.0, 1.0))
    assert sup2.mode == Mode.DAMPING and "overvoltage" in sup2.reason.lower()
    assert sup2.reset(1.0, _healthy(1.0), imu, False, True, BatteryReading(62.0, 1.0)) is not None


def test_tk1_ctrl_2_saferobot_trips_and_refuses_on_board_setup_error_and_critical_faults(monkeypatch) -> None:
    sim = SimRobot(body=STAND)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None

    # Inject Monitor.setup_error
    report = {"faults": [], "restarts": 1, "setup_error": "wrong VOLTS_ORDER", "key_cycle_owed": None}
    monkeypatch.setattr(sim, "board_report", lambda: dict(report))
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command({j.name: JointCommand(j.default, j.kp, j.kd) for j in STAND.joints})
    assert robot.supervisor.mode == Mode.DAMPING
    assert "setup error" in robot.supervisor.reason.lower()
    refused = robot.reset()
    assert refused is not None and "wrong VOLTS_ORDER" in refused

    # Clear setup_error, inject critical power-board fault
    report["setup_error"] = None
    report["faults"] = ["board overtemperature"]
    refused = robot.reset()
    assert refused is not None and "board overtemperature" in refused

    # Clear fault, stand, then inject 12 V overvoltage mid-run
    report["faults"] = []
    assert robot.reset() is None
    report["faults"] = ["12 V overvoltage"]
    sim.sleep_until(sim.now() + 0.004)
    robot.read()
    robot.command({j.name: JointCommand(j.default, j.kp, j.kd) for j in STAND.joints})
    assert robot.supervisor.mode == Mode.DAMPING
    assert "12 V overvoltage" in robot.supervisor.reason


# --- TK1-CTRL-3: Async CAN round-trip latency during RobotIO._paced() / reenable() ---


def test_tk1_ctrl_3_async_can_reenable_drains_final_round_without_waking_refusal() -> None:
    """With realistic 0.5 ms CAN round-trip latency (< ARM_PACE = 2 ms), SafeRobot.reset() must drain all rounds
    including the final round and succeed on the first stand call with zero unread frames left."""
    sim = SimRobot(body=STAND)
    clock = [0.0]

    class AsyncBus:
        def __init__(self, inner, delay: float = 0.0005) -> None:
            self.inner = inner
            self.delay = delay
            self.inflight: list[tuple[float, Frame]] = []

        def send(self, frame: Frame) -> None:
            self.inner.send(frame)
            for reply in self.inner.receive():
                self.inflight.append((clock[0] + self.delay, reply))

        def receive(self) -> list[Frame]:
            ready, later = [], []
            for t, frame in self.inflight:
                if t <= clock[0] + 1e-12:
                    ready.append(frame)
                else:
                    later.append((t, frame))
            self.inflight = later
            return ready

        def close(self) -> None:
            self.inner.close()

    sim.buses = {k: AsyncBus(bus) for k, bus in sim.buses.items()}
    sim.now = lambda: clock[0]

    def _pace(until: float) -> None:
        if until > clock[0]:
            clock[0] = until

    sim.pace = _pace

    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    # Simulate power cut + recovery: drop all actuators to RESET and clear cached watchdogs
    for node in sim.actuators.values():
        node.mode = rs.Mode.RESET
        node.can_timeout = 0.0
    robot._io.watchdogs.clear()
    clock[0] += 0.2
    assert robot.reset() is None
    unread = {k: len(bus.inflight) for k, bus in sim.buses.items() if bus.inflight}
    assert unread == {}, f"unread replies left in CAN RX queues: {unread}"


# --- TK1-CTRL-7: Truncated Type 21 fault frame must not clear active drive faults ---


def test_tk1_ctrl_7_truncated_fault_frame_rejected_and_preserves_active_fault() -> None:
    short = Frame((rs.Type.FAULT << 24) | (31 << 8) | 0xFD, b"")
    with pytest.raises(ValueError, match="8 data bytes"):
        rs.parse_fault_frame(short)

    sim = SimRobot(body=STAND)
    io = RobotIO(sim, STAND.joints)
    joint = JOINT_BY_NAME["left_shoulder_pitch"]
    sim.buses[joint.can_bus]._inbox.append(rs.fault_frame(0xFD, joint.can_id, ("overvoltage",)))
    io.read()
    assert "overvoltage" in io.states[joint.name].faults

    # Inject a 0-byte truncated Type 21 frame: must NOT wipe "overvoltage" and MUST increment bad_frames
    bad_before = io.bad_frames
    sim.buses[joint.can_bus]._inbox.append(Frame((rs.Type.FAULT << 24) | (joint.can_id << 8) | 0xFD, b""))
    io.read()
    assert "overvoltage" in io.states[joint.name].faults
    assert io.bad_frames == bad_before + 1


# --- tk1-power-bom-docs-8: Named current bit-slice constant in powerboard.py ---


def test_powerboard_current_slice_constant_supports_all_v13_layouts(monkeypatch) -> None:
    # Default (bits 8..23, 16-bit)
    assert hasattr(pb, "CURRENT_SLICE")
    status = pb.Status(48.0, 48.0, 12.34, 30.0, True, ())
    frame = pb.status_frame(status)
    parsed = pb.parse_status(frame)
    assert parsed is not None and parsed.current == pytest.approx(12.34)

    # Manual V1.3 header layout: 0x03AA____ (POWER_ID in bits 23..16, 16-bit current in bits 15..0)
    monkeypatch.setattr(pb, "CURRENT_SLICE", (0, 0xFFFF))
    v13_frame = Frame((pb.Type.STATUS << 24) | (pb.POWER_ID << 16) | 1234, frame.data)
    parsed_v13 = pb.parse_status(v13_frame)
    assert parsed_v13 is not None and parsed_v13.current == pytest.approx(12.34)

    # 8-bit field layout in bits 16..23
    monkeypatch.setattr(pb, "CURRENT_SLICE", (16, 0xFF))
    f8 = Frame((pb.Type.STATUS << 24) | (55 << 16) | (0xFE << 8) | pb.POWER_ID, frame.data)
    parsed_8 = pb.parse_status(f8)
    assert parsed_8 is not None and parsed_8.current == pytest.approx(0.55)


# --- TK1-CTRL-5: sysid.bench Type 21 fault, Mode.RESET, relaxed before ENABLE, KeyboardInterrupt in run_guarded ---


def test_tk1_ctrl_5_run_profile_stops_on_type21_fault_and_mode_reset_and_sends_relaxed_before_enable() -> None:
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    # 1. relaxed before ENABLE
    node = SimActuator(14, RS03)
    bus = LocalBus([node])
    clock = [0.0]
    bench.run_profile(
        bus, 14, RS03, bench.hold_profile(RS03, 2.0, 0.02), 0.02, lambda: clock[0], lambda t: clock.__setitem__(0, t)
    )
    kinds = [rs.Type(f.can_id >> 24) for f in bus.sent]
    enable_idx = kinds.index(rs.Type.ENABLE)
    assert kinds[enable_idx - 1] == rs.Type.CONTROL, f"expected relaxed CONTROL right before ENABLE, got {kinds[: enable_idx + 1]}"
    before_cmd = rs.parse_control(bus.sent[enable_idx - 1], RS03.can)
    assert before_cmd.kp == 0.0 and before_cmd.kd == 0.0 and abs(before_cmd.torque) < 1e-3

    # 2. Type 21 overvoltage fault frame stops run_profile immediately
    node2 = SimActuator(14, RS03)

    class InjectFaultBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.ticks = 0

        def receive(self) -> list[Frame]:
            frames = super().receive()
            self.ticks += 1
            if self.ticks == 5:
                frames.append(rs.fault_frame(bench.HOST_CAN_ID, 14, ("overvoltage",)))
            return frames

    bus2 = InjectFaultBus([node2])
    clock2 = [0.0]
    with pytest.raises(bench.ProfileStopped, match="overvoltage"):
        bench.run_profile(
            bus2, 14, RS03, bench.hold_profile(RS03, 2.0, 1.0), 1.0, lambda: clock2[0], lambda t: clock2.__setitem__(0, t)
        )

    # 3. Silent drop to Mode.RESET stops run_profile immediately
    node3 = SimActuator(14, RS03)

    class DropToResetBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.count = 0

        def send(self, frame: Frame) -> None:
            if frame.can_id >> 24 == rs.Type.CONTROL:
                self.count += 1
                if self.count == 5:
                    node3.mode = rs.Mode.RESET
            super().send(frame)

    bus3 = DropToResetBus([node3])
    clock3 = [0.0]
    with pytest.raises(bench.ProfileStopped, match="RESET"):
        bench.run_profile(
            bus3, 14, RS03, bench.hold_profile(RS03, 2.0, 1.0), 1.0, lambda: clock3[0], lambda t: clock3.__setitem__(0, t)
        )


def test_tk1_ctrl_5_run_guarded_stops_on_type21_and_catches_ctrl_c_and_sends_relaxed_before_enable() -> None:
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from sysid import bench

    joint = bench.JOINT_BY_CODE["LA1"]
    node = SimActuator(joint.can_id, joint.actuator)
    bus = LocalBus([node])
    clock = [0.0]
    rows, stopped = bench.run_guarded(
        bus, bench.nudge_guard(joint), bench.nudge_angle, 0.02, lambda: clock[0], lambda t: clock.__setitem__(0, t)
    )
    assert stopped is None and rows
    kinds = [rs.Type(f.can_id >> 24) for f in bus.sent]
    enable_idx = kinds.index(rs.Type.ENABLE)
    assert kinds[enable_idx - 1] == rs.Type.CONTROL

    # Type 21 fault in run_guarded
    node2 = SimActuator(joint.can_id, joint.actuator)

    class InjectFaultBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.calls = 0

        def receive(self) -> list[Frame]:
            frames = super().receive()
            self.calls += 1
            if self.calls == 6:
                frames.append(rs.fault_frame(bench.HOST_CAN_ID, joint.can_id, ("driver chip fault",)))
            return frames

    bus2 = InjectFaultBus([node2])
    clock2 = [0.0]
    rows2, stopped2 = bench.run_guarded(
        bus2, bench.nudge_guard(joint), bench.nudge_angle, 1.0, lambda: clock2[0], lambda t: clock2.__setitem__(0, t)
    )
    assert stopped2 is not None and "driver chip fault" in stopped2 and rows2

    # KeyboardInterrupt returns partial rows and reason instead of losing log
    node3 = SimActuator(joint.can_id, joint.actuator)
    bus3 = LocalBus([node3])
    clock3 = [0.0]
    steps = [0]

    def interrupting_wait(until: float) -> None:
        clock3[0] = until
        steps[0] += 1
        if steps[0] == 10:
            raise KeyboardInterrupt

    rows3, stopped3 = bench.run_guarded(
        bus3, bench.nudge_guard(joint), bench.nudge_angle, 1.0, lambda: clock3[0], interrupting_wait
    )
    assert rows3 and stopped3 is not None and "interrupted" in stopped3
    assert node3.mode == rs.Mode.RESET


# --- TK1-CTRL-8: daemon_released fails closed on resistor_hot=None; bridge_released late release ---


def test_tk1_ctrl_8_daemon_released_fails_closed_and_bridge_late_release_is_not_resistor_hot() -> None:
    from sysid import bench

    class FakeLink:
        def __init__(self, reply) -> None:
            self.reply = reply

        def call(self, method: str):
            return self.reply

    assert bench.daemon_released(FakeLink({"emergency_stop": False, "resistor_hot": None}))() is False
    assert bench.daemon_released(FakeLink({"emergency_stop": False}))() is False
    assert bench.daemon_released(FakeLink({"emergency_stop": False, "resistor_hot": False}))() is True
    with pytest.raises(pb.ResistorHot):
        bench.daemon_released(FakeLink({"emergency_stop": False, "resistor_hot": True}))()

    # Late e-stop release with cool resistor must return False (timeout), NOT falsely raise ResistorHot
    t = [0.0]

    class LateReleaseReader:
        def estop(self) -> bool:
            return t[0] < 0.98

        def resistor_hot(self) -> bool:
            return False

    assert bench.bridge_released(LateReleaseReader(), lambda: t[0], lambda dt: t.__setitem__(0, t[0] + dt), wait=1.0) is False


# --- TK1-CTRL-9: bench validation (set-id range, set_zero NaN, sweep/hold seconds & torque) ---


def test_tk1_ctrl_9_bench_validation_guards() -> None:
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    with pytest.raises(ValueError, match="1 to 127"):
        bench.set_id(LocalBus([]), 14, 254)
    with pytest.raises(ValueError, match="1 to 127"):
        bench.set_id(LocalBus([]), 14, 0)

    parser = bench.build_parser()
    for bad in (
        "set-id --from 14 --to 254",
        "set-id --from 14 --to 0",
        "hold --id 14 --model RS03 --torque nan --seconds 1",
        "hold --id 14 --model RS03 --torque 5 --seconds 0",
        "sweep --id 14 --model RS03 --free-output --seconds -1",
        "step --id 14 --model RS03 --seconds nan",
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(bad.split()))

    with pytest.raises(ValueError):
        bench.sweep_angle(0.0, 0.0)
    with pytest.raises(ValueError):
        bench.hold_profile(RS03, math.nan, 1.0)

    # set_zero with NaN readback must raise ZeroFailed
    clock = [0.0]

    class NanAfterBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.reads = 0

        def receive(self) -> list[Frame]:
            frames = super().receive()
            out = []
            for f in frames:
                if f.can_id >> 24 == rs.Type.READ_PARAM:
                    _, param, _ = rs.parse_param(f)
                    if param == rs.Param.MECH_POS:
                        self.reads += 1
                        if self.reads == 2:
                            import struct

                            f = Frame(f.can_id, struct.pack("<H2xf", rs.Param.MECH_POS, math.nan))
                out.append(f)
            return out

    node_ok = SimActuator(14, RS03)
    with pytest.raises(bench.ZeroFailed):
        bench.set_zero(NanAfterBus([node_ok]), 14, lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s))


# --- TK1-CTRL-10: ServoBus thread safety & dead non-gripper servo faults ---


def test_tk1_ctrl_10_servobus_records_dead_neck_servo_and_has_port_lock(monkeypatch) -> None:
    import sys
    import types

    from lowlevel import feetech
    from tests.test_neon_2026_12_control_m6 import HalfDuplex

    # Only servo 3 (left_gripper) is present; servo 1 (neck_pan) is unplugged
    port = HalfDuplex(3)
    fake = types.ModuleType("serial")
    fake.Serial = lambda *a, **k: port
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null",
        {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)},
        period=0.001,
        eeprom_settle=0.0,
    )
    try:
        assert hasattr(bus, "_port_lock")
        assert "neck_pan" in bus.faults, f"dead neck servo must be recorded in faults, got {bus.faults}"
        assert "left_gripper" not in bus.faults
    finally:
        bus.close()


# --- TK1-CTRL-11: imu_bridge.ino reset debounce, rcExpireNow in retry loop, 5-field RcInput, TX guard ---


def test_tk1_ctrl_11_imu_bridge_firmware_hardening() -> None:
    from pathlib import Path

    sketch = (
        Path(__file__).resolve().parent.parent / "lowlevel" / "firmware" / "imu_bridge" / "imu_bridge.ino"
    ).read_text()
    assert "volatile RcInput rc = {0, 0, 0, false, false};" in sketch
    assert "Serial.availableForWrite() >= (int)sizeof(packet)" in sketch
    loop = sketch[sketch.index("void loop()") :]
    assert "resetStopInputs();" in loop
    assert "rcExpireNow();" in loop[loop.index("while (!enableReports())") :]


# --- TK1-CTRL-13 / CROSS-16: sysid/fit.py finite check and trained_model_drift printout ---


def test_tk1_ctrl_13_fit_rejects_nonfinite_and_main_prints_model_drift(tmp_path, capsys) -> None:
    import numpy as np

    from sysid import fit as fitting

    t = np.linspace(0.0, 2.0, 400)
    vel = np.sin(2.0 * np.pi * t)
    trq = np.cos(2.0 * np.pi * t)
    vel_nan = vel.copy()
    vel_nan[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fitting.fit(t, trq, vel_nan)
    trq_nan = trq.copy()
    trq_nan[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fitting.fit(t, trq_nan, vel)

    # Verify main() prints trained_model_drift() when drift exists
    from spec.actuators import RS02
    from sysid import bench
    from tests.test_bench import Rig

    rig = Rig(14, RS02)
    rows = bench.run_profile(rig.bus, 14, RS02, bench.step_profile(RS02), 8.0, rig.now, rig.sleep_until)
    log_path = tmp_path / "step.csv"
    bench.write_log(rows, log_path)
    fitting.main([str(log_path), "--model", "RS02"], models_json=tmp_path / "out.json")
    out = capsys.readouterr().out
    assert "trained model drift" in out


# --- TK1-CTRL-15 & CROSS-15: OnnxPolicy warmup, single can4 poll, Recorder numeric chunk sort, wheels probe, gait_forward ---


def test_tk1_ctrl_15_and_cross_15_runtime_improvements(tmp_path) -> None:
    import numpy as np

    from lowlevel import log, real
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.robot import WHEELS

    # 1. Numeric chunk sort: chunk10000 after chunk9999
    for idx in (9999, 10000):
        np.savez(
            tmp_path / f"chunk{idx:04d}.npz",
            columns=np.array(["time"]),
            data=np.array([[float(idx)]], dtype=np.float32),
            time=np.array([float(idx)], dtype=np.float64),
        )
    _, data = log.load(tmp_path)
    assert list(data[:, 0]) == [9999.0, 10000.0]

    # 2. lower: stand probes powered wheels (19, 29) as well as legs (11, 21)
    wheel_buses = {
        joint.can_bus: LocalBus([SimActuator(joint.can_id, joint.actuator)]) for joint in WHEELS.lower_joints
    }
    with pytest.raises(RuntimeError, match="lower: stand.*wheels answer"):
        real.choose_body(wheel_buses, "stand", True, sleep=lambda _s: None)

    # 3. Single can4 poll per tick in RealHardware
    from tests.test_power_recovery import Clock, FakeBoard

    board, clock = FakeBoard(), Clock()
    polls = [0]
    real_receive = board.receive

    def counting_receive():
        polls[0] += 1
        return real_receive()

    board.receive = counting_receive
    hw = object.__new__(real.RealHardware)
    hw._power = board
    hw._board = pb.Monitor(board, pb.PowerSource.PACK, clock.now, silence=3.0, overcurrent=40.0)
    clock.time = 0.5
    board.report(48.0, motor_power=True)
    assert hw.motor_power() is not None
    assert hw.battery() is not None
    assert polls[0] == 1, f"expected 1 can4 poll per tick, got {polls[0]}"

    # 4. CROSS-15: gait_forward in RealConfig and config/robot.yaml
    shipped = real.RealConfig.load()
    assert hasattr(shipped, "gait_forward") and shipped.gait_forward == pytest.approx(1.07)
    cfg_path = tmp_path / "robot.yaml"
    cfg_path.write_text("gait_forward: 1.12\n")
    assert real.RealConfig.load(cfg_path).gait_forward == pytest.approx(1.12)
    for bad in ("true", "0.2", "2.0", ".nan"):
        cfg_path.write_text(f"gait_forward: {bad}\n")
        with pytest.raises(real.ConfigError, match="gait_forward"):
            real.RealConfig.load(cfg_path)


# --- TK1-CTRL-4 / tk1-skills-mcp-1 / CROSS-04: rpc_stand epoch guard & _halt() safety trip preservation ---


def test_tk1_ctrl_4_rpc_stand_checks_epoch_and_halt_never_clears_trip() -> None:
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from skills.robot import Robot, Stopped

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        stood = daemon.call("stand", {})
        assert stood["ok"]
        epoch1 = stood["epoch"]
        assert daemon.stop_count == 0
        # Inject a safety trip (moves epoch without incrementing stop_count)
        daemon.loop.robot.supervisor.trip("LA1 left_shoulder_pitch: blocked")
        status = daemon.call("status", {})
        assert status["safety"] == "damping" and status["epoch"] == epoch1 + 1
        assert status["stop_count"] == 0

        # A closing stand passing old stop_count AND old epoch MUST be refused!
        refused = daemon.call("stand", {"stop_count": 0, "epoch": epoch1})
        assert not refused["ok"]
        after = daemon.call("status", {})
        assert after["safety"] == "damping" and "blocked" in after["fault"]

        # And Robot._halt() inside a running skill must NOT clear a trip that arrived mid-skill
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        base_status = daemon.call("status", {})
        robot._skill.base = {
            "stop_count": base_status["stop_count"],
            "epoch": base_status["epoch"],
            "running": True,
        }
        robot._skill.depth = 1
        try:
            daemon.loop.robot.supervisor.trip("LA1 left_shoulder_pitch: blocked")
            import numpy as np

            with pytest.raises(Stopped):
                robot._halt("stopped: camera missed", np.zeros(2))
            after2 = daemon.call("status", {})
            assert after2["safety"] == "damping" and "blocked" in after2["fault"]
        finally:
            robot._skill.base = None
            robot._skill.depth = 0
    finally:
        daemon.stop()


# --- TK1-CTRL-6: Daemon rpc_set_payload NaN refusal, rpc_status strict JSON & NaN-safe hottest ---


def test_tk1_ctrl_6_daemon_nan_payload_refusal_and_strict_json_status(monkeypatch) -> None:
    import json

    from lowlevel.daemon import Daemon

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        assert daemon.call("stand", {})["ok"]
        daemon.step(5)

        # 1. NaN from weigh() must be refused, NOT clamped to MAX_PAYLOAD_KG (0.5 kg)
        monkeypatch.setattr(daemon.loop, "weigh", lambda side: math.nan)
        reply = daemon.call("set_payload", {"side": "left"})
        assert not reply["ok"]
        assert "left" not in daemon.loop.targets.payload
        json.dumps(reply, allow_nan=False)

        # 2. NaN temperature on first joint must NOT hide a hot joint or break strict JSON
        names = [j.name for j in STAND.joints]
        first, second = names[0], names[1]
        daemon.loop.robot.states[first] = replace(
            daemon.loop.robot.states[first], temperature=math.nan, position=math.nan, torque=math.nan
        )
        daemon.loop.robot.states[second] = replace(daemon.loop.robot.states[second], temperature=105.0)
        sim.battery_volts = math.nan
        status = daemon.call("status", {})
        assert status["hottest_joint"]["name"] == second
        assert status["hottest_joint"]["celsius"] == pytest.approx(105.0)
        assert status["battery_volts"] is None
        assert status["joints"][first]["angle"] is None
        json.dumps(status, allow_nan=False)
    finally:
        daemon.stop()


# --- TK1-CTRL-12: _start_realtime cleanup on loop.start() failure + bounded _Handler line reads ---


def test_tk1_ctrl_12_realtime_start_cleanup_and_bounded_rpc_handler(monkeypatch) -> None:
    import json
    import socket

    from lowlevel.daemon import MAX_RPC_LINE, Daemon, Server
    from lowlevel.realtime import Scheduling

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False, scheduling=Scheduling(required=False))
    monkeypatch.setattr(daemon.loop, "start", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        daemon.start(threaded=True)
    assert daemon._thread is None, "failed _start_realtime must unblock and join the control thread"

    # Bounded line read in _Handler rejects oversized lines cleanly without unbounded buffering
    sim2 = SimRobot(body=STAND)
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    import threading

    server = Server(daemon2, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"x" * (MAX_RPC_LINE + 128) + b"\n")
            data = sock.recv(4096)
            assert data
            reply = json.loads(data.decode())
            assert "error" in reply
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        daemon2.stop()


# --- TK1-CTRL-14 / CROSS-10 / CROSS-15: rpc_status exposes grip_targets and gait_forward ---


def test_tk1_ctrl_14_and_cross_15_daemon_status_exposes_grip_targets_and_gait_forward() -> None:
    from lowlevel.daemon import Daemon

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        assert daemon.call("stand", {})["ok"]
        daemon.step(5)
        sim.set_servo("left_gripper", 0.5)
        daemon.step(50)
        assert daemon.call("set_servos", {"angles": {"left_gripper": 0.3}})["ok"]
        assert daemon.call("set_held", {"side": "left", "width": 0.04})["ok"]
        status = daemon.call("status", {})
        assert status["grip_targets"] == {"left": pytest.approx(0.3)}
        assert "gait_forward" in status and status["gait_forward"] == pytest.approx(1.07)
    finally:
        daemon.stop()


# --- tk1-skills-mcp-2 (control layer): synchronized per-joint arm slewing ---


def test_tk1_skills_mcp_2_control_loop_synchronizes_arm_joint_slewing() -> None:
    from lowlevel.control import ControlLoop

    sim = SimRobot(body=STAND)
    loop = ControlLoop(sim, policy=None, balancing=False)
    loop.start()
    assert loop.stand() is None
    loop.run(0.05)
    start = {j.name: loop._arm_now[j.name] for j in STAND.joints if j.name.startswith("right_")}
    # Move shoulder_pitch by -0.15 rad and elbow by -0.45 rad (1:3 ratio, well inside joint ranges)
    goal = dict(start)
    goal["right_shoulder_pitch"] = start["right_shoulder_pitch"] - 0.15
    goal["right_elbow"] = start["right_elbow"] - 0.45
    loop.targets.arms.update(goal)
    # After 0.15 s (halfway through the 0.30 s move at ARM_SPEED=1.5), BOTH joints must be ~50% done (not 100% / 50%!)
    loop.run(0.15)
    frac_sh = (loop._arm_now["right_shoulder_pitch"] - start["right_shoulder_pitch"]) / -0.15
    frac_el = (loop._arm_now["right_elbow"] - start["right_elbow"]) / -0.45
    assert frac_sh == pytest.approx(frac_el, abs=0.05), (
        f"arm joints unsynchronized: shoulder {frac_sh:.2f} vs elbow {frac_el:.2f}"
    )
    assert 0.35 < frac_sh < 0.65


# --- tk1-skills-mcp-15: IK nullspace fix recovers chassis-clashed workspace targets ---


def test_tk1_skills_mcp_15_ik_nullspace_recovers_chassis_clashed_targets() -> None:
    import numpy as np

    from skills import kinematics
    from skills.robot import grasp_plan
    from spec.robot import ARM_JOINTS

    hang = {j.name: j.default for j in ARM_JOINTS if j.name.startswith("left_")}
    # Close-in table targets where `pointing` previously fought `clash` in the 1-DOF nullspace and trapped solve()
    recovered = [(0.14, 0.04, 0.125), (0.18, 0.04, 0.075)]
    for target in recovered:
        plan = grasp_plan("left", np.array(target), 0.04, hang)
        assert plan is not None, f"expected close-in target {target} to be recovered"
        for step in plan:
            assert not kinematics.arm_in_torso("left", hang | step, kinematics.aim(0.04))


# --- tk1-skills-mcp-7: Head/phone keep-out, jaw tip check, and transition path collision guard ---


def test_tk1_skills_mcp_7_head_keepout_jaw_tip_and_transition_path_collision() -> None:
    import numpy as np

    from skills import kinematics
    from skills.robot import carry_pose, grasp_plan
    from spec.kinematics import link_transforms
    from spec.robot import ARM_JOINTS

    hang = {j.name: j.default for j in ARM_JOINTS if j.name.startswith("left_")}

    # 1. Head / RealSense / iPhone keep-out box must reject targets on the head and phone
    assert kinematics.solve("left", np.array([0.08, 0.0, 0.50]), hang) is None
    assert kinematics.solve("left", np.array([0.05, 0.0, 0.55]), hang) is None

    # 2. Fixed jaw tip (past GRIP_OFFSET) entering the torso chassis must be caught by arm_in_torso
    tip_only = hang | {
        "left_shoulder_pitch": -0.7,
        "left_shoulder_roll": 0.15,
        "left_arm_yaw": -1.4,
        "left_elbow": -2.1,
        "left_wrist_roll": 2.5,
    }
    poses = link_transforms(tip_only)
    low, high = kinematics.CHASSIS
    grip = (poses["left_hand"] @ kinematics.GRIP_OFFSET)[:3]
    tip = (poses["left_hand"] @ kinematics.FIXED_JAW_TIP)[:3]
    assert float(np.linalg.norm(np.maximum(np.maximum(low - grip, grip - high), 0.0))) > 0.035
    assert float(np.linalg.norm(np.maximum(np.maximum(low - tip, tip - high), 0.0))) < 0.018
    assert kinematics.arm_in_torso("left", tip_only, kinematics.GRIP_OFFSET)

    # 3. Accepted grasp plans must have directly clear vertical steps and clear (or detoured) transit moves
    tuck = carry_pose("left")
    for target in ((0.14, 0.16, 0.025), (0.18, 0.08, 0.025), (0.22, 0.04, 0.075), (0.18, 0.12, 0.025)):
        plan = grasp_plan("left", np.array(target), 0.04, hang)
        if plan is not None:
            grip_off = kinematics.aim(0.04)
            for a, b in zip(plan, plan[1:], strict=False):
                assert not kinematics.path_in_torso("left", a, b, grip_off), f"step collision at {target}"
            carry = carry_pose("left", plan[-1]["left_wrist_roll"])
            assert kinematics.transit_clear("left", tuck, plan[0], grip_off)
            assert kinematics.transit_clear("left", plan[-1], carry, grip_off)


# --- tk1-skills-mcp-3: MAX_WIDTH matches SO-101 open jaw clearance & picks MAX_WIDTH box cleanly ---


@pytest.mark.slow
def test_tk1_skills_mcp_3_max_width_fits_so101_jaws_and_picks_box_cleanly() -> None:
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.robot import GRIP_OPEN, MAX_WIDTH, Robot
    from spec.kinematics import link_transforms
    from spec.robot import FIXED_JAW_FACE

    # 1. Geometric clearance check at GRIP_OPEN: both fixed and moving jaws must clear a MAX_WIDTH object
    poses = link_transforms({"left_gripper": GRIP_OPEN})
    hand_to_finger = np.linalg.inv(poses["left_hand"]) @ poses["left_finger"]
    mov_bot_x = float((hand_to_finger @ np.array([-0.0040, 0.0, -0.064, 1.0]))[0])
    aim_x = float(kinematics.aim(MAX_WIDTH)[0])
    fixed_gap = (aim_x - MAX_WIDTH / 2.0) - FIXED_JAW_FACE
    moving_gap = mov_bot_x - (aim_x + MAX_WIDTH / 2.0)
    assert fixed_gap >= 0.005, f"fixed-jaw clearance {fixed_gap * 1000:.1f} mm too small for MAX_WIDTH={MAX_WIDTH}"
    assert moving_gap >= 0.005, f"moving-jaw clearance {moving_gap * 1000:.1f} mm too small for MAX_WIDTH={MAX_WIDTH}"

    # 2. MuJoCo pick of a square box of width MAX_WIDTH must lift cleanly without tripping arm_blocked
    table_top = 0.55
    table = Prop("table", "box", (0.2, 0.35, table_top / 2), (0.35, 0.0, table_top / 2), 20.0, fixed=True)
    item = Prop("item", "box", (MAX_WIDTH / 2, MAX_WIDTH / 2, 0.04), (0.25, 0.13, table_top + 0.04), 0.15)
    sim = SimRobot(body=STAND, props=(table, item))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        picked = robot.pick(0.25, 0.13, table_top + 0.04 - STAND.base_height, width=MAX_WIDTH)
        assert picked.ok, picked.detail
        assert sim.prop_position("item")[2] > table_top + 0.04 + 0.03
        # Wider than MAX_WIDTH must be refused up front
        too_wide = robot.pick(0.25, 0.13, table_top + 0.04 - STAND.base_height, width=MAX_WIDTH + 0.01)
        assert not too_wide.ok
    finally:
        daemon.stop()


# --- tk1-skills-mcp-20: tools/arm_poses.py sweeps place_plan at z + DROP ---


def test_tk1_skills_mcp_20_arm_poses_sweeps_place_plan_at_drop_height() -> None:
    import numpy as np

    from skills.robot import DROP, grasp_plan, place_plan
    from tools import arm_poses

    target = (0.22, 0.2, 0.155)
    records = arm_poses.plan_target(target)
    place_records = [r for r in records if r["step"].startswith("place ")]
    assert place_records
    point = np.array(target, dtype=float)
    grasp = grasp_plan(arm_poses.SIDE, point, arm_poses.WIDTH, arm_poses.start_pose())
    assert grasp is not None
    expected = place_plan(arm_poses.SIDE, point + np.array([0.0, 0.0, DROP]), arm_poses.WIDTH, grasp[-1])
    assert expected is not None and len(place_records) == len(expected)
    for rec, exp in zip(place_records, expected, strict=True):
        for name, angle in exp.items():
            assert rec["pose"][name] == pytest.approx(angle, abs=1e-6)
