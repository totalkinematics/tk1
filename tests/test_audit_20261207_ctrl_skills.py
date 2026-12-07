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
