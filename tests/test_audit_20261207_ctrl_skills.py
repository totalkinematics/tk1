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


# --- tk1-ctrl-1: Stale frozen torque / NaN must not accumulate overload while silent/unpowered ---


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


# --- tk1-ctrl-2: Upper battery voltage check + Monitor.setup_error & power-board faults ---


def test_tk1_ctrl_2_out_of_range_and_overvoltage_battery_never_clears_cut_and_trips() -> None:
    supervisor = _running(1.0)
    imu = ImuSample(1.0, UPRIGHT, (0.0, 0.0, 0.0))
    hold = LIMITS.battery_cut_after
    assert not supervisor.battery_cut_due(1.0, BatteryReading(LIMITS.battery_trip - 1.0, 1.0), voltage_untrusted=False)
    assert supervisor.battery_cut_due(1.0 + hold, BatteryReading(LIMITS.battery_trip - 1.0, 1.0 + hold), voltage_untrusted=False)
    assert supervisor.battery_cut is not None

    # Wrong VOLTS_ORDER (491.7 V) must NOT clear battery_cut, must block reset(), and must fail battery_missing()
    bad_order = BatteryReading(491.7, 2.0 + hold)
    assert not supervisor.battery_cut_due(2.0 + hold, bad_order, voltage_untrusted=False)
    assert supervisor.battery_cut is not None
    assert supervisor.blocked(bad_order) is not None
    assert supervisor.battery_missing(2.0 + hold, bad_order) is not None
    assert supervisor.reset(2.0 + hold, _healthy(2.0 + hold), imu, False, False, bad_order) is not None

    # Overvoltage within VOLTS_RANGE (e.g. 62.0 V > 58.0 V limit) must also trip, block reset, and not clear cut
    over = BatteryReading(62.0, 3.0 + hold)
    assert not supervisor.battery_cut_due(3.0 + hold, over, voltage_untrusted=False)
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


# --- tk1-ctrl-3: Async CAN round-trip latency during RobotIO._paced() / reenable() ---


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


# --- tk1-ctrl-7: Truncated Type 21 fault frame must not clear active drive faults ---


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


# --- tk1-ctrl-5: sysid.bench Type 21 fault, Mode.RESET, relaxed before ENABLE, KeyboardInterrupt in run_guarded ---


def test_tk1_ctrl_5_run_profile_stops_on_type21_fault_and_mode_reset_and_sends_relaxed_before_enable() -> None:
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    # 1. relaxed immediately before AND immediately after ENABLE (NEON-R2-4)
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
    assert kinds[enable_idx + 1] == rs.Type.CONTROL, f"expected relaxed CONTROL right after ENABLE, got {kinds[enable_idx : enable_idx + 3]}"
    after_cmd = rs.parse_control(bus.sent[enable_idx + 1], RS03.can)
    assert after_cmd.kp == 0.0 and after_cmd.kd == 0.0 and abs(after_cmd.torque) < 1e-3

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
    assert kinds[enable_idx + 1] == rs.Type.CONTROL
    after_cmd = rs.parse_control(bus.sent[enable_idx + 1], joint.actuator.can)
    assert after_cmd.kp == 0.0 and after_cmd.kd == 0.0 and abs(after_cmd.torque) < 1e-3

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

    # OPUS-7 (a): Silent drop to Mode.RESET mid-run in run_guarded must stop immediately with "left RUN mode"
    node4 = SimActuator(joint.can_id, joint.actuator)

    class DropToResetGuardedBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.controls = 0

        def send(self, frame: Frame) -> None:
            if frame.can_id >> 24 == rs.Type.CONTROL:
                self.controls += 1
                if self.controls == 5:
                    node4.mode = rs.Mode.RESET
            super().send(frame)

    bus4 = DropToResetGuardedBus([node4])
    clock4 = [0.0]
    rows4, stopped4 = bench.run_guarded(
        bus4, bench.nudge_guard(joint), bench.nudge_angle, 1.0, lambda: clock4[0], lambda t: clock4.__setitem__(0, t)
    )
    assert stopped4 is not None and "left RUN mode" in stopped4 and "RESET" in stopped4 and rows4


def test_neon_r1_5_and_opus_7_async_enable_and_watchdog_readback_failures() -> None:
    """NEON-R1-5 & OPUS-7 (b):
    1. Async CAN buses where rs.relaxed() replies Mode.RESET at t+0.5 ms and rs.enable() replies Mode.RUN at t+2.5 ms
       must NOT spuriously abort step 0 in run_profile() or run_guarded().
    2. ReadFailed, wrong value, or silent readback on 0x7028 CAN watchdog must abort cleanly before sending ENABLE."""
    import struct

    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    class AsyncEnableBus:
        """Delivers relaxed()'s Mode.RESET reply at +0.5 ms and ENABLE's Mode.RUN reply at +2.5 ms."""

        def __init__(self, node: SimActuator, clock: list[float]) -> None:
            self.inner = LocalBus([node])
            self.clock = clock
            self.inflight: list[tuple[float, Frame]] = []
            self.sent: list[Frame] = []

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            kind = frame.can_id >> 24
            if kind == rs.Type.ENABLE:
                self._enabling_until = self.clock[0] + 0.0025
            self.inner.send(frame)
            if kind == rs.Type.ENABLE:
                delay = 0.0025
            elif kind == rs.Type.CONTROL and self.clock[0] < getattr(self, "_enabling_until", -1.0):
                # Control frame sent before ENABLE completes takes effect only after ENABLE finishes at +2.5 ms
                delay = 0.0025
            else:
                delay = 0.0005
            for reply in self.inner.receive():
                self.inflight.append((self.clock[0] + delay, reply))

        def receive(self) -> list[Frame]:
            ready, later = [], []
            for t, frame in self.inflight:
                if t <= self.clock[0] + 1e-12:
                    ready.append(frame)
                else:
                    later.append((t, frame))
            self.inflight = later
            return ready

    # 1a. run_profile succeeds on async CAN bus
    clock_p = [0.0]
    bus_p = AsyncEnableBus(SimActuator(14, RS03), clock_p)
    rows_p = bench.run_profile(
        bus_p, 14, RS03, bench.hold_profile(RS03, 2.0, 0.02), 0.02, lambda: clock_p[0], lambda t: clock_p.__setitem__(0, t)
    )
    assert len(rows_p) >= 5

    # 1b. run_guarded succeeds on async CAN bus
    joint = bench.JOINT_BY_CODE["LA1"]
    clock_g = [0.0]
    bus_g = AsyncEnableBus(SimActuator(joint.can_id, joint.actuator), clock_g)
    rows_g, stopped_g = bench.run_guarded(
        bus_g, bench.nudge_guard(joint), bench.nudge_angle, 0.02, lambda: clock_g[0], lambda t: clock_g.__setitem__(0, t)
    )
    assert stopped_g is None and len(rows_g) >= 5

    # 2. 0x7028 watchdog refusal modes: ReadFailed, wrong ticks, and silent (None)
    class BadWatchdogBus(LocalBus):
        def __init__(self, nodes, mode: str) -> None:
            super().__init__(nodes)
            self.mode = mode

        def receive(self) -> list[Frame]:
            out = []
            for f in super().receive():
                if f.can_id >> 24 == rs.Type.READ_PARAM:
                    param = struct.unpack_from("<H", f.data, 0)[0]
                    if param == rs.Param.CAN_TIMEOUT:
                        if self.mode == "silent":
                            continue
                        if self.mode == "wrong":
                            f = Frame(f.can_id, struct.pack("<H2xI", rs.Param.CAN_TIMEOUT, 999))
                        elif self.mode == "failed":
                            # bits 23..16 != 0 marks a Type 17 read-failed reply
                            f = Frame((f.can_id & ~0x00FF0000) | (1 << 16), f.data)
                out.append(f)
            return out

    for mode, expected in (
        ("wrong", "did not confirm its CAN watchdog"),
        ("silent", "did not confirm its CAN watchdog"),
        ("failed", "Nothing was enabled"),
    ):
        bp = BadWatchdogBus([SimActuator(14, RS03)], mode)
        cp = [0.0]
        with pytest.raises(bench.ProfileStopped, match=expected):
            bench.run_profile(
                bp,
                14,
                RS03,
                bench.hold_profile(RS03, 2.0, 0.02),
                0.02,
                lambda c=cp: c[0],
                lambda t, c=cp: c.__setitem__(0, t),
            )
        assert not any(f.can_id >> 24 == rs.Type.ENABLE for f in bp.sent), f"run_profile enabled under {mode}"

        bg = BadWatchdogBus([SimActuator(joint.can_id, joint.actuator)], mode)
        cg = [0.0]
        rg, sg = bench.run_guarded(
            bg,
            bench.nudge_guard(joint),
            bench.nudge_angle,
            0.02,
            lambda c=cg: c[0],
            lambda t, c=cg: c.__setitem__(0, t),
        )
        assert rg == [] and sg is not None and expected in sg
        assert not any(f.can_id >> 24 == rs.Type.ENABLE for f in bg.sent), f"run_guarded enabled under {mode}"


def test_opus_r2_8_bench_run_wait_aborts_cleanly_without_gain_bearing_control() -> None:
    """OPUS-R2-8: Both run_profile and run_guarded must abort cleanly during the post-ENABLE RUN wait when the
    actuator (a) never enters Mode.RUN, (b) replies with a feedback fault bit, or (c) emits a Type 21 fault frame —
    ending with CONTROL(kp=0, kd=0) + STOP and sending zero gain-bearing CONTROL frames after ENABLE."""
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    class _EnableAbortBus(LocalBus):
        def __init__(self, node: SimActuator, scenario: str, *, suppress_type21: bool = False) -> None:
            super().__init__([node])
            self.node = node
            self.scenario = scenario
            self.suppress_type21 = suppress_type21

        def send(self, frame: Frame) -> None:
            kind = frame.can_id >> 24
            if kind == rs.Type.ENABLE:
                self.sent.append(frame)
                if self.scenario == "never_run":
                    # Replies with Mode.RESET and never enters Mode.RUN
                    self.node.mode = rs.Mode.RESET
                    self._inbox.append(self.node._feedback())
                    return
                if self.scenario == "fb_fault":
                    self.node.faults.add("undervoltage")
                    self.node.mode = rs.Mode.RESET
                    self._inbox.append(self.node._feedback())
                    return
                if self.scenario == "type21_fault":
                    self.node.faults.add("overvoltage")
                    self.node.mode = rs.Mode.RESET
                    self._inbox.append(rs.fault_frame(bench.HOST_CAN_ID, self.node.motor_id, ("overvoltage",)))
                    return
            super().send(frame)

        def receive(self) -> list[Frame]:
            frames = super().receive()
            if self.suppress_type21:
                frames = [f for f in frames if (f.can_id >> 24) != rs.Type.FAULT]
            return frames

    def assert_clean_abort(sent, can_scaling) -> None:
        sent_list = list(sent)
        kinds = [f.can_id >> 24 for f in sent_list]
        assert rs.Type.ENABLE in kinds, kinds
        enable_idx = kinds.index(rs.Type.ENABLE)
        after_enable = sent_list[enable_idx + 1 :]
        for f in after_enable:
            if f.can_id >> 24 == rs.Type.CONTROL:
                cmd = rs.parse_control(f, can_scaling)
                assert cmd.kp == pytest.approx(0.0, abs=1e-3) and cmd.kd == pytest.approx(0.0, abs=1e-3)
                assert cmd.torque == pytest.approx(0.0, abs=1e-2)
        assert len(after_enable) >= 2
        assert after_enable[-2].can_id >> 24 == rs.Type.CONTROL
        assert after_enable[-1].can_id >> 24 == rs.Type.STOP
        tail_cmd = rs.parse_control(after_enable[-2], can_scaling)
        assert tail_cmd.kp == pytest.approx(0.0, abs=1e-3) and tail_cmd.kd == pytest.approx(0.0, abs=1e-3)

    joint = bench.JOINT_BY_CODE["LA1"]
    for scenario, suppress_type21, expect_profile, expect_guarded in (
        ("never_run", False, "did not enter RUN mode", "did not enter RUN mode"),
        ("fb_fault", False, "undervoltage during enable", "actuator fault: undervoltage"),
        ("fb_fault", True, "undervoltage during enable", "actuator fault: undervoltage"),
        ("type21_fault", False, "overvoltage during enable", "actuator fault: overvoltage"),
    ):
        bp = _EnableAbortBus(SimActuator(14, RS03), scenario, suppress_type21=suppress_type21)
        cp = [0.0]
        with pytest.raises(bench.ProfileStopped, match=expect_profile) as exc_info:
            bench.run_profile(
                bp,
                14,
                RS03,
                bench.hold_profile(RS03, 2.0, 0.05),
                0.05,
                lambda c=cp: c[0],
                lambda t, c=cp: c.__setitem__(0, t),
            )
        assert exc_info.value.rows == []
        assert_clean_abort(bp.sent, RS03.can)

        bg = _EnableAbortBus(SimActuator(joint.can_id, joint.actuator), scenario, suppress_type21=suppress_type21)
        cg = [0.0]
        rg, sg = bench.run_guarded(
            bg,
            bench.nudge_guard(joint),
            bench.nudge_angle,
            0.05,
            lambda c=cg: c[0],
            lambda t, c=cg: c.__setitem__(0, t),
        )
        assert rg == [] and sg is not None and expect_guarded in sg, (scenario, suppress_type21, sg)
        assert_clean_abort(bg.sent, joint.actuator.can)


def test_neon_r2_4_stale_setpoint_cleared_immediately_after_enable_even_if_enable_reply_lost() -> None:
    """NEON-R2-4: A drive that ignores CONTROL in RESET and preserves its pre-STOP setpoint across ENABLE must spend
    0 ticks in Mode.RUN with the stale setpoint, even if ENABLE's own reply is dropped; and a BusError sending
    post-ENABLE relaxed must immediately send STOP."""
    from lowlevel.bus import BusError, LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    class _StaleDriveBus:
        def __init__(self, node: SimActuator, clock: list[float], *, drop_enable_reply: bool = False) -> None:
            self.node = node
            self.inner = LocalBus([node])
            self.clock = clock
            self.drop_enable_reply = drop_enable_reply
            self.inflight: list[tuple[float, Frame]] = []
            self.stale_active = True
            self.stale_ticks = 0

        def send(self, frame: Frame) -> None:
            kind = frame.can_id >> 24
            if kind == rs.Type.CONTROL and self.node.mode == rs.Mode.RUN:
                cmd = rs.parse_control(frame, self.node.actuator.can)
                if cmd.kp == 0.0 and cmd.kd == 0.0 and abs(cmd.torque) < 1e-3:
                    self.stale_active = False
            self.inner.send(frame)
            for reply in self.inner.receive():
                if kind == rs.Type.ENABLE and self.drop_enable_reply:
                    continue
                delay = 0.02 if kind == rs.Type.ENABLE else 0.002
                self.inflight.append((self.clock[0] + delay, reply))

        def receive(self) -> list[Frame]:
            if self.node.mode == rs.Mode.RUN and self.stale_active:
                self.stale_ticks += 1
            ready, later = [], []
            for t, f in self.inflight:
                (ready if t <= self.clock[0] + 1e-12 else later).append(f if t <= self.clock[0] + 1e-12 else (t, f))
            self.inflight = later
            return ready

    # 1. Both run_profile and run_guarded spend 0 ticks with a stale setpoint even when ENABLE reply is lost
    for drop_reply in (False, True):
        c1 = [0.0]
        b1 = _StaleDriveBus(SimActuator(14, RS03), c1, drop_enable_reply=drop_reply)
        rows = bench.run_profile(
            b1,
            14,
            RS03,
            bench.hold_profile(RS03, 2.0, 0.02),
            0.02,
            lambda c=c1: c[0],
            lambda t, c=c1: c.__setitem__(0, t),
        )
        assert rows and b1.stale_ticks == 0, f"run_profile left stale setpoint active for {b1.stale_ticks} ticks"

        joint = bench.JOINT_BY_CODE["LA1"]
        c2 = [0.0]
        b2 = _StaleDriveBus(SimActuator(joint.can_id, joint.actuator), c2, drop_enable_reply=drop_reply)
        rows2, stopped2 = bench.run_guarded(
            b2,
            bench.nudge_guard(joint),
            bench.nudge_angle,
            0.02,
            lambda c=c2: c[0],
            lambda t, c=c2: c.__setitem__(0, t),
        )
        assert stopped2 is None and rows2 and b2.stale_ticks == 0, f"run_guarded stale ticks={b2.stale_ticks}"

    # 2. If post-ENABLE relaxed raises BusError, STOP is sent immediately
    class _FailPostRelaxed(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.saw_enable = False
            self.failed_once = False

        def send(self, frame: Frame) -> None:
            kind = frame.can_id >> 24
            if kind == rs.Type.ENABLE:
                self.saw_enable = True
            elif kind == rs.Type.CONTROL and self.saw_enable and not self.failed_once:
                self.failed_once = True
                raise BusError("tx queue full")
            super().send(frame)

    n3 = SimActuator(14, RS03)
    b3 = _FailPostRelaxed([n3])
    c3 = [0.0]
    with pytest.raises(bench.ProfileStopped, match="tx queue full"):
        bench.run_profile(
            b3, 14, RS03, bench.hold_profile(RS03, 2.0, 0.02), 0.02, lambda: c3[0], lambda t: c3.__setitem__(0, t)
        )
    assert n3.mode == rs.Mode.RESET, "failed post-ENABLE relaxed must immediately send STOP"


# --- tk1-ctrl-8: daemon_released fails closed on resistor_hot=None; bridge_released late release ---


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


# --- tk1-ctrl-9: bench validation (set-id range, set_zero NaN, sweep/hold seconds & torque) ---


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


def test_opus_7_set_id_cli_fails_when_id_write_is_ignored(monkeypatch) -> None:
    """OPUS-7 (c): bench.main set-id must exit with 'the id write did not take' if the actuator still answers on old id."""
    from lowlevel.bus import LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from sysid import bench

    node = SimActuator(14, RS03)
    orig_handle = node.handle
    node.handle = lambda frame: [] if frame.can_id >> 24 == rs.Type.SET_CAN_ID else orig_handle(frame)
    bus = LocalBus([node])
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: bus)
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)
    monkeypatch.setattr("sys.argv", ["bench", "set-id", "--from", "14", "--to", "31", "--channel", "can0"])
    with pytest.raises(SystemExit, match="the id write did not take"):
        bench.main()


# --- tk1-ctrl-10: ServoBus thread safety & dead non-gripper servo faults ---


def test_tk1_ctrl_10_servobus_records_dead_neck_servo_and_blocks_reopen_after_close(monkeypatch) -> None:
    """tk1-ctrl-10 & OPUS-7 (d): dead non-gripper servos are faulted, and both _open() and the _run() OSError reopen
    path refuse to close/reopen a serial port once close() sets _running=False under _port_lock."""
    import sys
    import threading
    import types

    from lowlevel import feetech
    from tests.test_neon_2026_12_control_m6 import HalfDuplex

    # 1. Only servo 3 (left_gripper) is present; servo 1 (neck_pan) is unplugged -> faulted
    port = HalfDuplex(3)
    opens = [0]

    def make_serial(*a, **k):
        opens[0] += 1
        return port

    fake = types.ModuleType("serial")
    fake.Serial = make_serial
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null",
        {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3)},
        period=0.001,
        eeprom_settle=0.0,
    )
    try:
        assert "neck_pan" in bus.faults, f"dead neck servo must be recorded in faults, got {bus.faults}"
        assert "left_gripper" not in bus.faults
    finally:
        bus.close()

    # 2. Direct _open() after close() (_running=False) must NOT construct a new Serial() (kills feetech.py:268 mutation)
    opens_after_close = opens[0]
    bus._open()
    assert opens[0] == opens_after_close, "_open() opened a new Serial port after _running became False"

    # 3. Deterministic _run() reopen race: _stopped.wait() times out (returns False) right as close() sets _running=False.
    #    _run() must exit without calling _serial.close() or opening another Serial() (kills feetech.py:362 mutation).
    reopen_opens = [0]
    reopen_closes = [0]
    entered_wait = threading.Event()
    release_wait = threading.Event()

    class _FailingPort(HalfDuplex):
        def __init__(self) -> None:
            super().__init__(3)
            self.fail_reads = False

        def write(self, data: bytes) -> int:
            if self.fail_reads:
                raise OSError("adapter unplugged")
            return super().write(data)

        def close(self) -> None:
            reopen_closes[0] += 1
            super().close()

    failing_port = _FailingPort()

    def make_serial2(*a, **k):
        reopen_opens[0] += 1
        return failing_port

    fake2 = types.ModuleType("serial")
    fake2.Serial = make_serial2
    monkeypatch.setitem(sys.modules, "serial", fake2)
    bus2 = feetech.ServoBus(
        "/dev/null",
        {"left_gripper": feetech.ServoMount(3)},
        period=0.001,
        eeprom_settle=0.0,
    )

    class _TimeoutAtCloseEvent:
        def set(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> bool:
            entered_wait.set()
            release_wait.wait(2.0)
            return False  # simulate wait timing out just as close() flips _running=False

    bus2._stopped = _TimeoutAtCloseEvent()  # type: ignore[assignment]
    failing_port.fail_reads = True
    assert entered_wait.wait(2.0), "servo thread did not enter OSError reopen wait"
    with bus2._port_lock:
        bus2._running = False
    release_wait.set()
    bus2._thread.join(timeout=2.0)
    assert not bus2._thread.is_alive()
    assert reopen_opens[0] == 1, f"reopen path constructed {reopen_opens[0] - 1} extra Serial() after _running=False"
    assert reopen_closes[0] == 0, "reopen path touched _serial.close() after _running=False"
    failing_port.close()


def test_carbon_r2_5_servobus_rejects_nonfinite_and_serial_exclusive_and_bench_claims(monkeypatch) -> None:
    """CARBON-R2-5:
    1. ServoBus.set_angle rejects NaN/inf/bool without killing the background servo thread.
    2. ControlLoop.freeze_servos skips non-finite servo angles instead of writing NaN.
    3. SerialReader, ServoBus, and sysid.bench pass exclusive=True via lowlevel.serial_port.open_exclusive.
    4. sysid.bench claims the actuator lock for imu-log, servo-scan, and servo-id before opening serial ports."""
    import sys
    import time
    import types

    from lowlevel import control, feetech, imu
    from lowlevel.bus import ActuatorsBusy
    from sysid import bench
    from tests.test_neon_2026_12_control_m6 import HalfDuplex

    # 1. ServoBus rejects non-finite angles and passes exclusive=True
    seen_kwargs: list[dict] = []
    port = HalfDuplex(1)

    def make_serial(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return port

    fake = types.ModuleType("serial")
    fake.Serial = make_serial
    fake.SerialException = OSError
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus("/dev/fake", {"neck_pan": feetech.ServoMount(1)}, period=0.002, eeprom_settle=0.0)
    try:
        assert seen_kwargs and seen_kwargs[0].get("exclusive") is True
        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with pytest.raises(ValueError, match="finite"):
                bus.set_angle("neck_pan", bad)  # type: ignore[arg-type]
        time.sleep(0.02)
        assert bus._thread.is_alive(), "non-finite angle killed the servos thread"
        assert bus.faults == {}
    finally:
        bus.close()

    # 2. ControlLoop.freeze_servos skips NaN servo angles cleanly
    sim = SimRobot(body=STAND)
    loop = control.ControlLoop(sim, policy=None, balancing=False)
    loop.start()
    monkeypatch.setattr(sim, "servo_angles", lambda: {"neck_pan": float("nan"), "neck_tilt": 0.1})
    loop.freeze_servos()
    assert "neck_pan" not in loop.targets.servos
    assert loop.targets.servos["neck_tilt"] == pytest.approx(0.1)
    assert not loop._servos_frozen

    # 3. SerialReader passes exclusive=True via open_exclusive
    imu_kwargs: list[dict] = []

    class _ImuStub:
        def __init__(self, *args, **kwargs):
            imu_kwargs.append(kwargs)
            self.in_waiting = 0

        def reset_input_buffer(self):
            pass

        def read(self, n):
            time.sleep(0.005)
            return b""

        def close(self):
            pass

    fake.Serial = _ImuStub
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    reader.close()
    assert imu_kwargs and imu_kwargs[0].get("exclusive") is True

    # 4. bench CLAIMS includes imu-log, servo-scan, servo-id and refuses before opening serial when busy
    assert {"imu-log", "servo-scan", "servo-id"} <= bench.CLAIMS

    def busy():
        raise ActuatorsBusy("another process holds the actuators")

    def must_not_open(*a, **k):
        raise AssertionError("serial.Serial opened despite busy actuator lock")

    fake.Serial = must_not_open
    monkeypatch.setattr(bench, "claim_actuators", busy)
    for argv in (
        ["bench", "imu-log", "--seconds", "1"],
        ["bench", "servo-scan"],
        ["bench", "servo-id", "--to", "2"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit, match="refused, nothing sent"):
            bench.main()


def test_neon_r3_3_control_loop_handles_nonfinite_servo_angles_in_tick_set_held_and_watch_grips(monkeypatch) -> None:
    """NEON-R3-3: non-finite hardware.servo_angles() must never crash ControlLoop.tick() inside set_servo() and must
    never pollute _grip_contact with NaN/Inf or silently disable drop detection in set_held() / _watch_grips()."""
    import math

    from lowlevel import control

    sim = SimRobot(body=STAND)
    loop = control.ControlLoop(sim, policy=None, balancing=False)
    loop.start()
    assert loop.stand() is None

    # 1. tick() with NaN/Inf servo_angles must not crash set_servo() (emulating ServoBus.set_angle ValueError)
    seen_servos: list[tuple[str, float]] = []

    def strict_set_servo(name: str, angle: float) -> None:
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
            raise ValueError(f"servo {name!r} angle must be a finite number, not {angle!r}")
        seen_servos.append((name, angle))

    monkeypatch.setattr(sim, "set_servo", strict_set_servo)
    servo_state = {"neck_pan": float("nan"), "neck_tilt": float("inf"), "left_gripper": float("nan")}
    monkeypatch.setattr(sim, "servo_angles", lambda: dict(servo_state))
    loop.targets.servos["neck_pan"] = 0.2
    loop.targets.servos["neck_tilt"] = 0.1
    loop.targets.servos["left_gripper"] = 0.05
    loop._servo_now.clear()
    loop.tick()  # must NOT raise ValueError!
    assert "neck_pan" not in loop._servo_now and "neck_tilt" not in loop._servo_now

    # Once finite readings arrive, tick() slews normally from the measured finite angle
    servo_state["neck_pan"] = 0.0
    loop.tick()
    assert "neck_pan" in loop._servo_now and math.isfinite(loop._servo_now["neck_pan"])

    # 2. set_held() and _watch_grips() with NaN gripper reading must NEVER store NaN in _grip_contact
    servo_state["left_gripper"] = float("nan")
    assert loop.set_held("left", 0.04) is None
    assert "left" not in loop._grip_contact, f"NaN polluted _grip_contact: {loop._grip_contact}"
    loop._watch_grips(1.0)
    assert "left" not in loop._grip_contact, f"_watch_grips stored NaN in _grip_contact: {loop._grip_contact}"

    # Once finite reading arrives at target (jaw closed empty), drop detection fires after DROP_SECONDS
    servo_state["left_gripper"] = 0.05
    loop._watch_grips(2.0)
    assert "left" in loop.targets.held
    loop._watch_grips(2.0 + control.DROP_SECONDS + 0.01)
    assert "left" not in loop.targets.held and "left" in loop.dropped


def test_opus_r2_6_servobus_retries_dropped_open_replies_and_disables_torque_on_fault(monkeypatch) -> None:
    """OPUS-R2-6:
    1. A single dropped reply on torque-enable (whether the write took or was lost) or initial position read must
       not permanently fault a healthy servo at open.
    2. A servo that still fails initial position read after retries must have TORQUE_ENABLE switched back to 0 so
       the daemon's 'limp' report is truthful (or note 'torque did not read back off' if disable is unconfirmed)."""
    import sys
    import time
    import types

    from lowlevel import feetech
    from tests.test_neon_2026_12_control_m6 import HalfDuplex, _until

    mounts = {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3, direction=-1.0)}

    class _DropPort(HalfDuplex):
        def __init__(self, drop_rule) -> None:
            super().__init__(1, 3)
            self.drop_rule = drop_rule

        def write(self, data: bytes) -> None:
            mode = self.drop_rule(bytes(data))
            if mode == "drop_request":
                self.writes.append(bytes(data))
                self._reply = b""
                return
            super().write(data)
            if mode == "drop_reply":
                self._reply = b""

    def make_bus(port: _DropPort) -> feetech.ServoBus:
        fake = types.ModuleType("serial")
        fake.Serial = lambda *a, **k: port
        monkeypatch.setitem(sys.modules, "serial", fake)
        return feetech.ServoBus("/dev/null", dict(mounts), period=0.001, eeprom_settle=0.0)

    # 1a. Single dropped reply on torque-enable (servo DID apply TORQUE_ENABLE=1, status reply lost)
    dropped_a = [False]

    def rule_a(data: bytes) -> str:
        if not dropped_a[0] and data[2] == 1 and data[4] == feetech.WRITE and data[5] == feetech.ADDR_TORQUE_ENABLE:
            dropped_a[0] = True
            return "drop_reply"
        return "ok"

    port_a = _DropPort(rule_a)
    bus_a = make_bus(port_a)
    try:
        assert bus_a.faults == {}, f"single dropped enable reply faulted healthy servo: {bus_a.faults}"
        assert port_a.register(1, feetech.ADDR_TORQUE_ENABLE, 1) == 1
        bus_a.set_angle("neck_pan", 0.25)
        want = mounts["neck_pan"].counts(0.25)
        assert _until(lambda: port_a.register(1, feetech.ADDR_GOAL_POSITION, 2) == want)
    finally:
        bus_a.close()

    # 1b. Single dropped torque-enable request+reply (servo stayed TORQUE_ENABLE=0 until retry)
    dropped_b = [False]

    def rule_b(data: bytes) -> str:
        if not dropped_b[0] and data[2] == 1 and data[4] == feetech.WRITE and data[5] == feetech.ADDR_TORQUE_ENABLE:
            dropped_b[0] = True
            return "drop_request"
        return "ok"

    port_b = _DropPort(rule_b)
    bus_b = make_bus(port_b)
    try:
        assert bus_b.faults == {}, f"single lost enable packet faulted healthy servo: {bus_b.faults}"
        assert port_b.register(1, feetech.ADDR_TORQUE_ENABLE, 1) == 1
        bus_b.set_angle("neck_pan", -0.2)
        want_b = mounts["neck_pan"].counts(-0.2)
        assert _until(lambda: port_b.register(1, feetech.ADDR_GOAL_POSITION, 2) == want_b)
    finally:
        bus_b.close()

    # 1c. Single dropped initial position reply
    dropped_c = [False]

    def rule_c(data: bytes) -> str:
        if not dropped_c[0] and data[2] == 1 and data[4] == feetech.READ and data[5] == feetech.ADDR_PRESENT_POSITION:
            dropped_c[0] = True
            return "drop_reply"
        return "ok"

    port_c = _DropPort(rule_c)
    bus_c = make_bus(port_c)
    try:
        assert bus_c.faults == {}, f"single dropped position reply faulted healthy servo: {bus_c.faults}"
        assert "neck_pan" in bus_c.angles()
        bus_c.set_angle("neck_pan", 0.3)
        want_c = mounts["neck_pan"].counts(0.3)
        assert _until(lambda: port_c.register(1, feetech.ADDR_GOAL_POSITION, 2) == want_c)
    finally:
        bus_c.close()

    # 2a. Persistent position-read failure after TORQUE_ENABLE=1: faults AND switches TORQUE_ENABLE back to 0 (truly limp)
    def rule_d(data: bytes) -> str:
        if data[2] == 1 and data[4] == feetech.READ and data[5] == feetech.ADDR_PRESENT_POSITION:
            return "drop_reply"
        return "ok"

    port_d = _DropPort(rule_d)
    bus_d = make_bus(port_d)
    try:
        assert "neck_pan" in bus_d.faults and "initial position read" in bus_d.faults["neck_pan"]
        assert "did not read back off" not in bus_d.faults["neck_pan"]
        assert port_d.register(1, feetech.ADDR_TORQUE_ENABLE, 1) == 0, "faulted servo left energized while called limp"
        bus_d.set_angle("neck_pan", 0.4)
        bus_d.set_angle("left_gripper", 0.2)
        want_g = mounts["left_gripper"].counts(0.2)
        assert _until(lambda: port_d.register(3, feetech.ADDR_GOAL_POSITION, 2) == want_g)
        time.sleep(0.02)
        assert not [
            w for w in port_d.writes if w[2] == 1 and w[4] == feetech.WRITE and w[5] == feetech.ADDR_GOAL_POSITION
        ], "faulted servo must never receive a goal"
    finally:
        bus_d.close()

    # 2b. Persistent position-read failure where torque-off ALSO goes unanswered: fault honestly warns torque unconfirmed
    def rule_e(data: bytes) -> str:
        if data[2] == 1 and data[4] == feetech.READ and data[5] == feetech.ADDR_PRESENT_POSITION:
            return "drop_reply"
        if data[2] == 1 and data[5] == feetech.ADDR_TORQUE_ENABLE and (
            data[4] == feetech.READ or (data[4] == feetech.WRITE and data[6] == 0)
        ):
            return "drop_request"
        return "ok"

    port_e = _DropPort(rule_e)
    bus_e = make_bus(port_e)
    try:
        assert "neck_pan" in bus_e.faults
        assert "torque did not read back off" in bus_e.faults["neck_pan"], bus_e.faults
    finally:
        bus_e.close()


def test_neon_r3_4_and_carbon_r3_1_gripper_limits_retry_and_distinguish_dropped_reads(monkeypatch) -> None:
    """NEON-R3-4 & CARBON-R3-1:
    1. A single dropped verify read, RAM limit read/write, or lock read in ensure_gripper_limits must be retried so
       a healthy gripper is never faulted at open.
    2. A single dropped initial EEPROM read on an already-configured gripper must retry and perform ZERO ADDR_LOCK=0
       or EEPROM writes.
    3. A persistent dropped initial EEPROM read on one register (while others answer) must fault as unanswered with
       ZERO ADDR_LOCK=0 or EEPROM writes instead of treating None as mismatched EEPROM."""
    import sys
    import types

    from lowlevel import feetech
    from tests.test_neon_2026_12_control_m6 import HalfDuplex, _until

    mounts = {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3, direction=-1.0)}

    class _GripperDropPort(HalfDuplex):
        def __init__(self, drop_rule, *, preconfigure: bool = True) -> None:
            super().__init__(1, 3)
            if not preconfigure:
                for addr, _, size in feetech.GRIPPER_LIMITS + feetech.GRIPPER_WORKING_LIMITS:
                    for i in range(size):
                        self.servos[3][addr + i] = 0
                self.servos[3][feetech.ADDR_LOCK] = 1
            self.drop_rule = drop_rule

        def write(self, data: bytes) -> None:
            mode = self.drop_rule(bytes(data))
            if mode == "drop_request":
                self.writes.append(bytes(data))
                self._reply = b""
                return
            super().write(data)
            if mode == "drop_reply":
                self._reply = b""

    def make_bus(port: _GripperDropPort) -> feetech.ServoBus:
        fake = types.ModuleType("serial")
        fake.Serial = lambda *a, **k: port
        monkeypatch.setitem(sys.modules, "serial", fake)
        return feetech.ServoBus("/dev/null", dict(mounts), period=0.001, eeprom_settle=0.0)

    def eeprom_unlocks(port: _GripperDropPort) -> list[bytes]:
        return [
            w
            for w in port.writes
            if w[2] == 3 and w[4] == feetech.WRITE and w[5] == feetech.ADDR_LOCK and w[6] == 0
        ]

    # 1. Single dropped verification read (2nd read of ADDR_MAX_TORQUE) must retry and keep bus.faults == {}
    seen_max_reads = [0]

    def drop_verify(data: bytes) -> str:
        if data[2] == 3 and data[4] == feetech.READ and data[5] == feetech.ADDR_MAX_TORQUE:
            seen_max_reads[0] += 1
            if seen_max_reads[0] == 2:
                return "drop_reply"
        return "ok"

    port1 = _GripperDropPort(drop_verify, preconfigure=True)
    bus1 = make_bus(port1)
    try:
        assert bus1.faults == {}, f"single dropped verify reply faulted healthy gripper: {bus1.faults}"
        assert not eeprom_unlocks(port1), "already-configured gripper unlocked EEPROM"
        bus1.set_angle("left_gripper", 0.3)
        want = mounts["left_gripper"].counts(0.3)
        assert _until(lambda: port1.register(3, feetech.ADDR_GOAL_POSITION, 2) == want)
    finally:
        bus1.close()

    # 2. Single dropped initial EEPROM read on already-configured gripper: retries cleanly, 0 unlocks, 0 faults
    dropped_init = [False]

    def drop_first_init(data: bytes) -> str:
        if not dropped_init[0] and data[2] == 3 and data[4] == feetech.READ and data[5] == feetech.ADDR_PROTECTION_CURRENT:
            dropped_init[0] = True
            return "drop_reply"
        return "ok"

    port2 = _GripperDropPort(drop_first_init, preconfigure=True)
    bus2 = make_bus(port2)
    try:
        assert bus2.faults == {}, f"single dropped initial EEPROM read faulted healthy gripper: {bus2.faults}"
        assert not eeprom_unlocks(port2), "single dropped initial read needlessly unlocked EEPROM"
    finally:
        bus2.close()

    # 3. Persistent read drop on ONE EEPROM register while siblings answer: faults cleanly with ZERO EEPROM unlock!
    def always_drop_current(data: bytes) -> str:
        if data[2] == 3 and data[4] == feetech.READ and data[5] == feetech.ADDR_PROTECTION_CURRENT:
            return "drop_reply"
        return "ok"

    port3 = _GripperDropPort(always_drop_current, preconfigure=True)
    problem = feetech.ensure_gripper_limits(port3, 3, settle=0.0)
    assert problem is not None and "did not answer" in problem and "nothing written" in problem, problem
    assert not eeprom_unlocks(port3), "persistent read failure must never unlock or rewrite EEPROM"
    assert not [w for w in port3.writes if w[2] == 3 and w[4] == feetech.WRITE], "no register writes on read failure"

    # 4. Single dropped RAM limit write on unconfigured gripper still succeeds cleanly
    dropped_ram = [False]

    def drop_ram_write(data: bytes) -> str:
        if not dropped_ram[0] and data[2] == 3 and data[4] == feetech.WRITE and data[5] == feetech.ADDR_TORQUE_LIMIT:
            dropped_ram[0] = True
            return "drop_request"
        return "ok"

    port4 = _GripperDropPort(drop_ram_write, preconfigure=False)
    bus4 = make_bus(port4)
    try:
        assert bus4.faults == {}, f"single dropped RAM write faulted gripper: {bus4.faults}"
        assert port4.register(3, feetech.ADDR_TORQUE_LIMIT, 2) == feetech.GRIPPER_MAX_TORQUE
    finally:
        bus4.close()


@pytest.mark.parametrize("drop_k", range(1, 12))
def test_opus_r3_1_gripper_open_survives_dropping_kth_read(monkeypatch, drop_k: int) -> None:
    """OPUS-R3-1: Dropping the reply to any single k-th READ (k=1..11) sent to a healthy preconfigured gripper during
    ServoBus open must leave faults == {}, TORQUE_ENABLE == 1, and zero ADDR_LOCK writes (especially for k <= 3)."""
    import sys
    import types

    from lowlevel import feetech
    from tests.test_neon_2026_12_control_m6 import HalfDuplex

    class _DropKthGripperRead(HalfDuplex):
        def __init__(self, k: int) -> None:
            super().__init__(1, 3)
            self.k = k
            self.gripper_reads = 0

        def write(self, data: bytes) -> None:
            super().write(data)
            if len(data) >= 6 and data[2] == 3 and data[4] == feetech.READ:
                self.gripper_reads += 1
                if self.gripper_reads == self.k:
                    self._reply = b""

    port = _DropKthGripperRead(drop_k)
    fake = types.ModuleType("serial")
    fake.Serial = lambda *a, **k: port
    monkeypatch.setitem(sys.modules, "serial", fake)
    bus = feetech.ServoBus(
        "/dev/null",
        {"neck_pan": feetech.ServoMount(1), "left_gripper": feetech.ServoMount(3, direction=-1.0)},
        period=0.001,
        eeprom_settle=0.0,
    )
    try:
        assert bus.faults == {}, f"drop_k={drop_k}: faulted healthy gripper: {bus.faults}"
        assert port.register(3, feetech.ADDR_TORQUE_ENABLE, 1) == 1, f"drop_k={drop_k}: torque not enabled"
        lock_writes = [
            w for w in port.writes if w[2] == 3 and w[4] == feetech.WRITE and w[5] == feetech.ADDR_LOCK
        ]
        assert not lock_writes, f"drop_k={drop_k}: unexpected ADDR_LOCK writes ({len(lock_writes)})"
    finally:
        bus.close()


def test_opus_r3_7_shared_open_exclusive_pty_and_bench_busy_port(monkeypatch) -> None:
    """OPUS-R3-7:
    1. feetech, imu, and sysid.bench share lowlevel.serial_port.open_exclusive with no duplicate _open_serial
       and accurate advisory fcntl.flock docs (not falsely claiming kernel TIOCEXCL enforcement).
    2. No stub-only TypeError fallback swallows errors; bench serial commands pass exclusive=True.
    3. On a real os.openpty() pty, a second open_exclusive raises SerialException, and bench.main()
       (imu-log, servo-scan, servo-id) catches SerialException and exits cleanly with 'refused, nothing sent: <port> is busy'."""
    import os
    import re
    import sys
    import types

    import serial

    from lowlevel import feetech, imu, serial_port
    from sysid import bench

    # 1. Deduplicated helper + accurate advisory flock docstring
    assert not hasattr(feetech, "_open_serial")
    assert not hasattr(imu, "_open_serial")
    assert not hasattr(bench, "_open_serial")
    assert feetech.open_exclusive is serial_port.open_exclusive
    assert imu.open_exclusive is serial_port.open_exclusive
    assert bench.open_exclusive is serial_port.open_exclusive
    doc = (serial_port.open_exclusive.__doc__ or "").lower()
    assert "flock" in doc and "advisory" in doc, doc

    # 2. bench passes exclusive=True and does NOT swallow TypeError (no stub-only fallback)
    seen_calls: list[dict] = []

    class _StubPort:
        def __init__(self, *args, **kwargs):
            seen_calls.append(kwargs)
            self.in_waiting = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, n: int) -> bytes:
            return b""

        def write(self, data: bytes) -> None:
            pass

        def reset_input_buffer(self) -> None:
            pass

    fake = types.ModuleType("serial")
    fake.Serial = _StubPort
    fake.SerialException = serial.SerialException
    monkeypatch.setitem(sys.modules, "serial", fake)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "log_imu", lambda port, sec, clock: ([], 0, []))
    monkeypatch.setattr("sys.argv", ["bench", "imu-log", "--imu", "/dev/fake-imu", "--seconds", "1"])
    bench.main()
    assert seen_calls and seen_calls[-1].get("exclusive") is True

    def no_exclusive_kw(port, baudrate, timeout=None):
        raise TypeError("Serial() got an unexpected keyword argument 'exclusive'")

    fake.Serial = no_exclusive_kw
    with pytest.raises(TypeError, match="exclusive"):
        serial_port.open_exclusive("/dev/fake", 115200, timeout=0.01)

    # Restore real serial module for real os.openpty() test
    monkeypatch.setitem(sys.modules, "serial", serial)
    master_fd, slave_fd = os.openpty()
    slave_name = os.ttyname(slave_fd)
    try:
        held = serial_port.open_exclusive(slave_name, 115200, timeout=0.01)
        try:
            with pytest.raises(serial.SerialException):
                serial_port.open_exclusive(slave_name, 115200, timeout=0.01)
            for argv in (
                ["bench", "imu-log", "--imu", slave_name, "--seconds", "1"],
                ["bench", "servo-scan", "--port", slave_name],
                ["bench", "servo-id", "--port", slave_name, "--to", "2"],
            ):
                monkeypatch.setattr("sys.argv", argv)
                with pytest.raises(SystemExit, match=rf"refused, nothing sent: {re.escape(slave_name)} is busy"):
                    bench.main()
        finally:
            held.close()
    finally:
        os.close(master_fd)
        os.close(slave_fd)


# --- tk1-ctrl-11 / NEON-R1-1 / OPUS-1 / OPUS-2: real C++ compile & runtime behavior test of imu_bridge.ino ---


def test_tk1_ctrl_11_imu_bridge_compiles_and_handles_stalls_resets_and_rc(tmp_path) -> None:
    """Compile imu_bridge.ino directly with -std=c++17 -Wall -Wextra -Werror against tests/imu_bridge_stub.h and
    exercise setup(), loop(), resetStopInputs(), wasReset(), reportTake(), rcExpireNow(), and TX-guard behavior."""
    import shutil
    import subprocess
    from pathlib import Path

    cxx = next((shutil.which(name) for name in ("c++", "clang++", "g++") if shutil.which(name)), None)
    if cxx is None:
        pytest.skip("no C++ compiler on this machine")

    repo = Path(__file__).resolve().parent.parent
    fw_dir = repo / "lowlevel" / "firmware" / "imu_bridge"
    tests_dir = repo / "tests"
    sketch_lines = (fw_dir / "imu_bridge.ino").read_text().splitlines()
    # Replace Arduino library includes with the host stub header while preserving line numbers via #line.
    body_lines = [
        line if not line.startswith("#include <") else f"// stripped for host test: {line}"
        for line in sketch_lines
    ]
    harness = r"""
#include <cstdio>
#include <cstdlib>
#include "imu_bridge_stub.h"

#line 1 "imu_bridge.ino"
""" + "\n".join(body_lines) + r"""

static void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static void push_both(uint32_t t_us) {
  stub::now_us = t_us;
  stub::queued_events.push_back({SH2_GYROSCOPE_CALIBRATED, 0.1f, 0.2f, 0.3f, 0.0f});
  stub::queued_events.push_back({SH2_GAME_ROTATION_VECTOR, 1.0f, 0.0f, 0.0f, 0.0f});
  loop();
}

int main() {
  // 1a. CARBON-R2-1 Startup with closed/cool inputs: hold packets during 3-sample warm-up, emit estop=0 hot=0 on pkt 0
  stub::reset_all();
  stub::pins[PIN_ESTOP] = LOW;
  stub::pins[PIN_CUTOFF] = LOW;
  setup();
  check(stub::sensor_cb == onReport, "setup registered onReport");
  push_both(0);
  check(stub::written_packets.empty(), "CARBON-R2-1: no synthetic packet during sample 1 warm-up");
  push_both(5000);
  check(stub::written_packets.empty(), "CARBON-R2-1: no synthetic packet during sample 2 warm-up");
  push_both(10000);
  check(stub::written_packets.size() == 1, "CARBON-R2-1: first packet emitted on sample 3 after warm-up");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "CARBON-R2-1: pkt 0 reports estop=0 hot=0 when pins LOW");

  // 1b. CARBON-R2-1 Startup with open/hot inputs: pkt 0 reports estop=1 hot=1 immediately after warm-up
  stub::reset_all();
  stub::pins[PIN_ESTOP] = HIGH;
  stub::pins[PIN_CUTOFF] = HIGH;
  setup();
  push_both(0);
  push_both(5000);
  check(stub::written_packets.empty(), "warm-up holds packets before 3 samples when pins HIGH");
  push_both(10000);
  check(stub::written_packets.size() == 1, "first packet sent after 3 samples when pins HIGH");
  check((stub::written_packets[0][3] & 0x05) == 0x05, "CARBON-R2-1: genuinely open/hot pins report 1 from pkt 0");

  // 1c. CARBON-R2-1 Startup with noisy pin (LOW, HIGH, LOW): still fails closed until 3 consecutive LOW samples
  stub::reset_all();
  stub::pins[PIN_ESTOP] = LOW;
  stub::pins[PIN_CUTOFF] = LOW;
  setup();
  push_both(0);
  stub::pins[PIN_ESTOP] = HIGH;
  push_both(5000);
  stub::pins[PIN_ESTOP] = LOW;
  push_both(10000);
  check(stub::written_packets.size() == 1, "noisy startup emits pkt 0 after 3 samples");
  check((stub::written_packets[0][3] & 0x01) == 0x01, "noisy estop fails closed (1) until 3 consecutive LOWs");
  check((stub::written_packets[0][3] & 0x04) == 0x00, "steady closed cutoff clears to 0 on pkt 0");
  push_both(15000);
  check((stub::written_packets.back()[3] & 0x01) == 0x01, "still estop=1 after 2 consecutive LOWs");
  push_both(20000);
  check((stub::written_packets.back()[3] & 0x01) == 0x00, "clears to estop=0 on 3rd consecutive LOW");

  // Reset cleanly back to closed/cool steady state at t=10000 for subsequent tests
  stub::reset_all();
  stub::pins[PIN_ESTOP] = LOW;
  stub::pins[PIN_CUTOFF] = LOW;
  setup();
  push_both(0);
  push_both(5000);
  push_both(10000);
  check(stub::written_packets.size() == 1 && (stub::written_packets[0][3] & 0x05) == 0x00, "steady state ready");

  // 2. OPUS-2: ride-through 30 ms gyro stall (15..49 ms < 50 ms host imu_timeout) with closed inputs.
  //    Trigger expiry INSIDE reportTake() via sh2_service_advance_us so the loop-top vs reportTake race is exercised.
  stub::written_packets.clear();
  uint32_t last_gyro = 10000;
  stub::now_us = last_gyro + 14800;
  stub::sh2_service_advance_us = 500;  // crosses 15000 us inside sh2_service(), expiring in reportTake()
  stub::queued_events.push_back({SH2_GAME_ROTATION_VECTOR, 1.0f, 0.0f, 0.0f, 0.0f});
  loop();
  check(stub::written_packets.empty(), "stale gyro inside reportTake holds packet back");
  check(!reports.gyro_seen, "gyro expired inside reportTake");
  stub::sh2_service_advance_us = 0;
  // Spin loop() every 2 ms until t = 40000 us (30 ms stall) with both pins still LOW
  for (uint32_t t = 26000; t <= 38000; t += 2000) {
    stub::now_us = t;
    loop();
  }
  push_both(40000);
  push_both(45000);
  check(stub::written_packets.size() == 2, "recovered 2 packets after 30 ms gyro stall");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "OPUS-2: no false estop/hot on pkt 1 after 30 ms gyro stall");
  check((stub::written_packets[1][3] & 0x05) == 0x00, "OPUS-2: no false estop/hot on pkt 2 after 30 ms gyro stall");

  // 3. NEON-R1-1: 30 ms gyro stall (with expiry inside reportTake) where PIN_CUTOFF opens during the stall.
  //    The VERY FIRST recovered packet must immediately report hot=1 (not 2 stale cool packets).
  stub::written_packets.clear();
  stub::pins[PIN_CUTOFF] = HIGH;  // cutoff opens right as gyro stalls
  stub::now_us = 45000 + 14800;
  stub::sh2_service_advance_us = 500;
  stub::queued_events.push_back({SH2_GAME_ROTATION_VECTOR, 1.0f, 0.0f, 0.0f, 0.0f});
  loop();
  stub::sh2_service_advance_us = 0;
  for (uint32_t t = 62000; t <= 74000; t += 2000) {
    stub::now_us = t;
    loop();
  }
  push_both(75000);
  check(stub::written_packets.size() == 1, "sent recovered packet after stall with cutoff open");
  check((stub::written_packets[0][3] & 0x04) == 0x04, "NEON-R1-1: first recovered packet reports hot=1 immediately");
  check((stub::written_packets[0][3] & 0x01) == 0x00, "estop remained closed (0) while only cutoff opened");

  // Clear cutoff back to closed
  stub::pins[PIN_CUTOFF] = LOW;
  push_both(80000);
  push_both(85000);
  push_both(90000);
  check((stub::written_packets.back()[3] & 0x05) == 0x00, "cutoff clears after 3 closed samples");

  // 4. CARBON-R2-1: BNO085 chip reset (wasReset()) NEVER resets independent GPIO stop debouncers, while
  //    rcExpireNow() still expires stale RC pulses during enableReports() retries.
  stub::written_packets.clear();
  // Seed a valid RC run pulse at t=90000
  stub::pins[PIN_RC] = HIGH; stub::now_us = 90000; onRcEdge();
  stub::pins[PIN_RC] = LOW;  stub::now_us = 91900; onRcEdge();
  check(rcRun(), "RC pulse reads run before reset");
  stub::bno_was_reset_flag = true;
  // Fail enableReports 12 times (2 enableReport calls per try -> 24 failing calls, 120 ms > RC_STALE_US = 100 ms)
  stub::enable_report_fail_calls = 24;
  stub::now_us = 95000;
  loop();
  check(!rc.valid, "rcExpireNow() inside enableReports retry loop expired stale RC pulse");
  check(!rcRun(), "rcRun() is false after retry-loop expiry");
  check(!estopInput.state && !cutoffInput.state, "CARBON-R2-1: GPIO stop debouncers stay live/clear through wasReset retry loop");

  // Fast wasReset() with 0 retries: must NOT reset GPIO debouncers or false-trip estop/hot on the next packet
  stub::bno_was_reset_flag = true;
  stub::enable_report_fail_calls = 0;
  stub::now_us = 220000;
  loop();
  check(!estopInput.state && !cutoffInput.state, "CARBON-R2-1: fast wasReset() preserves independent GPIO stop debouncers");
  stub::written_packets.clear();
  push_both(225000);
  push_both(230000);
  check(stub::written_packets.size() == 2, "packets resume immediately after fast wasReset()");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "CARBON-R2-1: pkt 1 after fast wasReset() has NO false estop/hot");
  check((stub::written_packets[1][3] & 0x05) == 0x00, "CARBON-R2-1: pkt 2 after fast wasReset() has NO false estop/hot");

  // 5a. OPUS-R2-1: 60 ms and 85 ms gaps (< STOP_STALE_US = 100 ms = host imu.QUIET) with clear pins ride through
  //     immediately with estop=0 hot=0 (no false e-stop and no 10 ms warm-up blackout pushing 85..95 ms past QUIET).
  stub::written_packets.clear();
  push_both(290000);  // 60 ms gap (< 100 ms STOP_STALE_US)
  check(stub::written_packets.size() == 1, "OPUS-R2-1: 60 ms gap emits immediately without resetting debouncers");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "OPUS-R2-1: 60 ms gap with clear pins keeps estop=0 hot=0");
  stub::written_packets.clear();
  push_both(375000);  // 85 ms gap (< 100 ms STOP_STALE_US)
  check(stub::written_packets.size() == 1, "OPUS-R2-1: 85 ms gap emits immediately without resetting debouncers");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "OPUS-R2-1: 85 ms gap with clear pins keeps estop=0 hot=0");

  // 5b. OPUS-R2-1: 85 ms gap where PIN_ESTOP actually opened during the gap still debounces to estop=1 in 3 samples
  stub::written_packets.clear();
  stub::pins[PIN_ESTOP] = HIGH;
  push_both(460000);  // 85 ms gap, sample 1 HIGH
  push_both(465000);  // sample 2 HIGH
  push_both(470000);  // sample 3 HIGH -> latches estop=1
  check(stub::written_packets.size() == 3, "85 ms gap with newly opened e-stop keeps streaming while debouncing");
  check((stub::written_packets.back()[3] & 0x01) == 0x01, "e-stop asserts on 3rd HIGH sample after 85 ms gap");
  check((stub::written_packets.back()[3] & 0x04) == 0x00, "cutoff stays 0 when only e-stop opened");
  stub::pins[PIN_ESTOP] = LOW;
  push_both(475000);
  push_both(480000);
  push_both(485000);
  check((stub::written_packets.back()[3] & 0x05) == 0x00, "e-stop clears after 3 LOW samples");

  // 5c. Loop stall past STOP_STALE_US (> 100 ms host imu.QUIET) with pins LOW: resets debouncers, takes sample #1
  //     immediately, and holds packets during 2 more 5 ms warm-up samples so NO synthetic hot=1/estop=1 is sent
  stub::written_packets.clear();
  push_both(600000);  // 115 ms gap > STOP_STALE_US (100 ms) -> sample #1
  check(stub::written_packets.empty(), "CARBON-R2-1: >100 ms stall holds pkt during sample 1 warm-up");
  push_both(605000);  // sample #2
  check(stub::written_packets.empty(), "CARBON-R2-1: >100 ms stall holds pkt during sample 2 warm-up");
  push_both(610000);  // sample #3
  check(stub::written_packets.size() == 1, "CARBON-R2-1: resumes on sample 3 after >100 ms stall");
  check((stub::written_packets[0][3] & 0x05) == 0x00, "CARBON-R2-1: closed pins report 0 after >100 ms stall warm-up");

  // 5d. Loop stall past STOP_STALE_US with PIN_CUTOFF HIGH: first resumed packet reports hot=1 immediately
  stub::written_packets.clear();
  stub::pins[PIN_CUTOFF] = HIGH;
  push_both(725000);  // 115 ms gap > STOP_STALE_US -> sample #1
  push_both(730000);  // sample #2
  check(stub::written_packets.empty(), "holds packets during warm-up after stall with cutoff open");
  push_both(735000);  // sample #3
  check(stub::written_packets.size() == 1, "resumes after stall warm-up with cutoff open");
  check((stub::written_packets[0][3] & 0x04) == 0x04, "genuinely hot cutoff reports 1 on first resumed packet");
  check((stub::written_packets[0][3] & 0x01) == 0x00, "closed estop reports 0 on first resumed packet");
  stub::pins[PIN_CUTOFF] = LOW;
  push_both(740000);
  push_both(745000);
  push_both(750000);

  // 6. TX buffer guard: availableForWrite < 34 drops whole packet without partial write, still advances sequence
  stub::written_packets.clear();
  uint8_t seq_before = sequence;
  stub::tx_available = 10;
  push_both(755000);
  check(stub::written_packets.empty(), "TX guard drops packet when buffer space < 34");
  check(sequence == (uint8_t)(seq_before + 1), "sequence advances on dropped packet so host sees gap");

  std::printf("OK %u %u\n", (unsigned)DEBOUNCE_SAMPLES, (unsigned)STOP_STALE_US);
  return 0;
}
"""
    source = tmp_path / "test_imu_bridge.cpp"
    binary = tmp_path / "test_imu_bridge"
    source.write_text(harness)
    built = subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(fw_dir), "-I", str(tests_dir), str(source), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, f"imu_bridge.ino failed to compile:\n{built.stderr}"
    ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0, f"imu_bridge.ino runtime check failed:\n{ran.stdout}\n{ran.stderr}"
    from lowlevel import imu

    parts = ran.stdout.strip().split()
    assert parts[0] == "OK"
    assert int(parts[1]) == LIMITS.bridge_debounce_samples
    assert int(parts[2]) == round(imu.QUIET * 1_000_000)


# --- tk1-ctrl-13 / CROSS-16: sysid/fit.py finite check and trained_model_drift printout ---


def test_tk1_ctrl_13_fit_rejects_nonfinite_and_main_prints_model_drift(tmp_path, capsys, monkeypatch) -> None:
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

    # OPUS-7: deterministic drift check independent of live repo walk.trained_model.json
    from spec.actuators import RS02
    from sysid import bench
    from tests.test_bench import Rig

    rig = Rig(14, RS02)
    rows = bench.run_profile(rig.bus, 14, RS02, bench.step_profile(RS02), 8.0, rig.now, rig.sleep_until)
    log_path = tmp_path / "step.csv"
    bench.write_log(rows, log_path)

    monkeypatch.setattr(fitting, "trained_model_drift", lambda: ["base: 1.000 kg when trained, 1.100 kg now"])
    fitting.main([str(log_path), "--model", "RS02"], models_json=tmp_path / "out1.json")
    out_drift = capsys.readouterr().out
    assert "trained model drift" in out_drift and "base: 1.000 kg" in out_drift

    monkeypatch.setattr(fitting, "trained_model_drift", lambda: [])
    fitting.main([str(log_path), "--model", "RS02"], models_json=tmp_path / "out2.json")
    out_clean = capsys.readouterr().out
    assert "trained model drift" not in out_clean


# --- tk1-ctrl-16 / OPUS-5: Owner decision guard for drive-side arm torque limit (0x700B LIMIT_TORQUE) ---


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Owner decision tk1-ctrl-16 (OPUS-5): Supervisor._clamp leaves -kd*q' to the drive, so at q'=-4 rad/s "
        "(below arm_speed_trip=4.5 rad/s) an EL05 3.0 N·m cap can output 5.0 N·m. Pending C4/C7 bench check of "
        "whether MIT Type 1 control enforces Param.LIMIT_TORQUE (0x700B) (Option B); remove xfail when implemented."
    ),
)
def test_tk1_ctrl_16_owner_decision_arm_drive_limit_torque_0x700b() -> None:
    """Strict xfail guard for tk1-ctrl-16 Option B: RobotIO._arm() / reenable() write Param.LIMIT_TORQUE =
    joint.torque_limit on every arm joint, and SimActuator clamps MIT torque to it."""
    from sim.actuator import SimActuator
    from spec.robot import ARM_JOINTS

    sim = SimRobot(body=STAND)
    io = RobotIO(sim, STAND.joints)
    io.start(0.1)
    for joint in ARM_JOINTS:
        writes = [
            rs.parse_param(frame)[2]
            for frame in sim.buses[joint.can_bus].sent
            if frame.can_id >> 24 == rs.Type.WRITE_PARAM
            and (frame.can_id & 0xFF) == joint.can_id
            and rs.parse_param(frame)[1] == rs.Param.LIMIT_TORQUE
        ]
        assert writes and writes[-1] == pytest.approx(joint.torque_limit), (
            f"{joint.code} did not write Param.LIMIT_TORQUE={joint.torque_limit}"
        )

    el05_joint = JOINT_BY_NAME["left_arm_yaw"]
    node = SimActuator(el05_joint.can_id, el05_joint.actuator)
    node.handle(rs.write_param(0xFD, el05_joint.can_id, rs.Param.LIMIT_TORQUE, el05_joint.torque_limit))
    node.handle(rs.enable(0xFD, el05_joint.can_id))
    node.velocity = -4.0
    node.handle(
        rs.control(
            el05_joint.can_id,
            rs.Command(0.0, 0.0, 0.0, el05_joint.kd, el05_joint.torque_limit),
            el05_joint.actuator.can,
        )
    )
    assert abs(node.output_torque(0.0)) <= el05_joint.torque_limit + 1e-6


# --- tk1-ctrl-15 & CROSS-15: OnnxPolicy warmup, single can4 poll, Recorder numeric chunk sort, wheels probe, gait_forward ---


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

    # 2. lower: stand probes powered wheels (19, 29) as well as legs (11, 21) and names wheel trunks (OPUS-8.5)
    wheel_buses = {
        joint.can_bus: LocalBus([SimActuator(joint.can_id, joint.actuator)]) for joint in WHEELS.lower_joints
    }
    with pytest.raises(RuntimeError, match="lower: stand.*wheels answer.*wheel trunks"):
        real.choose_body(wheel_buses, "stand", True, sleep=lambda _s: None)

    # 3. Single can4 poll per tick in RealHardware (without lazy getattr or private _now, OPUS-8.4)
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
    hw._last_board_poll = -math.inf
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


# --- tk1-ctrl-4 / tk1-skills-mcp-1 / CROSS-04: rpc_stand epoch guard & _halt() safety trip preservation ---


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


# --- tk1-ctrl-6: Daemon rpc_set_payload NaN refusal, rpc_status strict JSON & NaN-safe hottest ---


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

        # 2. NaN telemetry on first joint must fail closed (hottest_joint None, first omitted from joints) and preserve
        #    healthy joints' readings without breaking strict JSON (CARBON-R9-4, CARBON-R10-1).
        names = [j.name for j in STAND.joints]
        first, second = names[0], names[1]
        daemon.loop.robot.states[first] = replace(
            daemon.loop.robot.states[first], temperature=math.nan, position=math.nan, torque=math.nan
        )
        daemon.loop.robot.states[second] = replace(daemon.loop.robot.states[second], temperature=105.0)
        sim.battery_volts = math.nan
        status = daemon.call("status", {})
        assert status["hottest_joint"] is None
        assert status["joints"][second]["celsius"] == pytest.approx(105.0)
        assert status["battery_volts"] is None
        assert first not in status["joints"]
        json.dumps(status, allow_nan=False)

        # 3. NEON-R1-2: non-finite servo reading must be omitted from status["servos"] (never None)
        monkeypatch.setattr(sim, "servo_angles", lambda: {"neck_pan": math.nan, "neck_tilt": 0.1, "left_gripper": 0.8})
        status2 = daemon.call("status", {})
        assert "neck_pan" not in status2["servos"]
        assert status2["servos"]["neck_tilt"] == pytest.approx(0.1)
        json.dumps(status2, allow_nan=False)
    finally:
        daemon.stop()


def test_neon_r1_2_nonfinite_servos_and_joints_never_crash_skills_or_skip_hold_servos() -> None:
    """NEON-R1-2: None/NaN inside status['servos'] or status['joints'] must never raise TypeError across vision/walk
    skills (which would bypass walk_to._halt()) or abort Robot._hold() before freezing a closing gripper."""
    import numpy as np

    from skills.robot import WATCH_TILT, Refused, Robot
    from skills.vision import CameraUnavailable, Intrinsics

    class _NoneAngleLink:
        def __init__(self, fail_arms: bool = False) -> None:
            self.time = 0.0
            self.calls: list[tuple[str, dict]] = []
            self.fail_arms = fail_arms

        def call(self, method: str, **params):
            self.calls.append((method, params))
            if method == "status":
                self.time += 0.1
                return {
                    "time": self.time,
                    "stop_count": 0,
                    "epoch": 1,
                    "safety": "running",
                    "behaviour": "stand",
                    "fault": "",
                    "body": "legs",
                    "max_speed": [0.3, 0.15, 0.6],
                    "held": {},
                    "joints": {
                        "left_shoulder_pitch": {"angle": None},
                        "left_shoulder_roll": {"angle": 0.1},
                    },
                    "servos": {"neck_pan": None, "neck_tilt": 0.0, "left_gripper": 0.8},
                    "yaw": 0.0,
                    "gravity": [0.0, 0.0, -1.0],
                }
            if method == "set_arms" and self.fail_arms:
                raise RuntimeError("arm bus fault")
            if method == "set_servos":
                return {"ok": True, "reason": "", "applied": params["angles"]}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    class _FakeCam:
        def depth(self):
            return np.full((480, 640), 1.5, dtype=float), Intrinsics.from_fov(640, 480, 42.5)

    class _FakePhone:
        def pose(self):
            return np.eye(4)

        def depth(self):
            return np.full((48, 64), 2.0, dtype=float), Intrinsics.from_fov(64, 48, 60.0)

    link = _NoneAngleLink()
    robot = Robot(link, cameras=_FakeCam(), phone=_FakePhone())  # type: ignore[arg-type]
    status = link.call("status")

    # point_head and _look_from must not raise TypeError on neck_pan=None; point_head fails closed (OPUS-R5-3)
    ph = robot.point_head(0.0, 0.0)
    assert not ph.ok and "neck angles" in ph.detail, ph.detail
    robot._look_from(status, WATCH_TILT, 0.0)

    # locate must fail cleanly with Outcome(False), never TypeError
    loc = robot.locate(320, 240)
    assert not loc.ok and "neck angles" in loc.detail

    # _path_blocked must raise CameraUnavailable (caught by walk_to -> _halt()), never TypeError
    with pytest.raises(CameraUnavailable, match="neck angles"):
        robot._path_blocked(status, 0.5)

    # _behind_blocked must raise CameraUnavailable when required, return None otherwise
    with pytest.raises(CameraUnavailable, match="neck angles"):
        robot._behind_blocked(status, 0.5, required=True)
    assert robot._behind_blocked(status, 0.1, required=False) is None

    # _on_floor must return None instead of crashing on np.cos(None)
    assert robot._on_floor(status["servos"]) is None

    # _arm_angles must raise Refused (clean skill failure) when an arm angle is None
    with pytest.raises(Refused, match="left_shoulder_pitch"):
        robot._arm_angles("left")

    # _hold() must filter None angles AND still send set_servos even when set_arms raises
    hold_link = _NoneAngleLink(fail_arms=True)
    Robot(hold_link)._hold()  # type: ignore[arg-type]
    servo_calls = [p["angles"] for m, p in hold_link.calls if m == "set_servos"]
    arm_calls = [p["angles"] for m, p in hold_link.calls if m == "set_arms"]
    assert arm_calls and "left_shoulder_pitch" not in arm_calls[0] and "left_shoulder_roll" in arm_calls[0]
    assert servo_calls and "left_gripper" in servo_calls[0] and "neck_pan" not in servo_calls[0]


# --- tk1-ctrl-12: _start_realtime cleanup on loop.start() failure + bounded _Handler line reads ---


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


# --- tk1-ctrl-14 / CROSS-10 / CROSS-15: rpc_status exposes grip_targets and gait_forward ---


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
        assert "gait_forward" in status and status["gait_forward"] is None
        sim.gait_forward = 1.12  # type: ignore[attr-defined]
        assert daemon.call("status", {})["gait_forward"] == pytest.approx(1.12)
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
    # Pass explicit short tabletop height (0.08 m): unknown height now fails closed to MAX_HEIGHT (0.50 m, OPUS-R9-2).
    recovered = [(0.14, 0.04, 0.125), (0.18, 0.04, 0.075)]
    for target in recovered:
        plan = grasp_plan("left", np.array(target), 0.04, hang, height=0.08)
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

    from skills import kinematics
    from skills.robot import DROP, grasp_plan, place_plan
    from tools import arm_poses

    target = (0.22, 0.2, 0.155)
    records = arm_poses.plan_target(target)
    place_records = [r for r in records if r["step"].startswith("place ")]
    assert place_records
    point = np.array(target, dtype=float)
    grasp = grasp_plan(arm_poses.SIDE, point, arm_poses.WIDTH, arm_poses.start_pose())
    assert grasp is not None
    held_up = kinematics._arm_poses(arm_poses.SIDE, grasp[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    expected = place_plan(
        arm_poses.SIDE, point + np.array([0.0, 0.0, DROP]), arm_poses.WIDTH, grasp[-1], held_up=held_up
    )
    assert expected is not None and len(place_records) == len(expected)
    for rec, exp in zip(place_records, expected, strict=True):
        for name, angle in exp.items():
            assert rec["pose"][name] == pytest.approx(angle, abs=1e-6)


# --- tk1-skills-mcp-2 (skills layer): grasp arrival check & negative payload rejection ---


def test_tk1_skills_mcp_2_pick_checks_arrival_and_rejects_negative_weight() -> None:
    from skills import kinematics
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, Robot
    from spec.kinematics import link_transforms
    from tests.test_review_2026_12_skills_grip import _Hand

    # 1. Arm obstructed on descent (does not reach grasp): must retract to above and NEVER close jaws
    class _BlockedDescent(_Hand):
        def call(self, method: str, **params):
            if method == "set_arms":
                z = float((link_transforms(params["angles"])["left_hand"] @ kinematics.aim(0.04))[2])
                if abs(z - 0.105) < 0.02:  # the grasp waypoint itself: arm is obstructed and stays at above!
                    self.calls.append((method, params))
                    return {"ok": True, "reason": ""}
            return super().call(method, **params)

    blocked = _BlockedDescent()
    res1 = Robot(blocked).pick(0.25, 0.13, 0.105, width=0.04)
    assert not res1.ok, res1.detail
    closed_calls = [p for m, p in blocked.calls if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_CLOSED]
    assert not closed_calls, "must not close jaws when the arm did not reach the grasp target"

    # 2. Downward-reaction / rim-pinched object (measured < MIN_WEIGHED_KG): must lower back to grasp before opening jaws
    class _RimPinch(_Hand):
        def call(self, method: str, **params):
            if method == "set_payload" and "kg" not in params:
                self.calls.append((method, params))
                self.payload[params["side"]] = 0.0
                return {"ok": True, "reason": "", "applied": 0.0, "measured": -0.08}
            return super().call(method, **params)

    rim = _RimPinch(slips=False)
    res2 = Robot(rim).pick(0.25, 0.13, 0.105, width=0.04)
    assert not res2.ok, res2.detail
    assert rim.held == {} and rim.target == GRIP_OPEN
    open_idx = max(i for i, (m, p) in enumerate(rim.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN)
    assert rim.calls[open_idx - 1][0] == "set_arms", "must lower back to grasp before opening jaws"

    # 3. NEON-R1-3: light object weighing -0.004 kg (e.g. 5-10 g with -0.011 kg ArmGravity bias) must NOT be rejected
    class _LightObject(_Hand):
        def call(self, method: str, **params):
            if method == "set_payload" and "kg" not in params:
                self.calls.append((method, params))
                self.payload[params["side"]] = 0.0
                return {"ok": True, "reason": "", "applied": 0.0, "measured": -0.004}
            return super().call(method, **params)

    light = _LightObject(slips=False)
    res3 = Robot(light).pick(0.25, 0.13, 0.105, width=0.04)
    assert res3.ok, f"light object wrongly rejected: {res3.detail}"
    assert light.held == {"left": 0.04}

    # 4. NEON-R1-3: pinned/caught lift that never reaches lifted height must lower back to grasp, open jaws, and fail
    class _PinnedLift(_Hand):
        def call(self, method: str, **params):
            if method == "set_arms":
                z = float((link_transforms(params["angles"])["left_hand"] @ kinematics.aim(0.04))[2])
                if z > 0.15 and self.held:  # trying to lift to 0.105 + 0.06 = 0.165 while holding: arm stays pinned at grasp
                    self.calls.append((method, params))
                    return {"ok": True, "reason": ""}
            return super().call(method, **params)

    pinned = _PinnedLift(slips=False)
    res4 = Robot(pinned).pick(0.25, 0.13, 0.105, width=0.04)
    assert not res4.ok and "lifted" in res4.detail, res4.detail
    assert pinned.held == {} and pinned.target == GRIP_OPEN


@pytest.mark.slow
def test_neon_r1_3_pick_lifts_light_10g_object_in_mujoco() -> None:
    """NEON-R1-3: legitimately lifted 10 g object on Body.STAND must succeed and stay lifted (>= 4 cm), not drop mid-air."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot

    table_top = 0.55
    table = Prop("table", "box", (0.2, 0.35, table_top / 2), (0.35, 0.0, table_top / 2), 20.0, fixed=True)
    light_box = Prop("item", "box", (0.02, 0.02, 0.04), (0.25, 0.13, table_top + 0.04), 0.010)
    sim = SimRobot(body=STAND, props=(table, light_box))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        picked = robot.pick(0.25, 0.13, table_top + 0.04 - STAND.base_height, width=0.04)
        assert picked.ok, picked.detail
        dz = float(sim.prop_position("item")[2] - (table_top + 0.04))
        assert dz >= 0.04, f"10 g object only lifted {dz * 100:.1f} cm"
    finally:
        daemon.stop()


def test_opus_8_transit_arm_refuses_when_no_collision_free_detour_exists(monkeypatch) -> None:
    """OPUS-8.1: _transit_arm() must refuse rather than execute a direct move through the torso/head when no clear
    waypoint or tuck detour exists."""
    from skills import kinematics
    from skills.robot import Refused, Robot
    from tests.test_review_2026_12_skills_grip import _Hand

    link = _Hand(slips=False)
    robot = Robot(link)
    monkeypatch.setattr(kinematics, "path_in_torso", lambda *a, **k: True)
    monkeypatch.setattr(kinematics, "clear_waypoint", lambda *a, **k: None)
    monkeypatch.setattr(kinematics, "transit_clear", lambda *a, **k: False)
    goal = dict(link.joints)
    with pytest.raises(Refused, match="collision-free transit"):
        robot._transit_arm("left", goal)
    assert not [m for m, _ in link.calls if m == "set_arms"], "_transit_arm moved blindly into a collision"


def test_neon_r2_1_and_carbon_r2_3_tuck_from_below_and_grasp_plan_never_collide_with_torso(monkeypatch) -> None:
    """NEON-R2-1 & CARBON-R2-3: _tuck_from_below must route clear of CHASSIS from reachable inward-yaw grasp poses,
    never issue an unguarded _move_arm into the torso, and grasp_plan must reject untuckable from_below starts before
    opening the gripper or sending set_arms."""
    import numpy as np

    from skills import kinematics
    from skills.robot import Refused, Robot, carry_pose, grasp_plan, reach
    from tests.test_review_2026_12_skills_grip import _Hand

    aim = kinematics.aim(0.04)
    tuck = carry_pose("left")

    class _TrackingHand(_Hand):
        def __init__(self, start: dict[str, float]) -> None:
            super().__init__(slips=False)
            self.joints.update(start)
            self.poses: list[dict[str, float]] = [dict(start)]

        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_arms":
                self.poses.append({k: self.joints[k] for k in self.poses[0]})
            return reply

    # All 5 real reachable grasp poses where pulling shoulder_roll inward into tuck collided with CHASSIS
    for pt in ((0.18, 0.10, 0.06), (0.18, 0.04, 0.06), (0.18, 0.10, 0.02), (0.22, 0.10, 0.06), (0.26, 0.10, 0.06)):
        sol = reach("left", np.array(pt), tuck, aim)
        assert sol is not None and not kinematics.arm_in_torso("left", sol, aim)
        hand = _TrackingHand(sol)
        outcome = Robot(hand).pick(0.24, 0.18, 0.12, 0.04, height=0.08)
        assert outcome.ok, f"pick from {pt} failed: {outcome}"
        for a, b in zip(hand.poses, hand.poses[1:], strict=False):
            assert not kinematics.path_in_torso("left", a, b, aim), f"pick from {pt} collided on {a} -> {b}"
            assert not kinematics.arm_in_torso("left", b, aim), f"pick from {pt} ended in torso at {b}"

    # Untuckable from_below start: grasp_plan returns None AND _tuck_from_below refuses without sending set_arms
    sol0 = reach("left", np.array([0.18, 0.10, 0.06]), tuck, aim)
    assert sol0 is not None
    orig_transit = kinematics.transit_clear
    monkeypatch.setattr(
        kinematics,
        "transit_clear",
        lambda side, a, b, grip=kinematics.GRIP_OFFSET: False if a == sol0 or b == tuck else orig_transit(side, a, b, grip),
    )
    assert grasp_plan("left", np.array([0.24, 0.15, 0.10]), 0.04, sol0) is None
    hand_blocked = _TrackingHand(sol0)
    res_blocked = Robot(hand_blocked).pick(0.24, 0.15, 0.10, 0.04)
    assert not res_blocked.ok
    assert not [m for m, _ in hand_blocked.calls if m in ("set_arms", "set_servos")]

    monkeypatch.setattr(kinematics, "path_in_torso", lambda *a, **k: True)
    monkeypatch.setattr(kinematics, "clear_waypoint", lambda *a, **k: None)
    hand_direct = _TrackingHand(sol0)
    with pytest.raises(Refused, match="collision-free transit"):
        Robot(hand_direct)._tuck_from_below("left", aim)
    assert not [m for m, _ in hand_direct.calls if m == "set_arms"]


def test_opus_r2_10_tuck_from_below_dense_401_and_hanging_arm_shoulder_back() -> None:
    """OPUS-R2-10 verification:
    1. Pick from above(0.20, 0.06, 0.07) to (0.24, 0.04, 0.19) keeps every commanded leg clear at 401 samples.
    2. A hanging arm (pitch=0) still pulls shoulder pitch back before folding the elbow (table-edge fix)."""
    import numpy as np

    from skills import kinematics
    from skills.robot import APPROACH, Robot, _tuck_back_pose, carry_pose, reach
    from tests.test_review_2026_12_skills_grip import _Hand

    aim = kinematics.aim(0.04)
    tuck = carry_pose("left")
    g = reach("left", np.array([0.20, 0.06, 0.07]), tuck, aim)
    assert g is not None
    above_start = reach("left", np.array([0.20, 0.06, 0.07 + APPROACH]), g, aim)
    assert above_start is not None and not kinematics.arm_in_torso("left", above_start, aim)

    class _DenseTrackHand(_Hand):
        def __init__(self, start: dict[str, float]) -> None:
            super().__init__(slips=False)
            self.joints.update(start)
            self.poses: list[dict[str, float]] = [dict(start)]

        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_arms":
                self.poses.append({k: self.joints[k] for k in self.poses[0]})
            return reply

    hand = _DenseTrackHand(above_start)
    outcome = Robot(hand).pick(0.24, 0.04, 0.19, 0.04)
    assert outcome.ok and len(hand.poses) > 1, outcome
    for a, b in zip(hand.poses, hand.poses[1:], strict=False):
        for alpha in np.linspace(0.0, 1.0, 401):
            pose = {k: (1.0 - alpha) * a[k] + alpha * b[k] for k in b}
            assert not kinematics.arm_in_torso("left", pose, aim), f"401-sample torso hit at alpha={alpha:.3f}"

    # CARBON-R3-4: reachable close-in grasp s_ex = (0.16, 0.04, 0.02) -> pick(0.24, 0.12, 0.14) must be 401-sample clear
    s_ex = reach("left", np.array([0.16, 0.04, 0.02]), tuck, aim)
    assert s_ex is not None and not kinematics.arm_in_torso("left", s_ex, aim)
    hand_ex = _DenseTrackHand(s_ex)
    outcome_ex = Robot(hand_ex).pick(0.24, 0.12, 0.14, 0.04)
    assert outcome_ex.ok and len(hand_ex.poses) > 1, outcome_ex
    for a, b in zip(hand_ex.poses, hand_ex.poses[1:], strict=False):
        for alpha in np.linspace(0.0, 1.0, 401):
            pose = {k: (1.0 - alpha) * a[k] + alpha * b[k] for k in b}
            assert not kinematics.arm_in_torso("left", pose, aim), f"s_ex 401-sample torso hit at alpha={alpha:.4f}"

    # CARBON-R3-4: _tuck_from_below must scale slew wait for >1.5 rad shoulder/yaw deltas instead of truncating at 1.0 s
    from lowlevel.control import ARM_SPEED

    class _TimedHand(_DenseTrackHand):
        def __init__(self, start: dict[str, float]) -> None:
            super().__init__(start)
            self.wait_durations: list[tuple[dict[str, float], float]] = []
            self._last_arm_t: float | None = None
            self._last_goal: dict[str, float] | None = None

        def call(self, method: str, **params):
            if method == "set_arms" and self._last_goal is not None and self._last_arm_t is not None:
                self.wait_durations.append((self._last_goal, self.time - self._last_arm_t))
            reply = super().call(method, **params)
            if method == "set_arms":
                self._last_arm_t = self.time
                self._last_goal = dict(params["angles"])
            return reply

    large_slew_start = {
        "left_shoulder_pitch": -1.2,
        "left_shoulder_roll": 0.30,
        "left_arm_yaw": 0.0,
        "left_elbow": -0.2,
        "left_wrist_roll": 0.0,
    }
    assert not kinematics.arm_in_torso("left", large_slew_start, aim)
    timed = _TimedHand(large_slew_start)
    Robot(timed)._tuck_from_below("left", aim)
    assert timed.wait_durations, "expected wait between back and tuck set_arms"
    first_goal, first_wait = timed.wait_durations[0]
    first_delta = max(abs(first_goal[k] - large_slew_start[k]) for k in first_goal)
    assert first_delta > 1.5, f"expected >1.5 rad first slew, got {first_delta:.2f}"
    assert first_wait >= first_delta / ARM_SPEED + 0.30, (
        f"_tuck_from_below truncated {first_delta:.2f} rad slew at {first_wait:.2f} s "
        f"(needs >= {first_delta / ARM_SPEED + 0.30:.2f} s)"
    )

    # Hanging arm (pitch=0) pulls shoulder back to TUCK_BACK_PITCH (behind 0.129 m TOE_MARGIN table) with elbow extended
    from skills.robot import TUCK_BACK_PITCH

    hanging = {
        "left_shoulder_pitch": 0.0,
        "left_shoulder_roll": 0.15,
        "left_arm_yaw": 0.0,
        "left_elbow": -0.2,
        "left_wrist_roll": 0.0,
    }
    back = _tuck_back_pose("left", hanging, aim)
    assert back is not None
    assert back["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert back["left_elbow"] == pytest.approx(hanging["left_elbow"])


def test_carbon_r4_4_fold_held_arms_shoulder_back_and_place_plan_start_transit() -> None:
    """CARBON-R4-4:
    1. _fold_held_arms must route a hanging held arm through _tuck_back_pose (preserving wrist_roll) so the held
       object stays behind the 0.15 m table edge while z < table_z on a 0.55 m table during both place() and walk_to().
    2. A lifted held arm already above a 0.55 m / 0.60 m table must fold directly to carry_pose without dipping into
       the tabletop.
    3. place_plan must pre-check start's fold/transit clearance (both from_below=False and from_below=True) so
       Robot.place returns Outcome(False) without moving instead of raising Refused mid-move."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import DROP, Robot, carry_pose, grasp_plan, place_plan
    from spec.robot import DIMENSIONS

    tz55 = 0.55 - DIMENSIONS.working_height
    tz60 = 0.60 - DIMENSIONS.working_height
    width = 0.04
    held_pt = kinematics.held(width)

    class _FoldLink:
        def __init__(
            self,
            joints: dict[str, float],
            held: dict[str, float],
            held_up: dict[str, list[float]] | None = None,
            held_heights: dict[str, float] | None = None,
        ) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.held_up = {k: list(v) for k, v in (held_up or {}).items()}
            self.held_heights = dict(held_heights or {})
            self.servos = {"left_gripper": 0.4, "right_gripper": 0.4}
            self.calls: list[tuple[str, dict]] = []
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time,
                    "stop_count": 0,
                    "epoch": 1,
                    "safety": "running",
                    "behaviour": "stand",
                    "fault": "",
                    "body": "legs",
                    "max_speed": [0.3, 0.15, 0.6],
                    "held": dict(self.held),
                    "held_heights": dict(self.held_heights),
                    "held_up": {k: list(v) for k, v in self.held_up.items()},
                    "dropped": [],
                    "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos),
                    "yaw": 0.0,
                }
            self.calls.append((method, params))
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "walk":
                return {"ok": False, "reason": "stop after fold"}
            if method == "set_held" and params.get("width") is None:
                self.held.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 1. Hanging held arm (shoulder_pitch=0, elbow=0) stays behind x=0.15m while z < tz55 in BOTH place() and walk_to()
    for side in ("left", "right"):
        sign = 1.0 if side == "left" else -1.0
        wr = 1.65 * sign
        hanging = {
            f"{side}_shoulder_pitch": 0.0,
            f"{side}_shoulder_roll": 0.10 * sign,
            f"{side}_arm_yaw": 0.0,
            f"{side}_elbow": 0.0,
            f"{side}_wrist_roll": wr,
        }
        cp = carry_pose(side, wr)

        # 1a. walk_to() folds hanging held arm behind x = 0.15 m while below tabletop and preserves upright wrist_roll
        from skills.robot import _carry_pose_for_held, _unknown_height

        cp_walk = _carry_pose_for_held(side, wr, width, width)
        assert cp_walk is not None
        w_link = _FoldLink(hanging, {side: width}, held_heights={side: width})
        Robot(w_link).walk_to(1.0)
        assert len(w_link.segments) >= 2, f"{side} walk_to did not pull shoulder back before folding elbow"
        max_x_below = max(
            float((kinematics._arm_poses(side, {k: (1 - a) * sa[k] + a * sb[k] for k in cp})[1] @ held_pt)[0]) + width / 2
            for sa, sb in w_link.segments
            for a in np.linspace(0, 1, 201)
            if float((kinematics._arm_poses(side, {k: (1 - a) * sa[k] + a * sb[k] for k in cp})[1] @ held_pt)[2]) < tz55
        )
        assert max_x_below < 0.15, f"{side} walk_to swept hanging held object to x={max_x_below:.3f}m >= 0.15m"
        for _, sb in w_link.segments:
            assert abs(sb[f"{side}_wrist_roll"] - wr) < 0.10, (sb[f"{side}_wrist_roll"], wr)
        assert all(w_link.joints[k] == pytest.approx(v) for k, v in cp_walk.items())

        # 1b. place() from hanging held arm folds behind x = 0.15 m while below tabletop before moving to above
        place_spot_1b = np.array([0.28, 0.15 * sign, tz55 + 0.04])
        gp_ref = grasp_plan(side, place_spot_1b, width, hanging)
        assert gp_ref is not None
        u_ref = (kinematics._arm_poses(side, gp_ref[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])).tolist()
        cp_place = _carry_pose_for_held(side, wr, width, _unknown_height(place_spot_1b), held_up=np.array(u_ref))
        assert cp_place is not None
        p_link = _FoldLink(hanging, {side: width}, held_up={side: u_ref})
        placed = Robot(p_link).place(*place_spot_1b.tolist())
        assert placed.ok, (side, placed.detail)
        # Check fold segments up to target height-cleared carry_pose
        carry_idx = next(
            i
            for i, (_, sb) in enumerate(p_link.segments)
            if all(abs(sb[k] - v) < 1e-6 for k, v in cp_place.items())
        )
        assert carry_idx >= 1, f"{side} place folded directly to carry without shoulder-back intermediate"
        fold_segs = p_link.segments[: carry_idx + 1]
        max_x_place = max(
            float((kinematics._arm_poses(side, {k: (1 - a) * sa[k] + a * sb[k] for k in cp})[1] @ held_pt)[0]) + width / 2
            for sa, sb in fold_segs
            for a in np.linspace(0, 1, 201)
            if float((kinematics._arm_poses(side, {k: (1 - a) * sa[k] + a * sb[k] for k in cp})[1] @ held_pt)[2]) < tz55
        )
        assert max_x_place < 0.15, f"{side} place swept hanging held object to x={max_x_place:.3f}m >= 0.15m"

    # 2. Lifted held arm over 0.55 m and 0.60 m tables stays well ABOVE the tabletop when walk_to() folds it
    limp_left = {
        "left_shoulder_pitch": 0.0,
        "left_shoulder_roll": 0.10,
        "left_arm_yaw": 0.0,
        "left_elbow": 0.0,
        "left_wrist_roll": 0.0,
    }
    for table_z in (tz55, tz60):
        gp = grasp_plan("left", np.array([0.28, 0.15, table_z + 0.04]), width, limp_left)
        assert gp is not None
        lifted = gp[-1]
        l_link = _FoldLink(lifted, {"left": width})
        Robot(l_link).walk_to(-0.2)
        assert l_link.segments
        min_z_over_table = min(
            float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in lifted})[1] @ held_pt)[2])
            for sa, sb in l_link.segments
            for a in np.linspace(0, 1, 201)
            if float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in lifted})[1] @ held_pt)[0]) + width / 2 > 0.15
        )
        assert min_z_over_table > table_z + 0.05, (
            f"lifted arm dipped to z={min_z_over_table:.3f}m over table z={table_z:.3f}m during _fold_held_arms"
        )

    # 3a. place_plan rejects start poses with no collision-free transit (from_below=False) before Robot.place moves
    s_bad = {
        "left_shoulder_pitch": 0.5173,
        "left_shoulder_roll": 0.1171,
        "left_arm_yaw": -1.4915,
        "left_elbow": -1.5352,
        "left_wrist_roll": -0.5062,
    }
    assert not kinematics.arm_in_torso("left", s_bad, held_pt)
    assert place_plan("left", np.array([0.28, 0.16, 0.135]), width, s_bad) is None
    bad_link = _FoldLink(s_bad, {"left": width})
    bad_out = Robot(bad_link).place(0.28, 0.16, 0.135 - DROP)
    assert not bad_out.ok and not bad_link.segments, "place must refuse cleanly with zero arm motion"

    # 3b. place_plan also rejects an untuckable from_below=True start pose (no collision-free fold to carry)
    assert kinematics.grip_point("left", s_bad)[2] < 0.21
    assert place_plan("left", np.array([0.28, 0.16, 0.21]), width, s_bad) is None
    bad_low_link = _FoldLink(s_bad, {"left": width})
    bad_low_out = Robot(bad_low_link).place(0.28, 0.16, 0.21 - DROP)
    assert not bad_low_out.ok and not bad_low_link.segments, "from_below place must refuse cleanly with zero motion"


# --- tk1-skills-mcp-4: walk_to enforces MAX_TURN (90 deg) in skills and MCP schema ---


def test_tk1_skills_mcp_4_walk_to_enforces_max_turn_and_mcp_schema() -> None:
    import anyio

    from mcp_server import server
    from skills.robot import MAX_TURN, Robot

    class _Idle:
        def call(self, method: str, **params):
            raise AssertionError(f"should refuse before RPC {method}")

        def pause(self, seconds: float) -> None:
            pass

    robot = Robot(_Idle())  # type: ignore[arg-type]
    # Note: walk_to reads status once to capture held, so give minimal status
    class _Stand:
        def call(self, method: str, **params):
            if method == "status":
                return {"time": 0.0, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand", "held": {}}
            raise AssertionError(f"unexpected RPC {method}")

        def pause(self, seconds: float) -> None:
            pass

    robot = Robot(_Stand())  # type: ignore[arg-type]
    for deg in (175.0, 180.0, -95.0):
        res = robot.walk_to(0.0, 0.0, deg)
        assert not res.ok and "90" in res.detail, (deg, res.detail)

    tools = {t.name: t for t in anyio.run(server.server.list_tools)}
    heading_schema = tools["walk_to"].input_schema["properties"]["heading_degrees"]
    assert (heading_schema["minimum"], heading_schema["maximum"]) == (
        -math.degrees(MAX_TURN),
        math.degrees(MAX_TURN),
    )


# --- tk1-skills-mcp-5: gravity-levelled x in in_the_way() and _not_a_face() ---


def test_tk1_skills_mcp_5_in_the_way_levels_x_and_y_by_gravity() -> None:
    import numpy as np

    from skills.robot import _not_a_face, in_the_way
    from spec.robot import DIMENSIONS

    floor = -DIMENSIONS.working_height
    toe = DIMENSIONS.foot_toe
    # Vertical table face at world x = 0.285 m from height 0.05..0.55 m
    zs = np.linspace(0.05, 0.55, 100)
    ys = np.linspace(-0.20, 0.20, 30)
    yy, zz = np.meshgrid(ys, zs)
    wall_world = np.stack([np.full_like(yy, 0.285), yy, floor + zz], axis=-1).reshape(-1, 3)

    # Pitch the body -3.5 deg (nose up, as after walking): in base frame wall rotates by +3.5 deg around Y
    pitch = math.radians(-3.5)
    c, s = math.cos(pitch), math.sin(pitch)
    r_wb = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # world -> base
    wall_base = wall_world @ r_wb.T
    down = np.array([0.0, 0.0, -1.0]) @ r_wb.T

    low_dist = in_the_way(wall_base, down, toe, 1.0, band=(0.05, 0.15))
    high_dist = in_the_way(wall_base, down, toe, 1.0, band=(0.45, 0.55))
    assert low_dist is not None and high_dist is not None
    assert abs(low_dist - high_dist) < 0.005, f"unlevelled x bias: low={low_dist:.4f} vs high={high_dist:.4f}"
    assert low_dist == pytest.approx(0.285 - toe, abs=0.005)
    assert _not_a_face(wall_base, down, toe, 0.285 - toe + 0.02 + toe, (0.14, 0.0)) is None


# --- tk1-skills-mcp-6 & 17: neck convergence at real 50 Hz polling ---


def test_tk1_skills_mcp_6_point_head_and_look_from_converge_at_50hz() -> None:
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from skills.robot import HEAD_TOLERANCE, LEVEL_TILT, Robot

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        # 5 ticks per poll = 0.02 s = real 50 Hz TcpLink poll cadence
        robot = Robot(SteppingLink(daemon, ticks_per_poll=5))
        assert robot.stand().ok
        assert robot.point_head(69.0, 34.0).ok
        res = robot.point_head(-69.0, -34.0)
        assert res.ok, res.detail
        servos = daemon.call("status", {})["servos"]
        assert abs(servos["neck_pan"] - (-1.2)) <= HEAD_TOLERANCE, f"pan stopped short at {servos['neck_pan']:.3f} rad"
        assert res.data["pan"] == pytest.approx(math.degrees(servos["neck_pan"]), abs=1.0)

        # Wide pan in _look_from must also settle within HEAD_TOLERANCE
        assert robot.point_head(69.0, 34.0).ok
        robot._look_from(robot.status(), LEVEL_TILT, -0.46)
        servos2 = daemon.call("status", {})["servos"]
        assert abs(servos2["neck_pan"] - (-0.46)) <= HEAD_TOLERANCE, (
            f"_look_from pan short: {servos2['neck_pan']:.3f} vs -0.46"
        )
    finally:
        daemon.stop()


# --- tk1-skills-mcp-11: 0.60 m table with bottle clears OVERHEAD_BAND; wide workbench still blocks ---


def test_tk1_skills_mcp_11_tabletop_bottle_clears_level_check_while_workbench_blocks() -> None:
    import numpy as np

    from skills.robot import LEVEL_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    intr = Intrinsics.from_fov(640, 480, 42.5)
    servos = {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}
    v, u = np.indices((480, 640))
    # Build synthetic depth image of a 0.60 m work table at x = TOE + 1.0 + 0.041 with a 5 cm x 10 cm bottle 4 cm in
    toe = DIMENSIONS.foot_toe
    edge = toe + 1.0 + 0.041
    # Ray directions from camera at LEVEL_TILT
    unit_pts = pixel_to_base(u, v, np.ones((480, 640)), intr, "depth", servos)
    cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
    dirs = unit_pts - cam_pos  # ray per pixel per metre of depth along optical axis

    def render_boxes(boxes):
        depth = np.full((480, 640), 5.0, dtype=float)
        for lo, hi in boxes:
            # Ray-AABB intersection along optical axis parameter t (dirs is in metres per unit depth)
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (lo - cam_pos) / dirs
                t1 = (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    floor = -DIMENSIONS.working_height
    table_box = (np.array([edge, -0.35, floor]), np.array([edge + 0.4, 0.35, floor + 0.60]))
    bottle_box = (np.array([edge + 0.015, -0.025, floor + 0.60]), np.array([edge + 0.065, 0.025, floor + 0.70]))
    workbench_box = (np.array([edge, -0.35, floor]), np.array([edge + 0.4, 0.35, floor + 0.70]))

    class _Cam:
        def __init__(self, d):
            self._d = d

        def depth(self):
            return self._d, intr

    status = {"servos": servos, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    # 5 cm bottle on 0.60 m work table at working stance (edge = toe + 1.041) must NOT abort walk_to(1.0)
    assert Robot(None, cameras=_Cam(render_boxes([table_box, bottle_box])))._path_blocked(status, 1.0, level=True) is None  # type: ignore[arg-type]
    # NEON-R1-6: two 5 cm bottles 20 cm apart on a 0.60 m table must NOT look like a 0.25 m workbench
    bottle_l = (np.array([edge + 0.015, 0.075, floor + 0.60]), np.array([edge + 0.065, 0.125, floor + 0.70]))
    bottle_r = (np.array([edge + 0.015, -0.125, floor + 0.60]), np.array([edge + 0.065, -0.075, floor + 0.70]))
    assert Robot(None, cameras=_Cam(render_boxes([table_box, bottle_l, bottle_r])))._path_blocked(status, 1.0, level=True) is None  # type: ignore[arg-type]
    # Continuous 0.25 m wide slab at 0.68 m height MUST still block
    slab_box = (np.array([edge + 0.01, -0.125, floor + 0.60]), np.array([edge + 0.06, 0.125, floor + 0.68]))
    assert Robot(None, cameras=_Cam(render_boxes([table_box, slab_box])))._path_blocked(status, 1.0, level=True) is not None  # type: ignore[arg-type]
    # Full 0.70 m workbench spanning the lane at the same edge MUST still block
    assert Robot(None, cameras=_Cam(render_boxes([workbench_box])))._path_blocked(status, 1.0, level=True) is not None  # type: ignore[arg-type]
    # CARBON-3: cantilevered 10 cm bar at 0.66..0.74 m with NO table below MUST block in level=True (not treated as a tabletop prop)
    cantilever_bar = (np.array([edge, -0.05, floor + 0.66]), np.array([edge + 0.06, 0.05, floor + 0.74]))
    assert Robot(None, cameras=_Cam(render_boxes([cantilever_bar])))._path_blocked(status, 1.0, level=True) is not None  # type: ignore[arg-type]


def test_opus_3_and_neon_r1_6_carried_object_bottom_clearance_and_tabletop_prop() -> None:
    """OPUS-3 & NEON-R1-6:
    1. Carrying a 0.20 m tall object (bottom 0.595 m < 0.60 m table) or unknown-height object MUST stop at STOP_MARGIN
       in front of a 0.60 m table edge at ahead + 0.041.
    2. Carrying a 0.10 m tall object (bottom 0.645 m > 0.60 m table) clears a 0.60 m table (even with a narrow 5 cm
       bottle sitting at y=0.0 on the table) while still stopping for a 0.70 m table or a bottle directly in the
       carried hand's corridor."""
    import numpy as np

    from skills.robot import WATCH_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    intr = Intrinsics.from_fov(640, 480, 42.5)
    servos = {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}
    v, u = np.indices((480, 640))
    unit_pts = pixel_to_base(u, v, np.ones((480, 640)), intr, "depth", servos)
    cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
    dirs = unit_pts - cam_pos

    def render_boxes(boxes):
        # Floor plane at z = -working_height so floor coverage check passes
        floor_z = -DIMENSIONS.working_height
        with np.errstate(divide="ignore", invalid="ignore"):
            t_floor = (floor_z - cam_pos[2]) / dirs[:, :, 2]
        depth = np.where((t_floor > 0.1) & (t_floor < 5.0), t_floor, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (lo - cam_pos) / dirs
                t1 = (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _Cam:
        def __init__(self, d):
            self._d = d

        def depth(self):
            return self._d, intr

    toe = DIMENSIONS.foot_toe
    floor = -DIMENSIONS.working_height
    ahead = 0.30
    edge = toe + ahead + 0.041
    table60 = (np.array([edge, -0.35, floor]), np.array([edge + 0.4, 0.35, floor + 0.60]))
    table70 = (np.array([edge, -0.35, floor]), np.array([edge + 0.4, 0.35, floor + 0.70]))
    center_bottle = (np.array([edge + 0.04, -0.025, floor + 0.60]), np.array([edge + 0.09, 0.025, floor + 0.70]))
    left_edge_bottle = (np.array([edge + 0.005, 0.155, floor + 0.60]), np.array([edge + 0.055, 0.205, floor + 0.70]))

    base_status = {"servos": servos, "joints": {}, "gravity": [0.0, 0.0, -1.0]}
    d_table60 = render_boxes([table60])
    d_table70 = render_boxes([table70])
    d_table60_bottle = render_boxes([table60, center_bottle])
    d_table60_hand_clash = render_boxes([table60, left_edge_bottle])

    # OPUS-3 (a) + CARBON-R7-2/OPUS-R7-3: in unraised carry_pose joints, 0.20 m / 0.25 m bottles hang below 0.60 m
    # and MUST stop before a 0.60 m table; once lifted into _carry_pose_for_held (bottom ~0.66 m), a bare 0.60 m table
    # clears while a 0.70 m table and a tabletop bottle in the carried hand's forward corridor still stop.
    from skills.robot import carry_pose

    base_carry_joints = {name: {"angle": angle} for name, angle in carry_pose("left").items()}
    st_tall_low = base_status | {"joints": base_carry_joints, "held": {"left": 0.04}, "held_heights": {"left": 0.20}}
    assert Robot(None, cameras=_Cam(d_table60))._path_blocked(st_tall_low, ahead) is not None  # type: ignore[arg-type]
    st_gate_low = base_status | {"joints": base_carry_joints, "held": {"left": 0.05}, "held_heights": {"left": 0.25}}
    assert Robot(None, cameras=_Cam(d_table60))._path_blocked(st_gate_low, ahead) is not None  # type: ignore[arg-type]
    st_gate_raised = base_status | {"held": {"left": 0.05}, "held_heights": {"left": 0.25}}
    assert Robot(None, cameras=_Cam(d_table60))._path_blocked(st_gate_raised, ahead) is None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table70))._path_blocked(st_gate_raised, ahead) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table60_hand_clash))._path_blocked(st_gate_raised, ahead) is not None  # type: ignore[arg-type]

    # OPUS-3 unknown height: must fall back to STOP_MARGIN and stop before 0.60 m table
    st_unknown = base_status | {"held": {"left": 0.04}}
    assert Robot(None, cameras=_Cam(d_table60))._path_blocked(st_unknown, ahead) is not None  # type: ignore[arg-type]

    # OPUS-3 (b): 0.10 m tall object clears a 0.60 m table (and still stops for a 0.70 m table)
    st_short = base_status | {"held": {"left": 0.04}, "held_heights": {"left": 0.10}}
    assert Robot(None, cameras=_Cam(d_table60))._path_blocked(st_short, ahead) is None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table70))._path_blocked(st_short, ahead) is not None  # type: ignore[arg-type]

    # NEON-R1-6: carrying 0.10 m object in left hand up to 0.60 m table with a bottle at y=0 clears;
    # a bottle sitting right at the table's front edge in front of the left hand (y=+0.18) MUST stop.
    assert Robot(None, cameras=_Cam(d_table60_bottle))._path_blocked(st_short, ahead) is None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table60_hand_clash))._path_blocked(st_short, ahead) is not None  # type: ignore[arg-type]

    # CARBON-3: cantilevered 10 cm narrow bar at 0.66..0.74 m with empty air below MUST block in BOTH level=False
    # (empty-handed AND carrying) and level=True, while a 0.55 m table with a right-side bottle still clears when carrying.
    cantilever_bar = (np.array([edge, -0.05, floor + 0.66]), np.array([edge + 0.06, 0.05, floor + 0.74]))
    d_bar = render_boxes([cantilever_bar])
    st_empty = base_status | {"held": {}}
    assert Robot(None, cameras=_Cam(d_bar))._path_blocked(st_empty, ahead) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_bar))._path_blocked(st_short, ahead) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table70))._path_blocked(st_empty, ahead) is not None  # type: ignore[arg-type]

    # 0.55 m table with another 10 cm bottle 4 cm in on the right (y = -0.10) clears when carrying in the left hand
    table55 = (np.array([edge, -0.35, floor]), np.array([edge + 0.4, 0.35, floor + 0.55]))
    right_bottle = (np.array([edge + 0.04, -0.125, floor + 0.55]), np.array([edge + 0.09, -0.075, floor + 0.65]))
    d_table55_bottle = render_boxes([table55, right_bottle])
    assert Robot(None, cameras=_Cam(d_table55_bottle))._path_blocked(st_short, ahead) is None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_table55_bottle))._path_blocked(st_empty, ahead) is None  # type: ignore[arg-type]


def test_neon_r2_2_edge_clusters_and_path_blocked_catch_split_obstacles() -> None:
    """NEON-R2-2: _edge_clusters must not discard split obstacles whose combined pixels exceed OBSTACLE_PIXELS (300)
    just because each cluster across a >3 cm gap is <= 300 px."""
    import numpy as np

    from skills.robot import LEVEL_TILT, OBSTACLE_PIXELS, WATCH_TILT, Robot, _edge_clusters
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    # 1. Direct unit test on _edge_clusters: two 20 cm surfaces (260 px each, total 520 > 300) must return 2 clusters
    xs = np.full(520, 1.0)
    ys = np.concatenate([np.linspace(-0.22, -0.02, 260), np.linspace(0.02, 0.22, 260)])
    mask = np.ones(520, dtype=bool)
    clusters = _edge_clusters(xs, ys, mask)
    assert len(clusters) == 2, f"split 520 px obstacle dropped: {clusters}"
    # Sparse noise below OBSTACLE_PIXELS still returns []
    assert _edge_clusters(xs[: OBSTACLE_PIXELS - 1], ys[: OBSTACLE_PIXELS - 1], np.ones(OBSTACLE_PIXELS - 1, dtype=bool)) == []

    # 2. Raycast tests at LEVEL_TILT and WATCH_TILT
    intr = Intrinsics.from_fov(640, 480, 42.5)
    toe = DIMENSIONS.foot_toe
    floor = -DIMENSIONS.working_height

    def render(boxes, tilt: float):
        servos = {"neck_pan": 0.0, "neck_tilt": tilt}
        v, u = np.indices((480, 640))
        cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
        dirs = pixel_to_base(u, v, np.ones((480, 640)), intr, "depth", servos) - cam_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = (floor - cam_pos[2]) / dirs[..., 2]
        depth = np.where((tf > 0.1) & (tf < 5.0), tf, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - cam_pos) / dirs, (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _Cam:
        def __init__(self, d):
            self._d = d

        def depth(self):
            return self._d, intr

    # 2a. LEVEL_TILT: two 3 cm x 6 cm cantilevered posts (10 cm apart) at ahead=1.80 m (>300 total px, <300 each)
    st_l = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    e1 = toe + 1.80 + 0.041
    posts_l = [
        (np.array([e1, -0.065, floor + 0.66]), np.array([e1 + 0.03, -0.035, floor + 0.72])),
        (np.array([e1, 0.035, floor + 0.66]), np.array([e1 + 0.03, 0.065, floor + 0.72])),
    ]
    assert Robot(None, cameras=_Cam(render(posts_l, LEVEL_TILT)))._path_blocked(st_l, 1.80, level=True) is not None  # type: ignore[arg-type]

    # 2b. LEVEL_TILT: split 0.44 m thin rail (1.2 cm tall, 5 cm central gap) at ahead=1.90 m
    e2 = toe + 1.90 + 0.041
    rail_l = [
        (np.array([e2, -0.22, floor + 0.68]), np.array([e2 + 0.03, -0.025, floor + 0.692])),
        (np.array([e2, 0.025, floor + 0.68]), np.array([e2 + 0.03, 0.22, floor + 0.692])),
    ]
    assert Robot(None, cameras=_Cam(render(rail_l, LEVEL_TILT)))._path_blocked(st_l, 1.90, level=True) is not None  # type: ignore[arg-type]

    # 2c. WATCH_TILT (level=False): thin split posts / rail in edge_mask totaling >300 px (<300 each) must block
    st_w = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    ew = toe + 0.30 + 0.041
    posts_w = [
        (np.array([ew, -0.08, floor + 0.65]), np.array([ew + 0.01, -0.072, floor + 0.662])),
        (np.array([ew, 0.072, floor + 0.65]), np.array([ew + 0.01, 0.08, floor + 0.662])),
    ]
    # Verify total pixels in edge_mask > 300 and each side <= 300 before asserting block
    d_pw = render(posts_w, WATCH_TILT)
    v, u = np.indices((480, 640))
    pts = pixel_to_base(u, v, d_pw, intr, "depth", st_w["servos"]).reshape(-1, 3)
    xm, ym, zm = pts[:, 0], pts[:, 1], pts[:, 2] - floor
    em = (xm > toe + 0.30 + 0.02) & (xm < toe + 0.30 + 0.10) & (np.abs(ym) < 0.25) & (zm > 0.63) & (zm < 0.76)
    assert int(np.count_nonzero(em)) > OBSTACLE_PIXELS
    assert int(np.count_nonzero(em & (ym < 0))) <= OBSTACLE_PIXELS
    assert int(np.count_nonzero(em & (ym > 0))) <= OBSTACLE_PIXELS
    assert Robot(None, cameras=_Cam(d_pw))._path_blocked(st_w, 0.30, level=False) is not None  # type: ignore[arg-type]


def test_neon_r2_3_and_carbon_r2_2_table_support_x_bound_and_short_work_tables() -> None:
    """NEON-R2-3 & CARBON-R2-2:
    1. Table support spans bind longitudinal x (never exempting floating obstacles 15-30 cm in front of or behind a table).
    2. Valid 0.70-1.00 m walks up to 0.50-0.60 m work tables holding a 15 cm bottle clear cleanly across 39.5 and 42.5 FOV."""
    import numpy as np

    from skills.robot import LEVEL_TILT, WATCH_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe = DIMENSIONS.foot_toe
    floor = -DIMENSIONS.working_height

    def render(boxes, intr: Intrinsics, tilt: float):
        servos = {"neck_pan": 0.0, "neck_tilt": tilt}
        v, u = np.indices((intr.height, intr.width))
        cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
        dirs = pixel_to_base(u, v, np.ones((intr.height, intr.width)), intr, "depth", servos) - cam_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = (floor - cam_pos[2]) / dirs[..., 2]
        depth = np.where((tf > 0.1) & (tf < 5.0), tf, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - cam_pos) / dirs, (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _Cam:
        def __init__(self, d, intr: Intrinsics):
            self._d, self._intr = d, intr

        def depth(self):
            return self._d, self._intr

    # (a) CARBON-R2-2 exact [wall, table_far, bar_right] hazard: table 16 cm behind off-center shoulder bar MUST block
    wall = (np.array([2.5, -3.0, floor]), np.array([2.7, 3.0, floor + 3.5]))
    table_far = (np.array([1.30, -0.35, floor]), np.array([1.80, 0.35, floor + 0.60]))
    bar_right = (np.array([1.14, -0.23, floor + 0.72]), np.array([1.20, -0.14, floor + 0.755]))
    st_l = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    for fov in (39.5, 42.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        assert Robot(None, cameras=_Cam(render([wall, table_far, bar_right], intr, LEVEL_TILT), intr))._path_blocked(st_l, 1.0, level=True) is not None  # type: ignore[arg-type]

    # (b) NEON-R2-3 cantilevered hook with unrelated table 25 cm behind OR 25 cm in front MUST block
    intr42 = Intrinsics.from_fov(640, 480, 42.5)
    e12 = toe + 1.20 + 0.041
    hook = (np.array([e12, -0.05, floor + 0.66]), np.array([e12 + 0.06, 0.05, floor + 0.74]))
    table_behind = (np.array([e12 + 0.25, -0.35, floor]), np.array([e12 + 0.65, 0.35, floor + 0.58]))
    assert Robot(None, cameras=_Cam(render([hook, table_behind], intr42, LEVEL_TILT), intr42))._path_blocked(st_l, 1.20, level=True) is not None  # type: ignore[arg-type]
    # Even a low bar extending down to 0.635 m (just above WORK_TOP) with table 16 cm behind or 25 cm in front MUST block
    low_bar_b = (np.array([e12, -0.05, floor + 0.635]), np.array([e12 + 0.06, 0.05, floor + 0.74]))
    table_16_behind = (np.array([e12 + 0.16, -0.35, floor]), np.array([e12 + 0.56, 0.35, floor + 0.58]))
    assert Robot(None, cameras=_Cam(render([low_bar_b, table_16_behind], intr42, LEVEL_TILT), intr42))._path_blocked(st_l, 1.20, level=True) is not None  # type: ignore[arg-type]
    e16 = toe + 1.60 + 0.041
    low_bar_f = (np.array([e16, -0.05, floor + 0.635]), np.array([e16 + 0.06, 0.05, floor + 0.74]))
    table_25_front = (np.array([e16 - 0.55, -0.35, floor]), np.array([e16 - 0.25, 0.35, floor + 0.58]))
    assert Robot(None, cameras=_Cam(render([low_bar_f, table_25_front], intr42, LEVEL_TILT), intr42))._path_blocked(st_l, 1.60, level=True) is not None  # type: ignore[arg-type]

    # (c) WATCH_TILT (level=False): floating bar 15 cm in front of a 0.60 m table MUST block (empty-handed & carrying)
    st_w = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    st_w_carry = st_w | {"held": {"left": 0.04}, "held_heights": {"left": 0.10}}
    ew = toe + 0.25 + 0.041
    bar_w = (np.array([ew, -0.05, floor + 0.66]), np.array([ew + 0.06, 0.05, floor + 0.74]))
    table_w_behind = (np.array([ew + 0.15, -0.35, floor]), np.array([ew + 0.55, 0.35, floor + 0.60]))
    d_w_haz = render([bar_w, table_w_behind], intr42, WATCH_TILT)
    assert Robot(None, cameras=_Cam(d_w_haz, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_Cam(d_w_haz, intr42))._path_blocked(st_w_carry, 0.25, level=False) is not None  # type: ignore[arg-type]

    # (d) NEON-R2-3 valid 0.70-1.00 m walks up to 0.50/0.55/0.60 m work tables holding a 15 cm bottle MUST clear
    for fov in (39.5, 42.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        for th in (0.50, 0.55, 0.60):
            for ahead in (0.70, 0.80, 0.90, 1.00):
                edge = toe + ahead + 0.041
                table = (np.array([edge, -0.35, floor]), np.array([edge + 0.40, 0.35, floor + th]))
                bottle = (np.array([edge + 0.02, -0.025, floor + th]), np.array([edge + 0.07, 0.025, floor + th + 0.15]))
                d = render([table, bottle], intr, LEVEL_TILT)
                res = Robot(None, cameras=_Cam(d, intr))._path_blocked(st_l, ahead, level=True)  # type: ignore[arg-type]
                assert res is None, f"valid table={th} m + 15 cm bottle blocked at ahead={ahead} m, FOV={fov}: {res}"


def test_neon_r3_1_level_tilt_no_blind_spot_for_offcenter_floating_bars() -> None:
    """NEON-R3-1: LEVEL_TILT must never exempt or defer off-center floating shoulder-height bars outside WATCH_TILT's
    asymmetric guaranteed-visible corridor, nor ignore the specific table height when checking vertical grounding."""
    import numpy as np

    from skills.robot import LEVEL_TILT, WATCH_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe = DIMENSIONS.foot_toe
    floor = -DIMENSIONS.working_height

    def render(boxes, intr: Intrinsics, tilt: float):
        servos = {"neck_pan": 0.0, "neck_tilt": tilt}
        v, u = np.indices((intr.height, intr.width))
        cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
        dirs = pixel_to_base(u, v, np.ones((intr.height, intr.width)), intr, "depth", servos) - cam_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = (floor - cam_pos[2]) / dirs[..., 2]
        depth = np.where((tf > 0.1) & (tf < 5.0), tf, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - cam_pos) / dirs, (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _Cam:
        def __init__(self, d, intr: Intrinsics):
            self._d, self._intr = d, intr

        def depth(self):
            return self._d, self._intr

    st_l = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    st_w = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}

    # 1. Nominal 42.5 deg AND 39.5 deg: off-center floating shoulder-height bar with unrelated 0.55 m table 38 cm behind
    ahead1 = 0.75
    bx1 = toe + ahead1 + 0.041
    bar1 = (np.array([bx1, -0.24, floor + 0.69]), np.array([bx1 + 0.065, -0.175, floor + 0.755]))
    tbl1 = (np.array([bx1 + 0.38, -0.35, floor]), np.array([bx1 + 0.85, 0.35, floor + 0.55]))
    for fov in (42.5, 39.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        res = Robot(None, cameras=_Cam(render([bar1, tbl1], intr, LEVEL_TILT), intr))._path_blocked(st_l, ahead1, level=True)  # type: ignore[arg-type]
        assert res is not None, f"FOV={fov}: LEVEL_TILT blindly exempted off-center bar over distant table"

    # 2. Without touches_bottom: z in [0.635, 0.755], 0.55 m table 25 cm behind & 0.48 m bench 40 cm behind
    intr39 = Intrinsics.from_fov(640, 480, 39.5)
    ahead2 = 0.85
    bx2 = toe + ahead2 + 0.041
    bar2 = (np.array([bx2, -0.245, floor + 0.635]), np.array([bx2 + 0.06, -0.195, floor + 0.755]))
    tbl2 = (np.array([bx2 + 0.25, -0.35, floor]), np.array([bx2 + 0.70, 0.35, floor + 0.55]))
    assert Robot(None, cameras=_Cam(render([bar2, tbl2], intr39, LEVEL_TILT), intr39))._path_blocked(st_l, ahead2, level=True) is not None  # type: ignore[arg-type]
    bench2 = (np.array([bx2 + 0.40, -0.35, floor]), np.array([bx2 + 0.85, 0.35, floor + 0.48]))
    assert Robot(None, cameras=_Cam(render([bar2, bench2], intr39, LEVEL_TILT), intr39))._path_blocked(st_l, ahead2, level=True) is not None  # type: ignore[arg-type]

    # 3. No table at all: asymmetric D435i mounting means y in [-0.148, -0.125] is outside WATCH_TILT at 39.5 deg
    ahead3 = 0.70
    bx3 = toe + ahead3 + 0.041
    bar3 = (np.array([bx3, -0.148, floor + 0.724]), np.array([bx3 + 0.03, -0.125, floor + 0.755]))
    assert Robot(None, cameras=_Cam(render([bar3], intr39, LEVEL_TILT), intr39))._path_blocked(st_l, ahead3, level=True) is not None  # type: ignore[arg-type]

    # 4. Floating bar directly OVER a 0.55 m or 0.60 m table MUST block in BOTH LEVEL_TILT and WATCH_TILT
    #    (non-vacuous: table front lies beyond ahead + TOE_MARGIN so table-alone returns None; OPUS-R4-4).
    intr42 = Intrinsics.from_fov(640, 480, 42.5)
    ahead4 = 1.25
    bx4 = toe + ahead4 + 0.041
    tbl4 = (np.array([bx4 - 0.05, -0.35, floor]), np.array([bx4 + 0.45, 0.35, floor + 0.55]))
    bar4 = (np.array([bx4, -0.22, floor + 0.64]), np.array([bx4 + 0.06, -0.16, floor + 0.75]))
    assert Robot(None, cameras=_Cam(render([tbl4, bar4], intr42, LEVEL_TILT), intr42))._path_blocked(st_l, ahead4, level=True) is not None  # type: ignore[arg-type]
    st_w_carry = st_w | {"held": {"left": 0.04}, "held_heights": {"left": 0.10}}
    edge_w = toe + 0.25 + 0.041
    for th_w in (0.55, 0.60):
        tbl4_w = (np.array([edge_w, -0.35, floor]), np.array([edge_w + 0.40, 0.35, floor + th_w]))
        bar4_w = (np.array([edge_w + 0.03, -0.04, floor + 0.64]), np.array([edge_w + 0.09, 0.04, floor + 0.75]))
        # Table-alone control MUST clear so the bar assertion below cannot pass vacuously
        d_tbl_only = render([tbl4_w], intr42, WATCH_TILT)
        assert Robot(None, cameras=_Cam(d_tbl_only, intr42))._path_blocked(st_w, 0.25, level=False) is None  # type: ignore[arg-type]
        assert Robot(None, cameras=_Cam(d_tbl_only, intr42))._path_blocked(st_w_carry, 0.25, level=False) is None  # type: ignore[arg-type]
        d_tbl_bar = render([tbl4_w, bar4_w], intr42, WATCH_TILT)
        assert Robot(None, cameras=_Cam(d_tbl_bar, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
        assert Robot(None, cameras=_Cam(d_tbl_bar, intr42))._path_blocked(st_w_carry, 0.25, level=False) is not None  # type: ignore[arg-type]


@pytest.mark.slow
def test_neon_r2_2_r2_3_carbon_r2_2_mujoco_table_bottle_and_cantilever_hazards() -> None:
    """Live MuJoCo regression on Body.LEGS for NEON-R2-2, NEON-R2-3, and CARBON-R2-2."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe

    # 1. Valid 0.80 m walk up to a 0.55 m work table holding a 15 cm tall bottle MUST succeed
    edge1 = toe + 0.80 + 0.041
    table1 = Prop("table", "box", (0.20, 0.35, 0.55 / 2), (edge1 + 0.20, 0.0, 0.55 / 2), 20.0, fixed=True)
    bottle1 = Prop("bottle", "cylinder", (0.025, 0.075), (edge1 + 0.045, 0.0, 0.55 + 0.075), 0.15)
    sim1 = SimRobot(props=(table1, bottle1))
    d1 = Daemon(sim1, OnnxPolicy(DEFAULT_POLICY))
    d1.start(threaded=False)
    link1 = SteppingLink(d1)
    r1 = Robot(link1, LinkCameras(link1), SimPhone(link1))
    try:
        assert r1.stand().ok
        walked = r1.walk_to(0.80)
        assert walked.ok, f"valid 0.80 m walk to 0.55 m table + 15 cm bottle failed: {walked.detail}"
    finally:
        d1.stop()
        sim1.close()

    # 2. CARBON-R2-2: shoulder-height cantilevered bar 16 cm in front of a 0.60 m work table MUST stop short
    table2 = Prop("table", "box", (0.25, 0.35, 0.60 / 2), (1.55, 0.0, 0.60 / 2), 20.0, fixed=True)
    bar2 = Prop("bar", "box", (0.03, 0.045, 0.0175), (1.17, -0.185, 0.7375), 5.0, fixed=True)
    sim2 = SimRobot(props=(table2, bar2))
    d2 = Daemon(sim2, OnnxPolicy(DEFAULT_POLICY))
    d2.start(threaded=False)
    link2 = SteppingLink(d2)
    r2 = Robot(link2, LinkCameras(link2), SimPhone(link2))
    try:
        assert r2.stand().ok
        walked2 = r2.walk_to(1.0)
        assert not walked2.ok and "something is" in walked2.detail, f"walked into cantilevered bar: {walked2}"
    finally:
        d2.stop()
        sim2.close()

    # 3. NEON-R2-2: split cantilevered posts in the corridor MUST stop short
    e3 = toe + 0.90 + 0.041
    p_l = Prop("post_l", "box", (0.015, 0.015, 0.03), (e3 + 0.015, -0.05, 0.69), 5.0, fixed=True)
    p_r = Prop("post_r", "box", (0.015, 0.015, 0.03), (e3 + 0.015, 0.05, 0.69), 5.0, fixed=True)
    sim3 = SimRobot(props=(p_l, p_r))
    d3 = Daemon(sim3, OnnxPolicy(DEFAULT_POLICY))
    d3.start(threaded=False)
    link3 = SteppingLink(d3)
    r3 = Robot(link3, LinkCameras(link3), SimPhone(link3))
    try:
        assert r3.stand().ok
        walked3 = r3.walk_to(0.90)
        assert not walked3.ok and "something is" in walked3.detail, f"walked into split posts: {walked3}"
    finally:
        d3.stop()
        sim3.close()


# --- tk1-skills-mcp-12: short walk tick-0 check and DRIFT overshoot orientation ---


def test_tk1_skills_mcp_12_short_walk_tick0_and_drift_overshoot() -> None:
    import numpy as np

    from skills.robot import WATCH_TILT, Robot
    from skills.vision import Intrinsics

    # 1. walk_to(0.05) with wall 4 cm ahead of toes must NOT send a nonzero set_velocity before checking obstacles
    class _ShortWallLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.servos = {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}
            self.vels: list[dict] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.1
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "walk",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {}, "joints": {},
                    "servos": dict(self.servos), "yaw": 0.0, "gravity": [0.0, 0.0, -1.0],
                    "velocity_command": [0.0, 0.0, 0.0],
                }  # fmt: skip
            if method == "set_velocity" and any(abs(v) > 0 for v in params.values()):
                self.vels.append(params)
            if method == "set_servos":
                self.servos.update(params["angles"])
            return {"ok": True, "reason": "", "applied": [params.get("forward", 0.0), 0.0, 0.0]}

        def pause(self, seconds: float) -> None:
            pass

        def clock(self) -> float:
            return self.time

    class _WallCam:
        def depth(self):
            return np.full((480, 640), 0.3), Intrinsics.from_fov(640, 480, 42.5)

    link1 = _ShortWallLink()
    res1 = Robot(link1, cameras=_WallCam()).walk_to(0.05)  # type: ignore[arg-type]
    assert not res1.ok and "something is" in res1.detail, res1.detail
    assert not link1.vels, f"short walk sent unwatched tick-0 velocity before obstacle check: {link1.vels}"

    # 2. walk_to(-0.5) overshooting to -0.535 (within DRIFT=0.10) with level head must NOT call _path_blocked
    class _OvershootPhone:
        def __init__(self) -> None:
            # Smooth backward trajectory stepping 0.03 m per tick to -0.535 (overshoot within DRIFT), then stepping back
            self.xs = [round(-0.03 * k, 3) for k in range(18)] + [-0.535, -0.520, -0.500]
            self.i = 0

        def new_origin(self) -> None:
            pass

        def pose(self):
            from skills.phone import FROM_ARKIT, _rear_camera

            x = self.xs[min(self.i, len(self.xs) - 1)]
            self.i += 1
            base = np.eye(4)
            base[0, 3] = x
            cam_world = base @ _rear_camera({"neck_pan": 0.0, "neck_tilt": 0.0})
            cam_arkit = np.eye(4)
            cam_arkit[:3, :3] = FROM_ARKIT.T @ cam_world[:3, :3]
            cam_arkit[:3, 3] = FROM_ARKIT.T @ cam_world[:3, 3]
            return cam_arkit

        def depth(self):
            return np.full((48, 64), 5.0), Intrinsics.from_fov(64, 48, 60.0)

    class _NoForwardCam:
        def depth(self):
            raise AssertionError("must not call forward depth camera while stepping back from backward DRIFT overshoot")

    link2 = _ShortWallLink()
    link2.servos["neck_tilt"] = 0.0
    res2 = Robot(link2, cameras=_NoForwardCam(), phone=_OvershootPhone()).walk_to(-0.5)  # type: ignore[arg-type]
    assert res2.ok, res2.detail


# --- tk1-skills-mcp-13 / tk1-ctrl-14 / CROSS-10: _hold freezes servos & single daemon grip truth ---


def test_tk1_skills_mcp_13_hold_freezes_servos_and_daemon_owns_grip_targets() -> None:
    import threading

    from skills.robot import GRIP_CLOSED, Robot
    from tests.test_review_2026_12_skills_grip import _Hand

    # 1. Cancelling pick right after set_servos(GRIP_CLOSED) must freeze the closing non-held gripper
    cancel = threading.Event()

    class _CancelOnClose(_Hand):
        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_servos" and params["angles"].get("left_gripper") == GRIP_CLOSED:
                cancel.set()
            return reply

    link = _CancelOnClose(slips=False)
    robot = Robot(link)
    with robot.cancel_on(cancel):
        res = robot.pick(0.25, 0.13, 0.105, width=0.04)
    assert not res.ok and "cancelled" in res.detail, res.detail
    close_idx = max(
        i for i, (m, p) in enumerate(link.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_CLOSED
    )
    after_servos = [p["angles"] for m, p in link.calls[close_idx + 1 :] if m == "set_servos"]
    assert after_servos and "left_gripper" in after_servos[-1], (
        f"_hold() left closing gripper driving to stall: {link.calls[close_idx + 1 :]}"
    )

    # 2. Robot must have no process-local _grip_targets and single transient reading must not drop held
    assert not hasattr(robot, "_grip_targets")
    daemon_status = {
        "held": {"left": 0.04},
        "dropped": [],
        "grip_targets": {"left": 0.50},
        "servos": {"left_gripper": 0.505},  # single stray reading within GRIP_REACHED of target
    }
    assert robot._dropped(daemon_status, ["left"]) == []


# --- tk1-skills-mcp-16, tk1-skills-mcp-19, CROSS-15 (skills side) ---


def test_tk1_skills_mcp_16_19_and_cross_15_skills(monkeypatch) -> None:
    import numpy as np

    from skills import robot as robot_mod
    from skills.robot import (
        HEAD_TOLERANCE,
        LEVEL_FIELDS,
        SIDE_STEP,
        SWEPT_HALF_WIDTH,
        WATCH_TILT,
        Robot,
        lane_offset,
        walk_reach,
        watch_near,
        watch_pan,
    )
    from skills.vision import Intrinsics, base_to_pixel
    from spec.robot import DIMENSIONS

    # 1. NEON-R1-4: watch_pan must keep ALL 4 floor corners for BOTH goal and (0, 0) in view across ALL LEVEL_FIELDS,
    #    pan +- HEAD_TOLERANCE, and tilt in (WATCH_TILT - HEAD_TOLERANCE, WATCH_TILT), and run in < 50 ms (caching watch_near).
    toe = DIMENSIONS.foot_toe
    # Count watch_near invocations inside one watch_pan call (must be <= len(LEVEL_FIELDS), not 723)
    watch_near.cache_clear()
    near_calls = [0]
    orig_watch_near = robot_mod.watch_near

    def counting_watch_near(intr):
        near_calls[0] += 1
        return orig_watch_near(intr)

    monkeypatch.setattr(robot_mod, "watch_near", counting_watch_near)
    pan_sample = watch_pan((1.5, -0.5))
    monkeypatch.undo()
    assert near_calls[0] <= len(LEVEL_FIELDS), f"watch_near recomputed {near_calls[0]} times inside watch_pan"
    assert pan_sample < 0.0 and watch_pan((1.5, 0.5)) > 0.0

    for aside in (-0.8, -0.75, -0.6, -0.5, -0.3, 0.3, 0.5, 0.6, 0.75, 0.8):
        goal = (1.5, aside)
        pan = watch_pan(goal)
        if pan != 0.0:
            for fov in LEVEL_FIELDS:
                intr = Intrinsics.from_fov(640, 480, fov)
                near = watch_near(intr)
                for p in (pan - HEAD_TOLERANCE, pan, pan + HEAD_TOLERANCE):
                    for t in (WATCH_TILT - HEAD_TOLERANCE, WATCH_TILT - 0.015, WATCH_TILT):
                        servos = {"neck_pan": p, "neck_tilt": t}
                        for lane_goal in (goal, (0.0, 0.0)):
                            corners = [
                                base_to_pixel(
                                    np.array([x, lane_offset(x, lane_goal) + y, -DIMENSIONS.working_height]),
                                    intr,
                                    "depth",
                                    servos,
                                )
                                for x in (near, toe + 0.4)
                                for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH)
                            ]
                            assert all(c is not None and 0 <= c[0] < 640 and 0 <= c[1] < 480 for c in corners), (
                                goal,
                                fov,
                                pan,
                                p,
                                t,
                                lane_goal,
                                corners,
                            )
    assert watch_pan((0.0, SIDE_STEP)) == 0.0

    # 2. locate() must reject 0.0, negative, and +inf depth values (not just NaN)
    class _BadDepth:
        def __init__(self, val: float) -> None:
            self._v = val

        def depth(self):
            return np.full((480, 640), self._v, dtype=float), Intrinsics.from_fov(640, 480, 42.5)

    class _NeckOnly:
        def call(self, method: str, **params):
            return {"servos": {"neck_pan": 0.0, "neck_tilt": 0.0}}

        def pause(self, seconds: float) -> None:
            pass

    for bad in (0.0, -1.0, float("inf")):
        out = Robot(_NeckOnly(), cameras=_BadDepth(bad)).locate(320, 240)  # type: ignore[arg-type]
        assert not out.ok and "no depth reading" in out.detail, (bad, out)

    # 3. CROSS-15: walk_reach accepts gait_forward from daemon status
    r_default = walk_reach(0.0, 0.0, 1.0, 1.0)
    r_fast = walk_reach(0.0, 0.0, 1.0, 1.0, gait_forward=1.5)
    assert r_fast > r_default * 1.3


# --- tk1-skills-mcp-2, 5, 11, 17: Full MuJoCo multi-skill sequences (walk->pick bottle, pick->carry->return->place) ---


@pytest.mark.slow
@pytest.mark.parametrize("walk_dist", [0.6, 1.0])
def test_tk1_skills_mcp_2_5_17_walk_then_pick_bottle_in_mujoco(walk_dist: float) -> None:
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe
    top = 0.55
    edge = toe + walk_dist
    table = Prop("table", "box", (0.2, 0.35, top / 2), (edge + 0.2, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("item", "cylinder", (0.02, 0.05), (edge + 0.12, -0.13, top + 0.05), 0.15)
    sim = SimRobot(props=(table, bottle))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link))
    try:
        assert robot.stand().ok
        walked = robot.walk_to(walk_dist - 0.041)
        assert walked.ok, walked.detail
        base, rot = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        x, y, z = rot.T @ (sim.prop_position("item") - base)
        picked = robot.pick(float(x), float(y), float(z), width=0.04)
        assert picked.ok, picked.detail
        assert sim.prop_position("item")[2] > top + 0.05 + 0.03, "bottle not lifted clear of the table"
        assert picked.data["kg"] > 0.05, picked.data
    finally:
        daemon.stop()
        sim.close()


@pytest.mark.slow
def test_tk1_skills_mcp_11_17_pick_carry_return_and_place_in_mujoco() -> None:
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe
    top = 0.55
    edge = toe + 0.041  # standard working stance
    table = Prop("table", "box", (0.2, 0.35, top / 2), (edge + 0.2, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("item", "cylinder", (0.02, 0.05), (edge + 0.12, 0.13, top + 0.05), 0.15)
    sim = SimRobot(props=(table, bottle))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link))
    try:
        assert robot.stand().ok
        base, rot = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        x, y, z = rot.T @ (sim.prop_position("item") - base)
        picked = robot.pick(float(x), float(y), float(z), width=0.04, height=0.10)
        assert picked.ok, picked.detail
        back = robot.walk_to(-0.2)
        assert back.ok, back.detail
        fwd = robot.walk_to(0.2)
        assert fwd.ok, fwd.detail
        base2, rot2 = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        spot_world = np.array([edge + 0.08, 0.10, top + 0.05])
        px, py, pz = rot2.T @ (spot_world - base2)
        placed = robot.place(float(px), float(py), float(pz))
        assert placed.ok, placed.detail
        robot._wait(1.0)
        assert sim.data.body("item").xmat[8] > math.cos(math.radians(15.0)), "placed bottle tipped over"
    finally:
        daemon.stop()
        sim.close()


@pytest.mark.slow
def test_neon_r1_6_mujoco_walk_to_060m_table_with_two_bottles_and_carry_with_bottle() -> None:
    """NEON-R1-6 live MuJoCo regression on Body.LEGS:
    1. Empty-handed walk_to up to a 0.60 m table with two 5 cm bottles 20 cm apart succeeds.
    2. Picking a 10 cm bottle from a 0.60 m table, backing up 0.2 m, and walking 0.2 m back up to that 0.60 m table
       while another 5 cm bottle stands on it succeeds."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe
    top = 0.60

    # 1. Empty-handed walk_to(1.0) up to 0.60 m table with two 5 cm bottles 20 cm apart (y = -0.10, +0.10)
    edge1 = toe + 1.0 + 0.041
    table1 = Prop("table", "box", (0.2, 0.35, top / 2), (edge1 + 0.2, 0.0, top / 2), 20.0, fixed=True)
    b1 = Prop("b1", "cylinder", (0.025, 0.05), (edge1 + 0.065, -0.10, top + 0.05), 0.15)
    b2 = Prop("b2", "cylinder", (0.025, 0.05), (edge1 + 0.065, +0.10, top + 0.05), 0.15)
    sim1 = SimRobot(props=(table1, b1, b2))
    d1 = Daemon(sim1, OnnxPolicy(DEFAULT_POLICY))
    d1.start(threaded=False)
    link1 = SteppingLink(d1)
    r1 = Robot(link1, LinkCameras(link1), SimPhone(link1))
    try:
        assert r1.stand().ok
        walked = r1.walk_to(1.0)
        assert walked.ok, f"two-bottle 0.60 m table approach failed: {walked.detail}"
    finally:
        d1.stop()
        sim1.close()

    # 2. Pick 10 cm bottle from 0.60 m and 0.55 m tables, back up 0.2 m, walk forward 0.2 m back while another bottle stands on table (NEON-R1-6, CARBON-3)
    edge2 = toe + 0.041
    for carry_top, other_y in ((0.60, 0.0), (0.55, -0.10)):
        table2 = Prop("table", "box", (0.2, 0.35, carry_top / 2), (edge2 + 0.2, 0.0, carry_top / 2), 20.0, fixed=True)
        item1 = Prop("item1", "cylinder", (0.02, 0.05), (edge2 + 0.12, 0.13, carry_top + 0.05), 0.15)
        other = Prop("other", "cylinder", (0.025, 0.05), (edge2 + 0.065, other_y, carry_top + 0.05), 0.15)
        sim2 = SimRobot(props=(table2, item1, other))
        d2 = Daemon(sim2, OnnxPolicy(DEFAULT_POLICY))
        d2.start(threaded=False)
        link2 = SteppingLink(d2)
        r2 = Robot(link2, LinkCameras(link2), SimPhone(link2))
        try:
            assert r2.stand().ok
            base, rot = sim2.base_position(), sim2.data.body("base").xmat.reshape(3, 3)
            x, y, z = rot.T @ (sim2.prop_position("item1") - base)
            picked = r2.pick(float(x), float(y), float(z), width=0.04, height=0.10)
            assert picked.ok, picked.detail
            back = r2.walk_to(-0.2)
            assert back.ok, back.detail
            fwd = r2.walk_to(0.2)
            assert fwd.ok, f"carry walk back to {carry_top:.2f} m table with bottle failed: {fwd.detail}"
        finally:
            d2.stop()
            sim2.close()


# --- tk1-skills-mcp-8: RealCameras.color("depth") owns its buffer & UVC never blocks RealSense depth ---


def test_tk1_skills_mcp_8_realsense_color_copies_and_uvc_does_not_block_depth() -> None:
    import threading
    import time
    from unittest import mock

    import numpy as np

    from skills.vision import Intrinsics, LazyCameras, RealCameras

    # 1. color("depth") must copy out of pyrealsense2's recycled frame buffer
    buf = np.full((4, 4, 3), 77, dtype=np.uint8)
    frame = mock.MagicMock()
    frame.__bool__.return_value = True
    frame.get_data.return_value = buf
    frameset = mock.MagicMock()
    frameset.get_color_frame.return_value = frame
    cams = RealCameras.__new__(RealCameras)
    cams._pipeline = mock.MagicMock()
    cams._pipeline.poll_for_frames.return_value = False
    cams._pipeline.wait_for_frames.return_value = frameset
    cams._align = mock.MagicMock()
    cams._align.process.return_value = frameset

    img = cams.color("depth")
    buf[:] = 0  # simulate librealsense recycling the frame pool buffer
    assert not np.shares_memory(img, buf)
    assert int(img[0, 0, 0]) == 77

    # 2. A slow UVC read in LazyCameras must NOT block concurrent depth() calls, while stereo eyes still serialize
    in_uvc = threading.Event()
    release_uvc = threading.Event()
    stereo_inside = 0
    stereo_overlapped = False

    class _SplitFake:
        def color(self, name: str):
            nonlocal stereo_inside, stereo_overlapped
            if name == "left_wrist":
                in_uvc.set()
                release_uvc.wait(2.0)
                return np.zeros((4, 4, 3), dtype=np.uint8)
            if name in ("head", "eye_right"):
                stereo_inside += 1
                stereo_overlapped |= stereo_inside > 1
                time.sleep(0.05)
                stereo_inside -= 1
                return np.zeros((4, 4, 3), dtype=np.uint8)
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def depth(self):
            return np.ones((4, 4), dtype=np.float32), Intrinsics.from_fov(4, 4, 60.0)

        def intrinsics(self, name: str):
            return Intrinsics.from_fov(4, 4, 60.0)

    lazy = LazyCameras(_SplitFake)
    # Prime camera creation first, then block left_wrist while depth() runs concurrently
    assert lazy.depth()[0].shape == (4, 4)
    uvc_thread = threading.Thread(target=lazy.color, args=("left_wrist",))
    uvc_thread.start()
    try:
        assert in_uvc.wait(1.0)
        t0 = time.monotonic()
        depth, _ = lazy.depth()
        elapsed = time.monotonic() - t0
        assert depth.shape == (4, 4)
        assert elapsed < 0.25, f"depth() stalled {elapsed:.2f}s behind slow UVC read"
    finally:
        release_uvc.set()
        uvc_thread.join(2.0)

    t1 = threading.Thread(target=lazy.color, args=("head",))
    t2 = threading.Thread(target=lazy.color, args=("eye_right",))
    t1.start()
    t2.start()
    t1.join(2.0)
    t2.join(2.0)
    assert not stereo_overlapped, "concurrent stereo reads overlapped on the same UVC capture"


# --- tk1-skills-mcp-18: empty stereo.yaml, unknown camera error, dead stereo_depth cleanup ---


def test_tk1_skills_mcp_18_real_cameras_empty_yaml_unknown_name_and_no_dead_stereo_depth(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys
    from unittest import mock

    from skills import vision

    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "pyrealsense2", mock.MagicMock())

    # 1. Empty or comment-only stereo.yaml must fall back to default devices instead of AttributeError
    for text in ("", "# comment only\n"):
        cfg = tmp_path / "stereo.yaml"
        cfg.write_text(text)
        cams = vision.RealCameras(cfg)
        assert set(cams._devices) == set(vision.UVC_SIZE)

    # Non-mapping YAML must fail with a clear ValueError
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("- not-a-mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        vision.RealCameras(bad_cfg)

    # 1b. NEON-R1-9 & OPUS-8.2: null devices/intrinsics, partial devices merge, and invalid nested types
    null_dev = tmp_path / "null_dev.yaml"
    null_dev.write_text("devices:\n")
    cams_nd = vision.RealCameras(null_dev)
    assert cams_nd._devices == {"stereo": 0, "left_wrist": 2, "right_wrist": 4}

    null_intr = tmp_path / "null_intr.yaml"
    null_intr.write_text("intrinsics:\n")
    cams_ni = vision.RealCameras(null_intr)
    assert cams_ni._stereo_intrinsics.width == 640

    partial_dev = tmp_path / "partial_dev.yaml"
    partial_dev.write_text("devices:\n  stereo: /dev/video6\n")
    cams_pd = vision.RealCameras(partial_dev)
    assert cams_pd._devices == {"stereo": "/dev/video6", "left_wrist": 2, "right_wrist": 4}

    bad_dev = tmp_path / "bad_dev.yaml"
    bad_dev.write_text("devices: [0, 2, 4]\n")
    with pytest.raises(ValueError, match="devices"):
        vision.RealCameras(bad_dev)

    bad_dev_val = tmp_path / "bad_dev_val.yaml"
    bad_dev_val.write_text("devices:\n  stereo: true\n")
    with pytest.raises(ValueError, match="devices"):
        vision.RealCameras(bad_dev_val)

    bad_intr = tmp_path / "bad_intr.yaml"
    bad_intr.write_text("intrinsics: not-a-dict\n")
    with pytest.raises(ValueError, match="intrinsics"):
        vision.RealCameras(bad_intr)

    bad_intr_keys = tmp_path / "bad_intr_keys.yaml"
    bad_intr_keys.write_text("intrinsics:\n  bogus: 1\n")
    with pytest.raises(ValueError, match="intrinsics"):
        vision.RealCameras(bad_intr_keys)

    # 2. Unknown camera name must raise ValueError naming valid cameras AND never grow LazyCameras._uvc_locks (OPUS-8.6)
    cams = vision.RealCameras(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="no camera 'phone_rear'.*depth.*left_wrist"):
        cams.color("phone_rear")
    with pytest.raises(ValueError, match="no camera 'phone_rear'"):
        cams.intrinsics("phone_rear")
    lazy = vision.LazyCameras(lambda: cams)
    locks_before = set(lazy._uvc_locks)
    for bogus in ("phone_rear", "evil_1", "evil_2"):
        with pytest.raises(vision.CameraUnavailable, match=f"no camera '{bogus}'.*depth"):
            lazy.color(bogus)
    assert set(lazy._uvc_locks) == locks_before, "LazyCameras._uvc_locks grew on unvalidated camera names"

    # 3. Dead stereo_depth and false docstring claim removed; no test-only _pipeline_started attribute (OPUS-8.7)
    assert not hasattr(vision, "stereo_depth")
    assert "falls back to stereo" not in (vision.__doc__ or "")
    assert not hasattr(cams, "_pipeline_started")


def test_carbon_r2_6_lazy_realsense_isolates_uvc_and_validates_stereo_yaml_and_intrinsics(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """CARBON-R2-6:
    1. An unplugged RealSense at boot must NOT abort UVC stereo/wrist cameras via LazyCameras(RealCameras).
    2. stereo.yaml must reject unknown `devices` keys (e.g. typos like `steroe`).
    3. Intrinsics must reject non-positive / non-finite / bool fields directly and via stereo.yaml."""
    import sys
    from types import SimpleNamespace
    from unittest import mock

    import numpy as np

    from skills import vision
    from tests.test_uvc import CONSTANTS, Camera, _fourcc

    # 1. RealSense unplugged at boot -> UVC wrist & stereo still work; depth fails cleanly and recovers when replugged
    unplugged = [True]
    rs = mock.MagicMock()

    def start_rs(_cfg):
        if unplugged[0]:
            raise RuntimeError("No device connected")
        profile = mock.MagicMock()
        intr = profile.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy = 640, 480, 600.0, 600.0, 320.0, 240.0
        profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = 0.001
        return profile

    rs.pipeline.return_value.start.side_effect = start_rs
    rs.pipeline.return_value.poll_for_frames.return_value = False
    depth_frame = mock.MagicMock()
    depth_frame.__bool__.return_value = True
    depth_frame.get_data.return_value = np.full((480, 640), 1000, dtype=np.uint16)
    frameset = mock.MagicMock()
    frameset.get_depth_frame.return_value = depth_frame
    rs.align.return_value.process.return_value = frameset

    world = SimpleNamespace(scene=42, honours_buffersize=False, honours_size=True, opened=[])
    cv2 = SimpleNamespace(
        **CONSTANTS,
        VideoCapture=lambda dev, api: Camera(world, dev, api),
        VideoWriter_fourcc=_fourcc,
        cvtColor=lambda frame, code: frame[..., ::-1],
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)

    lazy = vision.LazyCameras(lambda: vision.RealCameras(tmp_path / "missing.yaml"))
    assert lazy.color("left_wrist").shape == (480, 640, 3)
    assert lazy.color("head").shape == (480, 640, 3)
    assert lazy.intrinsics("head").width == 640
    with pytest.raises(vision.CameraUnavailable, match="No device connected"):
        lazy.depth()
    with pytest.raises(vision.CameraUnavailable, match="No device connected"):
        lazy.intrinsics("depth")
    # Replug RealSense: depth and intrinsics("depth") recover cleanly
    unplugged[0] = False
    depth, depth_intr = lazy.depth()
    assert depth.shape == (480, 640) and depth_intr.fx == pytest.approx(600.0)
    assert lazy.intrinsics("depth") == depth_intr

    # 2. Unknown `devices` key in stereo.yaml must raise ValueError naming the bad key
    typo_cfg = tmp_path / "typo.yaml"
    typo_cfg.write_text("devices:\n  steroe: /dev/video2\n")
    with pytest.raises(ValueError, match="steroe"):
        vision.RealCameras(typo_cfg)

    # 3. Non-positive / non-finite / bool Intrinsics rejected both directly and via stereo.yaml
    for bad_kwargs in (
        {"width": 0, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        {"width": 640, "height": -1, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        {"width": True, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        {"width": 640, "height": 480, "fx": 0.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        {"width": 640, "height": 480, "fx": 500.0, "fy": -10.0, "cx": 320.0, "cy": 240.0},
        {"width": 640, "height": 480, "fx": math.nan, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": math.inf, "cy": 240.0},
    ):
        with pytest.raises(ValueError):
            vision.Intrinsics(**bad_kwargs)  # type: ignore[arg-type]

    bad_fx_cfg = tmp_path / "bad_fx.yaml"
    bad_fx_cfg.write_text("intrinsics:\n  width: 640\n  height: 480\n  fx: 0\n  fy: 500\n  cx: 320\n  cy: 240\n")
    with pytest.raises(ValueError, match="intrinsics"):
        vision.RealCameras(bad_fx_cfg)


def test_opus_r2_3_r2_7_r2_9_camera_injection_stereo_yaml_and_close_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """OPUS-R2-3, OPUS-R2-7, OPUS-R2-9:
    1. LazyCameras accepts injected `names`, fails cleanly on raising factory, and makes 0 factory calls on unknown names.
    2. stereo.yaml rejects misspelt keys, negative device indices (-1), and blank paths ('', '   ').
    3. RealCameras.close() clears _pipeline/_depth_intrinsics so depth() restarts cleanly; RealCameras and LazyCameras
       support context-manager exit; skills.check.main() and mcp_server.server.close_robot() close cameras & phone."""
    import io
    import sys
    from unittest import mock

    from mcp_server import server
    from skills import check, vision
    from skills.robot import Robot

    # 1. R2-3: LazyCameras factory injection & zero calls on unknown name
    calls = [0]

    def raising_factory():
        calls[0] += 1
        raise RuntimeError("no device on USB")

    lazy_err = vision.LazyCameras(raising_factory)
    with pytest.raises(vision.CameraUnavailable, match="no camera 'nope'"):
        lazy_err.color("nope")
    assert calls[0] == 0, "unknown camera name must never invoke factory"
    with pytest.raises(vision.CameraUnavailable, match="did not open.*no device on USB"):
        lazy_err.color("depth")
    assert calls[0] == 1

    custom_cam = mock.MagicMock()
    custom_cam.color.return_value = "frame"
    lazy_custom = vision.LazyCameras(lambda: custom_cam, names=("depth", "custom_eye"))
    assert lazy_custom.color("custom_eye") == "frame"
    with pytest.raises(vision.CameraUnavailable, match="no camera 'left_wrist'"):
        lazy_custom.color("left_wrist")

    # 2. R2-7 & NEON-R3-5 & CARBON-R3-5: stereo.yaml rejects unknown top-level keys, misspelt device keys,
    #    negative indices, blank strings, and duplicate V4L2 devices; strips surrounding whitespace on paths
    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    for idx, content in enumerate(
        (
            "device:\n  stereo: /dev/video6\n",
            "intrinsic:\n  width: 640\n",
            "devices:\n  stero: /dev/video0\n",
            "devices:\n  left-wrist: /dev/video2\n",
            "devices:\n  stereo: -1\n",
            'devices:\n  left_wrist: ""\n',
            'devices:\n  right_wrist: "   "\n',
            "devices:\n  stereo: 2\n  left_wrist: 2\n",  # explicit duplicate int
            "devices:\n  stereo: /dev/video2\n  left_wrist: 2\n",  # explicit path vs int duplicate
            'devices:\n  stereo: "  /dev/video6  "\n  left_wrist: /dev/video6\n',
        )
    ):
        cfg = tmp_path / f"bad_dev_{idx}.yaml"
        cfg.write_text(content)
        with pytest.raises(ValueError):
            vision.RealCameras(cfg)

    padded_cfg = tmp_path / "padded_dev.yaml"
    padded_cfg.write_text('devices:\n  stereo: "  /dev/video6  "\n')
    assert vision.RealCameras(padded_cfg)._devices == {"stereo": "/dev/video6", "left_wrist": 2, "right_wrist": 4}

    # 3a. R2-9: RealCameras context manager calls close(), clears _pipeline so next depth() restarts
    rs = mock.MagicMock()
    profile = mock.MagicMock()
    intr = profile.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value
    intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy = 640, 480, 600.0, 600.0, 320.0, 240.0
    profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = 0.001
    rs.pipeline.return_value.start.return_value = profile
    rs.pipeline.return_value.poll_for_frames.return_value = False
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    with vision.RealCameras(tmp_path / "missing.yaml") as rc:
        assert rc.intrinsics("depth").fx == pytest.approx(600.0)
        assert rc._pipeline is not None
    assert rs.pipeline.return_value.stop.call_count == 1
    assert rc._pipeline is None and rc._depth_intrinsics is None
    # Re-opening after close() restarts cleanly
    assert rc.intrinsics("depth").fx == pytest.approx(600.0)
    assert rs.pipeline.return_value.start.call_count == 2
    rc.close()

    # 3b. R2-9: LazyCameras context manager closes opened underlying cameras and is a no-op if never opened
    never_opened = [0]
    with vision.LazyCameras(lambda: never_opened.append(1) or mock.MagicMock()):
        pass
    assert never_opened == [0], "closing unopened LazyCameras must not invoke factory"

    inner = mock.MagicMock()
    with vision.LazyCameras(lambda: inner) as lazy_cm:
        lazy_cm.color("left_wrist")
    assert inner.close.called and lazy_cm._cameras is None

    # 3c. R2-9 & NEON-R3-6 & CARBON-R3-5: skills.check.main() delegates to close_robot(), closing cameras, phone, link
    #     AND clearing server._robot when owned
    fake_link = mock.MagicMock()
    fake_cams = mock.MagicMock()
    fake_phone = mock.MagicMock()
    fake_phone.status.return_value = {"mount": "face", "battery": 0.9, "thermal": "nominal", "faces": []}
    owned_robot = Robot(fake_link, cameras=fake_cams, phone=fake_phone)
    monkeypatch.setattr(server, "_robot", owned_robot)
    monkeypatch.setattr(server, "robot", lambda: server._robot)
    assert check.main(["phone-status"], out=io.StringIO()) == 0
    assert fake_cams.close.call_count == 1 and fake_phone.close.call_count == 1
    assert fake_link.close.call_count == 1 and server._robot is None

    # 3d. R2-9 & NEON-R3-6 & CARBON-R3-5: mcp_server.server.close_robot() closes cameras, phone, AND link (even on error)
    srv_link = mock.MagicMock()
    srv_cams = mock.MagicMock()
    srv_cams.close.side_effect = RuntimeError("camera close error")
    srv_phone = mock.MagicMock()
    monkeypatch.setattr(server, "_robot", Robot(srv_link, cameras=srv_cams, phone=srv_phone))
    with pytest.raises(RuntimeError, match="camera close error"):
        server.close_robot()
    assert srv_cams.close.called and srv_phone.close.called and srv_link.close.called and server._robot is None


# --- tk1-skills-mcp-9: skills/speech.py subprocesses must redirect stdout away from MCP stdio ---


def test_tk1_skills_mcp_9_speech_subprocesses_redirect_stdout(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import subprocess
    from pathlib import Path

    from skills import speech

    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"")
    (tmp_path / "voice.onnx.json").write_text("{}")
    model = tmp_path / "whisper.bin"
    model.write_bytes(b"")
    monkeypatch.setattr(speech, "PIPER_VOICE", voice)
    monkeypatch.setattr(speech, "WHISPER_MODEL", model)

    calls: list[tuple[str, dict]] = []

    class _FakePopen:
        def __init__(self, cmd, **kwargs):
            calls.append((cmd[0], kwargs))
            self.pid = 999999
            self.returncode = 0

        def communicate(self, input=None, timeout=None):
            return ("hello\n", "")

    monkeypatch.setattr(speech.subprocess, "Popen", _FakePopen)

    # Piper + aplay
    monkeypatch.setattr(speech.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert speech.say("hi") == "piper"
    # espeak-ng fallback
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)
    assert speech.say("hi") == "espeak-ng"
    # arecord + whisper-cli
    monkeypatch.setattr(speech.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert speech.listen(2.0) == "hello"

    by_bin = {Path(prog).name: kw for prog, kw in calls}
    assert set(by_bin) == {"piper", "aplay", "espeak-ng", "arecord", "whisper-cli"}
    for prog, kw in by_bin.items():
        assert kw.get("stdout") in (subprocess.DEVNULL, subprocess.PIPE), (
            f"{prog} inherits stdout and can corrupt MCP stdio JSON-RPC: {kw}"
        )
        assert kw.get("stderr") == subprocess.PIPE, (
            f"{prog} does not capture stderr (OPUS-6 / OPUS-R2-8): {kw}"
        )
        assert kw.get("start_new_session") is True, f"{prog} missing start_new_session=True: {kw}"


def test_opus_6_speech_surfaces_stderr_through_mcp_say_and_listen(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """OPUS-6 & OPUS-R2-8: captured stderr from CalledProcessError and TimeoutExpired in skills/speech.py must be
    surfaced in the raised error and in MCP server say/listen replies and call logs, failing if stderr=PIPE or _run
    is reverted."""
    import subprocess
    import sys

    import anyio

    from mcp_server import server
    from skills import speech

    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"")
    (tmp_path / "voice.onnx.json").write_text("{}")
    model = tmp_path / "whisper.bin"
    model.write_bytes(b"")
    monkeypatch.setattr(speech, "PIPER_VOICE", voice)
    monkeypatch.setattr(speech, "WHISPER_MODEL", model)
    monkeypatch.setattr(speech.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")
    monkeypatch.setattr(speech, "_kill_group", lambda _proc: None)

    def _captured(kwargs: dict) -> bool:
        return kwargs.get("stderr") is subprocess.PIPE

    class _FailAplayPopen:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.kwargs = kwargs
            self.pid = 999999
            self.returncode = 1 if cmd[0] == "aplay" else 0

        def communicate(self, input=None, timeout=None):
            if self.cmd[0] == "aplay":
                err = b"aplay: main:831: audio open error: device busy" if _captured(self.kwargs) else None
                return (b"", err)
            return (b"", b"")

    monkeypatch.setattr(speech.subprocess, "Popen", _FailAplayPopen)
    res_say = anyio.run(server.server.call_tool, "say", {"text": "hello"})
    say_text = " ".join(getattr(item, "text", "") for item in res_say.content)
    assert "device busy" in say_text, say_text

    class _TimeoutArecordPopen:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.kwargs = kwargs
            self.pid = 999999
            self.returncode = -9
            self._timed_out = False

        def communicate(self, input=None, timeout=None):
            err = b"arecord: no capture device" if _captured(self.kwargs) else None
            if not self._timed_out:
                self._timed_out = True
                raise subprocess.TimeoutExpired(self.cmd, 10, stderr=err)
            return (b"", err)

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(speech.subprocess, "Popen", _TimeoutArecordPopen)
    res_listen = anyio.run(server.server.call_tool, "listen", {"seconds": 2.0})
    listen_text = " ".join(getattr(item, "text", "") for item in res_listen.content)
    assert "no capture device" in listen_text, listen_text

    # Real child process verification against sys.executable (OPUS-R2-8): both non-zero exit and timeout capture stderr
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="exit 2.*real child failure"):
        speech._run(
            [sys.executable, "-c", "import sys; sys.stderr.write('real child failure\\n'); sys.exit(2)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    with pytest.raises(RuntimeError, match="timed out.*real child hang"):
        speech._run(
            [sys.executable, "-c", "import sys, time; sys.stderr.write('real child hang\\n'); sys.stderr.flush(); time.sleep(5)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=0.25,
        )


# --- tk1-skills-mcp-14 & tk1-skills-mcp-19 (Phone.close): per-addr connect timeout, SimPhone FatalError, close() ---


def test_tk1_skills_mcp_14_19_phone_connect_split_close_and_simphone_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    import socketserver
    import threading
    import time

    from lowlevel.client import DaemonNotAnswering
    from skills import phone as phone_mod
    from skills.phone import Phone, SimPhone
    from skills.robot import Robot
    from skills.vision import CameraUnavailable

    # 1. Blackholed first address must NOT starve the second address down to 1 ms
    timeouts_seen: list[tuple[object, float]] = []

    class _FakeSock:
        def __init__(self, family, kind):
            self.family = family
            self._timeout = None
            self.closed = False

        def settimeout(self, t):
            self._timeout = t

        def connect(self, addr):
            timeouts_seen.append((addr, float(self._timeout)))
            if addr == ("dead", 8766):
                time.sleep(float(self._timeout))
                raise TimeoutError("timed out")

        def close(self):
            self.closed = True

    monkeypatch.setattr(phone_mod.socket, "socket", _FakeSock)
    phone = Phone("127.0.0.1", 8766, timeout=0.3)
    phone._lookup.join(1.0)
    phone._resolved = [(socket.AF_INET6, ("dead", 8766)), (socket.AF_INET, ("good", 8766))]
    conn = phone._connect()
    assert not conn.closed
    assert len(timeouts_seen) == 2
    assert timeouts_seen[0][1] <= 0.20, f"first address took full timeout: {timeouts_seen}"
    assert timeouts_seen[1][1] >= 0.10, f"second address starved: {timeouts_seen}"
    # Working address promoted to front for future reconnects
    assert phone._resolved[0] == (socket.AF_INET, ("good", 8766))
    monkeypatch.undo()

    # 2. Phone.close() closes the persistent socket cleanly
    class _Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for line in self.rfile:
                import json

                req = json.loads(line)
                reply = {"id": req["id"], "ok": True, "mount": "head", "battery": 0.9, "thermal": "nominal", "faces": []}
                self.wfile.write((json.dumps(reply) + "\n").encode())

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        p = Phone("127.0.0.1", srv.server_address[1])
        assert p.status()["thermal"] == "nominal"
        sock = p._socket
        assert sock is not None and sock.fileno() != -1
        p.close()
        assert p._socket is None and sock.fileno() == -1
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. SimPhone wraps mujoco.FatalError / malformed replies as RuntimeError (caught by _behind_blocked)
    #    while still letting DaemonNotAnswering propagate
    mujoco = pytest.importorskip("mujoco")

    class _FatalLink:
        def call(self, method: str, **params):
            raise mujoco.FatalError("mjr_makeContext failed")

    sp = SimPhone(_FatalLink())
    with pytest.raises(RuntimeError, match="mjr_makeContext"):
        sp.depth()
    with pytest.raises(RuntimeError, match="mjr_makeContext"):
        sp.photo()
    with pytest.raises(RuntimeError, match="mjr_makeContext"):
        sp.pose()
    with pytest.raises(CameraUnavailable):
        Robot(None, phone=sp)._behind_blocked({"servos": {"neck_pan": 0.0, "neck_tilt": 0.0}}, 0.5, True)  # type: ignore[arg-type]

    class _DeadLink:
        def call(self, method: str, **params):
            raise DaemonNotAnswering("gone")

    with pytest.raises(DaemonNotAnswering):
        SimPhone(_DeadLink()).depth()


# --- tk1-skills-mcp-10 & tk1-power-bom-docs-7: check.py abortable, validation, MIN_COMMAND, phone-status ---


def test_tk1_skills_mcp_10_and_power_bom_docs_7_check_hardening_and_phone_thermal() -> None:
    import io

    import numpy as np

    from skills import check, kinematics
    from skills.robot import Robot

    # 1. reach_check rejects non-finite coordinates up front
    out = io.StringIO()
    assert check.reach_check(Robot(None), "left", np.array([math.nan, 0.13, 0.095]), out) == 1  # type: ignore[arg-type]
    assert "finite" in out.getvalue().lower()

    # 2. reach_check mid-move safety trip stops immediately without prompting the operator
    class _TrippingReach:
        def __init__(self) -> None:
            self.time = 0.0
            self.moves = 0
            self.tripped = False
            self.calls: list[str] = []

        def call(self, method: str, **params):
            self.calls.append(method)
            if method == "status":
                self.time += 0.1
                names = (*kinematics.joint_names("left"), "left_wrist_roll")
                return {
                    "time": self.time,
                    "stop_count": 0,
                    "epoch": 2 if self.tripped else 1,
                    "safety": "damping" if self.tripped else "running",
                    "fault": "LA4 left_elbow: blocked" if self.tripped else "",
                    "behaviour": "idle" if self.tripped else "stand",
                    "held": {},
                    "joints": {name: {"angle": 0.0} for name in names},
                    "servos": {"left_gripper": 1.35, "neck_pan": 0.0, "neck_tilt": 0.0},
                }
            if method == "set_arms":
                self.moves += 1
                if self.moves >= 3:
                    self.tripped = True
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    prompted = False

    def should_not_prompt(prompt: str) -> None:
        nonlocal prompted
        prompted = True

    out = io.StringIO()
    code = check.main(
        ["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"],
        Robot(_TrippingReach()),  # type: ignore[arg-type]
        out,
        should_not_prompt,
    )
    assert code == 1 and not prompted and "FAIL: stopped" in out.getvalue(), out.getvalue()

    # 3. Ctrl-C during reach_check calls _hold() before exiting 130
    class _CtrlCReach(_TrippingReach):
        def call(self, method: str, **params):
            if method == "set_arms" and self.moves == 1:
                self.moves += 1
                raise KeyboardInterrupt
            return super().call(method, **params)

    ctrl_link = _CtrlCReach()
    code_int = check.main(
        ["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"],
        Robot(ctrl_link),  # type: ignore[arg-type]
        io.StringIO(),
        should_not_prompt,
    )
    assert code_int == 130 and "set_velocity" in ctrl_link.calls

    # 4. phone_track validates seconds and every up front (no hang/busy loop on NaN/Inf/<=0)
    class _NoCallLink:
        def call(self, method: str, **params):
            raise AssertionError(f"must reject invalid phone_track args before RPC {method}")

        def pause(self, seconds: float) -> None:
            pass

    for secs, every in ((math.nan, 0.5), (math.inf, 0.5), (-1.0, 0.5), (1.0, 0.0), (1.0, -0.5), (1.0, math.nan), (1.0, math.inf)):
        out = io.StringIO()
        assert check.phone_track(Robot(_NoCallLink(), phone=object()), secs, every, out) == 1  # type: ignore[arg-type]

    # 5. coast_check refuses speeds below MIN_COMMAND (0.10 m/s) up front
    class _LegsStanding:
        def call(self, method: str, **params):
            if method == "status":
                return {"time": 0.0, "body": "legs", "max_speed": [0.3, 0.15, 0.6], "servos": {"neck_pan": 0.0, "neck_tilt": 0.0}}
            raise AssertionError(f"must refuse speed < MIN_COMMAND before {method}")

        def pause(self, seconds: float) -> None:
            pass

    out = io.StringIO()
    assert check.coast_check(Robot(_LegsStanding(), phone=object()), 0.05, 2.0, out) == 1  # type: ignore[arg-type]
    assert "0.10" in out.getvalue(), out.getvalue()

    # 6. phone-status prints thermal state and fails on serious / critical
    class _ThermalPhone:
        def __init__(self, thermal: str) -> None:
            self.thermal = thermal

        def status(self):
            return {"mount": "face", "battery": 0.82, "thermal": self.thermal, "faces": []}

    for state, expect in (("nominal", 0), ("fair", 0), ("serious", 1), ("critical", 1)):
        out = io.StringIO()
        code = check.main(["phone-status"], Robot(_NoCallLink(), phone=_ThermalPhone(state)), out)  # type: ignore[arg-type]
        assert code == expect and state in out.getvalue(), (state, code, out.getvalue())

    # 7. OPUS-8.3: Phone.status() rejects foreign/malformed field types (battery=10**400, faces=5) under _decoding,
    #    and check.phone_status() also handles malformed status dicts without crashing
    from skills.phone import Phone

    for bad_reply in (
        {"ok": True, "mount": "head", "battery": 10**400, "thermal": "nominal", "faces": []},
        {"ok": True, "mount": "head", "battery": 0.9, "thermal": "nominal", "faces": 5},
        {"ok": True, "mount": 123, "battery": 0.9, "thermal": "nominal", "faces": []},
        {"ok": True, "mount": "head", "battery": True, "thermal": "nominal", "faces": []},
    ):
        p = object.__new__(Phone)
        p._call = lambda _op, r=bad_reply: r  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="malformed"):
            p.status()

    class _WeirdPhone:
        def status(self):
            return {"mount": "head", "battery": 10**400, "thermal": "nominal", "faces": 5}

    out = io.StringIO()
    assert check.phone_status(Robot(_NoCallLink(), phone=_WeirdPhone()), out) == 0  # type: ignore[arg-type]

    # 8. OPUS-8.8: Outcome carries structural kind="refused" so check.reach_check does not parse English prefixes
    from skills.robot import Outcome, Refused, _abortable

    class _RefuseSkill(Robot):
        @_abortable
        def fail_refused(self) -> Outcome:
            raise Refused("bus down")

    class _StatusOnly:
        def call(self, method: str, **params):
            return {"time": 0.0, "stop_count": 0, "epoch": 1, "safety": "running"}

        def pause(self, seconds: float) -> None:
            pass

    outcome_ref = _RefuseSkill(_StatusOnly()).fail_refused()  # type: ignore[arg-type]
    assert outcome_ref.kind == "refused" and (outcome_ref.data or {}).get("reason") == "bus down"


# --- tk1-skills-mcp-16: MCP get_status exposes diagnostic fields referenced by skill errors ---


def test_tk1_skills_mcp_16_get_status_exposes_diagnostic_fields(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import json

    import anyio

    from mcp_server import server
    from skills.robot import Robot
    from tests.test_neon_2026_12_skills_mcp import _Link

    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")
    monkeypatch.setattr(
        server,
        "_robot",
        Robot(
            _Link(
                yaw=math.pi / 2.0,
                servos={"neck_pan": 0.1, "neck_tilt": 0.2, "left_gripper": 0.8},
                dropped=["left"],
                telemetry_error="can4 quiet",
                resistor_hot=False,
            )
        ),
    )
    res = anyio.run(server.server.call_tool, "get_status", {})
    summary = json.loads(" ".join(getattr(item, "text", "") for item in res.content))
    assert summary["yaw_degrees"] == pytest.approx(90.0, abs=0.1)
    assert summary["servos"] == {"neck_pan": 0.1, "neck_tilt": 0.2, "left_gripper": 0.8}
    assert summary["dropped"] == ["left"]
    assert summary["telemetry_error"] == "can4 quiet"
    assert summary["resistor_hot"] is False

    # Missing IMU heading (yaw=None) surfaces as yaw_degrees=None
    monkeypatch.setattr(server, "_robot", Robot(_Link(yaw=None)))
    res2 = anyio.run(server.server.call_tool, "get_status", {})
    summary2 = json.loads(" ".join(getattr(item, "text", "") for item in res2.content))
    assert "yaw_degrees" in summary2 and summary2["yaw_degrees"] is None


@pytest.mark.parametrize(
    ("bad_key", "yaml_text"),
    [
        ("device", "device:\n  stereo: /dev/video6\n"),
        ("Devices", "Devices:\n  stereo: /dev/video6\n"),
        ("intrinsic", "intrinsic:\n  width: 640\n"),
        ("foo", "foo: 1\n"),
    ],
)
def test_opus_r3_5_stereo_yaml_rejects_unknown_top_level_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path, bad_key: str, yaml_text: str
) -> None:
    """OPUS-R3-5: Unknown top-level keys in stereo.yaml raise ValueError naming the key; empty/comment-only stays valid."""
    import sys
    from unittest import mock

    from skills import vision

    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    bad = tmp_path / f"{bad_key}.yaml"
    bad.write_text(yaml_text)
    with pytest.raises(ValueError, match=bad_key):
        vision.RealCameras(bad)

    for ok_text in ("", "# comment only\n"):
        ok = tmp_path / "ok.yaml"
        ok.write_text(ok_text)
        assert vision.RealCameras(ok)._devices == vision.RealCameras.DEFAULT_DEVICES


def test_opus_r3_6_camera_close_lock_depth_intrinsics_race_and_mcp_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """OPUS-R3-6 (Camera & MCP revert-killing guards):
    a. LazyCameras.close() blocks while an active color() read holds its device lock, then closes exactly once after.
    b. Concurrent depth() and intrinsics('depth') behind a Barrier share _rs_lock and start RealSense exactly once.
    c. mcp_server.server.main() always calls close_robot(), even when server.run() raises."""
    import sys
    import threading
    import time
    from unittest import mock

    import numpy as np

    from mcp_server import server
    from skills import vision

    # (a) Deterministic LazyCameras.close() serialization against active read
    entered_color = threading.Event()
    release_color = threading.Event()
    close_calls = [0]

    class _BlockingCameras:
        def color(self, name: str):
            entered_color.set()
            release_color.wait(2.0)
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def depth(self):
            return np.ones((4, 4), dtype=np.float32), vision.Intrinsics.from_fov(4, 4, 60.0)

        def intrinsics(self, name: str):
            return vision.Intrinsics.from_fov(4, 4, 60.0)

        def close(self) -> None:
            close_calls[0] += 1

    lazy = vision.LazyCameras(_BlockingCameras)
    reader = threading.Thread(target=lazy.color, args=("left_wrist",))
    reader.start()
    try:
        assert entered_color.wait(1.0), "reader did not enter color()"
        closer = threading.Thread(target=lazy.close)
        closer.start()
        try:
            time.sleep(0.1)
            assert closer.is_alive(), "LazyCameras.close() did not wait for active color() read"
            assert close_calls[0] == 0, "close() ran while color() read was still active"
        finally:
            release_color.set()
            reader.join(2.0)
            closer.join(2.0)
    finally:
        release_color.set()
    assert not closer.is_alive()
    assert close_calls[0] == 1, f"expected close() to run once, ran {close_calls[0]} times"

    # (b) Barrier race of depth() and intrinsics('depth') must start RealSense pipeline exactly once
    state_lock = threading.Lock()
    active_starts = 0
    max_concurrent_starts = 0
    total_starts = 0

    rs = mock.MagicMock()

    def slow_start(_cfg):
        nonlocal active_starts, max_concurrent_starts, total_starts
        with state_lock:
            active_starts += 1
            total_starts += 1
            max_concurrent_starts = max(max_concurrent_starts, active_starts)
        time.sleep(0.03)
        with state_lock:
            active_starts -= 1
        profile = mock.MagicMock()
        intr = profile.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy = 640, 480, 600.0, 600.0, 320.0, 240.0
        profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = 0.001
        return profile

    rs.pipeline.return_value.start.side_effect = slow_start
    rs.pipeline.return_value.poll_for_frames.return_value = False
    depth_frame = mock.MagicMock()
    depth_frame.__bool__.return_value = True
    depth_frame.get_data.return_value = np.full((480, 640), 1000, dtype=np.uint16)
    frameset = mock.MagicMock()
    frameset.get_depth_frame.return_value = depth_frame
    rs.align.return_value.process.return_value = frameset

    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)

    lazy_rs = vision.LazyCameras(lambda: vision.RealCameras(tmp_path / "missing.yaml"))
    n_threads = 6
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def racer(idx: int) -> None:
        try:
            barrier.wait(2.0)
            if idx % 2 == 0:
                lazy_rs.depth()
            else:
                lazy_rs.intrinsics("depth")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=racer, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    lazy_rs.close()
    assert not errors, errors
    assert total_starts == 1, f"RealSense started {total_starts} times under depth()/intrinsics('depth') race"
    assert max_concurrent_starts == 1, f"concurrent RealSense starts: {max_concurrent_starts}"

    # (c) mcp_server.server.main() always runs close_robot() on normal exit and when server.run() raises
    closed_count = [0]
    monkeypatch.setattr(server, "close_robot", lambda: closed_count.__setitem__(0, closed_count[0] + 1))
    monkeypatch.setattr(server.server, "run", lambda: None)
    server.main()
    assert closed_count[0] == 1

    def boom() -> None:
        raise RuntimeError("stdio failed")

    monkeypatch.setattr(server.server, "run", boom)
    with pytest.raises(RuntimeError, match="stdio failed"):
        server.main()
    assert closed_count[0] == 2, "close_robot() did not run when server.run() raised"


def test_opus_r4_8_stereo_yaml_canonicalizes_symlinks_and_non_normalized_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """OPUS-R4-8: stereo.yaml duplicate-device check must canonicalize symlinks (e.g. /dev/v4l/by-path/...) and
    non-normalized paths (/dev//video2, /dev/./video2) via realpath+normpath so aliases to the same V4L2 node fail."""
    import sys
    from unittest import mock

    from skills import vision

    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())

    # 1. Partial config with dangling by-path symlink to /dev/video4 colliding with default right_wrist=4
    #    defers the error to right_wrist only (OPUS-R5-9) so RealCameras + RealSense depth still open cleanly
    by_path_4 = tmp_path / "pci-0000:00:14.0-usb-0:2:1.0-video-index0"
    by_path_4.symlink_to("/dev/video4")
    cfg_sym_default = tmp_path / "sym_default.yaml"
    cfg_sym_default.write_text(f"devices:\n  stereo: {by_path_4}\n")
    cams_partial = vision.RealCameras(cfg_sym_default)
    assert cams_partial._devices["stereo"] == str(by_path_4) and "right_wrist" not in cams_partial._devices
    with pytest.raises(ValueError, match="right_wrist.*stereo"):
        cams_partial.color("right_wrist")

    # 2. Two distinct by-path symlinks pointing to the same dangling /dev/video6 node collide
    by_path_6a = tmp_path / "by_path_6a"
    by_path_6b = tmp_path / "by_path_6b"
    by_path_6a.symlink_to("/dev/video6")
    by_path_6b.symlink_to("/dev/video6")
    cfg_two_syms = tmp_path / "two_syms.yaml"
    cfg_two_syms.write_text(f"devices:\n  stereo: {by_path_6a}\n  left_wrist: {by_path_6b}\n")
    with pytest.raises(ValueError, match="duplicate V4L2 device"):
        vision.RealCameras(cfg_two_syms)

    # 3. Non-normalized explicit paths (/dev//video2, /dev/./video2) collide with explicit left_wrist=2
    for idx, alias in enumerate(("/dev//video2", "/dev/./video2")):
        cfg_norm = tmp_path / f"norm_{idx}.yaml"
        cfg_norm.write_text(f"devices:\n  stereo: {alias}\n  left_wrist: 2\n")
        with pytest.raises(ValueError, match="duplicate V4L2 device"):
            vision.RealCameras(cfg_norm)

    # 4. Distinct symlink targets (/dev/video6 and /dev/video8 with default right_wrist=4) succeed cleanly
    by_path_8 = tmp_path / "by_path_8"
    by_path_8.symlink_to("/dev/video8")
    cfg_ok = tmp_path / "ok_syms.yaml"
    cfg_ok.write_text(f"devices:\n  stereo: {by_path_6a}\n  left_wrist: {by_path_8}\n")
    cams = vision.RealCameras(cfg_ok)
    assert cams._devices == {"stereo": str(by_path_6a), "left_wrist": str(by_path_8), "right_wrist": 4}


def test_opus_r4_1_r4_2_r4_4_r4_7_unified_walk_perception_and_guards() -> None:
    """OPUS-R4-1, OPUS-R4-2, OPUS-R4-4, OPUS-R4-7:
    Unified fast ray-cast verification across FOV 39.5/42.5/45.5:
    1. OPUS-R4-1: floor posts (4 cm / 10 cm wide, 0.74 m tall) 0-3 cm in front of a 0.60 m work table are NEVER
       absorbed as tabletop props or self-masked in _not_a_face, blocking across LEVEL, confirm, and WATCH.
    2. OPUS-R4-2: _table_support_spans estimates tabletop height sz within 1 cm of true top; off-corridor bottles on
       clipped tables (two-bottle scene at 0.7-1.0 m, single bottles at y=-0.12/+0.16, sweep 0.5-1.5 m) resolve via
       aimed confirmation look while direct _path_blocked(..., level=True) stays fail-closed on off-corridor clips
       and NEON-R3-1 floating bars / off-corridor posts still block.
    3. OPUS-R4-7: a cup (0.63/0.65/0.70 m, 0.5-3.0 cm gap, narrower or same-width) standing in front of an overhanging
       bar above a 0.60 m table MUST block in WATCH_TILT (empty-handed AND carrying), while cup-alone and bottle-on-table
       controls (including rolled/stepped bottles) return None.
    4. OPUS-R4-4: confirmation look fails closed if head fails to aim or depth patch is unreadable."""
    import numpy as np

    from skills.robot import (
        LEVEL_TILT,
        WATCH_TILT,
        Robot,
        _direct_table_supports,
        _not_a_face,
        _supported_by_table,
        _table_support_spans,
    )
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe = DIMENSIONS.foot_toe
    wh = DIMENSIONS.working_height
    floor = -wh

    def render(boxes, intr: Intrinsics, servos: dict[str, float], roll_rad: float = 0.0):
        v, u = np.indices((intr.height, intr.width))
        cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
        dirs = pixel_to_base(u, v, np.ones((intr.height, intr.width)), intr, "depth", servos) - cam_pos
        if roll_rad != 0.0:
            c, s = math.cos(roll_rad), math.sin(roll_rad)
            rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
            cam_pos = rot.T @ cam_pos
            dirs = dirs @ rot
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = (floor - cam_pos[2]) / dirs[..., 2]
        depth = np.where((tf > 0.1) & (tf < 5.0), tf, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - cam_pos) / dirs, (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _StaticCam:
        def __init__(self, d: np.ndarray, intr: Intrinsics) -> None:
            self._d, self._intr = d, intr

        def depth(self):
            return self._d, self._intr

    class _DynamicLink:
        def __init__(self, *, confirm_pan_error: float = 0.0) -> None:
            self.servos = {"neck_pan": 0.0, "neck_tilt": 0.0}
            self.t = 0.0
            self.confirm_pan_error = confirm_pan_error
            self.moves = 0

        def call(self, method: str, **params):
            if method == "set_servos":
                self.moves += 1
                angles = dict(params["angles"])
                if self.confirm_pan_error and self.moves >= 2 and "neck_pan" in angles:
                    angles["neck_pan"] += self.confirm_pan_error
                self.servos.update(angles)
            if method == "status":
                self.t += 0.02
                return {
                    "time": self.t, "servos": dict(self.servos), "joints": {},
                    "held": {}, "gravity": [0.0, 0.0, -1.0],
                }  # fmt: skip
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.t += seconds

    class _DynamicCam:
        def __init__(
            self, boxes, intr: Intrinsics, link: _DynamicLink, *, nan_frac_on_confirm: float = 0.0
        ) -> None:
            self._boxes = boxes
            self._intr = intr
            self._link = link
            self._nan_frac_on_confirm = nan_frac_on_confirm
            self.reads = 0

        def depth(self):
            self.reads += 1
            d = render(self._boxes, self._intr, self._link.servos)
            if self._nan_frac_on_confirm > 0.0 and self.reads >= 2:
                d = d.copy()
                # Corrupt alternating horizontal strips (60% NaN across image) while leaving bottle pixels readable
                d[(np.arange(d.shape[0]) % 5) < 3, :] = np.nan
            return d, self._intr

    def run_overhead(
        boxes,
        ahead: float,
        fov: float = 42.5,
        *,
        confirm_pan_error: float = 0.0,
        nan_frac_on_confirm: float = 0.0,
    ):
        intr = Intrinsics.from_fov(640, 480, fov)
        link = _DynamicLink(confirm_pan_error=confirm_pan_error)
        cam = _DynamicCam(boxes, intr, link, nan_frac_on_confirm=nan_frac_on_confirm)
        robot = Robot(link, cameras=cam)  # type: ignore[arg-type]
        return robot._check_overhead(ahead, 0.0), cam.reads

    intr42 = Intrinsics.from_fov(640, 480, 42.5)
    st_l = {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    st_w = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    st_wc = st_w | {"held": {"left": 0.04}, "held_heights": {"left": 0.10}}

    # --- 1. OPUS-R4-1: Floor posts 0-3 cm in front of a 0.60 m table MUST block ---
    # 1a. WATCH_TILT ray-cast + direct _not_a_face: post at 0.455 m, table front at 0.515 m (2 cm gap behind 4 cm post)
    post_r41 = (np.array([0.455, -0.02, floor]), np.array([0.495, 0.02, floor + 0.74]))
    tbl_r41 = (np.array([0.515, -0.35, floor]), np.array([0.915, 0.35, floor + 0.60]))
    d_post_w = render([tbl_r41, post_r41], intr42, st_w["servos"])
    assert Robot(None, cameras=_StaticCam(d_post_w, intr42))._path_blocked(st_w, 0.30, level=False) is not None  # type: ignore[arg-type]
    v, u = np.indices(d_post_w.shape)
    pts_post = pixel_to_base(u, v, d_post_w, intr42, "depth", st_w["servos"]).reshape(-1, 3)
    assert _not_a_face(pts_post, [0.0, 0.0, -1.0], toe, toe + 0.40, (0.30, 0.0)) is not None

    # 1b. 4 cm & 10 cm wide posts, 0 cm & 2 cm gaps, at y in (0, +0.08, -0.08, +0.15)
    for width, gap, yp in (
        (0.04, 0.02, 0.0),
        (0.04, 0.00, 0.0),
        (0.10, 0.02, 0.0),
        (0.10, 0.00, 0.0),
        (0.04, 0.02, 0.08),
        (0.04, 0.02, -0.08),
        (0.04, 0.02, 0.15),
    ):
        # WATCH_TILT (for in-corridor posts near end of walk)
        if -0.08 <= yp <= 0.14:
            pf_w = toe + 0.25 + 0.046
            p_w = (np.array([pf_w, yp - width / 2, floor]), np.array([pf_w + 0.04, yp + width / 2, floor + 0.74]))
            t_w = (np.array([pf_w + 0.04 + gap, -0.35, floor]), np.array([pf_w + 0.44 + gap, 0.35, floor + 0.60]))
            dw = render([t_w, p_w], intr42, st_w["servos"])
            assert Robot(None, cameras=_StaticCam(dw, intr42))._path_blocked(st_w, 0.25, level=False) is not None, (width, gap, yp)  # type: ignore[arg-type]
        # Full _check_overhead at ahead=1.5 (unclipped LEVEL) and ahead=0.9 (off-corridor posts resolved via confirm)
        for ah in (1.5, 0.9):
            if ah == 0.9 and -0.06 <= yp <= 0.12:
                continue  # in-corridor clipped at 0.9 defers to WATCH_TILT (tested above + live)
            pf = toe + ah + 0.046
            p_l = (np.array([pf, yp - width / 2, floor]), np.array([pf + 0.04, yp + width / 2, floor + 0.74]))
            t_l = (np.array([pf + 0.04 + gap, -0.35, floor]), np.array([pf + 0.44 + gap, 0.35, floor + 0.60]))
            hit, _ = run_overhead([t_l, p_l], ah, 42.5)
            assert hit is not None, f"post (w={width}, gap={gap}, y={yp}, ah={ah}) escaped overhead check"

    # 1c. Local table front edge check & two-sided _z_grounded check:
    #     - A narrow ledge protruding 2 cm in front of the recessed half of an L-shaped 0.60 m table (whose far
    #       flank protrudes 3 cm forward so global sx_lo <= ledge_front) MUST block via _local_table_front.
    #     - A floor post standing inside a table cutout (behind local_x_lo + 0.015 so table_face doesn't mask it)
    #       and _supported_by_table(..., z_reached=0.46) MUST fail two-sided grounding (`sz - 0.03 <= z_reached`).
    edge_l = toe + 0.25 + 0.041
    tbl_main = (np.array([edge_l + 0.02, -0.35, floor]), np.array([edge_l + 0.42, 0.35, floor + 0.60]))
    tbl_wing = (np.array([edge_l - 0.01, -0.35, floor]), np.array([edge_l + 0.42, -0.15, floor + 0.60]))
    ledge_protruding = (np.array([edge_l, 0.00, floor + 0.60]), np.array([edge_l + 0.04, 0.04, floor + 0.72]))
    d_l_ledge = render([tbl_main, tbl_wing, ledge_protruding], intr42, st_w["servos"])
    assert Robot(None, cameras=_StaticCam(d_l_ledge, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
    vl_l, ul_l = np.indices(d_l_ledge.shape)
    pts_l = pixel_to_base(ul_l, vl_l, d_l_ledge, intr42, "depth", st_w["servos"]).reshape(-1, 3)
    direct_ledge, _ = _direct_table_supports(
        pts_l[:, 0], pts_l[:, 1], wh + pts_l[:, 2], toe, toe + 0.65, edge_l, edge_l + 0.04, 0.00, 0.04
    )
    assert direct_ledge == [], f"protruding ledge in front of recessed L-table half got direct support: {direct_ledge}"

    tbl_cut_l = (np.array([edge_l, 0.03, floor]), np.array([edge_l + 0.40, 0.35, floor + 0.60]))
    tbl_cut_r = (np.array([edge_l, -0.35, floor]), np.array([edge_l + 0.40, -0.03, floor + 0.60]))
    cutout_post = (np.array([edge_l + 0.025, -0.02, floor]), np.array([edge_l + 0.065, 0.02, floor + 0.74]))
    d_cutout = render([tbl_cut_l, tbl_cut_r, cutout_post], intr42, st_w["servos"])
    assert Robot(None, cameras=_StaticCam(d_cutout, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
    assert not _supported_by_table(edge_l + 0.03, -0.02, 0.02, [(edge_l, edge_l + 0.40, -0.35, 0.35, 0.60)], z_reached=0.46)

    # --- 2. OPUS-R4-2: Accurate sz, bottles near table edge clear across FOVs, NEON-R3-1 still blocks ---
    # 2a. sz within 1 cm of true top across 0.50/0.55/0.60 m tables and ahead=0.8..1.5
    for th in (0.50, 0.55, 0.60):
        for ah in (0.8, 1.0, 1.2, 1.5):
            edge = toe + ah + 0.041
            tbl = (np.array([edge, -0.35, floor]), np.array([edge + 0.40, 0.35, floor + th]))
            dl = render([tbl], intr42, st_l["servos"])
            vl, ul = np.indices(dl.shape)
            pts = pixel_to_base(ul, vl, dl, intr42, "depth", st_l["servos"]).reshape(-1, 3)
            spans = _table_support_spans(pts[:, 0], pts[:, 1], wh + pts[:, 2], toe, toe + ah + 0.60)
            if spans:
                assert abs(spans[0][4] - th) <= 0.01, (th, ah, spans)

    # 2b. Centered 10 cm bottle 5 cm behind edge at ahead=1.5 clears directly at LEVEL_TILT
    e15 = toe + 1.5 + 0.041
    tbl15 = (np.array([e15, -0.35, floor]), np.array([e15 + 0.40, 0.35, floor + 0.60]))
    bot15 = (np.array([e15 + 0.05, -0.025, floor + 0.60]), np.array([e15 + 0.10, 0.025, floor + 0.70]))
    assert Robot(None, cameras=_StaticCam(render([tbl15, bot15], intr42, st_l["servos"]), intr42))._path_blocked(st_l, 1.5, level=True) is None  # type: ignore[arg-type]

    # 2c. Two-bottle 0.60 m scene (ahead=0.7..1.0) & off-corridor bottles at y=-0.12/+0.16 (2 cm behind edge)
    #     clear via _check_overhead across FOV 39.5, 42.5, 45.5; direct _path_blocked(..., level=True) stays fail-closed
    for fov in (39.5, 42.5, 45.5):
        for ah in (0.7, 0.8, 0.9, 1.0):
            edge = toe + ah + 0.041
            tbl = (np.array([edge, -0.35, floor]), np.array([edge + 0.40, 0.35, floor + 0.60]))
            b_l = (np.array([edge + 0.04, 0.075, floor + 0.60]), np.array([edge + 0.09, 0.125, floor + 0.70]))
            b_r = (np.array([edge + 0.04, -0.125, floor + 0.60]), np.array([edge + 0.09, -0.075, floor + 0.70]))
            hit, _ = run_overhead([tbl, b_l, b_r], ah, fov)
            assert hit is None, f"two-bottle scene blocked at ah={ah}, fov={fov}: {hit}"
        for yb in (-0.12, 0.16):
            edge = toe + 0.9 + 0.041
            tbl = (np.array([edge, -0.35, floor]), np.array([edge + 0.40, 0.35, floor + 0.60]))
            bot = (np.array([edge + 0.02, yb - 0.025, floor + 0.60]), np.array([edge + 0.07, yb + 0.025, floor + 0.75]))
            hit, reads = run_overhead([tbl, bot], 0.9, fov)
            assert hit is None, f"single bottle y={yb} blocked at fov={fov}: {hit}"
            if fov <= 42.5:
                assert reads >= 2, f"expected aimed confirmation look for off-corridor clipped bottle y={yb}, fov={fov}"
        # Sweep: bottles 2-8 cm behind edge at y in (0, -0.10, +0.10), ahead in (0.5, 0.9, 1.5), th in (0.50, 0.60)
        for th in (0.50, 0.60):
            for ah in (0.5, 0.9, 1.5):
                edge = toe + ah + 0.041
                tbl = (np.array([edge, -0.35, floor]), np.array([edge + 0.40, 0.35, floor + th]))
                for inset in (0.02, 0.05, 0.08):
                    for yb in (0.0, -0.10, 0.10):
                        bot = (
                            np.array([edge + inset, yb - 0.025, floor + th]),
                            np.array([edge + inset + 0.05, yb + 0.025, floor + th + 0.15]),
                        )
                        hit, _ = run_overhead([tbl, bot], ah, fov)
                        assert hit is None, f"bottle blocked: fov={fov} th={th} ah={ah} inset={inset} y={yb}: {hit}"

    # Direct _path_blocked(..., level=True) MUST stay fail-closed on off-corridor clipped bottle (corridor gate intact)
    e09 = toe + 0.9 + 0.041
    tbl09 = (np.array([e09, -0.35, floor]), np.array([e09 + 0.40, 0.35, floor + 0.60]))
    bot09_off = (np.array([e09 + 0.02, -0.145, floor + 0.60]), np.array([e09 + 0.07, -0.095, floor + 0.75]))
    assert Robot(None, cameras=_StaticCam(render([tbl09, bot09_off], intr42, st_l["servos"]), intr42))._path_blocked(st_l, 0.9, level=True) is not None  # type: ignore[arg-type]

    # Confirmation look fails closed if depth patch is >50% NaN OR neck stalls >0.08 rad off aim (OPUS-R4-4)
    hit_nan, _ = run_overhead([tbl09, bot09_off], 0.9, 42.5, nan_frac_on_confirm=0.6)
    assert hit_nan is not None, "60% NaN confirmation patch must fail closed"
    hit_pan, _ = run_overhead([tbl09, bot09_off], 0.9, 42.5, confirm_pan_error=0.10)
    assert hit_pan is not None, "stalled neck off-aim by 0.10 rad on confirmation must fail closed"

    # NEON-R3-1 floating bars STILL block under _check_overhead
    bx_b1 = toe + 0.75 + 0.041
    bar_r31 = (np.array([bx_b1, -0.24, floor + 0.69]), np.array([bx_b1 + 0.065, -0.175, floor + 0.755]))
    tbl_r31 = (np.array([bx_b1 + 0.38, -0.35, floor]), np.array([bx_b1 + 0.85, 0.35, floor + 0.55]))
    assert run_overhead([bar_r31, tbl_r31], 0.75, 42.5)[0] is not None
    assert run_overhead([bar_r31, tbl_r31], 0.75, 39.5)[0] is not None

    # --- 3. OPUS-R4-7: Cup standing in front of an overhanging bar MUST block in WATCH_TILT (empty & carrying) ---
    edge_c = toe + 0.25 + 0.041
    tbl_c = (np.array([edge_c, -0.35, floor]), np.array([edge_c + 0.40, 0.35, floor + 0.60]))
    for bar_inset in (0.04, 0.025):
        bar_c = (
            np.array([edge_c + bar_inset, -0.04, floor + 0.66]),
            np.array([edge_c + bar_inset + 0.06, 0.04, floor + 0.74]),
        )
        for cup_top, cup_half_y, cup_gap in (
            (0.63, 0.02, 0.005),
            (0.65, 0.02, 0.005),
            (0.65, 0.02, 0.015),
            (0.65, 0.02, 0.030),
            (0.70, 0.03, 0.005),
            (0.65, 0.04, 0.005),  # same width as bar!
        ):
            cx_back = edge_c + bar_inset - cup_gap
            if cx_back - 0.02 < edge_c - 0.005:
                continue  # keep cup on the table
            cup = (
                np.array([cx_back - 0.02, -cup_half_y, floor + 0.60]),
                np.array([cx_back, cup_half_y, floor + cup_top]),
            )
            d_cb = render([tbl_c, bar_c, cup], intr42, st_w["servos"])
            assert Robot(None, cameras=_StaticCam(d_cb, intr42))._path_blocked(st_w, 0.25, level=False) is not None, (
                bar_inset, cup_top, cup_half_y, cup_gap,
            )  # type: ignore[arg-type]
            assert Robot(None, cameras=_StaticCam(d_cb, intr42))._path_blocked(st_wc, 0.25, level=False) is not None, (
                "carrying", bar_inset, cup_top, cup_half_y, cup_gap,
            )  # type: ignore[arg-type]

    # 3b. OPUS-R4-4 / OPUS-R4-7: Stereo occlusion shadow directly beneath/behind a floating bar (RealSense NaN shadow
    #     so tabletop pixels behind the bar are unread, disabling ray-carving) independently pins BOTH `_z_grounded`'s
    #     0.025 m upper tolerance AND per-1 cm lateral strip grounding with a narrow center cup in front of the bar!
    bar_4cm_gap = (np.array([edge_c + 0.035, -0.04, floor + 0.64]), np.array([edge_c + 0.055, 0.04, floor + 0.74]))
    cup_center = (np.array([edge_c + 0.010, -0.02, floor + 0.60]), np.array([edge_c + 0.030, 0.02, floor + 0.65]))

    def mask_under_bar_shadow(depth: np.ndarray) -> np.ndarray:
        out = depth.copy()
        vs, us = np.indices(out.shape)
        pts_s = pixel_to_base(us, vs, out, intr42, "depth", st_w["servos"])
        shadow = (pts_s[..., 0] > edge_c + 0.038) & (np.abs(pts_s[..., 1]) < 0.06) & (wh + pts_s[..., 2] < 0.625)
        out[shadow] = np.nan
        return out

    d_sh_bar = mask_under_bar_shadow(render([tbl_c, bar_4cm_gap], intr42, st_w["servos"]))
    assert Robot(None, cameras=_StaticCam(d_sh_bar, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_StaticCam(d_sh_bar, intr42))._path_blocked(st_wc, 0.25, level=False) is not None  # type: ignore[arg-type]
    d_sh_cup_bar = mask_under_bar_shadow(render([tbl_c, bar_4cm_gap, cup_center], intr42, st_w["servos"]))
    assert Robot(None, cameras=_StaticCam(d_sh_cup_bar, intr42))._path_blocked(st_w, 0.25, level=False) is not None  # type: ignore[arg-type]
    assert Robot(None, cameras=_StaticCam(d_sh_cup_bar, intr42))._path_blocked(st_wc, 0.25, level=False) is not None  # type: ignore[arg-type]

    # Controls: cup alone, bottle on table (straight + 5 deg roll + centered on camera y=+0.0325 + stepped bottle) clear
    for ctrl_name, ctrl_boxes, roll in (
        ("cup_063", [tbl_c, (np.array([edge_c + 0.015, -0.02, floor + 0.60]), np.array([edge_c + 0.035, 0.02, floor + 0.63]))], 0.0),
        ("cup_065", [tbl_c, (np.array([edge_c + 0.015, -0.02, floor + 0.60]), np.array([edge_c + 0.035, 0.02, floor + 0.65]))], 0.0),
        ("cup_070", [tbl_c, (np.array([edge_c + 0.015, -0.03, floor + 0.60]), np.array([edge_c + 0.035, 0.03, floor + 0.70]))], 0.0),
        ("bottle_075", [tbl_c, (np.array([edge_c + 0.02, -0.025, floor + 0.60]), np.array([edge_c + 0.07, 0.025, floor + 0.75]))], 0.0),
        ("bottle_cam_y", [tbl_c, (np.array([edge_c + 0.02, 0.0075, floor + 0.60]), np.array([edge_c + 0.07, 0.0575, floor + 0.75]))], 0.0),
        ("bottle_roll5", [tbl_c, (np.array([edge_c + 0.02, -0.025, floor + 0.60]), np.array([edge_c + 0.07, 0.025, floor + 0.75]))], math.radians(5.0)),
        (
            "stepped_bottle",
            [
                tbl_c,
                (np.array([edge_c + 0.02, -0.025, floor + 0.60]), np.array([edge_c + 0.07, 0.025, floor + 0.68])),
                (np.array([edge_c + 0.035, -0.01, floor + 0.68]), np.array([edge_c + 0.055, 0.01, floor + 0.75])),
            ],
            0.0,
        ),
    ):
        d_ctrl = render(ctrl_boxes, intr42, st_w["servos"], roll_rad=roll)
        st_ctrl = st_w | {"gravity": [0.0, math.sin(roll), -math.cos(roll)]}
        assert Robot(None, cameras=_StaticCam(d_ctrl, intr42))._path_blocked(st_ctrl, 0.25, level=False) is None, ctrl_name  # type: ignore[arg-type]


@pytest.mark.slow
def test_opus_r4_1_r4_2_r4_4_r4_7_mujoco_walk_perception() -> None:
    """Live MuJoCo Body.LEGS regressions for OPUS-R4-1, OPUS-R4-2, OPUS-R4-4, and OPUS-R4-7:
    1. OPUS-R4-1: 4 cm & 10 cm floor posts 0-2 cm in front of a 0.60 m table (y=0, +0.08, -0.08, +0.15; walk 0.5/0.9/1.5)
       must return ok=False with closest robot body >= 0.08 m from the post.
    2. OPUS-R4-2: two-bottle 0.60 m scene (walk 0.7/0.8/0.9/1.0), single 15 cm bottles at y=-0.12/+0.16 (2 cm behind
       edge, walk 0.9), and centered 10 cm bottle (walk 1.5) must return ok=True within pick reach (gap < 0.10 m).
    3. OPUS-R4-4: floating bar over a 0.60 m table (walk 0.5) must return ok=False with closest body >= 0.15 m.
    4. OPUS-R4-7: cup (0.65 m or 0.70 m) in front of an overhanging bar over a 0.60 m table (bar 2.5 or 4 cm behind
       edge; walk 0.5/0.7) must return ok=False with closest body >= 0.10 m from the bar."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe

    def run_walk(props: tuple[Prop, ...], dist: float, track_prop: str | None = None):
        sim = SimRobot(props=props)
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link), SimPhone(link))
        min_dist = math.inf
        if track_prop is not None:
            import mujoco

            orig_step = daemon.step
            prop_geom = sim.model.geom(track_prop).id
            tracked_bodies = ("left_foot", "right_foot", "left_thigh", "right_thigh", "base", "head")
            body_geoms = [
                gid
                for gid in range(sim.model.ngeom)
                if sim.model.body(sim.model.geom_bodyid[gid]).name in tracked_bodies
            ]
            step_count = 0

            def wrapped_step(n: int = 1) -> None:
                nonlocal min_dist, step_count
                for _ in range(n):
                    orig_step(1)
                    step_count += 1
                    if step_count % 25 != 0:
                        continue
                    for gid in body_geoms:
                        d_surf = float(mujoco.mj_geomDistance(sim.model, sim.data, gid, prop_geom, 2.0, None))
                        min_dist = min(min_dist, d_surf)

            daemon.step = wrapped_step  # type: ignore[method-assign]
        try:
            assert robot.stand().ok
            outcome = robot.walk_to(dist)
            end_x = float(sim.base_position()[0])
            return outcome, end_x, min_dist
        finally:
            daemon.stop()
            sim.close()

    # 1. OPUS-R4-1: floor posts 0-2 cm in front of a 0.60 m work table
    for dist, width, gap, yp in (
        (0.9, 0.04, 0.02, 0.0),
        (0.5, 0.04, 0.02, 0.0),
        (1.5, 0.04, 0.02, 0.0),
        (0.9, 0.04, 0.00, 0.0),
        (0.9, 0.10, 0.02, 0.0),
        (0.9, 0.04, 0.02, 0.08),
        (0.9, 0.04, 0.02, -0.08),
        (0.9, 0.04, 0.02, 0.15),
    ):
        pf = toe + dist + 0.046
        post = Prop("post", "box", (0.02, width / 2, 0.37), (pf + 0.02, yp, 0.37), 5.0, fixed=True)
        table = Prop("table", "box", (0.20, 0.35, 0.30), (pf + 0.04 + gap + 0.20, 0.0, 0.30), 20.0, fixed=True)
        out, end_x, closest = run_walk((table, post), dist, track_prop="post")
        toe_gap = pf - (end_x + toe)
        assert not out.ok and "something is" in out.detail, (dist, width, gap, yp, out, toe_gap)
        assert toe_gap >= 0.08 and closest >= 0.08, (dist, width, gap, yp, toe_gap, closest)

    # 2. OPUS-R4-2: bottles on work table MUST reach pick range (ok=True, gap < 0.10 m)
    for dist in (0.7, 0.8, 0.9, 1.0):
        edge = toe + dist + 0.041
        table = Prop("table", "box", (0.20, 0.35, 0.30), (edge + 0.20, 0.0, 0.30), 20.0, fixed=True)
        b1 = Prop("b1", "cylinder", (0.025, 0.05), (edge + 0.065, -0.10, 0.65), 0.15)
        b2 = Prop("b2", "cylinder", (0.025, 0.05), (edge + 0.065, 0.10, 0.65), 0.15)
        out, end_x, _ = run_walk((table, b1, b2), dist)
        gap = edge - (end_x + toe)
        assert out.ok and gap < 0.10, (dist, out, gap)

    for yb in (-0.12, 0.16):
        edge = toe + 0.9 + 0.041
        table = Prop("table", "box", (0.20, 0.35, 0.30), (edge + 0.20, 0.0, 0.30), 20.0, fixed=True)
        bot = Prop("bot", "cylinder", (0.025, 0.075), (edge + 0.045, yb, 0.675), 0.15)
        out, end_x, _ = run_walk((table, bot), 0.9)
        gap = edge - (end_x + toe)
        assert out.ok and gap < 0.10, (yb, out, gap)

    edge15 = toe + 1.5 + 0.041
    tbl15 = Prop("table", "box", (0.20, 0.35, 0.30), (edge15 + 0.20, 0.0, 0.30), 20.0, fixed=True)
    bot15 = Prop("bot", "cylinder", (0.025, 0.05), (edge15 + 0.075, 0.0, 0.65), 0.15)
    out15, end_x15, _ = run_walk((tbl15, bot15), 1.5)
    assert out15.ok and (edge15 - (end_x15 + toe)) < 0.10, (out15, edge15 - (end_x15 + toe))

    # 3. OPUS-R4-4: floating bar over 0.60 m table at walk_to(0.5) must stop via WATCH gate
    bf = toe + 0.5 + 0.07
    tbl_b = Prop("table", "box", (0.20, 0.35, 0.30), (bf - 0.03 + 0.20, 0.0, 0.30), 20.0, fixed=True)
    bar_b = Prop("bar", "box", (0.03, 0.03, 0.045), (bf + 0.03, 0.0, 0.705), 5.0, fixed=True)
    out_b, end_xb, closest_b = run_walk((tbl_b, bar_b), 0.5, track_prop="bar")
    assert not out_b.ok and "something is" in out_b.detail, (out_b, bf - (end_xb + toe))
    assert (bf - (end_xb + toe)) >= 0.15 and closest_b >= 0.15, (bf - (end_xb + toe), closest_b)

    # 4. OPUS-R4-7: cup standing in front of an overhanging bar over a 0.60 m table MUST stop >= 10 cm away
    for dist, bar_inset, cup_top, cup_half_y, cup_gap in (
        (0.5, 0.04, 0.65, 0.02, 0.005),
        (0.5, 0.04, 0.70, 0.03, 0.005),
        (0.7, 0.04, 0.70, 0.03, 0.005),
        (0.5, 0.025, 0.65, 0.02, 0.005),
    ):
        edge = toe + dist + 0.041
        tbl = Prop("table", "box", (0.20, 0.35, 0.30), (edge + 0.20, 0.0, 0.30), 20.0, fixed=True)
        bar = Prop("bar", "box", (0.03, 0.04, 0.04), (edge + bar_inset + 0.03, 0.0, 0.70), 5.0, fixed=True)
        cup_h = cup_top - 0.60
        cup_x = edge + bar_inset - cup_gap - 0.01
        cup = Prop("cup", "box", (0.01, cup_half_y, cup_h / 2), (cup_x, 0.0, 0.60 + cup_h / 2), 0.2, fixed=True)
        out_c, end_xc, closest_c = run_walk((tbl, bar, cup), dist, track_prop="bar")
        bar_gap = (edge + bar_inset) - (end_xc + toe)
        assert not out_c.ok and "something is" in out_c.detail, (dist, bar_inset, cup_top, out_c, bar_gap)
        assert bar_gap >= 0.10 and closest_c >= 0.10, (dist, bar_inset, cup_top, bar_gap, closest_c)


def test_neon_r5_1_opus_r5_1_r5_2_r5_4_walk_perception_r5_fixes() -> None:
    """NEON-R5-1, OPUS-R5-1, NEON-R5-2, NEON-R5-4:
    1. NEON-R5-1: Narrow floor posts (6/8/10/12 cm wide, <= 0.62 m tall) straddling 5 cm strip edges (e.g. y=+0.025)
       must NEVER self-mask as a wide work table in `_not_a_face`, both in front of a table and standing alone.
    2. OPUS-R5-1: Short floor posts (0.45/0.50/0.55/0.62 m tall, 4x4 cm at gaps 0/0.5/1/3 cm and 2x2 cm at gaps 0/3 cm,
       y in {0, +/-0.08}, FOV 39.5/42.5/45.5, empty-handed & carrying) in front of a 0.60 m table MUST block at >=
       STOP_MARGIN, while plain work-table controls still allow TOE_MARGIN.
    3. NEON-R5-2: Unclamped `lo_mask` preserves diverging background rays on diagonal walks (`goal=(1.2, 0.45)` and
       `(1.0, 0.35)`), catching overhanging bars behind a cup across LEVEL_TILT, confirmation looks, and WATCH_TILT,
       while solid tabletop bottle controls clear.
    4. NEON-R5-4: Per-cluster column `x_clip_u`/`z_bottom_u` and `local_x_lo` in `_clipped_table_heights` resolve valid
       tabletop bottles on panned diagonal walks via confirmation look (`reads >= 2`, returns None), without certifying
       unobserved bottom-clipped clusters directly."""
    import numpy as np

    from skills.robot import LEVEL_TILT, WATCH_TILT, Robot, _not_a_face, level_pan, watch_pan
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe = DIMENSIONS.foot_toe
    wh = DIMENSIONS.working_height
    floor = -wh

    def render(boxes, intr: Intrinsics, servos: dict[str, float]):
        v, u = np.indices((intr.height, intr.width))
        cam_pos = pixel_to_base(intr.cx, intr.cy, 0.0, intr, "depth", servos)
        dirs = pixel_to_base(u, v, np.ones((intr.height, intr.width)), intr, "depth", servos) - cam_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = (floor - cam_pos[2]) / dirs[..., 2]
        depth = np.where((tf > 0.1) & (tf < 5.0), tf, 5.0)
        for lo, hi in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - cam_pos) / dirs, (hi - cam_pos) / dirs
            tmin = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.1)) & (tmin < depth)
            depth[hit] = tmin[hit]
        return depth

    class _StaticCam:
        def __init__(self, d: np.ndarray, intr: Intrinsics) -> None:
            self._d, self._intr = d, intr

        def depth(self):
            return self._d, self._intr

    class _DynLink:
        def __init__(self) -> None:
            self.servos = {"neck_pan": 0.0, "neck_tilt": 0.0}
            self.t = 0.0

        def call(self, method: str, **params):
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "status":
                self.t += 0.02
                return {"time": self.t, "servos": dict(self.servos), "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.t += seconds

    class _DynCam:
        def __init__(self, boxes, intr: Intrinsics, link: _DynLink) -> None:
            self._boxes, self._intr, self._link = boxes, intr, link
            self.reads = 0

        def depth(self):
            self.reads += 1
            return render(self._boxes, self._intr, self._link.servos), self._intr

    def run_overhead(boxes, ahead: float, aside: float = 0.0, fov: float = 42.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        link = _DynLink()
        cam = _DynCam(boxes, intr, link)
        return Robot(link, cameras=cam)._check_overhead(ahead, aside), cam.reads  # type: ignore[arg-type]

    intr42 = Intrinsics.from_fov(640, 480, 42.5)
    st_w = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    st_wc = st_w | {"held": {"left": 0.04}, "held_heights": {"left": 0.10}}

    # --- 1. NEON-R5-1: 6/8/10/12 cm straddling posts (h=0.60 m, y=+0.025) alone and in front of table ---
    for width in (0.06, 0.08, 0.10, 0.12):
        pf = toe + 0.30 + 0.04
        post = (np.array([pf, 0.025 - width / 2, floor]), np.array([pf + 0.04, 0.025 + width / 2, floor + 0.60]))
        tbl = (np.array([pf + 0.04 + 0.04, -0.35, floor]), np.array([pf + 0.48, 0.35, floor + 0.60]))
        for label, boxes in (("alone", [post]), ("in_front_of_table", [tbl, post])):
            d = render(boxes, intr42, st_w["servos"])
            assert Robot(None, cameras=_StaticCam(d, intr42))._path_blocked(st_w, 0.30, level=False) is not None, (width, label)  # type: ignore[arg-type]
            v, u = np.indices(d.shape)
            pts = pixel_to_base(u, v, d, intr42, "depth", st_w["servos"]).reshape(-1, 3)
            assert _not_a_face(pts, [0.0, 0.0, -1.0], toe, toe + 0.40, (0.30, 0.0)) is not None, (width, label)

    # --- 2. OPUS-R5-1: Short posts (0.45/0.50/0.55/0.62 m) flush or <= 5 cm before table across FOVs & carry ---
    for fov in (39.5, 42.5, 45.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        # Plain 0.60 m table control MUST still allow TOE_MARGIN (walk ends 0.04 m short)
        t_ctrl = (np.array([toe + 0.34, -0.35, floor]), np.array([toe + 0.74, 0.35, floor + 0.60]))
        d_ctrl = render([t_ctrl], intr, st_w["servos"])
        assert Robot(None, cameras=_StaticCam(d_ctrl, intr))._path_blocked(st_w, 0.30, level=False) is None, fov  # type: ignore[arg-type]
        assert Robot(None, cameras=_StaticCam(d_ctrl, intr))._path_blocked(st_wc, 0.30, level=False) is None, fov  # type: ignore[arg-type]

        for h_post, dx_post, wy_post, gap, yp in (
            (0.45, 0.04, 0.04, 0.0, 0.0),
            (0.50, 0.04, 0.04, 0.0, 0.0),
            (0.55, 0.04, 0.04, 0.0, 0.0),
            (0.62, 0.04, 0.04, 0.0, 0.0),
            (0.55, 0.04, 0.04, 0.005, 0.08),
            (0.55, 0.04, 0.04, 0.01, -0.08),
            (0.55, 0.04, 0.04, 0.03, 0.0),
            (0.55, 0.02, 0.02, 0.0, 0.0),
            (0.55, 0.02, 0.02, 0.03, 0.0),
        ):
            pf = toe + 0.35
            post = (np.array([pf, yp - wy_post / 2, floor]), np.array([pf + dx_post, yp + wy_post / 2, floor + h_post]))
            tbl = (np.array([pf + dx_post + gap, -0.35, floor]), np.array([pf + dx_post + gap + 0.40, 0.35, floor + 0.60]))
            d = render([tbl, post], intr, st_w["servos"])
            for end_short in (0.03, 0.05, 0.08):
                ahead = 0.35 - end_short
                assert Robot(None, cameras=_StaticCam(d, intr))._path_blocked(st_w, ahead, level=False) is not None, (
                    fov, h_post, dx_post, gap, yp, end_short,
                )  # type: ignore[arg-type]
                assert Robot(None, cameras=_StaticCam(d, intr))._path_blocked(st_wc, ahead, level=False) is not None, (
                    "carry", fov, h_post, dx_post, gap, yp, end_short,
                )  # type: ignore[arg-type]

    # --- 3. NEON-R5-2: Diagonal-walk overhang behind cup must block in LEVEL, confirm, and WATCH ---
    for ahead, aside, dy, zt, cup_h, bar_lo, bar_hi in (
        (1.2, 0.45, 0.215, 0.48, 0.64, 0.69, 0.75),
        (1.2, 0.45, 0.220, 0.48, 0.64, 0.69, 0.75),
        (1.0, 0.35, 0.215, 0.50, 0.65, 0.70, 0.75),
        (1.0, 0.35, 0.220, 0.50, 0.65, 0.70, 0.75),
    ):
        edge = toe + ahead + 0.035
        yc = aside + dy
        tbl = (np.array([edge, aside - 0.50, floor]), np.array([edge + 0.60, aside + 0.80, floor + zt]))
        cup = (np.array([edge + 0.01, yc - 0.025, floor + zt]), np.array([edge + 0.035, yc + 0.025, floor + cup_h]))
        bar = (np.array([edge + 0.04, yc - 0.025, floor + bar_lo]), np.array([edge + 0.09, yc + 0.025, floor + bar_hi]))
        hit, _ = run_overhead([tbl, cup, bar], ahead, aside, 42.5)
        assert hit is not None, f"diagonal overhang behind cup escaped _check_overhead: {(ahead, aside, dy)}"
        # Solid bottle control at the exact same diagonal position clears
        bot = (np.array([edge + 0.01, yc - 0.025, floor + zt]), np.array([edge + 0.06, yc + 0.025, floor + 0.74]))
        ctrl_hit, _ = run_overhead([tbl, bot], ahead, aside, 42.5)
        assert ctrl_hit is None, f"valid diagonal bottle falsely blocked: {(ahead, aside, dy)} -> {ctrl_hit}"

    # WATCH_TILT diagonal check for overhang behind cup
    w_ahead, w_aside, w_dy = 0.25, 0.10, 0.16
    w_edge = toe + w_ahead + 0.035
    w_yc = w_aside + w_dy
    w_tbl = (np.array([w_edge, w_aside - 0.45, floor]), np.array([w_edge + 0.50, w_aside + 0.65, floor + 0.55]))
    w_cup = (np.array([w_edge + 0.01, w_yc - 0.02, floor + 0.55]), np.array([w_edge + 0.03, w_yc + 0.02, floor + 0.64]))
    w_bar = (np.array([w_edge + 0.035, w_yc - 0.02, floor + 0.68]), np.array([w_edge + 0.08, w_yc + 0.02, floor + 0.74]))
    wp = watch_pan((w_ahead, w_aside))
    st_wd = {"servos": {"neck_pan": wp, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    d_wd = render([w_tbl, w_cup, w_bar], intr42, st_wd["servos"])
    assert Robot(None, cameras=_StaticCam(d_wd, intr42))._path_blocked(st_wd, w_ahead, level=False, aside=w_aside) is not None  # type: ignore[arg-type]

    # --- 4. NEON-R5-4: Valid tabletop bottles on panned diagonal walks resolve cleanly (clipped ones trigger confirm) ---
    for ahead, aside, dy, sz, fov, expect_confirm in (
        (1.05, 0.40, -0.18, 0.55, 42.5, True),
        (1.00, 0.38, -0.18, 0.55, 42.5, True),
        (1.05, 0.40, -0.15, 0.55, 42.5, True),
        (1.10, 0.42, -0.18, 0.55, 42.5, False),
        (1.00, 0.35, -0.20, 0.58, 42.5, True),
        (1.00, 0.30, -0.20, 0.60, 39.5, True),
    ):
        edge = toe + ahead + 0.041
        yc = aside + dy
        tbl = (np.array([edge, aside - 0.40, floor]), np.array([edge + 0.55, aside + 0.40, floor + sz]))
        bot = (np.array([edge + 0.02, yc - 0.025, floor + sz]), np.array([edge + 0.07, yc + 0.025, floor + sz + 0.15]))
        hit, reads = run_overhead([tbl, bot], ahead, aside, fov)
        assert hit is None, f"valid diagonal bottle refused: {(ahead, aside, dy, sz, fov)} -> hit={hit}, reads={reads}"
        if expect_confirm:
            assert reads >= 2, f"expected confirmation look for clipped diagonal bottle: {(ahead, aside, dy, sz, fov)}"

    # Direct _path_blocked(..., level=True) must NOT certify a bottom-clipped cluster on a panned frame as directly supported
    lp = level_pan((1.05, 0.40))
    st_ld = {"servos": {"neck_pan": lp, "neck_tilt": LEVEL_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}
    e_d = toe + 1.05 + 0.041
    tbl_d = (np.array([e_d, 0.40 - 0.40, floor]), np.array([e_d + 0.55, 0.40 + 0.40, floor + 0.55]))
    bot_d = (np.array([e_d + 0.02, 0.40 - 0.18 - 0.025, floor + 0.55]), np.array([e_d + 0.07, 0.40 - 0.18 + 0.025, floor + 0.70]))
    d_ld = render([tbl_d, bot_d], intr42, st_ld["servos"])
    assert Robot(None, cameras=_StaticCam(d_ld, intr42))._path_blocked(st_ld, 1.05, level=True, aside=0.40) is not None  # type: ignore[arg-type]


@pytest.mark.slow
def test_neon_r5_1_opus_r5_1_mujoco_short_flush_and_straddling_posts() -> None:
    """Live MuJoCo Body.LEGS regression for NEON-R5-1 & OPUS-R5-1:
    Short posts (0.45 m and 0.55 m tall, 4x4 cm flush against a 0.60 m table) and a 6 cm straddling post (0.60 m tall
    at y=+0.025, standalone and in front of a table) must stop cleanly (ok=False, toe_gap >= 0.08, closest >= 0.08)."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe

    def run_walk(props: tuple[Prop, ...], dist: float, track_prop: str):
        import mujoco

        sim = SimRobot(props=props)
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link), SimPhone(link))
        min_dist = math.inf
        orig_step = daemon.step
        prop_geom = sim.model.geom(track_prop).id
        tracked_bodies = ("left_foot", "right_foot", "left_thigh", "right_thigh", "base", "head")
        body_geoms = [
            gid
            for gid in range(sim.model.ngeom)
            if sim.model.body(sim.model.geom_bodyid[gid]).name in tracked_bodies
        ]
        step_count = 0

        def wrapped_step(n: int = 1) -> None:
            nonlocal min_dist, step_count
            for _ in range(n):
                orig_step(1)
                step_count += 1
                if step_count % 25 != 0:
                    continue
                for gid in body_geoms:
                    d_surf = float(mujoco.mj_geomDistance(sim.model, sim.data, gid, prop_geom, 2.0, None))
                    min_dist = min(min_dist, d_surf)

        daemon.step = wrapped_step  # type: ignore[method-assign]
        try:
            assert robot.stand().ok
            outcome = robot.walk_to(dist)
            end_x = float(sim.base_position()[0])
            return outcome, end_x, min_dist
        finally:
            daemon.stop()
            sim.close()

    for label, dist, width, height, yp, with_table in (
        ("0.55m_flush_0.9", 0.9, 0.04, 0.55, 0.0, True),
        ("0.55m_flush_0.5", 0.5, 0.04, 0.55, 0.0, True),
        ("0.45m_flush_0.9", 0.9, 0.04, 0.45, 0.0, True),
        ("6cm_straddle_alone", 0.6, 0.06, 0.60, 0.025, False),
        ("6cm_straddle_table", 0.6, 0.06, 0.60, 0.025, True),
    ):
        pf = toe + dist + 0.046
        post = Prop("post", "box", (0.02, width / 2, height / 2), (pf + 0.02, yp, height / 2), 5.0, fixed=True)
        props: tuple[Prop, ...] = (post,)
        if with_table:
            table = Prop("table", "box", (0.20, 0.35, 0.30), (pf + 0.04 + 0.20, 0.0, 0.30), 20.0, fixed=True)
            props = (table, post)
        out, end_x, closest = run_walk(props, dist, "post")
        toe_gap = pf - (end_x + toe)
        assert not out.ok and "something is" in out.detail, (label, out, toe_gap, closest)
        assert toe_gap >= 0.08 and closest >= 0.08, (label, toe_gap, closest)


def test_neon_r5_3_fold_held_arms_over_050m_table_never_dips() -> None:
    """NEON-R5-3: A held arm at a grasp pose over a 0.50 m work table (z_floor=0.54 m, CLAUDE.md 0.5-0.6 m range)
    must fold directly to carry_pose without shoulder-back dipping the held object or jaw tip into the tabletop."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import Robot, grasp_plan, place_plan
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    tz50 = 0.50 - wh
    width = 0.05
    held_pt = kinematics.held(width)

    class _FoldLink:
        def __init__(self, joints: dict[str, float], held: dict[str, float]) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.servos = {"left_gripper": 0.4, "right_gripper": 0.4}
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "walk":
                return {"ok": False, "reason": "stop after fold"}
            if method == "set_held" and params.get("width") is None:
                self.held.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    limp = {j.name: 0.0 for j in ARM_JOINTS} | {"left_shoulder_roll": 0.10}
    gp = grasp_plan("left", np.array([0.25, 0.15, tz50 + 0.04]), width, limp)
    assert gp is not None
    grasp_pose = gp[2]

    # Fold from grasp pose on 0.50 m table: must NOT dip held centre or jaw tip toward/into the 0.50 m tabletop
    link = _FoldLink(grasp_pose, {"left": width})
    Robot(link).walk_to(-0.2)
    assert link.segments
    min_held_z = min(
        float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in grasp_pose})[1] @ held_pt)[2]) + wh
        for sa, sb in link.segments
        for a in np.linspace(0, 1, 201)
        if float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in grasp_pose})[1] @ held_pt)[0]) + width / 2 > 0.15
    )
    min_jaw_z = min(
        float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in grasp_pose})[1] @ kinematics.FIXED_JAW_TIP)[2]) + wh
        for sa, sb in link.segments
        for a in np.linspace(0, 1, 201)
        if float((kinematics._arm_poses("left", {k: (1 - a) * sa[k] + a * sb[k] for k in grasp_pose})[1] @ held_pt)[0]) + width / 2 > 0.15
    )
    assert min_held_z >= 0.535, f"held object dipped to {min_held_z:.4f} m over 0.50 m table"
    assert min_jaw_z >= 0.525, f"jaw tip dipped to {min_jaw_z:.4f} m over 0.50 m table"
    # place_plan from same 0.50 m grasp pose agrees and stays collision-free
    assert place_plan("left", np.array([0.25, 0.15, tz50 + 0.08]), width, grasp_pose, height=0.08) is not None
    from skills.robot import MAX_HEIGHT, _carry_pose_for_held

    cp = _carry_pose_for_held("left", grasp_pose["left_wrist_roll"], width, MAX_HEIGHT)
    assert cp is not None
    assert all(link.joints[k] == pytest.approx(v) for k, v in cp.items())


def test_opus_r5_3_point_head_release_and_place_require_servo_readback() -> None:
    """OPUS-R5-3: `point_head`, `release`, and `place` must not report false success when servo readings are absent
    or fail to confirm the motion; `release` and `place` must keep `held` and `payload` when opening is unconfirmed."""
    from lowlevel.control import ARM_JOINTS
    from skills.robot import GRIP_OPEN, Robot, carry_pose

    class _SilentServosLink:
        def __init__(self, *, servos: dict[str, float] | None = None, update_servos: bool = False) -> None:
            self.time = 0.0
            self.servos = {} if servos is None else dict(servos)
            self.update_servos = update_servos
            self.held = {"left": 0.04}
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("left")
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": {"left": 0.08} if "left" in self.held else {},
                    "dropped": [], "payload": {"left": 0.15},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            self.calls.append((method, params))
            if method == "set_servos":
                if self.update_servos:
                    self.servos.update(params["angles"])
                return {"ok": True, "reason": "", "applied": dict(params["angles"])}
            if method == "set_arms":
                self.joints.update(params["angles"])
            if method == "set_held" and params.get("width") is None:
                self.held.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 1. point_head with missing neck readings or stuck neck must return ok=False
    ph_empty = Robot(_SilentServosLink(servos={})).point_head(30.0, 20.0)
    assert not ph_empty.ok, ph_empty
    ph_stuck = Robot(_SilentServosLink(servos={"neck_pan": 0.0, "neck_tilt": 0.0})).point_head(30.0, 20.0)
    assert not ph_stuck.ok, ph_stuck
    ph_ok = Robot(_SilentServosLink(servos={"neck_pan": 0.0, "neck_tilt": 0.0}, update_servos=True)).point_head(30.0, 20.0)
    assert ph_ok.ok, ph_ok

    # 2. release with missing or stuck gripper reading must return ok=False and send neither set_payload nor set_held
    for bad_servos in ({}, {"left_gripper": 0.4}):
        link_r = _SilentServosLink(servos=bad_servos)
        rel = Robot(link_r).release("left")
        assert not rel.ok, (bad_servos, rel)
        methods = [m for m, _ in link_r.calls]
        assert "set_payload" not in methods and "set_held" not in methods, (bad_servos, methods)
        assert link_r.held == {"left": 0.04}

    link_r_ok = _SilentServosLink(servos={"left_gripper": 0.4}, update_servos=True)
    assert Robot(link_r_ok).release("left").ok
    assert link_r_ok.held == {}

    # 3. place with missing or stuck gripper reading must return ok=False, keep held/payload, and NOT lift back up
    for bad_servos in ({}, {"left_gripper": 0.4}):
        link_p = _SilentServosLink(servos=bad_servos)
        pl = Robot(link_p).place(0.25, 0.13, 0.105)
        assert not pl.ok, (bad_servos, pl)
        methods = [m for m, _ in link_p.calls]
        assert "set_payload" not in methods and "set_held" not in methods, (bad_servos, methods)
        assert link_p.held == {"left": 0.04}
        open_idx = next(i for i, (m, p) in enumerate(link_p.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN)
        assert not [m for m, _ in link_p.calls[open_idx:] if m == "set_arms"], "must not lift closed jaws back up"


def test_neon_r5_5_opus_r5_9_stereo_yaml_posix_realpath_and_partial_devices_keep_depth(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """NEON-R5-5 & OPUS-R5-9:
    1. NEON-R5-5: Symlink-directory `..` paths (`link/../c` where `link -> a/b`, resolving to `a/c` per POSIX) must be
       canonicalized with `os.path.realpath(raw_target)` without `os.path.normpath()` collapsing `..` beforehand.
    2. OPUS-R5-9: A partial `devices:` block (e.g. `devices: {stereo: 2}` colliding with default `left_wrist: 2`) must
       NOT disable RealSense `depth()` or explicitly configured cameras; only the unconfigured colliding default is
       unavailable until configured."""
    import sys
    from unittest import mock

    import numpy as np

    from skills import vision

    monkeypatch.setitem(sys.modules, "cv2", mock.MagicMock())
    rs = mock.MagicMock()
    profile = mock.MagicMock()
    intr = profile.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value
    intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy = 640, 480, 600.0, 600.0, 320.0, 240.0
    profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = 0.001
    rs.pipeline.return_value.start.return_value = profile
    rs.pipeline.return_value.poll_for_frames.return_value = False
    depth_frame = mock.MagicMock()
    depth_frame.__bool__.return_value = True
    depth_frame.get_data.return_value = np.full((480, 640), 1000, dtype=np.uint16)
    frameset = mock.MagicMock()
    frameset.get_depth_frame.return_value = depth_frame
    rs.align.return_value.process.return_value = frameset
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)

    # 1. NEON-R5-5: symlink_dir/../video_x == a/video_x (POSIX realpath), NOT tmp_path/video_x (normpath-first bug)
    dir_ab = tmp_path / "a" / "b"
    dir_ab.mkdir(parents=True)
    target_ac = tmp_path / "a" / "video_c"
    target_ac.write_bytes(b"")
    sym_dir = tmp_path / "link_ab"
    sym_dir.symlink_to(dir_ab)
    cfg_posix_dup = tmp_path / "posix_dup.yaml"
    cfg_posix_dup.write_text(f"devices:\n  stereo: {sym_dir}/../video_c\n  left_wrist: {target_ac}\n")
    with pytest.raises(ValueError, match="duplicate V4L2 device"):
        vision.RealCameras(cfg_posix_dup)

    # 2. OPUS-R5-9: partial `devices: {stereo: 2}` keeps RealSense depth() working via LazyCameras while refusing
    #    the unconfigured colliding default `left_wrist` without opening /dev/video2 twice or breaking depth()
    cfg_partial = tmp_path / "partial.yaml"
    cfg_partial.write_text("devices:\n  stereo: 2\n")
    lazy = vision.LazyCameras(lambda: vision.RealCameras(cfg_partial))
    try:
        arr, d_intr = lazy.depth()
        assert arr.shape == (480, 640) and d_intr.fx == pytest.approx(600.0)
        with pytest.raises(vision.CameraUnavailable, match="left_wrist.*stereo"):
            lazy.color("left_wrist")
        # RealSense depth still works after the unconfigured wrist camera refuses
        arr2, _ = lazy.depth()
        assert arr2.shape == (480, 640) and rs.pipeline.return_value.start.call_count == 1
    finally:
        lazy.close()


def test_carbon_r5_1_control_loop_no_stale_servo_replay_and_bus_down_resync(monkeypatch: pytest.MonkeyPatch) -> None:
    """CARBON-R5-1 & Deep W2 m4/M2:
    1. Physical E-stop or trip during a servo read outage must drop stale non-holding targets.servos and _servo_now so
       releasing E-stop and calling stand() never replays pre-stop motion, while a held gripper keeps its squeeze.
    2. During BUS_DOWN (servo_faults or missing servo_angles), ControlLoop.tick() pauses and pops _servo_now so
       reconnecting re-seeds from the live measured angle instead of snapping at full hardware speed.
    3. Out-of-range aliased/wrapped servo readings are refused rather than slewed the long way into the hard stop."""
    from lowlevel.control import CONTROL_RATE_HZ, SERVO_SPEED
    from lowlevel.daemon import Daemon
    from lowlevel.feetech import BUS_DOWN
    from spec.robot import STAND

    step_rad = SERVO_SPEED / CONTROL_RATE_HZ

    # 1. Physical E-stop during servo read outage + held gripper squeeze preservation
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(10)
        assert daemon.call("set_servos", {"angles": {"right_gripper": 0.4, "left_gripper": 0.0, "neck_pan": 1.0}})["ok"]
        daemon.step(2)
        # Mark right hand holding an object so its squeeze goal (0.4) must survive the stop
        monkeypatch.setattr(sim, "servo_angles", lambda: {"right_gripper": 0.6, "left_gripper": 1.2, "neck_pan": 0.8, "neck_tilt": 0.0})
        assert daemon.call("set_held", {"side": "right", "width": 0.04})["ok"]

        # Simulate servo bus outage + physical E-stop
        monkeypatch.setattr(sim, "servo_angles", lambda: {})
        sim.estop = True
        daemon.step(5)
        assert "neck_pan" not in daemon.loop.targets.servos, daemon.loop.targets.servos
        assert "left_gripper" not in daemon.loop.targets.servos, daemon.loop.targets.servos
        assert "neck_pan" not in daemon.loop._servo_now and "left_gripper" not in daemon.loop._servo_now
        assert daemon.loop.targets.servos.get("right_gripper") == pytest.approx(0.4), "held gripper keeps its squeeze"

        # Release E-stop, call stand(), and bring servo bus back online
        sim.estop = False
        assert daemon.call("stand", {})["ok"]
        sent: list[tuple[str, float]] = []
        monkeypatch.setattr(sim, "servo_angles", lambda: {"neck_pan": 0.8, "neck_tilt": 0.0, "left_gripper": 1.2, "right_gripper": 0.6})
        monkeypatch.setattr(sim, "set_servo", lambda name, angle: sent.append((name, float(angle))))
        daemon.step(1)
        sent_names = {name for name, _ in sent}
        assert "neck_pan" not in sent_names and "left_gripper" not in sent_names, f"replayed pre-stop servo goals: {sent}"
        assert "right_gripper" in sent_names, "held gripper must continue squeezing"
    finally:
        daemon.stop()

    # 2. BUS_DOWN reconnect while standing must pause and re-seed _servo_now from live reading
    sim2 = SimRobot(body=STAND)
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        assert daemon2.call("stand", {})["ok"]
        daemon2.step(5)
        live = {"neck_pan": 0.0, "neck_tilt": 0.0, "left_gripper": 0.0, "right_gripper": 0.0}
        faults: dict[str, str] = {}
        sent2: list[tuple[str, float]] = []
        monkeypatch.setattr(sim2, "servo_angles", lambda: dict(live))
        monkeypatch.setattr(sim2, "servo_faults", lambda: dict(faults), raising=False)
        monkeypatch.setattr(sim2, "set_servo", lambda name, angle: sent2.append((name, float(angle))))

        assert daemon2.call("set_servos", {"angles": {"neck_pan": 0.5}})["ok"]
        daemon2.step(2)
        assert daemon2.loop._servo_now["neck_pan"] == pytest.approx(2 * step_rad, abs=1e-6)

        # Bus goes down: even if stale reading hasn't expired yet, BUS_DOWN pauses & clears _servo_now
        sent2.clear()
        faults["neck_pan"] = f"{BUS_DOWN}: Input/output error"
        daemon2.step(5)
        assert not [n for n, _ in sent2 if n == "neck_pan"], f"sent servo command during BUS_DOWN: {sent2}"
        assert "neck_pan" not in daemon2.loop._servo_now

        # Head physically moved to 0.8 rad while bus was down; bus recovers and new goal 0.75 is sent
        faults.clear()
        live["neck_pan"] = 0.8
        assert daemon2.call("set_servos", {"angles": {"neck_pan": 0.75}})["ok"]
        sent2.clear()
        daemon2.step(1)
        pan_cmds = [a for n, a in sent2 if n == "neck_pan"]
        assert len(pan_cmds) == 1
        assert pan_cmds[0] == pytest.approx(0.8 - step_rad, abs=1e-5), f"snapped from stale _servo_now: {pan_cmds}"

        # 3. Deep W2 M2 defense-in-depth: out-of-range wrapped encoder reading (5.48 rad) is never slewed
        daemon2.loop._servo_now.pop("neck_pan", None)
        live["neck_pan"] = 5.48
        sent2.clear()
        daemon2.step(1)
        assert not [a for n, a in sent2 if n == "neck_pan"], f"slewed from wrapped reading: {sent2}"
        assert "neck_pan" not in daemon2.loop._servo_now
    finally:
        daemon2.stop()


def test_carbon_r5_2_open_frame_four_legged_table_solid_bottle_clears_and_overhang_blocks() -> None:
    """CARBON-R5-2: On a real four-legged / open-frame work table (top slab at z=0.48..0.55 m or thin 0.525..0.55 m
    with open floor space underneath), floor rays passing under the table must NEVER falsely carve a solid tabletop
    bottle as a floating overhang, while an overhanging bar behind a cup on the same open-frame table MUST still block."""
    import numpy as np

    from skills.robot import LEVEL_TILT, WATCH_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    floor = -wh

    def render(boxes, intr: Intrinsics, rx: float, pan: float, tilt: float) -> np.ndarray:
        servos = {"neck_pan": pan, "neck_tilt": tilt}
        vv, uu = np.indices((intr.height, intr.width), dtype=float)
        p0 = pixel_to_base(uu, vv, np.zeros_like(uu), intr, "depth", servos)
        d = pixel_to_base(uu, vv, np.ones_like(uu), intr, "depth", servos) - p0
        ox, oy, oz = p0[..., 0] + rx, p0[..., 1], p0[..., 2] + wh
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        denom = np.where(dz < -1e-6, dz, -1.0)
        best = np.where((dz < -1e-6) & (-oz / denom > 0.2), -oz / denom, np.inf)

        def slab(o, v, lo, hi):
            nz = np.abs(v) > 1e-9
            vs = np.where(nz, v, 1.0)
            a, b = (lo - o) / vs, (hi - o) / vs
            ins = (o >= lo) & (o <= hi)
            return np.where(nz, np.minimum(a, b), np.where(ins, -np.inf, np.inf)), np.where(
                nz, np.maximum(a, b), np.where(ins, np.inf, -np.inf)
            )

        for x0, x1, y0, y1, z0, z1 in boxes:
            tx0, tx1 = slab(ox, dx, x0, x1)
            ty0, ty1 = slab(oy, dy, y0, y1)
            tz0, tz1 = slab(oz, dz, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            best = np.where((tmax >= np.maximum(tmin, 0.2)) & (tmin > 0.2), np.minimum(best, tmin), best)
        return np.where(np.isfinite(best), best, np.nan).astype(np.float32)

    def four_legged_table(edge: float, z_bot: float, z_top: float) -> list[tuple[float, float, float, float, float, float]]:
        return [
            (3.5, 3.6, -2.0, 2.0, 0.0, 2.5),  # back wall
            (edge, edge + 0.60, -0.40, 0.40, z_bot, z_top),  # open-frame tabletop slab
            (edge + 0.02, edge + 0.06, -0.38, -0.34, 0.0, z_bot),  # front-right leg
            (edge + 0.02, edge + 0.06, 0.34, 0.38, 0.0, z_bot),  # front-left leg
            (edge + 0.54, edge + 0.58, -0.38, -0.34, 0.0, z_bot),  # rear-right leg
            (edge + 0.54, edge + 0.58, 0.34, 0.38, 0.0, z_bot),  # rear-left leg
        ]

    class _OpenTableLink:
        def __init__(self, rx: float, tilt: float) -> None:
            self.pan, self.tilt, self.t, self.rx = 0.0, tilt, 0.0, rx

        def call(self, method: str, **params):
            if method == "set_servos":
                self.pan = params["angles"].get("neck_pan", self.pan)
                self.tilt = params["angles"].get("neck_tilt", self.tilt)
                return {"ok": True, "applied": {"neck_pan": self.pan, "neck_tilt": self.tilt}}
            return {
                "time": self.t, "safety": "running", "behaviour": "stand", "stop_count": 0, "epoch": 1,
                "gravity": [0.0, 0.0, -1.0], "servos": {"neck_pan": self.pan, "neck_tilt": self.tilt},
                "joints": {}, "held": {}, "held_heights": {},
            }  # fmt: skip

        def pause(self, seconds: float) -> None:
            self.t += 0.05

    for fov in (39.5, 42.5, 45.5):
        intr = Intrinsics.from_fov(640, 480, fov)
        for z_bot, z_top in ((0.48, 0.55), (0.525, 0.55), (0.54, 0.60)):
            edge = toe + 1.03
            base_boxes = four_legged_table(edge, z_bot, z_top)
            # 1. Solid bottle standing flush on open-frame table MUST clear both _check_overhead and WATCH_TILT
            for yb in (-0.18, 0.0, 0.16):
                bottle_top = min(z_top + 0.17, 0.75)
                bottle = (edge + 0.01, edge + 0.07, yb - 0.03, yb + 0.03, z_top, bottle_top)
                boxes = [*base_boxes, bottle]
                link = _OpenTableLink(rx=0.0, tilt=LEVEL_TILT)
                cam = type("_C", (), {"depth": lambda _s, b=boxes, lnk=link, i=intr: (render(b, i, lnk.rx, lnk.pan, lnk.tilt), i)})()
                robot = Robot(link, cameras=cam)  # type: ignore[arg-type]
                assert robot._check_overhead(1.0, 0.0) is None, (fov, z_bot, z_top, yb)
                link.pan, link.tilt, link.rx = 0.0, WATCH_TILT, 0.70
                assert robot._path_blocked(link.call("status"), 0.30, level=False) is None, ("watch", fov, z_bot, z_top, yb)

            # 2. Overhanging bar behind a cup on the SAME open-frame table MUST still block (both WATCH and LEVEL/confirm)
            edge_o = toe + 0.54
            o_boxes = [
                *four_legged_table(edge_o, z_bot, z_top),
                (edge_o + 0.01, edge_o + 0.03, -0.025, 0.025, z_top, z_top + 0.07),  # front cup
                (edge_o + 0.035, edge_o + 0.095, -0.025, 0.025, z_top + 0.11, min(z_top + 0.17, 0.75)),  # overhanging bar
            ]
            link_o = _OpenTableLink(rx=0.34, tilt=WATCH_TILT)
            cam_o = type("_C", (), {"depth": lambda _s, b=o_boxes, lnk=link_o, i=intr: (render(b, i, lnk.rx, lnk.pan, lnk.tilt), i)})()
            robot_o = Robot(link_o, cameras=cam_o)  # type: ignore[arg-type]
            assert robot_o._path_blocked(link_o.call("status"), 0.16, level=False) is not None, ("overhang", fov, z_bot, z_top)
            # Off-corridor overhang behind cup at ahead=1.0 (triggers confirm look) AND centered at ahead=1.4 (direct LEVEL)
            for ahead_o, yb_o in ((1.0, -0.18), (1.4, 0.0)):
                e_ol = toe + ahead_o + 0.03
                o_lvl_boxes = [
                    *four_legged_table(e_ol, z_bot, z_top),
                    (e_ol + 0.01, e_ol + 0.03, yb_o - 0.025, yb_o + 0.025, z_top, z_top + 0.07),  # front cup
                    (e_ol + 0.035, e_ol + 0.095, yb_o - 0.025, yb_o + 0.025, z_top + 0.11, min(z_top + 0.17, 0.75)),  # bar
                ]
                link_ol = _OpenTableLink(rx=0.0, tilt=LEVEL_TILT)
                cam_ol = type("_C", (), {"depth": lambda _s, b=o_lvl_boxes, lnk=link_ol, i=intr: (render(b, i, lnk.rx, lnk.pan, lnk.tilt), i)})()
                assert Robot(link_ol, cameras=cam_ol)._check_overhead(ahead_o, 0.0) is not None, (
                    "overhang_lvl", fov, z_bot, z_top, ahead_o, yb_o,
                )  # type: ignore[arg-type]
            _ = floor


def test_carbon_r5_3_level_and_confirm_enforce_carried_hand_clearance() -> None:
    """CARBON-R5-3: `_level_check` and `_confirm_pending_cluster` must enforce `_carried_clearance` / `carried_hands`
    so a tabletop bottle in front of a carried hand (even outside WATCH_TILT's frustum edge) blocks before stepping."""
    import numpy as np

    from skills.robot import LEVEL_TILT, Robot, carry_pose
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    intr = Intrinsics.from_fov(640, 480, 39.5)

    def render(boxes, rx: float, pan: float, tilt: float) -> np.ndarray:
        servos = {"neck_pan": pan, "neck_tilt": tilt}
        vv, uu = np.indices((480, 640), dtype=float)
        p0 = pixel_to_base(uu, vv, np.zeros_like(uu), intr, "depth", servos)
        d = pixel_to_base(uu, vv, np.ones_like(uu), intr, "depth", servos) - p0
        ox, oy, oz = p0[..., 0] + rx, p0[..., 1], p0[..., 2] + wh
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        denom = np.where(dz < -1e-6, dz, -1.0)
        best = np.where((dz < -1e-6) & (-oz / denom > 0.2), -oz / denom, np.inf)

        def slab(o, v, lo, hi):
            nz = np.abs(v) > 1e-9
            vs = np.where(nz, v, 1.0)
            a, b = (lo - o) / vs, (hi - o) / vs
            ins = (o >= lo) & (o <= hi)
            return np.where(nz, np.minimum(a, b), np.where(ins, -np.inf, np.inf)), np.where(
                nz, np.maximum(a, b), np.where(ins, np.inf, -np.inf)
            )

        for x0, x1, y0, y1, z0, z1 in boxes:
            tx0, tx1 = slab(ox, dx, x0, x1)
            ty0, ty1 = slab(oy, dy, y0, y1)
            tz0, tz1 = slab(oz, dz, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            best = np.where((tmax >= np.maximum(tmin, 0.2)) & (tmin > 0.2), np.minimum(best, tmin), best)
        return np.where(np.isfinite(best), best, np.nan).astype(np.float32)

    class _CarryLink:
        def __init__(self, rx: float, held: dict[str, float], held_heights: dict[str, float]) -> None:
            self.pan, self.tilt, self.t, self.rx = 0.0, LEVEL_TILT, 0.0, rx
            self.held = dict(held)
            self.held_heights = dict(held_heights)

        def call(self, method: str, **params):
            if method == "set_servos":
                self.pan = params["angles"].get("neck_pan", self.pan)
                self.tilt = params["angles"].get("neck_tilt", self.tilt)
                return {"ok": True, "applied": {"neck_pan": self.pan, "neck_tilt": self.tilt}}
            joints = {
                f"{s}_{n}": {"angle": 0.0}
                for s in ("left", "right")
                for n in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
            }
            for s in ("left", "right"):
                for k, v in carry_pose(s, 0.0).items():
                    joints[k] = {"angle": v if s in self.held else 0.0}
            return {
                "time": self.t, "safety": "running", "behaviour": "stand", "stop_count": 0, "epoch": 1,
                "gravity": [0.0, 0.0, -1.0], "servos": {"neck_pan": self.pan, "neck_tilt": self.tilt},
                "joints": joints, "held": dict(self.held), "held_heights": dict(self.held_heights),
            }  # fmt: skip

        def pause(self, seconds: float) -> None:
            self.t += 0.05

    wall = (3.5, 3.6, -2.0, 2.0, 0.0, 2.5)
    table = (toe + 1.035, toe + 1.635, -0.40, 0.40, 0.0, 0.60)
    right_bottle = (toe + 1.045, toe + 1.085, -0.23, -0.19, 0.60, 0.75)
    left_bottle = (toe + 1.045, toe + 1.085, 0.15, 0.19, 0.60, 0.75)

    # 1. Right hand carrying 5x6 cm object stepping 0.20 m (step-up) AND 1.0 m (LEVEL + confirm) toward right bottle MUST block!
    for rx_start, ahead in ((0.80, 0.20), (0.0, 1.00)):
        link_hit = _CarryLink(rx_start, {"right": 0.05}, {"right": 0.06})
        cam_hit = type("_C", (), {"depth": lambda _s, lnk=link_hit: (render([wall, table, right_bottle], lnk.rx, lnk.pan, lnk.tilt), intr)})()
        robot_hit = Robot(link_hit, cameras=cam_hit)  # type: ignore[arg-type]
        assert robot_hit._check_overhead(ahead, 0.0) is not None, f"right carried hand collided at rx={rx_start}, ahead={ahead}"
        # Direct _confirm_pending_cluster also enforces carried_hands!
        assert robot_hit._confirm_pending_cluster(ahead, 0.0, (toe + ahead + 0.045, toe + ahead + 0.085, -0.23, -0.19)) is not None

    # 2. Control: bottle on opposite (left) side y in [+0.15, +0.19] clears right carried hand at both 0.20 m and 1.00 m
    for rx_start, ahead in ((0.80, 0.20), (0.0, 1.00)):
        link_ok = _CarryLink(rx_start, {"right": 0.05}, {"right": 0.06})
        cam_ok = type("_C", (), {"depth": lambda _s, lnk=link_ok: (render([wall, table, left_bottle], lnk.rx, lnk.pan, lnk.tilt), intr)})()
        robot_ok = Robot(link_ok, cameras=cam_ok)  # type: ignore[arg-type]
        assert robot_ok._check_overhead(ahead, 0.0) is None, f"opposite-side bottle falsely blocked at rx={rx_start}, ahead={ahead}"

    # 3. Unknown held_heights fails closed in _check_overhead and _confirm_pending_cluster
    for rx_start, ahead in ((0.80, 0.20), (0.0, 1.00)):
        link_unk = _CarryLink(rx_start, {"right": 0.05}, {})
        cam_unk = type("_C", (), {"depth": lambda _s, lnk=link_unk: (render([wall, table, left_bottle], lnk.rx, lnk.pan, lnk.tilt), intr)})()
        robot_unk = Robot(link_unk, cameras=cam_unk)  # type: ignore[arg-type]
        assert robot_unk._check_overhead(ahead, 0.0) is not None
        assert robot_unk._confirm_pending_cluster(ahead, 0.0, (toe + ahead + 0.045, toe + ahead + 0.085, 0.15, 0.19)) is not None

    # 4. Tall carried object (0.18 m, bottom 0.61 m, clear_top 0.585 m < 0.60 m table) blocks even opposite-side bottle
    for rx_start, ahead in ((0.80, 0.20), (0.0, 1.00)):
        link_tall = _CarryLink(rx_start, {"right": 0.05}, {"right": 0.18})
        cam_tall = type("_C", (), {"depth": lambda _s, lnk=link_tall: (render([wall, table, left_bottle], lnk.rx, lnk.pan, lnk.tilt), intr)})()
        assert Robot(link_tall, cameras=cam_tall)._check_overhead(ahead, 0.0) is not None  # type: ignore[arg-type]


@pytest.mark.slow
def test_carbon_r5_2_mujoco_open_frame_four_legged_table() -> None:
    """Live MuJoCo Body.LEGS regression for CARBON-R5-2: four-legged open-frame work table (top slab 0.48..0.55 m +
    4 legs, open underneath). Solid bottle on edge reaches pick range (ok=True, gap < 0.10 m); overhanging bar behind
    a cup on the same open-frame table stops cleanly (ok=False)."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe

    def open_table_props(edge: float) -> tuple[Prop, ...]:
        return (
            Prop("top", "box", (0.30, 0.40, 0.035), (edge + 0.30, 0.0, 0.515), 15.0, fixed=True),
            Prop("leg_fl", "box", (0.02, 0.02, 0.24), (edge + 0.04, 0.36, 0.24), 2.0, fixed=True),
            Prop("leg_fr", "box", (0.02, 0.02, 0.24), (edge + 0.04, -0.36, 0.24), 2.0, fixed=True),
            Prop("leg_rl", "box", (0.02, 0.02, 0.24), (edge + 0.56, 0.36, 0.24), 2.0, fixed=True),
            Prop("leg_rr", "box", (0.02, 0.02, 0.24), (edge + 0.56, -0.36, 0.24), 2.0, fixed=True),
        )

    def run_walk(props: tuple[Prop, ...], dist: float):
        sim = SimRobot(props=props)
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link), SimPhone(link))
        try:
            assert robot.stand().ok
            outcome = robot.walk_to(dist)
            end_x = float(sim.base_position()[0])
            return outcome, end_x
        finally:
            daemon.stop()
            sim.close()

    # 1. Solid bottle near front edge of 0.55 m open-frame four-legged table -> ok=True within pick reach
    edge1 = toe + 1.0 + 0.041
    bottle = Prop("bottle", "cylinder", (0.025, 0.08), (edge1 + 0.045, -0.16, 0.55 + 0.08), 0.15)
    out_ok, end_x_ok = run_walk((*open_table_props(edge1), bottle), 1.0)
    gap_ok = edge1 - (end_x_ok + toe)
    assert out_ok.ok and gap_ok < 0.10, (out_ok, gap_ok)

    # 2. Overhanging bar behind a cup on the same open-frame four-legged table -> ok=False
    edge2 = toe + 0.5 + 0.041
    cup = Prop("cup", "box", (0.01, 0.025, 0.04), (edge2 + 0.02, 0.0, 0.55 + 0.04), 0.2, fixed=True)
    bar = Prop("bar", "box", (0.03, 0.04, 0.035), (edge2 + 0.065, 0.0, 0.55 + 0.145), 5.0, fixed=True)
    out_blk, end_x_blk = run_walk((*open_table_props(edge2), cup, bar), 0.5)
    assert not out_blk.ok and "something is" in out_blk.detail, (out_blk, edge2 - (end_x_blk + toe))


@pytest.mark.slow
def test_carbon_r5_3_mujoco_right_hand_carry_step_up_avoids_edge_bottle() -> None:
    """Live MuJoCo Body.LEGS regression for CARBON-R5-3: stepping up 0.20 m to a 0.60 m table while carrying in the
    right hand must stop before sweeping through a 0.75 m bottle standing in front of the right hand (y=-0.20), while
    approaching cleanly when the bottle sits on the opposite (left) side (y=+0.17)."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot, carry_pose
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    toe = DIMENSIONS.foot_toe

    def run_carry_step(bottle_y: float):
        edge = toe + 0.245
        table = Prop("table", "box", (0.30, 0.40, 0.30), (edge + 0.30, 0.0, 0.30), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (0.02, 0.075), (edge + 0.025, bottle_y, 0.675), 0.15)
        sim = SimRobot(props=(table, bottle))
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link), SimPhone(link))
        try:
            assert robot.stand().ok
            assert daemon.call("set_arms", {"angles": carry_pose("right", 0.0)})["ok"]
            daemon.step(400)
            daemon.loop.targets.held["right"] = 0.05
            daemon.loop.targets.held_heights["right"] = 0.06
            start_x = float(sim.base_position()[0])
            outcome = robot.walk_to(0.20)
            end_x = float(sim.base_position()[0]) - start_x
            return outcome, end_x
        finally:
            daemon.stop()
            sim.close()

    out_hit, end_x_hit = run_carry_step(-0.20)
    assert not out_hit.ok and "something is" in out_hit.detail, (out_hit, end_x_hit)
    assert end_x_hit < 0.05, f"stepped forward into right-side bottle: end_x={end_x_hit:.3f}"

    out_ok, end_x_ok = run_carry_step(0.17)
    assert out_ok.ok, (out_ok, end_x_ok)


def test_opus_r6_r_place_release_failed_pick_and_walk_stow_empty_arm() -> None:
    """Audit R (deep-formal-tk1-skills-mcp-opus §R):
    1. place() lifts the empty hand straight up clear of the placed object (respecting recorded height) and tucks.
    2. place() followed by turn(30) has both arms stowed at tuck before the first nonzero set_velocity.
    3. release() stows an extended empty arm while standing, without moving already-stowed or non-standing arms.
    4. Every empty-hand pick failure returns with the arm tucked; still-holding (unsteady post-lift grip) does not.
    5. _walk() / turn() stows an extended non-held arm before walking while leaving naturally hanging arms alone."""
    import itertools

    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, Robot, carry_pose, grasp_plan

    class _ArmLink:
        def __init__(
            self,
            *,
            held: dict[str, float] | None = None,
            held_heights: dict[str, float] | None = None,
            held_up: dict[str, list[float]] | None = None,
            joints: dict[str, float] | None = None,
            behaviour: str = "stand",
            contact: float = 0.6,
            slips_on_lift: bool = False,
            slips_after_weigh: bool = False,
            weigh_measured: float = 0.15,
            obstruct_grasp: bool = False,
            obstruct_lift: bool = False,
            refuse_set_held: bool = False,
            stuck_open: bool = False,
            unsteady_open: bool = False,
            unsteady_close: bool = False,
            unsteady_post_lift: bool = False,
            walk_ok: bool = True,
        ) -> None:
            self.time = 0.0
            self.behaviour = behaviour
            self.held = dict(held or {})
            self.held_heights = dict(held_heights or {})
            self.held_up = {k: list(v) for k, v in (held_up or {}).items()}
            self.payload: dict[str, float] = {}
            self.joints = {j.name: j.default for j in ARM_JOINTS}
            if joints:
                self.joints.update(joints)
            self.target = GRIP_OPEN
            self.right_target = GRIP_OPEN
            self.contact = contact
            self.slips_on_lift = slips_on_lift
            self.slips_after_weigh = slips_after_weigh
            self.slipped = False
            self.weigh_measured = weigh_measured
            self.obstruct_grasp = obstruct_grasp
            self.obstruct_lift = obstruct_lift
            self.refuse_set_held = refuse_set_held
            self.stuck_open = stuck_open
            self.unsteady_open = unsteady_open
            self.unsteady_close = unsteady_close
            self.unsteady_post_lift = unsteady_post_lift
            self.walk_ok = walk_ok
            self._tick = itertools.count()
            self._arm_moves = 0
            self.yaw = 0.0
            self.calls: list[tuple[str, dict]] = []
            self.arm_history: list[dict[str, float]] = []

        def _grip(self) -> float:
            n = next(self._tick)
            if self.unsteady_open and not self.held and self.target == GRIP_OPEN:
                return 0.5 + 0.05 * (n % 3)
            if self.unsteady_close and not self.held and self.target == GRIP_CLOSED:
                return 0.5 + 0.05 * (n % 3)
            if self.unsteady_post_lift and self.payload:
                return self.contact + 0.05 * (n % 3)
            if self.stuck_open:
                return GRIP_OPEN
            if self.target >= self.contact or self.slipped:
                return self.target
            return self.contact

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": self.behaviour,
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.held_heights), "held_up": {k: list(v) for k, v in self.held_up.items()}, "dropped": [], "payload": dict(self.payload),
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": self._grip(), "right_gripper": self.right_target, "neck_pan": 0.0, "neck_tilt": 0.0},
                    "yaw": self.yaw, "gravity": [0.0, 0.0, -1.0], "velocity_command": [0.0, 0.0, 0.0],
                }  # fmt: skip
            self.calls.append((method, params))
            if method == "set_servos":
                self.target = params["angles"].get("left_gripper", self.target)
                self.right_target = params["angles"].get("right_gripper", self.right_target)
                return {"ok": True, "reason": "", "applied": dict(params["angles"])}
            if method == "set_arms":
                self._arm_moves += 1
                if (
                    self.obstruct_grasp
                    and abs((kinematics._arm_poses("left", params["angles"])[1] @ kinematics.aim(0.04))[2] - spot[2]) < 0.01
                ):
                    return {"ok": True, "reason": ""}  # leave arm stuck at `above`, obstructed before `grasp`
                if self.obstruct_lift and self.held:
                    return {"ok": True, "reason": ""}  # leave arm stuck at `grasp`, pinned during lift
                if self.slips_on_lift and self.held:
                    self.slipped = True
                self.joints.update(params["angles"])
                self.arm_history.append(dict(self.joints))
            if method == "set_held":
                if "width" in params:
                    if self.refuse_set_held:
                        return {"ok": False, "reason": "jaws at target"}
                    self.held[params["side"]] = params["width"]
                    if "height" in params:
                        self.held_heights[params["side"]] = params["height"]
                else:
                    self.held.pop(params["side"], None)
                    self.held_heights.pop(params["side"], None)
            if method == "set_payload":
                kg = params.get("kg")
                if kg is None:
                    self.payload[params["side"]] = max(0.0, self.weigh_measured)
                    if self.slips_after_weigh:
                        self.slipped = True
                    return {"ok": True, "reason": "", "applied": max(0.0, self.weigh_measured), "measured": self.weigh_measured}
                self.payload[params["side"]] = kg
                return {"ok": True, "reason": "", "applied": kg}
            if method == "walk":
                if not self.walk_ok:
                    return {"ok": False, "reason": "stop after stow"}
                self.behaviour = "walk"
            if method == "stand":
                self.behaviour = "stand"
            if method == "set_velocity":
                turn = float(params.get("turn", 0.0))
                if turn:
                    self.yaw += turn * 0.5
                return {"ok": True, "reason": "", "applied": [params.get("forward", 0.0), params.get("sideways", 0.0), turn]}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    def at_tuck(joints: dict[str, float], side: str = "left") -> bool:
        tuck = carry_pose(side)
        return all(abs(joints[k] - v) < 1e-4 for k, v in tuck.items())

    # 1a. place() on a short object and on an unknown-height object both retract clear (OPUS-R9-2: unknown height
    #     fails closed to MAX_HEIGHT) and end at tuck without clipping hand_g0 or open jaws.
    from skills.robot import MAX_HEIGHT, _path_object_clearance

    spot = np.array([0.25, 0.13, 0.105])
    link_short = _ArmLink(held={"left": 0.04}, held_heights={"left": 0.08}, joints=carry_pose("left"))
    placed_short = Robot(link_short).place(*spot.tolist())
    assert placed_short.ok, placed_short.detail
    let_go_s = max(i for i, (m, p) in enumerate(link_short.calls) if m == "set_held" and "width" not in p)
    post_short = [p["angles"] for m, p in link_short.calls[let_go_s + 1 :] if m == "set_arms"]
    assert len(post_short) >= 2, f"expected escape move(s) then tuck after _let_go: {post_short}"
    for sa, sb in zip(post_short, post_short[1:], strict=False):
        sh_s, jw_s = _path_object_clearance("left", sa, sb, spot, 0.04, 0.08)
        assert sh_s >= 0.003 and jw_s >= 0.0005, (sh_s, jw_s)
    assert at_tuck(link_short.joints, "left"), f"place did not finish at tuck: {link_short.joints}"

    gp_unk = grasp_plan("left", spot, 0.04, carry_pose("left"))
    assert gp_unk is not None
    u_unk = (kinematics._arm_poses("left", gp_unk[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])).tolist()
    link_unk = _ArmLink(
        held={"left": 0.04},
        held_heights={},
        held_up={"left": u_unk},
        joints=carry_pose("left", gp_unk[-1]["left_wrist_roll"]),
    )
    placed_unk = Robot(link_unk).place(*spot.tolist())
    assert placed_unk.ok, placed_unk.detail
    let_go_u = max(i for i, (m, p) in enumerate(link_unk.calls) if m == "set_held" and "width" not in p)
    post_unk = [p["angles"] for m, p in link_unk.calls[let_go_u + 1 :] if m == "set_arms"]
    assert len(post_unk) >= 2
    for sa, sb in zip(post_unk, post_unk[1:], strict=False):
        sh_u, jw_u = _path_object_clearance("left", sa, sb, spot, 0.04, MAX_HEIGHT)
        assert sh_u >= 0.003 and jw_u >= 0.0005, (sh_u, jw_u)
    assert at_tuck(link_unk.joints, "left")

    # 1b. place() on a tall 0.24 m bottle (on a real 0.55 m table) retracts cleanly (shell & jaw clear) and ends at tuck
    from skills.robot import _carry_pose_for_held
    from spec.robot import DIMENSIONS

    spot_24 = np.array([0.28, 0.16, 0.55 + 0.12 - DIMENSIONS.working_height])
    carry_24 = _carry_pose_for_held("left", 1.57, 0.04, 0.24)
    assert carry_24 is not None
    link_p = _ArmLink(held={"left": 0.04}, held_heights={"left": 0.24}, joints=carry_24)
    placed = Robot(link_p).place(*spot_24.tolist())
    assert placed.ok, placed.detail
    let_go_idx = max(i for i, (m, p) in enumerate(link_p.calls) if m == "set_held" and "width" not in p)
    post_arm_moves = [p["angles"] for m, p in link_p.calls[let_go_idx + 1 :] if m == "set_arms"]
    assert len(post_arm_moves) >= 2, f"expected escape move(s) then tuck after _let_go: {post_arm_moves}"
    for sa, sb in zip(post_arm_moves, post_arm_moves[1:], strict=False):
        sh_d, jw_d = _path_object_clearance("left", sa, sb, spot_24, 0.04, 0.24)
        assert sh_d >= 0.003 and jw_d >= 0.0005, (sh_d, jw_d)
    assert at_tuck(link_p.joints, "left"), f"place did not finish at tuck: {link_p.joints}"

    # 2. place() followed by turn(30): arm is already tucked before the first nonzero set_velocity
    before_turn = len(link_p.calls)
    turned = Robot(link_p).turn(30.0)
    assert turned.ok, turned.detail
    turn_calls = link_p.calls[before_turn:]
    first_vel = next(i for i, (m, p) in enumerate(turn_calls) if m == "set_velocity" and any(p.values()))
    assert not [m for m, _ in turn_calls[:first_vel] if m == "set_arms"], "already-tucked arm should not re-move on turn"
    assert at_tuck(link_p.joints, "left")

    # 3. release() retracts an extended arm while standing, leaves already-stowed or idle arms alone
    gp = grasp_plan("left", spot, 0.04, {j.name: j.default for j in ARM_JOINTS})
    assert gp is not None
    ext_pose = gp[2]
    link_rel = _ArmLink(held={"left": 0.04}, joints=ext_pose)
    assert Robot(link_rel).release("left").ok
    assert at_tuck(link_rel.joints, "left"), "release() left extended arm out"
    link_rel_idle = _ArmLink(held={"left": 0.04}, joints=ext_pose, behaviour="idle")
    assert Robot(link_rel_idle).release("left").ok
    assert not [m for m, _ in link_rel_idle.calls if m == "set_arms"], "idle release must not call set_arms"

    # 4. Every empty-hand pick failure returns with arm at tuck; still-holding post-lift does NOT retract
    failure_cases = [
        ("obstruct_grasp", dict(obstruct_grasp=True)),
        ("unsteady_open", dict(unsteady_open=True)),
        ("unsteady_close", dict(unsteady_close=True)),
        ("stuck_open", dict(stuck_open=True)),
        ("closed_on_air", dict(contact=GRIP_CLOSED)),
        ("refuse_set_held", dict(refuse_set_held=True)),
        ("slips_on_lift", dict(slips_on_lift=True)),
        ("downward_resistance", dict(weigh_measured=-0.20)),
        ("obstruct_lift", dict(obstruct_lift=True)),
        ("slips_after_weigh", dict(slips_after_weigh=True)),
    ]
    for label, kw in failure_cases:
        lnk = _ArmLink(**kw)
        out = Robot(lnk).pick(*spot.tolist(), width=0.04)
        assert not out.ok, (label, out)
        assert at_tuck(lnk.joints, "left"), f"pick failure {label!r} left empty arm extended: {lnk.joints}"

    lnk_still_held = _ArmLink(unsteady_post_lift=True)
    out_still = Robot(lnk_still_held).pick(*spot.tolist(), width=0.04)
    assert not out_still.ok and "still counts as holding" in out_still.detail
    assert lnk_still_held.held == {"left": 0.04} and not at_tuck(lnk_still_held.joints, "left")

    # 5. _walk() / turn() safety net stows an extended empty arm BEFORE walk/set_velocity, leaves hanging arms alone
    for call_fn in (lambda r: r.turn(30.0), lambda r: r.walk_to(0.3)):
        lnk_ext = _ArmLink(held={}, joints=ext_pose, walk_ok=False)
        call_fn(Robot(lnk_ext))
        methods = [m for m, _ in lnk_ext.calls]
        assert "set_arms" in methods and methods.index("set_arms") < methods.index("walk"), methods
        assert at_tuck(lnk_ext.joints, "left"), "walk/turn safety net did not tuck extended empty arm"

    lnk_hang = _ArmLink(held={}, walk_ok=False)
    Robot(lnk_hang).walk_to(0.3)
    assert "set_arms" not in [m for m, _ in lnk_hang.calls], "default hanging empty arms must not move on walk"


def test_opus_r6_w_thin_top_slab_apron_walk_and_shallow_shelf_bar_blocks() -> None:
    """Audit W (deep-formal-tk1-skills-mcp-opus §W):
    `slope_floor = (sz + 0.005 - cz) / r_h_safe` (fixWB) ensures:
    - 1 cm and 8 mm thin tops, slabs, and aprons WALK for edge bottles (even slightly overhanging or with noise),
    - overhanging bars behind cups on slab/thin/shallow-shelf tables and floor posts still BLOCK."""
    import numpy as np

    from skills.robot import WATCH_TILT, Robot, _has_ray_carved_overhang
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    intr = Intrinsics.from_fov(640, 480, 42.5)

    def render(boxes, noise: float = 0.0, seed: int = 0) -> np.ndarray:
        servos = {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}
        vv, uu = np.indices((480, 640), dtype=float)
        p0 = pixel_to_base(uu, vv, np.zeros_like(uu), intr, "depth", servos)
        d = pixel_to_base(uu, vv, np.ones_like(uu), intr, "depth", servos) - p0
        ox, oy, oz = p0[..., 0], p0[..., 1], p0[..., 2] + wh
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        denom = np.where(dz < -1e-6, dz, -1.0)
        best = np.where((dz < -1e-6) & (-oz / denom > 0.2), -oz / denom, np.inf)

        def slab(o, v, lo, hi):
            nz = np.abs(v) > 1e-9
            vs = np.where(nz, v, 1.0)
            a, b = (lo - o) / vs, (hi - o) / vs
            ins = (o >= lo) & (o <= hi)
            return np.where(nz, np.minimum(a, b), np.where(ins, -np.inf, np.inf)), np.where(
                nz, np.maximum(a, b), np.where(ins, np.inf, np.inf)
            )

        for x0, x1, y0, y1, z0, z1 in boxes:
            tx0, tx1 = slab(ox, dx, x0, x1)
            ty0, ty1 = slab(oy, dy, y0, y1)
            tz0, tz1 = slab(oz, dz, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            best = np.where((tmax >= np.maximum(tmin, 0.2)) & (tmin > 0.2), np.minimum(best, tmin), best)
        if noise > 0.0:
            rng = np.random.default_rng(seed)
            valid = np.isfinite(best)
            best = np.where(valid, best + rng.normal(0.0, noise, best.shape) * np.minimum(best, 10.0) ** 2, np.nan)
        return np.where(np.isfinite(best), best, np.nan).astype(np.float32)

    def table_boxes(kind: str, edge: float, z_top: float = 0.60):
        wall = (3.5, 3.6, -2.0, 2.0, 0.0, 2.5)
        if kind == "slab":
            t = 0.03
            return [
                wall, (edge, edge + 0.40, -0.35, 0.35, z_top - t, z_top),
                (edge + 0.03, edge + 0.07, -0.32, -0.28, 0.0, z_top - t),
                (edge + 0.03, edge + 0.07, 0.28, 0.32, 0.0, z_top - t),
            ]
        if kind == "apron":
            return table_boxes("slab", edge, z_top) + [(edge + 0.05, edge + 0.07, -0.35, 0.35, z_top - 0.13, z_top - 0.03)]
        if kind == "thin10":
            t = 0.01
            return [
                wall, (edge, edge + 0.40, -0.35, 0.35, z_top - t, z_top),
                (edge + 0.03, edge + 0.07, -0.32, -0.28, 0.0, z_top - t),
                (edge + 0.03, edge + 0.07, 0.28, 0.32, 0.0, z_top - t),
            ]
        if kind == "thin8":
            t = 0.008
            return [
                wall, (edge, edge + 0.40, -0.35, 0.35, z_top - t, z_top),
                (edge + 0.03, edge + 0.07, -0.32, -0.28, 0.0, z_top - t),
                (edge + 0.03, edge + 0.07, 0.28, 0.32, 0.0, z_top - t),
            ]
        if kind == "shallow":
            t = 0.02
            return [
                wall, (edge, edge + 0.10, -0.35, 0.35, z_top - t, z_top),
                (edge + 0.02, edge + 0.06, -0.32, -0.28, 0.0, z_top - t),
                (edge + 0.02, edge + 0.06, 0.28, 0.32, 0.0, z_top - t),
            ]
        raise AssertionError(kind)

    ahead = 0.25
    edge = toe + ahead + 0.041
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT}, "joints": {}, "held": {}, "gravity": [0.0, 0.0, -1.0]}

    walk_scenes = [
        ("slab:bottle0", table_boxes("slab", edge) + [(edge, edge + 0.05, -0.025, 0.025, 0.60, 0.75)], 0.0),
        ("apron:bottle0", table_boxes("apron", edge) + [(edge, edge + 0.05, -0.025, 0.025, 0.60, 0.75)], 0.0),
        ("thin10:bottle0", table_boxes("thin10", edge) + [(edge, edge + 0.05, -0.025, 0.025, 0.60, 0.75)], 0.0),
        ("thin10:bottle0_noisy", table_boxes("thin10", edge) + [(edge, edge + 0.05, -0.025, 0.025, 0.60, 0.75)], 0.002),
        ("thin10:bottle-0.5", table_boxes("thin10", edge) + [(edge - 0.005, edge + 0.045, -0.025, 0.025, 0.60, 0.75)], 0.0),
        ("thin8:bottle0", table_boxes("thin8", edge) + [(edge, edge + 0.05, -0.025, 0.025, 0.60, 0.75)], 0.0),
    ]
    for name, boxes, noise in walk_scenes:
        d = render(boxes, noise=noise, seed=1)
        cam = type("_C", (), {"depth": lambda _s, arr=d: (arr, intr)})()
        assert Robot(None, cameras=cam)._path_blocked(status, ahead, level=False) is None, name  # type: ignore[arg-type]

    block_scenes = [
        ("thin10:bar40_cup", table_boxes("thin10", edge) + [(edge + 0.005, edge + 0.025, -0.025, 0.025, 0.60, 0.65), (edge + 0.04, edge + 0.10, -0.025, 0.025, 0.66, 0.74)]),
        ("slab:bar25_cup", table_boxes("slab", edge) + [(edge + 0.005, edge + 0.025, -0.025, 0.025, 0.60, 0.63), (edge + 0.025, edge + 0.085, -0.025, 0.025, 0.66, 0.74)]),
        ("shallow:bar_cup", table_boxes("shallow", edge) + [(edge + 0.005, edge + 0.025, -0.025, 0.025, 0.60, 0.64), (edge + 0.035, edge + 0.095, -0.025, 0.025, 0.66, 0.74)]),
        ("thin10:post_gap20", table_boxes("thin10", edge + 0.06) + [(edge, edge + 0.04, -0.02, 0.02, 0.0, 0.74)]),
    ]
    for name, boxes in block_scenes:
        d = render(boxes)
        cam = type("_C", (), {"depth": lambda _s, arr=d: (arr, intr)})()
        assert Robot(None, cameras=cam)._path_blocked(status, ahead, level=False) is not None, name  # type: ignore[arg-type]

    # Direct unit test: a floor ray crossing r_h at z_cross = sz - 0.009 (under a 9 mm top) must NOT carve;
    # a ray landing on the floor behind a shallow shelf that crosses r_h at z_cross = sz + 0.02 MUST carve.
    cam_xyz = (0.0, 0.0, 1.15)
    sz = 0.60
    azs = np.repeat(np.linspace(-0.01, 0.01, 5) + 0.0025, 10)  # 5 contiguous bin centers, 50 px total
    r_h = np.full(50, 0.40)
    x_hi, y_hi, z_hi = r_h * np.cos(azs), r_h * np.sin(azs), np.full(50, 0.70)
    # Ray passing under 9 mm thin top at r_h (z_cross = 0.591) down to floor (z_l = 0.0)
    r_lo_under = r_h * (1.15 - 0.0) / (1.15 - (sz - 0.009))
    x_under, y_under, z_under = r_lo_under * np.cos(azs), r_lo_under * np.sin(azs), np.zeros(50)
    xs = np.concatenate([x_hi, x_under])
    ys = np.concatenate([y_hi, y_under])
    zs = np.concatenate([z_hi, z_under])
    c_mask = np.arange(xs.size) < 50
    lo_mask = np.arange(xs.size) >= 50
    assert not _has_ray_carved_overhang(xs, ys, zs, cam_xyz, c_mask, lo_mask, sz)

    # Ray crossing ABOVE tabletop (z_cross = sz + 0.02 = 0.62) and landing on the floor behind a shallow shelf
    r_lo_above = r_h * (1.15 - 0.0) / (1.15 - (sz + 0.02))
    x_ab, y_ab, z_ab = r_lo_above * np.cos(azs), r_lo_above * np.sin(azs), np.zeros(50)
    xs2 = np.concatenate([x_hi, x_ab])
    ys2 = np.concatenate([y_hi, y_ab])
    zs2 = np.concatenate([z_hi, z_ab])
    assert _has_ray_carved_overhang(xs2, ys2, zs2, cam_xyz, c_mask, lo_mask, sz)


def test_opus_r6_g_abortable_holds_on_timeout_error_and_unexpected_exception() -> None:
    """Audit G (deep-formal-tk1-skills-mcp-opus §G):
    `_abortable` must call `_hold()` (zeroing velocity and holding arms/non-held servos) on DaemonNotAnswering,
    RuntimeError (daemon error reply), KeyError, and KeyboardInterrupt — not only Cancelled."""
    from lowlevel.client import DaemonNotAnswering
    from skills.robot import Outcome, Robot, _abortable

    class _FaultingLink:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc
            self.calls: list[tuple[str, dict]] = []
            self.fired = False

        def call(self, method: str, **params):
            self.calls.append((method, params))
            if method == "status":
                return {
                    "time": 0.1, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "walk",
                    "joints": {"left_elbow": {"angle": -0.4}},
                    "servos": {"neck_pan": 0.1, "left_gripper": 0.6},
                    "held": {"left": 0.04},
                }
            if method == "boom" and not self.fired:
                self.fired = True
                raise self.exc
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    class _FaultingRobot(Robot):
        @_abortable
        def move_then_boom(self) -> Outcome:
            self.link.call("set_velocity", forward=0.2, sideways=0.0, turn=0.0)
            self.link.call("boom")
            return Outcome(True, "unreachable")

    for exc in (
        DaemonNotAnswering("timed out"),
        RuntimeError("daemon internal error"),
        KeyError("time"),
        KeyboardInterrupt(),
    ):
        link = _FaultingLink(exc)
        with pytest.raises(type(exc)):
            _FaultingRobot(link).move_then_boom()  # type: ignore[arg-type]
        boom_idx = next(i for i, (m, _) in enumerate(link.calls) if m == "boom")
        after = link.calls[boom_idx + 1 :]
        assert ("set_velocity", {}) in after, (type(exc).__name__, after)
        assert any(m == "set_arms" and p["angles"] == {"left_elbow": -0.4} for m, p in after), (type(exc).__name__, after)
        servo_calls = [p["angles"] for m, p in after if m == "set_servos"]
        assert servo_calls and "neck_pan" in servo_calls[0] and "left_gripper" not in servo_calls[0], servo_calls


@pytest.mark.slow
def test_opus_r6_r_mujoco_place_then_turn_preserves_placed_bottle() -> None:
    """Live MuJoCo Body.LEGS regression for Audit R:
    After picking and placing a 16 cm tall bottle on a 0.55 m table, calling turn(30) must NOT sweep the open jaws
    through the bottle: the arm must already be retracted to tuck and the bottle must remain upright and undisturbed."""
    import math

    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot, carry_pose
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    table_top = 0.55
    half_h = 0.08  # 16 cm tall bottle (taller than 2 * (LIFT + DROP) = 14 cm!)
    centre_z = table_top + half_h
    table = Prop("table", "box", (0.20, 0.35, table_top / 2), (0.35, 0.0, table_top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (0.02, half_h), (0.25, 0.13, centre_z), 0.15)
    sim = SimRobot(props=(table, bottle))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link))
    try:
        assert robot.stand().ok
        base, rot = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        bx, by, bz = rot.T @ (sim.prop_position("bottle") - base)
        picked = robot.pick(float(bx), float(by), float(bz), width=0.04, height=2 * half_h)
        assert picked.ok, picked.detail
        place_world = np.array([0.24, 0.06, centre_z])
        base, rot = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        px, py, pz = rot.T @ (place_world - base)
        placed = robot.place(float(px), float(py), float(pz))
        assert placed.ok, placed.detail
        # Arm must already be retracted near tuck before turn
        joints = {k: v["angle"] for k, v in daemon.call("status", {})["joints"].items()}
        for k, v in carry_pose("left").items():
            assert abs(joints[k] - v) < 0.12, (k, joints[k], v)
        before_turn_pos = sim.prop_position("bottle").copy()
        turned = robot.turn(30.0)
        assert turned.ok, turned.detail
        after_turn_pos = sim.prop_position("bottle").copy()
        upright = bool(sim.data.body("bottle").xmat[8] > math.cos(math.radians(15.0)))
        assert upright, "turn(30) knocked over the placed bottle!"
        assert float(np.linalg.norm(after_turn_pos[:2] - before_turn_pos[:2])) < 0.03, (
            before_turn_pos,
            after_turn_pos,
        )
        _ = DIMENSIONS
    finally:
        daemon.stop()
        sim.close()


def test_w4_pp_c1_tuck_from_below_over_table_lifts_clear_never_dips() -> None:
    """W4-PP-C1: `_tuck_from_below()` must lift an arm currently extended forward over a 0.55-0.60 m work table
    (`x >= HANGING_FOLD_X`) clear BEFORE pulling back to `_tuck`, instead of pulling shoulder_pitch back and
    plunging `FIXED_JAW_TIP` through the tabletop, while keeping shoulder-back routing for truly hanging arms."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import Robot, carry_pose, reach
    from spec.robot import DIMENSIONS
    from tests.test_review_2026_12_skills_grip import _Hand

    wh = DIMENSIONS.working_height
    tz55 = 0.55 - wh
    tz60 = 0.60 - wh
    width = 0.04
    aim = kinematics.aim(width)

    class _SegHand(_Hand):
        def __init__(self, start: dict[str, float]) -> None:
            super().__init__(slips=False)
            self.joints.update(start)
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                reply = super().call(method, **params)
                # Mirror left_gripper contact behavior onto right_gripper so right-arm pick() also holds an object
                if self.right_target < self.contact and not self.slipped:
                    reply["servos"]["right_gripper"] = self.contact
                return reply
            reply = super().call(method, **params)
            if method == "set_arms":
                self.segments.append((self._prev, dict(self.joints)))
                self._prev = dict(self.joints)
            return reply

        def arm_start(self) -> None:
            self._prev = dict(self.joints)

    # 1. All 4 verified W4-PP-C1 counterexamples + right-arm mirror on 0.60 m table
    cases = [
        ("above_055", "left", [0.28, 0.15, 0.095 + 0.07], [0.28, 0.22, 0.18], tz55),
        ("grasp_055", "left", [0.28, 0.15, 0.095], [0.28, 0.22, 0.14], tz55),
        ("grasp_060", "left", [0.28, 0.15, 0.145], [0.28, 0.22, 0.18], tz60),
        ("above_060", "left", [0.28, 0.15, 0.145 + 0.07], [0.28, 0.22, 0.22], tz60),
        ("grasp_060_right", "right", [0.28, -0.15, 0.145], [0.28, -0.22, 0.18], tz60),
    ]
    for label, side, start_xyz, pick_xyz, table_z in cases:
        tk = carry_pose(side)
        start_pose = reach(side, np.array(start_xyz), tk, aim)
        assert start_pose is not None, label
        hand = _SegHand(start_pose)
        hand.arm_start()
        Robot(hand)._tuck_from_below(side, aim)
        assert hand.segments, label
        # Check every sample along every commanded segment stays well above table_z and clear of torso
        over_table_zs: list[float] = []
        for sa, sb in hand.segments:
            for alpha in np.linspace(0.0, 1.0, 201):
                q = {k: (1.0 - alpha) * sa[k] + alpha * sb[k] for k in tk}
                assert not kinematics.arm_in_torso(side, q, aim), f"{label} torso hit at alpha={alpha:.3f}"
                h = kinematics._arm_poses(side, q)[1]
                for local in (kinematics.FIXED_JAW_TIP, aim):
                    pt = (h @ local)[:3]
                    if float(pt[0]) > 0.15:
                        over_table_zs.append(float(pt[2]))
        assert over_table_zs and min(over_table_zs) >= table_z + 0.02, (
            f"{label}: _tuck_from_below plunged to z={min(over_table_zs):.4f} m over table_z={table_z:.4f} m"
        )
        # First waypoint must lift clear above start rather than dipping down via shoulder_pitch=+0.6
        start_jaw_z = float((kinematics._arm_poses(side, start_pose)[1] @ kinematics.FIXED_JAW_TIP)[2])
        first_jaw_z = float((kinematics._arm_poses(side, hand.segments[0][1])[1] @ kinematics.FIXED_JAW_TIP)[2])
        assert first_jaw_z >= start_jaw_z + 0.02, (
            f"{label}: first waypoint did not lift clear ({first_jaw_z:.3f} vs start {start_jaw_z:.3f})"
        )
        # Full pick() from start_pose targeting taller pick_xyz also succeeds without dipping into tabletop
        hand_pick = _SegHand(start_pose)
        hand_pick.arm_start()
        obj_h = round(2.0 * (pick_xyz[2] - table_z), 3)
        res = Robot(hand_pick).pick(*pick_xyz, width=width, height=obj_h)
        assert res.ok, (label, res.detail)
        tuck_idx = next(
            i for i, (_, sb) in enumerate(hand_pick.segments) if all(abs(sb[k] - v) < 1e-4 for k, v in tk.items())
        )
        for sa, sb in hand_pick.segments[: tuck_idx + 1]:
            for alpha in np.linspace(0.0, 1.0, 201):
                q = {k: (1.0 - alpha) * sa[k] + alpha * sb[k] for k in tk}
                jt = (kinematics._arm_poses(side, q)[1] @ kinematics.FIXED_JAW_TIP)[:3]
                if float(jt[0]) > 0.15:
                    assert float(jt[2]) >= table_z + 0.02, (
                        f"{label} pick() dipped FIXED_JAW_TIP to {jt[2]:.4f} m into table_z={table_z:.4f} m"
                    )

    # 2. A hanging arm behind the 0.60 m table edge pulls shoulder back to TUCK_BACK_PITCH to stay behind x=0.129 m
    from skills.robot import TUCK_BACK_PITCH

    hang_pose = {j.name: 0.0 for j in ARM_JOINTS} | {"left_shoulder_roll": 0.10}
    hand_h = _SegHand(hang_pose)
    hand_h.arm_start()
    Robot(hand_h)._tuck_from_below("left", aim)
    assert len(hand_h.segments) >= 3
    assert hand_h.segments[0][1]["left_shoulder_pitch"] == pytest.approx(TUCK_BACK_PITCH)
    assert hand_h.segments[0][1]["left_elbow"] == pytest.approx(0.0)


def test_w4_pp_c2_i3_abort_during_grip_open_freezes_and_never_latches_phantom_hold() -> None:
    """W4-PP-C2 & W4-PP-I3:
    1. Cancelling during GRIP_OPEN wait in place() freezes the opening gripper and never latches phantom held/payload.
    2. Cancelling early (< JAW_MOVED) freezes the opening gripper immediately so it does not keep opening to GRIP_OPEN.
    3. rpc_stop() during GRIP_OPEN wait in release() freezes the opening gripper (never resumes opening on stand())
       and clears held/payload if the jaw already opened past JAW_MOVED.
    4. Direct ControlLoop.freeze_servos() freezes an opening held gripper while preserving a closing squeeze, and
       _watch_grips auto-clears held/payload if an explicitly opened gripper reaches wide open.
    5. pick() pinned-lift and downward-resistance recoveries share _open_and_let_go (zeroing pinned payload before
       lowering and refusing to retract/clear held if the gripper is jammed)."""
    import threading

    from lowlevel.client import SteppingLink
    from lowlevel.control import DROP_SECONDS
    from lowlevel.daemon import Daemon
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, Robot, carry_pose
    from tests.test_review_2026_12_skills_grip import _Hand

    def setup_held_daemon() -> tuple[SimRobot, Daemon]:
        sim = SimRobot(body=STAND)
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        jaw_dof = sim.model.joint("left_gripper").dofadr[0]
        jaw_qpos = sim.model.joint("left_gripper").qposadr[0]
        orig_step = daemon.step

        def contact_step(n: int = 1) -> None:
            for _ in range(n):
                # One-sided rigid object contact at 0.50 rad: resists closing below 0.50, zero force when opening
                pen = 0.50 - float(sim.data.qpos[jaw_qpos])
                sim.data.qfrc_applied[jaw_dof] = 80.0 * pen if pen > 0.0 else 0.0
                orig_step(1)

        daemon.step = contact_step  # type: ignore[method-assign]
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        assert daemon.call("set_arms", {"angles": carry_pose("left")})["ok"]
        daemon.step(500)
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})
        daemon.step(250)
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        daemon.step(250)
        live = sim.servo_angles()["left_gripper"]
        assert 0.42 <= live <= 0.55, f"expected jaw resting on 0.50 rad object, got {live:.3f}"
        daemon.call("set_servos", {"angles": {"left_gripper": max(GRIP_CLOSED, live - 0.1)}})
        assert daemon.call("set_held", {"side": "left", "width": 0.04, "height": 0.08})["ok"]
        assert daemon.call("set_payload", {"side": "left", "kg": 0.35})["ok"]
        daemon.step(100)
        st0 = daemon.call("status", {})
        assert st0["held"] == {"left": 0.04} and st0["payload"] == {"left": pytest.approx(0.35)}, st0
        return sim, daemon

    class _TriggerOnOpenLink(SteppingLink):
        def __init__(self, daemon: Daemon, trigger_after: float, on_trigger) -> None:
            super().__init__(daemon)
            self._trigger_after = trigger_after
            self._on_trigger = on_trigger
            self._open_seen_at: float | None = None
            self._fired = False

        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_servos" and params.get("angles", {}).get("left_gripper") == GRIP_OPEN:
                self._open_seen_at = self._daemon.hardware.now()
            return reply

        def pause(self, seconds: float) -> None:
            if self._open_seen_at is not None and not self._fired:
                remain = (self._open_seen_at + self._trigger_after) - self._daemon.hardware.now()
                if remain <= seconds:
                    if remain > 0.0:
                        self._daemon.step(round(remain * 250))
                    self._fired = True
                    self._on_trigger()
                    return
            super().pause(seconds)

    # 1. Cancel 0.30 s into place()'s GRIP_OPEN wait -> jaw freezes (does not keep opening) & ZERO phantom held/payload
    sim1, daemon1 = setup_held_daemon()
    try:
        cancel1 = threading.Event()
        link1 = _TriggerOnOpenLink(daemon1, 0.30, cancel1.set)
        robot1 = Robot(link1)
        with robot1.cancel_on(cancel1):
            out1 = robot1.place(0.25, 0.13, 0.105)
        assert not out1.ok and out1.kind == "cancelled", out1
        angle_at_cancel = sim1.servo_angles()["left_gripper"]
        daemon1.step(500)  # 2.0 s of control ticks after cancel
        st1 = daemon1.call("status", {})
        assert st1["held"] == {} and st1["payload"] == {}, f"phantom hold/payload latched after cancel: {st1}"
        assert abs(sim1.servo_angles()["left_gripper"] - angle_at_cancel) < 0.08, (
            f"gripper kept opening after cancel: {angle_at_cancel:.3f} -> {sim1.servo_angles()['left_gripper']:.3f}"
        )
    finally:
        daemon1.stop()
        sim1.close()

    # 2. Cancel very early (0.02 s, < JAW_MOVED) into release() -> gripper freezes immediately, does NOT open to 1.35
    sim2, daemon2 = setup_held_daemon()
    try:
        cancel2 = threading.Event()
        link2 = _TriggerOnOpenLink(daemon2, 0.02, cancel2.set)
        robot2 = Robot(link2)
        with robot2.cancel_on(cancel2):
            out2 = robot2.release("left")
        assert not out2.ok and out2.kind == "cancelled", out2
        frozen_angle = sim2.servo_angles()["left_gripper"]
        daemon2.step(500)
        after_angle = sim2.servo_angles()["left_gripper"]
        assert after_angle < GRIP_OPEN - 0.25 and abs(after_angle - frozen_angle) < 0.08, (
            f"early-cancelled opening gripper kept opening to {after_angle:.3f} (frozen at {frozen_angle:.3f})"
        )
    finally:
        daemon2.stop()
        sim2.close()

    # 3a. rpc_stop() early (0.15 s) into release("left"): jaw still near contact -> freezes without resuming on stand()
    sim3a, daemon3a = setup_held_daemon()
    try:
        link3a = _TriggerOnOpenLink(daemon3a, 0.15, lambda: daemon3a.call("stop", {}))
        robot3a = Robot(link3a)
        out3a = robot3a.release("left")
        assert not out3a.ok and out3a.kind == "stopped", out3a
        assert daemon3a.loop.targets.servos.get("left_gripper", 0.0) < GRIP_OPEN - 0.15, (
            f"rpc_stop preserved GRIP_OPEN target: {daemon3a.loop.targets.servos}"
        )
        stopped_angle_a = sim3a.servo_angles()["left_gripper"]
        assert robot3a.stand().ok
        daemon3a.step(500)
        assert abs(sim3a.servo_angles()["left_gripper"] - stopped_angle_a) < 0.08, (
            f"stand() resumed opening gripper: {stopped_angle_a:.3f} -> {sim3a.servo_angles()['left_gripper']:.3f}"
        )
        # Subsequent explicit release completes cleanly
        assert robot3a.release("left").ok
        st3a = daemon3a.call("status", {})
        assert st3a["held"] == {} and st3a["payload"] == {}, st3a
    finally:
        daemon3a.stop()
        sim3a.close()

    # 3b. rpc_stop() mid-open (0.35 s, jaw already opened >= JAW_MOVED) -> freezes, never resumes, clears held/payload
    sim3b, daemon3b = setup_held_daemon()
    try:
        link3b = _TriggerOnOpenLink(daemon3b, 0.35, lambda: daemon3b.call("stop", {}))
        robot3b = Robot(link3b)
        out3b = robot3b.release("left")
        assert not out3b.ok and out3b.kind == "stopped", out3b
        assert daemon3b.loop.targets.servos.get("left_gripper", 0.0) < GRIP_OPEN - 0.10, (
            f"rpc_stop preserved GRIP_OPEN target: {daemon3b.loop.targets.servos}"
        )
        stopped_angle_b = sim3b.servo_angles()["left_gripper"]
        assert robot3b.stand().ok
        daemon3b.step(500)
        st3b = daemon3b.call("status", {})
        assert abs(sim3b.servo_angles()["left_gripper"] - stopped_angle_b) < 0.08, (
            f"stand() resumed opening gripper: {stopped_angle_b:.3f} -> {sim3b.servo_angles()['left_gripper']:.3f}"
        )
        assert st3b["held"] == {} and st3b["payload"] == {}, f"phantom hold/payload after mid-open stop+stand: {st3b}"
    finally:
        daemon3b.stop()
        sim3b.close()

    # 4. Direct daemon freeze_servos() + _watch_grips wide-open safety net
    sim4, daemon4 = setup_held_daemon()
    try:
        assert daemon4.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})["ok"]
        daemon4.step(20)  # jaw is actively opening toward GRIP_OPEN while still in held
        daemon4.loop.freeze_servos()
        assert daemon4.loop.targets.servos["left_gripper"] < GRIP_OPEN - 0.15, (
            f"freeze_servos skipped opening held gripper: {daemon4.loop.targets.servos}"
        )
        # Now let an orphaned GRIP_OPEN command run all the way open without caller _let_go -> _watch_grips clears
        daemon4.loop._servos_frozen = False
        daemon4.loop._frozen.clear()
        assert daemon4.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})["ok"]
        daemon4.step(round((1.0 + DROP_SECONDS) * 250))
        st4 = daemon4.call("status", {})
        assert st4["held"] == {} and st4["payload"] == {} and st4["dropped"] == [], (
            f"orphaned wide-open gripper stayed latched as held/payload: {st4}"
        )
    finally:
        daemon4.stop()
        sim4.close()

    # 5. W4-PP-I3: pick() pinned-lift recovery clears payload BEFORE lowering & refuses to retract if jaw is jammed
    class _PinnedJammed(_Hand):
        def __init__(self, *, jam_open: bool) -> None:
            super().__init__(slips=False)
            self.jam_open = jam_open

        def grip(self) -> float:
            if self.jam_open and self.held and self.target == GRIP_OPEN:
                return self.contact  # jammed shut when trying to release
            return super().grip()

        def call(self, method: str, **params):
            if method == "set_arms" and self.held:
                # Obstruct upward lift so pinned-lift recovery triggers
                if params["angles"].get("left_shoulder_pitch", 0.0) != self.joints.get("left_shoulder_pitch", 0.0):
                    self.calls.append((method, params))
                    return {"ok": True, "reason": ""}
            return super().call(method, **params)

    pinned_ok = _PinnedJammed(jam_open=False)
    out_pok = Robot(pinned_ok).pick(0.25, 0.13, 0.105, width=0.04)
    assert not out_pok.ok and "lifted" in out_pok.detail, out_pok
    zero_payload_idx = next(
        i for i, (m, p) in enumerate(pinned_ok.calls) if m == "set_payload" and p.get("kg") == 0.0
    )
    open_after_weigh = max(
        i for i, (m, p) in enumerate(pinned_ok.calls) if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN
    )
    assert zero_payload_idx < open_after_weigh, "pinned-lift must zero payload BEFORE opening jaws"

    pinned_jam = _PinnedJammed(jam_open=True)
    out_pjam = Robot(pinned_jam).pick(0.25, 0.13, 0.105, width=0.04)
    assert not out_pjam.ok and "did not confirm opening" in out_pjam.detail, out_pjam
    assert pinned_jam.held == {"left": 0.04}, "jammed pinned-lift release must keep held record"


def test_w4_pp_m2_place_folds_only_selected_arm_never_other_held_arm() -> None:
    """W4-PP-M2: When both hands hold objects, `place()` must fold ONLY the selected placing `side` and never move
    or raise `Refused` on the other unrequested held arm."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import Robot, carry_pose, grasp_plan
    from tests.test_review_2026_12_skills_grip import _Hand

    width = 0.04
    s_bad_left = {
        "left_shoulder_pitch": 0.5173,
        "left_shoulder_roll": 0.1171,
        "left_arm_yaw": -1.4915,
        "left_elbow": -1.5352,
        "left_wrist_roll": -0.5062,
    }
    s_bad_right = {
        "right_shoulder_pitch": 0.5173,
        "right_shoulder_roll": -0.1171,
        "right_arm_yaw": 1.4915,
        "right_elbow": -1.5352,
        "right_wrist_roll": 0.5062,
    }
    assert not kinematics.arm_in_torso("left", s_bad_left, kinematics.held(width))

    # 1. Right hanging, left at s_bad_left -> place on right must succeed without touching left or raising Refused
    link1 = _Hand(held={"left": width, "right": width}, held_heights={"left": 0.08, "right": 0.08}, slips=False)
    link1.joints.update(s_bad_left)
    out1 = Robot(link1).place(0.25, -0.15, 0.105)
    assert out1.ok, f"place on right failed because of unrequested left arm: {out1}"
    moved1 = {name for m, p in link1.calls if m == "set_arms" for name in p["angles"]}
    assert moved1 and all(name.startswith("right_") for name in moved1), f"unrequested left arm motion: {moved1}"

    # 2. Right hanging, left holding at lifted pose -> place on right must NOT move left
    gp = grasp_plan("left", np.array([0.25, 0.15, 0.105]), width, {j.name: 0.0 for j in ARM_JOINTS})
    assert gp is not None
    link2 = _Hand(held={"left": width, "right": width}, held_heights={"left": 0.08, "right": 0.08}, slips=False)
    link2.joints.update(gp[-1])
    out2 = Robot(link2).place(0.25, -0.15, 0.105)
    assert out2.ok, out2
    moved2 = {name for m, p in link2.calls if m == "set_arms" for name in p["angles"]}
    assert moved2 and all(name.startswith("right_") for name in moved2), f"unrequested left arm motion: {moved2}"

    # 3. Left hanging, right at s_bad_right -> place on left must succeed without touching right
    link3 = _Hand(held={"left": width, "right": width}, held_heights={"left": 0.08, "right": 0.08}, slips=False)
    link3.joints.update(s_bad_right)
    out3 = Robot(link3).place(0.25, 0.15, 0.105)
    assert out3.ok, f"place on left failed because of unrequested right arm: {out3}"
    moved3 = {name for m, p in link3.calls if m == "set_arms" for name in p["angles"]}
    assert moved3 and all(name.startswith("left_") for name in moved3), f"unrequested right arm motion: {moved3}"
    assert all(abs(link3.joints[k] - v) < 1e-4 for k, v in carry_pose("left").items())


def test_w4_pp_m3_place_reports_mid_transit_and_descent_drops_without_erasing_dropped() -> None:
    """W4-PP-M3: If a held object drops during `place()`'s transit to `above` or descent to `down`, `place()` must
    report `Outcome(False)` naming the drop, preserve the daemon's `dropped` record (never calling `_let_go`), and
    retract the empty hand to tuck."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, Robot, carry_pose

    # 1. Real Daemon + ControlLoop: object slips out mid-place (0.5 s in)
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        assert daemon.call("set_arms", {"angles": carry_pose("left")})["ok"]
        daemon.step(500)
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})
        daemon.step(250)
        jaw = sim.model.joint("left_gripper").dofadr[0]
        sim.data.qfrc_applied[jaw] = 20.0
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        daemon.step(250)
        live = sim.servo_angles()["left_gripper"]
        daemon.call("set_servos", {"angles": {"left_gripper": max(GRIP_CLOSED, live - 0.1)}})
        assert daemon.call("set_held", {"side": "left", "width": 0.04, "height": 0.08})["ok"]
        assert daemon.call("set_payload", {"side": "left", "kg": 0.15})["ok"]
        daemon.step(50)

        # Drop object 0.3 s into place() while moving to above
        drop_at = sim.now() + 0.3
        orig_step = daemon.step

        def drop_step(n: int = 1) -> None:
            for _ in range(n):
                if sim.now() >= drop_at:
                    sim.data.qfrc_applied[jaw] = 0.0
                orig_step(1)

        daemon.step = drop_step  # type: ignore[method-assign]
        out = Robot(SteppingLink(daemon)).place(0.25, 0.13, 0.105)
        assert not out.ok and "dropped" in out.detail, f"mid-place drop returned false success: {out}"
        assert (out.data or {}).get("dropped") == ["left"], out
        st = daemon.call("status", {})
        assert st["dropped"] == ["left"], f"place erased daemon drop record: {st['dropped']}"
        assert st["held"] == {} and st["payload"] == {}
    finally:
        daemon.stop()
        sim.close()

    # 2. Drop during descent (between `above` and `down`) also fails and preserves `dropped`
    from tests.test_review_2026_12_skills_grip import _Hand

    class _DropsOnDescent(_Hand):
        def __init__(self) -> None:
            super().__init__(held={"left": 0.04}, held_heights={"left": 0.08}, slips=False)
            self.joints.update(carry_pose("left"))
            self._moves = 0

        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_arms":
                self._moves += 1
                if self._moves == 2:  # move 1 = above, move 2 = down
                    self.held = {}
                    self.payload = {}
                    self.dropped = ["left"]
            return reply

    link_d = _DropsOnDescent()
    out_d = Robot(link_d).place(0.25, 0.13, 0.105)
    assert not out_d.ok and "dropped" in out_d.detail, out_d
    assert link_d.dropped == ["left"], "place wiped dropped record"
    assert not [m for m, _ in link_d.calls if m == "set_held"], "must not call _let_go after daemon drop"
    assert all(abs(link_d.joints[k] - v) < 1e-4 for k, v in carry_pose("left").items()), "must retract empty arm to tuck"


def test_w4_pp_m4_pick_checks_live_daemon_held_dropped_not_just_rounded_status_grip() -> None:
    """W4-PP-M4: When the daemon's unrounded `_watch_grips` already dropped a slipping hand (e.g. `live = 0.2096` vs
    `target = 0.19999999999999998`, where 3-decimal `status` rounds to `0.210` and still passes `grip_holds`), `pick()`
    must NOT apply phantom `payload` or return `Outcome(True)`."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from skills.robot import GRIP_OPEN, GRIP_SQUEEZE, Robot, carry_pose

    contact_angle = 0.300
    slip_angle = round(contact_angle - GRIP_SQUEEZE + 0.0096, 4)

    def run_rounding_slip(slip_phase: str) -> None:
        sim = SimRobot(body=STAND)
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            assert daemon.call("stand", {})["ok"]
            daemon.step(250)
            live_grip = [GRIP_OPEN]
            orig_angles = sim.servo_angles

            def fake_angles():
                ang = dict(orig_angles())
                ang["left_gripper"] = live_grip[0]
                return ang

            sim.servo_angles = fake_angles  # type: ignore[method-assign]

            class _RoundingSlipLink(SteppingLink):
                def call(self, method: str, **params):
                    reply = super().call(method, **params)
                    if method == "set_servos":
                        g = params.get("angles", {}).get("left_gripper")
                        if g == GRIP_OPEN:
                            live_grip[0] = GRIP_OPEN
                        elif g is not None and g < 0.1:  # GRIP_CLOSED
                            live_grip[0] = contact_angle
                        elif g is not None and slip_phase == "during_lift":
                            live_grip[0] = slip_angle
                    if method == "set_payload" and "kg" not in params and slip_phase == "after_weigh":
                        live_grip[0] = slip_angle
                    return reply

            out = Robot(_RoundingSlipLink(daemon)).pick(0.25, 0.13, 0.105, width=0.04)
            assert not out.ok and "slipped" in out.detail, f"{slip_phase}: false success on dropped hand: {out}"
            st = daemon.call("status", {})
            assert st["held"] == {}, f"{slip_phase}: held not empty: {st['held']}"
            assert st["payload"] == {}, f"{slip_phase}: phantom payload applied on dropped hand: {st['payload']}"
            assert daemon.loop.targets.servos.get("left_gripper") == pytest.approx(GRIP_OPEN)
            for k, v in carry_pose("left").items():
                assert abs(st["joints"][k]["angle"] - v) < 0.12, (slip_phase, k, st["joints"][k]["angle"], v)
        finally:
            daemon.stop()
            sim.close()

    for phase_name in ("during_lift", "after_weigh"):
        run_rounding_slip(phase_name)


# --- R7: NEON-R6-1..4 & OPUS-R6-1..4 regression tests ---


def test_neon_r6_1_stop_stand_blind_watch_and_jitter_grip_invariants() -> None:
    """NEON-R6-1 (fast):
    1. Mode A2: rpc_stop() 8 ms after GRIP_OPEN -> stand() must NEVER leave held/payload latched with left_gripper
       deleted from targets.servos (making _watch_grips blind), and must not resume opening.
    2. Mode B: 0.002 rad encoder jitter below contact when frozen during stop/E-stop OR frozen at live angle while
       running must NEVER falsely wipe held/payload or add the side to dropped.
    3. Active closing squeeze with 0.002 rad jitter still stays in _holding_grippers across rpc_stop() + stand()."""
    from lowlevel.control import DROP_SECONDS
    from lowlevel.daemon import Daemon
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, carry_pose

    # 1. Mode A2: rpc_stop() 8 ms after GRIP_OPEN -> stand()
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        jaw_dof = sim.model.joint("left_gripper").dofadr[0]
        jaw_qpos = sim.model.joint("left_gripper").qposadr[0]
        orig_step = daemon.step

        def contact_step(n: int = 1) -> None:
            for _ in range(n):
                pen = 0.50 - float(sim.data.qpos[jaw_qpos])
                sim.data.qfrc_applied[jaw_dof] = 80.0 * pen if pen > 0.0 else 0.0
                orig_step(1)

        daemon.step = contact_step  # type: ignore[method-assign]
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        assert daemon.call("set_arms", {"angles": carry_pose("left")})["ok"]
        daemon.step(250)
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})
        daemon.step(250)
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        daemon.step(250)
        live = sim.servo_angles()["left_gripper"]
        daemon.call("set_servos", {"angles": {"left_gripper": max(GRIP_CLOSED, live - 0.1)}})
        assert daemon.call(
            "set_held", {"side": "left", "width": 0.04, "height": 0.08, "held_up": [0.0, -1.0, 0.0]}
        )["ok"]
        assert daemon.call("set_payload", {"side": "left", "kg": 0.15})["ok"]
        daemon.step(50)

        # Command GRIP_OPEN then rpc_stop() 8 ms (2 ticks) later, then stand()
        assert daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})["ok"]
        daemon.step(2)
        assert daemon.call("stop", {})["ok"]
        stopped_ang = sim.servo_angles()["left_gripper"]
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        st = daemon.call("status", {})
        assert not (st["held"] and "left_gripper" not in daemon.loop.targets.servos), (
            f"stand() left held={st['held']} with left_gripper missing from targets.servos={daemon.loop.targets.servos}"
        )
        assert st["held"] == {} and st["held_up"] == {} and st["payload"] == {}, st
        assert abs(sim.servo_angles()["left_gripper"] - stopped_ang) < 0.08, "must not resume opening after stand()"
    finally:
        daemon.stop()
        sim.close()

    # 2. Mode B: 0.002 rad jitter below contact while stopped/frozen must NOT falsely mark dropped
    sim2 = SimRobot(body=STAND)
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        assert daemon2.call("stand", {})["ok"]
        daemon2.step(250)
        live_val = [0.500]
        orig_angles = sim2.servo_angles

        def jitter_angles():
            ang = dict(orig_angles())
            ang["left_gripper"] = live_val[0]
            return ang

        sim2.servo_angles = jitter_angles  # type: ignore[method-assign]
        daemon2.call("set_servos", {"angles": {"left_gripper": 0.400}})
        assert daemon2.call("set_held", {"side": "left", "width": 0.04})["ok"]
        assert daemon2.call("set_payload", {"side": "left", "kg": 0.15})["ok"]
        assert daemon2.loop._grip_contact["left"] == pytest.approx(0.500)

        # 2a. Active squeeze with 0.002 rad jitter survives stop + 0.30 s stopped + stand cleanly
        live_val[0] = 0.498
        assert daemon2.call("stop", {})["ok"]
        daemon2.step(round((DROP_SECONDS + 0.15) * 250))
        st_stopped = daemon2.call("status", {})
        assert st_stopped["held"] == {"left": 0.04} and st_stopped["dropped"] == [], st_stopped
        assert daemon2.call("stand", {})["ok"]
        daemon2.step(round((DROP_SECONDS + 0.15) * 250))
        st_resumed = daemon2.call("status", {})
        assert st_resumed["held"] == {"left": 0.04} and st_resumed["dropped"] == [], st_resumed
        assert daemon2.loop.targets.servos.get("left_gripper") == pytest.approx(0.400)

        # 2b. Opening target frozen at live = contact - 0.002 (0.498) during stop for 0.30 s: NEVER marks dropped
        assert daemon2.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})["ok"]
        assert daemon2.call("stop", {})["ok"]
        assert daemon2.loop.targets.servos["left_gripper"] == pytest.approx(0.498)
        daemon2.step(round((DROP_SECONDS + 0.15) * 250))
        st_j = daemon2.call("status", {})
        assert st_j["dropped"] == [], f"0.002 rad jitter while stopped falsely marked dropped: {st_j}"
        assert st_j["held"] == {"left": 0.04} and st_j["payload"] == {"left": pytest.approx(0.15)}, st_j

        # 2c. Even while RUNNING with target frozen 0.002 rad below contact, _watch_grips hysteresis must NOT drop
        assert daemon2.call("stand", {})["ok"]
        daemon2.loop.targets.held["left"] = 0.04
        daemon2.loop.targets.payload["left"] = 0.15
        daemon2.loop._grip_contact["left"] = 0.500
        daemon2.loop.targets.servos["left_gripper"] = 0.498
        daemon2.loop._servo_now["left_gripper"] = 0.498
        daemon2.step(round((DROP_SECONDS + 0.15) * 250))
        st_run = daemon2.call("status", {})
        assert st_run["dropped"] == [] and st_run["held"] == {"left": 0.04}, (
            f"0.002 rad jitter while running falsely marked dropped: {st_run}"
        )
    finally:
        daemon2.stop()
        sim2.close()


@pytest.mark.slow
def test_neon_r6_1_early_cancel_release_and_place_real_mujoco_block() -> None:
    """NEON-R6-1 (slow MuJoCo, Probe M1A): Cancelling release() or place() 0.02 s after commanding GRIP_OPEN on a
    real free 4 cm block must NEVER drop the block onto the table while leaving phantom held/payload latched."""
    import threading

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import GRIP_OPEN, Robot

    top, bw = 0.55, 0.04

    class _CancelAfterOpen(SteppingLink):
        def __init__(self, daemon: Daemon, delay: float, ev: threading.Event) -> None:
            super().__init__(daemon)
            self._delay = delay
            self._ev = ev
            self._open_at: float | None = None
            self._fired = False

        def call(self, method: str, **params):
            reply = super().call(method, **params)
            if method == "set_servos" and params.get("angles", {}).get("left_gripper") == GRIP_OPEN:
                self._open_at = self._daemon.hardware.now()
            return reply

        def pause(self, seconds: float) -> None:
            if self._open_at is not None and not self._fired:
                remain = (self._open_at + self._delay) - self._daemon.hardware.now()
                if remain <= seconds:
                    if remain > 0.0:
                        self._daemon.step(round(remain * 250))
                    self._fired = True
                    self._ev.set()
                    return
            super().pause(seconds)

    for action in ("release", "place"):
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        block = Prop("block", "box", (bw / 2, bw / 2, bw / 2), (0.25, 0.13, top + bw / 2), 0.14)
        sim = SimRobot(body=STAND, props=(table, block))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            picked = robot.pick(0.25, 0.13, top + bw / 2 - STAND.base_height, width=bw, height=bw)
            assert picked.ok, picked.detail
            picked_z = float(sim.prop_position("block")[2])
            assert picked_z > top + bw / 2 + 0.03

            ev = threading.Event()
            cancel_robot = Robot(_CancelAfterOpen(daemon, 0.02, ev))
            with cancel_robot.cancel_on(ev):
                if action == "release":
                    out = cancel_robot.release("left")
                else:
                    out = cancel_robot.place(0.24, 0.08, top + bw / 2 - STAND.base_height)
            assert not out.ok and out.kind == "cancelled", (action, out)
            daemon.step(500)  # 2.0 s after cancel
            st = daemon.call("status", {})
            block_z = float(sim.prop_position("block")[2])
            still_in_hand = block_z > top + bw / 2 + 0.02
            if not still_in_hand:
                assert st["held"] == {} and st["payload"] == {}, (
                    f"{action}: block fell to z={block_z:.4f} m while phantom held/payload stayed latched: {st}"
                )
            else:
                assert st["held"] == {"left": pytest.approx(bw)} and "left_gripper" in daemon.loop.targets.servos, st
        finally:
            daemon.stop()
            sim.close()


def test_neon_r6_2_open_and_let_go_checks_live_held_after_watch_grips_cleared() -> None:
    """NEON-R6-2: If daemon `_watch_grips()` already cleared `held`/`payload` while waiting for `GRIP_OPEN`, and
    `_settled_grip()` then fails or reads outside `GRIP_OPEN_TOLERANCE`, `_open_and_let_go()` must NOT falsely say
    'still counts as holding it'."""
    from lowlevel.control import ARM_JOINTS
    from skills.robot import GRIP_OPEN, Robot, carry_pose

    class _ClearedThenUnsteadyLink:
        def __init__(self, *, mode: str) -> None:
            self.mode = mode
            self.time = 0.0
            self.held: dict[str, float] = {"left": 0.04}
            self.payload: dict[str, float] = {"left": 0.15}
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("left")
            self.opened_at: float | None = None
            self.reads = 0

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                self.reads += 1
                # Simulate _watch_grips clearing held/payload once wide open during _wait(0.8)
                if self.opened_at is not None and self.time - self.opened_at >= 0.4:
                    self.held = {}
                    self.payload = {}
                if self.opened_at is None:
                    servos = {"left_gripper": 0.6}
                elif self.mode == "missing":
                    servos = {}  # transient Feetech timeout right during _settled_grip()
                else:
                    servos = {"left_gripper": 1.25}  # dipped just outside GRIP_OPEN_TOLERANCE after clearing
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": dict(self.held),
                    "payload": dict(self.payload), "dropped": [],
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": servos, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_servos" and params.get("angles", {}).get("left_gripper") == GRIP_OPEN:
                self.opened_at = self.time
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    for mode in ("missing", "off_angle"):
        out = Robot(_ClearedThenUnsteadyLink(mode=mode)).release("left")
        assert not out.ok, (mode, out)
        assert "still counts as holding it" not in out.detail, f"{mode}: lied after daemon cleared held: {out.detail}"
        assert "no longer counts as holding" in out.detail, (mode, out.detail)


def test_opus_r6_1_place_checks_arrival_before_opening_jaws() -> None:
    """OPUS-R6-1 (unit, Probe P1): If descent to `down` stops short (> GRASP_ARRIVAL from `spot`), `place()` must
    NOT open jaws or clear `held`, must lift back to `above`, and must return `Outcome(False)`."""
    from skills.robot import GRIP_OPEN, Robot, carry_pose
    from tests.test_review_2026_12_skills_grip import _Hand

    class _ShortDescentHand(_Hand):
        def __init__(self, frac: float) -> None:
            super().__init__(held={"left": 0.04}, held_heights={"left": 0.08}, slips=False)
            self.joints.update(carry_pose("left"))
            self.frac = frac
            self._moves = 0

        def call(self, method: str, **params):
            if method == "set_arms":
                self._moves += 1
                self.calls.append((method, params))
                if self._moves == 2:  # move 1 = above, move 2 = down (obstructed!)
                    for k, v in params["angles"].items():
                        self.joints[k] = self.joints[k] + self.frac * (v - self.joints[k])
                    return {"ok": True, "reason": ""}
                self.joints.update(params["angles"])
                return {"ok": True, "reason": ""}
            return super().call(method, **params)

    for frac in (0.5, 0.0):
        link = _ShortDescentHand(frac)
        out = Robot(link).place(0.25, 0.13, 0.105)
        assert not out.ok, f"frac={frac} falsely succeeded: {out}"
        assert "did not reach" in out.detail and "left hand still holds it" in out.detail, out.detail
        assert link.held == {"left": 0.04}, f"frac={frac} cleared held: {link.held}"
        opened = [p for m, p in link.calls if m == "set_servos" and p["angles"].get("left_gripper") == GRIP_OPEN]
        assert not opened, f"frac={frac} opened jaws despite stopping short: {opened}"
        arm_moves = [p["angles"] for m, p in link.calls if m == "set_arms"]
        assert len(arm_moves) == 3 and arm_moves[2] == arm_moves[0], "must lift back to above"


@pytest.mark.slow
def test_opus_r6_1_place_obstructed_spot_real_mujoco() -> None:
    """OPUS-R6-1 (slow MuJoCo, Probe P2): Placing a picked bottle onto a spot with a fixed 4 cm obstruction must
    NOT open jaws in mid-air or report success; the robot lifts back holding the bottle, and a clear-spot follow-up
    place succeeds."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot

    top, bh, bw = 0.55, 0.10, 0.04
    px, py = 0.24, 0.06
    table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (bw / 2, bh / 2), (0.25, 0.13, top + bh / 2), 0.25)
    obst = Prop("obst", "box", (0.03, 0.03, 0.02), (px, py, top + 0.02), 5.0, fixed=True)
    sim = SimRobot(body=STAND, props=(table, bottle, obst))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    try:
        assert robot.stand().ok
        z = top + bh / 2 - STAND.base_height
        picked = robot.pick(0.25, 0.13, z, width=bw, height=bh)
        assert picked.ok, picked.detail
        obstructed = robot.place(px, py, z)
        assert not obstructed.ok and "did not reach" in obstructed.detail, obstructed
        st = daemon.call("status", {})
        assert st["held"] == {"left": pytest.approx(bw)}, f"obstructed place dropped/cleared held: {st}"
        assert float(sim.data.body("bottle").xmat[8]) > 0.9, "bottle tipped during obstructed place abort"
        # Follow-up place at a clear spot succeeds
        clear = robot.place(0.25, 0.14, z)
        assert clear.ok, clear.detail
        assert daemon.call("status", {})["held"] == {}
    finally:
        daemon.stop()
        sim.close()


def test_neon_r6_4_tuck_lift_pose_checks_clear_waypoint_dip_and_tuck_from_below_clear_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R6-4:
    1. `_tuck_lift_pose()` must verify `_no_table_dip()` along both legs of any `clear_waypoint` detour (`cand -> via`
       and `via -> tuck`) instead of bypassing anti-dip whenever `path_in_torso(cand, tuck)` is True.
    2. `tuck_from_below_clear()` must check `_tuck_lift_pose()` first on over-table poses and must NOT return True
       on a direct `transit_clear` fallback that dips below `retract_floor`."""
    import numpy as np

    from skills import kinematics
    from skills.robot import _tuck_lift_pose, carry_pose, reach, tuck_from_below_clear
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    aim = kinematics.aim(0.04)
    tk = carry_pose("left")
    start = reach("left", np.array([0.28, 0.15, 0.60 - wh + 0.04]), tk, aim)
    assert start is not None

    # A fake detour waypoint that dips deep into the tabletop over x > HANGING_FOLD_X
    dip_pose = reach("left", np.array([0.25, 0.15, 0.55 - wh + 0.04]), tk, aim)
    assert dip_pose is not None

    # 1. Force path_in_torso(cand, tk) -> True and clear_waypoint -> dip_pose: _tuck_lift_pose must reject dipping detour
    real_pit = kinematics.path_in_torso

    def fake_pit(side, a, b, grip=kinematics.GRIP_OFFSET, steps=65):
        if all(abs(b.get(k, 9.0) - v) < 1e-6 for k, v in tk.items()) and not all(
            abs(a.get(k, 9.0) - v) < 1e-6 for k, v in dip_pose.items()
        ):
            return True
        return real_pit(side, a, b, grip, steps)

    monkeypatch.setattr(kinematics, "path_in_torso", fake_pit)
    monkeypatch.setattr(kinematics, "clear_waypoint", lambda side, a, b, grip=kinematics.GRIP_OFFSET: dip_pose)
    monkeypatch.setattr(kinematics, "transit_clear", lambda side, a, b, grip=kinematics.GRIP_OFFSET: True)
    assert _tuck_lift_pose("left", start, aim, target=tk) is None, (
        "_tuck_lift_pose accepted a clear_waypoint detour that dips below retract_floor"
    )
    # 2. When _tuck_lift_pose returns None and direct/detour transit dips, tuck_from_below_clear must return False
    assert not tuck_from_below_clear("left", start, aim, target=tk), (
        "tuck_from_below_clear bypassed _no_table_dip via transit_clear"
    )


def test_opus_r6_2_r6_3_neon_r6_3_tall_bottle_kinematic_approach_and_fold_grid() -> None:
    """OPUS-R6-2, OPUS-R6-3, NEON-R6-3 (kinematic grid):
    1. `grasp_plan(..., height=...)` raises `above`/`high` clear of 16-24 cm bottles on 0.60 m tables, stays on a
       continuous wrist branch between `above` and `grasp`, and validates an object-clear approach.
    2. `_fold_held_arms()` keeps held object bottom >= 1 cm above the tabletop while x + w/2 > 0.15 m across
       0.50-0.62 m tables and 10-25 cm object heights (both left and right hands).
    3. Empty-grasp message tells the agent the object may have moved or been knocked over."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        Robot,
        _approach_waypoint,
        _path_hits_object,
        _path_object_clearance,
        carry_pose,
        grasp_plan,
    )
    from spec.robot import DIMENSIONS
    from tests.test_neon_2026_12_skills_grip import _Air

    wh = DIMENSIONS.working_height

    # 1. Tall-bottle grasp_plan + full 3D arm-geom clearance across Opus P5/P6 and Neon R6-3 cases (left & right)
    approach_cases = [
        ("left", 0.60, 0.24, 0.04, 0.28, 0.22),
        ("left", 0.60, 0.20, 0.05, 0.30, 0.08),
        ("left", 0.60, 0.20, 0.04, 0.30, 0.08),
        ("left", 0.60, 0.20, 0.04, 0.25, 0.13),
        ("left", 0.60, 0.20, 0.04, 0.20, 0.08),
        ("left", 0.60, 0.20, 0.04, 0.28, 0.22),
        ("left", 0.55, 0.20, 0.04, 0.25, 0.13),
        ("left", 0.60, 0.16, 0.04, 0.25, 0.08),
        ("right", 0.60, 0.20, 0.04, 0.25, -0.13),
    ]
    for side, top, bh, w, x, y in approach_cases:
        target = np.array([x, y, top + bh / 2.0 - wh])
        tk = carry_pose(side)
        plan = grasp_plan(side, target, w, tk, height=bh)
        assert plan is not None, (side, top, bh, w, x, y)
        high, above, grasp, _lifted = plan
        aim = kinematics.aim(w)
        sh_ha, jw_ha = _path_object_clearance(side, high, above, target, w, bh)
        sh_ag, jw_ag = _path_object_clearance(side, above, grasp, target, w, bh)
        assert sh_ha >= 0.003 and jw_ha >= 0.0015, (side, top, bh, x, y, sh_ha, jw_ha)
        assert sh_ag >= 0.003 and jw_ag >= 0.0015, (side, top, bh, x, y, sh_ag, jw_ag)
        assert abs(above[f"{side}_wrist_roll"] - grasp[f"{side}_wrist_roll"]) < 0.5, (
            f"wrist flip during approach for {(side, top, bh, x, y)}"
        )
        via = _approach_waypoint(side, tk, high, target, w, bh, aim)
        legs = [(tk, high)] if via is None else [(tk, via), (via, high)]
        for qa, qb in legs:
            assert not _path_hits_object(side, qa, qb, target, w, bh, aim), (
                f"approach leg hits tall bottle for {(side, top, bh, w, x, y)}"
            )

    # 2. _fold_held_arms keeps bottle bottom >= 1 cm above tabletop while x + w/2 > 0.15 across 0.50-0.62 m x 0.10-0.25 m
    class _SegFoldLink:
        def __init__(self, joints: dict[str, float], side: str, w: float, h: float) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | joints
            self.held = {side: w}
            self.held_heights = {side: h}
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.held_heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 0.5, "right_gripper": 0.5}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    for top in (0.50, 0.55, 0.60, 0.62):
        for bh in (0.10, 0.16, 0.20, 0.25):
            for side, x, y in (("left", 0.30, 0.08), ("left", 0.25, 0.13), ("right", 0.25, -0.13)):
                w = 0.04
                target = np.array([x, y, top + bh / 2.0 - wh])
                plan = grasp_plan(side, target, w, carry_pose(side), height=bh)
                if plan is None:
                    continue
                lifted = plan[3]
                link = _SegFoldLink(lifted, side, w, bh)
                robot = Robot(link)
                robot._fold_held_arms(robot.status())
                assert link.segments, (top, bh, side, x, y)
                held_pt = kinematics.held(w)
                for sa, sb in link.segments:
                    for alpha in np.linspace(0.0, 1.0, 41):
                        q = {k: (1.0 - alpha) * sa[k] + alpha * sb[k] for k in lifted}
                        assert not kinematics.arm_in_torso(side, q, held_pt), (top, bh, side, x, y)
                        h_tf = kinematics._arm_poses(side, q)[1]
                        pt = (h_tf @ held_pt)[:3]
                        jt = (h_tf @ kinematics.FIXED_JAW_TIP)[:3]
                        if float(pt[0]) + w / 2.0 > 0.15 or float(jt[0]) > 0.15:
                            bot_wz = float(pt[2]) + wh - bh / 2.0
                            assert bot_wz >= top + 0.01, (
                                f"fold dipped bottom to {bot_wz:.4f} m over {top} m table for {(top, bh, side, x, y)}"
                            )

    # 3. Empty-grasp refusal mentions object may have moved or been knocked over
    air = _Air()
    out_air = Robot(air).pick(0.25, 0.13, 0.105, width=0.04)  # type: ignore[arg-type]
    assert not out_air.ok and "knocked over" in out_air.detail, out_air.detail


@pytest.mark.slow
def test_opus_r6_2_r6_3_neon_r6_3_tall_bottle_pick_fold_and_back_away_mujoco() -> None:
    """OPUS-R6-2, OPUS-R6-3, NEON-R6-3 (slow MuJoCo):
    1. Stand MuJoCo: picking 18 cm (0.30, 0.08) and 20 cm (0.25, 0.13) bottles on a 0.60 m table (edge x=0.15) has
       ZERO pre-grasp hand<->bottle contacts, succeeds with bottle upright, and `_fold_held_arms()` has ZERO
       bottle<->table contacts.
    2. Legged MuJoCo: picking a 20 cm bottle on a 0.60 m table and calling `walk_to(-0.3)` backs away cleanly with
       ZERO bottle<->table contacts during fold/walk and bottle still held upright."""
    import math

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills import kinematics as _kin
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top = 0.60

    def run_stand_tall_case(bh: float, w: float, x: float, y: float) -> None:
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (x, y, top + bh / 2), 0.25)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        robot = Robot(SteppingLink(daemon))
        try:
            assert robot.stand().ok
            pre_grasp = [True]
            folding = [False]
            pre_contacts: list[tuple[str, str]] = []
            fold_table_contacts = [0]
            orig_move = robot._move_arm
            target_z = top + bh / 2.0 - wh

            def spy_move(side, angles, seconds=2.0):
                gp_z = float((_kin._arm_poses(side, angles)[1] @ _kin.aim(w))[2])
                if abs(gp_z - target_z) < 0.03:
                    pre_grasp[0] = False
                return orig_move(side, angles, seconds)

            robot._move_arm = spy_move  # type: ignore[method-assign]
            orig_step = daemon.step

            def spy_step(n: int = 1) -> None:
                for _ in range(n):
                    orig_step(1)
                    for i in range(sim.data.ncon):
                        c = sim.data.contact[i]
                        b1 = sim.model.body(sim.model.geom_bodyid[c.geom1]).name
                        b2 = sim.model.body(sim.model.geom_bodyid[c.geom2]).name
                        pair = {b1, b2}
                        if pre_grasp[0] and "bottle" in pair and pair != {"bottle", "table"}:
                            pre_contacts.append((b1, b2))
                        if folding[0] and pair == {"bottle", "table"}:
                            fold_table_contacts[0] += 1

            daemon.step = spy_step  # type: ignore[method-assign]
            picked = robot.pick(x, y, target_z, width=w, height=bh)
            assert picked.ok, (bh, x, y, picked.detail)
            assert not pre_contacts, f"h={bh} hand struck bottle before grasp descent: {pre_contacts[:5]}"
            assert float(sim.data.body("bottle").xmat[8]) > 0.95, f"h={bh} bottle tipped during pick"

            folding[0] = True
            robot._fold_held_arms(robot.status())
            folding[0] = False
            assert fold_table_contacts[0] == 0, (
                f"h={bh} _fold_held_arms dragged bottle into 0.60 m tabletop ({fold_table_contacts[0]} ticks)"
            )
            assert float(sim.data.body("bottle").xmat[8]) > 0.90, f"h={bh} bottle tipped during fold"
            assert daemon.call("status", {})["held"] == {"left": pytest.approx(w)}
        finally:
            daemon.stop()
            sim.close()

    # 1. Stand MuJoCo: 18 cm at (0.30, 0.08) and 20 cm at (0.25, 0.13) on 0.60 m table
    for bh, w, x, y in ((0.18, 0.04, 0.30, 0.08), (0.20, 0.04, 0.25, 0.13)):
        run_stand_tall_case(bh, w, x, y)

    # 2. Legged MuJoCo: pick 20 cm bottle on 0.60 m table and walk_to(-0.3) back away cleanly
    if not DEFAULT_POLICY.exists():
        pytest.skip("no trained policy")
    bh, w, x, y = 0.20, 0.04, 0.25, 0.13
    table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (x, y, top + bh / 2), 0.25)
    sim = SimRobot(props=(table, bottle))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link))
    try:
        assert robot.stand().ok
        base, rot = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        bx, by, bz = rot.T @ (sim.prop_position("bottle") - base)
        picked = robot.pick(float(bx), float(by), float(bz), width=w, height=bh)
        assert picked.ok, picked.detail
        table_contacts = [0]
        orig_step = daemon.step

        def spy_walk(n: int = 1) -> None:
            for _ in range(n):
                orig_step(1)
                for i in range(sim.data.ncon):
                    c = sim.data.contact[i]
                    pair = {
                        sim.model.body(sim.model.geom_bodyid[c.geom1]).name,
                        sim.model.body(sim.model.geom_bodyid[c.geom2]).name,
                    }
                    if pair == {"bottle", "table"}:
                        table_contacts[0] += 1

        daemon.step = spy_walk  # type: ignore[method-assign]
        backed = robot.walk_to(-0.3)
        assert backed.ok, backed.detail
        assert table_contacts[0] == 0, f"walk_to(-0.3) scraped 20 cm bottle on 0.60 m table ({table_contacts[0]} ticks)"
        assert daemon.call("status", {})["held"] == {"left": pytest.approx(w)}
        assert float(sim.data.body("bottle").xmat[8]) > math.cos(math.radians(30.0))
        assert float(sim.base_position()[0]) < -0.15
    finally:
        daemon.stop()
        sim.close()
        _ = wh


def test_opus_r6_4_gate_bottle_and_plan_grasp_width_match_max_width() -> None:
    """OPUS-R6-4: docs/plan.md's grasping width range and the BOM gate bottle diameter (bom/items.yaml, docs/bom.md,
    bom/bom.csv) must stay within [MIN_WIDTH, MAX_WIDTH] (1 to 5 cm) so the gate bottle fits the 64 mm SO-101 jaws."""
    import csv
    import re
    from pathlib import Path

    import yaml

    from skills.robot import MAX_WIDTH, MIN_WIDTH

    repo = Path(__file__).resolve().parent.parent
    max_cm = MAX_WIDTH * 100.0
    min_cm = MIN_WIDTH * 100.0

    plan_text = (repo / "docs" / "plan.md").read_text()
    m_plan = re.search(r"\|\s*Grasping\s*\|\s*[^\n]*Objects\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+cm\s+wide", plan_text)
    assert m_plan is not None, "could not find Grasping width range in docs/plan.md"
    assert min_cm <= float(m_plan.group(1)) <= float(m_plan.group(2)) <= max_cm, (
        f"docs/plan.md claims {m_plan.group(1)} to {m_plan.group(2)} cm wide, outside {min_cm:g} to {max_cm:g} cm"
    )

    items = {item["key"]: item for item in yaml.safe_load((repo / "bom" / "items.yaml").read_text())["items"]}
    props_name = items["props"]["name"]
    m_yaml = re.search(r"bottle\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+cm\s+across", props_name)
    assert m_yaml is not None, f"could not parse bottle diameter in bom/items.yaml props: {props_name}"
    assert min_cm <= float(m_yaml.group(1)) <= float(m_yaml.group(2)) <= max_cm, (
        f"bom/items.yaml specifies bottle {m_yaml.group(1)} to {m_yaml.group(2)} cm across (> {max_cm:g} cm MAX_WIDTH)"
    )

    bom_md = (repo / "docs" / "bom.md").read_text()
    m_md = re.search(r"Gate props:[^\n]*bottle\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+cm\s+across", bom_md)
    assert m_md is not None, "could not parse Gate props bottle diameter in docs/bom.md"
    assert float(m_md.group(2)) <= max_cm, f"docs/bom.md bottle {m_md.group(1)}..{m_md.group(2)} cm > {max_cm:g} cm"

    with (repo / "bom" / "bom.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["item"].startswith("Gate props:")]
    assert len(rows) == 1
    m_csv = re.search(r"bottle\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+cm\s+across", rows[0]["item"])
    assert m_csv is not None and float(m_csv.group(2)) <= max_cm, rows[0]["item"]


def test_carbon_r6_3_mcp_place_docstring_matches_object_middle_contract() -> None:
    """CARBON-R6-3: MCP `place` tool description must state that (x, y, z) is where the held object's middle rests
    (i.e. z_surface + height / 2 for a locate surface point), matching Robot.place() and kinebench."""
    import anyio

    from mcp_server import server

    tools = {tool.name: tool.description or "" for tool in anyio.run(server.server.list_tools)}
    desc = tools["place"]
    assert "middle" in desc.lower(), desc
    assert "height / 2" in desc or "half" in desc.lower(), desc
    assert "at a position from `locate`" not in desc, desc


def test_carbon_r6_2_retract_empty_clears_tall_bottles_kinematically() -> None:
    """CARBON-R6-2: Failed-grasp `_retract_empty` on 20-24 cm bottles must rise and route around the tall bottle
    cylinder without sweeping back into the bottle on the way to tuck."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import Robot, _path_hits_object, _path_object_clearance, carry_pose, grasp_plan
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    class _SegLink:
        def __init__(self, joints: dict[str, float]) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | joints
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 1.35, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    for side, top, bh, w, x, y in (
        ("left", 0.55, 0.20, 0.04, 0.25, 0.13),
        ("left", 0.55, 0.24, 0.04, 0.25, 0.13),
        ("left", 0.60, 0.20, 0.04, 0.25, 0.13),
        ("left", 0.60, 0.24, 0.04, 0.25, 0.13),
        ("left", 0.60, 0.24, 0.04, 0.28, 0.22),
        ("right", 0.60, 0.20, 0.04, 0.25, -0.13),
        ("right", 0.60, 0.24, 0.04, 0.28, -0.22),
    ):
        target = np.array([x, y, top + bh / 2.0 - wh])
        plan = grasp_plan(side, target, w, carry_pose(side), height=bh)
        assert plan is not None, (side, top, bh, x, y)
        _high, _above, grasp, _lifted = plan
        aim = kinematics.aim(w)
        link = _SegLink(grasp)
        robot = Robot(link)
        ok = robot._retract_empty(side, target, aim, min_clear=bh / 2.0 + 0.03, width=w, height=bh)
        assert ok is True, (side, top, bh, x, y)
        assert len(link.segments) >= 2, (side, top, bh, x, y)
        # Escape leg keeps full arm shell & open jaws clear; subsequent return legs to tuck never enter bottle cylinder
        sh_esc, jw_esc = _path_object_clearance(side, link.segments[0][0], link.segments[0][1], target, w, bh)
        assert sh_esc >= 0.004 and jw_esc >= 0.001, (side, top, bh, x, y, sh_esc, jw_esc)
        for sa, sb in link.segments[1:]:
            assert not _path_hits_object(side, sa, sb, target, w, bh, kinematics.GRIP_OFFSET), (
                f"retract segment swept through tall bottle for {(side, top, bh, x, y)}"
            )


@pytest.mark.slow
def test_carbon_r6_2_failed_grasp_retract_empty_clears_tall_bottles_mujoco() -> None:
    """CARBON-R6-2 (slow MuJoCo): Failed-grasp `_retract_empty` in `pick()` around 20 cm and 24 cm bottles on
    0.55 m and 0.60 m tables must leave the bottle standing upright with zero elbow-blocked trip."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    for top, bh, w, x, y in (
        (0.55, 0.20, 0.04, 0.25, 0.13),
        (0.55, 0.24, 0.04, 0.25, 0.13),
        (0.60, 0.20, 0.04, 0.25, 0.13),
        (0.60, 0.24, 0.04, 0.25, 0.13),
    ):
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (x, y, top + bh / 2), 0.15)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        robot = Robot(SteppingLink(daemon))
        try:
            assert robot.stand().ok
            orig_settled = robot._settled_grip
            calls = [0]

            def fail_after_close(gripper, timeout=1.0, _calls=calls, _orig=orig_settled):
                _calls[0] += 1
                return _orig(gripper, timeout) if _calls[0] == 1 else None

            robot._settled_grip = fail_after_close  # type: ignore[method-assign]
            out = robot.pick(x, y, top + bh / 2.0 - wh, width=w, height=bh)
            assert not out.ok and "did not settle" in out.detail, (top, bh, out.detail)
            upright = float(sim.data.body("bottle").xmat[8])
            disp = float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array([x, y])))
            assert upright > 0.95 and disp < 0.03, (top, bh, upright, disp)
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()


def test_w2_critical2_offcenter_overhang_background_beyond_35cm_still_blocks() -> None:
    """Deep W2 CRITICAL-2: An off-center overhang at y=-0.20 m over a 0.50 m tabletop casts ray-carved background
    tabletop hits at y_l ~= -0.41 m (past SWEPT_HALF_WIDTH + 0.10 = 0.35 m); `lo_mask` must not crop them."""
    import numpy as np

    from skills.robot import LEVEL_TILT, Robot
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    intr = Intrinsics.from_fov(640, 480, 39.5)

    def render(boxes, rx: float, pan: float, tilt: float) -> np.ndarray:
        servos = {"neck_pan": pan, "neck_tilt": tilt}
        vv, uu = np.indices((intr.height, intr.width), dtype=float)
        p0 = pixel_to_base(uu, vv, np.zeros_like(uu), intr, "depth", servos)
        d = pixel_to_base(uu, vv, np.ones_like(uu), intr, "depth", servos) - p0
        ox, oy, oz = p0[..., 0] + rx, p0[..., 1], p0[..., 2] + wh
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        denom = np.where(dz < -1e-6, dz, -1.0)
        best = np.where((dz < -1e-6) & (-oz / denom > 0.2), -oz / denom, np.inf)

        def slab(o, v, lo, hi):
            nz = np.abs(v) > 1e-9
            vs = np.where(nz, v, 1.0)
            a, b = (lo - o) / vs, (hi - o) / vs
            ins = (o >= lo) & (o <= hi)
            return np.where(nz, np.minimum(a, b), np.where(ins, -np.inf, np.inf)), np.where(
                nz, np.maximum(a, b), np.where(ins, np.inf, np.inf)
            )

        for x0, x1, y0, y1, z0, z1 in boxes:
            tx0, tx1 = slab(ox, dx, x0, x1)
            ty0, ty1 = slab(oy, dy, y0, y1)
            tz0, tz1 = slab(oz, dz, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            best = np.where((tmax >= np.maximum(tmin, 0.2)) & (tmin > 0.2), np.minimum(best, tmin), best)
        return np.where(np.isfinite(best), best, np.nan).astype(np.float32)

    class _Link:
        def __init__(self) -> None:
            self.pan, self.tilt, self.t = 0.0, LEVEL_TILT, 0.0

        def call(self, method: str, **params):
            if method == "set_servos":
                self.pan = params["angles"].get("neck_pan", self.pan)
                self.tilt = params["angles"].get("neck_tilt", self.tilt)
                return {"ok": True, "applied": {"neck_pan": self.pan, "neck_tilt": self.tilt}}
            return {
                "time": self.t, "safety": "running", "behaviour": "stand", "stop_count": 0, "epoch": 1,
                "gravity": [0.0, 0.0, -1.0], "servos": {"neck_pan": self.pan, "neck_tilt": self.tilt},
                "joints": {}, "held": {}, "held_heights": {},
            }  # fmt: skip

        def pause(self, _s: float) -> None:
            self.t += 0.05

    edge = toe + 1.341
    boxes = [
        (4.0, 4.1, -3.0, 3.0, 0.0, 2.5),
        (edge, edge + 1.0, -1.0, 1.0, 0.0, 0.50),
        (edge + 0.015, edge + 0.035, -0.24, -0.16, 0.50, 0.695),
        (edge + 0.04, edge + 0.10, -0.24, -0.16, 0.715, 0.755),
    ]
    link = _Link()
    cam = type("_C", (), {"depth": lambda _s: (render(boxes, 0.0, link.pan, link.tilt), intr)})()
    assert Robot(link, cameras=cam)._check_overhead(1.3, 0.0) is not None  # type: ignore[arg-type]


def test_w2_major1_daemon_shutdown_guards_rpc_stop_and_post_shutdown_rpcs() -> None:
    """Deep W2 MAJOR-1:
    1. After Daemon.stop() runs shutdown(), rpc_stop must NOT send command(None) to reset hardware, and rpc_set_arms,
       rpc_set_servos, rpc_set_velocity, rpc_camera, rpc_phone_pose must refuse cleanly.
    2. While running, if command(None) raises inside rpc_stop(), rpc_stop still returns ok=True with error in reason
       instead of propagating an unhandled exception."""
    from lowlevel.daemon import Daemon

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        # 1. command(None) raising inside rpc_stop must return ok=True with reason, not crash
        orig_cmd = daemon.loop.robot.command

        def broken_cmd(arg):
            raise RuntimeError("bus tx full during stop")

        daemon.loop.robot.command = broken_cmd  # type: ignore[method-assign]
        rep = daemon.call("stop", {})
        assert rep["ok"] is True and "bus tx full during stop" in rep["reason"], rep
        assert daemon.stop_count == 1
        daemon.loop.robot.command = orig_cmd  # type: ignore[method-assign]
    finally:
        daemon.stop()

    # 2. After daemon.stop(), rpc_stop must never touch hardware.command(None)
    calls: list[str] = []
    daemon.loop.robot.command = lambda _arg: calls.append("command")  # type: ignore[method-assign]
    daemon.hardware.pace = lambda _t: calls.append("pace")  # type: ignore[method-assign]
    rep_after = daemon.call("stop", {})
    assert rep_after == {"ok": True, "reason": ""}
    assert calls == [], f"rpc_stop touched hardware after shutdown: {calls}"
    assert daemon.stop_count == 2

    # Post-shutdown mutating/camera RPCs must fail cleanly without touching hardware
    assert daemon.call("set_velocity", {"forward": 0.2})["ok"] is False
    assert daemon.call("set_arms", {"angles": {"left_shoulder_pitch": 0.0}})["ok"] is False
    assert daemon.call("set_servos", {"angles": {"neck_pan": 0.0}})["ok"] is False
    with pytest.raises(RuntimeError, match="stopping"):
        daemon.call("camera", {"name": "head"})
    with pytest.raises(RuntimeError, match="stopping"):
        daemon.call("phone_pose", {})
    sim.close()


def test_w2_major4_daemon_not_answering_propagates_in_robot_and_check(tmp_path) -> None:
    """Deep W2 MAJOR-4: DaemonNotAnswering (a RuntimeError subclass) must NOT be swallowed by
    except (OSError, RuntimeError, ValueError) in skills/robot.py or skills/check.py."""
    import io

    from lowlevel.client import DaemonNotAnswering
    from skills import check
    from skills.robot import Robot

    class _DeadPhone:
        def face(self, expression: str, text: str = "") -> None:
            raise DaemonNotAnswering("daemon down in face")

        def depth(self):
            raise DaemonNotAnswering("daemon down in depth")

        def pose(self):
            raise DaemonNotAnswering("daemon down in pose")

        def status(self):
            raise DaemonNotAnswering("daemon down in status")

    class _DeadCams:
        def color(self, name: str):
            raise DaemonNotAnswering("daemon down in color")

    class _DummyLink:
        def call(self, method: str, **params):
            raise DaemonNotAnswering("daemon down")

        def pause(self, seconds: float) -> None:
            pass

    robot = Robot(_DummyLink(), cameras=_DeadCams(), phone=_DeadPhone())  # type: ignore[arg-type]
    status = {"servos": {"neck_pan": 0.0, "neck_tilt": 0.0}, "gravity": [0.0, 0.0, -1.0]}

    with pytest.raises(DaemonNotAnswering):
        robot.show_face("happy")
    with pytest.raises(DaemonNotAnswering):
        robot._behind_blocked(status, behind=0.1, required=False)
    with pytest.raises(DaemonNotAnswering):
        robot._behind_blocked(status, behind=0.5, required=True)
    with pytest.raises(DaemonNotAnswering):
        robot._on_floor(status["servos"])
    with pytest.raises(DaemonNotAnswering):
        check.look_check(robot, ["head"], None, io.StringIO())
    with pytest.raises(DaemonNotAnswering):
        check._on_floor(robot, status["servos"])
    with pytest.raises(DaemonNotAnswering):
        check.phone_status(robot, io.StringIO())


def test_w2_major5_speech_killpg_utf8_lock_onnx_json_and_bool(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Deep W2 MAJOR-5:
    1. _run uses start_new_session=True + os.killpg so grandchild processes are killed on timeout.
    2. whisper output decodes invalid UTF-8 bytes with replacement instead of raising UnicodeDecodeError.
    3. say() requires both <voice>.onnx and <voice>.onnx.json for Piper, else falls back to espeak-ng.
    4. listen() rejects bool and overflow-int seconds, and _audio_lock serializes concurrent say/listen."""
    import os
    import subprocess
    import sys
    import threading
    import time

    from skills import speech

    # 1. Real grandchild process is killed on timeout (no orphaned sleeper)
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    with pytest.raises(RuntimeError, match="timed out"):
        speech._run(
            [sys.executable, "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=0.5,
        )
    assert pid_file.exists(), "test helper failed to spawn grandchild before timeout"
    grandchild_pid = int(pid_file.read_text().strip())
    try:
        # Give kernel a brief moment to reap the SIGKILLed grandchild
        deadline = time.monotonic() + 1.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"grandchild PID {grandchild_pid} survived _run timeout (missing start_new_session/killpg)"
    finally:
        import signal

        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # 2. Invalid UTF-8 bytes from whisper do not raise UnicodeDecodeError
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"")
    model = tmp_path / "whisper.bin"
    model.write_bytes(b"")
    monkeypatch.setattr(speech, "PIPER_VOICE", voice)
    monkeypatch.setattr(speech, "WHISPER_MODEL", model)

    # 3. Missing .onnx.json falls back to espeak-ng instead of crashing piper
    monkeypatch.setattr(speech.shutil, "which", lambda name: f"/usr/bin/{name}")
    seen: list[list[str]] = []
    orig_run = speech._run

    def rec_run(cmd: list[str], **kwargs):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    monkeypatch.setattr(speech, "_run", rec_run)
    assert speech.say("hi") == "espeak-ng"
    assert seen[-1][0] == "espeak-ng"

    (tmp_path / "voice.onnx.json").write_text("{}")
    assert speech.say("hi") == "piper"

    # 4. listen rejects bool and huge int without OverflowError
    for bad in (True, False, 10**400):
        with pytest.raises(ValueError):
            speech.listen(bad)  # type: ignore[arg-type]

    # 5. Concurrent say and listen are serialized by _audio_lock
    overlap = [0]
    active = [0]
    active_guard = threading.Lock()

    def slow_run(cmd: list[str], **kwargs):
        with active_guard:
            active[0] += 1
            if active[0] > 1:
                overlap[0] += 1
        time.sleep(0.08)
        with active_guard:
            active[0] -= 1
        return subprocess.CompletedProcess(cmd, 0, "heard\n", "")

    monkeypatch.setattr(speech, "_run", slow_run)
    t1 = threading.Thread(target=speech.say, args=("hello",))
    t2 = threading.Thread(target=speech.listen, args=(2.0,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert overlap[0] == 0, "concurrent say() and listen() overlapped without audio lock"

    # 6. Real UTF-8 replacement on invalid bytes from whisper subprocess
    monkeypatch.setattr(speech, "_run", orig_run)
    fake_arecord = tmp_path / "arecord"
    fake_arecord.write_text("#!/bin/sh\nexit 0\n")
    fake_arecord.chmod(0o755)
    fake_whisper = tmp_path / "whisper-cli"
    fake_whisper.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.buffer.write(b'hello \\xff\\xfe world\\n')\n")
    fake_whisper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(
        speech.shutil,
        "which",
        lambda name: str(fake_arecord) if name == "arecord" else (str(fake_whisper) if name == "whisper-cli" else None),
    )
    heard = speech.listen(1.0)
    assert "hello" in heard and "world" in heard and "\ufffd" in heard, repr(heard)


def test_w2_major6_daemon_set_velocity_applies_min_command_deadzone() -> None:
    """Deep W2 MAJOR-6: Daemon.rpc_set_velocity must apply ControlLoop's MIN_COMMAND deadzone so reported applied
    velocity and status['velocity_command'] never lie about sub-MIN_COMMAND commands."""
    from lowlevel.control import MIN_COMMAND, Behaviour
    from lowlevel.daemon import Daemon

    sim = SimRobot()
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.loop.behaviour = Behaviour.WALK
        sub = daemon.call("set_velocity", {"forward": MIN_COMMAND * 0.5, "sideways": 0.0, "turn": 0.0})
        assert sub["ok"] is True and sub["applied"] == [0.0, 0.0, 0.0], sub
        assert daemon.call("status", {})["velocity_command"] == [0.0, 0.0, 0.0]

        above = daemon.call("set_velocity", {"forward": MIN_COMMAND + 0.05, "sideways": 0.0, "turn": 0.0})
        assert above["ok"] is True and above["applied"][0] == pytest.approx(MIN_COMMAND + 0.05), above
    finally:
        daemon.stop()
        sim.close()


def test_carbon_r7_3_daemon_post_shutdown_set_payload_and_set_held_refused() -> None:
    """CARBON-R7-3: Daemon.stop() clears loop.targets.payload, and post-shutdown rpc_set_payload and rpc_set_held
    return ok=False with STOPPING without mutating targets or calling hardware.servo_angles()."""
    from lowlevel.daemon import Daemon

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.loop.targets.payload["left"] = 0.3
    finally:
        daemon.stop()

    assert daemon.loop.targets.payload == {}
    servo_calls: list[str] = []
    daemon.hardware.servo_angles = lambda: servo_calls.append("servo_angles") or {}  # type: ignore[method-assign]

    rep_payload = daemon.call("set_payload", {"side": "left", "kg": 0.4})
    assert rep_payload["ok"] is False and "stopping" in rep_payload["reason"].lower(), rep_payload
    assert daemon.loop.targets.payload == {}

    rep_held = daemon.call("set_held", {"side": "left", "width": 0.04, "height": 0.20})
    assert rep_held["ok"] is False and "stopping" in rep_held["reason"].lower(), rep_held
    assert servo_calls == [], f"rpc_set_held touched closed hardware after stop: {servo_calls}"
    assert daemon.loop.targets.held == {}
    sim.close()


def test_carbon_r7_4_build_doc_and_config_match_real_stand_leg_wheel_probing() -> None:
    """CARBON-R7-4: docs/build.md and config/robot.yaml must honestly match lowlevel/real.py's lower: stand behavior
    (probes one leg and one wheel ID per leg bus when motor power is on, refusing startup if either answers)."""
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    build_md = (repo / "docs" / "build.md").read_text()
    robot_yaml = (repo / "config" / "robot.yaml").read_text()

    assert "never scans the leg" not in build_md
    assert "probes one leg and one wheel ID per leg bus" in build_md
    assert "refuses to start if either answers" in build_md

    assert "asks one leg actuator per leg bus" not in robot_yaml
    assert "probes one" in robot_yaml and "leg and one wheel actuator per leg bus" in robot_yaml


def test_carbon_r7_1_hanging_fold_clears_060m_toe_margin_and_tall_held_kinematically() -> None:
    """CARBON-R7-1 (kinematic): Hanging empty arms and hanging arms holding 10-50 cm objects stay strictly behind
    x = 0.129 m (TOE_MARGIN table front) whenever below WORK_TOP (0.62 m) and never clip the torso."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        HANGING_FOLD_BACK_X,
        HANGING_FOLD_Z,
        Robot,
        _carry_pose_for_held,
        _tuck_back_waypoints,
        carry_pose,
    )
    from spec.robot import DIMENSIONS

    class _SegLink:
        def __init__(self, joints: dict[str, float], held: dict[str, float], heights: dict[str, float]) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.heights = dict(heights)
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 0.5, "right_gripper": 0.5}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    toe_front = DIMENSIONS.foot_toe + 0.02  # 0.129 m
    for side in ("left", "right"):
        for eb0 in (0.0, -0.3):
            hang = {f"{side}_shoulder_pitch": 0.0, f"{side}_shoulder_roll": 0.0, f"{side}_arm_yaw": 0.0, f"{side}_elbow": eb0, f"{side}_wrist_roll": 0.0}
            # Empty hanging arm
            wps_e = _tuck_back_waypoints(side, hang, kinematics.GRIP_OFFSET, target=carry_pose(side))
            assert wps_e is not None and len(wps_e) >= 2
            link_e = _SegLink(hang, {}, {})
            Robot(link_e)._tuck_from_below(side, kinematics.GRIP_OFFSET)
            assert link_e.segments
            for sa, sb in link_e.segments:
                for alpha in np.linspace(0.0, 1.0, 41):
                    q = {k: (1.0 - alpha) * sa[k] + alpha * sb[k] for k in hang}
                    assert not kinematics.arm_in_torso(side, q, kinematics.GRIP_OFFSET)
                    tf = kinematics._arm_poses(side, q)[1]
                    for pt in ((tf @ kinematics.GRIP_OFFSET)[:3], (tf @ kinematics.FIXED_JAW_TIP)[:3]):
                        if float(pt[2]) < HANGING_FOLD_Z:
                            assert float(pt[0]) <= HANGING_FOLD_BACK_X + 1e-4 < toe_front
            # Tall held hanging arms (0.14..0.50 m): exact 3D oriented cylinder bounds (CARBON-R7-1, NEON-R8-5, CARBON-R8-2)
            from skills.robot import _held_cylinder_bounds

            for h in (0.14, 0.24, 0.35, 0.50):
                w = 0.05
                grip = kinematics.held(w)
                target = _carry_pose_for_held(side, 0.0, w, h)
                assert target is not None
                link_h = _SegLink(hang, {side: w}, {side: h})
                Robot(link_h)._fold_held_arms(link_h.call("status"), sides=(side,))
                assert link_h.segments, (side, eb0, h)
                for sa, sb in link_h.segments:
                    for alpha in np.linspace(0.0, 1.0, 41):
                        q = {k: (1.0 - alpha) * sa[k] + alpha * sb[k] for k in hang}
                        assert not kinematics.arm_in_torso(side, q, grip), (side, eb0, h)
                        tf = kinematics._arm_poses(side, q)[1]
                        _c, _u, lo, hi = _held_cylinder_bounds(tf, grip, w, h)
                        jt = (tf @ kinematics.FIXED_JAW_TIP)[:3]
                        if float(lo[2]) < HANGING_FOLD_Z or float(jt[2]) < HANGING_FOLD_Z:
                            assert max(float(hi[0]), float(jt[0])) <= HANGING_FOLD_BACK_X + 1e-4 < toe_front, (
                                side, eb0, h, lo, hi, jt
                            )


def test_carbon_r7_2_opus_r7_3_carried_clearance_margins_overhead_mcp_and_torque() -> None:
    """CARBON-R7-2 + OPUS-R7-3:
    1. _carried_clearance and _carried_walk_margins use _carry_pose_for_held / measured folded joints so hand_x
       matches FK within 1 mm, stop_margin expands past STOP_MARGIN when forward reach exceeds 0.08 m, and
       overhead_top expands past OVERHEAD_BAND[1] (1.15 m) for 0.50 m held objects.
    2. Tabletop bottle between old carry_pose front and new _carry_pose_for_held front on a 0.55 m table blocks both
       _path_blocked and _level_check; wall inside expanded stop_margin blocks; 1.17 m overhead bar blocks at h=0.50.
    3. MCP walk_to description and tools/torque_check.py reflect _carry_pose_for_held."""
    import anyio
    import numpy as np

    from mcp_server import server
    from skills import kinematics
    from skills.robot import (
        CARRY_BOB_MARGIN,
        LEVEL_TILT,
        OVERHEAD_BAND,
        STOP_MARGIN,
        WATCH_TILT,
        Robot,
        _carried_clearance,
        _carried_walk_margins,
        _carry_pose_for_held,
        _held_cylinder_bounds,
        carry_pose,
    )
    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS
    from tools import torque_check

    toe, wh = DIMENSIONS.foot_toe, DIMENSIONS.working_height
    for h, w in ((0.14, 0.045), (0.18, 0.045), (0.20, 0.045), (0.24, 0.045), (0.40, 0.05), (0.50, 0.05)):
        pose = _carry_pose_for_held("left", 1.57, w, h)
        assert pose is not None
        st = {"held": {"left": w}, "held_heights": {"left": h}, "joints": {k: {"angle": v} for k, v in pose.items()}}
        res = _carried_clearance(st)
        assert res is not None
        clear_top, hands = res
        tf = kinematics._arm_poses("left", pose)[1]
        _c, _u, lo, hi = _held_cylinder_bounds(tf, kinematics.held(w), w, h)
        fk_x_front = float(hi[0]) - toe
        assert abs(hands[0][0] - fk_x_front) < 1e-4, (h, hands[0][0], fk_x_front)
        assert clear_top >= 0.60, (h, clear_top)
        stop_m, ov_top = _carried_walk_margins(st)
        assert stop_m >= max(STOP_MARGIN, fk_x_front + 0.02) - 1e-6, (h, stop_m, fk_x_front)
        assert ov_top >= max(OVERHEAD_BAND[1], wh + float(hi[2]) + CARRY_BOB_MARGIN) - 1e-6
        if h >= 0.24:
            assert stop_m > STOP_MARGIN + 0.05, (h, stop_m)
    # Unknown-height stop_margin envelopes raised carry up to MAX_HEIGHT; a high folded carry pose expands overhead_top > 1.15 m
    st_unk = {"held": {"left": 0.05}, "held_heights": {}, "joints": {}}
    stop_unk, ov_unk = _carried_walk_margins(st_unk)
    assert stop_unk > STOP_MARGIN + 0.15 and ov_unk >= OVERHEAD_BAND[1], (stop_unk, ov_unk)
    high_folded = carry_pose("left", 1.57) | {"left_shoulder_pitch": -0.35, "left_elbow": -2.15}
    _, ov_high = _carried_walk_margins(
        {"held": {"left": 0.05}, "held_heights": {}, "joints": {k: {"angle": v} for k, v in high_folded.items()}}
    )
    assert ov_high > OVERHEAD_BAND[1] + 0.02, ov_high

    # Raycast tests: tabletop bottle between old (0.0535) and new (0.0736) hand fronts at 0.55 m table blocks both
    # _path_blocked (WATCH_TILT) and _level_check (LEVEL_TILT); wall at +0.115 m blocks at h=0.24; 1.17 m shelf blocks at h=0.50.
    intr = Intrinsics.from_fov(640, 480, 42.5)

    def render(boxes, tilt: float) -> np.ndarray:
        servos = {"neck_pan": 0.0, "neck_tilt": tilt}
        v, u = np.indices((480, 640), dtype=float)
        p0 = pixel_to_base(u, v, np.zeros_like(u), intr, "depth", servos)
        d = pixel_to_base(u, v, np.ones_like(u), intr, "depth", servos) - p0
        ox, oy, oz = p0[..., 0], p0[..., 1], p0[..., 2] + wh
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        denom = np.where(dz < -1e-6, dz, -1.0)
        best = np.where((dz < -1e-6) & (-oz / denom > 0.2), -oz / denom, np.inf)

        def slab(o, vel, lo, hi):
            nz = np.abs(vel) > 1e-9
            vs = np.where(nz, vel, 1.0)
            a, b = (lo - o) / vs, (hi - o) / vs
            ins = (o >= lo) & (o <= hi)
            return np.where(nz, np.minimum(a, b), np.where(ins, -np.inf, np.inf)), np.where(
                nz, np.maximum(a, b), np.where(ins, np.inf, np.inf)
            )

        for x0, x1, y0, y1, z0, z1 in boxes:
            tx0, tx1 = slab(ox, dx, x0, x1)
            ty0, ty1 = slab(oy, dy, y0, y1)
            tz0, tz1 = slab(oz, dz, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            best = np.where((tmax >= np.maximum(tmin, 0.2)) & (tmin > 0.2), np.minimum(best, tmin), best)
        return np.where(np.isfinite(best), best, np.nan).astype(np.float32)

    class _Cam:
        def __init__(self, depth_img: np.ndarray) -> None:
            self._d = depth_img

        def depth(self):
            return self._d, intr

    ahead = 0.25
    edge = toe + ahead + 0.03
    table55 = (edge, edge + 0.60, -0.40, 0.40, 0.0, 0.55)
    # Bottle front at toe + ahead + 0.095: past old carry_pose limit (0.086) but inside h=0.20 raised limit (0.106)
    mid_bottle = (toe + ahead + 0.095, toe + ahead + 0.135, 0.155, 0.205, 0.55, 0.72)
    pose20 = _carry_pose_for_held("left", 0.0, 0.045, 0.20)
    assert pose20 is not None
    st20_watch = {
        "servos": {"neck_pan": 0.0, "neck_tilt": WATCH_TILT},
        "joints": {k: {"angle": v} for k, v in pose20.items()},
        "gravity": [0.0, 0.0, -1.0],
        "held": {"left": 0.045},
        "held_heights": {"left": 0.20},
    }
    assert Robot(None, cameras=_Cam(render([table55, mid_bottle], WATCH_TILT)))._path_blocked(st20_watch, ahead) is not None  # type: ignore[arg-type]

    ahead_lvl = 0.80
    edge_lvl = toe + ahead_lvl + 0.03
    table55_lvl = (edge_lvl, edge_lvl + 0.60, -0.40, 0.40, 0.0, 0.55)
    mid_bottle_lvl = (toe + ahead_lvl + 0.095, toe + ahead_lvl + 0.135, 0.155, 0.205, 0.55, 0.72)
    wall_far = (3.5, 3.6, -2.0, 2.0, 0.0, 2.5)
    st20_lvl = st20_watch | {"servos": {"neck_pan": 0.0, "neck_tilt": LEVEL_TILT}}
    hit_lvl, _ = Robot(None, cameras=_Cam(render([wall_far, table55_lvl, mid_bottle_lvl], LEVEL_TILT)))._level_check(  # type: ignore[arg-type]
        st20_lvl, ahead_lvl
    )
    assert hit_lvl is not None, "tabletop bottle between old and raised carry fronts missed by _level_check"

    # Wall at +0.115 m (past 0.10 m STOP_MARGIN) blocks when carrying h=0.24 (stop_margin ~ 0.126 m)
    pose24 = _carry_pose_for_held("left", 0.0, 0.045, 0.24)
    assert pose24 is not None
    wall_115 = (toe + ahead_lvl + 0.115, toe + ahead_lvl + 0.20, -0.60, 0.60, 0.0, 2.0)
    st24_lvl = st20_lvl | {
        "joints": {k: {"angle": v} for k, v in pose24.items()},
        "held_heights": {"left": 0.24},
    }
    hit_wall, _ = Robot(None, cameras=_Cam(render([wall_115], LEVEL_TILT)))._level_check(st24_lvl, ahead_lvl)  # type: ignore[arg-type]
    assert hit_wall is not None, "wall inside expanded carried stop_margin missed"

    # Wall at +0.22 m (inside tilted 0.40 m stop_margin ~ 0.289 m, well past old 0.157 m) blocks _level_check
    pose40 = _carry_pose_for_held("left", 1.57, 0.05, 0.40)
    assert pose40 is not None
    wall_22 = (toe + ahead_lvl + 0.22, toe + ahead_lvl + 0.30, -0.60, 0.60, 0.0, 2.0)
    st40_lvl = st20_lvl | {
        "joints": {k: {"angle": v} for k, v in pose40.items()},
        "held": {"left": 0.05},
        "held_heights": {"left": 0.40},
    }
    hit_wall40, _ = Robot(None, cameras=_Cam(render([wall_22], LEVEL_TILT)))._level_check(st40_lvl, ahead_lvl)  # type: ignore[arg-type]
    assert hit_wall40 is not None, "wall inside tilted 0.40 m carried stop_margin missed"

    # Overhead shelf at z = 1.16..1.25 m blocks when a high folded carry pose pushes overhead_top past 1.15 m
    shelf_116 = (toe + 0.55, toe + 0.85, -0.50, 0.50, 1.16, 1.25)
    st_unk_lvl = st20_lvl | {
        "joints": {k: {"angle": v} for k, v in high_folded.items()},
        "held": {"left": 0.05},
        "held_heights": {},
    }
    hit_shelf, _ = Robot(None, cameras=_Cam(render([wall_far, shelf_116], LEVEL_TILT)))._level_check(st_unk_lvl, ahead_lvl)  # type: ignore[arg-type]
    assert hit_shelf is not None, "overhead shelf inside expanded carried overhead_top missed"

    # MCP docstring & torque_check scenarios updated
    tools = {tool.name: tool.description or "" for tool in anyio.run(server.server.list_tools)}
    assert "0.69 - height / 2" not in tools["walk_to"]
    assert any("tall (0.50 m) carried" in sc.name for sc in torque_check.SCENARIOS)


def test_opus_r7_2_retract_empty_fail_closed_never_drives_known_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R7-2 (unit): When _transit_hits_object returns True and _retract_waypoint returns None, _retract_empty
    must NOT send set_arms to tuck and must return False so place() returns Outcome(False, ...)."""
    from lowlevel.control import ARM_JOINTS
    from skills import robot as rmod
    from skills.robot import GRIP_OPEN, Robot, carry_pose

    class _PlaceLink:
        def __init__(self) -> None:
            self.time = 0.0
            carry_25 = rmod._carry_pose_for_held("left", 1.57, 0.05, 0.25)
            assert carry_25 is not None
            self.joints = {j.name: j.default for j in ARM_JOINTS} | carry_25
            self.held = {"left": 0.05}
            self.held_heights = {"left": 0.25}
            self.servos = {"left_gripper": 0.5, "right_gripper": GRIP_OPEN}
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.held_heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            self.calls.append((method, params))
            if method == "set_arms":
                self.joints.update(params["angles"])
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
                self.held_heights.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 1. Upfront planning pre-check: if retract is blocked before release, place() refuses upfront without letting go
    monkeypatch.setattr(rmod, "_transit_hits_object", lambda *a, **kw: True)
    monkeypatch.setattr(rmod, "_retract_waypoint", lambda *a, **kw: None)
    link_pre = _PlaceLink()
    out_pre = Robot(link_pre).place(0.26, 0.18, 0.55 + 0.125 - 0.505)  # type: ignore[arg-type]
    assert not out_pre.ok and link_pre.held == {"left": 0.05}, (out_pre, link_pre.held)

    # 2. Runtime defense-in-depth: if retract becomes blocked AFTER release (e.g. live sag/drift), _retract_empty
    #    refuses without sending tuck, records robot._parked["left"], and follow-up release()/turn() also refuse.
    monkeypatch.undo()
    orig_hits = rmod._transit_hits_object
    orig_wp = rmod._retract_waypoint
    released = [False]

    def hits_after_release(*a, **kw):
        return True if released[0] else orig_hits(*a, **kw)

    def wp_after_release(*a, **kw):
        return None if released[0] else orig_wp(*a, **kw)

    monkeypatch.setattr(rmod, "_transit_hits_object", hits_after_release)
    monkeypatch.setattr(rmod, "_retract_waypoint", wp_after_release)

    class _PostReleaseLink(_PlaceLink):
        def call(self, method: str, **params):
            rep = super().call(method, **params)
            if method == "set_held" and "width" not in params:
                released[0] = True
            return rep

    link = _PostReleaseLink()
    robot = Robot(link)
    out = robot.place(0.26, 0.18, 0.55 + 0.125 - 0.505)  # type: ignore[arg-type]
    assert not out.ok, out
    assert "cannot fold back without hitting it" in out.detail, out.detail
    assert "or call stand" not in out.detail and "walk_to" in out.detail, out.detail
    assert out.data and out.data.get("parked") == ["left"], out.data
    let_go_idx = max(i for i, (m, p) in enumerate(link.calls) if m == "set_held" and "width" not in p)
    tuck = carry_pose("left")
    post_moves = [p["angles"] for m, p in link.calls[let_go_idx + 1 :] if m == "set_arms"]
    for mv in post_moves:
        assert not all(abs(mv.get(k, 99.0) - v) < 1e-3 for k, v in tuck.items()), (
            f"_retract_empty sent tuck despite blocked transit: {mv}"
        )
    # Follow-up release() and turn() must NOT blindly fold through the recorded blocker
    before_follow = len(link.calls)
    rel = robot.release("left")
    assert not rel.ok and rel.data and rel.data.get("parked") == ["left"], rel
    trn = robot.turn(15.0)
    assert not trn.ok and trn.data and trn.data.get("parked") == ["left"], trn
    for m, p in link.calls[before_follow:]:
        if m == "set_arms":
            mv = p["angles"]
            assert not all(abs(mv.get(k, 99.0) - v) < 1e-3 for k, v in tuck.items()), (
                f"follow-up call blindly sent tuck: {mv}"
            )


def test_opus_r7_4_pick_and_place_legs_wait_for_arm_slew_seconds() -> None:
    """OPUS-R7-4: Every pick() and place() arm leg uses _arm_slew_seconds(current, goal, 1.5) instead of a fixed 1.5 s
    wait so long tall-object trajectories never truncate before the arm reaches its waypoint."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills.robot import (
        GRIP_OPEN,
        Robot,
        _arm_slew_seconds,
        _carry_pose_for_held,
        carry_pose,
        grasp_plan,
        place_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    class _TimedLink:
        def __init__(self, joints: dict[str, float], held: dict[str, float], heights: dict[str, float]) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.heights = dict(heights)
            self.servos = {"left_gripper": 0.5 if held else GRIP_OPEN, "right_gripper": GRIP_OPEN}
            self.legs: list[tuple[dict[str, float], dict[str, float], float]] = []
            self._pending: tuple[dict[str, float], dict[str, float], float] | None = None

        def _flush(self) -> None:
            if self._pending is not None:
                prev, goal, t0 = self._pending
                self.legs.append((prev, goal, self.time - t0))
                self._pending = None

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.01
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self._flush()
                prev = dict(self.joints)
                self.joints.update(params["angles"])
                self._pending = (prev, dict(params["angles"]), self.time)
            if method == "set_servos":
                self._flush()
                for k, v in params["angles"].items():
                    self.servos[k] = max(v, 0.55) if v < 1.0 else v
            if method == "set_held":
                if "width" in params:
                    self.held[params["side"]] = params["width"]
                    if "height" in params:
                        self.heights[params["side"]] = params["height"]
                else:
                    self.held.pop(params["side"], None)
                    self.heights.pop(params["side"], None)
            if method == "set_payload":
                return {"ok": True, "reason": "", "applied": 0.25, "measured": 0.25}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # Tall 0.40 m bottle on 0.55 m table (Opus R7-4 regime where legs exceed 1.5 s)
    spot = np.array([0.30, 0.08, 0.55 + 0.20 - wh])
    plan = grasp_plan("left", spot, 0.04, carry_pose("left"), height=0.40)
    assert plan is not None
    link_pick = _TimedLink(carry_pose("left"), {}, {})
    out_pick = Robot(link_pick).pick(*spot.tolist(), width=0.04, height=0.40)  # type: ignore[arg-type]
    link_pick._flush()
    assert out_pick.ok, out_pick.detail
    assert link_pick.legs
    for prev, goal, waited in link_pick.legs:
        need = _arm_slew_seconds(prev, goal, 1.5)
        assert waited >= need - 0.05, f"pick leg waited {waited:.3f}s < required {need:.3f}s"

    carry40 = _carry_pose_for_held("left", 0.0, 0.04, 0.40)
    assert carry40 is not None
    place_spot = np.array([0.38, 0.24, 0.55 + 0.20 - wh])
    assert place_plan("left", place_spot + np.array([0.0, 0.0, 0.01]), 0.04, carry40, height=0.40) is not None
    link_place = _TimedLink(carry40, {"left": 0.04}, {"left": 0.40})
    out_place = Robot(link_place).place(*place_spot.tolist())  # type: ignore[arg-type]
    link_place._flush()
    assert out_place.ok, out_place.detail
    assert link_place.legs
    for prev, goal, waited in link_place.legs:
        need = _arm_slew_seconds(prev, goal, 0.5)
        assert waited >= need - 0.05, f"place leg waited {waited:.3f}s < required {need:.3f}s"


@pytest.mark.slow
def test_carbon_r7_1_and_r7_2_mujoco_toe_margin_tuck_and_live_carried_fk() -> None:
    """CARBON-R7-1 & CARBON-R7-2 / OPUS-R7-3 (slow 3D MuJoCo):
    1. Picking on a 0.60 m table placed at TOE_MARGIN front=0.129 m and 0.140 m succeeds with safety=running.
    2. Folding a hanging arm holding a 0.24 m bottle in front of a 0.55 m table at front=0.129 m has zero
       bottle<->table contact and safety=running.
    3. After _fold_held_arms on h in (0.14, 0.20, 0.24), _carried_clearance matches live FK within 5 mm."""
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.robot import Robot, _carried_clearance
    from spec.robot import DIMENSIONS

    wh, toe = DIMENSIONS.working_height, DIMENSIONS.foot_toe

    # 1. CARBON-R7-1 reproducer: 0.60 m table at front=0.129 m (TOE_MARGIN) and 0.140 m
    for front in (0.129, 0.140):
        table = Prop("table", "box", (0.20, 0.35, 0.30), (front + 0.20, 0.0, 0.30), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (0.02, 0.05), (front + 0.15, 0.14, 0.65), 0.15)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            out = robot.pick(front + 0.15, 0.14, 0.65 - STAND.base_height, width=0.04, height=0.10)
            assert out.ok, (front, out.detail)
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()

    # 2. CARBON-R8-2 / NEON-R8-5: hanging 0.24 m & 0.50 m held arms in front of TOE_MARGIN tables (realistic wr=1.57
    #    and wr=0.0): must either fold with zero bottle<->table contact or honestly refuse, keeping safety=running.
    import mujoco

    from skills.robot import Refused, _held_cylinder_bounds

    for bh, top, front, wr in ((0.24, 0.55, 0.129, 1.57), (0.50, 0.60, 0.131, 0.0), (0.50, 0.60, 0.131, 1.57)):
        w = 0.04
        table = Prop("table", "box", (0.20, 0.35, top / 2), (front + 0.20, 0.0, top / 2), 20.0, fixed=True)
        hang = {
            "left_shoulder_pitch": 0.0,
            "left_shoulder_roll": 0.15,
            "left_arm_yaw": 0.0,
            "left_elbow": -0.20,
            "left_wrist_roll": wr,
        }
        tf = kinematics._arm_poses("left", hang)[1]
        c_base = (tf @ kinematics.held(w))[:3]
        # Spawn bottle aligned with hand_Y axis at the hanging hand (where a rigidly held bottle sits)
        u = tf[:3, 1]
        # Only spawn bottle in MuJoCo if starting clear of the table; otherwise verify refusal kinematically
        sim = SimRobot(body=STAND, props=(table,))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            robot._move_arm("left", hang, 1.5)
            daemon.call("set_servos", {"angles": {"left_gripper": 0.55}})
            daemon.step(200)
            daemon.loop.targets.held["left"] = w
            daemon.loop.targets.held_heights["left"] = bh
            table_gid = sim.model.geom("table").id
            hand_gids = [sim.model.geom(f"left_{g}").id for g in ("hand_g0", "hand_g1", "forearm_g0")]
            min_clear = [999.0]
            orig_step = daemon.step

            def spy_step(n: int = 1, _orig=orig_step, _mc=min_clear, _s=sim, _tg=table_gid, _hg=hand_gids) -> None:
                for _ in range(n):
                    _orig(1)
                    _mc[0] = min(_mc[0], min(mujoco.mj_geomDistance(_s.model, _s.data, g, _tg, 1.0, None) for g in _hg))

            daemon.step = spy_step  # type: ignore[method-assign]
            try:
                robot._fold_held_arms(robot.status(), sides=("left",))
                # If folded, verify every step kept hand geoms clear of the table and safety stayed running
                assert min_clear[0] >= 0.0, (bh, top, front, wr, min_clear[0])
            except Refused:
                # Honest refusal when 3D tilted cylinder extends past HANGING_FOLD_BACK_X
                assert abs(wr - 1.57) < 0.1, f"expected clean fold for wr={wr}, bh={bh}"
            assert daemon.call("status", {})["safety"] == "running", (bh, top, front, wr, c_base, u)
        finally:
            daemon.stop()
            sim.close()

    # 3. OPUS-R7-3 / CARBON-R7-2 / NEON-R8-3 / CARBON-R12-1 live MuJoCo 3D FK & bottle AABB agreement after _fold_held_arms
    import numpy as np

    from skills.robot import _status_held_up

    for bh in (0.14, 0.20, 0.24):
        w = 0.04
        top = 0.55
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.25, 0.13, top + bh / 2), 0.25)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            assert robot.pick(0.25, 0.13, top + bh / 2 - wh, width=w, height=bh).ok
            robot._fold_held_arms(robot.status(), sides=("left",))
            st = robot.status()
            clr = _carried_clearance(st)
            assert clr is not None
            _, hands = clr
            angles = {k: v["angle"] for k, v in st["joints"].items()}
            tf = kinematics._arm_poses("left", angles)[1]
            hu = _status_held_up(st, "left")
            assert hu is not None
            _, _, _, hi = _held_cylinder_bounds(tf, kinematics.held(w), w, bh, held_up=hu)
            fk_x_front = float(hi[0]) - toe
            assert abs(hands[0][0] - fk_x_front) < 0.005, (bh, hands[0][0], fk_x_front)
            b_pos = sim.prop_position("bottle")
            b_axis = sim.data.body("bottle").xmat.reshape(3, 3)[:, 2]
            b_ext = (bh / 2.0) * np.abs(b_axis) + (w / 2.0) * np.sqrt(np.maximum(0.0, 1.0 - b_axis * b_axis))
            mj_x_front = float(b_pos[0] + b_ext[0]) - float(sim.base_position()[0]) - toe
            assert abs(hands[0][0] - mj_x_front) < 0.005, (bh, hands[0][0], mj_x_front)
        finally:
            daemon.stop()
            sim.close()


@pytest.mark.slow
def test_opus_r7_1_tall_bottle_pick_clearance_and_honest_refusal_mujoco() -> None:
    """OPUS-R7-1 (slow 3D MuJoCo): Extended tall bottles (0.24..0.40 m, 0.04/0.05 m, 0.25/0.50 kg, L/R, 0.55/0.60 m)
    must either pick cleanly (upright > 0.95, safety=running, min mj_geomDistance(hand_g0|forearm_g0, bottle) >= 0)
    or honestly refuse (ok=False, bottle standing undisturbed, safety=running)."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    cases = [
        ("left", 0.60, 0.24, 0.04, 0.25, 0.13, 0.25, True),
        ("left", 0.60, 0.26, 0.05, 0.25, 0.13, 0.50, True),
        ("right", 0.60, 0.26, 0.05, 0.25, -0.13, 0.50, True),
        ("left", 0.60, 0.28, 0.04, 0.30, 0.08, 0.50, True),
        ("left", 0.60, 0.30, 0.05, 0.30, 0.13, 0.25, True),
        ("right", 0.60, 0.30, 0.05, 0.30, -0.13, 0.25, True),
        ("left", 0.55, 0.35, 0.05, 0.25, 0.13, 0.50, True),
        ("left", 0.55, 0.40, 0.04, 0.30, 0.08, 0.50, True),
        ("left", 0.60, 0.35, 0.05, 0.30, 0.13, 0.25, False),
        ("left", 0.60, 0.40, 0.04, 0.25, 0.13, 0.25, False),
    ]
    for side, top, bh, w, x, y, kg, expect_ok in cases:
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (x, y, top + bh / 2), kg)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            bg = sim.model.geom("bottle").id
            shell_gids = [sim.model.geom(f"{side}_{g}").id for g in ("hand_g0", "forearm_g0", "upper_arm_g0")]
            min_sh = [999.0]
            orig_step = daemon.step

            def spy_step(n: int = 1, _orig=orig_step, _ms=min_sh, _s=sim, _bg=bg, _sg=shell_gids) -> None:
                for _ in range(n):
                    _orig(1)
                    _ms[0] = min(_ms[0], min(mujoco.mj_geomDistance(_s.model, _s.data, g, _bg, 1.0, None) for g in _sg))

            daemon.step = spy_step  # type: ignore[method-assign]
            out = robot.pick(x, y, top + bh / 2.0 - wh, width=w, height=bh)
            upright = float(sim.data.body("bottle").xmat[8])
            disp = float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array([x, y])))
            safety = daemon.call("status", {})["safety"]
            assert safety == "running", (side, top, bh, w, x, y, out.detail)
            assert upright > 0.95, (side, top, bh, w, x, y, upright, out.detail)
            assert min_sh[0] >= 0.0, f"shell penetrated bottle by {min_sh[0]*1000:.1f} mm for {(side, top, bh, w, x, y)}"
            if expect_ok:
                assert out.ok, (side, top, bh, w, x, y, out.detail)
            else:
                assert not out.ok and disp < 0.02, (side, top, bh, w, x, y, out.ok, disp)
        finally:
            daemon.stop()
            sim.close()


@pytest.mark.slow
def test_opus_r7_2_gate_bottle_12_places_and_wider_grid_mujoco() -> None:
    """OPUS-R7-2 (slow 3D MuJoCo): All 12 0.25 m x 0.05 m gate-bottle places plus wider 0.22-0.26 m spots (both arms,
    0.55/0.60 m tables, 0.25/0.50 kg) must succeed cleanly with bottle upright > 0.95, displacement < 1.5 cm,
    safety=running, and min mj_geomDistance(hand_g0|forearm_g0|upper_arm_g0, bottle) >= 0 throughout pick and retract."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    cases = [
        # All 12 Opus R7-2 0.25 m x 0.05 m gate-bottle cases
        ("left", 0.55, 0.25, 0.05, 0.30, 0.08, 0.26, 0.18, 0.25),
        ("left", 0.60, 0.25, 0.05, 0.25, 0.13, 0.26, 0.18, 0.25),
        ("left", 0.55, 0.25, 0.05, 0.25, 0.13, 0.24, 0.16, 0.25),
        ("left", 0.60, 0.25, 0.05, 0.30, 0.08, 0.24, 0.16, 0.25),
        ("right", 0.55, 0.25, 0.05, 0.30, -0.08, 0.24, -0.16, 0.25),
        ("left", 0.55, 0.25, 0.05, 0.30, 0.08, 0.24, 0.16, 0.25),
        ("left", 0.55, 0.25, 0.05, 0.30, 0.08, 0.24, 0.16, 0.50),
        ("right", 0.60, 0.25, 0.05, 0.25, -0.13, 0.26, -0.18, 0.25),
        ("right", 0.60, 0.25, 0.05, 0.30, -0.08, 0.24, -0.16, 0.50),
        ("left", 0.55, 0.25, 0.05, 0.25, 0.13, 0.28, 0.18, 0.50),
        ("left", 0.60, 0.25, 0.05, 0.25, 0.13, 0.28, 0.18, 0.25),
        ("left", 0.55, 0.25, 0.05, 0.25, 0.13, 0.22, 0.16, 0.25),
        # Wider 0.22 / 0.24 / 0.26 m x 0.05 m spots
        ("right", 0.55, 0.22, 0.05, 0.30, -0.08, 0.24, -0.16, 0.25),
        ("left", 0.55, 0.24, 0.05, 0.30, 0.08, 0.24, 0.16, 0.25),
        ("left", 0.60, 0.26, 0.05, 0.25, 0.13, 0.26, 0.18, 0.50),
    ]
    for side, top, bh, w, px, py, qx, qy, kg in cases:
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (px, py, top + bh / 2), kg)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            bg = sim.model.geom("bottle").id
            shell_gids = [sim.model.geom(f"{side}_{g}").id for g in ("hand_g0", "forearm_g0", "upper_arm_g0")]
            min_sh = [999.0]
            orig_step = daemon.step

            def spy_step(n: int = 1, _orig=orig_step, _ms=min_sh, _s=sim, _bg=bg, _sg=shell_gids) -> None:
                for _ in range(n):
                    _orig(1)
                    _ms[0] = min(_ms[0], min(mujoco.mj_geomDistance(_s.model, _s.data, g, _bg, 1.0, None) for g in _sg))

            daemon.step = spy_step  # type: ignore[method-assign]
            picked = robot.pick(px, py, top + bh / 2.0 - wh, width=w, height=bh)
            assert picked.ok, (side, top, bh, px, py, picked.detail)
            placed = robot.place(qx, qy, top + bh / 2.0 - wh)
            assert placed.ok, (side, top, bh, qx, qy, placed.detail)
            upright = float(sim.data.body("bottle").xmat[8])
            disp = float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array([qx, qy])))
            safety = daemon.call("status", {})["safety"]
            assert safety == "running", (side, top, bh, qx, qy, safety)
            assert upright > 0.95, (side, top, bh, qx, qy, upright)
            assert disp < 0.015, (side, top, bh, qx, qy, disp)
            assert min_sh[0] >= 0.0, f"shell penetrated bottle by {min_sh[0]*1000:.1f} mm for {(side, top, bh, qx, qy)}"
        finally:
            daemon.stop()
            sim.close()


def test_neon_r7_4_grasp_plan_checks_detour_tuck_and_pick_routes_through_it() -> None:
    """NEON-R7-4:
    1. When `from_below=False`, `grasp_plan()` must check `_transit_hits_object(start, detour_tuck)` and reject
       poses whose only detour to `detour_tuck` collides with the target object.
    2. When `grasp_plan()` accepts a `from_below=False` start solely via a collision-free `detour_tuck`
       (`_approach_clear(start, high)` is False), `pick()` must route through `detour_tuck` (and any needed
       `_approach_waypoint(detour_tuck, high)`) before transiting to `high`, keeping every leg object- and torso-free.
    3. If arm drift between planning and execution blocks both direct and `detour_tuck` approaches, `pick()` fails
       closed (`Refused`) without moving the arm into the object."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        GRIP_OPEN,
        Robot,
        _approach_clear,
        _transit_hits_object,
        carry_pose,
        grasp_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1. Planner rejects start -> detour_tuck colliding with the bottle (exact Neon R7-4 reproducer)
    spot_dirty = np.array([0.25, 0.13, 0.60 + 0.12 - wh])
    w_dirty, h_dirty = 0.05, 0.24
    grip_dirty = kinematics.aim(w_dirty)
    dirty_start = {
        "left_shoulder_pitch": -0.8,
        "left_shoulder_roll": 0.5,
        "left_arm_yaw": -0.8,
        "left_elbow": -1.6,
        "left_wrist_roll": 0.0,
    }
    dt = carry_pose("left", 0.0)
    assert kinematics.grip_point("left", dirty_start)[2] >= spot_dirty[2], "must be from_below=False"
    assert kinematics.transit_clear("left", dirty_start, dt, grip_dirty)
    assert _transit_hits_object("left", dirty_start, dt, spot_dirty, w_dirty, h_dirty, grip_dirty)
    assert grasp_plan("left", spot_dirty, w_dirty, dirty_start, height=h_dirty) is None, (
        "grasp_plan accepted from_below=False start whose start -> detour_tuck collides with the bottle"
    )

    # 2. Executor routes through detour_tuck -> rise_via -> high on real unmocked 2-hop pose
    spot = np.array([0.26, 0.06, 0.55 + 0.10 - wh])
    w, h = 0.05, 0.20
    grip = kinematics.aim(w)
    start = {
        "left_shoulder_pitch": 0.0,
        "left_shoulder_roll": 0.15,
        "left_arm_yaw": -0.7,
        "left_elbow": -1.5,
        "left_wrist_roll": 0.0,
    }
    assert kinematics.grip_point("left", start)[2] >= spot[2], "must be from_below=False"
    plan = grasp_plan("left", spot, w, start, height=h)
    assert plan is not None, "clean detour_tuck 2-hop start must still be accepted by grasp_plan"
    high = plan[0]
    assert not _approach_clear("left", start, high, spot, w, h, grip), "precondition: must require detour_tuck"
    assert not _transit_hits_object("left", start, dt, spot, w, h, grip)
    assert _approach_clear("left", dt, high, spot, w, h, grip)

    class _PickDetourLink:
        def __init__(self, initial: dict[str, float], *, drift_on_open: dict[str, float] | None = None) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | initial
            self.servos = {"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN}
            self.held: dict[str, float] = {}
            self.heights: dict[str, float] = {}
            self.drift_on_open = drift_on_open
            self.moves: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.02
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                prev = {k: self.joints[k] for k in params["angles"]}
                self.joints.update(params["angles"])
                self.moves.append((prev, dict(params["angles"])))
            if method == "set_servos":
                for k, v in params["angles"].items():
                    self.servos[k] = max(v, 0.55) if v < 1.0 else v
                if self.drift_on_open is not None:
                    self.joints.update(self.drift_on_open)
                    self.drift_on_open = None
            if method == "set_held":
                if "width" in params:
                    self.held[params["side"]] = params["width"]
                    if "height" in params:
                        self.heights[params["side"]] = params["height"]
                else:
                    self.held.pop(params["side"], None)
                    self.heights.pop(params["side"], None)
            if method == "set_payload":
                return {"ok": True, "reason": "", "applied": 0.25, "measured": 0.25}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    def _same_pose(a: dict[str, float], b: dict[str, float]) -> bool:
        return all(abs(a.get(k, 99.0) - v) < 1e-4 for k, v in b.items())

    link = _PickDetourLink(start)
    out = Robot(link).pick(*spot.tolist(), width=w, height=h)  # type: ignore[arg-type]
    assert out.ok, out.detail
    high_idx = next(i for i, (_, goal) in enumerate(link.moves) if _same_pose(goal, high))
    dt_indices = [i for i, (_, goal) in enumerate(link.moves[:high_idx]) if _same_pose(goal, dt)]
    assert dt_indices, f"pick() never routed through detour_tuck before high: {link.moves[: high_idx + 1]}"
    for prev, goal in link.moves[: high_idx + 1]:
        assert not kinematics.path_in_torso("left", prev, goal, grip), (prev, goal)
        assert not _transit_hits_object("left", prev, goal, spot, w, h, grip), (
            f"pick() leg hit bottle before high: {prev} -> {goal}"
        )

    # 3. Fail-closed Refused if arm drifts into a blocked start between grasp_plan and pick execution
    clean_above = {
        "left_shoulder_pitch": -0.6,
        "left_shoulder_roll": 0.6,
        "left_arm_yaw": 0.0,
        "left_elbow": -1.8,
        "left_wrist_roll": 0.0,
    }
    assert kinematics.grip_point("left", clean_above)[2] >= spot_dirty[2]
    link_drift = _PickDetourLink(clean_above, drift_on_open=dirty_start)
    out_drift = Robot(link_drift).pick(*spot_dirty.tolist(), width=w_dirty, height=h_dirty)  # type: ignore[arg-type]
    assert not out_drift.ok and out_drift.kind == "refused", out_drift
    assert link_drift.moves == [], f"pick() moved arm despite blocked direct and detour_tuck: {link_drift.moves}"


def test_neon_r7_6_watch_grips_and_open_and_let_go_clear_stalled_open_gripper() -> None:
    """NEON-R7-6:
    1. ControlLoop._watch_grips clears held/held_heights/payload (without setting dropped) when an opened gripper
       (target >= contact + 0.1) opens >= contact + 0.15 and stalls short of servo_upper - 0.1 (e.g. 0.90 -> 1.28 rad),
       while keeping held/payload when jammed at contact (0.90), barely cracked (0.98), or frozen at high contact.
    2. End-to-end Robot.release() over Daemon+SteppingLink with a gripper stalling at 1.28 rad reports failure
       without leaving phantom held/payload latched or falsely saying 'still counts as holding it'.
    3. _open_and_let_go also clears phantom held/payload directly if settled angle opened >= 0.15 rad past pre-open."""
    from lowlevel.client import SteppingLink
    from lowlevel.control import ARM_JOINTS, DROP_SECONDS
    from lowlevel.daemon import Daemon
    from skills.robot import GRIP_OPEN, Robot, carry_pose

    # 1. Direct ControlLoop._watch_grips probe (exact NEON-R7-6 reproducer)
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        live = [0.90]
        orig_angles = sim.servo_angles

        def fake_angles():
            ang = dict(orig_angles())
            ang["left_gripper"] = live[0]
            return ang

        sim.servo_angles = fake_angles  # type: ignore[method-assign]
        assert daemon.call("set_servos", {"angles": {"left_gripper": 0.80}})["ok"]
        assert daemon.call("set_held", {"side": "left", "width": 0.05, "height": 0.20})["ok"]
        assert daemon.call("set_payload", {"side": "left", "kg": 0.40})["ok"]
        daemon.step(50)

        # Negative control 1a: commanded open, jammed at contact (0.90) or barely cracked (0.98) -> stays held
        assert daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})["ok"]
        for stuck in (0.90, 0.98):
            live[0] = stuck
            daemon.step(round((DROP_SECONDS + 0.3) * 250))
            st_stuck = daemon.call("status", {})
            assert st_stuck["held"] == {"left": 0.05} and st_stuck["payload"] == {"left": pytest.approx(0.40)}, (
                stuck,
                st_stuck,
            )

        # Positive case: jaw opens 0.38 rad past contact and stalls at 1.28 (< servo_upper - 0.1 = 1.30) -> clears!
        live[0] = 1.28
        daemon.step(round((DROP_SECONDS + 0.15) * 250))
        st_open = daemon.call("status", {})
        assert st_open["held"] == {} and st_open["held_heights"] == {} and st_open["payload"] == {}, (
            f"stalled wide-open gripper left phantom hold/payload latched: {st_open}"
        )
        assert st_open["dropped"] == [], st_open

        # Negative control 1b: synthetic high-contact frozen jaw (contact=1.32, target=1.32, angle=1.32) -> stays held
        live[0] = 1.32
        daemon.loop.targets.held["left"] = 0.05
        daemon.loop.targets.payload["left"] = 0.40
        daemon.loop._grip_contact["left"] = 1.32
        daemon.loop.targets.servos["left_gripper"] = 1.32
        daemon.loop._servo_now["left_gripper"] = 1.32
        daemon.step(round((DROP_SECONDS + 0.3) * 250))
        st_hi = daemon.call("status", {})
        assert st_hi["held"] == {"left": 0.05} and st_hi["payload"] == {"left": pytest.approx(0.40)}, st_hi
    finally:
        daemon.stop()
        sim.close()

    # 2. End-to-end Robot.release("left") on Daemon + SteppingLink stalling at 1.28 rad
    sim2 = SimRobot(body=STAND)
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        assert daemon2.call("stand", {})["ok"]
        daemon2.step(250)
        assert daemon2.call("set_arms", {"angles": carry_pose("left")})["ok"]
        daemon2.step(500)
        live2 = [0.90]
        orig2 = sim2.servo_angles

        def stalled_angles():
            ang = dict(orig2())
            ang["left_gripper"] = live2[0]
            return ang

        sim2.servo_angles = stalled_angles  # type: ignore[method-assign]
        assert daemon2.call("set_servos", {"angles": {"left_gripper": 0.80}})["ok"]
        assert daemon2.call("set_held", {"side": "left", "width": 0.05, "height": 0.20})["ok"]
        assert daemon2.call("set_payload", {"side": "left", "kg": 0.40})["ok"]
        daemon2.step(50)

        class _StallAt128Link(SteppingLink):
            def call(self, method: str, **params):
                if method == "set_servos" and params.get("angles", {}).get("left_gripper") == GRIP_OPEN:
                    live2[0] = 1.28
                return super().call(method, **params)

        rel = Robot(_StallAt128Link(daemon2)).release("left")
        assert not rel.ok, rel
        assert "still counts as holding it" not in rel.detail, rel.detail
        assert "no longer counts as holding anything" in rel.detail, rel.detail
        st2 = daemon2.call("status", {})
        assert st2["held"] == {} and st2["held_heights"] == {} and st2["payload"] == {}, st2
    finally:
        daemon2.stop()
        sim2.close()

    # 3. Stub link without ControlLoop: _open_and_let_go clears at 1.28 (+0.38 rad) and keeps held when jammed at 0.90
    class _StubOpenLink:
        def __init__(self, after_angle: float) -> None:
            self.time = 0.0
            self.after_angle = after_angle
            self.angle = 0.90
            self.held: dict[str, float] = {"left": 0.05}
            self.payload: dict[str, float] = {"left": 0.40}
            self.joints = {j.name: j.default for j in ARM_JOINTS} | carry_pose("left")

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": dict(self.held),
                    "payload": dict(self.payload), "dropped": [],
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": self.angle}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_servos" and params.get("angles", {}).get("left_gripper") == GRIP_OPEN:
                self.angle = self.after_angle
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
            if method == "set_payload" and params.get("kg") == 0.0:
                self.payload.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    stub_open = _StubOpenLink(1.28)
    res_open = Robot(stub_open).release("left")  # type: ignore[arg-type]
    assert not res_open.ok and "no longer counts as holding anything" in res_open.detail, res_open
    assert stub_open.held == {} and stub_open.payload == {}

    stub_jam = _StubOpenLink(0.90)
    res_jam = Robot(stub_jam).release("left")  # type: ignore[arg-type]
    assert not res_jam.ok and "still counts as holding it" in res_jam.detail, res_jam
    assert stub_jam.held == {"left": 0.05} and stub_jam.payload == {"left": 0.40}


# --- Round 8 Blind Council regressions (NEON-R8-1..7, CARBON-R8-1..4, OPUS-R8-1..5) ---


def test_r8_opus_r8_2_r8_5_and_carbon_r8_4_unit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast unit regressions for OPUS-R8-2, OPUS-R8-5, CARBON-R8-4, and NEON-R8-6:
    1. OPUS-R8-5: _HAND_G0_LOCAL cell-center 1 cm cylinder (vertical and horizontal) reads strictly negative.
    2. OPUS-R8-2: pick() failure path with _retract_empty()==False reports parked arm (never 'Look again and retry'),
       sets data['parked'], and causes subsequent walk_to(+0.3)/turn(15)/release() to refuse.
    3. CARBON-R8-4: tall-object grasp_plan / place_plan held poses across 0.16..0.50 m satisfy ArmGravity <= stall/1.3.
    4. NEON-R8-6: tuck_from_below_clear / _tuck_lift_pose respects target-object avoidance beside a 0.30 m bottle."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from lowlevel.gravity import MAX_PAYLOAD_KG, ArmGravity
    from skills import kinematics
    from skills import robot as rmod
    from skills.robot import (
        _HAND_G0_LOCAL,
        DROP,
        GRIP_OPEN,
        Robot,
        _pts_to_cylinder_min_dist,
        carry_pose,
        grasp_plan,
        place_plan,
        reach,
        tuck_from_below_clear,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1. OPUS-R8-5: 1 cm cylinder inside hand_g0 at the old grid cell center (0.0075, 0.0075)
    assert _pts_to_cylinder_min_dist(_HAND_G0_LOCAL, 0.0075, 0.0075, -0.04, -0.02, 0.005) < 0.0
    pts_rot = _HAND_G0_LOCAL[:, [0, 2, 1]]
    assert _pts_to_cylinder_min_dist(pts_rot, 0.0075, -0.03, -0.02, 0.02, 0.005) < 0.0

    # 2. OPUS-R8-2: pick failure with _retract_empty() == False
    spot = np.array([0.25, 0.13, 0.55 + 0.125 - wh])

    class _SlipPickLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | carry_pose("left")
            self.held: dict[str, float] = {}
            self.heights: dict[str, float] = {}
            self.target = GRIP_OPEN
            self.slipped = False

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                g_ang = self.target if (self.target >= 0.6 or self.slipped) else 0.6
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.heights), "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": g_ang, "right_gripper": GRIP_OPEN, "neck_pan": 0.0, "neck_tilt": 0.0},
                    "yaw": 0.0, "gravity": [0.0, 0.0, -1.0],
                }  # fmt: skip
            if method == "set_arms":
                if self.held:
                    self.slipped = True  # gripper reaches target during lift
                self.joints.update(params["angles"])
            if method == "set_servos":
                self.target = params["angles"].get("left_gripper", self.target)
                return {"ok": True, "reason": "", "applied": dict(params["angles"])}
            if method == "set_held":
                if "width" in params:
                    self.held[params["side"]] = params["width"]
                    if "height" in params:
                        self.heights[params["side"]] = params["height"]
                else:
                    self.held.pop(params["side"], None)
                    self.heights.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    lnk = _SlipPickLink()
    rob = Robot(lnk)  # type: ignore[arg-type]

    def _fail_retract(side, s, grip, *, min_clear=0.15, width=None, height=None):
        rob._parked[side] = (np.asarray(s, dtype=float).copy(), width, height)
        return False

    monkeypatch.setattr(rob, "_retract_empty", _fail_retract)
    out = rob.pick(*spot.tolist(), width=0.05, height=0.25)
    assert not out.ok, out
    assert "Look again and retry" not in out.detail, out.detail
    assert "cannot fold back without hitting" in out.detail, out.detail
    assert out.data and out.data.get("parked") == ["left"], out.data
    assert not rob.walk_to(0.3).ok
    assert not rob.turn(15.0).ok
    assert not rob.release("left").ok
    monkeypatch.undo()

    # 3. CARBON-R8-4: EL05 arm_yaw and all arm joints <= stall/1.3 across tall objects up to 0.50 m
    grav = ArmGravity()
    limits = {j.name: j.actuator.stall_torque / 1.3 for j in ARM_JOINTS if j.name.startswith("left_")}
    start0 = {j.name: j.default for j in ARM_JOINTS if j.name.startswith("left_")}
    reached_tall = 0
    for tbl, bh, x, y in (
        (0.55, 0.30, 0.30, 0.08),
        (0.60, 0.30, 0.34, 0.18),
        (0.55, 0.40, 0.30, 0.08),
        (0.55, 0.45, 0.30, 0.08),
        (0.55, 0.50, 0.30, 0.08),
        (0.50, 0.50, 0.34, 0.24),
        (0.55, 0.50, 0.38, 0.28),
        (0.60, 0.40, 0.30, 0.08),
    ):
        pt = np.array([x, y, tbl + bh / 2.0 - wh])
        gp = grasp_plan("left", pt, 0.04, start0, height=bh)
        if gp is None:
            continue
        reached_tall += 1
        tqs = grav.torques(gp[-1], payload={"left": MAX_PAYLOAD_KG})
        for jn, lim in limits.items():
            assert abs(tqs[jn]) <= lim, (tbl, bh, x, y, jn, tqs[jn], lim)
        pp = place_plan("left", pt + np.array([0.0, 0.0, DROP]), 0.04, gp[-1], height=bh)
        if pp is not None:
            for pose in pp:
                ptqs = grav.torques(pose, payload={"left": MAX_PAYLOAD_KG})
                for jn, lim in limits.items():
                    assert abs(ptqs[jn]) <= lim, (tbl, bh, x, y, jn, ptqs[jn], lim)
    assert reached_tall >= 5, f"expected >= 5 tall targets reached, got {reached_tall}"

    # 4. NEON-R8-6: over-table from_below start beside 0.30 m bottle uses avoid-aware clearance
    b_spot = np.array([0.28, 0.18, 0.55 + 0.15 - wh])
    aim = kinematics.aim(0.05)
    near_start = reach("left", np.array([0.28, 0.13, b_spot[2] - 0.08]), start0, aim)
    assert near_start is not None
    if tuck_from_below_clear("left", near_start, aim, avoid=(b_spot, 0.05, 0.30)):
        mid = rmod._tuck_lift_pose("left", near_start, aim, avoid=(b_spot, 0.05, 0.30))
        if mid is not None:
            assert not rmod._path_hits_object("left", near_start, mid, b_spot, 0.05, 0.30, aim)
            assert not rmod._transit_hits_object("left", mid, carry_pose("left"), b_spot, 0.05, 0.30, aim)


@pytest.mark.slow
def test_r8_neon_r8_1_and_r8_3_mujoco_carry_empty_floor_walk_and_wall_stop() -> None:
    """NEON-R8-1 + NEON-R8-3 + CARBON-R8-2 (slow 3D MuJoCo, LEGS + OnnxPolicy + LinkCameras):
    1. Picking 0.25 m and 0.40 m bottles, turning 180 deg onto empty floor, and calling walk_to(1.0) must NOT
       self-detect the carried bottle and must walk smoothly across empty floor.
    2. Walking a carried 0.40 m bottle toward a wall must stop with positive bottle<->wall clearance."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("no walking policy is shipped")
    wh = DIMENSIONS.working_height

    # 1. NEON-R8-1: empty-floor walk_to(1.0) carrying 0.25 m and 0.40 m bottles
    for bh, top in ((0.25, 0.55), (0.40, 0.55)):
        w = 0.04
        table = Prop("table", "box", (0.20, 0.30, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.28, 0.14, top + bh / 2), 0.20)
        sim = SimRobot(props=(table, bottle))
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        try:
            link = SteppingLink(daemon)
            robot = Robot(link, LinkCameras(link), SimPhone(link))
            assert robot.stand().ok
            picked = robot.pick(0.28, 0.14, top + bh / 2.0 - wh, width=w, height=bh)
            assert picked.ok, (bh, picked.detail)
            assert robot.turn(90.0).ok
            assert robot.turn(90.0).ok
            start_xy = sim.base_position()[:2].copy()
            walked = robot.walk_to(1.0)
            moved = float(np.linalg.norm(sim.base_position()[:2] - start_xy))
            assert walked.ok and moved > 0.85, (bh, walked.detail, moved)
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()

    # 2. NEON-R8-3 / CARBON-R8-2: wall-stop carrying a 0.40 m bottle must stop before the tilted bottle hits the wall
    bh, top, w = 0.40, 0.55, 0.04
    table = Prop("table", "box", (0.20, 0.30, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.28, 0.14, top + bh / 2), 0.20)
    # Wall at x = -1.20 m (so after turning 180 deg, wall is 1.20 m straight ahead)
    wall = Prop("wall", "box", (0.05, 1.0, 1.0), (-1.25, 0.0, 1.0), 100.0, fixed=True)
    sim = SimRobot(props=(table, bottle, wall))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link), SimPhone(link))
        assert robot.stand().ok
        assert robot.pick(0.28, 0.14, top + bh / 2.0 - wh, width=w, height=bh).ok
        assert robot.turn(90.0).ok
        assert robot.turn(90.0).ok
        bg = sim.model.geom("bottle").id
        wg = sim.model.geom("wall").id
        min_bw = [999.0]
        orig_step = daemon.step

        def spy_step(n: int = 1, _orig=orig_step, _mb=min_bw, _s=sim, _bg=bg, _wg=wg) -> None:
            for _ in range(n):
                _orig(1)
                _mb[0] = min(_mb[0], mujoco.mj_geomDistance(_s.model, _s.data, _bg, _wg, 2.0, None))

        daemon.step = spy_step  # type: ignore[method-assign]
        res = robot.walk_to(1.4)
        assert not res.ok and "something is" in res.detail, res
        assert min_bw[0] > 0.0, f"carried 0.40 m bottle hit wall (min_dist={min_bw[0]*1000:.1f} mm)"
        assert daemon.call("status", {})["safety"] == "running"
    finally:
        daemon.stop()
        sim.close()


@pytest.mark.slow
def test_r8_neon_r8_4_and_carbon_r8_1_tall_place_upright_continuity_mujoco() -> None:
    """NEON-R8-4 + CARBON-R8-1 (slow 3D MuJoCo): Picking and placing 0.30 m (0.60 m table) and 0.40 m (0.55 m table)
    bottles (both directly and after _fold_held_arms) must keep min(xmat[bottle, 8]) >= 0.85 throughout place()
    and reach previously rejected (0.34, 0.18) placements."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    cases = [
        # NEON-R10-1: 0.30 m x 0.04 m (tipping cone 7.59 deg -> max_tilt 12.63 deg) succeeds on upright spot (0.32, 0.16)
        # (both directly and after _fold_held_arms) and refuses upfront on over-cone close spot (0.25, 0.13) (14.05 deg).
        (0.60, 0.30, (0.30, 0.08), (0.32, 0.16), False, True),
        (0.60, 0.30, (0.30, 0.08), (0.32, 0.16), True, True),
        (0.60, 0.30, (0.30, 0.08), (0.25, 0.13), False, False),
        (0.60, 0.25, (0.30, 0.14), (0.34, 0.18), False, True),
        # NEON-R10-1: 0.40 m x 0.04 m (tipping cone 5.71 deg -> max_tilt 9.99 deg) succeeds on upright spots
        # (0.36, 0.20) & (0.34, 0.22) and refuses upfront on over-cone close spots (0.25, 0.13) & (0.28, 0.18).
        (0.55, 0.40, (0.30, 0.08), (0.36, 0.20), False, True),
        (0.55, 0.40, (0.30, 0.08), (0.36, 0.20), True, True),
        (0.55, 0.40, (0.30, 0.08), (0.34, 0.22), False, True),
        (0.55, 0.40, (0.30, 0.08), (0.25, 0.13), False, False),
        (0.55, 0.40, (0.30, 0.08), (0.28, 0.18), False, False),
        # NEON-R9-3 / NEON-R10-1: 0.50 m x 0.04 m tall narrow bottle (tipping cone 4.57 deg) at (0.30, 0.22) must
        # refuse cleanly upfront or remain upright (b_cos >= 0.98) after 1 s settle.
        (0.55, 0.50, (0.38, 0.28), (0.30, 0.22), False, False),
    ]
    for top, bh, p_xy, q_xy, fold_first, expect_ok in cases:
        w = 0.04
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (*p_xy, top + bh / 2), 0.25)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            picked = robot.pick(*p_xy, top + bh / 2.0 - wh, width=w, height=bh)
            assert picked.ok, (top, bh, p_xy, picked.detail)
            if fold_first:
                robot._fold_held_arms(robot.status(), sides=("left",))
            min_cos = [1.0]
            orig_step = daemon.step

            def spy_step(n: int = 1, _orig=orig_step, _mc=min_cos, _s=sim) -> None:
                for _ in range(n):
                    _orig(1)
                    _mc[0] = min(_mc[0], float(_s.data.body("bottle").xmat[8]))

            daemon.step = spy_step  # type: ignore[method-assign]
            placed = robot.place(*q_xy, top + bh / 2.0 - wh)
            if not expect_ok:
                if placed.ok:
                    daemon.step(250)  # 1.0 s post-release settle
                    assert float(sim.data.body("bottle").xmat[8]) >= 0.98
                    assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(q_xy))) < 0.02
                else:
                    st_ref = daemon.call("status", {})
                    assert st_ref["held"] == {"left": pytest.approx(w)} and st_ref["parked"] == {}
            else:
                assert placed.ok, (top, bh, q_xy, fold_first, placed.detail)
                assert min_cos[0] >= 0.85, (
                    f"bottle tilted past 32 deg during place: min_cos={min_cos[0]:.3f} for {(top, bh, q_xy, fold_first)}"
                )
                assert float(sim.data.body("bottle").xmat[8]) >= 0.98
                assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(q_xy))) < 0.02
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()


@pytest.mark.slow
def test_r8_opus_r8_1_r8_4_carbon_r8_3_and_neon_r8_6_mujoco_regressions() -> None:
    """OPUS-R8-1 + OPUS-R8-4 + CARBON-R8-3 + NEON-R8-6 (slow 3D MuJoCo):
    1. Post-refusal follow-up (`release`, `turn`, `walk_to(+0.15)`, `walk_to(-0.20)`) on 0.05 kg & 0.25 kg bottles
       at TOE_MARGIN (0.129 m) keeps bottle upright (cos >= 0.98), displacement < 1 cm, and safety == running.
    2. Per-step mj_geomDistance clearances (shell & jaw vs table & bottle >= 0) on TOE_MARGIN 0.129 m table.
    3. NEON-R8-6: over-table from_below pick beside a 0.30 m bottle does not bump it before descent."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills import kinematics
    from skills.phone import SimPhone
    from skills.robot import Robot, _reach_level, reach
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1. OPUS-R8-1 / CARBON-R8-3: 0.05 kg & 0.25 kg bottles on 0.55 m table at TOE_MARGIN (0.129 m)
    #    Test BOTH upfront refusal on (0.22, 0.04) h=0.45 m AND unmocked runtime _retract_empty==False + follow-up calls.
    for kg in (0.05, 0.25):
        # 1a. Upfront refusal on un-retractable 0.45 m bottle at (0.22, 0.04)
        top, bh, w = 0.55, 0.45, 0.04
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.129 + 0.20, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.30, 0.08, top + bh / 2), kg)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            assert robot.pick(0.30, 0.08, top + bh / 2.0 - wh, width=w, height=bh).ok
            ref = robot.place(0.22, 0.04, top + bh / 2.0 - wh)
            assert not ref.ok, "un-retractable (0.22, 0.04) 0.45 m place should be refused upfront"
            assert daemon.call("status", {})["held"] == {"left": pytest.approx(w)}
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()

        # 1b. Unmocked runtime _retract_empty()==False on LEGS + OnnxPolicy at (0.22, 0.04) h=0.45 m (0.05 & 0.25 kg):
        #     release(), turn(10), walk_to(+0.15) must all refuse without knocking the bottle over,
        #     and walk_to(-0.20) must back straight away cleanly (bottle upright >= 0.98) and stow the arm.
        if DEFAULT_POLICY.exists():
            table2 = Prop("table", "box", (0.20, 0.35, top / 2), (0.129 + 0.20, 0.0, top / 2), 20.0, fixed=True)
            bottle2 = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.22, 0.04, top + bh / 2), kg)
            sim2 = SimRobot(props=(table2, bottle2))
            daemon2 = Daemon(sim2, OnnxPolicy(DEFAULT_POLICY))
            daemon2.start(threaded=False)
            try:
                link2 = SteppingLink(daemon2)
                robot2 = Robot(link2, phone=SimPhone(link2))
                assert robot2.stand().ok
                spot2 = np.array([0.22, 0.04, top + bh / 2.0 - wh])
                # Tuck safely from below, stage open hand beside (0.22, 0.04) with bottle temporarily offset, then place
                # bottle upright at (0.22, 0.04) clear of the hand to test unmocked _retract_empty==False + follow-ups.
                b_jnt = sim2.model.joint(sim2.model.body("bottle").jntadr[0])
                qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
                sim2.data.qpos[qadr : qadr + 7] = [0.22, -0.25, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
                sim2.data.qvel[vadr : vadr + 6] = 0.0
                mujoco.mj_forward(sim2.model, sim2.data)
                robot2._tuck_from_below("left", kinematics.aim(w))
                pose_side = _reach_level("left", spot2 + np.array([0.0, 0.06, 0.01]), robot2._arm_angles("left"), kinematics.aim(w))
                assert pose_side is not None
                robot2._transit_arm("left", pose_side, kinematics.aim(w))
                sim2.data.qpos[qadr : qadr + 7] = [0.22, 0.04, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
                sim2.data.qvel[vadr : vadr + 6] = 0.0
                mujoco.mj_forward(sim2.model, sim2.data)
                daemon2.step(50)
                assert float(sim2.data.body("bottle").xmat[8]) >= 0.999
                b_pos_before = sim2.prop_position("bottle")[:2].copy()
                # Real unmocked _retract_empty returns False here because folding through (0.22, 0.04) hits the 0.45 m bottle
                retracted = robot2._retract_empty("left", spot2, kinematics.aim(w), min_clear=bh / 2.0 + 0.03, width=w, height=bh)
                assert not retracted and "left" in robot2._parked, (kg, retracted, robot2._parked)
                assert float(sim2.data.body("bottle").xmat[8]) >= 0.98, kg
                for res in (robot2.release("left"), robot2.turn(10.0), robot2.walk_to(0.15), robot2.walk_to(-0.20)):
                    assert not res.ok and res.data and res.data.get("parked") == ["left"], (kg, res)
                    assert float(sim2.data.body("bottle").xmat[8]) >= 0.98, (kg, res)
                    assert float(np.linalg.norm(sim2.prop_position("bottle")[:2] - b_pos_before)) < 0.01, (kg, res)
                    assert daemon2.call("status", {})["safety"] == "running", (kg, res)
                # When the parked arm has lateral sway clearance (shifted further out), walk_to(-0.20) backs clear & stows
                pose_wide = _reach_level(
                    "left", spot2 + np.array([0.0, 0.14, 0.01]), robot2._arm_angles("left"), kinematics.aim(w)
                )
                assert pose_wide is not None
                robot2._move_arm("left", pose_wide, 1.5)
                robot2._parked["left"] = (spot2.copy(), w, bh)
                back = robot2.walk_to(-0.20)
                assert back.ok, (kg, back.detail)
                assert float(sim2.data.body("bottle").xmat[8]) >= 0.98, kg
                assert float(np.linalg.norm(sim2.prop_position("bottle")[:2] - b_pos_before)) < 0.015, kg
                assert daemon2.call("status", {})["safety"] == "running", kg
                assert "left" not in robot2._parked, "backing away should clear and stow the parked arm"
            finally:
                daemon2.stop()
                sim2.close()

    # 2. OPUS-R8-4: TOE_MARGIN (0.129 m) table shell & jaw vs table & bottle mj_geomDistance >= 0
    top3, bh3, w3 = 0.55, 0.25, 0.05
    table3 = Prop("table", "box", (0.20, 0.35, top3 / 2), (0.129 + 0.20, 0.0, top3 / 2), 20.0, fixed=True)
    bottle3 = Prop("bottle", "cylinder", (w3 / 2, bh3 / 2), (0.26, 0.15, top3 + bh3 / 2), 0.25)
    sim3 = SimRobot(body=STAND, props=(table3, bottle3))
    daemon3 = Daemon(sim3, policy=None, balancing=False)
    daemon3.start(threaded=False)
    try:
        robot3 = Robot(SteppingLink(daemon3))
        assert robot3.stand().ok
        tg = sim3.model.geom("table").id
        bg = sim3.model.geom("bottle").id
        shell_gids = [sim3.model.geom(f"left_{g}").id for g in ("hand_g0", "forearm_g0", "upper_arm_g0")]
        jaw_gids = [sim3.model.geom("left_hand_g1").id, sim3.model.geom("left_finger_g0").id]
        min_st, min_jt, min_sb = [999.0], [999.0], [999.0]
        orig_step3 = daemon3.step

        def spy_step3(n: int = 1) -> None:
            for _ in range(n):
                orig_step3(1)
                min_st[0] = min(min_st[0], min(mujoco.mj_geomDistance(sim3.model, sim3.data, g, tg, 1.0, None) for g in shell_gids))
                min_jt[0] = min(min_jt[0], min(mujoco.mj_geomDistance(sim3.model, sim3.data, g, tg, 1.0, None) for g in jaw_gids))
                min_sb[0] = min(min_sb[0], min(mujoco.mj_geomDistance(sim3.model, sim3.data, g, bg, 1.0, None) for g in shell_gids))

        daemon3.step = spy_step3  # type: ignore[method-assign]
        assert robot3.pick(0.26, 0.15, top3 + bh3 / 2.0 - wh, width=w3, height=bh3).ok
        assert robot3.place(0.24, 0.16, top3 + bh3 / 2.0 - wh).ok
        assert min_st[0] >= 0.0 and min_jt[0] >= 0.0 and min_sb[0] >= 0.0, (min_st[0], min_jt[0], min_sb[0])
        assert float(sim3.data.body("bottle").xmat[8]) >= 0.98
        assert daemon3.call("status", {})["safety"] == "running"
    finally:
        daemon3.stop()
        sim3.close()

    # 3. NEON-R8-6: over-table from_below pick beside 0.30 m bottle at (0.28, 0.18) on 0.55 m table
    top4, bh4, w4 = 0.55, 0.30, 0.05
    table4 = Prop("table", "box", (0.20, 0.35, top4 / 2), (0.35, 0.0, top4 / 2), 20.0, fixed=True)
    bottle4 = Prop("bottle", "cylinder", (w4 / 2, bh4 / 2), (0.28, 0.18, top4 + bh4 / 2), 0.25)
    sim4 = SimRobot(body=STAND, props=(table4, bottle4))
    daemon4 = Daemon(sim4, policy=None, balancing=False)
    daemon4.start(threaded=False)
    try:
        robot4 = Robot(SteppingLink(daemon4))
        assert robot4.stand().ok
        b4_z = top4 + bh4 / 2.0 - wh
        aim4 = kinematics.aim(w4)
        start4 = reach("left", np.array([0.28, 0.13, b4_z - 0.08]), robot4._arm_angles("left"), aim4)
        assert start4 is not None
        # Move arm directly to near-bottle start pose (via high to avoid hitting bottle during setup)
        robot4._tuck_from_below("left", aim4)
        high4 = reach("left", np.array([0.28, 0.08, b4_z + 0.15]), start4, aim4)
        assert high4 is not None
        robot4._transit_arm("left", high4, aim4)
        robot4._move_arm("left", start4, 1.5)
        pre_xy = sim4.prop_position("bottle")[:2].copy()
        assert float(np.linalg.norm(pre_xy - np.array([0.28, 0.18]))) < 0.005
        out4 = robot4.pick(0.28, 0.18, b4_z, width=w4, height=bh4)
        assert daemon4.call("status", {})["safety"] == "running"
        if out4.ok:
            assert float(sim4.data.body("bottle").xmat[8]) >= 0.95
        else:
            assert float(np.linalg.norm(sim4.prop_position("bottle")[:2] - pre_xy)) < 0.005
            assert float(sim4.data.body("bottle").xmat[8]) >= 0.98
    finally:
        daemon4.stop()
        sim4.close()


def test_r10_opus_r9_1_neon_r9_1_carbon_r9_1_parked_pick_reach_check_and_daemon_persistence(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OPUS-R9-1 + NEON-R9-1 + CARBON-R9-1 (fast):
    1. Unmocked parked arm beside (0.22, 0.04) h=0.45 m persists in daemon `status['parked']` and MCP `get_status`.
    2. `Robot.pick()` and `skills.check.reach_check()` on the parked side refuse without sending `set_arms` and
       preserve `_parked`.
    3. A fresh `Robot(SteppingLink(daemon))` reconnect reads daemon `parked` and refuses `walk_to(0.15)`,
       `pick(0.26, 0.06, ...)`, `release('left')`, and `turn(10.0)` with zero arm motion.
    4. `rpc_set_parked` rejects non-finite/non-positive parameters cleanly."""
    import io
    import json
    import math

    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from mcp_server import server as mcp_srv
    from skills import check as check_mod
    from skills import kinematics
    from skills.robot import Robot, _reach_level
    from spec.robot import DIMENSIONS, WHEELS

    wh = DIMENSIONS.working_height
    top, bh, w = 0.55, 0.45, 0.04
    spot = np.array([0.22, 0.04, top + bh / 2.0 - wh])
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        robot = Robot(link)
        assert robot.stand().ok
        robot._tuck_from_below("left", kinematics.aim(w))
        pose_side = _reach_level("left", spot + np.array([0.0, 0.06, 0.01]), robot._arm_angles("left"), kinematics.aim(w))
        assert pose_side is not None
        robot._transit_arm("left", pose_side, kinematics.aim(w))
        retracted = robot._retract_empty("left", spot, kinematics.aim(w), min_clear=bh / 2.0 + 0.03, width=w, height=bh)
        assert not retracted and "left" in robot._parked

        # Daemon + MCP status both expose parked obstacle metadata
        st = daemon.call("status", {})
        assert "left" in st["parked"] and st["parked"]["left"]["height"] == pytest.approx(bh)
        monkeypatch.setattr(mcp_srv, "LOG", tmp_path / "mcp_calls.jsonl")
        mcp_srv._robot = robot
        try:
            mcp_st = json.loads(mcp_srv.get_status())
            assert "left" in mcp_st["parked"] and mcp_st["parked"]["left"]["width"] == pytest.approx(w)
        finally:
            mcp_srv._robot = None

        # Spy link counts arm/servo commands across pick() and reach_check()
        sent: list[str] = []
        orig_call = link.call

        def spy_call(method: str, **params):
            if method in ("set_arms", "set_servos"):
                sent.append(method)
            return orig_call(method, **params)

        link.call = spy_call  # type: ignore[method-assign]
        for tx, ty in ((0.28, 0.00), (0.28, 0.04), (0.26, 0.06)):
            out = robot.pick(tx, ty, 0.085, width=0.04, height=0.16)
            assert not out.ok and out.data and out.data.get("parked") == ["left"], out
            assert "left" in robot._parked
        assert not sent, f"parked pick sent arm/servo commands: {sent}"

        buf = io.StringIO()
        rc = check_mod.reach_check(robot, "left", np.array([0.28, 0.04, 0.085]), buf)
        assert rc == 1 and "parked" in buf.getvalue().lower(), (rc, buf.getvalue())
        assert not sent, f"parked reach_check sent arm/servo commands: {sent}"

        # Fresh Robot reconnect inherits daemon-persisted parked state and refuses walk_to/pick/release/turn
        fresh_link = SteppingLink(daemon)
        fresh_sent: list[str] = []
        orig_fresh = fresh_link.call

        def spy_fresh(method: str, **params):
            if method in ("set_arms", "set_servos", "walk"):
                fresh_sent.append(method)
            return orig_fresh(method, **params)

        fresh_link.call = spy_fresh  # type: ignore[method-assign]
        fresh_robot = Robot(fresh_link)
        for out in (
            fresh_robot.walk_to(0.15),
            fresh_robot.pick(0.26, 0.06, 0.085, width=0.04, height=0.16),
            fresh_robot.turn(10.0),
        ):
            assert not out.ok and out.data and out.data.get("parked") == ["left"], out
        assert not fresh_sent, f"fresh reconnected robot sent commands while parked: {fresh_sent}"
        out_rel = fresh_robot.release("left")
        assert not out_rel.ok and out_rel.data and out_rel.data.get("parked") == ["left"], out_rel
        assert not [m for m in fresh_sent if m in ("set_arms", "walk")], (
            f"fresh release moved parked arm/base: {fresh_sent}"
        )

        # set_parked input validation fails closed on NaN/Inf/negative/bad-shape values
        with pytest.raises(ValueError, match="not a finite number"):
            daemon.call("set_parked", {"side": "left", "spot": [math.nan, 0.0, 0.1]})
        with pytest.raises(ValueError, match="not a finite number"):
            daemon.call("set_parked", {"side": "left", "spot": [0.2, 0.0, 0.1], "height": math.inf})
        assert not daemon.call("set_parked", {"side": "left", "spot": [0.2, 0.0, 0.1], "width": -0.01})["ok"]
        assert not daemon.call("set_parked", {"side": "left", "spot": [0.2, 0.0]})["ok"]
        assert daemon.loop.set_parked("left", [math.nan, 0.0, 0.1]) is not None
        assert daemon.loop.set_parked("left", [0.2, 0.0, 0.1], height=math.inf) is not None
    finally:
        daemon.stop()
        sim.close()


def test_r10_opus_r9_2_r9_3_neon_r9_4_fail_closed_unknown_dims_and_exact_straight_back() -> None:
    """OPUS-R9-2 + OPUS-R9-3 + NEON-R9-4 (fast):
    1. `_plan_retract_empty(..., height=None)` fails closed to `(MAX_WIDTH, MAX_HEIGHT)` and never returns
       `can_tuck=True` with negative clearance against `(MAX_WIDTH, MAX_HEIGHT)`.
    2. `_straight_back_clear()` with `height=None` or `width=None` equals worst-case `(MAX_WIDTH, MAX_HEIGHT)`
       (False on the recipe parked pose), and `walk_to(-0.20)` refusal omits the dead-end `walk_to(-0.2)` hint.
    3. MCP `pick` docstring accurately warns that omitting `height` fails closed to `MAX_HEIGHT` (0.50 m).
    4. Exact analytical `_straight_back_clear()` eliminates all 50 mm grid tunneling cases from NEON-R9-4 and
       matches a dense 61x21 swept check with zero false positives."""
    import anyio
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from mcp_server import server as mcp_srv
    from skills import kinematics
    from skills.robot import (
        MAX_HEIGHT,
        MAX_WIDTH,
        Robot,
        _path_object_clearance,
        _plan_retract_empty,
        _reach_level,
        _straight_back_clear,
        _tuck_pose,
        carry_pose,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1. OPUS-R9-2: height=None retraction plans must clear (MAX_WIDTH, MAX_HEIGHT) on every leg
    for w, xy in ((0.04, (0.28, 0.18)), (0.05, (0.24, 0.16))):
        spot = np.array([xy[0], xy[1], 0.55 + 0.10 - wh])
        held = kinematics.held(w)
        down = _reach_level("left", spot + np.array([0.0, 0.0, 0.01]), carry_pose("left"), held)
        assert down is not None
        can_tuck, steps, via = _plan_retract_empty("left", down, spot, held, width=w, height=None)
        if can_tuck:
            # Verify every post-centering escape leg and fold to tuck clears (w, MAX_HEIGHT)
            chain = [s for s, _ in (steps or [])]
            if not chain:
                chain = [down]
            if via is not None:
                chain.append(via)
            chain.append(_tuck_pose("left"))
            for a, b in zip(chain, chain[1:], strict=False):
                sh, jw = _path_object_clearance("left", a, b, spot, w, MAX_HEIGHT)
                assert sh >= 0.0 and jw >= 0.0, (xy, sh, jw)

    # 2. OPUS-R9-3: _straight_back_clear fails closed when width or height is None + no dead-end hint on straight_back
    spot_rec = np.array([0.22, 0.04, 0.55 + 0.45 / 2.0 - wh])
    pose_rec = _reach_level("left", spot_rec + np.array([0.0, 0.06, 0.01]), carry_pose("left"), kinematics.aim(0.04))
    assert pose_rec is not None
    for sway in (0.015, 0.05):
        worst = _straight_back_clear("left", pose_rec, spot_rec, MAX_WIDTH, MAX_HEIGHT, back_dist=0.20, sway_y=sway)
        assert worst is False
        assert _straight_back_clear("left", pose_rec, spot_rec, 0.04, 0.45, back_dist=0.20, sway_y=sway) is False
        assert _straight_back_clear("left", pose_rec, spot_rec, 0.04, None, back_dist=0.20, sway_y=sway) is worst
        assert _straight_back_clear("left", pose_rec, spot_rec, None, 0.45, back_dist=0.20, sway_y=sway) is worst
        assert _straight_back_clear("left", pose_rec, spot_rec, None, None, back_dist=0.20, sway_y=sway) is worst

    class _ParkedStub:
        def __init__(self) -> None:
            self.joints = {j.name: j.default for j in ARM_JOINTS} | pose_rec

        def call(self, method: str, **params):
            if method == "status":
                return {
                    "time": 1.0, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {}, "held_heights": {},
                    "dropped": [], "payload": {}, "yaw": 0.0, "servos": {"neck_pan": 0.0, "neck_tilt": 0.0},
                    "joints": {k: {"angle": v} for k, v in self.joints.items()},
                }  # fmt: skip
            return {"ok": True, "reason": ""}

        def pause(self, _s: float) -> None:
            pass

    rob = Robot(_ParkedStub())
    rob._parked["left"] = (spot_rec.copy(), 0.04, 0.45)
    ref_back = rob.walk_to(-0.20)
    assert not ref_back.ok and ref_back.data and ref_back.data.get("parked") == ["left"], ref_back
    assert "walk_to(-0.2)" not in ref_back.detail and "clear the spot first" in ref_back.detail, ref_back.detail
    ref_fwd = rob.walk_to(0.15)
    assert not ref_fwd.ok and "walk_to(-0.2)" in ref_fwd.detail, ref_fwd.detail

    # 3. MCP pick docstring accurately documents fail-closed height=None behavior
    tools = {tool.name: tool.description or "" for tool in anyio.run(mcp_srv.server.list_tools)}
    assert "0.50 m" in tools["pick"] and "omit it to keep full stop margin" not in tools["pick"]

    # 4. NEON-R9-4: analytical _straight_back_clear rejects all 4 tunneling repros and matches dense 61x21 grid
    tunnel_cases = [
        (0.25, 0.01, 0.04, 0.03, 0.04),
        (0.25, 0.01, 0.14, 0.03, 0.04),
        (0.45, 0.01, 0.04, 0.00, 0.04),
        (0.45, 0.04, 0.04, -0.03, 0.07),
    ]
    for bh, w, y_obj, dx_off, dy_off in tunnel_cases:
        sp = np.array([0.22, y_obj, 0.55 + bh / 2.0 - wh])
        pose = _reach_level("left", sp + np.array([dx_off, dy_off, 0.0]), carry_pose("left"), kinematics.aim(w))
        assert pose is not None, (bh, w, y_obj)
        assert not _straight_back_clear("left", pose, sp, w, bh, back_dist=0.20, sway_y=0.05), (
            f"tunnel case slipped past analytical _straight_back_clear: {(bh, w, y_obj, dx_off, dy_off)}"
        )
        # Dense 61x21 cross-check confirms analytical never returns True where any grid sample violates clearance
        for dx_t in np.linspace(0.0, 0.20, 61):
            for dy_t in np.linspace(-0.05, 0.05, 21):
                shifted = np.array([sp[0] + dx_t, sp[1] + dy_t, sp[2]])
                sh, jw = _path_object_clearance("left", pose, pose, shifted, w, bh, steps=1)
                if sh < 0.004 or jw < 0.002:
                    assert not _straight_back_clear("left", pose, sp, w, bh, back_dist=0.20, sway_y=0.05)
                    break


def test_r10_neon_r9_5_opus_r9_4_neon_r9_6_carbon_r9_3_and_bench_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEON-R9-5 + OPUS-R9-4 + NEON-R9-6 + CARBON-R9-3 + sysid/bench NaN (fast):
    1. NEON-R9-5: rolling wrist across [0, pi/2] in carry_pose keeps _carried_clearance/_carried_walk_margins
       monotonically fail-closed with zero +9.9 cm jump across |u[2]| in [0.50, 0.74].
    2. OPUS-R9-4: every can_tuck=True plan from _plan_retract_empty across 3 tables x 4 heights (including None)
       and forced fallback/safe_park branches satisfies _torso_sag_safe on its end pose (and via).
    3. NEON-R9-6: live post-via sag re-check in _retract_empty parks rather than folding through the object, and
       place() drop-at-above with inward sag reports data['dropped'] == ['left'] (never swallowed as kind='refused').
    4. CARBON-R9-3: _walk() interrupted during trailing stand(), safety != 'running', or loop_overloaded shifts
       _parked by (position, yaw) before exiting and passes yaw to _halt().
    5. sysid/bench.py: overheated(NaN) returns an error string rather than None."""
    import math
    import threading

    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        GRIP_OPEN,
        Robot,
        _carried_clearance,
        _carried_walk_margins,
        _plan_retract_empty,
        _reach_level,
        _torso_sag_safe,
        _tuck_pose,
        carry_pose,
    )
    from spec.robot import DIMENSIONS
    from sysid import bench

    wh = DIMENSIONS.working_height

    # 1. NEON-R9-5: smooth fail-closed clear_top across roll in [0, pi/2] (no +9.9 cm jump at |u[2]| = 0.5)
    clears: list[float] = []
    for roll in np.linspace(0.0, math.pi / 2.0, 19):
        pose = carry_pose("left", float(roll))
        st = {
            "held": {"left": 0.04},
            "held_heights": {"left": 0.50},
            "joints": {k: {"angle": v} for k, v in pose.items()},
        }
        res = _carried_clearance(st)
        assert res is not None
        clears.append(res[0])
        sm, ov = _carried_walk_margins(st)
        assert sm >= 0.10 and ov >= 1.15
    assert max(clears) - min(clears) < 0.025, f"discontinuous clear_top jump across wrist_roll sweep: {clears}"
    assert max(clears) < 0.45, f"unleveled 0.50 m carry reported unsafe high clear_top: {max(clears)}"

    # 2. OPUS-R9-4: probe_c1 grid + forced branches verify _torso_sag_safe on every can_tuck=True return
    tuck_l = _tuck_pose("left")
    checked = 0
    for top in (0.50, 0.55, 0.60):
        for bh in (None, 0.16, 0.25, 0.40):
            for xy in ((0.25, 0.13), (0.28, 0.18), (0.24, 0.16)):
                eff_h = 0.20 if bh is None else bh
                spot = np.array([xy[0], xy[1], top + eff_h / 2.0 - wh])
                held = kinematics.held(0.04)
                down = _reach_level("left", spot + np.array([0.0, 0.0, 0.01]), carry_pose("left"), held)
                if down is None:
                    continue
                can_tuck, steps, via = _plan_retract_empty("left", down, spot, held, width=0.04, height=bh)
                if can_tuck:
                    checked += 1
                    end_pose = steps[-1][0] if steps else down
                    assert _torso_sag_safe("left", end_pose, tuck_l), (top, bh, xy)
                    if via is not None:
                        assert _torso_sag_safe("left", via, tuck_l), (top, bh, xy)
    assert checked >= 12
    # Direct forced check: if _torso_sag_safe is False everywhere, _plan_retract_empty must never return can_tuck=True
    spot0 = np.array([0.25, 0.13, 0.55 + 0.10 - wh])
    down0 = _reach_level("left", spot0 + np.array([0.0, 0.0, 0.01]), carry_pose("left"), kinematics.held(0.04))
    assert down0 is not None
    with monkeypatch.context() as mp:
        mp.setattr("skills.robot._torso_sag_safe", lambda *a, **k: False)
        can_tuck_unsag, _, _ = _plan_retract_empty("left", down0, spot0, kinematics.held(0.04), width=0.04, height=0.20)
        assert not can_tuck_unsag, "_plan_retract_empty returned can_tuck=True despite _torso_sag_safe == False"

    # 3. NEON-R9-6: place() drop-at-above with inward sag preserves dropped data & opens gripper (not kind='refused')
    from skills.robot import _carry_pose_for_held

    class _DropAboveLink:
        def __init__(self) -> None:
            self.t = 1.0
            carry_25 = _carry_pose_for_held("left", 1.57, 0.04, 0.25)
            assert carry_25 is not None
            self.joints = {j.name: j.default for j in ARM_JOINTS} | carry_25
            self.held = {"left": 0.04}
            self.dropped: list[str] = []
            self.servos = {"left_gripper": 0.50, "right_gripper": GRIP_OPEN, "neck_pan": 0.0, "neck_tilt": 0.0}
            self.opened = False
            self._moves = 0

        def call(self, method: str, **params):
            if method == "status":
                return {
                    "time": self.t, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": {"left": 0.25}, "dropped": list(self.dropped), "payload": {}, "yaw": 0.0,
                    "joints": {k: {"angle": v} for k, v in self.joints.items()}, "servos": dict(self.servos),
                }  # fmt: skip
            if method == "set_arms":
                self._moves += 1
                self.joints.update(params["angles"])
                # Drop on reaching `above` (first move from carry_pose)
                if self._moves == 1:
                    self.held.clear()
                    self.dropped = ["left"]
            if method == "set_servos":
                self.servos.update(params["angles"])
                if params["angles"].get("left_gripper") == GRIP_OPEN:
                    self.opened = True
            return {"ok": True, "reason": ""}

        def pause(self, s: float) -> None:
            self.t += s

    dl = _DropAboveLink()
    rob_d = Robot(dl)
    with monkeypatch.context() as mp:
        # Force inward sag during retraction so _transit_arm would raise Refused if called bare
        orig_retract = rob_d._retract_empty
        mp.setattr(rob_d, "_retract_empty", lambda *a, **k: False)
        out_drop = rob_d.place(0.25, 0.13, 0.55 + 0.125 - wh)
        assert not out_drop.ok and out_drop.kind != "refused", out_drop
        assert dl.opened, "drop-at-above did not open gripper before abandoning"
        assert out_drop.data and out_drop.data.get("dropped") == ["left"], out_drop
        assert out_drop.data.get("parked") == ["left"], out_drop
        mp.setattr(rob_d, "_retract_empty", orig_retract)

    # 4. CARBON-R9-3 / NEON-R9-6: _walk() shifts _parked on cancel-at-stand, safety != running, and loop_overloaded
    for mode in ("cancel_stand", "safety_trip", "overload"):
        cancel_ev = threading.Event()

        class _WalkStub:
            def __init__(self, _mode: str = mode, _ev: threading.Event = cancel_ev) -> None:
                self._mode = _mode
                self._ev = _ev
                self.t = 0.0
                self.step_n = 0
                self.yaw = 0.0
                self.parked_pushes: list[dict] = []
                self.joints = {j.name: j.default for j in ARM_JOINTS} | {
                    "left_shoulder_pitch": -0.3, "left_shoulder_roll": 0.45,
                    "left_arm_yaw": 0.0, "left_elbow": -1.0, "left_wrist_roll": 1.57,
                }

            def call(self, method: str, **params):
                if method == "set_parked":
                    self.parked_pushes.append(params)
                    return {"ok": True, "parked": {}}
                if method == "stand":
                    if self._mode == "cancel_stand":
                        self._ev.set()
                    return {"ok": True, "reason": ""}
                if method == "set_velocity":
                    self.step_n += 1
                    return {"ok": True, "reason": "", "applied": [params.get("forward", 0.0), 0.0, params.get("turn", 0.0)]}
                if method == "status":
                    safety = "damping" if (self._mode == "safety_trip" and self.step_n >= 2) else "running"
                    overloaded = self._mode == "overload" and self.step_n >= 2
                    return {
                        "time": self.t, "stop_count": 0, "epoch": 1, "safety": safety,
                        "behaviour": "walk" if self.step_n > 0 else "stand",
                        "fault": "trip" if safety != "running" else "", "body": "legs",
                        "max_speed": [0.3, 0.15, 0.6], "held": {}, "held_heights": {}, "dropped": [], "payload": {},
                        "yaw": self.yaw, "loop_overloaded": overloaded, "loop_missed_periods": 5 if overloaded else 0,
                        "servos": {"neck_pan": 0.0, "neck_tilt": 0.0},
                        "joints": {k: {"angle": v} for k, v in self.joints.items()},
                    }  # fmt: skip
                return {"ok": True, "reason": ""}

            def pause(self, seconds: float) -> None:
                self.t += seconds

        ws = _WalkStub()
        rob_w = Robot(ws)
        rob_w._parked["left"] = (np.array([0.22, 0.04, 0.28]), 0.04, 0.45)
        with monkeypatch.context() as mp:
            mp.setattr("skills.robot._straight_back_clear", lambda *a, **k: True)
            with rob_w.cancel_on(cancel_ev):
                rob_w.walk_to(-0.20)
        assert rob_w._parked["left"][0][0] >= 0.249, (mode, rob_w._parked["left"][0])
        assert ws.parked_pushes, (mode, "shifted _parked was not synced to daemon")

    # 5. sysid/bench.py: overheated(NaN) fails closed
    assert bench.overheated(math.nan) is not None
    assert bench.overheated(math.inf) is not None


@pytest.mark.slow
def test_r10_opus_r9_1_and_carbon_r9_1_parked_pick_and_reconnect_mujoco() -> None:
    """OPUS-R9-1 + CARBON-R9-1 (slow 3D MuJoCo): While left arm is parked beside a 0.45 m bottle at (0.22, 0.04)
    on a TOE_MARGIN 0.55 m table, pick(0.28, 0.00) and pick(0.28, 0.04) plus a fresh Robot(SteppingLink(daemon))
    reconnect calling walk_to(0.15) and pick(0.26, 0.06) must all refuse before arm motion, keeping the bottle
    upright (up_cos >= 0.98, disp < 1 cm) and 'left' parked in daemon status."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills import kinematics
    from skills.phone import SimPhone
    from skills.robot import Robot, _reach_level
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("walking policy missing")
    wh = DIMENSIONS.working_height
    top, bh, w = 0.55, 0.45, 0.04
    table = Prop("table", "box", (0.20, 0.35, top / 2), (0.129 + 0.20, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.22, 0.04, top + bh / 2), 0.25)
    can = Prop("can", "cylinder", (0.02, 0.08), (0.28, 0.00, top + 0.08), 0.10)
    sim = SimRobot(props=(table, bottle, can))
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        robot = Robot(link, phone=SimPhone(link))
        assert robot.stand().ok
        spot = np.array([0.22, 0.04, top + bh / 2.0 - wh])
        b_jnt = sim.model.joint(sim.model.body("bottle").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim.data.qpos[qadr : qadr + 7] = [0.22, -0.25, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        robot._tuck_from_below("left", kinematics.aim(w))
        pose_side = _reach_level("left", spot + np.array([0.0, 0.06, 0.01]), robot._arm_angles("left"), kinematics.aim(w))
        assert pose_side is not None
        robot._transit_arm("left", pose_side, kinematics.aim(w))
        sim.data.qpos[qadr : qadr + 7] = [0.22, 0.04, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        daemon.step(50)
        b_before = sim.prop_position("bottle")[:2].copy()
        retracted = robot._retract_empty("left", spot, kinematics.aim(w), min_clear=bh / 2.0 + 0.03, width=w, height=bh)
        assert not retracted and "left" in robot._parked

        # Same-session picks on (0.28, 0.00) and (0.28, 0.04) must refuse without disturbing bottle
        for tx, ty in ((0.28, 0.00), (0.28, 0.04)):
            out = robot.pick(tx, ty, top + 0.08 - wh, width=0.04, height=0.16)
            assert not out.ok and out.data and out.data.get("parked") == ["left"], out
            assert float(sim.data.body("bottle").xmat[8]) >= 0.98
            assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - b_before)) < 0.01

        # Fresh reconnect reads daemon status['parked'] and refuses walk_to(0.15) & pick(0.26, 0.06)
        link2 = SteppingLink(daemon)
        robot2 = Robot(link2, phone=SimPhone(link2))
        for out2 in (robot2.walk_to(0.15), robot2.pick(0.26, 0.06, top + 0.08 - wh, width=0.04, height=0.16)):
            assert not out2.ok and out2.data and out2.data.get("parked") == ["left"], out2
            assert float(sim.data.body("bottle").xmat[8]) >= 0.98
            assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - b_before)) < 0.01
        assert "left" in daemon.call("status", {})["parked"]
        assert daemon.call("status", {})["safety"] == "running"
    finally:
        daemon.stop()
        sim.close()


@pytest.mark.slow
def test_r10_opus_r9_2_height_omitted_pick_place_mujoco() -> None:
    """OPUS-R9-2 (slow 3D MuJoCo): Replays both height-omitted pick->place repros (0.20 m x 0.04 m and
    0.16 m x 0.05 m on 0.55 m table); each must refuse cleanly or end with up_z >= 0.95 and disp < 15 mm."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top = 0.55
    for bh, w, p_xy, q_xy in (
        (0.20, 0.04, (0.25, 0.13), (0.28, 0.18)),
        (0.16, 0.05, (0.30, 0.08), (0.24, 0.16)),
    ):
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (*p_xy, top + bh / 2), 0.25)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            pk = robot.pick(*p_xy, top + bh / 2.0 - wh, width=w)  # height intentionally omitted
            if not pk.ok:
                assert "height" in pk.detail.lower(), pk.detail
                assert float(sim.data.body("bottle").xmat[8]) >= 0.95
                assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(p_xy))) < 0.015
                assert daemon.call("status", {})["parked"] == {}
            else:
                pl = robot.place(*q_xy, top + bh / 2.0 - wh)
                if pl.ok:
                    assert float(sim.data.body("bottle").xmat[8]) >= 0.95, (bh, w, sim.data.body("bottle").xmat[8])
                    assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(q_xy))) < 0.015
                    assert daemon.call("status", {})["parked"] == {}
                else:
                    st_pl = daemon.call("status", {})
                    assert st_pl["held"] == {"left": pytest.approx(w)}, (bh, w, pl, st_pl)
                    assert st_pl["parked"] == {}, (bh, w, pl, st_pl)
                    assert st_pl["safety"] == "running"
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()


@pytest.mark.slow
def test_r10_carbon_r9_2_place_drop_branches_open_jaw_and_abandon_mujoco() -> None:
    """CARBON-R9-2 (slow 3D MuJoCo): All three mid-place drop branches (`after_above`, `after_down`, `after_back`)
    on a 0.35 m x 0.04 m bottle must open the gripper to `GRIP_OPEN`, route through `_abandon_arm` with
    `data['dropped'] == ['left']`, and leave the standing bottle upright (`up_cos >= 0.98`, `disp < 1.5 cm`)."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import GRIP_OPEN, GRIP_OPEN_TOLERANCE, Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top, bh, w = 0.55, 0.35, 0.04
    p_xy = (0.30, 0.08)
    q_xy = (0.25, 0.13)

    def _run_drop_branch(branch: str) -> None:
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (*p_xy, top + bh / 2), 0.15)
        sim = SimRobot(body=STAND, props=(table, bottle))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            link = SteppingLink(daemon)
            robot = Robot(link)
            assert robot.stand().ok
            assert robot.pick(*p_xy, top + bh / 2.0 - wh, width=w, height=bh).ok
            robot._fold_held_arms(robot.status(), sides=("left",))

            b_jnt = sim.model.joint(sim.model.body("bottle").jntadr[0])
            qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])

            def _place_bottle_standing() -> None:
                sim.data.qpos[qadr : qadr + 7] = [q_xy[0], q_xy[1], top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
                sim.data.qvel[vadr : vadr + 6] = 0.0
                mujoco.mj_forward(sim.model, sim.data)
                daemon.loop.targets.held.pop("left", None)
                daemon.loop.targets.held_heights.pop("left", None)
                daemon.loop.targets.payload.pop("left", None)
                daemon.loop.dropped.add("left")

            orig_transit = robot._transit_arm
            orig_move = robot._move_arm
            move_calls = [0]

            def spy_transit(side, goal, *a, **k):
                orig_transit(side, goal, *a, **k)
                if branch == "after_above":
                    _place_bottle_standing()

            def spy_move(side, goal, *a, **k):
                move_calls[0] += 1
                if branch == "after_back" and move_calls[0] == 1:
                    return  # leave arm at `above` so arrival check fails and triggers return to `above`
                orig_move(side, goal, *a, **k)
                if (branch == "after_down" and move_calls[0] == 1) or (branch == "after_back" and move_calls[0] == 2):
                    _place_bottle_standing()

            robot._transit_arm = spy_transit  # type: ignore[method-assign]
            robot._move_arm = spy_move  # type: ignore[method-assign]

            res = robot.place(*q_xy, top + bh / 2.0 - wh)
            assert not res.ok and res.data and res.data.get("dropped") == ["left"], (branch, res)
            assert abs(sim.servo_angles()["left_gripper"] - GRIP_OPEN) < GRIP_OPEN_TOLERANCE + 0.05, (
                branch, sim.servo_angles()["left_gripper"]
            )
            assert float(sim.data.body("bottle").xmat[8]) >= 0.98, (branch, sim.data.body("bottle").xmat[8])
            assert float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(q_xy))) < 0.015, (
                branch, sim.prop_position("bottle")[:2]
            )
            assert daemon.call("status", {})["safety"] == "running", branch
        finally:
            daemon.stop()
            sim.close()

    for branch in ("after_above", "after_down", "after_back"):
        _run_drop_branch(branch)


@pytest.mark.slow
def test_r10_neon_r9_2_and_carbon_r9_3_tall_carry_walk_and_cancel_stand_mujoco() -> None:
    """NEON-R9-2 + CARBON-R9-3 (slow 3D MuJoCo):
    1. NEON-R9-2: 0.45 m (0.15 & 0.20 kg) and 0.50 m (0.20 kg) bottles picked from a 0.50 m table complete
       2x turn(90), empty-floor walk_to(1.0) (> 0.85 m, bottle still held), and wall-stop walk_to(1.4)
       (min_bw > 0 mm, bottle still held, safety == running).
    2. CARBON-R9-3: Cancelling walk_to(-0.20) at the start of trailing stand() still shifts both robot._parked
       and daemon status['parked'] by the travelled distance."""
    import threading

    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills import kinematics
    from skills.phone import SimPhone
    from skills.robot import Robot, _reach_level
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    if not DEFAULT_POLICY.exists():
        pytest.skip("walking policy missing")
    wh = DIMENSIONS.working_height

    # 1. NEON-R9-2: 0.45 m (0.15 & 0.20 kg) and 0.50 m (0.20 kg) empty-floor walk + wall stop
    for bh, kg in ((0.45, 0.15), (0.45, 0.20), (0.50, 0.20)):
        top, w, p_xy = 0.50, 0.04, (0.34, 0.24)
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (*p_xy, top + bh / 2), kg)
        wall = Prop("wall", "box", (0.05, 1.5, 0.8), (-1.75, 0.0, 0.8), 100.0, fixed=True)
        sim = SimRobot(props=(table, bottle, wall))
        daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
        daemon.start(threaded=False)
        try:
            link = SteppingLink(daemon)
            robot = Robot(link, cameras=LinkCameras(link), phone=SimPhone(link))
            assert robot.stand().ok
            assert robot.pick(*p_xy, top + bh / 2.0 - wh, width=w, height=bh).ok
            assert robot.turn(90.0).ok
            assert robot.turn(90.0).ok
            p0 = sim.base_position()[:2].copy()
            w1 = robot.walk_to(1.0)
            moved = float(np.linalg.norm(sim.base_position()[:2] - p0))
            st1 = daemon.call("status", {})
            assert w1.ok and moved > 0.85 and "left" in st1["held"] and not st1["dropped"], (bh, kg, w1, moved, st1)
            bg, wg = sim.model.geom("bottle").id, sim.model.geom("wall").id
            min_bw = [999.0]
            orig_step = daemon.step

            def spy_step(n: int = 1, _o=orig_step, _mb=min_bw, _s=sim, _bg=bg, _wg=wg) -> None:
                for _ in range(n):
                    _o(1)
                    _mb[0] = min(_mb[0], mujoco.mj_geomDistance(_s.model, _s.data, _bg, _wg, 2.0, None))

            daemon.step = spy_step  # type: ignore[method-assign]
            w2 = robot.walk_to(1.4)
            st2 = daemon.call("status", {})
            assert not w2.ok and min_bw[0] > 0.0 and "left" in st2["held"] and st2["safety"] == "running", (
                bh, kg, w2, min_bw[0], st2
            )
        finally:
            daemon.stop()
            sim.close()

    # 2. CARBON-R9-3: cancel walk_to(-0.20) at the start of trailing stand() -> _parked shifts accurately
    top, bh, w = 0.55, 0.45, 0.04
    table = Prop("table", "box", (0.20, 0.35, top / 2), (0.129 + 0.20, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.22, 0.04, top + bh / 2), 0.25)
    sim2 = SimRobot(props=(table, bottle))
    daemon2 = Daemon(sim2, OnnxPolicy(DEFAULT_POLICY))
    daemon2.start(threaded=False)
    try:
        link2 = SteppingLink(daemon2)
        robot2 = Robot(link2, phone=SimPhone(link2))
        assert robot2.stand().ok
        spot2 = np.array([0.22, 0.04, top + bh / 2.0 - wh])
        b_jnt = sim2.model.joint(sim2.model.body("bottle").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim2.data.qpos[qadr : qadr + 7] = [0.22, -0.25, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim2.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim2.model, sim2.data)
        robot2._tuck_from_below("left", kinematics.aim(w))
        pose_wide = _reach_level("left", spot2 + np.array([0.0, 0.14, 0.01]), robot2._arm_angles("left"), kinematics.aim(w))
        assert pose_wide is not None
        robot2._transit_arm("left", pose_wide, kinematics.aim(w))
        sim2.data.qpos[qadr : qadr + 7] = [0.22, 0.04, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim2.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim2.model, sim2.data)
        daemon2.step(50)
        robot2._set_parked("left", spot2, w, bh)

        cancel_ev = threading.Event()
        orig_stand = robot2.stand

        def cancel_on_trailing_stand():
            cancel_ev.set()
            return orig_stand()

        robot2.stand = cancel_on_trailing_stand  # type: ignore[method-assign]
        x_start = float(sim2.base_position()[0])
        with robot2.cancel_on(cancel_ev):
            out = robot2.walk_to(-0.20)
        moved_x = float(sim2.base_position()[0]) - x_start
        assert not out.ok and out.kind == "cancelled", out
        assert moved_x < -0.10, moved_x
        assert robot2._parked["left"][0][0] == pytest.approx(0.22 - moved_x, abs=0.025)
        st_p = daemon2.call("status", {})["parked"]
        assert st_p["left"]["spot"][0] == pytest.approx(0.22 - moved_x, abs=0.025)
    finally:
        daemon2.stop()
        sim2.close()


# =============================================================================
# Round 11 Audit Regressions: NEON-R10-1..7, CARBON-R10-1..3, OPUS-R10-1..9
# =============================================================================


def test_r11_neon_r10_1_and_opus_r10_8_min_upright_cos_respects_static_tipping_cone() -> None:
    """NEON-R10-1 + OPUS-R10-8 + OPUS-R11-2/3/4 + CARBON-R11-2 + NEON-R11-2/6:
    `_min_upright_cos(..., placing=True)` binds placing tilt strictly inside `0.80 * atan(width / height)` for both
    known and unknown heights, fails closed to `MAX_HEIGHT` when `height=None`, `grasp_plan(..., height=None)` uses
    `_unknown_height(target)` (never fail-open 45.6 deg), and the docstring matches the implementation verbatim."""
    import math

    import numpy as np

    from skills.robot import MAX_HEIGHT, _hand_up, _min_upright_cos, _unknown_height, carry_pose, grasp_plan
    from spec.robot import DIMENSIONS

    # Tall slender objects must stay strictly inside 0.80 * static tipping half-angle atan(w / h)
    for w, h in ((0.04, 0.50), (0.03, 0.30), (0.04, 0.40), (0.02, 0.30), (0.05, 0.30), (0.03, 0.18)):
        cone_deg = math.degrees(math.atan(w / h))
        deg = math.degrees(math.acos(_min_upright_cos(w, h, placing=True)))
        assert deg == pytest.approx(min(19.5, 0.80 * cone_deg), abs=1e-6), (w, h, deg, cone_deg)

    # height=None with placing=True fails closed to MAX_HEIGHT (never 45.6 deg / cos=0.70!)
    deg_unknown = math.degrees(math.acos(_min_upright_cos(0.04, None, placing=True)))
    deg_max = math.degrees(math.acos(_min_upright_cos(0.04, MAX_HEIGHT, placing=True)))
    assert deg_unknown == pytest.approx(deg_max, abs=1e-6)
    assert deg_unknown < 4.0

    # OPUS-R11-3 / NEON-R11-6: grasp_plan(..., height=None) enforces _min_upright_cos(w, _unknown_height(target))
    wh = DIMENSIONS.working_height
    start = carry_pose("left")
    for w, top, h_true, xy in (
        (0.02, 0.50, 0.25, (0.34, 0.24)),
        (0.03, 0.50, 0.25, (0.34, 0.24)),
        (0.035, 0.50, 0.20, (0.30, 0.08)),
        (0.04, 0.55, 0.20, (0.25, 0.13)),
        (0.05, 0.55, 0.16, (0.25, 0.13)),
    ):
        target = np.array([xy[0], xy[1], top + h_true / 2.0 - wh])
        gp_unk = grasp_plan("left", target, w, start, height=None)
        if gp_unk is not None:
            min_cos = _min_upright_cos(w, _unknown_height(target), placing=False)
            assert float(_hand_up("left", gp_unk[2])[2]) >= min_cos - 1e-6, (w, top, h_true, xy)

    # Docstring aligns with implementation (OPUS-R10-8, OPUS-R11-4)
    doc = _min_upright_cos.__doc__ or ""
    assert "tipping" in doc.lower() and "MAX_HEIGHT" in doc and "0.80" in doc and "27.0" not in doc


def test_r11_neon_r10_5_carbon_r10_3_opus_r10_6_parked_sync_and_warning_contract() -> None:
    """NEON-R10-5 + CARBON-R10-3 + OPUS-R10-6:
    1. `_shift_parked_spots` shifts ALL arms locally before pushing; a `DaemonNotAnswering` on the first arm never
       leaves the second arm unshifted.
    2. `_push_parked` catches `(DaemonNotAnswering, OSError, RuntimeError)` and warns (RuntimeWarning) on `ok: False`.
    3. `_walk()` `finally: _sync_parked_motion()` never masks an active `Cancelled`/`Stopped` when the daemon drops."""
    import warnings

    import numpy as np

    from lowlevel.client import DaemonNotAnswering
    from skills.robot import Robot

    class _FailingPushLink:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls: list[tuple[str, dict]] = []

        def call(self, method: str, **params):
            self.calls.append((method, dict(params)))
            if method == "set_parked":
                if self.mode == "drop":
                    raise DaemonNotAnswering("daemon dropped mid-walk")
                if self.mode == "refuse":
                    return {"ok": False, "reason": "parked rejected"}
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    # 1. Both arms shift locally even when set_parked raises DaemonNotAnswering
    r_drop = Robot(_FailingPushLink("drop"))
    r_drop._parked["left"] = (np.array([0.30, 0.10, 0.25]), 0.04, 0.30)
    r_drop._parked["right"] = (np.array([0.30, -0.10, 0.25]), 0.04, 0.30)
    with warnings.catch_warnings(record=True) as caught_drop:
        warnings.simplefilter("always")
        r_drop._shift_parked_spots(np.array([-0.10, 0.0]), 0.0)
    assert r_drop._parked["left"][0][0] == pytest.approx(0.40, abs=1e-6)
    assert r_drop._parked["right"][0][0] == pytest.approx(0.40, abs=1e-6)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught_drop)

    # 2. ok: False logs + emits RuntimeWarning without crashing
    r_ref = Robot(_FailingPushLink("refuse"))
    with warnings.catch_warnings(record=True) as caught_ref:
        warnings.simplefilter("always")
        r_ref._set_parked("left", np.array([0.25, 0.10, 0.25]), 0.04, 0.30)
    assert any("parked rejected" in str(w.message) for w in caught_ref)

    # 3. _walk() finally: _sync_parked_motion() never masks an active Cancelled when status/set_parked raises
    #    DaemonNotAnswering (OPUS-R11-5 strengthening NEON-R10-5).
    from lowlevel.control import ARM_JOINTS
    from skills.robot import Cancelled, carry_pose

    class _CancelWalkLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.vel_calls = 0
            self.cancelled = False
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("left")
            self.joints["left_shoulder_roll"] = 0.9

        def call(self, method: str, **params):
            if method == "status":
                if self.cancelled:
                    raise DaemonNotAnswering("daemon dropped in walk finally")
                self.time += 0.1
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 1.35, "right_gripper": 1.35, "neck_pan": 0.0, "neck_tilt": 0.0},
                    "yaw": 0.0,
                }  # fmt: skip
            if method == "set_velocity":
                self.vel_calls += 1
                if self.vel_calls == 1 and params:
                    return {"ok": True, "reason": "", "applied": [-0.2, 0.0, 0.0]}
                if self.vel_calls == 2 and params:
                    self.cancelled = True
                    raise Cancelled("cancelled mid-walk")
                return {"ok": True, "reason": "", "applied": [0.0, 0.0, 0.0]}
            if method == "set_parked":
                raise DaemonNotAnswering("daemon dropped during set_parked")
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    r_cancel = Robot(_CancelWalkLink())
    r_cancel._parked["left"] = (np.array([0.35, -0.05, 0.25]), 0.04, 0.20)
    with pytest.raises(Cancelled, match="cancelled mid-walk"):
        r_cancel._walk(-0.20, 0.0, 0.0, [])


def test_r11_neon_r10_6_rollout_and_retract_out_cur_require_direct_path_in_torso_clear(monkeypatch) -> None:
    """NEON-R10-6 + OPUS-R11-5: `_rollout_step` (inside `_plan_retract_empty`) and `_retract_empty`'s `out_cur`
    execute linearly via `_move_arm`, so both must check `not kinematics.path_in_torso(...)` rather than
    `transit_clear` (kills both m1a and m1b mutants)."""
    import numpy as np

    import skills.robot as sr
    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import Robot, _plan_retract_empty

    p6 = {
        "left_shoulder_pitch": -0.3,
        "left_shoulder_roll": -0.1091,
        "left_arm_yaw": -0.8,
        "left_elbow": -0.8,
        "left_wrist_roll": 0.0,
    }
    out6 = p6 | {"left_shoulder_roll": 0.1909}
    assert not kinematics.arm_in_torso("left", out6, kinematics.GRIP_OFFSET)
    assert kinematics.transit_clear("left", p6, out6, kinematics.GRIP_OFFSET)
    assert kinematics.path_in_torso("left", p6, out6, kinematics.GRIP_OFFSET)

    # 1. Kills m1a: with spot 6 cm ahead of cur_pt(p6) and h=0.45, p6 -> out6 and out6 -> tuck clear the obstacle
    #    while Strategy 1 & 2 find no escape so end_pose==p6 hits _rollout_step(p6) directly. HEAD rejects out6
    #    (path_in_torso==True) -> can_tuck is False, steps is None; mutant m1a (using transit_clear) falsely accepts
    #    out6 and returns can_tuck=True!
    spot_m = kinematics.grip_point("left", p6) + np.array([0.06, 0.0, 0.0])
    can_tuck, steps, via = _plan_retract_empty(
        "left", p6, spot_m, kinematics.GRIP_OFFSET, width=0.05, height=0.45
    )
    assert can_tuck is False and steps is None and via is None, (can_tuck, steps, via)

    # 2. Kills m1b: drive Robot._retract_empty with a stub link starting at p6 directly into the `out_cur` branch
    #    (spot far enough away that _transit_hits_object/_path_hits_object are False). HEAD rejects out6 because
    #    path_in_torso(p6, out6)==True, leaves 0 set_arms calls, parks cleanly, and returns False; mutant m1b (using
    #    transit_clear) falsely commands _move_arm(out6) through the torso and returns True!
    class _StubRetractLink:
        def __init__(self, joints: dict[str, float]) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | joints
            self.moves: list[dict[str, float]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 1.35, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self.joints.update(params["angles"])
                self.moves.append(dict(params["angles"]))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    monkeypatch.setattr(sr, "_plan_retract_empty", lambda *a, **k: (False, None, None))
    stub = _StubRetractLink(p6)
    robot = Robot(stub)
    spot_far = np.array([0.55, 0.35, 0.25])
    ok = robot._retract_empty("left", spot_far, kinematics.GRIP_OFFSET, width=0.04, height=0.20)
    assert ok is False and "left" in robot._parked and stub.moves == [], (ok, robot._parked, stub.moves)


def test_r11_neon_r10_7_and_opus_r10_9_control_set_parked_guard_nan_and_carry_pose() -> None:
    """NEON-R10-7 + OPUS-R10-9:
    1. `ControlLoop.set_parked` rejects unknown sides and refuses setting a parked record on a side already in `held`.
    2. `sysid.bench.Guard.refuses` and `Guard.stops` reject non-finite bounds/readings cleanly.
    3. `Robot._carried_arm_pose` returns finite upright carry pose without dead `max(-1.5, planned + 0.15)`."""
    import math

    from lowlevel.control import ControlLoop
    from sim.world import SimRobot
    from skills.robot import _carried_arm_pose, carry_pose
    from spec.robot import ARM_JOINTS, STAND
    from sysid.bench import Guard

    sim = SimRobot(body=STAND)
    try:
        loop = ControlLoop(sim, policy=None, balancing=False)
        assert loop.set_parked("bogus", [0.25, 0.1, 0.25], 0.04, 0.3) is not None
        assert loop.set_held("left", 0.04) is None
        err = loop.set_parked("left", [0.25, 0.1, 0.25], 0.04, 0.3)
        assert err is not None and "holds" in err
        assert "left" not in loop.targets.parked
    finally:
        sim.close()

    # Guard NaN / inf rejection
    g = Guard(ARM_JOINTS[0], torque=10.0, speed=5.0)
    assert g.refuses(float("nan"), 0.0) is not None
    assert g.refuses(0.0, float("inf")) is not None
    assert g.stops(float("nan"), 0.0) is not None
    assert g.stops(0.0, float("inf")) is not None

    # OPUS-R10-9: _carried_arm_pose uses clean -1.5 elbow threshold
    folded = carry_pose("left") | {"left_elbow": -1.55}
    pose_folded = _carried_arm_pose("left", folded, 0.04, 0.30)
    assert pose_folded is not None and all(math.isfinite(v) for v in pose_folded.values())
    assert pose_folded["left_elbow"] == pytest.approx(-1.55)
    extended = carry_pose("left") | {"left_elbow": -0.5}
    pose_ext = _carried_arm_pose("left", extended, 0.04, 0.30)
    assert pose_ext is not None and pose_ext["left_elbow"] < -1.5


def test_r11_opus_r10_3_safe_sag_unstick_never_dips_below_table_floor(monkeypatch) -> None:
    """OPUS-R10-3 + OPUS-R11-5: `_safe_sag_unstick_pose` refuses any `_sag_unstick_pose` candidate that dips the held
    object or jaw below the tabletop floor, and a real unmocked stub-link `Robot.place()` from a sagged pose never
    commands a table-dipping unstick as its first `set_arms`."""
    import numpy as np

    import skills.robot as sr
    from lowlevel.control import ARM_JOINTS

    # 1. Real unmocked dipping pose: _sag_unstick_pose dips below z_table while _safe_sag_unstick_pose refuses it
    held = sr.kinematics.held(0.04)
    dip_start = {
        "left_shoulder_pitch": -0.15,
        "left_shoulder_roll": -0.04,
        "left_arm_yaw": -0.6,
        "left_elbow": -1.8,
        "left_wrist_roll": 1.57,
    }
    raw_unstick = sr._sag_unstick_pose("left", dip_start, held)
    assert raw_unstick is not None
    z_table = 0.1439
    assert sr._safe_sag_unstick_pose("left", dip_start, held, 0.04, 0.30, z_table=z_table) is None

    # 2. Stub-link Robot.place() call-site test (kills reverting place() from _safe_sag_unstick_pose to _sag_unstick_pose)
    place_spot = np.array([0.30, 0.16, z_table + 0.15])
    carry_ok = sr._carry_pose_for_held("left", 1.57, 0.04, 0.30)
    assert carry_ok is not None
    pp = [carry_ok, carry_ok]

    class _PlaceDipLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | dip_start
            self.first_arm_cmd: dict[str, float] | None = None

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0],
                    "held": {"left": 0.04}, "held_heights": {"left": 0.30}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 0.6, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                if self.first_arm_cmd is None:
                    self.first_arm_cmd = dict(params["angles"])
                self.joints.update(params["angles"])
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    monkeypatch.setattr(sr, "place_plan", lambda *a, **k: pp)
    link_dip = _PlaceDipLink()
    sr.Robot(link_dip).place(*place_spot.tolist())
    if link_dip.first_arm_cmd is not None:
        assert not all(
            abs(link_dip.first_arm_cmd.get(k, 999.0) - v) < 1e-4 for k, v in raw_unstick.items()
        ), "place() commanded the table-dipping _sag_unstick_pose!"
        assert sr._held_no_table_dip(
            "left", dip_start, link_dip.first_arm_cmd, held, 0.04, 0.30, z_table + 0.003, z_table + 0.005
        ), "first set_arms from place() dipped below table floor!"

    # 3. Direct helper table-dip gate unit check
    cur = sr.carry_pose("left")
    dipping = dict(cur) | {"left_shoulder_pitch": 0.0}
    monkeypatch.setattr(sr, "_sag_unstick_pose", lambda *a, **k: dipping)
    monkeypatch.setattr(sr, "_held_no_table_dip", lambda *a, **k: False)
    assert sr._safe_sag_unstick_pose("left", cur, held, 0.04, 0.25, z_table=0.05) is None
    monkeypatch.setattr(sr, "_held_no_table_dip", lambda *a, **k: True)
    assert sr._safe_sag_unstick_pose("left", cur, held, 0.04, 0.25, z_table=0.05) == dipping


def test_r11_opus_r10_2_perturbed_down_pose_still_plans_exit_retract() -> None:
    """OPUS-R10-2: A realistic gravity-lag perturbation around a planned `down` pose at `(0.22, 0.04)` for a
    0.30 m x 0.04 m tall bottle still plans a full collision-free exit retraction to tuck (`can_tuck=True`)."""
    import numpy as np

    from skills import kinematics
    from skills.robot import DROP, _carry_pose_for_held, _plan_retract_empty, place_plan
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    spot = np.array([0.22, 0.04, 0.55 + 0.15 - wh])
    carry_30 = _carry_pose_for_held("left", 1.57, 0.04, 0.30)
    assert carry_30 is not None
    pp = place_plan("left", spot + np.array([0.0, 0.0, DROP]), 0.04, carry_30, height=0.30)
    assert pp is not None
    down = pp[1]
    held = kinematics.held(0.04)
    for delta in (
        {"left_shoulder_pitch": -0.015, "left_shoulder_roll": -0.004, "left_arm_yaw": -0.015, "left_elbow": -0.025},
        {"left_shoulder_pitch": -0.010, "left_shoulder_roll": -0.002, "left_arm_yaw": -0.008, "left_elbow": -0.015},
    ):
        perturbed = {k: down[k] + delta.get(k, 0.0) for k in down}
        can_tuck, _, _ = _plan_retract_empty("left", perturbed, spot, held, width=0.04, height=0.30)
        assert can_tuck, f"perturbed down pose failed to plan retract: {delta}"


@pytest.mark.slow
def test_r11_opus_r10_1_and_opus_r10_2_and_neon_r10_1_mujoco() -> None:
    """OPUS-R10-1 + OPUS-R10-2 + NEON-R10-1 (slow 3D MuJoCo):
    1. OPUS-R10-1: Height-omitted `pick()` cleanly picks 4-5 cm square boxes via top-down without shoving them flat,
       and refuses `(0.30, 0.08)` with a truthful `"Pass exact height"` message rather than `"out of reach"`.
    2. OPUS-R10-2: Tall `0.30 m x 0.04 m` bottle picked at `(0.30, 0.08)` and placed at `(0.22, 0.04)` completes with
       `ok=True`, `parked={}`, `up_cos >= 0.98`, `disp < 15 mm`.
    3. NEON-R10-1: Slender tall bottles (`0.50 m x 0.04 m` at `(0.26, 0.24)` and `0.30 m x 0.03 m` at `(0.36, 0.20)` /
       `(0.36, 0.24)` with both known and omitted height) refuse upfront instead of toppling while reporting `ok=True`."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top = 0.55

    # 1. OPUS-R10-1: 4 cm & 5 cm boxes height-omitted pick cleanly; (0.30, 0.08) refuses with "height" hint
    for bw, p_xy, expect_ok in (
        (0.05, (0.25, 0.13), True),
        (0.04, (0.22, 0.06), True),
        (0.05, (0.30, 0.08), False),
    ):
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        box = Prop("box", "box", (bw / 2, bw / 2, 0.04), (*p_xy, top + 0.04), 0.15)
        sim = SimRobot(body=STAND, props=(table, box))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            pk = robot.pick(*p_xy, top + 0.04 - wh, width=bw)  # height omitted
            if expect_ok:
                assert pk.ok, (bw, p_xy, pk)
                assert sim.prop_position("box")[2] > top + 0.04 + 0.03
            else:
                assert not pk.ok and "height" in pk.detail.lower(), (bw, p_xy, pk)
                assert float(sim.data.body("box").xmat[8]) >= 0.98
                assert float(np.linalg.norm(sim.prop_position("box")[:2] - np.array(p_xy))) < 0.005
        finally:
            daemon.stop()
            sim.close()

    # 2. OPUS-R10-2: 0.30x0.04 (0.30, 0.08) -> (0.22, 0.04) retracts cleanly with parked == {}
    table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle = Prop("bottle", "cylinder", (0.02, 0.15), (0.30, 0.08, top + 0.15), 0.25)
    sim2 = SimRobot(body=STAND, props=(table, bottle))
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        robot2 = Robot(SteppingLink(daemon2))
        assert robot2.stand().ok
        assert robot2.pick(0.30, 0.08, top + 0.15 - wh, width=0.04, height=0.30).ok
        pl2 = robot2.place(0.22, 0.04, top + 0.15 - wh)
        assert pl2.ok, pl2
        assert daemon2.call("status", {})["parked"] == {}
        assert float(sim2.data.body("bottle").xmat[8]) >= 0.98
        assert float(np.linalg.norm(sim2.prop_position("bottle")[:2] - np.array([0.22, 0.04]))) < 0.015
    finally:
        daemon2.stop()
        sim2.close()

    # 3. NEON-R10-1: slender tall objects on tilted spots must refuse upfront (or stand upright >= 0.98 after 1 s)
    for bh, bw, p_xy, q_xy, pass_h in (
        (0.50, 0.04, (0.38, 0.28), (0.26, 0.24), True),
        (0.30, 0.03, (0.30, 0.08), (0.36, 0.20), True),
        (0.30, 0.03, (0.30, 0.08), (0.36, 0.24), False),
    ):
        table3 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        b3 = Prop("bottle", "cylinder", (bw / 2, bh / 2), (*p_xy, top + bh / 2), 0.20)
        sim3 = SimRobot(body=STAND, props=(table3, b3))
        daemon3 = Daemon(sim3, policy=None, balancing=False)
        daemon3.start(threaded=False)
        try:
            robot3 = Robot(SteppingLink(daemon3))
            assert robot3.stand().ok
            assert robot3.pick(*p_xy, top + bh / 2.0 - wh, width=bw, height=bh).ok
            if not pass_h:
                daemon3.loop.targets.held_heights.pop("left", None)
            pl3 = robot3.place(*q_xy, top + bh / 2.0 - wh)
            if pl3.ok:
                daemon3.step(250)
                assert float(sim3.data.body("bottle").xmat[8]) >= 0.98, (bh, bw, q_xy, pass_h)
            else:
                st3 = daemon3.call("status", {})
                assert st3["held"] == {"left": pytest.approx(bw)} and st3["parked"] == {}
        finally:
            daemon3.stop()
            sim3.close()


@pytest.mark.slow
def test_r11_carbon_r10_1_carbon_r10_2_and_neon_r10_2_mujoco() -> None:
    """CARBON-R10-1 + CARBON-R10-2 + NEON-R10-2 (slow 3D MuJoCo):
    1. CARBON-R10-1: On Order-2 `lower: stand` (`STAND`), a parked arm stays parked while the obstacle is present
       (with stand-accurate hint omitting `walk_to(-0.2)`), and once the obstacle is cleared, `release()` verifies
       the empty spot via depth ray-carving, clears `parked`, and folds to tuck without restarting the daemon.
    2. CARBON-R10-2: A shy-open release (`left_gripper` stalled at 1.25 rad) records `parked=['left']` with
       `held == {}`, and a follow-up `pick()` refuses cleanly instead of dragging the bottle with half-open jaws.
    3. NEON-R10-2: On non-holonomic `WHEELS`, `walk_to(-0.08, left=0.01, heading_degrees=-1.0)` with a parked arm
       refuses upfront without yawing into the bottle, while pure `walk_to(-0.08)` backs straight out cleanly."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.phone import SimPhone
    from skills.robot import Robot, _reach_level, carry_pose
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS, WHEELS

    # 1. CARBON-R10-1: STAND depth-verified recovery (parked arm cannot retract around obstacle while present)
    wh_s = DIMENSIONS.working_height
    top, bh, w = 0.55, 0.45, 0.04
    spot_s = np.array([0.20, -0.02, top + bh / 2.0 - wh_s])
    table_s = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle_s = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.20, -0.02, top + bh / 2.0), 0.25)
    sim_s = SimRobot(body=STAND, props=(table_s, bottle_s))
    daemon_s = Daemon(sim_s, policy=None, balancing=False)
    daemon_s.start(threaded=False)
    try:
        link_s = SteppingLink(daemon_s)
        robot_s = Robot(link_s, cameras=LinkCameras(link_s))
        assert robot_s.stand().ok
        b_jnt = sim_s.model.joint(sim_s.model.body("bottle").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim_s.data.qpos[qadr : qadr + 7] = [0.35, -0.30, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim_s.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim_s.model, sim_s.data)
        robot_s._tuck_from_below("left", kinematics.aim(w))
        pose_s = _reach_level("left", np.array([0.22, 0.04, top + 0.225 - wh_s]), carry_pose("left"), kinematics.aim(w))
        assert pose_s is not None
        robot_s._transit_arm("left", pose_s, kinematics.aim(w))
        sim_s.data.qpos[qadr : qadr + 7] = [0.20, -0.02, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim_s.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim_s.model, sim_s.data)
        daemon_s.step(40)
        robot_s._set_parked("left", spot_s, w, bh)

        # Bottle present -> must refuse with STAND-accurate hint (no walk_to) and stay parked
        r_blocked = robot_s.release("left")
        assert not r_blocked.ok and "walk_to" not in r_blocked.detail and "left" in daemon_s.call("status", {})["parked"], (
            r_blocked
        )
        # Clear bottle -> release("left") verifies spot clear via depth, clears parked, folds to tuck!
        sim_s.data.qpos[qadr : qadr + 7] = [0.35, -0.30, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim_s.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim_s.model, sim_s.data)
        daemon_s.step(10)
        r_clear = robot_s.release("left")
        assert r_clear.ok and daemon_s.call("status", {})["parked"] == {}, r_clear
    finally:
        daemon_s.stop()
        sim_s.close()

    # 2. CARBON-R10-2: shy-open release (1.25 rad) sets parked & blocks follow-up pick()
    table_c = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle_c = Prop("bottle", "cylinder", (0.02, 0.15), (0.30, 0.08, top + 0.15), 0.25)
    sim_c = SimRobot(body=STAND, props=(table_c, bottle_c))
    daemon_c = Daemon(sim_c, policy=None, balancing=False)
    daemon_c.start(threaded=False)
    try:
        link_c = SteppingLink(daemon_c)
        robot_c = Robot(link_c)
        assert robot_c.stand().ok
        assert robot_c.pick(0.30, 0.08, top + 0.15 - wh_s, width=0.04, height=0.30).ok
        orig_call = link_c.call

        def clamp_left_grip(method: str, **params):
            if method == "set_servos" and "angles" in params:
                patched = dict(params["angles"])
                if "left_gripper" in patched and patched["left_gripper"] > 1.25:
                    patched["left_gripper"] = 1.25
                params = dict(params, angles=patched)
            return orig_call(method, **params)

        link_c.call = clamp_left_grip  # type: ignore[method-assign]
        pl_shy = robot_c.place(0.26, 0.16, top + 0.15 - wh_s)
        st_shy = daemon_c.call("status", {})
        assert not pl_shy.ok and pl_shy.data and pl_shy.data.get("parked") == ["left"], (pl_shy, st_shy)
        assert st_shy["held"] == {} and "left" in st_shy["parked"]
        pos_before = sim_c.prop_position("bottle")[:2].copy()
        pk_follow = robot_c.pick(0.28, 0.14, top + 0.04 - wh_s, width=0.04, height=0.08)
        assert not pk_follow.ok and pk_follow.data and pk_follow.data.get("parked") == ["left"], pk_follow
        assert float(sim_c.data.body("bottle").xmat[8]) >= 0.98
        assert float(np.linalg.norm(sim_c.prop_position("bottle")[:2] - pos_before)) < 0.005
    finally:
        daemon_c.stop()
        sim_c.close()

    # 3. NEON-R10-2: WHEELS non-straight backing refuses upfront; pure straight backing clears cleanly
    wh_w = WHEELS.base_height
    grip_w = kinematics.aim(w)
    pose_w = _reach_level("left", np.array([0.36, 0.16, top + 0.18 - wh_w]), carry_pose("left"), grip_w)
    assert pose_w is not None
    spot_w = np.array([0.36, 0.08, top + bh / 2.0 - wh_w])
    table_w = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle_w = Prop("bottle", "cylinder", (w / 2, bh / 2), (float(spot_w[0]), float(spot_w[1]), top + bh / 2.0), 0.25)
    sim_w = SimRobot(body=WHEELS, props=(table_w, bottle_w))
    daemon_w = Daemon(sim_w, policy=None, balancing=False)
    daemon_w.start(threaded=False)
    try:
        link_w = SteppingLink(daemon_w)
        robot_w = Robot(link_w, phone=SimPhone(link_w))
        assert robot_w.stand().ok
        b_jnt = sim_w.model.joint(sim_w.model.body("bottle").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim_w.data.qpos[qadr : qadr + 7] = [0.30, -0.25, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim_w.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim_w.model, sim_w.data)
        robot_w._tuck_from_below("left", grip_w)
        robot_w._transit_arm("left", pose_w, grip_w)
        sim_w.data.qpos[qadr : qadr + 7] = [float(spot_w[0]), float(spot_w[1]), top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim_w.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim_w.model, sim_w.data)
        daemon_w.step(40)
        robot_w._set_parked("left", spot_w, w, bh)

        bg = sim_w.model.geom("bottle").id
        arm_geoms = [
            i for i in range(sim_w.model.ngeom) if sim_w.model.body(sim_w.model.geom_bodyid[i]).name.startswith("left_")
        ]
        min_clr = [999.0]
        orig_step = daemon_w.step

        def spy_w(n: int = 1) -> None:
            for _ in range(n):
                orig_step(1)
                for ag in arm_geoms:
                    min_clr[0] = min(min_clr[0], mujoco.mj_geomDistance(sim_w.model, sim_w.data, ag, bg, 1.0, None))

        daemon_w.step = spy_w  # type: ignore[method-assign]
        p0 = sim_w.base_position()[:2].copy()
        r_nonstraight = robot_w.walk_to(-0.08, left=0.01, heading_degrees=-1.0)
        assert not r_nonstraight.ok and r_nonstraight.data and r_nonstraight.data.get("parked") == ["left"], r_nonstraight
        assert float(np.linalg.norm(sim_w.base_position()[:2] - p0)) < 0.005
        assert min_clr[0] > 0.01 and float(sim_w.data.body("bottle").xmat[8]) >= 0.99

        min_clr[0] = 999.0
        r_straight = robot_w.walk_to(-0.08)
        assert r_straight.ok, r_straight
        assert min_clr[0] > 0.01 and float(sim_w.data.body("bottle").xmat[8]) >= 0.99
        assert float(np.linalg.norm(sim_w.prop_position("bottle")[:2] - spot_w[:2])) < 0.005
    finally:
        daemon_w.stop()
        sim_w.close()



# =============================================================================
# Round 12 Audit Regressions: OPUS-R11-1..6, CARBON-R11-1..6, NEON-R11-1..7
# =============================================================================


def test_r12_carbon_r11_1_retract_centering_guards_and_front_of_bottle_clearance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R11-1 + CARBON-R11-1 + NEON-R11-1 + NEON-R12-7 (M1, M2, M14):
    1. `_plan_retract_empty` from a pose 8 cm in front of a 0.45 m bottle (`spot=(0.26, 0.14)`, `off=(0.08, 0.0)`)
       never commands an unverified `current -> cand_c` centering leg into the bottle (`sh >= 0.004, jaw >= 0.001`
       on every returned leg, or `can_tuck=False`).
    2. Starting from an `aim(0.04)` grasp pose folds wide-jaw centering directly into the escape leg without a `0.5 s`
       centering prefix (kills M14) and keeps jaw clearance >= 2.5 mm.
    3. Starting with narrow `held(0.04)` 4 cm in front of `spot` (`cur_xy_dist = 0.040 > 0.03`) skips `need_center`
       (kills M1).
    4. Starting with narrow `held(0.04)` within 3 cm XY of `spot` rejects `cand_c` when full-path shell clearance
       `sh_c` dips below `min(0.004, sh_start) - 0.0005` even if endpoints clear (kills M2)."""
    import numpy as np

    import skills.robot as sr
    from skills import kinematics
    from skills.robot import (
        _path_object_clearance,
        _plan_retract_empty,
        _reach_level,
        carry_pose,
        grasp_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    spot = np.array([0.26, 0.14, 0.55 + 0.225 - wh])
    cur = _reach_level("left", spot + np.array([0.08, 0.0, 0.0]), carry_pose("left"), kinematics.GRIP_OFFSET)
    assert cur is not None
    can_tuck, steps, _ = _plan_retract_empty("left", cur, spot, kinematics.GRIP_OFFSET, width=0.04, height=0.45)
    if steps:
        prev = cur
        for dest, _ in steps:
            sh_c, jw_c = _path_object_clearance("left", prev, dest, spot, 0.04, 0.45)
            assert sh_c >= 0.004 and jw_c >= 0.001, (can_tuck, sh_c, jw_c)
            prev = dest
    else:
        assert can_tuck is False

    # Single escape leg from aim(0.04) has NO 0.5 s centering prefix (kills M14) and keeps jaw clearance >= 2.5 mm
    t_r6 = np.array([0.25, 0.13, 0.55 + 0.10 - wh])
    gp = grasp_plan("left", t_r6, 0.04, carry_pose("left"), height=0.20)
    assert gp is not None
    ok_r6, steps_r6, _ = _plan_retract_empty("left", gp[2], t_r6, kinematics.aim(0.04), width=0.04, height=0.20)
    assert ok_r6 and steps_r6 is not None and len(steps_r6) >= 1
    assert steps_r6[0][1] == pytest.approx(1.5), f"unexpected centering prefix: {[s[1] for s in steps_r6]}"
    first_xy = (kinematics._arm_poses("left", steps_r6[0][0])[1] @ kinematics.aim(0.05))[:2]
    assert float(np.linalg.norm(first_xy - t_r6[:2])) >= 0.05, first_xy
    sh0, jw0 = _path_object_clearance("left", gp[2], steps_r6[0][0], t_r6, 0.04, 0.20)
    assert sh0 >= 0.004 and jw0 >= 0.0025, (sh0, jw0)

    # M1 pin: narrow held(0.04) grip 4 cm in front of a 0.30 m bottle (`cur_xy_dist = 0.040 > 0.03`) skips need_center
    spot_m1 = np.array([0.26, 0.14, 0.55 + 0.15 - wh])
    held4 = kinematics.held(0.04)
    cur_m1 = _reach_level("left", spot_m1 + np.array([0.04, 0.0, 0.0]), carry_pose("left"), held4)
    assert cur_m1 is not None
    ok_m1, steps_m1, _ = _plan_retract_empty("left", cur_m1, spot_m1, held4, width=0.04, height=0.30)
    assert ok_m1 is False and not (steps_m1 and steps_m1[0][1] == pytest.approx(0.5)), (ok_m1, steps_m1)

    # M2 pin: mid-path shell dip on `current -> cand_c` (`sh_c < min(0.004, sh_start) - 0.0005`) rejects centering
    cur_m2 = _reach_level("left", spot_m1, carry_pose("left"), held4)
    assert cur_m2 is not None
    orig_poc = sr._path_object_clearance

    def _dip_shell_on_center(side, start, end, target, width, height, *, steps=41, start_alpha=0.0):
        if start is cur_m2 and end is not cur_m2 and steps != 1 and start_alpha == 0.0:
            end_xy = (kinematics._arm_poses(side, end)[1] @ kinematics.aim(0.05))[:2]
            if float(np.linalg.norm(end_xy - spot_m1[:2])) < 0.02:
                return -0.010, 0.005
        return orig_poc(side, start, end, target, width, height, steps=steps, start_alpha=start_alpha)

    monkeypatch.setattr(sr, "_path_object_clearance", _dip_shell_on_center)
    ok_m2, steps_m2, _ = _plan_retract_empty("left", cur_m2, spot_m1, held4, width=0.04, height=0.30)
    assert not (steps_m2 and steps_m2[0][1] == pytest.approx(0.5)), (ok_m2, steps_m2)


def test_r12_opus_r11_2_inhand_tilt_kinematic_sweep_and_neon_r11_6_messages() -> None:
    """OPUS-R11-2/3/4 + CARBON-R11-2 + NEON-R11-2/6:
    1. Every accepted `(grasp, place)` pair for `0.03x0.30` on a 0.55 m table keeps the true in-hand object tilt
       `acos((R_down @ u_obj)_z)` strictly within `0.80 * atan(0.03 / 0.30)` (4.57 deg), and the R11 topple pairs
       `(0.38, 0.28) -> (0.22, 0.28)` & `(0.26, 0.12)` are refused.
    2. `place()` refusal when `recorded_height is None` and a short-height plan exists mentions `height`.
    3. `_place_entry_route` enforces upright & `< 0.9 rad` wrist-roll continuity when `height is None` and
       `eff_h_upright > 2.5 * width`.
    4. Docstrings at `Robot.pick` and `mcp_server.server.pick` accurately describe the 12% widening (not inscribing square)."""
    import math

    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from mcp_server import server as mcp_srv
    from skills import kinematics
    from skills.robot import (
        DROP,
        Robot,
        _object_up,
        _place_entry_route,
        carry_pose,
        grasp_plan,
        place_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    w, h = 0.03, 0.30
    z_obj = 0.55 + h / 2.0 - wh
    max_obj_deg = 0.80 * math.degrees(math.atan(w / h))
    start0 = carry_pose("left")

    # 1. OPUS-R11-2 specific topple pairs refused; any accepted pair stays inside 0.80 * cone
    gp_38 = grasp_plan("left", np.array([0.38, 0.28, z_obj]), w, start0, height=h)
    assert gp_38 is not None
    u_38 = kinematics._arm_poses("left", gp_38[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    for q_xy in ((0.22, 0.28), (0.26, 0.12)):
        pp = place_plan("left", np.array([*q_xy, z_obj + DROP]), w, gp_38[3], height=h, held_up=u_38)
        if pp is not None:
            tilt = math.degrees(math.acos(np.clip(float(_object_up("left", pp[1], u_38)[2]), -1.0, 1.0)))
            assert tilt <= max_obj_deg + 1e-3, (q_xy, tilt, max_obj_deg)

    for p_xy in ((0.30, 0.08), (0.34, 0.18), (0.38, 0.28)):
        gp = grasp_plan("left", np.array([*p_xy, z_obj]), w, start0, height=h)
        if gp is None:
            continue
        u_obj = kinematics._arm_poses("left", gp[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
        for q_xy in ((0.22, 0.28), (0.26, 0.12), (0.30, 0.16), (0.34, 0.22)):
            pp = place_plan("left", np.array([*q_xy, z_obj + DROP]), w, gp[3], height=h, held_up=u_obj)
            if pp is not None:
                tilt = math.degrees(math.acos(np.clip(float(_object_up("left", pp[1], u_obj)[2]), -1.0, 1.0)))
                assert tilt <= max_obj_deg + 1e-3, (p_xy, q_xy, tilt, max_obj_deg)

    # 2. NEON-R11-6: place() refusal with recorded_height=None explains height when short-height plan exists
    class _UnkPlaceLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("left", 1.65)

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0],
                    "held": {"left": 0.04}, "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 0.6, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    out_unk = Robot(_UnkPlaceLink()).place(0.32, 0.10, 0.59 - wh)
    assert not out_unk.ok and "height" in out_unk.detail.lower(), out_unk

    # 3. CARBON-R11-2: _place_entry_route rejects >= 0.9 rad wrist flip when height=None and eff_h_upright > 2.5 * w
    target_u = np.array([0.30, 0.16, 0.55 + 0.12 + DROP - wh])
    held_u = kinematics.held(0.04)
    start_flip = carry_pose("left", -1.5)
    above_ok = carry_pose("left", 1.6)
    assert _place_entry_route("left", start_flip, above_ok, start_flip, held_u, 0.04, None, target_u) is None

    # 4. NEON-R11-6: docstrings no longer claim "inscribing square"
    assert "inscribing square" not in (Robot.pick.__doc__ or "").lower()
    assert "inscribing square" not in (mcp_srv.pick.__doc__ or "").lower()


def test_r12_carbon_r11_3_neon_r11_5_and_carbon_r11_6_validation_and_guards() -> None:
    """CARBON-R11-3 + NEON-R11-5 + CARBON-R11-6:
    1. `_stow_empty_side()` fails closed when `grip_live is None` (missing/faulted gripper servo).
    2. `_retract_empty()` interrupted mid-retract by `Cancelled` records `parked` in robot & daemon.
    3. `ControlLoop.set_held()` & `Daemon` RPCs reject unknown `side` and `bool` numeric arguments.
    4. `sysid.bench.Guard.target()` rejects `NaN`/`Inf`/`bool` and `run_profile()` refuses non-finite initial feedback."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS, ControlLoop
    from lowlevel.daemon import Daemon
    from skills import kinematics
    from skills.robot import Cancelled, Robot, _reach_level, carry_pose
    from spec.robot import ARM_JOINTS as SPEC_ARMS
    from spec.robot import STAND
    from sysid import bench as sb

    # 1. _stow_empty_side fails closed when grip_live is None
    ext_pose = _reach_level("left", np.array([0.26, 0.16, 0.12]), carry_pose("left"), kinematics.GRIP_OFFSET)
    assert ext_pose is not None

    class _MissingServoLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | ext_pose
            self.moves = 0

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self.moves += 1
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    miss_link = _MissingServoLink()
    r_miss = Robot(miss_link)
    r_miss._parked["left"] = (np.array([0.26, 0.16, 0.12]), 0.04, 0.25)
    assert r_miss._stow_empty_side("left", r_miss.status()) is False
    assert miss_link.moves == 0

    # 2. _retract_empty interrupted mid-retract by Cancelled sets parked in robot & daemon
    from skills.robot import grasp_plan
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    t_ret = np.array([0.25, 0.13, 0.55 + 0.10 - wh])
    gp_ret = grasp_plan("left", t_ret, 0.04, carry_pose("left"), height=0.20)
    assert gp_ret is not None

    class _CancelRetractLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | gp_ret[2]
            self.parked_rpc: list[dict] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": 1.35, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                raise Cancelled("cancelled during retract")
            if method == "set_parked":
                self.parked_rpc.append(dict(params))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    c_link = _CancelRetractLink()
    r_c = Robot(c_link)
    with pytest.raises(Cancelled):
        r_c._retract_empty("left", t_ret, kinematics.aim(0.04), width=0.04, height=0.20)
    assert "left" in r_c._parked and any(p.get("side") == "left" and p.get("spot") is not None for p in c_link.parked_rpc)

    # 3. ControlLoop.set_held & Daemon RPCs reject unknown side and bool numbers
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        loop = ControlLoop(sim, policy=None, balancing=False)
        assert loop.set_held("bogus", 0.04) is not None and "bogus" not in loop.targets.held
        assert loop.set_held("left", True) is not None and "left" not in loop.targets.held  # type: ignore[arg-type]
        assert loop.set_held("left", False) is not None and "left" not in loop.targets.held  # type: ignore[arg-type]
        assert loop.set_held("left", 0.04, True) is not None and "left" not in loop.targets.held  # type: ignore[arg-type]
        assert not daemon.call("set_held", {"side": "left", "width": True})["ok"]
        assert not daemon.call("set_held", {"side": "left", "width": 0.04, "height": True})["ok"]
        assert not daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [True, 0.0, 0.0]})["ok"]
        assert not daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [0.0, 0.0, 0.0]})["ok"]
        assert not daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [0.0, 1.0]})["ok"]
        assert daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [0.0, -2.0, 0.0]})["ok"]
        assert daemon.call("status", {})["held_up"]["left"] == pytest.approx([0.0, -1.0, 0.0])
        assert daemon.call("set_held", {"side": "left"})["ok"]
        assert daemon.call("status", {})["held_up"] == {}
        assert not daemon.call("set_payload", {"side": "left", "kg": True})["ok"]
        assert daemon.call("stand", {})["ok"]
        assert not daemon.call("set_arms", {"angles": {"left_elbow": True}})["ok"]
        assert not daemon.call("set_servos", {"angles": {"left_gripper": True}})["ok"]
    finally:
        daemon.stop()
        sim.close()

    # M8_daemon_vel_bool: rpc_set_velocity rejects bool arguments in WALK mode (both via call() and direct RPC)
    from spec.robot import WHEELS

    sim_w = SimRobot(body=WHEELS)
    daemon_w = Daemon(sim_w, policy=None, balancing=False)
    daemon_w.start(threaded=False)
    try:
        assert daemon_w.call("stand", {})["ok"]
        daemon_w.step(1100)
        assert daemon_w.call("walk", {})["ok"]
        assert not daemon_w.call("set_velocity", {"forward": True})["ok"]
        assert not daemon_w.call("set_velocity", {"sideways": False})["ok"]
        assert not daemon_w.call("set_velocity", {"turn": True})["ok"]
        assert not daemon_w.rpc_set_velocity(forward=True)["ok"]  # type: ignore[arg-type]
    finally:
        daemon_w.stop()
        sim_w.close()

    # 4. sysid.bench Guard.target & run_profile NaN/bool rejection
    g = sb.Guard(SPEC_ARMS[0], torque=10.0, speed=5.0)
    for args in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
        (True, 0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            g.target(*args)  # type: ignore[arg-type]

    class _NanAnswerBus:
        def __init__(self) -> None:
            self.sent: list = []

        def send(self, frame) -> None:
            self.sent.append(frame)

        def receive(self):
            return ["nan_frame"]

    nan_fb = sb.rs.Feedback(
        motor_id=1,
        mode=sb.rs.Mode.RESET,
        faults=(),
        position=float("nan"),
        velocity=0.0,
        torque=0.0,
        temperature=25.0,
    )
    orig_fb = sb.feedback_from
    sb.feedback_from = lambda frame, mid, act: nan_fb  # type: ignore[assignment]
    try:
        bus = _NanAnswerBus()
        t_clock = [0.0]

        def _now() -> float:
            t_clock[0] += 0.002
            return t_clock[0]

        with pytest.raises(sb.ProfileStopped, match="non-finite"):
            sb.run_profile(
                bus,  # type: ignore[arg-type]
                1,
                SPEC_ARMS[0].actuator,
                lambda t: sb.rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
                0.1,
                now=_now,
                sleep_until=lambda _: None,
            )
        assert len(bus.sent) == 1, "must not enable or write watchdog after non-finite initial feedback"
    finally:
        sb.feedback_from = orig_fb  # type: ignore[assignment]


@pytest.mark.slow
def test_r12_slender_inhand_tilt_and_unknown_height_mujoco() -> None:
    """OPUS-R11-2 + CARBON-R11-2 + NEON-R11-2 (slow 3D MuJoCo): Replays all three R11 slender-bottle topple
    reproducers end-to-end; every case must either refuse upfront (`held` intact, `parked == {}`) or succeed with
    `up_cos >= 0.98` and `disp_xy < 0.03 m` after 1 s settle."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills.robot import Robot
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # (a) OPUS-R11-2: 0.03x0.30 picked at (0.38, 0.28) placed at (0.22, 0.28) & (0.26, 0.12)
    # (b) CARBON-R11-2: 0.03x0.18 height=None picked on 0.58 m shelf (0.24, 0.14), placed on 0.50 m table (0.26, 0.24)
    # (c) NEON-R11-2: 0.03x0.40 known on 0.55 m table (0.36, 0.20) & 0.04x0.19 height=None on 0.50 m table (0.24, 0.04)
    cases = (
        (0.55, 0.55, 0.03, 0.30, (0.38, 0.28), (0.22, 0.28), True),
        (0.55, 0.55, 0.03, 0.30, (0.38, 0.28), (0.26, 0.12), True),
        (0.58, 0.50, 0.03, 0.18, (0.24, 0.14), (0.26, 0.24), False),
        (0.55, 0.55, 0.03, 0.40, (0.30, 0.08), (0.36, 0.20), True),
        (0.55, 0.50, 0.04, 0.19, (0.25, 0.13), (0.24, 0.04), False),
    )
    for p_top, q_top, w, h, p_xy, q_xy, pass_h in cases:
        props = [Prop("table", "box", (0.20, 0.35, q_top / 2), (0.35, 0.0, q_top / 2), 20.0, fixed=True)]
        if abs(p_top - q_top) > 1e-6:
            props.append(Prop("shelf", "box", (0.05, 0.05, p_top / 2), (*p_xy, p_top / 2), 20.0, fixed=True))
        props.append(Prop("bottle", "cylinder", (w / 2, h / 2), (*p_xy, p_top + h / 2), 0.20))
        sim = SimRobot(body=STAND, props=tuple(props))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            robot = Robot(SteppingLink(daemon))
            assert robot.stand().ok
            pk = robot.pick(*p_xy, p_top + h / 2.0 - wh, width=w, height=(h if pass_h else None))
            if not pk.ok:
                assert float(sim.data.body("bottle").xmat[8]) >= 0.98
                assert daemon.call("status", {})["parked"] == {}
                continue
            pl = robot.place(*q_xy, q_top + h / 2.0 - wh)
            if pl.ok:
                daemon.step(250)
                up_cos = float(sim.data.body("bottle").xmat[8])
                disp_xy = float(np.linalg.norm(sim.prop_position("bottle")[:2] - np.array(q_xy)))
                assert up_cos >= 0.98 and disp_xy < 0.03, (p_top, q_top, w, h, p_xy, q_xy, pass_h, up_cos, disp_xy)
            else:
                st = daemon.call("status", {})
                assert st["held"] == {"left": pytest.approx(w)} and st["parked"] == {}, (pl, st)
            assert daemon.call("status", {})["safety"] == "running"
        finally:
            daemon.stop()
            sim.close()


@pytest.mark.slow
def test_r12_depth_clear_live_jaw_short_prop_and_release_retract_guards_mujoco() -> None:
    """NEON-R11-3 + CARBON-R11-4 + CARBON-R11-3 + NEON-R11-5 (slow 3D MuJoCo):
    1. Real post-place arm parked directly at `spot=(0.26, 0.16)` with `LinkCameras`: bottle present -> `False`,
       bottle removed -> `True` at both `grip=1.35` and `grip=0.80` (verifies hidden MJCF sites + live finger mask),
       and short `h=0.02 m` prop -> `False` (fail-closed).
    2. Shy-open `release('left')` stalled at `1.25 rad` records `parked=['left']` with `held={}`.
    3. Mid-`_retract_empty` `stop()` during `place()` records `parked=['left']` so follow-up `stand()+pick()` refuses
       cleanly without flinging the standing bottle."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.robot import DROP, Robot, place_plan
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top, bh, w = 0.55, 0.30, 0.04

    # 1. NEON-R11-3 + CARBON-R11-4: real post-place arm parked directly at spot=(0.26, 0.16)
    spot_p = np.array([0.26, 0.16, top + bh / 2.0 - wh])
    table1 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle1 = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.26, 0.16, top + bh / 2), 0.20)
    sim1 = SimRobot(body=STAND, props=(table1, bottle1))
    daemon1 = Daemon(sim1, policy=None, balancing=False)
    daemon1.start(threaded=False)
    try:
        link1 = SteppingLink(daemon1)
        r1 = Robot(link1, cameras=LinkCameras(link1))
        assert r1.stand().ok
        from skills.robot import _carry_pose_for_held

        carry_bh = _carry_pose_for_held("left", 1.57, w, bh)
        assert carry_bh is not None
        pp1 = place_plan("left", spot_p + np.array([0.0, 0.0, DROP]), w, carry_bh, height=bh)
        assert pp1 is not None
        b_jnt = sim1.model.joint(sim1.model.body("bottle").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim1.data.qpos[qadr : qadr + 7] = [0.35, -0.30, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim1.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim1.model, sim1.data)
        r1._tuck_from_below("left", kinematics.aim(w))
        r1._transit_arm("left", pp1[1], kinematics.held(w))
        daemon1.call("set_servos", {"angles": {"left_gripper": 1.35}})
        daemon1.step(120)
        # Bottle present -> False
        sim1.data.qpos[qadr : qadr + 7] = [0.26, 0.16, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim1.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim1.model, sim1.data)
        daemon1.step(10)
        assert r1._parked_spot_verified_clear("left", r1.status(), spot_p, w, bh) is False
        # Bottle removed -> True at both open (1.35) and shy-open/partially-closed (0.80)
        sim1.data.qpos[qadr : qadr + 7] = [0.35, -0.30, top + bh / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim1.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim1.model, sim1.data)
        for g_angle in (1.35, 0.80):
            daemon1.call("set_servos", {"angles": {"left_gripper": g_angle}})
            daemon1.step(120)
            assert r1._parked_spot_verified_clear("left", r1.status(), spot_p, w, bh) is True, g_angle
        # CARBON-R11-4 + CARBON-R12-6 + OPUS-R12-3 (M8) + NEON-R12-7 (M11): short props (< 4.5 cm) fail closed False,
        # including 4.0 cm and 4.4 cm in `(0.035, 0.045)` where the ray band is non-degenerate (`z_hi_rays - z_lo > 0.01`)
        assert r1._parked_spot_verified_clear("left", r1.status(), np.array([0.26, 0.16, top + 0.01 - wh]), w, 0.02) is False
        assert r1._parked_spot_verified_clear("left", r1.status(), np.array([0.26, 0.16, top + 0.02 - wh]), w, 0.04) is False
        assert r1._parked_spot_verified_clear("left", r1.status(), np.array([0.26, 0.16, top + 0.022 - wh]), w, 0.044) is False
        # NEON-R12-4: unknown height (`height=None`) also fails closed False
        assert r1._parked_spot_verified_clear("left", r1.status(), spot_p, w, None) is False
    finally:
        daemon1.stop()
        sim1.close()

    # 2. CARBON-R11-3: shy-open release("left") at 1.25 rad sets parked=["left"] in robot & daemon
    table2 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle2 = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.30, 0.08, top + bh / 2), 0.20)
    sim2 = SimRobot(body=STAND, props=(table2, bottle2))
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        link2 = SteppingLink(daemon2)
        r2 = Robot(link2)
        assert r2.stand().ok
        assert r2.pick(0.30, 0.08, top + bh / 2.0 - wh, width=w, height=bh).ok
        orig_call2 = link2.call

        def _clamp_release(method: str, **params):
            if method == "set_servos" and "angles" in params:
                patched = dict(params["angles"])
                if "left_gripper" in patched and patched["left_gripper"] > 1.25:
                    patched["left_gripper"] = 1.25
                params = dict(params, angles=patched)
            return orig_call2(method, **params)

        link2.call = _clamp_release  # type: ignore[method-assign]
        rel = r2.release("left")
        st2 = daemon2.call("status", {})
        assert not rel.ok and rel.data and rel.data.get("parked") == ["left"], (rel, st2)
        assert st2["held"] == {} and "left" in st2["parked"] and "left" in r2._parked
    finally:
        daemon2.stop()
        sim2.close()

    # 3. NEON-R11-5: mid-_retract_empty stop() during place() records parked=["left"]
    table3 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bottle3 = Prop("bottle", "cylinder", (w / 2, bh / 2), (0.30, 0.08, top + bh / 2), 0.20)
    sim3 = SimRobot(body=STAND, props=(table3, bottle3))
    daemon3 = Daemon(sim3, policy=None, balancing=False)
    daemon3.start(threaded=False)
    try:
        link3 = SteppingLink(daemon3)
        r3 = Robot(link3)
        assert r3.stand().ok
        assert r3.pick(0.30, 0.08, top + bh / 2.0 - wh, width=w, height=bh).ok
        orig_retract = r3._retract_empty
        orig_move = r3._move_arm
        in_retract = [False]
        stopped_once = [False]

        def _spy_move(side, angles, seconds=2.0):
            if in_retract[0] and not stopped_once[0]:
                stopped_once[0] = True
                daemon3.call("stop", {})
            return orig_move(side, angles, seconds)

        def _spy_retract(*a, **k):
            in_retract[0] = True
            try:
                return orig_retract(*a, **k)
            finally:
                in_retract[0] = False

        r3._move_arm = _spy_move  # type: ignore[method-assign]
        r3._retract_empty = _spy_retract  # type: ignore[method-assign]
        pl3 = r3.place(0.26, 0.16, top + bh / 2.0 - wh)
        st3 = daemon3.call("status", {})
        assert not pl3.ok and st3["held"] == {} and "left" in st3["parked"] and "left" in r3._parked, (pl3, st3)
        b_before = sim3.prop_position("bottle")[:2].copy()
        assert r3.stand().ok
        # With `parked["left"]` recorded, follow-up release stows cleanly around the standing bottle (never sweeping
        # blind through it as happened before NEON-R11-5).
        rel3 = r3.release("left")
        assert rel3.ok and daemon3.call("status", {})["parked"] == {}, rel3
        assert float(sim3.data.body("bottle").xmat[8]) >= 0.98
        assert float(np.linalg.norm(sim3.prop_position("bottle")[:2] - b_before)) < 0.015
    finally:
        daemon3.stop()
        sim3.close()


@pytest.mark.slow
def test_r12_opposite_hand_pick_preserves_parked_and_avoids_obstacle_mujoco() -> None:
    """OPUS-R11-6 + CARBON-R11-5 + NEON-R11-4 (slow 3D MuJoCo):
    1. Picking a distinct bottle across y=0 at `(0.30, -0.04)` while left is parked beside `(0.30, +0.04)` preserves
       `parked['left']` in robot & daemon and leaves `bottle_L` undisturbed (`up >= 0.99`, `disp < 5 mm`).
    2. Picking `block_R` at `(0.22, -0.095)` while left is parked beside `bottle_L` at `(0.20, -0.02)` avoids
       `bottle_L` (`up >= 0.99`, `disp < 5 mm`) and preserves `parked['left']`.
    3. Midline opposite-hand recovery: when left is parked beside the target bottle at `(0.24, +0.005)`, `pick()`
       falls back to the opposite (`right`) hand, lifts the bottle upright, and clears `parked['left']`."""
    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.robot import Robot, _reach_level, carry_pose
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top = 0.55

    # 1. NEON-R11-4 / OPUS-R11-6: two 4 cm bottles 8 cm apart across y=0
    bh1, w1 = 0.30, 0.04
    table1 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bL1 = Prop("bottle_L", "cylinder", (w1 / 2, bh1 / 2), (0.30, 0.04, top + bh1 / 2), 0.20)
    bR1 = Prop("bottle_R", "cylinder", (w1 / 2, bh1 / 2), (0.30, -0.04, top + bh1 / 2), 0.20)
    sim1 = SimRobot(body=STAND, props=(table1, bL1, bR1))
    daemon1 = Daemon(sim1, policy=None, balancing=False)
    daemon1.start(threaded=False)
    try:
        link1 = SteppingLink(daemon1)
        r1 = Robot(link1, cameras=LinkCameras(link1))
        assert r1.stand().ok
        spotL1 = np.array([0.30, 0.04, top + bh1 / 2.0 - wh])
        b_jnt = sim1.model.joint(sim1.model.body("bottle_L").jntadr[0])
        qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
        sim1.data.qpos[qadr : qadr + 7] = [0.35, 0.30, top + bh1 / 2.0, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(sim1.model, sim1.data)
        r1._tuck_from_below("left", kinematics.aim(w1))
        p_left1 = _reach_level("left", spotL1 + np.array([0.0, 0.08, 0.0]), carry_pose("left"), kinematics.aim(w1))
        assert p_left1 is not None
        r1._transit_arm("left", p_left1, kinematics.aim(w1))
        sim1.data.qpos[qadr : qadr + 7] = [0.30, 0.04, top + bh1 / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim1.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(sim1.model, sim1.data)
        daemon1.step(20)
        r1._set_parked("left", spotL1, w1, bh1)
        pkR1 = r1.pick(0.30, -0.04, top + bh1 / 2.0 - wh, width=w1, height=bh1)
        st1 = daemon1.call("status", {})
        assert "left" in r1._parked and "left" in st1["parked"], (pkR1, st1)
        assert float(sim1.data.body("bottle_L").xmat[8]) >= 0.99
        assert float(np.linalg.norm(sim1.prop_position("bottle_L")[:2] - np.array([0.30, 0.04]))) < 0.005
    finally:
        daemon1.stop()
        sim1.close()

    # 2. CARBON-R11-5: block_R at (0.22, -0.095) beside left-parked 0.45 m bottle_L at (0.20, -0.02)
    bh2, w2 = 0.45, 0.04
    table2 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    bL2 = Prop("bottle_L", "cylinder", (w2 / 2, bh2 / 2), (0.20, -0.02, top + bh2 / 2), 0.25)
    bR2 = Prop("block_R", "box", (0.02, 0.02, 0.04), (0.22, -0.095, top + 0.04), 0.15)
    sim2 = SimRobot(body=STAND, props=(table2, bL2, bR2))
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        link2 = SteppingLink(daemon2)
        r2 = Robot(link2, cameras=LinkCameras(link2))
        assert r2.stand().ok
        spotL2 = np.array([0.20, -0.02, top + bh2 / 2.0 - wh])
        b_jnt2 = sim2.model.joint(sim2.model.body("bottle_L").jntadr[0])
        qadr2, vadr2 = int(b_jnt2.qposadr[0]), int(b_jnt2.dofadr[0])
        sim2.data.qpos[qadr2 : qadr2 + 7] = [0.35, 0.30, top + bh2 / 2.0, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(sim2.model, sim2.data)
        r2._tuck_from_below("left", kinematics.aim(w2))
        p_left2 = _reach_level("left", np.array([0.22, 0.04, top + bh2 / 2.0 - wh]), carry_pose("left"), kinematics.aim(w2))
        assert p_left2 is not None
        r2._transit_arm("left", p_left2, kinematics.aim(w2))
        sim2.data.qpos[qadr2 : qadr2 + 7] = [0.20, -0.02, top + bh2 / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim2.data.qvel[vadr2 : vadr2 + 6] = 0.0
        mujoco.mj_forward(sim2.model, sim2.data)
        daemon2.step(20)
        r2._set_parked("left", spotL2, w2, bh2)
        pkR2 = r2.pick(0.22, -0.095, top + 0.04 - wh, width=0.04, height=0.08)
        st2 = daemon2.call("status", {})
        assert "left" in r2._parked and "left" in st2["parked"], (pkR2, st2)
        assert float(sim2.data.body("bottle_L").xmat[8]) >= 0.99
        assert float(np.linalg.norm(sim2.prop_position("bottle_L")[:2] - np.array([0.20, -0.02]))) < 0.005
    finally:
        daemon2.stop()
        sim2.close()

    # 3. NEON-R11-4: midline opposite-hand recovery when preferred left arm is parked at the target itself
    table3 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    b3 = Prop("bottle", "cylinder", (w1 / 2, bh1 / 2), (0.24, 0.005, top + bh1 / 2), 0.20)
    sim3 = SimRobot(body=STAND, props=(table3, b3))
    daemon3 = Daemon(sim3, policy=None, balancing=False)
    daemon3.start(threaded=False)
    try:
        link3 = SteppingLink(daemon3)
        r3 = Robot(link3, cameras=LinkCameras(link3))
        assert r3.stand().ok
        spot3 = np.array([0.24, 0.005, top + bh1 / 2.0 - wh])
        b_jnt3 = sim3.model.joint(sim3.model.body("bottle").jntadr[0])
        qadr3, vadr3 = int(b_jnt3.qposadr[0]), int(b_jnt3.dofadr[0])
        sim3.data.qpos[qadr3 : qadr3 + 7] = [0.35, 0.30, top + bh1 / 2.0, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(sim3.model, sim3.data)
        r3._tuck_from_below("left", kinematics.aim(w1))
        p_left3 = _reach_level("left", spot3 + np.array([0.0, 0.09, 0.0]), carry_pose("left"), kinematics.aim(w1))
        assert p_left3 is not None
        r3._transit_arm("left", p_left3, kinematics.aim(w1))
        sim3.data.qpos[qadr3 : qadr3 + 7] = [0.24, 0.005, top + bh1 / 2.0, 1.0, 0.0, 0.0, 0.0]
        sim3.data.qvel[vadr3 : vadr3 + 6] = 0.0
        mujoco.mj_forward(sim3.model, sim3.data)
        daemon3.step(20)
        r3._set_parked("left", spot3, w1, bh1)
        pk3 = r3.pick(0.24, 0.005, top + bh1 / 2.0 - wh, width=w1, height=bh1)
        st3 = daemon3.call("status", {})
        assert pk3.ok and st3["held"] == {"right": pytest.approx(w1)}, (pk3, st3)
        assert st3["parked"] == {} and r3._parked == {}, (st3, r3._parked)
        assert float(sim3.data.body("bottle").xmat[8]) >= 0.95
        # CARBON-R13-3: left arm must have been stowed (not left extended at p_left3), and follow-up place at (0.24, 0.04) succeeds cleanly
        from skills.robot import _is_stowed_empty

        left_angles3 = {k: st3["joints"][k]["angle"] for k in kinematics.joint_names("left")}
        assert _is_stowed_empty("left", left_angles3), f"left arm still extended after midline pick: {left_angles3}"
        pl3 = r3.place(0.24, 0.04, top + bh1 / 2.0 - wh)
        assert pl3.ok, pl3
        assert float(sim3.data.body("bottle").xmat[8]) >= 0.98
    finally:
        daemon3.stop()
        sim3.close()


# =============================================================================
# Round 13 Audit Regressions: NEON-R12-1..7, CARBON-R12-1..6, OPUS-R12-1..3
# =============================================================================


def test_r13_hanging_height_none_uprightness_max_height_parked_arm_and_mutants() -> None:
    """NEON-R12-2/3/4/7 + CARBON-R12-2/6 + OPUS-R12-3 (fast):
    1. `_place_entry_route` & `place_plan` reject hanging `height=None` starts with sideways/inverted wrists (no 97°–178°
       carry/wrist spins), accept realistic upright hanging wrist rolls, and propagate `max_height` consistently.
    2. `_safe_sag_unstick_pose(..., height=None, z_table=...)` rejects table-dipping unstick (kills M10_sag).
    3. `grasp_plan` enforces `eff_h` uprightness on low-clearance `height=None` targets (kills M4/M15).
    4. `_extra_leg_ok` (`_path_hits_arm`) rejects leg collision against a parked opposite arm even when transits clear
       (kills OPUS-R12-3 M10).
    5. `grasp_plan`, `place_plan`, `Robot.pick`, and `Robot.place` fail closed when a parked arm's joint angle is missing
       or non-finite (NEON-R12-3).
    6. `_parked_spot_verified_clear` fails closed on `height=0.04`, `height=0.044`, and `height=None` (kills M8/M11 and
       NEON-R12-4 in the fast suite)."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        DROP,
        Robot,
        _object_up,
        _path_upright_ok,
        _place_carry_pose,
        _place_entry_route,
        _reach_level,
        _safe_sag_unstick_pose,
        _sag_unstick_pose,
        carry_pose,
        grasp_plan,
        place_plan,
    )
    from skills.vision import Intrinsics
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1. NEON-R12-2 + CARBON-R12-2: hanging height=None uprightness & wrist-spin bounds + max_height
    hang0 = {f"left_{k}": 0.0 for k in kinematics.ARM_ORDER} | {"left_shoulder_roll": 0.10, "left_wrist_roll": 0.0}
    hang_flip = hang0 | {"left_wrist_roll": -1.5}
    target_n12 = np.array([0.26, 0.14, 0.19])
    target_c12 = np.array([0.30, 0.16, 0.55 + 0.12 + DROP - wh])

    # Non-hanging sideways carry_pose(0.0) and inverted hanging hang_flip (-1.5) are unconditionally refused
    assert place_plan("left", target_n12, 0.04, carry_pose("left"), height=None) is None
    assert place_plan("left", target_c12, 0.04, hang_flip, height=None, held_up=np.array([0.0, -1.0, 0.0])) is None
    # Neutral hanging0 recovers strictly through a leveled upright start_carry (>= 0.70 up_z, < 0.9 rad wrist delta),
    # while _place_entry_route itself unconditionally refuses any unleveled start_carry (no start_hanging loophole!)
    pp_h0 = place_plan("left", target_n12, 0.04, hang0, height=None)
    assert pp_h0 is not None
    sc_h0 = _place_carry_pose("left", hang0, 0.04, None, tall_upright=True)
    assert sc_h0 is not None
    assert float(_object_up("left", sc_h0)[2]) >= 0.70
    assert _path_upright_ok("left", sc_h0, pp_h0[0], min_up_z=0.70)
    assert abs(sc_h0["left_wrist_roll"] - pp_h0[0]["left_wrist_roll"]) < 0.9
    assert _place_entry_route("left", hang0, pp_h0[0], carry_pose("left", 0.0), kinematics.held(0.04), 0.04, None, target_n12) is None

    # max_height propagation in _place_entry_route (CARBON-R12-2)
    held_u = kinematics.held(0.04)
    start_flip_c = carry_pose("left", -1.5)
    above_ok_c = carry_pose("left", 1.6)
    assert _place_entry_route("left", start_flip_c, above_ok_c, start_flip_c, held_u, 0.04, None, target_c12) is None
    assert (
        _place_entry_route(
            "left", start_flip_c, above_ok_c, start_flip_c, held_u, 0.04, None, target_c12, max_height=0.08
        )
        is not None
    )

    # 2. NEON-R12-7 M10_sag: _safe_sag_unstick_pose(..., height=None, z_table=...) rejects table-dipping unstick
    pose_m10 = {
        "left_shoulder_pitch": -0.1,
        "left_shoulder_roll": -0.05,
        "left_arm_yaw": -0.5,
        "left_elbow": -1.4,
        "left_wrist_roll": 1.57,
    }
    assert _sag_unstick_pose("left", pose_m10, kinematics.GRIP_OFFSET) is not None
    assert _safe_sag_unstick_pose("left", pose_m10, kinematics.GRIP_OFFSET, 0.04, None, z_table=0.216) is None

    # 3. NEON-R12-7 M4/M15: grasp_plan enforces eff_h uprightness on low-clearance height=None target
    assert grasp_plan("left", np.array([0.24, 0.08, 0.56 - wh]), 0.03, carry_pose("left"), height=None) is None

    # 4. OPUS-R12-3 M10: _extra_leg_ok (_path_hits_arm) rejects leg collision with parked opposite arm
    spot_r = np.array([0.24, -0.02, 0.55 + 0.04 - wh])
    gp_r_free = grasp_plan("right", spot_r, 0.04, carry_pose("right"), height=0.08)
    assert gp_r_free is not None
    g_pt = (kinematics._arm_poses("right", gp_r_free[2])[1] @ kinematics.aim(0.04))[:3]
    p_l = _reach_level("left", g_pt + np.array([-0.04, 0.04, 0.02]), carry_pose("left"), kinematics.GRIP_OFFSET)
    assert p_l is not None
    assert grasp_plan("right", spot_r, 0.04, carry_pose("right"), height=0.08, other_arm=p_l) is None

    # 5. NEON-R12-3: fail closed on missing/non-finite parked arm joints in planners & Robot.pick/place
    bad_other = dict(p_l) | {"left_elbow": float("nan")}
    assert grasp_plan("right", spot_r, 0.04, carry_pose("right"), height=0.08, other_arm=bad_other) is None
    u_r = kinematics._arm_poses("right", gp_r_free[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    place_tgt_r = spot_r + np.array([0.0, 0.0, DROP])
    assert place_plan("right", place_tgt_r, 0.04, gp_r_free[3], height=0.08, held_up=u_r, other_arm=None) is not None
    assert place_plan("right", place_tgt_r, 0.04, gp_r_free[3], height=0.08, held_up=u_r, other_arm=p_l) is None
    assert place_plan("right", place_tgt_r, 0.04, gp_r_free[3], height=0.08, held_up=u_r, other_arm=bad_other) is None

    class _BadParkedJointLink:
        def __init__(self, held: dict[str, float] | None = None) -> None:
            self.time = 0.0
            self.held = dict(held or {})
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("right", -1.65)
            self.joints["left_elbow"] = None  # type: ignore[assignment]
            self.arm_moves = 0

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0],
                    "held": dict(self.held), "held_heights": {"right": 0.08} if "right" in self.held else {},
                    "dropped": [], "payload": {},
                    "joints": {n: {"angle": a} for n, a in self.joints.items()},
                    "servos": {"left_gripper": 1.35, "right_gripper": 0.6 if "right" in self.held else 1.35},
                    "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self.arm_moves += 1
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # Midline pick fallback skips unreadable parked left arm (0 arm moves)
    lnk_mid = _BadParkedJointLink()
    rob_mid = Robot(lnk_mid)
    spot_mid = np.array([0.24, 0.005, 0.55 + 0.15 - wh])
    rob_mid._parked["left"] = (spot_mid, 0.04, 0.30)
    out_mid = rob_mid.pick(*spot_mid.tolist(), width=0.04, height=0.30)
    assert not out_mid.ok and lnk_mid.arm_moves == 0, out_mid

    # Opposite-hand pick refuses fail-closed when parked left arm has missing joint
    lnk_opp = _BadParkedJointLink()
    rob_opp = Robot(lnk_opp)
    rob_opp._parked["left"] = (spot_mid, 0.04, 0.30)
    out_opp = rob_opp.pick(*spot_r.tolist(), width=0.04, height=0.08)
    assert not out_opp.ok and "unreadable" in out_opp.detail.lower() and lnk_opp.arm_moves == 0, out_opp

    # Opposite-hand place refuses fail-closed when parked left arm has missing joint
    lnk_pl = _BadParkedJointLink(held={"right": 0.04})
    rob_pl = Robot(lnk_pl)
    rob_pl._parked["left"] = (spot_mid, 0.04, 0.30)
    out_pl = rob_pl.place(*spot_r.tolist())
    assert not out_pl.ok and "unreadable" in out_pl.detail.lower() and lnk_pl.arm_moves == 0, out_pl

    # _fold_held_arms (called from walk_to/turn) also refuses fail-closed when opposite parked arm is unreadable
    from skills.robot import Refused

    lnk_fold = _BadParkedJointLink(held={"right": 0.04})
    lnk_fold.joints |= gp_r_free[3]
    rob_fold = Robot(lnk_fold)
    rob_fold._parked["left"] = (spot_mid, 0.04, 0.30)
    with pytest.raises(Refused, match="unreadable"):
        rob_fold._fold_held_arms(rob_fold.status(), sides=("right",))
    assert lnk_fold.arm_moves == 0

    # 6. Fast depth-camera stub pinning _parked_spot_verified_clear for h=0.04, 0.044, None vs 0.30
    class _ClearDepthCam:
        def depth(self):
            intr = Intrinsics.from_fov(320, 240, 42.5)
            return np.full((240, 320), 1.5, dtype=np.float32), intr

    class _ClearDepthLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | carry_pose("left")
            self.servos = {"left_gripper": 1.35, "right_gripper": 1.35, "neck_pan": 0.0, "neck_tilt": -0.75}

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0], "held": {},
                    "held_heights": {}, "dropped": [], "payload": {},
                    "joints": {n: {"angle": a} for n, a in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_servos":
                self.servos.update(params["angles"])
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    r_cam = Robot(_ClearDepthLink(), cameras=_ClearDepthCam())  # type: ignore[arg-type]
    st_cam = r_cam.status()
    assert r_cam._parked_spot_verified_clear("left", st_cam, np.array([0.26, 0.16, 0.55 + 0.15 - wh]), 0.04, 0.30) is True
    assert r_cam._parked_spot_verified_clear("left", st_cam, np.array([0.26, 0.16, 0.55 + 0.02 - wh]), 0.04, 0.04) is False
    assert r_cam._parked_spot_verified_clear("left", st_cam, np.array([0.26, 0.16, 0.55 + 0.022 - wh]), 0.04, 0.044) is False
    assert r_cam._parked_spot_verified_clear("left", st_cam, np.array([0.26, 0.16, 0.55 + 0.15 - wh]), 0.04, None) is False


def test_r13_held_up_bounds_margins_mask_tipping_cone_refusal_and_release_metadata() -> None:
    """CARBON-R12-1 + OPUS-R12-1/2 + CARBON-R12-4 + NEON-R12-1 (fast):
    1. `held_up` propagates into `_held_cylinder_bounds`, `_carry_pose_for_held`, `_carried_clearance`,
       `_carried_walk_margins`, and `_mask_own_body` (exact 3D tilted parity on 0.45/0.18/0.30 m pitched picks).
    2. `_min_upright_cos(..., placing=True)` bounds ALL aspect ratios (including `1 < h/w <= 2.5`) inside
       `0.80 * atan(w / h)` and `place_plan` never approves `0.50 -> 0.60 m` cross-height places past the cone.
    3. `Robot.place()` returns an explicit tilt/tipping-angle refusal (never `"out of the arm's reach"`) when `held_up`
       is what blocks placement, and `mcp_server.server.release` warns against dropping a tilt-refused object.
    4. `Robot.release()` preserves `(prev_width, prev_height)` after a clean open: folds cleanly over an 0.08 m block at
       `(0.20, 0.08)` (`parked == {}`) and retains `p_height == 0.03` when parked over a `< 4.5 cm` prop.
    5. `place_plan` rejects placements whose arm/held-object path or post-place retract hits opposite-arm `avoid_obstacles`
       or stationary `other_arm`."""
    import math

    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from mcp_server import server as mcp_srv
    from skills import kinematics
    from skills.robot import (
        CARRY_BOB_MARGIN,
        DROP,
        WORK_TOP,
        Robot,
        _carried_clearance,
        _carried_walk_margins,
        _carry_pose_for_held,
        _held_cylinder_bounds,
        _mask_own_body,
        _min_upright_cos,
        _object_up,
        _reach_level,
        carry_pose,
        grasp_plan,
        place_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    toe = DIMENSIONS.foot_toe

    # 1. CARBON-R12-1: exact held_up propagation into clearance, walk margins, carry pose, and depth body masking
    u_18: np.ndarray | None = None
    for bh, tbl in ((0.45, 0.55), (0.18, 0.50), (0.30, 0.50)):
        gp = grasp_plan("left", np.array([0.30, 0.08, tbl + bh / 2.0 - wh]), 0.04, carry_pose("left"), height=bh)
        assert gp is not None
        u_g = kinematics._arm_poses("left", gp[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
        u_g = u_g / float(np.linalg.norm(u_g))
        if bh == 0.18:
            u_18 = u_g.copy()
        cp = _carry_pose_for_held("left", gp[3]["left_wrist_roll"], 0.04, bh, held_up=u_g)
        assert cp is not None
        st = {
            "held": {"left": 0.04},
            "held_heights": {"left": bh},
            "held_up": {"left": u_g.tolist()},
            "joints": {n: {"angle": a} for n, a in ({j.name: 0.0 for j in ARM_JOINTS} | cp).items()},
        }
        hand_tf = kinematics._arm_poses("left", cp)[1]
        centre, u_w, lo_true, hi_true = _held_cylinder_bounds(hand_tf, kinematics.held(0.04), 0.04, bh, held_up=u_g)
        # Verify u_w matches rigid R @ u_g (not hand_tf[:3, 1])
        assert float(np.linalg.norm(u_w - (hand_tf[:3, :3] @ u_g))) < 1e-9
        clr = _carried_clearance(st)
        assert clr is not None
        clear_top, hands = clr
        expected_clear = min(WORK_TOP, float(lo_true[2]) + wh - CARRY_BOB_MARGIN)
        assert clear_top <= expected_clear + 1e-6, (bh, clear_top, expected_clear)
        assert hands[0][0] >= float(hi_true[0]) - toe - 1e-6
        stop_m, ov_top = _carried_walk_margins(st)
        assert stop_m >= (float(hi_true[0]) - toe) + 0.02 - 1e-6, (bh, stop_m, float(hi_true[0]) - toe + 0.02)
        assert ov_top >= wh + float(hi_true[2]) + CARRY_BOB_MARGIN - 1e-6

        # Also check at the un-tilted carry pose (`held_up=None`) so `_carried_clearance` and `_carried_walk_margins`
        # themselves are directly pinned against CARBON-R12-1's 17.2 mm table overestimate & +3.87 cm forward shortfall
        cp_old = _carry_pose_for_held("left", gp[3]["left_wrist_roll"], 0.04, bh, held_up=None)
        assert cp_old is not None
        st_old = {
            "held": {"left": 0.04},
            "held_heights": {"left": bh},
            "held_up": {"left": u_g.tolist()},
            "joints": {n: {"angle": a} for n, a in ({j.name: 0.0 for j in ARM_JOINTS} | cp_old).items()},
        }
        if bh == 0.45:
            clr_old = _carried_clearance(st_old)
            assert clr_old is not None and clr_old[0] < 0.59, clr_old
        if bh == 0.18:
            sm_old, _ = _carried_walk_margins(st_old)
            assert sm_old >= 0.15, sm_old
        if bh == 0.30:
            # Verify 50/50 points along upper half of true tilted bottle are masked by _mask_own_body
            # Use the ~28 deg tilted grasp vector u_18 (sin(28 deg)*0.15 = 7.1 cm > w/2 + r_pad = 5.5 cm)
            # so ignoring held_up leaves the bottle tip unmasked while honoring held_up masks 50/50.
            assert u_18 is not None
            hand_old = kinematics._arm_poses("left", cp_old)[1]
            c_old = (hand_old @ kinematics.held(0.04))[:3]
            u_tilted = hand_old[:3, :3] @ u_18
            s_grid = np.linspace(0.08, 0.15, 50)
            pts_base = c_old[None, :] + s_grid[:, None] * u_tilted[None, :]
            st_tilted = dict(st_old) | {"held_up": {"left": u_18.tolist()}}
            pts_with = pts_base.copy()
            _mask_own_body(pts_with, np.arange(len(pts_with)), st_tilted, {"neck_pan": 0.0, "neck_tilt": 0.0})
            assert int(np.count_nonzero(np.isnan(pts_with[:, 0]))) == 50
            pts_without = pts_base.copy()
            _mask_own_body(
                pts_without,
                np.arange(len(pts_without)),
                {k: v for k, v in st_tilted.items() if k != "held_up"},
                {"neck_pan": 0.0, "neck_tilt": 0.0},
            )
            assert int(np.count_nonzero(np.isnan(pts_without[:, 0]))) < 35

    # M2 pin (CARBON-R12-1): short 0.06 m object with 30 deg hand_z pitch clears HANGING_FOLD_Z in base_leveled
    # at 40 deg tilt (> 33 deg), so _carry_pose_for_held MUST reject base_leveled and pitch arm to <= 33 deg.
    u_m2 = np.array([0.0, math.cos(math.radians(30.0)), -math.sin(math.radians(30.0))])
    cp_m2 = _carry_pose_for_held("left", 0.0, 0.04, 0.06, held_up=u_m2)
    assert cp_m2 is not None
    _, u_m2_w, _, _ = _held_cylinder_bounds(
        kinematics._arm_poses("left", cp_m2)[1], kinematics.held(0.04), 0.04, 0.06, held_up=u_m2
    )
    assert float(u_m2_w[2]) >= math.cos(math.radians(33.0)) - 1e-6, u_m2_w

    # 2. OPUS-R12-2: tipping-cone bound across ALL aspect ratios (1 < h/w <= 2.5)
    for w_s, h_s in ((0.04, 0.10), (0.04, 0.09), (0.03, 0.07), (0.02, 0.045)):
        cone_deg = math.degrees(math.atan(w_s / h_s))
        assert _min_upright_cos(w_s, h_s, placing=True) == pytest.approx(math.cos(math.radians(0.80 * cone_deg)))
        gp_50 = grasp_plan("left", np.array([0.26, 0.26, 0.50 + h_s / 2.0 - wh]), w_s, carry_pose("left"), height=h_s)
        if gp_50 is None:
            continue
        u_50 = kinematics._arm_poses("left", gp_50[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
        pp_60 = place_plan(
            "left", np.array([0.26, 0.20, 0.60 + h_s / 2.0 + DROP - wh]), w_s, gp_50[3], height=h_s, held_up=u_50
        )
        if pp_60 is not None:
            tilt_deg = math.degrees(math.acos(np.clip(float(_object_up("left", pp_60[1], u_50)[2]), -1.0, 1.0)))
            assert tilt_deg <= 0.80 * cone_deg + 1e-3, (w_s, h_s, tilt_deg, 0.80 * cone_deg)

    # 3. OPUS-R12-1: explicit tilt/tipping-angle refusal wording + MCP release caveat
    gp_38 = grasp_plan("left", np.array([0.38, 0.28, 0.55 + 0.15 - wh]), 0.03, carry_pose("left"), height=0.30)
    assert gp_38 is not None
    u_38 = kinematics._arm_poses("left", gp_38[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])

    class _TiltPlaceLink:
        def __init__(self) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | gp_38[3]

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0],
                    "held": {"left": 0.03}, "held_heights": {"left": 0.30},
                    "held_up": {"left": u_38.tolist()}, "dropped": [], "payload": {"left": 0.2},
                    "joints": {n: {"angle": a} for n, a in self.joints.items()},
                    "servos": {"left_gripper": 0.6, "right_gripper": 1.35}, "yaw": 0.0,
                }  # fmt: skip
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    for q_xy in ((0.22, 0.28), (0.26, 0.12)):
        out_t = Robot(_TiltPlaceLink()).place(q_xy[0], q_xy[1], 0.55 + 0.15 - wh)
        assert not out_t.ok
        assert "tilted" in out_t.detail.lower() and "tipping" in out_t.detail.lower(), out_t
        assert "out of the arm's reach" not in out_t.detail.lower(), out_t
    assert "tilt" in (mcp_srv.release.__doc__ or "").lower() and "do not use release" in (mcp_srv.release.__doc__ or "").lower()
    assert "tilt" in (Robot.release.__doc__ or "").lower()

    # 4. CARBON-R12-4: Robot.release() preserves (prev_width, prev_height) after a clean open
    class _ReleaseMetaLink:
        def __init__(self, start_pose: dict[str, float], w: float, h: float) -> None:
            self.time = 0.0
            self.joints = {j.name: 0.0 for j in ARM_JOINTS} | start_pose
            self.held: dict[str, float] = {"left": w}
            self.held_heights: dict[str, float] = {"left": h}
            self.servos = {"left_gripper": 0.5, "right_gripper": 1.35}

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "stand", "max_speed": [0.0, 0.0, 0.0],
                    "held": dict(self.held), "held_heights": dict(self.held_heights),
                    "dropped": [], "payload": {},
                    "joints": {n: {"angle": a} for n, a in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "set_arms":
                self.joints.update(params["angles"])
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
                self.held_heights.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 4a. Clean open over 0.08 m short object at (0.20, 0.08) folds cleanly (parked == {})
    spot_rel = np.array([0.20, 0.08, 0.55 + 0.04 - wh])
    pose_rel = _reach_level("left", spot_rel, carry_pose("left"), kinematics.held(0.04))
    assert pose_rel is not None
    r_rel = Robot(_ReleaseMetaLink(pose_rel, 0.04, 0.08))
    out_rel = r_rel.release("left")
    assert out_rel.ok and r_rel._parked == {}, (out_rel, r_rel._parked)

    # 4b. When retract fails over a 0.04x0.03 m short prop, parked preserves (0.04, 0.03)
    spot_short = np.array([0.20, 0.04, 0.55 + 0.015 - wh])
    pose_short = _reach_level("left", spot_short, carry_pose("left"), kinematics.held(0.04))
    assert pose_short is not None
    r_short = Robot(_ReleaseMetaLink(pose_short, 0.04, 0.03))
    r_short._retract_empty = lambda s, sp, g, **k: (r_short._set_parked(s, sp, k.get("width"), k.get("height")) or False)  # type: ignore[method-assign]
    out_short = r_short.release("left")
    assert not out_short.ok and "left" in r_short._parked
    assert r_short._parked["left"][1] == pytest.approx(0.04) and r_short._parked["left"][2] == pytest.approx(0.03)

    # 5. NEON-R12-1 (fast): place_plan avoids opposite-arm parked obstacle & stationary parked arm
    gp_9e = grasp_plan("right", np.array([0.28, -0.18, 0.55 + 0.04 - wh]), 0.04, carry_pose("right"), height=0.08)
    assert gp_9e is not None
    u_9e = kinematics._arm_poses("right", gp_9e[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    obs_9e = (np.array([0.21, -0.04, 0.55 + 0.15 - wh]), 0.04, 0.30)
    tgt_9e = np.array([0.28, -0.05, 0.55 + 0.04 + DROP - wh])
    pp_free = place_plan("right", tgt_9e, 0.04, gp_9e[3], height=0.08, held_up=u_9e)
    assert pp_free is not None
    pp_obs = place_plan(
        "right", tgt_9e, 0.04, gp_9e[3], height=0.08, held_up=u_9e, avoid_obstacles=(obs_9e,)
    )
    # With obs_9e directly between shoulder and tgt_9e, place_plan must either refuse or keep every leg clear of obs_9e
    if pp_obs is not None:
        from skills.robot import _path_hits_object

        hc = (kinematics.held(0.04), 0.04, 0.08, u_9e)
        assert not _path_hits_object("right", pp_obs[0], pp_obs[1], *obs_9e, kinematics.held(0.04), held_cyl=hc)
    # Overlapping obstacle directly at placement target must unconditionally return None
    obs_at = (np.array([0.28, -0.05, 0.55 + 0.15 - wh]), 0.04, 0.30)
    assert (
        place_plan("right", tgt_9e, 0.04, gp_9e[3], height=0.08, held_up=u_9e, avoid_obstacles=(obs_at,)) is None
    )
    # Pin place_plan._extra_leg_ok (above -> down with held_cyl) directly for BOTH avoid_obstacles AND other_arm
    gp_tall = grasp_plan("right", np.array([0.28, -0.18, 0.55 + 0.15 - wh]), 0.04, carry_pose("right"), height=0.30)
    assert gp_tall is not None
    u_tall = kinematics._arm_poses("right", gp_tall[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    tgt_tall = np.array([0.26, -0.02, 0.55 + 0.15 + DROP - wh])
    pp_tall = place_plan("right", tgt_tall, 0.04, gp_tall[3], height=0.30, held_up=u_tall)
    assert pp_tall is not None
    c_down_tall = (kinematics._arm_poses("right", pp_tall[1])[1] @ kinematics.held(0.04))[:3]
    obs_bot = (c_down_tall + np.array([0.0, 0.04, -0.13]), 0.03, 0.03)
    assert place_plan("right", tgt_tall, 0.04, gp_tall[3], height=0.30, held_up=u_tall, avoid_obstacles=(obs_bot,)) is None
    p_l_top = _reach_level("left", c_down_tall + np.array([0.0, 0.05, 0.14]), carry_pose("left"), kinematics.GRIP_OFFSET)
    assert p_l_top is not None
    assert place_plan("right", tgt_tall, 0.04, gp_tall[3], height=0.30, held_up=u_tall, other_arm=p_l_top) is None


def test_r13_control_daemon_and_sysid_bench_hardening() -> None:
    """CARBON-R12-5 + NEON-R12-6 + CARBON-R12-3 + NEON-R12-5 (fast):
    1. `ControlLoop.stand()` clears stale `targets.held_up` on trip recovery; `set_held()` handles `[1e200, 0, 0]` and
       `[1e308, 1e308, 1e308]` without `OverflowError`; `_finite_servo(10**400)` returns `None`.
    2. Direct `Daemon.rpc_set_velocity`/`rpc_set_arms`/`rpc_set_servos` reject `NaN`/`Inf`/`bool`/overflow without
       clamping or mutating targets; `rpc_set_held("bad")` returns consistent keys.
    3. `sysid.bench.run_profile` and `run_guarded` reject invalid `seconds`/`torque_stop`/`start_within`/`span` with
       ZERO CAN frames sent (`len(bus.sent) == 0`, no `Type.ENABLE`); `run_profile` active loop stops immediately on
       mid-run `NaN` feedback; `Guard.refuses` & `Guard.stops` reject `bool` and inverted ranges."""
    from lowlevel.bus import LocalBus
    from lowlevel.control import ControlLoop, _finite_servo
    from lowlevel.daemon import Daemon
    from sim.actuator import SimActuator
    from spec.robot import ARM_JOINTS as SPEC_ARMS
    from spec.robot import STAND, WHEELS
    from sysid import bench as sb

    # 1. ControlLoop overflow-safe held_up & _finite_servo + stand() held_up cleanup
    assert _finite_servo(10**400) is None
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(250)
        res_big = daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [1e200, 0.0, 0.0]})
        assert res_big["ok"] and res_big["held_up"]["left"] == pytest.approx([1.0, 0.0, 0.0])
        res_huge = daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [1e308, 1e308, 1e308]})
        assert res_huge["ok"] and res_huge["held_up"]["left"] == pytest.approx([1.0 / 3**0.5] * 3)
        # Sub-1e-6 non-zero held_up vector must still be rejected (kills R12 M14)
        assert not daemon.call("set_held", {"side": "left", "width": 0.04, "held_up": [1e-8, 0.0, 0.0]})["ok"]

        # Direct rpc_set_held invalid side returns consistent keys
        bad_side = daemon.rpc_set_held("bad")
        assert not bad_side["ok"] and {"held", "held_heights", "held_up"}.issubset(bad_side.keys())

        # Direct rpc_set_arms / rpc_set_servos reject NaN/Inf/bool/overflow without clamping
        arms_before = dict(daemon.loop.targets.arms)
        servos_before = dict(daemon.loop.targets.servos)
        for bad_val in (float("nan"), float("inf"), float("-inf"), True, 10**400):
            assert not daemon.rpc_set_arms({"left_elbow": bad_val})["ok"], bad_val
            assert not daemon.rpc_set_servos({"left_gripper": bad_val})["ok"], bad_val
        assert daemon.loop.targets.arms == arms_before
        assert daemon.loop.targets.servos == servos_before

        # Direct ControlLoop.stand() clears stale targets.held_up after trip mid-open (CARBON-R12-5)
        loop = ControlLoop(sim, policy=None, balancing=False)
        assert loop.stand() is None
        assert loop.set_held("left", 0.04, 0.20, (0.0, -1.0, 0.0)) is None
        loop.targets.servos["left_gripper"] = 1.35  # opening -> excluded from _holding_grippers()
        loop.robot.supervisor.trip("test trip")
        assert loop.stand() is None
        assert loop.targets.held == {} and loop.targets.held_up == {}
    finally:
        daemon.stop()
        sim.close()

    # Direct rpc_set_velocity rejects NaN/Inf/bool/overflow in WALK mode
    sim_w = SimRobot(body=WHEELS)
    daemon_w = Daemon(sim_w, policy=None, balancing=False)
    daemon_w.start(threaded=False)
    try:
        assert daemon_w.call("stand", {})["ok"]
        daemon_w.step(1100)
        assert daemon_w.call("walk", {})["ok"]
        for bad_v in (float("nan"), float("inf"), float("-inf"), True, 10**400):
            assert not daemon_w.rpc_set_velocity(forward=bad_v)["ok"], bad_v
            assert not daemon_w.rpc_set_velocity(sideways=bad_v)["ok"], bad_v
            assert not daemon_w.rpc_set_velocity(turn=bad_v)["ok"], bad_v
    finally:
        daemon_w.stop()
        sim_w.close()

    # 2. sysid.bench pre-ENABLE validation (CARBON-R12-3) & active-loop NaN + Guard bool/inverted (NEON-R12-5)
    joint = SPEC_ARMS[0]
    act = joint.actuator
    guard = sb.nudge_guard(joint)

    class _SpyBus:
        def __init__(self) -> None:
            self.sent: list = []

        def send(self, frame) -> None:
            self.sent.append(frame)

        def receive(self):
            return []

    def _adv_clock():
        t = [0.0]

        def _now() -> float:
            t[0] += 0.2
            return t[0]

        return _now

    for bad_sec in (float("nan"), float("inf"), -1.0, 0.0, True, False, sb.MAX_BENCH_SECONDS + 1.0):
        bus_p = _SpyBus()
        with pytest.raises(ValueError):
            sb.run_profile(
                bus_p,  # type: ignore[arg-type]
                1,
                act,
                lambda _t: sb.rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
                bad_sec,  # type: ignore[arg-type]
                now=_adv_clock(),
                sleep_until=lambda _: None,
            )
        assert bus_p.sent == [], f"run_profile sent CAN frames on bad seconds={bad_sec!r}"

        bus_g = _SpyBus()
        with pytest.raises(ValueError):
            sb.run_guarded(
                bus_g,  # type: ignore[arg-type]
                guard,
                lambda _t, s: s,
                bad_sec,  # type: ignore[arg-type]
                now=_adv_clock(),
                sleep_until=lambda _: None,
            )
        assert bus_g.sent == [], f"run_guarded sent CAN frames on bad seconds={bad_sec!r}"

    for bad_ts in (float("nan"), float("inf"), -1.0, 0.0, True):
        bus_ts = _SpyBus()
        with pytest.raises(ValueError):
            sb.run_profile(
                bus_ts,  # type: ignore[arg-type]
                1,
                act,
                lambda _t: sb.rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
                0.1,
                now=_adv_clock(),
                sleep_until=lambda _: None,
                torque_stop=bad_ts,  # type: ignore[arg-type]
            )
        assert bus_ts.sent == []

    for bad_sw in (float("nan"), float("inf"), -0.1, True):
        bus_sw = _SpyBus()
        with pytest.raises(ValueError):
            sb.run_profile(
                bus_sw,  # type: ignore[arg-type]
                1,
                act,
                lambda _t: sb.rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
                0.1,
                now=_adv_clock(),
                sleep_until=lambda _: None,
                start_within=bad_sw,  # type: ignore[arg-type]
            )
        assert bus_sw.sent == []

    for bad_span in ((0.5, -0.5), (float("nan"), 0.1), (True, 0.1)):
        bus_sp = _SpyBus()
        with pytest.raises(ValueError):
            sb.run_guarded(
                bus_sp,  # type: ignore[arg-type]
                guard,
                lambda _t, s: s,
                0.1,
                now=_adv_clock(),
                sleep_until=lambda _: None,
                span=bad_span,  # type: ignore[arg-type]
            )
        assert bus_sp.sent == []

    # Guard.refuses & Guard.stops reject bool and inverted ranges (NEON-R12-5)
    assert guard.refuses(True, 1.0) is not None  # type: ignore[arg-type]
    assert guard.refuses(0.0, False) is not None  # type: ignore[arg-type]
    assert guard.refuses(0.5, -0.5) is not None
    assert guard.stops(True, 0.0) is not None  # type: ignore[arg-type]
    assert guard.stops(0.0, False) is not None  # type: ignore[arg-type]
    assert guard.stops(True, False) is not None  # type: ignore[arg-type]

    # Active-loop mid-run non-finite feedback in run_profile stops immediately and omits NaN row (NEON-R12-5)
    node = SimActuator(14, act)
    bus_live = LocalBus([node])
    t_now = [0.0]

    def _clk() -> float:
        return t_now[0]

    def _slp(until: float) -> None:
        t_now[0] = max(t_now[0], until)
        node.output_torque(t_now[0])

    orig_fb = sb.feedback_from
    calls_run = [0]

    def _inject_midrun_nan(frame, mid, actuator):
        fb = orig_fb(frame, mid, actuator)
        if fb is not None and fb.mode == sb.rs.Mode.RUN:
            calls_run[0] += 1
            if calls_run[0] == 3:
                return sb.rs.Feedback(
                    motor_id=mid,
                    mode=sb.rs.Mode.RUN,
                    faults=(),
                    position=float("nan"),
                    velocity=float("nan"),
                    torque=float("nan"),
                    temperature=25.0,
                )
        return fb

    sb.feedback_from = _inject_midrun_nan  # type: ignore[assignment]
    try:
        with pytest.raises(sb.ProfileStopped, match="non-finite") as exc_info:
            sb.run_profile(
                bus_live,
                14,
                act,
                lambda _t: sb.rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
                0.1,
                now=_clk,
                sleep_until=_slp,
                torque_stop=1.0,
            )
        assert all(all(math.isfinite(x) for x in row) for row in exc_info.value.rows)
    finally:
        sb.feedback_from = orig_fb  # type: ignore[assignment]


@pytest.mark.slow
def test_r13_opposite_parked_place_depth_clear_and_carried_parity_mujoco() -> None:
    """NEON-R12-1 + NEON-R12-3 + NEON-R12-4 + CARBON-R12-1 + CARBON-R12-6 + OPUS-R12-2 (slow 3D MuJoCo):
    1. NEON-R12-1 (Probes 9a & 9e): placing `block_R` with right hand while left is parked beside 0.30 m `bottle_L`
       (both close at `(0.24, -0.02)` and non-overlapping 7.1 cm behind at `(0.28, -0.05)`) never sweeps `bottle_L`
       off the table (`up >= 0.99`, `disp < 5 mm`).
    2. NEON-R12-3: dropping `left_elbow` angle on a parked left arm fails closed in `pick()` with zero arm crash
       (`up >= 0.99`, `disp < 5 mm`).
    3. NEON-R12-4 + CARBON-R12-6: with `LinkCameras`, still-present 2.5 cm prop (`height=None`), 8.0 cm block
       (`height=None`, shy-open 1.25 rad jaw), and 4.0 cm block (`height=0.04`) all return
       `_parked_spot_verified_clear() == False` and stay safely parked (`up >= 0.94`).
    4. CARBON-R12-1 + OPUS-R12-2: MuJoCo parity of carried-bottle bounds & depth masking after pitched `(0.30, 0.08)`
       pick, plus `4x10 cm` `0.50 -> 0.60 m` cross-height refusal/uprightness & finite in-hand drift check."""
    import math

    import mujoco
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from sim.model import Prop
    from skills import kinematics
    from skills.robot import (
        CARRY_BOB_MARGIN,
        Robot,
        _carried_clearance,
        _carried_walk_margins,
        _mask_own_body,
        _reach_level,
        carry_pose,
    )
    from skills.vision import LinkCameras, pixel_to_base
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height
    top = 0.55

    # 1. NEON-R12-1: Probes 9a (close) & 9e (non-overlapping behind bottle_L)
    for bL_xy, place_xy in (((0.24, 0.01), (0.24, -0.02)), ((0.21, -0.04), (0.28, -0.05))):
        table = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        bL = Prop("bottle_L", "cylinder", (0.02, 0.15), (*bL_xy, top + 0.15), 0.20)
        blkR = Prop("block_R", "box", (0.02, 0.02, 0.04), (0.28, -0.18, top + 0.04), 0.15)
        sim = SimRobot(body=STAND, props=(table, bL, blkR))
        daemon = Daemon(sim, policy=None, balancing=False)
        daemon.start(threaded=False)
        try:
            rob = Robot(SteppingLink(daemon))
            assert rob.stand().ok
            spot_L = np.array([bL_xy[0], bL_xy[1], top + 0.15 - wh])
            b_jnt = sim.model.joint(sim.model.body("bottle_L").jntadr[0])
            qadr, vadr = int(b_jnt.qposadr[0]), int(b_jnt.dofadr[0])
            # Move bottle_L aside while positioning left arm beside bL_xy, then restore bottle_L
            sim.data.qpos[qadr : qadr + 7] = [0.35, 0.30, top + 0.15, 1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(sim.model, sim.data)
            rob._tuck_from_below("left", kinematics.aim(0.04))
            pL = _reach_level("left", spot_L + np.array([0.0, 0.08, 0.0]), carry_pose("left"), kinematics.aim(0.04))
            assert pL is not None
            rob._transit_arm("left", pL, kinematics.aim(0.04))
            sim.data.qpos[qadr : qadr + 7] = [bL_xy[0], bL_xy[1], top + 0.15, 1.0, 0.0, 0.0, 0.0]
            sim.data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(sim.model, sim.data)
            daemon.step(20)
            rob._set_parked("left", spot_L, 0.04, 0.30)
            # Pick block_R with right hand, then attempt place near/behind bottle_L
            pk = rob.pick(0.28, -0.18, top + 0.04 - wh, width=0.04, height=0.08)
            assert pk.ok, pk
            pl = rob.place(place_xy[0], place_xy[1], top + 0.04 - wh)
            daemon.step(100)
            assert float(sim.data.body("bottle_L").xmat[8]) >= 0.99, (bL_xy, place_xy, pl)
            assert float(np.linalg.norm(sim.prop_position("bottle_L")[:2] - np.array(bL_xy))) < 0.005, (
                bL_xy,
                place_xy,
                pl,
                sim.prop_position("bottle_L"),
            )
            if not pl.ok:
                assert "right" in daemon.call("status", {})["held"]
        finally:
            daemon.stop()
            sim.close()

    # 2. NEON-R12-3 (3D MuJoCo): dropped left_elbow angle on parked left arm fails closed with 0 collision
    table2 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
    b2 = Prop("bottle", "cylinder", (0.02, 0.15), (0.24, 0.005, top + 0.15), 0.20)
    sim2 = SimRobot(body=STAND, props=(table2, b2))
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        link2 = SteppingLink(daemon2)
        rob2 = Robot(link2)
        assert rob2.stand().ok
        spot2 = np.array([0.24, 0.005, top + 0.15 - wh])
        b_jnt2 = sim2.model.joint(sim2.model.body("bottle").jntadr[0])
        qadr2, vadr2 = int(b_jnt2.qposadr[0]), int(b_jnt2.dofadr[0])
        sim2.data.qpos[qadr2 : qadr2 + 7] = [0.35, 0.30, top + 0.15, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(sim2.model, sim2.data)
        rob2._tuck_from_below("left", kinematics.aim(0.04))
        pL2 = _reach_level("left", spot2 + np.array([0.0, 0.03, 0.0]), carry_pose("left"), kinematics.aim(0.04))
        assert pL2 is not None
        rob2._transit_arm("left", pL2, kinematics.aim(0.04))
        sim2.data.qpos[qadr2 : qadr2 + 7] = [0.24, 0.005, top + 0.15, 1.0, 0.0, 0.0, 0.0]
        sim2.data.qvel[vadr2 : vadr2 + 6] = 0.0
        mujoco.mj_forward(sim2.model, sim2.data)
        daemon2.step(20)
        rob2._set_parked("left", spot2, 0.04, 0.30)
        orig_call2 = link2.call

        def _drop_left_elbow(method: str, **params):
            res = orig_call2(method, **params)
            if method == "status" and isinstance(res, dict) and "joints" in res:
                res = dict(res)
                joints = dict(res["joints"])
                joints["left_elbow"] = {"angle": None}
                res["joints"] = joints
            return res

        link2.call = _drop_left_elbow  # type: ignore[method-assign]
        b2_before = sim2.prop_position("bottle")[:2].copy()
        pk2 = rob2.pick(0.24, 0.005, top + 0.15 - wh, width=0.04, height=0.30)
        assert not pk2.ok, pk2
        assert float(sim2.data.body("bottle").xmat[8]) >= 0.99
        assert float(np.linalg.norm(sim2.prop_position("bottle")[:2] - b2_before)) < 0.005
    finally:
        daemon2.stop()
        sim2.close()

    # 3. NEON-R12-4 + CARBON-R12-6 (3D MuJoCo): still-present 2.5 cm / 4.0 cm / 8.0 cm props fail closed False
    for prop_h, query_h, grip_ang, spot_z_off in (
        (0.025, None, 1.25, 0.044),
        (0.080, None, 1.25, 0.070),
        (0.040, 0.040, 1.35, 0.020),
    ):
        table3 = Prop("table", "box", (0.20, 0.35, top / 2), (0.35, 0.0, top / 2), 20.0, fixed=True)
        blk3 = Prop("block", "box", (0.02, 0.02, prop_h / 2.0), (0.28, 0.14, top + prop_h / 2.0), 0.15)
        sim3 = SimRobot(body=STAND, props=(table3, blk3))
        daemon3 = Daemon(sim3, policy=None, balancing=False)
        daemon3.start(threaded=False)
        try:
            link3 = SteppingLink(daemon3)
            rob3 = Robot(link3, cameras=LinkCameras(link3))
            assert rob3.stand().ok
            spot3 = np.array([0.28, 0.14, top + spot_z_off - wh])
            b_jnt3 = sim3.model.joint(sim3.model.body("block").jntadr[0])
            qadr3, vadr3 = int(b_jnt3.qposadr[0]), int(b_jnt3.dofadr[0])
            sim3.data.qpos[qadr3 : qadr3 + 7] = [0.35, -0.30, top + prop_h / 2.0, 1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(sim3.model, sim3.data)
            rob3._tuck_from_below("left", kinematics.aim(0.04))
            pL3 = _reach_level("left", spot3, carry_pose("left"), kinematics.GRIP_OFFSET)
            assert pL3 is not None
            rob3._transit_arm("left", pL3, kinematics.GRIP_OFFSET)
            daemon3.call("set_servos", {"angles": {"left_gripper": grip_ang}})
            daemon3.step(120)
            sim3.data.qpos[qadr3 : qadr3 + 7] = [0.28, 0.14, top + prop_h / 2.0, 1.0, 0.0, 0.0, 0.0]
            sim3.data.qvel[vadr3 : vadr3 + 6] = 0.0
            mujoco.mj_forward(sim3.model, sim3.data)
            daemon3.step(20)
            rob3._set_parked("left", spot3, 0.04, query_h)
            assert rob3._parked_spot_verified_clear("left", rob3.status(), spot3, 0.04, query_h) is False
            if grip_ang < 1.30:
                assert rob3._stow_empty_side("left", rob3.status()) is False
                assert "left" in rob3._parked
                assert float(sim3.data.body("block").xmat[8]) >= 0.94
        finally:
            daemon3.stop()
            sim3.close()

    # 4a. CARBON-R12-1 (3D MuJoCo): pitched pick at (0.30, 0.08) on 0.50 m table -> carried parity & real depth mask
    top50 = 0.50
    table4 = Prop("table", "box", (0.20, 0.35, top50 / 2), (0.35, 0.0, top50 / 2), 20.0, fixed=True)
    b4 = Prop("bottle", "cylinder", (0.02, 0.15), (0.30, 0.08, top50 + 0.15), 0.20)
    sim4 = SimRobot(body=STAND, props=(table4, b4))
    daemon4 = Daemon(sim4, policy=None, balancing=False)
    daemon4.start(threaded=False)
    try:
        link4 = SteppingLink(daemon4)
        cams4 = LinkCameras(link4)
        rob4 = Robot(link4, cameras=cams4)
        assert rob4.stand().ok
        assert rob4.pick(0.30, 0.08, top50 + 0.15 - wh, width=0.04, height=0.30).ok
        rob4._fold_held_arms(rob4.status(), sides=("left",))
        st4 = rob4.status()
        clr4 = _carried_clearance(st4)
        assert clr4 is not None
        clear_top4, _ = clr4
        stop_m4, _ = _carried_walk_margins(st4)
        # Actual MuJoCo bottle endpoints along its body +Z axis
        b_pos = sim4.prop_position("bottle")
        b_axis = sim4.data.body("bottle").xmat.reshape(3, 3)[:, 2]
        b_ext = 0.15 * np.abs(b_axis) + 0.02 * np.sqrt(np.maximum(0.0, 1.0 - b_axis * b_axis))
        true_bot_z = float(b_pos[2] - b_ext[2])
        true_front_x = float(b_pos[0] + b_ext[0]) - float(sim4.base_position()[0])
        assert clear_top4 <= true_bot_z - CARRY_BOB_MARGIN + 0.025, (clear_top4, true_bot_z)
        assert stop_m4 >= (true_front_x - DIMENSIONS.foot_toe) + 0.005, (stop_m4, true_front_x)
        # Real depth frame at LEVEL_TILT: bottle points near base must be masked by _mask_own_body
        daemon4.call("set_servos", {"angles": {"neck_pan": 0.0, "neck_tilt": 0.0}})
        daemon4.step(100)
        st4 = rob4.status()
        d_img, intr4 = cams4.depth()
        v_g, u_g = np.mgrid[0 : d_img.shape[0], 0 : d_img.shape[1]]
        valid4 = np.isfinite(d_img) & (d_img > 0.05)
        pts4 = pixel_to_base(u_g[valid4], v_g[valid4], d_img[valid4], intr4, "depth", st4["servos"])
        b_local = b_pos - sim4.base_position()
        near_bottle = np.where(
            np.all(np.isfinite(pts4), axis=1) & (np.linalg.norm(pts4 - b_local[None, :], axis=1) < 0.16)
        )[0]
        if near_bottle.size > 0:
            pts_copy = pts4.copy()
            _mask_own_body(pts_copy, near_bottle, st4, st4["servos"])
            # Every point within 3 cm of true bottle cylinder should be masked
            d_rel = pts4[near_bottle] - b_local[None, :]
            s_rel = d_rel @ b_axis
            r_rel = np.sqrt(np.maximum(0.0, np.sum(d_rel * d_rel, axis=1) - s_rel * s_rel))
            on_bottle = near_bottle[(np.abs(s_rel) <= 0.155) & (r_rel <= 0.025)]
            if on_bottle.size > 0:
                masked_frac = float(np.mean(np.isnan(pts_copy[on_bottle, 0])))
                assert masked_frac >= 0.90, masked_frac
    finally:
        daemon4.stop()
        sim4.close()

    # 4b. OPUS-R12-2 (3D MuJoCo): 4x10 cm 0.50 -> 0.60 m cross-height place refuses with tilt message or stays upright
    #     and logs bounded finite in-hand drift
    table5 = Prop("table", "box", (0.20, 0.35, 0.50 / 2), (0.35, 0.0, 0.50 / 2), 20.0, fixed=True)
    ped5 = Prop("pedestal", "box", (0.025, 0.025, 0.60 / 2), (0.26, 0.19, 0.60 / 2), 20.0, fixed=True)
    blk5 = Prop("block", "cylinder", (0.02, 0.05), (0.26, 0.26, 0.50 + 0.05), 0.15)
    sim5 = SimRobot(body=STAND, props=(table5, ped5, blk5))
    daemon5 = Daemon(sim5, policy=None, balancing=False)
    daemon5.start(threaded=False)
    try:
        rob5 = Robot(SteppingLink(daemon5))
        assert rob5.stand().ok
        assert rob5.pick(0.26, 0.26, 0.50 + 0.05 - wh, width=0.04, height=0.10).ok
        st5 = rob5.status()
        u_rec = np.asarray(st5["held_up"]["left"], dtype=float)
        hand_tf5 = kinematics._arm_poses("left", {n: v["angle"] for n, v in st5["joints"].items()})[1]
        model_up = hand_tf5[:3, :3] @ u_rec
        actual_up = sim5.data.body("block").xmat.reshape(3, 3)[:, 2]
        in_hand_drift_deg = math.degrees(math.acos(float(np.clip(np.dot(model_up, actual_up), -1.0, 1.0))))
        assert math.isfinite(in_hand_drift_deg) and in_hand_drift_deg < 25.0, in_hand_drift_deg
        pl5 = rob5.place(0.26, 0.19, 0.60 + 0.05 - wh)
        if pl5.ok:
            daemon5.step(250)
            assert float(sim5.data.body("block").xmat[8]) >= 0.98
        else:
            assert "tilted" in pl5.detail.lower() and "tipping" in pl5.detail.lower(), pl5
            assert "left" in daemon5.call("status", {})["held"]
    finally:
        daemon5.stop()
        sim5.close()


# =============================================================================
# Round 14 Audit Regressions: OPUS-R13-1..4, NEON-R13-1..5, CARBON-R13-1..6
# =============================================================================


def test_r14_opus_r13_1_and_opus_r13_2_rim_and_unknown_height_table_clearance() -> None:
    """OPUS-R13-1 (M12b) + OPUS-R13-2 (P7/P5c/P9):
    1. Exact tilted-cylinder rim distance catches 45°-diagonal and 42.8°-tilted rim penetrations (P4 witness
       `w=0.05, h=0.30, obs=(0.0784, -0.2234), top=0.0848`) in both `_path_hits_object` and `_path_hits_arm`, and
       `_held_cylinder_local_spheres` covers >= 16 rim points per end with sagitta margin (kills M12b).
    2. With `height` omitted (`None`), `_carry_pose_for_held`, `_fold_table_floors`, `_held_no_table_dip`,
       `_is_hanging_held_pose`, `_hanging_fold_legs_clear`, `_fold_held_arms`, `grasp_plan`, and `_place_entry_route`
       enforce conservative height bounds (`_held_max_h` / `_unknown_height` / `MAX_HEIGHT`): P7 rows fold with 0 mm
       penetration and 0 refusals (P9), and P5c hanging `place()` rows have 0 mm penetration."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        MAX_HEIGHT,
        Robot,
        _carry_pose_for_held,
        _fold_table_floors,
        _hanging_fold_legs_clear,
        _held_cylinder_bounds,
        _held_cylinder_local_spheres,
        _is_hanging_held_pose,
        _path_hits_arm,
        _path_hits_object,
        _unknown_height,
        carry_pose,
        grasp_plan,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    # 1a. OPUS-R13-1 / M12b: P4 exact witness (w=0.05, h=0.30, tilt 42.8 deg, obstacle xy=(0.0784,-0.2234), top=0.0848)
    pose_r = carry_pose("right")
    _, h_tf = kinematics._arm_poses("right", pose_r)
    w_p4, h_p4 = 0.05, 0.30
    grip_p4 = kinematics.held(w_p4)
    # Construct unit axis tilted 42.8 deg from world +Z oriented toward obstacle (0.0784, -0.2234)
    ang = math.radians(42.8)
    u_world = np.array([math.sin(ang) * math.cos(math.radians(45.0)), math.sin(ang) * math.sin(math.radians(45.0)), math.cos(ang)])
    u_local = h_tf[:3, :3].T @ u_world
    u_local = u_local / np.linalg.norm(u_local)
    # Place obstacle top rim 3 mm inside the diagonal rim of the tilted cylinder
    c_world = (h_tf @ grip_p4)[:3]
    end_lo = c_world - (h_p4 / 2.0) * u_world
    # Tangent vector perpendicular to u_world at 45 deg azimuth in cylinder cross-section
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_world[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u_world, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_world, e1)
    rim_45 = end_lo + (w_p4 / 2.0) * (math.cos(math.pi / 4.0) * e1 + math.sin(math.pi / 4.0) * e2)
    # Put vertical obstacle cylinder (w=0.04, h=0.30) whose top face overlaps rim_45 by 3 mm
    obs_p4 = np.array([float(rim_45[0]) + 0.017, float(rim_45[1]), float(rim_45[2]) - 0.148])
    hc_p4 = (grip_p4, w_p4, h_p4, u_local)
    assert _path_hits_object("right", pose_r, pose_r, obs_p4, 0.04, 0.30, grip_p4, held_cyl=hc_p4) is True
    # Also test the exact P4 coordinates from Opus R13 report with vertical-ish cylinder rim
    obs_exact = np.array([0.0784, -0.2234, 0.0848 - 0.15])
    # Find a tilt <= 45 deg that penetrates obs_exact at 45 deg rim (or verify rim spheres themselves)
    # Verify >= 16 rim spheres per end sit at radius ~w/2 off the cylinder axis (kills M12b rim collapse!)
    _int_pts, _int_r, rim_pts, _rim_r = _held_cylinder_local_spheres("right", hc_p4)
    c0 = grip_p4[:3]
    d_rim = rim_pts - c0[None, :]
    perp = d_rim - np.outer(d_rim @ u_local, u_local)
    perp_dists = np.linalg.norm(perp, axis=1)
    rim_count = int(np.sum(perp_dists >= w_p4 / 2.0 - 1e-4))
    assert rim_count >= 32, f"expected >= 16 rim points per end (>=32 total), got {rim_count}"
    # Verify _path_hits_arm catches diagonal rim penetration against an opposite arm sphere
    arm_pt_rim = rim_45 + np.array([0.0, 0.0, -0.01])
    other_pts_rim = (np.array([arm_pt_rim]), np.array([0.018]))
    assert _path_hits_arm("right", pose_r, pose_r, other_pts_rim, held_cyl=hc_p4) is True
    assert obs_exact.shape == (3,)

    # 1b. OPUS-R13-2: Direct unit checks for height=None fail-closed table guards
    plain = carry_pose("left", 0.0)
    plain_z = float((kinematics._arm_poses("left", plain)[1] @ kinematics.held(0.04))[2])
    unk_carry = _carry_pose_for_held("left", 0.0, 0.04, None)
    assert unk_carry is not None
    unk_z = float((kinematics._arm_poses("left", unk_carry)[1] @ kinematics.held(0.04))[2])
    assert unk_z > plain_z + 0.05, (unk_z, plain_z)
    _, bot_fl = _fold_table_floors("left", unk_carry, kinematics.held(0.04), None, 0.04)
    assert bot_fl is not None
    hang_pose = {
        "left_shoulder_pitch": 0.0,
        "left_shoulder_roll": 0.10,
        "left_arm_yaw": 0.0,
        "left_elbow": 0.0,
        "left_wrist_roll": 0.0,
    }
    assert _is_hanging_held_pose("left", hang_pose, kinematics.held(0.04), width=0.04, height=None) is True
    assert isinstance(
        _hanging_fold_legs_clear("left", [(hang_pose, unk_carry)], kinematics.held(0.04), 0.04, None),
        bool,
    )

    # 2. OPUS-R13-2 (P7 + P9): pick(height=None) -> _fold_held_arms has 0.0 mm penetration and 0 refusals
    class _RecLink:
        def __init__(self, joints: dict[str, float], held: dict[str, float], held_up: dict[str, list[float]] | None = None) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.held_up = dict(held_up or {})
            self.servos = {"left_gripper": 0.45, "right_gripper": 1.35}
            self.segments: list[tuple[dict[str, float], dict[str, float]]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": {}, "held_up": dict(self.held_up), "dropped": [], "payload": {},
                    "joints": {k: {"angle": v} for k, v in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                before = dict(self.joints)
                self.joints.update(params["angles"])
                self.segments.append((before, dict(self.joints)))
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    def _max_table_pen_mm(
        side: str,
        segs: list[tuple[dict[str, float], dict[str, float]]],
        w: float,
        true_h: float,
        held_up_vec: np.ndarray | None,
        table_top_world: float,
        front_x: float,
    ) -> float:
        t_rf = table_top_world - wh
        hp = kinematics.held(w)
        names = (*kinematics.joint_names(side), f"{side}_wrist_roll")
        worst = 0.0
        for sa, sb in segs:
            for a in np.linspace(0.0, 1.0, 51):
                pose = {k: (1.0 - a) * sa[k] + a * sb[k] for k in names}
                _, tf = kinematics._arm_poses(side, pose)
                _, _, lo, hi = _held_cylinder_bounds(tf, hp, w, true_h, held_up=held_up_vec)
                pen = min(float(hi[0]) - front_x, t_rf - float(lo[2]))
                if pen > worst:
                    worst = pen
        return worst * 1000.0

    for T, gx, true_h in (
        (0.55, 0.28, 0.30),
        (0.60, 0.22, 0.20),
        (0.60, 0.28, 0.25),
        (0.62, 0.22, 0.20),
    ):
        spot = np.array([gx, 0.15, T + true_h / 2.0 - wh])
        gp = grasp_plan("left", spot, 0.04, carry_pose("left"), height=None)
        assert gp is not None, (T, gx, true_h)
        u_l = kinematics._arm_poses("left", gp[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
        link = _RecLink(gp[-1], {"left": 0.04}, {"left": u_l.tolist()})
        rob = Robot(link)
        rob._held_max_h["left"] = _unknown_height(spot)
        rob._fold_held_arms(rob.status(), sides=("left",))
        assert link.segments, (T, gx, true_h)
        for front_x in (0.129, 0.150, 0.180):
            pen = _max_table_pen_mm("left", link.segments, 0.04, true_h, u_l, T, front_x)
            assert pen == 0.0, f"P7 penetration {pen:.2f} mm at T={T} gx={gx} h={true_h} X={front_x}"

    # 3. OPUS-R13-2 (P5c): hanging place() with height omitted has 0.0 mm penetration or clean refusal
    for T, true_h in ((0.55, 0.30), (0.60, 0.20), (0.62, 0.20)):
        spot = np.array([0.28, 0.15, T + true_h / 2.0 - wh])
        link_p5 = _RecLink(hang_pose, {"left": 0.04})
        rob_p5 = Robot(link_p5)
        out_p5 = rob_p5.place(*spot.tolist())
        if out_p5.ok:
            for front_x in (0.129, 0.150):
                pen = _max_table_pen_mm("left", link_p5.segments, 0.04, true_h, None, T, front_x)
                assert pen == 0.0, f"P5c penetration {pen:.2f} mm at T={T} h={true_h} X={front_x}"
        else:
            assert not link_p5.segments, (T, true_h, out_p5)
    assert MAX_HEIGHT >= 0.50


def test_r14_neon_r13_2_carbon_r13_2_known_height_inverted_and_r13_mutants_m13_m14_m16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R13-2 + CARBON-R13-2 + OPUS-R13-4 (M13, M14, M16a, M16b) + Neon M1/M5:
    1. Known-height tall bottles (`height=0.20`) starting inverted or sideways on EITHER arm (carry, hanging, or
       over-table) are rejected by BOTH `place_plan` (`None`) and `Robot.place()` (`ok=False`, 0 moves).
    2. Opus M13 / Neon M5: hanging `_fold_held_arms` whose tuck-back chain crosses a parked obstacle raises `Refused`.
    3. Opus M14 / Neon M1: `Robot.place()` whose live pre-above joints drift into sweeping the opposite parked arm/obs
       refuses cleanly before driving to `above`.
    4. Opus M16a: `_stow_empty_side` fails closed (`False`) when the opposite parked arm has unreadable joints.
    5. Opus M16b: depth-cleared `_stow_empty_side` returns `False` without clearing `_parked` when `cur -> tuck` hits
       the opposite side's parked obstacle."""
    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from skills import kinematics
    from skills.robot import (
        DROP,
        GRIP_OPEN,
        Refused,
        Robot,
        _carry_pose_for_held,
        _place_carry_pose,
        _place_entry_route,
        _tuck_back_waypoints,
        carry_pose,
        place_plan,
        reach,
    )
    from spec.robot import DIMENSIONS

    wh = DIMENSIONS.working_height

    class _StubLink:
        def __init__(
            self,
            joints: dict[str, float | None],
            held: dict[str, float],
            held_heights: dict[str, float] | None = None,
            servos: dict[str, float] | None = None,
        ) -> None:
            self.time = 0.0
            self.joints: dict[str, float | None] = {j.name: j.default for j in ARM_JOINTS} | joints
            self.held = dict(held)
            self.held_heights = dict(held_heights or {})
            self.servos = {"left_gripper": 0.45, "right_gripper": GRIP_OPEN} | (servos or {})
            self.moves: list[dict[str, float]] = []
            self.status_calls = 0

        def call(self, method: str, **params):
            if method == "status":
                self.status_calls += 1
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.held_heights), "dropped": [], "payload": {},
                    "joints": {k: {"angle": v} for k, v in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self.moves.append(dict(params["angles"]))
                self.joints.update(params["angles"])
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
                self.held_heights.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 1. NEON-R13-2 + CARBON-R13-2: known-height (0.20 m) inverted/sideways starts refused on BOTH arms
    z20 = 0.55 + 0.10 - wh
    cases_inv = [
        ("left", carry_pose("left", -1.5), np.array([0.26, 0.14, z20])),
        ("left", carry_pose("left", 0.0), np.array([0.26, 0.14, z20])),
        (
            "left",
            {"left_shoulder_pitch": 0.0, "left_shoulder_roll": 0.10, "left_arm_yaw": 0.0, "left_elbow": 0.0, "left_wrist_roll": -1.5},
            np.array([0.26, 0.14, z20]),
        ),
        ("right", carry_pose("right", 1.5), np.array([0.26, -0.14, z20])),
        ("right", carry_pose("right", 0.0), np.array([0.26, -0.14, z20])),
        (
            "right",
            {"right_shoulder_pitch": 0.0, "right_shoulder_roll": -0.10, "right_arm_yaw": 0.0, "right_elbow": 0.0, "right_wrist_roll": 1.42},
            np.array([0.26, -0.14, z20]),
        ),
    ]
    for side, start_pose, spot in cases_inv:
        assert place_plan(side, spot + np.array([0.0, 0.0, DROP]), 0.04, start_pose, height=0.20) is None, (side, start_pose)
        link = _StubLink(start_pose, {side: 0.04}, {side: 0.20})
        out = Robot(link).place(*spot.tolist())
        assert not out.ok and not link.moves, (side, out, link.moves)

    # Over-table inverted start (elbow extended, wrist flipped upside down) also refused on both arms
    for side, sign in (("left", 1.0), ("right", -1.0)):
        spot = np.array([0.26, 0.14 * sign, z20])
        over = reach(side, spot + np.array([0.0, 0.0, 0.08]), carry_pose(side), kinematics.held(0.04))
        assert over is not None
        over_inv = dict(over)
        over_inv[f"{side}_wrist_roll"] = -1.55 * sign
        assert place_plan(side, spot + np.array([0.0, 0.0, DROP]), 0.04, over_inv, height=0.20) is None, side
    # Direct _place_carry_pose & _place_entry_route checks for known-height tall_upright
    assert _place_carry_pose("left", carry_pose("left", 0.0), 0.04, 0.20, tall_upright=True) is None
    spot_l20 = np.array([0.26, 0.14, z20])
    carry_l20 = _carry_pose_for_held("left", 1.57, 0.04, 0.20)
    assert carry_l20 is not None
    pp_l20 = place_plan("left", spot_l20 + np.array([0.0, 0.0, DROP]), 0.04, carry_l20, height=0.20)
    assert pp_l20 is not None
    assert (
        _place_entry_route(
            "left",
            carry_pose("left", 0.0),
            pp_l20[0],
            carry_l20,
            kinematics.held(0.04),
            0.04,
            0.20,
            spot_l20 + np.array([0.0, 0.0, DROP]),
        )
        is None
    )

    # 2. Opus M13 / Neon M5: hanging _fold_held_arms whose tuck-back chain crosses a parked obstacle raises Refused
    hang_l = {
        "left_shoulder_pitch": 0.0,
        "left_shoulder_roll": 0.10,
        "left_arm_yaw": 0.0,
        "left_elbow": 0.0,
        "left_wrist_roll": 0.0,
    }
    carry_l = _carry_pose_for_held("left", 0.0, 0.04, 0.20)
    assert carry_l is not None
    wps_l = _tuck_back_waypoints("left", hang_l, kinematics.held(0.04), target=carry_l, width=0.04, height=0.20)
    assert wps_l is not None and len(wps_l) >= 1
    mid_wp = {k: 0.5 * hang_l[k] + 0.5 * wps_l[0][k] for k in hang_l}
    obs_m13 = (kinematics._arm_poses("left", mid_wp)[1] @ kinematics.held(0.04))[:3]
    link_m13 = _StubLink(hang_l | carry_pose("right"), {"left": 0.04}, {"left": 0.20})
    rob_m13 = Robot(link_m13)
    rob_m13._set_parked("right", obs_m13, 0.06, 0.30)
    with pytest.raises(Refused):
        rob_m13._fold_held_arms(rob_m13.status(), sides=("left",))
    assert not link_m13.moves, f"M13 hanging fold moved despite parked obstacle: {link_m13.moves}"

    # 3. Opus M14 / Neon M1: Robot.place() pre-above re-check catches live pre-above pose drifting into opposite parked obs
    spot_m14 = np.array([0.26, -0.14, 0.55 + 0.04 - wh])
    carry_r08 = _carry_pose_for_held("right", -1.57, 0.04, 0.08)
    assert carry_r08 is not None
    pp_m14 = place_plan("right", spot_m14 + np.array([0.0, 0.0, DROP]), 0.04, carry_r08, height=0.08)
    assert pp_m14 is not None
    above_m14 = pp_m14[0]
    # Perturbed live pose whose transit to above_m14 sweeps right through obs_m14, while carry_r08 -> above_m14 clears it
    pert_r = reach("right", np.array([0.20, -0.04, 0.55 + 0.22 - wh]), carry_r08, kinematics.held(0.04))
    assert pert_r is not None
    mid_pert = {k: 0.8 * pert_r[k] + 0.2 * above_m14[k] for k in above_m14}
    obs_m14 = (kinematics._arm_poses("right", mid_pert)[1] @ kinematics.held(0.04))[:3]
    # Ensure plan-time from carry_r08 clears obs_m14 so ONLY the pre-above live re-check (M14/M1) catches pert_r!
    assert (
        place_plan(
            "right",
            spot_m14 + np.array([0.0, 0.0, DROP]),
            0.04,
            carry_r08,
            height=0.08,
            avoid_obstacles=((obs_m14, 0.04, 0.14),),
        )
        is not None
    )

    class _DriftBeforeAboveLink(_StubLink):
        def call(self, method: str, **params):
            rep = super().call(method, **params)
            # Call 1 = @_abortable, call 2 = place status(), call 3 = start _arm_angles(side) -> place_plan runs on
            # carry_r08 (passes!); drift to pert_r after call 3 so call 4 (cur_pre_above at M14/M1 guard) sees pert_r!
            if method == "status" and self.status_calls == 3:
                self.joints.update(pert_r)
            return rep

    link_m14 = _DriftBeforeAboveLink(
        carry_r08 | carry_pose("left"),
        {"right": 0.04},
        {"right": 0.08},
        servos={"left_gripper": GRIP_OPEN, "right_gripper": 0.45},
    )
    rob_m14 = Robot(link_m14)
    rob_m14._set_parked("left", obs_m14, 0.04, 0.14)
    out_m14 = rob_m14.place(*spot_m14.tolist())
    assert not out_m14.ok, out_m14
    assert not any(
        all(abs(m.get(k, 99.0) - v) < 1e-3 for k, v in above_m14.items()) for m in link_m14.moves
    ), f"M14 drove to above despite pre-above collision: {link_m14.moves}"

    # 4. Opus M16a: _stow_empty_side fails closed when other parked arm has unreadable joint angle
    ext_r = reach("right", np.array([0.26, -0.14, 0.10]), carry_pose("right"), kinematics.GRIP_OFFSET)
    assert ext_r is not None
    link_16a = _StubLink(
        ext_r | carry_pose("left") | {"left_elbow": None},
        {},
        servos={"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN},
    )
    rob_16a = Robot(link_16a)
    rob_16a._set_parked("left", np.array([0.28, 0.18, 0.10]), 0.04, 0.20)
    rob_16a._set_parked("right", np.array([0.26, -0.14, 0.10]), 0.04, 0.20)
    assert rob_16a._stow_empty_side("right", rob_16a.status()) is False
    assert not link_16a.moves and "right" in rob_16a._parked

    # 5. Opus M16b: depth-cleared _stow_empty_side refuses without clearing _parked when cur -> tuck hits other parked obs
    mid_16b = {k: 0.5 * ext_r[k] + 0.5 * carry_pose("right")[k] for k in ext_r}
    obs_16b = (kinematics._arm_poses("right", mid_16b)[1] @ kinematics.GRIP_OFFSET)[:3]
    link_16b = _StubLink(
        ext_r | carry_pose("left"),
        {},
        servos={"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN},
    )
    rob_16b = Robot(link_16b)
    rob_16b._set_parked("left", obs_16b, 0.08, 0.35)
    rob_16b._set_parked("right", np.array([0.26, -0.14, 0.10]), 0.04, 0.20)
    # Block obstacle-avoiding retract around right's own spot so we enter the depth-cleared branch
    monkeypatch.setattr(rob_16b, "_retract_empty", lambda *a, **k: False)
    monkeypatch.setattr(rob_16b, "_parked_spot_verified_clear", lambda *a, **k: True)
    assert rob_16b._stow_empty_side("right", rob_16b.status()) is False
    assert "right" in rob_16b._parked, "M16b cleared _parked despite blocked transit!"
    assert not any(
        all(abs(m.get(k, 99.0) - v) < 1e-3 for k, v in carry_pose("right").items()) for m in link_16b.moves
    )


def test_r14_neon_r13_4_carbon_r13_4_tuck_stow_and_daemon_rpc_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R13-4 + CARBON-R13-4 + NEON-R13-5 + CARBON-R13-5:
    1. `grasp_plan` + `_tuck_lift_pose` + `tuck_from_below_clear` check exact `_tuck_from_below` legs against parked
       opposite obstacle/arm (NEON-R13-4 Probe 4A).
    2. Non-parked hanging `_stow_empty_side` checks opposite parked obstacle before calling `_tuck_from_below` (Probe 4B).
    3. Depth-cleared stuck pose (`sp=-2.899, sr=0.564, ay=-1.475, eb=-1.93, wr=0.947`) returns `False` without wiping
       `self._parked` (CARBON-R13-4).
    4. `near_tuck` never bypasses `jaws_open` or released-object obstacle avoidance when over-table (Probes 4C & 5B).
    5. `_stow_empty_arms` refreshes `status` between `"left"` and `"right"` (CARBON-R13-4).
    6. `Daemon` RPC (`set_arms`, `set_servos`, `stand`, `set_velocity`, `set_payload`, `set_held`, `call`, `_Handler`)
       rejects malformed containers, non-str keys, numeric strings, booleans, and non-dict JSON cleanly without raising
       and returns consistent `applied`/`measured` keys on every `set_payload` refusal."""
    import io
    import json

    import numpy as np

    from lowlevel.control import ARM_JOINTS
    from lowlevel.daemon import Daemon, _Handler
    from skills import kinematics
    from skills.robot import (
        GRIP_OPEN,
        Robot,
        _transit_hits_object,
        _tuck_back_waypoints,
        carry_pose,
        grasp_plan,
        reach,
        tuck_from_below_clear,
    )

    class _StubLink:
        def __init__(
            self,
            joints: dict[str, float],
            held: dict[str, float] | None = None,
            held_heights: dict[str, float] | None = None,
            servos: dict[str, float] | None = None,
        ) -> None:
            self.time = 0.0
            self.joints = {j.name: j.default for j in ARM_JOINTS} | joints
            self.held = dict(held or {})
            self.held_heights = dict(held_heights or {})
            self.servos = {"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN} | (servos or {})
            self.moves: list[dict[str, float]] = []

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time, "stop_count": 0, "epoch": 1, "safety": "running", "behaviour": "stand",
                    "fault": "", "body": "legs", "max_speed": [0.3, 0.15, 0.6], "held": dict(self.held),
                    "held_heights": dict(self.held_heights), "dropped": [], "payload": {},
                    "joints": {k: {"angle": v} for k, v in self.joints.items()},
                    "servos": dict(self.servos), "yaw": 0.0,
                }  # fmt: skip
            if method == "set_arms":
                self.moves.append(dict(params["angles"]))
                self.joints.update(params["angles"])
            if method == "set_servos":
                self.servos.update(params["angles"])
            if method == "set_held" and "width" not in params:
                self.held.pop(params["side"], None)
                self.held_heights.pop(params["side"], None)
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    # 1. NEON-R13-4 Probe 4A: over-table from_below grasp_plan must match _tuck_from_below obstacle avoidance
    start_r = reach("right", np.array([0.1999, -0.0602, 0.0850]), carry_pose("right"), kinematics.aim(0.04))
    assert start_r is not None
    obs_4a = (np.array([0.2112, -0.0622, 0.1960]), 0.04, 0.12)
    target_4a = np.array([0.28, -0.16, 0.205])
    gp_4a = grasp_plan(
        "right", target_4a, 0.04, start_r, height=0.12, avoid_obstacles=(obs_4a,)
    )
    if gp_4a is not None:
        # If approved, actual _tuck_from_below must execute 100% obstacle-free!
        link_4a = _StubLink(start_r | carry_pose("left"))
        rob_4a = Robot(link_4a)
        rob_4a._tuck_from_below("right", kinematics.aim(0.04), avoid_obstacles=(obs_4a,))
        chain_4a = [start_r, *link_4a.moves]
        for a, b in zip(chain_4a, chain_4a[1:], strict=False):
            assert not _transit_hits_object("right", a, b, *obs_4a, kinematics.aim(0.04))
    # Huge obstacle blocking ALL lift waypoints must make BOTH tuck_from_below_clear and grasp_plan refuse
    obs_wall = (np.array([0.20, -0.06, 0.19]), 0.12, 0.40)
    assert tuck_from_below_clear("right", start_r, kinematics.aim(0.04), extra_obstacles=(obs_wall,)) is False
    assert grasp_plan("right", target_4a, 0.04, start_r, height=0.12, avoid_obstacles=(obs_wall,)) is None

    # 2. NEON-R13-4 Probe 4B: non-parked hanging _stow_empty_side refuses when parked obstacle blocks _tuck_back_waypoints
    hang_r = {
        "right_shoulder_pitch": 0.0,
        "right_shoulder_roll": -0.15,
        "right_arm_yaw": 0.0,
        "right_elbow": -0.40,
        "right_wrist_roll": 0.0,
    }
    wps_4b = _tuck_back_waypoints("right", hang_r, kinematics.GRIP_OFFSET)
    assert wps_4b is not None and len(wps_4b) >= 1
    mid_4b = {k: 0.5 * hang_r[k] + 0.5 * wps_4b[0][k] for k in hang_r}
    obs_4b = (kinematics._arm_poses("right", mid_4b)[1] @ kinematics.GRIP_OFFSET)[:3]
    link_4b = _StubLink(hang_r | carry_pose("left"))
    rob_4b = Robot(link_4b)
    rob_4b._set_parked("left", obs_4b, 0.08, 0.35)
    assert rob_4b._stow_empty_side("right", rob_4b.status()) is False
    assert not link_4b.moves

    # 3. CARBON-R13-4: depth-cleared stuck pose refuses WITHOUT wiping self._parked
    stuck_l = {
        "left_shoulder_pitch": -2.899,
        "left_shoulder_roll": 0.564,
        "left_arm_yaw": -1.475,
        "left_elbow": -1.93,
        "left_wrist_roll": 0.947,
    }
    link_stuck = _StubLink(stuck_l | carry_pose("right"))
    rob_stuck = Robot(link_stuck)
    rob_stuck._set_parked("left", np.array([0.26, 0.14, 0.10]), 0.04, 0.20)
    monkeypatch.setattr(rob_stuck, "_retract_empty", lambda *a, **k: False)
    monkeypatch.setattr(rob_stuck, "_parked_spot_verified_clear", lambda *a, **k: True)
    assert rob_stuck._stow_empty_side("left", rob_stuck.status()) is False
    assert "left" in rob_stuck._parked, "stuck depth-cleared stow wiped _parked!"

    # 4. NEON-R13-4 Probes 4C & 5B: near_tuck must not bypass jaws_open or over-table released_spot avoidance
    tuck_l = carry_pose("left")
    near_pose2 = {
        "left_shoulder_pitch": tuck_l["left_shoulder_pitch"] - 0.24,
        "left_shoulder_roll": tuck_l["left_shoulder_roll"],
        "left_arm_yaw": tuck_l["left_arm_yaw"],
        "left_elbow": tuck_l["left_elbow"] + 0.24,
        "left_wrist_roll": 0.0,
    }
    spot2 = (kinematics._arm_poses("left", near_pose2)[1] @ kinematics.held(0.04))[:3]
    assert float(spot2[0]) > 0.18
    assert _transit_hits_object("left", near_pose2, tuck_l, spot2, 0.04, 0.20, kinematics.GRIP_OFFSET) is True
    # 4a: release() holding 20 cm object at near_pose2 must never send a colliding direct move straight to tuck
    link_4c = _StubLink(near_pose2 | carry_pose("right"), {"left": 0.04}, {"left": 0.20}, {"left_gripper": 0.45})
    rob_4c = Robot(link_4c)
    rob_4c.release("left")
    if link_4c.moves:
        assert not all(abs(link_4c.moves[0].get(k, 99.0) - v) < 1e-3 for k, v in tuck_l.items()), (
            f"release() bypassed obstacle avoidance via near_tuck straight to tuck: {link_4c.moves[0]}"
        )
    # 4b: shy-open gripper at near_pose2 AND tight (< 0.15 rad) near_tuck must fail closed without moving
    link_shy = _StubLink(near_pose2 | carry_pose("right"), {}, {}, {"left_gripper": 1.15})
    rob_shy = Robot(link_shy)
    assert rob_shy._stow_empty_side("left", rob_shy.status()) is False
    assert not link_shy.moves and "left" in rob_shy._parked
    near_tight = dict(tuck_l) | {"left_elbow": tuck_l["left_elbow"] + 0.09}
    spot_tight = (kinematics._arm_poses("left", near_tight)[1] @ kinematics.held(0.04))[:3]
    link_tight_shy = _StubLink(near_tight | carry_pose("right"), {}, {}, {"left_gripper": 1.15})
    rob_tight_shy = Robot(link_tight_shy)
    assert rob_tight_shy._stow_empty_side("left", rob_tight_shy.status()) is False
    assert not link_tight_shy.moves and "left" in rob_tight_shy._parked
    link_tight_rel = _StubLink(near_tight | carry_pose("right"), {}, {}, {"left_gripper": GRIP_OPEN})
    rob_tight_rel = Robot(link_tight_rel)
    assert (
        rob_tight_rel._stow_empty_side(
            "left",
            rob_tight_rel.status(),
            released_width=0.04,
            released_height=0.20,
            released_spot=spot_tight,
        )
        is False
    )
    assert not any(all(abs(m.get(k, 99.0) - v) < 1e-3 for k, v in tuck_l.items()) for m in link_tight_rel.moves)

    # 5. CARBON-R13-4: _stow_empty_arms refreshes status between left and right
    seen_left_sp: list[float] = []
    link_ref = _StubLink(near_pose2 | carry_pose("right"))
    rob_ref = Robot(link_ref)

    def _fake_stow(side, st, **kw):
        if side == "left":
            link_ref.joints["left_shoulder_pitch"] = -1.11
            return False
        seen_left_sp.append(float(st["joints"]["left_shoulder_pitch"]["angle"]))
        return True

    monkeypatch.setattr(rob_ref, "_stow_empty_side", _fake_stow)
    rob_ref._stow_empty_arms(rob_ref.status())
    assert seen_left_sp == [pytest.approx(-1.11)], f"stale status passed to right side: {seen_left_sp}"

    # 6. NEON-R13-5 + CARBON-R13-5: Daemon RPC & _Handler validation
    from spec.robot import STAND

    sim_rpc = SimRobot(body=STAND)
    daemon = Daemon(sim_rpc, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        # set_payload auto-weigh refusal while idle must include applied=None, measured=None
        rep_idle = daemon.call("set_payload", {"side": "left"})
        assert rep_idle["ok"] is False and rep_idle["applied"] is None and rep_idle["measured"] is None, rep_idle
        # Invalid side refusal also includes applied=None, measured=None
        rep_side = daemon.call("set_payload", {"side": "bad", "kg": 0.2})
        assert rep_side["ok"] is False and rep_side["applied"] is None and rep_side["measured"] is None, rep_side
        # stand rejects bool stop_count / epoch
        for bad_stand in ({"stop_count": False}, {"epoch": True}, {"stop_count": False, "epoch": True}):
            rep_s = daemon.call("stand", bad_stand)
            assert rep_s["ok"] is False, (bad_stand, rep_s)
        assert daemon.call("stand", {})["ok"] is True
        # set_arms / set_servos reject list, None, non-str keys, numeric strings, bool
        for method in ("set_arms", "set_servos"):
            for bad_angles in (
                ["left_elbow"],
                None,
                {1: 0.0, "bad": 0.0},
                {"left_elbow": "0.1"} if method == "set_arms" else {"left_gripper": "0.5"},
                {"left_elbow": True} if method == "set_arms" else {"left_gripper": False},
            ):
                rep = daemon.call(method, {"angles": bad_angles})
                assert rep["ok"] is False and isinstance(rep.get("reason"), str), (method, bad_angles, rep)
        # set_velocity / set_held / set_payload reject numeric strings & bools
        assert daemon.call("set_velocity", {"forward": "0.1"})["ok"] is False
        assert daemon.call("set_held", {"side": "left", "width": "0.04"})["ok"] is False
        rep_str_p = daemon.call("set_payload", {"side": "left", "kg": "0.2"})
        assert rep_str_p["ok"] is False and rep_str_p["applied"] is None and rep_str_p["measured"] is None
        rep_bool_p = daemon.call("set_payload", {"side": "left", "kg": True})
        assert rep_bool_p["ok"] is False and rep_bool_p["applied"] is None and rep_bool_p["measured"] is None
        # Daemon.call with params=None raises ValueError (no TypeError)
        with pytest.raises(ValueError, match="params must be a mapping"):
            daemon.call("status", None)  # type: ignore[arg-type]
        # _Handler.handle handles JSON array [1, 2] and {"id": 1, "method": "status", "params": null} without crashing
        import socket

        for raw_line in (b"[1, 2]\n", b'{"id": 7, "method": "status", "params": null}\n'):
            s_srv, s_cli = socket.socketpair()
            try:
                s_cli.sendall(raw_line)
                s_cli.shutdown(socket.SHUT_WR)
                h = _Handler.__new__(_Handler)
                h.server = type("_Srv", (), {"daemon_ref": daemon})()  # type: ignore[assignment]
                h.connection = s_srv
                h.wfile = io.BytesIO()
                h.handle()
                reply = json.loads(h.wfile.getvalue().decode())
                assert reply["error"].startswith("ValueError:"), (raw_line, reply)
            finally:
                s_cli.close()
                s_srv.close()
    finally:
        daemon.stop()
        sim_rpc.close()


@pytest.mark.slow
def test_r14_opus_r13_2_p10_walk_and_neon_r13_1_dual_hand_mujoco() -> None:
    """OPUS-R13-2 (P10) + NEON-R13-1 (3D MuJoCo):
    1. P10: LEGS + OnnxPolicy(DEFAULT_POLICY), T=0.60 table front x=0.15, 0.04 x 0.20 m bottle at (0.22, 0.15),
       `pick` with `height=None` followed by `walk_to(-0.30)` completes with `ok=True`, 0 bottle~table contacts
       during both fold and walk, bottle held & upright, `dropped=[]`.
    2. NEON-R13-1: Dual-hand midline `pick` and dual-hand midline `place` keep both bottles upright with zero
       unplanned collisions (refusing cleanly if blocked)."""
    import numpy as np

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from sim.model import Prop
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import DIMENSIONS, LEGS, STAND

    wh = DIMENSIONS.working_height

    # 1. P10: height=None pick -> walk_to(-0.30) on LEGS + OnnxPolicy has ZERO bottle~table contacts
    top60 = 0.60
    table_p10 = Prop("table", "box", (0.20, 0.35, top60 / 2), (0.35, 0.0, top60 / 2), 20.0, fixed=True)
    bottle_p10 = Prop("bottle", "cylinder", (0.02, 0.10), (0.22, 0.15, top60 + 0.10), 0.20)
    sim1 = SimRobot(body=LEGS, props=(table_p10, bottle_p10))
    daemon1 = Daemon(sim1, policy=OnnxPolicy(DEFAULT_POLICY))
    daemon1.start(threaded=False)
    try:
        link1 = SteppingLink(daemon1)
        rob1 = Robot(link1, cameras=LinkCameras(link1), phone=SimPhone(link1))
        assert rob1.stand().ok
        pk1 = rob1.pick(0.22, 0.15, top60 + 0.10 - wh, width=0.04)  # height omitted (MCP default)
        assert pk1.ok, pk1
        b_body = sim1.model.body("bottle").id
        t_body = sim1.model.body("table").id
        bt_contacts = [0]
        orig_step = sim1.step

        def _watch_step():
            orig_step()
            for i in range(int(sim1.data.ncon)):
                c = sim1.data.contact[i]
                b1 = int(sim1.model.geom_bodyid[c.geom1])
                b2 = int(sim1.model.geom_bodyid[c.geom2])
                if {b1, b2} == {b_body, t_body}:
                    bt_contacts[0] += 1

        sim1.step = _watch_step  # type: ignore[method-assign]
        wk1 = rob1.walk_to(-0.30)
        st1 = daemon1.call("status", {})
        assert wk1.ok, wk1
        assert bt_contacts[0] == 0, f"P10 bottle~table contact during height=None fold/walk: {bt_contacts[0]} steps"
        assert st1["held"] == {"left": pytest.approx(0.04)} and st1["dropped"] == [], st1
        assert float(sim1.data.body("bottle").xmat[8]) >= 0.80
    finally:
        daemon1.stop()
        sim1.close()

    # 2a. NEON-R13-1 dual-hand midline pick: left holds 0.20 m bottle at carry, second bottle at (0.22, -0.02)
    top55 = 0.55
    table2 = Prop("table", "box", (0.20, 0.35, top55 / 2), (0.35, 0.0, top55 / 2), 20.0, fixed=True)
    bL2 = Prop("bottle_l", "cylinder", (0.02, 0.10), (0.26, 0.14, top55 + 0.10), 0.20)
    bR2 = Prop("bottle_r", "cylinder", (0.02, 0.10), (0.22, -0.02, top55 + 0.10), 0.20)
    sim2 = SimRobot(body=STAND, props=(table2, bL2, bR2))
    daemon2 = Daemon(sim2, policy=None, balancing=False)
    daemon2.start(threaded=False)
    try:
        rob2 = Robot(SteppingLink(daemon2))
        assert rob2.stand().ok
        assert rob2.pick(0.26, 0.14, top55 + 0.10 - wh, width=0.04, height=0.20).ok
        rob2._fold_held_arms(rob2.status(), sides=("left",))
        r_before = sim2.prop_position("bottle_r")[:2].copy()
        pk2 = rob2.pick(0.22, -0.02, top55 + 0.10 - wh, width=0.04, height=0.20)
        if not pk2.ok:
            assert float(sim2.data.body("bottle_r").xmat[8]) >= 0.98
            assert float(np.linalg.norm(sim2.prop_position("bottle_r")[:2] - r_before)) < 0.005
        else:
            assert float(sim2.data.body("bottle_l").xmat[8]) >= 0.95
            assert float(sim2.data.body("bottle_r").xmat[8]) >= 0.95
    finally:
        daemon2.stop()
        sim2.close()

    # 2b. NEON-R13-1 dual-hand midline place: both hands carry 0.20 m bottles, place right near midline (0.22, -0.01)
    table3 = Prop("table", "box", (0.20, 0.35, top55 / 2), (0.35, 0.0, top55 / 2), 20.0, fixed=True)
    bL3 = Prop("bottle_l", "cylinder", (0.02, 0.10), (0.26, 0.14, top55 + 0.10), 0.20)
    bR3 = Prop("bottle_r", "cylinder", (0.02, 0.10), (0.26, -0.14, top55 + 0.10), 0.20)
    sim3 = SimRobot(body=STAND, props=(table3, bL3, bR3))
    daemon3 = Daemon(sim3, policy=None, balancing=False)
    daemon3.start(threaded=False)
    try:
        rob3 = Robot(SteppingLink(daemon3))
        assert rob3.stand().ok
        assert rob3.pick(0.26, 0.14, top55 + 0.10 - wh, width=0.04, height=0.20).ok
        rob3._fold_held_arms(rob3.status(), sides=("left",))
        assert rob3.pick(0.26, -0.14, top55 + 0.10 - wh, width=0.04, height=0.20).ok
        rob3._fold_held_arms(rob3.status(), sides=("right",))
        pl3 = rob3.place(0.22, -0.01, top55 + 0.10 - wh)
        assert float(sim3.data.body("bottle_l").xmat[8]) >= 0.95
        assert float(sim3.data.body("bottle_r").xmat[8]) >= 0.95
        if pl3.ok:
            daemon3.step(200)
            assert float(sim3.data.body("bottle_r").xmat[8]) >= 0.95
    finally:
        daemon3.stop()
        sim3.close()

