"""Review 2026-12-01: the arming path and the bench tools against the actuator protocol."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lowlevel import robstride as rs
from lowlevel.bus import Frame, LocalBus
from lowlevel.robot import RobotIO
from sim.actuator import SimActuator
from spec.actuators import RS03
from spec.robot import STAND
from sysid import bench

STIFF = rs.Command(1.0, 0.0, 200.0, 5.0, 20.0)
"""A setpoint left in a drive: a bench hold's gains 1 rad from where the output now rests."""


class KeepsSetpoint(SimActuator):
    """Firmware that resumes its last setpoint on ENABLE. The manual does not say whether STOP clears it (TKC-3)."""

    def _answer(self, frame):
        kept = self.command
        replies = super()._answer(frame)
        if frame.can_id >> 24 == rs.Type.ENABLE:
            self.command = kept
        return replies


def robot(clock: list[float]) -> tuple[RobotIO, dict[str, SimActuator]]:
    nodes = {joint.name: KeepsSetpoint(joint.can_id, joint.actuator, command=STIFF) for joint in STAND.joints}
    buses = {
        index: LocalBus([nodes[j.name] for j in STAND.joints if j.can_bus == index])
        for index in {j.can_bus for j in STAND.joints}
    }
    hardware = SimpleNamespace(buses=buses, now=lambda: clock[0], pace=lambda _until: None)
    return RobotIO(hardware, STAND.joints), nodes


def kinds(bus: LocalBus, motor_id: int) -> list[rs.Type]:
    return [rs.Type(f.can_id >> 24) for f in bus.sent if f.can_id & 0xFF == motor_id]


def test_arming_sends_a_setpoint_of_nothing_on_each_side_of_enable() -> None:
    """TKC-3: ENABLE went out with no setpoint sent, so a drive that kept the last one acted on it until the first
    control tick, outside the supervisor. `reenable` needs no such frame: the tick before it sends every joint damping
    (tests/test_r3_start.py holds its frames inside the transmit queue)."""
    io, nodes = robot([0.0])
    io.start(0.1)
    for joint in STAND.joints:
        node, sent = nodes[joint.name], kinds(io.hardware.buses[joint.can_bus], joint.can_id)
        assert sent[-3:] == [rs.Type.CONTROL, rs.Type.ENABLE, rs.Type.CONTROL], joint.code
        assert node.mode == rs.Mode.RUN and abs(node.output_torque(0.0)) < 1e-3, f"{joint.code} acts on the old setpoint"


def test_a_relaxed_frame_asks_for_nothing_at_mid_scale() -> None:
    frame = rs.relaxed(14, RS03.can)
    assert frame.data[:2] == (32768).to_bytes(2, "big") and frame.data[4:] == bytes(4)
    decoded = rs.parse_control(frame, RS03.can)
    assert (decoded.kp, decoded.kd) == (0.0, 0.0) and abs(decoded.torque) < 1e-3 and abs(decoded.position) < 1e-3


def test_every_bench_profile_ends_with_a_setpoint_of_nothing_then_stop() -> None:
    node = SimActuator(14, RS03)
    bus = LocalBus([node])
    clock = [0.0]
    bench.run_profile(bus, 14, RS03, bench.hold_profile(RS03, 5.0, 0.1), 0.1, lambda: clock[0], lambda t: clock.__setitem__(0, t))
    assert kinds(bus, 14)[-2:] == [rs.Type.CONTROL, rs.Type.STOP]
    assert node.command.kp == node.command.kd == 0.0 and abs(node.command.torque) < 1e-3, "left holding nothing"


def test_a_guarded_profile_ends_the_same_way() -> None:
    joint = bench.JOINT_BY_CODE["LA1"]
    node = SimActuator(joint.can_id, joint.actuator)
    bus = LocalBus([node])
    clock = [0.0]
    bench.run_guarded(bus, bench.nudge_guard(joint), bench.nudge_angle, 0.05, lambda: clock[0], lambda t: clock.__setitem__(0, t))
    assert kinds(bus, joint.can_id)[-2:] == [rs.Type.CONTROL, rs.Type.STOP]
    assert node.command.kp == node.command.kd == 0.0 and abs(node.command.torque) < 1e-3


def test_a_failed_watchdog_read_is_not_recorded_as_a_watchdog() -> None:
    """TKC-9: the failed read's value read as 0 ms, and stand named the wrong cause. Unrecorded, stand refuses with
    'no CAN watchdog read-back (parameter 0x7028)', which is what happened."""
    io, _ = robot([0.0])
    joint = STAND.joints[0]
    failed = Frame((rs.Type.READ_PARAM << 24) | (0x01 << 16) | (joint.can_id << 8) | 0xFD, bytes.fromhex("2870" + "00" * 6))
    io._param_reply(joint.can_bus, failed)
    assert joint.name not in io.watchdogs


def test_zero_by_id_refuses_a_bus_where_more_than_one_actuator_answers(monkeypatch, capsys) -> None:
    """Check 2026-12-02, CRC-7: in the robot a mistyped --id that exists on the same limb zeroed that joint and printed
    success. --id is for X01, with one actuator on the bus."""
    nodes = [SimActuator(11, RS03), SimActuator(12, RS03)]
    for node in nodes:
        node.position = 0.7
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: LocalBus(nodes))
    monkeypatch.setattr("sys.argv", ["bench", "zero", "--channel", "can0", "--id", "12"])
    with pytest.raises(SystemExit, match="refused, nothing zeroed: actuators 11, 12 answer on can0"):
        bench.main()
    assert all(node.zero_sta == 0 and node.zero_offset == 0.0 for node in nodes)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: LocalBus(nodes[1:]))
    bench.main()
    assert "actuator 12: read +0.7000 rad before" in capsys.readouterr().out and nodes[1].zero_sta == 1
