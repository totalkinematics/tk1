"""power-clear asks the power board for motor power only once both stops read released: through the daemon, the IMU
bridge, or (before C6) the operator's word. Anything else sends nothing."""

from __future__ import annotations

import pytest

from lowlevel import client
from lowlevel import powerboard as pb
from lowlevel.client import DaemonNotAnswering
from sysid import bench


class Link:
    def __init__(self, reply) -> None:
        self.reply = reply
        self.closed = False

    def call(self, method: str, **params):
        assert method == "status"
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def close(self) -> None:
        self.closed = True


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class Reader:
    """An IMU bridge whose estop() readings run through a list and then hold the last one."""

    def __init__(self, readings: list[bool]) -> None:
        self.readings = list(readings)

    def estop(self) -> bool:
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]

    def resistor_hot(self) -> bool:
        return False


class Bus:
    def __init__(self) -> None:
        self.sent: list[pb.Frame] = []

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)

    def receive(self) -> list[pb.Frame]:
        return []


@pytest.mark.parametrize(
    "reply, released",
    [
        ({"emergency_stop": False, "resistor_hot": False}, True),
        ({"emergency_stop": False, "resistor_hot": None}, False),
        ({"emergency_stop": False}, False),
        ({"emergency_stop": True, "resistor_hot": False}, False),
        ({}, False),
        (DaemonNotAnswering("down"), False),
        (RuntimeError("error reply"), False),
    ],
)
def test_the_daemon_check_reads_released_only_from_an_explicit_false(reply, released: bool) -> None:
    assert bench.daemon_released(Link(reply))() is released


def test_the_bridge_check_waits_for_released_and_a_pressed_or_quiet_bridge_is_a_stop() -> None:
    clock = Clock()
    assert bench.bridge_released(Reader([True, True, False]), clock.now, clock.sleep)
    clock = Clock()
    assert not bench.bridge_released(Reader([True]), clock.now, clock.sleep)
    assert clock.time >= 1.0, "it gave up before its wait"


@pytest.mark.parametrize("answer, confirmed", [("released", True), (" Released\n", True), ("y", False), ("", False)])
def test_the_operator_must_type_the_word(answer: str, confirmed: bool) -> None:
    assert bench.operator_confirms(lambda prompt: answer) is confirmed


def test_a_stop_seen_by_the_daemon_sends_nothing_to_the_board() -> None:
    bus, clock = Bus(), Clock()
    check = bench.daemon_released(Link({"emergency_stop": True}))
    with pytest.raises(pb.StopActive):
        pb.clear_faults(bus, clock.now, clock.sleep, stops_released=check)
    assert bus.sent == []


def test_a_running_daemon_is_asked_even_with_no_bridge(monkeypatch) -> None:
    link = Link({"emergency_stop": True})
    monkeypatch.setattr(client, "TcpLink", lambda *a, **k: link)
    check, close = bench.stop_check("/nonexistent/tk1-imu", no_bridge=True)
    assert check() is False, "the daemon's stop must win over --no-bridge"
    close()
    assert link.closed


def _no_daemon(*args, **kwargs):
    raise DaemonNotAnswering("down")


def test_without_a_daemon_no_bridge_falls_to_the_operator(monkeypatch) -> None:
    monkeypatch.setattr(client, "TcpLink", _no_daemon)
    asked = []
    monkeypatch.setattr(bench, "operator_confirms", lambda: asked.append(1) or True)
    check, _ = bench.stop_check("/nonexistent/tk1-imu", no_bridge=True)
    assert check() and check() and asked == [1], "the operator types the word once per command (tk1-control-3 R3-2)"


def test_without_a_daemon_or_a_bridge_it_refuses(monkeypatch) -> None:
    monkeypatch.setattr(client, "TcpLink", _no_daemon)
    with pytest.raises(SystemExit, match="nothing sent"):
        bench.stop_check("/nonexistent/tk1-imu", no_bridge=False)


class _StatusBus(Bus):
    """A power-board bus answering status queries with fixed input voltage and fault tuple."""

    def __init__(self, volts: float, faults: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.volts = volts
        self.faults = faults

    def receive(self) -> list[pb.Frame]:
        if not self.sent:
            return []
        return [pb.status_frame(pb.Status(self.volts, 0.0, 0.0, 35.0, False, self.faults))]

    def controls(self) -> list[pb.Frame]:
        return [frame for frame in self.sent if frame.can_id >> 24 == pb.Type.CONTROL]


@pytest.mark.parametrize("clear", [False, True])
def test_power_on_refuses_overvoltage_above_safety_limit_without_sending_control(clear: bool) -> None:
    """NEON-R1-7: power_on() must refuse > LIMITS.battery_overvoltage (58 V, e.g. 62 V > 60 V actuator rating)."""
    bus, clock = _StatusBus(62.0), Clock()
    with pytest.raises(pb.PowerRefused, match="58\\.0 V|overvoltage"):
        pb.power_on(bus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=clear)
    assert bus.controls() == []


@pytest.mark.parametrize("fault", ["board overtemperature", "power chip overtemperature"])
@pytest.mark.parametrize("clear", [False, True])
def test_power_on_refuses_active_thermal_faults_even_with_clear_faults(fault: str, clear: bool) -> None:
    """NEON-R1-7: live board/chip overtemperature is not cooled by clearing faults; motor power stays off."""
    bus, clock = _StatusBus(48.0, (fault,)), Clock()
    with pytest.raises(pb.PowerRefused, match="overtemperature"):
        pb.power_on(bus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=clear)
    assert bus.controls() == []


def test_power_on_without_clear_refuses_active_board_trip_faults_while_clear_faults_allows_latched_recovery() -> None:
    """NEON-R1-7: power-vmbus on (clear_faults=False) refuses active BOARD_TRIP_FAULTS; power-clear may clear non-thermal
    latched faults once voltage and temperature are safe."""
    bus_vmbus, clock = _StatusBus(48.0, ("branch overcurrent",)), Clock()
    with pytest.raises(pb.PowerRefused, match="branch overcurrent"):
        pb.power_on(bus_vmbus, clock.now, clock.sleep, stops_released=lambda: True, clear_faults=False)
    assert bus_vmbus.controls() == []

    bus_clear, clock2 = _StatusBus(48.0, ("branch overcurrent",)), Clock()
    pb.clear_faults(bus_clear, clock2.now, clock2.sleep, stops_released=lambda: True)
    assert len(bus_clear.controls()) == 1 and bus_clear.controls()[0].data[1] == pb.ON


def test_r32_daemon_released_refuses_latched_battery_cut_and_untrusted_telemetry() -> None:
    """R32 CARBON-R31-1: Daemon.status() exposes battery_cut and daemon_released() refuses with PackLow
    when battery_cut is latched or power_board.voltage_untrusted is True, sending zero frames."""
    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    # 1) Daemon.status() exposes robot.supervisor.battery_cut
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("status", {})["battery_cut"] is None
        daemon.loop.robot.supervisor.battery_cut = "battery under 40.8 V 60 s ago: motor power switched off"
        assert daemon.call("status", {})["battery_cut"] == daemon.loop.robot.supervisor.battery_cut
    finally:
        daemon.stop()

    # 2) daemon_released() raises PackLow on non-null battery_cut or voltage_untrusted=True
    bus, clock = Bus(), Clock()
    cut_msg = "battery under 40.8 V 60 s ago: power-clear is refused until the pack reads 43.2 V or more"
    with pytest.raises(pb.PackLow, match="battery under 40.8 V"):
        pb.clear_faults(
            bus, clock.now, clock.sleep,
            stops_released=bench.daemon_released(Link({"emergency_stop": False, "battery_cut": cut_msg})),
        )
    assert bus.sent == []

    # Untrusted without reason (unproven VOLTS_ORDER)
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER unconfirmed"):
        pb.clear_faults(
            bus, clock.now, clock.sleep,
            stops_released=bench.daemon_released(
                Link({"emergency_stop": False, "power_board": {"voltage_untrusted": True}})
            ),
        )
    assert bus.sent == []

    # Untrusted with OOR recovery reason
    with pytest.raises(pb.PackLow, match="recent out-of-range"):
        pb.clear_faults(
            bus, clock.now, clock.sleep,
            stops_released=bench.daemon_released(
                Link(
                    {
                        "emergency_stop": False,
                        "power_board": {
                            "voltage_untrusted": True,
                            "voltage_untrusted_reason": "recent out-of-range recovery",
                        },
                    }
                )
            ),
        )
    assert bus.sent == []

    # Trusted power_board or power_board=None returns True; estop=True still returns False; resistor_hot raises ResistorHot
    assert bench.daemon_released(Link({"emergency_stop": False, "resistor_hot": False, "power_board": None}))() is True
    assert bench.daemon_released(Link({"emergency_stop": False, "resistor_hot": False, "power_board": {"voltage_untrusted": False}}))() is True
    assert bench.daemon_released(Link({"emergency_stop": True, "battery_cut": cut_msg}))() is False
    with pytest.raises(pb.ResistorHot):
        bench.daemon_released(Link({"emergency_stop": False, "resistor_hot": True, "battery_cut": cut_msg}))()


def test_r33_daemon_released_eliminates_alias_deadlocks_and_pins_all_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """R33 CARBON-R32-1 + NEON-R32-3 (BN_05):
    - Unproven healthy >= 43.2 V alias codes (121 codes) and session-proven < 43.2 V low-swap alias codes (187 codes)
      have ZERO stand <-> power-clear deadlocks beside a running daemon across all 7,001 centivolt BE<->LE pairs.
    - All 187 unproven < 43.2 V low-swap aliases, latched sessions, OOR recovery, stale/corrupt telemetry, and
      session proof loss during read_status() still fail closed with zero CONTROL frames.
    - Every strict guard in _DaemonReleased (including strict `is True` for BN_05) is directly pinned."""
    import math
    import struct

    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class _StatusBus:
        def __init__(self, volts: float, *, motor_power: bool = False) -> None:
            self.volts = volts
            self.motor_power = motor_power
            self.now = 0.0
            self.sent: list[pb.Frame] = []
            self.rx: list[pb.Frame] = []

        def sleep(self, dt: float) -> None:
            self.now += dt

        def send(self, frame: pb.Frame) -> None:
            self.sent.append(frame)
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.0, 25.0, self.motor_power, ())))
            elif kind == pb.Type.CONTROL:
                self.motor_power = bool(frame.data[1])

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) Exhaustive 7,001-centivolt (0.00..70.00 V BE->LE) parity sweep across unproven AND session-proven daemon!
    unproven_healthy_aliases = 0
    unproven_low_aliases = 0
    proven_low_aliases = 0
    for raw_be in range(7001):
        raw_le = ((raw_be & 0xFF) << 8) | (raw_be >> 8)
        v_le = raw_le / 100.0
        # 1a) Unproven daemon (Monitor(PACK) with single frame v_le)
        if pb.VOLTS_RANGE[0] <= v_le <= pb.VOLTS_RANGE[1] and pb._is_volts_order_alias(v_le):
            unproven_status = {
                "emergency_stop": False,
                "resistor_hot": False,
                "battery_cut": None,
                "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                "battery_volts": v_le,
                "battery_age": 0.05,
            }
            if v_le >= pb.PACK_LOW and raw_be / 100.0 >= pb.PACK_LOW:
                unproven_healthy_aliases += 1
                chk = bench.daemon_released(Link(unproven_status))
                b_ok = _StatusBus(v_le)
                if v_le > pb.PACK_HIGH:
                    with pytest.raises(pb.PowerRefused, match="overvoltage"):
                        pb.clear_faults(b_ok, lambda b=b_ok: b.now, b_ok.sleep, stops_released=chk)
                    assert [f for f in b_ok.sent if (f.can_id >> 24) == pb.Type.CONTROL] == []
                else:
                    pb.clear_faults(b_ok, lambda b=b_ok: b.now, b_ok.sleep, stops_released=chk)
                    assert len([f for f in b_ok.sent if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
                assert getattr(chk, "volts_order_verified", None) is False
            elif v_le >= pb.PACK_LOW:
                unproven_low_aliases += 1
                chk = bench.daemon_released(Link(unproven_status))
                b_ref = _StatusBus(v_le)
                with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
                    pb.clear_faults(b_ref, lambda b=b_ref: b.now, b_ref.sleep, stops_released=chk)
                assert [f for f in b_ref.sent if (f.can_id >> 24) == pb.Type.CONTROL] == []

                # 1b) Session-proven daemon at the exact same 187 low-swap alias codes -> MUST succeed (up to PACK_HIGH)!
                proven_low_aliases += 1
                proven_status = {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "battery_cut": None,
                    "power_board": {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None},
                    "battery_volts": v_le,
                    "battery_age": 0.05,
                }
                chk_p = bench.daemon_released(Link(proven_status))
                b_p = _StatusBus(v_le)
                if v_le > pb.PACK_HIGH:
                    with pytest.raises(pb.PowerRefused, match="overvoltage"):
                        pb.clear_faults(b_p, lambda b=b_p: b.now, b_p.sleep, stops_released=chk_p)
                    assert [f for f in b_p.sent if (f.can_id >> 24) == pb.Type.CONTROL] == []
                else:
                    pb.clear_faults(b_p, lambda b=b_p: b.now, b_p.sleep, stops_released=chk_p)
                    assert len([f for f in b_p.sent if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
                assert getattr(chk_p, "volts_order_verified", None) is True
    assert unproven_healthy_aliases == 121
    assert unproven_low_aliases == 187
    assert proven_low_aliases == 187

    # 2) End-to-end Monitor(PACK) + SafeRobot.reset() + bench.switch_on(clear_faults=True) agreement
    def _run_e2e_switch_on(name: str, frames: list[float], expect_clear: bool) -> None:
        m_bus = _StatusBus(frames[-1], motor_power=False)
        mon = pb.Monitor(
            m_bus, pb.PowerSource.PACK, lambda: m_bus.now, LIMITS.battery_timeout,
            overcurrent=40.0, answered=True, state_file=tmp_path / name, verify_every=None,
        )
        for i, v in enumerate(frames):
            m_bus.now = round(0.05 * (i + 1), 3)
            m_bus.rx.append(pb.status_frame(pb.Status(v, v, 0.0, 25.0, False, ())))
            mon.poll()
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: m_bus.now)
        monkeypatch.setattr(
            sim, "battery", lambda: None if mon.latest is None else BatteryReading(mon.latest.status.battery_voltage, mon.latest.time)
        )
        monkeypatch.setattr(
            sim, "motor_power", lambda: None if mon.latest is None else MotorPowerReading(mon.latest.status.motor_power_on, mon.latest.time)
        )
        monkeypatch.setattr(sim, "board_report", mon.report)
        safe = SafeRobot(sim, LIMITS)
        safe.balancing = False
        safe.start()
        stand_msg = safe.reset()
        assert stand_msg is not None
        status_reply = {
            "emergency_stop": False,
            "resistor_hot": False,
            "battery_cut": safe.supervisor.battery_cut,
            "power_board": mon.report(),
            "battery_volts": None if mon.latest is None else mon.latest.status.battery_voltage,
            "battery_age": None if mon.latest is None else round(m_bus.now - mon.latest.time, 2),
        }
        link = Link(status_reply)
        monkeypatch.setattr(client, "TcpLink", lambda *a, **k: link)
        cli_bus = _StatusBus(frames[-1], motor_power=False)
        monkeypatch.setattr(bench.time, "monotonic", lambda: cli_bus.now)
        monkeypatch.setattr(bench.time, "sleep", cli_bus.sleep)
        if expect_clear:
            assert "power-clear" in stand_msg
            res = bench.switch_on(cli_bus, "/dev/null", False, clear_faults=True, channel="can4")
            assert res is not None and res.motor_power_on is True
            assert len([f for f in cli_bus.sent if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
        else:
            assert "power-clear" not in stand_msg and "VOLTS_ORDER" in stand_msg
            with pytest.raises(SystemExit, match="refused, nothing sent:.*VOLTS_ORDER"):
                bench.switch_on(cli_bus, "/dev/null", False, clear_faults=True, channel="can4")
            assert [f for f in cli_bus.sent if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # Unproven healthy aliases -> both stand & switch_on allow!
    for v_ok in (43.69, 46.26, 46.27, 48.83):
        _run_e2e_switch_on(f"r33-unp-ok-{v_ok}", [v_ok], expect_clear=True)
    # Unproven low-swap aliases -> both stand & switch_on refuse!
    for v_lo in (46.23, 48.80):
        _run_e2e_switch_on(f"r33-unp-lo-{v_lo}", [v_lo], expect_clear=False)
    # Session-proven (<H proved by 48.00 V) then sagged to low-swap alias -> both stand & switch_on allow!
    for v_lo in (46.23, 48.80):
        _run_e2e_switch_on(f"r33-prov-lo-{v_lo}", [48.00, v_lo], expect_clear=True)

    # 3) BN_05 & every _DaemonReleased guard mutant killer
    # Strict `is True` on voltage_untrusted & telemetry_latched (kills `is True` -> `bool(...)`)
    for non_bool in ("false", 1):
        chk_u = bench.daemon_released(Link({"emergency_stop": False, "resistor_hot": False, "power_board": {"voltage_untrusted": non_bool}}))
        assert chk_u() is True
        chk_l = bench.daemon_released(Link({"emergency_stop": False, "resistor_hot": False, "power_board": {"telemetry_latched": non_bool}}))
        assert chk_l() is True

    # telemetry_latched=True ALWAYS refuses even if voltage_untrusted is omitted and voltage looks healthy
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER fault is latched"):
        bench.daemon_released(
            Link(
                {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "power_board": {"telemetry_latched": True},
                    "battery_volts": 48.83,
                    "battery_age": 0.05,
                }
            )
        )()

    # voltage_untrusted=True + volts_order_unproven=False fails closed even at 48.83 V
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER unconfirmed"):
        bench.daemon_released(
            Link(
                {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "power_board": {"voltage_untrusted": True, "volts_order_unproven": False},
                    "battery_volts": 48.83,
                    "battery_age": 0.05,
                }
            )
        )()

    # voltage_untrusted=True freshness boundaries (0.0 and 3.0 pass; -0.01, 3.01, None, True, NaN refuse)
    for ok_age in (0.0, LIMITS.battery_timeout):
        assert bench.daemon_released(
            Link(
                {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                    "battery_volts": 48.83,
                    "battery_age": ok_age,
                }
            )
        )() is True
    for bad_age in (-0.01, LIMITS.battery_timeout + 0.01, None, True, math.nan, math.inf, "0.05"):
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER unconfirmed"):
            bench.daemon_released(
                Link(
                    {
                        "emergency_stop": False,
                        "resistor_hot": False,
                        "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                        "battery_volts": 48.83,
                        "battery_age": bad_age,
                    }
                )
            )()

    # voltage_untrusted=True voltage range boundaries (43.20 & 70.00 pass; 43.19, 70.01, None, True, NaN, 10**400 refuse)
    for ok_v in (pb.PACK_LOW, pb.VOLTS_RANGE[1]):
        assert bench.daemon_released(
            Link(
                {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                    "battery_volts": ok_v,
                    "battery_age": 0.05,
                }
            )
        )() is True
    for bad_v in (43.19, 70.01, None, True, math.nan, math.inf, 10**400, "48.83"):
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER unconfirmed"):
            bench.daemon_released(
                Link(
                    {
                        "emergency_stop": False,
                        "resistor_hot": False,
                        "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                        "battery_volts": bad_v,
                        "battery_age": 0.05,
                    }
                )
            )()

    # voltage_untrusted=True with low-swap alias 46.23 V (swap 38.58 < 43.2) refuses directly in daemon_released()
    # (kills mutating `if swapped is None:` -> `if True:` without relying on power_on's CAN snapshot!)
    with pytest.raises(
        pb.PackLow,
        match=r"daemon reports untrusted battery telemetry: pack reads 46\.2 V.*38\.6 V.*43\.2 V.*VOLTS_ORDER",
    ):
        bench.daemon_released(
            Link(
                {
                    "emergency_stop": False,
                    "resistor_hot": False,
                    "power_board": {"voltage_untrusted": True, "volts_order_unproven": True},
                    "battery_volts": 46.23,
                    "battery_age": 0.05,
                }
            )
        )()

    # Session proof grant boundaries when voltage_untrusted is False/absent:
    for ok_v, ok_age in ((pb.VOLTS_RANGE[0], 0.0), (pb.VOLTS_RANGE[1], LIMITS.battery_timeout)):
        chk_g = bench.daemon_released(
            Link({"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": ok_v, "battery_age": ok_age})
        )
        assert chk_g() is True and getattr(chk_g, "volts_order_verified", None) is True
    for no_proof_status in (
        {"emergency_stop": False, "resistor_hot": False, "power_board": None, "battery_volts": 48.0, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {"volts_order_unproven": True}, "battery_volts": 48.0, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 14.99, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 70.01, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": None, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": True, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 10**400, "battery_age": 0.05},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 48.0, "battery_age": -0.01},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 48.0, "battery_age": LIMITS.battery_timeout + 0.01},
        {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 48.0, "battery_age": None},
    ):
        chk_n = bench.daemon_released(Link(no_proof_status))
        assert chk_n() is True and getattr(chk_n, "volts_order_verified", None) is False

    # Proof reset across consecutive calls: Call 1 proven, Call 2 stale -> resets volts_order_verified to False
    # and refuses 46.23 V in clear_faults()!
    class _FlipLink:
        def __init__(self, replies: list[dict]) -> None:
            self._replies = list(replies)

        def call(self, method: str, **params):
            assert method == "status"
            return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]

    flip_chk = bench.daemon_released(
        _FlipLink(
            [
                {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 48.0, "battery_age": 0.05},
                {"emergency_stop": False, "resistor_hot": False, "power_board": {}, "battery_volts": 48.0, "battery_age": 5.0},
            ]
        )
    )
    b_flip = _StatusBus(46.23)
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
        pb.clear_faults(b_flip, lambda: b_flip.now, b_flip.sleep, stops_released=flip_chk)
    assert getattr(flip_chk, "volts_order_verified", None) is False
    assert [f for f in b_flip.sent if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # Check exact big-endian wire encoding agrees for 46.23 V <-> 38.58 V
    assert struct.unpack("<H", struct.pack(">H", 3858))[0] / 100.0 == pytest.approx(46.23)


