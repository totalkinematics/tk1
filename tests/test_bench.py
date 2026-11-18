"""Bench tools against a simulated actuator on a simulated bus, and the model fit against known dynamics."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from lowlevel import powerboard
from lowlevel import robstride as rs
from lowlevel.bus import LocalBus
from lowlevel.robot import scan
from sim.actuator import SimActuator
from spec.actuators import ACTUATORS, RS02, RS03
from sysid import bench
from sysid.fit import fit

J, B, TAU_C = 0.021, 0.12, 0.35


class Rig:
    """A free RS03 output with known inertia, damping and friction, stepped at 2 kHz behind a LocalBus."""

    def __init__(self, motor_id: int = bench.FACTORY_ID) -> None:
        self.node = SimActuator(motor_id, RS03)
        self.bus = LocalBus([self.node])
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep_until(self, until: float) -> None:
        dt = 0.0005
        while self.time < until - 1e-9:
            torque = self.node.output_torque(self.time)
            v = self.node.velocity
            friction = TAU_C * np.sign(v) if abs(v) > 1e-3 else float(np.clip(torque, -TAU_C, TAU_C))
            self.node.velocity += (torque - B * v - friction) / J * dt
            self.node.position += self.node.velocity * dt
            self.time += dt


def test_scan_set_id_and_zero() -> None:
    rig = Rig()
    assert scan(rig.bus, sleep=lambda _s: None) == [bench.FACTORY_ID]
    rig.node.position = 0.7
    bench.set_zero(rig.bus, bench.FACTORY_ID)
    zero_writes = [
        f
        for f in rig.bus.sent
        if f.can_id >> 24 == rs.Type.WRITE_PARAM and rs.parse_param(f)[1] == rs.Param.ZERO_STA
    ]
    assert zero_writes and rs.parse_param(zero_writes[0])[2] == 1, (
        "zero must also switch positions to -pi..pi"
    )
    assert rig.bus.sent[-1].can_id >> 24 == rs.Type.SAVE, "and save it, or it is lost at power-off"
    state = rs.parse_feedback(rig.node._feedback(), RS03.can)
    assert state.position == pytest.approx(0.0, abs=1e-3)


def test_profile_caps_torque_at_the_rated_value() -> None:
    rig = Rig(14)
    rows = bench.run_profile(
        rig.bus, 14, RS03, lambda _t: rs.Command(0.0, 0.0, 0.0, 0.0, 999.0), 0.2, rig.now, rig.sleep_until
    )
    assert rows and max(row[1] for row in rows) == pytest.approx(RS03.rated_torque)
    assert rig.node.mode == rs.Mode.RESET, "the actuator must be stopped when the profile ends"


def test_hold_catches_the_bar_when_the_weight_slips_off() -> None:
    rig = Rig(14)
    rows = bench.run_profile(rig.bus, 14, RS03, bench.hold_profile(RS03, 15.0, 1.0), 1.0, rig.now, rig.sleep_until)
    assert max(abs(row[2]) for row in rows) < 15.0 / (0.04 * RS03.can.kp) + 0.05, (
        "an unloaded hold must not run away"
    )


def test_hold_refuses_longer_than_the_overload_curve_allows() -> None:
    with pytest.raises(ValueError, match="stall torque"):
        bench.hold_profile(RS03, 20.0, 600.0)
    with pytest.raises(ValueError):
        bench.hold_profile(RS03, 999.0, 600.0)
    bench.hold_profile(RS03, RS03.stall_torque, 600.0)
    bench.hold_profile(RS03, 20.0, 150.0)


def test_actuator_actions_need_an_id_a_model_and_for_hold_a_torque() -> None:
    parser = bench.build_parser()
    for argv in (
        ["zero"],
        ["step", "--model", "RS02"],
        ["sweep", "--id", "14"],
        ["hold", "--id", "14", "--torque", "6"],
        ["hold", "--id", "14", "--model", "RS02"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))
    bench.check_args(parser, parser.parse_args(["hold", "--id", "14", "--model", "RS02", "--torque", "6"]))
    bench.check_args(parser, parser.parse_args(["scan"]))


def test_servo_id_needs_a_target_id_and_servo_scan_needs_nothing() -> None:
    parser = bench.build_parser()
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["servo-id"]))
    bench.check_args(parser, parser.parse_args(["servo-id", "--to", "3"]))
    bench.check_args(parser, parser.parse_args(["servo-scan"]))


def test_the_c4_stall_torques_in_build_md_match_the_spec() -> None:
    text = (REPO / "docs" / "build.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| C4 "))
    listed = dict(re.findall(r"\b(RS0\d|EL0\d) (\d+(?:\.\d+)?)\b", row))
    assert set(listed) == set(ACTUATORS), f"C4 lists stall torques for {sorted(listed)}, the spec has {sorted(ACTUATORS)}"
    for model, value in listed.items():
        assert float(value) == pytest.approx(ACTUATORS[model].stall_torque), f"C4 gives {model} {value} N·m"


@pytest.mark.cad
@pytest.mark.parametrize("model", ["RS03", "RS02"])
def test_x02_output_screw_holes_run_clear_from_the_flange_to_the_slot_floor(model: str) -> None:
    from cad import bench as x_bench
    from cad.lib import build as b

    actuator, frame = {"RS03": (RS03, x_bench.F_MOUNT), "RS02": (RS02, x_bench.F_RS02_ON_X02)}[model]
    g = actuator.geometry
    underside = float(b.at(frame, (0.0, 0.0, g.output_height))[1])
    assert underside == pytest.approx(RS03.geometry.output_height), (
        f"the {model} output face must meet X02's underside, where X02 sits on the RS03"
    )
    solid = x_bench.lever_adapter().solid
    floor = g.output_height + x_bench.ADAPTER - x_bench.BAR[1]
    clearance = b.SCREWS[g.output_bolts.thread].clearance
    for x, y in g.output_bolts.points():
        start, end = b.at(frame, (x, y, g.output_height + 0.05)), b.at(frame, (x, y, floor - 0.05))
        probe = b.cylinder(start, end, clearance - 0.1)
        left = solid.intersect(probe).Volume()
        assert left < 1e-6, (
            f"the {model} screw hole at ({x:.1f}, {y:.1f}) is undersized or off its circle: {left:.3f} mm3 of X02 in it"
        )
        ring = b.cut(b.cylinder(start, end, clearance + 1.2), [b.cylinder(start, end, clearance + 0.6)])
        filled = solid.intersect(ring).Volume() / ring.Volume()
        assert filled > 0.5, (
            f"the {model} screw hole at ({x:.1f}, {y:.1f}) is oversized or displaced: only {filled:.0%} of X02 "
            "stands just outside its clearance"
        )


def test_step_test_and_fit_recover_the_actuator_model() -> None:
    rig = Rig(14)
    rows = np.array(
        bench.run_profile(rig.bus, 14, RS03, bench.step_profile(RS03), 16.0, rig.now, rig.sleep_until)
    )
    damping_gain = 0.02 * RS03.can.kd
    result = fit(rows[:, 0], rows[:, 4], rows[:, 3])
    assert result.armature == pytest.approx(J, rel=0.15)
    assert result.damping == pytest.approx(B, abs=0.08), (
        f"expected {B} plus none of the commanded {damping_gain} damping"
    )
    assert result.friction_loss == pytest.approx(TAU_C, rel=0.2)


class PowerBoardReports:
    """A bus on which the power board reports every 0.1 s: 48 V, then a brake spike and a burst of current."""

    def __init__(self) -> None:
        self.time = 0.0
        self.reported = -1.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds

    def receive(self) -> list:
        if self.time - self.reported < 0.1:
            return []
        self.reported = self.time
        braking = 1.0 <= self.time < 1.1
        status = powerboard.Status(
            battery_voltage=48.0,
            motor_voltage=53.2 if braking else 47.9,
            current=9.5 if braking else 2.0,
            temperature=31.0,
            motor_power_on=True,
            faults=(),
        )
        return [powerboard.status_frame(status), powerboard.query_status()]


def test_power_log_records_every_report_and_summarises_the_draw(tmp_path) -> None:
    bus = PowerBoardReports()
    samples = bench.log_power(bus, 2.0, bus.now, bus.sleep)
    assert 19 <= len(samples) <= 21
    summary = bench.power_summary(samples)
    assert "motor bus 47.9 to 53.2 V" in summary
    assert "peak 9.5 A" in summary
    assert "Faults: none" in summary
    path = tmp_path / "power.csv"
    bench.write_power_log(samples, path)
    assert path.read_text().splitlines()[0].startswith("time,input_volts,motor_volts,current")
    assert bench.power_summary([]).startswith("no status from the power board")


REPO = Path(__file__).resolve().parent.parent
DOCUMENTED = re.compile(r"sysid\.bench ([a-z][^`|\n(]*)")
PLACEHOLDERS = {"<model>": "RS02"}
"""What a <placeholder> in a documented command stands for while it is parsed. Any other becomes 1."""


def test_every_documented_bench_command_parses() -> None:
    sources = [REPO / "sysid" / "bench.py", REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]
    commands = sorted({m.group(1).strip() for p in sources for m in DOCUMENTED.finditer(p.read_text())})
    assert any(c.startswith("power-setup") for c in commands), "the extractor found no power-setup command"
    parser = bench.build_parser()
    broken = []
    for command in commands:
        filled = re.sub(r"<[^>]+>", lambda m: PLACEHOLDERS.get(m.group(0), "1"), command)
        try:
            bench.check_args(parser, parser.parse_args(shlex.split(filled)))
        except SystemExit:
            broken.append(command)
    assert not broken, (
        f"these sysid.bench commands in the docs no longer parse: {broken}. A builder would copy them as written: "
        "fix the docs, or the parser if the docs are right."
    )
