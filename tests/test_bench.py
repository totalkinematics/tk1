"""Bench tools against a simulated actuator on a simulated bus, and the model fit against known dynamics."""

from __future__ import annotations

import json
import math
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from lowlevel import powerboard
from lowlevel import robstride as rs
from lowlevel.bus import Frame, LocalBus
from lowlevel.robot import scan
from sim.actuator import SimActuator
from spec.actuators import ACTUATORS, RS00, RS02, RS03
from sysid import bench
from sysid import fit as fitting
from sysid.fit import Fit, fit, verdict

J, B, TAU_C = 0.021, 0.12, 0.35


class Rig:
    """A free output with known inertia, damping and friction, stepped at 2 kHz behind a LocalBus. An RS03 unless told
    otherwise. `ripple` adds a torque the three-term model has no term for, N·m, turning with the output."""

    def __init__(
        self,
        motor_id: int = bench.FACTORY_ID,
        actuator=RS03,
        inertia: float = J,
        damping: float = B,
        friction: float = TAU_C,
        ripple: float = 0.0,
    ) -> None:
        self.node = SimActuator(motor_id, actuator)
        self.bus = LocalBus([self.node])
        self.time = 0.0
        self.inertia, self.damping, self.friction, self.ripple = inertia, damping, friction, ripple

    def now(self) -> float:
        return self.time

    def advance(self, seconds: float) -> None:
        self.sleep_until(self.time + seconds)

    def sleep_until(self, until: float) -> None:
        dt = 0.0005
        while self.time < until - 1e-9:
            torque = self.node.output_torque(self.time) + self.ripple * np.sin(14.0 * self.node.position)
            v = self.node.velocity
            stuck = float(np.clip(torque, -self.friction, self.friction))
            friction = self.friction * np.sign(v) if abs(v) > 1e-3 else stuck
            self.node.velocity += (torque - self.damping * v - friction) / self.inertia * dt
            self.node.position += self.node.velocity * dt
            self.time += dt


def test_scan_set_id_and_zero() -> None:
    rig = Rig()
    assert scan(rig.bus, sleep=lambda _s: None) == [bench.FACTORY_ID]
    rig.node.position = 0.7
    before, after = bench.set_zero(rig.bus, bench.FACTORY_ID, rig.now, rig.advance)
    assert before == pytest.approx(0.7) and after == pytest.approx(0.0), "the angle read before, and read back after"
    zero_writes = [
        f
        for f in rig.bus.sent
        if f.can_id >> 24 == rs.Type.WRITE_PARAM and rs.parse_param(f)[1] == rs.Param.ZERO_STA
    ]
    assert zero_writes and rs.parse_param(zero_writes[0])[2] == 1, (
        "zero must also switch positions to -pi..pi"
    )
    kinds = [f.can_id >> 24 for f in rig.bus.sent]
    assert rs.Type.SAVE in kinds, "and save it, or it is lost at power-off"
    assert kinds[kinds.index(rs.Type.SAVE) + 1 :] == [rs.Type.READ_PARAM, rs.Type.READ_PARAM], "then read both back"
    state = rs.parse_feedback(rig.node._feedback(), RS03.can)
    assert state.position == pytest.approx(0.0, abs=1e-3)


class Timed(LocalBus):
    """A LocalBus that notes the clock at each frame sent."""

    def __init__(self, nodes, now) -> None:
        super().__init__(nodes)
        self.now, self.times = now, []

    def send(self, frame) -> None:
        self.times.append((self.now(), frame.can_id >> 24))
        super().send(frame)


def test_zero_refuses_a_silent_actuator_and_writes_nothing() -> None:
    """Review 2026-12-01, TKC-2: zero sent four frames blind and printed success with nobody answering."""
    rig = Rig(14)
    rig.node.position = 0.7
    with pytest.raises(bench.ZeroFailed, match="did not answer, nothing zeroed"):
        bench.set_zero(rig.bus, 15, rig.now, rig.advance)
    assert [f.can_id >> 24 for f in rig.bus.sent] == [rs.Type.STOP], "only the STOP it waited on"
    rig.bus.connected = False
    with pytest.raises(bench.ZeroFailed, match="did not answer"):
        bench.set_zero(rig.bus, 14, rig.now, rig.advance)
    assert rig.node.zero_offset == 0.0 and rig.node.zero_sta == 0


@pytest.mark.parametrize("dropped", [rs.Type.SET_ZERO, rs.Type.WRITE_PARAM])
def test_zero_fails_unless_the_angle_and_zero_sta_read_back(dropped) -> None:
    """A SET_ZERO or a zero_sta write the actuator never took is reported as a failure, with the angle before."""
    rig = Rig(14)
    rig.node.position = 0.7
    handle = rig.node.handle
    rig.node.handle = lambda frame: [] if frame.can_id >> 24 == dropped else handle(frame)
    with pytest.raises(bench.ZeroFailed, match=r"read \+0\.7000 rad before"):
        bench.set_zero(rig.bus, 14, rig.now, rig.advance)


def test_zero_saves_the_factory_watchdog_not_a_bench_profiles() -> None:
    """Review 2026-12-01, TKC-7: SAVE stores the settings block, so a zero after step or sweep kept their 0.1 s
    watchdog through power cycles on some units and not others."""
    rig = Rig(14)
    rig.bus.send(rs.write_param(bench.HOST_CAN_ID, 14, rs.Param.CAN_TIMEOUT, rs.can_timeout_ticks(0.1)))
    bench.set_zero(rig.bus, 14, rig.now, rig.advance)
    writes = [rs.parse_param(f)[1:] for f in rig.bus.sent if f.can_id >> 24 == rs.Type.WRITE_PARAM]
    kinds = [f.can_id >> 24 for f in rig.bus.sent]
    assert writes[-1] == (rs.Param.CAN_TIMEOUT, 0) and rig.node.can_timeout == 0.0
    assert kinds.index(rs.Type.SAVE) > max(i for i, k in enumerate(kinds) if k == rs.Type.WRITE_PARAM)


def test_zero_spaces_its_frames_and_takes_a_joint_code() -> None:
    rig = Rig(14)
    rig.bus = Timed([rig.node], rig.now)
    bench.set_zero(rig.bus, 14, rig.now, rig.advance)
    times = [t for t, kind in rig.bus.times if kind in (rs.Type.SET_ZERO, rs.Type.SAVE)]
    assert times[1] - times[0] >= bench.ZERO_GAP, "SAVE writes flash: not back to back"
    parser = bench.build_parser()
    bench.check_args(parser, parser.parse_args(["zero", "--channel", "can3", "--joint", "LA1"]))
    bench.check_args(parser, parser.parse_args(["zero", "--id", "14"]))
    for argv in (["zero"], ["zero", "--joint", "LA1", "--id", "99"]):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))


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


def test_hold_lays_the_weights_down_instead_of_dropping_them() -> None:
    """R3-AC-5: the feed-forward ramps in and out inside the run, so the closing stop finds no torque to drop."""
    profile = bench.hold_profile(RS03, RS03.stall_torque, 600.0)
    assert profile(0.0).torque == 0.0 and profile(600.0).torque == 0.0
    assert profile(1.0).torque == pytest.approx(RS03.stall_torque / 2.0)
    assert profile(300.0).torque == profile(bench.HOLD_RAMP).torque == RS03.stall_torque
    last_second = [profile(599.0 + i / 10.0).torque for i in range(11)]
    assert last_second == sorted(last_second, reverse=True) and last_second[0] <= RS03.stall_torque / 2.0
    short = bench.hold_profile(RS03, 15.0, 1.0)
    assert short(0.5).torque == 15.0 and short(1.0).torque == 0.0


def test_hold_reports_whether_the_temperature_has_settled() -> None:
    """R3-AC-6: ten minutes is about half way to the plate's final temperature, so `hold` prints the slope."""
    rising = [(float(t), 0.0, 0.0, 0.0, 0.0, 40.0 + t / 60.0) for t in range(0, 601)]
    assert bench.temperature_slope(rising) == pytest.approx(1.0)
    flat = [(float(t), 0.0, 0.0, 0.0, 0.0, 71.0) for t in range(0, 601)]
    assert bench.temperature_slope(flat) == pytest.approx(0.0)
    assert bench.temperature_slope(rising[:60]) is None, "a run shorter than the window has no slope"


def test_a_hold_is_settled_only_if_where_it_is_heading_is_under_the_limit() -> None:
    """R4-AC-10: a slope under 0.5 C a minute alone called a hold settled at 104 C with 7.5 C still to come."""
    from lowlevel.safety import LIMITS

    assert LIMITS.temperature_trip == 110.0 and bench.THERMAL_MINUTES == 15.0
    assert bench.settle_verdict(104.0, 0.45).startswith("still rising: heading for 111 C")
    assert bench.settle_verdict(104.0, 0.3).startswith("settled: heading for 108 C")
    assert bench.settle_verdict(71.0, 0.0).startswith("settled") and bench.settle_verdict(90.0, -0.4).startswith("settled")
    assert bench.settle_verdict(60.0, 1.0).startswith("settled"), "rising fast but heading for 75 C: it can be judged"
    assert bench.settle_verdict(112.0, 0.0).startswith("FAIL")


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
        ["sweep", "--id", "14", "--model", "RS03"],
        ["hold", "--id", "14", "--torque", "6"],
        ["hold", "--id", "14", "--model", "RS03"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))
    bench.check_args(parser, parser.parse_args(["hold", "--id", "31", "--model", "RS02", "--torque", "6"]))
    bench.check_args(parser, parser.parse_args(["scan"]))


@pytest.mark.parametrize("model", ["RS03", "RS02", "RS06", "RS00", "EL05"])
def test_the_bench_commands_run_what_the_profile_tests_run(model: str) -> None:
    """R4-AC-2, R4-AC-5: the tests call run_profile with about_start and the stops directly, so the command lines C4
    to C4b type must choose the same. Taking about_start or the clamped stop out of the command line once left every
    other test passing."""
    parser = bench.build_parser()
    actuator = bench.ACTUATORS[model]

    def chosen(*argv: str) -> bench.BenchRun:
        args = parser.parse_args(list(argv))
        bench.check_args(parser, args)
        return bench.bench_run(args, actuator)

    joint_id = {"RS03": "14", "RS02": "31", "RS06": "15", "RS00": "34", "EL05": "33"}[model]
    ids = ("--id", joint_id, "--model", model)
    free = chosen("sweep", *ids, "--free-output", "--seconds", "20")
    assert free.about_start and free.torque_stop == pytest.approx(bench.free_sweep_stop(actuator))
    loaded = chosen("sweep", *ids, "--loaded", "--seconds", "600")
    assert loaded.about_start and loaded.torque_stop == pytest.approx(actuator.rated_torque)
    torque = actuator.stall_torque
    asked = min(torque, actuator.rated_torque)
    clamped = chosen("hold", *ids, "--torque", f"{torque}", "--seconds", "60", "--clamped")
    assert not clamped.about_start and clamped.asked == pytest.approx(asked)
    assert clamped.torque_stop == pytest.approx(bench.CLAMPED_STOP * asked) and clamped.profile(30.0).kp == 0.0
    plain = chosen("hold", *ids, "--torque", f"{torque}", "--seconds", "60")
    assert plain.torque_stop == pytest.approx(bench.free_sweep_stop(actuator)), "a hold with the weights hung stops too"
    assert plain.profile(30.0).kp > 0.0 and plain.asked == pytest.approx(asked) and plain.start_within is not None
    step = chosen("step", *ids)
    assert step.torque_stop is None and not step.about_start and step.asked is None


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
    floor = g.output_height + x_bench.OUTPUT_FLOOR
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


def _probe_volume(solid, xz, y0: float, y1: float, diameter: float) -> float:
    from cad.lib import build as b

    return sum(solid.intersect(b.cylinder((x, y0, z), (x, y1, z), diameter)).Volume() for x, z in xz)


@pytest.mark.cad
@pytest.mark.parametrize("model", ["RS02", "RS06", "RS00"])
def test_an_adapter_ring_holds_its_actuator_on_x01s_rs03_holes(model: str) -> None:
    from cad import bench as x
    from cad.lib import build as b

    adapter = x.ADAPTERS[model]
    g = adapter.actuator.geometry
    ring, plate = x.adapter_ring(model).solid, x.mount_plate().solid
    rs03 = x._xz(x.F_MOUNT, RS03.geometry.body_bolts)
    tap = b.SCREWS["M4"].tap_drill
    assert _probe_volume(ring, rs03, -x.RING - 0.5, x.PLATE + 0.5, tap - 0.2) < 1e-6
    assert _probe_volume(plate, rs03, -x.RING - 0.5, x.PLATE + 0.5, tap - 0.2) < 1e-6
    countersink = b.VENDOR_CONES[x.RING_CONE].major
    body = x._xz(adapter.frame, g.body_bolts)
    assert x._web(body, countersink, rs03, tap) >= 1.5, "a countersink runs into the ring's M4 threads"
    assert g.body_bolts.pcd / 2 - countersink / 2 - adapter.bore / 2 >= 1.5, "the bore runs into the countersinks"
    assert (adapter.bore - adapter.output_od) / 2 >= 0.9, "the part on the output must spin clear of the ring"


@pytest.mark.cad
@pytest.mark.parametrize("model", ["RS06", "RS02"])
def test_a_spacer_brings_its_output_to_x02s_rs02_holes(model: str) -> None:
    from cad import bench as x
    from cad.lib import build as b

    adapter = x.ADAPTERS[model]
    out = x._xz(adapter.frame, adapter.actuator.geometry.output_bolts)
    assert np.allclose(sorted(map(tuple, out)), sorted(map(tuple, x.RS02_ON_X02)), atol=1e-6)
    spacer = x.output_spacer(model).solid
    box = spacer.BoundingBox()
    assert box.ymin == pytest.approx(adapter.output_face) and box.ymax == pytest.approx(x.X02_PLANE)
    clearance = b.SCREWS["M4"].clearance - 0.1
    floor = x.X02_PLANE + x.OUTPUT_FLOOR
    assert _probe_volume(spacer, out, adapter.output_face + 0.05, x.X02_PLANE - 0.05, clearance) < 1e-6
    assert _probe_volume(x.lever_adapter().solid, out, x.X02_PLANE + 0.05, floor - 0.05, clearance) < 1e-6


@pytest.mark.cad
def test_the_rs00_converter_takes_x02_on_the_rs02_pattern() -> None:
    from cad import bench as x
    from cad.lib import build as b

    adapter = x.ADAPTERS["RS00"]
    converter = x.output_converter().solid
    box = converter.BoundingBox()
    assert box.ymin == pytest.approx(adapter.output_face) and box.ymax == pytest.approx(x.X02_PLANE)
    rs00 = x._xz(adapter.frame, RS00.geometry.output_bolts)
    m3, tap = b.SCREWS["M3"], b.SCREWS["M4"].tap_drill
    assert _probe_volume(converter, rs00, adapter.output_face + 0.05, x.X02_PLANE - 0.05, m3.clearance - 0.1) < 1e-6
    top = x.X02_PLANE
    assert _probe_volume(converter, x.RS02_ON_X02, top - x.CONVERTER_TAP + 0.05, top - 0.05, tap - 0.1) < 1e-6
    assert x._web(rs00, m3.head, x.RS02_ON_X02, tap) >= 1.5, "a counterbore runs into a thread"
    floor = top + x.OUTPUT_FLOOR
    clearance = b.SCREWS["M4"].clearance - 0.1
    assert _probe_volume(x.lever_adapter().solid, x.RS02_ON_X02, top + 0.05, floor - 0.05, clearance) < 1e-6


@pytest.mark.cad
def test_x02_full_3d_brep_assembly_clearance_across_all_four_actuators() -> None:
    """NEON-R15-1: exhaustive 3D B-Rep interference check verifying X02 + installed output screw shanks/heads/washers
    + vertical installation/driver corridor + seated 25.4 x 6.35 mm bar + M5 x 5.8 mm brass inserts + M5x12 clamp
    screws on DIN 125 washers across ALL 4 adapted bench actuators (RS03, RS02+X11, RS06+X10, RS00+X12) with
    0.000 mm3 overlap."""
    from cad import bench as x
    from cad.lib import build as b
    from spec.actuators import RS06

    x02 = x.lever_adapter().solid
    assert len(x02.Solids()) == 1 and x02.isValid()
    y_under = x.X02_PLANE
    y_output_seat = y_under + x.OUTPUT_FLOOR
    y_bar_seat = y_under + x.BAR_SEAT
    y_top = y_under + x.ADAPTER

    # Seated 1 x 1/4 in. (25.4 x 6.35 mm) lever bar resting on X02's raised clamp pedestals.
    bar_solid = b.box(
        (-250.0, y_bar_seat, x.AXIS_Z - x.BAR_WIDTH / 2.0),
        (250.0, y_bar_seat + x.BAR_THICKNESS, x.AXIS_Z + x.BAR_WIDTH / 2.0),
    )
    bar_drilled = b.cut(
        bar_solid,
        [
            b.cylinder((px, y_bar_seat - 0.5, x.AXIS_Z), (px, y_bar_seat + x.BAR_THICKNESS + 0.5, x.AXIS_Z), 5.5)
            for px in (-24.0, 24.0)
        ],
    )
    assert x02.intersect(bar_drilled).Volume() < 1e-6, "seated 25.4 x 6.35 mm flat bar clashes with X02"

    # Fastener specs per adapted actuator stack.
    specs = {f.use: f.spec for f in x.build().fasteners}
    stacks = [
        ("RS03", x._xz(x.F_MOUNT, RS03.geometry.output_bolts), specs["X02 to the RS03 output"]),
        ("RS02+X11", x.RS02_ON_X02, specs["X02 through X11 to the RS02 output"]),
        ("RS06+X10", x.RS02_ON_X02, specs["X02 through X10 to the RS06 output"]),
        ("RS00+X12", x.RS02_ON_X02, specs["X02 to X12"]),
    ]
    m4_head_d = 7.0
    m4_head_h = b.SCREWS["M4"].head_height  # 4.0 mm
    m4_wash_d = b.WASHER_OD["M4"]  # 9.0 mm
    m4_wash_t = b.WASHER_THICKNESS["M4"]  # 0.8 mm
    for label, pts, spec in stacks:
        assert spec.washers == 1, f"{label}: printed X02 output screw must sit on a DIN 125 washer ({spec})"
        wash_h = m4_wash_t
        for px, pz in pts:
            shank = b.cylinder((px, y_under + 0.02, pz), (px, y_output_seat - 0.02, pz), 4.0)
            assert x02.intersect(shank).Volume() < 1e-6, f"{label} shank at ({px:.2f}, {pz:.2f}) clashes with X02"
            washer = b.cylinder((px, y_output_seat + 0.01, pz), (px, y_output_seat + wash_h, pz), m4_wash_d)
            assert x02.intersect(washer).Volume() < 1e-6, f"{label} washer at ({px:.2f}, {pz:.2f}) clashes with X02"
            assert bar_drilled.intersect(washer).Volume() < 1e-6, (
                f"{label} washer at ({px:.2f}, {pz:.2f}) clashes with bar"
            )
            head = b.cylinder(
                (px, y_output_seat + wash_h + 0.01, pz), (px, y_output_seat + wash_h + m4_head_h, pz), m4_head_d
            )
            assert x02.intersect(head).Volume() < 1e-6, f"{label} M4 head at ({px:.2f}, {pz:.2f}) clashes with X02"
            assert bar_drilled.intersect(head).Volume() < 1e-6, (
                f"{label} M4 head at ({px:.2f}, {pz:.2f}) clashes with seated bar"
            )
            # Straight-up insertion/driver corridor from y_output_seat past y_top (zero blind caps, full radial washer margin).
            corridor_d = m4_wash_d + 0.6
            corridor = b.cylinder((px, y_output_seat + 0.02, pz), (px, y_top + 10.0, pz), corridor_d)
            assert x02.intersect(corridor).Volume() < 1e-6, (
                f"{label} vertical bolt/washer access corridor at ({px:.2f}, {pz:.2f}) blocked by X02"
            )
        # Positive nominal (>= 0.70 mm) and worst-case (>= 0.50 mm under +0.10 washer tol & -PRINT_TOL) bar-to-head gap.
        nom_gap = y_bar_seat - (y_output_seat + wash_h + m4_head_h)
        worst_gap = nom_gap - b.WASHER_TOL["M4"] - x.PRINT_TOL
        assert nom_gap >= 0.70 and worst_gap >= 0.50, (label, nom_gap, worst_gap)

    # Verify M5 brass inserts sit cleanly in 7.0 mm blind pockets with >= 3.0 mm radial wall & >= 4.0 mm solid floor,
    # and M5x12 clamp screws on DIN 125 M5 washers achieve >= 4.0 mm safe engagement inside the 5.8 mm inserts.
    clamp_spec = specs["flat bar to X02"]
    m5_len = int(clamp_spec.length)
    m5_wash_t = b.WASHER_THICKNESS["M5"] if clamp_spec.washers else 0.0
    reach = m5_len - x.BAR_THICKNESS - m5_wash_t
    assert 4.0 <= reach <= x.INSERT_LENGTH - 0.5, (clamp_spec, reach)
    assert x.BAR_SEAT - x.INSERT_POCKET >= 4.0, "solid PA6-CF underside under blind M5 insert pocket must be >= 4.0 mm"
    for px in (-24.0, 24.0):
        insert = b.cylinder((px, y_bar_seat - x.INSERT_LENGTH, x.AXIS_Z), (px, y_bar_seat - 0.02, x.AXIS_Z), x.INSERT_HOLE - 0.05)
        assert x02.intersect(insert).Volume() < 1e-6, f"M5 insert at x={px} blocked"
        # At least 3.0 mm radial solid PA6-CF wall all around the Ø6.4 mm insert hole.
        wall_ring = b.cut(
            b.cylinder((px, y_bar_seat - x.INSERT_LENGTH, x.AXIS_Z), (px, y_bar_seat - 0.1, x.AXIS_Z), x.INSERT_HOLE + 6.0),
            [b.cylinder((px, y_bar_seat - x.INSERT_LENGTH - 0.1, x.AXIS_Z), (px, y_bar_seat, x.AXIS_Z), x.INSERT_HOLE + 0.1)],
        )
        assert x02.intersect(wall_ring).Volume() / wall_ring.Volume() > 0.99, f"M5 insert radial wall < 3.0 mm at x={px}"
        # Solid PA6-CF floor underneath the 7.0 mm blind pocket down to y_under.
        under_plug = b.cylinder((px, y_under + 0.1, x.AXIS_Z), (px, y_bar_seat - x.INSERT_POCKET - 0.1, x.AXIS_Z), x.INSERT_HOLE)
        assert x02.intersect(under_plug).Volume() / under_plug.Volume() > 0.99, f"blind pocket broke underside at x={px}"
        # Installed M5x12 clamp screw shank + washer + head have 0.000 mm3 overlap with X02 and bar.
        m5_shank = b.cylinder((px, y_bar_seat - reach, x.AXIS_Z), (px, y_bar_seat + x.BAR_THICKNESS + m5_wash_t, x.AXIS_Z), 5.0)
        assert bar_drilled.intersect(m5_shank).Volume() < 1e-6
        assert x02.intersect(m5_shank).Volume() < 1e-6
        m5_head = b.cylinder(
            (px, y_bar_seat + x.BAR_THICKNESS + m5_wash_t + 0.01, x.AXIS_Z),
            (px, y_bar_seat + x.BAR_THICKNESS + m5_wash_t + b.SCREWS["M5"].head_height, x.AXIS_Z),
            8.5,
        )
        assert x02.intersect(m5_head).Volume() < 1e-6 and bar_drilled.intersect(m5_head).Volume() < 1e-6
    assert RS06.model == "RS06"


@pytest.mark.cad
def test_the_mains_cover_slides_over_the_supply_and_holds_the_inlet() -> None:
    from cad import bench as x
    from cad.lib import build as b

    cover = x.mains_cover().solid
    _length, width, height = x.PSU
    assert cover.intersect(b.box((0.0, -width / 2, 0.0), (x.COVER_OVERLAP + 5.0, width / 2, height))).Volume() < 1e-6
    assert x.COVER_OVERLAP < x.PSU_VENTS_X, "the cover must leave the supply's vents open"
    wall = -x.COVER_REACH - x.COVER_WALL
    opening = b.box((wall - 1.0, x.INLET_Y - 20.0, x.INLET_Z - 11.0), (wall + x.COVER_WALL + 1.0, x.INLET_Y + 20.0, x.INLET_Z + 11.0))
    assert cover.intersect(opening).Volume() < 1e-6, "the C14 cutout must be open"
    assert cover.BoundingBox().zmax >= x.INLET_Z + 15.25 and cover.BoundingBox().zmin <= x.INLET_Z - 15.25
    assert cover.BoundingBox().ymin <= x.INLET_Y - 32.5, "the DD11's 65 x 30.5 mm flange must sit on the end wall"
    clearance = b.SCREWS["M4"].clearance - 0.2
    for side in (-1.0, 1.0):
        for z in (10.0, 13.0, 28.0, 31.0):
            y = side * (width / 2 + x.COVER_GAP + x.COVER_WALL / 2)
            probe = b.cylinder((x.PSU_SIDE_HOLES_X, y - 2.0, z), (x.PSU_SIDE_HOLES_X, y + 2.0, z), clearance)
            assert cover.intersect(probe).Volume() < 1e-6, f"side screw at z {z} blocked"


def test_step_test_and_fit_recover_the_actuator_model() -> None:
    rig = Rig(14)
    rows = np.array(
        bench.run_profile(rig.bus, 14, RS03, bench.step_profile(RS03), 16.0, rig.now, rig.sleep_until)
    )
    damping_gain = bench.step_damping(RS03)
    result = fit(rows[:, 0], rows[:, 4], rows[:, 3])
    assert result.armature == pytest.approx(J, rel=0.08)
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
PLACEHOLDERS = {"<model>": "RS02", "<code>": "LA1", "<ID>": "31"}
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


def test_read_param_returns_the_actuators_reply_and_none_for_silence() -> None:
    rig = Rig(14)
    rig.bus.send(rs.write_param(bench.HOST_CAN_ID, 14, rs.Param.CAN_TIMEOUT, 2000))
    advance = lambda s: rig.sleep_until(rig.time + s)  # noqa: E731
    assert bench.read_parameter(rig.bus, 14, rs.Param.CAN_TIMEOUT, rig.now, advance) == 2000
    assert bench.read_parameter(rig.bus, 15, rs.Param.CAN_TIMEOUT, rig.now, advance) is None


class FailsReads:
    """An actuator that answers every parameter read with the failure flag (manual 4.1.6)."""

    def handle(self, frame):
        kind, _, destination = rs.split_identifier(frame.can_id)
        if kind != rs.Type.READ_PARAM or destination != 14:
            return []
        return [Frame((rs.Type.READ_PARAM << 24) | (0x01 << 16) | (14 << 8) | bench.HOST_CAN_ID, frame.data)]


def test_read_param_says_when_the_actuator_answers_that_the_read_failed() -> None:
    """Review 2026-12-01, TKC-9: read-param printed a failed read of VBUS as a number."""
    rig = Rig(14)
    rig.bus.nodes = [FailsReads()]
    with pytest.raises(rs.ReadFailed, match="read of parameter 0x701c failed"):
        bench.read_parameter(rig.bus, 14, rs.Param.VBUS, rig.now, rig.advance)


class ReportsVersion:
    """Actuator 14 answering the manuals' version number read frame as they give it: a type 2 frame whose bytes are
    0x00, 0xC4, 0x56, then the version high to low. Every other frame gets nothing."""

    def handle(self, frame):
        if frame.can_id != (rs.Type.STOP << 24) | (bench.HOST_CAN_ID << 8) | 14 or frame.data[:2] != b"\x00\xc4":
            return []
        return [Frame((rs.Type.FEEDBACK << 24) | (14 << 8) | bench.HOST_CAN_ID, bytes.fromhex("00c4560002032000"))]


def test_version_reads_what_the_actuator_reports() -> None:
    """Review 2026-12-01, TKP-3: C3 read the version with OTA.py, which only flashes."""
    rig = Rig(14)
    rig.bus.nodes.append(ReportsVersion())
    assert bench.read_version(rig.bus, 14, rig.now, rig.advance) == bytes([0, 2, 3, 32])
    assert bench.read_version(rig.bus, 15, rig.now, rig.advance) is None, "silence, not a version"
    assert rs.parse_version(rig.node._feedback()) is None, "an ordinary feedback frame is not a version"
    parser = bench.build_parser()
    bench.check_args(parser, parser.parse_args(["version", "--channel", "can0", "--id", "14"]))
    bench.check_args(parser, parser.parse_args(["version", "--joint", "LA1"]))
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["version"]))
    assert "version" in bench.CLAIMS, "its request is a STOP: never beside a running daemon"


class BridgePort:
    """A serial port as pyserial gives it, on a fake clock: the bridge's packets arrive whole at their times, and a
    read blocks until it has the bytes asked for or its timeout has passed."""

    def __init__(self, arrivals: list[tuple[float, bytes]], timeout: float = bench.IMU_READ_TIMEOUT) -> None:
        self.arrivals, self.timeout = list(arrivals), timeout
        self.time = 0.0
        self._waiting = b""

    def now(self) -> float:
        return self.time

    def _take_arrived(self) -> None:
        while self.arrivals and self.arrivals[0][0] <= self.time + 1e-12:
            self._waiting += self.arrivals.pop(0)[1]

    @property
    def in_waiting(self) -> int:
        self._take_arrived()
        return len(self._waiting)

    def read(self, size: int) -> bytes:
        deadline = self.time + self.timeout
        self._take_arrived()
        while len(self._waiting) < size and self.arrivals and self.arrivals[0][0] <= deadline:
            self.time = self.arrivals[0][0]
            self._take_arrived()
        if len(self._waiting) < size:
            self.time = deadline
        data, self._waiting = self._waiting[:size], self._waiting[size:]
        return data


def bridge_packets(count: int, skip: tuple[int, ...] = (), hole: tuple[int, float] | None = None):
    """Packets every 5 ms. `skip` packets never arrive; from packet `hole[0]` on, everything is `hole[1]` s late."""
    from lowlevel import imu as link

    packet = lambda s: link.encode(link.Packet(s % 256, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))  # noqa: E731
    late = lambda s: hole[1] if hole and s >= hole[0] else 0.0  # noqa: E731
    return [(0.005 * (s + 1) + late(s), packet(s)) for s in range(count) if s not in skip]


def stalled(seconds: float, stalls: list[tuple[float, float]]):
    """Packets every 5 ms with no sequence lost, but nothing is delivered during each (start, length) stall: the
    backlog arrives at once when it ends. What a BNO085 on I2C does when the bus hiccups, or USB behind a busy hub."""
    out = []
    for at, data in bridge_packets(round(seconds / 0.005)):
        held = [start + length for start, length in stalls if start <= at < start + length]
        out.append((held[0] if held else at, data))
    return out


def test_imu_log_stamps_each_packet_so_a_perfect_bridge_passes_c3b() -> None:
    """R3-SN-2: read(256) with a 20 ms timeout stamped four packets at once and reported a 22 ms longest gap."""
    port = BridgePort(bridge_packets(4000))
    samples, dropped, arrivals = bench.log_imu(port, 20.0, port.now)
    summary = bench.imu_summary(samples, dropped, arrivals)
    assert len(samples) >= 3990 and dropped == 0
    gaps = np.diff([t for t, _ in samples])
    assert gaps.max() < 0.007 and gaps.min() > 0.003, (gaps.min(), gaps.max())
    assert summary.startswith("PASS: ") and bench.imu_passes(samples, dropped, arrivals)
    assert "longest arrival gap 5 ms" in summary and "100.00% of arrival gaps under 8 ms" in summary, summary
    assert "0 lost by sequence" in summary and " 200 per second" in summary and " 0 bursts" in summary, summary

    old = BridgePort(bridge_packets(4000), timeout=0.02)  # the old way of reading, on the same bridge
    stamps = []
    parser = __import__("lowlevel.imu", fromlist=["Parser"]).Parser()
    while old.time < 20.0:
        data = old.read(256)
        stamps += [old.time] * len(parser.feed(data))
    assert np.diff(stamps).max() >= 0.020, "block reads fail C3b's 20 ms line on a perfect bridge"


@pytest.mark.parametrize(
    ("stalls", "longest"),
    [([(5.0, 0.018)], 18), ([(5.0, 0.045)], 45), ([(second + 0.5, 0.030) for second in range(10)], 30)],
    ids=["one 18 ms stall", "one 45 ms stall", "a 30 ms stall every second"],
)
def test_imu_log_fails_a_stall_whose_backlog_arrives_at_once(stalls, longest) -> None:
    """R4-SN-4: every packet of a read was stamped a period before the next, so these three logged 'longest gap 5 to
    10 ms', at least 99.97% under 8 ms, nothing lost, and passed C3b. The loop had no fresh sample for the stall."""
    port = BridgePort(stalled(10.0, stalls))
    samples, dropped, arrivals = bench.log_imu(port, 10.0, port.now)
    summary = bench.imu_summary(samples, dropped, arrivals)
    assert "0 lost by sequence" in summary and " 200 per second" in summary and dropped == 0, summary
    stamped = np.diff([t for t, _ in samples])
    assert stamped.max() < 0.011, "the per-packet stamps, kept for the packets' ages, still cannot see it"
    measured, usual, bursts = bench.arrival_stats(arrivals)
    assert measured * 1000 == pytest.approx(longest, abs=5.5), "the stall, to within a packet period"
    assert bursts == len(stalls), "each backlog came in one read"
    assert f"{bursts} bursts" in summary and summary.startswith("FAIL: "), summary
    assert not bench.imu_passes(samples, dropped, arrivals)


def test_imu_log_shows_a_stall_and_a_lost_packet() -> None:
    port = BridgePort(bridge_packets(400, hole=(200, 0.015)))
    summary = bench.imu_summary(*bench.log_imu(port, 2.0, port.now))
    assert "longest arrival gap 20 ms" in summary and "0 lost by sequence" in summary, summary
    assert summary.startswith("FAIL: "), "20 ms is not under 20 ms"
    port = BridgePort(bridge_packets(400, skip=(100,)))
    summary = bench.imu_summary(*bench.log_imu(port, 2.0, port.now))
    assert "1 lost by sequence" in summary and "longest arrival gap 10 ms" in summary, summary
    assert "99.75% of arrival gaps under 8 ms" in summary and summary.startswith("FAIL: "), summary


def test_packets_that_arrive_in_one_read_get_times_in_order() -> None:
    from lowlevel import imu as link

    packets = [link.Packet(s, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for s in range(3)]
    times = [t for t, _ in bench.stamp_packets(packets, 1.000, 0.985)]
    assert times == pytest.approx([0.990, 0.995, 1.000])
    crowded = [t for t, _ in bench.stamp_packets(packets, 1.000, 0.996)]
    assert 0.996 < crowded[0] < crowded[1] < crowded[2] == 1.000, "never at or before the packet before the read"


def test_imu_log_writes_its_log_and_the_c3b_line_reads_numbers_the_summary_prints(tmp_path) -> None:
    import csv

    port = BridgePort(stalled(0.4, [(0.2, 0.02)]))
    samples, dropped, arrivals = bench.log_imu(port, 0.4, port.now)
    path = tmp_path / "imu.csv"
    bench.write_imu_log(samples, path, arrivals)
    assert path.read_text().splitlines()[0].startswith("time,arrived,sequence,estop")
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    together = [row for row in rows if row["arrived"] == "0.2200"]
    assert len(together) >= 4 and len({row["time"] for row in together}) == len(together), (
        "the backlog's packets keep their own stamps and share the arrival of the read that brought them"
    )
    assert bench.imu_summary([], 0, []).startswith("no packets")
    assert bench.IMU_READ_TIMEOUT < bench.IMU_PERIOD / 2
    row = next(line for line in (REPO / "docs" / "build.md").read_text().splitlines() if line.startswith("| C3b "))
    summary = bench.imu_summary(samples, dropped, arrivals)
    low, high = bench.IMU_RATE
    for phrase in (
        f"{low:.0f} to {high:.0f} packets per second",
        "no CRC failures",
        "none lost by sequence",
        f"longest arrival gap under {bench.IMU_GAP_LIMIT * 1000:.0f} ms",
        f"at least {bench.IMU_USUAL_SHARE:.1%} of arrival gaps under {bench.IMU_GAP_USUAL * 1000:.0f} ms",
        "no bursts",
        "it prints PASS or FAIL for these",
        f"the gyro changed in at least {bench.IMU_GYRO_SHARE:.0%} of packets",
        "agree within 10%",
    ):
        assert phrase in row, f"C3b's pass line lost '{phrase}'"
    for printed in ("per second", "failed CRC", "lost by sequence", "longest arrival gap", "of arrival gaps under 8 ms", "bursts", "Gyro changed in", "degrees by the quaternion"):
        assert printed in summary
    assert "longest gap under" not in row, "the per-packet stamps cannot see a stall (R4-SN-4)"


def test_imu_log_shows_a_gyro_that_does_not_follow_the_board() -> None:
    """R4-SN-5: with the rotation vector last in a shared SHTP packet, the old sketch streamed 200 packets a second
    with a gyro refreshed only now and then, and nothing on the bench looked at the gyro."""
    from lowlevel import imu as link

    rate = math.radians(45.0)  # turning about Z at 45 degrees a second for 2 s: 90 degrees

    def packet(index: int, gyro_every: int) -> link.Packet:
        angle = rate * 0.005 * index
        seen = index - index % gyro_every  # the gyro report last decoded
        wobble = 1.0e-4 * seen  # a real gyro's reading never repeats to the last bit
        return link.Packet(index % 256, False, True, (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)), (wobble, 0.0, rate))

    fresh = [(0.005 * i, packet(i, 1)) for i in range(401)]
    by_quaternion, by_gyro = bench.turned(fresh)
    assert math.degrees(by_quaternion) == pytest.approx(90.0, abs=0.5)
    assert by_gyro == pytest.approx(by_quaternion, rel=0.03)
    summary = bench.imu_summary(fresh, 0, [(t, 1) for t, _ in fresh])
    assert "Gyro changed in 100.0% of packets" in summary and "90 degrees by the quaternion and 90 by the gyro" in summary

    stale = [(0.005 * i, packet(i, 8)) for i in range(401)]  # one gyro report in eight gets through
    summary = bench.imu_summary(stale, 0, [(t, 1) for t, _ in stale])
    changed = float(summary.split("Gyro changed in ")[1].split("%")[0]) / 100.0
    assert changed < 0.2 < bench.IMU_GYRO_SHARE, summary

    frozen = [(t, link.Packet(p.sequence, False, True, p.quaternion, (0.0, 0.0, 0.0))) for t, p in fresh]
    by_quaternion, by_gyro = bench.turned(frozen)
    assert by_gyro == 0.0 and math.degrees(by_quaternion) == pytest.approx(90.0, abs=0.5), "10% apart, and far more"
    assert "90 degrees by the quaternion and 0 by the gyro" in bench.imu_summary(frozen, 0, [(t, 1) for t, _ in frozen])


def test_read_param_needs_an_id_and_a_parameter() -> None:
    parser = bench.build_parser()
    for argv in (["read-param", "--id", "12"], ["read-param", "--param", "VBUS"]):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))
    bench.check_args(parser, parser.parse_args(["read-param", "--id", "12", "--param", "VBUS"]))


def stepped(model: str, **plant: float) -> Fit:
    """The tool's own step test on a simulated free output of `model`, fitted. `plant` scales the simulator's values."""
    from sim.model import ARMATURE, FRICTION_LOSS, JOINT_DAMPING

    actuator = ACTUATORS[model]
    rig = Rig(
        14,
        actuator,
        inertia=ARMATURE[model] * plant.get("inertia", 1.0),
        damping=JOINT_DAMPING[model] * plant.get("damping", 1.0),
        friction=FRICTION_LOSS[model] * plant.get("friction", 1.0),
        ripple=actuator.rated_torque * plant.get("ripple", 0.0),
    )
    rows = np.array(bench.run_profile(rig.bus, 14, actuator, bench.step_profile(actuator), 16.0, rig.now, rig.sleep_until))
    return fit(rows[:, 0], rows[:, 4], rows[:, 3])


@pytest.mark.parametrize("model", sorted(ACTUATORS))
def test_the_fit_verdict_passes_the_actuator_the_simulator_models(model: str) -> None:
    result = stepped(model)
    assert verdict(result, model), (fitting.unexplained(result), fitting.untrained(result, model))
    assert result.residual < 0.1 * result.signal, "a noiseless true model must leave well under the tolerance"


@pytest.mark.parametrize("model", sorted(ACTUATORS))
def test_the_fit_verdict_fails_a_model_that_explains_nothing(model: str) -> None:
    """R3-AC-3, R3-SW-13: against rated torque the tolerance was three times the whole signal, so this passed."""
    result = stepped(model)
    empty = Fit(0.0, 0.0, 0.0, result.signal, result.samples, result.signal)
    assert not verdict(empty, model)
    assert result.signal < 0.2 * ACTUATORS[model].rated_torque, "the step torque is a small share of rated: a tolerance set against rated judged nothing"
    unexplained = Fit(result.armature, result.damping, result.friction_loss, 0.5 * result.signal, result.samples, result.signal)
    assert not verdict(unexplained, model) and "does not explain" in fitting.unexplained(unexplained)


@pytest.mark.parametrize("model", sorted(ACTUATORS))
@pytest.mark.parametrize(
    ("plant", "named"),
    [({"friction": 4.0}, "friction"), ({"inertia": 3.0}, "inertia"), ({"inertia": 0.5}, "inertia")],
)
def test_an_actuator_the_policy_never_saw_fails_a_leg_model_and_is_a_note_on_the_others(
    model: str, plant: dict, named: str
) -> None:
    """R4-AC-8: the ranges are the walking policy's. Order 2 buys arms on the RS02's verdict, and the EL05 is in no
    leg, so only the models the legs alone use (RS03, RS06) fail on them; the others say to retrain before the legs."""
    result = stepped(model, **plant)
    assert fitting.unexplained(result) is None, "the fit itself is good: it is the actuator that is wrong"
    assert any(problem.startswith(named) for problem in fitting.untrained(result, model))
    if model in ("RS03", "RS06"):
        assert not verdict(result, model)
        assert any(problem.startswith(named) for problem in fitting.failures(result, model))
        assert fitting.notes(result, model) == []
    else:
        assert verdict(result, model) and fitting.failures(result, model) == []
        (note,) = [line for line in fitting.notes(result, model) if line.startswith(named)]
        if model == "RS02":
            assert "drives the hip_yaw: retrain on the measured model before the legs" in note
        if model == "RS00":
            assert "drives the ankle_roll: retrain" in note
        if model == "EL05":
            assert "no leg joint uses it" in note


def test_the_models_that_gate_on_the_trained_ranges_are_the_ones_only_the_legs_use() -> None:
    assert fitting.TRAINED_GATES == {"RS03", "RS06"}


@pytest.mark.parametrize("model", sorted(ACTUATORS))
def test_a_healthy_actuator_with_ordinary_torque_ripple_passes_and_the_note_gives_it_in_newton_metres(model: str) -> None:
    """R4-AC-8: 20% of the step log's RMS torque is 0.2 N·m on the RS03 and under 0.1 N·m on the RS02, and ripple of
    2% of rated torque, which the manuals' cogging calibration says to expect, went over it. It must not cost a
    healthy actuator its return window."""
    result = stepped(model, ripple=0.02)
    assert verdict(result, model), fitting.failures(result, model)
    share = result.residual / result.signal
    assert share < fitting.RESIDUAL_NOTE
    notes = fitting.notes(result, model)
    if share > fitting.RESIDUAL_SHARE:
        assert model == "RS03", "at 2% only the RS03 is over the 20% line"
        assert notes and f"{result.residual:.3f} N·m of torque the model has no term for" in notes[0]
        assert "write the share in the build log" in notes[0]
    else:
        assert notes == []


@pytest.mark.parametrize("model", sorted(ACTUATORS))
def test_the_fit_verdict_fails_a_log_with_torque_the_model_has_no_term_for(model: str) -> None:
    """Ripple of 15% of rated torque is no healthy actuator: the three-term model explains under half the log."""
    result = stepped(model, ripple=0.15)
    assert not verdict(result, model) and "does not explain" in fitting.unexplained(result)
    assert fitting.notes(result, model) == [], "a failed fit has no notes"
    assert fitting.RESIDUAL_SHARE < fitting.RESIDUAL_NOTE <= 0.4, "a model that explains under 60% of its log is no model"


def test_the_fit_bands_are_the_ranges_training_randomises() -> None:
    from sim.train.env import Ranges

    trained = Ranges()
    assert fitting.DELAY_SUBSTEPS == trained.delay_substeps
    assert fitting.ARMATURE_BAND == trained.armature
    assert fitting.FRICTION_BAND == trained.friction_loss
    assert trained.gain == pytest.approx((1.0 - fitting.DAMPING_SHARE, 1.0 + fitting.DAMPING_SHARE))


def test_fit_reads_the_loop_delay_from_the_step_log_and_notes_one_training_never_saw() -> None:
    """Review 2026-12-01, TKC-5: nothing measured the delay the walking policy's training assumed."""
    rig = Rig(14, RS02)
    rows = np.array(bench.run_profile(rig.bus, 14, RS02, bench.step_profile(RS02), 4.0, rig.now, rig.sleep_until))
    time, command, torque = rows[:, 0], rows[:, 1], rows[:, 4]
    delay = fitting.step_delay(time, command, torque)
    assert delay == pytest.approx(1.0 / bench.RATE_HZ), "the simulated drive answers with the torque before the step"
    line, note = fitting.loop_delay(delay)
    assert note is None and line.startswith("loop delay: 2 ms") and "6 ms with one 4 ms control period" in line
    late = np.concatenate([np.full(4, torque[0]), torque[:-4]])  # a drive 8 ms slower to apply its torque
    assert fitting.step_delay(time, command, late) == pytest.approx(5.0 / bench.RATE_HZ)
    assert "longer than the walking policy ever saw" in fitting.loop_delay(fitting.step_delay(time, command, late))[1]
    assert fitting.step_delay(time, np.zeros_like(command), torque) is None


def test_a_fit_is_judged_against_what_the_policy_was_trained_on(tmp_path, monkeypatch) -> None:
    """R4-AC-8: `untrained` compared with sim.model's placeholders whatever the policy had been trained on, so the
    repeat of C4 after a retrain on the measured model printed the same FAIL."""
    import importlib.util
    import inspect

    from sim import model as sim_model

    heavy = stepped("RS03", inertia=3.0)
    assert not verdict(heavy, "RS03"), "the shipped policy was trained on the placeholder"
    shipped = json.loads(sim_model.TRAINED_ON_JSON.read_text())
    assert set(shipped) == set(ACTUATORS), "the shipped policy has its record"
    for name in ACTUATORS:
        assert fitting.trained_on(name) == (sim_model.ARMATURE[name], sim_model.FRICTION_LOSS[name], sim_model.JOINT_DAMPING[name])
        assert fitting.trained_on(name, tmp_path / "none.json") == fitting.trained_on(name), "no record: the placeholders"

    # the retrain: the measured model becomes the simulator's, and training records what it used beside the policy
    measured = tmp_path / "actuator_models.json"
    fitting.save("RS03", heavy, measured)
    monkeypatch.setattr(sim_model, "ACTUATOR_MODELS_JSON", measured)
    record = sim_model.record_trained_on(tmp_path / "walk.onnx")
    assert record == tmp_path / "walk.trained_on.json"
    assert fitting.trained_on("RS03", record) == (heavy.armature, heavy.friction_loss, heavy.damping)
    assert fitting.trained_on("RS02", record)[0] == sim_model.ARMATURE["RS02"], "a model not measured keeps its value"
    assert verdict(heavy, "RS03", record) and fitting.untrained(heavy, "RS03", record) == []
    assert not verdict(stepped("RS03"), "RS03", record), "and an actuator like the old placeholder is now the odd one"

    train_src = (Path(__file__).resolve().parent.parent / "sim" / "train" / "train.py").read_text()
    assert "record_trained_on(policy_path)" in train_src, "training writes the record with the ONNX"
    if importlib.util.find_spec("torch") is not None:
        from sim.train import train

        assert "record_trained_on(policy_path)" in inspect.getsource(train.main), "training writes the record with the ONNX"
        assert train.record_trained_on is sim_model.record_trained_on, "and the name it calls is the one imported"


def test_fit_writes_a_dated_file_the_simulator_does_not_read(tmp_path, capsys, monkeypatch) -> None:
    """R4-AC-8: a PASS wrote assets/actuator_models.json, which changed the simulation under the shipped policy as a
    side effect of a bench command."""
    from datetime import date

    from sim import model as sim_model

    def log(name: str, model: str = "RS02", late: int = 0, **plant: float) -> Path:
        actuator = ACTUATORS[model]
        rig = Rig(
            14,
            actuator,
            sim_model.ARMATURE[model] * plant.get("inertia", 1.0),
            sim_model.JOINT_DAMPING[model],
            sim_model.FRICTION_LOSS[model],
            ripple=actuator.rated_torque * plant.get("ripple", 0.0),
        )
        rows = bench.run_profile(rig.bus, 14, actuator, bench.step_profile(actuator), 16.0, rig.now, rig.sleep_until)
        # a drive `late` samples slower to report its torque
        rows = [row[:4] + (rows[max(0, i - late)][4],) + row[5:] for i, row in enumerate(rows)]
        bench.write_log(rows, tmp_path / name)
        return tmp_path / name

    monkeypatch.setattr(fitting, "ACTUATOR_MODELS_JSON", tmp_path / "actuator_models.json")
    written = fitting.dated(date(2026, 12, 1))
    assert written == tmp_path / "actuator_models_2026-12-01.json"
    assert fitting.dated() == tmp_path / f"actuator_models_{date.today().isoformat()}.json"
    before = sim_model.joint_dynamics("RS02")

    fitting.main([str(log("good.csv")), "--model", "RS02"])
    printed = capsys.readouterr().out
    assert printed.startswith("PASS RS02:") and "note:" not in printed and "\nloop delay: 2 ms" in printed
    assert "RS02" in fitting.dated().read_text() and not (tmp_path / "actuator_models.json").exists()
    assert sim_model.joint_dynamics("RS02") == before, "the simulator is unchanged by a bench command"

    fitting.main([str(log("heavy.csv", inertia=3.0)), "--model", "RS02"], written)
    printed = capsys.readouterr().out
    assert printed.startswith("PASS WITH NOTE RS02:") and "note: inertia" in printed and "RS02" in written.read_text()

    fitting.main([str(log("late.csv", late=2)), "--model", "RS02"], written)
    printed = capsys.readouterr().out  # check 2026-12-02, CRC-9: the delay alone makes the note, in the verdict too
    assert printed.startswith("PASS WITH NOTE RS02:") and "note: loop delay: 6 ms" in printed

    with pytest.raises(SystemExit, match="the bench gate fails on this actuator"):
        fitting.main([str(log("heavy3.csv", "RS03", inertia=3.0)), "--model", "RS03"], written)
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL RS03:") and "RS03" in written.read_text(), "measured, so a retrain can use it"

    with pytest.raises(SystemExit, match="not saved"):
        fitting.main([str(log("rough.csv", "RS06", ripple=0.15)), "--model", "RS06"], written)
    assert capsys.readouterr().out.startswith("FAIL RS06:") and "RS06" not in written.read_text()
    with pytest.raises(SystemExit):
        fitting.main([str(log("good.csv")), "--model", "RS02", "--accept"], written)


def test_hold_reports_the_torque_constant_against_the_hanging_weight() -> None:
    """A weight hung for 6 N·m: an actuator whose torque estimate is right reports 6; one that delivers 70% of what
    it reports has to report 8.6 to hold the bar."""
    run = lambda torques: [(i * 20.0 / len(torques), 6.0, 0.0, 0.0, torque, 30.0) for i, torque in enumerate(torques)]  # noqa: E731
    assert bench.hold_summary(run([6.2] * 100), 6.0, 20.0).startswith("PASS torque constant")
    assert bench.hold_summary(run([0.0] * 50 + [-5.5] * 50), 6.0, 20.0).startswith("PASS"), "the settled half, either sign"
    assert bench.hold_summary(run([6.0 / 0.7] * 100), 6.0, 20.0).startswith("FAIL torque constant")
    assert "no samples" in bench.hold_summary([], 6.0, 20.0)


def test_hold_summary_leaves_the_ramps_out() -> None:
    """R4-AC-10: the mean over the second half took in the 2 s ramp down, so a 20 s hold of 9 N·m read 8.1."""
    profile = bench.hold_profile(RS03, 9.0, 20.0)
    rows = [(t / 50.0, 0.0, 0.0, 0.0, profile(t / 50.0).torque, 30.0) for t in range(1000)]
    assert sum(r[4] for r in rows[500:]) / 500 < 8.2, "the old mean"
    summary = bench.hold_summary(rows, 9.0, 20.0)
    assert summary.startswith("PASS torque constant: reported 9.00"), summary
    short = bench.hold_profile(RS03, 9.0, 6.0)
    rows = [(t / 50.0, 0.0, 0.0, 0.0, short(t / 50.0).torque, 30.0) for t in range(300)]
    assert bench.hold_summary(rows, 9.0, 6.0).startswith("PASS"), "a 6 s hold has 2 s of level torque to judge"


def test_power_raw_names_the_status_bit_that_flips(tmp_path) -> None:
    def report(on: bool):
        return powerboard.status_frame(powerboard.Status(48.0, 47.9, 0.2, 30.0, on, ()))

    samples = [(0.0, report(True)), (0.1, report(True)), (0.2, report(False)), (0.3, powerboard.query_status())]
    assert bench.bit_changes(samples) == [(0.2, 22, False)]
    assert "bit 22 off at 0.20 s" in bench.board_summary(samples)
    path = tmp_path / "raw.csv"
    bench.write_board_log(samples, path)
    assert path.read_text().splitlines()[0] == "time,type,can_id,data,status_bits_23_to_0"
    assert bench.board_summary([]).startswith("no status reports")


def test_power_vmbus_needs_on_or_off() -> None:
    parser = bench.build_parser()
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["power-vmbus"]))
    bench.check_args(parser, parser.parse_args(["power-vmbus", "--motor-power", "off"]))


def loaded_rig(actuator, mass: float, start: float = 0.0, plate_radius: float = 0.1) -> Rig:
    """C4a: `mass` kg of plates clamped to X14 at its hook hole, 250 mm from a vertical axis: a rigid inertia about it."""
    from sim.model import ARMATURE, FRICTION_LOSS, JOINT_DAMPING

    load = mass * 0.25**2 + 0.5 * mass * plate_radius**2
    model = actuator.model
    rig = Rig(14, actuator, ARMATURE[model] + load, JOINT_DAMPING[model], FRICTION_LOSS[model])
    rig.node.position = start
    return rig


def test_a_snagged_lever_stops_the_loaded_soak() -> None:
    """CX-BSY-1: run_profile caps only the feed-forward, so a lever that cannot turn would have the position loop push
    toward the drive's peak. The loaded soak stops on the measured torque instead."""
    profile = bench.soak_profile(RS03, 20.0)
    stuck = Rig(14, inertia=1.0e4)
    with pytest.raises(bench.ProfileStopped) as stopped:
        bench.run_profile(
            stuck.bus, 14, RS03, profile, 20.0, stuck.now, stuck.sleep_until, torque_stop=RS03.rated_torque, about_start=True
        )
    rows = stopped.value.rows
    assert rows and abs(rows[-1][4]) > RS03.rated_torque and rows[-1][0] < 20.0
    assert stuck.node.mode == rs.Mode.RESET, "the actuator is stopped when the sweep stops"


@pytest.mark.parametrize(("model", "mass"), [("RS03", 16.3), ("RS03", 8.15), ("RS02", 8.15)])
@pytest.mark.parametrize("start", [0.0, 2.1])
def test_the_loaded_soak_stays_under_the_rating_with_the_plates_clamped(model: str, mass: float, start: float) -> None:
    """R4-AC-3: 16.3 kg clamped to X14 is the 40 N·m step on the RS03, 8.15 kg the RS02's 20 N·m. A hung stack swung
    inside the old chirp and the 16.3 kg step stopped every time."""
    actuator = ACTUATORS[model]
    rig = loaded_rig(actuator, mass, start)
    seconds = 40.0
    rows = bench.run_profile(
        rig.bus, 14, actuator, bench.soak_profile(actuator, seconds), seconds, rig.now, rig.sleep_until,
        torque_stop=actuator.rated_torque, about_start=True,
    )  # fmt: skip
    peak = max(abs(row[4]) for row in rows)
    assert rows[-1][0] > seconds - 0.1 and peak < 0.6 * actuator.rated_torque, f"peak {peak:.1f} N·m"
    swing = [row[2] - start for row in rows if 10.0 < row[0] < 30.0]
    assert 0.25 < max(swing) < 0.45 and -0.45 < min(swing) < -0.25, "it swings about where it started"
    assert bench.soak_angle(0.0, seconds) == bench.soak_angle(seconds, seconds) == 0.0
    assert abs(bench.soak_angle(1.5, seconds)) < 0.31 * 1.5 / bench.SOAK_RAMP, "the swing ramps in"


@pytest.mark.parametrize("model", sorted(ACTUATORS))
@pytest.mark.parametrize("inertia", [0.7, 1.0, 1.5])
@pytest.mark.parametrize("start", [0.0, 0.35, -2.1])
def test_the_free_sweep_runs_to_the_end_wherever_the_output_starts(model: str, inertia: float, start: float) -> None:
    """R4-AC-2: the sweep chirped about the stored zero and stopped at rated torque. From 0.35 rad every model stopped
    in the first frame, and the RS02 stopped near 8 Hz even from zero. C4 runs it for 20 s straight after C3 has left
    the output 120 degrees from its zero."""
    from sim.model import ARMATURE, FRICTION_LOSS, JOINT_DAMPING

    actuator = ACTUATORS[model]
    rig = Rig(14, actuator, ARMATURE[model] * inertia, JOINT_DAMPING[model], FRICTION_LOSS[model])
    rig.node.position = start
    stop = bench.free_sweep_stop(actuator)
    assert stop == min(2.0 * actuator.rated_torque, 0.8 * actuator.peak_torque) and stop < actuator.peak_torque
    rows = bench.run_profile(
        rig.bus, 14, actuator, bench.sweep_profile(actuator, 20.0), 20.0, rig.now, rig.sleep_until,
        torque_stop=stop, about_start=True,
    )  # fmt: skip
    assert rows[-1][0] > 19.9, "the sweep ran to its end"
    assert abs(rows[0][2] - start) < 0.05, "it starts where the output rests, not at the stored zero"
    assert max(abs(row[2] - start) for row in rows) < 1.0


def test_a_stuck_output_still_stops_the_free_sweep() -> None:
    stuck = Rig(14, inertia=1.0e4)
    stuck.node.position = 0.35
    with pytest.raises(bench.ProfileStopped):
        bench.run_profile(
            stuck.bus, 14, RS03, bench.sweep_profile(RS03, 20.0), 20.0, stuck.now, stuck.sleep_until,
            torque_stop=bench.free_sweep_stop(RS03), about_start=True,
        )  # fmt: skip
    assert stuck.node.mode == rs.Mode.RESET


def test_a_sweep_about_the_start_enables_nothing_when_the_actuator_is_silent() -> None:
    rig = Rig(14)
    with pytest.raises(bench.ProfileStopped, match="did not answer"):
        bench.run_profile(rig.bus, 15, RS03, bench.sweep_profile(RS03, 1.0), 1.0, rig.now, rig.sleep_until, about_start=True)
    assert rig.node.mode == rs.Mode.RESET


@pytest.mark.parametrize(("model", "torque"), [("RS03", 9.5), ("RS06", 7.7)])
@pytest.mark.parametrize("bar_angle", [0.0, 0.004, -0.0175, 0.5, -2.0])
def test_a_clamped_hold_applies_the_torque_asked_for_at_any_bar_angle(model: str, torque: float, bar_angle: float) -> None:
    """R4-AC-5: C4b holds the bar against a stop. Through the 200 N·m/rad position loop, a bar 1 degree from the stored
    zero took 12.5 N·m for 9 asked, and one that was not zeroed took the drive's peak."""
    actuator = ACTUATORS[model]
    rig = Rig(14, actuator, inertia=1.0e4)
    rig.node.position = bar_angle
    seconds = 12.0
    rows = bench.run_profile(
        rig.bus, 14, actuator, bench.hold_profile(actuator, torque, seconds, clamped=True), seconds, rig.now,
        rig.sleep_until, torque_stop=bench.CLAMPED_STOP * torque,
    )  # fmt: skip
    level = [abs(row[4]) for row in rows if bench.HOLD_RAMP <= row[0] <= seconds - bench.HOLD_RAMP]
    assert sum(level) / len(level) == pytest.approx(torque, rel=0.02)
    assert max(abs(row[4]) for row in rows) < 1.05 * torque
    summary = bench.hold_summary(rows, torque, seconds, clamped=True)
    assert summary.startswith("PASS applied torque") and "torque constant: reported" not in summary, summary
    assert bench.hold_profile(actuator, torque, seconds, clamped=True)(6.0).kp == 0.0
    assert bench.hold_profile(actuator, torque, seconds)(6.0).kp > 0.0, "the weight-hung hold keeps its position loop"


def test_the_old_hold_pushes_a_clamped_bar_far_past_the_torque_asked_for() -> None:
    """The control for the test above: the position loop on a bar 0.5 rad from the stored zero."""
    rig = Rig(14, inertia=1.0e4)
    rig.node.position = 0.5
    with pytest.raises(bench.ProfileStopped):
        bench.run_profile(
            rig.bus, 14, RS03, bench.hold_profile(RS03, 9.5, 12.0), 12.0, rig.now, rig.sleep_until,
            torque_stop=bench.CLAMPED_STOP * 9.5,
        )  # fmt: skip


def test_clamped_is_for_hold_only() -> None:
    parser = bench.build_parser()
    hold = "hold --channel can0 --id 14 --model RS03 --torque 9.5 --seconds 1800 --clamped"
    bench.check_args(parser, parser.parse_args(hold.split()))
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args("step --id 14 --model RS03 --clamped".split()))


class FaultyBus:
    """A LocalBus whose actuator reports a fault, or whose user presses Ctrl-C, once the run reaches `at` seconds."""

    def __init__(self, rig: Rig, at: float, interrupt: bool) -> None:
        self.rig, self.at, self.interrupt = rig, at, interrupt
        self.send = rig.bus.send

    def receive(self) -> list:
        if self.rig.time >= self.at:
            if self.interrupt:
                self.at = float("inf")
                raise KeyboardInterrupt
            self.rig.node.faults.add("overtemperature")
        return self.rig.bus.receive()


@pytest.mark.parametrize("interrupt", [False, True])
def test_a_fault_or_ctrl_c_keeps_the_rows_so_the_log_is_written(interrupt: bool, tmp_path) -> None:
    """R4-AC-10: a hold that ended on a drive fault or Ctrl-C raised past the code that writes the CSV."""
    rig = Rig(14)
    bus = FaultyBus(rig, 1.0, interrupt)
    with pytest.raises(bench.ProfileStopped, match="interrupted" if interrupt else "actuator fault") as stopped:
        bench.run_profile(bus, 14, RS03, bench.hold_profile(RS03, 5.0, 10.0), 10.0, rig.now, rig.sleep_until)
    rows = stopped.value.rows
    assert len(rows) > 400 and rows[-1][0] < 1.1, "everything recorded up to the stop"
    assert rig.node.mode == rs.Mode.RESET, "and the actuator is stopped"
    bench.write_log(rows, tmp_path / "hold.csv")
    assert len((tmp_path / "hold.csv").read_text().splitlines()) == len(rows) + 1


def test_c4_and_the_bench_gate_state_the_fit_verdict_as_the_tool_gives_it() -> None:  # R4-AC-8
    docs = REPO / "docs"
    build = (docs / "build.md").read_text()
    row = next(line for line in build.splitlines() if line.startswith("| C4 "))
    share, note = f"{fitting.RESIDUAL_SHARE:.0%}", f"{fitting.RESIDUAL_NOTE:.0%}"
    assert f"under {share} of the log's own RMS torque for a plain PASS; from {share} to {note} it passes with a note" in row
    assert "a FAIL on the " + " and ".join(sorted(fitting.TRAINED_GATES)) + ", which only the legs use" in row
    assert "`assets/policies/walk.trained_on.json`" in row and "`assets/actuator_models_<date>.json`" in row
    gate = " ".join(build.split("- **Bench gate (C1 to C4):**")[1].split("- **")[0].split())
    assert f"PASS or PASS WITH NOTE for the RS02 and for the RS03 (residual under {note} of the log's RMS torque" in gate
    for name in ("build.md", "software.md", "plan.md"):
        assert "--accept" not in (docs / name).read_text(), f"{name} still names sysid.fit --accept, which is gone"


def test_imu_log_prints_and_logs_the_cutoff_1_flag(tmp_path) -> None:
    """R4-PW-9: flag 0x04 was neither printed nor logged, so the new input was first seen at C6a."""
    import csv

    from lowlevel import imu as imu_link

    samples = [
        (0.005 * i, imu_link.Packet(i, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), resistor_hot=i >= 4))
        for i in range(10)
    ]
    arrivals = [(t, 1) for t, _ in samples]
    assert "cutoff 1 hot flag set in 6" in bench.imu_summary(samples, 0, arrivals)
    bench.write_imu_log(samples, tmp_path / "imu.csv", arrivals)
    with (tmp_path / "imu.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["hot"] for row in rows] == ["0"] * 4 + ["1"] * 6
    assert [row["rc_run"] for row in rows] == ["1"] * 10 and rows[0]["qw"] == "1.0"


def test_the_overcurrent_test_is_a_bench_command_that_takes_the_actuator_lock() -> None:  # R4-PW-6
    parser = bench.build_parser()
    args = parser.parse_args(["power-overcurrent-test", "--channel", "can4"])
    bench.check_args(parser, args)
    assert args.action in bench.CLAIMS, "it rewrites a setting: not beside a running daemon"
    assert "power-overcurrent-test --channel can4" in bench.__doc__


def test_power_key_cycled_is_a_bench_command_that_takes_the_actuator_lock() -> None:  # R8 OPUS-1 / R9 OPUS-4 / R10 NEON-2
    parser = bench.build_parser()
    args = parser.parse_args(["power-key-cycled", "--channel", "can4"])
    bench.check_args(parser, args)
    assert args.action in bench.CLAIMS, "it confirms a key cycle while the daemon is stopped"
    assert "power-key-cycled --channel can4" in bench.__doc__
    wait_args = parser.parse_args(["power-key-cycled", "--channel", "can4", "--wait-cycle"])
    bench.check_args(parser, wait_args)
    assert wait_args.wait_cycle is True
    reset_args = parser.parse_args(["power-key-cycled", "--channel", "can4", "--wait-cycle", "--reset-corrupt"])
    bench.check_args(parser, reset_args)
    assert reset_args.reset_corrupt is True
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["power-status", "--channel", "can4", "--wait-cycle"]))
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["power-status", "--channel", "can4", "--reset-corrupt"]))


def test_power_board_cli_subcommands_catch_bus_error_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """R10 NEON-3: BusError (e.g. ENOBUFS with key out or ENETDOWN) in power-* CLI handlers must
    raise a clean SystemExit refusal with actionable CAN/key guidance, never a raw traceback."""
    from lowlevel.bus import BusError

    class FailingBus:
        def send(self, frame) -> None:
            raise BusError("can4: [Errno 105] No buffer space available")

        def receive(self) -> list:
            raise BusError("can4: [Errno 100] Network is down")

        def close(self) -> None:
            pass

    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: FailingBus())
    monkeypatch.setattr(bench, "stop_check", lambda port, nb: (lambda: True, lambda: None))

    for argv in (
        ["bench", "power-setup", "--channel", "can4", "--source", "bench"],
        ["bench", "power-status", "--channel", "can4"],
        ["bench", "power-clear", "--channel", "can4", "--no-bridge"],
        ["bench", "power-log", "--channel", "can4", "--seconds", "0.1"],
        ["bench", "power-vmbus", "--channel", "can4", "--motor-power", "off"],
        ["bench", "power-vmbus", "--channel", "can4", "--motor-power", "on", "--no-bridge"],
        ["bench", "power-clamp-test", "--channel", "can4"],
        ["bench", "power-overcurrent-test", "--channel", "can4"],
        ["bench", "power-read-clamp", "--channel", "can4"],
        ["bench", "power-key-cycled", "--channel", "can4"],
        ["bench", "power-restart", "--channel", "can4", "--no-bridge"],
        ["bench", "power-raw", "--channel", "can4", "--seconds", "0.1"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc_info:
            bench.main()
        msg = str(exc_info.value.code)
        assert "can4" in msg and ("key" in msg.lower() or "ip link set" in msg.lower()), (argv, msg)


def test_power_setup_merges_persisted_key_cycle_note_and_bench_handles_state_oserror(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R9 NEON-3: power-setup must merge pre-existing persisted key-cycle obligations into NOTE:
    even when configure() also returns a new obligation, and power-setup/power-clamp-test/
    power-overcurrent-test/power-key-cycled must catch /var/lib/tk1 OSError as a clean SystemExit."""
    import struct

    from lowlevel import powerboard as pb

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)

    class FakeBoardBus:
        def __init__(self, clamp: float = 48.0, trip: float = 80.0) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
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
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def close(self) -> None:
            pass

    # 1) Pre-existing clamp obligation on disk must NOT be dropped when power-setup also owes a trip cycle
    pb.record_key_cycle_owed(clamp=(50.4, 48.0, "PREEXISTING_CLAMP_OWED"), state_file=state_file)
    board = FakeBoardBus(clamp=48.0, trip=80.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    bench.main()
    out = capsys.readouterr().out
    assert "NOTE:" in out
    assert "PREEXISTING_CLAMP_OWED" in out
    assert "80 A and 20 A" in out

    # 2) OSError when persisting/clearing /var/lib/tk1 must raise clean SystemExit (no raw traceback)
    def fail_oserror(*args, **kwargs):
        raise PermissionError("/var/lib/tk1/key-cycle-owed is not writable")

    for argv, fn_name in (
        (["bench", "power-setup", "--channel", "can4", "--source", "bench"], "configure"),
        (["bench", "power-clamp-test", "--channel", "can4"], "clamp_test"),
        (["bench", "power-overcurrent-test", "--channel", "can4"], "overcurrent_test"),
        (["bench", "power-key-cycled", "--channel", "can4"], "acknowledge_key_cycle"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(pb, fn_name, fail_oserror)
            mp.setattr("sys.argv", argv)
            with pytest.raises(SystemExit) as exc_info:
                bench.main()
            assert isinstance(exc_info.value.code, str)
            assert "refused" in exc_info.value.code.lower()
            assert "/var/lib/tk1/key-cycle-owed" in exc_info.value.code


def test_power_setup_prints_persisted_key_cycle_note_on_refusal(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R14 CARBON-R13-4: when `sysid.bench power-setup` hits PowerSetupRefused after configure() wrote
    50.4 V / 20 A and persisted a key-cycle obligation (e.g. supply still trimmed to 52.0 V after C1),
    it must print `NOTE: <owed>` before exiting non-zero (and print no NOTE when no obligation is owed)."""
    import struct

    from lowlevel import powerboard as pb

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)

    class HighSupplyBus:
        def __init__(self, clamp: float, trip: float, volts: float = 52.0) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.volts = volts
            self.pending: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.pending.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, True, ())))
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

    # 1) Board after C1 tests (45.0 V / 10 A) with supply still at 52.0 V -> writes 50.4 V / 20 A, persists & prints NOTE
    board = HighSupplyBus(clamp=45.0, trip=10.0, volts=52.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    out = capsys.readouterr().out
    assert "52.0 V" in str(exc_info.value.code)
    assert "The pack setting was written instead." in str(exc_info.value.code)
    assert "NOTE:" in out
    assert "45.0 V and 50.4 V" in out and "10 A and 20 A" in out
    assert state_file.exists()

    # 2) Board already holding 50.4 V / 20 A with no prior state file -> refuses cleanly with NO spurious NOTE
    state_file.unlink()
    board_same = HighSupplyBus(clamp=50.4, trip=20.0, volts=52.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board_same)
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    with pytest.raises(SystemExit) as exc_info2:
        bench.main()
    out2 = capsys.readouterr().out
    assert "52.0 V" in str(exc_info2.value.code)
    assert "NOTE:" not in out2
    assert not state_file.exists()


def test_power_read_clamp_and_tests_report_invalid_replies_without_timeout(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R15 NEON-R14-3 / CARBON-R14-1: power-read-clamp, power-clamp-test, and power-overcurrent-test
    must decode 0xFFFFFFFF (NaN), out-of-range floats (75.0 V / 85.0 A), and unexpected 0x6004 values
    immediately (< 0.5 s) via validate=False, still ignore local SocketCAN request echoes, print clear
    invalid/out-of-range diagnostics (never 'no reply'), and persist valid strict JSON key-cycle-owed."""
    import json
    import struct

    from lowlevel import powerboard as pb

    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID

    class CorruptReplyBus:
        def __init__(self, clamp_raw: bytes, remote_raw: bytes, trip_raw: bytes, *, stores_writes: bool = False) -> None:
            self.raw: dict[pb.Param, bytes] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp_raw,
                pb.Param.REMOTE_CONTROL: remote_raw,
                pb.Param.OVERCURRENT: trip_raw,
            }
            self.stores_writes = stores_writes
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.read_param(p))  # local SocketCAN echo must be ignored
                self.rx.append(pb.Frame(reply_id, struct.pack("<H2x", p) + self.raw[p]))
            elif kind == pb.Type.WRITE_PARAM and self.stores_writes:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.raw[p] = frame.data[4:8]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    t = [0.0]
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

    # 1) power-read-clamp against 0x8003=0xFFFFFFFF (NaN), 0x6004=2, 0x8001=85.0 A
    t[0] = 0.0
    bus_read = CorruptReplyBus(b"\xff\xff\xff\xff", struct.pack("<I", 2), struct.pack("<f", 85.0))
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: bus_read)
    monkeypatch.setattr("sys.argv", ["bench", "power-read-clamp", "--channel", "can4"])
    bench.main()
    out_read = capsys.readouterr().out
    assert t[0] < 0.5, f"power-read-clamp timed out instead of decoding invalid replies: elapsed={t[0]}"
    assert "no reply" not in out_read.lower(), out_read
    assert "0x8003" in out_read and "nan" in out_read.lower() and "invalid" in out_read.lower()
    assert "0x6004" in out_read and "2" in out_read and "invalid" in out_read.lower()
    assert "0x8001" in out_read and "85" in out_read and "invalid" in out_read.lower()

    # 2) power-clamp-test against ignored 0xFFFFFFFF (NaN) -> NOT TAKEN, explicit invalid output, strict JSON persisted
    sf_ct = tmp_path / "bench-ct"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_ct)
    t[0] = 0.0
    bus_ct = CorruptReplyBus(b"\xff\xff\xff\xff", struct.pack("<I", 1), struct.pack("<f", 20.0), stores_writes=False)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: bus_ct)
    monkeypatch.setattr("sys.argv", ["bench", "power-clamp-test", "--channel", "can4"])
    bench.main()
    out_ct = capsys.readouterr().out
    assert t[0] < 0.5
    assert "NOT TAKEN" in out_ct and "no reply" not in out_ct.lower() and "invalid" in out_ct.lower()
    assert sf_ct.exists()
    parsed_ct = json.loads(sf_ct.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
    assert pb._inspect_state(sf_ct)[1:] == (None, False) and "stored" not in parsed_ct["clamp"]

    # 3) power-overcurrent-test against ignored 85.0 A -> NOT TAKEN, explicit invalid output, strict JSON persisted
    sf_oc = tmp_path / "bench-oc"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_oc)
    t[0] = 0.0
    bus_oc = CorruptReplyBus(struct.pack("<f", 48.0), struct.pack("<I", 1), struct.pack("<f", 85.0), stores_writes=False)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: bus_oc)
    monkeypatch.setattr("sys.argv", ["bench", "power-overcurrent-test", "--channel", "can4"])
    bench.main()
    out_oc = capsys.readouterr().out
    assert t[0] < 0.5
    assert "NOT TAKEN" in out_oc and "no reply" not in out_oc.lower() and "85" in out_oc and "invalid" in out_oc.lower()
    assert sf_oc.exists()
    parsed_oc = json.loads(sf_oc.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
    assert pb._inspect_state(sf_oc)[1:] == (None, False) and "stored" not in parsed_oc["trip"]

    # 4) power-setup on a live board that drops READ_PARAM prints WARNING with lost register codes
    class LiveMuteReadBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    sf_mute = tmp_path / "bench-mute"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_mute)
    t[0] = 0.0
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: LiveMuteReadBus())
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    bench.main()
    out_mute = capsys.readouterr().out
    assert "WARNING:" in out_mute and "0x8003" in out_mute and "0x8001" in out_mute


def test_power_setup_pack_no_status_prints_persisted_key_cycle_note(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R15 OPUS-R14-3 (mutant h2): `sysid.bench power-setup --source pack` with no status reply must
    print `NOTE: <owed>` before exiting `FAILED: no status` whenever a persisted key-cycle record
    exists, and print no `NOTE:` when no obligation is owed."""
    from lowlevel import powerboard as pb

    class SilentBus:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

        def close(self) -> None:
            pass

    t = [0.0]
    sf = tmp_path / "pack-no-status-note"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: SilentBus())
    monkeypatch.setattr(bench.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

    # 1) Persisted key-cycle obligation exists -> NOTE printed before FAILED: no status
    pb.record_key_cycle_owed(clamp=(48.0, 50.4, "PREEXISTING_PACK_OWED"), state_file=sf)
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    out = capsys.readouterr().out
    assert "FAILED: no status" in str(exc_info.value.code)
    assert "NOTE:" in out and "PREEXISTING_PACK_OWED" in out

    # 2) Clean state (no persisted obligation) -> FAILED: no status with no spurious NOTE
    sf.unlink()
    t[0] = 0.0
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc_info2:
        bench.main()
    out2 = capsys.readouterr().out
    assert "FAILED: no status" in str(exc_info2.value.code)
    assert "NOTE:" not in out2


def test_bench_prints_readback_lost_warning_for_tests_and_setup_refusal(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R16 NEON-R15-3: power-clamp-test, power-overcurrent-test, and refused power-setup must print
    WARNING: <readback_lost> whenever a live board drops pre-write READ_PARAM before writes go out."""
    import struct

    from lowlevel import powerboard as pb

    class DropPreReadBus:
        def __init__(self, *, volts: float = 48.0, drop_all_reads: bool = False) -> None:
            self.volts = volts
            self.drop_all_reads = drop_all_reads
            self.reads_seen = 0
            self.params: dict[pb.Param, float] = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 80.0,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                self.reads_seen += 1
                if self.drop_all_reads or self.reads_seen == 1:
                    return
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.params:
                    self.params[p] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    t = [0.0]
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "bench-rbl-state")
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

    # 1) power-clamp-test dropped pre-write read -> prints WARNING with 0x8003
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: DropPreReadBus())
    monkeypatch.setattr("sys.argv", ["bench", "power-clamp-test", "--channel", "can4"])
    bench.main()
    out_ct = capsys.readouterr().out
    assert "WARNING:" in out_ct and "0x8003" in out_ct

    # 2) power-overcurrent-test dropped pre-write read -> prints WARNING with 0x8001
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: DropPreReadBus())
    monkeypatch.setattr("sys.argv", ["bench", "power-overcurrent-test", "--channel", "can4"])
    bench.main()
    out_oc = capsys.readouterr().out
    assert "WARNING:" in out_oc and "0x8001" in out_oc

    # 3) power-setup refused after blind writes to live 50.4 V board -> prints WARNING with 0x8003 & 0x8001
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: DropPreReadBus(volts=50.4, drop_all_reads=True))
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    with pytest.raises(SystemExit, match="50.4 V"):
        bench.main()
    out_ref = capsys.readouterr().out
    assert "WARNING:" in out_ref and "0x8003" in out_ref and "0x8001" in out_ref


def test_power_setup_pack_partial_reply_live_board_prints_readback_lost_warning(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R18 NEON-R17-1: `sysid.bench power-setup --source pack` must print WARNING: <readback_lost>
    BEFORE exiting on `setup.input_volts is None` whenever a partial-reply live board answered one
    READ_PARAM while dropping status and the other READ_PARAM (and on partial BusError after blind
    writes), while leaving completely offline boards free of spurious readback_lost warnings."""
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError

    class PartialPackBoard:
        def __init__(self, *, answer_params: set[pb.Param], fail_oc_write: bool = False) -> None:
            self.answer_params = answer_params
            self.fail_oc_write = fail_oc_write
            self.params: dict[pb.Param, float] = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 20.0,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.answer_params:
                    self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if self.fail_oc_write and p is pb.Param.OVERCURRENT:
                    raise BusError("ENOBUFS on 0x8001")
                if p in self.params:
                    self.params[p] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    t = [0.0]
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "pack-partial-rbl")
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

    # 1) Drops status + 0x8003, answers 0x8001 -> WARNING names 0x8003 before FAILED: no status
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: PartialPackBoard(answer_params={pb.Param.OVERCURRENT}))
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc1:
        bench.main()
    out1 = capsys.readouterr().out
    assert "WARNING:" in out1 and "0x8003" in out1 and "0x8001" not in out1
    assert "FAILED: no status" in str(exc1.value.code)
    assert "answered parameter read-back" in str(exc1.value.code)
    assert "nothing says it took" not in str(exc1.value.code)

    # 2) Drops status + 0x8001, answers 0x8003 -> WARNING names 0x8001 before FAILED: no status
    t[0] = 0.0
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: PartialPackBoard(answer_params={pb.Param.DISCHARGE_VOLTAGE}))
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc2:
        bench.main()
    out2 = capsys.readouterr().out
    assert "WARNING:" in out2 and "0x8001" in out2 and "0x8003" not in out2
    assert "FAILED: no status" in str(exc2.value.code)
    assert "answered parameter read-back" in str(exc2.value.code)

    # 3) Completely offline board (drops status + both READ_PARAM) -> no WARNING, original offline exit text
    t[0] = 0.0
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: PartialPackBoard(answer_params=set()))
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc3:
        bench.main()
    out3 = capsys.readouterr().out
    assert "WARNING:" not in out3
    assert "FAILED: no status" in str(exc3.value.code)
    assert "nothing says it took" in str(exc3.value.code)

    # 4) Partial BusError on OVERCURRENT after blind 0x8003 write -> WARNING names 0x8003 before bus refusal
    t[0] = 0.0
    monkeypatch.setattr(
        bench,
        "SocketCanBus",
        lambda ch: PartialPackBoard(answer_params={pb.Param.OVERCURRENT}, fail_oc_write=True),
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "pack"])
    with pytest.raises(SystemExit) as exc4:
        bench.main()
    out4 = capsys.readouterr().out
    assert "WARNING:" in out4 and "0x8003" in out4 and "0x8001" not in out4
    assert "ENOBUFS on 0x8001" in str(exc4.value.code)


def test_bench_post_write_bus_error_for_setup_frames2_clamp_test_and_overcurrent_test(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R19 NEON-R18-1 & OPUS-R18-2 (M16):
    1. power-setup hitting BusError on frames[2] (REMOTE_CONTROL) after dropped 0x8003 pre-read prints
       WARNING naming 0x8003 and states setup frames were already sent (kills M16).
    2. power-clamp-test and power-overcurrent-test hitting BusError on post-write read-back print
       NOTE (when stored != written persisted /var/lib/tk1/key-cycle-owed) or WARNING (when pre-write
       read-back was lost) and state that the test write was already sent (kills NEON-R18-1)."""
    import struct

    from lowlevel import powerboard as pb
    from lowlevel.bus import BusError

    class PostWriteFailBus:
        def __init__(
            self,
            *,
            stored_clamp: float | None = 48.0,
            stored_oc: float | None = 20.0,
            fail_remote_write: bool = False,
            fail_post_read: bool = False,
        ) -> None:
            self.stored_clamp = stored_clamp
            self.stored_oc = stored_oc
            self.fail_remote_write = fail_remote_write
            self.fail_post_read = fail_post_read
            self.wrote = False
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                if self.wrote and self.fail_post_read:
                    raise BusError("ENOBUFS on post-write readback")
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = self.stored_clamp if p is pb.Param.DISCHARGE_VOLTAGE else self.stored_oc
                if val is not None:
                    self.rx.append(pb.param_reply_frame(p, val))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if self.fail_remote_write and p is pb.Param.REMOTE_CONTROL:
                    raise BusError("ENOBUFS on 0x6004")
                self.wrote = True

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    t = [0.0]
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

    # 1) M16: power-setup BusError on frames[2] (0x6004) after dropped 0x8003 pre-read
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "bench-m16")
    monkeypatch.setattr(
        bench, "SocketCanBus", lambda ch: PostWriteFailBus(stored_clamp=None, stored_oc=20.0, fail_remote_write=True)
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    with pytest.raises(SystemExit) as exc_m16:
        bench.main()
    out_m16 = capsys.readouterr().out
    assert "WARNING:" in out_m16 and "0x8003" in out_m16 and "0x8001" not in out_m16
    assert "already sent" in str(exc_m16.value.code) and "ENOBUFS on 0x6004" in str(exc_m16.value.code)

    # 2a) NEON-R18-1: power-clamp-test post-write BusError with stored=48.0 != 45.0 -> NOTE printed, state kept
    sf_ct = tmp_path / "bench-ct-owed"
    t[0] = 0.0
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_ct)
    monkeypatch.setattr(
        bench, "SocketCanBus", lambda ch: PostWriteFailBus(stored_clamp=48.0, stored_oc=20.0, fail_post_read=True)
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-clamp-test", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_ct_owed:
        bench.main()
    out_ct_owed = capsys.readouterr().out
    assert sf_ct.exists() and "NOTE:" in out_ct_owed and "45.0 V" in out_ct_owed
    assert "WARNING:" not in out_ct_owed
    assert "45.0 V test write was already sent" in str(exc_ct_owed.value.code)
    assert "ENOBUFS on post-write readback" in str(exc_ct_owed.value.code)

    # 2b) NEON-R18-1: power-clamp-test post-write BusError with stored=None -> WARNING printed naming 0x8003
    t[0] = 0.0
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "bench-ct-lost")
    monkeypatch.setattr(
        bench, "SocketCanBus", lambda ch: PostWriteFailBus(stored_clamp=None, stored_oc=20.0, fail_post_read=True)
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-clamp-test", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_ct_lost:
        bench.main()
    out_ct_lost = capsys.readouterr().out
    assert "WARNING:" in out_ct_lost and "0x8003" in out_ct_lost
    assert "45.0 V test write was already sent" in str(exc_ct_lost.value.code)

    # 3a) NEON-R18-1: power-overcurrent-test post-write BusError with stored=20.0 != 10.0 -> NOTE printed, state kept
    sf_oc = tmp_path / "bench-oc-owed"
    t[0] = 0.0
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_oc)
    monkeypatch.setattr(
        bench, "SocketCanBus", lambda ch: PostWriteFailBus(stored_clamp=48.0, stored_oc=20.0, fail_post_read=True)
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-overcurrent-test", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_oc_owed:
        bench.main()
    out_oc_owed = capsys.readouterr().out
    assert sf_oc.exists() and "NOTE:" in out_oc_owed and "10 A" in out_oc_owed
    assert "WARNING:" not in out_oc_owed
    assert "10 A test write was already sent" in str(exc_oc_owed.value.code)
    assert "ENOBUFS on post-write readback" in str(exc_oc_owed.value.code)

    # 3b) NEON-R18-1: power-overcurrent-test post-write BusError with stored=None -> WARNING printed naming 0x8001
    t[0] = 0.0
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "bench-oc-lost")
    monkeypatch.setattr(
        bench, "SocketCanBus", lambda ch: PostWriteFailBus(stored_clamp=48.0, stored_oc=None, fail_post_read=True)
    )
    monkeypatch.setattr("sys.argv", ["bench", "power-overcurrent-test", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_oc_lost:
        bench.main()
    out_oc_lost = capsys.readouterr().out
    assert "WARNING:" in out_oc_lost and "0x8001" in out_oc_lost
    assert "10 A test write was already sent" in str(exc_oc_lost.value.code)







def test_limit_torque_test_writes_reads_back_restores_and_never_saves() -> None:  # CARBON-7, tk1-ctrl-16
    import struct

    el05 = ACTUATORS["EL05"]

    class _LimitBus:
        def __init__(self, motor_id: int, *, initial: float = 6.0, honour_write: bool = True, silent: bool = False) -> None:
            self.motor_id = motor_id
            self.limit = initial
            self.honour_write = honour_write
            self.silent = silent
            self.t = 0.0
            self.sent: list[Frame] = []
            self.rx: list[Frame] = []

        def now(self) -> float:
            return self.t

        def sleep(self, seconds: float) -> None:
            self.t += seconds

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            if self.silent:
                return
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.STOP:
                fb = rs.Feedback(self.motor_id, 0.0, 0.0, 0.0, 25.0, rs.Mode.RESET, ())
                self.rx.append(rs.feedback(bench.HOST_CAN_ID, fb, el05.can))
            elif kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE and self.honour_write:
                    self.limit = float(val)
            elif kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    packed = struct.pack("<f", self.limit)
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2x", index) + packed))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # 1. Actuator honours volatile 0x700B write: read-back matches, original limit is restored, never SAVE
    bus = _LimitBus(31, initial=6.0, honour_write=True)
    res = bench.check_limit_torque(bus, 31, el05, 3.0, bus.now, bus.sleep)
    assert res.took and res.before == pytest.approx(6.0) and res.read_back == pytest.approx(3.0)
    assert bus.limit == pytest.approx(6.0), "volatile check must restore the prior limit"
    assert rs.Type.SAVE not in [f.can_id >> 24 for f in bus.sent]

    # 2. Drive ignores 0x700B write: reported as NOT TAKEN
    ignored = _LimitBus(31, initial=6.0, honour_write=False)
    res_bad = bench.check_limit_torque(ignored, 31, el05, 3.0, ignored.now, ignored.sleep)
    assert not res_bad.took and res_bad.read_back == pytest.approx(6.0)

    # 3. Silent actuator refuses before writing anything
    silent = _LimitBus(31, silent=True)
    with pytest.raises(RuntimeError, match="did not answer"):
        bench.check_limit_torque(silent, 31, el05, 3.0, silent.now, silent.sleep)
    assert [f.can_id >> 24 for f in silent.sent] == [rs.Type.STOP]

    # 4. CARBON-R2-4: pre-read timeout (before=None) MUST abort without writing 0x700B
    class _DropFirstReadBus(_LimitBus):
        def __init__(self, motor_id: int) -> None:
            super().__init__(motor_id, initial=6.0, honour_write=True)
            self.reads = 0

        def send(self, frame: Frame) -> None:
            if frame.can_id >> 24 == rs.Type.READ_PARAM:
                self.reads += 1
                if self.reads == 1:
                    self.sent.append(frame)
                    return
            super().send(frame)

    drop_pre = _DropFirstReadBus(31)
    with pytest.raises(RuntimeError, match="initial LIMIT_TORQUE"):
        bench.check_limit_torque(drop_pre, 31, el05, 3.0, drop_pre.now, drop_pre.sleep)
    assert rs.Type.WRITE_PARAM not in [f.can_id >> 24 for f in drop_pre.sent], "must not write 0x700B when pre-read fails"

    # 5. CARBON-R2-4: failed restore read-back MUST raise loudly so SAVE cannot persist test cap
    class _DropRestoreWriteBus(_LimitBus):
        def __init__(self, motor_id: int) -> None:
            super().__init__(motor_id, initial=6.0, honour_write=True)
            self.writes = 0

        def send(self, frame: Frame) -> None:
            if frame.can_id >> 24 == rs.Type.WRITE_PARAM:
                self.writes += 1
                if self.writes >= 2:
                    self.sent.append(frame)
                    return  # drop the restore write
            super().send(frame)

    drop_restore = _DropRestoreWriteBus(31)
    with pytest.raises(RuntimeError, match="0x700B.*NOT RESTORED.*restore failed.*Power-cycle"):
        bench.check_limit_torque(drop_restore, 31, el05, 3.0, drop_restore.now, drop_restore.sleep)

    # 5b. OPUS-R2-4 & OPUS-R3-8: original prior values outside (0, peak] (e.g. factory default 7.0 or 0.0) are restored verbatim
    for initial_val in (7.0, 0.0):
        ext_bus = _LimitBus(31, initial=initial_val, honour_write=True)
        res_ext = bench.check_limit_torque(ext_bus, 31, el05, 3.0, ext_bus.now, ext_bus.sleep)
        assert res_ext.took and res_ext.before == pytest.approx(initial_val)
        assert not hasattr(res_ext, "restored")
        assert ext_bus.limit == pytest.approx(initial_val), f"prior 0x700B={initial_val} was not restored"

    # 6. CARBON-R2-4: set_zero with known actuator restores LIMIT_TORQUE=peak_torque before CAN_TIMEOUT=0 and SAVE
    rig_z = Rig(14, RS03)
    bench.set_zero(rig_z.bus, 14, rig_z.now, rig_z.advance, actuator=RS03)
    z_writes = [rs.parse_param(f)[1:] for f in rig_z.bus.sent if f.can_id >> 24 == rs.Type.WRITE_PARAM]
    assert (rs.Param.LIMIT_TORQUE, pytest.approx(RS03.peak_torque)) in z_writes
    assert z_writes[-1] == (rs.Param.CAN_TIMEOUT, 0)

    # 7. Invalid torque bounds, CLI wiring, and RAM-echo vs MIT documentation
    for bad in (0.0, -1.0, math.nan, el05.peak_torque + 1.0):
        with pytest.raises(ValueError):
            bench.check_limit_torque(bus, 31, el05, bad, bus.now, bus.sleep)
    parser = bench.build_parser()
    args = parser.parse_args(["limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "3.0"])
    bench.check_args(parser, args)
    assert args.action in bench.CLAIMS and "limit-torque-test" in bench.__doc__
    assert "RAM" in (bench.check_limit_torque.__doc__ or "") and "MIT" in (bench.check_limit_torque.__doc__ or "")
    c4_row = next(line for line in (REPO / "docs" / "build.md").read_text().splitlines() if line.startswith("| C4 "))
    assert "limit-torque-test" in c4_row and "hold --clamped" in c4_row and "--drive-limit" in c4_row
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "99"]))


def test_opus_r2_4_and_r2_5_mit_drive_limit_enforcement_and_cli_restore_exit(monkeypatch, capsys) -> None:
    """OPUS-R2-4 & OPUS-R2-5:
    1. `hold --clamped --drive-limit L` writes volatile 0x700B=L, confirms read-back, runs MIT hold commanding >= _min_drive_limit_torque(L),
       reports ENFORCED when the drive clips MIT output at L and NOT ENFORCED when the drive stores 0x700B but ignores
       it under MIT Type.CONTROL, and ALWAYS restores 0x700B without SAVE.
    2. `limit-torque-test` CLI exits non-zero with 'NOT RESTORED' / 'Power-cycle' on dropped restore, and prints
       'register accepted (does not show MIT enforcement)' on success."""
    import struct

    from sim.actuator import SimActuator

    el05 = ACTUATORS["EL05"]

    class _EnforcementBus:
        """SimActuator + 0x700B volatile RAM register that optionally enforces MIT torque clipping."""

        def __init__(
            self,
            motor_id: int,
            actuator,
            *,
            initial_limit: float = 6.0,
            enforce_mit: bool = False,
            drop_restore: bool = False,
        ) -> None:
            self.motor_id = motor_id
            self.actuator = actuator
            self.node = SimActuator(motor_id, actuator)
            self.limit = initial_limit
            self.enforce_mit = enforce_mit
            self.drop_restore = drop_restore
            self.limit_writes = 0
            self.t = 0.0
            self.sent: list[Frame] = []
            self.rx: list[Frame] = []

        def now(self) -> float:
            return self.t

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)
            self.node.output_torque(self.t)
            if self.enforce_mit:
                self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.limit_writes += 1
                    if not (self.drop_restore and self.limit_writes >= 2):
                        self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    if not self.enforce_mit:
                        # Model firmware that stores 0x700B in RAM without clamping MIT Type.CONTROL torque.
                        self.node.torque_limit = self.actuator.peak_torque
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    packed = struct.pack("<f", self.limit)
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2x", index) + packed))
                    return
            if kind == rs.Type.CONTROL:
                self.node.output_torque(self.t)
                if self.enforce_mit:
                    self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))
            replies = self.node.handle(frame)
            if kind == rs.Type.CONTROL:
                self.node.output_torque(self.t)
                if self.enforce_mit:
                    self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))
                replies = [self.node._feedback()]
            self.rx.extend(replies)

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # 1a. Drive stores 0x700B in RAM but IGNORES it under MIT Type.CONTROL -> NOT ENFORCED, restores 0x700B, never SAVE
    bus_ignore = _EnforcementBus(31, el05, initial_limit=7.0, enforce_mit=False)
    rows_ig, verdict_ig = bench.run_drive_limit_hold(
        bus_ignore, 31, el05, 1.8, 1.0, 6.0, now=bus_ignore.now, sleep_until=bus_ignore.sleep_until
    )
    assert rows_ig and "NOT ENFORCED" in verdict_ig, verdict_ig
    assert bus_ignore.limit == pytest.approx(7.0), "must restore exact prior 0x700B even if > peak"
    assert rs.Type.SAVE not in [f.can_id >> 24 for f in bus_ignore.sent]

    # 1b. Drive clips MIT Type.CONTROL torque at 0x700B -> ENFORCED, restores 0x700B, never SAVE
    bus_clip = _EnforcementBus(31, el05, initial_limit=6.0, enforce_mit=True)
    rows_cl, verdict_cl = bench.run_drive_limit_hold(
        bus_clip, 31, el05, 1.8, 1.0, 6.0, now=bus_clip.now, sleep_until=bus_clip.sleep_until
    )
    assert rows_cl and verdict_cl.startswith("ENFORCED"), verdict_cl
    assert bus_clip.limit == pytest.approx(6.0)
    assert rs.Type.SAVE not in [f.can_id >> 24 for f in bus_clip.sent]

    # 1c. Dropped restore after enforcement hold raises loudly with NOT RESTORED / Power-cycle
    bus_bad_restore = _EnforcementBus(31, el05, initial_limit=6.0, enforce_mit=True, drop_restore=True)
    with pytest.raises(RuntimeError, match="0x700B.*NOT RESTORED.*Power-cycle"):
        bench.run_drive_limit_hold(
            bus_bad_restore, 31, el05, 1.8, 1.0, 6.0, now=bus_bad_restore.now, sleep_until=bus_bad_restore.sleep_until
        )

    # 2. CLI parser checks for --drive-limit
    parser = bench.build_parser()
    ok_args = parser.parse_args(
        ["hold", "--id", "33", "--model", "EL05", "--torque", "1.8", "--clamped", "--drive-limit", "1.0", "--seconds", "6"]
    )
    bench.check_args(parser, ok_args)
    for bad_argv in (
        ["hold", "--id", "33", "--model", "EL05", "--torque", "1.8", "--drive-limit", "1.0"],  # missing --clamped
        ["hold", "--id", "33", "--model", "EL05", "--torque", "1.2", "--clamped", "--drive-limit", "1.0"],  # < min torque
        ["hold", "--id", "33", "--model", "EL05", "--torque", "1.8", "--clamped", "--drive-limit", "99"],  # > peak
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(bad_argv))

    # 3. CLI main() for limit-torque-test: prints honest RAM verdict on success and raises SystemExit on dropped restore
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [33])
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)

    ok_bus = _EnforcementBus(33, el05, initial_limit=6.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: ok_bus)
    monkeypatch.setattr("sys.argv", ["bench", "limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "3.0"])
    bench.main()
    out_ok = capsys.readouterr().out
    assert "register accepted (does not show MIT enforcement)" in out_ok, out_ok
    assert "no clamped" in out_ok.lower() and "--torque >=" not in out_ok, out_ok

    fail_bus = _EnforcementBus(33, el05, initial_limit=6.0, drop_restore=True)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: fail_bus)
    monkeypatch.setattr("sys.argv", ["bench", "limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "3.0"])
    with pytest.raises(SystemExit, match="0x700B.*NOT RESTORED.*Power-cycle"):
        bench.main()


def test_neon_r3_2_and_carbon_r3_2_r3_3_drive_limit_tol_zero_reset_and_restore_masking(
    monkeypatch, tmp_path
) -> None:
    """NEON-R3-2, CARBON-R3-2, CARBON-R3-3:
    1. NEON-R3-2: drive_limit_summary / check_args / run_drive_limit_hold must never let the fixed 0.15 N·m floor
       swallow unclamped torque for small --drive-limit (< 0.45 N·m, e.g. 0.20 / 0.30 N·m on EL05).
    2. CARBON-R3-2: `sysid.bench zero --channel can0 --id <known>` infers the robot joint's actuator and resets
       0x700B LIMIT_TORQUE to peak_torque before SAVE; unknown IDs require --model; mismatched --model is refused.
    3. CARBON-R3-3: run_drive_limit_hold preserves ProfileStopped.rows (--out CSV) and reports BOTH primary fault
       and restore failure when actuator dies mid-hold; zero-plateau --seconds <= 4 is refused upfront."""
    import struct

    from sim.actuator import SimActuator
    from spec.actuators import RS00, RS02

    el05 = ACTUATORS["EL05"]
    parser = bench.build_parser()

    # 1. NEON-R3-2: small --drive-limit 0.20 with --torque 0.30 (and 0.45 / 0.675) must be refused and NEVER ENFORCED
    for bad_argv in (
        ["hold", "--id", "33", "--model", "EL05", "--torque", "0.30", "--clamped", "--drive-limit", "0.20", "--seconds", "10"],
        ["hold", "--id", "33", "--model", "EL05", "--torque", "0.675", "--clamped", "--drive-limit", "0.45", "--seconds", "10"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(bad_argv))

    rows_unclamped = [(t / 10.0, 0.30, 0.0, 0.0, 0.30, 25.0) for t in range(0, 101)]
    verdict_small = bench.drive_limit_summary(rows_unclamped, 0.30, 0.20, 10.0)
    assert verdict_small.startswith("INCONCLUSIVE"), verdict_small
    assert "ENFORCED" not in verdict_small.split(":")[0], verdict_small

    with pytest.raises(ValueError, match="drive-limit|limit|tol"):
        bench.run_drive_limit_hold(LocalBus([SimActuator(33, el05)]), 33, el05, 0.30, 0.20, 10.0)

    # Valid small drive-limit with sufficient headroom (0.20 + 2.5*0.15 = 0.575 -> 0.60 N·m) passes check_args
    bench.check_args(
        parser,
        parser.parse_args(
            ["hold", "--id", "33", "--model", "EL05", "--torque", "0.60", "--clamped", "--drive-limit", "0.20", "--seconds", "10"]
        ),
    )

    # 2. CARBON-R3-2: `zero --channel can0 --id <ID>` (no --model) infers robot actuator & resets 0x700B before SAVE
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    for motor_id, expected_act in ((31, RS02), (33, el05), (19, RS00)):
        node = SimActuator(motor_id, expected_act)
        bus = LocalBus([node])
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, b=bus: b)
        monkeypatch.setattr("sys.argv", ["bench", "zero", "--channel", "can0", "--id", str(motor_id)])
        bench.main()
        kinds = [f.can_id >> 24 for f in bus.sent]
        save_idx = kinds.index(rs.Type.SAVE)
        limit_writes = [
            (i, rs.parse_param(f)[2])
            for i, f in enumerate(bus.sent)
            if f.can_id >> 24 == rs.Type.WRITE_PARAM and rs.parse_param(f)[1] == rs.Param.LIMIT_TORQUE
        ]
        assert limit_writes, f"zero --id {motor_id} skipped LIMIT_TORQUE reset before SAVE"
        assert limit_writes[0][0] < save_idx
        assert limit_writes[0][1] == pytest.approx(expected_act.peak_torque)

    # Unknown ID without --model is refused; with --model it resets 0x700B; mismatched --model for known ID is refused
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["zero", "--channel", "can0", "--id", "127"]))
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args(["zero", "--channel", "can0", "--id", "31", "--model", "EL05"]))
    bench.check_args(parser, parser.parse_args(["zero", "--channel", "can0", "--id", "127", "--model", "EL05"]))

    # 3a. CARBON-R3-3: zero-plateau --seconds <= 4 rejected upfront for --drive-limit
    for bad_sec in ("4", "4.0", "4.5", "2"):
        with pytest.raises(SystemExit):
            bench.check_args(
                parser,
                parser.parse_args(
                    ["hold", "--id", "33", "--model", "EL05", "--torque", "1.8", "--clamped", "--drive-limit", "1.0", "--seconds", bad_sec]
                ),
            )
    with pytest.raises(ValueError, match="seconds"):
        bench.run_drive_limit_hold(LocalBus([SimActuator(33, el05)]), 33, el05, 1.8, 1.0, 4.0)

    # 3b. CARBON-R3-3: mid-hold disconnect / e-stop must preserve ProfileStopped.rows CSV AND report BOTH causes
    class _DieMidHoldBus:
        def __init__(self, motor_id: int, actuator, die_after_controls: int = 20) -> None:
            self.motor_id = motor_id
            self.node = SimActuator(motor_id, actuator)
            self.limit = actuator.peak_torque
            self.controls = 0
            self.die_after = die_after_controls
            self.dead = False
            self.t = 0.0
            self.rx: list[Frame] = []

        def now(self) -> float:
            return self.t

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            if self.dead:
                return
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            if kind == rs.Type.CONTROL:
                self.controls += 1
                if self.controls > self.die_after:
                    self.dead = True
                    return
            self.rx.extend(self.node.handle(frame))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    die_bus = _DieMidHoldBus(33, el05, die_after_controls=25)
    with pytest.raises(bench.ProfileStopped) as exc_info:
        bench.run_drive_limit_hold(
            die_bus, 33, el05, 1.8, 1.0, 6.0, now=die_bus.now, sleep_until=die_bus.sleep_until
        )
    assert exc_info.value.rows, "ProfileStopped.rows was lost when _restore_limit_torque also failed"
    msg = str(exc_info.value)
    assert "stopped answering" in msg, f"primary ProfileStopped reason masked: {msg}"
    assert "NOT RESTORED" in msg and "Power-cycle" in msg, f"restore failure missing: {msg}"

    # Verify CLI main() writes --out CSV and exits non-zero reporting both causes
    out_csv = tmp_path / "mid_hold_abort.csv"
    die_bus_cli = _DieMidHoldBus(33, el05, die_after_controls=25)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: die_bus_cli)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [33])
    monkeypatch.setattr(bench.time, "monotonic", die_bus_cli.now)
    orig_rdlh = bench.run_drive_limit_hold
    monkeypatch.setattr(
        bench,
        "run_drive_limit_hold",
        lambda b, mid, act, trq, lim, sec: orig_rdlh(b, mid, act, trq, lim, sec, now=b.now, sleep_until=b.sleep_until),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "bench",
            "hold",
            "--channel",
            "can0",
            "--id",
            "33",
            "--model",
            "EL05",
            "--torque",
            "1.8",
            "--clamped",
            "--drive-limit",
            "1.0",
            "--seconds",
            "6",
            "--out",
            str(out_csv),
        ],
    )
    with pytest.raises(SystemExit) as sys_exc:
        bench.main()
    assert out_csv.exists() and len(out_csv.read_text().splitlines()) > 5
    assert "stopped answering" in str(sys_exc.value) and "NOT RESTORED" in str(sys_exc.value)


def test_opus_r3_2_restore_errors_and_csv_preservation(monkeypatch, tmp_path, capsys) -> None:
    """OPUS-R3-2 & OPUS-R3-6(f):
    1. Every _restore_limit_torque failure (BusError on write, rs.ReadFailed on read-back, dropped write, or
       KeyboardInterrupt) surfaces 'NOT RESTORED ... Power-cycle' — never an uncaught BusError or bare ReadFailed.
    2. run_drive_limit_hold and CLI main() `hold --clamped --drive-limit --out` cover success, fault + good restore,
       fault + failed restore (dropped/BusError/ReadFailed/KeyboardInterrupt), and completed hold + failed restore,
       preserving and writing the CSV rows in every case."""
    import struct

    from lowlevel.bus import BusError

    el05 = ACTUATORS["EL05"]

    class _ConfigurableLimitBus:
        def __init__(
            self,
            motor_id: int,
            actuator,
            *,
            initial_limit: float = 6.0,
            enforce_mit: bool = True,
            fault_after_controls: int | None = None,
            restore_mode: str = "ok",
        ) -> None:
            self.motor_id = motor_id
            self.actuator = actuator
            self.node = SimActuator(motor_id, actuator)
            self.limit = initial_limit
            self.enforce_mit = enforce_mit
            self.fault_after_controls = fault_after_controls
            self.restore_mode = restore_mode
            self.limit_writes = 0
            self.limit_reads = 0
            self.controls = 0
            self.t = 0.0
            self.sent: list[Frame] = []
            self.rx: list[Frame] = []

        def now(self) -> float:
            return self.t

        def sleep(self, dt: float) -> None:
            self.t += dt

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)
            self.node.output_torque(self.t)
            if self.enforce_mit:
                self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.limit_writes += 1
                    if self.limit_writes >= 2:
                        if self.restore_mode == "bus_error":
                            raise BusError("can0: [Errno 105] No buffer space available")
                        if self.restore_mode == "interrupt":
                            raise KeyboardInterrupt
                        if self.restore_mode == "drop_write":
                            return
                    self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    self.limit_reads += 1
                    if self.limit_reads >= 3 and self.restore_mode == "read_failed":
                        ident = (rs.Type.READ_PARAM << 24) | (0x01 << 16) | (self.motor_id << 8) | bench.HOST_CAN_ID
                        self.rx.append(Frame(ident, struct.pack("<H2x4x", index)))
                        return
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            if kind == rs.Type.CONTROL:
                self.controls += 1
                if self.fault_after_controls is not None and self.controls == self.fault_after_controls:
                    self.node.faults.add("overtemperature")
                self.node.output_torque(self.t)
                if self.enforce_mit:
                    self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))
            replies = self.node.handle(frame)
            if kind == rs.Type.CONTROL:
                self.node.output_torque(self.t)
                if self.enforce_mit:
                    self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))
                replies = [self.node._feedback()]
            self.rx.extend(replies)

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # 1. check_limit_torque restore failures: BusError, ReadFailed, KeyboardInterrupt
    for mode in ("bus_error", "read_failed", "drop_write"):
        b = _ConfigurableLimitBus(31, el05, restore_mode=mode)
        with pytest.raises(RuntimeError, match="NOT RESTORED.*Power-cycle"):
            bench.check_limit_torque(b, 31, el05, 3.0, b.now, b.sleep)

    b_int = _ConfigurableLimitBus(31, el05, restore_mode="interrupt")
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        bench.check_limit_torque(b_int, 31, el05, 3.0, b_int.now, b_int.sleep)
    err_text = capsys.readouterr().err
    assert "NOT RESTORED" in err_text and "Power-cycle" in err_text, err_text

    # 2. CLI main() limit-torque-test catches BusError & ReadFailed with NOT RESTORED / Power-cycle
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [33])
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    for mode in ("bus_error", "read_failed", "drop_write"):
        b_cli = _ConfigurableLimitBus(33, el05, restore_mode=mode)
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, bus=b_cli: bus)
        monkeypatch.setattr("sys.argv", ["bench", "limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "3.0"])
        with pytest.raises(SystemExit, match="NOT RESTORED.*Power-cycle"):
            bench.main()

    # 3. CLI main() hold --clamped --drive-limit --out covers success, fault + good restore,
    #    fault + failed restore (drop/BusError/ReadFailed/KeyboardInterrupt), and completed hold + failed restore
    orig_rdlh = bench.run_drive_limit_hold

    def run_cli_hold(bus: _ConfigurableLimitBus, out_csv: Path) -> None:
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch: bus)
        monkeypatch.setattr(
            bench,
            "run_drive_limit_hold",
            lambda b, mid, act, trq, lim, sec: orig_rdlh(b, mid, act, trq, lim, sec, now=b.now, sleep_until=b.sleep_until),
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "bench",
                "hold",
                "--channel",
                "can0",
                "--id",
                "33",
                "--model",
                "EL05",
                "--torque",
                "1.8",
                "--clamped",
                "--drive-limit",
                "1.0",
                "--seconds",
                "6",
                "--out",
                str(out_csv),
            ],
        )
        bench.main()

    # 3a. Success
    csv_ok = tmp_path / "hold_ok.csv"
    bus_ok = _ConfigurableLimitBus(33, el05, enforce_mit=True, restore_mode="ok")
    capsys.readouterr()
    run_cli_hold(bus_ok, csv_ok)
    out_ok = capsys.readouterr().out
    assert "ENFORCED MIT 0x700B" in out_ok and bus_ok.limit == pytest.approx(6.0)
    assert csv_ok.exists() and len(csv_ok.read_text().splitlines()) > 100

    # 3b. Fault + good restore
    csv_flt_ok = tmp_path / "hold_fault_ok.csv"
    bus_flt_ok = _ConfigurableLimitBus(33, el05, fault_after_controls=30, restore_mode="ok")
    with pytest.raises(SystemExit) as exc_flt_ok:
        run_cli_hold(bus_flt_ok, csv_flt_ok)
    assert "overtemperature" in str(exc_flt_ok.value) and "NOT RESTORED" not in str(exc_flt_ok.value)
    assert bus_flt_ok.limit == pytest.approx(6.0)
    assert csv_flt_ok.exists() and len(csv_flt_ok.read_text().splitlines()) > 10

    # 3c. Fault + EVERY restore failure mode (drop_write, bus_error, read_failed)
    for mode in ("drop_write", "bus_error", "read_failed"):
        csv_flt_bad = tmp_path / f"hold_fault_{mode}.csv"
        bus_flt_bad = _ConfigurableLimitBus(33, el05, fault_after_controls=30, restore_mode=mode)
        with pytest.raises(SystemExit) as exc_flt_bad:
            run_cli_hold(bus_flt_bad, csv_flt_bad)
        msg = str(exc_flt_bad.value)
        assert "overtemperature" in msg, (mode, msg)
        assert "NOT RESTORED" in msg and "Power-cycle" in msg, (mode, msg)
        assert csv_flt_bad.exists() and len(csv_flt_bad.read_text().splitlines()) > 10, (mode, "CSV lost")

    # 3d. Completed hold (no fault) + EVERY restore failure mode still writes CSV and prints NOT RESTORED / Power-cycle
    for mode in ("drop_write", "bus_error", "read_failed"):
        csv_done_bad = tmp_path / f"hold_done_{mode}.csv"
        bus_done_bad = _ConfigurableLimitBus(33, el05, fault_after_controls=None, restore_mode=mode)
        with pytest.raises(SystemExit) as exc_done_bad:
            run_cli_hold(bus_done_bad, csv_done_bad)
        msg = str(exc_done_bad.value)
        assert "NOT RESTORED" in msg and "Power-cycle" in msg, (mode, msg)
        assert csv_done_bad.exists() and len(csv_done_bad.read_text().splitlines()) > 100, (mode, "CSV lost")

    # 3e. Fault + KeyboardInterrupt during restore prints loud Power-cycle warning, writes CSV, and re-raises
    csv_flt_int = tmp_path / "hold_fault_interrupt.csv"
    bus_flt_int = _ConfigurableLimitBus(33, el05, fault_after_controls=30, restore_mode="interrupt")
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        run_cli_hold(bus_flt_int, csv_flt_int)
    err_int = capsys.readouterr().err
    assert "NOT RESTORED" in err_int and "Power-cycle" in err_int, err_int
    assert csv_flt_int.exists() and len(csv_flt_int.read_text().splitlines()) > 10


def test_opus_r3_3_zero_reads_back_limit_torque_before_save(monkeypatch) -> None:
    """OPUS-R3-3:
    1. set_zero reads 0x700B back after writing peak_torque and BEFORE sending SAVE; on a write-ignoring drive,
       ReadFailed, or dropped read-back, it raises ZeroFailed and sends NO SAVE.
    2. CLI `zero --channel can0 --id 14` and `zero --channel can0 --id 14 --model RS03` write & verify LIMIT_TORQUE
       before SAVE.
    3. docs/build.md C3 row honestly documents zero's 0x700B reset."""
    import struct

    el05 = ACTUATORS["EL05"]

    # 1a. Drive holding stale 3.0 N·m test cap that ignores WRITE_PARAM(LIMIT_TORQUE) -> ZeroFailed, NO SAVE
    class _IgnoreLimitWriteBus(LocalBus):
        def __init__(self, node: SimActuator, *, initial_limit: float = 3.0, mode: str = "ignore_write") -> None:
            super().__init__([node])
            self.node = node
            self.limit = initial_limit
            self.mode = mode

        def send(self, frame: Frame) -> None:
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest == self.node.motor_id and kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.sent.append(frame)
                    if self.mode != "ignore_write":
                        self.limit = float(val)
                    self._inbox.append(self.node._feedback())
                    return
            if dest == self.node.motor_id and kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    self.sent.append(frame)
                    if self.mode == "read_none":
                        return
                    if self.mode == "read_failed":
                        ident = (rs.Type.READ_PARAM << 24) | (0x01 << 16) | (self.node.motor_id << 8) | bench.HOST_CAN_ID
                        self._inbox.append(Frame(ident, struct.pack("<H2x4x", index)))
                        return
                    ident = (rs.Type.READ_PARAM << 24) | (self.node.motor_id << 8) | bench.HOST_CAN_ID
                    self._inbox.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            super().send(frame)

    for fail_mode in ("ignore_write", "read_none", "read_failed"):
        clock = [0.0]
        bus = _IgnoreLimitWriteBus(SimActuator(33, el05), initial_limit=3.0, mode=fail_mode)
        with pytest.raises(bench.ZeroFailed, match="LIMIT_TORQUE.*0x700B.*SAVE not sent"):
            bench.set_zero(bus, 33, lambda c=clock: c[0], lambda dt, c=clock: c.__setitem__(0, c[0] + dt), actuator=el05)
        kinds = [f.can_id >> 24 for f in bus.sent]
        assert rs.Type.SAVE not in kinds, f"{fail_mode}: sent SAVE despite unverified 0x700B"
        assert rs.Type.SET_ZERO not in kinds, f"{fail_mode}: sent SET_ZERO despite unverified 0x700B"

    # 2. CLI `zero --id 14 --model RS03` and `zero --id 14` write LIMIT_TORQUE and read it back BEFORE SAVE
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    for argv in (
        ["bench", "zero", "--channel", "can0", "--id", "14"],
        ["bench", "zero", "--channel", "can0", "--id", "14", "--model", "RS03"],
    ):
        node = SimActuator(14, RS03)
        bus = LocalBus([node])
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, b=bus: b)
        monkeypatch.setattr("sys.argv", argv)
        bench.main()
        kinds = [f.can_id >> 24 for f in bus.sent]
        save_idx = kinds.index(rs.Type.SAVE)
        limit_write_idxs = [
            i
            for i, f in enumerate(bus.sent)
            if f.can_id >> 24 == rs.Type.WRITE_PARAM and rs.parse_param(f)[1] == rs.Param.LIMIT_TORQUE
        ]
        limit_read_idxs = [
            i
            for i, f in enumerate(bus.sent)
            if f.can_id >> 24 == rs.Type.READ_PARAM and struct.unpack_from("<H", f.data)[0] == rs.Param.LIMIT_TORQUE
        ]
        assert limit_write_idxs and limit_read_idxs, argv
        assert limit_write_idxs[0] < limit_read_idxs[0] < save_idx, (argv, limit_write_idxs, limit_read_idxs, save_idx)

    # 3. docs/build.md C3 row honestly mentions 0x700B / LIMIT_TORQUE reset on zero
    c3_row = next(line for line in (REPO / "docs" / "build.md").read_text().splitlines() if line.startswith("| C3 "))
    assert "0x700B" in c3_row and "LIMIT_TORQUE" in c3_row, "C3 row must honestly note zero's 0x700B reset"


def test_opus_r3_4_and_r3_6_and_r3_8_drive_limit_and_vacuous_check_guards() -> None:
    """OPUS-R3-4, OPUS-R3-6(a,b,c,e), OPUS-R3-8:
    - OPUS-R3-4: non-enforcing drive with L in {0.2, 0.3, 0.5} and k in {0.85, 1.0} never produces ENFORCED.
    - OPUS-R3-6(a): run_drive_limit_hold with pre-read None, NaN, or ReadFailed raises and sends no WRITE_PARAM.
    - OPUS-R3-6(b): drive ignoring 0x700B write raises 'did not accept', sends no ENABLE, and attempts restore.
    - OPUS-R3-6(c): run_drive_limit_hold(torque < required) raises ValueError before sending any frame.
    - OPUS-R3-6(e): drive_limit_summary with mean < L - tol returns INCONCLUSIVE.
    - OPUS-R3-8: check_limit_torque refuses vacuous limit == before with zero WRITE_PARAM; dead restore/restored gone."""
    import inspect
    import struct

    el05 = ACTUATORS["EL05"]
    parser = bench.build_parser()

    # OPUS-R3-4: L in {0.2, 0.3, 0.5}, k in {0.85, 1.0} -> NEVER ENFORCED
    for limit in (0.2, 0.3, 0.5):
        old_asked = 1.5 * limit
        with pytest.raises(SystemExit):
            bench.check_args(
                parser,
                parser.parse_args(
                    ["hold", "--id", "33", "--model", "EL05", "--torque", str(old_asked), "--clamped", "--drive-limit", str(limit), "--seconds", "10"]
                ),
            )
        min_asked = bench._min_drive_limit_torque(limit)
        for k in (0.85, 1.0):
            rows_old = [(t / 10.0, old_asked, 0.0, 0.0, k * old_asked, 25.0) for t in range(0, 101)]
            v_old = bench.drive_limit_summary(rows_old, old_asked, limit, 10.0)
            assert not v_old.startswith("ENFORCED"), (limit, k, old_asked, v_old)
            rows_min = [(t / 10.0, min_asked, 0.0, 0.0, k * min_asked, 25.0) for t in range(0, 101)]
            v_min = bench.drive_limit_summary(rows_min, min_asked, limit, 10.0)
            assert v_min.startswith("NOT ENFORCED"), (limit, k, min_asked, v_min)

    # OPUS-R3-4 wording: ENFORCED message says 'held at mean' rather than contradictory 'under limit'
    rows_enforced = [(t / 10.0, 1.8, 0.0, 0.0, 1.02, 25.0) for t in range(0, 101)]
    v_enf = bench.drive_limit_summary(rows_enforced, 1.8, 1.0, 10.0)
    assert v_enf.startswith("ENFORCED MIT 0x700B") and "held at mean" in v_enf and "under limit" not in v_enf, v_enf

    # OPUS-R3-6(e): mean below L - tol returns INCONCLUSIVE (kills dropping mean floor from ENFORCED)
    rows_low = [(t / 10.0, 1.8, 0.0, 0.0, 0.25, 25.0) for t in range(0, 101)]
    v_low = bench.drive_limit_summary(rows_low, 1.8, 1.0, 10.0)
    assert v_low.startswith("INCONCLUSIVE"), v_low

    # OPUS-R3-6(c): run_drive_limit_hold(torque < required) raises ValueError before anything is sent
    for act, motor_id, trq, lim in ((RS02, 31, 4.0, 3.0), (el05, 33, 0.3, 0.2)):
        empty_bus = LocalBus([SimActuator(motor_id, act)])
        with pytest.raises(ValueError, match="must be at least"):
            bench.run_drive_limit_hold(empty_bus, motor_id, act, trq, lim, 6.0)
        assert not empty_bus.sent, f"frames sent before torque check rejected ({trq} < req for {lim})"

    # Helper bus for OPUS-R3-6(a), OPUS-R3-6(b), and OPUS-R3-8
    class _GuardBus:
        def __init__(self, motor_id: int, *, pre_mode: str = "ok", initial: float = 6.0, honour_write: bool = True) -> None:
            self.motor_id = motor_id
            self.pre_mode = pre_mode
            self.limit = initial
            self.honour_write = honour_write
            self.t = 0.0
            self.sent: list[Frame] = []
            self.rx: list[Frame] = []
            self.reads = 0

        def now(self) -> float:
            return self.t

        def sleep(self, dt: float) -> None:
            self.t += dt

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.STOP:
                fb = rs.Feedback(self.motor_id, 0.0, 0.0, 0.0, 25.0, rs.Mode.RESET, ())
                self.rx.append(rs.feedback(bench.HOST_CAN_ID, fb, el05.can))
            elif kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE and self.honour_write:
                    self.limit = float(val)
            elif kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    self.reads += 1
                    if self.reads == 1 and self.pre_mode == "none":
                        return
                    if self.reads == 1 and self.pre_mode == "read_failed":
                        ident = (rs.Type.READ_PARAM << 24) | (0x01 << 16) | (self.motor_id << 8) | bench.HOST_CAN_ID
                        self.rx.append(Frame(ident, struct.pack("<H2x4x", index)))
                        return
                    val = math.nan if (self.reads == 1 and self.pre_mode == "nan") else self.limit
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, val)))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # OPUS-R3-6(a): run_drive_limit_hold with pre-read None, NaN, or ReadFailed raises and sends no WRITE_PARAM
    for pre_mode, exc_type in (("none", RuntimeError), ("nan", RuntimeError), ("read_failed", rs.ReadFailed)):
        b_pre = _GuardBus(33, pre_mode=pre_mode)
        with pytest.raises(exc_type):
            bench.run_drive_limit_hold(b_pre, 33, el05, 1.8, 1.0, 6.0, now=b_pre.now, sleep_until=b_pre.sleep_until)
        assert rs.Type.WRITE_PARAM not in [f.can_id >> 24 for f in b_pre.sent], pre_mode

    # OPUS-R3-6(b): drive ignoring 0x700B write raises 'did not accept', sends no ENABLE, and attempts restore
    b_ign = _GuardBus(33, initial=6.0, honour_write=False)
    with pytest.raises(RuntimeError, match="did not accept"):
        bench.run_drive_limit_hold(b_ign, 33, el05, 1.8, 1.0, 6.0, now=b_ign.now, sleep_until=b_ign.sleep_until)
    kinds_ign = [f.can_id >> 24 for f in b_ign.sent]
    assert rs.Type.ENABLE not in kinds_ign, "must not enable after 0x700B write was ignored"
    limit_writes_ign = [
        rs.parse_param(f)[2]
        for f in b_ign.sent
        if f.can_id >> 24 == rs.Type.WRITE_PARAM and rs.parse_param(f)[1] == rs.Param.LIMIT_TORQUE
    ]
    assert len(limit_writes_ign) == 2 and limit_writes_ign[0] == pytest.approx(1.0) and limit_writes_ign[1] == pytest.approx(6.0)

    # OPUS-R3-8: vacuous limit == before (or within 0.05 tol) refused with zero WRITE_PARAM; restore/restored removed
    for vacuous_limit in (6.0, 5.97):
        b_vac = _GuardBus(33, initial=6.0, honour_write=False)
        with pytest.raises(ValueError, match="nothing written: pick a --torque different from the current 0x700B"):
            bench.check_limit_torque(b_vac, 33, el05, vacuous_limit, b_vac.now, b_vac.sleep)
        assert rs.Type.WRITE_PARAM not in [f.can_id >> 24 for f in b_vac.sent], vacuous_limit
    assert "restore" not in inspect.signature(bench.check_limit_torque).parameters
    assert not hasattr(bench.LimitTorqueCheck(6.0, 3.0, 3.0), "restored")


def test_neon_r4_1_and_carbon_r4_1_joint_id_model_guard_and_c4_el05_consistency(capsys) -> None:
    """NEON-R4-1 & CARBON-R4-1:
    1. check_args enforces JOINT_BY_CAN_ID model consistency across EVERY CAN actuator subcommand
       (step, sweep, hold, hold --clamped --drive-limit, limit-torque-test, zero, version, read-param)
       and rejects out-of-range --id outside 1..127, while keeping factory/non-joint IDs (e.g. 127, 99) allowed.
    2. Every CLI example in sysid/bench.py's docstring passes check_args and never pairs --id 31 with EL05.
    3. docs/build.md C4 row does not tell the builder to run a clamped-bar hold on EL05 (which has no X01+X02 adapter)."""
    import shlex

    parser = bench.build_parser()

    # 1. Mismatched known robot CAN ID + --model rejected on EVERY CAN subcommand with expected model named
    mismatches = [
        (["step", "--channel", "can0", "--id", "31", "--model", "EL05"], "RS02", "EL05"),
        (["sweep", "--channel", "can0", "--id", "14", "--model", "RS02", "--free-output"], "RS03", "RS02"),
        (["sweep", "--channel", "can0", "--id", "14", "--model", "RS02", "--loaded"], "RS03", "RS02"),
        (["hold", "--channel", "can0", "--id", "31", "--model", "EL05", "--torque", "1.1", "--seconds", "10"], "RS02", "EL05"),
        (
            ["hold", "--channel", "can0", "--id", "31", "--model", "EL05", "--torque", "1.8", "--seconds", "10", "--clamped", "--drive-limit", "1.0"],
            "RS02",
            "EL05",
        ),
        (["hold", "--channel", "can0", "--id", "14", "--model", "RS02", "--torque", "6", "--seconds", "10"], "RS03", "RS02"),
        (["limit-torque-test", "--channel", "can0", "--id", "31", "--model", "EL05", "--torque", "3"], "RS02", "EL05"),
        (["zero", "--channel", "can0", "--id", "31", "--model", "EL05"], "RS02", "EL05"),
        (["version", "--channel", "can0", "--id", "31", "--model", "EL05"], "RS02", "EL05"),
        (["read-param", "--channel", "can0", "--id", "31", "--model", "EL05", "--param", "CAN_TIMEOUT"], "RS02", "EL05"),
        (["step", "--channel", "can0", "--id", "33", "--model", "RS02"], "EL05", "RS02"),
        (["step", "--channel", "can0", "--id", "15", "--model", "RS03"], "RS06", "RS03"),
    ]
    for argv, expected_model, wrong_model in mismatches:
        capsys.readouterr()
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(argv))
        err = capsys.readouterr().err
        assert expected_model in err and wrong_model in err, (argv, err)

    # Out-of-range --id rejected
    for bad_id in ("0", "-1", "128"):
        capsys.readouterr()
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(["step", "--id", bad_id, "--model", "RS02"]))
        assert "1 to 127" in capsys.readouterr().err

    # Factory ID 127, non-joint ID 99, and matching joint IDs still accepted
    for ok_argv in (
        ["step", "--id", "127", "--model", "EL05"],
        ["hold", "--id", "99", "--model", "RS02", "--torque", "4.5", "--seconds", "10", "--clamped", "--drive-limit", "3.0"],
        ["limit-torque-test", "--id", "33", "--model", "EL05", "--torque", "3"],
        ["hold", "--id", "31", "--model", "RS02", "--torque", "4.5", "--seconds", "10", "--clamped", "--drive-limit", "3.0"],
        ["step", "--id", "14", "--model", "RS03"],
        ["step", "--id", "15", "--model", "RS06"],
        ["step", "--id", "34", "--model", "RS00"],
    ):
        bench.check_args(parser, parser.parse_args(ok_argv))

    # 2. Every CLI example in sysid/bench.py docstring passes check_args and has no --id 31 --model EL05
    doc = bench.__doc__ or ""
    assert "--id 31 --model EL05" not in doc
    examples = []
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("uv run python -m sysid.bench "):
            cmd = stripped.removeprefix("uv run python -m sysid.bench ")
            cmd = cmd.split("  (", 1)[0].strip()
            examples.append(shlex.split(cmd))
    assert len(examples) >= 20, f"expected bench docstring examples, got {len(examples)}"
    for argv in examples:
        bench.check_args(parser, parser.parse_args(argv))
    # The clamped drive-limit example must use an actuator that has a clamped-bar bench adapter (not EL05)
    drive_limit_examples = [argv for argv in examples if "--drive-limit" in argv]
    assert drive_limit_examples
    for argv in drive_limit_examples:
        model = argv[argv.index("--model") + 1]
        assert model != "EL05", f"EL05 has no clamped-bar bench adapter: {argv}"

    # 3. docs/build.md C4 row must not instruct an EL05 clamped-bar hold
    c4_row = next(line for line in (REPO / "docs" / "build.md").read_text().splitlines() if line.startswith("| C4 "))
    assert "on EL05" not in c4_row, "C4 must not instruct running hold --clamped --drive-limit on EL05"
    assert "EL05 has no clamped-bar bench adapter" in c4_row
    assert "limit-torque-test" in c4_row and "hold --clamped" in c4_row and "--drive-limit" in c4_row


def test_carbon_r4_2_bus_error_tx_queue_saturation_preserves_csv_rows(monkeypatch, tmp_path) -> None:
    """CARBON-R4-2: SocketCAN's 10-frame TX queue fills in 20 ms (< FEEDBACK_QUIET = 100 ms) when e-stop cuts
    branch power mid-hold. run_profile, run_drive_limit_hold, and run_guarded must catch BusError in the control
    loop AND isolate BusError in finally: cleanup so all recorded CSV rows are preserved, stop/restore warnings
    are surfaced, and --out CSV is written."""
    import struct

    from lowlevel.bus import BusError
    from spec.robot import JOINT_BY_CODE

    class _TxQueueFullBus:
        """Simulates e-stop / branch power cut after N control frames: 10 unacked TX frames fill SocketCAN,
        then every subsequent send() (loop, finally: relaxed/STOP, and 0x700B restore) raises BusError(ENOBUFS)."""

        def __init__(
            self,
            motor_id: int,
            actuator,
            *,
            cut_after_controls: int | None = 50,
            fail_closing_only: bool = False,
            interrupt_after_controls: int | None = None,
            queue_depth: int = 10,
        ) -> None:
            self.motor_id = motor_id
            self.actuator = actuator
            self.node = SimActuator(motor_id, actuator)
            self.limit = actuator.peak_torque
            self.cut_after_controls = cut_after_controls
            self.fail_closing_only = fail_closing_only
            self.interrupt_after_controls = interrupt_after_controls
            self.queue_depth = queue_depth
            self.t = 0.0
            self.rx: list[Frame] = []
            self.controls = 0
            self.unacked = 0
            self.stop_attempts = 0
            self.relaxed_attempts = 0
            self.closed = False

        def now(self) -> float:
            return self.t

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)
            self.node.output_torque(self.t)

        def close(self) -> None:
            self.closed = True

        def send(self, frame: Frame) -> None:
            kind, _, dest = rs.split_identifier(frame.can_id)
            if kind == rs.Type.STOP and self.controls > 0:
                self.stop_attempts += 1
            if kind == rs.Type.CONTROL and frame == rs.relaxed(self.motor_id, self.actuator.can) and self.controls > 0:
                self.relaxed_attempts += 1
            if not self.node.powered:
                self.unacked += 1
                if self.unacked > self.queue_depth:
                    raise BusError("can0: [Errno 105] No buffer space available")
                return
            if self.fail_closing_only and self.controls > 0 and (
                kind == rs.Type.STOP or frame == rs.relaxed(self.motor_id, self.actuator.can)
            ):
                raise BusError("can0: [Errno 105] No buffer space available")
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            if kind == rs.Type.CONTROL and self.node.mode == rs.Mode.RUN:
                self.controls += 1
                if self.interrupt_after_controls is not None and self.controls == self.interrupt_after_controls:
                    self.node.powered = False
                    self.unacked = self.queue_depth  # next send() in finally: raises BusError immediately
                    raise KeyboardInterrupt
                if self.cut_after_controls is not None and self.controls == self.cut_after_controls:
                    self.node.powered = False
                    self.unacked = 1
                    return
            self.node.output_torque(self.t)
            self.rx.extend(self.node.handle(frame))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # 1. Plain run_profile (hold) + CLI --out on mid-hold TX queue saturation
    b_hold = _TxQueueFullBus(14, RS03, cut_after_controls=50)
    with pytest.raises(bench.ProfileStopped) as exc_hold:
        bench.run_profile(
            b_hold, 14, RS03, bench.hold_profile(RS03, 13.0, 10.0), 10.0, now=b_hold.now, sleep_until=b_hold.sleep_until
        )
    assert len(exc_hold.value.rows) >= 40, f"hold rows dropped on BusError: {len(exc_hold.value.rows)}"
    assert "CAN bus error" in str(exc_hold.value) and "No buffer space available" in str(exc_hold.value)
    assert b_hold.relaxed_attempts >= 1 and b_hold.stop_attempts >= 1

    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [14])
    orig_run_profile = bench.run_profile
    csv_hold = tmp_path / "estop_hold.csv"
    b_hold_cli = _TxQueueFullBus(14, RS03, cut_after_controls=50)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: b_hold_cli)
    monkeypatch.setattr(
        bench,
        "run_profile",
        lambda b, mid, act, prof, sec, **kw: orig_run_profile(
            b, mid, act, prof, sec, now=b.now, sleep_until=b.sleep_until, **kw
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["bench", "hold", "--channel", "can0", "--id", "14", "--model", "RS03", "--torque", "13", "--seconds", "10", "--out", str(csv_hold)],
    )
    with pytest.raises(SystemExit, match="STOPPED:.*CAN bus error.*No buffer space available"):
        bench.main()
    assert csv_hold.exists() and len(csv_hold.read_text().splitlines()) > 40
    monkeypatch.setattr(bench, "run_profile", orig_run_profile)

    # 2. run_drive_limit_hold (hold --clamped --drive-limit) + CLI --out on mid-hold TX queue saturation
    b_dl = _TxQueueFullBus(31, RS02, cut_after_controls=50)
    with pytest.raises(bench.ProfileStopped) as exc_dl:
        bench.run_drive_limit_hold(b_dl, 31, RS02, 4.5, 3.0, 10.0, now=b_dl.now, sleep_until=b_dl.sleep_until)
    assert len(exc_dl.value.rows) >= 40, f"drive-limit hold rows dropped on BusError: {len(exc_dl.value.rows)}"
    msg_dl = str(exc_dl.value)
    assert "CAN bus error" in msg_dl and "NOT RESTORED" in msg_dl and "Power-cycle" in msg_dl, msg_dl

    csv_dl = tmp_path / "estop_drive_limit.csv"
    b_dl_cli = _TxQueueFullBus(31, RS02, cut_after_controls=50)
    orig_rdlh = bench.run_drive_limit_hold
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [31])
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: b_dl_cli)
    monkeypatch.setattr(
        bench,
        "run_drive_limit_hold",
        lambda b, mid, act, trq, lim, sec: orig_rdlh(b, mid, act, trq, lim, sec, now=b.now, sleep_until=b.sleep_until),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "bench", "hold", "--channel", "can0", "--id", "31", "--model", "RS02", "--torque", "4.5",
            "--seconds", "10", "--clamped", "--drive-limit", "3.0", "--out", str(csv_dl),
        ],
    )
    with pytest.raises(SystemExit, match="STOPPED:.*CAN bus error.*NOT RESTORED.*Power-cycle"):
        bench.main()
    assert csv_dl.exists() and len(csv_dl.read_text().splitlines()) > 40
    monkeypatch.setattr(bench, "run_drive_limit_hold", orig_rdlh)

    # 3. run_guarded (nudge) + CLI --out on mid-nudge TX queue saturation
    joint = JOINT_BY_CODE["LA1"]
    b_nudge = _TxQueueFullBus(joint.can_id, joint.actuator, cut_after_controls=50)
    rows_n, stopped_n = bench.run_guarded(
        b_nudge, bench.nudge_guard(joint), bench.nudge_angle, 4.0, now=b_nudge.now, sleep_until=b_nudge.sleep_until
    )
    assert len(rows_n) >= 40 and stopped_n is not None
    assert "CAN bus error" in stopped_n and "No buffer space available" in stopped_n
    assert b_nudge.relaxed_attempts >= 1 and b_nudge.stop_attempts >= 1

    # 4. Closing-only BusError (normal run ends, then finally: relaxed/STOP raises BusError) still preserves ALL rows
    b_close_p = _TxQueueFullBus(14, RS03, cut_after_controls=None, fail_closing_only=True)
    with pytest.raises(bench.ProfileStopped) as exc_cp:
        bench.run_profile(
            b_close_p, 14, RS03, bench.hold_profile(RS03, 5.0, 0.2), 0.2, now=b_close_p.now, sleep_until=b_close_p.sleep_until
        )
    assert len(exc_cp.value.rows) >= 90 and "closing CAN stop error" in str(exc_cp.value)
    assert b_close_p.relaxed_attempts >= 1 and b_close_p.stop_attempts >= 1

    b_close_g = _TxQueueFullBus(joint.can_id, joint.actuator, cut_after_controls=None, fail_closing_only=True)
    rows_cg, stopped_cg = bench.run_guarded(
        b_close_g, bench.nudge_guard(joint), bench.nudge_angle, 0.2, now=b_close_g.now, sleep_until=b_close_g.sleep_until
    )
    assert len(rows_cg) >= 90 and stopped_cg is not None and "closing CAN stop error" in stopped_cg
    assert b_close_g.relaxed_attempts >= 1 and b_close_g.stop_attempts >= 1

    # 5. KeyboardInterrupt mid-hold + BusError in finally: preserves 'interrupted' AND all rows
    b_int = _TxQueueFullBus(14, RS03, cut_after_controls=None, interrupt_after_controls=40)
    with pytest.raises(bench.ProfileStopped) as exc_int:
        bench.run_profile(
            b_int, 14, RS03, bench.hold_profile(RS03, 5.0, 4.0), 4.0, now=b_int.now, sleep_until=b_int.sleep_until
        )
    assert len(exc_int.value.rows) >= 35 and "interrupted" in str(exc_int.value)


def test_neon_r4_2_and_carbon_r4_3_drive_limit_hold_refuses_vacuous_or_precapped_before(monkeypatch) -> None:
    """NEON-R4-2 & CARBON-R4-3: run_drive_limit_hold must refuse before sending ANY WRITE_PARAM or ENABLE
    when current 0x700B (`before`) is already at or below `drive_limit + 0.05` or `asked + 0.05`, preventing
    vacuous ENFORCED false positives on write-ignoring firmware and refusing to silently restore a stale low cap."""
    import struct

    class _StaleLimitBus:
        def __init__(self, motor_id: int, actuator, initial_limit: float, *, honour_write: bool = False) -> None:
            self.motor_id = motor_id
            self.actuator = actuator
            self.node = SimActuator(motor_id, actuator)
            self.limit = initial_limit
            self.honour_write = honour_write
            self.t = 0.0
            self.sent: list[Frame] = []
            self.rx: list[Frame] = []

        def now(self) -> float:
            return self.t

        def sleep_until(self, until: float) -> None:
            self.t = max(self.t, until)
            self.node.output_torque(self.t)
            self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            self.sent.append(frame)
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    if self.honour_write:
                        self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            replies = self.node.handle(frame)
            if kind == rs.Type.CONTROL:
                self.node.output_torque(self.t)
                self.node.applied_torque = max(-self.limit, min(self.limit, self.node.applied_torque))
                replies = [self.node._feedback()]
            self.rx.extend(replies)

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    # Every pre-capped / vacuous `before <= asked + 0.05` (covering < drive_limit, == drive_limit, < asked, == asked)
    # must raise ValueError with ZERO WRITE_PARAM and ZERO ENABLE frames sent.
    for initial_limit in (2.0, 3.0, 3.04, 4.0, 4.5, 4.54):
        for honour_write in (False, True):
            bus = _StaleLimitBus(31, RS02, initial_limit, honour_write=honour_write)
            with pytest.raises(ValueError, match="nothing written.*0x700B.*power-cycle"):
                bench.run_drive_limit_hold(bus, 31, RS02, 4.5, 3.0, 6.0, now=bus.now, sleep_until=bus.sleep_until)
            kinds = [f.can_id >> 24 for f in bus.sent]
            assert rs.Type.WRITE_PARAM not in kinds, (initial_limit, honour_write)
            assert rs.Type.ENABLE not in kinds, (initial_limit, honour_write)

    # CLI main() exits cleanly with FAILED and zero WRITE_PARAM frames when pre-capped
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [31])
    b_cli = _StaleLimitBus(31, RS02, 3.0, honour_write=False)
    orig_rdlh = bench.run_drive_limit_hold
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: b_cli)
    monkeypatch.setattr(
        bench,
        "run_drive_limit_hold",
        lambda b, mid, act, trq, lim, sec: orig_rdlh(b, mid, act, trq, lim, sec, now=b.now, sleep_until=b.sleep_until),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["bench", "hold", "--channel", "can0", "--id", "31", "--model", "RS02", "--torque", "4.5", "--seconds", "6", "--clamped", "--drive-limit", "3.0"],
    )
    with pytest.raises(SystemExit, match="FAILED actuator 31:.*nothing written.*0x700B"):
        bench.main()
    assert rs.Type.WRITE_PARAM not in [f.can_id >> 24 for f in b_cli.sent]
    monkeypatch.setattr(bench, "run_drive_limit_hold", orig_rdlh)

    # Healthy initial 0x700B (17.0 N·m peak on RS02) still succeeds cleanly and restores 17.0 N·m
    b_ok = _StaleLimitBus(31, RS02, 17.0, honour_write=True)
    rows_ok, verdict_ok = bench.run_drive_limit_hold(b_ok, 31, RS02, 4.5, 3.0, 6.0, now=b_ok.now, sleep_until=b_ok.sleep_until)
    assert rows_ok and verdict_ok.startswith("ENFORCED MIT 0x700B") and b_ok.limit == pytest.approx(17.0)


def test_neon_r4_3_serial_open_distinguishes_lock_contention_from_open_failures(monkeypatch, tmp_path) -> None:
    """NEON-R4-3: imu-log, servo-scan, and servo-id must distinguish lock contention (EAGAIN/EWOULDBLOCK/EBUSY/
    BlockingIOError -> 'is busy (locked by another process)') from missing/unreadable ports (ENOENT/EACCES ->
    'could not open <path>', never falsely claiming 'is busy')."""
    import errno
    import os

    import serial

    from lowlevel import serial_port

    monkeypatch.setattr(bench, "claim_actuators", lambda: None)

    # 1. Missing port (ENOENT) across imu-log, servo-scan, servo-id: must report 'could not open', NEVER 'is busy'
    missing = str(tmp_path / "no-such-tk1-port")
    for argv in (
        ["bench", "imu-log", "--imu", missing, "--seconds", "1"],
        ["bench", "servo-scan", "--port", missing],
        ["bench", "servo-id", "--port", missing, "--to", "2"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc_info:
            bench.main()
        msg = str(exc_info.value)
        assert f"refused, nothing sent: could not open {missing}" in msg, (argv, msg)
        assert "is busy" not in msg, (argv, msg)
        assert "No such file" in msg or "Errno 2" in msg, (argv, msg)

    # 2. Permission error (EACCES) reports 'could not open', NEVER 'is busy'
    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable-port"
        unreadable.write_bytes(b"")
        unreadable.chmod(0)
        try:
            monkeypatch.setattr("sys.argv", ["bench", "servo-scan", "--port", str(unreadable)])
            with pytest.raises(SystemExit) as exc_acc:
                bench.main()
            msg_acc = str(exc_acc.value)
            assert f"refused, nothing sent: could not open {unreadable}" in msg_acc, msg_acc
            assert "is busy" not in msg_acc, msg_acc
        finally:
            unreadable.chmod(0o600)

    # 3. Real PTY lock contention (EAGAIN) reports 'is busy (locked by another process)'
    master_fd, slave_fd = os.openpty()
    slave_name = os.ttyname(slave_fd)
    try:
        held = serial_port.open_exclusive(slave_name, 115200, timeout=0.01)
        try:
            for argv in (
                ["bench", "imu-log", "--imu", slave_name, "--seconds", "1"],
                ["bench", "servo-scan", "--port", slave_name],
                ["bench", "servo-id", "--port", slave_name, "--to", "2"],
            ):
                monkeypatch.setattr("sys.argv", argv)
                with pytest.raises(SystemExit) as exc_busy:
                    bench.main()
                msg_busy = str(exc_busy.value)
                assert f"refused, nothing sent: {slave_name} is busy" in msg_busy, (argv, msg_busy)
                assert "locked by another process" in msg_busy, (argv, msg_busy)
        finally:
            held.close()
    finally:
        os.close(master_fd)
        os.close(slave_fd)

    # 4. Shared predicate covers EAGAIN, EWOULDBLOCK, EBUSY, BlockingIOError, and exclusive-lock messages
    assert serial_port.is_serial_busy(BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable"))
    assert serial_port.is_serial_busy(serial.SerialException(errno.EBUSY, "Device or resource busy"))
    assert serial_port.is_serial_busy(serial.SerialException("Could not exclusively lock port /dev/ttyUSB0"))
    assert not serial_port.is_serial_busy(serial.SerialException(errno.ENOENT, "No such file or directory"))
    assert not serial_port.is_serial_busy(serial.SerialException(errno.EACCES, "Permission denied"))


def test_opus_r4_5_drive_limit_min_torque_rule_matches_help_advice_and_docs(monkeypatch, capsys) -> None:
    """OPUS-R4-5: help, runtime advice, docstrings, and docs/build.md must state and compute the exact enforced
    minimum torque `_min_drive_limit_torque(L) = max(1.5*L, L + 2.5*max(0.15, 0.10*L))`, never a bare 1.5x rule."""
    import re
    import struct

    # 1. CLI help, check_limit_torque docstring, robstride.Param.LIMIT_TORQUE source, and docs/build.md C4 row
    parser = bench.build_parser()
    dl_action = next(a for a in parser._actions if "--drive-limit" in a.option_strings)
    help_text = dl_action.help or ""
    assert "max(1.5" in help_text and "2.5" in help_text and "1.5x" not in help_text, help_text
    assert "max(1.5" in (bench.check_limit_torque.__doc__ or "") and "2.5" in (bench.check_limit_torque.__doc__ or "")

    robstride_src = (REPO / "lowlevel" / "robstride.py").read_text()
    assert "--torque <>=1.5*L>" not in robstride_src
    assert "max(1.5" in robstride_src and "2.5" in robstride_src

    c4_row = next(line for line in (REPO / "docs" / "build.md").read_text().splitlines() if line.startswith("| C4 "))
    assert "1.5x `--drive-limit`" not in c4_row and "1.5x --drive-limit" not in c4_row, c4_row
    assert "max(1.5" in c4_row and "2.5" in c4_row, c4_row

    # 2. Runtime advice from `limit-torque-test` prints the exact computed `_min_drive_limit_torque(L)` for every L
    class _EchoBus:
        def __init__(self, motor_id: int, actuator) -> None:
            self.motor_id = motor_id
            self.node = SimActuator(motor_id, actuator)
            self.limit = actuator.peak_torque
            self.rx: list[Frame] = []

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            self.rx.extend(self.node.handle(frame))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [31])
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)

    for limit in (0.3, 0.5, 1.0, 3.0):
        expected_min = bench._min_drive_limit_torque(limit)
        bus = _EchoBus(31, RS02)
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, b=bus: b)
        monkeypatch.setattr("sys.argv", ["bench", "limit-torque-test", "--id", "31", "--model", "RS02", "--torque", str(limit)])
        capsys.readouterr()
        bench.main()
        out = capsys.readouterr().out
        assert "1.5x" not in out, out
        m = re.search(r"--drive-limit\s+([0-9.]+)\s+--torque\s+>=\s*([0-9.]+)", out)
        assert m is not None, f"missing computed minimum torque in advice: {out}"
        assert float(m.group(1)) == pytest.approx(limit)
        advised = float(m.group(2))
        assert advised == pytest.approx(expected_min), (limit, advised, expected_min)
        # The advised torque MUST be accepted by check_args, while slightly below it is refused
        bench.check_args(
            parser,
            parser.parse_args(
                ["hold", "--id", "31", "--model", "RS02", "--torque", str(advised), "--clamped", "--drive-limit", str(limit), "--seconds", "10"]
            ),
        )
        with pytest.raises(SystemExit):
            bench.check_args(
                parser,
                parser.parse_args(
                    ["hold", "--id", "31", "--model", "RS02", "--torque", f"{advised - 0.01:.4f}", "--clamped", "--drive-limit", str(limit), "--seconds", "10"]
                ),
            )


def test_opus_r5_4_bus_error_after_enable_and_across_bench_main(monkeypatch) -> None:
    """OPUS-R5-4: A CAN BusError right after ENABLE (including when fallback STOP also fails) and BusError across
    bench.main() actions (step, hold, nudge --joint, zero, version) must exit cleanly with SystemExit naming the
    BusError and any failed fallback STOP note, never a raw traceback."""
    from lowlevel.bus import BusError, LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03

    class _FailPostEnableAndStop(LocalBus):
        def __init__(self, nodes, *, fail_stop: bool = True, fail_from_start: bool = False) -> None:
            super().__init__(nodes)
            self.saw_enable = False
            self.fail_stop = fail_stop
            self.fail_from_start = fail_from_start
            self.t = 0.0

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            if self.fail_from_start:
                raise BusError("can0: [Errno 105] No buffer space available")
            kind = frame.can_id >> 24
            if kind == rs.Type.ENABLE:
                self.saw_enable = True
                super().send(frame)
                return
            if self.saw_enable and kind == rs.Type.CONTROL:
                raise BusError("can0: [Errno 105] No buffer space available")
            if self.saw_enable and kind == rs.Type.STOP and self.fail_stop:
                raise BusError("can0: [Errno 105] No buffer space available (stop)")
            super().send(frame)

    # 1. _enable_relaxed attaches a note naming the failed fallback STOP and the 0.1 s CAN watchdog
    b_note = _FailPostEnableAndStop([SimActuator(14, RS03)], fail_stop=True)
    sleeps: list[float] = []
    with pytest.raises(BusError) as exc_er:
        bench._enable_relaxed(b_note, 14, RS03, sleep=sleeps.append)
    notes = getattr(exc_er.value, "__notes__", [])
    assert notes and any("STOP" in n and "watchdog" in n for n in notes), notes
    assert sleeps and sleeps[0] > 0.0, "expected ARM_PACE pause before fallback STOP"

    # 2. bench.main() turns BusError into clean SystemExit across step, hold, nudge --joint, zero, version
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "alone_on_bus", lambda bus, ch, *a: [14])
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)

    for argv in (
        ["bench", "step", "--channel", "can0", "--id", "14", "--model", "RS03", "--seconds", "1"],
        ["bench", "hold", "--channel", "can0", "--id", "14", "--model", "RS03", "--torque", "2", "--seconds", "1"],
    ):
        b = _FailPostEnableAndStop([SimActuator(14, RS03)], fail_stop=True)
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, bus=b: bus)
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc_cli:
            bench.main()
        msg = str(exc_cli.value)
        assert "No buffer space available" in msg and "STOP" in msg and "watchdog" in msg, (argv, msg)

    for argv in (
        ["bench", "nudge", "--channel", "can0", "--joint", "LL4", "--seconds", "1"],
        ["bench", "zero", "--channel", "can0", "--joint", "LL4"],
        ["bench", "version", "--channel", "can0", "--joint", "LL4"],
    ):
        b = _FailPostEnableAndStop([SimActuator(14, RS03)], fail_from_start=True)
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, bus=b: bus)
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc_cli:
            bench.main()
        msg = str(exc_cli.value)
        assert "No buffer space available" in msg, (argv, msg)


def test_opus_r5_5_r5_7_limit_torque_test_advice_and_ceil_formatting(monkeypatch, capsys) -> None:
    """OPUS-R5-5 & OPUS-R5-7:
    1. `_fmt_drive_limit_torque` rounds UP without `:g` 6-sig-fig truncation so L=6.66667 formats >= 10.000005,
       never self-contradicting in check_args (`>= 10` refusing `--torque 10`).
    2. `limit-torque-test` never prints a `hold --clamped --drive-limit` command that `check_args` refuses:
       - EL05 (no clamped-bar bench adapter) prints why there is no clamped follow-up;
       - RS02 --torque 5 (min 7.5 > rated 6.0) explains rated torque cap and offers max testable limit (<= 4 N·m);
       - NOT TAKEN prints NO follow-up hold command;
       - Every printed `hold --clamped --drive-limit ...` command is accepted by `check_args`."""
    import re
    import shlex
    import struct

    from sim.actuator import SimActuator
    from spec.actuators import EL05, RS02, RS03

    parser = bench.build_parser()

    # 1. OPUS-R5-7: L = 6.66667 -> min_torque = 10.000005; formatted must be >= min_torque and accepted by check_args
    l_edge = 6.66667
    min_edge = bench._min_drive_limit_torque(l_edge)
    fmt_edge = bench._fmt_drive_limit_torque(min_edge)
    assert float(fmt_edge) >= min_edge - 1e-9, (fmt_edge, min_edge)
    assert fmt_edge != "10", fmt_edge
    bench.check_args(
        parser,
        parser.parse_args(
            ["hold", "--id", "14", "--model", "RS03", "--torque", fmt_edge, "--clamped", "--drive-limit", str(l_edge), "--seconds", "10"]
        ),
    )
    # Refusing --torque 10 must NOT print self-contradicting ">= 10 N·m"
    with pytest.raises(SystemExit):
        bench.check_args(
            parser,
            parser.parse_args(
                ["hold", "--id", "14", "--model", "RS03", "--torque", "10", "--clamped", "--drive-limit", str(l_edge), "--seconds", "10"]
            ),
        )
    err_msg = capsys.readouterr().err
    assert f">= {fmt_edge}" in err_msg and ">= 10 N·m" not in err_msg, err_msg

    # 2. OPUS-R5-5: limit-torque-test CLI advice checks
    class _EchoBus:
        def __init__(self, motor_id: int, actuator, *, echo_write: bool = True) -> None:
            self.motor_id = motor_id
            self.node = SimActuator(motor_id, actuator)
            self.limit = actuator.peak_torque
            self.echo_write = echo_write
            self.rx: list[Frame] = []

        def close(self) -> None:
            pass

        def send(self, frame: Frame) -> None:
            kind, _, dest = rs.split_identifier(frame.can_id)
            if dest != self.motor_id:
                return
            if kind == rs.Type.WRITE_PARAM:
                _, param, val = rs.parse_param(frame)
                if param == rs.Param.LIMIT_TORQUE:
                    if self.echo_write:
                        self.limit = float(val)
                    self.rx.extend(self.node.handle(frame))
                    return
            if kind == rs.Type.READ_PARAM:
                index = struct.unpack_from("<H", frame.data)[0]
                if index == rs.Param.LIMIT_TORQUE:
                    ident = (rs.Type.READ_PARAM << 24) | (self.motor_id << 8) | bench.HOST_CAN_ID
                    self.rx.append(Frame(ident, struct.pack("<H2xf", index, self.limit)))
                    return
            self.rx.extend(self.node.handle(frame))

        def receive(self) -> list[Frame]:
            out, self.rx = self.rx, []
            return out

    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)

    def run_ltt(motor_id: int, model: str, actuator, torque: float, *, echo_write: bool = True) -> str:
        bus = _EchoBus(motor_id, actuator, echo_write=echo_write)
        monkeypatch.setattr(bench, "alone_on_bus", lambda b, ch, *a, mid=motor_id: [mid])
        monkeypatch.setattr(bench, "SocketCanBus", lambda ch, b=bus: b)
        monkeypatch.setattr("sys.argv", ["bench", "limit-torque-test", "--id", str(motor_id), "--model", model, "--torque", str(torque)])
        capsys.readouterr()
        bench.main()
        return capsys.readouterr().out

    # 2a. EL05 has no clamped-bar adapter -> must NOT print a runnable `hold --clamped --drive-limit ... --torque >=`
    out_el05 = run_ltt(33, "EL05", EL05, 3.0)
    assert "register accepted" in out_el05 and "no clamped" in out_el05.lower()
    assert "--torque >=" not in out_el05, out_el05

    # 2b. RS02 with limit=5.0 needs 7.5 > rated 6.0 -> must NOT print invalid hold command; offers max testable <= 4
    out_rs02_hi = run_ltt(31, "RS02", RS02, 5.0)
    assert "register accepted" in out_rs02_hi and "--torque >=" not in out_rs02_hi, out_rs02_hi
    assert "4" in out_rs02_hi and "rated" in out_rs02_hi.lower(), out_rs02_hi

    # 2c. NOT TAKEN -> must NOT print any hold follow-up command
    out_nt = run_ltt(31, "RS02", RS02, 3.0, echo_write=False)
    assert "NOT TAKEN" in out_nt and "--torque >=" not in out_nt and "hold --clamped" not in out_nt, out_nt

    # 2d. Valid clamped follow-ups (including L=6.66667 on RS03 and L=3.0 on RS02) MUST pass check_args verbatim
    for mid, model, act, lim in ((31, "RS02", RS02, 3.0), (14, "RS03", RS03, 6.66667)):
        out_ok = run_ltt(mid, model, act, lim)
        m = re.search(r"`(hold --clamped --drive-limit [0-9.]+ --torque >=([0-9.]+))`", out_ok)
        assert m is not None, out_ok
        cmd = m.group(1).replace(">=", "") + f" --id {mid} --model {model} --seconds 10"
        bench.check_args(parser, parser.parse_args(shlex.split(cmd)))


def test_opus_r5_6_power_clear_stop_check_distinguishes_busy_imu_from_missing(monkeypatch, tmp_path) -> None:
    """OPUS-R5-6: `stop_check` (power-clear) must distinguish a busy IMU port (locked by another process) from a
    missing IMU bridge, and must NEVER suggest `--no-bridge` when the port is busy."""
    import os

    from lowlevel import client, serial_port

    def no_daemon(*args, **kwargs):
        raise client.DaemonNotAnswering("down")

    monkeypatch.setattr(client, "TcpLink", no_daemon)

    # 1. Missing IMU port still explains no IMU bridge + --no-bridge before C6
    missing = str(tmp_path / "no-such-imu")
    with pytest.raises(SystemExit) as exc_missing:
        bench.stop_check(missing, no_bridge=False)
    msg_missing = str(exc_missing.value)
    assert "no IMU bridge" in msg_missing and "--no-bridge" in msg_missing, msg_missing

    # 2. Busy IMU port (real exclusive PTY lock contention) says busy/held and NEVER advises --no-bridge
    master_fd, slave_fd = os.openpty()
    slave_name = os.ttyname(slave_fd)
    try:
        held = serial_port.open_exclusive(slave_name, 115200, timeout=0.01)
        try:
            with pytest.raises(SystemExit) as exc_busy:
                bench.stop_check(slave_name, no_bridge=False)
            msg_busy = str(exc_busy.value)
            assert "busy" in msg_busy.lower() or "held by another process" in msg_busy.lower(), msg_busy
            assert "--no-bridge" not in msg_busy, msg_busy
            assert "no IMU bridge" not in msg_busy, msg_busy
        finally:
            held.close()
    finally:
        os.close(master_fd)
        os.close(slave_fd)


def test_opus_r5_8_rejects_contradictory_or_unused_joint_flag() -> None:
    """OPUS-R5-8: Passing `--joint` to actions that do not use it (`hold`, `limit-torque-test`, `read-param`, `step`)
    must be refused by `check_args` instead of silently ignoring `--joint` and acting on `--id`."""
    parser = bench.build_parser()
    for bad_argv in (
        ["hold", "--joint", "LL4", "--id", "31", "--model", "RS02", "--torque", "2"],
        ["limit-torque-test", "--joint", "LL4", "--id", "31", "--model", "RS02", "--torque", "2"],
        ["read-param", "--joint", "LL4", "--id", "31", "--param", "CAN_TIMEOUT"],
        ["step", "--joint", "LL4", "--id", "31", "--model", "RS02"],
        ["hold", "--joint", "LA1", "--id", "31", "--model", "RS02", "--torque", "2"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(bad_argv))


def test_carbon_r5_5_pre_loop_bus_error_in_run_profile_and_run_guarded() -> None:
    """CARBON-R5-5: Pre-loop BusError (during initial STOP, CAN_TIMEOUT, or _enable_relaxed) must be returned cleanly
    as ProfileStopped by run_profile() and as (rows=[], stopped=...) by run_guarded(), never an uncaught BusError."""
    from lowlevel.bus import BusError, LocalBus
    from sim.actuator import SimActuator
    from spec.actuators import RS03
    from spec.robot import JOINT_BY_CODE

    joint = JOINT_BY_CODE["LL4"]
    guard, wanted = bench.guarded_profile("nudge", joint, 1.0)

    # 1. BusError from very first send (full TX queue / unpowered limb)
    dead_bus = LocalBus([SimActuator(14, RS03)])
    dead_bus.fail_sends = True
    with pytest.raises(bench.ProfileStopped, match="CAN bus error.*Nothing was enabled") as exc_p:
        bench.run_profile(dead_bus, 14, RS03, bench.step_profile(RS03), 1.0, now=lambda: 0.0, sleep_until=lambda _: None)
    assert exc_p.value.rows == []

    rows, stopped = bench.run_guarded(dead_bus, guard, wanted, 1.0, now=lambda: 0.0, sleep_until=lambda _: None)
    assert rows == [] and stopped is not None and "CAN bus error" in stopped and "Nothing was enabled" in stopped

    # 2. BusError during _enable_relaxed (post-ENABLE relaxed frame + fallback STOP failure)
    class _PostEnableFailBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.saw_enable = False

        def send(self, frame: Frame) -> None:
            kind = frame.can_id >> 24
            if kind == rs.Type.ENABLE:
                self.saw_enable = True
                super().send(frame)
                return
            if self.saw_enable and kind in (rs.Type.CONTROL, rs.Type.STOP):
                raise BusError("simulated post-enable TX full")
            super().send(frame)

    t = [0.0]

    def adv(until: float) -> None:
        t[0] = max(t[0], until)

    b_prof = _PostEnableFailBus([SimActuator(14, RS03)])
    with pytest.raises(bench.ProfileStopped) as exc_pe:
        bench.run_profile(b_prof, 14, RS03, bench.step_profile(RS03), 1.0, now=lambda: t[0], sleep_until=adv)
    assert exc_pe.value.rows == []
    assert "post-enable TX full" in str(exc_pe.value) and "STOP" in str(exc_pe.value) and "watchdog" in str(exc_pe.value)

    t[0] = 0.0
    b_grd = _PostEnableFailBus([SimActuator(14, RS03)])
    rows2, stopped2 = bench.run_guarded(b_grd, guard, wanted, 1.0, now=lambda: t[0], sleep_until=adv)
    assert rows2 == [] and stopped2 is not None
    assert "post-enable TX full" in stopped2 and "STOP" in stopped2 and "watchdog" in stopped2


def test_opus_r6_ben1_sweep_expm1_numerics_and_pre_enable_seconds_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit BEN-1:
    1. sweep_angle() uses math.expm1 so tiny (< 0.0052 s) and huge (>= 1e17 s) durations never overflow or divide by zero.
    2. check_args(), sweep_profile(), and guarded_profile() reject out-of-range --seconds BEFORE enabling any actuator."""
    from spec.robot import JOINT_BY_CODE

    # 1. Numerical stability & accuracy across tiny, normal, and huge durations
    for sec in (0.001, 0.004, 0.005, 0.1, 20.0, 1e17, 1e308):
        val = bench.sweep_angle(min(0.5 * sec, 1.0), sec)
        assert math.isfinite(val) and abs(val) <= bench.SWEEP_AMPLITUDE + 1e-12, (sec, val)
    # Matches exact analytic formula on normal durations within 1e-9 rad
    for sec in (0.5, 20.0, 1000.0):
        t = 0.37 * sec
        rate = (8.0 / 0.2) ** (1.0 / sec)
        expected = bench.SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * 0.2 * (rate**t - 1.0) / math.log(rate))
        assert bench.sweep_angle(t, sec) == pytest.approx(expected, abs=1e-9)
    # Constant-frequency top == 0.2 does not divide by zero
    assert bench.sweep_angle(0.25, 10.0, top=0.2) == pytest.approx(
        bench.SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * 0.2 * 0.25), abs=1e-12
    )
    for bad_args in ((math.nan, 10.0, 8.0), (0.5, 10.0, 0.0), (0.5, 10.0, math.nan)):
        with pytest.raises(ValueError):
            bench.sweep_angle(*bad_args)

    # 2. Pre-enable validation in check_args, sweep_profile, guarded_profile, and main()
    parser = bench.build_parser()
    for bad_argv in (
        ["sweep", "--id", "14", "--model", "RS03", "--free-output", "--seconds", "0.004"],
        ["sweep", "--id", "14", "--model", "RS03", "--free-output", "--seconds", "1e17"],
        ["sweep", "--joint", "LA1", "--seconds", "0.004"],
        ["sweep", "--joint", "LA1", "--seconds", "1e17"],
        ["hold", "--id", "14", "--model", "RS03", "--torque", "5", "--seconds", "1e17"],
    ):
        with pytest.raises(SystemExit):
            bench.check_args(parser, parser.parse_args(bad_argv))

    joint = JOINT_BY_CODE["LA1"]
    for bad_sec in (0.004, 1e17):
        with pytest.raises(ValueError):
            bench.sweep_profile(RS03, bad_sec)
        with pytest.raises(ValueError):
            bench.guarded_profile("sweep", joint, bad_sec)

    # End-to-end CLI rejects --seconds 0.004 before opening CAN or enabling any actuator
    bus = LocalBus([SimActuator(14, RS03)])
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda _ch: bus)
    monkeypatch.setattr("sys.argv", ["bench", "sweep", "--id", "14", "--model", "RS03", "--free-output", "--seconds", "0.004"])
    with pytest.raises(SystemExit):
        bench.main()
    assert not bus.sent, f"sent CAN frames before rejecting invalid --seconds: {list(bus.sent)}"


def test_carbon_r6_5_sweep_angle_overflow_and_soak_profile_seconds_bounds() -> None:
    """CARBON-R6-5:
    1. sweep_angle() must reject float64 k/phase overflow with deterministic ValueError (never silent NaN or raw math domain error).
    2. soak_angle() and soak_profile() must reject non-finite, non-positive, or > MAX_BENCH_SECONDS durations."""
    # 1. sweep_angle float64 k / phase overflow cases
    for args in (
        (0.0, 1e-310, 8.0),        # k = +inf -> kt = nan used to return silent NaN
        (1e-310, 1e-310, 8.0),     # k = +inf
        (1e308, 1e308, 8.0),       # phase = expm1(kt) / k overflows to +inf
        (1.5e308, 10.0, 0.2),      # k == 0, 2*pi*0.2*t overflows to +inf
        (-1.5e308, 10.0, 0.2),     # k == 0, negative phase overflow to -inf
        (-1e308, 1e308, 0.005),    # negative k, positive kt -> negative phase overflow to -inf
    ):
        with pytest.raises(ValueError) as exc_info:
            bench.sweep_angle(*args)
        assert "math domain error" not in str(exc_info.value), (args, str(exc_info.value))

    # 2. soak_angle & soak_profile bounds validation
    for bad_sec in (math.nan, math.inf, -math.inf, 0.0, -5.0):
        with pytest.raises(ValueError):
            bench.soak_angle(1.0, bad_sec)
        with pytest.raises(ValueError):
            bench.soak_profile(RS03, bad_sec)
    with pytest.raises(ValueError):
        bench.soak_profile(RS03, bench.MAX_BENCH_SECONDS + 1.0)
    for bad_t in (math.nan, math.inf, -math.inf, 1e308):
        with pytest.raises(ValueError) as exc_t:
            bench.soak_angle(bad_t, 10.0)
        assert "math domain error" not in str(exc_t.value)

    # Valid boundary works cleanly
    prof = bench.soak_profile(RS03, bench.MAX_BENCH_SECONDS)
    cmd = prof(1.0)
    assert math.isfinite(cmd.position) and abs(cmd.position) <= bench.SWEEP_AMPLITUDE + 1e-12


def test_carbon_r7_5_bench_profiles_subnormal_bounds_isfinite_and_bool() -> None:
    """CARBON-R7-5:
    1. sweep_angle handles subnormal k*t without underflow to 0.0 and enforces 0 <= t <= seconds.
    2. nudge_angle validates finite inputs and phase overflow.
    3. All bench profile helpers reject bool inputs with ValueError."""
    from spec.robot import JOINT_BY_CODE

    # 1. Subnormal k*t continuous limit matches constant-frequency 0.2 Hz sine
    sub = bench.sweep_angle(0.4, 1e308, 0.2 * math.exp(5e-16))
    exact = bench.sweep_angle(0.4, 1e308, 0.2)
    assert sub == pytest.approx(exact, abs=1e-12) and abs(sub) > 0.1

    # 2. Out-of-window t rejected in sweep_angle
    for bad_t in (-0.01, -1e-9, 1.0001, 1000.0):
        with pytest.raises(ValueError):
            bench.sweep_angle(bad_t, 1.0, 2.0)

    # 3. nudge_angle rejects non-finite, overflow, and bool
    for bad_args in (
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-math.inf, 0.0),
        (0.5, math.nan),
        (0.5, math.inf),
        (1.5e308, 0.0),
        (True, 0.0),
        (0.5, False),
    ):
        with pytest.raises(ValueError):
            bench.nudge_angle(*bad_args)  # type: ignore[arg-type]

    # 4. Reject bool across sweep_angle, soak_angle, sweep_profile, soak_profile, hold_profile, guarded_profile
    joint = JOINT_BY_CODE["LA1"]
    for fn, args in (
        (bench.sweep_angle, (True, 10.0, 2.0)),
        (bench.sweep_angle, (0.5, True, 2.0)),
        (bench.sweep_angle, (0.5, 10.0, True)),
        (bench.soak_angle, (True, 10.0)),
        (bench.soak_angle, (0.5, True)),
        (bench.sweep_profile, (RS03, True)),
        (bench.sweep_profile, (RS03, 10.0, True)),
        (bench.soak_profile, (RS03, True)),
        (bench.hold_profile, (RS03, True, 10.0)),
        (bench.hold_profile, (RS03, 5.0, True)),
        (bench.guarded_profile, ("sweep", joint, True)),
        (bench.guarded_profile, ("nudge", joint, True)),
    ):
        with pytest.raises(ValueError):
            fn(*args)  # type: ignore[arg-type]
    hold_cmd = bench.hold_profile(RS03, 5.0, 10.0)
    with pytest.raises(ValueError):
        hold_cmd(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hold_cmd(math.nan)


def test_neon_r8_7_step_profile_limit_torque_and_drive_limit_use_finite_float() -> None:
    """NEON-R8-7: step_profile, check_limit_torque, and run_drive_limit_hold route numeric arguments through
    _finite_float, rejecting bool, negative step time, strings, 10**400 overflow, NaN, and Inf with ValueError."""
    from spec.robot import JOINT_BY_CODE

    el05 = JOINT_BY_CODE["LA3"].actuator
    step_cmd = bench.step_profile(RS03)
    assert step_cmd(0.0).torque > 0.0
    for bad_t in (True, False, -1.0, -1e-9, math.nan, math.inf, -math.inf, 10**400, "1.0", None):
        with pytest.raises(ValueError):
            step_cmd(bad_t)  # type: ignore[arg-type]

    bus = object()  # validation must fail before touching the bus
    for bad_limit in (True, False, 0.0, -1.0, math.nan, math.inf, -math.inf, 10**400, "3", None):
        with pytest.raises(ValueError):
            bench.check_limit_torque(bus, 31, el05, bad_limit)  # type: ignore[arg-type]

    for bad_val in (True, False, math.nan, math.inf, -math.inf, 10**400, "3", None):
        with pytest.raises(ValueError):
            bench.run_drive_limit_hold(bus, 31, el05, 1.8, bad_val, 6.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bench.run_drive_limit_hold(bus, 31, el05, bad_val, 1.0, 6.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bench.run_drive_limit_hold(bus, 31, el05, 1.8, 1.0, bad_val)  # type: ignore[arg-type]


def test_r14_bench_enable_wait_safety_finite_rows_and_span_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEON-R13-3 + CARBON-R13-1 + Neon M7/M10:
    1. Both `run_guarded` and `run_profile` enforce safety checks (`guard.stops`, `overheated`, `torque_stop`,
       `math.isfinite`) on `Mode.RUN` enable-wait frames BEFORE sending ANY active `Type.CONTROL` frame (0 active
       CONTROL frames, clean `(rows, stopped)` / `ProfileStopped`, no uncaught `ValueError`, kills M10).
    2. Both runners omit mid-run non-finite temperature/torque rows (all appended rows finite; kills M7).
    3. `run_guarded` rejects non-sequence / str / bytes / wrong-length `span` with `ValueError`."""
    from spec.robot import JOINT_BY_CODE

    joint = JOINT_BY_CODE["LA1"]
    act = joint.actuator
    guard = bench.Guard(joint, torque=1.0, speed=2.0)
    orig_fb = bench.feedback_from

    class _RecordingBus(LocalBus):
        def __init__(self, nodes) -> None:
            super().__init__(nodes)
            self.active_ctrl = 0

        def send(self, frame: Frame) -> None:
            kind, _, _ = rs.split_identifier(frame.can_id)
            if kind == rs.Type.CONTROL:
                cmd = rs.parse_control(frame, act.can)
                if abs(cmd.kp) > 1e-2 or abs(cmd.kd) > 1e-2 or abs(cmd.torque) > 1e-2:
                    self.active_ctrl += 1
            super().send(frame)

    def _make_rig():
        node = SimActuator(joint.can_id, act)
        bus = _RecordingBus([node])
        t = [0.0]

        def _now() -> float:
            return t[0]

        def _sleep_until(until: float) -> None:
            t[0] = max(t[0], until)
            node.output_torque(t[0])

        return node, bus, _now, _sleep_until

    # 1. run_guarded: unsafe Mode.RUN enable-wait feedback -> 0 active CONTROL frames, clean (rows, stopped)
    for label, fb_kwargs in (
        ("nan_pos", {"position": math.nan}),
        ("nan_vel", {"velocity": math.nan}),
        ("hot_120c", {"temperature": 120.0}),
        ("nan_temp", {"temperature": math.nan}),
        ("overtravel", {"position": 5.0}),
        ("overspeed", {"velocity": 99.0}),
        ("nan_torque", {"torque": math.nan}),
    ):
        _, bus, now_fn, sleep_fn = _make_rig()
        seen_run = [0]

        def _inject_enable(frame, mid, actuator, _kw=fb_kwargs, _seen=seen_run):
            fb = orig_fb(frame, mid, actuator)
            if fb is not None and fb.mode == rs.Mode.RUN:
                _seen[0] += 1
                if _seen[0] == 1:
                    return rs.Feedback(
                        motor_id=mid,
                        mode=rs.Mode.RUN,
                        faults=(),
                        position=_kw.get("position", fb.position),
                        velocity=_kw.get("velocity", fb.velocity),
                        torque=_kw.get("torque", fb.torque),
                        temperature=_kw.get("temperature", 30.0),
                    )
            return fb

        monkeypatch.setattr(bench, "feedback_from", _inject_enable)
        rows, stopped = bench.run_guarded(
            bus,
            guard,
            lambda _t, s: s + 0.05,
            0.25,
            now=now_fn,
            sleep_until=sleep_fn,
        )
        assert stopped is not None, f"run_guarded failed to stop on enable-wait {label}"
        assert rows == [], f"run_guarded logged rows on unsafe enable-wait {label}: {rows}"
        assert bus.active_ctrl == 0, f"run_guarded sent {bus.active_ctrl} active CONTROL frames on {label}"

    # 2. run_guarded: mid-run NaN torque (kills Neon M7) and mid-run NaN temperature -> clean stop, finite rows only
    for label, fb_kwargs in (
        ("mid_nan_torque", {"torque": math.nan}),
        ("mid_nan_temp", {"temperature": math.nan}),
    ):
        _, bus, now_fn, sleep_fn = _make_rig()
        seen_run = [0]

        def _inject_mid(frame, mid, actuator, _kw=fb_kwargs, _seen=seen_run):
            fb = orig_fb(frame, mid, actuator)
            if fb is not None and fb.mode == rs.Mode.RUN:
                _seen[0] += 1
                if _seen[0] == 3:
                    return rs.Feedback(
                        motor_id=mid,
                        mode=rs.Mode.RUN,
                        faults=(),
                        position=fb.position,
                        velocity=fb.velocity,
                        torque=_kw.get("torque", fb.torque),
                        temperature=_kw.get("temperature", 30.0),
                    )
            return fb

        monkeypatch.setattr(bench, "feedback_from", _inject_mid)
        rows, stopped = bench.run_guarded(
            bus,
            guard,
            lambda _t, s: s,
            0.25,
            now=now_fn,
            sleep_until=sleep_fn,
        )
        assert stopped is not None and "finite" in stopped.lower(), (label, stopped)
        assert all(all(math.isfinite(x) for x in r) for r in rows), (label, rows)

    # 3. run_profile: unsafe Mode.RUN enable-wait feedback -> ProfileStopped with 0 active CONTROL frames (kills M10)
    for label, fb_kwargs in (
        ("nan_pos", {"position": math.nan}),
        ("nan_vel", {"velocity": math.nan}),
        ("nan_torque", {"torque": math.nan}),
        ("hot_120c", {"temperature": 120.0}),
        ("nan_temp", {"temperature": math.nan}),
        ("over_torque", {"torque": 5.0}),
    ):
        _, bus, now_fn, sleep_fn = _make_rig()
        seen_run = [0]

        def _inject_prof_en(frame, mid, actuator, _kw=fb_kwargs, _seen=seen_run):
            fb = orig_fb(frame, mid, actuator)
            if fb is not None and fb.mode == rs.Mode.RUN:
                _seen[0] += 1
                if _seen[0] == 1:
                    return rs.Feedback(
                        motor_id=mid,
                        mode=rs.Mode.RUN,
                        faults=(),
                        position=_kw.get("position", fb.position),
                        velocity=_kw.get("velocity", fb.velocity),
                        torque=_kw.get("torque", fb.torque),
                        temperature=_kw.get("temperature", 30.0),
                    )
            return fb

        monkeypatch.setattr(bench, "feedback_from", _inject_prof_en)
        with pytest.raises(bench.ProfileStopped) as exc_info:
            bench.run_profile(
                bus,
                joint.can_id,
                act,
                lambda _t: rs.Command(0.0, 0.0, 2.0, 0.5, 0.2),
                0.25,
                now=now_fn,
                sleep_until=sleep_fn,
                torque_stop=1.0,
            )
        assert exc_info.value.rows == [], (label, exc_info.value.rows)
        assert bus.active_ctrl == 0, f"run_profile sent {bus.active_ctrl} active CONTROL frames on {label}"

    # 4. run_profile: mid-run NaN temperature omitted from rows
    _, bus, now_fn, sleep_fn = _make_rig()
    seen_run = [0]

    def _inject_prof_nan_temp(frame, mid, actuator):
        fb = orig_fb(frame, mid, actuator)
        if fb is not None and fb.mode == rs.Mode.RUN:
            seen_run[0] += 1
            if seen_run[0] == 3:
                return rs.Feedback(
                    motor_id=mid,
                    mode=rs.Mode.RUN,
                    faults=(),
                    position=fb.position,
                    velocity=fb.velocity,
                    torque=fb.torque,
                    temperature=math.nan,
                )
        return fb

    monkeypatch.setattr(bench, "feedback_from", _inject_prof_nan_temp)
    with pytest.raises(bench.ProfileStopped, match="temperature") as exc_prof:
        bench.run_profile(
            bus,
            joint.can_id,
            act,
            lambda _t: rs.Command(0.0, 0.0, 0.0, 0.0, 0.0),
            0.25,
            now=now_fn,
            sleep_until=sleep_fn,
            torque_stop=1.0,
        )
    assert all(all(math.isfinite(x) for x in r) for r in exc_prof.value.rows), exc_prof.value.rows

    # 5. run_guarded span validation: non-sequence / set / str / bytes / wrong length raise ValueError (not TypeError)
    monkeypatch.setattr(bench, "feedback_from", orig_fb)
    for bad_span in (123, {0.0, 0.1}, "ab", b"ab", (0.0,), (0.0, 0.1, 0.2)):
        _, bus, now_fn, sleep_fn = _make_rig()
        with pytest.raises(ValueError):
            bench.run_guarded(
                bus,
                guard,
                lambda _t, s: s,
                0.1,
                now=now_fn,
                sleep_until=sleep_fn,
                span=bad_span,  # type: ignore[arg-type]
            )






