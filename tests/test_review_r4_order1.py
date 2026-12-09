"""Fable R4, fix batch 1: the order-1 bench parts, the bench tool and commissioning steps C1 to C4.

Each test names the finding it holds (decisions.md, "Fable R4 triage").
"""

from __future__ import annotations

import re

import pytest

from spec.actuators import RS02, RS03
from tools import bom

BUILD = bom.REPO / "docs" / "build.md"


# --- R4-ST-1, R4-AC-4: the proof-load lever stands on a spacer and takes both outputs

FITTED_TOGETHER = (
    ("X01", "X02"),
    ("X01", "X14"),
    ("X01", "X15"),
    ("X14", "X15"),
    ("X01", "X16"),
    ("X14", "X16"),
    ("X16", "X11"),
    ("X14", "X11"),
    ("X01", "X07"),
    ("X01", "X08"),
    ("X01", "X09"),
    ("X09", "X11"),
    ("X07", "X10"),
    ("X08", "X12"),
    ("X01", "X10"),
    ("X01", "X11"),
    ("X01", "X12"),
    ("X02", "X10"),
    ("X02", "X11"),
    ("X02", "X12"),
)
"""Bench parts that are on the fixture at the same time. X02 and X14 (with X15) are alternatives on one output and
never fitted together, so that pair is not here."""


@pytest.fixture(scope="module")
def parts() -> dict:
    from cad import bench

    return {part.id: part for part in bench.build().parts}


@pytest.mark.cad
def test_bench_parts_fitted_together_do_not_overlap(parts) -> None:
    """R4-ST-1: X14 lay in the same 6.35 mm as X01, 22,019 mm3 of it, and nothing placed the bench parts to see it."""
    clashes = {
        (a, c): round(parts[a].solid.intersect(parts[c].solid).Volume(), 1)
        for a, c in FITTED_TOGETHER
        if parts[a].solid.intersect(parts[c].solid).Volume() > 1e-3
    }
    assert not clashes, f"bench parts that are fitted together overlap, mm3: {clashes}"


@pytest.mark.cad
def test_the_lever_runs_clear_above_x01_on_its_spacer(parts) -> None:
    from cad import bench

    lever = parts["X14"].solid.BoundingBox()
    for pid in ("X15", "X16"):
        spacer = parts[pid].solid.BoundingBox()
        assert spacer.ymin == pytest.approx(bench.X02_PLANE), f"{pid} sits on the output face, as X02 does"
        assert lever.ymin == pytest.approx(spacer.ymax) and bench.LEVER_SPACER == pytest.approx(9.525)
        assert lever.ymin - bench.PLATE > 5.0, "the lever sags 2 to 3 mm over X01's edge at 40 N.m"
        assert spacer.xlen == pytest.approx(bench.LEVER_SPACER_OD) and bench.LEVER_SPACER_OD < 71.0 - 2.0, "down X01's bore"
        assert bom.part_order(pid) == 1 and parts[pid].process == "laser"


@pytest.mark.cad
@pytest.mark.parametrize(("model", "spacer_id"), [("RS03", "X15"), ("RS02", "X16")])
def test_the_lever_and_its_spacer_take_the_output_pattern(parts, model: str, spacer_id: str) -> None:
    """R4-AC-4 & OPUS-R14-1: X14 carries both RS03 and RS02 six-hole M4 patterns at exact 30 deg interleave (web
    3.19 mm >= 0.50*t), while dedicated single-pattern 0.375 in spacers X15 (RS03, web 10.40 mm = 1.09*t) and X16
    (RS02, web 7.20 mm = 0.76*t) keep every laser web well above SendCutSend's 0.50*t floor."""
    from cad import bench
    from cad.lib import build as b

    actuator, frame = {"RS03": (RS03, bench.F_MOUNT), "RS02": (RS02, bench.F_RS02_ON_X02)}[model]
    clearance = b.SCREWS["M4"].clearance
    top = bench.X02_PLANE + bench.LEVER_SPACER + bench.PLATE
    pts = bench._xz(frame, actuator.geometry.output_bolts)
    for x, z in pts:
        probe = b.cylinder((x, bench.X02_PLANE - 1.0, z), (x, top + 1.0, z), clearance - 0.1)
        for part_id in ("X14", spacer_id):
            assert parts[part_id].solid.intersect(probe).Volume() < 1e-6, f"{part_id}: {model} hole at ({x:.1f}, {z:.1f})"
    both = bench._xz(bench.F_MOUNT, RS03.geometry.output_bolts), bench.RS02_ON_X02
    assert bench._web(both[0], clearance, both[1], clearance) >= 0.50 * bench.PLATE, (
        "X14's exact 30 deg interleave keeps >= 0.50*t web between RS03 and RS02 bolt circles"
    )
    import numpy as np

    spacer_web = min(
        float(np.linalg.norm(p - q)) - bench.LEVER_SPACER_HOLE
        for i, p in enumerate(pts)
        for j, q in enumerate(pts)
        if j > i
    )
    assert spacer_web >= 0.50 * bench.LEVER_SPACER, (spacer_id, spacer_web)


@pytest.mark.cad
def test_the_lever_screws_are_computed_through_the_new_stack() -> None:
    from cad import bench
    from cad.lib import build as b

    specs = {f.use: f.spec for f in bench.build().fasteners}
    stacks = {
        "X14 through X15 to the RS03 output": (RS03, bench.LEVER_SPACER + bench.PLATE, bench.LEVER_STACK_TOL, True),
        "X14 through X16 and X11 to the RS02 output": (
            RS02,
            bench.RS02_SPACER_T + bench.LEVER_SPACER + bench.PLATE,
            bench.PRINT_TOL + bench.LEVER_STACK_TOL,
            True,
        ),
    }
    for use, (actuator, stack, tol, sort_len) in stacks.items():
        spec = specs[use]
        assert spec == b.output_screw(
            actuator,
            stack,
            stack_tol=tol,
            sort_length=sort_len,
            torque_nm=bench.BENCH_LEVER_TORQUE,
            max_strip_ratio=0.50,
        ), spec
        # OPUS-R11-2: omitting bench lever torque falls back to robot RS_M4_OUTPUT_TORQUE (1.3 N·m), which exceeds
        # 0.70x conservative strip load on the two/three-part proof-load stack and must now be rejected.
        with pytest.raises(ValueError, match="full thread"):
            b.output_screw(actuator, stack, stack_tol=tol, sort_length=sort_len)
        length = int(re.search(r"M4x(\d+)", spec).group(1))
        washer = b.WASHER_THICKNESS["M4"] if "washer" in spec else 0.0
        engaged = length - stack - washer
        depth = actuator.geometry.output_bolts.depth
        assert 4.0 <= engaged <= depth - b.BOTTOM_CLEARANCE + 1e-6, f"{use}: {spec} engages {engaged:.2f} of {depth} mm"
    assert "X14 to the RS03 output" not in specs, "a lever bolted straight to the output lies inside X01"


@pytest.mark.cad
def test_the_lever_stays_elastic_with_both_hole_sets(parts) -> None:
    """R4-AC-4: 40 N.m is the required step. The lever alone, taking nothing from the spacer bolted under it, carries
    the whole 40 N.m at its weakest line of holes under 6061-T6's 240 MPa yield with a factor of 1.5."""
    from cad import bench
    from cad.lib import build as b

    solid = parts["X14"].solid
    y0 = bench.X02_PLANE + bench.LEVER_SPACER
    half = bench.LEVER[0] / 2.0

    def net_width(x: float) -> float:
        slab = b.box((x - 0.05, y0, bench.AXIS_Z - half), (x + 0.05, y0 + bench.PLATE, bench.AXIS_Z + half))
        return solid.intersect(slab).Volume() / (0.1 * bench.PLATE)

    weakest = min(net_width(step * 0.25) for step in range(-100, 101))
    assert weakest < bench.LEVER[0] - 3 * 4.0, "the probe must have found a line of holes"
    assert 40.0e3 / (weakest * bench.PLATE**2 / 6.0) < 240.0 / 1.5
    arm_past_spacer = bench.LEVER_ARM - bench.LEVER_SPACER_OD / 2.0
    force = 40.0 / (bench.LEVER_ARM / 1000.0)
    assert force * arm_past_spacer / (bench.LEVER[0] * bench.PLATE**2 / 6.0) < 240.0 / 2.0, "full section at the spacer's edge"
    hook = b.cylinder((bench.LEVER_ARM, y0 - 1.0, bench.AXIS_Z), (bench.LEVER_ARM, y0 + 10.0, bench.AXIS_Z), 8.4)
    assert solid.intersect(hook).Volume() < 1e-6, "R4-AC-3: the hook hole passes the M8 rod that clamps the plates"


# --- R4-PW-1, R4-BP-1, R4-ST-3: the mains cover is open over the trimmer and the LED


@pytest.mark.cad
def test_the_mains_cover_is_open_over_the_trimmer_and_the_led(parts) -> None:
    from cad import bench
    from cad.lib import build as b

    cover = parts["X13"].solid
    top = bench.PSU[2] + bench.COVER_GAP
    for (x, y), probe in ((bench.PSU_TRIMMER, 5.0), (bench.PSU_LED, 3.0)):
        assert -bench.COVER_GAP < x < bench.COVER_OVERLAP and abs(y) < bench.PSU[1] / 2.0, "on the supply, under the cover"
        drop = b.cylinder((x, y, top - 1.0), (x, y, top + bench.COVER_WALL + 1.0), probe)
        assert cover.intersect(drop).Volume() < 1e-6, f"the cover is closed over ({x}, {y})"
    assert max(bench.TRIMMER_HOLE, bench.LED_HOLE) < 12.0, "IEC 60529's test finger is 12 mm: neither hole admits it"
    x, y = bench.PSU_TRIMMER
    elsewhere = b.cylinder((x + 15.0, -y, top - 1.0), (x + 15.0, -y, top + bench.COVER_WALL + 1.0), 5.0)
    assert elsewhere.intersect(cover).Volume() > 50.0, "the top wall is still closed over the AC terminals' side"
    assert bench.PSU[1] / 2.0 - bench.PSU_TRIMMER[1] == pytest.approx(18.8, abs=0.05), "the datasheet drawing's figure"


# --- R4-ST-6: X02's insert holes


@pytest.mark.cad
def test_x02_takes_an_insert_that_fits_its_floor(parts) -> None:
    from cad import bench
    from cad.lib import build as b

    assert bench.INSERT_LENGTH <= bench.BAR_INSERT, "the insert may not stand out of the 6 mm floor"
    solid = parts["X02"].solid
    floor = bench.X02_PLANE + bench.ADAPTER - bench.SLOT_DEPTH
    for x in (-24.0, 24.0):
        start, end = (x, floor - bench.INSERT_LENGTH, bench.AXIS_Z), (x, floor, bench.AXIS_Z)
        assert solid.intersect(b.cylinder(start, end, bench.INSERT_HOLE - 0.1)).Volume() < 1e-6, "the hole is the insert's"
        ring = b.cut(b.cylinder(start, end, bench.INSERT_HOLE + 1.2), [b.cylinder(start, end, bench.INSERT_HOLE + 0.2)])
        assert solid.intersect(ring).Volume() / ring.Volume() > 0.95, "no larger than the maker's figure"
    specs = {f.use: f.spec for f in bench.build().fasteners}
    assert f"{bench.INSERT_LENGTH:g} long" in specs["X02"] and f"{bench.INSERT_HOLE:g} mm hole" in specs["X02"]
    clamp = specs["flat bar to X02"]
    reach = int(re.search(r"M5x(\d+)", clamp).group(1)) - bench.BAR_THICKNESS - (1.0 if "washer" in clamp else 0.0)
    assert 2.5 <= reach <= min(bench.INSERT_LENGTH, bench.BAR_INSERT - b.BOTTOM_CLEARANCE) + 1e-6, clamp


# --- R4-ST-5: a flat head cannot bottom as the smallest head on the longest screw

FLAT_HEADS = {
    "RS03 body to X01": ("M4", 6.35, "M4", 8.0, 12),
    "RS02 body to X09": ("M3", 6.35, "M4", 8.0, 12),
    "RS06 body to X07": ("M3", 6.35, "M4", 8.5, 12),
    "RS00 body to X08": ("M3", 6.35, "M3", 5.0, 10),
}
"""Use: thread, plate, SendCutSend cone, the actuator's thread depth, and the length the rule picks."""
SMALLEST_HEAD = {"M3": 5.54, "M4": 7.53}
"""ISO 10642, dk actual, minimum."""


@pytest.mark.cad
@pytest.mark.parametrize("use", sorted(FLAT_HEADS))
def test_a_bench_flat_head_cannot_bottom_in_its_actuator(use: str) -> None:
    from cad import bench
    from cad.lib import build as b

    thread, plate, cone, depth, expected = FLAT_HEADS[use]
    spec = next(f.spec for f in bench.build().fasteners if f.use == use)
    length = int(re.search(rf"{thread}x(\d+)", spec).group(1))
    assert length == expected, spec
    major = b.VENDOR_CONES[cone].major
    deepest_head = plate - (major - SMALLEST_HEAD[thread]) / 2.0
    gap = depth - (length + b.length_tolerance(length) - deepest_head)
    assert gap >= 0.0, f"{use}: the smallest head on the longest {spec} passes the thread's bottom by {-gap:.2f} mm"
    engaged = length - (plate - (major - b.ISO_10642_HEAD[thread]) / 2.0)
    assert engaged >= float(thread[1:]), f"{use}: {spec} engages {engaged:.2f} mm at nominal"


@pytest.mark.cad
def test_the_flat_head_rule_holds_for_any_stack() -> None:
    from cad.lib import build as b

    assert b.flat_head("M4", b.seated_grip("M4", 6.35, "M4"), 8.0, cone="M4").split()[2] == "M4x12", (
        "sized on the largest head alone it was M4x14, 0.24 mm past the RS03's thread"
    )
    checked = 0
    for thread, cone in (("M3", None), ("M3", "M3"), ("M3", "M4"), ("M4", None), ("M4", "M4")):
        for tenth in range(20, 121):
            for depth in (5.0, 6.0, 7.0, 8.0, 8.5):
                grip = b.seated_grip(thread, tenth / 10.0, cone)
                try:
                    spec = b.flat_head(thread, grip, depth, cone=cone)
                except ValueError:
                    continue
                length = int(spec.split()[2].split("x")[1])
                assert b.flat_head_reach(thread, length, grip, cone) <= depth + 1e-6, (thread, cone, tenth, depth, spec)
                checked += 1
    assert checked > 500


def test_sendcutsends_countersinking_limits_are_recorded() -> None:
    """R4-ST-7: their service resizes the hole under a cone and takes parts up to 14 x 46 in."""
    from cad.lib import build as b

    assert b.VENDOR_CONE_MINOR == {"M3": 3.18, "M4": 4.04, "M8": 8.00} and set(b.VENDOR_CONE_MINOR) == set(b.VENDOR_CONES)
    assert b.VENDOR_CONE_PART_MAX == (14.0, 46.0)
    assert b.VENDOR_CONE_MINOR["M4"] > 3.98, "an M4 thread still passes"


# --- R4-BP-12: C3's gauge bar and its screws


@pytest.mark.cad
def test_the_gauge_bar_screws_are_computed_and_cannot_bottom_in_the_el05() -> None:
    from cad import bench
    from cad.lib import build as b
    from spec.actuators import EL05, RS00

    specs = {f.use: f.spec for f in bench.build().fasteners if f.use.startswith("gauge bar")}
    assert specs["gauge bar to the RS02 output"] == b.output_screw(RS02, bench.BAR_THICKNESS, stack_tol=bench.BAR_TOL)
    assert specs["gauge bar to the RS00 output"] == b.output_screw(RS00, bench.BAR_THICKNESS, stack_tol=bench.BAR_TOL)
    spec = specs["gauge bar to the EL05 output, the bar resting on its three drive pins"]
    pins = EL05.geometry.output_pins
    assert bench.EL05_PINS == pytest.approx(3.0) and pins.pcd + pins.diameter < bench.BAR_WIDTH, "all three pins under the bar"
    length = int(re.search(r"M4x(\d+)", spec).group(1))
    stack = bench.EL05_PINS + bench.BAR_THICKNESS + bench.EL05_GAUGE_SHIM
    depth = EL05.geometry.output_bolts.depth
    assert "sorted to" in spec
    assert 2.0 <= length - stack <= depth - b.BOTTOM_CLEARANCE + 1e-6, spec
    assert length + b.length_tolerance(length) - (stack - bench.BAR_TOL) <= depth - b.MIN_BOTTOM_GAP + 1e-6, "the longest screw stops short"
    items = {item["key"]: item for item in __import__("yaml").safe_load(bom.ITEMS.read_text())["items"]}
    assert "gauge bar" in items["lever-bar"]["name"] and "4.5 mm at 24 mm" in items["lever-bar"]["notes"]
    assert RS02.geometry.output_bolts.pcd == EL05.geometry.output_bolts.pcd == 24.0 and RS00.geometry.output_bolts.pcd == 27.0


# --- the build guide: sections 3 and 5, C1 to C4b


def _rows() -> dict[str, str]:
    return {line.split("|")[1].strip(): line for line in BUILD.read_text().splitlines() if line.startswith("| C")}


def _section(title: str) -> str:
    text = BUILD.read_text()
    start = text.index(title)
    return text[start : text.index("\n## ", start + 1)]


def _items() -> dict[str, dict]:
    import yaml

    return {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}


def test_section_3_states_sendcutsends_resized_holes_and_checks_every_m4_by_hand() -> None:
    """R4-ST-7: no S02 trial in the app (it is over their 14 in limit), the resized minor holes, and an arrival check."""
    from cad.lib import build as b

    section = _section("## 3. Getting the custom parts made")
    assert "Try the four on S02 in the app" not in section and "30 mm feet" not in section
    assert "14 x 46 in" in section and "14.17 in" in section
    for thread, minor in b.VENDOR_CONE_MINOR.items():
        assert f"{minor:.2f} mm under an {thread} cone" in section, thread
    arrival = section.split("When they arrive, check before assembly")[1]
    assert "start all eight M4 flat heads through X01 into the RS03 by hand" in arrival
    assert "open" in arrival and "4.5 mm" in arrival and "before any screw is tightened" in arrival


@pytest.mark.cad
def test_section_5_gives_the_cover_holes_from_the_cad_and_has_them_checked_before_printing() -> None:
    """R4-PW-1, R4-BP-1, R4-ST-3."""
    from cad import bench

    section = _section("## 5. Bench fixture")
    edge = bench.PSU[1] / 2.0
    for name, (x, y) in (("trimmer", bench.PSU_TRIMMER), ("LED", bench.PSU_LED)):
        assert f"the {name} {x:g} mm in" in section and f"{edge - y:.1f} mm from" in section, name
    assert f"a {bench.TRIMMER_HOLE:g} mm hole over the trimmer and a {bench.LED_HOLE:g} mm one over the LED" in section
    assert "Before X13 is printed, measure" in section and "`PSU_TRIMMER` or `PSU_LED`" in section
    assert "insulated trimmer screwdriver" in section and "Never with a steel screwdriver" in section
    assert "X15" in section and "X16" in section and "never fitted together" in section and "not hung" in section
    placing = BUILD.read_text().split("### Placing order 1")[1].split("Arrival checks")[0]
    assert "X13 once the bench supply has arrived" in placing and "X01, X09, X14, X15, X16, S01, S02" in placing
    assert "insulated" in _items()["hand-tools"]["name"]


def test_c1_trims_through_the_cover_and_knows_the_supplys_restart_time() -> None:
    row = _rows()["C1"]
    assert "only through the 7 mm hole in the mains cover X13" in row and "insulated trimmer screwdriver" in row
    assert "about 4 minutes" in row and "100 to 120 V" in row
    tether = BUILD.read_text().split("## 12. Tethered mode")[1]
    assert "about 4 minutes" in tether and "switched off at the wall and on again" not in tether


def test_c1_times_the_stop_delay_on_a_loaded_output_over_ten_presses() -> None:
    """R4-PW-4: a meter on an unloaded output, one press, cannot resolve a 0.2 s window."""
    row = _rows()["C1"]
    assert "LED in series with the 4.7 kohm 1 W resistor across a branch output" in row
    assert "ten presses" in row and "all ten inside 0.25 to 0.45 s" in row
    assert "a meter on a branch output at 240 fps" not in row
    assert 48.0**2 / 4700.0 < 1.0 * 0.6, "the resistor runs at about half its rating at 48 V"
    line = _items()["bridge-bench"]["name"]
    assert "LED" in line and "4.7 kohm 1 W" in line and "3.3 kohm" in line


def test_c1_checks_the_timer_relay_the_way_the_robot_uses_it() -> None:
    """R4-BP-4 / NEON-1 / OPUS-2: under fail-safe COM-NO wiring, CH1 starts open (pulled low by the 3.3 kohm
    pull-down) until the receiver links ~1 s after power-up; C1 tests that LOW->HIGH start first, plus the
    pre-energized start if stage 2 forces a two-stage power-up ahead of the key. The whole-second fallback
    (T1 = 1 s, stop_cut_timeout raised to 1.3 s) is gone: a module that cannot key 0.1 s is not used (Neon review
    2026-12-02, M15, F10)."""
    row = _rows()["C1"]
    assert "apply 5 V to the module with CH1 open" in row and "wait about 1 s, then apply 5 V to CH1" in row
    assert "tie CH1 to the 5 V lead first and only then apply 5 V to the module" in row
    assert "loop is already closed when the board's 5 V comes up" not in row
    assert "Open CH1" in row and "rather than grounding it" in row and "Pull CH1 low" not in row
    assert "3.3 kohm resistor from CH1 to DC-" in row
    assert "whole seconds is not used" in row and "`stop_cut_timeout`" not in row and "T1 + 0.3 s" not in row


def test_c1_reads_mode_11_as_the_robot_is_wired_and_uses_timings_a_hand_can_do() -> None:
    """R4-PW-7."""
    row = _rows()["C1"]
    assert "0.2 s, 2 s and 5 s" not in row and "pull it after 5 s" in row and "close it after 5 s" in row
    assert "MODE 11 can be chosen only with the PC's converter moved ahead of the board" in row
    assert "whether 0x6004 and 0x8003 each survived the key cycle" in row


def test_c1_says_what_each_clamp_outcome_changes_and_caps_the_fuse_test() -> None:
    """R4-PW-8."""
    row = _rows()["C1"]
    for outcome in ("(a) The write acts at once and is kept", "(b) At once, and lost", "(c) Only after a power cycle, and kept", "(d) Only after a cycle, and lost"):
        assert outcome in row, outcome
    assert "Stop and ask" in row.split("(d) Only after a cycle")[1][:260]
    commands = row.split("|")[3]
    assert "sysid.bench power-read-clamp --channel can4" in commands and "sysid.bench power-clamp-test --channel can4" in commands
    at_52_volts = row.split("Then the low end")[0]  # the 158% hold at 47.5 V has its own cap (Neon 2026-12-02, M15)
    assert "60 s pass" in at_52_volts and "opens within 60 s" in at_52_volts and "120 s" not in at_52_volts
    assert "within 60 s" in _items()["dump-fuse"]["notes"]
    from lowlevel import powerboard

    doc = powerboard.parse_param.__doc__
    assert "does not show the reply" not in doc and "page 15" in doc


def test_power_read_clamp_also_reads_the_remote_setting() -> None:
    """R4-PW-7: C1 records whether 0x6004 survives a key cycle, so something has to read it."""
    import struct

    from lowlevel import powerboard as pb

    class Board:
        def __init__(self, remote: int) -> None:
            self.remote, self.pending, self.sent = remote, [], []

        def send(self, frame) -> None:
            self.sent.append(frame)
            index = struct.unpack_from("<H", frame.data)[0]
            self.pending.append(pb.param_reply_frame(pb.Param(index), self.remote))

        def receive(self) -> list:
            frames, self.pending = self.pending, []
            return frames

    for remote in (0, 1):
        board = Board(remote)
        assert pb.read_setting(board, pb.Param.REMOTE_CONTROL, lambda: 0.0, lambda _s: None) == remote
        assert [f.can_id >> 24 for f in board.sent] == [pb.Type.READ_PARAM], "it only reads"
    reply = pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 45.0)
    assert pb.parse_param(reply, pb.Param.DISCHARGE_VOLTAGE) == pytest.approx(45.0)


def test_c3_bolts_a_drilled_gauge_bar_and_warns_about_the_el05_thread() -> None:
    row = _rows()["C3"]
    assert "gauge bar" in row and "4.5 mm at 24 mm centres" in row and "3.4 mm at 27 mm centres" in row
    assert "in the vise" in row and "three drive pins" in row and "3 mm deep" in row
    tools = _items()["hand-tools"]["name"]
    for thing in ("vise", "clamps", "wrenches", "hand drill", "3.4, 4.5, 6.6 and 16 mm bits"):
        assert thing in tools, thing


def test_order_one_buys_what_the_bench_steps_call_for() -> None:
    """R4-BP-12, order-1 part."""
    items = _items()
    consumables = items["consumables"]
    assert "Loctite 222" in consumables["name"] and "plate for the dump resistor" in consumables["name"]
    assert 150 * 150 * 6.35 * 2.70e-3 >= 300.0, "the plate is the 300 g of aluminium C1's fuse test asks for"
    assert "Two torque screwdrivers" in items["tools"]["name"]
    assert "0.5 N·m" not in items["tools"]["notes"], "CARBON-R12-2: stale 0.5 N·m torque figure in bom/items.yaml"
    for live in ("0.35 N·m", "0.4 N·m", "0.6 N·m", "1.0 N·m", "1.2 N·m"):
        assert live in items["tools"]["notes"], f"CARBON-R12-2: live torque {live!r} missing from bom/items.yaml tools notes"
    for key in ("consumables", "hand-tools", "tools"):
        assert "skip what you own" in items[key]["notes"] and items[key]["order"] == 1, key
    load = items["bench-load"]
    assert "16.3 kg" in load["name"] and "M8 threaded rod" in load["name"] and "fender washers" in load["name"]
    assert "nyloc" in load["name"] and "about 1 kg" in load["name"]
    assert "390 g" in _rows()["C1"]


def test_c4_tells_the_builder_the_sweep_needs_no_zero() -> None:
    row = _rows()["C4"]
    assert "chirps about wherever the output rests" in row and "twice the rated torque" in row
    assert "0.5 C a minute or more" not in row and "`still rising`" in row and "15-minute time constant" in row


def test_c4a_requires_40_newton_metres_clamped_and_reads_play_with_a_known_load() -> None:
    """R4-AC-3, R4-AC-4, R4-BP-6."""
    from sysid import bench

    row = _rows()["C4a"]
    what, commands, passes = row.split("|")[2:5]
    assert "40 N·m on the RS03, 16.3 kg" in commands and "20 N·m on the RS02, 8.15 kg" in commands
    assert "if the weights reach" not in row and "S-hook" not in row
    assert 16.3 * 9.81 * 0.25 == pytest.approx(40.0, abs=0.05)
    assert "not hung" in what and "M8 rod" in what and "fender washer" in what and "nyloc" in what
    assert "X15" in what and "X16" in what and "X11" in what and "Take X02 off" in what
    assert "1 kg plate (weighed)" in commands and "taken off" in commands and "30 mm from the axis" in commands
    assert "magnetic base on a cast iron weight plate" in commands and "Record every raw reading" in commands
    assert "rocking the lever by hand" not in row and "0.05 mm" not in row
    assert "less than 0.1 mm" in passes and "0.4 mrad" in passes
    assert 0.1 / 250.0 == pytest.approx(0.4e-3)
    assert "What a pass covers: walking" in passes and "What it does not cover: a 60 N shove" in passes and "62 N·m" in passes
    assert "gross check" in passes
    assert f"{bench.SOAK_HZ:g} Hz soak" in commands and f"{bench.SWEEP_AMPLITUDE:g} rad each way" in commands
    turns = bench.SOAK_HZ * 1800.0
    assert f"{turns:.0f} turns" in passes


def test_c4b_holds_the_clamped_bar_with_no_position_loop() -> None:
    """R4-AC-5."""
    from spec.actuators import ACTUATORS
    from sysid import bench

    row = _rows()["C4b"]
    commands = re.findall(r"`sysid\.bench (hold [^`]+)`", row)
    assert [re.search(r"--torque ([\d.]+)", c).group(1) for c in commands] == ["9.5", "7.7"]
    assert all("--clamped" in c and "--seconds 1800" in c for c in commands)
    assert f"{bench.CLAMPED_STOP:g} times" in row and "`PASS applied torque`" in row and "`settled`" in row
    assert "0.5 C a minute" not in row
    assert 9.5 < ACTUATORS["RS03"].stall_torque and 7.7 < ACTUATORS["RS06"].stall_torque
    sink = ACTUATORS["RS06"].rated_heat_sink
    assert sink == (130.0, 155.0) and f"{sink[0] * sink[1] / 100:.0f} cm2" in row
