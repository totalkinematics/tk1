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
    ("X15", "X11"),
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

    spacer, lever = parts["X15"].solid.BoundingBox(), parts["X14"].solid.BoundingBox()
    assert spacer.ymin == pytest.approx(bench.X02_PLANE), "the spacer sits on the output face, as X02 does"
    assert lever.ymin == pytest.approx(spacer.ymax) and bench.LEVER_SPACER == pytest.approx(9.525)
    assert lever.ymin - bench.PLATE > 5.0, "the lever sags 2 to 3 mm over X01's edge at 40 N.m"
    assert spacer.xlen == pytest.approx(bench.LEVER_SPACER_OD) and bench.LEVER_SPACER_OD < 71.0 - 2.0, "down X01's bore"
    assert bom.part_order("X15") == 1 and parts["X15"].process == "laser"


@pytest.mark.cad
@pytest.mark.parametrize("model", ["RS03", "RS02"])
def test_the_lever_and_its_spacer_take_the_output_pattern(parts, model: str) -> None:
    """R4-AC-4: the order-1 RS02 is proof-loaded too, so X14 and X15 carry its six M4 holes beside the RS03's."""
    from cad import bench
    from cad.lib import build as b

    actuator, frame = {"RS03": (RS03, bench.F_MOUNT), "RS02": (RS02, bench.F_RS02_ON_X02)}[model]
    clearance = b.SCREWS["M4"].clearance
    top = bench.X02_PLANE + bench.LEVER_SPACER + bench.PLATE
    for x, z in bench._xz(frame, actuator.geometry.output_bolts):
        probe = b.cylinder((x, bench.X02_PLANE - 1.0, z), (x, top + 1.0, z), clearance - 0.1)
        for part_id in ("X14", "X15"):
            assert parts[part_id].solid.intersect(probe).Volume() < 1e-6, f"{part_id}: {model} hole at ({x:.1f}, {z:.1f})"
    both = bench._xz(bench.F_MOUNT, RS03.geometry.output_bolts), bench.RS02_ON_X02
    assert bench._web(both[0], clearance, both[1], clearance) >= 2.0, "the two hole sets keep a web between them"


@pytest.mark.cad
def test_the_lever_screws_are_computed_through_the_new_stack() -> None:
    from cad import bench
    from cad.lib import build as b

    specs = {f.use: f.spec for f in bench.build().fasteners}
    stacks = {
        "X14 through X15 to the RS03 output": (RS03, bench.LEVER_SPACER + bench.PLATE),
        "X14 through X15 and X11 to the RS02 output": (RS02, bench.RS02_SPACER_T + bench.LEVER_SPACER + bench.PLATE),
    }
    for use, (actuator, stack) in stacks.items():
        spec = specs[use]
        assert spec == b.output_screw(actuator, stack), spec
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
    assert specs["gauge bar to the RS02 output"] == b.output_screw(RS02, bench.BAR_THICKNESS)
    assert specs["gauge bar to the RS00 output"] == b.output_screw(RS00, bench.BAR_THICKNESS)
    spec = specs["gauge bar to the EL05 output, the bar resting on its three drive pins"]
    pins = EL05.geometry.output_pins
    assert bench.EL05_PINS == pytest.approx(2.7) and pins.pcd + pins.diameter < bench.BAR_WIDTH, "all three pins under the bar"
    length = int(re.search(r"M4x(\d+)", spec).group(1))
    stack = bench.EL05_PINS + bench.BAR_THICKNESS + (b.WASHER_THICKNESS["M4"] if "washer" in spec else 0.0)
    depth = EL05.geometry.output_bolts.depth
    assert 2.0 <= length - stack <= depth - b.BOTTOM_CLEARANCE + 1e-6, spec
    assert length + b.length_tolerance(length) - stack <= depth - b.MIN_BOTTOM_GAP, "the longest screw stops short"
    items = {item["key"]: item for item in __import__("yaml").safe_load(bom.ITEMS.read_text())["items"]}
    assert "gauge bar" in items["lever-bar"]["name"] and "4.5 mm at 24 mm" in items["lever-bar"]["notes"]
    assert RS02.geometry.output_bolts.pcd == EL05.geometry.output_bolts.pcd == 24.0 and RS00.geometry.output_bolts.pcd == 27.0
