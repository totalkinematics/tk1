"""Neon review 2026-12-02, tk1 CAD and mechanical checks (M14 and the CAD minors)."""

import numpy as np
import pytest

from spec.robot import DIMENSIONS


def test_a_held_payload_rides_in_one_hand() -> None:
    """M14 (torque_check): the arm scenarios pose the left arm alone, but the payload was added to both hands, 1 kg
    where 0.5 kg was meant."""
    from tools import torque_check

    bare = torque_check._bodies(False, 0.0)
    held = torque_check._bodies(False, 0.5)
    assert sum(b.mass for b in held.values()) == pytest.approx(sum(b.mass for b in bare.values()) + 0.5)
    assert held["right_hand"].mass == pytest.approx(bare["right_hand"].mass)
    estimate = torque_check._bodies(True, 0.5)
    bare_estimate = torque_check._bodies(True, 0.0)
    assert sum(b.mass for b in estimate.values()) == pytest.approx(sum(b.mass for b in bare_estimate.values()) + 0.5)


def test_the_centre_of_pressure_is_judged_against_the_foot_both_ways() -> None:
    """M14 (torque_check): the fore-aft bounds hardcoded the sole site's 25 mm offset and nothing checked the side
    to side one against the foot's 80 mm width."""
    import mujoco

    from sim.model import build_mjcf
    from tools import torque_check

    model = mujoco.MjModel.from_xml_string(build_mjcf(torque_check._bodies(False, 0.0)))
    centred = np.array([0.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    assert torque_check.cop_problem(model, "left", centred) is None
    outside = centred.copy()
    outside[3] = 100.0 * (DIMENSIONS.foot_width / 2 + 0.01)
    assert "side" in torque_check.cop_problem(model, "left", outside)
    # re-check tk1-hardware-3 R3-5: a sole that would pull on the floor divided by a negative load and passed
    assert "pull" in torque_check.cop_problem(model, "left", np.array([0.0, 0.0, -100.0, 0.0, 0.0, 0.0]))


def test_walking_carrying_the_payload_is_a_case() -> None:
    """M14 (torque_check): hip roll had 6.5% margin walking empty-handed and no case carried the 0.5 kg."""
    from tools import torque_check

    carried = [s for s in torque_check.SCENARIOS if s.balance_on and s.payload_kg > 0 and s.duty and s.duty < 1]
    # re-check tk1-hardware-3 R3-1: on the far leg the object adds to the hip roll's moment, so both legs are asked,
    # and the right leg's joints are judged, not skipped
    assert {s.balance_on for s in carried} == {"left", "right"}
    model, torque, _ = torque_check._solve(next(s for s in carried if s.balance_on == "right"), False)
    far = abs(float(torque[model.joint("right_hip_roll").dofadr[0]]))
    model, torque, _ = torque_check._solve(next(s for s in carried if s.balance_on == "left"), False)
    near = abs(float(torque[model.joint("left_hip_roll").dofadr[0]]))
    assert far > near
    assert torque_check._left("right_hip_roll") == "left_hip_roll"


def test_the_waist_gap_holds_at_the_long_end_of_the_tolerances() -> None:
    """M14 (waist): 1.0 mm nominal from the tab screw tips to L01's flange shrinks to about 0.43 mm with a long M4x10
    and thin sheets, under WAIST_GAP. The check now takes the worst tip and the flange sits lower to keep the gap."""
    from cad import check, leg
    from cad.lib import build as b

    screw = leg.WAIST_SCREW
    assert leg.WAIST_TIP_SPREAD >= b.length_tolerance(screw.length) + 0.25
    assert leg.UNDER_WAIST_TIPS - leg.WAIST_TIP_SPREAD >= check.WAIST_GAP


def test_the_waist_sweep_takes_hip_roll_and_pitch_with_the_yaw() -> None:
    """M14 (waist): the sweep turned hip yaw alone, so a link below L01 that a rolled or pitched hip lifts toward P02
    was never looked at."""
    from cad import check

    poses = check.waist_poses("left_hip_yaw", 5)
    assert any(p.get("left_hip_roll", 0.0) != 0.0 and p.get("left_hip_pitch", 0.0) != 0.0 for p in poses)
    assert sum(1 for p in poses if set(p) == {"left_hip_yaw"}) == 5


def test_both_l01_gussets_sit_flush_with_its_web() -> None:
    """M14 (waist): the +y gusset started at 25.0, a holdover from a 5 mm PLATE, and stood 0.936 mm in from the web."""
    from cad import leg

    low, high = leg.GUSSET_Y
    assert low == -leg.L01_WEB_HALF and high + leg.PLATE == pytest.approx(leg.L01_WEB_HALF)


def _step_thread_depth(actuator) -> float:
    """The output thread's depth in the vendor's STEP, measured as tests/test_actuator_interfaces.py measures it."""
    from cad.lib import build as b
    from cad.lib import vendor

    bolts = actuator.geometry.output_bolts
    holes = vendor.holes_on_circle(actuator.geometry.step, bolts.pcd, b.SCREWS[bolts.thread].tap_drill / 2.0)
    return actuator.geometry.output_height - min(h.z0 for h in holes)


def test_l01s_hip_yaw_screws_do_not_bottom_in_the_rs02_steps_thread() -> None:
    """M14 (waist): lowering L01's flange 0.5 mm lengthened the computed hip yaw screw from M4x10 to M4x12, which reaches
    6.08 mm into a thread the STEP gives as 6.0 deep (the drawing says 7.0). C3 reads one RS02's depth, so L01 is sized
    to the shallower, where one screw is legal at both."""
    from cad import leg
    from cad.lib import build as b
    from spec.actuators import RS02

    screw = next(
        f.spec
        for f in leg.hip_yaw_link().fasteners
        if f.use == "L01 to hip yaw output" and f.spec.startswith("ISO 4762")
    )
    length = int(screw.split()[2].split("x")[1])
    stack = leg.YAW_MOUNT_Z - RS02.geometry.output_height - leg.FLANGE_Z - leg.YAW_BORE
    assert length + b.length_tolerance(length) - stack <= _step_thread_depth(RS02) - b.MIN_BOTTOM_GAP, screw
    assert length - stack >= b.thread_diameter("M4") - 1e-6, screw


def test_the_spec_carries_the_steps_shallower_output_threads() -> None:
    """M14 (waist): L01 is sized to the STEP's RS02 thread, so the spec carries that depth, and carries it right."""
    from spec.actuators import ACTUATORS

    for actuator in ACTUATORS.values():
        bolts = actuator.geometry.output_bolts
        measured = _step_thread_depth(actuator) if actuator.model != "EL05" else None
        if bolts.step_depth is not None:
            assert bolts.step_depth == pytest.approx(measured, abs=0.05), actuator.model
        elif measured is not None:
            assert bolts.depth <= measured + 0.05, f"{actuator.model}: STEP {measured:.2f} mm, no step_depth"


def test_screws_into_our_blind_threads_stop_in_the_full_thread() -> None:
    """M14 (ankle block): L10's and L11's side-edge holes are drilled and tapped 9.0 mm, where a bottoming tap leaves 7.5 mm
    of full thread, and the typed M3x12 reached 7.94 mm at nominal and 8.97 at worst. X12's blind M4 holes had the same
    fault: an M4x12 reached 6.0 to 6.35 mm into 6.85 drilled, 4.75 of it full thread, under C4's lever arm."""
    from cad import bench, leg
    from cad.lib import build as b

    ankle = [f for f in leg.ankle().fasteners if f.use == "ankle block sides to front and rear plates"]
    assert len(ankle) == 1
    length = ankle[0].spec.length
    assert b.flat_head_reach("M3", length, leg.PLATE, None) <= b.full_thread("M3", leg.BLOCK_TAP) + 1e-6, ankle[0].spec
    x12 = [f for f in bench.build().fasteners if f.use == "X02 to X12"]
    assert len(x12) == 1
    length = x12[0].spec.length
    washer = b.WASHER_THICKNESS["M4"] if "washer" in x12[0].spec else 0.0
    reach = length + b.length_tolerance(length) - (bench.OUTPUT_FLOOR + washer - X02_PRINT_TOLERANCE)
    # re-check tk1-hardware-3 R3-3: through-tapped, so the limit is the RS00 output face under it, kept 1 mm off
    assert bench.CONVERTER_TAP == bench.CONVERTER_T
    assert reach <= bench.CONVERTER_T - 1.0 + 1e-6, x12[0].spec


X02_PRINT_TOLERANCE = 0.2
"""mm a printed part's thickness may be off: X02 is PA6-CF, not machined."""


def _rim_problems(margin: float = 0.5) -> list[tuple[str, str, tuple[float, ...]]]:
    """Countersinks whose rim comes within `margin` mm of an edge of their part, or breaks out of it: points a little
    outside the rim, just under the face, that are not in the part."""
    import math

    import cadquery as cq
    import numpy as np

    from cad import assembly
    from cad.lib.sheet import countersinks

    seen: set[str] = set()
    out = []
    for part in assembly.everything().parts:
        if part.id in seen:
            continue
        seen.add(part.id)
        for sink in countersinks(part.solid):
            axis = np.asarray(sink.axis, dtype=float)
            axis /= np.linalg.norm(axis)
            u = np.cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0))
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            centre = np.asarray(sink.rim_centre, dtype=float) + axis * 0.05
            radius = sink.rim / 2.0 + margin
            for k in range(32):
                angle = 2.0 * math.pi * k / 32
                point = centre + radius * (math.cos(angle) * u + math.sin(angle) * v)
                if not part.solid.isInside(cq.Vector(*point), 1e-4):
                    out.append((part.id, sink.thread, tuple(round(float(c), 2) for c in sink.rim_centre)))
                    break
    return out


BREAKOUT = {"L08", "L09"}
"""Parts whose countersinks come within 0.5 mm of an edge, open as the owner's decision."""


def test_no_other_countersink_rim_comes_near_an_edge() -> None:
    """M14 (ankle block): no check looked at where a cone's rim lands. Only L08's and L09's do, below."""
    stray = [p for p in _rim_problems() if p[0] not in BREAKOUT]
    assert not stray, stray


@pytest.mark.xfail(
    strict=True,
    reason="Neon review 2026-12-02, M14: L08's and L09's eight M3 cones, 6.9 mm across on L10's and L11's mid-planes, "
    "break out of the plates' ends by 0.275 mm. Lengthening the plates closes the 2.4 mm to the foot's rear tab; the "
    "fix is the owner's decision (fix-tk1-hardware.md, D8)",
)
def test_the_ankle_blocks_countersinks_stay_inside_their_plates() -> None:
    assert not [p for p in _rim_problems() if p[0] in BREAKOUT]


def _strap_problems(thickness: float) -> list[str]:
    from cad import torso

    packs = [(torso.PACK_INNER_X, torso.PACK_INNER_X + thickness), (-torso.PACK_INNER_X - thickness, -torso.PACK_INNER_X)]
    out = [
        f"a {thickness:g} mm pack spans x {lo:g} to {hi:g}, past P04's floor"
        for lo, hi in packs
        if lo < -torso.TRAY_HALF_DEPTH or hi > torso.TRAY_HALF_DEPTH
    ]
    half_w, half_l = torso.STRAP_SLOT[0] / 2.0, torso.STRAP_SLOT[1] / 2.0
    for x, y in torso.STRAP_SLOTS:
        if abs(y) - half_l < torso.BATTERY[1] / 2.0 and any(x + half_w > lo and x - half_w < hi for lo, hi in packs):
            out.append(f"the strap slot at ({x:g}, {y:g}) lies under a {thickness:g} mm pack")
    return out


@pytest.mark.xfail(
    strict=True,
    reason="Neon review 2026-12-02, M14: P04's nine strap slots lie under 45 mm packs and a 48 mm pack overhangs its "
    "floor; where the straps pass is the owner's decision with the pack (fix-tk1-hardware.md, D7)",
)
def test_the_packs_sit_on_p04_and_its_strap_slots_lie_outside_them() -> None:
    from cad import torso

    assert not _strap_problems(torso.BATTERY[0]) + _strap_problems(48.0)


def test_the_build_guide_does_not_call_p04_ready_for_the_documented_packs() -> None:
    """M14 (P04): the guide said cad.check passes packs up to 48 x 158 x 52 mm, which checks solids, not straps."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "docs" / "build.md").read_text()
    assert "`cad.check` passes with packs up to 48 x 158 x 52 mm" not in text
    assert "one over 48 x 158 x 52 mm goes through `cad.check`" not in text
    assert "P04 is not ready to cut for any pack" in text
    assert "felt laid on the floor under each pack" in " ".join(text.split())


def test_the_mass_table_adds_up_to_the_model() -> None:
    """M14 (parity): tools/mass_table.csv summed 1.24 kg under assets/inertials.json: it left out the fasteners and the
    structure reserve the model carries."""
    import csv
    import json
    from pathlib import Path

    from spec.kinematics import link_names

    repo = Path(__file__).resolve().parent.parent
    with (repo / "tools" / "mass_table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    table = sum(int(r["qty"]) * float(r["cad_g_each"]) for r in rows)
    bodies = json.loads((repo / "assets" / "inertials.json").read_text())
    model = 1000.0 * sum(bodies[link]["mass"] for link in link_names())
    rounding = 0.05 * sum(int(r["qty"]) for r in rows)
    assert abs(table - model) <= rounding, f"mass table {table:.1f} g, model {model:.1f} g"


def test_components_csv_bills_each_actuator_to_its_own_group() -> None:
    """M14 (parity): keyed on the name alone, components.csv put all six RS00s and all six RS02s under leg_actuators."""
    import csv
    from collections import Counter
    from pathlib import Path

    from spec.kinematics import JOINTS
    from tools import bom

    path = Path(__file__).resolve().parent.parent / "cad" / "out" / "components.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for model in ("RS00", "RS02"):
        mine = [r for r in rows if r["component"] == f"RobStride {model}"]
        assert {r["group"] for r in mine} >= {"arm_actuators", "leg_actuators"}, mine
        assert sum(int(r["qty_legged"]) for r in mine) == Counter(j.actuator.model for j in JOINTS)[model], mine
        assert bom._components()[f"RobStride {model}"] == sum(int(r["qty_on_robot"]) for r in mine)


def test_x02_into_x12_is_torqued_under_half_its_strip_load() -> None:
    """M14 (blind threads) + NEON-R16-1/CARBON-R16-1/OPUS-R16-1: X02->X12 seats on a DIN 125 M4 washer into through-
    tapped X12 at 0.8 N·m, keeping strip <= 0.50x, PA6-CF bearing stress <= 30 MPa at K_STRIP (<= 25 MPa dry), and
    friction above both RS00 stall/rated torque and the series X12->RS00 M3 output joint."""
    import math
    import re
    from pathlib import Path

    from cad import bench
    from cad.lib import build as b
    from spec.actuators import RS00

    x12 = next(f for f in bench.build().fasteners if f.use == "X02 to X12")
    assert x12.spec.washers == 1 and "DIN 125 washer" in x12.spec
    length = x12.spec.length
    under = bench.OUTPUT_FLOOR
    washer = b.WASHER_THICKNESS["M4"]
    washer_tol = b.WASHER_TOL["M4"]
    # X02 is printed (±0.20 mm) plus ISO 7089 M4 washer (±0.10 mm); X12 is tapped through.
    engaged_total = min(
        length - b.length_tolerance(length) - (under + washer + X02_PRINT_TOLERANCE + washer_tol),
        bench.CONVERTER_T,
    )
    engaged = engaged_total - b.POINT_PITCHES * b.PITCH["M4"]
    assert engaged_total == pytest.approx(4.35, abs=0.05) and engaged == pytest.approx(2.95, abs=0.05)
    strip = 0.6 * math.pi * 4.0 * engaged * b.AL_THREAD_SHEAR_MPA
    strip_preload = bench.X12_TORQUE / (b.NUT_FACTOR_STRIP * 0.004)
    assert strip_preload <= 0.5 * strip, f"{engaged:.2f} mm of full thread strips at {strip:.0f} N"
    washer_area = math.pi / 4.0 * (b.WASHER_OD["M4"] ** 2 - b.SCREWS["M4"].clearance ** 2)
    assert strip_preload / washer_area <= 30.0, f"X02->X12 bearing stress {strip_preload / washer_area:.1f} MPa > 30 MPa"
    clamp_preload = bench.X12_TORQUE / (b.NUT_FACTOR_CLAMP * 0.004)
    x02_x12_fric = 6 * 0.15 * clamp_preload * 0.012
    rs00_series_fric = 6 * 0.15 * (b.RS00_OUTPUT_TORQUE / (b.NUT_FACTOR_CLAMP * 0.003)) * (RS00.geometry.output_bolts.pcd / 2000.0)
    assert x02_x12_fric >= 2.5 * RS00.stall_torque and x02_x12_fric > RS00.rated_torque and x02_x12_fric > rs00_series_fric, (
        f"X02->X12 friction {x02_x12_fric:.1f} N·m must beat stall/rated and series X12->RS00 ({rs00_series_fric:.1f} N·m)"
    )
    text = " ".join((Path(__file__).resolve().parent.parent / "docs" / "build.md").read_text().split())
    stated = re.search(r"M4 into X12 ([\d.]+) N·m", text)
    assert stated and float(stated.group(1)) == pytest.approx(bench.X12_TORQUE), "section 4 must give X12's torque"
    assert "4.35 mm" in text and "2.95 mm" in text
    assert "8 M3 x 12 flat heads" not in text


def test_the_legged_fasteners_weigh_what_the_mass_table_says() -> None:
    """Neon re-check 2026-12-02, tk1-hardware-3 R3-4: fasteners.csv's qty_legged counted the removable zero pins, 4.7 g
    the mass table and inertials.json leave out."""
    import csv
    from pathlib import Path

    from cad import assembly

    root = Path(__file__).resolve().parent.parent
    with open(root / "cad" / "out" / "fasteners.csv", newline="") as fh:
        listed = sum(int(r["qty_legged"]) * float(r["mass_g_each"]) for r in csv.DictReader(fh))
    weighed = 1000.0 * sum(f.mass for f in assembly.robot_fasteners())
    assert listed == pytest.approx(weighed, abs=1.0)  # mass_g_each is rounded per row


def test_the_plates_screws_into_the_standoffs_are_computed_from_the_thread_the_bom_asks_for() -> None:
    """Neon re-check 2026-12-02, tk1-hardware-3 R3-6: the thigh and shin plates' M4x12 flat heads were typed in, against
    the rule that screw lengths are computed, and no line said how deep a standoff's thread must be for them."""
    import re
    from pathlib import Path

    from cad import leg
    from cad.lib import build as b
    from cad.lib.hardware import STANDOFF_THREAD

    repo = Path(__file__).resolve().parents[1]
    source = (repo / "cad" / "leg.py").read_text()
    assert not re.search(r'"ISO 10642 M\d+x\d+', source), "a flat head typed into cad/leg.py"
    assert leg.STANDOFF_SCREW == b.flat_head("M4", b.seated_grip("M4", leg.PLATE, None), STANDOFF_THREAD)
    assert b.flat_head("M4", b.seated_grip("M4", leg.PLATE, None), 8.0) != leg.STANDOFF_SCREW, "the depth decides it"
    uses = {f.use: f.spec for part in (leg.thigh(), leg.shin()) for f in part.fasteners}
    assert uses["thigh plates to standoffs"] == uses["shin plates to standoffs"] == leg.STANDOFF_SCREW
    items = (repo / "bom" / "items.yaml").read_text()
    assert items.count(f"with at least {STANDOFF_THREAD:g} mm of full thread at each end") == 2
    arrival = (Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text()
    assert "turn it in by hand until it stops" in arrival and "a depth gauge in each end" not in arrival


def test_output_screws_are_sized_to_the_shallower_thread_where_one_is_legal(monkeypatch: pytest.MonkeyPatch) -> None:
    """tk1-hardware-4 R4-4: output_screw sizes to the output bolts' least_depth (tk1-hardware-3 R3-2), which shortened
    X02's, A02's and the gauge bar's RS02 screws, and nothing held it there: reverting the default to the drawing's
    depth left every test passing. Each call the bench and the arm make must give the screw least_depth gives, or, where
    no screw is legal there, the drawing's."""
    from cad import arm, bench, leg, wheels
    from cad.lib import build as b

    original = b.output_screw
    calls = []

    def recording(actuator, stack, counterbore=False, depth=None, **kwargs):
        spec = original(actuator, stack, counterbore, depth, **kwargs)
        calls.append((actuator, stack, counterbore, depth, kwargs, spec))
        return spec

    monkeypatch.setattr(b, "output_screw", recording)
    bench.build()
    arm.build()
    leg.build()
    wheels.build()
    rs02 = [call for call in calls if call[0].model == "RS02" and call[3] is None]
    assert len(rs02) >= 4, rs02
    for actuator, stack, counterbore, depth, kwargs, spec in calls:
        if actuator.model == "EL05":
            continue
        bolts = actuator.geometry.output_bolts
        try:
            shallow = original(actuator, stack, counterbore, bolts.least_depth, **kwargs)
        except ValueError:
            shallow = None
        if depth is None:
            assert spec == (shallow or original(actuator, stack, counterbore, bolts.depth, **kwargs)), (actuator.model, stack)
        if actuator.model == "RS02" and depth is None:
            assert shallow is not None and spec == shallow, stack
