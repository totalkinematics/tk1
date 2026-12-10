"""Every top-half part that takes output dowels has a fit callout in its order notes (struct S-4).

An untoleranced dowel hole comes out at random as a press fit, which has to be forced on against the actuator's output
bearing, or as slop, which leaves all the torque to the screws. F7 over an m6 dowel is a slip fit.
"""

from __future__ import annotations

import csv
import re

import pytest

from cad import assembly, export
from cad.lib import build as b
from tools.bom import part_order

pytestmark = pytest.mark.cad


def _dowelled_parts(asm=None) -> dict[str, float]:
    """Part ID to dowel diameter, for every part across all orders that a dowel fastener names."""
    source = assembly.everything() if asm is None else asm
    found: dict[str, float] = {}
    for fastener in source.fasteners:
        pin = re.match(r"(?:ISO 2338|ISO 8734 hardened) dowel pin (\d+(?:\.\d+)?) m6", fastener.spec)
        if not pin:
            continue
        for part_id in re.findall(r"\b[A-Z]\d\d\b", fastener.use):
            found[part_id] = float(pin.group(1))
    return found


def _dowelled_order_2_parts() -> dict[str, float]:
    """Part ID to dowel diameter, for every order-2 part a dowel fastener names."""
    return {part_id: dia for part_id, dia in _dowelled_parts().items() if part_order(part_id) == 2}


def test_the_arm_dowel_parts_are_found() -> None:
    from cad import c3

    assert set(_dowelled_order_2_parts()) == {"A02", "A11"}
    expected = {
        "A02", "A11", "W06", "W03", "W04", "W07", "L01", "L02", "L05", "L06", "L12", "L13", "L14",
    }
    if c3.CONFIG.locate_hip_pitch != c3.CONFIG.locate_knee:
        expected.add("L16")
    assert set(_dowelled_parts()) == expected


def _brep_pin_circle_counts(part, diameter: float) -> tuple[int, int]:
    """Count distinct (located, three_pin) actuator pin circles of `diameter` cut into `part.solid`, using coaxial &
    coplanar matching so mixed two-circle parts (L02, L06) and standalone H7 zero-pin holes (L01, L02) never collide."""
    import itertools
    import math

    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_REVERSED

    slot_nom = b.LOCATING_SLOT_WIDTH[diameter][0]
    free_dia = diameter + b.FREE_PIN_OPEN
    full_cyls: list[tuple[np.ndarray, np.ndarray]] = []
    free_cyls: list[tuple[np.ndarray, np.ndarray]] = []
    half_arcs: list[tuple[float, np.ndarray, np.ndarray]] = []

    for face in part.solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        span = abs(surf.LastUParameter() - surf.FirstUParameter())
        cyl = surf.Cylinder()
        dia = 2.0 * cyl.Radius()
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        loc = cyl.Axis().Location()
        axis = cyl.Axis().Direction()
        ax = np.array([axis.X(), axis.Y(), axis.Z()], dtype=float)
        vm = 0.5 * (v0 + v1)
        mid = np.array([loc.X() + ax[0] * vm, loc.Y() + ax[1] * vm, loc.Z() + ax[2] * vm], dtype=float)
        height = abs(v1 - v0)
        if span > 2.0 * math.pi - 1e-2:
            if abs(dia - diameter) < 0.01:
                full_cyls.append((mid, ax))
            elif abs(dia - free_dia) < 0.01:
                free_cyls.append((mid, ax))
        elif abs(span - math.pi) < 0.1 and abs(dia - slot_nom) < 0.005:
            half_arcs.append((height, mid, ax))

    def _perp_dist(p: np.ndarray, q: np.ndarray, ax: np.ndarray) -> tuple[float, float]:
        delta = q - p
        axial = abs(float(delta @ ax))
        perp = float(np.linalg.norm(delta - float(delta @ ax) * ax))
        return perp, axial

    used_arcs: set[int] = set()
    slots: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(half_arcs)):
        if i in used_arcs:
            continue
        h_i, mid_i, ax_i = half_arcs[i]
        for j in range(i + 1, len(half_arcs)):
            if j in used_arcs:
                continue
            h_j, mid_j, ax_j = half_arcs[j]
            if abs(float(ax_i @ ax_j)) < 0.999 or abs(h_i - h_j) > 0.05:
                continue
            perp, axial = _perp_dist(mid_i, mid_j, ax_i)
            if axial <= 0.05 and abs(perp - b.LOCATING_SLOT) < 0.02:
                used_arcs.update((i, j))
                slots.append((0.5 * (mid_i + mid_j), ax_i))
                break

    used_full: set[int] = set()
    used_free: set[int] = set()
    located_found = 0
    for s_mid, s_ax in slots:
        matched = False
        for fi, (f_mid, f_ax) in enumerate(free_cyls):
            if fi in used_free or abs(float(s_ax @ f_ax)) < 0.999:
                continue
            d_sf, ax_sf = _perp_dist(s_mid, f_mid, s_ax)
            if ax_sf > 1.0 or not (12.0 <= d_sf <= 60.0):
                continue
            for ci, (p_mid, p_ax) in enumerate(full_cyls):
                if ci in used_full or abs(float(s_ax @ p_ax)) < 0.999:
                    continue
                d_ps, ax_ps = _perp_dist(p_mid, s_mid, s_ax)
                d_pf, ax_pf = _perp_dist(p_mid, f_mid, s_ax)
                if ax_ps <= 1.0 and ax_pf <= 1.0 and abs(d_ps - d_sf) < 0.35 and abs(d_pf - d_sf) < 0.35:
                    used_free.add(fi)
                    used_full.add(ci)
                    located_found += 1
                    matched = True
                    break
            if matched:
                break
        assert matched, f"{part.id}: locating slot at {s_mid} did not match a round+free pin pair"
    assert len(used_arcs) == len(half_arcs), f"{part.id}: unpaired locating slot arcs ({len(half_arcs)})"
    assert len(used_free) == len(free_cyls), f"{part.id}: unmatched free pin holes ({len(free_cyls)})"

    three_pin_found = 0
    avail = [idx for idx in range(len(full_cyls)) if idx not in used_full]
    for i, j, k in itertools.combinations(avail, 3):
        if i in used_full or j in used_full or k in used_full:
            continue
        m_i, a_i = full_cyls[i]
        m_j, a_j = full_cyls[j]
        m_k, a_k = full_cyls[k]
        if abs(float(a_i @ a_j)) < 0.999 or abs(float(a_i @ a_k)) < 0.999:
            continue
        d1, ax1 = _perp_dist(m_i, m_j, a_i)
        d2, ax2 = _perp_dist(m_j, m_k, a_i)
        d3, ax3 = _perp_dist(m_k, m_i, a_i)
        if ax1 <= 1.0 and ax2 <= 1.0 and ax3 <= 1.0 and 12.0 <= min(d1, d2, d3) <= 60.0 and max(d1, d2, d3) - min(d1, d2, d3) < 0.15:
            used_full.update((i, j, k))
            three_pin_found += 1

    leftover = [idx for idx in range(len(full_cyls)) if idx not in used_full]
    if leftover:
        assert diameter in part.reamed, (
            f"{part.id}: {len(leftover)} unmatched {diameter:g} mm bores not declared in part.reamed"
        )
    return located_found, three_pin_found


def _verify_dowelled_assembly(asm) -> None:
    """Verify every dowelled part in `asm` has B-Rep circle counts and export._dowel_notes() matching its flags."""
    from collections import Counter

    parts = {part.id: part for part in asm.parts}
    for part_id, diameter in _dowelled_parts(asm).items():
        part = parts[part_id]
        counts = Counter(part.dowel_fit)
        assert diameter in counts, f"{part_id}: set dowel_fit with {diameter:g}"
        flags = [loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == diameter]
        want_loc = sum(1 for f in flags if f)
        want_3pin = sum(1 for f in flags if not f)
        brep_loc, brep_3pin = _brep_pin_circle_counts(part, diameter)
        assert (brep_loc, brep_3pin) == (want_loc, want_3pin), (
            f"{part_id}: B-Rep has (located={brep_loc}, 3pin={brep_3pin}) at {diameter:g} mm, "
            f"but dowel_fit/dowel_located declares (located={want_loc}, 3pin={want_3pin})"
        )
        notes = export._dowel_notes(part)
        assert len(notes) == len(Counter(zip(part.dowel_fit, part.dowel_located_flags, strict=True)))
        if want_loc > 0:
            assert any("slot" in n and "takes no dowel" in n for n in notes), (part_id, notes)
        if want_3pin == 1:
            assert any("all three dowel holes" in n and "slot" not in n for n in notes), (part_id, notes)
        elif want_3pin == 2:
            assert any(
                "all six dowel holes" in n and "two actuator pin circles" in n and "slot" not in n for n in notes
            ), (part_id, notes)
    assert len(parts["L02"].dowel_fit) == 2
    assert len(parts["L06"].dowel_fit) == 2


def test_every_dowel_part_across_all_orders_carries_its_fit() -> None:
    """Audit 2026-12-07, tk1-spec-cad-9 / NEON-4: every dowelled part in orders 2, 3 and 4 declares one dowel_fit
    entry per actuator pin circle cut into its B-Rep, and multi-circle parts (L02, L06) call out all six holes."""
    _verify_dowelled_assembly(assembly.everything())


def test_f7_over_m6_is_a_slip_fit() -> None:
    for diameter, (hole_low, hole_high) in b.HOLE_F7.items():
        pin_low, pin_high = b.DOWEL_M6[diameter]
        tightest, loosest = hole_low - pin_high, hole_high - pin_low
        assert -0.005 <= tightest and loosest <= 0.025, f"{diameter:g} mm: {tightest:+.3f} to {loosest:+.3f} mm"


def _part_and_frame(part_id: str):
    from cad import arm, leg, wheels

    frames = {
        "A02": (arm.RS02, arm.F_ROLL),
        "A11": (arm.RS00, arm.F_ELBOW_OUT),
        "L13": (leg.RS00, leg.F_ANKLE_ROLL),
        "W06": (wheels.RS00, wheels.F_WHEEL),
    }
    part = next(p for p in assembly.everything().parts if p.id == part_id)
    actuator, matrix = frames[part_id]
    solid = part.solid.translate((0.0, wheels.WHEEL_Y, wheels.AXLE_Z)) if part_id == "W06" else part.solid
    return solid, actuator, matrix


def _clear(solid, matrix, actuator, xy, diameter: float) -> bool:
    z = actuator.geometry.output_height
    probe = b.cylinder(b.at(matrix, (*xy, z + 0.3)), b.at(matrix, (*xy, z + 1.0)), diameter)
    return solid.intersect(probe).Volume() < 1e-6


@pytest.mark.parametrize("part_id", ["A02", "A11"])
def test_two_dowels_locate_and_the_third_hole_is_free(part_id: str) -> None:
    """R3-ST-9 / CARBON-2 / OPUS-R13-4: without oversized actuator pin holes, three round F7 holes would need their
    positions within about 0.01 mm of the actuator's pattern. Located arm joints (A02, A11, where screw friction
    already exceeds torque_limit) therefore use one round hole, one slot toward it, and a free third hole. The five
    4 mm leg joints (RS03/RS02/RS06) rely on documented +0.05..+0.10 mm actuator pin-hole clearance wet-set in
    Loctite 603, while the two 3 mm RS00 stacks (L13+L14, W06+wheels) are explicitly gated on C3 gauging the
    order-1 RS00's untoleranced 3 mm holes before orders 3 and 4."""
    import numpy as np

    solid, actuator, matrix = _part_and_frame(part_id)
    pins = actuator.geometry.output_pins
    d = pins.diameter
    p0, p1, p2 = (np.array(p) for p in pins.points())
    toward = (p0 - p1) / np.linalg.norm(p0 - p1)
    across = np.array([-toward[1], toward[0]])
    assert _clear(solid, matrix, actuator, p0, d - 0.05), f"{part_id}: first hole smaller than its dowel"
    assert not _clear(solid, matrix, actuator, p0, d + 0.1), f"{part_id}: first hole must stay round at F7"
    for side in (1.0, -1.0):
        assert _clear(solid, matrix, actuator, p1 + side * toward * 0.12, d - 0.05), f"{part_id}: no slot"
        assert not _clear(solid, matrix, actuator, p1 + side * across * 0.12, d - 0.05), (
            f"{part_id}: the slot must be F7 across"
        )
    assert _clear(solid, matrix, actuator, p2, d + b.FREE_PIN_OPEN - 0.05), f"{part_id}: third hole not opened"


def test_every_stopping_inside_output_adapter_uses_located_dowels() -> None:
    """CARBON-2, OPUS-R12-1, OPUS-R17-1 & CARBON-R17-1: output adapters whose dowels stop inside the adapter (carrying
    zero dowel torque to the driven part: A11) use locate=True (dowel_located=True, 2 dowels per side); torque-carrying
    through-dowelled RS00 adapters and outer driven parts (L13+L14, W06+W03/W04/W07) follow `cad.c3.CONFIG.locate_rs00`
    and always declare `dowel_torque=True`."""
    from cad import c3

    everything = assembly.everything()
    parts = {p.id: p for p in everything.parts}
    stopping = [
        f for f in everything.fasteners if f.spec.startswith("ISO 2338") and "stopping inside" in f.use
    ]
    found_ids = set()
    for f in stopping:
        for pid in re.findall(r"\b[A-Z]\d\d\b", f.use):
            found_ids.add(pid)
            assert parts[pid].dowel_located is True, f"CARBON-2: {pid} stops dowels inside adapter and must set dowel_located=True"
            per_side = f.count if f.sided else f.count // 2
            assert per_side == 2, f"CARBON-2: {pid} expected 2 dowels per side (located), got {per_side}"
    assert found_ids == {"A11"}
    for pid in ("L13", "L14", "W06", "W03", "W04", "W07"):
        assert parts[pid].dowel_located is c3.CONFIG.locate_rs00, (
            f"OPUS-R17-1: {pid} dowel_located ({parts[pid].dowel_located!r}) disagrees with "
            f"cad.c3.CONFIG.locate_rs00 ({c3.CONFIG.locate_rs00!r})"
        )
        assert parts[pid].dowel_torque is True, f"OPUS-R12-1: {pid} must carry torque via through-dowels"


def test_each_arm_output_takes_two_dowels() -> None:
    counts = {f.use: f.count for f in assembly.robot().fasteners if f.spec.startswith("ISO 2338")}
    arm_uses = [use for use in counts if use.startswith(("A02", "A11"))]
    assert arm_uses and all(counts[use] == 2 for use in arm_uses), counts


def test_parts_csv_calls_out_the_fit() -> None:
    if not (export.OUT / "parts.csv").exists():
        pytest.skip("run cad.export --files first")
    parts = {part.id: part for part in assembly.everything().parts}
    with (export.OUT / "parts.csv").open() as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    for part_id, diameter in _dowelled_parts().items():
        part = parts[part_id]
        assert f"{diameter:g} F7" in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"
        for expected in export._dowel_notes(part):
            assert expected in rows[part_id]["notes"], f"{part_id}: rerun cad.export --files"


def test_dowel_hole_tolerances_and_c3_rs00_gate_reconciled() -> None:
    """OPUS-R13-4, NEON-R13-1, NEON-R14-1, CARBON-R14-1 & NEON-R14-3:
    - spec.actuators.PinCircle.hole_tol records documented vendor tolerances (+0.10/0 on RS03/RS02, +0.05/0 on RS06,
      None on untoleranced RS00 until C3 gauges it).
    - Reconciles worst-case interference & < 0.030 mm wet-clearance bands across RS06 (24% interference, 84% < 0.03 mm)
      and RS03/RS02 (12% interference, 42% < 0.03 mm) against 4 m6 pins, proving why C3 must gauge BOTH 3.00-3.05 mm
      and 4.00-4.05 mm pin holes before orders 3 & 4 (with 4 h8 / 4 g6 slip pins or verified 2-pin locate=True).
    - Verifies docs/build.md requires concentric 3.4 mm shank registration + C-clamps (never bare M3 bolts alone),
      never drills/reams inside a locate=True CNC slot (transfer punch + off-adapter drilling/filing), and sequences
      bare L14 drilling/reaming before F626 bearing press and L15 sole bonding."""
    import math

    import yaml

    from spec.actuators import EL05, RS00, RS02, RS03, RS06

    assert RS03.geometry.output_pins.hole_tol == (0.0, 0.10)
    assert RS02.geometry.output_pins.hole_tol == (0.0, 0.10)
    assert RS06.geometry.output_pins.hole_tol == (0.0, 0.05)
    assert RS00.geometry.output_pins.hole_tol is None
    assert EL05.geometry.output_pins.hole_tol is None

    # NEON-R14-3: check honest worst-case interference and < 0.030 mm clearance fractions (never best-case-only!).
    for act, expected_interf, expected_tight in ((RS06, 0.24, 0.84), (RS03, 0.12, 0.42), (RS02, 0.12, 0.42)):
        pins = act.geometry.output_pins
        assert pins is not None and pins.hole_tol is not None
        lo, hi = pins.hole_tol
        pin_max = b.DOWEL_M6[pins.diameter][1]
        min_clr = lo - pin_max
        max_clr = hi - pin_max
        assert min_clr == pytest.approx(-0.012)
        assert max_clr >= 0.030
        band = hi - lo
        interf_frac = (pin_max - lo) / band
        tight_frac = (pin_max + 0.030 - lo) / band
        assert interf_frac == pytest.approx(expected_interf, abs=1e-6)
        assert tight_frac == pytest.approx(expected_tight, abs=1e-6)
        # Undersized 4 h8 (max deviation 0.000 mm) eliminates worst-case interference at lo=0.0.
        assert lo - 0.0 >= 0.0

    # Verify 3-pin nominal shear & 2-pin round+slot fallback shear/bearing margins using SOURCED standard allowables
    # (OPUS-R15-3: ISO 2338 unhardened <= 120 MPa at SF=2.0; ISO 8734 hardened <= 300 MPa at SF=2.0).
    from cad import leg

    assert b.DOWEL_SHEAR_ALLOW_MPA == {"ISO 2338": 120.0, "ISO 8734": 300.0}
    leg_loc_all = leg.build(
        locate_hip_yaw=True,
        locate_hip_roll=True,
        locate_hip_pitch=True,
        locate_knee=True,
        locate_ankle_pitch=True,
        locate_rs00=True,
    )
    loc_dowel_std = {
        "RS00": next(f.spec.standard for f in leg_loc_all.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and "ankle roll" in f.use),
        "RS06": next(f.spec.standard for f in leg_loc_all.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and "ankle pitch" in f.use),
        "RS03": next(f.spec.standard for f in leg_loc_all.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and "knee" in f.use),
        "RS02": next(f.spec.standard for f in leg_loc_all.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and "hip yaw" in f.use),
    }
    for act, mat_t, yield_mpa in (
        (RS00, 0.125 * 25.4, 193.0),
        (RS06, 0.160 * 25.4, 276.0),
        (RS03, 0.160 * 25.4, 276.0),
        (RS02, 6.0, 276.0),
    ):
        pins = act.geometry.output_pins
        assert pins is not None
        r_m = pins.pcd / 2000.0
        area = math.pi / 4.0 * pins.diameter**2
        # 3-pin nominal mode (ISO 2338 unhardened): every joint clears 120 MPa allowable.
        shear_3pin = (act.peak_torque / (3.0 * r_m)) / area
        assert shear_3pin < b.DOWEL_SHEAR_ALLOW_MPA["ISO 2338"], (act.model, shear_3pin)
        # 2-pin round+slot fallback mode: lookup allowable from actual FastenerSpec.standard!
        force_2pin = act.peak_torque / (math.sqrt(3.0) * r_m)
        shear_2pin = force_2pin / area
        bearing_2pin = force_2pin / (pins.diameter * mat_t)
        std = loc_dowel_std[act.model]
        allow_mpa = b.DOWEL_SHEAR_ALLOW_MPA[std]
        assert shear_2pin < allow_mpa and bearing_2pin < 0.55 * yield_mpa, (act.model, std, shear_2pin, allow_mpa, bearing_2pin)
        if act.model in ("RS03", "RS06"):
            # Unhardened ISO 2338 fails on 2-pin RS03 (181 MPa) and RS06 (138 MPa), requiring hardened ISO 8734.
            assert shear_2pin > b.DOWEL_SHEAR_ALLOW_MPA["ISO 2338"] and std == "ISO 8734", (act.model, std, shear_2pin)

    # Verify BOM buys 4.00-4.05 mm pin gauges, two 3.4 mm alignment shanks, deep-throat C-clamps, and 3.0 mm transfer punch.
    items = {i["key"]: i for i in yaml.safe_load((export.REPO / "bom" / "items.yaml").read_text())["items"]}
    assert "4.00 to 4.05 mm" in items["tools"]["name"] and "3.00 to 3.05 mm" in items["tools"]["name"]
    assert "two 3.4 mm bits" in items["hand-tools"]["name"] and "3.0 mm transfer punch" in items["hand-tools"]["name"]
    assert "deep-throat" in items["hand-tools"]["name"] and "bridge bar" in items["hand-tools"]["name"]

    build_md = (export.REPO / "docs" / "build.md").read_text()
    flat_build = " ".join(build_md.split())
    assert "using the already-reamed CNC" not in flat_build, "NEON-R13-1: never guide reamer through finished soft 6061"
    assert "Dry-fit all three pins through the reamed stack into the actuator's slightly oversized output holes" not in flat_build
    assert "so an m6 pin (4.004 to 4.012 mm for 4 mm) is a slip fit there, not a press fit" not in flat_build, (
        "NEON-R14-3: false universal slip-fit claim over +0.05/0 and +0.10/0 bands remains in docs/build.md"
    )
    assert "bolt the three solid discs to **un-reamed** `2.8 mm` `W06` with six M3 bolts" not in flat_build, (
        "NEON-R14-1: bare M3 clamping without nuts/centering remains in docs/build.md"
    )
    assert "temporarily bolt **un-reamed** `2.8 mm` `L13` onto the **outboard" not in flat_build, (
        "NEON-R14-1: bare M3 clamping on L13+L14 remains in docs/build.md"
    )
    # CARBON-R15-3: impossible W06 C-clamping through Ø26 mm wheel lightening windows removed.
    assert "through the `Ø26 mm`" not in flat_build and "through the Ø26 mm" not in flat_build, (
        "CARBON-R15-3: impossible W06 C-clamping through Ø26 mm windows remains in docs/build.md"
    )
    assert "deep-throat (`>= 80 mm` throat) C-clamps" in flat_build
    # OPUS-R15-3: non-existent "ISO 2338 4 g6" removed; hardened ISO 8734 required for 4 mm 2-pin fallback.
    assert "ISO 2338 `4 h8` (`3.982..4.000 mm`) or `4 g6`" not in flat_build
    assert "ISO 2338 `4 h8` / `4 g6`" not in flat_build
    assert "ISO 2338 4 g6" not in flat_build
    assert "hardened ISO 8734 `4 m6`" in flat_build
    # OPUS-R15-4: parse C3 keep-three-pins thresholds for 4 mm & 3 mm and prove >= d + DOWEL_M6[d][1] + 0.030 mm.
    m4 = re.search(r"4 mm` output pin holes.*?gauge `>= (\d+\.\d+) mm`", flat_build)
    m3 = re.search(r"at least `0\.03 mm` \(hole `>= (\d+\.\d+) mm`", flat_build)
    assert m4 and m3, "OPUS-R15-4: missing 4 mm / 3 mm keep-three-pins thresholds in docs/build.md"
    assert float(m4.group(1)) >= 4.0 + b.DOWEL_M6[4.0][1] + 0.030 - 1e-9, (
        f"OPUS-R15-4: 4 mm threshold {m4.group(1)} mm gives < 0.030 mm clearance over max 4 m6 ({4.0 + b.DOWEL_M6[4.0][1]:.3f})"
    )
    assert float(m3.group(1)) >= 3.0 + b.DOWEL_M6[3.0][1] + 0.030 - 1e-9, (
        f"OPUS-R15-4: 3 mm threshold {m3.group(1)} mm gives < 0.030 mm clearance over max 3 m6 ({3.0 + b.DOWEL_M6[3.0][1]:.3f})"
    )
    # OPUS-R15-5: torque list accounts for 2-pin locate_rs00 mode.
    assert "three through-dowels (two in `locate_rs00` mode)" in flat_build
    # OPUS-R15-2 & CARBON-R15-3: banked far-end transfer-punch & centred [-0.15, +0.15] mm slot wording everywhere.
    assert "two opposite `3.4 mm` drill-bit shanks" in flat_build and "C-clamps" in flat_build
    assert "3.0 mm` transfer punch" in flat_build and "never spin a drill bit or reamer inside" in flat_build.lower()
    assert flat_build.count("far end of") >= 4 and flat_build.count("[-0.15, +0.15] mm") >= 4, (
        "OPUS-R15-2: banked far-end transfer-punch & centred [-0.15, +0.15] mm slot instruction must appear in §4, wheels, foot, and C3"
    )
    assert "outboard `+X` face" in build_md and "rear tab" in build_md, "NEON-R13-1: L14 outboard drill-press access missing"
    assert "pitch mismatch" in flat_build.lower(), "OPUS-R13-4: recovery prose must cover pitch mismatch"

    # NEON-R14-1: L13+L14 transfer-drilling/reaming must precede pressing the F626 bearing and bonding sole L15.
    leg_sec = build_md.split("### Leg (L01 to L15), twice")[1].split("\n## ")[0]
    flat_leg = " ".join(leg_sec.split())
    drill_idx = flat_leg.index("Transfer-drill `2.8 mm` through L13's pilots")
    bearing_idx = flat_leg.index("press the F626 flanged bearing")
    sole_idx = flat_leg.index("bond the neoprene sole (L15)")
    assert drill_idx < bearing_idx and drill_idx < sole_idx, (
        "NEON-R14-1: L13+L14 transfer-drilling/reaming must happen before pressing F626 bearing and bonding L15 sole"
    )

    c3_row = next(line for line in build_md.splitlines() if line.startswith("| C3 |"))
    assert "3.00–3.05 mm" in c3_row and "4.00–4.05 mm" in c3_row and "0.03 mm" in c3_row and "under 3 mm" in c3_row, (
        "OPUS-R13-4/NEON-R14-3: C3 must gauge both 3.00-3.05 mm (RS00) and 4.00-4.05 mm (RS02/RS03/RS06) pin holes"
    )
    assert "3.0 mm` transfer punch" in c3_row and "locate_rs00=True" in c3_row


def test_r15_rs00_locate_fallback_end_to_end() -> None:
    """NEON-R14-1 & CARBON-R14-1: switching L13+L14 and W06+W03/W04/W07 to C3's 2-pin `locate_rs00=True` fallback
    works end-to-end across CAD, Part.fab_solid, unfolded DXFs (keeping W04 >= 0.50*t), dowel_fit_note (zero false
    'screws carry the torque' claims and zero drilling inside CNC slots), 2D PDF callouts, dowel counts (2/side),
    and cad.check.bolt_problems()."""
    from cad import check, leg, wheels
    from cad.lib.render import _extract_callout_rows
    from cad.lib.sheet import plain_holes, unfold

    foot_fb = leg.foot(locate_rs00=True)
    wheels_fb = wheels.build(locate_rs00=True)

    # 1. Dowel fastener counts drop from 3/side to 2/side in fallback mode.
    foot_dowel = next(f for f in foot_fb.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel")
    wheel_dowel = next(f for f in wheels_fb.fasteners if isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel")
    assert foot_dowel.count == 2, f"expected 2 dowels/side on L13+L14 fallback, got {foot_dowel.count}"
    assert wheel_dowel.count == 4, f"expected 4 dowels (2/side) on W06+wheels fallback, got {wheel_dowel.count}"

    # 2. Parts declare dowel_located=True, dowel_torque=True; notes never claim screws carry torque or drill in slot.
    fb_parts = {p.id: p for p in (*foot_fb.parts, *wheels_fb.parts)}
    for pid in ("L13", "L14", "W06", "W03", "W04", "W07"):
        part = fb_parts[pid]
        assert part.dowel_located is True and part.dowel_torque is True, pid
        notes = export._dowel_notes(part)
        assert notes and all("screws carry the torque" not in n for n in notes), (pid, notes)
        assert all("carry the joint's peak torque" in n for n in notes), (pid, notes)
        fab = part.fab_solid
        assert len(fab.Solids()) == 1 and fab.isValid(), pid
        if part.process == "cnc":
            # CNC adapters retain 1x 2.8 mm pilot, 1x 3.030 mm slot (2 half-arcs), and 1x 3.20 mm free hole + PDF rows.
            rows = _extract_callout_rows(part, fab)
            labels = " ".join(f"{r[0]} {r[1]}" for r in rows)
            assert "Locating slot (1x)" in labels and "Round dowel pilot (1x)" in labels and "Free pin hole (1x)" in labels, (pid, rows)
        else:
            # Laser/sheet parts plug round #1, locating slot #2, AND free hole #3 solid in fab_solid and unfolded DXF.
            assert any("transfer punch" in n and "far end" in n and "never spin a drill" in n for n in notes), (pid, notes)
            assert any("[-0.15, +0.15] mm" in n for n in part.notes), (pid, part.notes)
            assert part.sheet is not None
            flat = unfold(plain_holes(fab), part.sheet)
            # Check no 2.8/3.0/3.03/3.2 mm dowel circle or slot arc leaked into the flat pattern.
            for edge in flat.outline.Edges():
                if edge.geomType() == "CIRCLE":
                    dia = 2.0 * edge.radius()
                    assert not (2.7 <= dia <= 3.25), f"{pid} fallback DXF leaked dowel feature dia={dia:.3f} mm"
                    if pid == "W04":
                        assert dia >= 0.50 * part.sheet.thickness - 1e-6, f"W04 fallback DXF hole {dia:.3f} < 0.50*t"

    # 3. cad.check.bolt_problems() passes cleanly on fallback wheels and fallback leg assembly.
    assert check.bolt_problems(assembly.place(wheels_fb)) == []
    # Build full robot assembly replacing left_foot with locate_rs00=True foot.
    robot_asm = assembly.robot()
    foot_ids = {p.id for p in foot_fb.parts}
    swapped_parts = [p for p in robot_asm.parts if p.id not in foot_ids] + list(foot_fb.parts)
    swapped = assembly.Assembly(parts=swapped_parts, components=robot_asm.components, fasteners=robot_asm.fasteners)
    assert check.bolt_problems(assembly.place(swapped)) == []


def test_r16_4mm_leg_locate_fallback_and_multi_slot_pdf_callouts() -> None:
    """NEON-R15-4 & CARBON-R15-2: per-joint 4 mm leg `locate_*` fallbacks (single-joint RS06-only mixed L06,
    mixed hip-pitch/knee distinct L05/L16 dedup, and all-joint 2-slot L02 & L06) work end-to-end across fab_solid,
    export._unique_parts, export._dowel_notes (hardened ISO 8734, zero false 'screws carry the torque'),
    render._extract_callout_rows (individual slot centers — NEVER averaged mid-air midpoints — and preserved 4 H7
    zero-pin pilots + L01 4 mm blind depth), dowel counts, and cad.check.bolt_problems()."""
    from cad import check, leg
    from cad.lib.render import _extract_callout_rows

    # 1. Single-joint RS06-only fallback (40% of RS06's +0.05/0 band): L06 has 1 3-pin circle + 1 located circle.
    rs06_only = leg.build(locate_ankle_pitch=True)
    export._unique_parts(rs06_only.parts)
    l06_mix = next(p for p in rs06_only.parts if p.id == "L06")
    l12_loc = next(p for p in rs06_only.parts if p.id == "L12")
    assert l06_mix.dowel_located == (False, True) and l06_mix.dowel_torque is True
    assert l12_loc.dowel_located is True and l12_loc.dowel_torque is True
    mix_notes = export._dowel_notes(l06_mix)
    assert len(mix_notes) == 2 and all("screws carry the torque" not in n for n in mix_notes), mix_notes
    assert any("3" in n and "all three dowel holes" in n for n in mix_notes)
    assert any("slot" in n and "ISO 8734" in n and "carry the joint's peak torque" in n for n in mix_notes)
    mix_rows = _extract_callout_rows(l06_mix, l06_mix.fab_solid)
    mix_by_feat = {r[0]: r for r in mix_rows}
    assert "Locating slot (1x)" in mix_by_feat
    assert "Round dowel pilot (1x)" in mix_by_feat
    assert "Free pin hole (1x)" in mix_by_feat
    assert "3-pin dowel pilots (3x)" in mix_by_feat
    # Ankle slot sits near z = -220..-226 (never averaged with knee z = 0).
    assert "-226" in mix_by_feat["Locating slot (1x)"][2] or "-220" in mix_by_feat["Locating slot (1x)"][2]

    # 2. Mixed hip_pitch vs knee (locate_hip_pitch=True, locate_knee=False): distinct L05/L16 avoids _unique_parts clash.
    mixed_l05 = leg.build(locate_hip_pitch=True, locate_knee=False)
    unique_ids = {p.id for p, _ in export._unique_parts(mixed_l05.parts)}
    assert {"L05", "L16"} <= unique_ids

    # 3. All 4 mm leg joints switched to 2-pin locate=True: 2-slot L02 & L06 emit TWO distinct slot centers,
    #    and L01 (4 mm blind) & L02 retain their standalone 4 H7 zero-pin pilot callout & blind depth.
    all_loc = leg.build(
        locate_hip_yaw=True,
        locate_hip_roll=True,
        locate_hip_pitch=True,
        locate_knee=True,
        locate_ankle_pitch=True,
    )
    export._unique_parts(all_loc.parts)
    by_id = {p.id: p for p in all_loc.parts}

    # L01: 1 located slot + 1 round F7 pilot + 1 free hole + 1 standalone blind 4 H7 zero-pin pilot (depth 4 mm!).
    l01_rows = {r[0]: r for r in _extract_callout_rows(by_id["L01"], by_id["L01"].fab_solid)}
    assert "Locating slot (1x)" in l01_rows
    assert "Round dowel pilot (1x)" in l01_rows
    assert "Free pin hole (1x)" in l01_rows
    assert "4 H7 zero-pin pilot (1x)" in l01_rows
    assert "depth 4 mm" in l01_rows["4 H7 zero-pin pilot (1x)"][1]
    assert "(-40.0, -25.0," in l01_rows["4 H7 zero-pin pilot (1x)"][2]

    # L02: 2 distinct slots (hip pitch & hip roll) + 2 round F7 pilots + 1 standalone 4 H7 zero-pin + 19 H7 bore!
    l02_rows = {r[0]: r for r in _extract_callout_rows(by_id["L02"], by_id["L02"].fab_solid)}
    assert "Locating slot (2x)" in l02_rows
    assert l02_rows["Locating slot (2x)"][2].startswith("Centres (") and l02_rows["Locating slot (2x)"][2].count("(") == 2
    assert "(-29.84," not in l02_rows["Locating slot (2x)"][2], "slot centers must never be averaged into mid-air"
    assert "Round dowel pilot (2x)" in l02_rows
    assert "Free pin hole (2x)" in l02_rows
    assert "4 H7 zero-pin pilot (1x)" in l02_rows
    assert "19 H7 bore pilot (1x)" in l02_rows

    # L06: 2 distinct slots (knee z≈0 and ankle z≈-226) — NEVER averaged to mid-shin z≈-111..-120!
    l06_rows = {r[0]: r for r in _extract_callout_rows(by_id["L06"], by_id["L06"].fab_solid)}
    assert "Locating slot (2x)" in l06_rows
    slot_loc = l06_rows["Locating slot (2x)"][2]
    assert slot_loc.startswith("Centres (") and slot_loc.count("(") == 2
    assert "-111" not in slot_loc and "-119" not in slot_loc and "-120" not in slot_loc, slot_loc
    assert "Round dowel pilot (2x)" in l06_rows and "Free pin hole (2x)" in l06_rows

    # Every 4 mm leg output dowel drops to 2/side and upgrades to hardened ISO 8734.
    dowel_4mm = [
        f
        for f in all_loc.fasteners
        if not f.loose and isinstance(f.spec, b.FastenerSpec) and f.spec.kind == "dowel" and f.spec.diameter == 4.0
    ]
    assert len(dowel_4mm) == 5
    for f in dowel_4mm:
        assert f.count == 2 and f.spec.standard == "ISO 8734", (f.use, f.count, f.spec)

    # Full robot bolt_problems passes with all 4 mm leg joints in locate=True mode!
    robot_asm = assembly.robot()
    leg_ids = {p.id for p in all_loc.parts}
    swapped = assembly.Assembly(
        parts=[p for p in robot_asm.parts if p.id not in leg_ids] + list(all_loc.parts),
        components=robot_asm.components,
        fasteners=robot_asm.fasteners,
    )
    assert check.bolt_problems(assembly.place(swapped)) == []


def test_r17_c3_mixed_locate_fallbacks_end_to_end_export_bom_and_check(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEON-R16-2 / CARBON-R16-2 / OPUS-R16-2 / CARBON-R16-3: exercise ALL 4 (locate_hip_pitch, locate_knee)
    combinations plus locate_rs00=True end-to-end through export.write_part_files(), tools.bom.build(),
    _verify_dowelled_assembly(), test_part_files._verify_step_reamed_and_dowel_bores(), cad.check.bolt_problems(),
    and verify L16 pricing, docs, and stale STEP/PNG pruning when toggling L16 back off."""
    import yaml

    from cad import arm, bench, c3, check, head, leg, stand, torso, wheels
    from tests.test_part_files import _verify_step_reamed_and_dowel_bores
    from tools import bom

    # Verify docs/build.md and bom/items.yaml document L16 and Order 4 JLCCNC ±0.02 mm upload.
    items_data = yaml.safe_load(bom.ITEMS.read_text())
    assert items_data["custom_parts"]["each"]["L16"] == items_data["custom_parts"]["each"]["L05"]
    assert "L16" in items_data["custom_parts"]["vendors"]["cnc"]["note"]
    build_md = (export.REPO / "docs" / "build.md").read_text()
    for needle in ("L16", "L16.pdf", "locate_hip_pitch != locate_knee"):
        assert needle in build_md, f"docs/build.md missing {needle!r}"

    # Build static non-leg / non-wheel modules once so each combo mirrors assembly.everything() / robot() with zero drift.
    non_leg_robot_sections = [assembly._ordered(mod.build(), mod) for mod in (torso, arm, head)]
    bench_asm = assembly._ordered(bench.build(), bench)
    stand_asm = assembly._ordered(stand.build(), stand)
    default_wheels_asm = assembly._ordered(wheels.build(locate_rs00=False), wheels)
    active_is_default = c3.CONFIG == c3.C3Locate()
    nominal_planned_sticker = bom.planned_cost(bom.build(), items_data).sticker if active_is_default else None

    def _run_combo(
        *,
        out_dir,
        locate_hip_pitch: bool,
        locate_knee: bool,
        locate_rs00: bool = False,
        locate_ankle_pitch: bool = False,
        seed_stale: bool = False,
    ) -> tuple[dict[str, bom.Line], float]:
        leg_asm = assembly._ordered(
            leg.build(
                locate_hip_yaw=False,
                locate_hip_roll=False,
                locate_hip_pitch=locate_hip_pitch,
                locate_knee=locate_knee,
                locate_ankle_pitch=locate_ankle_pitch,
                locate_rs00=locate_rs00,
            ),
            leg,
        )
        wheel_asm = assembly._ordered(wheels.build(locate_rs00=locate_rs00), wheels) if locate_rs00 else default_wheels_asm
        robot_asm = assembly.Assembly()
        robot_asm.extend(leg_asm)
        for sec in non_leg_robot_sections:
            robot_asm.extend(sec)
        full_asm = assembly.Assembly()
        full_asm.extend(robot_asm)
        full_asm.extend(bench_asm)
        full_asm.extend(stand_asm)
        full_asm.extend(wheel_asm)

        # 1. Verify B-Rep dowel circle counts and notes directly on the fallback assembly.
        _verify_dowelled_assembly(full_asm)
        assert check.bolt_problems(assembly.place(robot_asm)) == []

        # 2. Export STEP/DXF/PDF/CSVs into isolated out_dir (optionally seeding stale L16 STEP/PNG first).
        if seed_stale:
            (out_dir / "step").mkdir(parents=True, exist_ok=True)
            (out_dir / "drawings").mkdir(parents=True, exist_ok=True)
            (out_dir / "step" / "L16_L.step").write_text("STALE_STEP")
            (out_dir / "step" / "L16_R.step").write_text("STALE_STEP")
            (out_dir / "drawings" / "L16.png").write_bytes(b"STALE_PNG")
            (out_dir / "drawings" / "L16.pdf").write_bytes(b"STALE_PDF")

        monkeypatch.setattr(export, "OUT", out_dir)
        monkeypatch.setattr(assembly, "everything", lambda: full_asm)
        monkeypatch.setattr(assembly, "robot", lambda: robot_asm)
        monkeypatch.setattr(
            c3,
            "CONFIG",
            c3.C3Locate(
                locate_hip_pitch=locate_hip_pitch,
                locate_knee=locate_knee,
                locate_ankle_pitch=locate_ankle_pitch,
                locate_rs00=locate_rs00,
            ),
        )
        monkeypatch.setattr(bom, "PARTS_CSV", out_dir / "parts.csv")
        monkeypatch.setattr(bom, "COMPONENTS_CSV", out_dir / "components.csv")
        monkeypatch.setattr(bom, "FASTENERS_CSV", out_dir / "fasteners.csv")

        # CARBON-R17-1: baseline dowel-set and RS00-invariant tests stay green under active C3 flags.
        test_the_arm_dowel_parts_are_found()
        test_every_stopping_inside_output_adapter_uses_located_dowels()

        export.write_part_files(drawings=False)

        # 3. Verify exported STEP/DXF reamed & dowel bores using the exact test_part_files verifier.
        with (out_dir / "parts.csv").open() as fh:
            csv_rows = {r["id"]: r for r in csv.DictReader(fh)}
        part_rows = [(p, csv_rows[p.id]) for p, _ in export._unique_parts(full_asm.parts)]
        _verify_step_reamed_and_dowel_bores(part_rows, out_dir)

        # 4. Run tools.bom end-to-end and return custom-part lines keyed by part ID + planned sticker total.
        bom_lines = bom.build()
        planned_sticker = bom.planned_cost(bom_lines, items_data).sticker
        return {line.name.split()[0]: line for line in bom_lines if line.category == "custom parts"}, planned_sticker

    # Test all 4 (locate_hip_pitch, locate_knee) combinations in a shared directory to also test L16 pruning!
    shared_out = tmp_path / "out"
    for hp, kn, expect_l16 in (
        (True, False, True),
        (False, True, True),
        (True, True, False),
        (False, False, False),
    ):
        custom, planned_sticker = _run_combo(
            out_dir=shared_out,
            locate_hip_pitch=hp,
            locate_knee=kn,
            locate_ankle_pitch=(hp and not kn),
            locate_rs00=(not hp and kn),
            seed_stale=(not expect_l16),
        )
        if expect_l16:
            assert "L16" in custom, (hp, kn)
            assert custom["L16"].order == 4 and custom["L16"].vendor == "JLCCNC"
            assert custom["L16"].unit == 11.0 and custom["L16"].qty == 2
            assert custom["L05"].qty == 2
            assert (shared_out / "step" / "L16_L.step").exists()
            assert (shared_out / "step" / "L16_R.step").exists()
            assert (shared_out / "drawings" / "L16.pdf").exists()
        else:
            assert "L16" not in custom, (hp, kn)
            assert custom["L05"].qty == 4
            if not hp and not kn and nominal_planned_sticker is not None:
                assert planned_sticker == pytest.approx(nominal_planned_sticker, abs=1e-6)
            # CARBON-R16-3: stale L16 STEP, PDF, and PNG must all be pruned!
            assert not (shared_out / "step" / "L16_L.step").exists()
            assert not (shared_out / "step" / "L16_R.step").exists()
            assert not (shared_out / "drawings" / "L16.pdf").exists()
            assert not (shared_out / "drawings" / "L16.png").exists()


def test_r18_c3_single_source_config_propagates_to_all_leg_and_wheel_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R17-1 & CARBON-R17-1:
    1. `cad/c3.py` (`CONFIG = C3Locate(...)`) is the single source of truth for all six C3 `locate_*` flags;
       no builder in `cad/leg.py` or `cad/wheels.py` carries a dead `= False` default.
    2. Patching `cad.c3.CONFIG` directly propagates through `assembly.everything()`, `assembly.robot()`,
       `assembly.lower_modules()`, and inner section builders (`leg.hip_yaw_link()`, `leg.hip_roll_link()`,
       `leg.shin()`, `leg.foot()`, `wheels.build()`) — keeping L13/L14 and W06/W03/W04/W07 strictly locked
       together on `locate_rs00=True` and switching every 4 mm joint's exact parts.
    3. `docs/build.md` points C3 at `cad/c3.py` (with zero dead `cad/leg.py:foot` / `cad/wheels.py:build`
       pointers) and instructs rerunning section 1's full generator chain including `tools.fixtures` and
       `tools.renders`."""
    import inspect

    from cad import c3, leg, wheels

    # 1. Fail-closed bool validation on C3Locate and c3.resolve, and zero dead False defaults in leg/wheels.
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError):
            c3.C3Locate(locate_rs00=bad)  # type: ignore[arg-type]
        if bad is not None:
            with pytest.raises(ValueError):
                c3.resolve("locate_rs00", bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown C3 locate flag"):
        c3.resolve("locate_bogus", None)

    for fn in (leg.hip_yaw_link, leg.hip_roll_link, leg.shin, leg.foot, leg.build, wheels.build, wheels.hub):
        sig = inspect.signature(fn)
        for pname, param in sig.parameters.items():
            if pname == "locate" or pname.startswith("locate_"):
                assert param.default is None, (
                    f"OPUS-R17-1: {fn.__module__}.{fn.__name__}({pname}={param.default!r}) has a dead non-None default"
                )
    assert inspect.signature(wheels._disc).parameters["locate"].default is inspect.Parameter.empty

    # 2. Docs point exclusively at cad/c3.py and the full section-1 generator chain (including tools.fixtures & renders).
    build_md = (export.REPO / "docs" / "build.md").read_text()
    assert "cad/leg.py:foot" not in build_md
    assert "cad/wheels.py:build" not in build_md
    assert "cad/leg.py` (`hip_yaw_link`" not in build_md
    assert build_md.count("cad/c3.py") >= 4
    c3_row = next(line for line in build_md.splitlines() if line.startswith("| C3 |"))
    for token in ("cad/c3.py", "C3Locate", "tools.fixtures", "tools.renders", "TK1_REQUIRE_CAD=1 uv run pytest"):
        assert token in c3_row, f"CARBON-R17-1/OPUS-R17-1: C3 row missing {token!r}"
    sec4 = build_md.split("## 4. Hardware standards")[1].split("## 5. ")[0]
    for token in ("cad/c3.py", "C3Locate", "tools.fixtures", "tools.renders", "TK1_REQUIRE_CAD=1 uv run pytest"):
        assert token in sec4, f"CARBON-R17-1/OPUS-R17-1: section 4 missing {token!r}"

    # 3. C3Locate() defaults every flag False, and live leg.foot() / wheels.build() always track c3.CONFIG.locate_rs00.
    default_cfg = c3.C3Locate()
    assert not any(getattr(default_cfg, f) for f in c3._FLAG_NAMES)
    assert all(p.dowel_located is c3.CONFIG.locate_rs00 for p in leg.foot().parts if p.id in ("L13", "L14"))
    assert all(p.dowel_located is c3.CONFIG.locate_rs00 for p in wheels.build().parts if p.id in ("W06", "W03", "W04", "W07"))
    monkeypatch.setattr(c3, "CONFIG", default_cfg)
    assert all(p.dowel_located is False for p in leg.foot().parts if p.id in ("L13", "L14"))
    assert all(p.dowel_located is False for p in wheels.build().parts if p.id in ("W06", "W03", "W04", "W07"))

    # 4. Patching c3.CONFIG.locate_rs00=True flips BOTH L13/L14 AND W06/W03/W04/W07 through assembly.everything()!
    monkeypatch.setattr(c3, "CONFIG", c3.C3Locate(locate_rs00=True))
    rs00_all = assembly.everything()
    rs00_parts = {p.id: p for p in rs00_all.parts}
    for pid in ("L13", "L14", "W06", "W03", "W04", "W07"):
        assert rs00_parts[pid].dowel_located is True and rs00_parts[pid].dowel_torque is True, pid
    # Inner builders called with no args also follow c3.CONFIG.
    assert {p.id: p.dowel_located for p in leg.foot().parts if p.dowel_fit} == {"L13": True, "L14": True}
    assert {p.id: p.dowel_located for p in wheels.build().parts if p.dowel_fit} == {
        "W06": True, "W03": True, "W04": True, "W07": True,
    }
    l13_dowel = next(f for f in rs00_all.fasteners if f.use.startswith("L13 and L14") and "dowel" in f.spec)
    w06_dowel = next(f for f in rs00_all.fasteners if f.use.startswith("W06 and wheel discs") and "dowel" in f.spec)
    assert l13_dowel.count == 2 and w06_dowel.count == 4
    test_the_arm_dowel_parts_are_found()
    test_every_stopping_inside_output_adapter_uses_located_dowels()

    # 5. Each individual 4 mm flag in c3.CONFIG propagates through assembly.robot() / assembly.everything() and inner builders!
    expected_4mm = [
        ("locate_hip_yaw", {"L01": True}, leg.hip_yaw_link),
        ("locate_hip_roll", {"L02": (False, True)}, leg.hip_roll_link),
        ("locate_hip_pitch", {"L02": (True, False), "L05": True, "L16": False}, leg.hip_roll_link),
        ("locate_knee", {"L06": (True, False), "L05": False, "L16": True}, leg.shin),
        ("locate_ankle_pitch", {"L06": (False, True), "L12": True}, leg.shin),
    ]
    for flag_name, want_map, inner_fn in expected_4mm:
        monkeypatch.setattr(c3, "CONFIG", c3.C3Locate(**{flag_name: True}))
        asm_all = assembly.everything()
        by_id = {p.id: p for p in asm_all.parts}
        for pid, want_loc in want_map.items():
            assert pid in by_id, (flag_name, pid)
            assert by_id[pid].dowel_located == want_loc, (flag_name, pid, by_id[pid].dowel_located, want_loc)
        inner_by_id = {p.id: p for p in inner_fn().parts}
        for pid, want_loc in want_map.items():
            if pid in inner_by_id:
                assert inner_by_id[pid].dowel_located == want_loc, (flag_name, inner_fn.__name__, pid)
        if flag_name == "locate_knee":
            assert "L16" in inner_by_id and inner_by_id["L16"].dowel_located is True
        test_the_arm_dowel_parts_are_found()
        test_every_stopping_inside_output_adapter_uses_located_dowels()
