"""What a vendor cuts from the exported files is the part in the STEP."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import cadquery as cq
import ezdxf
import pytest

from cad import export
from cad.lib.part import REAM_STOCK
from cad.lib.sheet import countersinks

pytestmark = pytest.mark.cad


@pytest.fixture(scope="module")
def parts():
    if not (export.OUT / "parts.csv").exists():
        pytest.skip("run cad.export --files first")
    with (export.OUT / "parts.csv").open() as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    return [(part, rows[part.id]) for part, _ in export._unique_parts()]


def test_parts_csv_lists_every_countersink_in_the_step(parts) -> None:
    for part, row in parts:
        listed = sum(int(n) for n in re.findall(r"(\d+) x M", row["countersinks"]))
        assert listed == len(countersinks(part.solid)), f"{part.id}: rerun cad.export --files"


def test_every_dxf_hole_is_a_hole_in_the_part(parts) -> None:
    """A DXF circle with no matching bore in the solid is a section through a countersink, not a hole to cut.
    On single-face flat plates, normal full-360° bores in the STEP must match DXF CIRCLE counts 1-to-1 (Deep-W2 MAJ-5)."""
    import math

    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    from cad.lib import build as b

    for part, row in parts:
        bores = {
            round(2 * edge.radius(), 2)
            for face in part.solid.Faces()
            if face.geomType() == "CYLINDER"
            for edge in face.Edges()
            if edge.geomType() == "CIRCLE"
        }
        for name in row["files"].split():
            if not name.endswith(".dxf"):
                continue
            space = ezdxf.readfile(export.OUT / "dxf" / name).modelspace()
            drawn = [round(2 * circle.dxf.radius, 2) for circle in space.query("CIRCLE")]
            undersized = (*part.reamed, *part.dowel_fit) if part.process == "cnc" else part.reamed
            omitted = () if part.process == "cnc" else part.dowel_fit
            omitted_free = (
                ()
                if part.process == "cnc"
                else tuple(
                    d + b.FREE_PIN_OPEN
                    for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True)
                    if loc
                )
            )
            for diameter in drawn:
                pilot = any(abs(diameter - (d - REAM_STOCK)) < 0.02 for d in undersized)
                assert pilot or any(abs(diameter - bore) < 0.02 for bore in bores), f"{name}: {diameter} mm hole not in the part"
            for finished in undersized:
                assert not any(abs(d - finished) < 0.02 for d in drawn), (
                    f"{name}: cut its {finished} H7/F7 holes undersize"
                )
            for omitted_d in omitted:
                assert not any(abs(d - omitted_d) < 0.02 or abs(d - (omitted_d - REAM_STOCK)) < 0.02 for d in drawn), (
                    f"{name}: match-drilled {omitted_d} F7 dowel holes must be omitted from laser/sheet DXF"
                )
            for omitted_f in omitted_free:
                assert not any(abs(d - omitted_f) < 0.02 for d in drawn), (
                    f"{name}: match-drilled located free hole {omitted_f} mm must be omitted from laser/sheet DXF"
                )
            # Single-face flat plates: 1-to-1 count parity between full-360° normal cylinders in the solid and DXF CIRCLEs.
            if part.sheet is not None and len(part.sheet.faces) == 1:
                n = np.asarray(part.sheet.faces[0].normal, dtype=float)
                n /= np.linalg.norm(n)
                expected_circles: list[float] = []
                for face in part.solid.Faces():
                    surf = BRepAdaptor_Surface(face.wrapped)
                    if surf.GetType() != GeomAbs_Cylinder:
                        continue
                    if abs(surf.LastUParameter() - surf.FirstUParameter()) < 2.0 * math.pi - 1e-2:
                        continue
                    d = surf.Cylinder().Axis().Direction()
                    if abs(float(np.dot((d.X(), d.Y(), d.Z()), n))) < 0.999:
                        continue
                    dia = round(2.0 * surf.Cylinder().Radius(), 2)
                    if any(abs(dia - o) < 0.02 for o in (*omitted, *omitted_free)):
                        continue
                    if any(abs(dia - u) < 0.02 for u in undersized):
                        dia = round(dia - REAM_STOCK, 2)
                    expected_circles.append(dia)
                assert len(drawn) == len(expected_circles), (
                    f"{name}: flat-plate DXF has {len(drawn)} CIRCLEs vs {len(expected_circles)} normal cylinders "
                    f"(dxf={sorted(drawn)}, solid={sorted(expected_circles)})"
                )


def test_reamed_holes_are_ordered_undersize(parts) -> None:
    """No vendor here holds IT7 (H7 or F7), so every H7 and round F7 hole is cut REAM_STOCK under and reamed."""
    for part, row in parts:
        h7 = {float(d) for d in re.findall(r"(\d+(?:\.\d+)?) H7", row["notes"])}
        assert h7 == set(part.reamed), f"{part.id}: H7 holes {sorted(h7)}, reamed {sorted(part.reamed)}"
        f7 = {float(d) for d in re.findall(r"(\d+(?:\.\d+)?) F7", row["notes"])}
        assert f7 == set(part.dowel_fit), f"{part.id}: F7 holes {sorted(f7)}, dowel_fit {sorted(part.dowel_fit)}"
        for finished in (*part.reamed, *part.dowel_fit):
            assert f"{finished - REAM_STOCK:g} mm" in row["notes"], f"{part.id}: notes must give the undersize"


def test_no_cut_part_has_an_open_screw_notch(parts) -> None:
    """A screw, clinch-nut, or reamed-pilot hole that breaks into another cutout reaches the DXF as an arc, not a
    circle: a notch that no countersinking, tapping, or PEM insertion service takes and no screw head seats in
    (X01's RS02 holes once broke into its bore, BP2-03; expanded for clinch/pilot radii in Deep-W2 MAJ-5)."""
    from cad import bench, torso, waist
    from cad.lib.build import SCREWS

    base_radii = {
        *(round(d / 2, 2) for s in SCREWS.values() for d in (s.clearance, s.tap_drill)),
        round(bench.LEVER_SPACER_HOLE / 2, 2),
        round(waist.NUT_HOLE / 2, 2),
        round(torso.IMU_NUT_HOLE / 2, 2),
        round(2.3 / 2, 2),
    }
    for part, row in parts:
        radii = base_radii | {round((d - REAM_STOCK) / 2, 2) for d in (*part.reamed, *part.dowel_fit)}
        for name in row["files"].split():
            if not name.endswith(".dxf"):
                continue
            space = ezdxf.readfile(export.OUT / "dxf" / name).modelspace()
            notches = [a for a in space.query("ARC") if round(a.dxf.radius, 2) in radii]
            assert not notches, f"{name}: {len(notches)} screw/clinch/pilot holes open into another cutout"


def test_build_md_says_who_cuts_every_countersink() -> None:
    """Each cut part with countersinks is in build.md's countersinking table, and SendCutSend gets only what it can cut."""
    if not (export.OUT / "parts.csv").exists():
        pytest.skip("run cad.export --files first")
    text = (export.REPO / "docs" / "build.md").read_text()
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) == 3 and "Countersinks cut by" not in line and re.fullmatch(r"[A-Z]\d\d(, [A-Z]\d\d)*", cells[0]):
            for part_id in cells[0].split(", "):
                rows[part_id] = cells[1]
    with (export.OUT / "parts.csv").open() as handle:
        for part in csv.DictReader(handle):
            if part["process"] not in ("laser", "sheet") or not part["countersinks"]:
                continue
            assert part["id"] in rows, f"{part['id']} has countersinks; add it to docs/build.md's countersinking table"
            if rows[part["id"]].startswith("SendCutSend"):
                thickness = float(part["thickness_mm"])
                deepest = max(float(d) for d in re.findall(r"([\d.]+) deep", part["countersinks"]))
                assert thickness >= 0.125 * 25.4 - 0.01, part["id"]
                assert deepest <= 0.6 * thickness, f"{part['id']}: {deepest} mm deep in {thickness} mm"


def test_fasteners_csv_splits_every_fastener_by_order() -> None:
    """The fastener buy is placed per order, so each row says how many each order needs; together they make the total."""
    if not (export.OUT / "fasteners.csv").exists():
        pytest.skip("run cad.export --files first")
    with (export.OUT / "fasteners.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        per_order = [int(row[f"order_{n}"]) for n in (1, 2, 3, 4)]
        assert sum(per_order) == int(row["qty_on_robot"]), row["fastener"]
    column_screw = next(r for r in rows if "column" in r["used_for"] and r["fastener"].startswith("ISO 4762 M8"))
    assert int(column_screw["order_1"]) == 2, "S01 and S02's column screws come with the stand, in order 1"


def _laser_cylinders(solid) -> list[tuple[tuple[float, float, float], float]]:
    """Small cylindrical hole faces (center, radius) in a laser-cut plate solid."""
    cyls = []
    for face in solid.Faces():
        if face.geomType() != "CYLINDER":
            continue
        circles = [edge for edge in face.Edges() if edge.geomType() == "CIRCLE"]
        if not circles:
            continue
        r = circles[0].radius()
        if r < 15.0:
            c = face.Center()
            cyls.append(((c.x, c.y, c.z), r))
    return cyls


def _check_laser_stepped_bores(part) -> None:
    """Reject blind stepped counterbores (two coaxial cylindrical bores of different radii in one laser or bent sheet
    plate, checked against every planar face normal in part.sheet.faces; NEON-10)."""
    thickness = part.sheet.thickness
    normals = [face.normal for face in part.sheet.faces]
    cyls = _laser_cylinders(part.solid)
    for i, (c1, r1) in enumerate(cyls):
        for c2, r2 in cyls[i + 1 :]:
            dx, dy, dz = c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]
            dist = (dx * dx + dy * dy + dz * dz) ** 0.5
            if abs(r1 - r2) > 0.2 and dist < thickness + 0.5:
                for normal in normals:
                    axial = abs(dx * normal[0] + dy * normal[1] + dz * normal[2])
                    radial = max(0.0, dist**2 - axial**2) ** 0.5
                    assert radial > 0.1, (
                        f"{part.id} ({part.process}, {thickness:.2f} mm) has stepped coaxial bores "
                        f"{2 * r1:.2f} mm and {2 * r2:.2f} mm (blind counterbore)"
                    )


def _check_laser_bolt_holes(part_id: str, thickness: float, solid, bolt_circles: list) -> None:
    """Reject punched-through counterbores on thin laser plates where a counterbore depth exceeds plate thickness,
    leaving single oversized holes (e.g. 6.0 mm M3 head bore instead of 3.4 mm clearance on 3.175 mm W07, NEON-5)."""
    import numpy as np

    from cad.lib import build as b

    cyls = _laser_cylinders(solid)
    for label, matrix, bolts in bolt_circles:
        axis = matrix[:3, 2]
        # Thick 0.375 in. (9.525 mm) laser spacer X15 uses ISO 273 coarse M4 clearance (4.8 mm) to keep d/t >= 0.50
        # while still remaining well below an M4 counterbore (7.6 mm; OPUS-R13-2).
        max_dia = max(
            b.SCREWS[bolts.thread].clearance + 0.25,
            4.85 if bolts.thread == "M4" and thickness > 9.0 else 0.0,
        )
        for x, y in bolts.points():
            origin = b.at(matrix, (x, y, 0.0))
            for center, radius in cyls:
                vec = np.asarray(center, dtype=float) - origin
                perp = float(np.linalg.norm(vec - float(vec @ axis) * axis))
                if perp < 0.2:
                    assert 2.0 * radius <= max_dia, (
                        f"{part_id} (laser, {thickness:.2f} mm) has oversized {2 * radius:.2f} mm bore at "
                        f"{label} {bolts.thread} bolt (clearance {b.SCREWS[bolts.thread].clearance:.2f} mm; "
                        "punched-through counterbore?)"
                    )


def _world_bolt_circles(placed_world: list) -> list:
    from cad import assembly
    from spec.kinematics import link_transforms

    poses = link_transforms({})
    circles = []
    for item, _ in placed_world:
        comp = item.component
        if comp is None or comp.actuator is None or comp.frame is None or item.flipped:
            continue
        matrix = assembly.link_matrix_mm(poses[item.link]) @ comp.frame
        g = comp.actuator.geometry
        if comp.rear_mounted and g.rear_bolts is not None:
            circles.append((item.label, matrix, g.rear_bolts))
        else:
            circles.append((item.label, matrix, g.body_bolts))
        circles.append((item.label, matrix, g.output_bolts))
    return circles


def _check_plate_screw_holes(part_id: str, thickness: float, solid, hole_specs: list) -> None:
    """Reject punched-through counterbores at non-actuator screw/clinch holes on laser and bent sheet plates
    (S01, S02, W01, W02, T01, T02, P04, T04, T05, T06; NEON-R3-7). Each spec is (label, origin, axis, max_dia)."""
    import numpy as np

    cyls = _laser_cylinders(solid)
    for label, origin, axis, max_dia in hole_specs:
        orig = np.asarray(origin, dtype=float)
        ax = np.asarray(axis, dtype=float)
        ax = ax / np.linalg.norm(ax)
        matched = False
        for center, radius in cyls:
            vec = np.asarray(center, dtype=float) - orig
            perp = float(np.linalg.norm(vec - float(vec @ ax) * ax))
            if perp < 0.25:
                matched = True
                assert 2.0 * radius <= max_dia, (
                    f"{part_id} ({thickness:.2f} mm) has oversized {2 * radius:.2f} mm bore at {label} "
                    f"(max {max_dia:.2f} mm; punched-through counterbore?)"
                )
        assert matched, f"{part_id}: expected hole at {label} ({origin}) not found in solid"


def _non_actuator_plate_holes() -> dict[str, list]:
    """Non-actuator screw, tap, reamed, and clinch-nut holes across all laser/sheet plates (NEON-R3-7, Deep-W2 MAJ-5)."""
    from cad import arm, bench, leg, stand, torso, waist, wheels
    from cad.lib import build as b
    from spec.actuators import RS03

    m2 = b.SCREWS["M2"].clearance + 0.25
    m3 = b.SCREWS["M3"].clearance + 0.25
    m4 = b.SCREWS["M4"].clearance + 0.25
    m4_tap = b.SCREWS["M4"].tap_drill + 0.25
    m5 = b.SCREWS["M5"].clearance + 0.25
    m5_tap = b.SCREWS["M5"].tap_drill + 0.25
    m6 = b.SCREWS["M6"].clearance + 0.25
    m6_tap = b.SCREWS["M6"].tap_drill + 0.25
    m8 = b.SCREWS["M8"].clearance + 0.25
    pem_m4 = waist.NUT_HOLE + 0.25
    pem_m3 = torso.IMU_NUT_HOLE + 0.25
    zero_pin = leg.ZERO_PIN + 0.25
    corner = stand.BASE_HALF - stand.FOOT_INSET
    z_axis, x_axis, y_axis = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    block_xs = (leg.ROLL_MOUNT_X_ANKLE + leg.FRONT_PLATE / 2.0, leg.REAR_PLATE_X - leg.REAR_PLATE / 2.0)
    rs03_ring_pts = [tuple(float(v) for v in p) for p in b.circle_points(bench.F_MOUNT, RS03.geometry.body_bolts, 0.0)]
    return {
        "P02": [
            *(("P02 waist PEM M4", (x, y, waist.WAIST_Z), z_axis, pem_m4) for x, y in waist.SCREWS),
            *(
                (
                    "P02 hip yaw zero pin",
                    (leg.YAW_ZERO_XY[0], side * (torso.HIP_Y + leg.YAW_ZERO_XY[1]), torso.PELVIS_Z0),
                    z_axis,
                    zero_pin,
                )
                for side in (1.0, -1.0)
            ),
            *(("P02 leg harness 18 mm", (-38.0, side * 28.0, torso.PELVIS_Z0), z_axis, 18.25) for side in (1.0, -1.0)),
        ],
        "L03": [
            *(("L03 thigh standoff M4", (x, leg.Y_MOUNT, z), y_axis, m4) for x, z in leg.THIGH_STANDOFFS),
        ],
        "L04": [
            *(("L04 thigh standoff M4", (x, -leg.Y_MOUNT, z), y_axis, m4) for x, z in leg.THIGH_STANDOFFS),
            ("L04 hip pitch M6 tap", (0.0, -leg.Y_MOUNT, 0.0), y_axis, m6_tap),
            ("L04 knee M6 tap", (0.0, -leg.Y_MOUNT, -leg.THIGH), y_axis, m6_tap),
            ("L04 hip pitch zero pin", (0.0, -leg.Y_MOUNT, -leg.ZERO_PIN_R), y_axis, zero_pin),
            ("L04 knee zero pin", (0.0, -leg.Y_MOUNT, -leg.THIGH + leg.ZERO_PIN_R), y_axis, zero_pin),
        ],
        "L08": [
            *(
                ("L08 side-block M3", (x, leg.Y_MOUNT, z), y_axis, m3)
                for x in block_xs
                for z in leg.BLOCK_SCREW_Z
            ),
        ],
        "L09": [
            *(
                ("L09 side-block M3", (x, -leg.Y_MOUNT, z), y_axis, m3)
                for x in block_xs
                for z in leg.BLOCK_SCREW_Z
            ),
            ("L09 ankle pitch M6 tap", (0.0, -leg.Y_MOUNT, 0.0), y_axis, m6_tap),
            ("L09 ankle pitch zero pin", (leg.ZERO_DIAGONAL, -leg.Y_MOUNT, leg.ZERO_DIAGONAL), y_axis, zero_pin),
        ],
        "L14": [
            ("L14 ankle roll zero pin", (leg.REAR_TAB_X, leg.ZERO_DIAGONAL, leg.ZERO_DIAGONAL), x_axis, zero_pin),
            ("L14 ankle roll bearing bore", (leg.REAR_TAB_X, 0.0, 0.0), x_axis, leg.BEARING_OD + 0.25),
        ],
        "A05": [
            ("A05 wrist harness bore", (0.0, 0.0, arm.WRIST_SHELF_Z0), z_axis, 14.25),
        ],
        "X01": [
            *(("X01 foot clamp M5", (x, 0.0, z), y_axis, m5) for x in (-95.0, 95.0) for z in (12.0, 28.0)),
            *(("X01 top clamp 8 mm", (x, 0.0, bench.SIDE - 15.0), y_axis, 8.25) for x in (-110.0, 110.0)),
        ],
        "X07": [*(("X07 RS03 M4 tap", p, y_axis, m4_tap) for p in rs03_ring_pts)],
        "X08": [*(("X08 RS03 M4 tap", p, y_axis, m4_tap) for p in rs03_ring_pts)],
        "X09": [*(("X09 RS03 M4 tap", p, y_axis, m4_tap) for p in rs03_ring_pts)],
        "X14": [
            (
                "X14 hook M8",
                (bench.LEVER_ARM, bench.X02_PLANE + bench.LEVER_SPACER, bench.AXIS_Z),
                y_axis,
                bench.LEVER_HOOK + 0.25,
            ),
        ],
        "S01": [
            ("S01 centre M8 column", (0.0, 0.0, waist.WAIST_Z), z_axis, m8),
            *(("S01 M8 bracket", (x, y, waist.WAIST_Z), z_axis, m8) for x, y in stand.bracket_points()),
            *(("S01 waist PEM M4", (x, y, waist.WAIST_Z), z_axis, pem_m4) for x, y in waist.SCREWS),
        ],
        "S02": [
            ("S02 centre M8 column", (0.0, 0.0, stand.S02_Z0), z_axis, m8),
            *(("S02 M8 bracket", (x, y, stand.S02_Z0), z_axis, m8) for x, y in stand.bracket_points()),
            *(
                ("S02 M6 base board", (x, y, stand.S02_Z0), z_axis, m6)
                for x in (-corner, corner)
                for y in (-corner, corner)
            ),
        ],
        "W01": [
            ("W01 centre M8 column", (0.0, 0.0, wheels.CHASSIS_Z0), z_axis, m8),
            *(("W01 M8 bracket", (x, y, wheels.CHASSIS_Z0), z_axis, m8) for x, y in stand.bracket_points()),
            *(
                ("W01 W05 M5 tap", (x, side * (wheels.MOUNT_FACE_Y - 25.0), wheels.CHASSIS_Z0), z_axis, m5_tap)
                for side in (-1.0, 1.0)
                for x in (-20.0, 20.0)
            ),
        ],
        "W02": [
            ("W02 centre M8 column", (0.0, 0.0, waist.WAIST_Z), z_axis, m8),
            *(("W02 M8 bracket", (x, y, waist.WAIST_Z), z_axis, m8) for x, y in stand.bracket_points()),
            *(("W02 waist PEM M4", (x, y, waist.WAIST_Z), z_axis, pem_m4) for x, y in waist.SCREWS),
        ],
        "T01": [
            *(("T01 waist tab M4", (x, y, waist.WAIST_Z), z_axis, m4) for x, y in torso.TAB_HOLES),
            *(("T01 top flange M4", (x, y, torso.TOP_Z), z_axis, m4) for x, y in torso.TOP_HOLES),
            ("T01 lift M8", (*torso.LIFT_HOLE, torso.TOP_Z), z_axis, m8),
            *(("T01 rear flange M3", (-torso.HALF_DEPTH, torso.REAR_HOLE_Y, z), x_axis, m3) for z in torso.REAR_HOLE_Z),
            *(("T01 resistor/relay M3", (x, torso.WEB_IN, z), y_axis, m3) for x, z in torso.RESISTOR_HOLES),
        ],
        "T02": [
            *(
                ("T02 top M4", (x, side * y, torso.TOP_Z), z_axis, m4)
                for side in (-1.0, 1.0)
                for x, y in torso.TOP_HOLES
            ),
            *(("T02 lift M8", (torso.LIFT_HOLE[0], side * torso.LIFT_HOLE[1], torso.TOP_Z), z_axis, m8) for side in (-1.0, 1.0)),
            *(("T02 neck pan M2", (x, y, torso.TOP_Z), z_axis, m2) for x, y in torso.NECK_SERVO_HOLES),
        ],
        "P04": [
            *(("P04 IMU PEM M3", (x, y, torso.TRAY_Z["battery"]), z_axis, pem_m3) for x, y in torso.IMU_CARRIER_SCREWS),
            *(("P04 fuse rail PEM M4", (x, y, torso.TRAY_Z["battery"]), z_axis, pem_m4) for x, y in torso.FUSE_RAIL_SCREWS),
            *(
                ("P04 flange M4", (x, side * torso.WEB_IN, torso.TRAY_Z["battery"] + torso.TRAY_SCREW_RISE), y_axis, m4)
                for side in (-1.0, 1.0)
                for x in torso.TRAY_SCREW_X
            ),
        ],
        "T04": [
            *(
                ("T04 flange M4", (x, side * torso.WEB_IN, torso.TRAY_Z["power"] + torso.TRAY_SCREW_RISE), y_axis, m4)
                for side in (-1.0, 1.0)
                for x in torso.TRAY_SCREW_X
            ),
        ],
        "T05": [
            *(
                ("T05 flange M4", (x, side * torso.WEB_IN, torso.TRAY_Z["compute"] + torso.TRAY_SCREW_RISE), y_axis, m4)
                for side in (-1.0, 1.0)
                for x in torso.TRAY_SCREW_X
            ),
        ],
        "T06": [
            *(
                ("T06 rear flange M3", (-torso.HALF_DEPTH, side * torso.REAR_HOLE_Y, z), x_axis, m3)
                for side in (-1.0, 1.0)
                for z in torso.REAR_HOLE_Z
            ),
            *(("T06 servo PSU M3", (-torso.HALF_DEPTH, y, z), x_axis, m3) for y, z in torso.servo_psu_holes()),
        ],
    }


def test_no_laser_part_has_blind_counterbores() -> None:
    """Audit 2026-12-07, tk1-spec-cad-5 / NEON-5 / NEON-10 / NEON-R3-7: 2D laser-cut flat plates and bent sheet parts
    cannot carry blind OR punched-through counterbores; every internal cylindrical hole must run through without a
    stepped bore and every actuator AND non-actuator screw hole in robot(), stand(), wheels(), and bench() must stay
    at clearance/tap/clinch size."""
    from cad import assembly, bench
    from spec.actuators import RS02, RS03

    parts_by_id = {part.id: part for part in assembly.everything().parts}
    for part in parts_by_id.values():
        if part.process in ("laser", "sheet") and part.sheet is not None:
            _check_laser_stepped_bores(part)

    # Check punched-through counterbores on all actuator-mating laser/sheet plates in robot(), stand(), and wheels().
    lower = assembly.lower_modules()
    for asm_items in (assembly.placed_items(), assembly.place(lower["stand"]), assembly.place(lower["wheels"])):
        world = assembly.world_shapes({}, clash=False, items=asm_items)
        circles = _world_bolt_circles(world)
        for item, solid in world:
            if item.part_id is None or item.flipped:
                continue
            part = parts_by_id[item.part_id]
            if part.process in ("laser", "sheet") and part.sheet is not None:
                _check_laser_bolt_holes(part.id, part.sheet.thickness, solid, circles)

    # Check non-actuator screw/clinch holes on stand, wheeled-base, and torso laser/sheet plates (NEON-R3-7).
    for part_id, hole_specs in _non_actuator_plate_holes().items():
        part = parts_by_id[part_id]
        assert part.process in ("laser", "sheet") and part.sheet is not None
        _check_plate_screw_holes(part.id, part.sheet.thickness, part.solid, hole_specs)

    # Check bench fixture laser/sheet plates against bench actuator bolt circles.
    bench_circles = [
        ("bench RS03", bench.F_MOUNT, RS03.geometry.body_bolts),
        ("bench RS03", bench.F_MOUNT, RS03.geometry.output_bolts),
        ("bench RS02 on X02", bench.F_RS02_ON_X02, RS02.geometry.output_bolts),
        *(
            (f"bench {name}", adapter.frame, adapter.actuator.geometry.body_bolts)
            for name, adapter in bench.ADAPTERS.items()
        ),
    ]
    for part in bench.build().parts:
        if part.process in ("laser", "sheet") and part.sheet is not None:
            _check_laser_bolt_holes(part.id, part.sheet.thickness, part.solid, bench_circles)


def test_laser_counterbore_gate_catches_punched_through_thin_plate() -> None:
    """NEON-5 / NEON-10 / NEON-R3-7 mutation guard: reverting thin 3.175 mm laser plate W07, bent sheet part L14,
    stand plate S01, or thin torso laser plate T02 to counterbored holes must be caught immediately."""
    from cad import leg, stand, torso, waist, wheels
    from cad.lib import build as b
    from spec.actuators import RS00

    y0 = wheels.HUB_FACE_Y + wheels.FLANGE + wheels.CORE
    disc = b.cylinder((0.0, y0, wheels.AXLE_Z), (0.0, y0 + wheels.FLANGE, wheels.AXLE_Z), wheels.FLANGE_D)
    cutters = b.output_cutters(RS00, wheels.F_WHEEL, wheels.OUTER, counterbore=True, pins=False)
    broken_w07 = b.cut(disc, cutters)
    circles = [("RS00 wheel", wheels.F_WHEEL, RS00.geometry.output_bolts)]
    with pytest.raises(AssertionError, match=r"oversized 6\.00 mm bore"):
        _check_laser_bolt_holes("W07", wheels.FLANGE, broken_w07, circles)

    # Bent sheet part mutation guard (L14 front tab, 3.175 mm 5052-H32): counterbore=True punches 6.0 mm bores.
    tab = b.box(
        (leg.FRONT_TAB_X, -leg.FOOT_TAB_HALF_W, leg.SOLE_TOP_Z - leg.SOLE_SHEET),
        (leg.FRONT_TAB_X + leg.SOLE_SHEET, leg.FOOT_TAB_HALF_W, 20.0),
    )
    head_z = leg.FRONT_TAB_X + leg.SOLE_SHEET - leg.ROLL_MOUNT_X_ANKLE
    broken_l14 = b.cut(tab, b.output_cutters(RS00, leg.F_ANKLE_ROLL, head_z, counterbore=True, pins=False))
    l14_circles = [("RS00 ankle roll", leg.F_ANKLE_ROLL, RS00.geometry.output_bolts)]
    with pytest.raises(AssertionError, match=r"oversized 6\.00 mm bore"):
        _check_laser_bolt_holes("L14", leg.SOLE_SHEET, broken_l14, l14_circles)

    # Stand plate S01 mutation guard (NEON-R3-7): counterboring an M8 bracket hole punches a 14.0 mm bore.
    s01_slab = b.box((-52.0, -125.0, waist.WAIST_Z - stand.PLATE), (52.0, 125.0, waist.WAIST_Z))
    bx, by = stand.bracket_points()[0]
    broken_s01 = b.cut(s01_slab, [b.counterbored_hole((bx, by, waist.WAIST_Z), (0.0, 0.0, -1.0), "M8", reach=10.0)])
    with pytest.raises(AssertionError, match=r"oversized 14\.00 mm bore"):
        _check_plate_screw_holes("S01", stand.PLATE, broken_s01, [("S01 M8 bracket", (bx, by, waist.WAIST_Z), (0, 0, 1), b.SCREWS["M8"].clearance + 0.25)])

    # Thin torso plate T02 mutation guard (NEON-R3-7): counterboring an M4 top hole punches a 7.6 mm bore.
    t02_slab = b.box((-52.0, -125.0, torso.TOP_Z), (52.0, 125.0, torso.TOP_Z + torso.TOP_SHEET))
    tx, ty = torso.TOP_HOLES[0]
    broken_t02 = b.cut(t02_slab, [b.counterbored_hole((tx, ty, torso.TOP_Z + torso.TOP_SHEET), (0.0, 0.0, -1.0), "M4", reach=5.0)])
    with pytest.raises(AssertionError, match=r"oversized 7\.60 mm bore"):
        _check_plate_screw_holes("T02", torso.TOP_SHEET, broken_t02, [("T02 top M4", (tx, ty, torso.TOP_Z), (0, 0, 1), b.SCREWS["M4"].clearance + 0.25)])


def test_every_part_is_a_single_connected_solid(parts) -> None:
    """NEON-R4-1: every live custom part and every exported .step file must consist of exactly one valid connected
    solid with one outer shell (zero floating disconnected islands, zero internal void shells)."""
    import cadquery as cq

    for part, row in parts:
        solids = part.solid.Solids()
        shells = part.solid.Shells()
        assert len(solids) == 1 and len(shells) == 1 and part.solid.isValid(), (
            f"{part.id}: live solid has {len(solids)} solid(s), {len(shells)} shell(s), valid={part.solid.isValid()}"
        )
        for name in row["files"].split():
            if not name.endswith(".step"):
                continue
            imported = cq.importers.importStep(str(export.OUT / "step" / name)).val()
            step_solids = imported.Solids()
            step_shells = imported.Shells()
            assert len(step_solids) == 1 and len(step_shells) == 1 and imported.isValid(), (
                f"{name}: STEP has {len(step_solids)} solid(s), {len(step_shells)} shell(s), valid={imported.isValid()}"
            )


def test_l02_yoke_arm_roots_have_no_cusped_notches() -> None:
    """NEON-R4-1: L02's yoke arms and arm-window cutter must use filled hull_xz so no floating islands or sharp
    re-entrant cusped root notches appear at x=-61..-57."""
    import cadquery as cq

    from cad import leg

    l02 = next(p for p in leg.hip_roll_link().parts if p.id == "L02")
    assert len(l02.solid.Solids()) == 1 and len(l02.solid.Shells()) == 1
    for y_mid in (leg.ARM_IN + leg.PLATE / 2.0, -(leg.ARM_IN + leg.PLATE / 2.0)):
        for z in (-14.0, -10.0, 0.0, 14.0, 18.0):
            for x in (-62.0, -61.0, -60.0, -59.0, -58.0):
                assert l02.solid.isInside(cq.Vector(x, y_mid, z)), (
                    f"NEON-R4-1: cusped root notch / void in L02 arm at ({x}, {y_mid:.2f}, {z})"
                )


def _full_hole_diameters(solid) -> list[float]:
    """Diameters (mm) of all concave full-360° cylindrical bores in a B-Rep solid."""
    import math

    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_REVERSED

    found = []
    for face in solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        if abs(surf.LastUParameter() - surf.FirstUParameter()) < 2.0 * math.pi - 1e-2:
            continue
        found.append(round(2.0 * surf.Cylinder().Radius(), 3))
    return found


def _slot_arc_count(shape, slot_nom: float) -> int:
    """Count concave ~180° cylindrical end-arcs of diameter `slot_nom` in `shape`."""
    import math

    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_REVERSED

    count = 0
    for face in shape.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        span = abs(surf.LastUParameter() - surf.FirstUParameter())
        if abs(span - math.pi) < 0.1 and abs(2.0 * surf.Cylinder().Radius() - slot_nom) < 0.005:
            count += 1
    return count


def _verify_step_reamed_and_dowel_bores(part_rows, out_dir: Path) -> None:
    """Verify every exported .step/.dxf file for reamed or dowelled parts matches `fab_solid` pilots, match-drill
    omissions, and per-circle locating slots/free holes (handles both default and C3 `locate_*` fallback builds)."""
    import cadquery as cq

    from cad.lib import build as b

    checked_cnc = set()
    checked_match_drill = set()
    all_ids = {part.id for part, _ in part_rows}
    for part, row in part_rows:
        targets = tuple(sorted(set((*part.reamed, *part.dowel_fit) if part.process == "cnc" else part.reamed)))
        omitted = () if part.process == "cnc" else tuple(sorted(set(part.dowel_fit)))
        if not targets and not omitted:
            continue
        if part.process == "cnc":
            checked_cnc.add(part.id)
        if omitted:
            checked_match_drill.add(part.id)
        orig_holes = _full_hole_diameters(part.solid)
        expected_pilots = {
            round(t - REAM_STOCK, 3): sum(1 for d in orig_holes if abs(d - t) < 0.01) for t in targets
        }
        assert all(count > 0 for count in expected_pilots.values()), f"{part.id}: missing nominal bores {expected_pilots}"
        for o in omitted:
            o_flags = [loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == o]
            n_loc = sum(1 for f in o_flags if f)
            n_3pin = sum(1 for f in o_flags if not f)
            want_round = n_loc + 3 * n_3pin
            assert sum(1 for d in orig_holes if abs(d - o) < 0.01) >= want_round, (
                f"{part.id}: assembled solid missing {want_round}x nominal {o:g} mm dowel bores"
            )
            if n_loc > 0:
                slot_nom, _ = b.LOCATING_SLOT_WIDTH[o]
                free_dia = round(o + b.FREE_PIN_OPEN, 3)
                assert sum(1 for d in orig_holes if abs(d - free_dia) < 0.01) == n_loc, (
                    f"{part.id}: assembled solid missing {n_loc}x {free_dia:g} mm free pin hole"
                )
                assert _slot_arc_count(part.solid, slot_nom) == 2 * n_loc, (
                    f"{part.id}: assembled solid missing {2 * n_loc}x {slot_nom:.3f} mm slot arcs"
                )
        # Check live fab_solid matches expected pilots and omits laser/sheet match-drilled dowel bores
        fab_holes = _full_hole_diameters(part.fab_solid)
        for t in targets:
            pilot = round(t - REAM_STOCK, 3)
            assert sum(1 for d in fab_holes if abs(d - t) < 0.01) == 0, f"{part.id}: fab_solid left nominal {t} mm bore"
            assert sum(1 for d in fab_holes if abs(d - pilot) < 0.01) == expected_pilots[pilot], (
                f"{part.id}: fab_solid pilot count mismatch for {pilot} mm: {sorted(fab_holes)}"
            )
        for o in omitted:
            pilot = round(o - REAM_STOCK, 3)
            assert sum(1 for d in fab_holes if abs(d - o) < 0.01 or abs(d - pilot) < 0.01) == 0, (
                f"{part.id}: fab_solid must omit match-drilled {o:g} mm dowel bores (found {sorted(fab_holes)})"
            )
            if any(loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == o):
                slot_nom, _ = b.LOCATING_SLOT_WIDTH[o]
                free_dia = round(o + b.FREE_PIN_OPEN, 3)
                assert sum(1 for d in fab_holes if abs(d - free_dia) < 0.01) == 0, (
                    f"{part.id}: fab_solid leaked match-drilled {free_dia:g} mm free hole"
                )
                assert _slot_arc_count(part.fab_solid, slot_nom) == 0, (
                    f"{part.id}: fab_solid leaked match-drilled {slot_nom:.3f} mm locating slot"
                )
        # Check every exported .step file matches fab_solid pilots/omissions and any sibling .dxf
        step_files = [n for n in row["files"].split() if n.endswith(".step")]
        assert step_files, f"{part.id}: no STEP files listed"
        for name in step_files:
            imported = cq.importers.importStep(str(out_dir / "step" / name)).val()
            step_holes = _full_hole_diameters(imported)
            for t in targets:
                pilot = round(t - REAM_STOCK, 3)
                assert sum(1 for d in step_holes if abs(d - t) < 0.01) == 0, (
                    f"{name}: STEP still exports finished nominal {t:g} mm bore instead of {pilot:g} mm pilot"
                )
                assert sum(1 for d in step_holes if abs(d - pilot) < 0.01) == expected_pilots[pilot], (
                    f"{name}: expected {expected_pilots[pilot]}x {pilot:g} mm pilot bores, got {sorted(step_holes)}"
                )
            for o in omitted:
                pilot = round(o - REAM_STOCK, 3)
                assert sum(1 for d in step_holes if abs(d - o) < 0.01 or abs(d - pilot) < 0.01) == 0, (
                    f"{name}: STEP must omit match-drilled {o:g} mm dowel bores (found {sorted(step_holes)})"
                )
                if any(loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == o):
                    slot_nom, _ = b.LOCATING_SLOT_WIDTH[o]
                    free_dia = round(o + b.FREE_PIN_OPEN, 3)
                    assert sum(1 for d in step_holes if abs(d - free_dia) < 0.01) == 0, (
                        f"{name}: STEP leaked match-drilled {free_dia:g} mm free hole"
                    )
                    assert _slot_arc_count(imported, slot_nom) == 0, (
                        f"{name}: STEP leaked match-drilled {slot_nom:.3f} mm locating slot"
                    )
            # Located CNC circles must preserve exact free-hole and locating-slot arc counts in STEP.
            if part.process == "cnc" and part.dowel_fit:
                for dia in sorted(set(part.dowel_fit)):
                    n_loc = sum(
                        1 for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == dia and loc
                    )
                    if n_loc == 0:
                        continue
                    slot_nom, _ = b.LOCATING_SLOT_WIDTH[dia]
                    free_dia = round(dia + b.FREE_PIN_OPEN, 3)
                    assert sum(1 for d in step_holes if abs(d - free_dia) < 0.01) == n_loc, (
                        f"{name}: expected {n_loc}x {free_dia:g} mm free hole(s), found {sorted(step_holes)}"
                    )
                    slot_arcs = _slot_arc_count(imported, slot_nom)
                    assert slot_arcs == 2 * n_loc, (
                        f"{name}: expected {2 * n_loc}x {slot_nom:.3f} mm locating slot arcs in STEP, found {slot_arcs}"
                    )
            # Sibling DXF (if present) must agree identically on pilot counts and omitted dowel holes.
            dxf_name = name.removesuffix(".step") + ".dxf"
            if dxf_name in row["files"].split():
                space = ezdxf.readfile(out_dir / "dxf" / dxf_name).modelspace()
                dxf_dias = [round(2.0 * c.dxf.radius, 3) for c in space.query("CIRCLE")]
                for t in targets:
                    pilot = round(t - REAM_STOCK, 3)
                    assert sum(1 for d in dxf_dias if abs(d - pilot) < 0.02) == expected_pilots[pilot], (
                        f"{name} vs {dxf_name}: STEP/DXF pilot mismatch for {pilot} mm"
                    )
                for o in omitted:
                    pilot = round(o - REAM_STOCK, 3)
                    assert sum(1 for d in dxf_dias if abs(d - o) < 0.02 or abs(d - pilot) < 0.02) == 0, (
                        f"{dxf_name}: DXF must omit match-drilled {o:g} mm dowel bores (found {sorted(dxf_dias)})"
                    )
                    if any(loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == o):
                        free_dia = round(o + b.FREE_PIN_OPEN, 3)
                        assert sum(1 for d in dxf_dias if abs(d - free_dia) < 0.02) == 0, (
                            f"{dxf_name}: DXF leaked match-drilled {free_dia:g} mm free hole"
                        )
    expected_cnc = {"A02", "A11", "W06", "L01", "L02", "L05", "L06", "L07", "L11", "L12", "L13"}
    if "L16" in all_ids:
        expected_cnc.add("L16")
    assert checked_cnc == expected_cnc
    assert checked_match_drill == {"L14", "W03", "W04", "W07"}


def test_every_step_reamed_and_dowel_bore_is_exported_undersize(parts) -> None:
    """NEON-R4-2 & CARBON-R4-1: every exported .step file for a part with H7 reamed or round F7 dowel holes must
    carry the exact REAM_STOCK (-0.2 mm) undersize pilot diameters (3.8 / 2.8 / 18.8 mm) matching parts.csv and .dxf,
    with zero un-undersized nominal H7/F7 round bores."""
    _verify_step_reamed_and_dowel_bores(parts, export.OUT)


def test_every_laser_hole_meets_vendor_minimum(parts) -> None:
    """NEON-R13-1 & OPUS-R13-2: EVERY circular hole cut in EVERY laser/sheet DXF across the entire robot, wheeled
    base, stand, and bench fixture must satisfy SendCutSend's d / t >= 0.50 minimum hole-diameter rule."""
    checked_dxfs = 0
    violations: list[tuple[str, float, float, float]] = []
    for part, row in parts:
        if part.process not in ("laser", "sheet"):
            continue
        thickness = float(row["thickness_mm"])
        assert thickness > 0.0, part.id
        for fname in row["files"].split():
            if not fname.endswith(".dxf"):
                continue
            checked_dxfs += 1
            space = ezdxf.readfile(export.OUT / "dxf" / fname).modelspace()
            for circle in space.query("CIRCLE"):
                dia = 2.0 * circle.dxf.radius
                if dia < 0.50 * thickness - 1e-6:
                    violations.append((fname, round(dia, 3), thickness, round(dia / thickness, 3)))
    assert checked_dxfs >= 30, f"expected >= 30 laser/sheet DXFs, checked {checked_dxfs}"
    assert not violations, f"laser/sheet DXF holes below 0.50*t vendor floor (file, d, t, d/t): {violations}"
    # Pin specific R13/R15 fixes: X15 (RS03) and X16 (RS02) carry 6x 4.8 mm holes (>= 50% of 9.525 mm) and W04 has zero 2.8 mm pilots.
    for spacer_dxf in ("X15.dxf", "X16.dxf"):
        dias = [round(2.0 * c.dxf.radius, 2) for c in ezdxf.readfile(export.OUT / "dxf" / spacer_dxf).modelspace().query("CIRCLE")]
        assert dias.count(4.8) == 6 and 4.5 not in dias, (spacer_dxf, dias)
    for side in ("L", "R"):
        w04 = [round(2.0 * c.dxf.radius, 2) for c in ezdxf.readfile(export.OUT / "dxf" / f"W04_{side}.dxf").modelspace().query("CIRCLE")]
        assert 2.8 not in w04 and 3.0 not in w04, (side, w04)


def _dxf_closed_wires(path: Path) -> list[cq.Wire]:
    """Reconstruct every distinct closed non-BEND wire from a DXF (CIRCLE, LINE, ARC, LWPOLYLINE) for true
    all-entity wire-to-wire web measurement (CARBON-R15-1, OPUS-R15-8)."""
    import math

    msp = ezdxf.readfile(path).modelspace()
    wires: list[cq.Wire] = []
    open_edges: list[cq.Edge] = []
    for ent in msp:
        if ent.dxf.layer == "BEND":
            continue
        kind = ent.dxftype()
        if kind == "CIRCLE":
            c = ent.dxf.center
            edge = cq.Edge.makeCircle(
                float(ent.dxf.radius), cq.Vector(float(c.x), float(c.y), 0.0), cq.Vector(0.0, 0.0, 1.0)
            )
            wires.append(cq.Wire.assembleEdges([edge]))
        elif kind == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            p0, p1 = cq.Vector(float(s.x), float(s.y), 0.0), cq.Vector(float(e.x), float(e.y), 0.0)
            if (p1 - p0).Length > 1e-7:
                open_edges.append(cq.Edge.makeLine(p0, p1))
        elif kind == "ARC":
            c = ent.dxf.center
            r = float(ent.dxf.radius)
            a0 = math.radians(float(ent.dxf.start_angle))
            a1 = math.radians(float(ent.dxf.end_angle))
            span = (a1 - a0) % (2.0 * math.pi)
            if span < 1e-7:
                span = 2.0 * math.pi
            am = a0 + 0.5 * span
            p0 = cq.Vector(float(c.x) + r * math.cos(a0), float(c.y) + r * math.sin(a0), 0.0)
            pm = cq.Vector(float(c.x) + r * math.cos(am), float(c.y) + r * math.sin(am), 0.0)
            p1 = cq.Vector(float(c.x) + r * math.cos(a0 + span), float(c.y) + r * math.sin(a0 + span), 0.0)
            open_edges.append(cq.Edge.makeThreePointArc(p0, pm, p1))
        elif kind == "LWPOLYLINE":
            pts = list(ent.get_points("xyb"))
            n = len(pts)
            segs = n if ent.closed else n - 1
            for idx in range(segs):
                x0, y0, bulge = pts[idx]
                x1, y1, _ = pts[(idx + 1) % n]
                p0, p1 = cq.Vector(float(x0), float(y0), 0.0), cq.Vector(float(x1), float(y1), 0.0)
                if (p1 - p0).Length <= 1e-7:
                    continue
                if abs(bulge) < 1e-9:
                    open_edges.append(cq.Edge.makeLine(p0, p1))
                else:
                    dx, dy = x1 - x0, y1 - y0
                    chord = math.hypot(dx, dy)
                    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    sagitta = 0.5 * chord * bulge
                    nx, ny = dy / chord, -dx / chord
                    pm = cq.Vector(mx + nx * sagitta, my + ny * sagitta, 0.0)
                    open_edges.append(cq.Edge.makeThreePointArc(p0, pm, p1))
    if open_edges:
        wires.extend(cq.Wire.combine(open_edges, tol=1e-3))
    return wires


def _min_wire_gap(wires: list[cq.Wire]) -> float:
    min_w = float("inf")
    for i in range(len(wires)):
        for j in range(i + 1, len(wires)):
            d = float(wires[i].distance(wires[j]))
            if d < min_w:
                min_w = d
    return min_w


def test_every_laser_web_meets_vendor_minimum(parts) -> None:
    """OPUS-R14-1, CARBON-R15-1 & OPUS-R15-8: EVERY pair of distinct closed wires (LINE/ARC/CIRCLE/LWPOLYLINE,
    including non-circular lightening windows, slots, holes, and outer perimeters) across BOTH live unfolded
    `part.fab_solid` flat patterns AND every committed laser/sheet DXF must satisfy SendCutSend's `web / t >= 0.50`
    minimum bridge rule, except the documented D8 owner-decision allowlist on L08/L09 (1.475 mm = 0.36 t)."""
    from cad.lib.sheet import plain_holes, unfold

    # Strictly documented owner-decision D8 allowlist (L08/L09 end M3 countersinks, pending D8).
    d8_allowlist = {"L08", "L09"}
    checked_dxf: dict[str, float] = {}
    checked_live: dict[str, float] = {}
    violations: list[tuple[str, str, float, float, float]] = []
    for part, row in parts:
        if part.process not in ("laser", "sheet"):
            continue
        t = float(row["thickness_mm"])
        assert part.sheet is not None, part.id
        # 1. Live unfolded flat pattern directly from live CAD geometry (kills in-code regressions such as X14 _CLOCK0).
        live_wires = list(unfold(plain_holes(part.fab_solid), part.sheet).outline.Wires())
        live_min = _min_wire_gap(live_wires)
        checked_live[part.id] = live_min
        if live_min < 0.50 * t - 1e-6 and part.id not in d8_allowlist:
            violations.append(("live", part.id, round(live_min, 4), t, round(live_min / t, 3)))
        # 2. Committed DXF all-entity wire-to-wire check (catches stale DXFs and non-circular window kiss bridges).
        for fname in row["files"].split():
            if not fname.endswith(".dxf"):
                continue
            dxf_wires = _dxf_closed_wires(export.OUT / "dxf" / fname)
            assert len(dxf_wires) == len(live_wires), (
                f"{fname}: committed DXF has {len(dxf_wires)} closed wires vs {len(live_wires)} live"
            )
            dxf_min = _min_wire_gap(dxf_wires)
            checked_dxf[fname] = dxf_min
            if dxf_min < 0.50 * t - 1e-6 and part.id not in d8_allowlist:
                violations.append(("dxf", fname, round(dxf_min, 4), t, round(dxf_min / t, 3)))
    assert len(checked_dxf) >= 31, f"expected >= 31 laser/sheet DXFs, checked {len(checked_dxf)}"
    assert not violations, f"laser/sheet webs below 0.50*t vendor floor (src, id, w, t, w/t): {violations}"
    assert checked_live["X14"] >= 3.18 and checked_dxf["X14.dxf"] >= 3.18
    assert checked_live["X15"] >= 10.39 and checked_dxf["X15.dxf"] >= 10.39
    assert checked_live["X16"] >= 7.19 and checked_dxf["X16.dxf"] >= 7.19
    # CARBON-R15-1: L04 inter-window bridges must stay well above 0.50*t (9.00 mm bridge, 7.60 mm to zero-pin bore).
    assert checked_live["L04"] >= 7.0 and checked_dxf["L04_L.dxf"] >= 7.0 and checked_dxf["L04_R.dxf"] >= 7.0


def test_part_invariants_and_plug_bores_count_validation() -> None:
    """CARBON-R14-4 & CARBON-R15-4: Part.__post_init__ fails closed on invalid id/name/link/material/process/count/
    notes/reamed/dowel_fit/dowel_located/dowel_torque/critical_callouts states; both plug_bores and CNC
    undersize_bores enforce bore count parity; and export._unique_parts enforces metadata + fab_solid parity."""
    from dataclasses import replace

    from cad import leg
    from cad.lib import build as b
    from cad.lib.part import Part

    plate = b.box((-25.0, -25.0, 0.0), (25.0, 25.0, 3.175))
    # 4 holes of 3.0 mm (e.g. 3 dowel holes + 1 unrelated 3.0 mm hole)
    four_holes = b.cut(
        plate,
        [b.cylinder((x, y, -1.0), (x, y, 4.0), 3.0) for x, y in ((-10.0, 0.0), (10.0, 0.0), (0.0, 10.0), (0.0, -10.0))],
    )
    with pytest.raises(ValueError, match="expected 3 full-circle bores, found 4"):
        b.plug_bores(four_holes, (3.0,), expected_counts={3.0: 3})
    with pytest.raises(ValueError, match="expected 3 full-circle bores, found 4"):
        _ = Part(
            "Z09", "test", "base", four_holes, "5052-H32", "sheet", dowel_fit=(3.0,), dowel_located=False
        ).fab_solid

    # CARBON-R15-4: CNC undersize_bores count parity rejects mismatched dowel bore counts (e.g. mixed L06 tagged 3-pin).
    with pytest.raises(ValueError, match="expected 3 full-circle bores, found 4"):
        b.undersize_bores(four_holes, (3.0,), expected_counts={3.0: 3})
    l06_mixed = next(p for p in leg.shin(locate_ankle_pitch=True).parts if p.id == "L06")
    with pytest.raises(ValueError, match="expected 6 full-circle bores, found 4"):
        _ = replace(l06_mixed, dowel_located=False).fab_solid

    # CARBON-R15-4: export._unique_parts rejects duplicate part IDs with mismatched metadata.
    p_a = Part("Z10", "test", "link_a", plate, "6061-T6", "cnc")
    p_b = Part("Z10", "test", "link_b", plate, "5052-H32", "cnc")
    with pytest.raises(ValueError, match="mismatched metadata"):
        export._unique_parts([p_a, p_b])

    for bad_ctor in (
        lambda: Part("", "test", "base", plate, "6061-T6", "cnc"),
        lambda: Part("Z00", "", "base", plate, "6061-T6", "cnc"),
        lambda: Part("Z00", "test", "", plate, "6061-T6", "cnc"),
        lambda: Part("Z00", "test", "base", plate, "7075-T6", "cnc"),
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", notes="bare string"),  # type: ignore[arg-type]
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", reamed=(4.0, 4.0)),
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", reamed=[4.0]),  # type: ignore[arg-type]
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", dowel_fit=[4.0]),  # type: ignore[arg-type]
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=(True, False)),
        lambda: Part("Z00", "test", "base", plate, "6061-T6", "cnc", critical_callouts="bad"),  # type: ignore[arg-type]
        lambda: Part("Z01", "test", "base", plate, "5052-H32", "sheet", reamed=(4.0,), dowel_fit=(4.0,)),
        lambda: Part("Z02", "test", "base", plate, "5052-H32", "sheet", dowel_fit=(5.0,)),
        lambda: Part("Z03", "test", "base", plate, "5052-H32", "print", dowel_fit=(3.0,)),
        lambda: Part("Z04", "test", "base", plate, "5052-H32", "forged"),  # type: ignore[arg-type]
        lambda: Part("Z05", "test", "base", plate, "5052-H32", "cnc", count=0),
        lambda: Part("Z06", "test", "base", plate, "5052-H32", "cnc", count=True),  # type: ignore[arg-type]
        lambda: Part("Z07", "test", "base", plate, "5052-H32", "cnc", dowel_torque=True),
        lambda: Part("Z08", "test", "base", plate, "5052-H32", "cnc", dowel_fit=(3.0,), dowel_located=False, dowel_torque=False),
        lambda: Part("Z09A", "test", "base", plate, "6061-T6", "cnc", dowel_fit=(4.0,), dowel_located=False, tolerance_tier="±0.05 mm"),
        lambda: Part("Z09B", "test", "base", plate, "6061-T6", "laser", tolerance_tier="±0.05 mm"),
    ):
        with pytest.raises(ValueError):
            bad_ctor()



