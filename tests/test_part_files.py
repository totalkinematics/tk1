"""What a vendor cuts from the exported files is the part in the STEP."""

from __future__ import annotations

import csv
import re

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
    """A DXF circle with no matching bore in the solid is a section through a countersink, not a hole to cut."""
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
            for diameter in drawn:
                pilot = any(abs(diameter - (d - REAM_STOCK)) < 0.02 for d in part.reamed)
                assert pilot or any(abs(diameter - bore) < 0.02 for bore in bores), f"{name}: {diameter} mm hole not in the part"
            for finished in part.reamed:
                assert not any(abs(d - finished) < 0.02 for d in drawn), f"{name}: cut its {finished} H7 holes undersize"


def test_reamed_holes_are_ordered_undersize(parts) -> None:
    """No vendor here holds H7, so every H7 hole is cut REAM_STOCK under and reamed. The order notes say so."""
    for part, row in parts:
        h7 = {float(d) for d in re.findall(r"(\d+(?:\.\d+)?) H7", row["notes"])}
        assert h7 == set(part.reamed), f"{part.id}: H7 holes {sorted(h7)}, reamed {sorted(part.reamed)}"
        for finished in part.reamed:
            assert f"{finished - REAM_STOCK:g} mm" in row["notes"], f"{part.id}: notes must give the undersize"


def test_no_cut_part_has_an_open_screw_notch(parts) -> None:
    """A screw hole that breaks into another cutout reaches the DXF as an arc, not a circle: a notch that no countersinking
    or tapping service takes and no screw head seats in (X01's RS02 holes once broke into its bore, BP2-03)."""
    from cad.lib.build import SCREWS

    radii = {round(d / 2, 2) for s in SCREWS.values() for d in (s.clearance, s.tap_drill)}
    for _, row in parts:
        for name in row["files"].split():
            if not name.endswith(".dxf"):
                continue
            space = ezdxf.readfile(export.OUT / "dxf" / name).modelspace()
            notches = [a for a in space.query("ARC") if round(a.dxf.radius, 2) in radii]
            assert not notches, f"{name}: {len(notches)} screw holes open into another cutout; give the screw its own part"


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


def test_no_laser_part_has_blind_counterbores() -> None:
    """Audit 2026-12-07, TK1-SPEC-CAD-5: 2D laser-cut flat plates cannot carry blind counterbores; every internal
    cylindrical hole in a laser part must run through without a stepped bore."""
    from cad import assembly

    for part in assembly.everything().parts:
        if part.process != "laser" or part.sheet is None:
            continue
        thickness = part.sheet.thickness
        normal = part.sheet.faces[0].normal
        cyls = []
        for face in part.solid.Faces():
            if face.geomType() != "CYLINDER":
                continue
            circles = [edge for edge in face.Edges() if edge.geomType() == "CIRCLE"]
            if not circles:
                continue
            r = circles[0].radius()
            if r < 15.0:
                cyls.append((face.Center(), r))
        for i, (c1, r1) in enumerate(cyls):
            for c2, r2 in cyls[i + 1 :]:
                if abs(r1 - r2) > 0.2 and (c1 - c2).Length < thickness + 0.5:
                    diff = c1 - c2
                    axial = abs(diff.x * normal[0] + diff.y * normal[1] + diff.z * normal[2])
                    radial = max(0.0, diff.Length**2 - axial**2) ** 0.5
                    assert radial > 0.1, (
                        f"{part.id} (laser, {thickness:.2f} mm) has stepped coaxial bores "
                        f"{2 * r1:.2f} mm and {2 * r2:.2f} mm (blind counterbore)"
                    )

