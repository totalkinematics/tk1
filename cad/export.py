"""Write what the rest of the repo consumes from CAD: link inertias, the mass table and part files.

Usage: uv run python -m cad.export [--files]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import cadquery as cq
import numpy as np

from cad import assembly
from cad.lib.build import dowel_fit_note, exact_box, volume
from cad.lib.fastener_mass import unit_mass
from cad.lib.part import REAM_STOCK, Part, mirrored
from cad.lib.render import contact_sheet, tolerance_sheet_pdf
from cad.lib.sheet import FlatPattern, countersinks, describe_countersinks, plain_holes, unfold, write_dxf
from sim.estimate import estimated_bodies
from sim.model import INERTIALS_JSON, MODEL_XML, LinkBody, build_mjcf, load_inertials
from spec.kinematics import BASE, link_names
from spec.robot import MASS_BUDGET, STRUCTURE_RESERVE_KG

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "cad" / "out"
MASS_TABLE = REPO / "tools" / "mass_table.csv"
MM = 1e-3


def _solid_inertia(solid: cq.Shape, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass (m) and inertia about it (kg·m²) of a solid of uniform density with the given mass."""
    volume = solid.Volume()
    centre = solid.Center()
    per_unit_density = np.array(cq.Shape.matrixOfInertia(solid))
    inertia = per_unit_density * (mass / volume) * MM**2
    return np.array([centre.x, centre.y, centre.z]) * MM, inertia


def link_inertials(items: tuple | None = None, fasteners: tuple | None = None) -> dict[str, LinkBody]:
    """Mass properties of every link that has CAD, from its parts, components and fasteners."""
    pieces: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = defaultdict(list)
    if items is None:
        items, fasteners = assembly.placed_items(), assembly.robot_fasteners()
    for item in items:
        com, inertia = _solid_inertia(item.inertia_solid, item.mass)
        pieces[item.link].append((item.mass, com, inertia))
    for fastener in fasteners or ():
        pieces[fastener.link].append((fastener.mass, np.array(fastener.point) * MM, np.zeros((3, 3))))
    out = {}
    for link, items in pieces.items():
        mass = sum(m for m, _, _ in items)
        com = sum(m * c for m, c, _ in items) / mass
        inertia = np.zeros((3, 3))
        for m, c, i in items:
            offset = c - com
            inertia += i + m * (float(offset @ offset) * np.eye(3) - np.outer(offset, offset))
        out[link] = LinkBody(
            mass=float(mass),
            com=tuple(float(v) for v in com),
            inertia=(
                inertia[0, 0],
                inertia[1, 1],
                inertia[2, 2],
                inertia[0, 1],
                inertia[0, 2],
                inertia[1, 2],
            ),
        )
    return out


def merged_bodies() -> tuple[dict[str, LinkBody], dict[str, str]]:
    """CAD mass properties where a link has CAD, the lumped estimate elsewhere. Collision shapes come from the estimate."""
    estimate = estimated_bodies()
    cad = link_inertials()
    top = assembly.top()
    cad["module:top"] = link_inertials(assembly.place(top), assembly.fastener_masses(top))[BASE]
    for name, module in assembly.lower_modules().items():
        for link, body in link_inertials(assembly.place(module), assembly.fastener_masses(module)).items():
            cad[f"module:{name}" if link == BASE else link] = body
    bodies, source = {}, {}
    for link in [*link_names(), *(k for k in cad if k not in link_names())]:
        if link in cad:
            bodies[link] = LinkBody(cad[link].mass, cad[link].com, cad[link].inertia, estimate[link].geoms)
            source[link] = "cad"
        else:
            bodies[link] = estimate[link]
            source[link] = "estimate"
    return bodies, source


def write_inertials() -> dict[str, str]:
    bodies, source = merged_bodies()
    payload = {}
    for link, body in bodies.items():
        entry = asdict(body)
        entry["source"] = source[link]
        payload[link] = entry
    INERTIALS_JSON.parent.mkdir(parents=True, exist_ok=True)
    INERTIALS_JSON.write_text(json.dumps(payload, indent=1) + "\n")
    return source


def mass_rollup() -> dict[str, float]:
    groups: dict[str, float] = defaultdict(float)
    for item in assembly.placed_items():
        groups[item.group] += item.mass
    groups["fasteners"] = sum(fastener.mass for fastener in assembly.robot_fasteners())
    return dict(groups)


def write_mass_table() -> None:
    """One row per custom part and bought component, then the fasteners and the structure reserve, so the rows add up to
    the model's mass in assets/inertials.json: without the last two they fell 1.24 kg short of it (Neon review
    2026-12-02, M14). The `weighed_g` column is filled in at the bench."""
    weighed: dict[str, str] = {}
    if MASS_TABLE.exists():
        with MASS_TABLE.open() as handle:
            weighed = {row["item"]: row["weighed_g"] for row in csv.DictReader(handle)}
    robot = assembly.robot()
    rows = []
    for part in robot.parts:
        copies = part.count * (2 if part.sided else 1)
        rows.append((f"{part.id} {part.name} [{part.link}]", part.material, copies, part.mass * 1000))
    for component in robot.components:
        rows.append((f"{component.key}", component.name, 2 if component.sided else 1, component.mass * 1000))
    rows.append(
        (
            "fasteners [every link]",
            "the legged robot's screws, nuts, washers and pins: qty_legged in cad/out/fasteners.csv",
            1,
            sum(fastener.mass for fastener in assembly.robot_fasteners()) * 1000,
        )
    )
    for part in robot.parts:
        if part.id in STRUCTURE_RESERVE_KG:
            rows.append(
                (
                    f"{part.id} structure reserve [{part.link}]",
                    "not a part: mass the model carries for decided fixes (spec.robot.STRUCTURE_RESERVE_KG)",
                    2 if part.sided else 1,
                    STRUCTURE_RESERVE_KG[part.id] * 1000,
                )
            )
    with MASS_TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "material_or_model", "qty", "cad_g_each", "weighed_g"])
        for item, material, qty, grams in rows:
            writer.writerow([item, material, qty, f"{grams:.1f}", weighed.get(item, "")])


def _part_metadata_key(part: Part) -> tuple:
    return (
        part.name,
        part.material,
        part.process,
        part.prototype,
        part.sided,
        part.sheet,
        part.reamed,
        part.dowel_fit,
        part.dowel_located_flags,
        part.dowel_torque,
        part.critical_callouts,
        part.tolerance_tier,
    )


def _unique_parts(parts: list[Part] | None = None) -> list[tuple[Part, int]]:
    """Each distinct part with its quantity on the whole robot. The same ID used on two links is one part; merging
    enforces solid volume, fab_solid volume, and manufacturing metadata parity (CARBON-R15-4)."""
    merged: dict[str, tuple[Part, int]] = {}
    for part in assembly.everything().parts if parts is None else parts:
        copies = part.count * (2 if part.sided else 1)
        if part.id in merged:
            known, quantity = merged[part.id]
            if abs(volume(known.solid) - volume(part.solid)) > 1e-3 * volume(known.solid):
                raise ValueError(f"{part.id} names two different parts: on {known.link} and on {part.link}")
            if _part_metadata_key(known) != _part_metadata_key(part):
                raise ValueError(
                    f"{part.id} has mismatched metadata across {known.link} and {part.link}: "
                    f"{_part_metadata_key(known)!r} != {_part_metadata_key(part)!r}"
                )
            if abs(volume(known.fab_solid) - volume(part.fab_solid)) > 1e-3 * volume(known.fab_solid):
                raise ValueError(f"{part.id} has different fab_solid geometry on {known.link} and {part.link}")
            merged_notes = known.notes + tuple(n for n in part.notes if n not in known.notes)
            merged[part.id] = (replace(known, notes=merged_notes), quantity + copies)
        else:
            merged[part.id] = (part, copies)
    return list(merged.values())


def _mirror_flat(pattern: FlatPattern) -> FlatPattern:
    flipped = pattern.outline.mirror("YZ")
    lines = tuple(((-a[0], a[1]), (-c[0], c[1])) for a, c in pattern.bend_lines)
    return FlatPattern(flipped, lines, pattern.area)


def _exports_dxf(part: Part) -> bool:
    """Only 2D laser, bent sheet, and flat stock parts export DXFs; 3D CNC parts export STEP + 2D callout PDFs
    (Deep-W2 MAJ-3: flat DXFs silently drop side-edge tapped holes on L10/L11 and countersinks on L06/L10)."""
    return part.sheet is not None and part.process in ("laser", "sheet", "stock")


def _ream_notes(part: Part) -> list[str]:
    """Order notes for each H7 hole: cut it REAM_STOCK under (modeled directly in STEP and DXF where exported),
    then buyer reams."""
    target = "STEP/DXF" if _exports_dxf(part) else "STEP"
    return [
        f"Cut the {d:g} H7 holes at {d - REAM_STOCK:g} mm as modeled in {target} (not to size): they are reamed to {d:g} H7 on assembly."
        for d in part.reamed
    ]


def _dowel_notes(part: Part) -> list[str]:
    """Order notes for each dowel (diameter, located) group, supporting mixed two-circle CNC parts (NEON-4,
    OPUS-R12-1, NEON-R15-4, CARBON-R15-2)."""
    grouped = Counter(zip(part.dowel_fit, part.dowel_located_flags, strict=True))
    return [
        dowel_fit_note(
            diameter,
            located=located,
            circles=count,
            match_ream=(part.process != "cnc"),
            torque_pins=part.dowel_torque,
        )
        for (diameter, located), count in grouped.items()
    ]


def write_part_files(drawings: bool = True) -> int:
    """STEP for every custom part, DXF flat patterns for laser/sheet/stock parts, 2D tolerance/thread callout PDFs
    for precision or CNC-tapped parts, and a preview contact sheet each."""
    written = 0
    rows = []
    exported_steps: set[str] = set()
    exported_dxfs: set[str] = set()
    exported_pdfs: set[str] = set()
    expected_pngs: set[str] = set()
    for part, quantity in _unique_parts():
        handed = part.sided
        fab = part.fab_solid
        variants = [("_L", fab), ("_R", mirrored(fab))] if handed else [("", fab)]
        files = []
        for suffix, solid in variants:
            target = OUT / "step" / f"{part.id}{suffix}.step"
            target.parent.mkdir(parents=True, exist_ok=True)
            cq.exporters.export(cq.Workplane(obj=solid), str(target))
            files.append(target.name)
            exported_steps.add(target.name)
            written += 1
        dxf_sheet = part.sheet if _exports_dxf(part) else None
        bends = 0
        if dxf_sheet is not None:
            pattern = unfold(plain_holes(fab), dxf_sheet)
            bends = len(pattern.bend_lines)
            patterns = [("_L", pattern), ("_R", _mirror_flat(pattern))] if handed else [("", pattern)]
            for suffix, flat in patterns:
                target = OUT / "dxf" / f"{part.id}{suffix}.dxf"
                write_dxf(flat, target)
                files.append(target.name)
                exported_dxfs.add(target.name)
                written += 1
        csink_desc = describe_countersinks(countersinks(fab), dxf_sheet, fab)
        all_notes = (*part.notes, *_ream_notes(part), *_dowel_notes(part))
        if part.process == "cnc" and (part.dowel_fit or part.critical_callouts):
            pdf_target = OUT / "drawings" / f"{part.id}.pdf"
            tolerance_sheet_pdf(part, fab, pdf_target, countersinks_desc=csink_desc, notes=all_notes)
            files.append(pdf_target.name)
            exported_pdfs.add(pdf_target.name)
            written += 1
        expected_pngs.add(f"{part.id}.png")
        if drawings:
            contact_sheet(fab, OUT / "drawings" / f"{part.id}.png", ("iso", "front", "left", "top"), 460)
            written += 1
        box = exact_box(fab)
        rows.append(
            {
                "id": part.id,
                "name": part.name,
                "qty": quantity,
                "handed": "left and right mirror pair" if handed else "",
                "material": part.material,
                "process": part.process,
                "thickness_mm": f"{dxf_sheet.thickness:g}" if dxf_sheet else "",
                "bends": bends or "",
                "countersinks": csink_desc,
                "prototype": part.prototype,
                "size_mm": f"{box.xlen:.0f} x {box.ylen:.0f} x {box.zlen:.0f}",
                "mass_g": f"{part.mass * 1000:.0f}",
                "files": " ".join(files),
                "notes": " ".join(all_notes),
            }
        )
    for stale_step in (OUT / "step").glob("*.step"):
        if stale_step.name not in exported_steps:
            stale_step.unlink()
    for stale_dxf in (OUT / "dxf").glob("*.dxf"):
        if stale_dxf.name not in exported_dxfs:
            stale_dxf.unlink()
    for stale_pdf in (OUT / "drawings").glob("*.pdf"):
        if stale_pdf.name not in exported_pdfs:
            stale_pdf.unlink()
    for stale_png in (OUT / "drawings").glob("*.png"):
        if stale_png.name not in expected_pngs:
            stale_png.unlink()
    with (OUT / "parts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_hardware_lists()
    return written


def _format_policy(entries: list[tuple[str, str]]) -> str:
    """Collapse a fastener row's per-use torque or threadlocker policies into one value when uniform, or grouped by
    value with each use named when one screw size serves multiple joints at different settings (OPUS-R12-2)."""
    grouped: dict[str, list[str]] = {}
    for value, use in entries:
        grouped.setdefault(value, []).append(use)
    if len(grouped) == 1:
        return next(iter(grouped))
    return "; ".join(f"{value} ({'; '.join(uses)})" for value, uses in grouped.items())


def write_hardware_lists() -> None:
    """Fasteners and bought components. `qty_on_robot` totals every module and fixture, what is bought; `qty_legged`
    counts the legged robot alone, what assets/inertials.json and tools/mass_table.csv weigh. A component is listed once
    per mass group: keyed on its name alone, the arms' and wheels' RS00s and the shoulders' RS02s were all billed to
    leg_actuators (Neon review 2026-12-02, M14)."""
    robot = assembly.everything()
    legged = assembly.robot()
    legged_fasteners: Counter[str] = Counter()
    for fastener in legged.fasteners:
        if fastener.loose:  # a removable zero pin is not on the robot (re-check tk1-hardware-3 R3-4)
            continue
        legged_fasteners[fastener.spec] += fastener.count * (2 if fastener.sided else 1)
    legged_components: Counter[tuple[str, str]] = Counter()
    for component in legged.components:
        legged_components[(component.name, component.group)] += 2 if component.sided else 1
    fasteners: dict[str, tuple[dict[int, int], list[str], list[tuple[str, str]], list[tuple[str, str]]]] = {}
    for fastener in robot.fasteners:
        count = fastener.count * (2 if fastener.sided else 1)
        per_order, uses, torques, lockers = fasteners.get(fastener.spec, ({}, [], [], []))
        per_order[fastener.order] = per_order.get(fastener.order, 0) + count
        fasteners[fastener.spec] = (
            per_order,
            [*uses, fastener.use],
            [*torques, (fastener.torque_label, fastener.use)],
            [*lockers, (fastener.threadlocker, fastener.use)],
        )
    with (OUT / "fasteners.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "fastener",
                "qty_on_robot",
                "order_1",
                "order_2",
                "order_3",
                "order_4",
                "mass_g_each",
                "torque",
                "threadlocker",
                "used_for",
                "qty_legged",
            ]
        )
        for spec, (per_order, uses, torques, lockers) in sorted(fasteners.items()):
            writer.writerow(
                [
                    spec,
                    sum(per_order.values()),
                    *(per_order.get(n, 0) for n in (1, 2, 3, 4)),
                    f"{unit_mass(spec) * 1000:.2f}",
                    _format_policy(torques),
                    _format_policy(lockers),
                    "; ".join(uses),
                    legged_fasteners.get(spec, 0),
                ]
            )
    components: dict[tuple[str, str], tuple[int, float]] = {}
    for component in robot.components:
        count = 2 if component.sided else 1
        key = (component.name, component.group)
        total, mass = components.get(key, (0, component.mass))
        components[key] = (total + count, mass)
    with (OUT / "components.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["component", "qty_on_robot", "mass_g_each", "group", "qty_legged"])
        for (name, group), (total, mass) in sorted(components.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            writer.writerow([name, total, f"{mass * 1000:.0f}", group, legged_components.get((name, group), 0)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files", action="store_true", help="also export STEP, DXF and drawing files for every part"
    )
    args = parser.parse_args()
    source = write_inertials()
    MODEL_XML.write_text(build_mjcf(load_inertials()))
    write_mass_table()
    groups = mass_rollup()
    caps = {c.group: c.cap_kg for c in MASS_BUDGET}
    print(f"{'group':<16}{'kg':>8}{'cap':>8}")
    for group in sorted(set(groups) | set(caps)):
        print(f"{group:<16}{groups.get(group, 0.0):>8.3f}{caps.get(group, float('nan')):>8.2f}")
    estimated = sorted(link for link, origin in source.items() if origin == "estimate")
    print(f"links still on estimates: {', '.join(estimated) if estimated else 'none'}")
    if args.files:
        print(f"wrote {write_part_files()} files to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
