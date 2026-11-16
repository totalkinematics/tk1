"""Write what the rest of the repo consumes from CAD: link inertias, the mass table and part files.

Usage: uv run python -m cad.export [--files]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cadquery as cq
import numpy as np

from cad import assembly
from cad.lib.part import mirrored
from sim.estimate import estimated_bodies
from sim.model import INERTIALS_JSON, LinkBody
from spec.kinematics import link_names
from spec.robot import MASS_BUDGET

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


def link_inertials() -> dict[str, LinkBody]:
    """Mass properties of every link that has CAD, from its parts and components."""
    pieces: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = defaultdict(list)
    for item in assembly.placed_items():
        com, inertia = _solid_inertia(item.clash_solid, item.mass)
        pieces[item.link].append((item.mass, com, inertia))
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
            inertia=(inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]),
        )
    return out


def merged_bodies() -> tuple[dict[str, LinkBody], dict[str, str]]:
    """CAD mass properties where a link has CAD, the lumped estimate elsewhere. Collision shapes come from the estimate."""
    estimate = estimated_bodies()
    cad = link_inertials()
    bodies, source = {}, {}
    for link in link_names():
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
    return dict(groups)


def write_mass_table() -> None:
    """One row per custom part and bought component. The `weighed_g` column is filled in at the bench."""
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
    with MASS_TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "material_or_model", "qty", "cad_g_each", "weighed_g"])
        for item, material, qty, grams in rows:
            writer.writerow([item, material, qty, f"{grams:.1f}", weighed.get(item, "")])


def write_part_files() -> int:
    """STEP for every custom part, left and right. Returns the number of files written."""
    OUT.mkdir(parents=True, exist_ok=True)
    written = 0
    seen: set[str] = set()
    for part in assembly.robot().parts:
        name = f"{part.id}_{part.link}" if part.id in seen else part.id
        seen.add(part.id)
        variants = [("L", part.solid), ("R", mirrored(part.solid))] if part.sided else [("", part.solid)]
        for suffix, solid in variants:
            target = OUT / "step" / (f"{name}_{suffix}.step" if suffix else f"{name}.step")
            target.parent.mkdir(parents=True, exist_ok=True)
            cq.exporters.export(cq.Workplane(obj=solid), str(target))
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", action="store_true", help="also export STEP files for every part")
    args = parser.parse_args()
    source = write_inertials()
    write_mass_table()
    groups = mass_rollup()
    caps = {c.group: c.cap_kg for c in MASS_BUDGET}
    print(f"{'group':<16}{'kg':>8}{'cap':>8}")
    for group in sorted(set(groups) | set(caps)):
        print(f"{group:<16}{groups.get(group, 0.0):>8.3f}{caps.get(group, float('nan')):>8.1f}")
    estimated = sorted(link for link, origin in source.items() if origin == "estimate")
    print(f"links still on estimates: {', '.join(estimated) if estimated else 'none'}")
    if args.files:
        print(f"wrote {write_part_files()} STEP files to {OUT / 'step'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
