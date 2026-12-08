"""Hidden-line renders of CadQuery shapes, so a design can be looked at and not only measured."""

from __future__ import annotations

import math
import tempfile
import textwrap
from pathlib import Path

import cadquery as cq
import numpy as np
import pymupdf
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_REVERSED

View = tuple[tuple[float, float, float], tuple[float, float, float]]
"""(direction from the model toward the viewer, direction that should point up on screen)."""

VIEWS: dict[str, View] = {
    "iso": ((1.0, -1.0, 0.6), (0.0, 0.0, 1.0)),
    "iso_back": ((-1.0, 1.0, 0.6), (0.0, 0.0, 1.0)),
    "iso_left": ((1.0, 1.0, 0.6), (0.0, 0.0, 1.0)),
    "front": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
}


def _to_screen(shape: cq.Shape, view: View) -> cq.Shape:
    """Rotate the shape so the viewer looks down -Z with screen-up along +Y."""
    toward, up = (np.asarray(v, dtype=float) for v in view)
    z = toward / np.linalg.norm(toward)
    y = up - z * float(up @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    world_to_screen = cq.Plane(cq.Vector(0, 0, 0), cq.Vector(*x), cq.Vector(*z))
    return shape.moved(cq.Location(world_to_screen).inverse)


def _crop(pixmap: pymupdf.Pixmap, margin: int = 12) -> pymupdf.Pixmap:
    pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    ink = np.argwhere(pixels[:, :, :3].min(axis=2) < 200)
    if ink.size == 0:
        return pixmap
    (top, left), (bottom, right) = ink.min(axis=0), ink.max(axis=0)
    box = pymupdf.IRect(
        max(left - margin, 0),
        max(top - margin, 0),
        min(right + margin, pixmap.width),
        min(bottom + margin, pixmap.height),
    )
    cropped = pymupdf.Pixmap(pymupdf.csRGB, box, False)
    cropped.set_rect(cropped.irect, (255, 255, 255))
    cropped.copy(pixmap, box)
    return cropped


def render_pixmap(
    shape: cq.Shape | cq.Workplane, view: str = "iso", size: int = 900, hidden: bool = False
) -> pymupdf.Pixmap:
    solid = shape.val() if isinstance(shape, cq.Workplane) else shape
    options = {
        "width": size,
        "height": size,
        "marginLeft": size * 0.05,
        "marginTop": size * 0.05,
        "projectionDir": (0.0, 0.0, 1.0),
        "showAxes": False,
        "showHidden": hidden,
        "strokeWidth": -1.0,
    }
    with tempfile.TemporaryDirectory() as scratch:
        svg = Path(scratch) / "view.svg"
        cq.exporters.export(cq.Workplane(obj=_to_screen(solid, VIEWS[view])), str(svg), opt=options)
        page = pymupdf.open(str(svg))[0]
        return _crop(page.get_pixmap(dpi=96, alpha=False))


def render_png(
    shape: cq.Shape | cq.Workplane, path: Path, view: str = "iso", size: int = 900, hidden: bool = False
) -> Path:
    """Write a line render of `shape` seen from `view` to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    render_pixmap(shape, view, size, hidden).save(str(path))
    return path


def contact_sheet(
    shape: cq.Shape | cq.Workplane,
    path: Path,
    views: tuple[str, ...] = ("iso", "front", "left", "top"),
    size: int = 520,
) -> Path:
    """Several views of one shape side by side in a single image."""
    tiles = [render_pixmap(shape, view, size) for view in views]
    gap = 16
    width = sum(tile.width for tile in tiles) + gap * (len(tiles) + 1)
    height = max(tile.height for tile in tiles) + 2 * gap
    sheet = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    sheet.set_rect(sheet.irect, (255, 255, 255))
    x = gap
    for tile in tiles:
        tile.set_origin(x, gap)
        sheet.copy(tile, tile.irect)
        x += tile.width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(path))
    return path


def _extract_callout_rows(part, fab_solid: cq.Shape) -> list[tuple[str, str, str]]:
    """Extract critical CNC tolerance rows directly from the exported fabrication B-Rep (CARBON-R4-2)."""
    from cad.lib import build as b

    full_holes: list[tuple[float, float, tuple[float, float, float]]] = []
    half_arcs: list[tuple[float, tuple[float, float, float]]] = []
    for face in fab_solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        span = abs(surf.LastUParameter() - surf.FirstUParameter())
        cyl = surf.Cylinder()
        dia = round(2.0 * cyl.Radius(), 3)
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        loc = cyl.Axis().Location()
        axis = cyl.Axis().Direction()
        vm = 0.5 * (v0 + v1)
        ctr = (round(loc.X() + axis.X() * vm, 2), round(loc.Y() + axis.Y() * vm, 2), round(loc.Z() + axis.Z() * vm, 2))
        if span > 2.0 * math.pi - 1e-2:
            full_holes.append((dia, round(abs(v1 - v0), 2), ctr))
        elif abs(span - math.pi) < 0.1:
            half_arcs.append((dia, ctr))

    rows: list[tuple[str, str, str]] = []
    for dia in sorted(set(part.dowel_fit)):
        pilot = round(dia - b.REAM_STOCK, 3)
        f7_lo, f7_hi = b.HOLE_F7[dia]
        if part.dowel_located:
            slot_nom, slot_tol = b.LOCATING_SLOT_WIDTH[dia]
            free_dia = round(dia + b.FREE_PIN_OPEN, 3)
            pilots = [c for d, _, c in full_holes if abs(d - pilot) < 0.01]
            slot_ends = [c for d, c in half_arcs if abs(d - slot_nom) < 0.005]
            frees = [c for d, _, c in full_holes if abs(d - free_dia) < 0.01]
            slot_mid = (
                tuple(round(sum(p[i] for p in slot_ends) / len(slot_ends), 2) for i in range(3)) if slot_ends else ()
            )
            rows.append(
                (
                    f"Locating slot ({len(slot_ends) // 2}x)",
                    f"Width {slot_nom:.3f} ±{slot_tol:.2f} mm x {slot_nom + b.LOCATING_SLOT:.3f} mm long "
                    "(±0.02 mm precision tier; non-reamable)",
                    f"Centre {slot_mid}",
                )
            )
            rows.append(
                (
                    f"Round dowel pilot ({len(pilots)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} F7 "
                    f"[{dia + f7_lo:.3f}..{dia + f7_hi:.3f}]); TP ±{b.CNC_LINEAR_TOL:.2f} mm to slot",
                    ", ".join(str(c) for c in sorted(pilots)),
                )
            )
            rows.append(
                (
                    f"Free pin hole ({len(frees)}x)",
                    f"Ø{free_dia:.2f} mm clearance (takes no dowel; ISO 2768-m)",
                    ", ".join(str(c) for c in sorted(frees)),
                )
            )
        else:
            # Group 3-pin equilateral dowel circles separately from standalone H7 zero-pin holes.
            import itertools

            cands = [(d, depth, ctr) for d, depth, ctr in full_holes if abs(d - pilot) < 0.01]
            used: set[int] = set()
            pcds: list[float] = []
            for i, j, k in itertools.combinations(range(len(cands)), 3):
                if i in used or j in used or k in used:
                    continue
                d1 = math.dist(cands[i][2], cands[j][2])
                d2 = math.dist(cands[j][2], cands[k][2])
                d3 = math.dist(cands[k][2], cands[i][2])
                if 12.0 <= min(d1, d2, d3) and max(d1, d2, d3) - min(d1, d2, d3) < 0.15:
                    used.update((i, j, k))
                    pcds.append(round((d1 + d2 + d3) / 3.0 / math.sqrt(3.0) * 2.0, 2))
            pcd_text = ", ".join(f"PCD {p:.2f} mm" for p in sorted(pcds)) if pcds else "pin circle"
            rows.append(
                (
                    f"3-pin dowel pilots ({len(used)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} F7 "
                    f"[{dia + f7_lo:.3f}..{dia + f7_hi:.3f}]); TP ±{b.CNC_LINEAR_TOL:.2f} mm on {pcd_text}",
                    f"{len(pcds)} circle(s), ±0.02 mm tier",
                )
            )
            leftover = [cands[idx] for idx in range(len(cands)) if idx not in used]
            if leftover and dia in part.reamed:
                depths = sorted({depth for _, depth, _ in leftover})
                rows.append(
                    (
                        f"{dia:g} H7 zero-pin pilot ({len(leftover)}x)",
                        f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} H7); depth "
                        f"{'/'.join(f'{dp:g}' for dp in depths)} mm",
                        ", ".join(str(c) for _, _, c in sorted(leftover)),
                    )
                )

    for dia in sorted(set(part.reamed)):
        if dia in part.dowel_fit:
            continue
        pilot = round(dia - b.REAM_STOCK, 3)
        matched = [(depth, ctr) for d, depth, ctr in full_holes if abs(d - pilot) < 0.01]
        if matched:
            rows.append(
                (
                    f"{dia:g} H7 bore pilot ({len(matched)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} H7); ISO 2768-m",
                    ", ".join(str(c) for _, c in sorted(matched)),
                )
            )
    rows.extend(part.critical_callouts)
    return rows


def _tolerance_banner(part) -> str:
    """Accurate JLCCNC checkout tolerance tier banner for `part`'s 2D callout PDF (NEON-R5-3)."""
    if part.dowel_fit:
        return (
            "Tolerance Tier: Select JLCCNC ±0.02 mm precision CNC tier for called-out features below; "
            "General Tolerance: ISO 2768-m (±0.10 mm) elsewhere. Units: mm."
        )
    if part.tolerance_tier:
        return (
            f"Tolerance Tier: Select JLCCNC {part.tolerance_tier} CNC tolerance tier for called-out features below; "
            "General Tolerance: ISO 2768-m (±0.10 mm) elsewhere. Units: mm."
        )
    return (
        "Tolerance Tier: ISO 2768-m (±0.10 mm) general tolerance with CNC-tapped threads & shop feature callouts below. "
        "Units: mm."
    )


def tolerance_sheet_pdf(
    part,
    fab_solid: cq.Shape,
    path: Path,
    countersinks_desc: str = "",
    notes: tuple[str, ...] = (),
) -> Path:
    """Write a deterministic 2D CNC tolerance & thread callout PDF for JLCCNC (CARBON-R4-2, NEON-R5-3)."""
    doc = pymupdf.open()
    margin = 30.0
    width = 792.0 - 2.0 * margin
    floor_y = 612.0 - margin - 12.0

    def new_continuation_page() -> tuple[pymupdf.Page, float]:
        pg = doc.new_page(width=792, height=612)
        pg.draw_rect(pymupdf.Rect(margin, margin, 792 - margin, 612 - margin), color=(0.15, 0.15, 0.15), width=1.0)
        pg.draw_rect(
            pymupdf.Rect(margin, margin, 792 - margin, margin + 24),
            color=(0.15, 0.15, 0.15),
            fill=(0.95, 0.96, 0.98),
            width=0.8,
        )
        pg.insert_text(
            (margin + 10, margin + 16),
            f"tk1 CNC 2D TOLERANCE CALLOUT SHEET - {part.id} {part.name} (continued)",
            fontsize=10.5,
            fontname="hebo",
        )
        return pg, margin + 40.0

    page = doc.new_page(width=792, height=612)  # US Letter landscape (11 x 8.5 in)

    # Outer border and title block
    page.draw_rect(pymupdf.Rect(margin, margin, 792 - margin, 612 - margin), color=(0.15, 0.15, 0.15), width=1.0)
    page.draw_rect(pymupdf.Rect(margin, margin, 792 - margin, margin + 52), color=(0.15, 0.15, 0.15), fill=(0.95, 0.96, 0.98), width=0.8)
    page.insert_text(
        (margin + 10, margin + 20),
        f"tk1 CNC 2D TOLERANCE CALLOUT SHEET - {part.id} {part.name}",
        fontsize=13,
        fontname="hebo",
    )
    pair_note = (
        f"Files: {part.id}_L.step (shown) & {part.id}_R.step (mirror across XZ)"
        if part.sided
        else f"File: {part.id}.step"
    )
    bb = fab_solid.BoundingBox()
    page.insert_text(
        (margin + 10, margin + 35),
        f"Material: {part.material} | Finish: Bead blast, no anodizing | Envelope: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm | {pair_note}",
        fontsize=8.5,
        fontname="helv",
    )
    page.insert_text(
        (margin + 10, margin + 47),
        _tolerance_banner(part),
        fontsize=8.5,
        fontname="hebo",
        color=(0.55, 0.08, 0.08),
    )

    # Four orthographic/isometric views rendered from fab_solid
    views = ("iso", "front", "left", "top")
    view_top = margin + 60.0
    view_h = 185.0
    cell_w = width / len(views)
    for idx, view in enumerate(views):
        px = render_pixmap(fab_solid, view, 420)
        x0 = margin + idx * cell_w + 6.0
        box = pymupdf.Rect(x0, view_top, x0 + cell_w - 12.0, view_top + view_h - 16.0)
        page.draw_rect(box, color=(0.8, 0.8, 0.8), width=0.5)
        scale = min((box.width - 8.0) / px.width, (box.height - 8.0) / px.height)
        w, h = px.width * scale, px.height * scale
        img_rect = pymupdf.Rect(
            box.x0 + (box.width - w) / 2.0,
            box.y0 + (box.height - h) / 2.0,
            box.x0 + (box.width + w) / 2.0,
            box.y0 + (box.height + h) / 2.0,
        )
        page.insert_image(img_rect, pixmap=px)
        page.insert_text((box.x0 + 4, box.y1 + 11), f"VIEW: {view.upper()}", fontsize=7.5, fontname="hebo")

    # Critical Tolerance Feature Table
    y = view_top + view_h + 10.0
    page.insert_text((margin + 10, y), "CRITICAL FEATURES & TOLERANCE CALLOUTS (B-Rep derived from exported STEP)", fontsize=9.5, fontname="hebo")
    y += 8.0
    col_x = (margin + 8, margin + 150, margin + 520, 792 - margin - 8)
    page.draw_rect(pymupdf.Rect(col_x[0], y, col_x[3], y + 16), color=(0.2, 0.2, 0.2), fill=(0.9, 0.92, 0.95), width=0.5)
    loc_header = "Location in _L frame (mm)" if part.sided else "Location in part frame (mm)"
    for cx, title in ((col_x[0] + 4, "Feature"), (col_x[1] + 4, "Dimension & Tolerance Callout"), (col_x[2] + 4, loc_header)):
        page.insert_text((cx, y + 11.5), title, fontsize=8, fontname="hebo")
    y += 16.0

    rows = _extract_callout_rows(part, fab_solid)
    if countersinks_desc:
        rows.append(("Countersinks", countersinks_desc, "Per STEP geometry"))
    for feat, spec, loc in rows:
        spec_lines = textwrap.wrap(spec, width=74)
        loc_lines = textwrap.wrap(loc, width=38)
        n_lines = max(len(spec_lines), len(loc_lines), 1)
        row_h = max(16.0, 5.0 + 10.5 * n_lines)
        if y + row_h > floor_y:
            page, y = new_continuation_page()
        page.draw_rect(pymupdf.Rect(col_x[0], y, col_x[3], y + row_h), color=(0.7, 0.7, 0.7), width=0.4)
        for cx in col_x[1:3]:
            page.draw_line((cx, y), (cx, y + row_h), color=(0.7, 0.7, 0.7), width=0.4)
        page.insert_text((col_x[0] + 4, y + 11), feat, fontsize=8, fontname="hebo")
        for li, line in enumerate(spec_lines):
            page.insert_text((col_x[1] + 4, y + 11 + li * 10.0), line, fontsize=7.8, fontname="helv")
        for li, line in enumerate(loc_lines):
            page.insert_text((col_x[2] + 4, y + 11 + li * 10.0), line, fontsize=7.5, fontname="cour")
        y += row_h

    # Manufacturing Notes (never clip silently: spill onto continuation page if needed; Deep-W2 MIN-3)
    y += 14.0
    if y + 16.0 > floor_y:
        page, y = new_continuation_page()
    page.insert_text((margin + 10, y), "MANUFACTURING & BENCH-REAMING NOTES", fontsize=9.0, fontname="hebo")
    y += 12.0
    for note in notes:
        for line in textwrap.wrap(note, width=128):
            if y > floor_y:
                page, y = new_continuation_page()
            page.insert_text((margin + 12, y), line, fontsize=7.8, fontname="helv")
            y += 9.8

    doc.set_metadata(
        {
            "title": f"tk1 {part.id} {part.name} 2D Tolerance Callout",
            "producer": "tk1 cad.export",
            "creationDate": "D:20260101000000Z",
            "modDate": "D:20260101000000Z",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), garbage=4, deflate=True, clean=True, no_new_id=True)
    doc.close()
    return path
