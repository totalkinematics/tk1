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
    """Extract critical CNC tolerance rows directly from the exported fabrication B-Rep (CARBON-R4-2, NEON-R15-4,
    CARBON-R15-2).

    Pairs 180° slot end-arcs individually per slot (never averaging multiple slots into one phantom coordinate),
    supports mixed located + 3-pin multi-circle CNC parts (L02, L06), and associates each located circle's round F7
    pilot geometrically so standalone H7 zero-pin pilots (including L01's 4 mm blind bore) retain their H7 callout
    and blind depth.
    """
    import itertools

    from cad.lib import build as b

    full_holes: list[tuple[float, float, np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    half_arcs: list[tuple[float, float, np.ndarray, np.ndarray]] = []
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
        ax = np.array([axis.X(), axis.Y(), axis.Z()], dtype=float)
        vm = 0.5 * (v0 + v1)
        mid = np.array([loc.X() + ax[0] * vm, loc.Y() + ax[1] * vm, loc.Z() + ax[2] * vm], dtype=float)
        depth = round(abs(v1 - v0), 2)
        ctr = (round(float(mid[0]), 2), round(float(mid[1]), 2), round(float(mid[2]), 2))
        if span > 2.0 * math.pi - 1e-2:
            full_holes.append((dia, depth, mid, ax, ctr))
        elif abs(span - math.pi) < 0.1:
            half_arcs.append((dia, depth, mid, ax))

    def _perp_dist(p: np.ndarray, q: np.ndarray, ax: np.ndarray) -> tuple[float, float]:
        delta = q - p
        axial = abs(float(delta @ ax))
        perp = float(np.linalg.norm(delta - float(delta @ ax) * ax))
        return perp, axial

    rows: list[tuple[str, str, str]] = []
    for dia in sorted(set(part.dowel_fit)):
        pilot = round(dia - b.REAM_STOCK, 3)
        f7_lo, f7_hi = b.HOLE_F7[dia]
        flags = [loc for d, loc in zip(part.dowel_fit, part.dowel_located_flags, strict=True) if d == dia]
        n_loc = sum(1 for f in flags if f)
        n_3pin = sum(1 for f in flags if not f)
        cands = [(d, depth, mid, ax, ctr) for d, depth, mid, ax, ctr in full_holes if abs(d - pilot) < 0.01]
        used_pilots: set[int] = set()

        slot_nom, slot_tol = b.LOCATING_SLOT_WIDTH[dia]
        # Pair each slot's own two 180° end-arcs individually (sep ≈ LOCATING_SLOT, same axis & height),
        # checking even when n_loc == 0 so stray or unpaired slot half-arcs always fail closed (NEON-R17-2, CARBON-R17-2).
        matching_arcs = [(h, mid, ax) for d, h, mid, ax in half_arcs if abs(d - slot_nom) < 0.005]
        used_arcs: set[int] = set()
        slots: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
        for i in range(len(matching_arcs)):
            if i in used_arcs:
                continue
            h_i, mid_i, ax_i = matching_arcs[i]
            for j in range(i + 1, len(matching_arcs)):
                if j in used_arcs:
                    continue
                h_j, mid_j, ax_j = matching_arcs[j]
                if abs(float(ax_i @ ax_j)) < 0.999 or abs(h_i - h_j) > 0.05:
                    continue
                perp, axial = _perp_dist(mid_i, mid_j, ax_i)
                if axial <= 0.05 and abs(perp - b.LOCATING_SLOT) < 0.02:
                    used_arcs.update((i, j))
                    s_mid = 0.5 * (mid_i + mid_j)
                    s_ctr = (round(float(s_mid[0]), 2), round(float(s_mid[1]), 2), round(float(s_mid[2]), 2))
                    slots.append((s_mid, ax_i, s_ctr))
                    break
        if len(slots) != n_loc or len(matching_arcs) != 2 * n_loc:
            raise ValueError(
                f"{part.id}: expected {n_loc} locating slot(s) ({2 * n_loc} half-arcs of width {slot_nom:.3f} mm) "
                f"in fab_solid, found {len(slots)} slot(s) ({len(matching_arcs)} half-arcs)"
            )

        if n_loc > 0:
            free_dia = round(dia + b.FREE_PIN_OPEN, 3)
            free_items = [(mid, ax, ctr) for d, _, mid, ax, ctr in full_holes if abs(d - free_dia) < 0.01]
            # Associate each located slot + free hole with its equilateral-triangle round pilot, leaving any
            # standalone H7 zero-pin pilots (e.g. L01 blind 4 H7, L02 4 H7) untouched.
            loc_pilots: list[tuple[float, float, float]] = []
            used_frees: set[int] = set()
            for s_mid, s_ax, _ in slots:
                matched_pilot: int | None = None
                for fi, (f_mid, f_ax, _) in enumerate(free_items):
                    if fi in used_frees or abs(float(s_ax @ f_ax)) < 0.999:
                        continue
                    d_sf, ax_sf = _perp_dist(s_mid, f_mid, s_ax)
                    if ax_sf > 1.0 or not (12.0 <= d_sf <= 60.0):
                        continue
                    for ci, (_, _, p_mid, p_ax, p_ctr) in enumerate(cands):
                        if ci in used_pilots or abs(float(s_ax @ p_ax)) < 0.999:
                            continue
                        d_ps, ax_ps = _perp_dist(p_mid, s_mid, s_ax)
                        d_pf, ax_pf = _perp_dist(p_mid, f_mid, s_ax)
                        if ax_ps <= 1.0 and ax_pf <= 1.0 and abs(d_ps - d_sf) < 0.35 and abs(d_pf - d_sf) < 0.35:
                            used_frees.add(fi)
                            used_pilots.add(ci)
                            loc_pilots.append(p_ctr)
                            matched_pilot = ci
                            break
                    if matched_pilot is not None:
                        break
            if len(free_items) != n_loc:
                raise ValueError(
                    f"{part.id}: expected {n_loc} free pin hole(s) of Ø{free_dia:.2f} mm in fab_solid, "
                    f"found {len(free_items)}"
                )
            if len(loc_pilots) != n_loc:
                raise ValueError(
                    f"{part.id}: expected {n_loc} located round dowel pilot(s) of Ø{pilot:.2f} mm paired with "
                    f"slot/free holes in fab_solid, found {len(loc_pilots)}"
                )
            slot_ctrs = sorted(c for _, _, c in slots)
            slot_loc = (
                f"Centre {slot_ctrs[0]}" if len(slot_ctrs) == 1 else "Centres " + ", ".join(str(c) for c in slot_ctrs)
            )
            rows.append(
                (
                    f"Locating slot ({len(slot_ctrs)}x)",
                    f"Width {slot_nom:.3f} ±{slot_tol:.2f} mm x {slot_nom + b.LOCATING_SLOT:.3f} mm long "
                    "(±0.02 mm precision tier; non-reamable)",
                    slot_loc,
                )
            )
            rows.append(
                (
                    f"Round dowel pilot ({len(loc_pilots)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} F7 "
                    f"[{dia + f7_lo:.3f}..{dia + f7_hi:.3f}]); TP ±{b.CNC_LINEAR_TOL:.2f} mm to slot",
                    ", ".join(str(c) for c in sorted(loc_pilots)),
                )
            )
            rows.append(
                (
                    f"Free pin hole ({len(free_items)}x)",
                    f"Ø{free_dia:.2f} mm clearance (takes no dowel; ISO 2768-m)",
                    ", ".join(str(c) for _, _, c in sorted(free_items, key=lambda x: x[2])),
                )
            )

        if n_3pin > 0:
            used_3pin: set[int] = set()
            pcds: list[float] = []
            avail = [idx for idx in range(len(cands)) if idx not in used_pilots]
            for i, j, k in itertools.combinations(avail, 3):
                if i in used_3pin or j in used_3pin or k in used_3pin:
                    continue
                _, _, mid_i, ax_i, _ = cands[i]
                _, _, mid_j, ax_j, _ = cands[j]
                _, _, mid_k, ax_k, _ = cands[k]
                if abs(float(ax_i @ ax_j)) < 0.999 or abs(float(ax_i @ ax_k)) < 0.999:
                    continue
                d1, ax1 = _perp_dist(mid_i, mid_j, ax_i)
                d2, ax2 = _perp_dist(mid_j, mid_k, ax_i)
                d3, ax3 = _perp_dist(mid_k, mid_i, ax_i)
                if (
                    ax1 <= 1.0
                    and ax2 <= 1.0
                    and ax3 <= 1.0
                    and 12.0 <= min(d1, d2, d3) <= 60.0
                    and max(d1, d2, d3) - min(d1, d2, d3) < 0.15
                ):
                    used_3pin.update((i, j, k))
                    used_pilots.update((i, j, k))
                    pcds.append(round((d1 + d2 + d3) / 3.0 / math.sqrt(3.0) * 2.0, 2))
            if len(pcds) != n_3pin or len(used_3pin) != 3 * n_3pin:
                raise ValueError(
                    f"{part.id}: expected {n_3pin} 3-pin dowel circle(s) ({3 * n_3pin} Ø{pilot:.2f} mm pilots) in "
                    f"fab_solid, found {len(pcds)} circle(s) ({len(used_3pin)} pilots)"
                )
            pcd_text = ", ".join(f"PCD {p:.2f} mm" for p in sorted(pcds))
            rows.append(
                (
                    f"3-pin dowel pilots ({len(used_3pin)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} F7 "
                    f"[{dia + f7_lo:.3f}..{dia + f7_hi:.3f}]); TP ±{b.CNC_LINEAR_TOL:.2f} mm on {pcd_text}",
                    f"{len(pcds)} circle(s), ±0.02 mm tier",
                )
            )

        leftover = [(d, depth, ctr) for idx, (d, depth, _, _, ctr) in enumerate(cands) if idx not in used_pilots]
        if dia in part.reamed:
            if not leftover:
                raise ValueError(
                    f"{part.id}: declared {dia:g} H7 reamed bore missing among leftover Ø{pilot:.2f} mm pilots in fab_solid"
                )
            depths = sorted({depth for _, depth, _ in leftover})
            rows.append(
                (
                    f"{dia:g} H7 zero-pin pilot ({len(leftover)}x)",
                    f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} H7); depth "
                    f"{'/'.join(f'{dp:g}' for dp in depths)} mm",
                    ", ".join(str(c) for _, _, c in sorted(leftover)),
                )
            )
        elif leftover:
            raise ValueError(
                f"{part.id}: found {len(leftover)} unaccounted Ø{pilot:.2f} mm pilot-sized bore(s) in fab_solid "
                f"not declared in part.reamed ({sorted(ctr for _, _, ctr in leftover)})"
            )

    for dia in sorted(set(part.reamed)):
        if dia in part.dowel_fit:
            continue
        pilot = round(dia - b.REAM_STOCK, 3)
        matched = [(depth, ctr) for d, depth, _, _, ctr in full_holes if abs(d - pilot) < 0.01]
        if not matched:
            raise ValueError(
                f"{part.id}: declared {dia:g} H7 reamed bore pilot Ø{pilot:.2f} mm not found in fab_solid"
            )
        rows.append(
            (
                f"{dia:g} H7 bore pilot ({len(matched)}x)",
                f"Ø{pilot:.2f} mm PILOT (cut as modeled; buyer reams {dia:g} H7); ISO 2768-m",
                ", ".join(str(c) for _, c in sorted(matched)),
            )
        )
    rows.extend(part.critical_callouts)
    return rows


_ISO_2768_M_BANDS = "ISO 2768-m (±0.10 to 6 mm, ±0.20 >6..30 mm, ±0.30 >30..120 mm, ±0.50 >120..400 mm)"


def _tolerance_banner(part) -> str:
    """Accurate JLCCNC checkout tolerance tier banner for `part`'s 2D callout PDF (NEON-R5-3, CARBON-R12-1, NEON-R12-1)."""
    if part.dowel_fit:
        return (
            f"Tier: JLCCNC ±0.02 mm precision CNC for called-out features; General: {_ISO_2768_M_BANDS}. Units: mm."
        )
    if part.tolerance_tier:
        return (
            f"Tier: JLCCNC {part.tolerance_tier} CNC for called-out features; General: {_ISO_2768_M_BANDS}. Units: mm."
        )
    return f"General Tolerance: {_ISO_2768_M_BANDS}, with CNC-tapped threads & callouts below. Units: mm."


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
    from cad.lib import build as b

    bb = b.exact_box(fab_solid)
    page.insert_text(
        (margin + 10, margin + 35),
        f"Material: {part.material} | Finish: Bead blast, no anodizing | Envelope: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm | {pair_note}",
        fontsize=8.5,
        fontname="helv",
    )
    page.insert_text(
        (margin + 10, margin + 47),
        _tolerance_banner(part),
        fontsize=8.0,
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
