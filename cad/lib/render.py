"""Hidden-line renders of CadQuery shapes, so a design can be looked at and not only measured."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cadquery as cq
import numpy as np
import pymupdf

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
