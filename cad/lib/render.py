"""Hidden-line renders of CadQuery shapes, so a design can be looked at and not only measured."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cadquery as cq
import pymupdf

VIEWS: dict[str, tuple[float, float, float]] = {
    "iso": (1.0, -1.0, 0.7),
    "iso_back": (-1.0, 1.0, 0.7),
    "front": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
}


def render_png(shape: cq.Shape | cq.Workplane, path: Path, view: str = "iso", size: int = 900, hidden: bool = False) -> Path:
    """Write a line render of `shape` seen from `view` to `path`."""
    direction = VIEWS[view]
    options = {
        "width": size,
        "height": size,
        "marginLeft": 20,
        "marginTop": 20,
        "projectionDir": direction,
        "showAxes": False,
        "showHidden": hidden,
        "strokeWidth": -1.0,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        svg = Path(scratch) / "view.svg"
        cq.exporters.export(shape if isinstance(shape, cq.Workplane) else cq.Workplane(obj=shape), str(svg), opt=options)
        page = pymupdf.open(str(svg))[0]
        pixmap = page.get_pixmap(dpi=96, alpha=False)
        pixmap.save(str(path))
    return path


def contact_sheet(shape: cq.Shape | cq.Workplane, path: Path, views: tuple[str, ...] = ("iso", "front", "left", "top"), size: int = 520) -> Path:
    """Several views of one shape tiled into a single image."""
    with tempfile.TemporaryDirectory() as scratch:
        tiles = [pymupdf.Pixmap(str(render_png(shape, Path(scratch) / f"{v}.png", v, size))) for v in views]
    columns = 2 if len(tiles) > 1 else 1
    rows = (len(tiles) + columns - 1) // columns
    sheet = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, columns * size, rows * size), False)
    sheet.set_rect(sheet.irect, (255, 255, 255))
    for index, tile in enumerate(tiles):
        tile.set_origin((index % columns) * size, (index // columns) * size)
        sheet.copy(tile, tile.irect)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(path))
    return path
