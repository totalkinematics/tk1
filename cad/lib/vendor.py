"""Vendor STEP models, re-posed into one canonical actuator frame.

Canonical frame, used by every bracket script: the origin sits on the rotation axis at the body
mounting face, +Z points out of the output flange toward the driven link, and the body extends to -Z.
Each vendor file has its own origin and orientation, so `spec.actuators.StepPose` records how to get there.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Cylinder

from spec.actuators import StepPose


def exact_box(shape: cq.Shape) -> cq.BoundBox:
    """Exact analytic B-Rep bounding box (`useTriangulation=False`), independent of whether OCCT tessellation meshes
    have been attached to the underlying TopoDS_TShape (OPUS-R15-1)."""
    bbox = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, bbox, False, False)
    return cq.BoundBox(bbox)

REPO = Path(__file__).resolve().parents[2]
VENDOR_DIR = REPO / "cad" / "vendor" / "robstride"
CACHE_DIR = REPO / "cad" / ".cache"
_LOADER_PATH = Path(__file__)


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@dataclass(frozen=True)
class Cylinder:
    """One cylindrical face: an axis parallel to Z at (x, y), spanning z0..z1."""

    radius: float
    x: float
    y: float
    z0: float
    z1: float

    @property
    def pcd_radius(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def angle(self) -> float:
        return math.degrees(math.atan2(self.y, self.x)) % 360.0


def _axial_cylinders(shape: cq.Shape) -> list[Cylinder]:
    found = []
    for face in shape.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        direction = cylinder.Axis().Direction()
        if abs(direction.Z()) < 0.9999:
            continue
        location = cylinder.Location()
        box = exact_box(face)
        found.append(Cylinder(cylinder.Radius(), location.X(), location.Y(), box.zmin, box.zmax))
    return found


def _axis_center(shape: cq.Shape) -> tuple[float, float]:
    """The rotation axis is where the large coaxial cylinders agree."""
    large = [c for c in _axial_cylinders(shape) if c.radius > 10.0]
    weights = [c.radius * (c.z1 - c.z0) for c in large]
    total = sum(weights)
    x = sum(c.x * w for c, w in zip(large, weights, strict=True)) / total
    y = sum(c.y * w for c, w in zip(large, weights, strict=True)) / total
    on_axis = [c for c in large if math.hypot(c.x - x, c.y - y) < 0.5]
    return (
        sum(c.x for c in on_axis) / len(on_axis),
        sum(c.y for c in on_axis) / len(on_axis),
    )


@cache
def load(pose: StepPose) -> cq.Shape:
    """The vendor solid in the canonical frame. Content-addressed BREP cache over pose, STEP SHA-256, and loader SHA-256."""
    source = VENDOR_DIR / pose.file
    if not source.exists():
        raise FileNotFoundError(f"{source} is missing. Run: uv run python -m tools.fetch_vendor")
    source_sha = _sha256(source)
    loader_sha = _sha256(_LOADER_PATH)
    key_material = f"{pose.file}|{pose.mount_face_z!r}|{pose.body_toward_plus_z!r}|{source_sha}|{loader_sha}"
    digest = hashlib.sha256(key_material.encode()).hexdigest()[:16]
    cached = CACHE_DIR / f"{source.stem}.{digest}.canonical.brep"
    if cached.exists():
        return cq.Shape.importBrep(str(cached))
    raw = cq.importers.importStep(str(source)).val()
    x, y = _axis_center(raw)
    shape = raw.translate(cq.Vector(-x, -y, -pose.mount_face_z))
    if pose.body_toward_plus_z:
        shape = shape.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 180)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f"{cached.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        if not shape.exportBrep(str(tmp)):
            raise OSError(f"failed to write BREP cache {tmp}")
        os.replace(tmp, cached)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return shape


def axial_cylinders(pose: StepPose) -> list[Cylinder]:
    return _axial_cylinders(load(pose))


def holes_on_circle(pose: StepPose, pcd: float, radius: float, tol: float = 0.15) -> list[Cylinder]:
    """Cylindrical faces of `radius` whose axes lie on the pitch circle `pcd`, one per angle."""
    by_angle: dict[int, Cylinder] = {}
    for c in axial_cylinders(pose):
        if abs(c.radius - radius) > tol or abs(2 * c.pcd_radius - pcd) > 2 * tol:
            continue
        key = round(c.angle * 2)
        known = by_angle.get(key)
        if known is None:
            by_angle[key] = c
        else:
            by_angle[key] = Cylinder(c.radius, c.x, c.y, min(c.z0, known.z0), max(c.z1, known.z1))
    return sorted(by_angle.values(), key=lambda c: c.angle)


def radial_profile(pose: StepPose, step: float = 1.0) -> list[tuple[float, float]]:
    """(z, max radius) samples along the axis, from the vertices and cylinders of the solid."""
    shape = load(pose)
    box = exact_box(shape)
    slices: dict[int, float] = {}

    def note(z: float, r: float) -> None:
        key = math.floor(z / step)
        slices[key] = max(slices.get(key, 0.0), r)

    for vertex in shape.Vertices():
        note(vertex.Z, math.hypot(vertex.X, vertex.Y))
    for c in axial_cylinders(pose):
        reach = c.pcd_radius + c.radius
        z = c.z0
        while z <= c.z1:
            note(z, reach)
            z += step
    return [(key * step, slices[key]) for key in sorted(slices) if box.zmin - step <= key * step <= box.zmax]
