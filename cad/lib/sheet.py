"""Flat patterns for sheet-metal parts.

A bent part is modelled folded, with sharp corners, because that is what the assembly needs. Its
`SheetSpec` names the planar faces: one base and the flanges bent up from it. `unfold` slices each
face at mid-thickness, lays the flanges flat about their bend lines with the bend allowance between
them, and returns one outline with every hole in place. Holes are cut on the folded part by the same
cutters as everything else, so the flat pattern cannot disagree with the assembly.

A flat plate is the same thing with no flanges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import ezdxf
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Trsf

from cad.lib.build import SCREWS, VENDOR_CONES, exact_box

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class SheetFace:
    point: Vec3
    """Any point on the face's mid-thickness plane."""
    normal: Vec3
    parent: int | None = None
    """Index of the face this one is bent from. None for the base."""


INCH = 25.4
RELIEF_ALLOWANCE = 0.02 * INCH
"""Added to thickness and inside radius for a bend relief's depth (sendcutsend.com/blog/guide-to-designing-bend-reliefs)."""
RELIEF_MARGIN = 0.1
"""mm a bend relief is cut past SheetSpec.relief, so the flat pattern clears SendCutSend's depth (R3-ST-3)."""
SENDCUTSEND_5052: dict[float, tuple[float, float]] = {
    round(0.080 * INCH, 3): (0.038 * INCH, 0.48),
    round(0.125 * INCH, 3): (0.125 * INCH, 0.44),
}
"""Thickness to (effective bend radius, K-factor) for 5052, from sendcutsend.com/bending-calculator, 2026-11-16.

Their published bend deductions, 0.116 in and 0.216 in, follow from these values to within 0.04 mm.
"""
SENDCUTSEND_DIE_5052: dict[float, float] = {
    round(0.080 * INCH, 3): 0.472 * INCH,
    round(0.125 * INCH, 3): 0.630 * INCH,
}
"""Thickness to die width for 5052, from sendcutsend.com/bending-calculator. Their rule keeps every cut feature at
least half the die width from a bend's centre line (SR2-5); tests/test_bend_rule.py holds every bent part to it."""


def hole_bend_distances(pattern: FlatPattern) -> list[tuple[float, tuple[float, float]]]:
    """For each hole or cutout in a flat pattern: its least distance to any bend centre line, and its centre."""
    lines = [cq.Edge.makeLine(cq.Vector(a[0], a[1], 0.0), cq.Vector(c[0], c[1], 0.0)) for a, c in pattern.bend_lines]
    out = []
    for face in pattern.outline.Faces():
        for wire in face.innerWires():
            centre = wire.Center()
            out.append((min(wire.distance(line) for line in lines), (centre.x, centre.y)))
    return out


@dataclass(frozen=True)
class SheetSpec:
    thickness: float
    faces: tuple[SheetFace, ...]
    inside_radius: float | None = None
    """Defaults to the sheet thickness, which every sheet-metal shop can form in 5052."""
    k_factor: float = 0.40

    def __post_init__(self) -> None:
        vendor = SENDCUTSEND_5052.get(round(self.thickness, 3))
        if vendor is not None and self.inside_radius is None:
            object.__setattr__(self, "inside_radius", vendor[0])
            object.__setattr__(self, "k_factor", vendor[1])

    @property
    def radius(self) -> float:
        return self.thickness if self.inside_radius is None else self.inside_radius

    @property
    def neutral_radius(self) -> float:
        return self.radius + self.thickness / 2.0

    @property
    def bend_allowance(self) -> float:
        return math.pi / 2.0 * (self.radius + self.k_factor * self.thickness)

    @property
    def bend_line_inset(self) -> float:
        """How far into the base, from where the base's and the flange's mid-planes meet, the flat bend line falls."""
        return self.neutral_radius - self.bend_allowance / 2.0

    @property
    def relief(self) -> float:
        """Bend relief depth from the bend line: thickness + inside radius + 0.02 in, SendCutSend's guide (R3-ST-3).
        No material may stand beside a bend's end closer than this to its bend line, for at least half a thickness."""
        return self.thickness + self.radius + RELIEF_ALLOWANCE

    @property
    def relief_cut(self) -> float:
        """How far to cut a relief into the folded base, from the flange's mid-plane, for full relief in the flat."""
        return self.bend_line_inset + self.relief + RELIEF_MARGIN


@dataclass(frozen=True)
class FlatPattern:
    outline: cq.Shape
    """One or more planar faces in the XY plane."""
    bend_lines: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    area: float


def flat_plate(point: Vec3, normal: Vec3, thickness: float) -> SheetSpec:
    return SheetSpec(thickness, (SheetFace(point, normal),))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _plane_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seed = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(seed - normal * float(seed @ normal))
    return u, np.cross(normal, u)


def _moved(shape: cq.Shape, rotation: np.ndarray, translation: np.ndarray) -> cq.Shape:
    transform = gp_Trsf()
    transform.SetValues(*(float(value) for i in range(3) for value in (*rotation[i], translation[i])))
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, transform, True).Shape())


def _section(
    solid: cq.Shape, point: np.ndarray, normal: np.ndarray, keep: list[tuple[np.ndarray, np.ndarray]]
) -> list[cq.Face]:
    """Faces where `solid` crosses the plane, limited to the side of each (point, inward direction) line."""
    u, v = _plane_axes(normal)
    reach = 2000.0
    polygon = [np.array(c) for c in ((-reach, -reach), (reach, -reach), (reach, reach), (-reach, reach))]
    for line_point, inward in keep:
        offset = np.array([(line_point - point) @ u, (line_point - point) @ v])
        direction = np.array([inward @ u, inward @ v])
        clipped: list[np.ndarray] = []
        for a, c in zip(polygon, polygon[1:] + polygon[:1], strict=True):
            da, dc = (a - offset) @ direction, (c - offset) @ direction
            if da >= 0:
                clipped.append(a)
            if (da >= 0) != (dc >= 0):
                clipped.append(a + (c - a) * (da / (da - dc)))
        polygon = clipped
    corners = [cq.Vector(*(point + u * p[0] + v * p[1])) for p in polygon]
    sheet = cq.Face.makeFromWires(cq.Wire.makePolygon([*corners, corners[0]]))
    return [face for face in solid.intersect(sheet).Faces() if face.Area() > 0.5]


def _is_sheet(solid: cq.Shape, section: cq.Face, normal: np.ndarray, thickness: float) -> bool:
    """False for the cut end of a perpendicular flange, which a slicing plane also passes through."""
    centre = section.Center()
    middle = np.array([centre.x, centre.y, centre.z])
    reach = thickness / 2.0 + 0.3
    return not any(solid.isInside(cq.Vector(*(middle + normal * side * reach))) for side in (1.0, -1.0))


@dataclass(frozen=True)
class _Bend:
    point: np.ndarray
    """A point on the flange's mid-plane."""
    normal: np.ndarray
    """The flange's normal."""
    on_line: np.ndarray
    """A point on both mid-planes."""
    along: np.ndarray
    up: np.ndarray
    """From the base toward the flange."""
    outward: np.ndarray
    """In the base plane, from the base's body toward the bend."""


def _bends(solid: cq.Shape, spec: SheetSpec) -> list[_Bend]:
    """Each flange's bend, in the folded part's coordinates."""
    base_index = next(i for i, face in enumerate(spec.faces) if face.parent is None)
    base = spec.faces[base_index]
    base_point, base_normal = np.array(base.point, dtype=float), _unit(np.array(base.normal, dtype=float))
    centre = solid.Center()
    body_centre = np.array([centre.x, centre.y, centre.z])
    out = []
    for face in spec.faces:
        if face.parent is None:
            continue
        if face.parent != base_index:
            raise NotImplementedError("a flange bent from another flange")
        point, normal = np.array(face.point, dtype=float), _unit(np.array(face.normal, dtype=float))
        along = _unit(np.cross(normal, base_normal))
        # A point on both mid-planes: solve the two plane equations with the component along the bend line set to zero.
        on_line = np.linalg.solve(
            np.vstack([normal, base_normal, along]), np.array([normal @ point, base_normal @ base_point, 0.0])
        )
        on_line = on_line + along * float((body_centre - on_line) @ along)
        up = np.cross(along, normal)
        probes = _section(solid, point, normal, [])
        flange_centre = sum(
            (np.array([f.Center().x, f.Center().y, f.Center().z]) * f.Area() for f in probes), np.zeros(3)
        ) / sum(f.Area() for f in probes)
        if (flange_centre - on_line) @ up < 0:
            up = -up
        outward = np.cross(along, base_normal)
        base_probe = _section(solid, base_point, base_normal, [])
        base_centre = sum(
            (np.array([f.Center().x, f.Center().y, f.Center().z]) * f.Area() for f in base_probe), np.zeros(3)
        ) / sum(f.Area() for f in base_probe)
        if (base_centre - on_line) @ outward > 0:
            outward = -outward
        out.append(_Bend(point, normal, on_line, along, up, outward))
    return out


def _flange_pieces(solid: cq.Shape, spec: SheetSpec, bend: _Bend) -> list[cq.Face]:
    """The flange's sections past its bend, one per separate piece (a row of tabs is several)."""
    beyond = [(bend.on_line + bend.up * spec.neutral_radius, bend.up)]
    return [
        piece
        for piece in _section(solid, bend.point, bend.normal, beyond)
        if _is_sheet(solid, piece, bend.normal, spec.thickness)
    ]


def bend_keep_outs(solid: cq.Shape, spec: SheetSpec) -> list[cq.Shape]:
    """The inside corner of every bend, one radius square, along the bend (R3-ST-2).

    The folded model has sharp corners; the real part fills this square with its bend fillet, so nothing else may enter
    it. tests/test_bend_rule.py holds every placed item out of every bent part's keep-outs."""
    t, r = spec.thickness, spec.radius
    out = []
    for bend in _bends(solid, spec):
        corner = bend.on_line + bend.up * t / 2.0 - bend.outward * t / 2.0
        for piece in _flange_pieces(solid, spec, bend):
            spans = [float((np.array(v.toTuple()) - corner) @ bend.along) for v in piece.Vertices()]
            s0, s1 = min(spans), max(spans)
            quad = [corner + bend.along * s0 + bend.up * a - bend.outward * c for a, c in ((0, 0), (r, 0), (r, r), (0, r))]
            face = cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(*p) for p in [*quad, quad[0]]]))
            out.append(cq.Solid.extrudeLinear(face, cq.Vector(*(bend.along * (s1 - s0)))))
    return out


_FAR = 1.0e4
"""mm, past any part: how far beyond a bend's tangent the base is cut away along that bend."""


def unfold(solid: cq.Shape, spec: SheetSpec) -> FlatPattern:
    base = next(face for face in spec.faces if face.parent is None)
    base_point, base_normal = np.array(base.point, dtype=float), _unit(np.array(base.normal, dtype=float))
    u, v = _plane_axes(base_normal)
    to_flat = np.vstack([u, v, base_normal])
    rho, allowance = spec.neutral_radius, spec.bend_allowance
    shift = allowance - 2.0 * rho

    pieces: list[cq.Shape] = []
    bend_lines = []
    base_cuts: list[cq.Shape] = []
    for bend in _bends(solid, spec):
        point, normal, on_line = bend.point, bend.normal, bend.on_line
        along, up, outward = bend.along, bend.up, bend.outward
        # Rotation about the bend line that lays the flange into the base plane, pointing away from the base.
        rotation = (
            np.outer(along, along)
            + np.outer(outward, up)
            + np.outer(np.cross(along, outward), np.cross(along, up))
        )
        translation = on_line - rotation @ on_line + outward * shift
        for part in _section(solid, point, normal, [(on_line + up * rho, up)]):
            if not _is_sheet(solid, part, normal, spec.thickness):
                continue
            laid = _moved(part, rotation, translation)
            pieces.append(_moved(laid, to_flat, -to_flat @ base_point))
            box = exact_box(pieces[-1])
            line_flat = to_flat @ (on_line - base_point)
            along_flat, outward_flat = to_flat @ along, to_flat @ outward
            corners = np.array(
                [[box.xmin, box.ymin], [box.xmax, box.ymin], [box.xmax, box.ymax], [box.xmin, box.ymax]]
            )
            spans = (corners - line_flat[:2]) @ along_flat[:2]
            s0, s1 = float(spans.min()), float(spans.max())
            strip = [
                line_flat[:2] + along_flat[:2] * s + outward_flat[:2] * w
                for s, w in (
                    (s0, -rho - 0.01),
                    (s1, -rho - 0.01),
                    (s1, allowance - rho + 0.01),
                    (s0, allowance - rho + 0.01),
                )
            ]
            vectors = [cq.Vector(float(p[0]), float(p[1]), 0.0) for p in strip]
            pieces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([*vectors, vectors[0]])))
            # The base ends at this bend's tangent only along the bend itself. Clipping the whole base there also
            # took the web beside a short flange, and left T01's rear tab on a 6.65 mm neck (R4-ST-10).
            gone = [
                cq.Vector(*(line_flat[:2] + along_flat[:2] * s + outward_flat[:2] * w), -1.0)
                for s, w in ((s0, -rho), (s1, -rho), (s1, _FAR), (s0, _FAR))
            ]
            beyond = cq.Face.makeFromWires(cq.Wire.makePolygon([*gone, gone[0]]))
            base_cuts.append(cq.Solid.extrudeLinear(beyond, cq.Vector(0.0, 0.0, 3.0)))
            middle = allowance / 2.0 - rho
            bend_lines.append(
                (
                    tuple(float(c) for c in line_flat[:2] + along_flat[:2] * s0 + outward_flat[:2] * middle),
                    tuple(float(c) for c in line_flat[:2] + along_flat[:2] * s1 + outward_flat[:2] * middle),
                )
            )
    base_pieces = [_moved(part, to_flat, -to_flat @ base_point) for part in _section(solid, base_point, base_normal, [])]
    # Coplanar faces do not merge reliably, so fuse them as thin slabs and read the pattern off the bottom.
    slab = None
    for piece in [*pieces, *base_pieces]:
        for face in piece.Faces():
            solid = cq.Solid.extrudeLinear(face, cq.Vector(0.0, 0.0, 1.0))
            if base_cuts and any(piece is own for own in base_pieces):
                solid = solid.cut(*base_cuts)
            slab = solid if slab is None else slab.fuse(solid)
    assert slab is not None
    bottom = [face for face in slab.clean().Faces() if abs(face.Center().z) < 1e-6 and face.Area() > 0.5]
    outline = cq.Compound.makeCompound(bottom)
    return FlatPattern(outline, tuple(bend_lines), float(sum(face.Area() for face in bottom)))


@dataclass(frozen=True)
class Countersink:
    rim_centre: np.ndarray
    axis: np.ndarray
    """Unit vector from the rim into the material."""
    rim: float
    minor: float

    @property
    def depth(self) -> float:
        return (self.rim - self.minor) / 2.0

    @property
    def thread(self) -> str:
        """The cone's size name: a SendCutSend cone by its own name (R3-ST-4), else the ISO 10642 screw it is cut for."""
        for name, cone in VENDOR_CONES.items():
            if abs(cone.major - self.rim) < 0.05:
                return name
        return next(name for name, screw in SCREWS.items() if abs(screw.countersink - self.rim) < 0.05)


def countersinks(solid: cq.Shape) -> list[Countersink]:
    """Every 90° countersink in `solid`, read from its conical faces."""
    found = []
    for face in solid.Faces():
        if face.geomType() != "CONE":
            continue
        circles = sorted((e for e in face.Edges() if e.geomType() == "CIRCLE"), key=lambda e: e.radius())
        if len(circles) < 2:
            continue
        small, big = circles[0], circles[-1]
        rim_centre = np.array(big.arcCenter().toTuple())
        found.append(
            Countersink(
                rim_centre, _unit(np.array(small.arcCenter().toTuple()) - rim_centre), 2 * big.radius(), 2 * small.radius()
            )
        )
    return found


def countersink_majors(solid: cq.Shape, thickness: float) -> cq.Shape:
    """`solid` with each countersunk hole opened to its cone's major diameter through the sheet: the edge the bend rule
    measures, since the die must stay clear of the cone, not just of the plain hole (R3-ST-4)."""
    for sink in countersinks(solid):
        start = sink.rim_centre - sink.axis * 1.0
        solid = solid.cut(
            cq.Solid.makeCylinder(sink.rim / 2.0, thickness + 2.0, cq.Vector(*start), cq.Vector(*sink.axis))
        )
    return solid


def plain_holes(solid: cq.Shape) -> cq.Shape:
    """`solid` with each countersink filled back to its clearance hole: what a laser cuts before the countersinking."""
    for sink in countersinks(solid):
        fill = cq.Solid.makeCone(
            sink.rim / 2.0, sink.minor / 2.0, sink.depth, cq.Vector(*sink.rim_centre), cq.Vector(*sink.axis)
        )
        bore = cq.Solid.makeCylinder(
            sink.minor / 2.0, sink.depth + 0.2, cq.Vector(*(sink.rim_centre - sink.axis * 0.1)), cq.Vector(*sink.axis)
        )
        solid = solid.fuse(fill.cut(bore)).clean()
    return solid


def describe_countersinks(found: list[Countersink], spec: SheetSpec | None, solid: cq.Shape) -> str:
    """For parts.csv: count, screw, cone and depth, and for a DXF part the face it opens on as the DXF shows it."""
    base = next((face for face in spec.faces if face.parent is None), None) if spec else None
    normal = _unit(np.array(base.normal, dtype=float)) if base else None
    centre = np.array(solid.Center().toTuple())
    groups: dict[tuple[str, float, float, str], int] = {}
    for sink in found:
        side = ""
        if normal is not None:
            facing = -sink.axis
            if abs(facing @ normal) > 0.9:
                side = "top face" if facing @ normal > 0 else "bottom face"
            else:
                side = "outer face of its flange" if facing @ (sink.rim_centre - centre) > 0 else "inner face of its flange"
        key = (sink.thread, round(sink.rim, 1), round(sink.depth, 2), side)
        groups[key] = groups.get(key, 0) + 1
    return "; ".join(
        f"{count} x {thread} 90° to {rim:g} mm, {depth:g} deep" + (f", {side}" if side else "")
        for (thread, rim, depth, side), count in sorted(groups.items())
    )


def _arc_angles(edge: cq.Edge) -> tuple[float, float]:
    centre = edge.arcCenter()
    start, middle, end = edge.startPoint(), edge.positionAt(0.5), edge.endPoint()

    def angle(point: cq.Vector) -> float:
        return math.degrees(math.atan2(point.y - centre.y, point.x - centre.x)) % 360.0

    a, m, e = angle(start), angle(middle), angle(end)
    counter_clockwise = (m - a) % 360.0 < (e - a) % 360.0
    return (a, e) if counter_clockwise else (e, a)


def write_dxf(pattern: FlatPattern, path: Path, undersize: dict[float, float] | None = None) -> None:
    """Outline and holes on layer CUT, bend centre lines on layer BEND. Units are millimetres.

    `undersize` maps a hole diameter to the diameter to cut it at, for holes reamed to size afterwards."""
    document = ezdxf.new("R2010", setup=True)
    document.units = ezdxf.units.MM
    document.layers.add("CUT", color=7)
    document.layers.add("BEND", color=1, linetype="DASHED")
    space = document.modelspace()
    for edge in pattern.outline.Edges():
        kind = edge.geomType()
        if kind == "LINE":
            a, c = edge.startPoint(), edge.endPoint()
            space.add_line((a.x, a.y), (c.x, c.y), dxfattribs={"layer": "CUT"})
        elif kind == "CIRCLE":
            centre = edge.arcCenter()
            if edge.IsClosed():
                diameter = 2.0 * edge.radius()
                for finished, cut_at in (undersize or {}).items():
                    if abs(diameter - finished) < 0.02:
                        diameter = cut_at
                space.add_circle((centre.x, centre.y), diameter / 2.0, dxfattribs={"layer": "CUT"})
            else:
                start, end = _arc_angles(edge)
                space.add_arc((centre.x, centre.y), edge.radius(), start, end, dxfattribs={"layer": "CUT"})
        else:
            points = [edge.positionAt(i / 24.0) for i in range(25)]
            space.add_lwpolyline([(p.x, p.y) for p in points], dxfattribs={"layer": "CUT"})
    for start, end in pattern.bend_lines:
        space.add_line(start, end, dxfattribs={"layer": "BEND"})
    path.parent.mkdir(parents=True, exist_ok=True)
    document.saveas(str(path))
