"""Bought components that appear in more than one subassembly."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path

import cadquery as cq
import numpy as np

from cad.lib import build as b
from cad.lib.part import Component
from spec.actuators import Actuator

BEARING_OD, BEARING_BORE, BEARING_WIDTH, BEARING_MASS = 19.0, 6.0, 6.0, 0.008
"""626-2RS deep-groove ball bearing: the idler of every yoke joint."""
STANDOFF_OD = 8.0
STANDOFF_THREAD = 10.0
"""mm of full M4 thread each standoff end must have. No seller states it, so the BOM line asks for it, order 4's
arrival check measures it, and the plates' screws into the standoffs are sized to it (Neon re-check 2026-12-02,
tk1-hardware-3 R3-6): at 8 mm the same plates take an M4x10, which an M4x12 would bottom in."""
ALUMINUM = 2.70e-6


def actuator_component(
    key: str,
    link: str,
    actuator: Actuator,
    matrix: np.ndarray,
    group: str = "leg_actuators",
    sided: bool = True,
    rear_mounted: bool = False,
) -> Component:
    return Component(
        key=key,
        name=f"RobStride {actuator.model}",
        link=link,
        mass=actuator.mass,
        solid=b.actuator_solid(actuator, matrix),
        envelope=b.actuator_envelope(actuator, matrix),
        sided=sided,
        group=group,
        actuator=actuator,
        frame=matrix,
        rear_mounted=rear_mounted,
    )


def bearing(key: str, link: str, centre: Sequence[float], axis: Sequence[float]) -> Component:
    c, a = np.asarray(centre, dtype=float), np.asarray(axis, dtype=float)
    outer = b.cylinder(c - a * BEARING_WIDTH / 2, c + a * BEARING_WIDTH / 2, BEARING_OD)
    bore = b.cylinder(c - a * BEARING_WIDTH, c + a * BEARING_WIDTH, BEARING_BORE)
    return Component(key, "626-2RS ball bearing, 6x19x6", link, BEARING_MASS, outer.cut(bore))


def flanged_bearing(key: str, link: str, flange_face: Sequence[float], into: Sequence[float]) -> Component:
    """F626-2RS: the flange sits on `flange_face` and the body runs along `into` through a 19 mm bore."""
    p, a = np.asarray(flange_face, dtype=float), np.asarray(into, dtype=float)
    body = b.cylinder(p - a * 1.5, p + a * (BEARING_WIDTH - 1.5), BEARING_OD)
    flange = b.cylinder(p - a * 1.5, p, 21.0)
    bore = b.cylinder(p - a * 2.0, p + a * BEARING_WIDTH, BEARING_BORE)
    return Component(
        key,
        "F626-2RS flanged ball bearing, 6x19x6, flange 21 x 1.5",
        link,
        0.009,
        body.fuse(flange).cut(bore),
    )


def standoff(
    key: str, link: str, start: Sequence[float], end: Sequence[float], thread: str = "M4", sided: bool = True
) -> Component:
    solid = b.cylinder(start, end, STANDOFF_OD)
    length = float(np.linalg.norm(np.subtract(end, start)))
    bore = np.pi * (b.SCREWS[thread].tap_drill / 2) ** 2 * length
    name = f"Aluminum standoff, {thread} female both ends, {STANDOFF_OD:g} OD x {length:.1f}"
    return Component(key, name, link, (solid.Volume() - bore) * ALUMINUM, solid, sided=sided)


SO101_DIR = Path(__file__).resolve().parents[2] / "cad" / "vendor" / "so101"
STS3215_MASS = 0.055
STS3215_BODY = ((-22.7, -12.4, -14.4), (22.7, 12.4, 14.4))
"""Servo case in the servo model's own frame. The output axis is along Z through (12.5, 0)."""
STS3215_AXIS_X = 12.5
STS3215_FLANGE_HALF = 15.9
"""Real +Z and -Z M2 mounting flange faces on STS3215_03a.step (31.8 mm total span across flanges; NEON-1, NEON-2)."""
STS3215_CAP_TOP = 17.0
"""Raised +Z gearbox cap height on STS3215_03a.step (x=[-22.30, 4.01], y=[-7.00, 7.00]; NEON-1, NEON-2)."""
STS3215_COVER_BOTTOM = -17.7
"""Raised -Z rear bottom cover face on STS3215_03a.step (x=[-17.40, -4.05], y=[-9.20, 9.20]; NEON-1)."""
STS3215_HORN_TOP = 18.7
STS3215_SCREW_TOP = 20.2
"""Top of the proud central M3 spline-retaining screw head (Ø5.4 mm) above the +18.7 mm top horn (NEON-3)."""
STS3215_HORN_BOTTOM = -17.7
"""Bottom idler-horn outer face on STS3215_03a.step (z = -17.7 mm at all four horn holes; the STEP bbox minimum of
-19.4 mm is the six rear connector pins, not the horn)."""
STS3215_PIN_TIP = -19.4
"""Axial extent of the six off-axis rear connector pins on STS3215_03a.step (x = [-2.55, -0.55] in servo frame,
dx = [-15.05, -13.05] mm behind the output axis; Audit 2026-12-07, OPUS-1, CARBON-1)."""
STS3215_PLUG_X = (-4.05, 0.95)
"""Molex 5264-03 (50-37-5033) housing depth (5.00 mm) centred on the servo's connector pins at x = -1.55 mm
(OPUS-R2-3, NEON-R3-7)."""
STS3215_PLUG_Y = (0.75, 9.65)
"""Molex 5264-03 (50-37-5033) width span (8.90 mm per port) centred on y = +-5.20 mm (OPUS-R2-3, NEON-R3-7)."""
STS3215_PLUG_BACK = -29.4
"""Axial keep-out of a seated Molex 5264-03 receptacle (9.0 mm from pin base -> -23.4 mm) plus 6.0 mm wire-bend
strain relief (10.0 mm past the -19.4 mm pin tips; OPUS-R2-3)."""
STS3215_HORN_TOP_CLEARANCE = STS3215_HORN_TOP - STS3215_BODY[1][2]
"""Top horn outer face to servo case clearance (4.3 mm)."""
STS3215_HORN_BOTTOM_CLEARANCE = STS3215_BODY[0][2] - STS3215_HORN_BOTTOM
"""Bottom idler horn outer face to servo case clearance (3.3 mm)."""
STS3215_HORN_CLEARANCE = min(STS3215_HORN_TOP_CLEARANCE, STS3215_HORN_BOTTOM_CLEARANCE)
"""Tighter of the two horn-outer-face to servo-case clearances (bottom horn 3.3 mm vs top horn 4.3 mm). Any M3 horn
screw reaching past its horn's clearance pierces the STS3215 housing (Audit 2026-12-07, tk1-spec-cad-3, OPUS-1, CARBON-1)."""
HORN_SQUARE = 4.95
"""The four M3 horn holes sit at (+-4.95, +-4.95) about the output axis."""


@cache
def _so101(file: str) -> cq.Shape:
    path = SO101_DIR / file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: uv run python -m tools.fetch_vendor")
    return cq.importers.importStep(str(path)).val()


def placed_model(
    key: str,
    name: str,
    link: str,
    file: str,
    matrix: np.ndarray,
    mass: float,
    group: str,
    sided: bool = True,
    skip_clash: bool = False,
) -> Component:
    """A model from the SO-ARM100 project, moved by `matrix`. Its bounding box stands in for clash checks."""
    shape = _so101(file).moved(b.location(matrix))
    box = shape.BoundingBox()
    envelope = b.box((box.xmin, box.ymin, box.zmin), (box.xmax, box.ymax, box.zmax))
    return Component(key, name, link, mass, shape, envelope, sided=sided, group=group, skip_clash=skip_clash)


@cache
def sts3215_plug_keepout() -> cq.Shape:
    """Keep-out for both seated Molex 5264-03 3-pin plugs plus 6 mm cable-bend strain relief in the STS3215 frame."""
    return b.union(
        [
            b.box(
                (STS3215_PLUG_X[0], side * STS3215_PLUG_Y[0], STS3215_PLUG_BACK),
                (STS3215_PLUG_X[1], side * STS3215_PLUG_Y[1], STS3215_BODY[0][2]),
            )
            for side in (-1.0, 1.0)
        ]
    )


@cache
def _sts3215_clash() -> cq.Shape:
    """Real STS3215_03a.step fused with both Molex 5264-03 plug keep-outs so cad.check sees flanges, gearbox cap,
    rear cover, horn spline screw, connector pins, and mated cable plugs directly (NEON-1, NEON-2, NEON-3, OPUS-R2-3)."""
    return _so101("STS3215_03a.step").fuse(sts3215_plug_keepout())


def servo(key: str, link: str, matrix: np.ndarray, group: str, sided: bool = False) -> Component:
    """An STS3215. `matrix` maps the servo model frame into the link frame. Its clash envelope is the real vendor
    STEP plus both Molex 5264-03 plug and wire-bend keep-outs."""
    loc = b.location(matrix)
    shape = _so101("STS3215_03a.step").moved(loc)
    envelope = _sts3215_clash().moved(loc)
    return Component(
        key, "Feetech STS3215 bus servo, 12 V", link, STS3215_MASS, shape, envelope, sided=sided, group=group
    )
