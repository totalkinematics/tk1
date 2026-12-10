"""The phone frame on top of the head: an iPhone 16 Pro as the tk1's face, its rear cameras looking backward.

The frame is part of the head shell H02, printed with it. It holds the phone in landscape by lips that overlap it by
2.3 mm all round, front and back: outside the display's active area (2.44 mm in) and clear of the camera plateau
(4.7 mm in). The screen faces forward; behind the phone there is only air, so its rear cameras and LiDAR see past
the robot's shoulders. The phone slides in from the USB-C end, on the robot's left, which H04 closes. Dimensions
are Apple's iPhone 16 Pro dimensional drawing; the position is spec.robot.PHONE.
"""

from __future__ import annotations

import cadquery as cq

from cad.lib import build as b
from cad.lib.part import Component, Fastener, Part
from spec.robot import PHONE as MOUNT

SIZE = (8.25, 149.61, 71.45)
"""Thickness, length, width, mm: Apple's drawing."""
LIP = 2.3
CLEARANCE = 0.3
FELT = 0.5
"""Thickness of the adhesive felt strip lining each lip (front and back), mm: added per side to the X-slot so the
8.25 mm iPhone plus 2 x 0.5 mm felt fits with CLEARANCE (0.30 mm total) nominal clearance (NEON-R4-4)."""
WALL = 6.0
"""Frame perimeter wall thickness in Y and Z, mm."""
LIP_WALL = 4.5
"""Front and back lip wall thickness in X outside the felt-lined X-slot, mm (leaves 7.28 mm X wall on each side of
the 4.0 mm heat-set inserts while preserving hoist quick-link clearance and structure mass budget; NEON-R4-4)."""
INSERT = 4.0
INSERT_WALL = 8.0
"""Local Z thickness at the two +Y heat-set insert bosses, leaving 2.0 mm of PA12 wall above and below the 4.0 mm
insert holes (Audit 2026-12-07, tk1-spec-cad-19)."""
CENTRE = tuple(v * 1000.0 for v in MOUNT.centre)
"""The phone's centre in the head frame, mm."""
OPEN = 1.0
"""The open, USB-C end is toward +Y, the robot's left."""
USB_KEEPOUT = (12.45, 6.60)
USB_CABLE_LEN = 30.0
"""Outward USB-C plug + cable-bend keep-out beyond the phone's +Y end (through H04's slot), mm (CARBON-R4-4)."""
CLIP = 4.0
"""End clip thickness, mm."""
MJF_TOL = 0.15
"""+-mm dimensional tolerance on MJF PA12 end clip H04 (same tolerance band as cad/head.py YOKE_MJF_TOL)."""
INSERT_DEPTH = 6.0
"""Thread depth of the heat-set insert holes in the frame, mm."""


def _span(axis: int, extra: float) -> tuple[float, float]:
    return CENTRE[axis] - SIZE[axis] / 2 - extra, CENTRE[axis] + SIZE[axis] / 2 + extra


def _clip_screw_z() -> tuple[float, float]:
    pz0, pz1 = _span(2, CLEARANCE)
    return pz0 - INSERT_WALL / 2, pz1 + INSERT_WALL / 2


def frame() -> cq.Shape:
    """The frame in the head frame, to fuse onto the head shell's top."""
    x0, x1 = _span(0, CLEARANCE / 2 + FELT + LIP_WALL)
    y0, y1 = _span(1, CLEARANCE + WALL)
    z0, z1 = _span(2, CLEARANCE + WALL)
    px0, px1 = _span(0, CLEARANCE / 2 + FELT)
    py0, py1 = _span(1, CLEARANCE)
    pz0, pz1 = _span(2, CLEARANCE)
    boss_y0 = py1 - INSERT_DEPTH - 2.0
    body = b.union(
        [
            b.box((x0, y0, z0), (x1, y1, z1)),
            b.box((x0, boss_y0, pz0 - INSERT_WALL), (x1, py1, pz0)),
            b.box((x0, boss_y0, pz1), (x1, py1, pz1 + INSERT_WALL)),
        ]
    )
    cutters = [
        b.box((px0, py0, pz0), (px1, py1 + WALL + 1.0, pz1)),
        b.box((x0 - 1.0, py0 + LIP, pz0 + LIP), (x1 + 1.0, py1 - LIP + CLEARANCE, pz1 - LIP)),
        b.box((x0 - 1.0, py1 - 12.0, pz0 + LIP), (x1 + 1.0, y1 + 1.0, pz1 - LIP)),
        b.box((x0 - 1.0, py1, pz0 - INSERT_WALL - 1.0), (x1 + 1.0, y1 + 1.0, pz1 + INSERT_WALL + 1.0)),
    ]
    for z in _clip_screw_z():
        cutters.append(
            b.through_hole((CENTRE[0], py1 + 0.5, z), (0.0, -1.0, 0.0), INSERT, reach=INSERT_DEPTH + 0.5)
        )
    return b.cut(body, cutters)


def end_clip() -> Part:
    x0, x1 = _span(0, CLEARANCE / 2 + FELT + LIP_WALL)
    pz0, pz1 = _span(2, CLEARANCE)
    z0, z1 = pz0 - INSERT_WALL, pz1 + INSERT_WALL
    end = CENTRE[1] + SIZE[1] / 2 + CLEARANCE
    clip = b.box((x0, end, z0), (x1, end + CLIP, z1))
    holes = [
        b.box(
            (CENTRE[0] - USB_KEEPOUT[1] / 2 - 1.0, end - 1.0, CENTRE[2] - USB_KEEPOUT[0] / 2 - 1.0),
            (CENTRE[0] + USB_KEEPOUT[1] / 2 + 1.0, end + 5.0, CENTRE[2] + USB_KEEPOUT[0] / 2 + 1.0),
        )
    ]
    for z in _clip_screw_z():
        holes.append(
            b.through_hole((CENTRE[0], end + 5.0, z), (0.0, -1.0, 0.0), b.SCREWS["M3"].clearance, reach=6.0)
        )
    return Part(
        "H04",
        "Phone frame end clip",
        MOUNT.link,
        b.cut(clip, holes),
        "PA12 MJF",
        "mjf",
        prototype="PETG print",
        sided=False,
        notes=(
            "Closes the phone frame's open end. The slot passes the USB-C plug: Apple's 12.45 x 6.60 mm keepout.",
        ),
    )


def usb_keepout() -> cq.Shape:
    """Keep-out for the iPhone's USB-C charging plug + cable bend protruding out H04's +Y slot, mm (CARBON-R4-4)."""
    y0 = CENTRE[1] + SIZE[1] / 2
    return b.box(
        (CENTRE[0] - USB_KEEPOUT[1] / 2, y0, CENTRE[2] - USB_KEEPOUT[0] / 2),
        (CENTRE[0] + USB_KEEPOUT[1] / 2, y0 + USB_CABLE_LEN, CENTRE[2] + USB_KEEPOUT[0] / 2),
    )


def phone() -> Component:
    half = tuple(v / 2 for v in SIZE)
    return Component(
        "phone",
        "Apple iPhone 16 Pro, the owner's, running ios/TK1Face",
        MOUNT.link,
        0.199,
        b.box(
            tuple(c - h for c, h in zip(CENTRE, half, strict=True)),
            tuple(c + h for c, h in zip(CENTRE, half, strict=True)),
        ),
        sided=False,
        group="phone",
        keepout=usb_keepout(),
    )


H04_CLIP_TORQUE = 0.35
"""Upper-bound N·m for H04's two M3x8 screws on DIN 125 M3 washers into H02's M3x4 brass heat-set inserts in MJF PA12
(snug with the L-key's short arm, <= 0.35 N·m, no Loctite: keeps PA12 bearing stress at 19.8 MPa dry <= 25 MPa /
28.3 MPa at K = 0.14 <= 30 MPa and prevents cured Loctite 243 breakaway from spinning the M3x4 insert out of PA12;
CARBON-R11-1, OPUS-R17-2)."""
FASTENERS = [
    Fastener(
        "M3 x 4 mm brass heat-set insert",
        2,
        "H02 phone frame, for the end clip",
        sided=False,
        torque_nm="n/a",
        threadlocker="none",
    ),
    Fastener(
        b.socket_head("M3", CLIP, INSERT_DEPTH, stack_tol=MJF_TOL, require_washer=True),
        2,
        "H04 to H02",
        sided=False,
        torque_nm=H04_CLIP_TORQUE,
        threadlocker="none",
    ),
]
