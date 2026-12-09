"""Lumped link masses for the torque kill-check, used before CAD inertias exist.

Each link is its actuators at their real masses plus a structure allowance. Inertia is a solid box of
the link's rough size, which is close enough for static torque and a first walking policy.
"""

from __future__ import annotations

import math

from sim.model import Geom, LinkBody
from spec.actuators import EL05, RS00, RS02, RS03, RS06
from spec.robot import DIMENSIONS as D


def _box(
    mass: float,
    com: tuple[float, float, float],
    size: tuple[float, float, float],
    geoms: tuple[Geom, ...] = (),
) -> LinkBody:
    sx, sy, sz = size
    inertia = (
        mass * (sy**2 + sz**2) / 12.0,
        mass * (sx**2 + sz**2) / 12.0,
        mass * (sx**2 + sy**2) / 12.0,
        0.0,
        0.0,
        0.0,
    )
    return LinkBody(mass, com, inertia, geoms)


def _mirror(body: LinkBody) -> LinkBody:
    def flip(v: tuple[float, ...]) -> tuple[float, ...]:
        return (v[0], -v[1], v[2])

    geoms = tuple(
        Geom(
            g.kind,
            g.size,
            flip(g.pos),
            None if g.fromto is None else (*flip(g.fromto[:3]), *flip(g.fromto[3:])),
            g.contact,
            g.jaw,
            g.tilt,
            g.friction,
        )
        for g in body.geoms
    )
    ixx, iyy, izz, ixy, ixz, iyz = body.inertia
    return LinkBody(body.mass, flip(body.com), (ixx, iyy, izz, -ixy, ixz, -iyz), geoms)


CASTER_BALL = 0.0127
"""The casters' 1 inch balls, radius in metres. Frictionless: they roll on ball bearings."""
CASTER_LIFT = 0.001
"""The casters sit this far above the wheels' contact line, so the wheels carry the robot and a caster only takes
weight when it leans. cad/wheels.py sets CASTER_HEIGHT = 30.0 mm over the 29.0 mm ball caster, leaving 1.0 mm nominal
floor clearance unshimmed."""
PAD = 0.003
"""Half thickness of a jaw pad, metres."""


def _pad(
    top: tuple[float, float], bottom: tuple[float, float], facing: float, y: float, half_y: float
) -> Geom:
    """A jaw pad whose gripping face runs from `top` to `bottom`, (x, z) in the link frame, facing +X or -X."""
    (x0, z0), (x1, z1) = top, bottom
    tilt = -math.atan2(x1 - x0, z0 - z1)
    normal = (facing * math.cos(tilt), -facing * math.sin(tilt))
    centre = ((x0 + x1) / 2 - PAD * normal[0], y, (z0 + z1) / 2 - PAD * normal[1])
    half_length = math.hypot(x1 - x0, z1 - z0) / 2
    return Geom("box", (PAD, half_y, half_length), centre, jaw=True, tilt=tilt)


FIXED_JAW = (_pad((-0.0100, -0.050), (-0.0063, -0.116), 1.0, -0.005, 0.012),)
"""The SO-101 fixed jaw's gripping face in the hand frame, along the vendor model's inner face, facing +X."""
MOVING_JAW = (_pad((-0.0071, -0.028), (-0.0040, -0.064), -1.0, 0.0, 0.008),)
"""The SO-101 moving jaw's gripping face in the finger frame, facing -X toward the fixed jaw. Past 64 mm the
vendor model's tip curves away from the object, so the pad stops there."""


def estimated_bodies(payload_kg: float = 0.0) -> dict[str, LinkBody]:
    """A full set of link bodies. `payload_kg` is added to each hand, for arm sizing."""
    torso_h = D.hip_to_shoulder
    left: dict[str, LinkBody] = {
        "hip_yaw_link": _box(
            0.20 + RS03.mass,
            (-0.095, 0.0, 0.0),
            (0.10, 0.10, 0.10),
            (Geom("sphere", (0.05,), (-0.10, 0.0, 0.0)),),
        ),
        "hip_roll_link": _box(0.18, (-0.030, 0.0, 0.0), (0.08, 0.08, 0.05)),
        "thigh": _box(
            0.50 + 2 * RS03.mass,
            (0.0, 0.0, -D.thigh / 2),
            (0.11, 0.07, 0.33),
            (Geom("capsule", (0.05,), fromto=(0, 0, 0, 0, 0, -D.thigh)),),
        ),
        "shin": _box(
            0.35,
            (0.0, 0.0, -D.shin / 2),
            (0.05, 0.08, 0.28),
            (Geom("capsule", (0.035,), fromto=(0, 0, -0.04, 0, 0, -D.shin + 0.04)),),
        ),
        "ankle": _box(
            0.25 + RS06.mass + RS00.mass, (0.030, 0.0, 0.0), (0.16, 0.07, 0.09), (Geom("sphere", (0.04,)),)
        ),
        "foot": _box(
            0.22,
            ((D.foot_toe - D.foot_heel) / 2, 0.0, -0.055),
            (D.foot_heel + D.foot_toe, D.foot_width, 0.012),
            (
                Geom(
                    "box",
                    ((D.foot_heel + D.foot_toe) / 2, D.foot_width / 2, 0.006),
                    ((D.foot_toe - D.foot_heel) / 2, 0.0, -D.ankle_height + 0.006),
                    contact=True,
                ),
            ),
        ),
        "shoulder_pitch_link": _box(
            0.10 + RS02.mass,
            (0.0, 0.035, 0.0),
            (0.08, 0.06, 0.08),
            (Geom("sphere", (0.04,), (0.0, 0.03, 0.0)),),
        ),
        "shoulder_roll_link": _box(0.08 + EL05.mass, (0.0, 0.0, -0.045), (0.05, 0.05, 0.07)),
        "upper_arm": _box(
            0.10 + RS00.mass,
            (0.0, 0.0, -0.085),
            (0.05, 0.06, 0.12),
            (Geom("capsule", (0.025,), fromto=(0, 0, 0, 0, 0, -0.105)),),
        ),
        "forearm": _box(
            0.12 + EL05.mass,
            (0.0, 0.0, -0.11),
            (0.045, 0.045, 0.15),
            (Geom("capsule", (0.022,), fromto=(0, 0, -0.03, 0, 0, -D.elbow_to_wrist)),),
        ),
        "hand": _box(
            0.20 + payload_kg,
            (0.0, 0.0, -0.07),
            (0.04, 0.07, 0.11),
            (Geom("box", (0.015, 0.03, 0.02), (0.0, 0.0, -0.03)), *FIXED_JAW),
        ),
        "finger": _box(0.02, (0.0, 0.015, -0.04), (0.01, 0.01, 0.07), MOVING_JAW),
        "wheel": _box(
            0.45,
            (0.0, 0.0, 0.0),
            (0.15, 0.013, 0.15),
            (
                Geom(
                    "cylinder", (D.wheel_radius,), fromto=(0.0, -0.0064, 0.0, 0.0, 0.0064, 0.0), contact=True
                ),
            ),
        ),
    }
    bodies: dict[str, LinkBody] = {
        "base": _box(
            1.2 + 1.6 + 1.0 + 4 * RS02.mass,
            (-0.01, 0.0, 0.17),
            (0.13, 0.24, torso_h),
            (Geom("box", (0.06, 0.11, torso_h / 2 - 0.03), (0.0, 0.0, torso_h / 2 + 0.03)),),
        ),
        "neck": _box(0.08, (0.0, 0.0, 0.015), (0.03, 0.03, 0.03)),
        "head": _box(
            0.42,
            (0.01, 0.0, 0.04),
            (0.10, 0.12, 0.09),
            (Geom("box", (0.05, 0.06, 0.045), (0.0, 0.0, 0.045)),),
        ),
    }
    floor = -D.working_height
    bodies["module:top"] = _box(10.0, (-0.01, 0.0, 0.19), (0.13, 0.24, torso_h), bodies["base"].geoms)
    bodies["module:stand"] = _box(4.0, (0.0, 0.0, floor + 0.15), (0.36, 0.36, 0.5))
    bodies["module:wheels"] = _box(
        3.2,
        (0.0, 0.0, floor + 0.12),
        (0.3, 0.32, 0.3),
        tuple(
            Geom(
                "sphere",
                (CASTER_BALL,),
                (x, 0.0, floor + CASTER_BALL + CASTER_LIFT),
                contact=True,
                friction=0.0,
            )
            for x in (-0.125, 0.125)
        ),
    )
    for name, body in left.items():
        bodies[f"left_{name}"] = body
        bodies[f"right_{name}"] = _mirror(body)
    return bodies
