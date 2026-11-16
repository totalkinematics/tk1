"""Lumped link masses for the torque kill-check, used before CAD inertias exist.

Each link is its actuators at their real masses plus a structure allowance. Inertia is a solid box of
the link's rough size, which is close enough for static torque and a first walking policy.
"""

from __future__ import annotations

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
        )
        for g in body.geoms
    )
    ixx, iyy, izz, ixy, ixz, iyz = body.inertia
    return LinkBody(body.mass, flip(body.com), (ixx, iyy, izz, -ixy, ixz, -iyz), geoms)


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
            (0.025, 0.0, -0.055),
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
            (Geom("box", (0.015, 0.03, 0.05), (0.0, 0.0, -0.06)),),
        ),
        "finger": _box(0.02, (0.0, 0.015, -0.04), (0.01, 0.01, 0.07)),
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
    for name, body in left.items():
        bodies[f"left_{name}"] = body
        bodies[f"right_{name}"] = _mirror(body)
    return bodies
