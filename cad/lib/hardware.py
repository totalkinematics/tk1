"""Bought components that appear in more than one subassembly."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cad.lib import build as b
from cad.lib.part import Component
from spec.actuators import Actuator

BEARING_OD, BEARING_BORE, BEARING_WIDTH, BEARING_MASS = 19.0, 6.0, 6.0, 0.008
"""626-2RS deep-groove ball bearing: the idler of every yoke joint."""
STANDOFF_OD = 8.0
ALUMINUM = 2.70e-6


def actuator_component(key: str, link: str, actuator: Actuator, matrix: np.ndarray, group: str = "leg_actuators", sided: bool = True) -> Component:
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
    )


def bearing(key: str, link: str, centre: Sequence[float], axis: Sequence[float]) -> Component:
    c, a = np.asarray(centre, dtype=float), np.asarray(axis, dtype=float)
    outer = b.cylinder(c - a * BEARING_WIDTH / 2, c + a * BEARING_WIDTH / 2, BEARING_OD)
    bore = b.cylinder(c - a * BEARING_WIDTH, c + a * BEARING_WIDTH, BEARING_BORE)
    return Component(key, "626-2RS ball bearing, 6x19x6", link, BEARING_MASS, outer.cut(bore))


def standoff(key: str, link: str, start: Sequence[float], end: Sequence[float], thread: str = "M4", sided: bool = True) -> Component:
    solid = b.cylinder(start, end, STANDOFF_OD)
    length = float(np.linalg.norm(np.subtract(end, start)))
    bore = np.pi * (b.SCREWS[thread].tap_drill / 2) ** 2 * length
    name = f"Aluminum standoff, {thread} female both ends, {STANDOFF_OD:g} OD x {length:.1f}"
    return Component(key, name, link, (solid.Volume() - bore) * ALUMINUM, solid, sided=sided)
