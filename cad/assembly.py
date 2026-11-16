"""Place every item of the robot in space from the spec's kinematics, for renders, clash checks and mass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import cadquery as cq
import numpy as np

from cad import arm, bench, head, leg, torso
from cad.lib import build as b
from cad.lib.part import Assembly, Component, Part, mirrored
from spec.kinematics import BASE, link_transforms

MM = 1000.0
SIDES = ("left", "right")


@lru_cache(maxsize=1)
def robot() -> Assembly:
    out = Assembly()
    for section in (leg, torso, arm, head):
        out.extend(section.build())
    return out


@lru_cache(maxsize=1)
def fixtures() -> Assembly:
    """Bench and assembly aids. They are made and listed with the robot's parts but are not on the robot."""
    return bench.build()


def everything() -> Assembly:
    out = Assembly()
    out.extend(robot())
    out.extend(fixtures())
    return out


@dataclass(frozen=True)
class Placed:
    """One physical item on the robot: which link carries it, its solid in that link's frame, and its mass."""

    label: str
    link: str
    solid: cq.Shape
    clash_solid: cq.Shape
    mass: float
    group: str
    part_id: str | None
    component: Component | None = None
    flipped: bool = False

    @property
    def skip_clash(self) -> bool:
        return self.component is not None and self.component.skip_clash


def _instances(item: Part | Component) -> list[tuple[str, bool]]:
    if not item.sided:
        return [(item.link, False)]
    if item.link == BASE:
        return [(BASE, False), (BASE, True)]
    return [(f"left_{item.link}", False), (f"right_{item.link}", True)]


@lru_cache(maxsize=1)
def placed_items() -> tuple[Placed, ...]:
    out: list[Placed] = []
    assembly = robot()
    for part in assembly.parts:
        for link, flip in _instances(part):
            solid = mirrored(part.solid) if flip else part.solid
            out.append(
                Placed(
                    f"{part.id} {part.name} ({'right ' if flip and link == BASE else ''}{link})",
                    link,
                    solid,
                    solid,
                    part.mass,
                    "structure",
                    part.id,
                )
            )
    for component in assembly.components:
        for link, flip in _instances(component):
            solid = mirrored(component.solid) if flip else component.solid
            clash = mirrored(component.clash_solid) if flip else component.clash_solid
            out.append(
                Placed(
                    f"{component.key} ({'right ' if flip and link == BASE else ''}{link})",
                    link,
                    solid,
                    clash,
                    component.mass,
                    component.group,
                    None,
                    component,
                    flip,
                )
            )
    return tuple(out)


def link_matrix_mm(pose: np.ndarray) -> np.ndarray:
    out = pose.copy()
    out[:3, 3] *= MM
    return out


def world_shapes(
    angles: Mapping[str, float] | None = None, clash: bool = False, links: set[str] | None = None
) -> list[tuple[Placed, cq.Shape]]:
    """Every item moved to its place in the base frame for the given joint angles."""
    poses = link_transforms(angles)
    out = []
    for item in placed_items():
        if links is not None and item.link not in links:
            continue
        shape = item.clash_solid if clash else item.solid
        out.append((item, shape.moved(b.location(link_matrix_mm(poses[item.link])))))
    return out


def compound(
    angles: Mapping[str, float] | None = None, links: set[str] | None = None, clash: bool = False
) -> cq.Compound:
    return cq.Compound.makeCompound([shape for _, shape in world_shapes(angles, clash, links)])
