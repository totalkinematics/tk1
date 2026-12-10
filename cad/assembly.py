"""Place every item of the robot in space from the spec's kinematics, for renders, clash checks and mass."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache

import cadquery as cq
import numpy as np

from cad import arm, bench, c3, head, leg, stand, torso, wheels
from cad.lib import build as b
from cad.lib.fastener_mass import unit_mass
from cad.lib.part import Assembly, Component, Fastener, Part, mirrored
from spec.kinematics import BASE, link_transforms
from spec.robot import LEG_JOINTS, STRUCTURE_RESERVE_KG
from tools.bom import part_order

MM = 1000.0
SIDES = ("left", "right")


ORDER = {bench: 1, stand: 1, torso: 2, arm: 2, head: 2, wheels: 3, leg: 4}
"""Which order (docs/build.md section 2) buys a module's fasteners, where their use names no part."""


def fastener_order(use: str, module_order: int) -> int:
    """The order that buys a fastener: the latest order among the parts its use names, by the same `part_order` the
    BOM buys the parts with, so a screw never arrives an order before or after the part it holds (R3-BP-10). A use that
    names no part goes with its module."""
    named = [part_order(part_id) for part_id in re.findall(r"\b[A-Z]\d\d\b", use)]
    return max(named, default=module_order)


def _ordered(built: Assembly, module: object) -> Assembly:
    built.fasteners = [replace(f, order=f.order or fastener_order(f.use, ORDER[module])) for f in built.fasteners]
    return built


@lru_cache(maxsize=1)
def _robot(cfg: c3.C3Locate) -> Assembly:
    out = Assembly()
    out.extend(
        _ordered(
            leg.build(
                locate_hip_yaw=cfg.locate_hip_yaw,
                locate_hip_roll=cfg.locate_hip_roll,
                locate_hip_pitch=cfg.locate_hip_pitch,
                locate_knee=cfg.locate_knee,
                locate_ankle_pitch=cfg.locate_ankle_pitch,
                locate_rs00=cfg.locate_rs00,
            ),
            leg,
        )
    )
    for section in (torso, arm, head):
        out.extend(_ordered(section.build(), section))
    return out


def robot() -> Assembly:
    return _robot(c3.CONFIG)


robot.cache_clear = _robot.cache_clear  # type: ignore[attr-defined]
robot.cache_info = _robot.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def fixtures() -> Assembly:
    """Bench and assembly aids. They are made and listed with the robot's parts but are not on the robot."""
    return _ordered(bench.build(), bench)


def top() -> Assembly:
    """The top module: torso, arms, head, power and computer. The pelvis plate and hip yaw actuators belong to the legs."""
    out = Assembly()
    for section in (torso, arm, head):
        out.extend(section.build())
    legs = [joint.name.replace("_", " ") for joint in LEG_JOINTS]
    out.fasteners = [f for f in out.fasteners if f.loose or fastener_part(f, out.parts).id != "P02"]
    out.parts = [part for part in out.parts if part.id != "P02"]
    out.components = [c for c in out.components if not any(name in c.key for name in legs)]
    return out


@lru_cache(maxsize=1)
def _lower_modules(cfg: c3.C3Locate) -> dict[str, Assembly]:
    """Lower modules other than the legs, each built in the base frame so it meets the top module at the waist."""
    return {
        "stand": _ordered(stand.build(), stand),
        "wheels": _ordered(wheels.build(locate_rs00=cfg.locate_rs00), wheels),
    }


def lower_modules() -> dict[str, Assembly]:
    """Lower modules other than the legs, each built in the base frame so it meets the top module at the waist."""
    return _lower_modules(c3.CONFIG)


lower_modules.cache_clear = _lower_modules.cache_clear  # type: ignore[attr-defined]
lower_modules.cache_info = _lower_modules.cache_info  # type: ignore[attr-defined]


def everything() -> Assembly:
    out = Assembly()
    out.extend(robot())
    out.extend(fixtures())
    for module in lower_modules().values():
        out.extend(module)
    return out


@dataclass(frozen=True)
class Placed:
    """One physical item on the robot: which link carries it, its solid in that link's frame, and its mass."""

    label: str
    link: str
    solid: cq.Shape
    clash_solid: cq.Shape
    inertia_solid: cq.Shape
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


def place(assembly: Assembly) -> tuple[Placed, ...]:
    out: list[Placed] = []
    for part in assembly.parts:
        if part.count != 1:
            raise ValueError(
                f"{part.id} ({part.name}) has count={part.count}: assembly.place() only places single-instance parts "
                "(use separate Part instances on the robot, or keep count > 1 on unplaced bench fixtures only)"
            )
        for link, flip in _instances(part):
            solid = mirrored(part.solid) if flip else part.solid
            out.append(
                Placed(
                    f"{part.id} {part.name} ({'right ' if flip and link == BASE else ''}{link})",
                    link,
                    solid,
                    solid,
                    solid,
                    part.mass + STRUCTURE_RESERVE_KG.get(part.id, 0.0),
                    "structure",
                    part.id,
                )
            )
    for component in assembly.components:
        for link, flip in _instances(component):
            solid = mirrored(component.solid) if flip else component.solid
            clash = mirrored(component.clash_solid) if flip else component.clash_solid
            inertia = mirrored(component.inertia_solid) if flip else component.inertia_solid
            out.append(
                Placed(
                    f"{component.key} ({'right ' if flip and link == BASE else ''}{link})",
                    link,
                    solid,
                    clash,
                    inertia,
                    component.mass,
                    component.group,
                    None,
                    component,
                    flip,
                )
            )
    return tuple(out)


@lru_cache(maxsize=1)
def placed_items() -> tuple[Placed, ...]:
    return place(robot())


PART_ID = re.compile(r"\b[A-Z]\d\d\b")


def fastener_part(fastener: Fastener, parts: list[Part]) -> Part:
    """The part a fastener rides on: the one it names in `on`, or the first part ID in its `use`."""
    known = {part.id: part for part in parts}
    names = [fastener.on] if fastener.on else PART_ID.findall(fastener.use)
    for name in names:
        if name in known:
            return known[name]
    raise ValueError(
        f"fastener {fastener.spec!r} ({fastener.use!r}) names no part of its assembly: give it `on=<part ID>`"
    )


@dataclass(frozen=True)
class FastenerMass:
    """The fasteners of one use on one link, as a point mass at the centre of the part they ride on (R3-ST-10)."""

    label: str
    link: str
    point: tuple[float, float, float]
    """mm, in the link frame."""
    mass: float
    """kg, every copy at this point."""


def fastener_masses(assembly: Assembly) -> tuple[FastenerMass, ...]:
    """Every fastener that stays on the robot. They are in no clash check: only the mass roll-up and the link
    inertias read them."""
    out = []
    for fastener in assembly.fasteners:
        if fastener.loose:
            continue
        part = fastener_part(fastener, assembly.parts)
        total = unit_mass(fastener.spec) * fastener.count * (2 if fastener.sided else 1)
        centre = part.solid.Center()
        instances = _instances(part)
        for link, flip in instances:
            point = (centre.x, -centre.y if flip else centre.y, centre.z)
            out.append(FastenerMass(f"{fastener.spec}: {fastener.use}", link, point, total / len(instances)))
    return tuple(out)


@lru_cache(maxsize=1)
def robot_fasteners() -> tuple[FastenerMass, ...]:
    return fastener_masses(robot())


def link_matrix_mm(pose: np.ndarray) -> np.ndarray:
    out = pose.copy()
    out[:3, 3] *= MM
    return out


def world_shapes(
    angles: Mapping[str, float] | None = None,
    clash: bool = False,
    links: set[str] | None = None,
    items: tuple[Placed, ...] | None = None,
) -> list[tuple[Placed, cq.Shape]]:
    """Every item moved to its place in the base frame for the given joint angles."""
    poses = link_transforms(angles)
    out = []
    for item in placed_items() if items is None else items:
        if links is not None and item.link not in links:
            continue
        shape = item.clash_solid if clash else item.solid
        out.append((item, shape.moved(b.location(link_matrix_mm(poses[item.link])))))
    return out


def compound(
    angles: Mapping[str, float] | None = None, links: set[str] | None = None, clash: bool = False
) -> cq.Compound:
    return cq.Compound.makeCompound([shape for _, shape in world_shapes(angles, clash, links)])
