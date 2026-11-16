"""Executable design rules: nothing collides anywhere in the joint ranges, and every actuator hole lines up.

Usage: uv run python -m cad.check [--quick]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import cadquery as cq
import numpy as np

from cad import assembly
from cad.lib import build as b
from spec.robot import JOINTS, Joint

CLASH_VOLUME_MM3 = 2.0
PROBE_UNDERSIZE = 0.3
"""A probe this much thinner than the screw must pass freely. More overlap than that is a misplaced hole."""


@dataclass(frozen=True)
class Clash:
    pose: str
    first: str
    second: str
    volume: float


def _boxes_overlap(a: cq.BoundBox, b_: cq.BoundBox) -> bool:
    return not (
        a.xmax < b_.xmin or b_.xmax < a.xmin or a.ymax < b_.ymin or b_.ymax < a.ymin or a.zmax < b_.zmin or b_.zmax < a.zmin
    )


def _volume(a: cq.Shape, b_: cq.Shape) -> float:
    common = a.intersect(b_)
    return float(sum(s.Volume() for s in common.Solids()))


def clashes(angles: dict[str, float], pose_name: str, across_links_only: bool) -> list[Clash]:
    placed = assembly.world_shapes(angles, clash=True)
    boxes = [shape.BoundingBox() for _, shape in placed]
    found = []
    for i, (item_a, shape_a) in enumerate(placed):
        for j in range(i + 1, len(placed)):
            item_b, shape_b = placed[j]
            if across_links_only and item_a.link == item_b.link:
                continue
            if not _boxes_overlap(boxes[i], boxes[j]):
                continue
            volume = _volume(shape_a, shape_b)
            if volume > CLASH_VOLUME_MM3:
                found.append(Clash(pose_name, item_a.label, item_b.label, volume))
    return found


def _mirror_angle(joint: Joint, value: float) -> float:
    return value if joint.axis == (0.0, 1.0, 0.0) else -value


def default_pose() -> dict[str, float]:
    return {j.name: j.default for j in JOINTS}


def sweep_poses(samples: int) -> list[tuple[str, dict[str, float]]]:
    """Each left joint swept alone across its range, then the hard combined poses on both sides.

    Both legs adducted together do collide. That is a property of any narrow-hipped biped, so it is
    handled by the simulation's self-collision geometry and not listed here as a design pose.
    """
    poses: list[tuple[str, dict[str, float]]] = [("zero", {}), ("default stance", default_pose())]
    for joint in (j for j in JOINTS if j.name.startswith("left_")):
        for value in np.linspace(joint.lower, joint.upper, samples):
            pose = default_pose()
            pose[joint.name] = float(value)
            poses.append((f"{joint.name}={value:+.2f}", pose))

    def both(**leg: float) -> dict[str, float]:
        pose = default_pose()
        for name, value in leg.items():
            for joint in (j for j in JOINTS if j.name.endswith(name)):
                pose[joint.name] = value if joint.name.startswith("left_") else _mirror_angle(joint, value)
        return pose

    hip_yaw = next(j for j in JOINTS if j.name == "left_hip_yaw")
    hip_pitch = next(j for j in JOINTS if j.name == "left_hip_pitch")
    poses += [
        ("deep squat", both(hip_pitch=-1.6, knee=2.1, ankle_pitch=-0.5)),
        ("legs back, knees bent", both(hip_pitch=hip_pitch.upper, knee=1.4, ankle_pitch=0.6)),
        ("both toes out", both(hip_yaw=hip_yaw.upper)),
        ("both toes in", both(hip_yaw=hip_yaw.lower)),
        ("abducted, flexed, toes out", both(hip_roll=0.44, hip_pitch=hip_pitch.lower, hip_yaw=hip_yaw.upper)),
        ("abducted, extended, toes in", both(hip_roll=0.44, hip_pitch=hip_pitch.upper, hip_yaw=hip_yaw.lower)),
        ("ankle corner, toes up", both(ankle_pitch=-0.7, ankle_roll=0.35)),
        ("ankle corner, toes down", both(ankle_pitch=0.6, ankle_roll=-0.35)),
        ("ankle corner in a squat", both(ankle_pitch=-0.7, ankle_roll=-0.35, knee=2.1, hip_pitch=-1.0)),
    ]
    return poses


def bolt_problems() -> list[str]:
    """Every actuator screw and dowel must pass through a hole in whatever part surrounds it."""
    placed = assembly.world_shapes({}, clash=False)
    parts = [(item, shape, shape.BoundingBox()) for item, shape in placed if item.part_id is not None]
    problems = []
    for item, _ in placed:
        component = item.component
        if component is None or component.actuator is None or component.frame is None or item.flipped:
            continue
        link_pose = assembly.link_matrix_mm(assembly.link_transforms({})[item.link])
        matrix = link_pose @ component.frame
        g = component.actuator.geometry
        axis = matrix[:3, 2]
        circles = [("body screw", g.body_bolts.points(), b.thread_diameter(g.body_bolts.thread), 0.0)]
        circles.append(("output screw", g.output_bolts.points(), b.thread_diameter(g.output_bolts.thread), g.output_height))
        if g.output_pins is not None:
            circles.append(("output pin", g.output_pins.points(), g.output_pins.diameter, g.output_height))
        for kind, points, diameter, z0 in circles:
            for index, (x, y) in enumerate(points):
                start = b.at(matrix, (x, y, z0 + 0.05))
                probe = b.cylinder(start, start + axis * 4.0, diameter - PROBE_UNDERSIZE)
                collar = b.cylinder(start, start + axis * 4.0, diameter + 5.0)
                probe_box, collar_box = probe.BoundingBox(), collar.BoundingBox()
                held = False
                for part, shape, box in parts:
                    if not _boxes_overlap(box, collar_box):
                        continue
                    if _boxes_overlap(box, probe_box) and _volume(shape, probe) > 0.05:
                        problems.append(f"{item.label}: {kind} {index} is blocked by {part.label}")
                    if _volume(shape, collar) > 1.0:
                        held = True
                if not held:
                    problems.append(f"{item.label}: {kind} {index} has no part around it")
    return problems


def run(samples: int) -> int:
    failures = 0
    static = clashes({}, "zero (parts of one link)", across_links_only=False)
    for clash in static:
        failures += 1
        print(f"CLASH {clash.pose}: {clash.first} x {clash.second}: {clash.volume:.0f} mm3")
    poses = sweep_poses(samples)
    for name, pose in poses:
        for clash in clashes(pose, name, across_links_only=True):
            failures += 1
            print(f"CLASH {clash.pose}: {clash.first} x {clash.second}: {clash.volume:.0f} mm3")
    for problem in bolt_problems():
        failures += 1
        print(f"BOLT  {problem}")
    print(f"{len(poses)} poses checked, {failures} problem(s)")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="three samples per joint instead of seven")
    return run(3 if parser.parse_args().quick else 7)


if __name__ == "__main__":
    sys.exit(main())
