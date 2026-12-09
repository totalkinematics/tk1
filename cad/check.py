"""Executable design rules: nothing collides anywhere in the joint ranges, and every actuator hole lines up.

Usage: uv run python -m cad.check [--quick]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import cadquery as cq
import numpy as np

from cad import assembly, leg, torso, waist
from cad.lib import build as b
from spec.kinematics import BASE
from spec.robot import JOINTS, SERVO_JOINTS, Joint

CLASH_VOLUME_MM3 = 2.0
PROBE_UNDERSIZE = 0.3
"""A probe this much thinner than the screw must pass freely. More overlap than that is a misplaced hole."""
SCREW_PATH = 25.0
"""An output screw must have a clear path through the full driven output stack (up to 21.05 mm on W06+W03+W04+W07,
11.53 mm on L01, 10.93 mm on L13+L14 and A10+A01, 10.48 mm on A11+A05; filtered to driven-link parts; NEON-R13-2)."""
BODY_SCREW_PATH = 10.0
"""A body screw must pass freely through the actuator's own bracket stack (up to 7.925 mm on T01 + T03)."""
REAR_SCREW_PATH = -8.0
"""A rear screw must pass freely through the actuator's own rear bracket (up to 5.0 mm on A02)."""


@dataclass(frozen=True)
class Clash:
    pose: str
    first: str
    second: str
    volume: float


def _boxes_overlap(a: cq.BoundBox, b_: cq.BoundBox) -> bool:
    return not (
        a.xmax < b_.xmin
        or b_.xmax < a.xmin
        or a.ymax < b_.ymin
        or b_.ymax < a.ymin
        or a.zmax < b_.zmin
        or b_.zmax < a.zmin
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
            if item_a.skip_clash or item_b.skip_clash:
                continue
            if not _boxes_overlap(boxes[i], boxes[j]):
                continue
            volume = _volume(shape_a, shape_b)
            if volume > CLASH_VOLUME_MM3:
                found.append(Clash(pose_name, item_a.label, item_b.label, volume))
    return found


def module_problems(modules: dict[str, object] | None = None) -> list[str]:
    """Each lower module other than the legs: no internal overlaps, and nothing may overlap the top module at either
    its default pose (arms hanging down) or its reaching pose (Audit 2026-12-07, tk1-spec-cad-10)."""
    lower_map = assembly.lower_modules() if modules is None else modules
    poses = (("default", default_pose()), ("reach", {**default_pose(), **REACH_POSE}))
    problems = []
    for name, module in lower_map.items():
        placed_lower = assembly.place(module)
        lower_zero = assembly.world_shapes(default_pose(), clash=True, items=placed_lower)
        lower_boxes = [shape.BoundingBox() for _, shape in lower_zero]
        for i, (item_a, shape_a) in enumerate(lower_zero):
            for j in range(i + 1, len(lower_zero)):
                item_b, shape_b = lower_zero[j]
                if item_a.skip_clash or item_b.skip_clash:
                    continue
                if _boxes_overlap(lower_boxes[i], lower_boxes[j]):
                    volume = _volume(shape_a, shape_b)
                    if volume > CLASH_VOLUME_MM3:
                        problems.append(f"{name}: {item_a.label} overlaps {item_b.label} by {volume:.0f} mm3")
        for pose_name, angles in poses:
            top = assembly.world_shapes(angles, clash=True, items=assembly.place(assembly.top()))
            for item_a, shape_a in assembly.world_shapes(angles, clash=True, items=placed_lower):
                if item_a.skip_clash:
                    continue
                box_a = shape_a.BoundingBox()
                for item_b, shape_b in top:
                    if item_b.skip_clash:
                        continue
                    if _boxes_overlap(box_a, shape_b.BoundingBox()):
                        volume = _volume(shape_a, shape_b)
                        if volume > CLASH_VOLUME_MM3:
                            problems.append(
                                f"{name} ({pose_name}): {item_a.label} overlaps {item_b.label} by {volume:.0f} mm3"
                            )
    return problems


REACH_POSE = {
    "left_shoulder_pitch": -0.9,
    "left_elbow": -1.2,
    "right_shoulder_pitch": -0.9,
    "right_elbow": -1.2,
}
"""The hands reaching forward over a table, as pick does, in addition to the default pose."""


def _mirror_angle(joint: Joint, value: float) -> float:
    return value if joint.axis == (0.0, 1.0, 0.0) else -value


def default_pose() -> dict[str, float]:
    return {j.name: j.default for j in JOINTS}


def leg_sweep_pose() -> dict[str, float]:
    """Default stance with the arms lifted slightly outward, so one joint can sweep without the hand meeting the hip.

    A hand can always reach the robot's own body. The skills keep the grip point outside the torso.
    """
    pose = default_pose()
    pose |= {"left_shoulder_roll": 0.35, "right_shoulder_roll": -0.35}
    return pose


def sweep_poses(samples: int) -> list[tuple[str, dict[str, float]]]:
    """Each left joint swept alone across its range, then the hard combined poses on both sides.

    Both legs adducted together do collide. That is a property of any narrow-hipped biped, so it is not
    listed here as a design pose. The simulation's only self-contact is foot to foot, so
    tools/walk_eval.py replays the poses the policy actually uses through this clash check.
    """
    poses: list[tuple[str, dict[str, float]]] = [("zero", {}), ("default stance", default_pose())]
    for joint in (j for j in JOINTS if j.name.startswith("left_")):
        for value in np.linspace(joint.lower, joint.upper, samples):
            pose = leg_sweep_pose()
            pose[joint.name] = float(value)
            poses.append((f"{joint.name}={value:+.2f}", pose))
    for servo in (s for s in SERVO_JOINTS if s.name.startswith("neck_")):
        for value in np.linspace(servo.lower, servo.upper, samples):
            pose = default_pose()
            pose[servo.name] = float(value)
            poses.append((f"{servo.name}={value:+.2f}", pose))

    def both(**leg: float) -> dict[str, float]:
        pose = leg_sweep_pose()
        for name, value in leg.items():
            for joint in (j for j in JOINTS if j.name.endswith(name)):
                pose[joint.name] = value if joint.name.startswith("left_") else _mirror_angle(joint, value)
        return pose

    hip_yaw = next(j for j in JOINTS if j.name == "left_hip_yaw")
    hip_pitch = next(j for j in JOINTS if j.name == "left_hip_pitch")
    sr_in = next(j for j in JOINTS if j.name == "left_shoulder_roll").lower
    sp_up = next(j for j in JOINTS if j.name == "left_shoulder_pitch").lower
    poses += [
        ("deep squat", both(hip_pitch=-1.6, knee=2.1, ankle_pitch=-0.5)),
        ("legs back, knees bent", both(hip_pitch=hip_pitch.upper, knee=1.4, ankle_pitch=0.6)),
        ("both toes out", both(hip_yaw=hip_yaw.upper)),
        ("both toes in", both(hip_yaw=hip_yaw.lower)),
        ("abducted, flexed, toes out", both(hip_roll=0.44, hip_pitch=hip_pitch.lower, hip_yaw=hip_yaw.upper)),
        (
            "abducted, extended, toes in",
            both(hip_roll=0.44, hip_pitch=hip_pitch.upper, hip_yaw=hip_yaw.lower),
        ),
        ("ankle corner, toes up", both(ankle_pitch=-0.7, ankle_roll=0.35)),
        ("ankle corner, toes down", both(ankle_pitch=0.6, ankle_roll=-0.35)),
        ("ankle corner in a squat", both(ankle_pitch=-0.7, ankle_roll=-0.35, knee=2.1, hip_pitch=-1.0)),
        ("arms forward, elbows bent", both(shoulder_pitch=-1.57, elbow=-2.2, shoulder_roll=0.0)),
        ("arms up", both(shoulder_pitch=sp_up, shoulder_roll=sr_in, elbow=0.0)),
        ("arms out, yawed in", both(shoulder_roll=1.6, arm_yaw=1.57, elbow=-1.2)),
        ("arms back, yawed out", both(shoulder_pitch=1.0, shoulder_roll=0.6, arm_yaw=-1.57, elbow=-1.0)),
        (
            "reach across",
            both(shoulder_pitch=-1.2, shoulder_roll=-0.2, arm_yaw=1.57, elbow=-1.6, wrist_roll=2.6),
        ),
    ]
    for tilt in (-0.6, -0.5, 0.0, 0.5, 0.6):
        for pan in (-1.2, -0.85, 0.0, 0.85, 1.2):
            poses.append(
                (
                    f"head pan {pan:+.2f} tilt {tilt:+.1f}",
                    default_pose() | {"neck_pan": pan, "neck_tilt": tilt},
                )
            )
    for tilt in (-0.6, 0.6):
        for pan in (-1.2, 0.0, 1.2):
            poses.append(
                (
                    f"arms up, head pan {pan:+.1f} tilt {tilt:+.1f}",
                    both(shoulder_pitch=sp_up, shoulder_roll=sr_in, elbow=0.0) | {"neck_pan": pan, "neck_tilt": tilt},
                )
            )
    return poses


def _probe_circle(
    label: str,
    kind: str,
    matrix: np.ndarray,
    points: list[tuple[float, float]],
    diameter: float,
    z0: float,
    reach: float,
    parts: list,
) -> list[str]:
    axis = matrix[:3, 2]
    direction = axis if reach > 0 else -axis
    problems = []
    for index, (x, y) in enumerate(points):
        start = b.at(matrix, (x, y, z0)) + direction * 0.05
        probe = b.cylinder(start, start + direction * abs(reach), diameter - PROBE_UNDERSIZE)
        collar = b.cylinder(start, start + direction * abs(reach), diameter + 5.0)
        probe_box, collar_box = probe.BoundingBox(), collar.BoundingBox()
        held = False
        for part, shape, box in parts:
            if not _boxes_overlap(box, collar_box):
                continue
            if _boxes_overlap(box, probe_box) and _volume(shape, probe) > 0.05:
                problems.append(f"{label}: {kind} {index} is blocked by {part.label}")
            if _volume(shape, collar) > 1.0:
                held = True
        if not held:
            problems.append(f"{label}: {kind} {index} has no part around it")
    return problems


def _spun(matrix: np.ndarray, degrees: float) -> np.ndarray:
    turn = np.eye(4)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    turn[:2, :2] = [[c, -s], [s, c]]
    return matrix @ turn


def _driven_parts_for_output(
    item,
    matrix: np.ndarray,
    g,
    parts: list,
) -> list:
    """Filter candidate output parts to the driven link sitting on the actuator's output flange, so deep screw and
    through-dowel probes traverse the full driven stack (e.g. 21.05 mm wheel discs, 10.93 mm L13+L14) without ever
    colliding with unrelated links (NEON-R13-2)."""
    other_parts = [p for p in parts if p[0].link != item.link]
    axis = matrix[:3, 2]
    origin = b.at(matrix, (0.0, 0.0, g.output_height))
    band = b.cylinder(origin + axis * 0.05, origin + axis * 2.5, g.output_bolts.pcd + 12.0)
    band_box = band.BoundingBox()
    driven_links: set[str] = set()
    for part, shape, box in other_parts:
        if _boxes_overlap(box, band_box) and _volume(shape, band) > 1.0:
            driven_links.add(part.link)
    if driven_links:
        return [p for p in other_parts if p[0].link in driven_links]
    return other_parts


def _output_pin_reach(component_key: str, g) -> float:
    """Physical dowel projection above the actuator's output flange (mm) for `bolt_problems` (NEON-R13-2).

    Fixed drive pins (EL05, depth < 0) probe to their proud height; loose ISO 2338 dowels probe to
    `dowel.length - pins.depth` from the joint's live fastener spec (12.4 mm through L13+L14, 22.4 mm through
    W06+W03+W04+W07, and 6.4 mm stopping cleanly inside capped 7.30 mm A11 before solid A05). Undowelled outputs
    (such as A01+A10 shoulder pitch) fall back to 4.0 mm inside the adapter.
    """
    pins = g.output_pins
    if pins.depth < 0:
        return -pins.depth
    tokens = [t for t in component_key.split()[1:] if t not in ("left", "right")]
    joint_phrase = " ".join(tokens).lower()
    if joint_phrase:
        matches = [
            f.spec.length
            for f in assembly.everything().fasteners
            if not f.loose
            and isinstance(f.spec, b.FastenerSpec)
            and f.spec.kind == "dowel"
            and f.spec.diameter == pins.diameter
            and joint_phrase in f.use.lower()
        ]
        if matches:
            return float(max(matches)) - pins.depth
    return 4.0


def bolt_problems(items: tuple | None = None) -> list[str]:
    """Every actuator screw and dowel must pass through a hole in whatever part surrounds it.

    The output flange turns, so its pattern is tried at the modelled angle and at the angle that maps it
    onto its own mirror image. A mirrored right-side bracket meets the flange at that second angle.
    """
    placed = assembly.world_shapes({}, clash=False, items=items)
    parts = [(item, shape, shape.BoundingBox()) for item, shape in placed if item.part_id is not None]
    problems = []
    for item, _ in placed:
        component = item.component
        if component is None or component.actuator is None or component.frame is None or item.flipped:
            continue
        matrix = assembly.link_matrix_mm(assembly.link_transforms({})[item.link]) @ component.frame
        g = component.actuator.geometry
        # Housing bolts fasten strictly to parts on the actuator's own link; filtering to `item.link` lets the probe
        # traverse thick stacked brackets (such as T01 + T03 = 7.925 mm) without crossing into the child link's output.
        housing_parts = [p for p in parts if p[0].link == item.link]
        if component.rear_mounted:
            assert g.rear_bolts is not None
            problems += _probe_circle(
                item.label,
                "rear screw",
                matrix,
                list(g.rear_bolts.points()),
                b.thread_diameter(g.rear_bolts.thread),
                -g.body_length,
                REAR_SCREW_PATH,
                housing_parts,
            )
        else:
            problems += _probe_circle(
                item.label,
                "body screw",
                matrix,
                list(g.body_bolts.points()),
                b.thread_diameter(g.body_bolts.thread),
                0.0,
                BODY_SCREW_PATH,
                housing_parts,
            )
        output_parts = _driven_parts_for_output(item, matrix, g, parts)
        best: list[str] | None = None
        pitch = 360.0 / g.output_bolts.count
        mirror_spins = [-2.0 * g.output_bolts.first_angle + pitch * k for k in range(g.output_bolts.count)]
        # Unflipped left-side actuators mate unmirrored left brackets at spin=0.0 only; an explicit right-side
        # unflipped actuator (RS02 right hip yaw, RS02 shoulder pitch right) can turn its output rotor to align with
        # its mirrored right bracket (check spin=0.0 first, then the mirror spins).
        spins = (0.0, *mirror_spins) if "right" in component.key.split() else (0.0,)
        for spin in spins:
            turned = _spun(matrix, spin)
            found = _probe_circle(
                item.label,
                "output screw",
                turned,
                list(g.output_bolts.points()),
                b.thread_diameter(g.output_bolts.thread),
                g.output_height,
                SCREW_PATH,
                output_parts,
            )
            if g.output_pins is not None:
                reach = _output_pin_reach(component.key, g)
                found += _probe_circle(
                    item.label,
                    "output pin",
                    turned,
                    list(g.output_pins.points()),
                    g.output_pins.diameter,
                    g.output_height,
                    reach,
                    output_parts,
                )
            if best is None or len(found) < len(best):
                best = found
            if not best:
                break
        problems += best or []
    return problems


def zero_pin_problems() -> list[str]:
    """With every joint at zero, each zero pin must slide through two parts."""
    placed = assembly.world_shapes({}, clash=False)
    parts = [(item, shape, shape.BoundingBox()) for item, shape in placed if item.part_id is not None]
    poses = assembly.link_transforms({})
    problems = []
    for joint, link, start, end in leg.ZERO_PINS:
        pose = assembly.link_matrix_mm(poses[f"left_{link}"])
        a, c = b.at(pose, start), b.at(pose, end)
        probe = b.cylinder(a, c, leg.ZERO_PIN - PROBE_UNDERSIZE)
        collar = b.cylinder(a, c, leg.ZERO_PIN + 5.0)
        probe_box, collar_box = probe.BoundingBox(), collar.BoundingBox()
        holders = set()
        for part, shape, box in parts:
            if not _boxes_overlap(box, collar_box):
                continue
            if _boxes_overlap(box, probe_box) and _volume(shape, probe) > 0.05:
                problems.append(f"zero pin {joint}: blocked by {part.label}")
            if _volume(shape, collar) > 1.0:
                holders.add(part.label)
        if len(holders) < 2:
            problems.append(f"zero pin {joint}: passes through {len(holders)} part(s), needs 2")
    return problems


WAIST_GAP = 0.5
"""Least gap, mm, from a waist clinch nut or tab screw tip under P02 to anything on the legs."""


def waist_poses(yaw: str, samples: int) -> list[dict[str, float]]:
    """Hip yaw alone over its range, then its ends and zero with hip roll and pitch at their corners: a rolled or pitched
    hip moves the links below L01, which a yaw-only sweep never shows (Neon review 2026-12-02, M14)."""
    limits = {j.name: (j.lower, j.upper) for j in JOINTS}
    side = yaw.removesuffix("hip_yaw")
    low, high = limits[yaw]
    poses = [{yaw: float(angle)} for angle in np.linspace(low, high, samples)]
    roll, pitch = f"{side}hip_roll", f"{side}hip_pitch"
    poses += [
        {yaw: y, roll: r, pitch: p} for y in (low, 0.0, high) for r in limits[roll] for p in limits[pitch]
    ]
    return poses


def waist_problems(samples: int = 11) -> list[str]:
    """The clinch nuts and tab screw tips under P02 are fasteners, not solids, so the clash sweep never sees them. Sweep
    each hip yaw over its range, and at its corners with hip roll and pitch, against them (review 2026-12-01, TKM-2;
    check 2026-12-02, CRS-6; Neon review 2026-12-02, M14). Each nut is taken as wide as twice its least edge distance,
    which no S-M4-0 body exceeds, and each tip as long as the tolerances let it reach (leg.WAIST_TIP_SPREAD)."""
    plate = next(p for p in assembly.robot().parts if p.id == "P02")
    bottom = plate.solid.BoundingBox().zmin
    tip = leg.WAIST_TIP + leg.WAIST_TIP_SPREAD
    under = [
        b.cylinder((x, y, bottom), (x, y, bottom - waist.NUT_BELOW_MAX), 2 * waist.NUT_EDGE)
        for x, y in waist.SCREWS
    ]
    under += [b.cylinder((x, y, bottom), (x, y, bottom - tip), 4.0) for x, y in waist.SCREWS]
    under_boxes = [(solid, solid.BoundingBox()) for solid in under]
    items = tuple(item for item in assembly.placed_items() if item.link != BASE)
    problems = []
    for joint in (j for j in JOINTS if j.name.endswith("hip_yaw")):
        worst = None
        for pose in waist_poses(joint.name, samples):
            for item, shape in assembly.world_shapes(pose, clash=True, items=items):
                box = shape.BoundingBox()
                if box.zmax < bottom - tip - 2.0 or box.zmin > bottom + WAIST_GAP + 1.0:
                    continue
                near = [
                    solid
                    for solid, ubox in under_boxes
                    if not (
                        box.xmax + WAIST_GAP + 1.0 < ubox.xmin
                        or ubox.xmax + WAIST_GAP + 1.0 < box.xmin
                        or box.ymax + WAIST_GAP + 1.0 < ubox.ymin
                        or ubox.ymax + WAIST_GAP + 1.0 < box.ymin
                        or box.zmax + WAIST_GAP + 1.0 < ubox.zmin
                        or ubox.zmax + WAIST_GAP + 1.0 < box.zmin
                    )
                ]
                if not near:
                    continue
                gap = min(solid.distance(shape) for solid in near)
                if gap <= WAIST_GAP and (worst is None or gap < worst[0]):
                    worst = (gap, item.label, pose)
        if worst:
            gap, label, pose = worst
            at = ", ".join(f"{name} {angle:+.2f}" for name, angle in pose.items())
            problems.append(f"{label} at {at} rad comes {gap:.2f} mm from a waist nut or tab screw tip")
    return problems


EYE_NUT_GAP = 1.0
"""Least gap, mm, from the YZ-aligned DIN 582 M8 eye nuts on T02 to any head or neck solid across neck sweeps."""


def hoist_eye_problems(samples: int = 9) -> list[str]:
    """The two DIN 582 M8 eye nuts on T02 are fasteners, not solids, so the clash sweep never sees them. Sweep
    neck_pan and neck_tilt across their full ranges against both YZ-aligned eye nuts (Audit 2026-12-07, CARBON-1)."""
    eye_x, eye_y = torso.LIFT_HOLE
    z0 = torso.TOP_Z + torso.TOP_SHEET
    ring_z = z0 + 18.0
    eyes = []
    for side in (1.0, -1.0):
        collar = b.cylinder((eye_x, side * eye_y, z0), (eye_x, side * eye_y, z0 + 10.0), 20.0)
        ring = b.cylinder((eye_x - 4.0, side * eye_y, ring_z), (eye_x + 4.0, side * eye_y, ring_z), 36.0).cut(
            b.cylinder((eye_x - 5.0, side * eye_y, ring_z), (eye_x + 5.0, side * eye_y, ring_z), 20.0)
        )
        eyes.append(collar.fuse(ring))
    eye_compound = cq.Compound.makeCompound(eyes)
    eye_boxes = [e.BoundingBox() for e in eyes]
    pan_j = next(s for s in SERVO_JOINTS if s.name == "neck_pan")
    tilt_j = next(s for s in SERVO_JOINTS if s.name == "neck_tilt")
    items = tuple(i for i in assembly.placed_items() if i.link in ("head", "neck"))
    worst = None
    for pan in np.linspace(pan_j.lower, pan_j.upper, samples):
        for tilt in np.linspace(tilt_j.lower, tilt_j.upper, max(5, samples // 2 + 1)):
            pose = {"neck_pan": float(pan), "neck_tilt": float(tilt)}
            for item, shape in assembly.world_shapes(pose, clash=True, items=items):
                sb = shape.BoundingBox()
                if not any(
                    not (
                        sb.xmax + EYE_NUT_GAP + 1.0 < eb.xmin
                        or eb.xmax + EYE_NUT_GAP + 1.0 < sb.xmin
                        or sb.ymax + EYE_NUT_GAP + 1.0 < eb.ymin
                        or eb.ymax + EYE_NUT_GAP + 1.0 < sb.ymin
                        or sb.zmax + EYE_NUT_GAP + 1.0 < eb.zmin
                        or eb.zmax + EYE_NUT_GAP + 1.0 < sb.zmin
                    )
                    for eb in eye_boxes
                ):
                    continue
                gap = eye_compound.distance(shape)
                if gap <= EYE_NUT_GAP and (worst is None or gap < worst[0]):
                    worst = (gap, item.label, pan, tilt)
    if worst:
        gap, label, pan, tilt = worst
        return [f"{label} at neck_pan {pan:+.2f}, neck_tilt {tilt:+.2f} rad comes {gap:.2f} mm from a DIN 582 eye nut"]
    return []


def run(samples: int) -> int:
    found: dict[tuple[str, str], list[Clash]] = {}
    for clash in clashes({}, "zero", across_links_only=False):
        found.setdefault((clash.first, clash.second), []).append(clash)
    poses = sweep_poses(samples)
    for name, pose in poses:
        for clash in clashes(pose, name, across_links_only=True):
            found.setdefault((clash.first, clash.second), []).append(clash)
    for (first, second), hits in sorted(found.items()):
        worst = max(hits, key=lambda c: c.volume)
        print(f"CLASH {first} x {second}: {worst.volume:.0f} mm3 at '{worst.pose}', in {len(hits)} pose(s)")
    bolts = bolt_problems() + zero_pin_problems()
    for module in assembly.lower_modules().values():
        bolts += bolt_problems(assembly.place(module))
    for problem in bolts:
        print(f"BOLT  {problem}")
    waist_gaps = waist_problems()
    for problem in waist_gaps:
        print(f"WAIST {problem}")
    eye_gaps = hoist_eye_problems()
    for problem in eye_gaps:
        print(f"EYE   {problem}")
    modules = module_problems()
    for problem in modules:
        print(f"MODULE {problem}")
    failures = len(found) + len(bolts) + len(waist_gaps) + len(eye_gaps) + len(modules)
    print(f"{len(poses)} poses checked, {failures} problem(s)")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="three samples per joint instead of seven")
    return run(3 if parser.parse_args().quick else 7)


if __name__ == "__main__":
    sys.exit(main())
