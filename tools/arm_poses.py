"""The arm poses the skills hold: every step of grasp_plan and place_plan over the table targets pick and place
accept, and the worst of them per joint. tools.torque_check judges these as held poses (review AR2-9): between tool
calls an arm holds its last pose for as long as the model thinks.

The IK takes about a second per plan, so the sweep runs here, once, and writes assets/arm_poses.json. Rerun it after a
change to the arm's geometry, joint ranges, inertias or the skills' plans. tests/test_arm_poses.py replans the stored
targets and fails when a stored pose no longer matches.

Usage: uv run python -m tools.arm_poses     writes assets/arm_poses.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lowlevel.gravity import MAX_PAYLOAD_KG, ArmGravity
from spec.robot import ARM_JOINTS, DIMENSIONS

OUT = Path(__file__).resolve().parent.parent / "assets" / "arm_poses.json"
SIDE = "left"
"""The right arm mirrors it, joint for joint."""
TABLES = (0.50, 0.55, 0.60)
"""Table heights, metres: the locked grasping range."""
HALF_HEIGHTS = (0.02, 0.05)
"""Object centres above the table for unknown-height picks: 4 to 10 cm tall."""
TALL_HEIGHTS = (0.16, 0.25, 0.35, 0.45, 0.50)
"""Explicit tall-object heights swept up to MAX_HEIGHT (0.50 m) so EL05 arm_yaw and other joints are checked across
the full pick/place height envelope (CARBON-R8-4)."""
XS = tuple(round(0.14 + 0.04 * i, 2) for i in range(9))
YS = tuple(round(0.04 * i, 2) for i in range(10))
TALL_XS = (0.18, 0.22, 0.26, 0.30, 0.34, 0.38)
TALL_YS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28)
WIDTH = 0.04


def start_pose() -> dict[str, float]:
    return {j.name: j.default for j in ARM_JOINTS if j.name.startswith(f"{SIDE}_")}


def targets() -> list[tuple[float, float, float, float | None]]:
    base = DIMENSIONS.working_height
    short = [
        (x, y, round(table + half - base, 4), None)
        for table in TABLES
        for half in HALF_HEIGHTS
        for x in XS
        for y in YS
    ]
    tall = [
        (x, y, round(table + height / 2.0 - base, 4), height)
        for table in TABLES
        for height in TALL_HEIGHTS
        for x in TALL_XS
        for y in TALL_YS
    ]
    return short + tall


def plan_target(target: tuple[float, float, float] | tuple[float, float, float, float | None]) -> list[dict]:
    """Every pose pick and then place hold for an object at `target`, and whether the hand holds the object there."""
    from skills import kinematics
    from skills.robot import DROP, grasp_plan, place_plan

    x, y, z = target[:3]
    height = target[3] if len(target) == 4 else None
    point = np.array((x, y, z), dtype=float)
    grasp = grasp_plan(SIDE, point, WIDTH, start_pose(), height=height)
    if grasp is None:
        return []
    held_up = kinematics._arm_poses(SIDE, grasp[-2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    place = place_plan(SIDE, point + np.array([0.0, 0.0, DROP]), WIDTH, grasp[-1], height=height, held_up=held_up) or []
    steps = [(f"grasp {i}", i == len(grasp) - 1, pose) for i, pose in enumerate(grasp)]
    steps += [(f"place {i}", True, pose) for i, pose in enumerate(place)]
    return [
        {"target": [x, y, z], "height": height, "step": step, "held": held, "pose": pose}
        for step, held, pose in steps
    ]


def sweep(workers: int | None = None) -> list[dict]:
    with ProcessPoolExecutor(workers) as pool:
        return [record for records in pool.map(plan_target, targets(), chunksize=4) for record in records]


def worst(records: list[dict], gravity: ArmGravity | None = None) -> dict[str, dict]:
    """Per arm joint, the record whose pose loads it most, the hand carrying MAX_PAYLOAD_KG only where it holds."""
    gravity = gravity or ArmGravity()
    best: dict[str, tuple[float, dict]] = {}
    for record in records:
        load = {SIDE: MAX_PAYLOAD_KG} if record["held"] else None
        torques = gravity.torques(record["pose"], payload=load)
        for joint in ARM_JOINTS:
            if not joint.name.startswith(f"{SIDE}_"):
                continue
            value = abs(torques[joint.name])
            prev = best.get(joint.name)
            if prev is None or value > prev[0]:
                best[joint.name] = (value, record)
    return {joint: record | {"torque": round(value, 3)} for joint, (value, record) in best.items()}


def main() -> int:
    records = sweep()
    data = {
        "side": SIDE,
        "width": WIDTH,
        "payload_kg": MAX_PAYLOAD_KG,
        "targets": len(targets()),
        "reached": len({(tuple(record["target"]), record.get("height")) for record in records}),
        "poses": len(records),
        "worst": worst(records),
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(OUT, f"{data['reached']} of {data['targets']} targets reached, {data['poses']} poses")
    for joint, entry in sorted(data["worst"].items()):
        h_str = "" if entry.get("height") is None else f" h={entry['height']:.2f}"
        print(f"  {joint:<22}{entry['torque']:6.2f} N.m  {entry['step']:<8} held={entry['held']}  {entry['target']}{h_str}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
