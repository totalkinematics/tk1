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
"""Object centres above the table: pick aims at least 4 cm above what an object stands on, so 4 to 10 cm tall."""
XS = tuple(round(0.14 + 0.04 * i, 2) for i in range(9))
YS = tuple(round(0.04 * i, 2) for i in range(10))
WIDTH = 0.04


def start_pose() -> dict[str, float]:
    return {j.name: j.default for j in ARM_JOINTS if j.name.startswith(f"{SIDE}_")}


def targets() -> list[tuple[float, float, float]]:
    base = DIMENSIONS.working_height
    return [
        (x, y, round(table + half - base, 4)) for table in TABLES for half in HALF_HEIGHTS for x in XS for y in YS
    ]


def plan_target(target: tuple[float, float, float]) -> list[dict]:
    """Every pose pick and then place hold for an object at `target`, and whether the hand holds the object there."""
    from skills.robot import grasp_plan, place_plan

    point = np.array(target, dtype=float)
    grasp = grasp_plan(SIDE, point, WIDTH, start_pose())
    if grasp is None:
        return []
    place = place_plan(SIDE, point, WIDTH, grasp[-1]) or []
    steps = [(f"grasp {i}", i == len(grasp) - 1, pose) for i, pose in enumerate(grasp)]
    steps += [(f"place {i}", True, pose) for i, pose in enumerate(place)]
    return [{"target": list(target), "step": step, "held": held, "pose": pose} for step, held, pose in steps]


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
        "reached": len({tuple(record["target"]) for record in records}),
        "poses": len(records),
        "worst": worst(records),
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(OUT, f"{data['reached']} of {data['targets']} targets reached, {data['poses']} poses")
    for joint, entry in sorted(data["worst"].items()):
        print(f"  {joint:<22}{entry['torque']:6.2f} N.m  {entry['step']:<8} held={entry['held']}  {entry['target']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
