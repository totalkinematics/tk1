"""Static torque gate: does every actuator hold the poses the robot must hold?

Three kinds of pose, three limits. A pose held indefinitely must stay under the standstill-continuous
torque divided by 1.3, because a standing robot loads one motor phase. A pose held for part of a gait
cycle is judged on its RMS torque: under the vendor rated torque divided by 1.3 (the plan's gate) and
under the standstill-continuous torque. A transient pose must stay under the joint's torque limit divided by 1.2:
the actuator's peak in a leg, the lower limit the spec sets in an arm.

It also prints the standing case, each leg joint's torque in the stand hold's own pose with the range C9 accepts.

Usage: uv run python -m tools.torque_check [--estimate]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from sim.estimate import estimated_bodies
from sim.model import INERTIALS_JSON, build_mjcf, load_inertials
from spec.robot import DIMENSIONS, JOINT_BY_NAME, JOINTS, LEG_JOINTS
from tools.arm_poses import OUT as ARM_POSES

SUSTAINED_MARGIN = 1.3
TRANSIENT_MARGIN = 1.2


@dataclass(frozen=True)
class Scenario:
    name: str
    duty: float | None
    """1.0 is held indefinitely, a fraction is the share of a gait cycle, None is a transient."""
    angles: dict[str, float]
    stance: tuple[str, ...]
    balance_on: str | None = None
    """Lean the body over this foot until the centre of mass is above it."""
    payload_kg: float = 0.0


def _carry() -> dict[str, float]:
    from skills.robot import carry_pose

    return carry_pose("left", 0.0)


def _carry_tall() -> dict[str, float]:
    import math

    from skills.robot import MAX_HEIGHT, MAX_WIDTH, _carry_pose_for_held

    pose = _carry_pose_for_held("left", math.pi / 2.0, MAX_WIDTH, MAX_HEIGHT)
    assert pose is not None
    return pose


def _crouch(knee: float) -> dict[str, float]:
    pose = {}
    for side in ("left", "right"):
        pose |= {f"{side}_hip_pitch": -knee / 2, f"{side}_knee": knee, f"{side}_ankle_pitch": -knee / 2}
    return pose


def _arm(pitch: float, roll: float, elbow: float) -> dict[str, float]:
    return {"left_shoulder_pitch": pitch, "left_shoulder_roll": roll, "left_elbow": elbow}


def held_arm_scenarios(path: Path = ARM_POSES) -> tuple[Scenario, ...]:
    """The worst pose per arm joint that grasp_plan and place_plan hold (tools.arm_poses), judged as held: between
    tool calls the arm holds its last pose for as long as the model thinks (review AR2-9). The hand carries the
    payload only in the poses where it holds the object."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: uv run python -m tools.arm_poses")
    data = json.loads(path.read_text())
    out, seen = [], set()
    for joint, entry in sorted(data["worst"].items()):
        key = tuple(sorted(entry["pose"].items()))
        if key in seen:
            continue
        seen.add(key)
        x, y, z = entry["target"]
        out.append(
            Scenario(
                f"skill hold, worst {joint.removeprefix('left_')}: {entry['step']} at ({x:.2f}, {y:.2f}, {z:.2f})",
                1.0,
                _crouch(0.4) | entry["pose"],
                ("left", "right"),
                payload_kg=data["payload_kg"] if entry["held"] else 0.0,
            )
        )
    return tuple(out)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("stand, knees at 0.4 rad", 1.0, _crouch(0.4), ("left", "right")),
    Scenario("walk, single support, knee 0.4", 0.5, _crouch(0.4), ("left",), balance_on="left"),
    Scenario("walk, single support, knee 0.6", 0.5, _crouch(0.6), ("left",), balance_on="left"),
    # The hand carries the object folded to the body (skills.robot.carry_pose), as walk_to puts it, and the walk stands
    # on each leg in turn: on the far leg the object's weight adds to the hip roll's moment (Neon re-check 2026-12-02,
    # tk1-hardware-3 R3-1: only the near leg was asked, where it lightens it)
    *(
        Scenario(
            f"walk, single support on the {stance} leg, knee 0.4, 0.5 kg carried in the left hand",
            0.5,
            _crouch(0.4) | _carry(),
            (stance,),
            balance_on=stance,
            payload_kg=0.5,
        )
        for stance in ("left", "right")
    ),
    *(
        Scenario(
            f"walk, single support on the {stance} leg, knee 0.4, 0.5 kg tall (0.50 m) carried in the left hand",
            0.5,
            _crouch(0.4) | _carry_tall(),
            (stance,),
            balance_on=stance,
            payload_kg=0.5,
        )
        for stance in ("left", "right")
    ),
    Scenario("deep single-leg bend, knee 1.2", None, _crouch(1.2), ("left",), balance_on="left"),
    Scenario("squat, knees at 1.6 rad", None, _crouch(1.6), ("left", "right")),
    *held_arm_scenarios(),
    Scenario(
        "full reach forward with 0.5 kg",
        None,
        _crouch(0.4) | _arm(-1.57, 0.0, 0.0),
        ("left", "right"),
        payload_kg=0.5,
    ),
)
"""No skill holds the full reach; it stays as the one arm transient."""
STANDING = Scenario(
    "standing in the stand hold's pose", 1.0, {j.name: j.default for j in JOINTS}, ("left", "right")
)
"""The one pose C9 can command on the floor: every joint at its default, both feet down, nothing in the hands. The
`held` column is the worst of this and every arm hold, so it is no figure to compare a standing robot with."""
STANDING_BAND = (1.0, 0.25)
"""C9 passes a leg joint whose torque in `status` is within the larger of this many N·m and this share of the standing
case. The case is a rigid model with the weight shared evenly; the real stand hold sags a little into its position
gains and reads the knee about 10% higher in simulation (4.40 against 4.01 N·m)."""


PAYLOAD_HAND = "left_hand"
"""Every scenario that poses an arm poses the left one, so the payload rides in that hand alone. Adding it to both
hands, as this did until the Neon review of 2026-12-02 (M14), loaded the robot with 1 kg where 0.5 kg was meant."""


def _bodies(use_estimate: bool, payload_kg: float):
    from dataclasses import replace

    bodies = estimated_bodies(0.0) if use_estimate or not INERTIALS_JSON.exists() else load_inertials()
    if payload_kg:
        hand = bodies[PAYLOAD_HAND]
        grip = (0.0, 0.0, -(DIMENSIONS.elbow_to_grip - DIMENSIONS.elbow_to_wrist))
        total = hand.mass + payload_kg
        com = tuple((hand.mass * c + payload_kg * g) / total for c, g in zip(hand.com, grip, strict=True))
        bodies[PAYLOAD_HAND] = replace(hand, mass=total, com=com)
    return bodies


def cop_problem(model: mujoco.MjModel, foot: str, wrench: np.ndarray) -> str | None:
    """Where the stance sole's reaction puts the centre of pressure, if off the foot. The wrench acts at the sole site,
    in world axes; the site sits on the foot's centre line, `pos[0]` ahead of the ankle axis, and the foot reaches
    `foot_heel` behind that axis and `foot_toe` ahead of it. Until the Neon review of 2026-12-02 (M14) the offset was a
    typed 25 mm and the side-to-side position went unchecked."""
    if not wrench[2] > 0.0:  # the floor can only push (re-check tk1-hardware-3 R3-5)
        return f"the {foot} sole would have to pull on the floor ({wrench[2]:.1f} N): the pose tips"
    sole_x = float(model.site(f"{foot}_sole").pos[0])
    cop_x = -wrench[4] / wrench[2]
    cop_y = wrench[3] / wrench[2]
    if not -DIMENSIONS.foot_heel - sole_x <= cop_x <= DIMENSIONS.foot_toe - sole_x:
        return f"the {foot} centre of pressure is {cop_x * 1000:.0f} mm fore or aft of the sole centre, off the foot"
    if abs(cop_y) > DIMENSIONS.foot_width / 2:
        return f"the {foot} centre of pressure is {cop_y * 1000:.0f} mm to the side of the sole centre, off the foot"
    return None


def _set_pose(model: mujoco.MjModel, data: mujoco.MjData, angles: dict[str, float]) -> None:
    mujoco.mj_resetData(model, data)
    for name, value in angles.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)


def _com_offset(model: mujoco.MjModel, data: mujoco.MjData, foot: str) -> float:
    sole = data.site(f"{foot}_sole").xpos
    return float(data.subtree_com[model.body("base").id][1] - sole[1])


def _balance(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario) -> dict[str, float]:
    """Roll about the stance ankle and hip until the centre of mass sits over the stance foot."""
    foot = scenario.balance_on
    assert foot is not None
    sign = 1.0 if foot == "left" else -1.0
    low, high = 0.0, 0.6
    angles = dict(scenario.angles)
    for _ in range(40):
        lean = (low + high) / 2
        angles[f"{foot}_ankle_roll"] = sign * lean
        angles[f"{foot}_hip_roll"] = -sign * lean
        _set_pose(model, data, angles)
        if _com_offset(model, data, foot) * sign < 0:
            low = lean
        else:
            high = lean
    return angles


def static_torques(
    model: mujoco.MjModel, data: mujoco.MjData, stance: tuple[str, ...]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Joint torques that hold the current pose, with the stance soles carrying the weight."""
    gravity = data.qfrc_bias.copy()
    jacobians = []
    for foot in stance:
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, model.site(f"{foot}_sole").id)
        jacobians.append(np.vstack([jacp, jacr]))
    stacked = np.vstack(jacobians)
    wrench, *_ = np.linalg.lstsq(stacked[:, :6].T, gravity[:6], rcond=None)
    torque = gravity - stacked.T @ wrench
    return torque, [wrench[6 * i : 6 * i + 6] for i in range(len(stance))]


def _solve(scenario: Scenario, use_estimate: bool) -> tuple[mujoco.MjModel, np.ndarray, list[np.ndarray]]:
    model = mujoco.MjModel.from_xml_string(build_mjcf(_bodies(use_estimate, scenario.payload_kg)))
    data = mujoco.MjData(model)
    angles = scenario.angles
    if scenario.balance_on:
        angles = _balance(model, data, scenario)
    _set_pose(model, data, angles)
    return model, *static_torques(model, data, scenario.stance)


def standing(use_estimate: bool = False) -> dict[str, tuple[float, float, float]]:
    """Each leg joint's torque in STANDING, N·m without sign, and the lowest and highest `status` may read at C9."""
    model, torque, _ = _solve(STANDING, use_estimate)
    floor, share = STANDING_BAND
    out = {}
    for joint in LEG_JOINTS:
        value = abs(float(torque[model.joint(joint.name).dofadr[0]]))
        band = max(floor, share * value)
        out[joint.name] = (value, max(0.0, value - band), value + band)
    return out


LEG_JOINTS_BOTH = frozenset(j for j in JOINTS if j.name.split("_", 1)[1].startswith(("hip", "knee", "ankle")))


def _left(name: str) -> str:
    return "left_" + name.removeprefix("right_").removeprefix("left_")


def run(use_estimate: bool) -> int:
    worst: dict[str, dict[str, tuple[float, str]]] = {"sustained": {}, "cyclic": {}, "transient": {}}
    masses: list[float] = []
    for scenario in SCENARIOS:
        model, torque, wrenches = _solve(scenario, use_estimate)
        masses.append(float(sum(model.body_mass)))
        if scenario.duty is None:
            kind, scale = "transient", 1.0
        elif scenario.duty >= 1.0:
            kind, scale = "sustained", 1.0
        else:
            kind, scale = "cyclic", scenario.duty**0.5
        swing = None if len(scenario.stance) != 1 else ("right" if scenario.stance == ("left",) else "left")
        for joint in JOINTS:
            if swing is not None and joint.name.startswith(swing) and joint in LEG_JOINTS_BOTH:
                continue  # the swing leg carries nothing
            value = scale * abs(float(torque[model.joint(joint.name).dofadr[0]]))
            pair = _left(joint.name)  # a joint and its mirror are one model, judged on the worse of the two
            if value > worst[kind].get(pair, (0.0, ""))[0]:
                worst[kind][pair] = (value, scenario.name)
        for foot, wrench in zip(scenario.stance, wrenches, strict=True):
            problem = cop_problem(model, foot, wrench)
            if problem:
                print(f"note: '{scenario.name}': {problem}")

    source = "lumped estimate" if use_estimate or not INERTIALS_JSON.exists() else "CAD inertias"
    print(f"robot mass {min(masses):.2f} kg, source: {source}")
    print(
        f"{'joint':<22}{'model':<6}{'held':>7}{'limit':>7}{'cyclic':>10}{'limit':>7}{'transient':>11}{'limit':>7}"
    )
    failures = 0
    for joint in JOINTS:
        if joint.name.startswith("right"):
            continue
        actuator = joint.actuator
        held, _ = worst["sustained"].get(joint.name, (0.0, ""))
        cyclic, _ = worst["cyclic"].get(joint.name, (0.0, ""))
        transient, _ = worst["transient"].get(joint.name, (0.0, ""))
        limit_held = actuator.stall_torque / SUSTAINED_MARGIN
        limit_cyclic = min(actuator.rated_torque / SUSTAINED_MARGIN, actuator.stall_torque)
        limit_transient = joint.torque_limit / TRANSIENT_MARGIN  # the peak in a leg, spec.robot.ARM_TORQUE_LIMIT in an arm
        ok = held <= limit_held and cyclic <= limit_cyclic and transient <= limit_transient
        failures += not ok
        print(
            f"{joint.name:<22}{actuator.model:<6}{held:>7.2f}{limit_held:>7.2f}{cyclic:>10.2f}{limit_cyclic:>7.2f}"
            f"{transient:>11.2f}{limit_transient:>7.2f}  {'ok' if ok else 'FAIL'}"
        )
    print(
        "cyclic: a static single-support pose at the gait's duty, not the walk. It reads the ankles near zero because the"
        " pose keeps the centre of mass over them; the walking policy's own RMS in simulation, sampled every physics step"
        " (knee 9.5 and ankle pitch 7.7 N·m carrying 0.5 kg), is what C4b holds on the legs' plates."
    )
    print(f"{STANDING.name}, for C9 (size of the torque `status` reports; the right leg mirrors the left):")
    print(f"{'joint':<22}{'model':<6}{'standing':>9}{'from':>7}{'to':>7}")
    for name, (value, low, high) in standing(use_estimate).items():
        if name.startswith("left"):
            print(f"{name:<22}{JOINT_BY_NAME[name].actuator.model:<6}{value:>9.2f}{low:>7.2f}{high:>7.2f}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--estimate", action="store_true", help="use lumped estimates even if CAD inertias exist"
    )
    return run(parser.parse_args().estimate)


if __name__ == "__main__":
    sys.exit(main())
