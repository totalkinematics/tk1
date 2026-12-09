"""Generate the MuJoCo model from the spec and a table of link inertias.

The inertia table comes from CAD (assets/inertials.json, written by cad.export). Until a link has CAD,
`sim.estimate` supplies a lumped stand-in so the torque checks can run before any part is drawn.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np

from lowlevel.feetech import GRIPPER_MAX_TORQUE
from spec.kinematics import BASE, parent_joint
from spec.robot import DIMENSIONS, GRIP, IMU_POS, LEGS, PHONE, SERVO_JOINTS, Body, Joint, ServoJoint

REPO = Path(__file__).resolve().parent.parent
INERTIALS_JSON = REPO / "assets" / "inertials.json"
MODEL_XML = REPO / "assets" / "tk1.xml"

SERVO_STALL_TORQUE = 3.0
"""STS3215-C018 12 V stall torque, N·m."""
GRIPPER_TORQUE_LIMIT = SERVO_STALL_TORQUE * GRIPPER_MAX_TORQUE / 1000.0
"""Simulated gripper squeeze cap, N·m: matches lowlevel.feetech.GRIPPER_MAX_TORQUE (50% of stall, 1.5 N·m)."""
IMU_POS = (-0.012, -0.100, 0.143832)
"""BNO085 breakout centre on T07 in the base frame, metres (cad/torso.py: IMU_BOARD_CENTRE = (-12, -100) mm,
IMU_CARRIER_TOP + IMU_BOARD[2]/2 = 143.032 + 0.8 = 143.832 mm)."""

ACTUATOR_MODELS_JSON = REPO / "assets" / "actuator_models.json"
ARMATURE = {"RS03": 0.020, "RS06": 0.012, "RS02": 0.006, "RS00": 0.005, "EL05": 0.002}
"""Reflected rotor inertia, kg·m². Placeholders until a measured `assets/actuator_models.json` is committed with a
policy retrained on it; `sysid.fit` writes the measurements to a dated file beside it."""
FRICTION_LOSS = {"RS03": 0.40, "RS06": 0.25, "RS02": 0.15, "RS00": 0.12, "EL05": 0.06}
JOINT_DAMPING = {"RS03": 0.10, "RS06": 0.06, "RS02": 0.04, "RS00": 0.03, "EL05": 0.02}


def joint_dynamics(model: str) -> tuple[float, float, float]:
    """(armature, friction loss, damping) for an actuator model: measured if a bench fit exists, else the placeholder."""
    if ACTUATOR_MODELS_JSON.exists():
        measured = json.loads(ACTUATOR_MODELS_JSON.read_text()).get(model)
        if measured:
            return measured["armature"], measured["friction_loss"], measured["damping"]
    return ARMATURE[model], FRICTION_LOSS[model], JOINT_DAMPING[model]


TRAINED_ON_JSON = REPO / "assets" / "policies" / "walk.trained_on.json"
"""The actuator dynamics the shipped walking policy was trained on. `sysid.fit` judges a bench actuator against it."""
TRAINED_MODEL_JSON = REPO / "assets" / "policies" / "walk.trained_model.json"
"""The rest of the model the shipped walking policy was trained on (trained_model): its masses, inertia table, training
physics and options, and the evaluation options its walking gate passed on. trained_model_drift compares it with now."""


def record_trained_on(policy: Path) -> Path:
    """Write the dynamics the simulator uses now beside a policy just trained on them: <policy>.trained_on.json, and
    the rest of the model, <policy>.trained_model.json (trained_model).

    Without it a fit could only be compared with this module's placeholders, so the repeat of C4 after a retrain on
    a measured model printed the same FAIL (Fable R4 R4-AC-8)."""
    path = policy.with_suffix(".trained_on.json")
    model_path = policy.with_suffix(".trained_model.json")
    record = {m: dict(zip(("armature", "friction_loss", "damping"), joint_dynamics(m), strict=True)) for m in ARMATURE}
    trained_on_text = json.dumps(record, indent=1) + "\n"
    trained_model_text = json.dumps(trained_model(), indent=1) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_on = path.with_name(f".{path.name}.{pid}.tmp")
    tmp_model = model_path.with_name(f".{model_path.name}.{pid}.tmp")
    try:
        for tmp, text in ((tmp_on, trained_on_text), (tmp_model, trained_model_text)):
            with tmp.open("w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_on, path)
        os.replace(tmp_model, model_path)
    except BaseException:
        tmp_on.unlink(missing_ok=True)
        tmp_model.unlink(missing_ok=True)
        raise
    return path


def _physics(xml: str) -> str:
    """SHA-256 of an MJCF with what does not move anything taken out (cameras, lights, textures and colours) and what the
    record compares on its own taken out too (masses, inertias and options), so a change there does not also read as a
    change of geometry, joints, actuators or contacts, and each is reported whatever else is (Neon re-check 2026-12-02,
    tk1-skills-4 R2)."""
    root = ET.fromstring(xml)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in ("camera", "light", "asset", "inertial", "option"):
                parent.remove(child)
    for element in root.iter():
        for name in ("rgba", "material", "mass"):
            element.attrib.pop(name, None)
    ET.indent(root)
    return hashlib.sha256(ET.tostring(root, encoding="unicode").encode()).hexdigest()


def trained_model(bodies: Mapping[str, LinkBody] | None = None, inertials: Path = INERTIALS_JSON) -> dict:
    """What a walking policy trained now is trained on besides its actuators' dynamics: the legged robot's body masses
    and total, the inertia table's SHA-256, the training model's physics (_physics) and options, and the options of the
    evaluation model tools.walk_eval gates it on. walk.trained_on.json held the actuators' dynamics only, so a policy
    trained before 3d9168f's hip yaw masses and the evaluation model's noslip pass (4f91aa3) read as current (Neon
    review 2026-12-02, M13)."""
    import mujoco

    table = inertials if bodies is None and inertials.exists() else None  # bodies passed in came from no file
    if bodies is None:
        from sim.estimate import estimated_bodies

        bodies = load_inertials(inertials) if inertials.exists() else estimated_bodies()
    training = build_mjcf(dict(bodies), LEGS, training=True)
    evaluation = build_mjcf(dict(bodies), LEGS)
    compiled = mujoco.MjModel.from_xml_string(training)
    masses = {compiled.body(i).name: round(float(compiled.body_mass[i]), 6) for i in range(1, compiled.nbody)}
    return {
        "total_mass_kg": round(float(sum(compiled.body_mass)), 6),
        "body_mass_kg": masses,
        "inertials_sha256": hashlib.sha256(table.read_bytes()).hexdigest() if table is not None else None,
        "training_physics_sha256": _physics(training),
        "training_options": dict(ET.fromstring(training).find("option").attrib),
        "evaluation_physics_sha256": _physics(evaluation),
        "evaluation_options": dict(ET.fromstring(evaluation).find("option").attrib),
    }


def trained_model_drift(record: Path = TRAINED_MODEL_JSON, now: dict | None = None) -> list[str]:
    """How the model the simulator builds now differs from the one a policy's record says it was trained on, one line
    each; empty when they agree. A policy with no record is reported too: nothing says what it was trained on."""
    if not record.exists():
        return [f"{record.name} is missing: nothing records the model this policy was trained on"]
    was, now = json.loads(record.read_text()), now or trained_model()
    out = []
    for body in sorted(set(was["body_mass_kg"]) | set(now["body_mass_kg"])):
        before, after = was["body_mass_kg"].get(body), now["body_mass_kg"].get(body)
        if before is None or after is None or abs(after - before) > 1.0e-6:
            out.append(f"{body}: {before} kg when trained, {after} kg now")
    if out:
        out.append(f"total mass {was['total_mass_kg']:.3f} kg when trained, {now['total_mass_kg']:.3f} kg now")
    if was["inertials_sha256"] != now["inertials_sha256"]:
        out.append("assets/inertials.json differs from the table the policy was trained on")
    for kind in ("training", "evaluation"):
        before, after = was[f"{kind}_options"], now[f"{kind}_options"]
        for key in sorted(set(before) | set(after)):
            if before.get(key) != after.get(key):
                out.append(f"{kind} option {key}: {before.get(key, 'unset')} when trained, {after.get(key, 'unset')} now")
    for kind in ("training", "evaluation"):
        before = was.get(f"{kind}_physics_sha256")
        if before is None:
            out.append(f"the {kind} model's physics are not recorded")
        elif before != now[f"{kind}_physics_sha256"]:
            out.append(f"the {kind} model's physics differ (geometry, joints, actuators or contacts)")
    return out


Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Geom:
    """A collision and display primitive in the link frame."""

    kind: str
    size: tuple[float, ...]
    pos: Vec3 = (0.0, 0.0, 0.0)
    fromto: tuple[float, ...] | None = None
    contact: bool = False
    jaw: bool = False
    """A gripper jaw: touches objects and the floor, never the robot."""
    tilt: float = 0.0
    """Rotation about the link's Y axis, radians."""
    friction: float | None = None
    """Sliding friction that overrides whatever this geom touches. 0 makes the contact frictionless: a caster's ball."""


@dataclass(frozen=True)
class LinkBody:
    mass: float
    com: Vec3
    inertia: tuple[float, float, float, float, float, float]
    """Ixx Iyy Izz Ixy Ixz Iyz about the centre of mass, in link axes."""
    geoms: tuple[Geom, ...] = field(default_factory=tuple)


def _load_geom(entry: Mapping[str, object]) -> Geom:
    data = dict(entry)
    data["size"] = tuple(data["size"])  # type: ignore[arg-type]
    if "pos" in data:
        data["pos"] = tuple(data["pos"])  # type: ignore[arg-type]
    if data.get("fromto") is not None:
        data["fromto"] = tuple(data["fromto"])  # type: ignore[arg-type]
    return Geom(**data)  # type: ignore[arg-type]


def load_inertials(path: Path = INERTIALS_JSON) -> dict[str, LinkBody]:
    raw = json.loads(path.read_text())
    return {
        name: LinkBody(
            mass=entry["mass"],
            com=tuple(entry["com"]),
            inertia=tuple(entry["inertia"]),
            geoms=tuple(_load_geom(g) for g in entry.get("geoms", ())),
        )
        for name, entry in raw.items()
    }


def _fmt(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _add_body_contents(element: ET.Element, name: str, body: LinkBody) -> None:
    ixx, iyy, izz, ixy, ixz, iyz = body.inertia
    ET.SubElement(
        element,
        "inertial",
        pos=_fmt(body.com),
        mass=f"{body.mass:.6g}",
        fullinertia=_fmt((ixx, iyy, izz, ixy, ixz, iyz)),
    )
    for index, geom in enumerate(body.geoms):
        attrs = {
            "name": f"{name}_g{index}",
            "type": geom.kind,
            "size": _fmt(geom.size),
            "class": "jaw" if geom.jaw else "contact" if geom.contact else "shell",
        }
        if geom.fromto is not None:
            attrs["fromto"] = _fmt(geom.fromto)
        else:
            attrs["pos"] = _fmt(geom.pos)
        if geom.tilt:
            attrs["axisangle"] = _fmt((0.0, 1.0, 0.0, geom.tilt))
        if geom.friction is not None:
            # A contact takes the larger friction of its two geoms; priority makes this geom's setting win.
            attrs |= {"priority": "1", "friction": _fmt((geom.friction, 0.005, 0.0001))}
            if geom.friction == 0.0:
                attrs["condim"] = "1"
        ET.SubElement(element, "geom", attrs)


TRAINING_TIMESTEP = 0.004


def combine(a: LinkBody, b: LinkBody) -> LinkBody:
    """Two bodies rigidly joined in one frame: total mass, centre of mass and inertia about it, and both sets of geoms."""
    mass = a.mass + b.mass
    com = (np.array(a.com) * a.mass + np.array(b.com) * b.mass) / mass
    total = np.zeros((3, 3))
    for part in (a, b):
        ixx, iyy, izz, ixy, ixz, iyz = part.inertia
        tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        offset = np.array(part.com) - com
        total += tensor + part.mass * (float(offset @ offset) * np.eye(3) - np.outer(offset, offset))
    inertia = (total[0, 0], total[1, 1], total[2, 2], total[0, 1], total[0, 2], total[1, 2])
    return LinkBody(
        float(mass), tuple(float(v) for v in com), tuple(float(v) for v in inertia), (*a.geoms, *b.geoms)
    )


def body_inertial(model, body_name: str) -> LinkBody:
    """Read a compiled MuJoCo body's mass, centre of mass and full inertia tensor in the body frame."""
    import mujoco

    body_id = model.body(body_name).id
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[body_id])
    frame = rot.reshape(3, 3)
    tensor = frame @ np.diag(model.body_inertia[body_id]) @ frame.T
    inertia = (
        float(tensor[0, 0]),
        float(tensor[1, 1]),
        float(tensor[2, 2]),
        float(tensor[0, 1]),
        float(tensor[0, 2]),
        float(tensor[1, 2]),
    )
    return LinkBody(float(model.body_mass[body_id]), tuple(float(v) for v in model.body_ipos[body_id]), inertia)


def set_hand_payload(
    model,
    data,
    side: str,
    kg: float,
    bare: LinkBody | None = None,
) -> None:
    """Place `kg` at `GRIP` in `{side}_hand`, updating mass, COM, principal inertia and MuJoCo constants."""
    import mujoco

    if not math.isfinite(kg) or kg < 0.0:
        raise ValueError(f"payload kg must be finite and non-negative, got {kg}")
    name = f"{side}_hand"
    body_id = model.body(name).id
    if bare is None:
        from sim.estimate import estimated_bodies

        bodies = load_inertials() if INERTIALS_JSON.exists() else estimated_bodies()
        bare = bodies[name]
    combined = (
        combine(bare, LinkBody(float(kg), GRIP, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
        if kg > 0.0
        else bare
    )
    ixx, iyy, izz, ixy, ixz, iyz = combined.inertia
    tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
    vals, vecs = np.linalg.eigh(tensor)
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 0] *= -1.0
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, vecs.reshape(9))
    model.body_mass[body_id] = combined.mass
    model.body_ipos[body_id] = combined.com
    model.body_inertia[body_id] = vals
    model.body_iquat[body_id] = quat
    # mj_setConst recomputes body_sameframe from the updated body_ipos/body_iquat and overwrites the MjData it is
    # given with qpos0, so pass a scratch MjData and then mj_forward the live data so pose and velocity stay intact.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    if data is not None:
        mujoco.mj_forward(model, data)


def base_body(bodies: dict[str, LinkBody], body: Body) -> LinkBody:
    """The base link for a body: the top module plus its lower module's chassis, or the legged base from the CAD."""
    chassis = f"module:{body.lower}"
    if body.lower == "legs" or chassis not in bodies:
        return bodies[BASE]
    return combine(bodies["module:top"], bodies[chassis])


@dataclass(frozen=True)
class Prop:
    """A loose object in the world: something to look at, push, pick up or put down."""

    name: str
    kind: Literal["box", "cylinder", "sphere"]
    size: tuple[float, ...]
    """MuJoCo half-sizes: box (x, y, z), cylinder (radius, half height), sphere (radius,). Metres."""
    pos: Vec3
    mass: float
    rgba: tuple[float, float, float, float] = (0.8, 0.3, 0.2, 1.0)
    fixed: bool = False
    """True for furniture: a table or shelf that does not move."""


def build_mjcf(
    bodies: dict[str, LinkBody],
    body: Body = LEGS,
    floating: bool | None = None,
    training: bool = False,
    props: Sequence[Prop] = (),
) -> str:
    """The whole robot as an MJCF string.

    The evaluation model uses elliptic friction cones with a high impratio and MuJoCo's noslip pass, so a squeezed
    object does not creep out of the gripper; training keeps the cheaper defaults, and `tools.walk_eval` checks the
    policy across both. Soft contacts let every loaded contact slide at a speed set by its load, where dry friction
    holds still below its limit: without the noslip pass a 0.15 kg can slid out of jaws squeezing it at several times
    its weight within 10 s, and the jaws crept after it (check 2026-12-02, CRS-1).
    `body` picks the lower module. `floating=False` pins the base, for arm and bench studies; by default
    the base floats when the body's lower module does. `training=True` builds the variant the
    policy trainer steps in bulk: each actuator's position loop is inside the physics (the same law the
    simulated firmware applies), the step is twice as long, and the feet carry contact sensors.
    """
    root = ET.Element("mujoco", model="tk1")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    if training:
        ET.SubElement(root, "option", timestep=f"{TRAINING_TIMESTEP}", integrator="implicitfast")
    else:
        ET.SubElement(
            root,
            "option",
            timestep="0.002",
            integrator="implicitfast",
            cone="elliptic",
            impratio="10",
            noslip_iterations="10",
        )

    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", condim="3", friction="0.9 0.02 0.01", solref="0.01 1")
    shell = ET.SubElement(default, "default", {"class": "shell"})
    ET.SubElement(shell, "geom", contype="0", conaffinity="0", rgba="0.75 0.77 0.8 1")
    contact = ET.SubElement(default, "default", {"class": "contact"})
    ET.SubElement(contact, "geom", contype="1", conaffinity="1", rgba="0.2 0.2 0.22 1")
    jaw = ET.SubElement(default, "default", {"class": "jaw"})
    ET.SubElement(
        jaw,
        "geom",
        contype="2",
        conaffinity="2",
        condim="6",
        friction="1.5 0.02 0.002",
        rgba="0.2 0.2 0.22 1",
    )
    prop = ET.SubElement(default, "default", {"class": "prop"})
    ET.SubElement(prop, "geom", contype="3", conaffinity="3", condim="4", friction="0.9 0.02 0.002")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=".9 .9 .9",
        rgb2=".8 .8 .8",
        width="256",
        height="256",
    )
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="8 8", reflectance="0.05")

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", diffuse="0.9 0.9 0.9")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="20 20 0.1",
        material="grid",
        contype="1",
        conaffinity="3",
    )
    for item in props:
        holder = ET.SubElement(world, "body", name=item.name, pos=_fmt(item.pos))
        if not item.fixed:
            ET.SubElement(holder, "freejoint", name=item.name)
        ET.SubElement(
            holder,
            "geom",
            {"class": "prop"},
            name=item.name,
            type=item.kind,
            size=_fmt(item.size),
            mass=f"{item.mass:.6g}",
            rgba=_fmt(item.rgba),
        )

    base = ET.SubElement(world, "body", name=BASE, pos=_fmt((0.0, 0.0, body.base_height)))
    if body.floating if floating is None else floating:
        ET.SubElement(base, "freejoint", name="root")
    _add_body_contents(base, BASE, base_body(bodies, body))
    ET.SubElement(base, "site", name="imu", pos=_fmt(IMU_POS), size="0.01")

    elements: dict[str, ET.Element] = {BASE: base}
    joints = parent_joint(body.joints)

    def attach(link: str) -> ET.Element:
        if link in elements:
            return elements[link]
        joint = joints[link]
        parent = attach(joint.parent)
        element = ET.SubElement(parent, "body", name=link, pos=_fmt(joint.origin))
        attrs = {"name": joint.name, "type": "hinge", "axis": _fmt(joint.axis)}
        if math.isinf(joint.upper):
            attrs["limited"] = "false"
        else:
            attrs["range"] = _fmt((joint.lower, joint.upper))
        if isinstance(joint, Joint):
            armature, friction_loss, damping = joint_dynamics(joint.actuator.model)
            attrs |= {"armature": f"{armature}", "frictionloss": f"{friction_loss}", "damping": f"{damping}"}
        else:
            attrs |= {"armature": "0.002", "damping": "0.05"}
        ET.SubElement(element, "joint", attrs)
        _add_body_contents(element, link, bodies[link])
        elements[link] = element
        return element

    for link in joints:
        attach(link)

    sole_x = (DIMENSIONS.foot_toe - DIMENSIONS.foot_heel) / 2
    for side in ("left", "right"):
        if f"{side}_foot" in elements:
            ET.SubElement(
                elements[f"{side}_foot"],
                "site",
                name=f"{side}_sole",
                pos=_fmt((sole_x, 0.0, -DIMENSIONS.ankle_height)),
                size="0.005",
            )
        ET.SubElement(elements[f"{side}_hand"], "site", name=f"{side}_grip", pos=_fmt(GRIP), size="0.005")
    head = elements["head"]
    eye = (DIMENSIONS.eye_forward, DIMENSIONS.eye_baseline / 2, DIMENSIONS.eye_height)
    for side, y in (("left", eye[1]), ("right", -eye[1])):
        ET.SubElement(
            head,
            "camera",
            name=f"eye_{side}",
            pos=_fmt((eye[0], y, eye[2])),
            xyaxes="0 -1 0 0 0 1",
            fovy="62",
        )
    ET.SubElement(
        head,
        "camera",
        name="depth",
        pos=_fmt((eye[0], DIMENSIONS.depth_left, eye[2] + DIMENSIONS.depth_above_eyes)),
        xyaxes=_fmt((0.0, -1.0, 0.0, math.sin(DIMENSIONS.depth_pitch), 0.0, math.cos(DIMENSIONS.depth_pitch))),
        fovy="42.5",  # the D435i colour stream locate reads, at 640 x 480; 58 is the depth imagers' (TKS-7)
    )

    if PHONE.link in elements:
        right, up, _ = PHONE.rear_camera_axes()
        ET.SubElement(
            elements[PHONE.link],
            "camera",
            name="phone_rear",
            pos=_fmt(PHONE.rear_camera),
            xyaxes=_fmt((*right, *up)),
            fovy="55",
        )

    actuator = ET.SubElement(root, "actuator")
    for joint in body.joints:
        if training:
            ET.SubElement(
                actuator,
                "position",
                name=joint.name,
                joint=joint.name,
                kp=f"{joint.kp}",
                kv=f"{joint.kd}",
                ctrlrange=_fmt((joint.lower, joint.upper)),
                forcerange=_fmt((-joint.torque_limit, joint.torque_limit)),
            )
        else:
            ET.SubElement(
                actuator,
                "motor",
                name=joint.name,
                joint=joint.name,
                ctrlrange=_fmt((-joint.actuator.peak_torque, joint.actuator.peak_torque)),
            )
    for servo in SERVO_JOINTS:
        limit = GRIPPER_TORQUE_LIMIT if servo.name.endswith("_gripper") else SERVO_STALL_TORQUE
        ET.SubElement(
            actuator,
            "position",
            name=servo.name,
            joint=servo.name,
            kp="8",
            kv="0.4",
            ctrlrange=_fmt((servo.lower, servo.upper)),
            forcerange=_fmt((-limit, limit)),
        )

    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_gyro", site="imu")
    ET.SubElement(sensor, "accelerometer", name="imu_accel", site="imu")
    ET.SubElement(sensor, "framequat", name="imu_quat", objtype="site", objname="imu")

    if training:
        half = ((DIMENSIONS.foot_heel + DIMENSIONS.foot_toe) / 2, DIMENSIONS.foot_width / 2, 0.012)
        for side in ("left", "right"):
            centre = ((DIMENSIONS.foot_toe - DIMENSIONS.foot_heel) / 2, 0.0, -DIMENSIONS.ankle_height + 0.006)
            ET.SubElement(
                elements[f"{side}_foot"],
                "site",
                name=f"{side}_touch",
                type="box",
                pos=_fmt(centre),
                size=_fmt(half),
            )
        for side in ("left", "right"):
            ET.SubElement(sensor, "touch", name=f"{side}_contact", site=f"{side}_touch")
        for side in ("left", "right"):
            ET.SubElement(
                sensor, "framelinvel", name=f"{side}_sole_velocity", objtype="site", objname=f"{side}_sole"
            )
        for side in ("left", "right"):
            ET.SubElement(
                sensor, "framepos", name=f"{side}_sole_position", objtype="site", objname=f"{side}_sole"
            )

    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def servo_joint_names() -> list[str]:
    return [s.name for s in SERVO_JOINTS]


def joint_names(body: Body = LEGS) -> list[str]:
    return [j.name for j in body.joints]


__all__ = [
    "Geom",
    "LinkBody",
    "ServoJoint",
    "body_inertial",
    "build_mjcf",
    "joint_names",
    "load_inertials",
    "servo_joint_names",
    "set_hand_payload",
]
