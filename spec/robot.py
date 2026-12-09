"""tk1: the one description of the robot that CAD, simulation, the driver and the docs read.

Frames. X forward, Y left, Z up, metres and radians. Every link frame is aligned with the base frame
when all joints are at zero (standing straight, arms hanging), and sits at the joint that connects the
link to its parent. The base frame is midway between the two hip centres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from spec.actuators import EL05, RS00, RS02, RS03, RS06, Actuator

Vec3 = tuple[float, float, float]
Side = Literal["left", "right"]

X: Vec3 = (1.0, 0.0, 0.0)
Y: Vec3 = (0.0, 1.0, 0.0)
Z: Vec3 = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Dimensions:
    """Segment lengths in metres. Version 2 scales these."""

    hip_spacing: float = 0.160
    thigh: float = 0.220
    shin: float = 0.220
    ankle_height: float = 0.065
    hip_to_shoulder: float = 0.380
    shoulder_width: float = 0.348
    shoulder_to_arm_yaw: float = 0.092
    upper_arm: float = 0.180
    elbow_to_wrist: float = 0.170
    elbow_to_grip: float = 0.265
    shoulder_to_neck: float = 0.053
    neck_to_tilt: float = 0.037
    """Pan-to-tilt height on H01 (37 mm): gives >= 6.7 mm clearance from the D435i USB-C cable keep-out to the DIN 582
    hoist eye nuts across full neck pan and tilt (NEON-R5-1, NEON-R7-3)."""
    eye_height: float = 0.018
    """Stereo camera optical centres above the neck tilt axis."""
    eye_forward: float = 0.060
    depth_above_eyes: float = 0.0265
    """The RealSense's optical centre above the stereo pair's, metres."""
    depth_pitch: float = 0.4363
    """The RealSense looks 25 degrees below the head's forward axis. In the colour image locate reads (42.5 degrees
    high), with the neck tilted fully down it covers a 0.55 m table from about 0.14 to 0.6 m ahead of the hips, at the
    near edge only from 0.24 m left to 0.17 m right, so nearer the side needs the head panned. Level, the floor is out
    of view nearer than about 1 m."""
    depth_left: float = 0.0325
    """How far left of the head's centre plane the depth image's origin sits, metres. RealCameras aligns depth to the
    RealSense colour stream, so every located point starts at the colour imager. The D400 datasheet (337029-017, Table
    4-19) puts the left imager 17.5 mm from the tripod-hole centreline, and the colour imager sits about 15 mm further
    out on the same side (review SN2-4; that 15 mm, and which way up the unit sits in the shell, are to be confirmed
    from the unit's own extrinsics at C7). The camera body itself is centred on y = 0 in the CAD."""
    eye_baseline: float = 0.060
    foot_heel: float = 0.058
    foot_toe: float = 0.109
    foot_width: float = 0.080
    waist: float = 0.0865
    """Waist plane above the base frame: the top face of the pelvis plate, where a lower module meets the torso."""
    wheel_radius: float = 0.075
    wheel_track: float = 0.360
    """Distance between the two drive wheels' contact points, metres."""
    working_height: float = 0.495
    """Base frame above the floor while the robot stands on its legs. The stand and the wheeled base hold the
    top module at this height too, so every view, reach and skill is the same on any lower module."""

    @property
    def hip_height(self) -> float:
        return self.ankle_height + self.shin + self.thigh


DIMENSIONS = Dimensions()


@dataclass(frozen=True)
class Joint:
    code: str
    """Label on the actuator, its cables and every config entry, such as LL3."""
    name: str
    actuator: Actuator
    can_bus: int
    can_id: int
    parent: str
    child: str
    origin: Vec3
    """Joint position in the parent link frame."""
    axis: Vec3
    lower: float
    upper: float
    default: float
    """Angle in the standing pose the walking policy treats as zero action."""
    body_on: Literal["parent", "child"]
    """Which link the actuator housing bolts to. The other link bolts to the output flange."""
    output_direction: Vec3
    """Where the output flange faces, in the frame of the link that holds the housing."""
    kp: float
    kd: float
    torque_limit: float
    """N·m the safety supervisor allows. At or below the actuator's peak: the peak in a leg, ARM_TORQUE_LIMIT in an
    arm."""

    @property
    def sign(self) -> float:
        """Joint angle per actuator angle. Positive actuator rotation is counter-clockwise seen from outside the output."""
        along = sum(a * b for a, b in zip(self.axis, self.output_direction, strict=True))
        direction = 1.0 if along > 0 else -1.0
        return direction if self.body_on == "parent" else -direction


@dataclass(frozen=True)
class ServoJoint:
    """A Feetech STS3215 bus servo. Not part of the walking policy."""

    name: str
    servo_id: int
    parent: str
    child: str
    origin: Vec3
    axis: Vec3
    lower: float
    upper: float


@dataclass(frozen=True)
class GainSet:
    kp: float
    kd: float


GAINS: dict[str, GainSet] = {
    "RS03": GainSet(60.0, 3.0),
    "RS06": GainSet(40.0, 2.0),
    "RS02": GainSet(30.0, 1.5),
    "RS00": GainSet(20.0, 1.0),
    "EL05": GainSet(10.0, 0.5),
}

LIMBS: dict[str, tuple[int, int]] = {
    "LL": (1, 10),
    "RL": (2, 20),
    "LA": (3, 30),
    "RA": (4, 40),
    "LW": (1, 18),
    "RW": (2, 28),
}
"""Limb code to (CAN bus, CAN ID base). Joint n of a limb has ID base + n. The wheels share the leg buses, since a
robot has one or the other, and their own ids (19, 29) tell the daemon which lower module is fitted."""


def _mirror(v: Vec3) -> Vec3:
    return (v[0], -v[1], v[2])


ARM_TORQUE_LIMIT = {"RS02": 9.0, "RS00": 5.0, "EL05": 3.0}
"""N·m an arm joint may be commanded, by actuator model: shoulder, elbow, and arm yaw and wrist roll.

At the actuators' peak a hand that met the table was pushed with 17 / 0.445 = 38 N, 13.5 N·m across the arm yaw
EL05's output bearing and its 2.4 mm of thread, a moment nobody has a rating for, and the supervisor's reach clamp
(limit / kp) was 0.57 rad at the shoulder, which is no limit (Fable R3 R3-AC-4 c, R4 R4-AC-9). These are about 2.5
times the worst torque a skill holds with 0.5 kg in the hand (3.39, 2.08 and 0.37 N·m, `tools.torque_check`). The
legs keep the peak: the walking policy was trained with it."""


def _joint(
    side: Side,
    limb: str,
    index: int,
    name: str,
    actuator: Actuator,
    parent: str,
    child: str,
    origin: Vec3,
    axis: Vec3,
    limits: tuple[float, float],
    default: float,
    body_on: Literal["parent", "child"],
    output_direction: Vec3,
) -> Joint:
    """Describe a left-side joint and mirror it for the right. Roll and yaw limits swap sign on the right."""
    lower, upper = limits
    if side == "right":
        origin = _mirror(origin)
        output_direction = _mirror(output_direction)
        if axis != Y:
            lower, upper, default = -upper, -lower, -default
    code = ("L" if side == "left" else "R") + limb
    bus, base = LIMBS[code]
    gains = GAINS[actuator.model]

    def link(link_name: str) -> str:
        return link_name if link_name == "base" else f"{side}_{link_name}"

    return Joint(
        code=f"{code}{index}",
        name=f"{side}_{name}",
        actuator=actuator,
        can_bus=bus,
        can_id=base + index,
        parent=link(parent),
        child=link(child),
        origin=origin,
        axis=axis,
        lower=lower,
        upper=upper,
        default=default,
        body_on=body_on,
        output_direction=output_direction,
        kp=gains.kp,
        kd=gains.kd,
        torque_limit=ARM_TORQUE_LIMIT[actuator.model] if limb == "A" else actuator.peak_torque,
    )


def _leg(side: Side, d: Dimensions) -> list[Joint]:
    def make(*args: object) -> Joint:
        return _joint(side, "L", *args)  # type: ignore[arg-type]

    return [
        make(
            1,
            "hip_yaw",
            RS02,
            "base",
            "hip_yaw_link",
            (0.0, d.hip_spacing / 2, 0.0),
            Z,
            (-0.30, 0.20),
            0.0,
            "parent",
            (0.0, 0.0, -1.0),
        ),
        make(
            2,
            "hip_roll",
            RS03,
            "hip_yaw_link",
            "hip_roll_link",
            (0.0, 0.0, 0.0),
            X,
            (-0.15, 0.44),
            0.0,
            "parent",
            X,
        ),
        make(
            3,
            "hip_pitch",
            RS03,
            "hip_roll_link",
            "thigh",
            (0.0, 0.0, 0.0),
            Y,
            (-1.75, 0.35),
            -0.2,
            "child",
            Y,
        ),
        make(4, "knee", RS03, "thigh", "shin", (0.0, 0.0, -d.thigh), Y, (0.0, 2.1), 0.4, "parent", Y),
        make(5, "ankle_pitch", RS06, "shin", "ankle", (0.0, 0.0, -d.shin), Y, (-0.7, 0.6), -0.2, "child", Y),
        make(6, "ankle_roll", RS00, "ankle", "foot", (0.0, 0.0, 0.0), X, (-0.35, 0.35), 0.0, "parent", X),
    ]


def _arm(side: Side, d: Dimensions) -> list[Joint]:
    def make(*args: object) -> Joint:
        return _joint(side, "A", *args)  # type: ignore[arg-type]

    shoulder = (0.0, d.shoulder_width / 2, d.hip_to_shoulder)
    return [
        make(
            1,
            "shoulder_pitch",
            RS02,
            "base",
            "shoulder_pitch_link",
            shoulder,
            Y,
            (-2.5, 1.0),
            0.0,
            "parent",
            Y,
        ),
        make(
            2,
            "shoulder_roll",
            RS02,
            "shoulder_pitch_link",
            "shoulder_roll_link",
            (0.0, 0.0, 0.0),
            X,
            (-0.05, 1.6),
            0.0,
            "parent",
            X,
        ),
        make(
            3,
            "arm_yaw",
            EL05,
            "shoulder_roll_link",
            "upper_arm",
            (0.0, 0.0, -d.shoulder_to_arm_yaw),
            Z,
            (-1.57, 1.57),
            0.0,
            "parent",
            (0.0, 0.0, -1.0),
        ),
        make(
            4,
            "elbow",
            RS00,
            "upper_arm",
            "forearm",
            (0.0, 0.0, -(d.upper_arm - d.shoulder_to_arm_yaw)),
            Y,
            (-2.2, 0.0),
            -0.3,
            "parent",
            Y,
        ),
        make(
            5,
            "wrist_roll",
            EL05,
            "forearm",
            "hand",
            (0.0, 0.0, -d.elbow_to_wrist),
            Z,
            (-2.6, 2.6),
            0.0,
            "parent",
            (0.0, 0.0, -1.0),
        ),
    ]


def _build(d: Dimensions) -> tuple[Joint, ...]:
    return (
        *_leg("left", d),
        *_leg("right", d),
        *_arm("left", d),
        *_arm("right", d),
    )


JOINTS: tuple[Joint, ...] = _build(DIMENSIONS)
JOINT_BY_NAME: dict[str, Joint] = {j.name: j for j in JOINTS}
JOINT_BY_CODE: dict[str, Joint] = {j.code: j for j in JOINTS}
LEG_JOINTS: tuple[Joint, ...] = tuple(j for j in JOINTS if j.code[1] == "L")
ARM_JOINTS: tuple[Joint, ...] = tuple(j for j in JOINTS if j.code[1] == "A")


@dataclass(frozen=True)
class Body:
    """The robot as assembled: the top module and the lower module bolted under its waist.

    The top module is always the same: torso, arms, head, power and computer. The lower module carries the
    base frame at `base_height` and brings its own joints, or none.
    """

    lower: Literal["legs", "wheels", "stand"]
    lower_joints: tuple[Joint, ...]
    floating: bool
    """False when the lower module is fixed to the world."""
    base_height: float
    """Floor to the base frame with every lower joint at zero, metres."""

    @property
    def joints(self) -> tuple[Joint, ...]:
        return (*self.lower_joints, *ARM_JOINTS)


LEGS = Body("legs", LEG_JOINTS, floating=True, base_height=DIMENSIONS.hip_height)


def _wheel(side: Side, d: Dimensions) -> Joint:
    axle = (0.0, d.wheel_track / 2, -(d.working_height - d.wheel_radius))
    return _joint(
        side, "W", 1, "wheel", RS00, "base", "wheel", axle, Y, (-math.inf, math.inf), 0.0, "parent", Y
    )


WHEEL_JOINTS: tuple[Joint, ...] = (_wheel("left", DIMENSIONS), _wheel("right", DIMENSIONS))
"""Two RS00 drive wheels. Continuous: no range, so the supervisor's range check never trips them."""
WHEELS = Body("wheels", WHEEL_JOINTS, floating=True, base_height=DIMENSIONS.working_height)
"""The top module on a two-wheeled base with casters, at the height it stands on its legs."""
STAND = Body("stand", (), floating=False, base_height=DIMENSIONS.working_height)
"""The top module alone on a pedestal stand, at the height it stands on its legs."""
BODIES: dict[str, Body] = {body.lower: body for body in (LEGS, WHEELS, STAND)}

_NECK = (0.0, 0.0, DIMENSIONS.hip_to_shoulder + DIMENSIONS.shoulder_to_neck)
SERVO_JOINTS: tuple[ServoJoint, ...] = (
    ServoJoint("neck_pan", 1, "base", "neck", _NECK, Z, -1.2, 1.2),
    ServoJoint("neck_tilt", 2, "neck", "head", (0.0, 0.0, DIMENSIONS.neck_to_tilt), Y, -0.6, 0.6),
    ServoJoint(
        "left_gripper", 3, "left_hand", "left_finger", (-0.0045, 0.0, -0.0344), (0.0, -1.0, 0.0), 0.0, 1.4
    ),
    ServoJoint(
        "right_gripper", 4, "right_hand", "right_finger", (-0.0045, 0.0, -0.0344), (0.0, -1.0, 0.0), 0.0, 1.4
    ),
)
"""The grippers close at 0, jaws touching, and open as the angle grows: the moving jaw swings toward the hand's +X,
away from the fixed jaw, which sits behind the hand axis with its face forward."""
@dataclass(frozen=True)
class PhoneMount:
    """The iPhone 16 Pro on top of the head, landscape, screen forward: the tk1's face.

    Its rear cameras and LiDAR look backward over the robot's shoulders, and ARKit tracks the phone as it moves, so
    the robot sees behind itself and knows where it is. Positions are in the head frame (the neck tilt axis), from
    Apple's dimensional drawing: the screen sits at the head's front face, the USB-C end on the robot's left, which
    puts the rear camera plateau along the phone's upper edge, clear of the head. Measure the camera's real offset
    at commissioning; odometry needs it only to a centimetre.
    """

    link: str = "head"
    centre: Vec3 = (0.0537, 0.0, 0.104)
    """The phone's centre in the head frame, metres."""
    rear_camera: Vec3 = (0.0453, -0.0606, 0.1255)
    """The rear wide camera (lens 1), just behind its 4.28 mm glass, in the head frame."""

    def rear_camera_axes(self) -> tuple[Vec3, Vec3, Vec3]:
        """The rear camera's image right, image up and backward axes in the head frame. It looks along -X."""
        return (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)


PHONE = PhoneMount()
IMU_POS: Vec3 = (-0.012, -0.100, 0.143832)
"""BNO085 IMU board centre in the base frame, metres: exact match to cad.torso.IMU_SITE_MM on T07 (tk1-spec-cad-18)."""
FIXED_JAW_FACE = -0.007
"""X of the fixed jaw's inner face in the hand frame. tests/test_grasp.py checks it against the SO-101 model."""
GRIP: Vec3 = (FIXED_JAW_FACE + 0.020, 0.0, -0.095)
"""A held 40 mm object's centre in the hand frame: against the fixed jaw, where the moving jaw's face is straight."""


@dataclass(frozen=True)
class MassCap:
    group: str
    cap_kg: float


MASS_BUDGET: tuple[MassCap, ...] = (
    MassCap("leg_actuators", 8.03),
    MassCap("arm_actuators", 3.12),
    MassCap("structure", 5.89),
    MassCap("battery", 1.50),
    MassCap("electronics", 1.65),
    MassCap("head", 0.22),
    MassCap("phone", 0.21),
    MassCap("grippers", 0.28),
    MassCap("hardware", 0.18),
    MassCap("fasteners", 0.80),
)
"""Caps per group. Electronics (the dump resistor's datasheet mass) and arm actuators (vendor masses) each took 50 g
from hardware, which uses under half its share, so the total is unchanged. Structure then took 0.45 kg for the
structure review's fixes (SR2-6): 0.20 kg from hardware and 0.25 kg from head, both under half used. Fasteners
(R3-ST-10, 0.775 kg computed by cad.lib.fastener_mass) took 0.79 kg: 0.44 kg from the groups whose masses are vendor
figures and will not grow (actuators, battery, phone, grippers, head, hardware), cut to about 10 g over their CAD
mass, and 0.35 kg from structure.

On 2026-11-21 the total went from 21.15 to 21.88 kg (R4-ST-4, R3-PW-1), the one change of total so far. Structure went
from 5.50 to 5.87 kg: its CAD mass, 5.410 kg, plus STRUCTURE_RESERVE_KG's 0.45 kg for the decided leg fixes, with
10 g over. Electronics went from 1.30 to 1.66 kg: the Class T pack fuse block on its DIN rail (98 g in place of the
50 g MAXI holder), the servo converter on its carrier (56 g, an RSDW60G-12 in place of the 216 g DDR-60L-12), and the
powered parts that had no mass before, the stop delay relay, the hub's converter, the phone's PD module, the servo
feed's fuse holder and the speakerphone (0.26 kg, all estimates, the speakerphone's 150 g a purchase limit). On
2026-12-08 (NEON-R6-2), 0.01 kg moved from grippers (0.29 -> 0.28 kg, still 10 g over its 0.270 kg CAD figure) to
fasteners (0.79 -> 0.80 kg) when the 24 L02/L06 RS03 output screws gained DIN 125 M4 washers under multi-part
ISO 2768-m stack tolerance, leaving the 21.88 kg total unchanged. On 2026-12-08 (CARBON-R12-1, NEON-R12-1), 0.02 kg
moved from head (0.23 -> 0.22 kg, still 8 g over its 0.212 kg CAD figure) and electronics (1.66 -> 1.65 kg, still
6.5 g over its 1.644 kg CAD figure) to structure (5.87 -> 5.89 kg) when the legged CNC RS00 housing walls on A03 and L10
thickened from 6.35 to 6.70 mm for ISO 2768-m >6..30 mm (±0.20 mm) — shifting A11's elbow output adapter from 6.95 to
7.30 mm and L08/L09 by +0.35 mm, alongside W05's 6.70 mm housing wall on the optional wheeled base — leaving the 21.88 kg
total unchanged. docs/plan.md's
mass budget table states these caps; tests/test_mass.py holds every group under its cap and the table to this tuple."""
TARGET_MASS_KG = sum(c.cap_kg for c in MASS_BUDGET)
STRUCTURE_RESERVE_KG: dict[str, float] = {"P02": 0.13, "L01": 0.16}
"""kg added to each copy of a part for a fix that is decided but not yet in its CAD (R4-ST-4): 0.45 kg in all, for
the leg fixes of order 4 (P02 to 0.25 in, 0.126 kg; L01's flange, ring and web, 0.315 kg over both sides).
cad.assembly.place adds it to the part's mass, so the mass roll-up, the structure cap, the link inertias in assets/
and every gate that reads them carry it. Take a part's entry out in the commit that puts its fix into the CAD."""

POLICY_RATE_HZ = 50.0
CONTROL_RATE_HZ = 250.0
BUS_BITRATE = 1_000_000
HOST_CAN_ID = 0xFD
