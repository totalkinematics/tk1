"""RobStride actuator facts, from the vendor manuals and STEP models pinned in tools/fetch_vendor.py.

Geometry is in millimetres in the canonical actuator frame: origin on the rotation axis at the body
mounting face, +Z out of the output flange, body toward -Z. tests/test_actuator_interfaces.py checks
every bolt circle here against the vendor STEP, so a number in this file cannot drift from the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StepPose:
    """Where the canonical frame sits inside a vendor STEP file."""

    file: str
    mount_face_z: float
    body_toward_plus_z: bool


@dataclass(frozen=True)
class BoltCircle:
    """Threaded holes in the actuator, equally spaced."""

    count: int
    pcd: float
    first_angle: float
    thread: str
    depth: float
    step_depth: float | None = None
    """The vendor STEP's depth where it is shallower than `depth`, the drawing's, until C3's depth gauge settles it on a
    real unit (review 2026-12-01, TKM-1). A part that has a screw legal at both is sized to the shallower, `least_depth`
    (Neon review 2026-12-02, M14); one that has none keeps `depth` and waits on C3."""

    @property
    def least_depth(self) -> float:
        return self.depth if self.step_depth is None else min(self.depth, self.step_depth)

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple((self.first_angle + i * 360.0 / self.count) % 360.0 for i in range(self.count))

    def points(self) -> tuple[tuple[float, float], ...]:
        r = self.pcd / 2.0
        return tuple((r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in self.angles)


@dataclass(frozen=True)
class PinCircle:
    """Precision dowel holes in the actuator, equally spaced."""

    count: int
    pcd: float
    first_angle: float
    diameter: float
    depth: float
    """Depth of the hole in the output flange. Negative when the actuator ships with fixed pins standing this far proud."""
    hole_tol: tuple[float, float] | None = None
    """Vendor drawing diameter tolerance `(low_mm, high_mm)` on the actuator's output pin holes (e.g. `(0.0, 0.10)` for
    `+0.1/0`). `None` when the actuator has fixed proud pins (`depth < 0`) or when the vendor drawing omits a hole
    tolerance and C3 must gauge the order-1 unit before orders 3 and 4 (RS00; OPUS-R13-4)."""

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple((self.first_angle + i * 360.0 / self.count) % 360.0 for i in range(self.count))

    def points(self) -> tuple[tuple[float, float], ...]:
        r = self.pcd / 2.0
        return tuple((r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in self.angles)


@dataclass(frozen=True)
class Geometry:
    step: StepPose
    body_od: float
    envelope_od: float
    """Largest diameter anywhere on the body, lugs included."""
    body_length: float
    """Mounting face to the rearmost point, connectors included."""
    output_height: float
    """Output flange face above the mounting face."""
    front_od: float
    """Diameter of the front boss proud of the mounting face. Bracket bores clear it and `front_fillet`."""
    body_bolts: BoltCircle
    output_bolts: BoltCircle
    output_pins: PinCircle | None
    rear_bolts: BoltCircle | None = None
    """Threaded holes in the rear face, opening at z = -body_length."""
    front_fillet: float = 0.0
    """Root fillet radius at the base of the front boss where it meets the mounting face on the vendor STEP, mm."""


@dataclass(frozen=True)
class CanScaling:
    """Ranges that the 16-bit fields of the operation-control frame map onto (manual section 4.1.2)."""

    torque: float
    velocity: float
    kp: float
    kd: float
    position: float = 4.0 * math.pi


@dataclass(frozen=True)
class StallPoint:
    torque: float
    seconds: float


@dataclass(frozen=True)
class Actuator:
    model: str
    mass: float
    """kg"""
    peak_torque: float
    rated_torque: float
    """N·m continuous while rotating at 100 rpm on the vendor's heat sink."""
    stall_torque: float
    """N·m continuous at standstill, where one phase carries the heat. This sizes a standing robot."""
    stall_curve: tuple[StallPoint, ...]
    """How long each overload torque may be held at standstill before thermal protection trips."""
    rated_heat_sink: tuple[float, float]
    """mm by mm of aluminum plate the vendor used for the rated figure."""
    no_load_speed: float
    """rad/s at 48 V."""
    torque_constant: float
    """N·m per A rms."""
    gear_ratio: float
    over_temperature: float
    """°C winding temperature at which the drive faults."""
    can: CanScaling
    geometry: Geometry


def _rpm(value: float) -> float:
    return value * 2.0 * math.pi / 60.0


RS03 = Actuator(
    model="RS03",
    mass=0.90,
    peak_torque=60.0,
    rated_torque=20.0,
    stall_torque=13.0,
    stall_curve=(StallPoint(20, 190), StallPoint(30, 25), StallPoint(50, 4), StallPoint(60, 1)),
    rated_heat_sink=(215.0, 220.0),
    no_load_speed=_rpm(195.0),
    torque_constant=2.36,
    gear_ratio=9.0,
    over_temperature=145.0,
    can=CanScaling(torque=60.0, velocity=20.0, kp=5000.0, kd=100.0),
    geometry=Geometry(
        step=StepPose("RS03-20261030.stp", mount_face_z=2.5, body_toward_plus_z=True),
        body_od=89.5,
        envelope_od=106.0,
        body_length=54.1,
        output_height=2.5,
        front_od=70.0,
        body_bolts=BoltCircle(8, 98.0, 22.5, "M4", 8.0),
        output_bolts=BoltCircle(6, 30.4, 0.0, "M4", 6.0),
        output_pins=PinCircle(3, 30.4, 90.0, 4.0, 7.0, hole_tol=(0.0, 0.10)),
        front_fillet=0.5,
    ),
)

RS06 = Actuator(
    model="RS06",
    mass=0.621,
    peak_torque=36.0,
    rated_torque=11.0,
    stall_torque=8.0,
    stall_curve=(
        StallPoint(11, 200),
        StallPoint(17, 15),
        StallPoint(25, 5),
        StallPoint(30, 1),
        StallPoint(36, 1),
    ),
    rated_heat_sink=(130.0, 155.0),  # the manual gives 130 x 160 on page 9 and 130 x 155 on page 10: the smaller, safe for C4b
    no_load_speed=_rpm(480.0),
    torque_constant=1.09,
    gear_ratio=9.0,
    over_temperature=135.0,
    can=CanScaling(torque=36.0, velocity=50.0, kp=5000.0, kd=100.0),
    geometry=Geometry(
        step=StepPose("RS06-20261030.stp", mount_face_z=0.0, body_toward_plus_z=True),
        body_od=87.0,
        envelope_od=88.0,
        body_length=49.0,
        output_height=1.5,
        front_od=52.0,
        body_bolts=BoltCircle(8, 82.0, 22.5, "M3", 8.5),
        output_bolts=BoltCircle(6, 24.0, 30.0, "M4", 6.0, step_depth=4.7),
        output_pins=PinCircle(3, 24.0, 0.0, 4.0, 4.0, hole_tol=(0.0, 0.05)),
        front_fillet=0.5,
    ),
)

RS02 = Actuator(
    model="RS02",
    mass=0.38,
    peak_torque=17.0,
    rated_torque=6.0,
    stall_torque=6.0,
    stall_curve=(StallPoint(7, 867), StallPoint(11, 40), StallPoint(15, 10), StallPoint(17, 6)),
    rated_heat_sink=(260.0, 280.0),
    no_load_speed=_rpm(410.0),
    torque_constant=1.22,
    gear_ratio=7.75,
    over_temperature=135.0,
    can=CanScaling(torque=17.0, velocity=44.0, kp=500.0, kd=5.0),
    geometry=Geometry(
        step=StepPose("RS02-20261030.stp", mount_face_z=-23.5, body_toward_plus_z=True),
        body_od=78.5,
        envelope_od=78.5,
        body_length=41.5,
        output_height=4.0,
        front_od=43.0,
        body_bolts=BoltCircle(9, 73.0, 6.1, "M3", 8.0),
        # The drawing's "6-M4 7 MIN"; the STEP's holes are 6.0 deep. At 6.0 A01's flat heads have no stock length, so C3
        # measures the order-1 RS02 before order 2 cuts the arm (review 2026-12-01, TKM-1).
        output_bolts=BoltCircle(6, 24.0, 16.1, "M4", 7.0, step_depth=6.0),
        output_pins=PinCircle(3, 24.0, 46.1, 4.0, 5.5, hole_tol=(0.0, 0.10)),
        front_fillet=1.0,
    ),
)

RS00 = Actuator(
    model="RS00",
    mass=0.31,
    peak_torque=14.0,
    rated_torque=5.0,
    stall_torque=3.6,
    stall_curve=(StallPoint(5, 110), StallPoint(9, 9), StallPoint(12, 2), StallPoint(14, 1.5)),
    rated_heat_sink=(90.0, 85.0),
    no_load_speed=_rpm(315.0),
    torque_constant=1.48,
    gear_ratio=10.0,
    over_temperature=145.0,
    can=CanScaling(torque=14.0, velocity=33.0, kp=500.0, kd=5.0),
    geometry=Geometry(
        step=StepPose("RS00-20261030.stp", mount_face_z=-5.0, body_toward_plus_z=True),
        body_od=57.0,
        envelope_od=57.2,
        body_length=51.1,
        output_height=1.0,
        front_od=35.0,
        body_bolts=BoltCircle(6, 50.0, 0.0, "M3", 5.0),
        output_bolts=BoltCircle(6, 27.0, 30.0, "M3", 5.0),
        # Vendor drawing gives 3 mm with no tolerance; C3 gauges the order-1 RS00 with 3.00-3.05 mm pin gauges before
        # orders 3 (wheels) and 4 (ankle roll) commit to 3-pin wet-set vs 2-pin round+slot (OPUS-R13-4).
        output_pins=PinCircle(3, 24.46, 0.0, 3.0, 3.6, hole_tol=None),
    ),
)

EL05 = Actuator(
    model="EL05",
    mass=0.242,
    peak_torque=6.0,
    rated_torque=1.8,
    stall_torque=1.1,
    stall_curve=(
        StallPoint(1.8, 175),
        StallPoint(3, 13),
        StallPoint(4, 6),
        StallPoint(5, 2),
        StallPoint(6, 1),
    ),
    rated_heat_sink=(70.0, 70.0),
    no_load_speed=_rpm(430.0),
    torque_constant=0.94,
    gear_ratio=9.0,
    over_temperature=135.0,
    can=CanScaling(torque=6.0, velocity=50.0, kp=500.0, kd=5.0),
    geometry=Geometry(
        step=StepPose("el05.stp", mount_face_z=39.75, body_toward_plus_z=True),
        body_od=46.0,
        envelope_od=47.2,
        body_length=44.0,
        output_height=0.0,
        front_od=22.0,
        body_bolts=BoltCircle(8, 41.5, 22.5, "M3", 5.0),
        output_bolts=BoltCircle(6, 24.0, 0.4, "M4", 3.0),
        output_pins=PinCircle(3, 17.7, 90.4, 4.0, -2.7),
        rear_bolts=BoltCircle(4, 38.5, 37.0, "M3", 8.0),
    ),
)

ACTUATORS: dict[str, Actuator] = {a.model: a for a in (RS03, RS06, RS02, RS00, EL05)}
