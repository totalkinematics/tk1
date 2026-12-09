"""What a subassembly script returns: custom parts, bought components and the fasteners that join them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import cadquery as cq
import numpy as np

from cad.lib.build import REAM_STOCK, FastenerSpec, plug_bores, undersize_bores
from cad.lib.fastener_mass import spec_kind
from cad.lib.sheet import SheetSpec
from spec.actuators import Actuator

DENSITY_KG_PER_MM3: dict[str, float] = {
    "6061-T6": 2.70e-6,
    "5052-H32": 2.68e-6,
    "PA12 MJF": 1.01e-6,
    "PETG": 1.27e-6,
    "PA6-CF": 1.17e-6,
    "TPU 95A": 1.21e-6,
    "neoprene rubber": 1.25e-6,
    "carbon fiber tube": 1.55e-6,
    "steel": 7.85e-6,
}

Process = Literal["cnc", "laser", "sheet", "mjf", "print", "stock"]
TorquePolicy = float | Literal["snug", "finger", "n/a"]
ThreadlockerPolicy = Literal["Loctite 243", "Loctite 222", "Loctite 603", "none"]
_VALID_TORQUE_MODES = ("snug", "finger", "n/a")
_VALID_THREADLOCKERS = ("Loctite 243", "Loctite 222", "Loctite 603", "none")

__all__ = [
    "REAM_STOCK",
    "DENSITY_KG_PER_MM3",
    "Process",
    "TorquePolicy",
    "ThreadlockerPolicy",
    "Part",
    "Component",
    "Fastener",
    "Assembly",
    "shifted",
    "mirrored",
]


@dataclass(frozen=True)
class Part:
    """A part made for this robot. `solid` is in the frame of `link`, for the left side when `sided`."""

    id: str
    name: str
    link: str
    solid: cq.Shape
    material: str
    process: Process
    prototype: str = "PA6-CF print"
    sided: bool = True
    """True when the robot has a mirrored copy on the right. False for parts on the centre line."""
    count: int = 1
    """Identical copies on one side."""
    notes: tuple[str, ...] = ()
    sheet: SheetSpec | None = None
    """Set for plates and bent sheet. It drives the DXF flat pattern."""
    reamed: tuple[float, ...] = ()
    """Finished diameters of the part's H7 holes. The assembled solid has them at finished size; exported STEP and DXF
    fabrication solids (`fab_solid`) and order notes cut them REAM_STOCK under (NEON-R4-2, CARBON-R4-1)."""
    dowel_fit: tuple[float, ...] = ()
    """One diameter per actuator dowel pin circle cut in this part (repeat for two-circle parts such as L02 and L06).
    Round F7 dowel holes are cut REAM_STOCK small in `fab_solid` (STEP and DXF) and reamed on assembly; located slots
    and 3-pin dowel bolt circles are held to ±0.02 mm via JLCCNC's precision CNC tier and 2D callout PDFs
    (struct S-4, OPUS-R3-4, NEON-R4-2, CARBON-R4-1, CARBON-R4-2)."""
    dowel_located: bool = True
    """True for 2-pin round+slot+free locating patterns (R3-ST-9); False when all three dowel holes carry torque."""
    critical_callouts: tuple[tuple[str, str, str], ...] = ()
    """Explicit (feature, dimension_and_tolerance, location) rows emitted onto a 2D CNC callout PDF alongside any
    dowel_fit/reamed rows (e.g. A03/A07 ±0.05 mm EL05 stacks and L10/L11/X12 tapped threads; NEON-R5-3)."""
    tolerance_tier: str = ""
    """Optional JLCCNC checkout tolerance tier override for the 2D callout PDF banner (defaults to ±0.02 mm when
    dowel_fit is set, ±0.05 mm when ±0.05 callouts are present, or ISO 2768-m length-banded general tolerance for
    thread-only drawings)."""

    @property
    def fab_solid(self) -> cq.Shape:
        """As-cut fabrication solid exported to STEP and DXF: identical to `solid` except H7 bores (and CNC round F7
        dowel bores) are modeled REAM_STOCK undersize for bench reaming, while laser/sheet match-drilled dowel bores
        are plugged solid so they are transfer-drilled and match-reamed on assembly using the un-reamed CNC adapter
        as the guide (NEON-R4-2, CARBON-R4-1, NEON-R13-1, OPUS-R13-2)."""
        solid = self.solid
        if self.process != "cnc" and self.dowel_fit:
            solid = plug_bores(solid, self.dowel_fit)
            targets = self.reamed
        else:
            targets = (*self.reamed, *self.dowel_fit)
        return undersize_bores(solid, targets, REAM_STOCK) if targets else solid

    @property
    def mass(self) -> float:
        volume = sum(solid.Volume() for solid in self.solid.Solids())
        if volume <= 0.0:
            raise ValueError(f"{self.id} {self.name} has no volume")
        return volume * DENSITY_KG_PER_MM3[self.material]


@dataclass(frozen=True)
class Component:
    """A bought item with a known mass. `solid` is its real model, `envelope` a simple stand-in for clash checks."""

    key: str
    name: str
    link: str
    mass: float
    solid: cq.Shape
    envelope: cq.Shape | None = None
    sided: bool = True
    group: str = "hardware"
    """Mass-budget group: leg_actuators, arm_actuators, battery, electronics, head, grippers, hardware."""
    skip_clash: bool = False
    """True for a part whose pose is only approximate, such as a gripper jaw that meshes with its body."""
    actuator: Actuator | None = None
    rear_mounted: bool = False
    """True when the actuator hangs from its rear-face screws and its front body screws are unused."""
    frame: np.ndarray | None = field(default=None, compare=False)
    """For an actuator: where its canonical frame sits in the link frame."""
    keepout: cq.Shape | None = None
    """Massless cable/plug clearance envelope included in `clash_solid` (cad.check) but excluded from `inertia_solid`
    so cable keep-outs guard pose sweeps without shifting link CoM/inertias (CARBON-R4-4)."""

    @property
    def inertia_solid(self) -> cq.Shape:
        return self.envelope if self.envelope is not None else self.solid

    @property
    def clash_solid(self) -> cq.Shape:
        base = self.inertia_solid
        return base.fuse(self.keepout) if self.keepout is not None else base


@dataclass(frozen=True)
class Fastener:
    spec: str
    count: int
    use: str
    sided: bool = True
    order: int | None = None
    """Which order buys it (docs/build.md section 2). cad.assembly sets it from the module the fastener belongs to."""
    on: str | None = None
    """The part it rides on, for its mass (R3-ST-10). None takes the first part ID named in `use`."""
    loose: bool = False
    """True for a tool that is bought with the fasteners but does not stay on the robot, such as a zero pin."""
    torque_nm: TorquePolicy = field(kw_only=True)
    """Explicit tightening policy: numeric N·m target, 'snug' (short-arm hand snug), 'finger' (finger-tight only),
    or 'n/a' (strictly for non-threaded items: dowels, shims, spacers, pressed clinch nuts, heat-set inserts; OPUS-R12-2)."""
    threadlocker: ThreadlockerPolicy = field(kw_only=True)
    """Explicit threadlocker / retaining compound policy ('Loctite 243', 'Loctite 222', 'Loctite 603', or 'none'; OPUS-R12-2)."""

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise ValueError(f"Fastener.count must be a positive int, got {self.count!r} ({self.use!r})")
        if isinstance(self.torque_nm, bool):
            raise ValueError(f"Fastener.torque_nm cannot be bool, got {self.torque_nm!r} ({self.use!r})")
        if isinstance(self.torque_nm, (int, float)):
            if not math.isfinite(self.torque_nm) or self.torque_nm <= 0.0:
                raise ValueError(f"Fastener.torque_nm must be positive finite, got {self.torque_nm!r} ({self.use!r})")
        elif self.torque_nm not in _VALID_TORQUE_MODES:
            raise ValueError(
                f"Fastener.torque_nm must be positive float or one of {_VALID_TORQUE_MODES}, got {self.torque_nm!r} ({self.use!r})"
            )
        if self.threadlocker not in _VALID_THREADLOCKERS:
            raise ValueError(
                f"Fastener.threadlocker must be one of {_VALID_THREADLOCKERS}, got {self.threadlocker!r} ({self.use!r})"
            )
        kind = spec_kind(self.spec)
        if kind == "screw":
            if self.torque_nm == "n/a":
                raise ValueError(f"screw Fastener must declare a tightening policy, not 'n/a' ({self.use!r})")
            if self.threadlocker == "Loctite 603":
                raise ValueError(
                    f"screw Fastener cannot use cylindrical retaining compound 'Loctite 603' ({self.use!r})"
                )
            is_nyloc = (isinstance(self.spec, FastenerSpec) and self.spec.nut == "nyloc") or "nyloc" in str(self.spec)
            if is_nyloc and self.threadlocker != "none":
                raise ValueError(
                    f"nyloc Fastener must use threadlocker='none', got {self.threadlocker!r} ({self.use!r})"
                )
        elif kind == "dowel":
            if self.torque_nm != "n/a":
                raise ValueError(f"dowel Fastener must use torque_nm='n/a', got {self.torque_nm!r} ({self.use!r})")
            if self.threadlocker not in ("Loctite 603", "none"):
                raise ValueError(
                    f"dowel Fastener cannot use anaerobic threadlocker {self.threadlocker!r}; "
                    f"expected 'Loctite 603' or 'none' ({self.use!r})"
                )
        else:
            if self.torque_nm != "n/a":
                raise ValueError(f"{kind} Fastener must use torque_nm='n/a', got {self.torque_nm!r} ({self.use!r})")
            if self.threadlocker != "none":
                raise ValueError(
                    f"{kind} Fastener cannot use threadlocker/compound {self.threadlocker!r}; "
                    f"expected 'none' ({self.use!r})"
                )

    @property
    def torque_label(self) -> str:
        if isinstance(self.torque_nm, (int, float)):
            return f"{float(self.torque_nm):g} N·m"
        return self.torque_nm


@dataclass
class Assembly:
    parts: list[Part] = field(default_factory=list)
    components: list[Component] = field(default_factory=list)
    fasteners: list[Fastener] = field(default_factory=list)

    def extend(self, other: Assembly) -> None:
        self.parts.extend(other.parts)
        self.components.extend(other.components)
        self.fasteners.extend(other.fasteners)


def shifted(shape: cq.Shape, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> cq.Shape:
    return shape.translate(cq.Vector(dx, dy, dz))


def mirrored(shape: cq.Shape) -> cq.Shape:
    """The right-side twin: reflection through the robot's XZ plane."""
    return shape.mirror("XZ")
