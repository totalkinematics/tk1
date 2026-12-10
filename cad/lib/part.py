"""What a subassembly script returns: custom parts, bought components and the fasteners that join them."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import cadquery as cq
import numpy as np

from cad.lib.build import (
    HOLE_F7,
    LOCATING_SLOT_WIDTH,
    REAM_STOCK,
    FastenerSpec,
    _check_finite,
    plug_bores,
    undersize_bores,
    verify_located_dowel_features,
)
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
_VALID_PROCESSES = ("cnc", "laser", "sheet", "mjf", "print", "stock")
_VALID_TOLERANCE_TIERS = ("", "±0.02 mm", "±0.05 mm", "±0.10 mm")
_VALID_ORDERS = (1, 2, 3, 4)
TorquePolicy = float | Literal["snug", "finger", "n/a"]
ThreadlockerPolicy = Literal["Loctite 243", "Loctite 222", "Loctite 603", "none"]
_VALID_TORQUE_MODES = ("snug", "finger", "n/a")
_VALID_THREADLOCKERS = ("Loctite 243", "Loctite 222", "Loctite 603", "none")
_NO_THREADLOCKER_NUT_RE = re.compile(r"\bwith\s+M\d+(?:\.\d+)?\s+(?:(?:nyloc|nylon)\s+)?nut\b")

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
    On CNC parts, round F7 dowel holes are cut REAM_STOCK small in `fab_solid` (STEP only; CNC parts never export DXFs)
    and reamed on assembly, while locating slots and 3-pin dowel bolt circles are held to ±0.02 mm via JLCCNC's
    precision CNC tier and 2D callout PDFs. On laser/sheet parts (L14, W03, W04, W07), dowel holes are omitted (plugged
    solid in STEP and DXF) for transfer-drilling and match-reaming on assembly (struct S-4, OPUS-R3-4, NEON-R4-2,
    CARBON-R4-1, CARBON-R4-2, NEON-R13-1, CARBON-R14-4)."""
    dowel_located: bool | tuple[bool, ...] = True
    """True for 2-pin round+slot+free locating patterns (R3-ST-9); False when all three dowel holes carry torque.
    May be a per-circle tuple of bools matching `dowel_fit` on two-circle CNC parts (L02, L06; NEON-R15-4, CARBON-R15-2)."""
    dowel_torque: bool | None = None
    """Optional override stating whether the dowels carry peak joint torque. Defaults to `not dowel_located`
    (True for 3-pin torque joints, False for 2-pin locating arm joints A02/A11 where screws carry torque);
    set True with `dowel_located=True` for C3's 2-pin round+slot torque-carrying fallback (CARBON-R14-1, CARBON-R15-2)."""
    critical_callouts: tuple[tuple[str, str, str], ...] = ()
    """Explicit (feature, dimension_and_tolerance, location) rows emitted onto a 2D CNC callout PDF alongside any
    dowel_fit/reamed rows (e.g. A03/A07 ±0.05 mm EL05 stacks and L10/L11/X12 tapped threads; NEON-R5-3)."""
    tolerance_tier: str = ""
    """Optional JLCCNC checkout tolerance tier override for the 2D callout PDF banner (defaults to ±0.02 mm when
    dowel_fit is set, ±0.05 mm when ±0.05 callouts are present, or ISO 2768-m length-banded general tolerance for
    thread-only drawings)."""

    @property
    def dowel_located_flags(self) -> tuple[bool, ...]:
        """Per-circle located flags aligned 1-to-1 with `self.dowel_fit`."""
        if isinstance(self.dowel_located, bool):
            return (self.dowel_located,) * len(self.dowel_fit)
        return self.dowel_located

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"Part.id must be a non-empty str, got {self.id!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Part.name must be a non-empty str, got {self.name!r} ({self.id!r})")
        if not isinstance(self.link, str) or not self.link.strip():
            raise ValueError(f"Part.link must be a non-empty str, got {self.link!r} ({self.id!r})")
        if not isinstance(self.material, str) or self.material not in DENSITY_KG_PER_MM3:
            raise ValueError(
                f"{self.id}: unknown material {self.material!r} (expected one of {sorted(DENSITY_KG_PER_MM3)})"
            )
        if self.process not in _VALID_PROCESSES:
            raise ValueError(f"Part.process must be one of {_VALID_PROCESSES}, got {self.process!r} ({self.id!r})")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise ValueError(f"Part.count must be a positive int, got {self.count!r} ({self.id!r})")
        if not isinstance(self.sided, bool):
            raise ValueError(f"Part.sided must be bool, got {self.sided!r} ({self.id!r})")
        if not isinstance(self.notes, tuple) or not all(isinstance(n, str) for n in self.notes):
            raise ValueError(f"{self.id}: Part.notes must be tuple[str, ...], got {type(self.notes).__name__}")
        if not isinstance(self.reamed, tuple):
            raise ValueError(f"{self.id}: Part.reamed must be tuple[float, ...], got {type(self.reamed).__name__}")
        if not isinstance(self.dowel_fit, tuple):
            raise ValueError(
                f"{self.id}: Part.dowel_fit must be tuple[float, ...], got {type(self.dowel_fit).__name__}"
            )
        if not isinstance(self.critical_callouts, tuple) or not all(
            isinstance(r, tuple) and len(r) == 3 and all(isinstance(c, str) for c in r)
            for r in self.critical_callouts
        ):
            raise ValueError(f"{self.id}: Part.critical_callouts must be tuple[tuple[str, str, str], ...]")
        if not isinstance(self.tolerance_tier, str) or self.tolerance_tier not in _VALID_TOLERANCE_TIERS:
            raise ValueError(
                f"{self.id}: Part.tolerance_tier must be one of {_VALID_TOLERANCE_TIERS}, got {self.tolerance_tier!r}"
            )
        if self.tolerance_tier and self.process != "cnc":
            raise ValueError(
                f"{self.id}: Part.tolerance_tier {self.tolerance_tier!r} is only valid on CNC parts "
                f"(got process={self.process!r})"
            )
        if self.dowel_fit and self.tolerance_tier not in ("", "±0.02 mm"):
            raise ValueError(
                f"{self.id}: dowelled CNC part requires '±0.02 mm' tolerance tier, cannot set "
                f"tolerance_tier={self.tolerance_tier!r}"
            )
        if isinstance(self.dowel_located, bool):
            flags = (self.dowel_located,) * len(self.dowel_fit)
        elif (
            isinstance(self.dowel_located, tuple)
            and len(self.dowel_located) == len(self.dowel_fit)
            and len(self.dowel_fit) > 0
            and all(isinstance(v, bool) for v in self.dowel_located)
        ):
            flags = self.dowel_located
        else:
            raise ValueError(
                f"Part.dowel_located must be bool or tuple[bool, ...] matching dowel_fit, "
                f"got {self.dowel_located!r} for dowel_fit={self.dowel_fit!r} ({self.id!r})"
            )
        if self.dowel_torque is not None and not isinstance(self.dowel_torque, bool):
            raise ValueError(f"Part.dowel_torque must be bool or None, got {self.dowel_torque!r} ({self.id!r})")
        reamed_vals: list[float] = []
        for d in self.reamed:
            reamed_vals.append(_check_finite("reamed diameter", d, positive=True))
        if len(set(reamed_vals)) != len(reamed_vals):
            raise ValueError(f"{self.id}: duplicate diameters in Part.reamed {self.reamed!r}")
        for d, loc in zip(self.dowel_fit, flags, strict=True):
            val = _check_finite("dowel_fit diameter", d, positive=True)
            if val not in HOLE_F7:
                raise ValueError(f"{self.id}: unknown dowel_fit diameter {val:g} mm (expected one of {sorted(HOLE_F7)})")
            if loc and val not in LOCATING_SLOT_WIDTH:
                raise ValueError(f"{self.id}: no locating slot width defined for dowel_fit diameter {val:g} mm")
        if self.dowel_fit and self.process not in ("cnc", "laser", "sheet"):
            raise ValueError(f"{self.id}: dowel_fit is only supported for cnc/laser/sheet parts, got {self.process!r}")
        if self.process != "cnc" and self.dowel_fit:
            if len(set(flags)) > 1:
                raise ValueError(f"{self.id}: non-CNC part cannot mix located and 3-pin dowel_located flags {flags!r}")
            if not set(self.reamed).isdisjoint(self.dowel_fit):
                overlap = sorted(set(self.reamed) & set(self.dowel_fit))
                raise ValueError(
                    f"{self.id}: non-CNC part cannot overlap reamed and dowel_fit diameters {overlap} "
                    "(plug_bores would plug the H7 reamed bores too)"
                )
        if self.dowel_torque is not None:
            if not self.dowel_fit:
                raise ValueError(f"{self.id}: dowel_torque requires dowel_fit to be set")
            if any(not loc for loc in flags) and not self.dowel_torque:
                raise ValueError(f"{self.id}: 3-pin dowel patterns (dowel_located=False) must carry torque")

    @property
    def fab_solid(self) -> cq.Shape:
        """As-cut fabrication solid exported to STEP and DXF: identical to `solid` except H7 bores (and CNC round F7
        dowel bores) are modeled REAM_STOCK undersize for bench reaming, while laser/sheet match-drilled dowel bores
        are plugged solid so they are transfer-drilled and match-reamed on assembly using the un-reamed CNC adapter
        as the guide (NEON-R4-2, CARBON-R4-1, NEON-R13-1, OPUS-R13-2, CARBON-R14-1, CARBON-R14-4, CARBON-R15-4)."""
        solid = self.solid
        if self.process != "cnc" and self.dowel_fit:
            located = self.dowel_located_flags[0]
            circle_counts = Counter(self.dowel_fit)
            expected = dict(circle_counts) if located else {d: 3 * n for d, n in circle_counts.items()}
            solid = plug_bores(solid, self.dowel_fit, expected_counts=expected, located=located)
            return undersize_bores(solid, self.reamed, REAM_STOCK) if self.reamed else solid
        targets = (*self.reamed, *self.dowel_fit)
        if not targets:
            return solid
        dowel_bores: Counter[float] = Counter()
        loc_counts: dict[float, int] = {d: 0 for d in set(self.dowel_fit)}
        for d, loc in zip(self.dowel_fit, self.dowel_located_flags, strict=True):
            dowel_bores[d] += 1 if loc else 3
            if loc:
                loc_counts[d] += 1
        expected_counts = {d: n for d, n in dowel_bores.items() if d not in self.reamed}
        min_counts = {d: n + 1 for d, n in dowel_bores.items() if d in self.reamed}
        result = undersize_bores(
            solid,
            targets,
            REAM_STOCK,
            expected_counts=expected_counts or None,
            min_counts=min_counts or None,
        )
        if loc_counts:
            verify_located_dowel_features(solid, loc_counts)
        return result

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
        if not isinstance(self.spec, str) or not self.spec.strip():
            raise ValueError(f"Fastener.spec must be a non-empty str, got {self.spec!r}")
        if not isinstance(self.use, str) or not self.use.strip():
            raise ValueError(f"Fastener.use must be a non-empty str, got {self.use!r}")
        if not isinstance(self.sided, bool):
            raise ValueError(f"Fastener.sided must be bool, got {self.sided!r} ({self.use!r})")
        if not isinstance(self.loose, bool):
            raise ValueError(f"Fastener.loose must be bool, got {self.loose!r} ({self.use!r})")
        if self.order is not None and (
            isinstance(self.order, bool) or not isinstance(self.order, int) or self.order not in _VALID_ORDERS
        ):
            raise ValueError(f"Fastener.order must be None or one of {_VALID_ORDERS}, got {self.order!r} ({self.use!r})")
        if self.on is not None and (not isinstance(self.on, str) or not self.on.strip()):
            raise ValueError(f"Fastener.on must be None or a non-empty str, got {self.on!r} ({self.use!r})")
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
            spec_str = str(self.spec)
            spec_low = spec_str.lower()
            typed_no_lock = isinstance(self.spec, FastenerSpec) and (
                self.spec.nut in ("nyloc", "plain", "nylon") or self.spec.material == "nylon"
            )
            str_no_lock = (
                "nyloc" in spec_low
                or "nylon" in spec_low
                or bool(_NO_THREADLOCKER_NUT_RE.search(spec_str))
            )
            if (typed_no_lock or str_no_lock) and self.threadlocker != "none":
                raise ValueError(
                    f"nyloc/plain/nylon-nut or nylon screw Fastener must use threadlocker='none', "
                    f"got {self.threadlocker!r} ({self.use!r})"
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
