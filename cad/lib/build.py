"""Geometry helpers every part script shares: plates, fastener holes, actuator interfaces.

All coordinates are millimetres in a link frame (see spec.robot). An actuator is placed by a 4x4
`frame` that maps its canonical frame (spec.actuators) into the link frame, and every hole that mates
with it is cut from that same frame, so a bracket cannot disagree with the actuator it holds.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_REVERSED

from cad.lib import vendor
from cad.lib.vendor import exact_box as exact_box
from spec.actuators import Actuator, BoltCircle

Vec = tuple[float, float, float]
Circle = tuple[float, float, float]
"""(u, v, radius) in a plate's own 2D axes."""


class FastenerSpec(str):
    """Fastener specification string carrying the computed nominal length, thread, size, washer count, and structured
    hardware metadata directly from the sizing helper, so callers and mass calculations never re-parse generated
    strings with regex or .split() (OPUS-R3-8, OPUS-R4-5, CARBON-R5-3, OPUS-R5-4)."""

    length: int | float
    washers: int
    thread: str
    size: str
    kind: str
    standard: str
    material: str
    nut: str | None
    head_dia: float | None
    diameter: float | None
    stack_tol: float | None

    def __new__(
        cls,
        spec: str,
        *,
        length: int | float,
        washers: int = 0,
        thread: str = "",
        size: str = "",
        kind: str = "screw",
        standard: str = "",
        material: str = "steel",
        nut: str | None = None,
        head_dia: float | None = None,
        diameter: float | None = None,
        stack_tol: float | None = None,
    ) -> FastenerSpec:
        obj = super().__new__(cls, spec)
        obj.length = length
        obj.washers = washers
        obj.thread = thread
        obj.size = size or (f"{thread}x{length}" if thread else "")
        obj.kind = kind
        obj.standard = standard
        obj.material = material
        obj.nut = nut
        obj.head_dia = head_dia
        obj.diameter = diameter
        obj.stack_tol = stack_tol
        return obj

    @property
    def washer_label(self) -> str:
        """Human-readable DIN 125 washer stack description (empty when washers == 0)."""
        if self.washers <= 0:
            return ""
        words = {1: "a", 2: "two", 3: "three", 4: "four"}
        n = words.get(self.washers, str(self.washers))
        return f"{n} DIN 125 washer{'s' if self.washers > 1 else ''}"


@dataclass(frozen=True)
class Screw:
    clearance: float
    tap_drill: float
    countersink: float
    """Cut diameter for a 90° flat head, ISO 10642."""
    head: float
    """Counterbore diameter for a socket head cap screw, ISO 4762."""
    head_height: float


SCREWS: dict[str, Screw] = {
    "M2": Screw(2.4, 1.6, 4.4, 4.4, 2.0),
    "M2.5": Screw(2.9, 2.05, 5.6, 5.0, 2.5),
    "M3": Screw(3.4, 2.5, 6.9, 6.0, 3.0),
    "M4": Screw(4.5, 3.3, 9.2, 7.6, 4.0),
    "M5": Screw(5.5, 4.2, 11.5, 9.2, 5.0),
    "M6": Screw(6.6, 5.0, 13.8, 10.8, 6.0),
    "M8": Screw(9.0, 6.8, 17.9, 14.0, 8.0),
}
STANDARD_LENGTHS = (6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60)


@dataclass(frozen=True)
class Cone:
    major: float
    depth: float


VENDOR_CONES: dict[str, Cone] = {"M3": Cone(6.0, 1.35), "M4": Cone(8.0, 1.93), "M8": Cone(16.0, 3.94)}
"""SendCutSend's countersinking service: one 90 degree cone per screw size, major diameter and depth, mm
(sendcutsend.com/guidelines/countersinking, as read in the Fable r3 structure review). A part they countersink is cut
to one of these, not to the ISO 10642 cut size in SCREWS (R3-ST-4). tests/test_countersinks.py holds it."""
VENDOR_CONE_MINOR = {"M3": 3.18, "M4": 4.04, "M8": 8.00}
"""The hole SendCutSend leaves under each cone, mm: their service resizes a countersunk hole to this whatever the DXF
draws (ours draw the clearance holes 3.4, 4.5 and 9.0). An M4 screw's thread is at most 3.98 mm, so it passes with
0.03 mm a side: docs/build.md section 3 has every M4 tried through X01 into the RS03 by hand on arrival, and the holes
opened to 4.5 mm if one binds. Same page, as read in the Fable r4 structure review (R4-ST-7)."""
VENDOR_CONE_PART_MAX = (14.0, 46.0)
"""The largest part SendCutSend countersinks, inches (same page). S02 is 360 mm square, 14.17 in, so its cones are hand
work like S01's."""
ISO_10642_HEAD = {"M3": 6.72, "M4": 8.96, "M5": 11.2, "M6": 13.44, "M8": 17.92}
"""ISO 10642 flat head, theoretical head diameter, mm: the widest a head can be at the face."""
ISO_10642_HEAD_MIN = {"M3": 5.54, "M4": 7.53, "M5": 9.43, "M6": 11.34, "M8": 15.24}
"""ISO 10642 flat head, smallest actual head diameter, mm: such a head sits deepest in its cone."""


def head_seat(thread: str, major: float) -> float:
    """How far under the face an ISO 10642 head sits in a 90 degree cone `major` mm across. Negative: it stands proud."""
    _check_thread(thread)
    if thread not in ISO_10642_HEAD:
        raise ValueError(f"no ISO 10642 flat head defined for thread {thread!r}")
    major = _check_finite("major", major, positive=True)
    return (major - ISO_10642_HEAD[thread]) / 2.0


def thread_diameter(thread: str) -> float:
    _check_thread(thread)
    return float(thread[1:])


WASHER_THICKNESS = {"M2": 0.3, "M3": 0.5, "M4": 0.8, "M5": 1.0, "M6": 1.6, "M8": 1.6}
"""DIN 125 / ISO 7089 plain washers, nominal thickness h, mm."""
WASHER_TOL = {"M2": 0.05, "M3": 0.05, "M4": 0.10, "M5": 0.10, "M6": 0.20, "M8": 0.20}
"""±mm thickness tolerance on a DIN 125 / ISO 7089 plain washer (OPUS-R9-4)."""
STACK_TOLERANCE = 0.05
"""mm either way on a machined stack under a screw head into a shallow blind thread (A03, A07): called in their notes."""
ISO_2768_M_TOL = 0.10
"""±mm ISO 2768-1 Table 1 class `m` linear tolerance for CNC features up to 6.0 mm (use `iso_2768_m_tol(dim_mm)` for
any feature thickness so >6..30 mm features get ±0.20 mm; CARBON-R7-3, CARBON-R12-1, NEON-R12-1)."""
DEFAULT_MIN_FULL_PITCHES = 2.5
"""Minimum worst-case full-thread engagement (pitches past ISO 4753's POINT_PITCHES chamfer) at -js15 (unless
`sort_length=True`), +stack_tol, and +WASHER_TOL (when washered) for standard full-depth blind-hole fits (CARBON-R7-1)."""
RS_M4_OUTPUT_TORQUE = 1.3
"""N·m for ISO 4762 socket-head M4 screws into robot RS02/RS03/RS06 outputs (L01, L02, L06, A02): at wet-Loctite
K_STRIP_SOCKET=0.14, 2.32 kN preload stays <= 0.68x conservative 6061-T6 worst-case thread-strip strength across every
socket-head robot output (including L06+L12->RS06 ankle at 3.40 kN and L02->RS03 roll at 3.57 kN; OPUS-R10-2)."""
A01_OUTPUT_TORQUE = 1.8
"""N·m for the six ISO 10642 90° M4x16 flat-head screws on undowelled A01+A10 -> RS02 shoulder pitch output (no dowels):
under VDI 2230 conical 90° flat-head bounds K_csk = 0.175..0.28, 2.57 kN strip-bound preload stays at 0.61x (<= 0.70x)
of A01's 4.24 kN worst-case strip load, while 1.61 kN dry-cone preload holds 17.4 N·m of friction (> RS02 17.0 N·m peak
and 1.93x >= 1.5x the 9.0 N·m ARM_TORQUE_LIMIT['RS02']; NEON-R11-1, OPUS-R11-1)."""
RS00_OUTPUT_TORQUE = 0.4
"""N·m for ISO 4762 socket-head M3 screws into RS00 5 mm deep outputs (robot + bench X12): at K_STRIP_SOCKET=0.14,
952 N preload stays <= 0.69x worst-case 6061-T6 strip even on W06's four-part wheel stack (1.39 kN) and <= 0.42x on
bench X12 (2.27 kN); at K_CLAMP_SOCKET=0.20, 667 N preload delivers 8.1 N·m friction torque (> 2.2x RS00 3.6 N·m stall;
OPUS-R10-2)."""
M3_HOUSING_TORQUE = 1.0
"""N·m for ISO 10642 M3 flat-head screws into 8+ mm deep actuator housings (RS02, RS06, EL05, including bench rings
X07/X09): under conical K_csk = 0.175..0.28, 1.90 kN strip-bound preload stays <= 0.50x worst-case strip on robot
brackets and <= 0.39x on bench rings X07/X09; dry-cone 1.19 kN preload holds >= 58.6 N·m friction on RS02/RS06 and
13.7 N·m on EL05 (> peak on every model; OPUS-R8-1, OPUS-R10-2, NEON-R11-1, OPUS-R11-1)."""
M4_HOUSING_TORQUE = 2.2
"""N·m for ISO 10642 M4 flat-head screws into robot RS03 8 mm housings (L01, L03): under conical K_csk = 0.175..0.28,
3.14 kN strip-bound preload stays <= 0.55x worst-case 6061-T6 strip load (5.74 kN); dry-cone 1.96 kN preload holds
115.5 N·m friction (> 1.9x RS03 60 N·m peak; OPUS-R8-1, OPUS-R10-2, NEON-R11-1, OPUS-R11-1)."""
RS00_HOUSING_TORQUE = 0.6
"""N·m for ISO 10642 M3 flat-head screws into robot RS00 5 mm deep housings (L10, A03, W05, 6.70 mm CNC walls at
ISO 2768-m ±0.20 mm): under conical K_csk = 0.175..0.28, 1.14 kN strip-bound preload stays at 0.60x worst-case strip
load (1.90 kN <= 0.70x) with 0.53 mm bottoming clearance; dry-cone 714 N preload delivers 16.1 N·m friction across six
screws on the 50 mm bolt circle (> RS00 14.0 N·m peak; bench ring X08 uses BENCH_RS00_HOUSING_TORQUE = 0.35 N·m;
OPUS-R8-1, NEON-R11-1, OPUS-R11-1, CARBON-R12-1, NEON-R12-1)."""
M6_AXLE_TORQUE = 4.0
"""N·m for ISO 4762 M6x16 socket-head idler axles threaded into 6061-T6 leg plates (L04, L09, L11): at K_STRIP_SOCKET
= 0.14, 4.76 kN preload stays at 0.35x (<= 0.70x) of conservative worst-case strip load in 4.064 mm plate (OPUS-R12-2)."""
WASHER_OD = {"M2": 5.0, "M3": 7.0, "M4": 9.0, "M5": 10.0, "M6": 12.0, "M8": 16.0}
"""DIN 125 plain washers, outside diameter d2."""
WASHER_SEAT_CLEARANCE = 0.6
"""A washer goes under a head only where its seat is this much wider than the washer. In a narrower counterbore the
washer rests on the rim, lifts the head and takes the screw's engagement with it (struct S-3)."""
_SOCKET_HEX_S: dict[str, float] = {
    "M2": 1.5,
    "M2.5": 2.0,
    "M3": 2.5,
    "M4": 3.0,
    "M5": 4.0,
    "M6": 5.0,
    "M8": 6.0,
}
"""ISO 4762 hex socket across-flats size s, mm: enforces the physical small-head floor dk > max(d, 2*s/sqrt(3))."""


def _check_finite(name: str, value: float, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if non_negative and value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return float(value)


def iso_2768_m_tol(dim_mm: float) -> float:
    """ISO 2768-1 Table 1 class `m` (medium) linear tolerance (±mm) for CNC feature dimension `dim_mm` (mm).

    Bands: 0.5..6.0 -> ±0.10, >6.0..30.0 -> ±0.20, >30.0..120.0 -> ±0.30, >120.0..400.0 -> ±0.50,
    >400.0..1000.0 -> ±0.80, >1000.0..2000.0 -> ±1.20, >2000.0..4000.0 -> ±2.00 (CARBON-R12-1, NEON-R12-1).
    """
    dim_mm = _check_finite("dim_mm", dim_mm, positive=True)
    if dim_mm < 0.5:
        raise ValueError(f"ISO 2768-1 Table 1 class m applies from 0.5 mm upward, got {dim_mm:g} mm")
    for top, tol in (
        (6.0, 0.10),
        (30.0, 0.20),
        (120.0, 0.30),
        (400.0, 0.50),
        (1000.0, 0.80),
        (2000.0, 1.20),
        (4000.0, 2.00),
    ):
        if dim_mm <= top + 1e-9:
            return tol
    raise ValueError(f"ISO 2768-1 Table 1 class m applies up to 4000 mm, got {dim_mm:g} mm")


def astm_b209_plate_tol(thickness_mm: float) -> float:
    """ASTM B209 Table 3 thickness tolerance (±mm) for laser-cut aluminum sheet/plate stock (<= 36 in. width).

    Used as the default `plate_tol` whenever `body_screw` / `rear_screw` takes a SendCutSend vendor `cone`
    (NEON-R13-5): never silently falls back to CNC ±0.10 mm ISO 2768-m tolerance on rolled laser stock.
    """
    thickness_mm = _check_finite("thickness_mm", thickness_mm, positive=True)
    if thickness_mm < 0.5:
        raise ValueError(f"ASTM B209 sheet thickness must be >= 0.5 mm, got {thickness_mm:g} mm")
    inch = 25.4
    for top_in, tol_in in (
        (0.125, 0.005),
        (0.160, 0.006),
        (0.190, 0.007),
        (0.250, 0.012),
        (0.375, 0.015),
        (0.500, 0.025),
        (0.750, 0.030),
    ):
        if thickness_mm <= top_in * inch + 1e-6:
            return tol_in * inch
    raise ValueError(f"ASTM B209 laser stock table applies up to 0.750 in. (19.05 mm), got {thickness_mm:g} mm")


def _check_thread(thread: str) -> str:
    if not isinstance(thread, str) or thread not in PITCH or thread not in SCREWS:
        raise ValueError(f"unknown thread {thread!r}")
    return thread


def _check_socket_head_dia(thread: str, head_dia: float) -> float:
    _check_thread(thread)
    head_dia = _check_finite("head_dia", head_dia, positive=True)
    d = float(thread[1:])
    s = _SOCKET_HEX_S[thread]
    min_dk = max(d, 2.0 * s / math.sqrt(3.0))
    if head_dia <= min_dk:
        raise ValueError(
            f"invalid head_dia {head_dia:g} mm for {thread} ISO 4762 socket head (must exceed {min_dk:.2f} mm)"
        )
    return head_dia


def screw_fit(
    thread: str,
    grip: float,
    depth: float,
    washer_allowed: bool,
    min_engagement_diameters: float = 1.0,
    stack_tol: float = 0.0,
    min_full_pitches: float | None = None,
    sort_length: bool = False,
    require_washer: bool = False,
) -> tuple[int, bool]:
    """Longest standard screw, with or without a washer, that grips `grip`, stops BOTTOM_CLEARANCE short of a blind hole
    at nominal, cannot bottom at the longest js15 screw on the thinnest stack (`stack_tol`), and retains at least
    `min_full_pitches` full thread pitches past ISO 4753's `POINT_PITCHES` chamfer on the thickest stack (CARBON-R7-1).
    Pass `require_washer=True` when the head bears on printed plastic or another low-bearing-strength surface so a DIN 125
    washer cannot be silently dropped for extra thread engagement."""
    _check_thread(thread)
    if not isinstance(washer_allowed, bool):
        raise ValueError(f"washer_allowed must be bool, got {washer_allowed!r}")
    if not isinstance(sort_length, bool):
        raise ValueError(f"sort_length must be bool, got {sort_length!r}")
    if not isinstance(require_washer, bool):
        raise ValueError(f"require_washer must be bool, got {require_washer!r}")
    if require_washer:
        if not washer_allowed:
            raise ValueError(f"{thread}: require_washer=True conflicts with washer_allowed=False")
        if thread not in WASHER_THICKNESS:
            raise ValueError(f"{thread}: no DIN 125 washer defined for require_washer=True")
    grip = _check_finite("grip", grip, non_negative=True)
    depth = _check_finite("depth", depth, positive=True)
    min_engagement_diameters = _check_finite(
        "min_engagement_diameters", min_engagement_diameters, non_negative=True
    )
    stack_tol = _check_finite("stack_tol", stack_tol, non_negative=True)
    if min_full_pitches is None:
        min_full_pitches = DEFAULT_MIN_FULL_PITCHES if min_engagement_diameters >= 1.0 else 0.0
    else:
        min_full_pitches = _check_finite("min_full_pitches", min_full_pitches, non_negative=True)
    pitch = PITCH[thread]
    best: tuple[float, int, bool] | None = None
    nominal_hits: list[tuple[float, int, float]] = []
    bottom_ok: list[tuple[float, int, float, float]] = []
    if require_washer:
        washer_options: tuple[bool, ...] = (True,)
    else:
        washer_options = (False, True) if (washer_allowed and thread in WASHER_THICKNESS) else (False,)
    for washer in washer_options:
        stack = grip + (WASHER_THICKNESS[thread] if washer else 0.0)
        tol = stack_tol + (WASHER_TOL[thread] if washer else 0.0)
        for length in STANDARD_LENGTHS:
            engagement = length - stack
            if (
                engagement < min_engagement_diameters * thread_diameter(thread) - 1e-6
                or engagement > depth - BOTTOM_CLEARANCE + 1e-6
            ):
                continue
            nominal_hits.append((engagement, length, stack - tol))
            if engagement + length_tolerance(length) + tol > depth - MIN_BOTTOM_GAP + 1e-6:
                continue
            short_tol = 0.0 if sort_length else length_tolerance(length)
            min_full = engagement - short_tol - tol - POINT_PITCHES * pitch
            bottom_ok.append((min_full, length, stack + tol, engagement))
            if min_full < min_full_pitches * pitch - 1e-6:
                continue
            if best is None or engagement > best[0]:
                best = (engagement, length, washer)
    if best is None:
        if bottom_ok:
            actual_mm, cand_len, max_stack, _ = max(bottom_ok, key=lambda item: item[0])
            req_mm = min_full_pitches * pitch
            raise ValueError(
                f"{thread}: {'a sorted ' if sort_length else ''}{thread}x{cand_len} on a {max_stack:.2f} mm stack "
                f"leaves only {actual_mm:.2f} mm ({actual_mm / pitch:.2f}P < {min_full_pitches:g}P, {req_mm:.2f} mm "
                f"required) of worst-case full thread in {depth} mm of thread"
            )
        if nominal_hits:
            _, cand_len, min_stack = max(nominal_hits, key=lambda item: item[0])
            raise ValueError(
                f"{thread}: the longest {thread}x{cand_len} on a {min_stack:.2f} mm stack bottoms in {depth} mm of thread"
            )
        raise ValueError(
            f"{thread}: no standard screw engages {min_engagement_diameters} diameters "
            f"(>= {min_full_pitches:g}P worst-case full thread) with grip {grip:.1f} (±{stack_tol:.2f}) and depth {depth}"
        )
    return best[1], best[2]


def head_sink(thread: str, cone: str | None) -> float:
    """How much deeper than `seated_grip` assumes the smallest ISO 10642 head sits, mm. `seated_grip` seats the
    theoretical head in a vendor cone and takes a head in the ISO cut cone as flush with the face."""
    _check_thread(thread)
    if thread not in ISO_10642_HEAD or thread not in ISO_10642_HEAD_MIN:
        raise ValueError(f"no ISO 10642 flat head defined for thread {thread!r}")
    if cone is not None and cone not in VENDOR_CONES:
        raise ValueError(f"unknown vendor cone {cone!r}")
    if cone is None:
        return (SCREWS[thread].countersink - ISO_10642_HEAD_MIN[thread]) / 2.0
    return (ISO_10642_HEAD[thread] - ISO_10642_HEAD_MIN[thread]) / 2.0


def flat_head_reach(
    thread: str, length: int, grip: float, cone: str | None, plate_tol: float = ISO_2768_M_TOL
) -> float:
    """The deepest a flat head's point can reach into the thread, mm: the smallest head the standard allows on the
    longest screw its length tolerance allows through a plate at `-plate_tol` (R4-ST-5, Deep-W2 MIN-6, CARBON-R7-3)."""
    _check_thread(thread)
    length_f = _check_finite("length", length, positive=True)
    grip = _check_finite("grip", grip, non_negative=True)
    plate_tol = _check_finite("plate_tol", plate_tol, non_negative=True)
    return length_f + length_tolerance(length_f) - (grip - plate_tol) + head_sink(thread, cone)


def flat_head(
    thread: str,
    grip: float,
    depth: float,
    min_engagement_diameters: float = 1.0,
    cone: str | None = None,
    plate_tol: float = ISO_2768_M_TOL,
    through: bool = False,
    min_full_pitches: float | None = None,
) -> FastenerSpec:
    """The longest standard flat head that engages `min_engagement_diameters`, stops BOTTOM_CLEARANCE short of a blind
    thread's depth at nominal, retains at least MIN_BOTTOM_GAP as the smallest head on the longest screw on a thin
    plate, and keeps at least `min_full_pitches` full thread pitches past ISO 4753's point chamfer on a thick plate
    (R4-ST-5, Deep-W2 MIN-6, CARBON-R7-3, OPUS-R8-1, NEON-R11-2, CARBON-R11-2). Pass `through=True` for through-tapped
    plates exiting into open air (enforcing the same worst-case short-end full-thread engagement under `plate_tol`,
    `-js15`, `POINT_PITCHES`, and `min_full_pitches`)."""
    _check_thread(thread)
    if thread not in ISO_10642_HEAD or thread not in ISO_10642_HEAD_MIN:
        raise ValueError(f"no ISO 10642 flat head defined for thread {thread!r}")
    if cone is not None and cone not in VENDOR_CONES:
        raise ValueError(f"unknown vendor cone {cone!r}")
    grip = _check_finite("grip", grip, non_negative=True)
    depth = _check_finite("depth", depth, positive=True)
    min_engagement_diameters = _check_finite(
        "min_engagement_diameters", min_engagement_diameters, non_negative=True
    )
    plate_tol = _check_finite("plate_tol", plate_tol, non_negative=True)
    if min_full_pitches is None:
        min_full_pitches = DEFAULT_MIN_FULL_PITCHES if min_engagement_diameters >= 1.0 else 0.0
    else:
        min_full_pitches = _check_finite("min_full_pitches", min_full_pitches, non_negative=True)
    pitch = PITCH[thread]
    if through:
        nominal = [
            length
            for length in STANDARD_LENGTHS
            if min_engagement_diameters * thread_diameter(thread) - 1e-6 <= length - grip <= depth + 1e-6
        ]
        fits = [
            length
            for length in nominal
            if (length - length_tolerance(length)) - (grip + plate_tol) > 0.0
            and (length - length_tolerance(length)) - (grip + plate_tol) - POINT_PITCHES * pitch
            >= min_full_pitches * pitch - 1e-6
        ]
        if not fits:
            if nominal:
                cand = nominal[-1]
                actual_p = ((cand - length_tolerance(cand)) - (grip + plate_tol) - POINT_PITCHES * pitch) / pitch
                raise ValueError(
                    f"{thread}: {thread}x{cand} flat head leaves only {actual_p:.2f}P < {min_full_pitches:g}P "
                    f"worst-case full thread with grip {grip:.2f} (±{plate_tol:.2f}) in {depth} mm of through thread"
                )
            raise ValueError(
                f"{thread}: no standard flat head engages {min_engagement_diameters} diameters "
                f"with grip {grip:.2f} (±{plate_tol:.2f}) in {depth} mm of through thread"
            )
    else:
        nominal_and_bottom = [
            length
            for length in STANDARD_LENGTHS
            if min_engagement_diameters * thread_diameter(thread) - 1e-6
            <= length - grip
            <= depth - BOTTOM_CLEARANCE + 1e-6
            and flat_head_reach(thread, length, grip, cone, plate_tol=plate_tol) <= depth - MIN_BOTTOM_GAP + 1e-6
        ]
        fits = [
            length
            for length in nominal_and_bottom
            if (length - length_tolerance(length)) - (grip + plate_tol) - POINT_PITCHES * pitch
            >= min_full_pitches * pitch - 1e-6
        ]
        if not fits:
            if nominal_and_bottom:
                cand = nominal_and_bottom[-1]
                actual_p = ((cand - length_tolerance(cand)) - (grip + plate_tol) - POINT_PITCHES * pitch) / pitch
                raise ValueError(
                    f"{thread}: {thread}x{cand} flat head leaves only {actual_p:.2f}P < {min_full_pitches:g}P "
                    f"worst-case full thread with grip {grip:.2f} (±{plate_tol:.2f}) in {depth} mm of thread"
                )
            raise ValueError(
                f"{thread}: no standard flat head engages {min_engagement_diameters} diameters "
                f"with grip {grip:.2f} (±{plate_tol:.2f}) and cannot bottom in {depth} mm of thread"
            )
    return FastenerSpec(
        f"ISO 10642 {thread}x{fits[-1]} flat head, 10.9",
        length=fits[-1],
        thread=thread,
        kind="screw",
        standard="ISO 10642",
        stack_tol=plate_tol,
    )


def washer_fits(thread: str, seat: float | None) -> bool:
    """Whether a DIN 125 washer fits a head seat `seat` mm across. None is an open face. A thread with no DIN 125
    entry here gets no washer."""
    _check_thread(thread)
    if seat is not None:
        seat = _check_finite("seat", seat, positive=True)
    if thread not in WASHER_OD:
        return False
    return seat is None or seat >= WASHER_OD[thread] + WASHER_SEAT_CLEARANCE


def socket_head(
    thread: str,
    grip: float,
    depth: float,
    min_engagement_diameters: float = 1.0,
    seat: float | None = None,
    stack_tol: float = 0.0,
    head_dia: float | None = None,
    min_full_pitches: float | None = None,
    sort_length: bool = False,
    require_washer: bool = False,
) -> FastenerSpec:
    """`seat` is the diameter the head sits in, a counterbore's, or None for an open face. A washer is offered only
    where it fits the seat; pass `require_washer=True` when the head bears on printed plastic."""
    _check_thread(thread)
    if not isinstance(require_washer, bool):
        raise ValueError(f"require_washer must be bool, got {require_washer!r}")
    if seat is not None:
        seat = _check_finite("seat", seat, positive=True)
    if head_dia is not None:
        head_dia = _check_socket_head_dia(thread, head_dia)
    length, washer = screw_fit(
        thread,
        grip,
        depth,
        washer_allowed=washer_fits(thread, seat),
        min_engagement_diameters=min_engagement_diameters,
        stack_tol=stack_tol,
        min_full_pitches=min_full_pitches,
        sort_length=sort_length,
        require_washer=require_washer,
    )
    if head_dia is not None:
        base = f"Small-head {thread}x{length} socket head, alloy steel (dk {head_dia:g} mm)"
    else:
        base = f"ISO 4762 {thread}x{length} socket head, 12.9"
    suffix = (", on a DIN 125 washer" if washer else "") + (
        f", sorted to {length}.0 mm or longer" if sort_length else ""
    )
    return FastenerSpec(
        base + suffix,
        length=length,
        washers=int(washer),
        thread=thread,
        kind="screw",
        standard="ISO 4762",
        head_dia=head_dia,
        stack_tol=stack_tol,
    )


def socket_head_on_washers(
    thread: str,
    grip: float,
    depth: float,
    min_engagement_diameters: float = 1.0,
    stack_tol: float = 0.0,
    min_full_pitches: float = 1.0,
) -> FastenerSpec:
    """A socket head on the fewest DIN 125 washers (ISO 7089, the same sizes) that give a standard length a legal fit:
    for a limit so shallow behind a grip so thin that no bare screw has one. Includes `stack_tol` plus `count * WASHER_TOL`
    in both bottoming (`MIN_BOTTOM_GAP`) and worst-case full-thread engagement past ISO 4753's `POINT_PITCHES` point
    (CARBON-R4-3)."""
    _check_thread(thread)
    if thread not in WASHER_THICKNESS or thread not in WASHER_TOL:
        raise ValueError(f"no DIN 125 washer defined for thread {thread!r}")
    grip = _check_finite("grip", grip, non_negative=True)
    depth = _check_finite("depth", depth, positive=True)
    min_engagement_diameters = _check_finite(
        "min_engagement_diameters", min_engagement_diameters, non_negative=True
    )
    stack_tol = _check_finite("stack_tol", stack_tol, non_negative=True)
    min_full_pitches = _check_finite("min_full_pitches", min_full_pitches, non_negative=True)
    for count, stack in enumerate(("", *(f", on {n} DIN 125 washer" for n in ("a", "two", "three", "four")))):
        total_grip = grip + count * WASHER_THICKNESS[thread]
        total_tol = stack_tol + count * WASHER_TOL[thread]
        try:
            length, _ = screw_fit(
                thread,
                total_grip,
                depth,
                False,
                min_engagement_diameters,
                stack_tol=total_tol,
                min_full_pitches=min_full_pitches,
            )
        except ValueError:
            continue
        return FastenerSpec(
            f"ISO 4762 {thread}x{length} socket head, 12.9{stack}{'s' if count > 1 else ''}",
            length=length,
            washers=count,
            thread=thread,
            kind="screw",
            standard="ISO 4762",
            stack_tol=stack_tol,
        )
    raise ValueError(
        f"{thread}: no standard screw fits grip {grip:.1f} (±{stack_tol:.2f}) and depth {depth} on four washers or fewer"
    )


NYLOC_HEIGHT = {"M2": 2.9, "M3": 4.0, "M4": 5.0, "M5": 5.0, "M6": 6.0, "M8": 8.0}
"""ISO 10511 (DIN 985 for M2) nylon-insert lock nuts, height m max."""
NUT_HEIGHT = {"M2": 1.6, "M2.5": 2.0, "M3": 2.4, "M4": 3.2, "M5": 4.7, "M6": 5.2, "M8": 6.8}
"""ISO 4032 plain hex nuts, height m max."""
PITCH = {"M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25}
"""ISO 261 coarse thread pitch."""
NYLOC_TORQUE = {"M3": 1.0, "M4": 2.2}
"""N·m for the sheet-metal through-bolts, an ISO 7380 button head with a nylon-insert nut (R4-ST-2): about 80% of the
torque docs/build.md section 4 gives a socket head of the same thread into an actuator, because a button head's hex
socket is a size smaller and rounds out first. The nut's prevailing torque is inside the figure."""
NUT_RUN_OUT = 2
"""Pitches a bolt stands out past a nylon-insert nut, so the insert grips full thread."""


def through_bolt(
    thread: str,
    grip: float,
    washer_under_nut: bool = True,
    head: str = "button",
    nut: str = "nyloc",
    washer_under_head: bool = False,
    grade: str = "10.9",
) -> FastenerSpec:
    """The shortest standard screw that clamps `grip` with a nut (`nyloc` or `plain`) and stands NUT_RUN_OUT pitches out
    past it: an ISO 7380 button head, an ISO 4762 socket head, an ISO 7045 pan head, or with `head="flat"` an ISO 10642
    flat head sunk flush (its length includes the head, so `grip` is the whole stack from the countersunk face)."""
    _check_thread(thread)
    grip = _check_finite("grip", grip, non_negative=True)
    if grade not in {"8.8", "10.9", "12.9"}:
        raise ValueError(f"unknown fastener grade {grade!r} (expected one of ['10.9', '12.9', '8.8'])")
    kinds = {
        "button": f"ISO 7380 {{t}}x{{n}} button head, {grade}",
        "flat": f"ISO 10642 {{t}}x{{n}} flat head, {grade}",
        "socket": f"ISO 4762 {{t}}x{{n}} socket head, {grade}",
        "pan": "ISO 7045 {t}x{n} pan head",
    }
    head_standards = {
        "button": "ISO 7380",
        "flat": "ISO 10642",
        "socket": "ISO 4762",
        "pan": "ISO 7045",
    }
    head_threads = {
        "button": {"M3", "M4", "M5", "M6", "M8"},
        "flat": set(ISO_10642_HEAD),
        "socket": set(SCREWS),
        "pan": {"M2", "M2.5", "M3", "M4", "M5"},
    }
    if head not in kinds:
        raise ValueError(f"unknown head style {head!r} (expected one of {sorted(kinds)})")
    if thread not in head_threads[head]:
        raise ValueError(f"{head_standards[head]} {head} head does not support thread {thread!r}")
    nut_heights = {"nyloc": NYLOC_HEIGHT, "plain": NUT_HEIGHT}
    if nut not in nut_heights:
        raise ValueError(f"unknown nut style {nut!r} (expected one of {sorted(nut_heights)})")
    if thread not in nut_heights[nut]:
        raise ValueError(f"no {nut} nut defined for thread {thread!r}")
    nut_labels = {"nyloc": f"with {thread} nyloc nut", "plain": f"with {thread} nut"}
    washers = int(bool(washer_under_nut)) + int(bool(washer_under_head))
    if washers > 0 and thread not in WASHER_THICKNESS:
        raise ValueError(f"no DIN 125 washer defined for thread {thread!r}")
    stack = grip + (washers * WASHER_THICKNESS[thread] if washers else 0.0) + nut_heights[nut][thread]
    for length in STANDARD_LENGTHS:
        if length - length_tolerance(length) - stack >= NUT_RUN_OUT * PITCH[thread] - 1e-6:
            if washers == 2:
                washer_note = ", two DIN 125 washers"
            elif washer_under_nut:
                washer_note = ", DIN 125 washer under the nut"
            elif washer_under_head:
                washer_note = ", DIN 125 washer under the head"
            else:
                washer_note = ""
            return FastenerSpec(
                f"{kinds[head].format(t=thread, n=length)}, {nut_labels[nut]}{washer_note}",
                length=length,
                washers=washers,
                thread=thread,
                kind="screw",
                standard=head_standards[head],
                nut=nut,
            )
    raise ValueError(f"{thread}: no standard length runs through a nut with {grip:.1f} mm of grip")


def self_tapping(thread: str, grip: float, min_depth: float, max_depth: float) -> FastenerSpec:
    """The longest standard self-tapping pan head that clamps `grip`, engages at least `min_depth` in plastic, and
    stops clear of `max_depth` at nominal and worst-case js15."""
    _check_thread(thread)
    if thread not in {"M2", "M2.5", "M3", "M4", "M5"}:
        raise ValueError(f"ISO 7045 self-tapping pan head does not support thread {thread!r}")
    grip = _check_finite("grip", grip, non_negative=True)
    min_depth = _check_finite("min_depth", min_depth, positive=True)
    max_depth = _check_finite("max_depth", max_depth, positive=True)
    if min_depth > max_depth:
        raise ValueError(f"min_depth ({min_depth:g}) cannot exceed max_depth ({max_depth:g})")
    fits = [
        length
        for length in STANDARD_LENGTHS
        if min_depth - 1e-6 <= length - grip <= max_depth - 0.5 + 1e-6
        and length + length_tolerance(length) - grip <= max_depth + 1e-6
    ]
    if not fits:
        raise ValueError(f"{thread}: no self-tapping screw fits grip {grip:.2f} into {min_depth:.1f}..{max_depth:.1f} mm")
    return FastenerSpec(
        f"{thread}x{fits[-1]} self-tapping pan head",
        length=fits[-1],
        thread=thread,
        kind="screw",
        standard="ISO 7045",
    )


def axle_screw(
    thread: str, grip: float, plate: float, clearance: float, run_out: float = NUT_RUN_OUT
) -> FastenerSpec:
    """The shortest standard ISO 4762 12.9 socket head that passes `grip` (bearing and shims), runs through the whole
    tapped `plate` plus `run_out` pitches at shortest js15, and stays 0.5 mm short of `clearance` behind `plate` at
    longest js15."""
    _check_thread(thread)
    grip = _check_finite("grip", grip, non_negative=True)
    plate = _check_finite("plate", plate, positive=True)
    clearance = _check_finite("clearance", clearance, positive=True)
    run_out = _check_finite("run_out", run_out, non_negative=True)
    fits = [
        length
        for length in STANDARD_LENGTHS
        if length - length_tolerance(length) - grip >= plate + run_out * PITCH[thread] - 1e-6
        and length + length_tolerance(length) - grip - plate <= clearance - 0.5 + 1e-6
    ]
    if not fits:
        raise ValueError(
            f"{thread}: no standard axle screw fits grip {grip:.2f}, plate {plate:.2f}, clearance {clearance:.2f} mm"
        )
    return FastenerSpec(
        f"ISO 4762 {thread}x{fits[0]} socket head, 12.9",
        length=fits[0],
        thread=thread,
        kind="screw",
        standard="ISO 4762",
    )


def nylon_spacer(thread: str, length: float) -> FastenerSpec:
    """Standard unthreaded PA66 nylon spacer for `thread` hardware, `length` mm long (Audit 2026-12-07, NEON-1)."""
    _check_thread(thread)
    length = _check_finite("length", length, positive=True)
    return FastenerSpec(
        f"{thread} unthreaded nylon spacer, {length:g} mm",
        length=length,
        thread=thread,
        size=f"{thread} x {length:g} mm",
        kind="spacer",
        material="nylon",
    )


def aluminum_spacer(thread: str, length: float) -> FastenerSpec:
    """Standard unthreaded 6061 aluminum spacer for `thread` hardware, `length` mm long (Audit 2026-12-07, NEON-2)."""
    _check_thread(thread)
    length = _check_finite("length", length, positive=True)
    return FastenerSpec(
        f"{thread} unthreaded aluminum spacer, {length:g} mm",
        length=length,
        thread=thread,
        size=f"{thread} x {length:g} mm",
        kind="spacer",
        material="aluminum",
    )


def nylon_through_bolt(thread: str, grip: float) -> FastenerSpec:
    """Shortest standard PA66 nylon pan-head screw and nylon hex nut that clamps `grip` and stands at least
    NUT_RUN_OUT pitches past the nut even at shortest js15 screw length (zero blind-thread bottoming risk, NEON-1)."""
    _check_thread(thread)
    if thread not in {"M2", "M2.5", "M3", "M4", "M5"}:
        raise ValueError(f"ISO 7045 nylon pan head does not support thread {thread!r}")
    grip = _check_finite("grip", grip, non_negative=True)
    if thread not in NUT_HEIGHT:
        raise ValueError(f"no nylon hex nut defined for thread {thread!r}")
    stack = grip + NUT_HEIGHT[thread]
    for length in STANDARD_LENGTHS:
        if length - length_tolerance(length) - stack >= NUT_RUN_OUT * PITCH[thread] - 1e-6:
            return FastenerSpec(
                f"{thread}x{length} nylon pan head, with {thread} nylon nut",
                length=length,
                thread=thread,
                kind="screw",
                standard="ISO 7045",
                material="nylon",
                nut="nylon",
            )
    raise ValueError(f"{thread}: no standard nylon screw runs through a nut with {grip:.2f} mm of grip")


def zero_pin(diameter: float, paths: Sequence[float], grip: float = 4.0) -> FastenerSpec:
    """The shortest ISO 2338 h8 dowel pin that spans the longest zero-pin path plus `grip` mm to pull it back out,
    accounting for ISO 2338's ±DOWEL_LENGTH_TOL (±0.5 mm) length tolerance so worst-case grip >= `grip` (OPUS-R4-1)."""
    diameter = _check_finite("diameter", diameter, positive=True)
    grip = _check_finite("grip", grip, non_negative=True)
    checked_paths = [_check_finite("path", p, positive=True) for p in paths]
    if not checked_paths:
        raise ValueError("zero_pin requires at least one path length")
    need = max(checked_paths) + grip
    for length in DOWEL_LENGTHS:
        if length - DOWEL_LENGTH_TOL >= need - 1e-6:
            return FastenerSpec(
                f"ISO 2338 dowel pin {diameter:g} h8 x {length}, used as a removable zero pin",
                length=length,
                size=f"{diameter:g} h8 x {length}",
                kind="dowel",
                standard="ISO 2338",
                diameter=diameter,
            )
    raise ValueError(f"no stock {diameter:g} mm dowel spans {need:.1f} mm")


EYE_NUT_THREAD = {"M8": 8.5}
"""DIN 582 eye nut: e, the height of its threaded collar, mm (DIN 582 table, fasteners.eu)."""
EYE_NUT_PROTRUSION = 2.0
"""The most a screw may stand above the collar into the eye, mm, so a hook or shackle still seats."""


def eye_nut_screw(thread: str, grip: float, stack_tol: float = 0.48) -> FastenerSpec:
    """The shortest ISO 4017 hex head screw that runs up through `grip` and a DIN 125 washer under its head and engages
    a DIN 582 eye nut's threaded collar nominally (`length - stack >= collar`), retains >= 0.70*d worst-case full
    thread past ISO 4753's 2P chamfer under -js15 and `stack_tol`, and stands at most EYE_NUT_PROTRUSION into the eye
    even at +js15 and `-stack_tol` (SR2-4, Deep-W2 MIN-5).

    Tightened from below against the seated nut, the screw clamps the sheets and holds the eye where it is turned."""
    _check_thread(thread)
    grip = _check_finite("grip", grip, non_negative=True)
    stack_tol = _check_finite("stack_tol", stack_tol, non_negative=True)
    if thread not in EYE_NUT_THREAD:
        raise ValueError(f"no DIN 582 eye nut defined for thread {thread!r}")
    stack = grip + WASHER_THICKNESS[thread]
    collar = EYE_NUT_THREAD[thread]
    d = thread_diameter(thread)
    point = POINT_PITCHES * PITCH[thread]
    for length in STANDARD_LENGTHS:
        nom_reach = length - stack
        if nom_reach < collar - 1e-6:
            continue
        tol = length_tolerance(length) + stack_tol
        worst_full = nom_reach - tol - point
        worst_protrusion = nom_reach + tol - collar
        if worst_protrusion > EYE_NUT_PROTRUSION + 1e-6:
            break
        if worst_full >= 0.70 * d - 1e-6:
            return FastenerSpec(
                f"ISO 4017 {thread}x{length} hex head, 8.8, DIN 125 washer under the head, with DIN 582 {thread} eye nut",
                length=length,
                washers=1,
                thread=thread,
                kind="screw",
                standard="ISO 4017",
                nut="eye",
            )
    raise ValueError(f"{thread}: no standard length fills a DIN 582 collar through {grip:.2f} mm of grip")


def vec(v: Sequence[float]) -> cq.Vector:
    return cq.Vector(float(v[0]), float(v[1]), float(v[2]))


def frame(
    origin: Sequence[float], z_dir: Sequence[float], x_hint: Sequence[float] = (1.0, 0.0, 0.0)
) -> np.ndarray:
    """A right-handed frame at `origin` whose Z is `z_dir` and whose X is `x_hint` made perpendicular to it."""
    z = np.asarray(z_dir, dtype=float)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=float)
    x = x - z * float(x @ z)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, (0.0, 0.0, 1.0)) if abs(z[2]) < 0.9 else np.cross(z, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x, np.cross(z, x), z, origin
    return out


def location(matrix: np.ndarray) -> cq.Location:
    return cq.Location(cq.Plane(vec(matrix[:3, 3]), vec(matrix[:3, 0]), vec(matrix[:3, 2])))


def at(matrix: np.ndarray, point: Sequence[float]) -> np.ndarray:
    """A point given in a frame's own axes, in link coordinates."""
    return matrix[:3, :3] @ np.asarray(point, dtype=float) + matrix[:3, 3]


def cylinder(start: Sequence[float], end: Sequence[float], diameter: float) -> cq.Shape:
    a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    axis = b - a
    return cq.Solid.makeCylinder(diameter / 2.0, float(np.linalg.norm(axis)), vec(a), vec(axis))


def cone(start: Sequence[float], end: Sequence[float], d_start: float, d_end: float) -> cq.Shape:
    a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    axis = b - a
    return cq.Solid.makeCone(d_start / 2.0, d_end / 2.0, float(np.linalg.norm(axis)), vec(a), vec(axis))


def box(corner_a: Sequence[float], corner_b: Sequence[float]) -> cq.Shape:
    lo = np.minimum(corner_a, corner_b)
    hi = np.maximum(corner_a, corner_b)
    size = hi - lo
    return cq.Solid.makeBox(float(size[0]), float(size[1]), float(size[2]), vec(lo))


def union(shapes: Iterable[cq.Shape]) -> cq.Shape:
    shapes = list(shapes)
    out = shapes[0]
    for shape in shapes[1:]:
        out = out.fuse(shape)
    return out.clean()


def volume(shape: cq.Shape) -> float:
    return float(sum(solid.Volume() for solid in shape.Solids()))


def cut(body: cq.Shape, cutters: Iterable[cq.Shape]) -> cq.Shape:
    """Subtract every cutter, one at a time.

    One boolean against a compound of all cutters is faster, but when two cutters overlap it can silently
    skip some of them. That shipped a gripper adapter with two of its six screw holes missing.
    """
    before = volume(body)
    result = body
    for cutter in cutters:
        result = result.cut(cutter)
    result = result.clean()
    if not 0.02 * before < volume(result) <= before + 1e-6:
        raise ValueError(
            f"cut left {volume(result):.0f} mm3 of {before:.0f} mm3. A cutter is misplaced or the boolean failed."
        )
    return result


def _chain_hull_face_solid(circles: Sequence[Circle], thickness: float) -> cq.Shape:
    """Discs joined by their outer tangents, extruded along local +Z from z=0."""
    solids: list[cq.Shape] = [
        cq.Solid.makeCylinder(r, thickness, cq.Vector(u, v, 0.0), cq.Vector(0, 0, 1)) for u, v, r in circles
    ]
    for (u1, v1, r1), (u2, v2, r2) in zip(circles, circles[1:], strict=False):
        distance = math.hypot(u2 - u1, v2 - v1)
        if distance <= abs(r1 - r2) + 1e-6:
            continue
        heading = math.atan2(v2 - v1, u2 - u1)
        spread = math.acos((r1 - r2) / distance)
        corners = []
        for (u, v, r), angle in (
            ((u1, v1, r1), heading + spread),
            ((u2, v2, r2), heading + spread),
            ((u2, v2, r2), heading - spread),
            ((u1, v1, r1), heading - spread),
        ):
            corners.append((u + r * math.cos(angle), v + r * math.sin(angle)))
        solids.append(cq.Workplane("XY").polyline(corners).close().extrude(thickness).val())
    return union(solids)


def polygon_prism(points: Sequence[tuple[float, float]], thickness: float) -> cq.Shape:
    return cq.Workplane("XY").polyline(list(points)).close().extrude(thickness).val()


def _place(local: cq.Shape, origin: Vec, x_dir: Vec, normal: Vec) -> cq.Shape:
    return local.moved(cq.Location(cq.Plane(vec(origin), vec(x_dir), vec(normal))))


def xz_plate(local: cq.Shape, y_low: float, y_high: float) -> cq.Shape:
    """Place a local-XY solid of thickness (y_high - y_low) with local X on link X and local Y on link Z."""
    del y_low
    return _place(local, (0.0, y_high, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0))


def yz_plate(local: cq.Shape, x_low: float) -> cq.Shape:
    """Local X on link Y, local Y on link Z, thickness toward +X from x_low."""
    return _place(local, (x_low, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))


def xy_plate(local: cq.Shape, z_low: float) -> cq.Shape:
    """Local X on link X, local Y on link Y, thickness toward +Z from z_low."""
    return _place(local, (0.0, 0.0, z_low), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def _hull_face_solid(circles: Sequence[Circle], thickness: float, filled: bool = False) -> cq.Shape:
    """Discs joined by their outer tangents, extruded along local +Z from z=0.

    `filled` (also implied whenever a chain closes back onto its first circle) fuses the interior polygon through the
    circle centres so closed outlines never leave unfilled interior voids or floating islands (NEON-R4-1)."""
    local = _chain_hull_face_solid(circles, thickness)
    closed = len(circles) >= 4 and circles[0] == circles[-1]
    if filled or closed:
        points = [(u, v) for u, v, _ in (circles[:-1] if closed else circles)]
        if len(points) >= 3:
            local = local.fuse(polygon_prism(points, thickness)).clean()
    return local


def hull_xz(circles_xz: Sequence[Circle], y_low: float, y_high: float, filled: bool = False) -> cq.Shape:
    """A plate in the XZ plane between y_low and y_high whose outline wraps the given (x, z, r) circles in order.
    `filled` also covers the polygon through the circle centres, for outlines that enclose an area."""
    return xz_plate(_hull_face_solid(circles_xz, y_high - y_low, filled), y_low, y_high)


def hull_yz(circles_yz: Sequence[Circle], x_low: float, x_high: float, filled: bool = False) -> cq.Shape:
    """`filled` also covers the polygon through the circle centres, for outlines that enclose an area."""
    return yz_plate(_hull_face_solid(circles_yz, x_high - x_low, filled), x_low)


def hull_xy(circles_xy: Sequence[Circle], z_low: float, z_high: float, filled: bool = False) -> cq.Shape:
    """`filled` also covers the polygon through the circle centres, for outlines that enclose an area."""
    return xy_plate(_hull_face_solid(circles_xy, z_high - z_low, filled), z_low)


def through_hole(
    point: Sequence[float], direction: Sequence[float], diameter: float, reach: float = 40.0
) -> cq.Shape:
    """A cutter through `point` along `direction`, long enough to pass any plate it meets."""
    p = np.asarray(point, dtype=float)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    return cylinder(p - d * reach, p + d * reach, diameter)


def countersunk_hole(
    surface_point: Sequence[float],
    into: Sequence[float],
    thread: str,
    reach: float = 40.0,
    vendor: str | None = None,
) -> cq.Shape:
    """Clearance hole with a 90° countersink whose rim sits at `surface_point`, drilling along `into`.

    `vendor` names a VENDOR_CONES size to cut instead of the ISO 10642 cut size: its major diameter to its depth, then a
    step down to the clearance hole where the cone ends wider than it (an M4 cone on an M3 hole)."""
    screw = SCREWS[thread]
    p = np.asarray(surface_point, dtype=float)
    d = np.asarray(into, dtype=float)
    d = d / np.linalg.norm(d)
    if vendor is None:
        major, minor = screw.countersink, screw.clearance
    else:
        major = VENDOR_CONES[vendor].major
        minor = max(major - 2.0 * VENDOR_CONES[vendor].depth, screw.clearance)
    depth = (major - minor) / 2.0
    return union(
        [
            cylinder(p - d * 0.01, p + d * reach, screw.clearance),
            cone(p - d * 0.5, p + d * depth, major + 1.0, minor),
        ]
    )


def counterbored_hole(
    surface_point: Sequence[float],
    into: Sequence[float],
    thread: str,
    reach: float = 40.0,
    depth: float | None = None,
    head: float | None = None,
    clearance_dia: float | None = None,
) -> cq.Shape:
    """Clearance hole with a socket-head counterbore whose rim sits at `surface_point`. `depth` defaults to the head
    sitting 0.4 mm under the face; `head` overrides the counterbore diameter (e.g. for small-head socket screws);
    `clearance_dia` overrides the through-hole diameter (e.g. ISO 273 close-fit 4.2 mm under 5.5 mm small-head M4)."""
    screw = SCREWS[thread]
    p = np.asarray(surface_point, dtype=float)
    d = np.asarray(into, dtype=float)
    d = d / np.linalg.norm(d)
    sink = screw.head_height + 0.4 if depth is None else depth
    cbore = screw.head if head is None else head
    hole = screw.clearance if clearance_dia is None else clearance_dia
    return union(
        [
            cylinder(p, p + d * reach, hole),
            cylinder(p - d * 0.5, p + d * sink, cbore),
        ]
    )


COUNTERBORE_STEP = 0.5
MAX_COUNTERBORE_MATERIAL = 200.0
"""Upper sanity cap on `material` thickness (mm) in `counterbore_depth`: rejects unit typos in O(1) (OPUS-R13-7)."""


def counterbore_depth(
    thread: str,
    material: float,
    thread_depth: float,
    min_engagement_diameters: float | None = None,
    *,
    stack_tol: float | Callable[[float], float] = 0.0,
    min_full_pitches: float | None = None,
    sort_length: bool = False,
    actuator: Actuator | None = None,
    torque_nm: float | None = None,
    max_strip_ratio: float | None = None,
) -> float:
    """The shallowest counterbore, head at least 0.4 mm under the face and deeper in COUNTERBORE_STEP steps, through
    which a standard socket head with no washer is legal. `material` is the face-to-flange thickness it is cut in.

    Pass `stack_tol` (constant mm or `Callable[[float], float]` evaluated at candidate `depth`) and optionally
    `actuator` (plus `torque_nm` / `max_strip_ratio`) so counterbore geometry uses the exact same tolerance and
    actuator torque-strip rules as `output_screw()` (CARBON-R13-2, OPUS-R13-7).
    """
    _check_thread(thread)
    if not isinstance(sort_length, bool):
        raise ValueError(f"sort_length must be bool, got {sort_length!r}")
    material = _check_finite("material", material, positive=True)
    if material > MAX_COUNTERBORE_MATERIAL:
        raise ValueError(
            f"material ({material:g} mm) exceeds MAX_COUNTERBORE_MATERIAL ({MAX_COUNTERBORE_MATERIAL:g} mm)"
        )
    thread_depth = _check_finite("thread_depth", thread_depth, positive=True)
    if not callable(stack_tol):
        stack_tol = _check_finite("stack_tol", stack_tol, non_negative=True)
    if actuator is not None:
        if actuator.geometry.output_bolts.thread != thread:
            raise ValueError(
                f"thread {thread!r} does not match {actuator.model} output thread "
                f"{actuator.geometry.output_bolts.thread!r}"
            )
        # Validate actuator strip parameters up front before any thin-material early exit (NEON-R14-5).
        _output_strip_params(
            actuator,
            stack_tol=0.0 if callable(stack_tol) else stack_tol,
            min_engagement_diameters=min_engagement_diameters,
            min_full_pitches=min_full_pitches,
            sort_length=sort_length,
            torque_nm=torque_nm,
            max_strip_ratio=max_strip_ratio,
        )
    else:
        if torque_nm is not None or max_strip_ratio is not None:
            raise ValueError("torque_nm and max_strip_ratio require actuator to be specified")
        if min_engagement_diameters is None:
            min_engagement_diameters = 1.0
        else:
            min_engagement_diameters = _check_finite(
                "min_engagement_diameters", min_engagement_diameters, non_negative=True
            )
        if min_full_pitches is not None:
            min_full_pitches = _check_finite("min_full_pitches", min_full_pitches, non_negative=True)
    start = SCREWS[thread].head_height + 0.4
    min_web = thread_diameter(thread) / 2.0
    max_steps = math.ceil(max(0.0, material - start) / COUNTERBORE_STEP) + 1
    for step in range(max_steps):
        depth = start + step * COUNTERBORE_STEP
        if material - depth < min_web - 1e-9:
            break
        tol = _check_finite("stack_tol", stack_tol(depth), non_negative=True) if callable(stack_tol) else stack_tol
        if actuator is not None:
            min_d, eff_tol, eff_pitches, eff_sort = _output_strip_params(
                actuator,
                stack_tol=tol,
                min_engagement_diameters=min_engagement_diameters,
                min_full_pitches=min_full_pitches,
                sort_length=sort_length,
                torque_nm=torque_nm,
                max_strip_ratio=max_strip_ratio,
            )
        else:
            assert min_engagement_diameters is not None
            min_d, eff_tol, eff_pitches, eff_sort = (
                min_engagement_diameters,
                tol,
                min_full_pitches,
                sort_length,
            )
        try:
            screw_fit(
                thread,
                material - depth,
                thread_depth,
                False,
                min_d,
                stack_tol=eff_tol,
                min_full_pitches=eff_pitches,
                sort_length=eff_sort,
            )
            return depth
        except ValueError:
            continue
    raise ValueError(f"{thread}: no counterbore in {material:.2f} mm leaves a legal screw without a washer")


def tapped_hole(start: Sequence[float], into: Sequence[float], thread: str, depth: float) -> cq.Shape:
    """Tap-drill hole. The thread itself is called out in the part notes, not modelled."""
    p = np.asarray(start, dtype=float)
    d = np.asarray(into, dtype=float)
    d = d / np.linalg.norm(d)
    return cylinder(p - d * 0.01, p + d * depth, SCREWS[thread].tap_drill)


def circle_points(matrix: np.ndarray, circle: BoltCircle, z: float = 0.0) -> list[np.ndarray]:
    return [at(matrix, (x, y, z)) for x, y in circle.points()]


def actuator_solid(actuator: Actuator, matrix: np.ndarray) -> cq.Shape:
    return vendor.load(actuator.geometry.step).moved(location(matrix))


def actuator_envelope(actuator: Actuator, matrix: np.ndarray) -> cq.Shape:
    """A solid of revolution that contains the housing and the output flange. Fast and conservative, for clash checks."""
    g = actuator.geometry
    axis = matrix[:3, 2]
    origin = matrix[:3, 3]
    body = cylinder(origin - axis * g.body_length, origin, g.envelope_od)
    if g.output_height <= 0.0:
        return body
    return body.fuse(cylinder(origin, origin + axis * g.output_height, g.front_od))


def bracket_bore_diameter(actuator: Actuator) -> float:
    """Mounting plate bore diameter: clears the front boss and its STEP root fillet tangent diameter
    (`front_od + 2 * front_fillet`) by 1.0 mm (0.5 mm/side), so worst-case laser/CNC tolerance (-0.13 mm) and
    bolt-circle eccentricity never pinch the vendor fillet (NEON-R15-2)."""
    g = actuator.geometry
    return g.front_od + 2.0 * g.front_fillet + 1.0


def body_mount_cutters(
    actuator: Actuator, matrix: np.ndarray, plate_thickness: float, cone: str | None = None
) -> list[cq.Shape]:
    """Holes for a plate that sits on the mounting face, on the output side: centre bore and countersunk body screws.
    `cone` names the VENDOR_CONES size for a part the vendor countersinks."""
    axis = matrix[:3, 2]
    bolts = actuator.geometry.body_bolts
    cutters = [through_hole(matrix[:3, 3], axis, bracket_bore_diameter(actuator), reach=30.0)]
    for point in circle_points(matrix, bolts, plate_thickness):
        cutters.append(countersunk_hole(point, -axis, bolts.thread, reach=plate_thickness + 2.0, vendor=cone))
    return cutters


def seated_grip(thread: str, plate_thickness: float, cone: str | None) -> float:
    """A flat head's grip from its own top: a head sunk in a vendor cone takes the point deeper, a proud one less deep."""
    _check_thread(thread)
    plate_thickness = _check_finite("plate_thickness", plate_thickness, non_negative=True)
    if cone is not None and cone not in VENDOR_CONES:
        raise ValueError(f"unknown vendor cone {cone!r}")
    return plate_thickness - (head_seat(thread, VENDOR_CONES[cone].major) if cone else 0.0)


def body_screw(
    actuator: Actuator, plate_thickness: float, cone: str | None = None, plate_tol: float | None = None
) -> FastenerSpec:
    bolts = actuator.geometry.body_bolts
    if plate_tol is None:
        plate_tol = iso_2768_m_tol(plate_thickness) if cone is None else astm_b209_plate_tol(plate_thickness)
    return flat_head(
        bolts.thread, seated_grip(bolts.thread, plate_thickness, cone), bolts.depth, cone=cone, plate_tol=plate_tol
    )


FIXED_PIN_CLEARANCE = 0.8
"""mm of blind hole beyond a fixed drive pin's stated height (the EL05's stand 2.7 mm proud, so A03's and A07's holes
are 3.5 mm deep). On the vendor model the pin's 4 mm cylinder ends at 2.7 mm and its chamfered tip at 3.0 mm; at the
0.5 mm this used to be the tip was 0.2 mm off the bottom, and a pin that bottoms holds the part off the output and
takes the 2.4 mm of thread engagement with it (Fable R4 structure, fix check of R3-ST-8)."""


def fixed_pin_hole_depth(actuator: Actuator) -> float:
    """Depth of the blind holes over an output's fixed drive pins, mm, from the part's actuator-side face."""
    pins = actuator.geometry.output_pins
    if pins is None or pins.depth >= 0.0:
        raise ValueError(f"{actuator.model} has no fixed drive pins (output_pins={pins!r})")
    return -pins.depth + FIXED_PIN_CLEARANCE


def output_cutters(
    actuator: Actuator,
    matrix: np.ndarray,
    head_z: float,
    counterbore: bool = False,
    countersink: bool = False,
    pins: bool = True,
    bore_depth: float | None = None,
    bore_dia: float | None = None,
    clearance_dia: float | None = None,
    locate: bool = False,
) -> list[cq.Shape]:
    """Holes for whatever bolts to the output flange: screw clearance from the flange up to `head_z`, plus dowels.

    Pass `pins=False` with `countersink=True` on a 24 mm bolt circle. A flat head there cuts into the dowel holes.
    `locate=True` cuts a three-pin pattern as one round hole, one slot toward it and one free hole, so two dowels
    locate the part and the screws carry the torque (R3-ST-9). Joints that need all three pins for torque leave it off.
    """
    axis = matrix[:3, 2]
    g = actuator.geometry
    bolts = g.output_bolts
    cutters = []
    for x, y in bolts.points():
        base = at(matrix, (x, y, g.output_height))
        top = at(matrix, (x, y, head_z))
        if countersink:
            cutters.append(countersunk_hole(top, -axis, bolts.thread, reach=head_z - g.output_height + 0.01))
        elif counterbore:
            cutters.append(
                counterbored_hole(
                    top,
                    -axis,
                    bolts.thread,
                    reach=head_z - g.output_height + 0.01,
                    depth=bore_depth,
                    head=bore_dia,
                    clearance_dia=clearance_dia,
                )
            )
        else:
            hole = SCREWS[bolts.thread].clearance if clearance_dia is None else clearance_dia
            cutters.append(cylinder(base - axis * 0.01, top + axis * 0.01, hole))
    if pins and g.output_pins is not None:
        pin_top = head_z if g.output_pins.depth > 0 else g.output_height - g.output_pins.depth + FIXED_PIN_CLEARANCE
        points = [np.array(p, dtype=float) for p in g.output_pins.points()]
        for index, (x, y) in enumerate(points):
            diameter = g.output_pins.diameter + (0.1 if g.output_pins.depth < 0 else 0.0)
            if locate and index == 1:
                toward = (points[0] - points[1]) / np.linalg.norm(points[0] - points[1])
                slot_width = LOCATING_SLOT_WIDTH[diameter][0] if diameter in LOCATING_SLOT_WIDTH else diameter
                cutters.append(
                    locating_slot(matrix, points[1], toward, slot_width, g.output_height - 0.01, pin_top + 0.01)
                )
                continue
            if locate and index == 2:
                diameter += FREE_PIN_OPEN
            base = at(matrix, (x, y, g.output_height))
            top = at(matrix, (x, y, pin_top))
            cutters.append(cylinder(base - axis * 0.01, top + axis * 0.01, diameter))
    return cutters


FREE_PIN_OPEN = 0.2
"""mm the third dowel hole of a located pattern is opened past its pin, which takes no dowel (R3-ST-9)."""
LOCATING_SLOT = 0.3
"""mm total chord elongation of the second dowel hole of a located pattern, centred symmetrically (±LOCATING_SLOT/2)
on nominal pin #2 along the chord to pin #1 (R3-ST-9, OPUS-R15-2)."""


def locating_slot(
    matrix: np.ndarray, centre: np.ndarray, toward: np.ndarray, diameter: float, z0: float, z1: float
) -> cq.Shape:
    """A slot `diameter` wide and LOCATING_SLOT longer than it along `toward`, centred on `centre`, in a frame's own
    axes from z0 to z1: a dowel locates across it and slides along it, so two pins locate without overconstraint."""
    angle = math.degrees(math.atan2(float(toward[1]), float(toward[0])))
    local = (
        cq.Workplane("XY", origin=(float(centre[0]), float(centre[1]), z0))
        .slot2D(LOCATING_SLOT + diameter, diameter, angle)
        .extrude(z1 - z0)
        .val()
    )
    return local.moved(location(matrix))


def rear_mount_cutters(
    actuator: Actuator, matrix: np.ndarray, plate_thickness: float, cone: str | None = None
) -> list[cq.Shape]:
    """Countersunk screw holes for a plate that sits on the actuator's rear face. `cone` as in body_mount_cutters."""
    bolts = actuator.geometry.rear_bolts
    if bolts is None:
        raise ValueError(f"{actuator.model} has no rear mounting holes")
    axis = matrix[:3, 2]
    rear = -actuator.geometry.body_length
    return [
        countersunk_hole(
            at(matrix, (x, y, rear - plate_thickness)), axis, bolts.thread, reach=plate_thickness + 2.0, vendor=cone
        )
        for x, y in bolts.points()
    ]


def rear_screw(
    actuator: Actuator, plate_thickness: float, cone: str | None = None, plate_tol: float | None = None
) -> FastenerSpec:
    bolts = actuator.geometry.rear_bolts
    if bolts is None:
        raise ValueError(f"{actuator.model} has no rear mounting holes")
    if plate_tol is None:
        plate_tol = iso_2768_m_tol(plate_thickness) if cone is None else astm_b209_plate_tol(plate_thickness)
    return flat_head(
        bolts.thread, seated_grip(bolts.thread, plate_thickness, cone), bolts.depth, cone=cone, plate_tol=plate_tol
    )


def output_adapter(actuator: Actuator, matrix: np.ndarray, top_z: float, locate: bool = False) -> cq.Shape:
    """Spacer disc between the output flange and the driven arm, so the arm clears the bracket plate."""
    g = actuator.geometry
    axis = matrix[:3, 2]
    origin = matrix[:3, 3]
    diameter = min(g.output_bolts.pcd + 12.0, bracket_bore_diameter(actuator) - 3.0)
    disc = cylinder(origin + axis * g.output_height, origin + axis * top_z, diameter)
    return cut(disc, output_cutters(actuator, matrix, top_z, locate=locate))


BOTTOM_CLEARANCE = 0.6
"""How far a screw tip stops short of the bottom of a blind thread (screw_fit)."""
TAP_POINT_PITCHES = 3
"""Pitches of incomplete thread a tap leaves at the bottom of a blind hole: a bottoming tap's chamfer runs 2 to 3
pitches (DIN 2197 form C), a plug tap's more. A blind hole in a part made here is drawn to its drill depth, so a screw
sized to that depth reaches the incomplete thread and jams there before its head clamps (Neon review 2026-12-02, M14)."""


def full_thread(thread: str, drilled: float) -> float:
    """mm of full thread in a blind hole of ours drilled and tapped `drilled` deep with a bottoming tap: what a screw
    into it is sized to. A vendor's thread depth (an actuator output's) is already its thread, and is not passed here."""
    _check_thread(thread)
    drilled = _check_finite("drilled", drilled, positive=True)
    chamfer = TAP_POINT_PITCHES * PITCH[thread]
    engaged = drilled - chamfer
    if engaged <= 1e-9:
        raise ValueError(
            f"{thread}: drilled depth {drilled:g} mm does not exceed {TAP_POINT_PITCHES} tap chamfer pitches "
            f"({chamfer:g} mm)"
        )
    return engaged


def full_engagement_grips(thread: str, thread_depth: float) -> list[float]:
    """The grips at which a standard length engages a blind thread as deep as it may, BOTTOM_CLEARANCE short of the
    bottom. A shallow thread (the EL05's 3 mm) has no length to spare, so its stack is sized to one of these."""
    _check_thread(thread)
    thread_depth = _check_finite("thread_depth", thread_depth, positive=True)
    reach = thread_depth - BOTTOM_CLEARANCE
    return [length - reach for length in STANDARD_LENGTHS if length - reach > 0.0]


D435I_MOUNT = ("M3", 3.0)
"""The RealSense D435i's two rear mounting points: their thread, and the most a screw may enter, mm. "2X M3 MOUNTING
POINTS, MAX INSERTION DEPTH 3MM": RealSense D400 series datasheet, document 337029-017, revision 023 (March 2026),
Figure 10-9 on page 139, whose note gives 0.4 N.m max for an aluminum bracket. H02 prints a 3.7 mm MJF PA12 rib
(3.2 mm net under the 0.5 mm pocket) under a 0.5 mm DIN 125 M3 washer (3.70 ±0.20 mm total stack) so caliper-sorted
M3x6 socket heads (>= 6.0 mm) insert 2.30 mm nominal, <= 2.74 mm worst-case (+js15 + MJF + washer) and retain
>= 2.20 full pitches past the 2P chamfer while holding PA12 bearing stress within MJF_PA12_BEARING_ALLOWABLE_*
(OPUS-R17-2). tests/test_review_r4_leftovers.py holds it."""
D435I_TORQUE = 0.35
"""N.m for the D435i's two M3x6 screws on DIN 125 M3 washers over H02's MJF PA12 rib: capped below Intel's 0.4 N.m
aluminum-bracket max (datasheet 337029-017 rev 023 Fig. 10-9) so PA12 bearing stays at 19.8 MPa (<= 25 MPa dry, K=0.20)
and 28.3 MPa (<= 30 MPa, K=0.14) while sitting inside the 0.3-1.2 N.m low-range driver (OPUS-R17-2)."""
PRINT_BEARING_ALLOWABLE_DRY_MPA = 25.0
"""Sustained compressive bearing allowable (MPa) under steel DIN 125 washers on printed PA6-CF / PETG at dry nominal
nut factor K = 0.20 (`NUT_FACTOR_CLAMP`), preventing polymer creep and preload relaxation."""
PRINT_BEARING_ALLOWABLE_STRIP_MPA = 30.0
"""Upper-bound compressive bearing allowable (MPa) on printed PA6-CF / PETG at conservative low nut factor K = 0.14
(`NUT_FACTOR_STRIP`)."""
MJF_PA12_COMPRESSIVE_YIELD_MPA = 50.0
"""Nominal dry compressive yield strength (MPa) for HP 3D High Reusability PA 12 MJF (HP datasheet 4AA7-1533ENW:
48 MPa ASTM D638 tensile strength; ISO 604 / ASTM D695 unfilled PA12 compressive yield ~49-53 MPa, ~24-25 MPa at
2% nominal strain; OPUS-R17-2)."""
MJF_PA12_BEARING_ALLOWABLE_DRY_MPA = 25.0
"""Sustained compressive bearing allowable (MPa) on MJF PA12 at dry nominal nut factor K = 0.20 (`NUT_FACTOR_CLAMP`):
SF >= 2.0 against `MJF_PA12_COMPRESSIVE_YIELD_MPA` (~50 MPa) and at ISO 604's ~25 MPa 2% compressive strain point
so dry MJF joints do not creep and relax preload (OPUS-R17-2)."""
MJF_PA12_BEARING_ALLOWABLE_STRIP_MPA = 30.0
"""Upper-bound compressive bearing allowable (MPa) on MJF PA12 at conservative low nut factor K = 0.14
(`NUT_FACTOR_STRIP`): SF >= 1.67 against `MJF_PA12_COMPRESSIVE_YIELD_MPA` (~50 MPa; OPUS-R17-2)."""
NUT_FACTOR_STRIP_SOCKET = 0.14
"""Conservative lower-bound nut factor K for ISO 4762 flat-collar socket-head thread-strip checks (wet Loctite 243 /
as-received black-oxide 12.9 steel screws into 6061-T6 aluminum; mu ~ 0.091). Because preload F = T / (K * d) increases
as K decreases, strip checks must use K_min (OPUS-R10-2, NEON-R11-1, OPUS-R11-1)."""
NUT_FACTOR_CLAMP_SOCKET = 0.20
"""Conservative upper-bound nut factor K for ISO 4762 flat-collar socket-head minimum preload, friction,
bending-separation, and hoist catch-load checks (dry/unlubricated steel-on-metal upper bound; mu ~ 0.14). Because
F = T / (K * d) decreases as K increases, clamp checks must use K_max (OPUS-R10-2, NEON-R11-1, OPUS-R11-1)."""
NUT_FACTOR_STRIP_COUNTERSUNK = 0.175
"""Conservative lower-bound nut factor K_csk for ISO 10642 90° countersunk flat-head thread-strip checks under VDI 2230
/ ECSS-E-HB-32-23A: the 90° cone multiplies under-head bearing friction by 1/sin(45°) = sqrt(2), raising K from 0.14
(flat collar at mu=0.091) to ~0.175 (nominal dk) / ~0.183 (max dk). Using 0.175 is the conservative strip lower bound
(NEON-R11-1, OPUS-R11-1)."""
NUT_FACTOR_CLAMP_COUNTERSUNK = 0.28
"""Conservative upper-bound nut factor K_csk for ISO 10642 90° countersunk flat-head clamp and friction-torque checks
under VDI 2230: covers dry steel-on-aluminum 90° cone friction (mu=0.14..0.15 -> K_csk = 0.254..0.283 across nominal to
max ISO 10642 head diameters; NEON-R11-1, OPUS-R11-1)."""
NUT_FACTOR_STRIP = NUT_FACTOR_STRIP_SOCKET
"""Socket-head strip lower bound alias (0.14); use `nut_factor(head, "strip")` when head geometry may vary."""
NUT_FACTOR_CLAMP = NUT_FACTOR_CLAMP_SOCKET
"""Socket-head clamp upper bound alias (0.20); use `nut_factor(head, "clamp")` when head geometry may vary."""


def nut_factor(
    head: Literal["socket", "countersunk"] = "socket",
    bound: Literal["strip", "clamp"] = "strip",
) -> float:
    """VDI 2230 dual-bound nut factor K by screw head geometry (`socket` flat collar vs `countersunk` ISO 10642 90°
    cone) and audit direction (`strip` lower bound K_min vs `clamp` upper bound K_max; NEON-R11-1, OPUS-R11-1)."""
    table: dict[tuple[str, str], float] = {
        ("socket", "strip"): NUT_FACTOR_STRIP_SOCKET,
        ("socket", "clamp"): NUT_FACTOR_CLAMP_SOCKET,
        ("countersunk", "strip"): NUT_FACTOR_STRIP_COUNTERSUNK,
        ("countersunk", "clamp"): NUT_FACTOR_CLAMP_COUNTERSUNK,
    }
    key = (head, bound)
    if key not in table:
        raise ValueError(f"invalid nut_factor(head={head!r}, bound={bound!r}); expected socket/countersunk and strip/clamp")
    return table[key]


AL_THREAD_SHEAR_MPA = 186.0
"""Conservative 6061-T6 internal thread shear strength, MPa."""
EL05_OUTPUT_TORQUE = 0.35
"""N·m for the M4 screws into a robot EL05 output (A03, A07; struct S-6, R3-ST-8, OPUS-R9-1, OPUS-R10-2). Its thread
is 3.0 mm deep, so they engage 2.4 mm at nominal; the shortest sorted screw on the thickest stack, less two pitches of
incomplete point, has 0.95 mm of full thread, which strips at about 1.33 kN. At conservative wet-Loctite K_STRIP=0.14,
0.35 N·m preloads 625 N (0.47x <= 0.50x strip, requiring >= 0.89 mm of worst-case full thread); at dry K_CLAMP=0.20,
it still preloads 438 N above the 330 N the worst screw sees from a 6 N·m bending load; the three drive pins carry the
torque. C3's EL05 gauge bar is fitted finger-tight (<= 0.2 N·m, never 0.35 N·m, no Loctite) and measures the order-1
EL05's real thread depth, where a deeper thread lets the robot torque rise. docs/build.md section 4 states it;
tests/test_el05_outputs.py holds it."""
OUTPUT_TORQUE_DEFAULTS: dict[str, tuple[float, float]] = {
    "RS03": (RS_M4_OUTPUT_TORQUE, 0.70),
    "RS06": (RS_M4_OUTPUT_TORQUE, 0.70),
    "RS02": (RS_M4_OUTPUT_TORQUE, 0.70),
    "RS00": (RS00_OUTPUT_TORQUE, 0.70),
    "EL05": (EL05_OUTPUT_TORQUE, 0.50),
}
"""Canonical (default_torque_nm, default_max_strip_ratio) table for every actuator model in `output_screw()` (socket
head; bench callers pass their explicit bench torque and `max_strip_ratio=0.50`; OPUS-R11-2)."""
POINT_PITCHES = 2
"""Pitches of incomplete thread at an ISO 4762 screw's point, at most (ISO 4753, u <= 2P)."""
MIN_BOTTOM_GAP = 0.2
"""mm the longest screw on the thinnest stack must still stop short of a blind thread's stated depth."""


def length_tolerance(length: float) -> float:
    """Half the js15 band on an ISO 4762 or ISO 10642 screw's length (ISO 4759-1, grade A), mm."""
    length = _check_finite("length", length, positive=True)
    for top, half in ((6, 0.24), (10, 0.29), (18, 0.35), (30, 0.42), (50, 0.5), (80, 0.6)):
        if length <= top:
            return half
    raise ValueError(f"no js15 band for a {length} mm screw")


def _output_strip_params(
    actuator: Actuator,
    *,
    stack_tol: float = 0.0,
    min_engagement_diameters: float | None = None,
    min_full_pitches: float | None = None,
    sort_length: bool = False,
    torque_nm: float | None = None,
    max_strip_ratio: float | None = None,
) -> tuple[float, float, float, bool]:
    """Single source of truth for `(min_d, eff_stack_tol, eff_min_pitches, eff_sort_length)` shared by
    `output_screw()` and `counterbore_depth(..., actuator=...)` (OPUS-R11-2, CARBON-R13-2)."""
    if actuator.model not in OUTPUT_TORQUE_DEFAULTS:
        raise ValueError(f"unknown actuator model {actuator.model!r} in OUTPUT_TORQUE_DEFAULTS")
    if not isinstance(sort_length, bool):
        raise ValueError(f"sort_length must be bool, got {sort_length!r}")
    bolts = actuator.geometry.output_bolts
    _check_thread(bolts.thread)
    stack_tol = _check_finite("stack_tol", stack_tol, non_negative=True)
    if min_engagement_diameters is not None:
        min_engagement_diameters = _check_finite(
            "min_engagement_diameters", min_engagement_diameters, non_negative=True
        )
    if min_full_pitches is not None:
        min_full_pitches = _check_finite("min_full_pitches", min_full_pitches, non_negative=True)
    default_torque, default_ratio = OUTPUT_TORQUE_DEFAULTS[actuator.model]
    torque = default_torque if torque_nm is None else _check_finite("torque_nm", torque_nm, positive=True)
    strip_ratio = (
        default_ratio if max_strip_ratio is None else _check_finite("max_strip_ratio", max_strip_ratio, positive=True)
    )
    if strip_ratio > 1.0:
        raise ValueError(f"max_strip_ratio must be <= 1.0, got {strip_ratio!r}")

    is_el05 = actuator.model == "EL05"
    min_d = (0.5 if is_el05 else 1.0) if min_engagement_diameters is None else min_engagement_diameters
    d = thread_diameter(bolts.thread)
    pitch = PITCH[bolts.thread]
    preload = torque / (nut_factor("socket", "strip") * d / 1000.0)
    req_full_from_torque = preload / (strip_ratio * 0.6 * math.pi * d * AL_THREAD_SHEAR_MPA)
    if is_el05:
        req_full = max(0.5, req_full_from_torque)
        eff_stack_tol = max(STACK_TOLERANCE, stack_tol)
        eff_min_pitches = max(req_full / pitch, 0.0 if min_full_pitches is None else min_full_pitches)
        eff_sort_length = True
    else:
        eff_stack_tol = stack_tol
        base_min_pitches = (
            (DEFAULT_MIN_FULL_PITCHES if min_d >= 1.0 else 0.0) if min_full_pitches is None else min_full_pitches
        )
        eff_min_pitches = max(req_full_from_torque / pitch, base_min_pitches)
        eff_sort_length = sort_length
    return min_d, eff_stack_tol, eff_min_pitches, eff_sort_length


def output_screw(
    actuator: Actuator,
    stack: float,
    counterbore: bool = False,
    depth: float | None = None,
    allow_drawing_depth: bool = False,
    stack_tol: float = 0.0,
    min_engagement_diameters: float | None = None,
    head_dia: float | None = None,
    min_full_pitches: float | None = None,
    sort_length: bool = False,
    torque_nm: float | None = None,
    max_strip_ratio: float | None = None,
    require_washer: bool = False,
) -> FastenerSpec:
    """Screw for a part that bolts to the output flange. `stack` is the material between screw head and flange face.
    Pass `counterbore=True` when the head sits in a counterbore: no washer fits there. Pass `require_washer=True` when
    the screw head bears on printed plastic (fails closed if combined with `counterbore=True`). `depth` is the thread it is
    sized to. By default that is the output bolts' `least_depth`, so the screw is legal at the vendor STEP's shallower
    thread as well as the drawing's, as spec.actuators asks; falling back to the deeper drawing depth requires an
    explicit `allow_drawing_depth=True` at the call site (Audit 2026-12-07, tk1-spec-cad-15). For EVERY actuator
    (`OUTPUT_TORQUE_DEFAULTS`), `torque_nm` and `max_strip_ratio` enforce worst-case full-thread engagement at
    `nut_factor("socket", "strip")` so preload stays <= `max_strip_ratio` of conservative 6061-T6 strip load
    (OPUS-R9-1, NEON-R10-1, CARBON-R10-2, OPUS-R10-2, OPUS-R11-2)."""
    if not isinstance(require_washer, bool):
        raise ValueError(f"require_washer must be bool, got {require_washer!r}")
    min_d, eff_stack_tol, eff_min_pitches, eff_sort_length = _output_strip_params(
        actuator,
        stack_tol=stack_tol,
        min_engagement_diameters=min_engagement_diameters,
        min_full_pitches=min_full_pitches,
        sort_length=sort_length,
        torque_nm=torque_nm,
        max_strip_ratio=max_strip_ratio,
    )
    bolts = actuator.geometry.output_bolts
    stack = _check_finite("stack", stack, non_negative=True)
    if depth is not None:
        depth = _check_finite("depth", depth, positive=True)
    if head_dia is not None:
        head_dia = _check_socket_head_dia(bolts.thread, head_dia)
    seat = (head_dia if head_dia is not None else SCREWS[bolts.thread].head) if counterbore else None

    def sized(to: float) -> FastenerSpec:
        return socket_head(
            bolts.thread,
            stack,
            to,
            min_engagement_diameters=min_d,
            seat=seat,
            stack_tol=eff_stack_tol,
            head_dia=head_dia,
            min_full_pitches=eff_min_pitches,
            sort_length=eff_sort_length,
            require_washer=require_washer,
        )

    if depth is not None:
        return sized(depth)
    if allow_drawing_depth:
        try:
            return sized(bolts.least_depth)
        except ValueError:
            return sized(bolts.depth)
    return sized(bolts.least_depth)


def rounded_box(corner_a: Sequence[float], corner_b: Sequence[float], axis: str, radius: float) -> cq.Shape:
    """A box whose four edges parallel to `axis` are rounded. Used as a window cutter and for plate outlines."""
    lo = np.minimum(corner_a, corner_b)
    hi = np.maximum(corner_a, corner_b)
    index = "xyz".index(axis)
    solid = cq.Workplane("XY").box(*(hi - lo), centered=False).translate(vec(lo))
    selector = {0: "|X", 1: "|Y", 2: "|Z"}[index]
    return solid.edges(selector).fillet(radius).val()


def window_grid(
    lo: Sequence[float],
    hi: Sequence[float],
    axis: str,
    columns: int,
    rows: int,
    web: float,
    keep_out: Sequence[tuple[np.ndarray, float]] = (),
    radius: float = 4.0,
) -> list[cq.Shape]:
    """Lightening windows that tile a rectangle, leaving `web` of material between them.

    The rectangle lies in the plane normal to `axis`; `lo` and `hi` bound it and give the cut depth along
    `axis`. A window is dropped if it comes within reach of any `keep_out` (centre, radius) circle.
    """
    index = "xyz".index(axis)
    u, v = [i for i in range(3) if i != index]
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    width = (hi[u] - lo[u] - web * (columns - 1)) / columns
    height = (hi[v] - lo[v] - web * (rows - 1)) / rows
    cutters = []
    for column in range(columns):
        for row in range(rows):
            a, c = lo.copy(), hi.copy()
            a[u] = lo[u] + column * (width + web)
            c[u] = a[u] + width
            a[v] = lo[v] + row * (height + web)
            c[v] = a[v] + height
            centre = (a + c) / 2
            reach = math.hypot(width, height) / 2
            if any(math.hypot(centre[u] - k[u], centre[v] - k[v]) < reach + r for k, r in keep_out):
                continue
            cutters.append(rounded_box(a, c, axis, min(radius, width / 2 - 0.1, height / 2 - 0.1)))
    return cutters


REAM_STOCK = 0.2
"""How far under its finished size an IT7 hole (H7 bearing/zero-pin bore or CNC round F7 dowel hole) is cut. No vendor
used here holds IT7 (10 to 21 um bands), so every H7 hole (in STEP and DXF) and every CNC round F7 dowel hole (in STEP
only; laser/sheet F7 dowel holes are omitted for match-drilling) is modeled this much small and reamed on assembly with
the tool kit's reamers (OPUS-R3-4, NEON-R4-2, CARBON-R4-1, NEON-R13-1, CARBON-R14-4)."""
DOWEL_LENGTHS = (4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35, 40, 45, 50)
"""ISO 2338 standard dowel pin nominal length series, mm (no non-standard 36 mm; OPUS-R4-1)."""
DOWEL_LENGTH_TOL = 0.5
"""ISO 2338 / ISO 8734 Table 1 dowel pin length tolerance (±0.5 mm for 10 < l <= 50 mm; OPUS-R4-1)."""
DOWEL_SHEAR_ALLOW_MPA: dict[str, float] = {
    "ISO 2338": 120.0,
    "ISO 8734": 300.0,
}
"""Sourced single-shear allowable stress (MPa) by dowel pin standard (OPUS-R15-3):
- ISO 2338 unhardened steel (125..245 HV30 -> ~400 MPa min UTS, ~240 MPa ultimate shear): SF = 2.0 -> 120 MPa.
- ISO 8734 / DIN 6325 hardened alloy steel (550..650 HV30, >= 600 MPa min single-shear strength): SF = 2.0 -> 300 MPa.
Required for 2-pin `locate=True` fallback on 4 mm leg torque joints (RS06 138 MPa, RS03 181 MPa)."""
DOWEL_M6 = {3.0: (0.002, 0.008), 4.0: (0.004, 0.012)}
"""ISO 2338 m6 dowel diameter deviations, mm (ISO 286-2, m6: up to 3 mm and over 3 to 6 mm)."""
HOLE_F7 = {3.0: (0.006, 0.016), 4.0: (0.010, 0.022)}
"""F7 hole deviations, mm (ISO 286-2, F7: up to 3 mm and over 3 to 6 mm). Over an m6 dowel it is a slip fit: at
worst 0.002 mm tight, which a hand push takes, at most 0.018 mm loose. CNC round F7 holes are modeled REAM_STOCK small
in exported STEP files and reamed on assembly, while laser/sheet F7 dowel holes are omitted (plugged solid in STEP and
DXF) for transfer-drilling and match-reaming (OPUS-R3-4, NEON-R4-2, CARBON-R4-1, NEON-R13-1, CARBON-R14-4)."""
CNC_LINEAR_TOL = 0.02
"""JLCCNC's ±0.02 mm precision CNC tolerance tier (40 um band), selected in checkout with an uploaded 2D callout PDF
for locating slots and 3-pin dowel bolt circles; default STEP-only orders use ISO 2768-m (±0.10 mm to 6 mm,
±0.20 mm >6..30 mm, ±0.30 mm >30..120 mm, ±0.50 mm >120..400 mm; CARBON-R4-2, CARBON-R12-1)."""
LOCATING_SLOT_WIDTH: dict[float, tuple[float, float]] = {
    3.0: (3.030, CNC_LINEAR_TOL),
    4.0: (4.035, CNC_LINEAR_TOL),
}
"""Target (nominal_mm, ±tol_mm) width for non-reamable locating slots on A02 and A11: held via JLCCNC's ±0.02 mm
precision CNC tier with the generated 2D callout PDF, guaranteeing >= +0.002 mm slip clearance over a max ISO 2338 m6
dowel with zero press risk (OPUS-R3-4, CARBON-R4-2, OPUS-R12-1)."""


def undersize_bores(
    solid: cq.Shape,
    diameters: Sequence[float],
    stock: float = REAM_STOCK,
    *,
    expected_counts: Mapping[float, int] | None = None,
    min_counts: Mapping[float, int] | None = None,
) -> cq.Shape:
    """Shrink every full-360° concave cylindrical bore matching any diameter in `diameters` by `stock` mm so exported
    STEP files (and laser/sheet DXFs for H7 reamed bores) carry exact bench-reaming pilot diameters (e.g. 3.8, 2.8,
    18.8 mm) while preserving blind hole depths, 180° locating slots, free holes, and all other features
    (NEON-R4-2, CARBON-R4-1, NEON-R14-5, CARBON-R14-4, CARBON-R15-4).

    Passing `expected_counts={d: n}` enforces exact full-circle bore count parity for diameter `d`; passing
    `min_counts={d: n}` enforces at least `n` matching bores (used when a CNC part shares a diameter between
    dowel pilots and standalone H7 zero-pin holes).
    """
    stock = _check_finite("stock", stock, positive=True)
    targets = tuple(sorted({_check_finite("diameter", d, positive=True) for d in diameters}))
    if not targets:
        return solid
    if stock >= min(targets):
        raise ValueError(
            f"undersize_bores: stock ({stock:g} mm) must be less than minimum target bore ({min(targets):g} mm)"
        )
    exp: dict[float, int] = {}
    if expected_counts is not None:
        for k, v in expected_counts.items():
            kf = _check_finite("expected_counts key", k, positive=True)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"undersize_bores: expected count for {kf:g} mm must be a positive int, got {v!r}")
            if not any(abs(kf - t) < 1e-9 for t in targets):
                raise ValueError(f"undersize_bores: expected_counts key {kf:g} not in diameters {list(targets)}")
            exp[kf] = v
    mins: dict[float, int] = {}
    if min_counts is not None:
        for k, v in min_counts.items():
            kf = _check_finite("min_counts key", k, positive=True)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"undersize_bores: min count for {kf:g} mm must be a positive int, got {v!r}")
            if not any(abs(kf - t) < 1e-9 for t in targets):
                raise ValueError(f"undersize_bores: min_counts key {kf:g} not in diameters {list(targets)}")
            mins[kf] = v
    counts: dict[float, int] = {t: 0 for t in targets}
    sleeves: list[cq.Shape] = []
    for face in solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        if abs(surf.LastUParameter() - surf.FirstUParameter()) < 2.0 * math.pi - 1e-2:
            continue
        cyl = surf.Cylinder()
        dia = 2.0 * cyl.Radius()
        hit = next((t for t in targets if abs(dia - t) < 0.01), None)
        if hit is None:
            pre_pilot = next((t for t in targets if abs(dia - (t - stock)) < 0.01), None)
            if pre_pilot is not None:
                raise ValueError(
                    f"undersize_bores: solid already contains a pre-existing pilot-sized bore "
                    f"(Ø{dia:.3f} mm ≈ {pre_pilot:g} - {stock:g} mm) that collides with undersized {pre_pilot:g} mm pilots"
                )
            continue
        counts[hit] += 1
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        loc = cyl.Axis().Location()
        axis = cyl.Axis().Direction()
        origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
        direction = np.array([axis.X(), axis.Y(), axis.Z()], dtype=float)
        p0 = origin + direction * v0
        p1 = origin + direction * v1
        span = p1 - p0
        outer = cylinder(p0, p1, dia + 0.1)
        inner = cylinder(p0 - span * 0.05, p1 + span * 0.05, dia - stock)
        sleeves.append(outer.cut(inner))
    missing = [t for t in targets if counts[t] == 0]
    if missing:
        raise ValueError(f"undersize_bores: expected full-circle bores of diameter {missing} mm not found in solid")
    for k, want in exp.items():
        t = next(t for t in targets if abs(t - k) < 1e-9)
        if counts[t] != want:
            raise ValueError(
                f"undersize_bores: for {t:g} mm expected {want} full-circle bores, found {counts[t]}"
            )
    for k, low in mins.items():
        t = next(t for t in targets if abs(t - k) < 1e-9)
        if counts[t] < low:
            raise ValueError(
                f"undersize_bores: for {t:g} mm expected at least {low} full-circle bores, found {counts[t]}"
            )
    result = solid
    for sleeve in sleeves:
        result = result.fuse(sleeve)
    result = result.clean()
    if len(result.Solids()) != 1 or not result.isValid():
        raise ValueError(
            f"undersize_bores: invalid result ({len(result.Solids())} solids, valid={result.isValid()})"
        )
    return result


def plug_bores(
    solid: cq.Shape,
    diameters: Sequence[float],
    *,
    expected_counts: Mapping[float, int] | None = None,
    located: bool = False,
) -> cq.Shape:
    """Plug dowel bores solid so laser/sheet fabrication files omit match-drilled dowel holes while keeping finished
    assembled bores in `Part.solid` (NEON-R13-1, OPUS-R13-2, CARBON-R14-1, CARBON-R14-4).

    When `located=False`, plugs every full-360° concave cylindrical bore matching `diameters`; when `located=True`,
    plugs the round bore (`d`), the finished locating slot (`LOCATING_SLOT_WIDTH[d][0]`), and the opened free hole
    (`d + FREE_PIN_OPEN`) for each diameter. Passing `expected_counts={d: n}` enforces exact bore/circle count parity
    so unrelated holes of the same diameter can never be silently plugged.
    """
    if not isinstance(located, bool):
        raise ValueError(f"plug_bores: located must be bool, got {located!r}")
    targets = tuple(sorted({_check_finite("diameter", d, positive=True) for d in diameters}))
    if not targets:
        return solid
    exp: dict[float, int] | None = None
    if expected_counts is not None:
        exp = {}
        for k, v in expected_counts.items():
            kf = _check_finite("expected_counts key", k, positive=True)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"plug_bores: expected count for {kf:g} mm must be a positive int, got {v!r}")
            exp[kf] = v
        unknown_keys = [k for k in exp if not any(abs(k - t) < 1e-9 for t in targets)]
        if unknown_keys:
            raise ValueError(f"plug_bores: expected_counts keys {unknown_keys} not in diameters {list(targets)}")
    if located:
        for t in targets:
            if t not in LOCATING_SLOT_WIDTH:
                raise ValueError(f"plug_bores: no locating slot width defined for diameter {t:g} mm")

    round_counts: dict[float, int] = {t: 0 for t in targets}
    free_counts: dict[float, int] = {t: 0 for t in targets}
    slot_halves: dict[float, list[tuple[np.ndarray, np.ndarray, float]]] = {t: [] for t in targets}
    plugs: list[cq.Shape] = []
    for face in solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        span = abs(surf.LastUParameter() - surf.FirstUParameter())
        cyl = surf.Cylinder()
        dia = 2.0 * cyl.Radius()
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        loc = cyl.Axis().Location()
        axis = cyl.Axis().Direction()
        origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
        direction = np.array([axis.X(), axis.Y(), axis.Z()], dtype=float)
        p0 = origin + direction * v0
        p1 = origin + direction * v1
        if span >= 2.0 * math.pi - 1e-2:
            hit = next((t for t in targets if abs(dia - t) < 0.01), None)
            if hit is not None:
                round_counts[hit] += 1
                plugs.append(cylinder(p0, p1, dia + 0.1))
                continue
            if located:
                free_hit = next((t for t in targets if abs(dia - (t + FREE_PIN_OPEN)) < 0.01), None)
                if free_hit is not None:
                    free_counts[free_hit] += 1
                    plugs.append(cylinder(p0, p1, dia + 0.1))
        elif located and abs(span - math.pi) < 0.1:
            slot_hit = next((t for t in targets if abs(dia - LOCATING_SLOT_WIDTH[t][0]) < 0.01), None)
            if slot_hit is not None:
                mid = 0.5 * (p0 + p1)
                height = float(np.linalg.norm(p1 - p0))
                unit_axis = (p1 - p0) / height
                slot_halves[slot_hit].append((mid, unit_axis, height))

    if located:
        for t in targets:
            slot_nom = LOCATING_SLOT_WIDTH[t][0]
            halves = slot_halves[t]
            used: set[int] = set()
            slot_count = 0
            for i in range(len(halves)):
                if i in used:
                    continue
                mid_i, ax_i, h_i = halves[i]
                for j in range(i + 1, len(halves)):
                    if j in used:
                        continue
                    mid_j, ax_j, h_j = halves[j]
                    if abs(float(ax_i @ ax_j)) < 0.999 or abs(h_i - h_j) > 0.05:
                        continue
                    delta = mid_j - mid_i
                    axial_off = float(delta @ ax_i)
                    if abs(axial_off) > 0.05:
                        continue
                    perp = delta - axial_off * ax_i
                    sep = float(np.linalg.norm(perp))
                    if abs(sep - LOCATING_SLOT) < 0.02:
                        used.update((i, j))
                        slot_count += 1
                        x_dir = perp / sep
                        p0_mid = 0.5 * (mid_i + mid_j) - 0.5 * h_i * ax_i
                        plug_plane = cq.Plane(origin=vec(p0_mid), xDir=vec(x_dir), normal=vec(ax_i))
                        plugs.append(
                            cq.Workplane(plug_plane)
                            .slot2D(sep + slot_nom + 0.1, slot_nom + 0.1)
                            .extrude(h_i)
                            .val()
                        )
                        break
            want = exp[t] if (exp is not None and t in exp) else None
            if want is not None:
                if (
                    round_counts[t] != want
                    or free_counts[t] != want
                    or slot_count != want
                    or len(halves) != 2 * want
                ):
                    raise ValueError(
                        f"plug_bores(located=True): for {t:g} mm expected {want} round/{want} slot "
                        f"({2 * want} half-arcs)/{want} free features, found {round_counts[t]} round/"
                        f"{slot_count} slot ({len(halves)} half-arcs)/{free_counts[t]} free"
                    )
            elif (
                round_counts[t] == 0
                or free_counts[t] != round_counts[t]
                or slot_count != round_counts[t]
                or len(halves) != 2 * slot_count
            ):
                raise ValueError(
                    f"plug_bores(located=True): invalid located dowel features for {t:g} mm "
                    f"(found {round_counts[t]} round, {slot_count} slot ({len(halves)} half-arcs), "
                    f"{free_counts[t]} free)"
                )
    else:
        for t in targets:
            want = exp[t] if (exp is not None and t in exp) else None
            if want is not None:
                if round_counts[t] != want:
                    raise ValueError(
                        f"plug_bores: for {t:g} mm expected {want} full-circle bores, found {round_counts[t]}"
                    )
            elif round_counts[t] == 0:
                raise ValueError(f"plug_bores: expected full-circle bores of diameter {[t]} mm not found in solid")

    result = solid
    for plug in plugs:
        result = result.fuse(plug)
    result = result.clean()
    if len(result.Solids()) != 1 or not result.isValid():
        raise ValueError(
            f"plug_bores: invalid result ({len(result.Solids())} solids, valid={result.isValid()})"
        )
    return result


def verify_located_dowel_features(solid: cq.Shape, loc_counts: Mapping[float, int]) -> None:
    """Verify `solid` contains exact locating-slot (paired 180° concave half-arcs at `LOCATING_SLOT_WIDTH[d][0]`
    separated perpendicularly by `LOCATING_SLOT`) and opened free-hole (`d + FREE_PIN_OPEN`) counts for every
    dowel diameter `d` with `loc_counts[d] > 0`, and zero locating slots for any `d` with `loc_counts[d] == 0`
    (CARBON-R16-4)."""
    if not loc_counts:
        return
    targets: dict[float, int] = {}
    for k, v in loc_counts.items():
        kf = _check_finite("loc_counts key", k, positive=True)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"verify_located_dowel_features: count for {kf:g} mm must be a non-negative int, got {v!r}")
        if kf not in LOCATING_SLOT_WIDTH:
            raise ValueError(f"verify_located_dowel_features: no locating slot width defined for {kf:g} mm")
        targets[kf] = v

    free_counts: dict[float, int] = {t: 0 for t in targets}
    slot_halves: dict[float, list[tuple[np.ndarray, np.ndarray, float]]] = {t: [] for t in targets}
    for face in solid.Faces():
        surf = BRepAdaptor_Surface(face.wrapped)
        if surf.GetType() != GeomAbs_Cylinder or face.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        span = abs(surf.LastUParameter() - surf.FirstUParameter())
        cyl = surf.Cylinder()
        dia = 2.0 * cyl.Radius()
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        loc = cyl.Axis().Location()
        axis = cyl.Axis().Direction()
        origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
        direction = np.array([axis.X(), axis.Y(), axis.Z()], dtype=float)
        p0 = origin + direction * v0
        p1 = origin + direction * v1
        if span >= 2.0 * math.pi - 1e-2:
            free_hit = next((t for t in targets if abs(dia - (t + FREE_PIN_OPEN)) < 0.01), None)
            if free_hit is not None:
                free_counts[free_hit] += 1
        elif abs(span - math.pi) < 0.1:
            slot_hit = next((t for t in targets if abs(dia - LOCATING_SLOT_WIDTH[t][0]) < 0.005), None)
            if slot_hit is not None:
                mid = 0.5 * (p0 + p1)
                height = float(np.linalg.norm(p1 - p0))
                unit_axis = (p1 - p0) / height
                slot_halves[slot_hit].append((mid, unit_axis, height))

    for t, want in targets.items():
        halves = slot_halves[t]
        used: set[int] = set()
        slot_count = 0
        for i in range(len(halves)):
            if i in used:
                continue
            mid_i, ax_i, h_i = halves[i]
            for j in range(i + 1, len(halves)):
                if j in used:
                    continue
                mid_j, ax_j, h_j = halves[j]
                if abs(float(ax_i @ ax_j)) < 0.999 or abs(h_i - h_j) > 0.05:
                    continue
                delta = mid_j - mid_i
                axial_off = float(delta @ ax_i)
                if abs(axial_off) > 0.05:
                    continue
                perp = delta - axial_off * ax_i
                sep = float(np.linalg.norm(perp))
                if abs(sep - LOCATING_SLOT) < 0.02:
                    used.update((i, j))
                    slot_count += 1
                    break
        if slot_count != want or len(halves) != 2 * want:
            raise ValueError(
                f"verify_located_dowel_features: for {t:g} mm expected {want} locating slot(s) "
                f"({2 * want} half-arcs at {LOCATING_SLOT_WIDTH[t][0]:.3f} mm), found {slot_count} slot(s) "
                f"({len(halves)} half-arcs)"
            )
        if want > 0 and free_counts[t] != want:
            raise ValueError(
                f"verify_located_dowel_features: for {t:g} mm expected {want} free pin hole(s) "
                f"at {t + FREE_PIN_OPEN:g} mm, found {free_counts[t]}"
            )


_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 9: "nine"}


def dowel_fit_note(
    diameter: float,
    located: bool = True,
    circles: int = 1,
    *,
    match_ream: bool = False,
    torque_pins: bool | None = None,
) -> str:
    """Order note for a part's dowel holes (OPUS-R3-4, NEON-R4-2, CARBON-R4-1, CARBON-R4-2, OPUS-R12-1, OPUS-R12-3,
    NEON-R14-1, CARBON-R14-1, CARBON-R14-4).

    CNC round F7 dowel holes are modeled REAM_STOCK (0.2 mm) small directly in exported STEP files (CNC parts never
    export DXFs) and reamed on assembly with the kit's 4 F7 / 3 F7 chucking reamers. Holding ±0.02 mm on CNC
    non-reamable locating slots (`located=True`) and 3-pin dowel bolt-circle true positions (`located=False`) requires
    selecting JLCCNC's ±0.02 mm precision CNC tier and uploading the generated 2D callout PDF alongside the STEP
    (default STEP-only orders use length-banded ISO 2768-m: ±0.10 mm to 6 mm, ±0.20 mm >6..30 mm). Pass
    `match_ream=True` for laser/sheet parts (L14, W03, W04, W07) whose dowel holes are omitted (plugged solid in STEP
    and DXF) so they are concentrically registered on two opposite 3.4 mm shanks, C-clamped to the un-reamed CNC output
    adapter, and transfer-drilled/match-reamed (or, in C3's `located=True` 2-pin fallback, hole #2 spotted through the
    CNC slot with a transfer punch and drilled/reamed/filed off the adapter)."""
    diameter = _check_finite("diameter", diameter, positive=True)
    if diameter not in HOLE_F7:
        raise ValueError(f"unknown dowel diameter {diameter:g} mm (expected one of {sorted(HOLE_F7)})")
    if isinstance(circles, bool) or not isinstance(circles, int) or circles < 1:
        raise ValueError(f"circles must be a positive int, got {circles!r}")
    if not isinstance(located, bool):
        raise ValueError(f"located must be bool, got {located!r}")
    if not isinstance(match_ream, bool):
        raise ValueError(f"match_ream must be bool, got {match_ream!r}")
    if torque_pins is not None and not isinstance(torque_pins, bool):
        raise ValueError(f"torque_pins must be bool or None, got {torque_pins!r}")
    if not located and torque_pins is False:
        raise ValueError("3-pin dowel patterns (located=False) must carry torque (torque_pins cannot be False)")
    if located and diameter not in LOCATING_SLOT_WIDTH:
        raise ValueError(f"no locating slot width defined for dowel diameter {diameter:g} mm")
    carries_torque = (not located or match_ream) if torque_pins is None else torque_pins
    low, high = HOLE_F7[diameter]
    pilot = diameter - REAM_STOCK
    if match_ream and located:
        slot_nom, slot_tol = LOCATING_SLOT_WIDTH[diameter]
        scope = "dowel holes" if circles == 1 else f"dowel holes across all {_COUNT_WORDS.get(circles, str(circles))} actuator pin circles"
        return (
            f"Omit all {scope} from the laser/sheet cut (left solid in STEP/DXF to stay >= 50% of plate thickness and "
            f"avoid ±0.13 mm laser-pilot runout): register concentrically to the un-reamed CNC output adapter on two "
            f"opposite 3.4 mm shanks and clamp flat (after bending on bent sheet); transfer-drill hole #1 at "
            f"{pilot:g} mm through the adapter's round pilot and match-ream hole #1 in one pass to {diameter:g} F7 "
            f"({diameter + low:.3f} to {diameter + high:.3f} mm); bank the {diameter:g} mm transfer punch firmly "
            f"against the far end of the adapter's {slot_nom:.3f} ±{slot_tol:.2f} mm CNC locating slot (away from "
            f"hole #1) before striking to spot hole #2 (never spin a drill bit or reamer inside the finished "
            f"±{slot_tol:.2f} mm CNC slot); unclamp the CNC adapter, then drill {pilot:g} mm, ream {diameter:g} F7, "
            f"and needle-file {LOCATING_SLOT:g} mm toward hole #1 in the sheet/disc alone so the filed slot matches "
            f"the centred [-0.15, +0.15] mm CNC slot (position #3 stays solid and takes no dowel). Two m6 dowels held "
            "in the actuator output with "
            + (
                "retaining compound locate the part and carry the joint's peak torque."
                if carries_torque
                else "retaining compound locate the part, and the screws carry the torque."
            )
        )
    if match_ream:
        if circles == 1:
            return (
                f"Omit all three dowel holes from the laser/sheet cut (left solid in STEP/DXF to stay >= 50% of plate "
                f"thickness and avoid ±0.13 mm laser-pilot runout): register concentrically to the un-reamed {pilot:g} mm "
                f"CNC output adapter on two opposite 3.4 mm shanks and clamp with C-clamps (after bending on bent sheet), "
                f"transfer-drill {pilot:g} mm through the adapter's pilots, then match-ream the clamped stack in one pass "
                f"to {diameter:g} F7 ({diameter + low:.3f} to {diameter + high:.3f} mm) for three m6 dowels held in the "
                "actuator output with retaining compound."
            )
        total = _COUNT_WORDS.get(3 * circles, str(3 * circles))
        group = _COUNT_WORDS.get(circles, str(circles))
        return (
            f"Omit all {total} dowel holes (three on each of the {group} actuator pin circles) from the laser/sheet "
            f"cut (left solid in STEP/DXF): register concentrically to the un-reamed {pilot:g} mm CNC output adapter on "
            f"two opposite 3.4 mm shanks and clamp with C-clamps, transfer-drill {pilot:g} mm through the adapter's "
            f"pilots, then match-ream the clamped stack in one pass to {diameter:g} F7 "
            f"({diameter + low:.3f} to {diameter + high:.3f} mm)."
        )
    if located:
        slot_nom, slot_tol = LOCATING_SLOT_WIDTH[diameter]
        prefix = (
            "Of the three dowel holes"
            if circles == 1
            else f"On each of the {_COUNT_WORDS.get(circles, str(circles))} actuator pin circles (three dowel holes each)"
        )
        pin_label = "hardened ISO 8734 m6" if (carries_torque and diameter >= 4.0) else "m6"
        tail = (
            f"Two {pin_label} dowels, held in the actuator output with retaining compound, locate the part and carry the joint's peak torque."
            if carries_torque
            else "Two m6 dowels, held in the actuator output with retaining compound (a slip fit there too), locate the part, and the screws carry the torque."
        )
        return (
            f"{prefix}, cut the first round hole at {pilot:g} mm as modeled in STEP (not to size: reamed on assembly to "
            f"{diameter:g} F7, {diameter + low:.3f} to {diameter + high:.3f} mm) and machine the second as a slot "
            f"{slot_nom:.3f} ±{slot_tol:.2f} mm wide ({slot_nom - slot_tol:.3f} to {slot_nom + slot_tol:.3f} mm, "
            f"select JLCCNC's ±{slot_tol:.2f} mm precision CNC tier and attach the 2D callout PDF; a slot cannot be "
            f"reamed) and {LOCATING_SLOT:g} mm longer along the chord (centred ±{LOCATING_SLOT / 2:g} mm on nominal pin "
            f"#2); the third is opened to {diameter + FREE_PIN_OPEN:g} mm and takes no dowel. {tail}"
        )
    if circles == 1:
        return (
            f"Cut all three dowel holes at {pilot:g} mm as modeled in STEP (not to size), true position within "
            f"±{CNC_LINEAR_TOL:.2f} mm on the pin circle (select JLCCNC's ±{CNC_LINEAR_TOL:.2f} mm precision CNC tier "
            f"and attach the 2D callout PDF): they are reamed on assembly to {diameter:g} F7 "
            f"({diameter + low:.3f} to {diameter + high:.3f} mm) for three m6 dowels held in the actuator output with "
            "retaining compound."
        )
    total = _COUNT_WORDS.get(3 * circles, str(3 * circles))
    group = _COUNT_WORDS.get(circles, str(circles))
    return (
        f"Cut all {total} dowel holes (three on each of the {group} actuator pin circles) at {pilot:g} mm as modeled "
        f"in STEP (not to size), true position within ±{CNC_LINEAR_TOL:.2f} mm on each pin circle (select JLCCNC's "
        f"±{CNC_LINEAR_TOL:.2f} mm precision CNC tier and attach the 2D callout PDF): they are reamed on assembly to "
        f"{diameter:g} F7 ({diameter + low:.3f} to {diameter + high:.3f} mm) for three m6 dowels per actuator output "
        "held with retaining compound."
    )


def dowel(
    actuator: Actuator,
    through: float,
    *,
    spacer: float = 0.0,
    spacer_tol: float = 0.10,
    through_tol: float | None = None,
    capped: bool = False,
    cap_tol: float = 0.20,
    max_proud: float = 0.0,
    hardened: bool = False,
) -> FastenerSpec:
    """ISO 2338 (or hardened ISO 8734 when `hardened=True`) dowel for an output flange: the longest stock length that
    seats in the flange's pin hole (`depth` deep) plus the `through` mm of part above it.

    - Single-part open joints (`spacer=0, capped=False`): engages >= 2.0 mm at -DOWEL_LENGTH_TOL and stays within
      `max_proud` at +DOWEL_LENGTH_TOL on a thin stack (`through - through_tol`; OPUS-R4-1, NEON-R13-3, OPUS-R13-6).
    - Multi-part torque stacks (`spacer > 0`, e.g. L05+L02, L05+L06, L12+L06, L13+L14, W06+W03/W04/W07): enforces
      >= 3.0 mm total entry into the driven part past a thick spacer (`spacer + spacer_tol`) at -DOWEL_LENGTH_TOL so
      >= 2.2 mm cylindrical wall bears beyond the ISO 2338 end chamfer, while worst-case protrusion at
      +DOWEL_LENGTH_TOL on a thin stack (`through - through_tol`) stays <= `max_proud` into open space outboard.
      When `through_tol` is omitted with `spacer > 0`, it defaults to `spacer_tol`, and an explicit
      `through_tol < spacer_tol` is rejected (Deep-W2 CRIT-1, OPUS-R12-1, NEON-R13-3, OPUS-R13-6, NEON-R14-5).
    - Capped locating adapters (`capped=True`, e.g. A11 under solid A05): forbids `max_proud > 0` and reserves
      `max(cap_tol, through_tol) + 0.20` mm below the nominal outer face at +DOWEL_LENGTH_TOL so an ISO 2768-m thin
      adapter can never jack the driven plate off its seat (Deep-W2 CRIT-1, NEON-R13-3).
    - `hardened=True` emits hardened alloy-steel ISO 8734 (550..650 HV30, 300 MPa single-shear allowable at SF=2.0)
      for 2-pin `locate=True` torque-carrying 4 mm leg fallbacks where RS03 (181 MPa) and RS06 (138 MPa) exceed
      unhardened ISO 2338's 120 MPa allowable (OPUS-R15-3).
    """
    pins = actuator.geometry.output_pins
    if pins is None or pins.depth <= 0:
        raise ValueError(f"{actuator.model} has no dowel holes to fill")
    if not isinstance(capped, bool):
        raise ValueError(f"capped must be bool, got {capped!r}")
    if not isinstance(hardened, bool):
        raise ValueError(f"hardened must be bool, got {hardened!r}")
    through = _check_finite("through", through, positive=True)
    spacer = _check_finite("spacer", spacer, non_negative=True)
    if spacer > through:
        raise ValueError(f"spacer ({spacer:g} mm) cannot exceed through ({through:g} mm)")
    spacer_tol = _check_finite("spacer_tol", spacer_tol, non_negative=True)
    if through_tol is None:
        eff_through_tol = spacer_tol if spacer > 0.0 else 0.0
    else:
        eff_through_tol = _check_finite("through_tol", through_tol, non_negative=True)
    if spacer > 0.0 and eff_through_tol < spacer_tol - 1e-9:
        raise ValueError(
            f"through_tol ({eff_through_tol:g} mm) cannot be less than spacer_tol ({spacer_tol:g} mm) when spacer > 0"
        )
    cap_tol = _check_finite("cap_tol", cap_tol, non_negative=True)
    max_proud = _check_finite("max_proud", max_proud, non_negative=True)
    if capped and max_proud > 0.0:
        raise ValueError(f"capped=True forbids protrusion, cannot combine with max_proud={max_proud:g} > 0")
    min_reach = pins.depth + (spacer + spacer_tol + 3.0 if spacer > 0 else 2.0)
    if capped:
        max_reach = pins.depth + through - (max(cap_tol, eff_through_tol) + 0.20)
    else:
        max_reach = pins.depth + (through - eff_through_tol) + max_proud
    fits = [
        length
        for length in DOWEL_LENGTHS
        if length - DOWEL_LENGTH_TOL >= min_reach - 1e-6
        and length + DOWEL_LENGTH_TOL <= max_reach + 1e-6
    ]
    if not fits:
        raise ValueError(
            f"{actuator.model}: no stock dowel fits {pins.depth} mm of flange plus {through:.1f} (±{eff_through_tol:.2f}) mm of part"
        )
    standard = "ISO 8734" if hardened else "ISO 2338"
    label = f"ISO 8734 hardened dowel pin {pins.diameter:g} m6 x {fits[-1]}" if hardened else f"ISO 2338 dowel pin {pins.diameter:g} m6 x {fits[-1]}"
    return FastenerSpec(
        label,
        length=fits[-1],
        size=f"{pins.diameter:g} m6 x {fits[-1]}",
        kind="dowel",
        standard=standard,
        diameter=pins.diameter,
        stack_tol=eff_through_tol if not capped else max(cap_tol, eff_through_tol),
    )
