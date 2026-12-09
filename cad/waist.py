"""The waist: where the top module meets a lower module. Legs, the wheeled base and the stand all present it.

The torso's side pans end in four tabs that bolt down onto the lower module's top plate. Each lower module cuts
the same four holes, from here, for steel clinch nuts that SendCutSend presses in from below, so the threads outlast
many swaps. The top plates differ in thickness, so each module lists its own tab screws, computed here from its
plate and the nut. The plate whose top face is the waist plane carries the base frame at the height its module holds
it.
"""

from __future__ import annotations

from dataclasses import dataclass

from cad.lib import build as b
from cad.lib.part import Fastener
from spec.robot import DIMENSIONS, MASS_BUDGET, TARGET_MASS_KG

INCH = 25.4
WAIST_Z = DIMENSIONS.waist * 1000.0
"""The waist plane in the base frame, mm. tests/test_modules.py holds the pelvis plate's top face to it."""
SCREWS = tuple((x, side * y) for side in (1.0, -1.0) for x, y in ((44.5, 113.0), (-44.5, 113.0)))
"""Where the side pans' four tab screws land, mm in the base frame: 7.5 mm in from the top plates' front and back
edges, past the nut's least edge distance. tests/test_waist.py measures it on every plate."""
TAB = 0.125 * INCH
"""The side pans' sheet, mm, which their tabs are bent from: 0.125 in 5052 (struct S-7, S-11). cad.torso reads it."""

NUT_SKU = "PEM S-M4-0"
NUT = f"{NUT_SKU} self-clinching nut, installed by SendCutSend"
"""SendCutSend's M4 clinch nut for aluminium. The dimensions below are from their hardware catalog (2026-11-18)."""
NUT_XOMETRY = f"{NUT_SKU} self-clinching nut, installed by Xometry if its quote offers it, otherwise pressed in with the bench vise"
"""The same nut in P02, whose 0.160 in plate only Xometry cuts (bom/items.yaml), so SendCutSend never sees it. The
wording is docs/build.md section 3's; tests/test_review_r4_leftovers.py holds each label to its plate's vendor."""
NUT_HOLE = 0.212 * INCH
"""H, the hole it is pressed into."""
NUT_EDGE = 0.272 * INCH
"""K, the least distance from the hole's centre to a cut edge."""
NUT_BELOW = 0.079 * INCH
"""T, how far the nut stands out under the plate once pressed in from below. Its thread ends there."""
NUT_BELOW_TOL = 0.25
"""PEM S-M4-0 datasheet barrel tolerance (+-0.25 mm on T = 2.00 mm; NEON-R3-6)."""
NUT_BELOW_MIN = 2.00 - NUT_BELOW_TOL
"""Minimum PEM S-M4-0 barrel projection below the plate (T_min = 1.75 mm; W4-IMPR-1)."""
NUT_BELOW_MAX = 2.00 + NUT_BELOW_TOL
"""Maximum PEM S-M4-0 barrel projection below the plate (T_max = 2.25 mm; NEON-R3-6)."""
NUT_SHANK_MIN = 0.69
"""PEM S-M4-0 minimum shank height A_min clinched inside the sheet (mm, PEM CL-13 datasheet; W4-IMPR-1)."""
NUT_SHANK_MAX = 0.77
"""PEM S-M4-0 shank height A_max clinched inside the sheet (mm, PEM CL-13 datasheet; NEON-R3-6)."""
TAB_TOL = 0.005 * INCH
"""ASTM B209 sheet thickness tolerance (+-0.005 in = 0.127 mm) on 0.125 in 5052 side-pan tabs."""
PLATE_TOL = 0.006 * INCH
"""ASTM B209 Table 3 thickness tolerance (+-0.006 in = 0.152 mm) on 0.160 in 6061 waist plate (P02)."""
PLATE_TOL_QUARTER = 0.012 * INCH
"""ASTM B209 Table 3 thickness tolerance (+-0.012 in = 0.305 mm) on 0.250 in 6061 waist plates (S01, W02), matching
cad/wheels.py CORE_TOL (NEON-R7-3)."""


def plate_tol(plate: float) -> float:
    """ASTM B209 Table 3 thickness tolerance (±mm) for a 6061 waist plate of thickness `plate` mm (NEON-R7-3, NEON-R12-2)."""
    plate = b._check_finite("plate", plate, positive=True)
    return PLATE_TOL if plate <= 0.190 * INCH + 1e-6 else PLATE_TOL_QUARTER
NUT_TORQUE_OUT = 2.37
"""N·m that turns a PEM S-M4-0 out of 5052-H34 (PEM datasheet, CL-13). No 6061 figure is published; 6061-T6 is
harder, so this is the lower bound."""
HOIST_CATCH = 1600.0
"""N, the peak pull when the hoist catches the falling robot: docs/fixtures.md's estimate, seven to eight times the
robot's weight at its mass budget (tools.fixtures.DESIGN_LOAD). It was 1.5 kN at 21.15 kg, which is 6.99 times the
weight at 21.88 kg; tests/test_review_r4_order2.py holds the ratio."""
BELOW_WAIST = ("leg_actuators", "structure", "hardware", "fasteners")
"""The mass groups with anything below the waist, each taken whole at its cap: more than the legs module can weigh."""
CATCH_LOAD_PER_TAB = HOIST_CATCH * sum(c.cap_kg for c in MASS_BUDGET if c.group in BELOW_WAIST) / TARGET_MASS_KG / 4
"""N on one tab when the hoist catches the robot: the share of the peak that hangs below the waist, on four tabs. It
follows the mass budget (272 N at 21.88 kg); it was typed in as 208 N from 11.0 of 19.8 kg (Fable r3 structure
review). tests/test_tab_torque.py holds the CAD's legs module under the share used here."""
TAB_TORQUE = 1.5
"""N·m for the tab screws (R3-ST-5): about 1.9 kN of preload each, almost seven times the catch load per tab, and well under
the nut's torque-out, so a screw that binds turns in its thread before the nut turns in the plate."""
TAB_THREADLOCKER = "Loctite 222"
"""Low strength, so a cured thread breaks away under the nut's torque-out. Loctite 243's breakaway on a small screw
can reach it, and the waist is the joint meant to be undone at every module swap (R3-ST-5)."""


@dataclass(frozen=True)
class TabScrew:
    length: int
    stack: float
    """What the head clamps: the tab or hanger plate, and the washer if there is one."""
    washer: bool = False

    @property
    def spec(self) -> b.FastenerSpec:
        return b.FastenerSpec(
            f"ISO 4762 M4x{self.length} socket head, 12.9" + (", on a DIN 125 washer" if self.washer else ""),
            length=self.length,
            washers=int(self.washer),
            thread="M4",
            kind="screw",
            standard="ISO 4762",
        )

    def tip_below(self, plate: float) -> float:
        """How far the tip reaches under the underside of a `plate`-thick top plate, mm."""
        return self.length - self.stack - plate


def worst_case_engagement(
    screw: TabScrew, plate: float, stack_tol: float | None = None
) -> tuple[float, float]:
    """Worst-case short tip projection below `plate` (mm) and global-minimum full-thread engagement (mm) past ISO 4753's
    2P screw point chamfer across (A_min, T_min), including -js15 screw tolerance, `stack_tol`, and DIN 125 washer
    tolerance when washered (OPUS-R4-2, W4-IMPR-1, NEON-R13-5)."""
    plate = b._check_finite("plate", plate, positive=True)
    b._check_finite("screw.stack", screw.stack, positive=True)
    b._check_finite("screw.length", screw.length, positive=True)
    if stack_tol is None:
        stack_tol = TAB_TOL + plate_tol(plate)
    else:
        stack_tol = b._check_finite("stack_tol", stack_tol, non_negative=True)
    tol = stack_tol + (b.WASHER_TOL["M4"] if screw.washer else 0.0)
    tip_min = screw.tip_below(plate) - b.length_tolerance(screw.length) - tol
    full_engaged = min(NUT_SHANK_MIN + NUT_BELOW_MIN, NUT_SHANK_MIN + tip_min - b.POINT_PITCHES * b.PITCH["M4"])
    return tip_min, full_engaged


def tab_screw(
    grip: float,
    plate: float,
    washer: bool = False,
    *,
    stack_tol: float | None = None,
    bounded: bool = False,
) -> TabScrew:
    """The shortest standard M4 that clamps `grip` and runs out through the far end of the nut under `plate`.

    All three robot lower modules (P02, S01, W02) use `bounded=False`, enforcing worst-case -js15 screw tolerance,
    sheet and washer tolerances (`stack_tol` + `WASHER_TOL["M4"]` if washered), PEM S-M4-0 T_max (2.25 mm), and >= 2.5 full
    pitches past a 2P screw point chamfer (NEON-R3-6, OPUS-R4-2, OPUS-R9-4). P02 fits a DIN 125 washer (`washer=True`) so M4x12
    achieves 3.49 P (2.44 mm) worst-case full-thread engagement, capped at A_min + T_min (+0.98 mm tip past T_max),
    while limiting L01 flange drop to 1.2 mm. Only the dry-fitted C9 plywood hanger plate
    (`tools/fixtures.py:hanger_screw`, adjusted on the bench with washers) passes `bounded=True`.
    """
    grip = b._check_finite("grip", grip, positive=True)
    plate = b._check_finite("plate", plate, positive=True)
    if stack_tol is not None:
        stack_tol = b._check_finite("stack_tol", stack_tol, non_negative=True)
    stack = grip + (b.WASHER_THICKNESS["M4"] if washer else 0.0)
    min_full = 2.5 * b.PITCH["M4"]
    for length in b.STANDARD_LENGTHS:
        screw = TabScrew(length, stack, washer)
        if bounded:
            if screw.tip_below(plate) >= NUT_BELOW:
                return screw
        else:
            tip_min, full_engaged = worst_case_engagement(screw, plate, stack_tol)
            if tip_min >= NUT_BELOW_MAX - 1e-6 and full_engaged >= min_full - 1e-6:
                return screw
    raise ValueError(f"no standard M4 runs through a clinch nut under {plate} mm with {grip} mm of grip")


def fasteners(
    plate_id: str,
    plate: float,
    order: int | None = None,
    nut: str = NUT,
    *,
    washer: bool = False,
    bounded: bool = False,
) -> list[Fastener]:
    """The tab screws and clinch nuts of one lower module, whose top plate `plate_id` is `plate` mm thick. `order`
    overrides the order of the module that builds them, for a plate bought with another module (P02, R3-ST-13), and
    `nut` the nut's label, for a plate SendCutSend does not cut."""
    return [
        Fastener(
            tab_screw(TAB, plate, washer=washer, bounded=bounded).spec,
            4,
            f"T01 tabs into {plate_id}'s clinch nuts: start by hand, {TAB_TORQUE:g} N·m, {TAB_THREADLOCKER}, not 243",
            sided=False,
            order=order,
            on=plate_id,
            torque_nm=TAB_TORQUE,
            threadlocker=TAB_THREADLOCKER,
        ),
        Fastener(
            nut,
            4,
            f"{plate_id}, for the torso's tab screws",
            sided=False,
            order=order,
            on=plate_id,
            torque_nm="n/a",
            threadlocker="none",
        ),
    ]


def screw_holes(top: float, thickness: float) -> list:
    """The four clinch-nut holes, through a plate whose top face is at `top`."""
    return [
        b.through_hole((x, y, top - thickness - 0.5), (0.0, 0.0, 1.0), NUT_HOLE, reach=thickness + 1.0)
        for x, y in SCREWS
    ]
