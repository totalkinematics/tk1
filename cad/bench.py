"""Bench fixtures: the first parts to make, for the single-actuator tests that come before any robot part.

X01 is a vertical aluminum plate that holds one actuator and carries its heat. The RS03 bolts straight to
it. X02 bolts to the output and clamps a
500 mm flat bar, so weights hung on the bar load the actuator with a known torque. X03 are the feet.
X06 is the gauge that sets hip roll to zero on the finished leg. The RS02, RS06 and RS00 do not fit X01, so each
screws to an adapter ring (X09, X07, X08) that bolts behind X01 into the RS03's holes, and a spacer (X11, X10) or
converter (X12) brings its output up to X02. The RS02's M3 circle (73 mm) runs 0.5 mm outside X01's 72 mm bore: cut in
X01, its holes would be open notches, which no countersinking service takes. X13 is the printed cover over the bench
supply's screw terminals; it carries the supply's fused, switched mains inlet, and its top wall is open over the supply's
voltage trimmer and LED. X14 is the proof-load lever: a plate bolted to the RS03's output, or the RS02's, for a moment
across the axis that the printed X02 and its bar cannot carry. It stands on a dedicated spacer disc (X15 for the RS03
or X16 for the RS02), which goes down X01's bore as X02 does, so the lever runs above X01's face. X02 and X14 are
alternatives on one output, never fitted together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cad.lib import build as b
from cad.lib.part import Assembly, Fastener, Part
from cad.lib.sheet import flat_plate
from spec.actuators import EL05, RS00, RS02, RS03, RS06, Actuator

PLATE = 6.35
SIDE = 250.0
AXIS_Z = 150.0
BAR = (1.0 * 25.4, 0.25 * 25.4)
"""Lever bar section: 1 x 1/4 in 6061 flat, what a US store sells (R3-BP-8). The slot is cut 0.3 mm wider."""
BAR_WIDTH, BAR_THICKNESS = BAR
OUTPUT_FLOOR = 6.2
"""X02's output-mounting floor above the output flange (exact 31 x 0.2 mm FDM layers, giving >= MIN_BOTTOM_GAP = 0.2 mm
clearance even under 2 * PRINT_TOL on X02+X10->RS06). All 12 output screw heads and DIN 125 washers seat on this plane."""
HEAD_CLEARANCE = 5.6
"""Raised bar-seat pedestal height above OUTPUT_FLOOR (exact 28 x 0.2 mm FDM layers): clears the tallest installed
output screw head + DIN 125 washer (4.0 + 0.8 + 0.10 tol = 4.90 mm) by 0.80 mm nominal (0.50 mm worst-case even under
-PRINT_TOL) so the 1 x 1/4 in. bar seats flat on X02's clamp pedestals without colliding with any output bolt (NEON-R15-1)."""
SLOT_DEPTH = 6.0
"""Depth of X02's bar slot above the raised bar-seat pedestals. The 6.35 mm bar stands 0.35 mm proud, so the two M5x12
clamp screws pull it down solidly onto both pedestals at x = +-24 mm."""
BAR_SEAT = OUTPUT_FLOOR + HEAD_CLEARANCE
"""Height of X02's raised bar-seating pedestals above the output flange, mm (11.8 mm)."""
ADAPTER = BAR_SEAT + SLOT_DEPTH
"""X02's total height above the output flange, mm (17.8 mm = 6.2 output floor + 5.6 head clearance + 6.0 slot walls)."""
BAR_INSERT = 6.2
"""Effective clamp-screw thread room below X02's raised bar seat, mm: keeps M5x12 on a 1.0 mm DIN 125 washer engaging
4.65 mm inside the 5.8 mm brass heat-set insert seated in the 7.0 mm blind pocket (4.8 mm solid PA6-CF underneath)."""
INSERT_LENGTH = 5.8
"""CNC Kitchen's short M5 heat-set insert, M5 x 5.8 mm (Prusa's listing of it, read 2026-11-21). Seated flush with
X02's raised bar seat (BAR_SEAT = 11.8 mm) inside a 7.0 mm blind pocket (INSERT_POCKET), leaving 1.2 mm flash relief
and 4.8 mm solid PA6-CF below (R4-ST-6, NEON-R15-1)."""
INSERT_POCKET = 7.0
"""Blind depth of X02's M5 insert pockets below BAR_SEAT, mm: 1.2 mm flash/tip clearance past INSERT_LENGTH (5.8 mm)
while retaining 4.8 mm solid PA6-CF above X02's underside (NEON-R15-1)."""
INSERT_HOLE = 6.4
"""The hole that insert is pressed into, mm: the figure CNC Kitchen gives for M5, and Xometry's standard-insert table
for M5 x 0.8 (search of 2026-11-21; the maker's own drawing was not opened, so check it on the bag before printing).
An M5 tap drill, 4.2 mm, does not let the insert start."""
X02_BOLT_WELL_DIA = 10.6
"""Clearance diameter of the open vertical bolt-access wells above OUTPUT_FLOOR on X02, mm: clears DIN 125 M4 washers
(9.0 mm OD) by 0.80 mm/side and M4 socket heads (7.0 mm) by 1.80 mm/side straight through X02's top face (NEON-R15-1)."""
FIXTURE = "fixture"
LEVER = (60.0, 300.0)
"""The proof-load lever X14's width and length. Loaded across the actuator's axis it bends on its 6.35 mm side:
60 x 6.35^2 / 6 = 403 mm3, so 50 MPa at 20 N.m and 99 MPa at 40 N.m, against 6061-T6's 240 MPa yield. The 1 x 1/4 in
bar (25.4 x 6.35 mm) would see 117 and 234 MPa, and X02's two inserts 833 N each in pull-out (R3-AC-4)."""
LEVER_ARM = 250.0
"""From the axis to X14's hook hole: 8.15 kg here is 20 N.m across the axis, 16.3 kg is 40 N.m."""
LEVER_HOOK = b.SCREWS["M8"].clearance
"""The hook hole: clearance for the M8 rod that clamps the weight plates rigid to X14. Hung from a hook they are a
pendulum inside the soak's own frequency (R4-AC-3)."""
LEVER_SPACER = 0.375 * 25.4
"""The spacer discs X15 (RS03) and X16 (RS02) under X14, 0.375 in plate. The RS03's output face is 3.85 mm below X01's
front face, inside the bore, so a lever bolted straight to it lay in X01 (R4-ST-1). On X15/X16 it runs 5.7 mm above
that face: at 40 N.m it sags 2 to 3 mm over X01's edge, more than a 0.250 in disc's 2.5 mm."""
EL05_PINS = 3.0
"""How far the EL05's three fixed drive pins' chamfered tips stand above its output face on el05.stp, mm (the 4 mm
cylindrical barrel ends at 2.7 mm, matching spec.actuators.EL05.geometry.output_pins.depth, and the chamfered tip
reaches 3.0 mm; tests/test_el05_outputs.py:PIN_TIP). C3's flat gauge bar rests on those tips (Audit 2026-12-07,
tk1-spec-cad-8)."""
EL05_GAUGE_SHIM = 0.5
"""mm DIN 988 4 x 8 x 0.5 shim under each EL05 gauge-bar screw head so a sorted M4x12 clears the 3.0 mm thread bottom
by at least MIN_BOTTOM_GAP even on a thin bar while keeping 0.60 mm of full thread on a thick bar (0.42x conservative
strip load at K_STRIP=0.14 / 0.30x at dry K_CLAMP=0.20 when finger-tight <= 0.2 N·m; OPUS-R9-1, OPUS-R10-2)."""
EL05_GAUGE_BAR_TORQUE = 0.2
"""Upper-bound N·m for finger-tight assembly of C3's EL05 gauge bar (no torque driver, no Loctite, never 0.35 N·m):
preloads 357 N at K_STRIP=0.14 (0.42x <= 0.50x) and 250 N at dry K_CLAMP=0.20 (0.30x) against 841 N conservative
6061-T6 strip load on 0.60 mm worst-case sorted full thread (OPUS-R9-1, OPUS-R10-2)."""
BAR_TOL = 0.15
"""mm thickness tolerance either way on rolled 1/4 in 6061 flat bar."""
PRINT_TOL = 0.20
"""mm thickness tolerance either way on printed bench parts (X02, X10, X11)."""
PLATE_TOL = 0.012 * 25.4
"""±mm ASTM B209 Table 3 thickness tolerance on 0.250 in. (6.35 mm) 6061-T6 laser plates (X01, X07-X09, X14), matching
cad/wheels.py CORE_TOL and cad/waist.py PLATE_TOL_QUARTER (CARBON-R7-1, NEON-R7-4)."""
LEVER_SPACER_TOL = 0.015 * 25.4
"""±mm ASTM B209 / SendCutSend thickness tolerance on 0.375 in. (9.525 mm) 6061-T6 laser spacers X15 and X16 (CARBON-R7-1)."""
LEVER_STACK_TOL = PLATE_TOL + LEVER_SPACER_TOL
"""Combined ±mm linear ASTM B209 thickness tolerance for the two-plate X14 + X15/X16 proof-load stack (CARBON-R7-1)."""
BENCH_OUTPUT_TORQUE = 0.8
"""N·m for M4 output screws on DIN 125 washers clamping printed X02 to RS03, RS02 (+X11), and X12 (RS00) during C4
stall holds: at K_STRIP=0.14, 1.43 kN preload stays <= 0.453x conservative 6061-T6 strip load (0.345x on RS03/X12,
0.453x on sorted RS02+X11) and keeps PA6-CF washer bearing stress at 29.9 MPa (21.0 MPa dry at K_CLAMP=0.20, over the
47.7 mm2 DIN 125 annulus around X02's 4.5 mm hole); at dry K_CLAMP=0.20, 1.00 kN preload holds 13.7 N·m friction on RS03
(> 13 N·m stall), 10.8 N·m on RS02 (> 6 N·m stall), and 10.8 N·m on X12 (> 3.0x RS00 3.6 N·m stall and > 8.1 N·m series
X12->RS00 M3 friction; CARBON-R7-1, OPUS-R9-4, OPUS-R10-2, NEON-R16-1, CARBON-R16-1, OPUS-R16-1)."""
BENCH_RS06_OUTPUT_TORQUE = 0.65
"""N·m for sorted M4x18 screws on DIN 125 washers clamping X02+X10 to the RS06's shallow 4.7 mm STEP output during C4
stall hold: at K_STRIP=0.14, 1.16 kN preload stays at 0.473x <= 0.50x conservative strip load (2.45 kN under ISO 7089
±0.10 mm washer tolerance) and 24.3 MPa PA6-CF bearing stress (17.0 MPa dry at K_CLAMP=0.20); at K_CLAMP=0.20, 813 N
preload holds 8.8 N·m friction (> RS06 8 N·m stall; OPUS-R10-2, NEON-R16-1)."""
BENCH_LEVER_TORQUE = 0.75
"""N·m for sorted M4x20/M4x25 screws clamping C4a proof-load lever X14+X15 (RS03) or X14+X16+X11 (RS02) outputs (pure
bending, zero axial torque): at K_STRIP=0.14, 1.34 kN preload stays <= 0.48x conservative strip load (>= 2.79 kN); at
K_CLAMP=0.20, 938 N preload exceeds C4a overturning tension on both RS03 (877 N @ 40 N·m) and RS02 (556 N @ 20 N·m;
OPUS-R10-2)."""
BENCH_M4_HOUSING_TORQUE = 1.2
"""N·m for the eight ISO 10642 M4x12 flat heads clamping RS03's 8 mm housing to bench plate X01 and bolting adapter
rings X07/X08/X09 to X01: under VDI 2230 conical K_csk = 0.175..0.28, 1.71 kN strip-bound preload keeps worst-case
strip ratio at 0.39x (<= 0.50x across X01's ±0.305 mm 1/4 in laser plate tolerance; 0.49x even at flat-collar K=0.14);
dry-cone 1.07 kN preload delivers 63.0 N·m friction torque (> RS03 60 N·m peak and > 5.2x C4a's 204 N/bolt separation
load; OPUS-R8-1, OPUS-R10-2, NEON-R11-1, CARBON-R11-1, OPUS-R11-1)."""
BENCH_RS00_HOUSING_TORQUE = 0.35
"""N·m for the six ISO 10642 M3x10 flat heads clamping RS00's 5 mm housing to bench adapter ring X08: under VDI 2230
conical K_csk = 0.175..0.28, 667 N strip-bound preload keeps worst-case strip ratio at 0.37x (<= 0.50x across X08's
±0.305 mm 1/4 in laser plate tolerance; 0.47x even at flat-collar K=0.14); dry-cone 417 N preload delivers 9.4 N·m
friction torque (> 2.6x RS00 3.6 N·m C4 stall and > 1.8x 5 N·m rated; OPUS-R10-2, NEON-R11-1, OPUS-R11-1)."""
X02_CLAMP_TORQUE = 1.5
"""Upper-bound N·m for the two M5x12 socket heads clamping the flat bar into X02's M5x5.8 brass heat-set inserts in
printed PA6-CF (snug with the L-key's short arm, <= 1.5 N·m, no Loctite: cured Loctite 243 breakaway torque risks
spinning the brass inserts out of the printed bosses; CARBON-R11-1)."""
FOOT_BASE_Z = 10.0
FOOT_SLOT_Z = 8.0
"""Height of X03's slot floor above the bench, mm: X01 rests here, so its M5 holes at z=12 and 28 sit at z=20 and 36."""
FOOT_WALL = 12.0
"""Solid PETG clamp wall on each side of X01 in X03's central boss, mm."""
FOOT_BOSS_Y = PLATE + 2 * FOOT_WALL
"""Total Y width of X03's clamp boss, mm: what the horizontal M5 bolts clamp."""
FOOT_BOSS_Z = FOOT_SLOT_Z + 38.0
ROLL_GAUGE_SEAT_Z = 8.0
"""Height of X06's seating step above its front hook's bottom edge, mm: sits on L02's wall top at z=30."""
LEVER_SPACER_OD = 64.0
"""X02's diameter: it goes down X01's 72 mm bore the same way."""

_CLOCK0 = math.radians(RS02.geometry.output_bolts.first_angle)
"""Exact RS02 clocking offset (16.1 deg) placing RS02 output holes at 0/60/120/180/240/300 deg in XZ — exact 30 deg
midpoints between RS03's 30/90/150/210/270/330 deg holes — maximizing the X14 hole-to-hole web to 3.19 mm (0.502 t >=
0.50 t on 6.35 mm plate; OPUS-R14-1)."""

F_MOUNT = b.frame((0.0, 0.0, AXIS_Z), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
F_RS02_ON_X02 = b.frame(
    (0.0, RS03.geometry.output_height - RS02.geometry.output_height, AXIS_Z),
    (0.0, 1.0, 0.0),
    (math.cos(_CLOCK0), 0.0, math.sin(_CLOCK0)),
)
"""X02's second hole pattern: the RS02's output circle, clocked to the exact 30 deg interleave off the RS03 pattern so
the two sets of screw holes maximize the web between them, placed where an RS02 output face meets X02's underside. The
RS02, RS06 and RS00 all reach X02 on these holes, through their spacer or converter."""

X02_PLANE = RS03.geometry.output_height
"""Where X02's underside sits along the axis: on the RS03's output face. Every output X02 bolts to is brought here."""
RING = PLATE
"""The adapter rings' plate, the same 0.250 in 6061 as X01."""
RING_OD = 110.0
"""Wide enough for the RS03's M4 circle (98 mm) with about 4 mm of wall outside the tapped holes."""
RING_ORIGIN = (0.0, -RING, AXIS_Z)
"""An adapted actuator's mounting face: the ring's back face, behind X01."""


RING_CONE = "M4"
"""SendCutSend's M4 cone (8.0 mm, 1.93 deep) on the rings' M3 holes, so the ISO 10642 M3 heads sit 0.64 mm under the
face that meets X01 instead of 0.36 mm proud in their M3 cone (R3-ST-4)."""
PLATE_CONE = "M4"
"""SendCutSend's M4 cone on X01's eight M4 holes; the heads stand up to 0.48 mm proud on the face away from the actuator."""


def _clocked(origin, degrees: float) -> np.ndarray:
    """A frame on the bench axis at `origin`, clocked `degrees` past the RS02's pattern."""
    t = _CLOCK0 + math.radians(degrees)
    return b.frame(origin, (0.0, 1.0, 0.0), (math.cos(t), 0.0, math.sin(t)))


def _xz(frame, bolts) -> list[np.ndarray]:
    return [np.array((p[0], p[2])) for p in b.circle_points(frame, bolts, 0.0)]


def _web(points_a, diameter_a: float, points_b, diameter_b: float) -> float:
    """The least material between two sets of holes, mm."""
    return min(float(np.linalg.norm(p - q)) - (diameter_a + diameter_b) / 2 for p in points_a for q in points_b)


RS02_ON_X02 = _xz(F_RS02_ON_X02, RS02.geometry.output_bolts)


def _aligned_clock(actuator: Actuator, targets) -> float:
    """The clocking, in degrees, at which every output hole of `actuator` on its ring lands on one of `targets`.
    Of those, the one that keeps the ring's countersinks furthest from its M4 threads for X01's screws."""

    def angle(p) -> float:
        return math.degrees(math.atan2(p[1] - AXIS_Z, p[0]))

    bolts = actuator.geometry.output_bolts
    first = _xz(_clocked(RING_ORIGIN, 0.0), bolts)[0]
    rs03 = _xz(F_MOUNT, RS03.geometry.body_bolts)
    countersink = b.VENDOR_CONES[RING_CONE].major
    best: tuple[float, float] | None = None
    for target in targets:
        degrees = (angle(target) - angle(first)) % 360.0
        frame = _clocked(RING_ORIGIN, degrees)
        miss = max(min(float(np.linalg.norm(p - q)) for q in targets) for p in _xz(frame, bolts))
        if miss > 1e-6:
            continue
        web = _web(_xz(frame, actuator.geometry.body_bolts), countersink, rs03, b.SCREWS["M4"].tap_drill)
        if best is None or web > best[0]:
            best = (web, degrees)
    if best is None:
        raise ValueError(f"no clocking puts the {actuator.model} output pattern on X02's holes")
    return best[1]


RS06_CLOCK = _aligned_clock(RS06, RS02_ON_X02)
F_RS06 = _clocked(RING_ORIGIN, RS06_CLOCK)
"""The RS06 behind X01 on ring X07. Its output pattern is the RS02's, clocked exactly onto X02's RS02 holes."""
RS02_CLOCK = _aligned_clock(RS02, RS02_ON_X02)
F_RS02 = _clocked(RING_ORIGIN, RS02_CLOCK)
"""The RS02 behind X01 on ring X09, clocked so its own output holes land on X02's RS02 holes."""
RS00_CLOCK = max(
    (step * 0.5 for step in range(120)),
    key=lambda deg: _web(
        _xz(_clocked(RING_ORIGIN, deg), RS00.geometry.output_bolts),
        b.SCREWS["M3"].head,
        RS02_ON_X02,
        b.SCREWS["M4"].tap_drill,
    ),
)
"""Degrees the RS00 is clocked on ring X08, so converter X12's counterbores keep clear of its M4 threads."""
F_RS00 = _clocked(RING_ORIGIN, RS00_CLOCK)


def _spacer_t(actuator: Actuator) -> float:
    """A spacer's thickness: from the actuator's output face on its ring up to X02's underside."""
    return X02_PLANE - (-RING + actuator.geometry.output_height)


def _spacer_od(actuator: Actuator) -> float:
    bolts = actuator.geometry.output_bolts
    return bolts.pcd + b.SCREWS[bolts.thread].clearance + 4.0


SPACER_T = _spacer_t(RS06)
SPACER_OD = _spacer_od(RS06)
RS02_SPACER_T = _spacer_t(RS02)
CONVERTER_T = X02_PLANE - (-RING + RS00.geometry.output_height)
CONVERTER_OD = 2 * max(
    RS00.geometry.output_bolts.pcd / 2 + b.SCREWS["M3"].head / 2 + 1.5,
    RS02.geometry.output_bolts.pcd / 2 + b.SCREWS["M4"].tap_drill / 2 + 2.0,
)
CONVERTER_TAP = CONVERTER_T
"""X12's M4 threads for X02's screws run through the plate. Blind, 1 mm short of its 7.85 mm, a 118 deg drill's point
left 0.01 mm of floor, or drilled to the point, a bottoming tap left 3.76 mm of full thread and the M4x10 jammed in it
(Neon re-check 2026-12-02, tk1-hardware-3 R3-3). Through, the thread is full the whole way; the screw stops
BOTTOM_CLEARANCE short of the RS00 output face under it."""
X12_SCREW_ROOM = CONVERTER_T - 1.0
"""How deep X02's screws are sized into X12's through thread: a screw stops BOTTOM_CLEARANCE short of this, so at its
longest, on an X02 printed 0.2 mm thin, its tip stays over 1 mm off the RS00 output face under the thread."""
X12_TORQUE = BENCH_OUTPUT_TORQUE
"""N·m for X02's M4x12 screws on DIN 125 washers into through-tapped X12. Through-tapped, the washered M4x12 engages
5.00 mm nominal (+2.20 mm clear of the RS00 output face at worst-case long/thin) and at least 4.35 mm at the short end
of the tolerances with X02 printed 0.20 mm thick (6.40 mm) and a thick 0.90 mm washer, 2.95 mm (4.21P) of it full thread
past its 2P point: 4.14 kN to strip in 6061-T6. At K_STRIP=0.14, 0.8 N·m preloads 1.43 kN (0.345x <= 0.50x strip) and
keeps PA6-CF DIN 125 washer bearing stress at 29.9 MPa (21.0 MPa dry at K_CLAMP=0.20, matching RS03 and RS02+X11); at
dry K_CLAMP=0.20, 1.00 kN preload grips 10.8 N·m by friction (3.0x RS00's 3.6 N·m C4 stall, 2.16x 5.0 N·m rated, and
above the series X12->RS00 M3 joint's 8.1 N·m friction; NEON-R16-1, CARBON-R16-1, OPUS-R16-1). docs/build.md section 4
states it."""


@dataclass(frozen=True, eq=False)
class BenchAdapter:
    """An actuator X01 cannot hold directly: on a ring behind X01, with its output brought up to X02."""

    actuator: Actuator
    frame: np.ndarray
    ring_id: str
    output_id: str
    output_od: float
    cone: str = RING_CONE
    """SendCutSend's cone on the ring's body-screw holes."""

    @property
    def bore(self) -> float:
        """The ring's centre hole: clear of the actuator's front and, by 1 mm all round, of the part on its output."""
        return max(b.bracket_bore_diameter(self.actuator), self.output_od + 2.0)

    @property
    def output_face(self) -> float:
        return -RING + self.actuator.geometry.output_height


ADAPTERS = {
    "RS02": BenchAdapter(RS02, F_RS02, "X09", "X11", _spacer_od(RS02)),
    "RS06": BenchAdapter(RS06, F_RS06, "X07", "X10", SPACER_OD),
    "RS00": BenchAdapter(RS00, F_RS00, "X08", "X12", CONVERTER_OD, cone="M3"),
}
"""The RS00's ring takes the M3 cone: in the M4 cone the smallest head let an M3x10 pass the bottom of its 5 mm thread
by 0.17 mm, and no other length engages (R4-ST-5). Its heads may stand 0.36 mm proud: its 50 mm screw circle lies
inside X01's 72 mm bore, so they touch nothing."""
"""The EL05 has no adapter: its output sits flush with its mounting face, so it needs a rear mount instead."""


def mount_plate() -> Part:
    plate = b.rounded_box((-SIDE / 2, 0.0, 0.0), (SIDE / 2, PLATE, SIDE), "y", 10.0)
    cutters = list(b.body_mount_cutters(RS03, F_MOUNT, PLATE, cone=PLATE_CONE))
    for x in (-95.0, 95.0):
        for z in (12.0, 28.0):
            cutters.append(
                b.through_hole((x, 0.0, z), (0.0, 1.0, 0.0), b.SCREWS["M5"].clearance, reach=PLATE + 1.0)
            )
    for x in (-110.0, 110.0):
        cutters.append(b.through_hole((x, 0.0, SIDE - 15.0), (0.0, 1.0, 0.0), 8.0, reach=PLATE + 1.0))
    return Part(
        "X01",
        "Bench mount plate",
        FIXTURE,
        b.cut(plate, cutters),
        "6061-T6",
        "laser",
        prototype="none, order the plate",
        sided=False,
        notes=(
            "0.250 in (6.35 mm) plate. Countersink the eight M4 holes 90 degrees on the face away from the actuator.",
            "The centre bore fits the RS03. The RS02, RS06 and RS00 bolt behind it on their adapter rings (X09, X07, X08).",
            "Two 8 mm holes at the top take a clamp or a hook.",
        ),
        sheet=flat_plate((0.0, PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
    )


def lever_adapter() -> Part:
    """Stepped lever adapter on the output: all 12 M4 output screw holes (RS03 + RS02/RS06/X12 patterns) seat on a
    6.2 mm output floor inside an open central bolt bay (zero blind caps, >= 0.80 mm radial clearance around every
    9.0 mm DIN 125 washer straight out the top), while the 1 x 1/4 in. flat bar seats 5.6 mm higher on twin clamp
    pedestals at x = +-24 mm (0.80 mm nominal / 0.50 mm worst-case above the tallest M4 head + washer) guided by four
    6.0 mm-tall slot walls and clamped by two M5x12 screws into M5 x 5.8 mm brass heat-set inserts (NEON-R15-1)."""
    y_under = float(b.at(F_MOUNT, (0.0, 0.0, RS03.geometry.output_height))[1])
    y_output_seat = y_under + OUTPUT_FLOOR
    y_bar_seat = y_under + BAR_SEAT
    y_top = y_under + ADAPTER
    disc = b.cylinder((0.0, y_under, AXIS_Z), (0.0, y_top, AXIS_Z), LEVER_SPACER_OD)
    # Bar slot above the raised clamp pedestals (leaves 0.15 mm/side clearance on the 25.4 mm bar).
    slot = b.box(
        (-40.0, y_bar_seat, AXIS_Z - BAR[0] / 2 - 0.15), (40.0, y_top + 1.0, AXIS_Z + BAR[0] / 2 + 0.15)
    )
    # Open central bolt bay above OUTPUT_FLOOR straight through the top face:
    # - Rounded central window clears RS03 (0, +-15.2) and RS02 (+-6.0, +-10.39) washers while keeping four 17.8 mm-long
    #   full-height bar-slot guide walls at |x| >= 11.5 mm and an 11.3 mm continuous outer ring around the perimeter.
    # - Central Ø34.8 mm cylinder + 12x Ø10.6 mm coaxial bolt wells clear every M4 socket head and DIN 125 washer
    #   by >= 0.80 mm radially while keeping >= 3.4 mm solid PA6-CF wall all around each Ø6.4 mm M5 insert at x = +-24.
    rs03_pts = _xz(F_MOUNT, RS03.geometry.output_bolts)
    bolt_bay = [
        b.rounded_box((-11.5, y_output_seat, AXIS_Z - 20.7), (11.5, y_top + 1.0, AXIS_Z + 20.7), "y", 5.0),
        b.cylinder((0.0, y_output_seat, AXIS_Z), (0.0, y_top + 1.0, AXIS_Z), 34.8),
        *(
            b.cylinder((px, y_output_seat, pz), (px, y_top + 1.0, pz), X02_BOLT_WELL_DIA)
            for px, pz in (*rs03_pts, *RS02_ON_X02)
        ),
    ]
    cutters = [
        slot,
        *bolt_bay,
        *b.output_cutters(RS03, F_MOUNT, RS03.geometry.output_height + OUTPUT_FLOOR, pins=False),
        *b.output_cutters(RS02, F_RS02_ON_X02, RS02.geometry.output_height + OUTPUT_FLOOR, pins=False),
    ]
    for x in (-24.0, 24.0):  # 7.0 mm blind pocket below y_bar_seat: 1.2 mm flash relief past 5.8 mm insert, 4.8 mm solid floor
        cutters.append(b.cylinder((x, y_bar_seat + 0.01, AXIS_Z), (x, y_bar_seat - INSERT_POCKET, AXIS_Z), INSERT_HOLE))
    return Part(
        "X02",
        "Lever arm adapter",
        FIXTURE,
        b.cut(disc, cutters),
        "PA6-CF",
        "print",
        prototype="PA6-CF print",
        sided=False,
        notes=(
            "Print flat, slot up, 100% infill (zero overhangs: stepped central bolt bay opens straight up).",
            f"Bolt X02 to the actuator output first through the {OUTPUT_FLOOR:g} mm output floor (all 12 M4 holes open "
            "through the top bay with full DIN 125 washer clearance), then seat the flat bar on the raised pedestals "
            f"{HEAD_CLEARANCE:g} mm above the output floor (clearing every installed M4 head and washer).",
            f"Fit two M5 x {INSERT_LENGTH:g} mm heat-set inserts in the {INSERT_HOLE:g} mm blind pockets ({INSERT_POCKET:g} mm "
            "deep) in the raised bar-seat pedestals, flush with the bar seat. The flat bar is drilled 5.5 mm at 48 mm centres.",
        ),
    )


LEVER_SPACER_HOLE = 4.8
"""ISO 273 coarse M4 clearance hole (mm) on the 0.375 in. (9.525 mm) laser-cut proof-load spacers X15 (RS03, 6 holes on
PCD 30.4 mm -> 10.40 mm = 1.09 t hole-to-hole web, 14.40 mm = 1.51 t edge web) and X16 (RS02, 6 holes on PCD 24.0 mm ->
7.20 mm = 0.76 t hole-to-hole web, 17.60 mm = 1.85 t edge web): keeps both d/t = 0.504 >= 0.50 and every web >= 0.50 t
SendCutSend minimums, while X14 (6.35 mm, 4.5 mm holes at exact 30 deg interleave) keeps 3.19 mm = 0.502 t >= 0.50 t
(OPUS-R13-2, OPUS-R14-1)."""


def _proof_cutters(top: float, clearance_dia: float | None = None) -> list:
    """The RS03's output holes and, clocked at the exact 30 deg interleave as on X02, the RS02's, from the output face
    up `top` mm."""
    return [
        *b.output_cutters(RS03, F_MOUNT, RS03.geometry.output_height + top, pins=False, clearance_dia=clearance_dia),
        *b.output_cutters(
            RS02, F_RS02_ON_X02, RS02.geometry.output_height + top, pins=False, clearance_dia=clearance_dia
        ),
    ]


def proof_lever() -> Part:
    """A flat lever on the RS03's or the RS02's output, for C4a's proof-load: with X01 lying flat and the axis
    vertical, weight plates clamped at its hook hole load the output bearing with a moment across the axis, as a leg's
    side load does."""
    y0, y1 = X02_PLANE + LEVER_SPACER, X02_PLANE + LEVER_SPACER + PLATE
    half = LEVER[0] / 2
    blank = b.box((-half, y0, AXIS_Z - half), (LEVER[1] - half, y1, AXIS_Z + half))
    cutters = [*_proof_cutters(LEVER_SPACER + PLATE), b.through_hole((LEVER_ARM, y0, AXIS_Z), (0.0, 1.0, 0.0), LEVER_HOOK)]
    return Part(
        "X14",
        "Proof-load lever",
        FIXTURE,
        b.cut(blank, cutters),
        "6061-T6",
        "laser",
        prototype="none, order the plate",
        sided=False,
        notes=(
            "0.250 in (6.35 mm) plate. It bolts through the RS03 spacer disc X15 to the RS03's output on one set of six "
            "M4 holes, or through the RS02 spacer disc X16 and the printed spacer X11 to the RS02's on the other, with "
            "the screws fasteners.csv lists.",
            f"The {LEVER_HOOK:g} mm hole, {LEVER_ARM:g} mm from the axis, takes the M8 rod that clamps the weight plates "
            "to the lever: 8.15 kg there is 20 N.m across the axis, 16.3 kg is 40 N.m.",
        ),
        sheet=flat_plate((0.0, y0 + PLATE / 2, 0.0), (0.0, 1.0, 0.0), PLATE),
    )


def proof_spacer() -> Part:
    """The RS03 spacer disc (X15) between the RS03 output and the lever X14, standing the lever clear of X01's front
    face (R4-ST-1, OPUS-R14-1)."""
    y0, y1 = X02_PLANE, X02_PLANE + LEVER_SPACER
    disc = b.cylinder((0.0, y0, AXIS_Z), (0.0, y1, AXIS_Z), LEVER_SPACER_OD)
    cutters = b.output_cutters(
        RS03, F_MOUNT, RS03.geometry.output_height + LEVER_SPACER, pins=False, clearance_dia=LEVER_SPACER_HOLE
    )
    return Part(
        "X15",
        "Proof-load lever spacer, RS03",
        FIXTURE,
        b.cut(disc, cutters),
        "6061-T6",
        "laser",
        prototype="none, order the plate",
        sided=False,
        notes=(
            f"0.375 in ({LEVER_SPACER:g} mm) plate, a {LEVER_SPACER_OD:g} mm disc with the RS03's six M4 clearance holes "
            f"({LEVER_SPACER_HOLE:g} mm ISO 273 coarse clearance to keep hole diameter >= 50% of plate thickness and "
            "hole-to-hole web 10.40 mm = 1.09 t). It sits on the RS03 output, inside X01's bore, under the lever X14.",
        ),
        sheet=flat_plate((0.0, y0 + LEVER_SPACER / 2, 0.0), (0.0, 1.0, 0.0), LEVER_SPACER),
    )


def proof_spacer_rs02() -> Part:
    """The RS02 spacer disc (X16) between printed spacer X11 and the lever X14, standing the lever clear of X01's front
    face while keeping every web >= 0.50 t (7.20 mm = 0.76 t) on 0.375 in. laser plate (OPUS-R14-1)."""
    y0, y1 = X02_PLANE, X02_PLANE + LEVER_SPACER
    disc = b.cylinder((0.0, y0, AXIS_Z), (0.0, y1, AXIS_Z), LEVER_SPACER_OD)
    cutters = b.output_cutters(
        RS02, F_RS02_ON_X02, RS02.geometry.output_height + LEVER_SPACER, pins=False, clearance_dia=LEVER_SPACER_HOLE
    )
    return Part(
        "X16",
        "Proof-load lever spacer, RS02",
        FIXTURE,
        b.cut(disc, cutters),
        "6061-T6",
        "laser",
        prototype="none, order the plate",
        sided=False,
        notes=(
            f"0.375 in ({LEVER_SPACER:g} mm) plate, a {LEVER_SPACER_OD:g} mm disc with the RS02's six M4 clearance holes "
            f"({LEVER_SPACER_HOLE:g} mm ISO 273 coarse clearance to keep hole diameter >= 50% of plate thickness and "
            "hole-to-hole web 7.20 mm = 0.76 t). It sits on printed spacer X11, inside X01's bore, under the lever X14.",
        ),
        sheet=flat_plate((0.0, y0 + LEVER_SPACER / 2, 0.0), (0.0, 1.0, 0.0), LEVER_SPACER),
    )


def adapter_ring(model: str) -> Part:
    adapter = ADAPTERS[model]
    a = adapter.actuator
    disc = b.cylinder(RING_ORIGIN, (0.0, 0.0, AXIS_Z), RING_OD)
    cutters = [b.through_hole((0.0, -RING - 0.5, AXIS_Z), (0.0, 1.0, 0.0), adapter.bore, reach=RING + 1.0)]
    cutters += b.body_mount_cutters(a, adapter.frame, RING, cone=adapter.cone)[1:]
    cutters += [
        b.tapped_hole(p, (0.0, -1.0, 0.0), "M4", RING + 0.5)
        for p in b.circle_points(F_MOUNT, RS03.geometry.body_bolts, 0.0)
    ]
    bolts = a.geometry.body_bolts
    return Part(
        adapter.ring_id,
        f"{model} bench adapter ring",
        FIXTURE,
        b.cut(disc, cutters),
        "6061-T6",
        "laser",
        prototype="none, order the plate",
        sided=False,
        notes=(
            "0.250 in (6.35 mm) plate. Tap the eight M4 holes on the 98 mm circle through: X01's RS03 screws go into them.",
            f"Countersink the {len(bolts.points())} {bolts.thread} holes on the face that meets X01 with SendCutSend's "
            f"{adapter.cone} cone ({b.VENDOR_CONES[adapter.cone].major:g} mm), "
            + (
                "so the heads sit under that face."
                if b.head_seat(bolts.thread, b.VENDOR_CONES[adapter.cone].major) >= 0.0
                else "the cone their service cuts for this screw; the heads stand slightly proud, inside X01's bore."
            ),
            f"Screw the {model} to this ring first, then the ring to the back of X01.",
        ),
        sheet=flat_plate((0.0, -RING / 2, 0.0), (0.0, 1.0, 0.0), RING),
    )


def output_spacer(model: str) -> Part:
    """The printed disc that brings an RS06 or RS02 output, on its ring, up to X02."""
    adapter = ADAPTERS[model]
    thickness = _spacer_t(adapter.actuator)
    disc = b.cylinder((0.0, adapter.output_face, AXIS_Z), (0.0, X02_PLANE, AXIS_Z), adapter.output_od)
    cutters = b.output_cutters(adapter.actuator, adapter.frame, X02_PLANE + RING, pins=False)
    return Part(
        adapter.output_id,
        f"{model} output spacer",
        FIXTURE,
        b.cut(disc, cutters),
        "PA6-CF",
        "print",
        prototype="PA6-CF print",
        sided=False,
        notes=(
            f"{thickness:.2f} mm thick, 100% infill. It sits between the {model} output and X02, so X02 meets the "
            f"{model} where it meets the RS03, on its RS02 holes.",
        ),
    )


def output_converter() -> Part:
    adapter = ADAPTERS["RS00"]
    bolts = adapter.actuator.geometry.output_bolts
    down = (0.0, -1.0, 0.0)
    disc = b.cylinder((0.0, adapter.output_face, AXIS_Z), (0.0, X02_PLANE, AXIS_Z), CONVERTER_OD)
    cutters = [
        b.counterbored_hole((px, X02_PLANE, pz), down, bolts.thread, reach=CONVERTER_T + 1.0)
        for px, pz in _xz(adapter.frame, bolts)
    ]
    cutters += [b.tapped_hole((px, X02_PLANE, pz), down, "M4", CONVERTER_TAP + 0.5) for px, pz in RS02_ON_X02]
    return Part(
        adapter.output_id,
        "RS00 output converter",
        FIXTURE,
        b.cut(disc, cutters),
        "6061-T6",
        "cnc",
        prototype="none, order the part",
        sided=False,
        notes=(
            f"Six counterbored {bolts.thread} holes take it onto the RS00 output.",
            "Six M4 holes, drilled and tapped through from the top face, take X02's RS02 screws. Deburr the underside: "
            "it seats on the RS00 output.",
        ),
        critical_callouts=(
            (
                "X02 mount threads (6x)",
                f"M4 (0.7 mm pitch) tapped through ({CONVERTER_T:.2f} mm plate); deburr underside",
                f"6x on PCD {RS02.geometry.output_bolts.pcd:.2f} mm (RS02 pattern)",
            ),
            (
                "RS00 mount c'bores (6x)",
                f"6x Ø{b.SCREWS[bolts.thread].clearance:.2f} / Ø{b.SCREWS[bolts.thread].head:.2f} counterbored for {bolts.thread} SHCS",
                f"6x on PCD {bolts.pcd:.2f} mm (RS00 pattern)",
            ),
        ),
    )

PSU = (225.0, 124.0, 41.0)
"""Mean Well LRS-600-48 case, length x width x height (datasheet LRS-600-SPEC 2025-09-12, case 292). x = 0 is its
terminal end, z = 0 its bottom face."""
PSU_SIDE_HOLES_X = 26.7
"""The side M4 holes nearest the terminal end (8-M4 both sides, 160 mm apart, thread L = 6 mm), mm from that end."""
PSU_SIDE_HOLES_Z = ((10.0, 13.0), (28.0, 31.0))
"""Each side hole's height above the bottom face. The drawing gives an 18 mm pitch and 13 mm to one face, and its side
view does not say which face is the bottom, so each hole is 13 and 31 mm, or 10 and 28. The cover slots span both."""
PSU_SIDE_THREAD = 6.0
PSU_VENTS_X = 38.0
"""Where the case's top vent slots start, mm from the terminal end (measured on the datasheet's vector drawing)."""
DD11_CUTOUT = (47.1, 28.1, 4.0)
"""Schurter DD11 front-mounting panel cutout, width, height, corner radius, from Schurter's DD11 drawing as
CommunityCAD transcribes it (its source hash matches the datasheet read 2026-11-19)."""
DD11_HOLE_PITCH = 56.0
DD11_HOLE = 3.4
DD11_FRONT = 5.0
"""The DD11 flange's height above the panel, which its countersunk M3 screws pass through."""
DD11_DEPTH = 31.5
"""The DD11 housing's depth behind the panel."""
COVER_WALL = 3.0
COVER_GAP = 0.5
COVER_OVERLAP = 35.0
"""How far the cover runs along the case: past the side holes, short of the vents."""
COVER_REACH = DD11_DEPTH + 18.0
"""How far the cover stands out past the terminal end: the inlet's housing, then its quick-connect tabs and crimps."""
INLET_Y = -24.0
INLET_Z = (COVER_WALL + PSU[2] + COVER_GAP) / 2
GLAND_YS = (26.0, 49.0)
GLAND_HOLE = 12.8
"""Two PG7 nylon cable glands (M12.5 thread, 3.0 to 6.5 mm clamping range), one dedicated gland per ~4.5 mm OD 12 AWG
silicone tether lead. A single PG9 gland (4 to 8 mm range) cannot fit or strain-relieve both 12 AWG leads (~9.0 mm
combined width)."""
PSU_TRIMMER = (5.1, 43.2)
"""The output voltage trimmer ("ADJ."), mm from the terminal end and from the case's centre line toward pin 9 (+V),
reached from above. Read from the vector drawing on the datasheet's mechanical page (LRS-600-SPEC, case 292, the
2022-05-05 edition, scaled by its 225 mm case length): 5.1 mm in and 18.8 mm from the case edge. The drawing does not
dimension it, so docs/build.md has both positions checked on the supply before X13 is printed (R4-PW-1)."""
PSU_LED = (3.5, 50.2)
"""The supply's LED, same frame and source: 3.5 mm in and 11.8 mm from the case edge, between the trimmer and the edge."""
TRIMMER_HOLE = 7.0
"""Over the trimmer, for an insulated trimmer screwdriver; too small for a finger, with 2 mm to spare on the position."""
LED_HOLE = 4.0


def mains_cover() -> Part:
    """A printed cap over the terminal end of the bench supply: it closes the open AC and DC screw terminals and carries
    the fused switched C14 inlet, so nothing at mains voltage is in reach."""
    _length, width, height = PSU
    inner_y = width / 2 + COVER_GAP
    top = height + COVER_GAP
    wall_x = -COVER_REACH - COVER_WALL
    shell = b.box((wall_x, -inner_y - COVER_WALL, 0.0), (COVER_OVERLAP, inner_y + COVER_WALL, top + COVER_WALL))
    w, h, r = DD11_CUTOUT
    along = (1.0, 0.0, 0.0)
    mid = wall_x + COVER_WALL / 2
    cutters = [
        b.box((-COVER_REACH, -inner_y, COVER_WALL), (COVER_OVERLAP + 1.0, inner_y, top)),
        b.box((-COVER_GAP, -inner_y, -1.0), (COVER_OVERLAP + 1.0, inner_y, top)),
        b.rounded_box(
            (wall_x - 1.0, INLET_Y - w / 2, INLET_Z - h / 2), (wall_x + COVER_WALL + 1.0, INLET_Y + w / 2, INLET_Z + h / 2), "x", r
        ),
        *(b.through_hole((mid, INLET_Y + s * DD11_HOLE_PITCH / 2, INLET_Z), along, DD11_HOLE, reach=COVER_WALL) for s in (-1.0, 1.0)),
        *(b.through_hole((mid, gy, INLET_Z), along, GLAND_HOLE, reach=COVER_WALL) for gy in GLAND_YS),
        *(
            b.through_hole((x, y, top + COVER_WALL / 2), (0.0, 0.0, 1.0), hole, reach=COVER_WALL)
            for (x, y), hole in ((PSU_TRIMMER, TRIMMER_HOLE), (PSU_LED, LED_HOLE))
        ),
    ]
    clearance = b.SCREWS["M4"].clearance
    for side in (-1.0, 1.0):
        y = side * (inner_y + COVER_WALL / 2)
        for z_low, z_high in PSU_SIDE_HOLES_Z:
            cutters += [
                b.through_hole((PSU_SIDE_HOLES_X, y, z), (0.0, 1.0, 0.0), clearance, reach=COVER_WALL) for z in (z_low, z_high)
            ]
            cutters.append(
                b.box((PSU_SIDE_HOLES_X - clearance / 2, y - COVER_WALL, z_low), (PSU_SIDE_HOLES_X + clearance / 2, y + COVER_WALL, z_high))
            )
    return Part(
        "X13",
        "Bench supply mains cover",
        FIXTURE,
        b.cut(shell, cutters),
        "PETG",
        "print",
        prototype="PETG print",
        sided=False,
        notes=(
            "Print open side up, 4 walls, 30% infill. It slides over the terminal end of the Mean Well LRS-600-48 and covers "
            "its AC and DC screw terminals; four M4 screws go through its slotted sides into the supply's side holes.",
            "The Schurter DD11 C14 inlet screws into the end wall from outside with two M3 flat heads and nylocs; the tether's "
            "two 12 AWG leads leave through two PG7 cable glands beside it (one lead per gland).",
            f"The {TRIMMER_HOLE:g} mm hole in the top wall is over the supply's voltage trimmer and the {LED_HOLE:g} mm one "
            "over its LED. Check both against the supply itself before printing (docs/build.md section 5).",
            f"It covers the first {COVER_OVERLAP:.0f} mm of the case, short of the top vent slots at {PSU_VENTS_X:.0f} mm. PETG is "
            "not flame-rated: the cover is a touch guard around the supply's and the inlet's own UL 94 V-0 parts.",
        ),
    )


def foot() -> Part:
    """Inverted-T bench foot: a 180 mm base flange for bench clamping and a 30.35 mm central boss clamping X01
    (Audit 2026-12-07, tk1-spec-cad-1)."""
    base = b.rounded_box((-30.0, -90.0, 0.0), (30.0, 90.0, FOOT_BASE_Z), "z", 6.0)
    boss = b.box((-30.0, -FOOT_WALL, 0.0), (30.0, PLATE + FOOT_WALL, FOOT_BOSS_Z))
    ribs = []
    for x0, x1 in ((-30.0, -22.0), (22.0, 30.0)):
        for y_far, y_near in ((-56.0, -FOOT_WALL), (56.0, PLATE + FOOT_WALL)):
            tri = b.polygon_prism(
                [(y_far, FOOT_BASE_Z), (y_near, FOOT_BASE_Z), (y_near, FOOT_BOSS_Z - 4.0)], x1 - x0
            )
            ribs.append(b.yz_plate(tri, x0))
    body = b.union([base, boss, *ribs])
    slot = b.box((-31.0, -0.15, FOOT_SLOT_Z), (31.0, PLATE + 0.15, FOOT_BOSS_Z + 1.0))
    cutters = [slot]
    for z in (12.0, 28.0):
        cutters.append(
            b.through_hole((0.0, 0.0, FOOT_SLOT_Z + z), (0.0, 1.0, 0.0), b.SCREWS["M5"].clearance, reach=FOOT_BOSS_Y)
        )
    for y in (-70.0, 70.0):
        cutters.append(b.through_hole((0.0, y, 0.0), (0.0, 0.0, 1.0), 6.5, reach=FOOT_BASE_Z + 2.0))
    bolt = b.through_bolt("M5", FOOT_BOSS_Y, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc")
    return Part(
        "X03",
        "Bench stand foot",
        FIXTURE,
        b.cut(body, cutters),
        "PETG",
        "print",
        prototype="PETG print",
        sided=False,
        count=2,
        notes=(
            f"Inverted-T foot: X01 stands in the slot (floor at z={FOOT_SLOT_Z:g} mm) and two {bolt.size} bolts "
            f"clamp the {FOOT_BOSS_Y:.1f} mm boss.",
            "Two 6.5 mm holes in the outer base flange take wood screws or clamps to the bench, clear of the boss.",
        ),
    )


def roll_gauge() -> Part:
    """Sits on L02's hip yoke wall top (z=30, x=[-69,-63]) and touches L01's flange underside at FLANGE_Z when hip
    roll is at zero, clearing L01's rear web (x=-70), L01's gussets (|y|=25.94) and L03 thigh (x=-58)
    (Audit 2026-12-07, tk1-spec-cad-4)."""
    from cad import leg

    height = leg.FLANGE_Z - 30.0
    rear_x = -leg.WALL / 2.0  # flush with L02 rear face (x=-69), leaving 1.0 mm gap to L01 rear web at x=-70
    front_x = leg.WALL / 2.0 + 4.2  # reaches x=-58.8, leaving 0.8 mm gap to L03 thigh at x=-58
    hook_x0 = leg.WALL / 2.0 + 0.2  # hooks onto L02 front face (x=-63) with 0.2 mm print clearance
    saddle = b.box((rear_x, -25.0, ROLL_GAUGE_SEAT_Z), (front_x, 25.0, ROLL_GAUGE_SEAT_Z + 4.0))
    front_hook = b.box((hook_x0, -25.0, 0.0), (front_x, 25.0, ROLL_GAUGE_SEAT_Z))
    posts = [
        b.box((rear_x, side * 20.5, ROLL_GAUGE_SEAT_Z), (front_x, side * 25.0, ROLL_GAUGE_SEAT_Z + height))
        for side in (1.0, -1.0)
    ]
    return Part(
        "X06",
        "Hip roll zero gauge",
        FIXTURE,
        b.union([saddle, front_hook, *posts]),
        "PETG",
        "print",
        prototype="PETG print",
        sided=False,
        notes=(
            f"Front-hooked saddle on L02's yoke wall: post height is {height:.2f} mm above the seating step "
            f"(z={ROLL_GAUGE_SEAT_Z:g} to {ROLL_GAUGE_SEAT_Z + height:.2f} mm). Measure the printed part and file to size.",
        ),
    )


def build() -> Assembly:
    out = Assembly()
    out.parts += [
        mount_plate(),
        lever_adapter(),
        foot(),
        roll_gauge(),
        adapter_ring("RS02"),
        adapter_ring("RS06"),
        adapter_ring("RS00"),
        output_spacer("RS02"),
        output_spacer("RS06"),
        output_converter(),
        mains_cover(),
        proof_lever(),
        proof_spacer(),
        proof_spacer_rs02(),
    ]
    under_bar = OUTPUT_FLOOR
    counterbore = b.SCREWS["M3"].head_height + 0.4
    from cad import leg as _leg
    from cad import waist as _waist
    out.fasteners += [
        Fastener(
            # Adapter rings X07/X08/X09 are tapped through on the 98 mm BCD (4 mm outside RS06/RS02 housings, into open air).
            b.flat_head("M4", b.seated_grip("M4", PLATE, PLATE_CONE), RING, cone=PLATE_CONE, plate_tol=PLATE_TOL, through=True),
            8,
            "X01 into an adapter ring (X07, X08 or X09), one at a time",
            sided=False,
            order=1,
            torque_nm=BENCH_M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS06, RING, cone=RING_CONE, plate_tol=PLATE_TOL),
            len(RS06.geometry.body_bolts.points()),
            "RS06 body to X07",
            sided=False,
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS00, RING, cone=ADAPTERS["RS00"].cone, plate_tol=PLATE_TOL),
            len(RS00.geometry.body_bolts.points()),
            "RS00 body to X08",
            sided=False,
            torque_nm=BENCH_RS00_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # X02 (6.2) and X10 (7.35) are printed (2 * PRINT_TOL = 0.40 mm) plus ISO 7089 M4 washer (0.8 ± 0.10 mm);
            # sorting M4x18 to >= 18.0 mm keeps 2.50 P worst-case full thread (2.45 kN strip > 2x 0.65 N·m K_STRIP=0.14
            # preload) while clearing RS06's 4.70 mm STEP depth by >= MIN_BOTTOM_GAP (NEON-3, OPUS-2, CARBON-R7-1, OPUS-R9-4).
            b.output_screw(
                RS06,
                under_bar + SPACER_T,
                stack_tol=2 * PRINT_TOL,
                min_engagement_diameters=0.9,
                min_full_pitches=2.5,
                sort_length=True,
                torque_nm=BENCH_RS06_OUTPUT_TORQUE,
                max_strip_ratio=0.50,
                require_washer=True,
            ),
            len(RS06.geometry.output_bolts.points()),
            "X02 through X10 to the RS06 output",
            sided=False,
            torque_nm=BENCH_RS06_OUTPUT_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            b.output_screw(
                RS00,
                CONVERTER_T - counterbore,
                counterbore=True,
                stack_tol=b.iso_2768_m_tol(CONVERTER_T) + b.iso_2768_m_tol(counterbore),
                torque_nm=b.RS00_OUTPUT_TORQUE,
                max_strip_ratio=0.50,
            ),
            len(RS00.geometry.output_bolts.points()),
            "X12 to the RS00 output",
            sided=False,
            torque_nm=b.RS00_OUTPUT_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.socket_head("M4", under_bar, X12_SCREW_ROOM, stack_tol=PRINT_TOL, require_washer=True),
            len(RS02.geometry.output_bolts.points()),
            "X02 to X12",
            sided=False,
            torque_nm=X12_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            b.body_screw(RS03, PLATE, cone=PLATE_CONE, plate_tol=PLATE_TOL),
            len(RS03.geometry.body_bolts.points()),
            "RS03 body to X01",
            sided=False,
            torque_nm=BENCH_M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS02, RING, cone=RING_CONE, plate_tol=PLATE_TOL),
            len(RS02.geometry.body_bolts.points()),
            "RS02 body to X09",
            sided=False,
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.output_screw(
                RS03,
                under_bar,
                stack_tol=PRINT_TOL,
                torque_nm=BENCH_OUTPUT_TORQUE,
                max_strip_ratio=0.50,
                require_washer=True,
            ),
            len(RS03.geometry.output_bolts.points()),
            "X02 to the RS03 output",
            sided=False,
            torque_nm=BENCH_OUTPUT_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            # X02 (6.2) and X11 (4.85) are printed (2 * PRINT_TOL = 0.40 mm) plus ISO 7089 M4 washer (0.8 ± 0.10 mm);
            # requiring a DIN 125 washer keeps PA6-CF bearing stress at 29.9 MPa (K=0.14) / 21.0 MPa (dry K=0.20), and
            # sorting M4x16 to >= 16.0 mm keeps 3.21 P (2.25 mm) worst-case full thread (0.453x <= 0.50x strip) with
            # +1.00 mm bottom gap in RS02's 6.0 mm STEP depth (NEON-R16-1, CARBON-R16-1, OPUS-R16-1).
            b.output_screw(
                RS02,
                under_bar + RS02_SPACER_T,
                stack_tol=2 * PRINT_TOL,
                sort_length=True,
                torque_nm=BENCH_OUTPUT_TORQUE,
                max_strip_ratio=0.50,
                require_washer=True,
            ),
            len(RS02.geometry.output_bolts.points()),
            "X02 through X11 to the RS02 output",
            sided=False,
            torque_nm=BENCH_OUTPUT_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            # X14 (0.250 in.) + X15 (0.375 in.) carry ASTM B209 LEVER_STACK_TOL; sorting M4x20 to >= 20.0 mm keeps
            # 2.91 P (2.04 mm) worst-case full thread (2.86 kN strip > 2x 0.75 N·m K_STRIP=0.14 preload) with +0.77 mm
            # bottom gap (CARBON-R7-1, NEON-R7-4, OPUS-R10-2).
            b.output_screw(
                RS03,
                LEVER_SPACER + PLATE,
                stack_tol=LEVER_STACK_TOL,
                sort_length=True,
                torque_nm=BENCH_LEVER_TORQUE,
                max_strip_ratio=0.50,
            ),
            len(RS03.geometry.output_bolts.points()),
            "X14 through X15 to the RS03 output",
            sided=False,
            torque_nm=BENCH_LEVER_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            # X14 + X16 + printed X11 carry PRINT_TOL + LEVER_STACK_TOL; sorting M4x25 to >= 25.0 mm keeps 2.84 P
            # (1.99 mm) worst-case full thread (2.79 kN strip > 2x 0.75 N·m K_STRIP=0.14 preload) with +0.42 mm bottom
            # gap (CARBON-R7-1, NEON-R7-4, OPUS-R10-2, NEON-R14-2, OPUS-R14-1).
            b.output_screw(
                RS02,
                RS02_SPACER_T + LEVER_SPACER + PLATE,
                stack_tol=PRINT_TOL + LEVER_STACK_TOL,
                sort_length=True,
                torque_nm=BENCH_LEVER_TORQUE,
                max_strip_ratio=0.50,
            ),
            len(RS02.geometry.output_bolts.points()),
            "X14 through X16 and X11 to the RS02 output",
            sided=False,
            torque_nm=BENCH_LEVER_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            b.through_bolt("M5", FOOT_BOSS_Y, washer_under_nut=True, washer_under_head=True, head="socket", nut="nyloc"),
            4,
            "bench feet to X01",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
        # C3's gauge bar: an offcut of the lever bar across two opposite output holes, for the angle gauge (R4-BP-12)
        Fastener(
            b.output_screw(
                RS02, BAR_THICKNESS, stack_tol=BAR_TOL, torque_nm=EL05_GAUGE_BAR_TORQUE, max_strip_ratio=0.50
            ),
            2,
            "gauge bar to the RS02 output",
            sided=False,
            torque_nm="finger",
            threadlocker="none",
        ),
        Fastener(
            b.output_screw(
                RS00, BAR_THICKNESS, stack_tol=BAR_TOL, torque_nm=EL05_GAUGE_BAR_TORQUE, max_strip_ratio=0.50
            ),
            2,
            "gauge bar to the RS00 output",
            sided=False,
            torque_nm="finger",
            threadlocker="none",
        ),
        Fastener(
            b.output_screw(
                EL05,
                EL05_PINS + BAR_THICKNESS + EL05_GAUGE_SHIM,
                counterbore=True,
                stack_tol=BAR_TOL,
                torque_nm=EL05_GAUGE_BAR_TORQUE,
                max_strip_ratio=0.50,
            ),
            2,
            "gauge bar to the EL05 output, the bar resting on its three drive pins",
            sided=False,
            torque_nm="finger",
            threadlocker="none",
        ),
        Fastener(
            f"DIN 988 shim washer 4 x 8 x {EL05_GAUGE_SHIM:g}",
            2,
            "gauge bar to the EL05 output, one under each M4 head",
            sided=False,
            order=1,
            torque_nm="n/a",
            threadlocker="none",
        ),
        Fastener(
            b.socket_head("M4", COVER_WALL, PSU_SIDE_THREAD),
            4,
            "X13 to the bench supply's side M4 holes",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.through_bolt("M3", COVER_WALL + DD11_FRONT, head="flat"),
            2,
            "DD11 inlet to X13",
            sided=False,
            torque_nm="snug",
            threadlocker="none",
        ),
        Fastener(
            b.socket_head("M5", BAR_THICKNESS, BAR_INSERT, min_engagement_diameters=0.5),
            2,
            "flat bar to X02",
            sided=False,
            torque_nm=X02_CLAMP_TORQUE,
            threadlocker="none",
        ),
        Fastener(
            f"M5 brass heat-set insert, {INSERT_LENGTH:g} long, for a {INSERT_HOLE:g} mm hole (CNC Kitchen M5 short)",
            2,
            "X02",
            sided=False,
            torque_nm="n/a",
            threadlocker="none",
        ),
        # Order-2 thermal gate C4b buys one L03_L and one L08_L (bom/items.yaml: thermal-plates) before order 4;
        # provision their exact 4.064 mm plate housing screws in order 2 so C4b never substitutes order 1's M4x12
        # (which bottoms -0.088 mm past RS03's 8.0 mm blind thread floor on thin L03_L; NEON-R15-3).
        Fastener(
            b.body_screw(RS03, _leg.PLATE, plate_tol=_waist.plate_tol(_leg.PLATE)),
            len(RS03.geometry.body_bolts.points()),
            "C4b thermal test RS03 body to L03_L",
            sided=False,
            order=2,
            torque_nm=b.M4_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
        Fastener(
            b.body_screw(RS06, _leg.PLATE, plate_tol=_waist.plate_tol(_leg.PLATE)),
            len(RS06.geometry.body_bolts.points()),
            "C4b thermal test RS06 body to L08_L",
            sided=False,
            order=2,
            torque_nm=b.M3_HOUSING_TORQUE,
            threadlocker="Loctite 243",
        ),
    ]
    return out
