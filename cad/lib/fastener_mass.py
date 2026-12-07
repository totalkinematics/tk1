"""What each fastener weighs, worked out from its standard and size (R3-ST-10).

A fastener's `spec` string names everything in the joint: the screw, and any nut, washer or eye nut with it.
`unit_mass` adds them up from the standards' own dimensions, so a new length or thread needs no new entry. A spec it
cannot read raises: every fastener on the robot has a mass, or the export stops.

Checked against catalogue masses (fasten.it, DIN EN ISO 4762): M4 x 10 socket head 1.8 g, M3 x 10 0.88 g.
"""

from __future__ import annotations

import math
import re

from cad.lib.build import NUT_HEIGHT, NYLOC_HEIGHT, PITCH, WASHER_OD, WASHER_THICKNESS, thread_diameter

STEEL = 7.85e-6
"""kg per mm3."""
ALUMINUM = 2.70e-6
"""kg per mm3, 6061 aluminum."""
NYLON = 1.14e-6
"""kg per mm3, PA66 nylon."""

SOCKET_HEAD = {
    "M2": (3.8, 1.5),
    "M2.5": (4.5, 2.0),
    "M3": (5.5, 2.5),
    "M4": (7.0, 3.0),
    "M5": (8.5, 4.0),
    "M6": (10.0, 5.0),
    "M8": (13.0, 6.0),
}
"""ISO 4762: head diameter dk and hex socket size s. The head is one thread diameter tall."""
BUTTON_HEAD = {
    "M2": (3.5, 1.3),
    "M2.5": (4.7, 1.4),
    "M3": (5.7, 1.65),
    "M4": (7.6, 2.2),
    "M5": (9.5, 2.75),
    "M6": (10.5, 3.3),
    "M8": (14.0, 4.4),
}
"""ISO 7380-1: head diameter dk and height k."""
PAN_HEAD = {"M2": (4.0, 1.6), "M2.5": (5.0, 2.0), "M3": (6.0, 2.4), "M4": (8.0, 3.1), "M5": (10.0, 3.8)}
"""ISO 7045: head diameter dk and height k."""
FLAT_HEAD = {"M2": 4.0, "M2.5": 5.0, "M3": 6.0, "M4": 8.0, "M5": 10.0, "M6": 12.0, "M8": 16.0}
"""ISO 10642: nominal head diameter. The head is a 90 degree cone inside the screw's length."""
HEX = {"M2": (4.0, 1.4), "M2.5": (5.0, 1.7), "M3": (5.5, 2.0), "M4": (7.0, 2.8), "M5": (8.0, 3.5), "M6": (10.0, 4.0), "M8": (13.0, 5.3)}
"""ISO 4017 and ISO 4032: width across flats s and head height k."""
EYE_NUT = {"M8": 0.078}
"""DIN 582 eye nut, kg (Elesa+Ganter's DIN 582 table)."""
FIXED = {
    "PEM S-M4-0 self-clinching nut": 0.0011,
    "PEM S-M3-1 self-clinching nut": 0.0006,
    "M3 x 4 mm brass heat-set insert": 0.0002,
    "M2.5 brass heat-set insert": 0.0002,
    "M5 brass heat-set insert": 0.0012,
    "Misumi CBM8-20 screw with HNTT8-8 T-nut": 0.022,
}
"""Small bought pieces with no standard to compute from, kg each: estimates, a gram or less except the Misumi set."""


def _hex_prism(across_flats: float, height: float) -> float:
    return math.sqrt(3.0) / 2.0 * across_flats**2 * height


def _shank(thread: str, length: float) -> float:
    d = thread_diameter(thread) - 0.65 * PITCH[thread]
    return math.pi / 4.0 * d**2 * length


def _screw(standard: str, thread: str, length: float, density: float = STEEL, head_dia: float | None = None) -> float:
    d = thread_diameter(thread)
    if standard == "ISO 4762":
        dk, s = SOCKET_HEAD[thread]
        if head_dia is not None:
            dk = head_dia
        head = math.pi / 4.0 * dk**2 * d - _hex_prism(s, 0.5 * d)
    elif standard == "ISO 7380":
        dk, k = BUTTON_HEAD[thread]
        head = 0.6 * math.pi / 4.0 * dk**2 * k
    elif standard == "ISO 7045":
        dk, k = PAN_HEAD[thread]
        head = 0.75 * math.pi / 4.0 * dk**2 * k
    elif standard == "ISO 10642":
        dk = FLAT_HEAD[thread]
        k = (dk - d) / 2.0
        head = math.pi * k / 12.0 * (dk**2 + dk * d + d**2) - math.pi / 4.0 * d**2 * k
    elif standard == "ISO 4017":
        s, k = HEX[thread]
        head = _hex_prism(s, k)
    else:
        raise ValueError(f"no head for {standard}")
    return (_shank(thread, length) + head) * density


def _nut(thread: str, height: float, density: float = STEEL) -> float:
    d = thread_diameter(thread)
    return (_hex_prism(HEX[thread][0], height) - math.pi / 4.0 * d**2 * height) * density


def _washer(thread: str) -> float:
    d = thread_diameter(thread)
    return math.pi / 4.0 * (WASHER_OD[thread] ** 2 - (d + 0.3) ** 2) * WASHER_THICKNESS[thread] * STEEL


def unit_mass(spec: str) -> float:
    """Mass of one fastener as its spec describes it, with its nut and washers, kg."""
    for name, mass in FIXED.items():
        if spec.startswith(name):
            return mass
    total = 0.0
    read = False
    screw = re.match(r"(ISO 4762|ISO 7380|ISO 7045|ISO 10642|ISO 4017) (M[\d.]+)x(\d+)", spec)
    if screw:
        total += _screw(screw.group(1), screw.group(2), float(screw.group(3)))
        read = True
    small = re.match(r"Small-head (M[\d.]+)x(\d+) socket head.*\(dk ([\d.]+) mm\)", spec)
    if small:
        total += _screw("ISO 4762", small.group(1), float(small.group(2)), head_dia=float(small.group(3)))
        read = True
    self_tap = re.match(r"(M[\d.]+)x(\d+) self-tapping pan head", spec)
    if self_tap:
        total += _screw("ISO 7045", self_tap.group(1), float(self_tap.group(2)))
        read = True
    nylon_pan = re.match(r"(M[\d.]+)x(\d+) nylon pan head", spec)
    if nylon_pan:
        total += _screw("ISO 7045", nylon_pan.group(1), float(nylon_pan.group(2)), density=NYLON)
        read = True
    nylon_spacer = re.match(r"(M[\d.]+) unthreaded nylon spacer, ([\d.]+) mm", spec)
    if nylon_spacer:
        d = thread_diameter(nylon_spacer.group(1))
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * float(nylon_spacer.group(2)) * NYLON
        read = True
    aluminum_spacer = re.match(r"(M[\d.]+) unthreaded aluminum spacer, ([\d.]+) mm", spec)
    if aluminum_spacer:
        d = thread_diameter(aluminum_spacer.group(1))
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * float(aluminum_spacer.group(2)) * ALUMINUM
        read = True
    dowel = re.match(r"ISO 2338 dowel pin ([\d.]+) \w+ x (\d+)", spec)
    if dowel:
        total += math.pi / 4.0 * float(dowel.group(1)) ** 2 * float(dowel.group(2)) * STEEL
        read = True
    shim = re.match(r"DIN 988 shim washer ([\d.]+) x ([\d.]+) x ([\d.]+)", spec)
    if shim:
        inner, outer, thick = (float(v) for v in shim.groups())
        total += math.pi / 4.0 * (outer**2 - inner**2) * thick * STEEL
        read = True
    for thread in re.findall(r"(M[\d.]+) nyloc nut", spec):
        total += _nut(thread, NYLOC_HEIGHT[thread])
        read = True
    for thread in re.findall(r"with (M[\d.]+) nylon nut", spec):
        total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)), density=NYLON)
        read = True
    for thread in re.findall(r"with (M[\d.]+) nut", spec):
        total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)))
        read = True
    washers = re.search(r"(\w+) DIN 125 washers?", spec)
    if "DIN 125 washer" in spec or "and washers" in spec:
        thread = (screw.group(2) if screw else None) or re.search(r"(M[\d.]+)", spec).group(1)
        count = {"two": 2, "three": 3, "four": 4}.get(washers.group(1), 1) if washers else 1
        total += (2 if "and washers" in spec else count) * _washer(thread)
        read = True
    eye = re.search(r"DIN 582 (M\d+) eye nut", spec)
    if eye:
        total += EYE_NUT[eye.group(1)]
        read = True
    if not read:
        raise ValueError(f"no mass rule reads the fastener spec {spec!r}: add one to cad.lib.fastener_mass")
    return total
