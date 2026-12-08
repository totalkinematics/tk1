"""What each fastener weighs, worked out from its standard and size (R3-ST-10).

A fastener's `spec` string names everything in the joint: the screw, and any nut, washer or eye nut with it.
`unit_mass` adds them up from the standards' own dimensions, so a new length or thread needs no new entry. A spec it
cannot read raises: every fastener on the robot has a mass, or the export stops.

Checked against catalogue masses (fasten.it, DIN EN ISO 4762): M4 x 10 socket head 1.8 g, M3 x 10 0.88 g.
"""

from __future__ import annotations

import math
import re

from cad.lib.build import (
    NUT_HEIGHT,
    NYLOC_HEIGHT,
    PITCH,
    WASHER_OD,
    WASHER_THICKNESS,
    FastenerSpec,
    thread_diameter,
)
from cad.lib.part import Fastener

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


_MATERIALS: dict[str, float] = {
    "steel": STEEL,
    "aluminum": ALUMINUM,
    "nylon": NYLON,
}

_UNCONSUMED_HARDWARE_RE = re.compile(
    r"(?:[a-z0-9-]*?(?:nut|nuts|washer|washers|spacer|spacers|bolt|bolts|screw|screws)[a-z0-9-]*"
    r"|\b(?:dowel|dowels|insert|inserts|pin|pins|shim|shims|eye|eyes|eyelet|eyelets|standoff|standoffs"
    r"|circlip|circlips|ring|rings|bushing|bushings|collar|collars|rivet|rivets|stud|studs"
    r"|clip|clips|clamp|clamps|retainer|retainers|sleeve|sleeves|grommet|grommets"
    r"|ferrule|ferrules|bearing|bearings|spring|springs|nutsert|nutserts|threaded\s+rods?))\b",
    re.IGNORECASE,
)

_FIXED_MULTIPLIER_RE = re.compile(
    r"(?:,\s*(?:two|three|four|five|six|seven|eight|nine|ten|pair)\b"
    r"|,\s*\d+x?(?=\s*(?:$|,|\)|pcs?\b|pieces?\b|sets?\b|each\b))"
    r"|\b\d+\s*x\b|\bx\s*\d+\b|\bpack\s+of\s+\d+)",
    re.IGNORECASE,
)

_WASHER_WORDS: dict[str, int] = {
    "a": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _structured_mass(spec: FastenerSpec) -> float:
    """Compute mass directly from structured FastenerSpec fields without regex re-parsing (OPUS-R5-4)."""
    if spec.material not in _MATERIALS:
        raise ValueError(f"unknown fastener material {spec.material!r} in {spec!r}")
    density = _MATERIALS[spec.material]
    total = 0.0
    if spec.kind == "screw":
        if not spec.standard or not spec.thread:
            raise ValueError(f"FastenerSpec {spec!r} missing standard or thread")
        total += _screw(spec.standard, spec.thread, float(spec.length), density=density, head_dia=spec.head_dia)
    elif spec.kind == "dowel":
        if spec.diameter is None:
            raise ValueError(f"FastenerSpec dowel {spec!r} missing diameter")
        total += math.pi / 4.0 * float(spec.diameter) ** 2 * float(spec.length) * density
    elif spec.kind == "spacer":
        if not spec.thread:
            raise ValueError(f"FastenerSpec spacer {spec!r} missing thread")
        d = thread_diameter(spec.thread)
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * float(spec.length) * density
    else:
        raise ValueError(f"unknown fastener kind {spec.kind!r} in {spec!r}")

    if spec.nut in ("nyloc", "plain", "nylon"):
        if spec.nut == "nyloc":
            total += _nut(spec.thread, NYLOC_HEIGHT[spec.thread])
        elif spec.nut == "nylon":
            total += _nut(spec.thread, NUT_HEIGHT.get(spec.thread, 0.8 * thread_diameter(spec.thread)), density=NYLON)
        else:
            total += _nut(spec.thread, NUT_HEIGHT.get(spec.thread, 0.8 * thread_diameter(spec.thread)))
    elif spec.nut not in (None, "eye"):
        raise ValueError(f"unknown nut type {spec.nut!r} in {spec!r}")

    if spec.washers < 0:
        raise ValueError(f"negative washer count {spec.washers} in {spec!r}")
    if spec.washers:
        total += spec.washers * _washer(spec.thread)

    if spec.nut == "eye":
        if spec.thread not in EYE_NUT:
            raise ValueError(f"unknown DIN 582 eye nut thread {spec.thread!r} in {spec!r}")
        total += EYE_NUT[spec.thread]

    return total


def _parse_washer_count(token: str | None, plural: bool, spec: str) -> int:
    if token is None:
        if plural:
            raise ValueError(f"missing washer count before plural 'DIN 125 washers' in fastener spec {spec!r}")
        return 1
    low = token.lower()
    if low in _WASHER_WORDS:
        return _WASHER_WORDS[low]
    num = re.fullmatch(r"(\d+)x?", low)
    if num:
        count = int(num.group(1))
        if count <= 0:
            raise ValueError(f"non-positive washer count {token!r} in fastener spec {spec!r}")
        return count
    raise ValueError(f"unrecognized washer count {token!r} in fastener spec {spec!r}")


def _parse_spec_mass(spec: str) -> float:
    """Legacy plain-string mass parser for static bought-hardware literals and plain-str unit tests."""
    for name, mass in FIXED.items():
        if spec.startswith(name):
            tail = spec[len(name) :]
            if tail and tail[0] not in ",;(":
                raise ValueError(f"unrecognized suffix after fixed fastener {name!r} in {spec!r}: {tail!r}")
            if _UNCONSUMED_HARDWARE_RE.search(tail) or _FIXED_MULTIPLIER_RE.search(tail):
                raise ValueError(f"unrecognized trailing hardware or count in fastener spec {spec!r}: {tail.strip()!r}")
            return mass
    total = 0.0
    read = False
    primary_thread: str | None = None
    remaining = spec

    def _consume(match: re.Match[str]) -> None:
        nonlocal remaining
        remaining = remaining.replace(match.group(0), " ", 1)

    screw = re.match(r"(ISO 4762|ISO 7380|ISO 7045|ISO 10642|ISO 4017) (M[\d.]+)x(\d+)", spec)
    if screw:
        total += _screw(screw.group(1), screw.group(2), float(screw.group(3)))
        primary_thread = screw.group(2)
        _consume(screw)
        read = True
    small = re.match(
        r"Small-head (M[\d.]+)x(\d+) socket head"
        r"(?:,\s*(?:alloy steel|stainless steel|steel|12\.9|10\.9|8\.8))?\s*\(dk ([\d.]+) mm\)",
        spec,
    )
    if small:
        total += _screw("ISO 4762", small.group(1), float(small.group(2)), head_dia=float(small.group(3)))
        primary_thread = small.group(1)
        _consume(small)
        read = True
    self_tap = re.match(r"(M[\d.]+)x(\d+) self-tapping pan head", spec)
    if self_tap:
        total += _screw("ISO 7045", self_tap.group(1), float(self_tap.group(2)))
        primary_thread = self_tap.group(1)
        _consume(self_tap)
        read = True
    nylon_pan = re.match(r"(M[\d.]+)x(\d+) nylon pan head", spec)
    if nylon_pan:
        total += _screw("ISO 7045", nylon_pan.group(1), float(nylon_pan.group(2)), density=NYLON)
        primary_thread = nylon_pan.group(1)
        _consume(nylon_pan)
        read = True
    nylon_spacer = re.match(r"(M[\d.]+) unthreaded nylon spacer, ([\d.]+) mm", spec)
    if nylon_spacer:
        d = thread_diameter(nylon_spacer.group(1))
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * float(nylon_spacer.group(2)) * NYLON
        _consume(nylon_spacer)
        read = True
    aluminum_spacer = re.match(r"(M[\d.]+) unthreaded aluminum spacer, ([\d.]+) mm", spec)
    if aluminum_spacer:
        d = thread_diameter(aluminum_spacer.group(1))
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * float(aluminum_spacer.group(2)) * ALUMINUM
        _consume(aluminum_spacer)
        read = True
    dowel = re.match(r"ISO 2338 dowel pin ([\d.]+) \w+ x (\d+)(?:, used as a removable zero pin)?", spec)
    if dowel:
        total += math.pi / 4.0 * float(dowel.group(1)) ** 2 * float(dowel.group(2)) * STEEL
        _consume(dowel)
        read = True
    shim = re.match(r"DIN 988 shim washer ([\d.]+) x ([\d.]+) x ([\d.]+)", spec)
    if shim:
        inner, outer, thick = (float(v) for v in shim.groups())
        total += math.pi / 4.0 * (outer**2 - inner**2) * thick * STEEL
        _consume(shim)
        read = True
    for match in re.finditer(r"(?:with )?(M[\d.]+) nyloc nut\b", spec):
        thread = match.group(1)
        total += _nut(thread, NYLOC_HEIGHT[thread])
        _consume(match)
        read = True
    for match in re.finditer(r"with (M[\d.]+) nylon nut\b", spec):
        thread = match.group(1)
        total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)), density=NYLON)
        _consume(match)
        read = True
    for match in re.finditer(r"with (M[\d.]+) nut\b", spec):
        thread = match.group(1)
        total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)))
        _consume(match)
        read = True
    washer_match = re.search(
        r"(?:(?:,\s*|\b)on\s+(?P<on_qty>[^\s,]+)\s+"
        r"|(?:,\s*|(?<![\w+-]))(?P<bare_qty>[-+]?\d+x?|a|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"|(?:,\s*|\b))DIN 125 (?P<noun>washers?)\b(?:\s+under the (?:nut|head))?",
        spec,
    )
    and_washers = re.search(r"\band washers\b", spec)
    if washer_match and and_washers:
        raise ValueError(f"duplicate DIN 125 washer clauses in fastener spec {spec!r}")
    if washer_match or and_washers:
        thread_match = re.search(r"\b(M[\d.]+)(?=x\d+|\b)", spec)
        thread = primary_thread or (thread_match.group(1) if thread_match else None)
        if thread is None or thread not in WASHER_OD:
            raise ValueError(f"cannot determine DIN 125 washer thread size in fastener spec {spec!r}")
        if washer_match:
            qty_token = washer_match.group("on_qty") or washer_match.group("bare_qty")
            count = _parse_washer_count(qty_token, washer_match.group("noun").endswith("s"), spec)
        else:
            count = 2
        total += count * _washer(thread)
        if washer_match:
            _consume(washer_match)
        if and_washers:
            _consume(and_washers)
        read = True
    eye = re.search(r"(?:with )?DIN 582 (M\d+) eye nut\b", spec)
    if eye:
        total += EYE_NUT[eye.group(1)]
        _consume(eye)
        read = True
    if not read:
        raise ValueError(f"no mass rule reads the fastener spec {spec!r}: add one to cad.lib.fastener_mass")
    leftover = _UNCONSUMED_HARDWARE_RE.search(remaining)
    if leftover:
        raise ValueError(
            f"unconsumed hardware term {leftover.group(0)!r} in fastener spec {spec!r}: "
            "use a typed FastenerSpec or add a rule to cad.lib.fastener_mass"
        )
    return total


def unit_mass(spec: str | FastenerSpec | Fastener) -> float:
    """Mass of one fastener as its spec describes it, with its nut and washers, kg.

    Computes mass directly from typed `FastenerSpec` fields (never re-parsing generated specs with regex, OPUS-R5-4);
    falls back to strict string parsing only for plain `str` inputs (static bought hardware literals and legacy tests).
    """
    if isinstance(spec, Fastener):
        spec = spec.spec
    if isinstance(spec, FastenerSpec):
        return _structured_mass(spec)
    return _parse_spec_mass(spec)
