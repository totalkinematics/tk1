"""What each fastener weighs, worked out from its standard and size (R3-ST-10).

A fastener's `spec` string names everything in the joint: the screw, and any nut, washer or eye nut with it.
`unit_mass` adds them up from the standards' own dimensions, so a new length or thread needs no new entry. A spec it
cannot read raises: every fastener on the robot has a mass, or the export stops.

Checked against catalogue masses (fasten.it, DIN EN ISO 4762): M4 x 10 socket head 1.8 g, M3 x 10 0.88 g.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from cad.lib.build import (
    NUT_HEIGHT,
    NYLOC_HEIGHT,
    PITCH,
    WASHER_OD,
    WASHER_THICKNESS,
    FastenerSpec,
    thread_diameter,
)

if TYPE_CHECKING:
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
    "M3": (5.7, 1.65),
    "M4": (7.6, 2.2),
    "M5": (9.5, 2.75),
    "M6": (10.5, 3.3),
    "M8": (14.0, 4.4),
}
"""ISO 7380-1 (starts at M3): head diameter dk and height k."""
PAN_HEAD = {"M2": (4.0, 1.6), "M2.5": (5.0, 2.0), "M3": (6.0, 2.4), "M4": (8.0, 3.1), "M5": (10.0, 3.8)}
"""ISO 7045: head diameter dk and height k."""
FLAT_HEAD = {"M3": 6.0, "M4": 8.0, "M5": 10.0, "M6": 12.0, "M8": 16.0}
"""ISO 10642 (starts at M3): nominal head diameter. The head is a 90 degree cone inside the screw's length."""
HEX = {"M2": (4.0, 1.4), "M2.5": (5.0, 1.7), "M3": (5.5, 2.0), "M4": (7.0, 2.8), "M5": (8.0, 3.5), "M6": (10.0, 4.0), "M8": (13.0, 5.3)}
"""ISO 4017 and ISO 4032: width across flats s and head height k."""
EYE_NUT = {"M8": 0.078}
"""DIN 582 eye nut, kg (Elesa+Ganter's DIN 582 table)."""
FIXED: dict[str, float] = {
    "PEM S-M4-0 self-clinching nut, installed by SendCutSend": 0.0011,
    "PEM S-M4-0 self-clinching nut, installed by Xometry if its quote offers it, otherwise pressed in with the bench vise": 0.0011,
    "PEM S-M3-1 self-clinching nut, installed by SendCutSend": 0.0006,
    "M3 x 4 mm brass heat-set insert": 0.0002,
    "M5 brass heat-set insert, 5.8 long, for a 6.4 mm hole (CNC Kitchen M5 short)": 0.0012,
    "Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET": 0.022,
}
"""Exact full-string allowlist of bought pieces with no standard to compute from, kg each (NEON-R10-2, CARBON-R10-1, OPUS-R10-1, OPUS-R11-3)."""
FIXED_KIND: dict[str, str] = {
    "PEM S-M4-0 self-clinching nut, installed by SendCutSend": "nut",
    "PEM S-M4-0 self-clinching nut, installed by Xometry if its quote offers it, otherwise pressed in with the bench vise": "nut",
    "PEM S-M3-1 self-clinching nut, installed by SendCutSend": "nut",
    "M3 x 4 mm brass heat-set insert": "insert",
    "M5 brass heat-set insert, 5.8 long, for a 6.4 mm hole (CNC Kitchen M5 short)": "insert",
    "Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET": "screw",
}
"""Exact fastener-kind classification for every FIXED allowlist entry, shared with Fastener.__post_init__ (OPUS-R13-5, NEON-R13-5, CARBON-R13-3)."""


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def _hex_prism(across_flats: float, height: float) -> float:
    return math.sqrt(3.0) / 2.0 * across_flats**2 * height


def _shank(thread: str, length: float) -> float:
    d = thread_diameter(thread) - 0.65 * PITCH[thread]
    return math.pi / 4.0 * d**2 * length


def _screw(standard: str, thread: str, length: float, density: float = STEEL, head_dia: float | None = None) -> float:
    length = _positive_finite("screw length", length)
    density = _positive_finite("screw density", density)
    if thread not in PITCH:
        raise ValueError(f"unknown thread {thread!r} for {standard}")
    d = thread_diameter(thread)
    if standard == "ISO 4762":
        if thread not in SOCKET_HEAD:
            raise ValueError(f"unknown thread {thread!r} for {standard}")
        dk, s = SOCKET_HEAD[thread]
        if head_dia is not None:
            dk = _positive_finite("head_dia", head_dia)
            min_dk = max(d, 2.0 * s / math.sqrt(3.0))
            if dk <= min_dk:
                raise ValueError(
                    f"invalid head_dia {dk:g} mm for {thread} ISO 4762 socket head (must exceed {min_dk:.2f} mm)"
                )
        head = math.pi / 4.0 * dk**2 * d - _hex_prism(s, 0.5 * d)
        if head <= 0.0:
            raise ValueError(f"non-positive head volume for {thread} ISO 4762 with dk={dk:g} mm")
    elif head_dia is not None:
        raise ValueError(f"head_dia override is only supported for ISO 4762 socket heads, got {standard!r}")
    elif standard == "ISO 7380":
        if thread not in BUTTON_HEAD:
            raise ValueError(f"unknown thread {thread!r} for {standard}")
        dk, k = BUTTON_HEAD[thread]
        head = 0.6 * math.pi / 4.0 * dk**2 * k
    elif standard == "ISO 7045":
        if thread not in PAN_HEAD:
            raise ValueError(f"unknown thread {thread!r} for {standard}")
        dk, k = PAN_HEAD[thread]
        head = 0.75 * math.pi / 4.0 * dk**2 * k
    elif standard == "ISO 10642":
        if thread not in FLAT_HEAD:
            raise ValueError(f"unknown thread {thread!r} for {standard}")
        dk = FLAT_HEAD[thread]
        k = (dk - d) / 2.0
        head = math.pi * k / 12.0 * (dk**2 + dk * d + d**2) - math.pi / 4.0 * d**2 * k
    elif standard == "ISO 4017":
        if thread not in HEX:
            raise ValueError(f"unknown thread {thread!r} for {standard}")
        s, k = HEX[thread]
        head = _hex_prism(s, k)
    else:
        raise ValueError(f"no head for {standard}")
    mass = (_shank(thread, length) + head) * density
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"non-positive computed screw mass for {standard} {thread}x{length:g}")
    return mass


def _nut(thread: str, height: float, density: float = STEEL) -> float:
    height = _positive_finite("nut height", height)
    density = _positive_finite("nut density", density)
    if thread not in HEX:
        raise ValueError(f"unknown nut thread {thread!r}")
    d = thread_diameter(thread)
    return (_hex_prism(HEX[thread][0], height) - math.pi / 4.0 * d**2 * height) * density


def _washer(thread: str) -> float:
    if thread not in WASHER_OD or thread not in WASHER_THICKNESS:
        raise ValueError(f"unknown DIN 125 washer thread {thread!r}")
    d = thread_diameter(thread)
    return math.pi / 4.0 * (WASHER_OD[thread] ** 2 - (d + 0.3) ** 2) * WASHER_THICKNESS[thread] * STEEL


_MATERIALS: dict[str, float] = {
    "steel": STEEL,
    "aluminum": ALUMINUM,
    "nylon": NYLON,
}

_ISO_HEAD_BY_STD: dict[str, str] = {
    "ISO 4762": "socket head",
    "ISO 7380": "button head",
    "ISO 7045": "pan head",
    "ISO 10642": "flat head",
    "ISO 4017": "hex head",
}

_ISO_SCREW_RE = re.compile(
    r"(?P<std>ISO 4762|ISO 7380|ISO 7045|ISO 10642|ISO 4017) "
    r"(?P<thread>M\d+(?:\.\d+)?)x(?P<length>\d+)(?![\d.]) "
    r"(?P<head>socket|button|pan|flat|hex) head"
    r"(?:,\s*(?:12\.9|10\.9|8\.8))?"
)
_SMALL_HEAD_RE = re.compile(
    r"Small-head (?P<thread>M\d+(?:\.\d+)?)x(?P<length>\d+)(?![\d.]) socket head"
    r"(?:,\s*(?:alloy steel|stainless steel|steel|12\.9|10\.9|8\.8))?"
    r"\s*\(dk (?P<dk>\d+(?:\.\d+)?) mm\)"
)
_SELF_TAP_RE = re.compile(r"(?P<thread>M\d+(?:\.\d+)?)x(?P<length>\d+)(?![\d.]) self-tapping pan head")
_NYLON_PAN_RE = re.compile(r"(?P<thread>M\d+(?:\.\d+)?)x(?P<length>\d+)(?![\d.]) nylon pan head")
_SPACER_RE = re.compile(
    r"(?P<thread>M\d+(?:\.\d+)?) unthreaded (?P<mat>nylon|aluminum) spacer,\s*(?P<length>\d+(?:\.\d+)?) mm"
)
_DOWEL_RE = re.compile(
    r"(?:ISO 2338|ISO 8734 hardened) dowel pin (?P<dia>\d+(?:\.\d+)?) [a-zA-Z]\d+ x (?P<length>\d+)(?![\d.])"
    r"(?:,\s*used as a removable zero pin)?"
)
_SHIM_RE = re.compile(r"DIN 988 shim washer (?P<inner>\d+(?:\.\d+)?) x (?P<outer>\d+(?:\.\d+)?) x (?P<thick>\d+(?:\.\d+)?)")

_NUT_CLAUSE_RE = re.compile(
    r"with (?P<thread>M\d+(?:\.\d+)?) (?:(?P<kind>nyloc|nylon) )?nut(?P<and_w> and washers)?"
)
_EYE_CLAUSE_RE = re.compile(r"with DIN 582 (?P<thread>M\d+) eye nut")
_WASHER_CLAUSE_RE = re.compile(
    r"(?:on\s+(?P<on_qty>[^\s,]+)\s+|(?P<bare_qty>[^\s,]+)\s+)?"
    r"DIN 125 (?P<noun>washers?)(?:\s+under the (?:nut|head))?"
)
_SORTED_CLAUSE_RE = re.compile(r"sorted to (?P<min_len>\d+(?:\.\d+)?) mm or longer")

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
    """Compute mass directly from structured FastenerSpec fields without regex re-parsing (OPUS-R5-4, NEON-R11-4, CARBON-R11-3)."""
    if spec.material not in _MATERIALS:
        raise ValueError(f"unknown fastener material {spec.material!r} in {spec!r}")
    if isinstance(spec.washers, bool) or not isinstance(spec.washers, int) or spec.washers < 0:
        raise ValueError(f"invalid washer count {spec.washers!r} in {spec!r}")
    if spec.stack_tol is not None and (
        isinstance(spec.stack_tol, bool)
        or not isinstance(spec.stack_tol, (int, float))
        or not math.isfinite(spec.stack_tol)
        or spec.stack_tol < 0.0
    ):
        raise ValueError(f"FastenerSpec.stack_tol must be finite and non-negative, got {spec.stack_tol!r} in {spec!r}")
    density = _MATERIALS[spec.material]
    length = _positive_finite("FastenerSpec.length", spec.length)
    if spec.kind in ("screw", "dowel") and (isinstance(spec.length, bool) or not isinstance(spec.length, int)):
        raise ValueError(f"FastenerSpec {spec.kind} length must be a positive int, got {spec.length!r} in {spec!r}")
    total = 0.0
    if spec.kind == "screw":
        if not spec.standard or not spec.thread:
            raise ValueError(f"FastenerSpec {spec!r} missing standard or thread")
        if spec.diameter is not None:
            raise ValueError(f"FastenerSpec screw {spec!r} must not specify dowel diameter {spec.diameter!r}")
        if spec.material == "aluminum":
            raise ValueError(f"FastenerSpec screw {spec!r} does not support material='aluminum'")
        if spec.material == "nylon":
            if spec.standard != "ISO 7045":
                raise ValueError(f"nylon screws require ISO 7045 pan head, got {spec.standard!r} in {spec!r}")
            if spec.nut not in (None, "nylon"):
                raise ValueError(f"nylon screws cannot carry nut={spec.nut!r} in {spec!r}")
        if spec.nut == "eye" and spec.standard != "ISO 4017":
            raise ValueError(f"DIN 582 eye nut requires ISO 4017 hex head, got {spec.standard!r} in {spec!r}")
        total += _screw(spec.standard, spec.thread, length, density=density, head_dia=spec.head_dia)
    elif spec.kind == "dowel":
        if spec.standard not in ("ISO 2338", "ISO 8734"):
            raise ValueError(
                f"FastenerSpec dowel must use standard 'ISO 2338' or 'ISO 8734', got {spec.standard!r} in {spec!r}"
            )
        if spec.material != "steel":
            raise ValueError(f"{spec.standard} dowels must be steel, got material={spec.material!r} in {spec!r}")
        if spec.thread:
            raise ValueError(f"FastenerSpec dowel {spec!r} must not specify thread={spec.thread!r}")
        if spec.nut is not None or spec.washers != 0 or spec.head_dia is not None:
            raise ValueError(
                f"FastenerSpec dowel {spec!r} cannot carry nut={spec.nut!r}, washers={spec.washers!r}, "
                f"or head_dia={spec.head_dia!r}"
            )
        if spec.diameter is None:
            raise ValueError(f"FastenerSpec dowel {spec!r} missing diameter")
        diameter = _positive_finite("FastenerSpec.diameter", spec.diameter)
        total += math.pi / 4.0 * diameter**2 * length * density
    elif spec.kind == "spacer":
        if spec.standard:
            raise ValueError(f"FastenerSpec spacer must not specify standard={spec.standard!r} in {spec!r}")
        if spec.material not in ("nylon", "aluminum"):
            raise ValueError(
                f"FastenerSpec spacer must use material 'nylon' or 'aluminum', got {spec.material!r} in {spec!r}"
            )
        if spec.nut is not None or spec.washers != 0 or spec.head_dia is not None or spec.diameter is not None:
            raise ValueError(
                f"FastenerSpec spacer {spec!r} cannot carry nut={spec.nut!r}, washers={spec.washers!r}, "
                f"head_dia={spec.head_dia!r}, or diameter={spec.diameter!r}"
            )
        if not spec.thread or spec.thread not in PITCH:
            raise ValueError(f"FastenerSpec spacer {spec!r} missing or unknown thread {spec.thread!r}")
        d = thread_diameter(spec.thread)
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * length * density
    else:
        raise ValueError(f"unknown fastener kind {spec.kind!r} in {spec!r}")

    if spec.nut in ("nyloc", "plain", "nylon"):
        if spec.nut == "nyloc":
            if spec.thread not in NYLOC_HEIGHT:
                raise ValueError(f"unknown nyloc nut thread {spec.thread!r} in {spec!r}")
            total += _nut(spec.thread, NYLOC_HEIGHT[spec.thread])
        elif spec.nut == "nylon":
            if spec.thread not in HEX:
                raise ValueError(f"unknown nylon nut thread {spec.thread!r} in {spec!r}")
            total += _nut(spec.thread, NUT_HEIGHT.get(spec.thread, 0.8 * thread_diameter(spec.thread)), density=NYLON)
        else:
            if spec.thread not in HEX:
                raise ValueError(f"unknown plain nut thread {spec.thread!r} in {spec!r}")
            total += _nut(spec.thread, NUT_HEIGHT.get(spec.thread, 0.8 * thread_diameter(spec.thread)))
    elif spec.nut not in (None, "eye"):
        raise ValueError(f"unknown nut type {spec.nut!r} in {spec!r}")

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
        count = _WASHER_WORDS[low]
    else:
        num = re.fullmatch(r"(\d+)x?", low)
        if not num:
            raise ValueError(f"unrecognized washer count {token!r} in fastener spec {spec!r}")
        count = int(num.group(1))
        if count <= 0:
            raise ValueError(f"non-positive washer count {token!r} in fastener spec {spec!r}")
    if (count == 1) == plural:
        raise ValueError(f"singular/plural mismatch for washer count {token!r} in fastener spec {spec!r}")
    return count


def _parse_spec_mass(spec: str) -> float:
    """Strict whitelist plain-string mass parser for static bought-hardware literals and plain-str unit tests."""
    if spec in FIXED:
        return FIXED[spec]

    total = 0.0
    primary_thread: str | None = None
    primary_length: int | None = None
    primary_std: str | None = None
    primary_material: str = "steel"
    is_screw = False
    match: re.Match[str] | None = None

    if m := _ISO_SCREW_RE.match(spec):
        std, thread, length, head = m.group("std"), m.group("thread"), int(m.group("length")), m.group("head")
        if _ISO_HEAD_BY_STD[std] != f"{head} head":
            raise ValueError(f"mismatched head {head!r} for {std} in fastener spec {spec!r}")
        if length <= 0:
            raise ValueError(f"non-positive screw length {length} in fastener spec {spec!r}")
        total += _screw(std, thread, float(length))
        primary_thread, primary_length, primary_std, is_screw, match = thread, length, std, True, m
    elif m := _SMALL_HEAD_RE.match(spec):
        thread, length, dk = m.group("thread"), int(m.group("length")), float(m.group("dk"))
        if length <= 0 or dk <= 0.0:
            raise ValueError(f"invalid small-head dimensions in fastener spec {spec!r}")
        total += _screw("ISO 4762", thread, float(length), head_dia=dk)
        primary_thread, primary_length, primary_std, is_screw, match = thread, length, "ISO 4762", True, m
    elif m := _SELF_TAP_RE.match(spec):
        thread, length = m.group("thread"), int(m.group("length"))
        if length <= 0:
            raise ValueError(f"non-positive screw length {length} in fastener spec {spec!r}")
        total += _screw("ISO 7045", thread, float(length))
        primary_thread, primary_length, primary_std, is_screw, match = thread, length, "ISO 7045", True, m
    elif m := _NYLON_PAN_RE.match(spec):
        thread, length = m.group("thread"), int(m.group("length"))
        if length <= 0:
            raise ValueError(f"non-positive screw length {length} in fastener spec {spec!r}")
        total += _screw("ISO 7045", thread, float(length), density=NYLON)
        primary_thread, primary_length, primary_std, primary_material, is_screw, match = (
            thread,
            length,
            "ISO 7045",
            "nylon",
            True,
            m,
        )
    elif m := _SPACER_RE.match(spec):
        thread, mat, length_f = m.group("thread"), m.group("mat"), float(m.group("length"))
        if thread not in PITCH or length_f <= 0.0:
            raise ValueError(f"invalid spacer dimensions in fastener spec {spec!r}")
        d = thread_diameter(thread)
        outer, inner = 2.0 * d, d + 0.2
        total += math.pi / 4.0 * (outer**2 - inner**2) * length_f * _MATERIALS[mat]
        match = m
    elif m := _DOWEL_RE.match(spec):
        dia, length = float(m.group("dia")), int(m.group("length"))
        if dia <= 0.0 or length <= 0:
            raise ValueError(f"invalid dowel dimensions in fastener spec {spec!r}")
        total += math.pi / 4.0 * dia**2 * float(length) * STEEL
        match = m
    elif m := _SHIM_RE.match(spec):
        inner, outer, thick = float(m.group("inner")), float(m.group("outer")), float(m.group("thick"))
        if inner <= 0.0 or outer <= inner or thick <= 0.0:
            raise ValueError(f"invalid shim dimensions in fastener spec {spec!r}")
        total += math.pi / 4.0 * (outer**2 - inner**2) * thick * STEEL
        match = m
    else:
        raise ValueError(f"no mass rule reads the fastener spec {spec!r}: add one to cad.lib.fastener_mass")

    rest = spec[match.end() :]
    if not rest:
        return total
    if not is_screw:
        raise ValueError(f"unrecognized trailing tokens {rest!r} in fastener spec {spec!r}")
    if not rest.startswith(","):
        raise ValueError(f"unrecognized trailing tokens {rest!r} in fastener spec {spec!r}")

    assert primary_thread is not None
    seen_nut = False
    seen_washer = False
    seen_sorted = False
    for raw_clause in rest[1:].split(","):
        clause = raw_clause.strip()
        if not clause:
            raise ValueError(f"empty trailing clause in fastener spec {spec!r}")
        if cm := _NUT_CLAUSE_RE.fullmatch(clause):
            if seen_nut:
                raise ValueError(f"duplicate nut clause {clause!r} in fastener spec {spec!r}")
            thread, kind = cm.group("thread"), cm.group("kind")
            if thread != primary_thread:
                raise ValueError(f"nut thread {thread!r} does not match screw thread {primary_thread!r} in {spec!r}")
            if primary_material == "nylon" and kind != "nylon":
                raise ValueError(f"nylon screws cannot carry steel nut clause {clause!r} in fastener spec {spec!r}")
            if kind == "nyloc":
                if thread not in NYLOC_HEIGHT:
                    raise ValueError(f"unknown nyloc nut thread {thread!r} in {spec!r}")
                total += _nut(thread, NYLOC_HEIGHT[thread])
            elif kind == "nylon":
                total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)), density=NYLON)
            else:
                total += _nut(thread, NUT_HEIGHT.get(thread, 0.8 * thread_diameter(thread)))
            seen_nut = True
            if cm.group("and_w"):
                if seen_washer:
                    raise ValueError(f"duplicate DIN 125 washer clauses in fastener spec {spec!r}")
                if primary_thread not in WASHER_OD:
                    raise ValueError(f"cannot determine DIN 125 washer thread size in fastener spec {spec!r}")
                total += 2 * _washer(primary_thread)
                seen_washer = True
        elif cm := _EYE_CLAUSE_RE.fullmatch(clause):
            if seen_nut:
                raise ValueError(f"duplicate nut clause {clause!r} in fastener spec {spec!r}")
            if primary_std != "ISO 4017":
                raise ValueError(
                    f"DIN 582 eye nut requires ISO 4017 hex head, got {primary_std!r} in fastener spec {spec!r}"
                )
            thread = cm.group("thread")
            if thread != primary_thread or thread not in EYE_NUT:
                raise ValueError(f"invalid DIN 582 eye nut thread {thread!r} in fastener spec {spec!r}")
            total += EYE_NUT[thread]
            seen_nut = True
        elif cm := _WASHER_CLAUSE_RE.fullmatch(clause):
            if seen_washer:
                raise ValueError(f"duplicate DIN 125 washer clauses in fastener spec {spec!r}")
            if primary_thread not in WASHER_OD:
                raise ValueError(f"cannot determine DIN 125 washer thread size in fastener spec {spec!r}")
            qty_token = cm.group("on_qty") or cm.group("bare_qty")
            count = _parse_washer_count(qty_token, cm.group("noun").endswith("s"), spec)
            total += count * _washer(primary_thread)
            seen_washer = True
        elif cm := _SORTED_CLAUSE_RE.fullmatch(clause):
            if seen_sorted:
                raise ValueError(f"duplicate length-sorting clause {clause!r} in fastener spec {spec!r}")
            min_len = float(cm.group("min_len"))
            assert primary_length is not None
            if not math.isfinite(min_len) or abs(min_len - float(primary_length)) > 1e-6:
                raise ValueError(
                    f"sorted length threshold {min_len:g} mm does not match screw length {primary_length} mm "
                    f"in fastener spec {spec!r}"
                )
            seen_sorted = True
        else:
            raise ValueError(
                f"unrecognized clause {clause!r} in fastener spec {spec!r}: "
                "use a typed FastenerSpec or add a rule to cad.lib.fastener_mass"
            )
    return total


def spec_kind(spec: str | FastenerSpec) -> str:
    """Classify a typed `FastenerSpec` or plain-`str` spec into one of
    `{"screw", "dowel", "spacer", "shim", "nut", "insert"}` using the same whitelist grammar as `unit_mass`
    (OPUS-R13-5, NEON-R13-5, CARBON-R13-3)."""
    if isinstance(spec, FastenerSpec):
        # Validate full structured invariants via _structured_mass so malformed FastenerSpecs fail closed in Fastener.__post_init__.
        _structured_mass(spec)
        return spec.kind
    if not isinstance(spec, str) or not spec:
        raise ValueError(f"fastener spec must be a non-empty string, got {spec!r}")
    if spec in FIXED_KIND:
        return FIXED_KIND[spec]
    # Validate full plain-str grammar via _parse_spec_mass so malformed specs cannot sneak past Fastener.__post_init__.
    _parse_spec_mass(spec)
    if (
        _ISO_SCREW_RE.match(spec)
        or _SMALL_HEAD_RE.match(spec)
        or _SELF_TAP_RE.match(spec)
        or _NYLON_PAN_RE.match(spec)
    ):
        return "screw"
    if _SPACER_RE.match(spec):
        return "spacer"
    if _DOWEL_RE.match(spec):
        return "dowel"
    if _SHIM_RE.match(spec):
        return "shim"
    raise ValueError(f"cannot classify fastener spec {spec!r}")


def unit_mass(spec: str | FastenerSpec | Fastener) -> float:
    """Mass of one fastener as its spec describes it, with its nut and washers, kg.

    Computes mass directly from typed `FastenerSpec` fields (never re-parsing generated specs with regex, OPUS-R5-4);
    falls back to strict string parsing only for plain `str` inputs (static bought hardware literals and legacy tests).
    """
    if not isinstance(spec, str) and hasattr(spec, "spec"):
        spec = spec.spec
    if isinstance(spec, FastenerSpec):
        return _structured_mass(spec)
    return _parse_spec_mass(spec)
