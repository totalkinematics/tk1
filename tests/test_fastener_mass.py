"""Fasteners weigh something (R3-ST-10): each has a unit mass, a part it rides on, and a place in the mass budget.

At bbffcd1 the roll-up summed parts and components only, so about 0.7 kg of screws, nuts and the two eye nuts were
in no group and the simulated robot was that much light.
"""

from __future__ import annotations

import pytest

from cad import assembly
from cad.export import link_inertials, mass_rollup
from cad.lib.fastener_mass import unit_mass

pytestmark = pytest.mark.cad


@pytest.mark.parametrize(
    ("spec", "grams"),
    [("ISO 4762 M4x10 socket head, 12.9", 1.8), ("ISO 4762 M3x10 socket head, 12.9", 0.88)],
)
def test_unit_mass_matches_the_catalogue(spec: str, grams: float) -> None:
    assert unit_mass(spec) * 1000 == pytest.approx(grams, rel=0.10)


def test_a_nut_and_washer_add_to_the_screw() -> None:
    bare = unit_mass("ISO 7380 M4x12 button head, 10.9")
    with_nut = unit_mass("ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut")
    with_both = unit_mass("ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut, DIN 125 washer under the nut")
    assert bare < with_nut < with_both


def test_every_fastener_has_a_unit_mass() -> None:
    for fastener in assembly.everything().fasteners:
        assert unit_mass(fastener.spec) > 0.0, fastener.spec


def test_an_unreadable_spec_stops_the_export() -> None:
    with pytest.raises(ValueError):
        unit_mass("a bag of mixed screws")


def _assemblies():
    return {"robot": assembly.robot(), "top": assembly.top(), **assembly.lower_modules()}


@pytest.mark.parametrize("name", ["robot", "top", "stand", "wheels"])
def test_every_fastener_rides_on_a_part_of_its_assembly(name: str) -> None:
    """None may drop out of the mass silently: `fastener_part` raises for one that names no part."""
    built = _assemblies()[name]
    placed = assembly.fastener_masses(built)
    fitted = [f for f in built.fasteners if not f.loose]
    assert {p.label for p in placed} == {f"{f.spec}: {f.use}" for f in fitted}
    expected = sum(unit_mass(f.spec) * f.count * (2 if f.sided else 1) for f in fitted)
    assert sum(p.mass for p in placed) == pytest.approx(expected)


def test_the_top_module_leaves_the_pelvis_plates_fasteners_with_the_legs() -> None:
    uses = [f.use for f in assembly.top().fasteners]
    assert not [use for use in uses if "P02" in use], uses


def test_fasteners_are_a_mass_group_and_in_the_link_inertias() -> None:
    groups = mass_rollup()
    assert 0.3 < groups["fasteners"] < 1.0, groups["fasteners"]
    with_them = link_inertials()
    without = link_inertials(assembly.placed_items(), ())
    added = sum(body.mass for body in with_them.values()) - sum(body.mass for body in without.values())
    assert added == pytest.approx(groups["fasteners"])


def test_structured_fastener_spec_mass_skips_regex_and_matches_all_bom_specs_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R5-4: FastenerSpec and Fastener inputs compute mass directly from typed fields without regex re-parsing,
    while achieving bit-exact parity with string parsing across all 60+ BOM specs."""
    from cad.lib import build as b
    from cad.lib import fastener_mass
    from tools import fixtures

    all_fasteners = list(assembly.everything().fasteners)
    hanger_spec = fixtures.hanger_screw().spec
    unique_specs: dict[str, object] = {}
    for fastener in all_fasteners:
        unique_specs.setdefault(str(fastener.spec), fastener.spec)
        assert unit_mass(fastener) == unit_mass(fastener.spec)
    unique_specs.setdefault(str(hanger_spec), hanger_spec)
    assert len(unique_specs) >= 60, f"expected >= 60 unique BOM specs, found {len(unique_specs)}"

    # Bit-exact parity between structured FastenerSpec path and string fallback across every FastenerSpec in the BOM.
    structured_expected: list[tuple[b.FastenerSpec, float]] = []
    for raw, spec in sorted(unique_specs.items()):
        if isinstance(spec, b.FastenerSpec):
            m_struct = unit_mass(spec)
            m_str = unit_mass(raw)
            assert m_struct == m_str, f"OPUS-R5-4 bit-exact parity mismatch on {raw!r}: {m_struct!r} != {m_str!r}"
            structured_expected.append((spec, m_struct))
    assert len(structured_expected) >= 50, f"expected >= 50 structured FastenerSpecs, found {len(structured_expected)}"

    # Disable regex module completely: every FastenerSpec and Fastener holding a FastenerSpec must still succeed.
    monkeypatch.setattr(fastener_mass, "re", None)
    for spec, expected in structured_expected:
        assert unit_mass(spec) == expected, f"OPUS-R5-4: FastenerSpec {spec!r} still depended on regex"
    for fastener in all_fasteners:
        if isinstance(fastener.spec, b.FastenerSpec):
            assert unit_mass(fastener) == unit_mass(fastener.spec)


def test_unknown_nut_or_unconsumed_hardware_raises_value_error() -> None:
    """OPUS-R5-4: Unknown nut/kind/material on FastenerSpec or unconsumed hardware words in plain strings must raise."""
    from cad.lib import build as b

    bad_nut = b.FastenerSpec(
        "ISO 4762 M4x12 socket head, 12.9, with M4 flange nut",
        length=12,
        thread="M4",
        kind="screw",
        standard="ISO 4762",
        nut="flange",
    )
    with pytest.raises(ValueError, match="unknown nut"):
        unit_mass(bad_nut)

    bad_kind = b.FastenerSpec("M4x12 rivet", length=12, thread="M4", kind="rivet", standard="ISO 4762")
    with pytest.raises(ValueError, match="unknown fastener kind"):
        unit_mass(bad_kind)

    bad_mat = b.FastenerSpec("ISO 4762 M4x12 brass", length=12, thread="M4", kind="screw", standard="ISO 4762", material="brass")
    with pytest.raises(ValueError, match="unknown fastener material"):
        unit_mass(bad_mat)

    for raw in (
        "ISO 4762 M4x12 socket head, 12.9, with M4 flange nut",
        "ISO 4762 M4x12 socket head, 12.9, with M4 castle nut",
        "ISO 4762 M4x12 socket head, 12.9, on a spring washer",
        "ISO 4762 M4x12 socket head, 12.9, with M4 locknut",
        "ISO 4762 M4x12 socket head, 12.9, with M4 wingnut",
        "ISO 4762 M4x12 socket head, 12.9, with M4 tnut",
        "ISO 4762 M4x12 socket head, 12.9, with M4 rivnut",
        "ISO 4762 M4x12 socket head, 12.9, with M8 eyebolt",
        "ISO 4762 M4x12 socket head, 12.9, with M4 standoff",
        "ISO 4762 M4x12 socket head, 12.9, with M4 standoffs",
        # NEON-R7-2 & CARBON-R7-5: Small-head greedy .* must not swallow intervening hardware;
        # missing M<d> on DIN 125 washer must raise ValueError (not AttributeError);
        # unconsumed hardware (circlip, bushing, collar, rivet, stud) and FIXED multipliers must raise.
        "Small-head M4x8 socket head, with M4 flange nut (dk 5.5 mm)",
        "DIN 988 shim washer 6 x 12 x 1.0, on a DIN 125 washer",
        "ISO 4762 M4x12 socket head, 12.9, with circlip",
        "ISO 4762 M4x12 socket head, 12.9, with bronze bushing",
        "ISO 4762 M4x12 socket head, 12.9, with shaft collar",
        "ISO 4762 M4x12 socket head, 12.9, on several DIN 125 washers",
        "ISO 4762 M4x12 socket head, 12.9, on 0 DIN 125 washers",
        "ISO 4762 M4x12 socket head, 12.9, on DIN 125 washers",
        "PEM S-M4-0 self-clinching nut, two",
        "PEM S-M4-0 self-clinching nut, 2x",
        "PEM S-M4-0 self-clinching nut, with circlip",
        "ISO 4762 M4x12 socket head, 12.9, with M4 threaded rod",
        "ISO 4762 M4x12 socket head, 12.9, with M4 eyelet",
        "ISO 4762 M4x12 socket head, 12.9, with M4 nutsert",
    ):
        with pytest.raises(ValueError):
            unit_mass(raw)


def test_plain_string_washer_counts_support_digits_multipliers_and_over_four() -> None:
    """NEON-R7-2 & CARBON-R7-5: plain-string DIN 125 washer counts (numeric, Nx, and word counts > 4) must add the
    exact washer count rather than silently defaulting to 1."""
    from cad.lib.fastener_mass import _washer

    bare = unit_mass("ISO 4762 M4x12 socket head, 12.9")
    w = _washer("M4")
    for spec, expected_count in (
        ("ISO 4762 M4x12 socket head, 12.9, on a DIN 125 washer", 1),
        ("ISO 4762 M4x12 socket head, 12.9, on 2 DIN 125 washers", 2),
        ("ISO 4762 M4x12 socket head, 12.9, on 2x DIN 125 washers", 2),
        ("ISO 4762 M4x12 socket head, 12.9, on 5 DIN 125 washers", 5),
        ("ISO 4762 M4x12 socket head, 12.9, on five DIN 125 washers", 5),
        ("ISO 4762 M4x12 socket head, 12.9, on six DIN 125 washers", 6),
    ):
        assert unit_mass(spec) == pytest.approx(bare + expected_count * w), spec


def test_r8_plain_string_parity_washer_boundaries_and_fixed_suffixes() -> None:
    """NEON-R8-1 & CARBON-R8-2: plain-string parsing must preserve bit-exact FastenerSpec parity on washered
    Small-head / self-tapping / nylon pan specs, enforce word boundaries on DIN 125 washer and DIN 582 eye nut,
    reject negative/signed washer counts and duplicate washer clauses, and reject FIXED plural / xN suffixes."""
    from cad.lib import build as b
    from cad.lib.fastener_mass import _washer

    for grip, depth in ((5.9, 6.0), (4.5, 8.0)):
        spec = b.socket_head("M4", grip, depth, head_dia=5.5)
        assert spec.washers == 1, spec
        assert unit_mass(spec) == unit_mass(str(spec)), str(spec)

    assert unit_mass("M3x12 self-tapping pan head, on a DIN 125 washer") == pytest.approx(
        unit_mass("M3x12 self-tapping pan head") + _washer("M3")
    )
    assert unit_mass("M3x14 nylon pan head, on a DIN 125 washer") == pytest.approx(
        unit_mass("M3x14 nylon pan head") + _washer("M3")
    )

    for bad in (
        "ISO 4017 M8x16 hex head, 8.8, DIN 125 washer under the head, with DIN 582 M8 eye nutsert",
        "ISO 4762 M4x12 socket head, 12.9, on a DIN 125 washerpack",
        "ISO 4762 M4x12 socket head, 12.9, on two DIN 125 washers and washers",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, -2 DIN 125 washers",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, -1 DIN 125 washer",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, +2 DIN 125 washers",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, +1 DIN 125 washer",
        "PEM S-M4-0 self-clinching nuts",
        "PEM S-M4-0 self-clinching nut x2",
        "PEM S-M4-0 self-clinching nut, x2",
        "PEM S-M4-0 self-clinching nut (x2)",
    ):
        with pytest.raises(ValueError):
            unit_mass(bad)


def test_r9_plain_string_parser_fails_closed_on_all_multipliers_negations_and_malformed_clauses() -> None:
    """NEON-R9-2, CARBON-R9-2 & OPUS-R9-2: plain-string mass parsing must use a strict whitelist grammar that fails
    closed on non-FIXED multipliers, FIXED semicolon/paren/pack/qty/twice suffixes, decimal/negated/mismatched washer
    and nut clauses, fractional lengths, unknown standards, and non-leading/duplicate screws."""
    for bad in (
        # Neon R9-2 probes: decimal, double-sign, unknown word, mismatched washer thread, FIXED ; / ( suffixes
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, 0.5 DIN 125 washer",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, 1.5 DIN 125 washers",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, -0.5 DIN 125 washer",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, --1 DIN 125 washer",
        "ISO 7380 M4x20 button head, 10.9, with M4 nyloc nut, twelve DIN 125 washer",
        "ISO 4762 M4x12 socket head, 12.9, with M3 DIN 125 washer",
        "PEM S-M4-0 self-clinching nut; 2",
        "PEM S-M4-0 self-clinching nut; two",
        "PEM S-M4-0 self-clinching nut(2)",
        "PEM S-M4-0 self-clinching nut(2 pcs)",
        # Carbon R9-2 probes: non-FIXED multipliers, negated/decimal washers, nut negation/counts, fractional length, ISO 7045 nylon
        "DIN 988 shim washer 4 x 8 x 0.5 x2",
        "DIN 988 shim washer 4 x 8 x 0.5, two",
        "ISO 4762 M4x12 socket head, 12.9 x2",
        "ISO 4762 M4x12 socket head, 12.9, no DIN 125 washer",
        "ISO 4762 M4x12 socket head, 12.9, without DIN 125 washer",
        "ISO 4762 M4x12 socket head, 12.9, 1.5 DIN 125 washer",
        "ISO 4762 M4x12.5 socket head, 12.9",
        "ISO 7380 M4x20 button head, 10.9, without M4 nyloc nut",
        "ISO 7380 M4x20 button head, 10.9, two M4 nyloc nut",
        "ISO 7045 M3x12 nylon pan head",
        # Opus R9-2 probes: comma/paren/pack multipliers, non-leading/unknown/duplicate screws, FIXED pack/qty/twice
        "ISO 4762 M4x12 socket head, 12.9, x2",
        "ISO 4762 M4x12 socket head, 12.9, two",
        "ISO 4762 M4x12 socket head, 12.9 (2 pcs)",
        "ISO 4762 M4x12 socket head, 12.9, pack of 2",
        "2x ISO 4762 M4x12 socket head, on a DIN 125 washer",
        "DIN 912 M4x12 socket head, on a DIN 125 washer",
        "DIN 125 washer, ISO 4762 M4x12 socket head",
        "ISO 4762 M4x12 socket head with M4 nyloc nut and ISO 4762 M4x16 socket head",
        "PEM S-M4-0 self-clinching nut, 4-pack",
        "PEM S-M4-0 self-clinching nut, qty 2",
        "PEM S-M4-0 self-clinching nut, twice",
        # Extra structural invariants: mismatched nut thread, head/standard mismatch, duplicates
        "ISO 7380 M4x20 button head, 10.9, with M3 nyloc nut",
        "ISO 4762 M4x12 flat head, 12.9",
        "ISO 4762 M4x12 socket head, 12.9, on a DIN 125 washer, on a DIN 125 washer",
        "ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut, with M4 nyloc nut",
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad)


def test_r10_exact_fixed_allowlist_and_dimension_guards() -> None:
    """NEON-R10-2, CARBON-R10-1 & OPUS-R10-1: FIXED specs must match a closed exact full-string allowlist (zero
    deny-list regexes), _screw must reject small head_dia yielding negative/invalid head volume, _SORTED_CLAUSE_RE must
    match the screw length, and _structured_mass must validate finite positive dimensions and raise ValueError (not raw
    KeyError) on unknown threads."""
    from cad.lib import build as b
    from cad.lib.fastener_mass import FIXED

    # Every canonical FIXED entry parses to its exact positive mass.
    for canonical, expected_mass in FIXED.items():
        assert unit_mass(canonical) == expected_mass and expected_mass > 0.0

    # All R10 FIXED tail escapes, small-head negative-mass inputs, and mismatched sorted-length clauses must raise.
    for bad in (
        "PEM S-M4-0 self-clinching nut, 2 per side",
        "PEM S-M4-0 self-clinching nut, 2 bags",
        "PEM S-M4-0 self-clinching nut, 2 off",
        "PEM S-M4-0 self-clinching nut, 4 required",
        "PEM S-M4-0 self-clinching nut, 4 places",
        "PEM S-M4-0 self-clinching nut, 4 in total",
        "PEM S-M4-0 self-clinching nut, 2 per hole",
        "PEM S-M4-0 self-clinching nut, stacked two high",
        "PEM S-M4-0 self-clinching nut, qty: two",
        "PEM S-M4-0 self-clinching nut, pack of two",
        "PEM S-M4-0 self-clinching nut, thirteen",
        "PEM S-M4-0 self-clinching nut, twenty",
        "PEM S-M4-0 self-clinching nut, ×2",
        "PEM S-M4-0 self-clinching nut, ×4",
        "PEM S-M4-0 self-clinching nut, 2×",
        "PEM S-M4-0 self-clinching nut, 2*3",
        "PEM S-M4-0 self-clinching nut; M3x8",
        "PEM S-M4-0 self-clinching nut, with M4 helicoil",
        "PEM S-M4-0 self-clinching nut, with M4 keysert",
        "PEM S-M4-0 self-clinching nut, plus 2 flanges",
        "PEM S-M4-0 self-clinching nut, with an M4x10 socket head",
        "PEM S-M4-0 self-clinching nut, with ISO 4762 M4x12 socket head",
        "PEM S-M4-0 self-clinching nut, installed by SendCutSend, 2 per side",
        "M3 x 4 mm brass heat-set insert, 2 per side",
        "M3 x 4 mm brass heat-set insert, 10 mm long",
        "Small-head M4x1 socket head, alloy steel (dk 1.0 mm)",
        "Small-head M8x1 socket head, alloy steel (dk 1.0 mm)",
        "Small-head M8x1 socket head (dk 0.1 mm)",
        "Small-head M4x8 socket head, alloy steel (dk 4.0 mm)",
        "ISO 4762 M4x8 socket head, 12.9, sorted to 20.0 mm or longer",
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad)

    # _structured_mass guards: non-positive / non-finite dimensions and unknown thread tables must raise ValueError.
    for bad_spec in (
        b.FastenerSpec("ISO 4762 M4x-10", length=-10, thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M4x0", length=0, thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M4xnan", length=float("nan"), thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M4xinf", length=float("inf"), thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("dowel neg dia", length=10, kind="dowel", diameter=-4.0),
        b.FastenerSpec("dowel nan dia", length=10, kind="dowel", diameter=float("nan")),
        b.FastenerSpec("small dk", length=8, thread="M4", kind="screw", standard="ISO 4762", head_dia=1.0),
        b.FastenerSpec("nan dk", length=8, thread="M4", kind="screw", standard="ISO 4762", head_dia=float("nan")),
        b.FastenerSpec("M2.5 nyloc", length=10, thread="M2.5", kind="screw", standard="ISO 4762", nut="nyloc"),
        b.FastenerSpec("M2.5 washer", length=10, thread="M2.5", kind="screw", standard="ISO 4762", washers=1),
        b.FastenerSpec("bad spacer", length=4, thread="M99", kind="spacer", material="nylon"),
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad_spec)


def test_r12_structured_invariants_shim_bounds_and_live_fixed_allowlist() -> None:
    """NEON-R11-4, CARBON-R11-3 & OPUS-R11-3:
    1. _structured_mass() rejects nut, washers, and head_dia on non-screw kinds (dowel, spacer), rejects dowel
       diameter on screw/spacer, and restricts DIN 582 eye nuts to ISO 4017 hex heads.
    2. _SHIM_RE / shim parsing rejects inner <= 0, inner >= outer, and thick <= 0.
    3. Every FIXED allowlist entry is actually emitted by assembly.everything() and present in cad/out/fasteners.csv
       (zero dead unreachable keys), and the five pruned bare keys now raise ValueError."""
    import csv
    from pathlib import Path

    from cad.lib import build as b
    from cad.lib.fastener_mass import FIXED

    for bad_struct in (
        b.FastenerSpec("dowel+nut", length=10, kind="dowel", diameter=4.0, thread="M4", nut="nyloc"),
        b.FastenerSpec("dowel+washers", length=10, kind="dowel", diameter=4.0, thread="M4", washers=2),
        b.FastenerSpec("dowel+head_dia", length=10, kind="dowel", diameter=4.0, head_dia=5.5),
        b.FastenerSpec("spacer+nut", length=6, kind="spacer", thread="M3", material="nylon", nut="nylon"),
        b.FastenerSpec("spacer+eye", length=6, kind="spacer", thread="M8", material="nylon", nut="eye"),
        b.FastenerSpec("spacer+washers", length=6, kind="spacer", thread="M3", material="nylon", washers=1),
        b.FastenerSpec("spacer+head_dia", length=6, kind="spacer", thread="M3", material="nylon", head_dia=5.5),
        b.FastenerSpec("spacer+dia", length=6, kind="spacer", thread="M3", material="nylon", diameter=3.0),
        b.FastenerSpec("screw+dia", length=12, kind="screw", standard="ISO 4762", thread="M4", diameter=4.0),
        b.FastenerSpec("socket+eye", length=16, kind="screw", standard="ISO 4762", thread="M8", nut="eye"),
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad_struct)

    for bad_shim in (
        "DIN 988 shim washer 0 x 12 x 1.0",
        "DIN 988 shim washer 0.0 x 12 x 1.0",
        "DIN 988 shim washer 12 x 12 x 1.0",
        "DIN 988 shim washer 14 x 12 x 1.0",
        "DIN 988 shim washer 6 x 12 x 0",
        "DIN 988 shim washer 6 x 12 x 0.0",
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad_shim)

    emitted = {str(f.spec) for f in assembly.everything().fasteners}
    dead_emitted = sorted(set(FIXED) - emitted)
    assert not dead_emitted, f"OPUS-R11-3: unreachable FIXED keys not emitted by CAD: {dead_emitted}"

    csv_path = Path(__file__).resolve().parents[1] / "cad" / "out" / "fasteners.csv"
    with csv_path.open() as handle:
        csv_specs = {row["fastener"] for row in csv.DictReader(handle)}
    dead_csv = sorted(set(FIXED) - csv_specs)
    assert not dead_csv, f"OPUS-R11-3: FIXED keys missing from cad/out/fasteners.csv: {dead_csv}"

    for pruned in (
        "PEM S-M4-0 self-clinching nut",
        "PEM S-M3-1 self-clinching nut",
        "M2.5 brass heat-set insert",
        "M5 brass heat-set insert",
        "Misumi CBM8-20 screw with HNTT8-8 T-nut",
    ):
        assert pruned not in FIXED
        with pytest.raises(ValueError):
            unit_mass(pruned)


def test_r13_mass_parser_and_structured_parity() -> None:
    """CARBON-R12-3: plain-string _parse_spec_mass() and structured _structured_mass() enforce identical invariants:
    DIN 582 eye nuts only on ISO 4017 hex heads, dowels reject stray thread and non-steel material, screws reject
    aluminum material, nylon screws only permit ISO 7045 with no nut or nylon nut, and FLAT_HEAD/BUTTON_HEAD omit
    non-standard M2/M2.5 entries."""
    from cad.lib import build as b
    from cad.lib.fastener_mass import BUTTON_HEAD, FLAT_HEAD

    for bad_thread in ("M2", "M2.5"):
        assert bad_thread not in FLAT_HEAD, f"CARBON-R12-3: non-standard {bad_thread} left in FLAT_HEAD"
        assert bad_thread not in BUTTON_HEAD, f"CARBON-R12-3: non-standard {bad_thread} left in BUTTON_HEAD"

    for bad_str in (
        "ISO 4762 M8x16 socket head, 12.9, with DIN 582 M8 eye nut",
        "ISO 10642 M8x16 flat head, 10.9, with DIN 582 M8 eye nut",
        "ISO 7380 M8x16 button head, 10.9, with DIN 582 M8 eye nut",
        "M3x14 nylon pan head, with M3 nyloc nut",
        "M3x14 nylon pan head, with M3 nut",
        "ISO 10642 M2x8 flat head, 10.9",
        "ISO 7380 M2.5x8 button head, 10.9",
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad_str)

    for bad_struct in (
        b.FastenerSpec("dowel+thread", length=10, kind="dowel", standard="ISO 2338", diameter=4.0, thread="M4"),
        b.FastenerSpec("dowel+nylon", length=10, kind="dowel", standard="ISO 2338", diameter=4.0, material="nylon"),
        b.FastenerSpec("dowel+al", length=10, kind="dowel", standard="ISO 2338", diameter=4.0, material="aluminum"),
        # NEON-R13-5 & CARBON-R13-3: non-ISO-2338 dowels and steel/standardized spacers must raise just like strings.
        b.FastenerSpec("dowel no std", length=10, kind="dowel", diameter=3.0),
        b.FastenerSpec("DIN 7 dowel pin 3 m6 x 10", length=10, kind="dowel", standard="DIN 7", diameter=3.0),
        b.FastenerSpec("ISO 4762 dowel", length=10, kind="dowel", standard="ISO 4762", diameter=3.0),
        b.FastenerSpec("M3 unthreaded steel spacer, 6 mm", length=6, kind="spacer", thread="M3", material="steel"),
        b.FastenerSpec(
            "ISO 4762 M3 unthreaded nylon spacer, 6 mm",
            length=6,
            kind="spacer",
            thread="M3",
            material="nylon",
            standard="ISO 4762",
        ),
        b.FastenerSpec("al screw", length=10, kind="screw", standard="ISO 4762", thread="M4", material="aluminum"),
        b.FastenerSpec("nylon socket", length=10, kind="screw", standard="ISO 4762", thread="M3", material="nylon"),
        b.FastenerSpec(
            "nylon+steel nut", length=10, kind="screw", standard="ISO 7045", thread="M3", material="nylon", nut="nyloc"
        ),
        b.FastenerSpec(
            "nylon+plain nut", length=10, kind="screw", standard="ISO 7045", thread="M3", material="nylon", nut="plain"
        ),
        b.FastenerSpec("M2 flat", length=8, kind="screw", standard="ISO 10642", thread="M2"),
        b.FastenerSpec("M2.5 button", length=8, kind="screw", standard="ISO 7380", thread="M2.5"),
    ):
        with pytest.raises(ValueError, match=r".+"):
            unit_mass(bad_struct)

    # Valid nylon pan head on washer (test_fastener_mass.py:198) and valid ISO 4017 + DIN 582 eye nut still pass.
    assert unit_mass("M3x14 nylon pan head, on a DIN 125 washer") > 0.0
    assert unit_mass("ISO 4017 M8x16 hex head, 8.8, DIN 125 washer under the head, with DIN 582 M8 eye nut") > 0.0


def test_r15_spec_kind_validation_fractional_lengths_stack_tol_and_threadlocker_guards() -> None:
    """NEON-R14-4, CARBON-R14-2 & OPUS-R14-3:
    1. spec_kind() and Fastener.__post_init__ route FastenerSpec through _structured_mass(), rejecting malformed
       typed specs (negative/NaN/fractional screw/dowel lengths, bad dowel standard/material, steel spacers,
       missing thread, socket+eye nut, invalid stack_tol) at construction time.
    2. Fastener.__post_init__ forbids anaerobic threadlocker (!= 'none') on nylon screws, nylon nuts, plain nuts,
       and nyloc nuts (both typed FastenerSpec and plain strings), while allowing DIN 582 eye nuts and Misumi T-nuts."""
    from cad.lib import build as b
    from cad.lib.fastener_mass import spec_kind
    from cad.lib.part import Fastener

    bad_typed_specs = [
        b.FastenerSpec("ISO 4762 M4x-5 socket head, 12.9", length=-5, thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M4xnan socket head, 12.9", length=float("nan"), thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M4x10.5 socket head, 12.9", length=10.5, thread="M4", kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 2338 dowel pin 4 m6 x 10.5", length=10.5, kind="dowel", standard="ISO 2338", diameter=4.0),
        b.FastenerSpec("DIN 7 dowel pin 4 m6 x 10", length=10, kind="dowel", standard="DIN 7", diameter=4.0),
        b.FastenerSpec("ISO 2338 dowel pin 4 m6 x 10", length=10, kind="dowel", standard="ISO 2338", diameter=4.0, material="aluminum"),
        b.FastenerSpec("M4 unthreaded steel spacer, 10 mm", length=10, thread="M4", kind="spacer", material="steel"),
        b.FastenerSpec("ISO 4762 socket head", length=12, kind="screw", standard="ISO 4762"),
        b.FastenerSpec("ISO 4762 M8x16 eye", length=16, thread="M8", kind="screw", standard="ISO 4762", nut="eye"),
        b.FastenerSpec("ISO 4762 M4x12 socket head, 12.9", length=12, thread="M4", kind="screw", standard="ISO 4762", stack_tol=-0.1),
        b.FastenerSpec("ISO 4762 M4x12 socket head, 12.9", length=12, thread="M4", kind="screw", standard="ISO 4762", stack_tol=float("nan")),
        b.FastenerSpec("ISO 4762 M4x12 socket head, 12.9", length=12, thread="M4", kind="screw", standard="ISO 4762", stack_tol=True),
    ]
    for bad in bad_typed_specs:
        with pytest.raises(ValueError):
            unit_mass(bad)
        with pytest.raises(ValueError):
            spec_kind(bad)
        tq = 1.0 if bad.kind == "screw" else "n/a"
        with pytest.raises(ValueError):
            Fastener(bad, 1, "test", torque_nm=tq, threadlocker="none")

    # Fractional spacer length remains legal (matches _SPACER_RE).
    frac_spacer = b.nylon_spacer("M3", 4.5)
    assert spec_kind(frac_spacer) == "spacer" and unit_mass(frac_spacer) == unit_mass(str(frac_spacer))

    # Anaerobic threadlocker forbidden on nylon screws, nylon nuts, plain nuts, and nyloc nuts (typed & plain str).
    no_lock_specs = [
        b.nylon_through_bolt("M3", 6.0),
        b.through_bolt("M3", 6.0, nut="plain"),
        b.through_bolt("M4", 6.0, nut="nyloc"),
        b.FastenerSpec("M3x12 nylon pan head", length=12, thread="M3", kind="screw", standard="ISO 7045", material="nylon"),
        "M3x12 nylon pan head",
        "M3x14 nylon pan head, with M3 nylon nut",
        "ISO 7045 M2x8 pan head, with M2 nut",
        "ISO 7380 M4x12 button head, 10.9, with M4 nyloc nut",
    ]
    for spec in no_lock_specs:
        for tl in ("Loctite 243", "Loctite 222"):
            with pytest.raises(ValueError, match="threadlocker='none'"):
                Fastener(spec, 1, "test", torque_nm="snug", threadlocker=tl)
        assert Fastener(spec, 1, "test", torque_nm="snug", threadlocker="none").threadlocker == "none"

    # DIN 582 eye nut and Misumi HNTT8-8 T-nut remain allowed with Loctite 243.
    eye = Fastener(b.eye_nut_screw("M8", 5.2), 1, "lift", torque_nm=12.0, threadlocker="Loctite 243")
    tnut = Fastener(
        "Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET",
        1,
        "column",
        torque_nm=12.0,
        threadlocker="Loctite 243",
    )
    assert eye.threadlocker == "Loctite 243" and tnut.threadlocker == "Loctite 243"



