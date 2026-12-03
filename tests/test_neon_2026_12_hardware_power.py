"""Neon review 2026-12-02, tk1 power: the pack fuse, the fuses on the pack-fed bus and their holders.

Each test reads the BOM (bom/items.yaml) or docs/build.md the way a builder does, and fails if a fix regresses.
"""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "docs" / "build.md"


def _items() -> dict[str, dict]:
    return {item["key"]: item for item in yaml.safe_load((REPO / "bom" / "items.yaml").read_text())["items"]}


def _section(number: int) -> str:
    text = BUILD.read_text()
    start = text.index(f"\n## {number}. ")
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else None]


def _row(step: str) -> str:
    return next(line for line in _section(8).splitlines() if line.startswith(f"| {step} |"))


COVER = "LFT30060FBC"


def test_the_class_t_block_is_bought_with_its_cover() -> None:
    """C4 (F1): the block sits ahead of the XT90-S key, so its pack-side lug is live at up to 50.4 V with up to 2.2 kA
    behind it whenever a pack is in. At 124bdaf the line said the lugs were bare and the cover not bought."""
    line = _items()["pack-fuse"]
    assert COVER in line["name"], "the pack fuse line buys the block's cover"
    assert "not bought" not in line["notes"]


def test_no_pack_goes_in_before_the_cover_is_on() -> None:
    c7 = _row("C7")
    fitting = c7[c7.index("logs/power/packs.csv") :]
    assert COVER in fitting and fitting.index(COVER) < fitting.index("put the packs in"), "C7 fits the packs first"
    rules = _section(11)
    assert COVER in rules and "before the cover" in rules, "section 11: the packs come out before the cover does"
    assembly = _section(6)
    assert COVER in assembly, "the torso's assembly fits the cover with the block"
    assert re.search(r"packs go in (only )?at C7", assembly), "the tray's assembly does not put the packs in"


PACK_VOLTS = 50.4
PACK_MOHM = (12 * 1.5, 12 * 3.0)
"""Section 11: twelve cells at 1.5 to 3 mohm, plus about 5 mohm of leads."""
LEADS_MOHM = 5.0
TEE_MOHM = 0.5 * 8.28
"""tools/harness.py: the servo converter tee is 2 x 250 mm of 14 AWG, 8.28 mohm/m."""


def _interrupt_amps(text: str) -> float:
    number, kilo = re.search(r"(\d+(?:\.\d+)?) (k?)A DC interrupt", text).groups()
    return float(number) * (1000 if kilo else 1)


def test_the_servo_feed_states_what_its_fuse_breaks() -> None:
    """C5 (F2.1): the BOM line names the fuse's interrupting rating, so the check below can read it."""
    assert _interrupt_amps(_items()["servo-feed"]["name"]) == 1000


@pytest.mark.xfail(
    strict=True,
    reason="owner's decision (Neon review 2026-12-02, C5): the servo feed's 0997005.WXN MINI breaks 1 kA, and a short "
    "past it draws 1.1 to 1.9 kA from the packs; a strict xfail, so choosing a fuse that breaks it fails here until "
    "this marker goes",
)
def test_the_servo_feed_fuse_breaks_the_packs_fault_current() -> None:
    """IEC 60269 and UL 248 define the prospective current with the fuse replaced by a link of negligible impedance."""
    worst = PACK_VOLTS / ((PACK_MOHM[0] + LEADS_MOHM + TEE_MOHM) / 1000)
    assert _interrupt_amps(_items()["servo-feed"]["name"]) >= worst


def test_the_docs_do_not_say_a_holder_only_carries_current() -> None:
    """C5 (F2.2): once the fuse opens, the holder stands off the whole bus across its clips; its voltage rating covers
    that. The 32 V holders stay the owner's decision 6, but no line may give that wrong reason for them."""
    for path in (REPO / "bom" / "items.yaml", BUILD, REPO / "docs" / "bom.md", REPO / "docs" / "harness.md"):
        text = path.read_text()
        for phrase in ("only carries current", "the fuse breaks the arc;", "the fuse carries the voltage rating"):
            assert phrase not in text, f"{path.name}: {phrase!r}"


def test_the_packs_wait_for_the_servo_feed_fuse_decision() -> None:
    """Section 11 counts every fuse on the pack-fed bus against the packs' fault current, and C7 asks for the servo
    feed's before the packs go in."""
    rules = _section(11)
    assert "0997005.WXN" in rules and "KLKD005" in rules
    c7 = _row("C7")
    fitting = c7[c7.index("logs/power/packs.csv") :]
    assert "servo feed" in fitting and fitting.index("servo feed") < fitting.index("put the packs in")


def test_section_7_does_not_say_a_hot_resistor_always_damps_first() -> None:
    """C7 (F3.1): cutoff 1 (software, damps first) and cutoff 2 (hardware, cuts) are the same 100 C +/- 5 C part on one
    resistor, so either opens first; at 124bdaf section 7 said a hot resistor always damped first."""
    wiring = " ".join(_section(7).split())
    assert "or a hot resistor drops the trigger, so the joints damp first" not in wiring
    assert "either can open first" in wiring and "no damping" in wiring


def test_c4_holds_the_peak_of_a_branch_cut_under_load() -> None:
    """C7 (F3.2): a branch cut leaves the actuators on their own capacitors, away from the dump resistor. Reading VBUS
    after the cut misses the transient; a diode and capacitor peak-hold read by the meter keeps it."""
    c4 = _row("C4")
    assert "UF4007" in c4 and "MIN/MAX" in c4 and "under 55 V" in c4
    assert c4.index("UF4007") < c4.index("press the e-stop while it holds")  # re-check tk1-hardware-1 F2
    assert "UF4007" in _items()["bridge-bench"]["name"]


def test_the_fuse_leads_step_down_splices_can_be_built_from_the_bom() -> None:
    """M15 (F6): two butt splices in series need a stub of the middle gauge between them, and 6 and 8 AWG barrels need a
    lug crimper; at 124bdaf no line bought 8 AWG wire and the tools line bought one unnamed crimper."""
    items = _items()
    assert "8 AWG silicone wire" in items["power-wiring"]["name"]
    assert re.search(r"crimper for (8 and 6|6 and 8) AWG", items["tools"]["name"])
    harness = (REPO / "docs" / "harness.md").read_text()
    fuse_lead = next(line for line in harness.splitlines() if line.startswith("| fuse lead: 50 A MAXI holder"))
    assert "8 AWG" in fuse_lead.split("step-down butt splice")[1]


def test_the_xt30s_rating_is_quoted_once_and_c9_takes_the_trunks_heat() -> None:
    """M15 (F7): the board's branch trip is a total over all four branches, so one limb trunk can carry under 40 A on
    legs with nothing opening; the drawing said XT30s carry 20 A each where section 7 says about 15 A."""
    from tools import wiring

    assert "XT30, 20 A each" not in wiring.diagram().render()
    c9 = _row("C9")
    assert "XT60" in c9 and "30 C above the room" in c9


def test_c1_qualifies_the_dump_fuse_near_a_packs_voltage() -> None:
    """M15 (F8): at a pack's 43 to 45 V a stuck dump draws 144 to 150% of 3 A, which a good 0997 fuse may carry for
    minutes; C1 tested only 173%. The board holds a dump down to its clamp plus 2 V, so 47.5 V is the nearest it gets."""
    c1 = _row("C1")
    assert "47.5 V" in c1 and "within 2 minutes" in c1
    recovery = next(line for line in BUILD.read_text().splitlines() if line.startswith("| Cutoff 1: the dump resistor hot"))
    assert "pull the key" in recovery, "only the key or the dump fuse ends a dump that will not stop"


def test_c1_closes_its_gaps() -> None:
    """M15 (F10): the 5 V pigtail is metered before it is tied to anything, every fuse swap is made with the key out and
    the supply trimmed back first, and a timer relay keyed only in whole seconds is not used."""
    c1 = _row("C1")
    assert "4.75 to 5.25 V" in c1 and c1.index("4.75 to 5.25 V") < c1.index("(3) The bench stops")
    assert "every fuse swap here is made with the key out" in c1
    assert "trim back to 48.0 V on the meter before the key comes out" in c1
    assert "raise `stop_cut_timeout`" not in c1 and "whole seconds is not used" in c1


def test_the_cutoffs_are_held_by_metal_ties() -> None:
    """M15 (F11): nylon ties soften well under the resistor's 200 C and tape creeps; a loose cutoff never trips."""
    assert "stainless steel cable ties" in _items()["consumables"]["name"]
    assert "stainless steel cable tie" in _row("C1") and "stainless steel cable ties" in _section(6)


def test_the_grounds_hold_whichever_way_the_hub_and_the_converter_measure() -> None:
    """M15 (F9): the CAN hub's open GND pins rely on the hub's CAN side sharing USB ground and on a non-isolated 24 V to
    12 V converter; neither was asked for or acted on. The receiver's channel 5 ground is a second path between the
    stop chain's 5 V and the PC's ground."""
    assert "non-isolated" in _items()["buck"]["name"]
    wiring = " ".join(_section(7).split())
    assert "If C1 found the hub's CAN side isolated" in wiring
    assert "receiver's ground to the bridge's GND" in _row("C3b")
    assert "channel 5 lead's ground" in _row("C7")
