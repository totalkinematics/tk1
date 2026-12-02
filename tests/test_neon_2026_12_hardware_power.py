"""Neon review 2026-12-02, tk1 power: the pack fuse, the fuses on the pack-fed bus and their holders.

Each test reads the BOM (bom/items.yaml) or docs/build.md the way a builder does, and fails if a fix regresses.
"""

import re
from pathlib import Path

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
