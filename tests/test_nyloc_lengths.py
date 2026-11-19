"""No nylon-insert nut sits on a typed-in screw length (SR2-5, SR2-4).

A typed length does not follow the sheets it clamps: when T01 went to 0.125 in, 28 torso screws would have ended
inside their nuts with no test failing. Every screw that runs through a nyloc nut comes from b.through_bolt.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from cad import torso
from cad.lib import build as b

CAD = Path(__file__).resolve().parents[1] / "cad"
TYPED = re.compile(r"\bM\d+(?:\.\d+)?x\d+\b")


def _string_constants(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_no_nyloc_fastener_has_a_typed_length() -> None:
    found = []
    for path in sorted(CAD.rglob("*.py")):
        for line, text in _string_constants(path):
            if "nyloc" in text and TYPED.search(text):
                found.append(f"{path.relative_to(CAD.parent)}:{line}: {text}")
    assert not found, "build these from b.through_bolt with their real grip:\n" + "\n".join(found)


@pytest.mark.parametrize(
    ("use", "thread", "grip"),
    [
        ("T02 to T01 top flange", "M4", torso.TOP_SHEET + torso.SHEET),
        ("three trays to T01", "M4", torso.SHEET + torso.TRAY_SHEET),
        ("T06 to T01 rear flange", "M3", torso.BACK_PANEL + torso.SHEET),
    ],
)
def test_torso_nyloc_screws_stand_out_past_their_nuts(use: str, thread: str, grip: float) -> None:
    spec = next(f.spec for f in torso.build().fasteners if f.use == use)
    length = int(re.search(rf"{thread}x(\d+)", spec).group(1))
    beyond = length - grip - b.NYLOC_HEIGHT[thread]
    assert beyond >= b.NUT_RUN_OUT * b.PITCH[thread] - 1e-6, f"{use}: {spec} stands {beyond:.2f} mm past its nut"
