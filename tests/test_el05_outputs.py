"""The EL05's output thread is 3.0 mm deep (struct S-6): its screws engage as far as they may, and the torque matches.

No longer screw helps, since 2.4 mm is the most any screw may engage there (0.6 mm short of the bottom). So the
parts are sized so a stock length reaches exactly that far, and the stated torque is set by what 2.4 mm of thread holds.
"""

from __future__ import annotations

import math
import re

import pytest

from cad import arm, assembly, export
from cad.lib import build as b
from spec.actuators import EL05

pytestmark = pytest.mark.cad

BOLTS = EL05.geometry.output_bolts
NUT_FACTOR = 0.2
"""K for a lubricated (Loctite 243) steel screw."""
THREAD_SHEAR_MPA = 186.0
"""Shear strength of the internal thread, taken as 6061-T6's: RobStride does not publish the output's material."""


def _stacks() -> dict[str, float]:
    return {
        "A03 to arm yaw output": arm.UPPER_ARM_TOP + arm.ROTOR_STEP,
        "A07 to wrist roll output": arm.GRIPPER_ADAPTER - arm.GRIPPER_BORE,
    }


@pytest.mark.parametrize("use", sorted(_stacks()))
def test_el05_output_screws_engage_the_whole_usable_thread(use: str) -> None:
    spec = next(f.spec for f in assembly.robot().fasteners if f.use == use)
    length = int(re.search(rf"{BOLTS.thread}x(\d+)", spec).group(1))
    engagement = length - _stacks()[use]
    assert engagement == pytest.approx(BOLTS.depth - b.BOTTOM_CLEARANCE, abs=1e-6), (
        f"{use}: {spec} engages {engagement:.2f} mm of the EL05's {BOLTS.depth} mm thread; size the part to "
        f"b.full_engagement_grips"
    )


def test_el05_output_torque_stays_under_half_the_thread_strip_load() -> None:
    d = b.thread_diameter(BOLTS.thread)
    engagement = BOLTS.depth - b.BOTTOM_CLEARANCE
    preload = b.EL05_OUTPUT_TORQUE / (NUT_FACTOR * d / 1000.0)
    strip = 0.6 * math.pi * d * engagement * THREAD_SHEAR_MPA
    assert preload <= 0.5 * strip, f"{b.EL05_OUTPUT_TORQUE} N.m preloads {preload:.0f} N against a {strip:.0f} N strip load"


def test_build_md_states_the_el05_output_torque() -> None:
    text = " ".join((export.REPO / "docs" / "build.md").read_text().split())
    stated = re.search(r"EL05 output ([\d.]+) N·m", text)
    assert stated, "docs/build.md section 4 must give the EL05 output torque"
    assert float(stated.group(1)) == pytest.approx(b.EL05_OUTPUT_TORQUE), (
        f"docs/build.md says {stated.group(1)} N·m into an EL05 output, cad.lib.build.EL05_OUTPUT_TORQUE is "
        f"{b.EL05_OUTPUT_TORQUE}"
    )
