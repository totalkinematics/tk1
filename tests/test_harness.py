"""The harness cut list (review PWR-08): each joint finds its own actuator, mirrored limbs get the same cable, and
the leg trunks break at the waist so the lower module unplugs."""

from __future__ import annotations

import numpy as np
import pytest

from spec.robot import DIMENSIONS, JOINTS

pytestmark = pytest.mark.cad


@pytest.fixture(scope="module")
def harness():
    from tools import harness

    return harness


@pytest.fixture(scope="module")
def rears(harness):
    return harness.actuator_rears()


def test_every_joint_finds_exactly_one_actuator_on_its_own_side(harness, rears) -> None:
    for joint in JOINTS:
        rear = harness.find(joint, rears)
        assert np.sign(rear[1]) == (1.0 if joint.name.startswith("left_") else -1.0), joint.name


def test_mirrored_joints_get_mirrored_actuator_positions(harness, rears) -> None:
    for joint in JOINTS:
        if not joint.name.startswith("left_"):
            continue
        twin = next(j for j in JOINTS if j.name == "right_" + joint.name.removeprefix("left_"))
        left, right = harness.find(joint, rears), harness.find(twin, rears)
        assert right == pytest.approx(left * np.array([1.0, -1.0, 1.0]), abs=0.5), joint.name


def test_mirrored_limbs_get_equal_lengths_past_the_power_board(harness, rears) -> None:
    """The board sits off centre, so only the segment that leaves it may differ between sides."""
    segments = harness.trunk_segments(rears)

    def lengths(code: str) -> list[int]:
        return [length for limb, name, length, _ in segments if limb == code and not name.startswith("power board")]

    for left, right in (("LL", "RL"), ("LA", "RA")):
        assert lengths(left) == lengths(right), (left, lengths(left), lengths(right))


def test_each_leg_trunk_breaks_at_the_waist_and_no_arm_does(harness, rears) -> None:
    segments = harness.trunk_segments(rears)
    for code in ("LL", "RL", "LA", "RA"):
        first = next(s for s in segments if s[0] == code)
        if code in ("LL", "RL"):
            assert first[1] == f"power board and CAN hub to the {code} waist disconnect"
            assert first[3] == harness.WAIST_PLUG
            assert harness.WAIST_DISCONNECT[code][2] == pytest.approx(DIMENSIONS.waist * 1000.0)
        else:
            assert first[1].endswith("1 tap"), first


def test_docs_harness_md_is_generated_from_the_current_code(harness) -> None:
    assert harness.OUT.read_text() == harness.render(), "rerun: uv run python -m tools.harness"
