"""Neon review 2026-12-02, tk1 CAD and mechanical checks (M14 and the CAD minors)."""

import numpy as np
import pytest

from spec.robot import DIMENSIONS


def test_a_held_payload_rides_in_one_hand() -> None:
    """M14 (torque_check): the arm scenarios pose the left arm alone, but the payload was added to both hands, 1 kg
    where 0.5 kg was meant."""
    from tools import torque_check

    bare = torque_check._bodies(False, 0.0)
    held = torque_check._bodies(False, 0.5)
    assert sum(b.mass for b in held.values()) == pytest.approx(sum(b.mass for b in bare.values()) + 0.5)
    assert held["right_hand"].mass == pytest.approx(bare["right_hand"].mass)
    estimate = torque_check._bodies(True, 0.5)
    bare_estimate = torque_check._bodies(True, 0.0)
    assert sum(b.mass for b in estimate.values()) == pytest.approx(sum(b.mass for b in bare_estimate.values()) + 0.5)


def test_the_centre_of_pressure_is_judged_against_the_foot_both_ways() -> None:
    """M14 (torque_check): the fore-aft bounds hardcoded the sole site's 25 mm offset and nothing checked the side
    to side one against the foot's 80 mm width."""
    import mujoco

    from sim.model import build_mjcf
    from tools import torque_check

    model = mujoco.MjModel.from_xml_string(build_mjcf(torque_check._bodies(False, 0.0)))
    centred = np.array([0.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    assert torque_check.cop_problem(model, "left", centred) is None
    outside = centred.copy()
    outside[3] = 100.0 * (DIMENSIONS.foot_width / 2 + 0.01)
    assert "side" in torque_check.cop_problem(model, "left", outside)


def test_walking_carrying_the_payload_is_a_case() -> None:
    """M14 (torque_check): hip roll had 6.5% margin walking empty-handed and no case carried the 0.5 kg."""
    from tools import torque_check

    assert any(s.balance_on and s.payload_kg > 0 and s.duty and s.duty < 1 for s in torque_check.SCENARIOS)
