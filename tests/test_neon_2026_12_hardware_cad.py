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


def test_the_waist_gap_holds_at_the_long_end_of_the_tolerances() -> None:
    """M14 (waist): 1.0 mm nominal from the tab screw tips to L01's flange shrinks to about 0.43 mm with a long M4x10
    and thin sheets, under WAIST_GAP. The check now takes the worst tip and the flange sits lower to keep the gap."""
    from cad import check, leg, waist
    from cad.lib import build as b

    screw = waist.tab_screw(waist.TAB, leg.PLATE)
    assert leg.WAIST_TIP_SPREAD >= b.length_tolerance(screw.length) + 0.25
    assert leg.UNDER_WAIST_TIPS - leg.WAIST_TIP_SPREAD >= check.WAIST_GAP


def test_the_waist_sweep_takes_hip_roll_and_pitch_with_the_yaw() -> None:
    """M14 (waist): the sweep turned hip yaw alone, so a link below L01 that a rolled or pitched hip lifts toward P02
    was never looked at."""
    from cad import check

    poses = check.waist_poses("left_hip_yaw", 5)
    assert any(p.get("left_hip_roll", 0.0) != 0.0 and p.get("left_hip_pitch", 0.0) != 0.0 for p in poses)
    assert sum(1 for p in poses if set(p) == {"left_hip_yaw"}) == 5


def test_both_l01_gussets_sit_flush_with_its_web() -> None:
    """M14 (waist): the +y gusset started at 25.0, a holdover from a 5 mm PLATE, and stood 0.936 mm in from the web."""
    from cad import leg

    low, high = leg.GUSSET_Y
    assert low == -leg.L01_WEB_HALF and high + leg.PLATE == pytest.approx(leg.L01_WEB_HALF)


def _step_thread_depth(actuator) -> float:
    """The output thread's depth in the vendor's STEP, measured as tests/test_actuator_interfaces.py measures it."""
    from cad.lib import build as b
    from cad.lib import vendor

    bolts = actuator.geometry.output_bolts
    holes = vendor.holes_on_circle(actuator.geometry.step, bolts.pcd, b.SCREWS[bolts.thread].tap_drill / 2.0)
    return actuator.geometry.output_height - min(h.z0 for h in holes)


def test_l01s_hip_yaw_screws_do_not_bottom_in_the_rs02_steps_thread() -> None:
    """M14 (waist): lowering L01's flange 0.5 mm lengthened the computed hip yaw screw from M4x10 to M4x12, which reaches
    6.08 mm into a thread the STEP gives as 6.0 deep (the drawing says 7.0). C3 reads one RS02's depth, so L01 is sized
    to the shallower, where one screw is legal at both."""
    from cad import leg
    from cad.lib import build as b
    from spec.actuators import RS02

    screw = next(
        f.spec
        for f in leg.hip_yaw_link().fasteners
        if f.use == "L01 to hip yaw output" and f.spec.startswith("ISO 4762")
    )
    length = int(screw.split()[2].split("x")[1])
    stack = leg.YAW_MOUNT_Z - RS02.geometry.output_height - leg.FLANGE_Z - leg.YAW_BORE
    assert length + b.length_tolerance(length) - stack <= _step_thread_depth(RS02) - b.MIN_BOTTOM_GAP, screw
    assert length - stack >= b.thread_diameter("M4") - 1e-6, screw


def test_the_spec_carries_the_steps_shallower_output_threads() -> None:
    """M14 (waist): L01 is sized to the STEP's RS02 thread, so the spec carries that depth, and carries it right."""
    from spec.actuators import ACTUATORS

    for actuator in ACTUATORS.values():
        bolts = actuator.geometry.output_bolts
        measured = _step_thread_depth(actuator) if actuator.model != "EL05" else None
        if bolts.step_depth is not None:
            assert bolts.step_depth == pytest.approx(measured, abs=0.05), actuator.model
        elif measured is not None:
            assert bolts.depth <= measured + 0.05, f"{actuator.model}: STEP {measured:.2f} mm, no step_depth"
