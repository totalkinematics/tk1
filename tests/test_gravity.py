"""Arm gravity feed-forward with a held payload (review AR2-6)."""

from __future__ import annotations

import math

import pytest

from lowlevel.gravity import ArmGravity, G
from spec.robot import DIMENSIONS


@pytest.fixture(scope="module")
def gravity() -> ArmGravity:
    return ArmGravity()


def test_a_payload_at_the_grip_adds_its_weight_times_the_forearms_reach(gravity) -> None:
    """Upper arm hanging, forearm level: the grip is elbow_to_grip ahead of both the elbow and the shoulder, so 0.5 kg
    adds 0.5 x 9.81 x 0.265 = 1.30 N.m at each, the report's figure. The other arm does not feel it."""
    pose = {"left_elbow": -math.pi / 2}
    bare = gravity.torques(pose)
    loaded = gravity.torques(pose, payload={"left": 0.5})
    for name in ("left_elbow", "left_shoulder_pitch"):
        assert abs(loaded[name] - bare[name]) == pytest.approx(0.5 * G * DIMENSIONS.elbow_to_grip, rel=0.01)
    for name in bare:
        if name.startswith("right_"):
            assert loaded[name] == pytest.approx(bare[name])


def test_an_empty_or_zero_payload_changes_nothing(gravity) -> None:
    pose = {"left_shoulder_pitch": -0.5, "left_elbow": -1.0}
    assert gravity.torques(pose, payload={"left": 0.0, "right": 0.0}) == gravity.torques(pose)


def test_weigh_recovers_a_payload_from_the_torques_it_causes(gravity) -> None:
    pose = {"left_shoulder_pitch": -0.6, "left_shoulder_roll": 0.2, "left_elbow": -1.2, "left_wrist_roll": 0.4}
    assert gravity.weigh("left", pose, gravity.torques(pose, payload={"left": 0.3})) == pytest.approx(0.3, abs=1e-6)
    assert gravity.weigh("left", pose, gravity.torques(pose)) == pytest.approx(0.0, abs=1e-6)
    right = {"right_shoulder_pitch": -0.6, "right_elbow": -1.2}
    assert gravity.weigh("right", right, gravity.torques(right, payload={"right": 0.5})) == pytest.approx(0.5, abs=1e-6)


@pytest.fixture
def daemon():
    from lowlevel.daemon import Daemon
    from sim.world import SimRobot
    from spec.robot import STAND

    d = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    d.start(threaded=False)
    yield d
    d.stop()


def test_set_payload_is_clamped_reported_and_survives_a_stop(daemon) -> None:
    from lowlevel.gravity import MAX_PAYLOAD_KG

    assert daemon.call("set_payload", {"side": "middle", "kg": 0.2})["ok"] is False
    assert daemon.call("set_payload", {"side": "left"})["ok"] is False, "no weighing while not standing"
    assert daemon.call("set_payload", {"side": "left", "kg": 2.0})["applied"] == MAX_PAYLOAD_KG
    assert daemon.call("set_payload", {"side": "right", "kg": -1.0})["applied"] == 0.0
    assert daemon.call("status", {})["payload"] == {"left": MAX_PAYLOAD_KG}
    daemon.call("stop", {})
    assert daemon.call("status", {})["payload"] == {"left": MAX_PAYLOAD_KG}, "the frozen gripper still holds it"
    with pytest.raises(ValueError, match="not a finite number"):
        daemon.call("set_payload", {"side": "left", "kg": math.nan})
    assert daemon.call("set_payload", {"side": "left", "kg": 0.0})["ok"]
    assert daemon.call("status", {})["payload"] == {}


@pytest.mark.slow
def test_an_empty_standing_arm_weighs_next_to_nothing(daemon) -> None:
    assert daemon.call("stand", {})["ok"]
    daemon.step(750)
    weighed = daemon.call("set_payload", {"side": "left"})
    assert weighed["ok"] and abs(weighed["measured"]) < 0.05, weighed
