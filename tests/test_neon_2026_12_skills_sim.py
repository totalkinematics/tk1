"""Neon review 2026-12-02, M13: the simulated robot, the policy trainer and KineBench's scoring."""

from __future__ import annotations

import base64
import dataclasses

import pytest

from lowlevel import robstride as rs
from sim.actuator import AMBIENT_C, SimActuator
from sim.world import SimRobot
from spec.robot import HOST_CAN_ID, STAND

# --- SimRobot.reset and render (M13-1) ----------------------------------------------------------------------------


def test_reset_starts_the_clock_and_every_actuator_afresh() -> None:
    """reset() set the clock back to 0 and left the IMU's last sample time at the old clock, so read_imu() answered
    None until simulated time passed it again, and every actuator kept its mode, setpoint, watchdog, faults and heat."""
    sim = SimRobot(body=STAND)
    try:
        for _ in range(10):
            sim.step()
        assert sim.read_imu() is not None
        node = sim.actuators["left_elbow"]
        node.mode = rs.Mode.RUN
        node.command = rs.Command(0.3, 5.0, 0.2, 0.0, 0.0)
        node.can_timeout = 0.1
        node.faults.add("overtemperature")
        node.temperature = 99.0
        node.applied_torque = 3.0
        node.zero_offset = 0.4
        node.strength = 0.85  # a test's model of a weaker part is kept
        sim.power_latched = True
        sim.reset()
        sample = sim.read_imu()
        assert sample is not None and sample.time == 0.0, "the IMU reads at once after a reset"
        fresh = SimActuator(node.motor_id, node.actuator, HOST_CAN_ID, strength=0.85)
        fresh.position, fresh.velocity = node.position, node.velocity
        assert dataclasses.asdict(node) == dataclasses.asdict(fresh)
        assert node.mode == rs.Mode.RESET and not node.faults and node.temperature == AMBIENT_C
        assert not sim.power_latched, "the board starts again with motor power allowed"
    finally:
        sim.close()


def test_a_realtime_reset_does_not_count_the_time_before_it_as_lag() -> None:
    sim = SimRobot(body=STAND, realtime=True)
    try:
        sim._wall_start -= 1.0  # the wall clock a second past simulated time, as after a slow start
        sim.reset()
        sim.sleep_until(0.02)
        assert sim.resyncs == 0
    finally:
        sim.close()


@pytest.mark.parametrize(("name", "width", "height", "channels", "size"), [
    ("depth", 320, 240, 1, 4),
    ("eye_left", 160, 120, 3, 1),
    ("eye_left", 640, 480, 3, 1),
])
def test_a_frame_is_the_size_it_says(name: str, width: int, height: int, channels: int, size: int) -> None:
    """render() drew every frame at 640 x 480 and labelled it with the size asked for, so a reader that reshapes by
    the label failed on any other size."""
    sim = SimRobot(body=STAND)
    try:
        frame = sim.render(name, width=width, height=height)
        again = sim.render(name)  # and the default size after another one
    finally:
        sim.close()
    assert (frame["width"], frame["height"]) == (width, height)
    assert len(base64.b64decode(frame["data"])) == width * height * channels * size
    assert (again["width"], again["height"]) == (640, 480)
    assert len(base64.b64decode(again["data"])) == 640 * 480 * channels * size


def test_a_frame_larger_than_the_models_buffer_is_refused() -> None:
    sim = SimRobot(body=STAND)
    try:
        with pytest.raises(ValueError, match="framebuffer"):
            sim.render("eye_left", width=1280, height=960)
        assert sim.render("eye_left", width=320, height=240)["width"] == 320, "the render thread lives on"
    finally:
        sim.close()
