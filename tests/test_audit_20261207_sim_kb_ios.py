"""Regression tests for 2026-12-07 audit slice tk1-sim-kinebench-ios."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from lowlevel import robstride as rs
from sim.actuator import SimActuator
from sim.model import Prop
from sim.world import RenderThread, SimRobot
from spec.actuators import RS00
from spec.robot import HOST_CAN_ID, LEGS, STAND

# --- tk1-sim-kinebench-ios-2: SimActuator torque_limit & MuJoCo actuator_force parity -----------------------------


def test_sim_actuator_supports_limit_torque_param_and_clamps_output() -> None:
    """tk1-sim-kinebench-ios-2: SimActuator must support Param.LIMIT_TORQUE (0x700B) in WRITE_PARAM/READ_PARAM and
    clamp output_torque() to min(peak_torque, torque_limit), resetting it on restart()."""
    node = SimActuator(34, RS00, HOST_CAN_ID)
    assert node.torque_limit == pytest.approx(RS00.peak_torque)

    # Write LIMIT_TORQUE = 5.0 N·m and read it back
    write = rs.write_param(HOST_CAN_ID, node.motor_id, rs.Param.LIMIT_TORQUE, 5.0)
    assert node.handle(write)
    read = rs.read_param(HOST_CAN_ID, node.motor_id, rs.Param.LIMIT_TORQUE)
    reply = node.handle(read)
    assert len(reply) == 1
    _, param, value = rs.parse_param(reply[0])
    assert param == rs.Param.LIMIT_TORQUE
    assert value == pytest.approx(5.0, abs=1e-5)

    # Enable and command torque > 5.0 N·m; output must clamp at 5.0 N·m
    node.handle(rs.enable(HOST_CAN_ID, node.motor_id))
    node.command = rs.Command(position=1.0, velocity=0.0, kp=20.0, kd=1.0, torque=0.0)
    applied = node.output_torque(0.01)
    assert applied == pytest.approx(5.0)
    assert node.applied_torque == pytest.approx(5.0)

    # Unsaved RAM parameter resets to peak_torque on restart()
    node.restart()
    assert node.torque_limit == pytest.approx(RS00.peak_torque)


def test_arm_applied_torque_matches_mujoco_actuator_force() -> None:
    """tk1-sim-kinebench-ios-2: SimActuator.applied_torque, SimRobot.joint_torque(), and MuJoCo data.actuator_force
    must agree on arm joints even when PD damping pushes torque past ARM_TORQUE_LIMIT."""
    sim = SimRobot(body=STAND)
    try:
        joint = next(j for j in STAND.joints if j.name == "left_elbow")
        node = sim.actuators[joint.name]
        node.mode = rs.Mode.RUN
        # Command a large position error so drive PD output exceeds ARM_TORQUE_LIMIT (5 N·m) up toward peak (14 N·m)
        node.command = rs.Command(position=0.5, velocity=0.0, kp=20.0, kd=1.0, torque=2.0)
        sim.step()
        ctrl_id = sim._ctrl[joint.name]
        applied = joint.sign * node.applied_torque
        force = float(sim.data.actuator_force[ctrl_id])
        assert abs(applied) > joint.torque_limit + 1.0, "test probe must exceed ARM_TORQUE_LIMIT to catch silent clamp"
        assert force == pytest.approx(applied, abs=1e-6)
        assert sim.joint_torque(joint.name) == pytest.approx(force, abs=1e-6)
    finally:
        sim.close()


# --- tk1-sim-kinebench-ios-5: RenderThread shutdown deadlock & SimRobot.render() race ----------------------------


def test_render_thread_call_after_stop_raises_instead_of_hanging() -> None:
    """tk1-sim-kinebench-ios-5: RenderThread.call() after stop() must fail immediately with RuntimeError."""
    sim = SimRobot(body=STAND)
    rt = RenderThread(sim.model)
    try:
        rt.stop()
        done = threading.Event()
        caught: list[BaseException] = []

        def invoke() -> None:
            try:
                rt.call(lambda _r: 1)
            except BaseException as exc:
                caught.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=invoke, daemon=True)
        worker.start()
        assert done.wait(timeout=1.0), "RenderThread.call() hung after stop()"
        assert len(caught) == 1 and isinstance(caught[0], RuntimeError)
    finally:
        sim.close()


def test_sim_robot_render_after_close_raises_and_concurrent_first_render_is_serialized(monkeypatch) -> None:
    """tk1-sim-kinebench-ios-5: concurrent first render() calls must construct only one RenderThread, and render()
    after close() must raise RuntimeError rather than spawning a leaked thread."""
    created: list[RenderThread] = []
    real_init = RenderThread.__init__

    def tracked_init(self, model):
        time.sleep(0.05)  # widen race window between concurrent first callers
        real_init(self, model)
        created.append(self)

    monkeypatch.setattr(RenderThread, "__init__", tracked_init)

    sim = SimRobot(body=STAND)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(sim.render, "eye_left", 160, 120)
            f2 = pool.submit(sim.render, "eye_left", 160, 120)
            assert f1.result()["width"] == 160
            assert f2.result()["width"] == 160
        assert len(created) == 1, f"concurrent render() leaked {len(created) - 1} RenderThread(s)"
    finally:
        sim.close()

    with pytest.raises(RuntimeError, match="closed"):
        sim.render("eye_left", 160, 120)
    assert len(created) == 1, "render() after close() must not spawn a new RenderThread"


# --- CROSS-05: SimRobot.reset() shifts robot root joint instead of raw qpos[2] -----------------------------------


def test_sim_robot_reset_with_loose_prop_shifts_root_not_prop() -> None:
    """CROSS-05: loose props appear before the robot freejoint in MJCF; reset() must shift joint('root') rather than
    qpos[2], so props are not driven into the table/floor and robot soles land at +0.002 m."""
    table = Prop("table", "box", (0.2, 0.35, 0.275), (0.5, 0.0, 0.275), 20.0, fixed=True)
    bottle_z = 0.55 + 0.05
    bottle = Prop("bottle", "cylinder", (0.02, 0.05), (0.4, 0.0, bottle_z), 0.15, fixed=False)
    sim = SimRobot(body=LEGS, props=(table, bottle))
    try:
        assert int(sim.model.joint("root").qposadr[0]) > 0, "loose prop must precede root joint"
        assert sim.prop_position("bottle")[2] == pytest.approx(bottle_z, abs=1e-6)
        soles = [float(sim.data.site(f"{side}_sole").xpos[2]) for side in ("left", "right")]
        assert min(soles) == pytest.approx(0.002, abs=1e-4)

        # Also check explicit base_height argument updates root joint, not prop
        sim.reset(base_height=0.60)
        assert sim.prop_position("bottle")[2] == pytest.approx(bottle_z, abs=1e-6)
        assert sim.base_height() == pytest.approx(0.60, abs=1e-6)
    finally:
        sim.close()
