"""Regression tests for 2026-12-07 audit slice tk1-sim-kinebench-ios."""

from __future__ import annotations

import contextlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from lowlevel import robstride as rs
from lowlevel.gravity import ArmGravity
from lowlevel.policy import DEFAULT_POLICY
from sim import model as sim_model
from sim.actuator import SimActuator
from sim.model import Prop
from sim.train.env import Ranges, WalkEnv
from sim.world import RenderThread, SimRobot
from skills.robot import carry_pose
from spec.actuators import RS00
from spec.robot import DIMENSIONS, GRIP, HOST_CAN_ID, LEG_JOINTS, LEGS, STAND
from tools import walk_eval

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


# --- tk1-sim-kinebench-ios-6: Payload placement at GRIP, inertia update, and mj_setConst -------------------------


def test_set_hand_payload_places_mass_at_grip_matches_arm_gravity_and_updates_mj_setconst() -> None:
    """tk1-sim-kinebench-ios-6: placing 0.5 kg on a hand must shift COM toward GRIP, update inertia, call mj_setConst,
    match ArmGravity feed-forward torques, and restore cleanly when emptied."""
    sim = SimRobot(body=STAND)
    try:
        hand_id = sim.model.body("left_hand").id
        bare_mass = float(sim.model.body_mass[hand_id])
        bare_ipos = sim.model.body_ipos[hand_id].copy()
        bare_inertia = sim.model.body_inertia[hand_id].copy()
        bare_subtree = float(sim.model.body_subtreemass[0])
        sim.data.qpos[sim._qpos["left_elbow"]] = -1.1
        sim.data.time = 3.5

        sim_model.set_hand_payload(sim.model, sim.data, "left", 0.5)
        assert float(sim.data.qpos[sim._qpos["left_elbow"]]) == pytest.approx(-1.1, abs=1e-9), (
            "set_hand_payload must not wipe live MjData qpos via mj_setConst"
        )
        assert float(sim.data.time) == pytest.approx(3.5, abs=1e-9)
        assert sim.model.body_mass[hand_id] == pytest.approx(bare_mass + 0.5, abs=1e-6)
        expected_com = (bare_ipos * bare_mass + np.array(GRIP) * 0.5) / (bare_mass + 0.5)
        assert sim.model.body_ipos[hand_id] == pytest.approx(expected_com, abs=1e-6)
        assert not np.allclose(sim.model.body_inertia[hand_id], bare_inertia)
        assert float(sim.model.body_subtreemass[0]) == pytest.approx(bare_subtree + 0.5, abs=1e-5)

        # Verify static gravity torque in carry_pose("left") matches ArmGravity feed-forward
        pose = carry_pose("left")
        for name, angle in pose.items():
            sim.data.qpos[sim._qpos[name]] = angle
        sim.data.qvel[:] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        expected = ArmGravity().torques(pose, payload={"left": 0.5})
        for joint_name in ("left_shoulder_pitch", "left_shoulder_roll", "left_elbow"):
            dof = sim._dof[joint_name]
            assert float(sim.data.qfrc_bias[dof]) == pytest.approx(expected[joint_name], abs=1e-3), joint_name

        # Clearing payload restores bare hand inertial properties and subtree mass
        sim_model.set_hand_payload(sim.model, sim.data, "left", 0.0)
        assert sim.model.body_mass[hand_id] == pytest.approx(bare_mass, abs=1e-6)
        assert sim.model.body_ipos[hand_id] == pytest.approx(bare_ipos, abs=1e-6)
        assert float(sim.model.body_subtreemass[0]) == pytest.approx(bare_subtree, abs=1e-5)
    finally:
        sim.close()


def test_walk_eval_hold_and_walk_env_randomized_use_grip_payload_and_mj_setconst() -> None:
    """tk1-sim-kinebench-ios-6: walk_eval.hold() and WalkEnv._randomized() must shift COM to GRIP and call mj_setConst."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        model = loop.hardware.model
        hand_id = model.body("left_hand").id
        bare_ipos = model.body_ipos[hand_id].copy()
        bare_subtree = float(model.body_subtreemass[0])
        walk_eval.hold(loop, "left", 0.5)
        assert not np.allclose(model.body_ipos[hand_id], bare_ipos), "hold() must shift hand COM toward GRIP"
        assert float(model.body_subtreemass[0]) == pytest.approx(bare_subtree + 0.5, abs=1e-5)
        walk_eval.hold(loop, "")
        assert model.body_ipos[hand_id] == pytest.approx(bare_ipos, abs=1e-6)
        assert float(model.body_subtreemass[0]) == pytest.approx(bare_subtree, abs=1e-5)
    finally:
        loop.hardware.close()

    env = WalkEnv(4, 1, seed=1, variants=2, ranges=Ranges(payload=(0.5, 0.5)))
    try:
        for index, (hanging, carrying) in enumerate(env._variants):
            side = "left" if index % 2 == 0 else "right"
            hand_id = hanging.body(f"{side}_hand").id
            assert float(hanging.body_subtreemass[0]) == pytest.approx(float(np.sum(hanging.body_mass)), abs=1e-4)
            assert float(carrying.body_subtreemass[0]) == pytest.approx(float(np.sum(carrying.body_mass)), abs=1e-4)
            assert not np.allclose(carrying.body_ipos[hand_id], hanging.body_ipos[hand_id])
    finally:
        env.close()


# --- tk1-sim-kinebench-ios-12 & CROSS-16: walk_eval drift, right legs, Torques cleanup, stress refusal, peak -----


def test_walk_eval_report_shows_right_legs_and_main_prints_drift(monkeypatch) -> None:
    """tk1-sim-kinebench-ios-12 & CROSS-16: report() shows all 12 leg joints, main() prints trained_model_drift()."""
    quick = walk_eval.Result(
        True, "", (), {j.name: 1.0 for j in LEG_JOINTS}, {j.name: 2.0 for j in LEG_JOINTS}
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        walk_eval.report(quick)
    text = buf.getvalue()
    for joint in LEG_JOINTS:
        assert joint.name in text, f"missing {joint.name} from walk_eval.report()"

    monkeypatch.setattr(walk_eval, "run", lambda *a, **k: quick)
    monkeypatch.setattr(walk_eval, "starts", lambda *a, **k: [])
    monkeypatch.setattr(walk_eval, "carry", lambda *a, **k: ([], "ok"))
    monkeypatch.setattr(walk_eval, "gait_clashes", lambda poses: [])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = walk_eval.main([])
    assert code == 0
    assert "drift" in out.getvalue().lower() and "noslip_iterations" in out.getvalue()


def test_walk_eval_torques_restores_sim_step_and_endurance_tracks_mid_phase_peak() -> None:
    """tk1-sim-kinebench-ios-12: Torques restores sim.step on exit and endurance() tracks per-tick peak overload."""
    loop = walk_eval.standing(DEFAULT_POLICY)
    try:
        original_step = loop.hardware.step
        with walk_eval.Torques(loop, LEG_JOINTS):
            assert loop.hardware.step != original_step
        assert loop.hardware.step == original_step

        # Repeated endurance calls must not leak nested sim.step wrappers
        walk_eval.endurance("first", loop, [((0.0, 0.0, 0.0), 0.2)])
        assert loop.hardware.step == original_step

        # Inject a mid-phase overload spike that cools before the phase ends
        loop.robot.supervisor.overload["left_ankle_pitch"] = 0.4
        res = walk_eval.endurance("cool", loop, [((0.0, 0.0, 0.0), 2.0)])
        assert res.peak >= 0.399, f"peak {res.peak} missed starting/mid-phase spike before cooling"
    finally:
        loop.hardware.close()


def test_walk_eval_stress_fails_when_walk_is_refused(monkeypatch) -> None:
    """tk1-sim-kinebench-ios-12: stress() must fail if loop.walk() refuses instead of standing still and returning ok."""
    monkeypatch.setattr(walk_eval.ControlLoop, "walk", lambda self: "test refusal")
    ok, detail = walk_eval.stress(DEFAULT_POLICY, walk_eval.Stress("refused"), seconds=1.0)
    assert not ok and "refused" in detail.lower(), (ok, detail)


# --- CROSS-12, TK1-SPEC-CAD-18, tk1-sim-kinebench-ios-14 (sim/train/.gitignore) ----------------------------------


def test_gripper_forcerange_matches_50_percent_limit_and_imu_site_matches_t07() -> None:
    """CROSS-12 & TK1-SPEC-CAD-18: simulated grippers use 50% STS3215 limit (1.5 N·m) and IMU site sits at T07 centre."""
    from pathlib import Path
    from xml.etree import ElementTree as ET

    from lowlevel.feetech import GRIPPER_MAX_TORQUE

    xml = sim_model.build_mjcf(sim_model.load_inertials(), LEGS)
    root = ET.fromstring(xml)
    expected_grip = 3.0 * GRIPPER_MAX_TORQUE / 1000.0
    for side in ("left", "right"):
        elem = root.find(f".//actuator/position[@name='{side}_gripper']")
        assert elem is not None
        lo, hi = (float(v) for v in elem.attrib["forcerange"].split())
        assert lo == pytest.approx(-expected_grip) and hi == pytest.approx(expected_grip)

    imu = root.find(".//site[@name='imu']")
    assert imu is not None
    imu_pos = tuple(float(v) for v in imu.attrib["pos"].split())
    assert imu_pos == pytest.approx((-0.012, -0.100, 0.143832), abs=1e-4)

    # Committed assets/tk1.xml stays in sync with build_mjcf()
    assert sim_model.MODEL_XML.read_text() == xml

    # .gitignore covers XcodeGen outputs and .claude/
    ignored = {line.strip() for line in (Path(sim_model.REPO) / ".gitignore").read_text().splitlines()}
    assert {"ios/*.xcodeproj/", "ios/TK1Face/Info.plist", ".claude/"} <= ignored


def test_sim_hygiene_hashable_geom_sole_x_bus_voltage_and_train_script() -> None:
    """tk1-sim-kinebench-ios-14: Geom loaded from JSON is hashable, sole X comes from DIMENSIONS, SimRobot syncs
    battery_volts to SimActuator.bus_voltage, and train.py uses bounded deque and DT."""
    import inspect
    from pathlib import Path
    from xml.etree import ElementTree as ET

    from sim.estimate import estimated_bodies

    bodies = sim_model.load_inertials()
    for body in bodies.values():
        for geom in body.geoms:
            assert isinstance(hash(geom), int)

    expected_sole_x = (DIMENSIONS.foot_toe - DIMENSIONS.foot_heel) / 2
    root = ET.fromstring(sim_model.build_mjcf(bodies, LEGS))
    for side in ("left", "right"):
        site = root.find(f".//site[@name='{side}_sole']")
        assert site is not None
        sx = float(site.attrib["pos"].split()[0])
        assert sx == pytest.approx(expected_sole_x, abs=1e-6)
    assert estimated_bodies()["left_foot"].com[0] == pytest.approx(expected_sole_x, abs=1e-6)

    sim = SimRobot(body=STAND)
    try:
        sim.battery_volts = 44.5
        sim.step()
        node = sim.actuators["left_elbow"]
        assert node.bus_voltage == pytest.approx(44.5)
        reply = node.handle(rs.read_param(HOST_CAN_ID, node.motor_id, rs.Param.VBUS))
        _, param, value = rs.parse_param(reply[0])
        assert param == rs.Param.VBUS and value == pytest.approx(44.5, abs=1e-4)
        assert "chest phone" not in (inspect.getdoc(sim.phone_pose) or "").lower()
    finally:
        sim.close()

    train_src = (Path(sim_model.REPO) / "sim" / "train" / "train.py").read_text()
    assert "deque(" in train_src and "maxlen=2000" in train_src
    assert "* 0.02" not in train_src and "* DT" in train_src
