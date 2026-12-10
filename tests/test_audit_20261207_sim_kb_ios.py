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


@pytest.fixture(autouse=True)
def _isolate_kinebench_reach_cache(tmp_path):
    """OPUS-5: isolate KineBench's disk/in-memory reach cache per test so tests never read or poison the shared cache."""
    from kinebench import tasks as kb_tasks

    prev_path = kb_tasks._REACH_PATH
    kb_tasks._reset_reach_cache(tmp_path / "reach_cache.json")
    try:
        yield tmp_path / "reach_cache.json"
    finally:
        kb_tasks._reset_reach_cache(prev_path)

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

        # NEON-5: strength > 1.0 must keep applied_torque, actuator_force, joint_torque(), and CAN feedback in parity
        node.strength = 1.15
        # Below saturation: 1.15x scaling applies cleanly
        node.command = rs.Command(position=0.0, velocity=0.0, kp=0.0, kd=0.0, torque=5.0)
        sim.step()
        assert node.applied_torque == pytest.approx(5.75, abs=1e-6)
        assert float(sim.data.actuator_force[ctrl_id]) == pytest.approx(joint.sign * 5.75, abs=1e-6)

        # At/above peak_torque: saturates consistently at peak_torque instead of silently diverging at <motor ctrlrange>
        node.command = rs.Command(position=0.0, velocity=0.0, kp=0.0, kd=0.0, torque=joint.actuator.peak_torque)
        sim.step()
        applied_strong = joint.sign * node.applied_torque
        force_strong = float(sim.data.actuator_force[ctrl_id])
        assert abs(node.applied_torque) <= joint.actuator.peak_torque + 1e-12
        assert force_strong == pytest.approx(applied_strong, abs=1e-6)
        assert sim.joint_torque(joint.name) == pytest.approx(force_strong, abs=1e-6)
        fb_reply = node.handle(rs.control(node.motor_id, node.command, joint.actuator.can))
        assert rs.parse_feedback(fb_reply[0], joint.actuator.can).torque == pytest.approx(node.applied_torque, abs=1e-2)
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

        # NEON-5: negative, NaN, and infinite kg must raise ValueError without mutating hand mass
        for bad_kg in (-0.5, -1e-9, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite and non-negative"):
                sim_model.set_hand_payload(sim.model, sim.data, "left", bad_kg)
            assert sim.model.body_mass[hand_id] == pytest.approx(bare_mass, abs=1e-6)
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

    import copy

    env = WalkEnv(4, 1, seed=1, variants=4, ranges=Ranges(payload=(0.5, 0.5)))
    try:
        for index, (hanging, carrying) in enumerate(env._variants):
            side = "left" if index % 2 == 0 else "right"
            hand_id = hanging.body(f"{side}_hand").id
            assert float(hanging.body_subtreemass[0]) == pytest.approx(float(np.sum(hanging.body_mass)), abs=1e-4)
            assert float(carrying.body_subtreemass[0]) == pytest.approx(float(np.sum(carrying.body_mass)), abs=1e-4)
            assert not np.allclose(carrying.body_ipos[hand_id], hanging.body_ipos[hand_id])
            # NEON-4 & OPUS-2: derived MuJoCo constants must be exact after dof_armature/gain/mass randomization
            for label, variant in (("hanging", hanging), ("carrying", carrying)):
                ref = copy.copy(variant)
                mujoco.mj_setConst(ref, mujoco.MjData(ref))
                assert np.allclose(variant.dof_invweight0, ref.dof_invweight0, rtol=1e-12, atol=1e-12), (index, label)
                assert np.allclose(variant.body_invweight0, ref.body_invweight0, rtol=1e-12, atol=1e-12), (index, label)
                assert np.allclose(variant.actuator_acc0, ref.actuator_acc0, rtol=1e-12, atol=1e-12), (index, label)
                assert np.allclose(variant.body_subtreemass, ref.body_subtreemass, rtol=1e-12, atol=1e-12), (index, label)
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


# --- CROSS-12, tk1-spec-cad-18, tk1-sim-kinebench-ios-14 (sim/train/.gitignore) ----------------------------------


def test_gripper_forcerange_matches_50_percent_limit_and_imu_site_matches_t07() -> None:
    """CROSS-12 & tk1-spec-cad-18: simulated grippers use 50% STS3215 limit (1.5 N·m) and IMU site sits at T07 centre."""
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


# --- tk1-sim-kinebench-ios-1, -7, -8, -11, -13, -14 (KineBench) --------------------------------------------------


def test_episode_think_enforces_robot_seconds_and_agents_stop_on_timeout(monkeypatch) -> None:
    """tk1-sim-kinebench-ios-1: Episode.think() must reach robot_seconds (no tick/epsilon gap), refuse post-timeout
    finish calls, and stop ClaudeAgent / ChatCompletionsAgent immediately when deliberation exhausts robot_seconds."""
    import json
    from types import SimpleNamespace

    from kinebench import agents as kb_agents
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    episode = Episode(TASKS["count"], seed=0)
    try:
        episode.think(TASKS["count"].robot_seconds + 10.0)
        assert episode.done, f"done=False at robot_time={episode.robot_time!r} vs limit={episode.task.robot_seconds}"
        assert episode.stop({"stop": "tool_use"}, None) == "time"
        reply = episode.call("finish", {"answer": str(episode.setup.truth["answer"])})
        assert "episode is over" in reply[0].text.lower()
        assert not episode.finished
    finally:
        episode.close()

    # Slow ChatCompletionsAgent turn exceeding robot_seconds must not execute finish after timeout
    now = [100.0]
    monkeypatch.setattr(kb_agents.time, "monotonic", lambda: now[0])

    class SlowChat:
        def __init__(self) -> None:
            self.turns = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **request):
            self.turns += 1
            now[0] += TASKS["count"].robot_seconds + 5.0
            call = SimpleNamespace(
                id="c1",
                function=SimpleNamespace(name="finish", arguments=json.dumps({"answer": "2"})),
            )
            msg = SimpleNamespace(
                tool_calls=[call],
                model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    episode = Episode(TASKS["count"], seed=0)
    try:
        client = SlowChat()
        kb_agents.ChatCompletionsAgent("test", "openai", client=client).run(episode)
        assert client.turns == 1
        assert not episode.finished, "slow model must not execute finish after blowing robot_seconds"
        assert episode.stop({"stop": "tool_calls"}, None) == "time"
    finally:
        episode.close()

    # Slow ClaudeAgent turn exceeding robot_seconds must also stop without calling finish
    class SlowClaude:
        def __init__(self) -> None:
            self.turns = 0
            self.messages = SimpleNamespace(stream=self._stream)

        @contextlib.contextmanager
        def _stream(self, **request):
            self.turns += 1
            now[0] += TASKS["count"].robot_seconds + 5.0
            usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)
            call = SimpleNamespace(type="tool_use", id="t1", name="finish", input={"answer": "2"})
            final = SimpleNamespace(content=[call], stop_reason="tool_use", usage=usage)
            yield SimpleNamespace(get_final_message=lambda: final)

    episode = Episode(TASKS["count"], seed=0)
    try:
        claude_client = SlowClaude()
        kb_agents.ClaudeAgent(client=claude_client).run(episode)
        assert claude_client.turns == 1
        assert not episode.finished
        assert episode.stop({"stop": "tool_use"}, None) == "time"
    finally:
        episode.close()


def test_episode_caps_and_cancels_overrunning_motion_tools_at_robot_seconds() -> None:
    """CARBON-R2-1: in-flight motion tools (pick, walk_to) must never step past task.robot_seconds or score success
    in overtime; non-motion status polls clamp to task.robot_seconds without raising."""
    import dataclasses
    import json

    from kinebench.episode import Episode
    from kinebench.tasks import TABLE_TOP, TASKS, _base

    # 1. pick started 50 ms before timeout must abort at task.robot_seconds instead of running 12.75 s into overtime
    short_pick = dataclasses.replace(TASKS["pick-named"], robot_seconds=6.0)
    episode = Episode(short_pick, seed=0)
    try:
        episode.call("stand", {})
        episode.think(episode.task.robot_seconds - episode.robot_time - 0.05)
        target = episode.setup.truth["target"]
        x, y, z = _base(episode, target.xy, TABLE_TOP + target.kind.half_height)
        blocks = episode.call("pick", {"x": x, "y": y, "z": z, "width": target.kind.width})
        assert episode.robot_time <= episode.task.robot_seconds + 1e-6, episode.robot_time
        assert episode.done
        assert "cancelled" in blocks[0].text.lower(), blocks[0].text
        score = short_pick.score(episode)
        record = episode.record(score, "probe", {"stop": "tool_use"})
        assert not score.success and score.score == 0.0, score
        assert episode.episode_time <= episode.task.robot_seconds + 1e-6
        assert record["stop"] == "time"
        assert record["robot_seconds"] <= episode.task.robot_seconds
    finally:
        episode.close()

    # 2. pick started 5 s before timeout runs only until task.robot_seconds, cancels, and cannot finish in overtime
    mid_pick = dataclasses.replace(TASKS["pick-named"], robot_seconds=8.0)
    episode = Episode(mid_pick, seed=0)
    try:
        episode.call("stand", {})
        episode.think(episode.task.robot_seconds - episode.robot_time - 5.0)
        target = episode.setup.truth["target"]
        x, y, z = _base(episode, target.xy, TABLE_TOP + target.kind.half_height)
        blocks = episode.call("pick", {"x": x, "y": y, "z": z, "width": target.kind.width})
        assert episode.robot_time == pytest.approx(episode.task.robot_seconds, abs=1e-3)
        assert episode.robot_time <= episode.task.robot_seconds + 1e-6
        assert episode.done and "cancelled" in blocks[0].text.lower()
        score = mid_pick.score(episode)
        assert not score.success, score
    finally:
        episode.close()

    # 3. walk_to started 1.5 s before timeout stops at task.robot_seconds and zeroes velocity on cancel
    short_walk = dataclasses.replace(TASKS["walk-to-ball"], robot_seconds=5.0)
    episode = Episode(short_walk, seed=0)
    try:
        episode.call("stand", {})
        episode.think(episode.task.robot_seconds - episode.robot_time - 1.5)
        bx, by = episode.setup.truth["ball"]
        blocks = episode.call("walk_to", {"forward": bx, "left": by, "heading_degrees": 0.0})
        assert episode.robot_time <= episode.task.robot_seconds + 1e-6, episode.robot_time
        assert episode.done and "cancelled" in blocks[0].text.lower()
        assert episode.daemon.call("status", {})["velocity_command"] == [0.0, 0.0, 0.0]
        score = short_walk.score(episode)
        record = episode.record(score, "probe", {"stop": "tool_use"})
        assert not score.success and record["stop"] == "time"
        assert record["robot_seconds"] <= episode.task.robot_seconds
    finally:
        episode.close()

    # 4. Non-motion get_status near deadline clamps to task.robot_seconds and still returns valid status JSON
    short_count = dataclasses.replace(TASKS["count"], robot_seconds=2.0)
    episode = Episode(short_count, seed=0)
    try:
        episode.think(episode.task.robot_seconds - episode.robot_time - 0.05)
        blocks = episode.call("get_status", {})
        parsed = json.loads(blocks[0].text)
        assert parsed["body"] == "stand"
        assert episode.robot_time <= episode.task.robot_seconds + 1e-6
        assert episode.done
    finally:
        episode.close()


def test_place_and_sort_reject_stopped_robot_and_walk_settles() -> None:
    """tk1-sim-kinebench-ios-7: place-on-pad and sort-two require safety=='running', and walk-to-ball settles."""
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS, _pick, _place, _start

    episode = Episode(TASKS["place-on-pad"], seed=0)
    try:
        item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
        _start(episode)
        _pick(episode, item)
        _place(episode, item, pad)
        episode.call("stop", {})
        score = TASKS["place-on-pad"].score(episode)
        assert not score.success and score.score == 0.5 and "stopped" in score.detail, score
    finally:
        episode.close()

    episode = Episode(TASKS["sort-two"], seed=0)
    try:
        TASKS["sort-two"].oracle(episode)
        episode.daemon.call("stop", {})
        score = TASKS["sort-two"].score(episode)
        assert not score.success and score.score == 0.5 and "stopped" in score.detail, score
    finally:
        episode.close()

    episode = Episode(TASKS["walk-to-ball"], seed=0)
    try:
        before = episode.robot_time
        TASKS["walk-to-ball"].score(episode)
        assert episode._settled, "walk-to-ball scorer must call episode.settle()"
        assert episode.robot_time > before + 0.9
        assert episode.episode_time == before
    finally:
        episode.close()


def test_chat_completions_non_dict_tool_args_and_strips_annotations() -> None:
    """tk1-sim-kinebench-ios-8: non-dict JSON tool args return a tool error instead of crashing, and response-only
    fields like annotations are stripped before the next turn."""
    from types import SimpleNamespace

    from kinebench.agents import ChatCompletionsAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    episode = Episode(TASKS["count"], seed=0)
    try:
        # Direct defense-in-depth on Episode.call("finish", [])
        blocks = episode.call("finish", [])  # type: ignore[arg-type]
        assert "json object" in blocks[0].text.lower() and not episode.finished
    finally:
        episode.close()

    class BadArgsAndAnnotationsChat:
        def __init__(self) -> None:
            self.requests: list[dict] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **request):
            import copy

            self.requests.append(copy.deepcopy(request))
            if len(self.requests) == 1:
                call = SimpleNamespace(id="c1", function=SimpleNamespace(name="finish", arguments="[]"))
                dumped = {
                    "role": "assistant",
                    "content": None,
                    "annotations": [],
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "finish", "arguments": "[]"},
                            "extra_content": {"google": {"thought_signature": "sig123"}},
                        }
                    ],
                }
                msg = SimpleNamespace(tool_calls=[call], model_dump=lambda exclude_none=True: dumped)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            msg = SimpleNamespace(tool_calls=[], model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    episode = Episode(TASKS["count"], seed=0)
    try:
        client = BadArgsAndAnnotationsChat()
        ChatCompletionsAgent("test", "openai", client=client).run(episode)
        assert not episode.finished
        assert len(episode.calls) == 1 and episode.calls[0].error is True
        second_messages = client.requests[1]["messages"]
        assistant_msg = second_messages[-2]
        assert assistant_msg["role"] == "assistant"
        assert "annotations" not in assistant_msg
        assert assistant_msg["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig123"
        assert "json object" in second_messages[-1]["content"].lower()
    finally:
        episode.close()


def test_chat_completions_records_bad_json_calls_distinguishes_null_and_enforces_max_calls() -> None:
    """NEON-3 & OPUS-3: ChatCompletionsAgent must route invalid JSON and non-dict JSON through Episode.call() so
    every malformed call is recorded in ep.calls/tool_calls, counts toward task.max_calls, and distinguishes JSON
    'null' (non-object JSON) from unparseable JSON syntax."""
    import json
    from types import SimpleNamespace

    from kinebench.agents import ChatCompletionsAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    # 1. Mixed turn: valid {}, list [1, 2], invalid "{bad json", and valid non-object "null"
    class MixedTurnChat:
        def __init__(self) -> None:
            self.requests: list[dict] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **request):
            import copy

            self.requests.append(copy.deepcopy(request))
            if len(self.requests) == 1:
                calls = [
                    SimpleNamespace(id="c1", function=SimpleNamespace(name="get_status", arguments="{}")),
                    SimpleNamespace(id="c2", function=SimpleNamespace(name="get_status", arguments="[1, 2]")),
                    SimpleNamespace(id="c3", function=SimpleNamespace(name="get_status", arguments="{bad json")),
                    SimpleNamespace(id="c4", function=SimpleNamespace(name="get_status", arguments="null")),
                ]
                msg = SimpleNamespace(tool_calls=calls, model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []})
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            msg = SimpleNamespace(tool_calls=[], model_dump=lambda exclude_none=True: {"role": "assistant", "content": "stop"})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    episode = Episode(TASKS["count"], seed=0)
    try:
        client = MixedTurnChat()
        usage = ChatCompletionsAgent("test", "openai", client=client).run(episode)
        assert len(episode.calls) == 4, f"expected all 4 calls recorded, got {len(episode.calls)}"
        assert [c.error for c in episode.calls] == [False, True, True, True]
        assert "json object" in episode.calls[1].reply.lower()
        assert "not valid json" in episode.calls[2].reply.lower()
        assert "json object" in episode.calls[3].reply.lower(), "'null' is valid non-object JSON, not syntax error"
        assert "not valid json" not in episode.calls[3].reply.lower()
        record = episode.record(TASKS["count"].score(episode), "openai:test", usage)
        assert record["tool_calls"] == 4
        assert json.loads(json.dumps(record))["tool_calls"] == 4
    finally:
        episode.close()

    # 2. Repeated malformed calls (including syntactically valid JSON that CPython refuses to load:
    # >4300-digit ints raising ValueError and deeply nested structures raising RecursionError, OPUS-R2-2)
    # must stop cleanly at task.max_calls with stop == "calls".
    for bad_args in (
        "[]",
        "{bad json",
        "null",
        '{"x": ' + "1" * 5000 + "}",
        '{"x": ' + "[" * 10000 + "]" * 10000 + "}",
    ):
        class StuckBadArgsChat:
            def __init__(self, payload: str) -> None:
                self.payload = payload
                self.turns = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **request):
                self.turns += 1
                if self.turns > TASKS["count"].max_calls + 10:
                    msg = SimpleNamespace(tool_calls=[], model_dump=lambda exclude_none=True: {"role": "assistant", "content": "bail"})
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                    )
                call = SimpleNamespace(id=f"c{self.turns}", function=SimpleNamespace(name="get_status", arguments=self.payload))
                msg = SimpleNamespace(tool_calls=[call], model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []})
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                    usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                )

        episode = Episode(TASKS["count"], seed=0)
        try:
            stuck = StuckBadArgsChat(bad_args)
            usage = ChatCompletionsAgent("test", "openai", client=stuck).run(episode)
            assert stuck.turns == episode.task.max_calls, (bad_args, stuck.turns)
            assert len(episode.calls) == episode.task.max_calls, (bad_args, len(episode.calls))
            assert episode.done and episode.stop(usage, None) == "calls", (bad_args, episode.stop(usage, None))
            assert all(c.error for c in episode.calls)
        finally:
            episode.close()


def test_kinebench_isolates_mcp_log_and_log_error_and_has_walk_and_pick(tmp_path, monkeypatch) -> None:
    """tk1-sim-kinebench-ios-11: Episode._serve() must not write to global mcp.LOG or leak mcp._log_error, and
    KineBench includes a LEGS walk-and-pick task."""
    import json

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS
    from mcp_server import server as mcp

    global_log = tmp_path / "global_mcp_calls.jsonl"
    monkeypatch.setattr(mcp, "LOG", global_log)
    monkeypatch.setattr(mcp, "_log_error", "leaked error from earlier")

    ep_log = tmp_path / "episode_mcp_calls.jsonl"
    episode = Episode(TASKS["count"], seed=0, log_path=ep_log)
    try:
        reply = episode.call("get_status", {})[0].text
        status = json.loads(reply)
        assert "call_log_error" not in status, f"global _log_error leaked into episode: {status}"
    finally:
        episode.close()

    assert not global_log.exists(), "KineBench episode polluted global mcp.LOG"
    assert ep_log.exists() and ep_log.read_text().strip() != ""
    assert mcp.LOG == global_log and mcp._log_error == "leaked error from earlier"

    assert "walk-and-pick" in TASKS
    assert TASKS["walk-and-pick"].setup(np.random.default_rng(0)).body == LEGS


def test_walk_and_pick_requires_standing_and_upright_posture(monkeypatch) -> None:
    """NEON-R2-2: walk-and-pick must require upright posture (tilt <= 40 deg) and behaviour == 'stand', matching
    docs/kinebench.md and walk-to-ball."""
    import math

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    task = TASKS["walk-and-pick"]
    episode = Episode(task, seed=0)
    try:
        task.oracle(episode)
        passed = task.score(episode)
        assert passed.success and passed.score == 1.0, passed

        # Excessive tilt (> 40 deg) or NaN tilt must fail even while holding the target
        with monkeypatch.context() as patch:
            patch.setattr(episode.sim, "tilt", lambda: math.radians(42.0))
            tilted = task.score(episode)
            assert not tilted.success and tilted.score == 0.0 and "fell" in tilted.detail, tilted
            patch.setattr(episode.sim, "tilt", lambda: math.nan)
            nan_tilt = task.score(episode)
            assert not nan_tilt.success and nan_tilt.score == 0.0, nan_tilt
            patch.setattr(episode.sim, "tilt", lambda: -math.inf)
            neg_inf_tilt = task.score(episode)
            assert not neg_inf_tilt.success and neg_inf_tilt.score == 0.0, neg_inf_tilt

        # Actively walking while carrying the block must fail with behaviour != 'stand'
        held = episode.daemon.call("status", {})["held"]
        side = next(iter(held))
        episode.daemon.call("set_arms", {"angles": carry_pose(side)})
        episode.daemon.step(400)
        assert episode.daemon.call("walk", {})["ok"]
        episode.daemon.call("set_velocity", {"forward": -0.2})
        episode.daemon.step(25)
        assert episode.daemon.call("status", {})["behaviour"] == "walk"
        walking = task.score(episode)
        assert not walking.success and walking.score == 0.5 and "not standing" in walking.detail, walking
    finally:
        episode.close()


def test_walk_to_ball_score_fails_closed_on_non_finite_state(monkeypatch) -> None:
    """NEON-R3-1 & CARBON-R3-2: _walk_score must fail closed with Score(False, 0.0) on NaN or +/-Inf tilt,
    ball position, or base position instead of awarding Score(True, 1.0)."""
    import math

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    task = TASKS["walk-to-ball"]
    episode = Episode(task, seed=0)
    try:
        task.oracle(episode)
        passed = task.score(episode)
        assert passed.success and passed.score == 1.0, passed

        for bad_tilt in (math.nan, math.inf, -math.inf):
            with monkeypatch.context() as patch:
                patch.setattr(episode.sim, "tilt", lambda v=bad_tilt: v)
                scored = task.score(episode)
                assert not scored.success and scored.score == 0.0, (bad_tilt, scored)

        for bad_ball in (
            np.array([math.nan, math.nan, math.nan]),
            np.array([0.0, math.inf, 0.0]),
            np.array([0.0, 0.0, math.nan]),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(episode.sim, "prop_position", lambda _name, v=bad_ball: v)
                scored = task.score(episode)
                assert not scored.success and scored.score == 0.0, (bad_ball, scored)

        for bad_base in (
            np.array([math.nan, 0.0, 0.5]),
            np.array([math.inf, 0.0, 0.5]),
            np.array([0.0, 0.0, math.nan]),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(episode.sim, "base_position", lambda v=bad_base: v)
                scored = task.score(episode)
                assert not scored.success and scored.score == 0.0, (bad_base, scored)
    finally:
        episode.close()


def test_chat_completions_rejects_non_finite_json_and_runner_writes_strict_json(tmp_path, monkeypatch) -> None:
    """NEON-R3-2 & CARBON-R3-3: ChatCompletionsAgent must reject non-RFC-8259 NaN/Infinity constants and overflowing
    floats (1e500) as InvalidArguments, Episode.record() must sanitize non-finite values, and kinebench.__main__.run()
    must serialize episodes.jsonl with allow_nan=False."""
    import json
    import math
    from types import SimpleNamespace

    from kinebench import __main__ as runner
    from kinebench.agents import ChatCompletionsAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    for tool_name, payload in (
        ("pick", '{"x": NaN}'),
        ("pick", '{"x": Infinity}'),
        ("pick", '{"x": -Infinity}'),
        ("pick", '{"x": 1e500}'),
        ("pick", '{"x": -1e500}'),
        ("pick", '{"nested": [1, {"y": 1e500}]}'),
        ("finish", '{"answer": "2", "extra": NaN}'),
        ("finish", '{"answer": "2", "extra": 1e500}'),
    ):
        class NonFiniteArgsChat:
            def __init__(self, name: str, raw: str) -> None:
                self.name, self.raw, self.n = name, raw, 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **request):
                self.n += 1
                if self.n == 1:
                    call = SimpleNamespace(id="c1", function=SimpleNamespace(name=self.name, arguments=self.raw))
                    msg = SimpleNamespace(
                        tool_calls=[call],
                        model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
                    )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
                    )
                msg = SimpleNamespace(
                    tool_calls=[], model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"}
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
                )

        episode = Episode(TASKS["count"], seed=0)
        try:
            usage = ChatCompletionsAgent("test", "openai", client=NonFiniteArgsChat(tool_name, payload)).run(episode)
            assert not episode.finished, (tool_name, payload)
            assert len(episode.calls) == 1
            call_rec = episode.calls[0]
            assert call_rec.error is True and call_rec.arguments == {}
            assert "not valid json" in call_rec.reply.lower(), (payload, call_rec.reply)
            record = episode.record(TASKS["count"].score(episode), "openai:test", usage)
            dumped = json.dumps(record, allow_nan=False)
            assert "NaN" not in dumped and "Infinity" not in dumped
        finally:
            episode.close()

    # Defense-in-depth: Episode.record() sanitizes direct Python float NaN/Inf arguments (e.g. ClaudeAgent or callers)
    episode = Episode(TASKS["count"], seed=0)
    try:
        episode.call("finish", {"answer": "2", "extra": math.nan, "nested": [math.inf, -math.inf]})
        record = episode.record(TASKS["count"].score(episode), "direct", {"stop": "finish", "metric": math.nan})
        dumped = json.dumps(record, allow_nan=False)
        parsed = json.loads(dumped, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["calls"][0]["arguments"]["extra"] is None
        assert parsed["calls"][0]["arguments"]["nested"] == [None, None]
        assert parsed["usage"]["metric"] is None
    finally:
        episode.close()

    # kinebench.__main__.run() enforces allow_nan=False so bare NaN/Infinity can never be written to episodes.jsonl,
    # and falls back to a strict-JSON errored record so remaining seeds still run and summary.md is written (OPUS-R3-1).
    monkeypatch.setattr(runner.agents, "make", lambda _spec: SimpleNamespace(name="bad-record"))
    monkeypatch.setattr(
        runner,
        "run_one",
        lambda *_a, **_k: {
            "task": "count",
            "seed": 0,
            "agent": "bad-record",
            "settings": {},
            "error": None,
            "stop": "finish",
            "success": False,
            "score": math.nan,
            "detail": "bad",
            "tool_calls": 0,
            "robot_seconds": 0.0,
        },
    )
    out_path = runner.run("bad-record", ["count"], [0], tmp_path)
    raw_lines = out_path.read_text().splitlines()
    assert len(raw_lines) == 1
    assert "NaN" not in raw_lines[0] and "Infinity" not in raw_lines[0]
    strict_row = json.loads(raw_lines[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert strict_row["error"] and strict_row["stop"] == "error"
    assert (out_path.parent / "summary.md").exists()


def test_count_score_rejects_negative_and_ambiguous_answers_and_seer_in_usage() -> None:
    """tk1-sim-kinebench-ios-13 & -14: _count_score rejects negative/multi-number answers; agents.make names seer."""
    from types import SimpleNamespace

    from kinebench import agents as kb_agents
    from kinebench.tasks import _count_score

    def scored(answer: str | None, wanted: int = 2):
        ep = SimpleNamespace(setup=SimpleNamespace(truth={"answer": wanted}), answer=answer)
        return _count_score(ep)  # type: ignore[arg-type]

    assert scored("2").success
    assert scored("There are 2 red blocks.").success
    assert not scored("-2").success
    assert not scored("2 or 99").success
    assert not scored("I see 1 block and 1 bottle, so 2 total").success
    assert not scored("").success

    with pytest.raises(ValueError, match="seer"):
        kb_agents.make("nonexistent")


def test_kinebench_reachability_cache_preserves_signed_side_exactness(tmp_path, monkeypatch) -> None:
    """tk1-sim-kinebench-ios-14, OPUS-4 & OPUS-5: _placeable/_graspable must key by signed side (verified both with a
    deterministic fake planner that only the right arm satisfies and with real IK at an asymmetric boundary) and must
    use exact coordinate keys so nearby x values never collide."""
    from kinebench import tasks as kb_tasks
    from kinebench.tasks import (
        BLOCK,
        BOTTLE,
        DROP,
        TABLE_TOP,
        Pad,
        _graspable,
        _hanging,
        _placeable,
        _table_held_up,
    )
    from skills.robot import place_plan

    top = Pad.top_height()

    # 1. OPUS-4: real-IK left/right boundary asymmetry point (0.34249453783035283, ±0.1514) where left != right,
    #    followed by (0.3425, +0.1514) in the SAME cache (proving exact keys do not collide at 4-decimal rounding!).
    x_asym, y = 0.34249453783035283, 0.1514
    max_h = max(0.08, 2.0 * (TABLE_TOP + BOTTLE.half_height - 0.50))
    u_left = _table_held_up("left", BOTTLE, None)
    u_right = _table_held_up("right", BOTTLE, None)
    exact_left = (
        place_plan(
            "left",
            np.array([x_asym, y, top + BOTTLE.half_height + DROP - STAND.base_height]),
            BOTTLE.width,
            _hanging("left"),
            held_up=None if u_left is None else np.array(u_left, dtype=float),
            max_height=max_h,
        )
        is not None
    )
    exact_right = (
        place_plan(
            "right",
            np.array([x_asym, -y, top + BOTTLE.half_height + DROP - STAND.base_height]),
            BOTTLE.width,
            _hanging("right"),
            held_up=None if u_right is None else np.array(u_right, dtype=float),
            max_height=max_h,
        )
        is not None
    )
    assert exact_left != exact_right, f"probe point must separate left ({exact_left}) from right ({exact_right})"
    # Query left FIRST so a mirror-symmetric cache would poison right
    assert _placeable(x_asym, y, BOTTLE, top) is exact_left
    assert _placeable(x_asym, -y, BOTTLE, top) is exact_right

    # Now query 0.3425 (which rounds to the same 4-decimal string '0.3425' as x_asym) in the same cache
    x_round = 0.3425
    exact_round_left = (
        place_plan(
            "left",
            np.array([x_round, y, top + BOTTLE.half_height + DROP - STAND.base_height]),
            BOTTLE.width,
            _hanging("left"),
            held_up=None if u_left is None else np.array(u_left, dtype=float),
            max_height=max_h,
        )
        is not None
    )
    assert exact_round_left != exact_left, "0.3425 must differ from x_asym to catch 4-decimal key collision"
    assert _placeable(x_round, y, BOTTLE, top) is exact_round_left

    # 2. OPUS-4: deterministic fake-planner test independent of IK numerics (fails deterministically on revert)
    kb_tasks._reset_reach_cache(tmp_path / "fake_planner_reach.json")
    monkeypatch.setattr(kb_tasks, "place_plan", lambda side, *a, **k: ({}, {}) if side == "right" else None)
    monkeypatch.setattr(
        kb_tasks,
        "grasp_plan",
        lambda side, *a, **k: (_hanging(side), _hanging(side), _hanging(side), _hanging(side))
        if side == "right"
        else None,
    )

    assert _placeable(0.25, 0.10, BOTTLE, top) is False
    assert _placeable(0.25, -0.10, BOTTLE, top) is True
    assert _graspable(0.25, 0.10, BLOCK) is False
    assert _graspable(0.25, -0.10, BLOCK) is True


def test_kinebench_reach_cache_digest_dir_validation_and_write_resilience(tmp_path, monkeypatch) -> None:
    """OPUS-5: reach cache hashes kinebench/tasks.py, lives in a private 0700 cache dir, rejects corrupt/non-dict/
    non-bool/legacy-format entries on load, and survives failed disk writes without leaving stray temp files."""
    import json
    import os
    import stat
    import tempfile
    from pathlib import Path

    from kinebench import tasks as kb_tasks

    # 1. Cache path lives in user-private dir (not shared tempfile.gettempdir()) and digest depends on kinebench/tasks.py
    cache_dir = tmp_path / "private_cache"
    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
    kb_tasks._reset_reach_cache(None)
    path_real = kb_tasks._reach_cache_path()
    assert path_real.parent == cache_dir
    assert path_real.parent != Path(tempfile.gettempdir())

    tasks_file = Path(kb_tasks.__file__).resolve()
    real_read_bytes = Path.read_bytes

    def altered_tasks_bytes(self: Path) -> bytes:
        data = real_read_bytes(self)
        return data + b"\n# digest probe\n" if self.resolve() == tasks_file else data

    monkeypatch.setattr(Path, "read_bytes", altered_tasks_bytes)
    kb_tasks._reset_reach_cache(None)
    path_changed = kb_tasks._reach_cache_path()
    assert path_changed != path_real, "reach cache digest must include kinebench/tasks.py"
    monkeypatch.undo()
    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))

    # 2. Writing creates private 0700 cache directory
    kb_tasks._reset_reach_cache(None)
    assert kb_tasks._reach_lookup("g:left:0.25:0.1:block:0.03:0.03", lambda: True) is True
    assert cache_dir.is_dir()
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700

    # 3. Strict loader validation: corrupt JSON, non-dict JSON, deep nesting (RecursionError), non-bool values, old keys
    bad_file = tmp_path / "loader_test.json"
    for raw in (
        "{not valid json",
        "[]",
        '"hello"',
        "42",
        '{"x": ' + "[" * 10000 + "]" * 10000 + "}",
    ):
        bad_file.write_text(raw, encoding="utf-8")
        assert kb_tasks._load_reach_cache(bad_file) == {}

    poisoned = {
        "g:left:0.25:0.1:block:0.03:0.03": "false",
        "g:right:0.25:-0.1:block:0.03:0.03": 1,
        "p:left:0.25:0.1:bottle:0.05:0.04:0.554": None,
        "g:0.2500:0.1000:block:0.0300:0.0300": True,  # legacy unsigned key
        "p:right:0.25:-0.1:bottle:0.05:0.04:0.554": False,  # valid signed bool
    }
    bad_file.write_text(json.dumps(poisoned), encoding="utf-8")
    loaded = kb_tasks._load_reach_cache(bad_file)
    assert loaded == {"p:right:0.25:-0.1:bottle:0.05:0.04:0.554": False}

    # Verify "false" string is NOT coerced to True via bool("false")
    kb_tasks._reset_reach_cache(bad_file)
    calls = [0]

    def compute_false() -> bool:
        calls[0] += 1
        return False

    assert kb_tasks._reach_lookup("g:left:0.25:0.1:block:0.03:0.03", compute_false) is False
    assert calls[0] == 1, "non-bool 'false' entry must be ignored and recomputed"

    # 4. Failed write resilience: os.replace error must not crash and must clean up temp files
    ro_dir = tmp_path / "fail_write"
    ro_dir.mkdir()
    target = ro_dir / "reach.json"
    kb_tasks._reset_reach_cache(target)
    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError("denied")))
    assert kb_tasks._reach_lookup("g:left:0.2:0.1:block:0.03:0.03", lambda: True) is True
    assert list(ro_dir.iterdir()) == [], "failed write must not leave stray temp files"


def test_kinebench_reach_cache_tracks_env_dir_and_hashes_actuators(tmp_path, monkeypatch) -> None:
    """CARBON-R2-5: _reach_cache_path() must react to in-process TK1_REACH_CACHE_DIR changes without calling
    _reset_reach_cache(), in-memory lookups must reload for the new cache dir, and the digest must hash
    spec/actuators.py."""
    from pathlib import Path

    from kinebench import tasks as kb_tasks
    from kinebench.tasks import BLOCK, _graspable
    from spec import actuators as spec_actuators

    dir1 = tmp_path / "reach_dir_1"
    dir2 = tmp_path / "reach_dir_2"

    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(dir1))
    kb_tasks._reset_reach_cache(None)
    path1 = kb_tasks._reach_cache_path()
    assert path1.parent == dir1

    # Populate dir1 with grasp_plan -> True
    monkeypatch.setattr(kb_tasks, "grasp_plan", lambda *a, **k: ({}, {}))
    assert _graspable(0.25, 0.10, BLOCK) is True
    assert path1.exists()

    # Switch TK1_REACH_CACHE_DIR in-process WITHOUT calling _reset_reach_cache()
    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(dir2))
    path2 = kb_tasks._reach_cache_path()
    assert path2.parent == dir2, "TK1_REACH_CACHE_DIR change must not be frozen by cached _REACH_PATH"
    assert path2.name == path1.name

    # Recompute under dir2 with grasp_plan -> False (must not return stale True from dir1 or lru_cache)
    monkeypatch.setattr(kb_tasks, "grasp_plan", lambda *a, **k: None)
    assert _graspable(0.25, 0.10, BLOCK) is False
    assert path2.exists()

    # Switching back to dir1 reloads True from dir1's disk cache without calling grasp_plan
    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(dir1))
    monkeypatch.setattr(kb_tasks, "grasp_plan", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should hit cache")))
    assert _graspable(0.25, 0.10, BLOCK) is True

    # Digest must include spec/actuators.py
    actuators_file = Path(spec_actuators.__file__).resolve()
    real_read_bytes = Path.read_bytes

    def altered_actuators_bytes(self: Path) -> bytes:
        data = real_read_bytes(self)
        return data + b"\n# actuator digest probe\n" if self.resolve() == actuators_file else data

    monkeypatch.setattr(Path, "read_bytes", altered_actuators_bytes)
    kb_tasks._reset_reach_cache(None)
    path_altered = kb_tasks._reach_cache_path()
    assert path_altered.name != path1.name, "reach cache digest must include spec/actuators.py"


# --- tk1-sim-kinebench-ios-3, -4, -9, -10 (iOS TK1Face) ----------------------------------------------------------


@pytest.mark.slow
def test_line_server_idle_timeout_and_send_backpressure(tmp_path) -> None:
    """tk1-sim-kinebench-ios-3, NEON-1, OPUS-1, OPUS-R9-1, OPUS-R9-2: LineServer must configure TCP keepalive by
    default (verified at Swift runtime via default init parameters and on RobotLink.start()), NEVER unilaterally
    drop a healthy quiet sole connection, evict the stalest idle connection only when all slots are full past
    idleTimeout, NOT let 1-byte slow-loris trickle squatters refresh idle timeout without a complete '\\n'-delimited
    line, cancel stalled writers via bounded sendTimeout so 4 stalled readers cannot lock out port 8766, and stop
    encoding pipelined bursts on send error."""
    import shutil
    import socket
    import struct
    import subprocess

    from skills.phone import Phone

    if shutil.which("xcrun") is None:
        pytest.skip("needs Xcode's swiftc")

    ios = sim_model.REPO / "ios" / "TK1Face"
    robot_link_src = (ios / "RobotLink.swift").read_text()
    start_fn = robot_link_src[robot_link_src.index("func start()") : robot_link_src.index("private func answer(")]
    assert "LineServer(" in start_fn and "parameters:" not in start_fn, (
        "OPUS-R9-2: RobotLink.start() must rely on LineServer's default parameters (with TCP keepalive)"
    )

    # NEON-R17-3: every NWConnection.send in LineServer.swift must go through transmit() so sendTimeout is always
    # armed/disarmed (including .finalMessage on peer half-close), with isSending set while closing.
    line_server_src = (ios / "LineServer.swift").read_text()
    transmit_start = line_server_src.index("private func transmit(")
    send_lines_start = line_server_src.index("private func sendLines(")
    transmit_fn = line_server_src[transmit_start:send_lines_start]
    send_lines_fn = line_server_src[send_lines_start:]
    assert line_server_src.count("connection.send(") == 1, (
        "NEON-R17-3: LineServer.swift must call connection.send() exclusively inside transmit()"
    )
    assert (
        "armSend(connection)" in transmit_fn
        and "connection.send(" in transmit_fn
        and "disarmSend(connection)" in transmit_fn
    ), "NEON-R17-3: transmit() must arm and disarm sendTimeout around connection.send()"
    assert "connection.send(" not in send_lines_fn, (
        "NEON-R17-3: sendLines() must not bypass transmit() with an unguarded connection.send()"
    )
    done_branch = send_lines_fn[send_lines_fn.index("else if done {") : send_lines_fn.index("} else {")]
    assert "isSending = true" in done_branch and "transmit(nil, context: .finalMessage" in done_branch, (
        "NEON-R17-3: .finalMessage close must mark isSending = true and route through transmit()"
    )

    main = tmp_path / "main.swift"
    main.write_text(
        "import Foundation\nimport Network\nsetvbuf(stdout, nil, _IOLBF, 0)\n"
        "let port = NWEndpoint.Port(rawValue: UInt16(CommandLine.arguments[1])!)!\n"
        "// OPUS-R9-2: construct LineServer with DEFAULT parameters (omitting parameters:) and verify keepalive at runtime.\n"
        "let defaultServer = LineServer(port: port, answer: { $0 }, connected: { _ in })\n"
        "guard let tcp = defaultServer.parameters.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options,\n"
        "      tcp.enableKeepalive, tcp.keepaliveIdle > 0, tcp.keepaliveInterval > 0, tcp.keepaliveCount > 0 else {\n"
        '    fputs("FAIL: LineServer default parameters must enable TCP keepalive\\n", stderr)\n'
        "    exit(1)\n"
        "}\n"
        "let parameters = defaultServer.parameters.copy()\nparameters.requiredInterfaceType = .loopback\n"
        "let lock = NSLock()\nvar answered = 0\n"
        "let server = LineServer(port: port, parameters: parameters, retry: 0.2, idleTimeout: 0.6, answer: { line in\n"
        "    let text = String(decoding: line, as: UTF8.self)\n"
        '    if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any], let id = obj["id"] {\n'
        '        let reply: [String: Any] = ["id": id, "ok": true, "mount": "head", "battery": 0.9, "thermal": "nominal", "faces": []]\n'
        '        let data = try! JSONSerialization.data(withJSONObject: reply)\n'
        '        return data + Data("\\n".utf8)\n'
        "    }\n"
        '    if text == "burst" {\n'
        "        lock.lock(); answered += 1; lock.unlock()\n"
        "        Thread.sleep(forTimeInterval: 0.02)\n"
        '        return Data(repeating: 65, count: 64 << 10) + Data("\\n".utf8)\n'
        "    }\n"
        '    if text == "big" {\n'
        '        return Data(repeating: 66, count: 512 << 10) + Data("\\n".utf8)\n'
        "    }\n"
        '    if text == "slow" {\n'
        "        Thread.sleep(forTimeInterval: 1.5)\n"
        '        return Data("SLOW\\n".utf8)\n'
        "    }\n"
        '    if text == "count" {\n'
        "        lock.lock(); let n = answered; lock.unlock()\n"
        '        return Data("\\(n)\\n".utf8)\n'
        "    }\n"
        '    return Data((text.uppercased() + "\\n").utf8)\n'
        '}, connected: { count in print("connections \\(count)") })\n'
        "server.start()\nRunLoop.main.run(until: Date(timeIntervalSinceNow: 60))\n"
    )
    program = tmp_path / "lines_audit"
    built = subprocess.run(
        ["xcrun", "swiftc", "-o", str(program), str(ios / "LineServer.swift"), str(ios / "Lines.swift"), str(main)],
        capture_output=True,
        timeout=600,
    )
    assert built.returncode == 0, built.stderr.decode()[-2000:]

    # Pick a free port
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    app = subprocess.Popen([str(program), str(port)], stdout=subprocess.PIPE, text=True)
    try:
        # Wait for listener
        for _ in range(30):
            assert app.poll() is None, f"LineServer harness exited early with code {app.returncode}"
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                s.close()
                break
            except OSError:
                time.sleep(0.1)
        assert app.poll() is None, f"LineServer harness exited early with code {app.returncode}"

        # 1. OPUS-1: the robot's sole healthy quiet Phone connection must survive > 2x idleTimeout without dropping
        #    and without triggering Phone._quiet_until.
        phone = Phone("127.0.0.1", port, timeout=1.0)
        try:
            first_status = phone.status()
            assert first_status["mount"] == "head"
            first_sock = phone._socket
            assert first_sock is not None
            time.sleep(1.4)  # > 2x idleTimeout (0.6 s)
            second_status = phone.status()
            assert second_status["mount"] == "head"
            assert phone._socket is first_sock, "healthy quiet sole connection must stay open across idle gaps"
            assert phone._quiet_until == 0.0, "healthy quiet phone must never enter QUIET blackout"
        finally:
            phone.close()
        time.sleep(0.15)

        # 2. Full-capacity stale-idle eviction: 4 idle squatters past idleTimeout must be evicted when a 5th arrives,
        #    while fresh connections (< idleTimeout) are protected from immediate eviction.
        held = [socket.create_connection(("127.0.0.1", port), timeout=2.0) for _ in range(4)]
        extra_early = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        assert extra_early.recv(10) == b"", "fresh slots (< idleTimeout) must not be evicted immediately"
        extra_early.close()

        time.sleep(0.9)  # past idleTimeout (0.6 s)
        # Keep held[3] active right before the 5th arrives so stalest-first eviction must spare it.
        held[3].sendall(b"ping\n")
        assert held[3].recv(32) == b"PING\n"
        fresh = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        fresh.sendall(b"ping\n")
        assert fresh.recv(32) == b"PING\n", "stalest idle connection must be evicted when full past idleTimeout"
        held[3].sendall(b"ping\n")
        assert held[3].recv(32) == b"PING\n", "recently active connection must not be evicted ahead of stale idle peers"
        fresh.close()
        for h in held:
            h.close()
        time.sleep(0.15)

        # 2b. OPUS-R9-1: 4 slow-loris peers trickling 1 partial byte (no newline) every 0.3 s past idleTimeout must NOT
        #     refresh their idle timestamp; when a 5th peer arrives, one is evicted and the 5th connects cleanly.
        tricklers = [socket.create_connection(("127.0.0.1", port), timeout=2.0) for _ in range(4)]
        try:
            # One peer sends a real request first, then joins the partial-byte trickle; all 4 must still expire.
            tricklers[0].sendall(b"ping\n")
            assert tricklers[0].recv(32) == b"PING\n"
            for _ in range(5):  # 5 * 0.3 s = 1.5 s (> 2x idleTimeout 0.6 s)
                time.sleep(0.3)
                for sock in tricklers:
                    sock.sendall(b"x")
            fifth = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            try:
                fifth.sendall(b"ping\n")
                assert fifth.recv(32) == b"PING\n", (
                    "OPUS-R9-1: 4 slow-loris 1-byte trickle peers must be evicted so a 5th peer connects cleanly"
                )
            finally:
                fifth.close()
        finally:
            for sock in tricklers:
                sock.close()
        time.sleep(0.15)

        # 2c. CARBON-R16-5 (M2): stagger idle peers past idleTimeout (1.10 s vs 0.75 s) so ALL 4 are eligible
        #     and assert the strictly oldest is evicted while all 3 newer peers remain alive and answer "ping\n".
        oldest = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        newer: list[socket.socket] = []
        fifth_stagger: socket.socket | None = None
        try:
            oldest.sendall(b"ping\n")
            assert oldest.recv(32) == b"PING\n"
            time.sleep(0.35)
            for _ in range(3):
                s = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                s.sendall(b"ping\n")
                assert s.recv(32) == b"PING\n"
                newer.append(s)
            time.sleep(0.75)  # oldest idle ~1.10 s, newer idle ~0.75 s (all >= idleTimeout 0.6 s)
            fifth_stagger = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            fifth_stagger.sendall(b"ping\n")
            assert fifth_stagger.recv(32) == b"PING\n"
            for idx, s in enumerate(newer):
                s.sendall(b"ping\n")
                assert s.recv(32) == b"PING\n", f"newer eligible peer {idx} must be spared ahead of older peer"
            oldest.settimeout(0.5)
            try:
                assert oldest.recv(32) == b"", "oldest eligible idle peer must have been evicted"
            except OSError:
                pass  # peer connection reset after server cancel
        finally:
            if fifth_stagger is not None:
                fifth_stagger.close()
            oldest.close()
            for s in newer:
                s.close()
        time.sleep(0.15)

        # 2d. CARBON-R16-5 (M1): an older peer currently in-flight (isSending == true) past idleTimeout must NOT
        #     be evicted ahead of newer idle peers when a 5th client connects.
        busy = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        idle_peers: list[socket.socket] = []
        fifth_busy: socket.socket | None = None
        try:
            busy.sendall(b"slow\n")  # sleeps 1.5 s inside answer() with isSending == true
            time.sleep(0.30)
            for _ in range(3):
                s = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                s.sendall(b"ping\n")
                assert s.recv(32) == b"PING\n"
                idle_peers.append(s)
            time.sleep(0.75)  # busy age ~1.05 s (still in slow answer), idle_peers age ~0.75 s (all >= 0.6 s)
            fifth_busy = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            fifth_busy.sendall(b"ping\n")
            assert fifth_busy.recv(32) == b"PING\n"
            assert busy.recv(32) == b"SLOW\n", "in-flight isSending connection must never be evicted as stale idle"
        finally:
            if fifth_busy is not None:
                fifth_busy.close()
            busy.close()
            for s in idle_peers:
                s.close()
        time.sleep(0.15)

        # 3. NEON-1 + CARBON-R16-5 (M3): 4 stalled readers AND 4 stalled half-closed (SHUT_WR) peers must all
        #    hit sendTimeout / close cleanly so 4 new healthy clients can connect concurrently and receive replies.
        for payload, half_close in ((b"big\n" * 20, False), (b"big\n" * 2, True), (b"big\n", True)):
            stalled: list[socket.socket] = []
            fresh_four: list[socket.socket] = []
            try:
                for _ in range(4):
                    sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
                    sock.sendall(payload)
                    if half_close:
                        sock.shutdown(socket.SHUT_WR)
                    stalled.append(sock)
                time.sleep(1.5)  # > 2x sendTimeout (0.6 s)
                for idx in range(4):
                    healthy = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                    healthy.sendall(b"ping\n")
                    assert healthy.recv(32) == b"PING\n", (
                        f"all 4 stalled sockets ({half_close=}) must drop so healthy client {idx} connects"
                    )
                    fresh_four.append(healthy)
            finally:
                for s in fresh_four:
                    s.close()
                for s in stalled:
                    s.close()
            time.sleep(0.15)

        # 4. Pipeline 200 heavy requests then immediately abort socket with RST; server must abort encoding early
        #    rather than synchronously encoding all 200 replies without awaiting .contentProcessed.
        flood = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        flood.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        flood.sendall(b"burst\n" * 200)
        time.sleep(0.06)
        flood.close()
        time.sleep(0.5)

        check = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        check.sendall(b"count\n")
        count = int(check.recv(32).decode().strip())
        check.close()
        assert 1 <= count < 40, f"server encoded {count}/200 pipelined replies after peer disconnect"
    finally:
        app.kill()
        app.wait(timeout=5)
        if app.stdout is not None:
            app.stdout.close()


def _run_swift_sensors_harness(tmp_path, swift_body: str, *, include_protocol: bool = False) -> None:
    import shutil
    import subprocess

    if shutil.which("xcrun") is None:
        pytest.skip("needs Xcode's swiftc")

    ios = sim_model.REPO / "ios" / "TK1Face"
    state_file = ios / "SensorsState.swift"
    assert state_file.exists(), "SensorsState.swift must exist for executable lifecycle verification"

    main = tmp_path / "main.swift"
    main.write_text(
        """import Foundation

func check(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \\(msg)\\n", stderr)
        exit(1)
    }
}

"""
        + swift_body
        + '\nprint("OK")\n'
    )
    sources = [str(state_file)]
    if include_protocol:
        sources.extend(
            [
                str(ios / "Lines.swift"),
                str(ios / "Wire.swift"),
                str(ios / "Face.swift"),
                str(ios / "RobotProtocol.swift"),
            ]
        )
    sources.append(str(main))
    program = tmp_path / "sensors_state_test"
    built = subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-swift-version",
            "5",
            "-strict-concurrency=complete",
            "-warnings-as-errors",
            "-o",
            str(program),
            *sources,
        ],
        capture_output=True,
        timeout=600,
    )
    assert built.returncode == 0, built.stderr.decode()[-2000:]
    ran = subprocess.run([str(program)], capture_output=True, timeout=60)
    assert ran.returncode == 0, ran.stderr.decode()[-2000:]
    assert ran.stdout.decode().strip() == "OK"


def test_ios_sensors_wiring_guards_depth_confidence_staleness_and_photo_retention() -> None:
    """Sensors.swift, SensorsState.swift, TK1FaceApp.swift, RobotLink.swift, and LineServer.swift wire into
    SensorsState tracking/freshness gates with confidence masking, pre-encode age capture, and autorelease drains."""
    ios = sim_model.REPO / "ios" / "TK1Face"
    sensors = (ios / "Sensors.swift").read_text()
    app = (ios / "TK1FaceApp.swift").read_text()

    depth_fn = sensors[sensors.index("func depth()") : sensors.index("func pose()")]
    assert "SensorsState.allowsDepth(" in depth_fn, "depth() must gate trackingState via SensorsState.allowsDepth"
    assert "confidenceMap" in depth_fn and "ARConfidenceLevel.low" in depth_fn and "Float32.nan" in depth_fn
    assert depth_fn.index("age(frame)") < depth_fn.index("CVPixelBufferLockBaseAddress"), (
        "depth() must capture age(frame) before locking/copying depth buffers"
    )
    assert "age(frame)" not in depth_fn[depth_fn.index("CVPixelBufferLockBaseAddress") :], (
        "depth() must return pre-copy frameAge, not re-sample age(frame) after copying"
    )
    assert depth_fn.index("SensorsState.isFreshAge(") < depth_fn.index("CVPixelBufferLockBaseAddress"), (
        "depth() must short-circuit stale frames before locking/copying depth buffers"
    )

    sensors_state = (ios / "SensorsState.swift").read_text()
    ctrl_src = sensors_state[sensors_state.index("final class SensorsController") :]
    robot_link = (ios / "RobotLink.swift").read_text()
    run_fn = ctrl_src[ctrl_src.index("func run()") : ctrl_src.index("func didFail()")]
    assert run_fn.index("startSession()") < run_fn.index("state.finishRun(")
    assert "state.beginRun()" in run_fn

    assert "scenePhase" in app and "setForeground" in app
    assert "controller.setForeground(" in sensors
    assert "controller.sessionWasInterrupted()" in sensors
    assert "controller.sessionInterruptionEnded()" in sensors
    assert "controller.didFail()" in sensors
    assert "controller.didUpdate(" in sensors
    assert "controller.current()" in sensors
    assert "startSession: { [weak self] in self?.runSession() }" in sensors
    assert "session.run(" in sensors
    assert "responder.answer(line)" in robot_link
    assert "photoLock" in sensors, "photo() must serialize encoding to bound retained ARFrames"

    photo_fn = sensors[sensors.index("func photo()") : sensors.index("func depth()")]
    assert "autoreleasepool" in photo_fn, "photo() must drain autoreleased CVPixelBuffer/CIImage intermediates"
    assert photo_fn.index("age(frame)") < photo_fn.index("jpegRepresentation"), (
        "photo() must capture age(frame) before synchronous CoreImage JPEG encoding"
    )
    assert "age(frame)" not in photo_fn[photo_fn.index("jpegRepresentation") :], (
        "photo() must return pre-encode frameAge, not re-sample age(frame) after encoding"
    )
    assert photo_fn.index("SensorsState.captureIfFresh(") < photo_fn.index("jpegRepresentation"), (
        "photo() must gate staleness via SensorsState.captureIfFresh before encoding JPEG"
    )
    faces_fn = sensors[sensors.index("func faces()") : sensors.index("var thermal")]
    assert "SensorsState.isFreshAge(age(frame))" in faces_fn, "faces() must gate frame age like photo/depth/pose"
    line_server = (ios / "LineServer.swift").read_text()
    assert "autoreleaseFrequency: .workItem" in line_server, (
        "LineServer connection queue must drain autorelease pools per work item"
    )


@pytest.mark.slow
def test_ios_sensors_state_lifecycle_interruption_and_backoff(tmp_path) -> None:
    """SensorsState gates depth tracking states, handles failure/background/interruption recovery in both callback
    orderings without spurious restarts, applies exponential backoff, and clears interrupted on didFail."""
    _run_swift_sensors_harness(
        tmp_path,
        """
// 1. depth() trackingState gating rejects .notAvailable AND .initializing, allows others
check(!SensorsState.allowsDepth(.notAvailable), ".notAvailable must be rejected")
check(!SensorsState.allowsDepth(.initializing), ".initializing must be rejected")
check(SensorsState.allowsDepth(.limitedOther), ".limitedOther should stay allowed")
check(SensorsState.allowsDepth(.relocalizing), ".relocalizing should stay allowed")
check(SensorsState.allowsDepth(.normal), ".normal must be allowed")

// 2. fail -> inactive -> active must cancel retry, set pendingRestart, and restart on active
do {
    var s = SensorsState()
    check(s.didFail() == .retryAfter(1.0), "first active failure should schedule 1s retry")
    check(s.retryScheduled && !s.pendingRestart, "retryScheduled set after active fail")
    check(s.setForeground(false) == .cancelRetry, "backgrounding during active retry must cancel retry")
    check(!s.retryScheduled && s.pendingRestart && !s.interrupted, "backgrounding during retry must arm pendingRestart without setting interrupted")
    check(s.setForeground(true) == .restart, "returning to foreground must restart ARKit")
    check(!s.pendingRestart && s.failureCount == 0, "restart clears pendingRestart and failureCount")
}

// 3. fail -> sessionWasInterrupted -> sessionInterruptionEnded must restart on resume
do {
    var s = SensorsState()
    check(s.didFail() == .retryAfter(1.0), "active failure schedules retry")
    check(s.sessionWasInterrupted() == .cancelRetry, "interruption during retry must cancel retry")
    check(!s.retryScheduled && s.pendingRestart && s.interrupted, "interruption during retry must arm pendingRestart")
    check(s.sessionInterruptionEnded() == .restart, "interruption end must restart ARKit")
    check(!s.pendingRestart && !s.interrupted && s.failureCount == 0, "restart clears flags")
}

// 4. Fail -> interrupted -> backgrounded -> return from background recovers in EITHER callback ordering
do {
    // Ordering A: sessionInterruptionEnded arrives before setForeground(true)
    var s = SensorsState()
    _ = s.didFail()
    _ = s.sessionWasInterrupted()
    check(s.setForeground(false) == .none, "retry already cancelled on interruption")
    check(s.pendingRestart && s.interrupted && !s.inForeground, "armed while backgrounded & interrupted")
    check(s.sessionInterruptionEnded() == .none, "must wait for foreground before restarting")
    check(!s.interrupted && s.pendingRestart && s.isInterrupted, "interrupted cleared, still waiting on foreground")
    check(s.setForeground(true) == .restart, "foreground return after interruptionEnded restarts session")
    check(!s.interrupted && !s.pendingRestart && !s.isInterrupted, "recovery clears pendingRestart")
}
do {
    // Ordering B: setForeground(true) arrives before sessionInterruptionEnded
    var s = SensorsState()
    _ = s.didFail()
    _ = s.sessionWasInterrupted()
    check(s.setForeground(false) == .none, "retry already cancelled on interruption")
    check(s.setForeground(true) == .none, "must wait for sessionInterruptionEnded before restarting")
    check(s.interrupted && s.pendingRestart && s.isInterrupted, "interrupted kept until ARKit clears it")
    check(s.sessionInterruptionEnded() == .restart, "interruptionEnded in foreground restarts session")
    check(!s.interrupted && !s.pendingRestart && !s.isInterrupted, "recovery clears flags")
}

// 5. Normal inactive -> active without failure does NOT spuriously restart and does NOT leave interrupted stuck
do {
    var s = SensorsState()
    check(s.setForeground(false) == .none, "idle inactive does not cancel retry")
    check(!s.interrupted && !s.pendingRestart && s.isInterrupted, "isInterrupted reflects !inForeground only")
    check(s.setForeground(true) == .none, "active resume without failure does not restart")
    check(!s.interrupted && !s.isInterrupted, "not stuck interrupted after inactive -> active")
}

// 6. Normal interruption -> interruptionEnded without failure lets ARKit relocalize (no restart)
do {
    var s = SensorsState()
    check(s.sessionWasInterrupted() == .none, "normal interruption cancels no retry")
    check(s.interrupted && !s.pendingRestart, "normal interruption sets interrupted only")
    check(s.sessionInterruptionEnded() == .none, "interruption end lets ARKit relocalize")
    check(!s.interrupted, "interrupted cleared")
}

// 7. Exponential backoff 1 -> 2 -> 4 -> 8 -> 10 -> 10, reset on valid frame; deferred while backgrounded
do {
    var s = SensorsState()
    let expected: [TimeInterval] = [1.0, 2.0, 4.0, 8.0, 10.0, 10.0]
    for d in expected {
        check(s.didFail() == .retryAfter(d), "expected backoff \\(d)")
    }
    check(s.beginRun(), "beginRun succeeds while active")
    s.finishRun(uptime: 100.0)
    // Pre-reset normal frame inside 0.25s grace window rejected
    check(s.didUpdate(timestamp: 100.1, tracking: .normal) == (false, false), "pre-reset normal frame rejected")
    // Initializing frame clears awaitingReset and resets failureCount
    check(s.didUpdate(timestamp: 100.15, tracking: .initializing) == (true, false), "initializing frame clears awaitingReset")
    check(s.didFail() == .retryAfter(1.0), "backoff resets to 1.0 after valid frame")
    // Deferred failure while backgrounded
    _ = s.setForeground(false)
    check(s.didFail() == .deferUntilActive, "background failure defers until active")
    check(s.pendingRestart && !s.retryScheduled, "deferred failure arms pendingRestart")
}

// 8. setForeground(true) during an active ARKit interruption keeps interrupted until sessionInterruptionEnded
do {
    var s = SensorsState()
    check(s.sessionWasInterrupted() == .none, "normal interruption")
    check(s.setForeground(false) == .none, "inactive while interrupted")
    check(s.setForeground(true) == .none, "foreground during active interruption stays interrupted")
    check(s.interrupted && !s.pendingRestart && s.isInterrupted, "interrupted kept until interruption ends")
    check(s.sessionInterruptionEnded() == .none, "interruption end resumes relocalization")
    check(!s.interrupted && !s.isInterrupted, "interrupted cleared on interruptionEnded")
}
do {
    var s = SensorsState()
    check(s.didFail() == .retryAfter(1.0), "initial failure schedules retry")
    check(s.sessionWasInterrupted() == .cancelRetry, "interruption cancels retry and sets pendingRestart")
    check(s.interrupted && s.pendingRestart && s.isInterrupted, "interrupted and pendingRestart active")
    check(s.setForeground(false) == .none, "scenePhase inactive while interrupted")
    check(s.setForeground(true) == .none, "active foreground during ARKit interruption must NOT restart early")
    check(s.interrupted && s.pendingRestart && s.isInterrupted, "interrupted must stay true until interruption ends")
    check(s.sessionInterruptionEnded() == .restart, "interruption end in foreground triggers deferred restart")
    check(!s.interrupted && !s.pendingRestart && !s.isInterrupted, "state clean after restart")
}

// 9. didFail() after sessionWasInterrupted() clears interrupted so recovery never deadlocks
do {
    var s = SensorsState()
    check(s.sessionWasInterrupted() == .none, "interruption in foreground")
    check(s.didFail() == .retryAfter(1.0), "foreground didFail after interruption must schedule bounded retry")
    check(!s.interrupted && s.retryScheduled && !s.pendingRestart, "interrupted cleared and retry scheduled")
    check(s.beginRun(), "retry beginRun must succeed")
}
do {
    var s = SensorsState()
    _ = s.sessionWasInterrupted()
    _ = s.setForeground(false)
    check(s.didFail() == .deferUntilActive, "background didFail defers until foreground")
    check(!s.interrupted && s.pendingRestart && !s.retryScheduled, "didFail clears interrupted while deferring")
    check(s.setForeground(true) == .restart, "foreground return restarts without waiting for sessionInterruptionEnded")
    check(!s.interrupted && !s.pendingRestart && !s.isInterrupted, "clean state after restart")
}
do {
    var s = SensorsState()
    _ = s.setForeground(false)
    _ = s.sessionWasInterrupted()
    check(s.didFail() == .deferUntilActive, "background didFail defers until foreground")
    check(!s.interrupted && s.pendingRestart, "didFail clears interrupted")
    check(s.setForeground(true) == .restart, "foreground return restarts cleanly")
}
do {
    var s = SensorsState()
    check(s.didFail() == .retryAfter(1.0), "first fail schedules 1s")
    check(s.sessionWasInterrupted() == .cancelRetry, "interruption cancels 1s retry and sets pendingRestart")
    check(s.didFail() == .retryAfter(2.0), "second fail in foreground advances backoff to 2s")
    check(!s.interrupted && !s.pendingRestart && s.retryScheduled, "pendingRestart and retryScheduled stay mutually exclusive")
}
do {
    var s = SensorsState()
    _ = s.sessionWasInterrupted()
    check(s.didFail() == .retryAfter(1.0), "foreground didFail schedules retry")
    check(s.setForeground(false) == .cancelRetry, "backgrounding cancels retry and sets pendingRestart")
    check(s.setForeground(true) == .restart, "foreground return restarts cleanly")
}
""",
    )


@pytest.mark.slow
def test_ios_sensors_state_relocalize_freshness_and_nonfinite_timestamps(tmp_path) -> None:
    """SensorsState enforces relocalizeLimit (clearing relocalizingSince on pause/interruption/failure),
    isFreshAge bounds, captureIfFresh pre-encode age preservation, and fail-closed non-finite timestamps."""
    _run_swift_sensors_harness(
        tmp_path,
        """
// 1. Relocalize timeout triggers restart after relocalizeLimit (10s)
do {
    var s = SensorsState()
    check(s.beginRun(), "beginRun active")
    check(s.didUpdate(timestamp: 1000.0, tracking: .normal) == (false, false), "in-flight runStarted == .infinity")
    s.finishRun(uptime: 200.0)
    check(s.didUpdate(timestamp: 200.3, tracking: .relocalizing) == (true, false), "past resetWindow accepts relocalizing")
    check(s.didUpdate(timestamp: 209.9, tracking: .relocalizing) == (true, false), "within 10s relocalizeLimit")
    check(s.didUpdate(timestamp: 210.4, tracking: .relocalizing) == (true, true), "past 10s relocalizeLimit requests restart")
}

// 2. relocalizingSince is cleared on interruption, backgrounding, and failure
do {
    var s = SensorsState()
    check(s.beginRun(), "beginRun active")
    s.finishRun(uptime: 10.0)
    check(s.didUpdate(timestamp: 11.0, tracking: .normal) == (true, false), "normal frame")
    _ = s.sessionWasInterrupted()
    _ = s.sessionInterruptionEnded()
    check(s.didUpdate(timestamp: 22.1, tracking: .relocalizing) == (true, false), "initial relocalizing frame")
    _ = s.sessionWasInterrupted()
    check(s.relocalizingSince == nil, "sessionWasInterrupted clears relocalizingSince")
    _ = s.setForeground(false)
    _ = s.setForeground(true)
    _ = s.sessionInterruptionEnded()
    check(s.didUpdate(timestamp: 37.6, tracking: .relocalizing) == (true, false), "resumed relocalizing gets fresh 10s window")
    check(s.didUpdate(timestamp: 47.5, tracking: .relocalizing) == (true, false), "still within 10s of resume")
    check(s.didUpdate(timestamp: 47.7, tracking: .relocalizing) == (true, true), "restarts only after full 10s relocalizing")
}
do {
    var s = SensorsState()
    _ = s.beginRun()
    s.finishRun(uptime: 10.0)
    _ = s.didUpdate(timestamp: 11.0, tracking: .relocalizing)
    _ = s.setForeground(false)
    check(s.relocalizingSince == nil, "setForeground(false) clears relocalizingSince")
    _ = s.setForeground(true)
    check(s.didUpdate(timestamp: 30.0, tracking: .relocalizing) == (true, false), "fresh 10s window after background return")
}
do {
    var s = SensorsState()
    _ = s.beginRun()
    s.finishRun(uptime: 10.0)
    _ = s.didUpdate(timestamp: 11.0, tracking: .relocalizing)
    _ = s.didFail()
    check(s.relocalizingSince == nil, "didFail clears relocalizingSince")
}

// 3. SensorsState.isFreshAge enforces [-0.02, 0.2] s bounds fail-closed on NaN/Inf
check(SensorsState.isFreshAge(0.0), "0s age is fresh")
check(SensorsState.isFreshAge(0.2), "0.2s age boundary is fresh")
check(SensorsState.isFreshAge(-0.02), "-0.02s skew boundary is fresh")
check(!SensorsState.isFreshAge(0.2001), "past 0.2s is stale")
check(!SensorsState.isFreshAge(-0.0201), "ahead of -0.02s skew is stale")
check(!SensorsState.isFreshAge(.nan), "NaN age is stale")
check(!SensorsState.isFreshAge(.infinity), "+Inf age is stale")
check(!SensorsState.isFreshAge(-.infinity), "-Inf age is stale")

// 4. captureIfFresh preserves pre-encode age across slow encoding and skips encoding stale frames
do {
    var clock: TimeInterval = 100.01
    let frameTimestamp: TimeInterval = 100.00
    var encodeCalls = 0
    let fresh = SensorsState.captureIfFresh(age: clock - frameTimestamp) { () -> String? in
        encodeCalls += 1
        clock += 0.65
        return "jpeg-bytes"
    }
    check(encodeCalls == 1, "fresh frame must invoke encoder once")
    if case let .ready(payload, sampledAge) = fresh {
        check(payload == "jpeg-bytes", "encoded payload preserved")
        check(abs(sampledAge - 0.01) < 1e-9, "returned age must be pre-encode age (0.01), not post-encode (\\(sampledAge))")
    } else {
        check(false, "fresh frame must return .ready")
    }

    for staleAge in [0.25, 0.65, -0.05, .nan, .infinity, -.infinity] as [TimeInterval] {
        var called = false
        let res = SensorsState.captureIfFresh(age: staleAge) { () -> String? in
            called = true
            return "should-not-encode"
        }
        check(!called, "stale age \\(staleAge) must skip encoder")
        if case let .stale(returnedAge) = res {
            check(staleAge.isNaN ? returnedAge.isNaN : returnedAge == staleAge, "stale age preserved")
        } else {
            check(false, "stale age \\(staleAge) must return .stale")
        }
    }

    let failedEncode = SensorsState.captureIfFresh(age: 0.01) { () -> String? in nil }
    check(failedEncode == nil, "nil encoder result returns nil")
}

// 5. didUpdate and finishRun fail closed on non-finite timestamps/uptime (.infinity, -.infinity, .nan)
do {
    for bad in [Double.infinity, -Double.infinity, Double.nan] {
        var s = SensorsState()
        check(s.beginRun(), "beginRun active")
        check(s.didUpdate(timestamp: bad, tracking: .initializing) == (false, false), "in-flight rejects \\(bad)")
        check(s.awaitingReset && s.runStarted == .infinity && s.relocalizingSince == nil, "in-flight state preserved on \\(bad)")
    }

    var s = SensorsState()
    check(s.beginRun(), "beginRun active")
    s.finishRun(uptime: 100.0)
    for bad in [Double.infinity, -Double.infinity, Double.nan] {
        check(s.didUpdate(timestamp: bad, tracking: .relocalizing) == (false, false), "relocalizing rejects \\(bad)")
        check(s.relocalizingSince == nil, "relocalizingSince not poisoned by \\(bad)")
    }
    check(s.didUpdate(timestamp: 101.0, tracking: .relocalizing) == (true, false), "finite relocalizing starts timer")
    check(s.relocalizingSince == 101.0, "relocalizingSince set to finite 101.0")
    check(s.didUpdate(timestamp: 112.0, tracking: .relocalizing) == (true, true), "10s relocalizeLimit still fires after earlier .infinity frame")

    for bad in [Double.infinity, -Double.infinity, Double.nan] {
        var s2 = SensorsState()
        check(s2.beginRun(), "beginRun active")
        s2.finishRun(uptime: bad)
        check(s2.runStarted == .infinity && s2.awaitingReset, "finishRun(\\(bad)) fails closed")
        check(s2.didUpdate(timestamp: 200.0, tracking: .normal) == (false, false), "frames rejected after non-finite finishRun")
        s2.finishRun(uptime: 200.0)
        check(s2.didUpdate(timestamp: 200.3, tracking: .normal) == (true, false), "recovers once valid finite uptime arrives")
    }
}
""",
    )


@pytest.mark.slow
def test_ios_sensors_controller_restart_and_interrupted_responder(tmp_path) -> None:
    """SensorsController restarts strictly once on deferred interruption/foreground recovery, returns nil from
    current()/activeFrame while interrupted, and RobotResponder refuses pose with the interrupted reason."""
    _run_swift_sensors_harness(
        tmp_path,
        """
do {
    final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        var starts = 0
        var scheduledRetries = 0
        var dispatchedRestarts = 0
        var clock: TimeInterval = 100.0
        func incStarts() { lock.lock(); starts += 1; lock.unlock() }
        func incRetries() { lock.lock(); scheduledRetries += 1; lock.unlock() }
        func incDispatched() { lock.lock(); dispatchedRestarts += 1; lock.unlock() }
        func readStarts() -> Int { lock.lock(); defer { lock.unlock() }; return starts }
        func readRetries() -> Int { lock.lock(); defer { lock.unlock() }; return scheduledRetries }
        func readClock() -> TimeInterval { lock.lock(); defer { lock.unlock() }; return clock }
        func setClock(_ v: TimeInterval) { lock.lock(); clock = v; lock.unlock() }
    }

    // Fail -> sessionWasInterrupted -> sessionInterruptionEnded invokes startSession strictly once
    let c1 = Counter()
    let ctrl1 = SensorsController<String>(
        startSession: { c1.incStarts() },
        uptime: { c1.readClock() },
        scheduleRetry: { _, _ in c1.incRetries() },
        dispatchRestart: { block in c1.incDispatched(); block() }
    )
    ctrl1.run()
    check(c1.readStarts() == 1, "initial run starts session once")
    ctrl1.didFail()
    check(c1.readRetries() == 1, "active failure schedules retry")
    ctrl1.sessionWasInterrupted()
    check(c1.readStarts() == 1, "interruption does not restart")
    ctrl1.sessionInterruptionEnded()
    check(c1.readStarts() == 2, "sessionInterruptionEnded must invoke run() strictly once on .restart")
    ctrl1.sessionWasInterrupted()
    ctrl1.sessionInterruptionEnded()
    check(c1.readStarts() == 2, "normal interruption resume must not spuriously restart")

    // Fail -> setForeground(false) -> setForeground(true) invokes startSession strictly once
    let c2 = Counter()
    let ctrl2 = SensorsController<String>(
        startSession: { c2.incStarts() },
        uptime: { c2.readClock() },
        scheduleRetry: { _, _ in c2.incRetries() },
        dispatchRestart: { block in c2.incDispatched(); block() }
    )
    ctrl2.run()
    check(c2.readStarts() == 1, "initial run starts session once")
    ctrl2.didFail()
    ctrl2.setForeground(false)
    check(c2.readStarts() == 1, "backgrounding does not restart")
    ctrl2.setForeground(true)
    check(c2.readStarts() == 2, "setForeground(true) must invoke run() strictly once on .restart")
    ctrl2.setForeground(false)
    ctrl2.setForeground(true)
    check(c2.readStarts() == 2, "normal foreground return must not spuriously restart")

    // While interrupted, current() and activeFrame return nil and RobotResponder refuses pose
    c2.setClock(100.0)
    ctrl2.run()
    ctrl2.didUpdate("frame-1", timestamp: 100.5, tracking: .normal)
    check(ctrl2.current()?.frame == "frame-1", "accepted frame available while active")

    let responder = RobotResponder(
        isInterrupted: { ctrl2.isInterrupted },
        setFace: { _, _ in },
        photo: { ctrl2.current().map { ["age": 0.01, "world": $0.world] } },
        depth: { ctrl2.current().map { ["age": 0.01, "world": $0.world] } },
        pose: { ctrl2.current().map { ["tracking": "normal", "session": $0.world, "age": 0.01] } },
        battery: { 0.85 },
        thermal: { "nominal" },
        faces: { [] }
    )
    let poseReq = Data(#"{"op":"pose","id":7}"#.utf8)
    let okObj = try! JSONSerialization.jsonObject(with: responder.answer(poseReq)) as! [String: Any]
    check((okObj["ok"] as? Bool) == true, "pose succeeds while active")

    ctrl2.sessionWasInterrupted()
    check(ctrl2.isInterrupted, "interrupted after sessionWasInterrupted")
    check(ctrl2.current() == nil, "current() must return nil while interrupted")
    let refusedObj = try! JSONSerialization.jsonObject(with: responder.answer(poseReq)) as! [String: Any]
    check((refusedObj["ok"] as? Bool) == false, "pose refused while interrupted")
    check((refusedObj["reason"] as? String) == "the camera session is interrupted", "exact interrupted refusal reason")

    var stInt = SensorsState()
    stInt.interrupted = true
    check(SensorsController<String>.activeFrame(state: stInt, latest: "stale-frame", world: "w1") == nil, "activeFrame must guard !state.isInterrupted (interrupted)")
    var stBg = SensorsState()
    stBg.inForeground = false
    check(SensorsController<String>.activeFrame(state: stBg, latest: "stale-frame", world: "w1") == nil, "activeFrame must guard !state.isInterrupted (!inForeground)")
    let stOk = SensorsState()
    check(SensorsController<String>.activeFrame(state: stOk, latest: "live-frame", world: "w1")?.frame == "live-frame", "activeFrame returns live frame when active")
}
""",
        include_protocol=True,
    )


def test_phone_photo_and_depth_reject_early_stale_age_only_payload() -> None:
    """CARBON-R3-1: when Sensors.photo() or Sensors.depth() short-circuits a stale frame with {"age": frameAge}
    without running JPEG/buffer encoding, Phone.photo() and Phone.depth() report the stale-frame RuntimeError cleanly."""
    import json
    import socketserver

    from skills.phone import Phone

    class StaleOnlyHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for line in self.rfile:
                req = json.loads(line)
                reply = {"id": req["id"], "ok": True, "age": 0.55}
                self.wfile.write((json.dumps(reply) + "\n").encode())

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), StaleOnlyHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        phone = Phone("127.0.0.1", server.server_address[1])
        try:
            with pytest.raises(RuntimeError, match="0.55 s old: its camera session has stopped"):
                phone.photo()
            with pytest.raises(RuntimeError, match="0.55 s old: its camera session has stopped"):
                phone.depth()
        finally:
            phone.close()
    finally:
        server.shutdown()
        server.server_close()


def test_kinebench_run_survives_overlong_digits_and_deep_nesting(tmp_path, monkeypatch) -> None:
    """OPUS-R3-1 & CARBON-R4-1: hostile model output (4301-digit finish answer or deep nesting) must never abort
    kinebench.__main__.run() or turn model misses into unscored harness errors; every seed must receive the hostile
    payload, be scored with error=None and success=False, parse as strict JSON, and write summary.md."""
    import json
    from types import SimpleNamespace

    from kinebench import __main__ as runner
    from kinebench.agents import ChatCompletionsAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    class OneShotChat:
        def __init__(self, payload: str) -> None:
            self.payload = payload
            self.payload_turns = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **request):
            # Each episode starts with [system, user]; deliver the hostile tool call on turn 1 of every seed.
            if len(request["messages"]) == 2:
                self.payload_turns += 1
                call = SimpleNamespace(id="c1", function=SimpleNamespace(name="finish", arguments=self.payload))
                msg = SimpleNamespace(
                    tool_calls=[call],
                    model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                    usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
                )
            msg = SimpleNamespace(
                tool_calls=[], model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"}
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
            )

    payloads = [
        ("digits", json.dumps({"answer": "1" * 4301})),
        ("deep_80", '{"answer": ' + "[" * 80 + "]" * 80 + "}"),
        ("deep_9994", '{"answer": ' + "[" * 9994 + "]" * 9994 + "}"),
        ("deep_9996", '{"answer": ' + "[" * 9996 + "]" * 9996 + "}"),
    ]
    for label, payload in payloads:
        out_dir = tmp_path / label
        chat = OneShotChat(payload)
        monkeypatch.setattr(
            runner.agents,
            "make",
            lambda _spec, c=chat: ChatCompletionsAgent("fake", "openai", client=c),
        )
        ep_path = runner.run("openai:fake", ["count"], [0, 1], out_dir)
        assert chat.payload_turns == 2, (label, chat.payload_turns)
        lines = ep_path.read_text().splitlines()
        assert len(lines) == 2, (label, len(lines))
        for seed_idx, line in enumerate(lines):
            row = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            assert row["seed"] == seed_idx, (label, row)
            assert row["error"] is None, (label, row)
            assert row["success"] is False, (label, row)
            assert row["tool_calls"] == 1 and len(row["calls"]) == 1, (label, row)
            if label == "digits":
                assert row["finished"] is True, (label, row)
                assert row["stop"] == "finish", (label, row)
                assert row["answer"] == "1" * 4301, (label, row)
                assert row["calls"][0]["error"] is False, (label, row)
            else:
                assert row["finished"] is False, (label, row)
                assert row["calls"][0]["error"] is True, (label, row)
                assert "not valid json" in row["calls"][0]["reply"].lower(), (label, row)
                assert row["calls"][0]["arguments"] == {}, (label, row)
        assert (ep_path.parent / "summary.md").exists(), label

    # Pre-parsed Python container path (ClaudeAgent / direct Episode.call): depth 80 and depth 1500 must be rejected
    # cleanly without RecursionError or setting finished=True.
    for depth in (80, 1500):
        nested: object = "x"
        for i in range(depth):
            nested = {"k": nested} if i % 2 == 0 else [nested]
        ep = Episode(TASKS["count"], seed=0)
        try:
            blocks = ep.call("finish", {"answer": nested})
            assert not ep.finished, depth
            assert len(ep.calls) == 1 and ep.calls[0].error is True, (depth, ep.calls)
            assert "not valid json" in blocks[0].text.lower(), (depth, blocks)
            assert "not valid json" in ep.calls[0].reply.lower(), (depth, ep.calls[0].reply)
            assert ep.calls[0].arguments == {}, (depth, ep.calls[0].arguments)
            record = ep.record(TASKS["count"].score(ep), "claude-test", {"stop": "end_turn"})
            strict = json.dumps(record, allow_nan=False)
            parsed = json.loads(strict, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            assert parsed["error"] is None and parsed["success"] is False and parsed["finished"] is False
        finally:
            ep.close()


def test_kinebench_cli_rejects_unknown_task_id_before_running(tmp_path, monkeypatch) -> None:
    """OPUS-R3-2: `kinebench run --tasks count,typo` must fail upfront with argparse exit code 2
    and create no run folder."""
    import sys

    from kinebench import __main__ as runner

    out_dir = tmp_path / "runs"
    monkeypatch.setattr(
        sys, "argv", ["kinebench", "run", "--agent", "null", "--tasks", "count,typo", "--seeds", "1", "--out", str(out_dir)]
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_tilt_and_kinebench_scorers_fail_closed_on_non_finite_state(monkeypatch) -> None:
    """NEON-R4-1 & CARBON-R4-2: SimRobot.tilt() and KineBench helpers/scorers (_lifted, _upright, _on_pad,
    _disturbed, _pick_named_score, _place_score, _sort_score, _walk_score, _walk_and_pick_score) must fail
    closed on NaN, +Inf, and -Inf in positions, xmat, qvel, tilt, or distances."""
    import math

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS, _disturbed, _lifted, _on_pad, _upright

    non_finite = (math.nan, math.inf, -math.inf)

    # 1. SimRobot.tilt() must return NaN whenever any entry of base.xmat is non-finite (never clip +inf -> 0.0)
    sim = SimRobot()
    try:
        orig_xmat = sim.data.body("base").xmat.copy()
        for idx in (8, 0):
            for bad in non_finite:
                sim.data.body("base").xmat[:] = orig_xmat
                sim.data.body("base").xmat[idx] = bad
                assert math.isnan(sim.tilt()), (idx, bad, sim.tilt())
    finally:
        sim.close()

    # 2. _lifted, _upright, _disturbed, and _pick_named_score on pick-named
    ep = Episode(TASKS["pick-named"], seed=0)
    try:
        TASKS["pick-named"].oracle(ep)
        baseline = TASKS["pick-named"].score(ep)
        assert baseline.success and baseline.score == 1.0, baseline
        items = ep.setup.truth["items"]
        target = ep.setup.truth["target"]
        distractor = next(i for i in items if i.name != target.name)
        assert _lifted(ep, target) is True
        assert _upright(ep, target.name) is True
        assert _disturbed(ep, items, {target.name}) == []

        for bad in non_finite:
            # Target prop_position non-finite -> _lifted False and score (False, 0.0)
            with monkeypatch.context() as patch:
                patch.setattr(
                    ep.sim,
                    "prop_position",
                    lambda name, b=bad, orig=ep.sim.prop_position: (
                        np.array([math.nan, 0.0, b]) if name == target.name else orig(name)
                    ),
                )
                assert _lifted(ep, target) is False, bad
                res = TASKS["pick-named"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)

            # Distractor prop_position non-finite -> _disturbed flags it and score (False, 0.0)
            with monkeypatch.context() as patch:
                patch.setattr(
                    ep.sim,
                    "prop_position",
                    lambda name, b=bad, orig=ep.sim.prop_position: (
                        np.array([b, 0.0, 0.0]) if name == distractor.name else orig(name)
                    ),
                )
                assert distractor.label in _disturbed(ep, items, {target.name}), bad
                res = TASKS["pick-named"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)

            # Target and distractor xmat non-finite (both xmat[8] and xmat[0])
            for body_name in (target.name, distractor.name):
                saved = ep.sim.data.body(body_name).xmat.copy()
                try:
                    for idx in (8, 0):
                        ep.sim.data.body(body_name).xmat[:] = saved
                        ep.sim.data.body(body_name).xmat[idx] = bad
                        assert _upright(ep, body_name) is False, (body_name, idx, bad)
                        if body_name == distractor.name:
                            assert distractor.label in _disturbed(ep, items, {target.name})
                        res = TASKS["pick-named"].score(ep)
                        assert not res.success and res.score == 0.0, (body_name, idx, bad, res)
                finally:
                    ep.sim.data.body(body_name).xmat[:] = saved

            # Non-finite base_position, base.xmat, and target angular qvel
            with monkeypatch.context() as patch:
                patch.setattr(ep.sim, "base_position", lambda b=bad: np.array([b, 0.0, 0.5]))
                res = TASKS["pick-named"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)

            saved_base = ep.sim.data.body("base").xmat.copy()
            saved_qvel = ep.sim.data.joint(target.name).qvel.copy()
            try:
                ep.sim.data.body("base").xmat[8] = bad
                res = TASKS["pick-named"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint(target.name).qvel[3] = bad
                res = TASKS["pick-named"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            finally:
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint(target.name).qvel[:] = saved_qvel
    finally:
        ep.close()

    # 3. _on_pad and _place_score on place-on-pad
    ep = Episode(TASKS["place-on-pad"], seed=0)
    try:
        TASKS["place-on-pad"].oracle(ep)
        baseline = TASKS["place-on-pad"].score(ep)
        assert baseline.success and baseline.score == 1.0, baseline
        item, pad = ep.setup.truth["item"], ep.setup.truth["pad"]
        assert _on_pad(ep, item, pad) is True

        saved_xmat = ep.sim.data.body(item.name).xmat.copy()
        saved_qvel = ep.sim.data.joint(item.name).qvel.copy()
        for bad in non_finite:
            with monkeypatch.context() as patch:
                patch.setattr(ep.sim, "prop_position", lambda _name, b=bad: np.array([b, 0.0, 0.0]))
                assert _on_pad(ep, item, pad) is False, bad
                res = TASKS["place-on-pad"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            try:
                for idx in (8, 0):
                    ep.sim.data.body(item.name).xmat[:] = saved_xmat
                    ep.sim.data.body(item.name).xmat[idx] = bad
                    assert _on_pad(ep, item, pad) is False, (idx, bad)
                    res = TASKS["place-on-pad"].score(ep)
                    assert not res.success and res.score == 0.0, (idx, bad, res)
                ep.sim.data.body(item.name).xmat[:] = saved_xmat
                for dof in (0, 3):  # linear and angular velocity components
                    ep.sim.data.joint(item.name).qvel[:] = saved_qvel
                    ep.sim.data.joint(item.name).qvel[dof] = bad
                    assert _on_pad(ep, item, pad) is False, (dof, bad)
                    res = TASKS["place-on-pad"].score(ep)
                    assert not res.success and res.score == 0.0, (dof, bad, res)
            finally:
                ep.sim.data.body(item.name).xmat[:] = saved_xmat
                ep.sim.data.joint(item.name).qvel[:] = saved_qvel
    finally:
        ep.close()

    # 4. _walk_and_pick_score and _walk_score without monkeypatching sim.tilt
    ep = Episode(TASKS["walk-and-pick"], seed=0)
    try:
        TASKS["walk-and-pick"].oracle(ep)
        baseline = TASKS["walk-and-pick"].score(ep)
        assert baseline.success and baseline.score == 1.0, baseline
        target = ep.setup.truth["target"]
        saved_base = ep.sim.data.body("base").xmat.copy()
        saved_qvel = ep.sim.data.joint(target.name).qvel.copy()
        for bad in non_finite:
            try:
                for idx in (8, 0):
                    ep.sim.data.body("base").xmat[:] = saved_base
                    ep.sim.data.body("base").xmat[idx] = bad
                    res = TASKS["walk-and-pick"].score(ep)
                    assert not res.success and res.score == 0.0, (idx, bad, res)
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint(target.name).qvel[3] = bad
                res = TASKS["walk-and-pick"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            finally:
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint(target.name).qvel[:] = saved_qvel

            with monkeypatch.context() as patch:
                patch.setattr(ep.sim, "base_position", lambda b=bad: np.array([b, 0.0, 0.5]))
                res = TASKS["walk-and-pick"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            with monkeypatch.context() as patch:
                patch.setattr(
                    ep.sim,
                    "prop_position",
                    lambda name, b=bad: (
                        np.array([math.nan, math.nan, b]) if name == target.name else np.array([math.nan] * 3)
                    ),
                )
                res = TASKS["walk-and-pick"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
    finally:
        ep.close()

    ep = Episode(TASKS["walk-to-ball"], seed=0)
    try:
        TASKS["walk-to-ball"].oracle(ep)
        baseline = TASKS["walk-to-ball"].score(ep)
        assert baseline.success and baseline.score == 1.0, baseline
        saved_base = ep.sim.data.body("base").xmat.copy()
        saved_qvel = ep.sim.data.joint("ball").qvel.copy()
        for bad in non_finite:
            try:
                for idx in (8, 0):
                    ep.sim.data.body("base").xmat[:] = saved_base
                    ep.sim.data.body("base").xmat[idx] = bad
                    res = TASKS["walk-to-ball"].score(ep)
                    assert not res.success and res.score == 0.0, (idx, bad, res)
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint("ball").qvel[3] = bad
                res = TASKS["walk-to-ball"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            finally:
                ep.sim.data.body("base").xmat[:] = saved_base
                ep.sim.data.joint("ball").qvel[:] = saved_qvel
    finally:
        ep.close()

    # 5. _sort_score fails closed to Score(False, 0.0) when one item blows up (no partial 0.5 credit)
    ep = Episode(TASKS["sort-two"], seed=0)
    try:
        TASKS["sort-two"].oracle(ep)
        baseline = TASKS["sort-two"].score(ep)
        assert baseline.success and baseline.score == 1.0, baseline
        second = ep.setup.truth["items"][1]
        saved_qvel = ep.sim.data.joint(second.name).qvel.copy()
        for bad in non_finite:
            try:
                ep.sim.data.joint(second.name).qvel[3] = bad
                res = TASKS["sort-two"].score(ep)
                assert not res.success and res.score == 0.0, (bad, res)
            finally:
                ep.sim.data.joint(second.name).qvel[:] = saved_qvel
    finally:
        ep.close()


def test_sim_actuator_guards_non_finite_state_and_survives_control_loop_tick() -> None:
    """CARBON-R4-3: SimActuator.output_torque(), heat(), and CAN frame handlers must never latch permanent NaN
    winding temperature or crash LocalBus.send() / SafeRobot.command() / ControlLoop.tick() uncaught; injecting NaN
    into physics state must transition Supervisor cleanly to Mode.DAMPING."""
    import math

    from lowlevel.control import ControlLoop
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from lowlevel.safety import Mode as SafetyMode
    from sim.actuator import AMBIENT_C
    from spec.actuators import RS03
    from spec.robot import STAND

    non_finite = (math.nan, math.inf, -math.inf)

    # 1. Direct SimActuator.output_torque() fails closed to 0.0 + RESET on any non-finite state/command/param
    for bad in non_finite:
        for attr in ("position", "velocity", "zero_offset", "strength", "torque_limit", "bus_voltage", "can_timeout"):
            node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, command=rs.Command(0.5, 0.0, 50.0, 2.0, 1.0))
            setattr(node, attr, bad)
            out = node.output_torque(0.01)
            assert out == 0.0 and node.applied_torque == 0.0 and node.mode == rs.Mode.RESET, (attr, bad, out, node)

        for cmd_field in ("position", "velocity", "kp", "kd", "torque"):
            cmd = rs.Command(0.5, 0.0, 50.0, 2.0, 1.0)
            bad_cmd = rs.Command(**{**cmd.__dict__, cmd_field: bad})
            node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, command=bad_cmd)
            out = node.output_torque(0.01)
            assert out == 0.0 and node.applied_torque == 0.0 and node.mode == rs.Mode.RESET, (cmd_field, bad, out)

        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, command=rs.Command(0.5, 0.0, 50.0, 2.0, 1.0))
        out = node.output_torque(bad)
        assert out == 0.0 and node.applied_torque == 0.0 and node.mode == rs.Mode.RESET, ("now", bad, out)

    # 2. SimActuator.heat() never poisons temperature to NaN/Inf on non-finite/negative dt or non-finite/huge torque
    for bad_dt in (*non_finite, -0.01):
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, applied_torque=10.0, temperature=40.0)
        node.heat(bad_dt)
        assert node.temperature == 40.0 and node.mode == rs.Mode.RESET and node.applied_torque == 0.0, (bad_dt, node)

    for bad_torque in (*non_finite, 1e200):
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, applied_torque=bad_torque, temperature=40.0)
        node.heat(0.002)
        assert node.temperature == 40.0 and node.mode == rs.Mode.RESET and node.applied_torque == 0.0, (bad_torque, node)

    # 3. CAN frame handling (CONTROL, ENABLE, STOP, SET_ZERO, WRITE_PARAM, READ_PARAM) never raises on non-finite state
    ctrl_frame = rs.control(11, rs.Command(0.0, 0.0, 0.0, 0.0, 0.0), RS03.can)
    enable_frame = rs.enable(HOST_CAN_ID, 11)
    stop_frame = rs.stop(HOST_CAN_ID, 11)
    zero_frame = rs.set_zero(HOST_CAN_ID, 11)
    read_vbus = rs.read_param(HOST_CAN_ID, 11, rs.Param.VBUS)
    read_pos = rs.read_param(HOST_CAN_ID, 11, rs.Param.MECH_POS)

    for bad in non_finite:
        for attr in ("position", "velocity", "applied_torque", "temperature"):
            for frame_name, frame in (
                ("ctrl", ctrl_frame),
                ("enable", enable_frame),
                ("stop", stop_frame),
                ("zero", zero_frame),
            ):
                node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN)
                setattr(node, attr, bad)
                assert node.handle(frame) == [] and node.mode == rs.Mode.RESET, (frame_name, attr, bad)
                assert node.zero_offset == 0.0, (frame_name, attr, bad)
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, bus_voltage=bad)
        assert node.handle(read_vbus) == [] and node.mode == rs.Mode.RESET, ("vbus", bad)
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, position=bad)
        assert node.handle(read_pos) == [] and node.mode == rs.Mode.RESET, ("mech_pos", bad)

    # 4. End-to-end LEGS repro: NaN in sim.data.qvel transitions Supervisor to Mode.DAMPING without raising or NaN temp
    sim = SimRobot()
    try:
        loop = ControlLoop(sim, OnnxPolicy(DEFAULT_POLICY))
        loop.start()
        assert loop.stand() is None
        loop.run(0.5)
        sim.data.qvel[sim._dof["left_knee"]] = math.nan
        loop.tick()
        for _ in range(25):
            if loop.robot.supervisor.mode == SafetyMode.DAMPING:
                break
            loop.tick()
        assert loop.robot.supervisor.mode == SafetyMode.DAMPING, loop.robot.supervisor.reason
        assert sim.actuators["left_knee"].mode == rs.Mode.RESET
        assert all(math.isfinite(n.temperature) and n.temperature >= AMBIENT_C - 1.0 for n in sim.actuators.values())
    finally:
        sim.close()

    # 5. End-to-end STAND repro: non-finite actuator state during LocalBus.send() never crashes SafeRobot.command()
    #    and trips Supervisor cleanly to Mode.DAMPING even without IMU tilt.
    sim = SimRobot(body=STAND)
    try:
        loop = ControlLoop(sim, None)
        loop.start()
        assert loop.stand() is None
        loop.run(0.2)
        node = sim.actuators["left_shoulder_pitch"]
        node.temperature = math.nan
        for _ in range(25):
            loop.tick()
            if loop.robot.supervisor.mode == SafetyMode.DAMPING:
                break
        assert loop.robot.supervisor.mode == SafetyMode.DAMPING, loop.robot.supervisor.reason
        assert node.mode == rs.Mode.RESET
    finally:
        sim.close()


def test_kinebench_cli_seeds_run_validation_and_fallback_settings_sanitization(tmp_path, monkeypatch) -> None:
    """NEON-R4-3 & CARBON-R4-5: CLI must reject --seeds <= 0 with exit code 2 for validate and run,
    run() must validate unknown/empty task_ids before creating any output directory, and _fallback_record()
    must sanitize hostile agent.settings so json.dumps(..., allow_nan=False) never raises."""
    import json
    import math
    import sys

    from kinebench import __main__ as runner

    # 1. CLI rejects --seeds <= 0 for both validate and run (exit code 2, no folder created)
    for bad_seeds in ("0", "-1", "-5"):
        monkeypatch.setattr(sys, "argv", ["kinebench", "validate", "--seeds", bad_seeds])
        with pytest.raises(SystemExit) as exc:
            runner.main()
        assert exc.value.code == 2, bad_seeds

        out_dir = tmp_path / f"cli_seeds_{bad_seeds}"
        monkeypatch.setattr(
            sys,
            "argv",
            ["kinebench", "run", "--agent", "null", "--tasks", "count", "--seeds", bad_seeds, "--out", str(out_dir)],
        )
        with pytest.raises(SystemExit) as exc:
            runner.main()
        assert exc.value.code == 2, bad_seeds
        assert not out_dir.exists() or list(out_dir.iterdir()) == []

    # 2. Direct runner.run() validates unknown/empty task_ids (and empty seeds) before creating output folder
    for label, bad_tasks, seeds in (
        ("unknown", ["typo"], [0]),
        ("mixed_unknown", ["count", "typo"], [0]),
        ("empty_tasks", [], [0]),
        ("empty_seeds", ["count"], []),
    ):
        out_dir = tmp_path / f"api_{label}"
        with pytest.raises(ValueError):
            runner.run("null", bad_tasks, seeds, out_dir)
        assert not out_dir.exists() or list(out_dir.iterdir()) == [], label

    # 3. _fallback_record() and runner.run() sanitize hostile settings (NaN, 10**5000, cyclic, broken __str__, non-dict)
    class BrokenStr:
        def __str__(self) -> str:
            raise RuntimeError("boom str")

    cyclic: dict = {}
    cyclic["self"] = cyclic

    hostile_settings = [
        ("nan", {"effort": "high", "temp": math.nan}, {"effort": "high", "temp": None}),
        ("big_int", {"seed_id": 10**5000}, {}),
        ("cyclic", cyclic, {}),
        ("broken_str", {"obj": BrokenStr()}, {}),
        ("non_dict", "not-a-dict", {}),
    ]

    for label, raw_settings, expected_settings in hostile_settings:
        rec = runner._fallback_record("count", 0, "bad-agent", raw_settings, "simulated error")
        encoded = json.dumps(rec, allow_nan=False)
        parsed = json.loads(encoded, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["settings"] == expected_settings, (label, parsed["settings"])

        class CrashingAgent:
            name = f"crash-{label}"
            settings = raw_settings

            def run(self, _episode):
                raise RuntimeError("agent boom")

        out_dir = tmp_path / f"fallback_{label}"
        with monkeypatch.context() as patch:
            patch.setattr(runner.agents, "make", lambda _spec, cls=CrashingAgent: cls())
            # Force score() to also raise on nan/big_int/cyclic so run_one hits _fallback_record directly,
            # and verify runner.run() still writes strict JSONL and summary.md without raising.
            orig_task = runner.TASKS["count"]
            patch.setitem(
                runner.TASKS,
                "count",
                type(orig_task)(
                    orig_task.id,
                    orig_task.summary,
                    orig_task.setup,
                    lambda _ep: (_ for _ in ()).throw(RuntimeError("score boom")),
                    orig_task.oracle,
                ),
            )
            ep_path = runner.run(f"crash-{label}", ["count"], [0], out_dir)
        lines = ep_path.read_text().splitlines()
        assert len(lines) == 1, (label, lines)
        row = json.loads(lines[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert row["error"] and row["stop"] == "error", (label, row)
        assert row["settings"] == expected_settings, (label, row)
        assert (ep_path.parent / "summary.md").exists(), label

    # NEON-R5-1: BigIntSettingsAgent with real usage + finish call must produce strict JSON from BOTH run_one() and
    # run(), preserving usage and calls, and NonDictSettingsAgent must complete run() and write summary.md.
    class BigIntSettingsAgent:
        name = "bigint-settings"
        settings = {"seed_id": 10**5000}

        def run(self, episode):
            episode.call("finish", {"answer": "2"})
            return {"stop": "finish", "input_tokens": 321, "output_tokens": 99}

    rec_one = runner.run_one(BigIntSettingsAgent(), "count", 0)
    parsed_one = json.loads(
        json.dumps(rec_one, allow_nan=False),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    assert parsed_one["settings"] == {}, parsed_one
    assert parsed_one["usage"]["input_tokens"] == 321 and parsed_one["usage"]["output_tokens"] == 99, parsed_one
    assert parsed_one["tool_calls"] == 1 and len(parsed_one["calls"]) == 1, parsed_one
    assert parsed_one["calls"][0]["tool"] == "finish", parsed_one

    out_dir = tmp_path / "fallback_json_dumps"
    with monkeypatch.context() as patch:
        patch.setattr(runner.agents, "make", lambda _spec: BigIntSettingsAgent())
        ep_path = runner.run("bigint-settings", ["count"], [0], out_dir)
    lines = ep_path.read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert row["settings"] == {}, row
    assert row["usage"]["input_tokens"] == 321 and row["usage"]["output_tokens"] == 99, row
    assert row["tool_calls"] == 1 and len(row["calls"]) == 1 and row["calls"][0]["tool"] == "finish", row
    assert (ep_path.parent / "summary.md").exists()

    class NonDictSettingsAgent:
        name = "nondict-settings"
        settings = "not-a-dict"

        def run(self, episode):
            episode.call("finish", {"answer": "2"})
            return {"stop": "finish", "input_tokens": 10, "output_tokens": 5}

    out_nondict = tmp_path / "nondict_settings"
    with monkeypatch.context() as patch:
        patch.setattr(runner.agents, "make", lambda _spec: NonDictSettingsAgent())
        ep_nondict = runner.run("nondict-settings", ["count"], [0], out_nondict)
    row_nd = json.loads(ep_nondict.read_text().splitlines()[0])
    assert row_nd["error"] is None and row_nd["settings"] == {}, row_nd
    assert (ep_nondict.parent / "summary.md").exists()


def test_opus_r4_1_2_3_validate_error_fallback_usage_count_digits_and_cache_chmod(tmp_path, monkeypatch) -> None:
    """OPUS-R4-1, OPUS-R4-2, OPUS-R4-3:
    1. `kinebench validate` returns 1 when the null run's scorer crashes (even though success is False).
    2. `run_one()` fallback preserves token `usage` and `calls` when `task.score()` raises.
    3. Direct `_count_score` rejects 4301-digit answers as Score(False, 0.0) without raising ValueError.
    4. `_save_reach_cache` never chmods an already-existing parent directory (e.g., 0o755 /tmp)."""
    import os
    import stat
    import sys
    from types import SimpleNamespace

    from kinebench import __main__ as runner
    from kinebench import tasks as kb_tasks

    # 1. Direct _count_score on 4301-digit answer returns Score(False, 0.0) without raising ValueError (OPUS-R4-2).
    ep_big = SimpleNamespace(setup=SimpleNamespace(truth={"answer": 2}), answer="1" * 4301)
    scored_big = kb_tasks._count_score(ep_big)  # type: ignore[arg-type]
    assert scored_big.success is False and scored_big.score == 0.0

    # 2. run_one() fallback preserves token usage and tool calls when score() crashes (OPUS-R4-1 / OPUS-R4-2).
    orig_task = kb_tasks.TASKS["count"]

    class UsageAgent:
        name = "usage-agent"
        settings = {"effort": "high"}

        def run(self, episode):
            episode.call("finish", {"answer": "2"})
            return {"stop": "finish", "input_tokens": 123, "output_tokens": 45}

    crashing_task = type(orig_task)(
        orig_task.id,
        orig_task.summary,
        orig_task.setup,
        lambda _ep: (_ for _ in ()).throw(RuntimeError("scorer crash")),
        orig_task.oracle,
    )
    with monkeypatch.context() as patch:
        patch.setitem(kb_tasks.TASKS, "count", crashing_task)
        row = runner.run_one(UsageAgent(), "count", 0)
    assert row["error"] and "scorer crash" in row["error"]
    assert row["usage"]["input_tokens"] == 123 and row["usage"]["output_tokens"] == 45
    assert row["tool_calls"] == 1 and len(row["calls"]) == 1 and row["calls"][0]["tool"] == "finish"

    # 3. `kinebench validate` returns 1 (never 0) when null's scorer crashes (OPUS-R4-1).
    calls = {"n": 0}

    def _score_crash_on_null(ep):
        calls["n"] += 1
        if calls["n"] == 2:  # 1st call is oracle, 2nd is null
            raise RuntimeError("null scorer boom")
        return orig_task.score(ep)

    flaky_task = type(orig_task)(
        orig_task.id,
        orig_task.summary,
        orig_task.setup,
        _score_crash_on_null,
        orig_task.oracle,
    )
    with monkeypatch.context() as patch:
        patch.setattr(runner, "TASKS", {"count": flaky_task})
        patch.setattr(sys, "argv", ["kinebench", "validate", "--seeds", "1"])
        assert runner.main() == 1

    # 4. _save_reach_cache never chmods an already-existing parent directory (e.g. 0o755) to 0o700 (OPUS-R4-3).
    existing_dir = tmp_path / "shared_cache_dir"
    existing_dir.mkdir(mode=0o755)
    os.chmod(existing_dir, 0o755)
    monkeypatch.setenv("TK1_REACH_CACHE_DIR", str(existing_dir))
    cache_file = existing_dir / "reach.json"
    kb_tasks._save_reach_cache(cache_file, {"0,0,0": True})
    assert cache_file.exists()
    assert stat.S_IMODE(existing_dir.stat().st_mode) == 0o755
    assert stat.S_IMODE(cache_file.stat().st_mode) == 0o600


def test_kinebench_r5_strict_json_usage_error_preservation_and_non_finite_clock(tmp_path, monkeypatch) -> None:
    """NEON-R5-1 & CARBON-R5-2:
    1. run_one() and run() emit strict JSON and preserve AgentError, usage, and calls under hostile settings/usage.
    2. run()'s defense-in-depth fallback preserves error, usage, and already-serialized dict calls.
    3. report() handles non-dict settings/usage in JSONL without crashing.
    4. _BudgetSteppingLink and Episode.done fail closed on non-finite sim.data.time (NaN/+Inf/-Inf)."""
    import json
    import math

    from kinebench import __main__ as runner
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS
    from skills.robot import Cancelled

    class HostileSettingsWithUsageAgent:
        name = "hostile-usage"
        settings = {"effort": "high", "seed_id": 10**5000}

        def run(self, episode):
            episode.call("get_status", {})
            raise runner.agents.AgentError(
                "the response was cut off at max_tokens (64000)",
                {"stop": "max_tokens", "input_tokens": 999, "output_tokens": 111, "huge": 10**5000},
            )

    rec_one = runner.run_one(HostileSettingsWithUsageAgent(), "count", 0)
    strict_one = json.loads(
        json.dumps(rec_one, allow_nan=False),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    assert strict_one["error"] == "the response was cut off at max_tokens (64000)", strict_one
    assert strict_one["stop"] == "error", strict_one
    assert strict_one["settings"] == {"effort": "high"}, strict_one
    assert strict_one["usage"]["input_tokens"] == 999 and strict_one["usage"]["output_tokens"] == 111, strict_one
    assert strict_one["tool_calls"] == 1 and len(strict_one["calls"]) == 1, strict_one
    assert strict_one["calls"][0]["tool"] == "get_status", strict_one

    out_hostile = tmp_path / "hostile_usage"
    with monkeypatch.context() as patch:
        patch.setattr(runner.agents, "make", lambda _spec: HostileSettingsWithUsageAgent())
        ep_path = runner.run("hostile-usage", ["count"], [0], out_hostile)
    row = json.loads(ep_path.read_text().splitlines()[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert row["error"] == "the response was cut off at max_tokens (64000)", row
    assert row["usage"]["input_tokens"] == 999 and row["usage"]["output_tokens"] == 111, row
    assert row["tool_calls"] == 1 and len(row["calls"]) == 1 and row["calls"][0]["tool"] == "get_status", row
    assert (ep_path.parent / "summary.md").exists()

    # Defense-in-depth: run()'s json.dumps fallback preserves prior error, usage, and serialized dict calls.
    out_fallback = tmp_path / "run_fallback_preserves"
    with monkeypatch.context() as patch:
        patch.setattr(runner.agents, "make", lambda _spec: HostileSettingsWithUsageAgent())
        patch.setattr(
            runner,
            "run_one",
            lambda *_a, **_k: {
                "task": "count",
                "seed": 0,
                "agent": "hostile-usage",
                "settings": {"seed_id": 10**5000},
                "error": "prior AgentError",
                "stop": "error",
                "success": False,
                "score": 0.0,
                "detail": "prior AgentError",
                "tool_calls": 1,
                "robot_seconds": 0.0,
                "usage": {"stop": "max_tokens", "input_tokens": 777, "output_tokens": 88},
                "calls": [{"tool": "get_status", "arguments": {"a": 1}, "reply": "ok", "t": 0.05, "error": False}],
            },
        )
        ep_fb = runner.run("hostile-usage", ["count"], [0], out_fallback)
    row_fb = json.loads(ep_fb.read_text().splitlines()[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert row_fb["error"] == "prior AgentError", row_fb
    assert row_fb["usage"]["input_tokens"] == 777 and row_fb["usage"]["output_tokens"] == 88, row_fb
    assert row_fb["tool_calls"] == 1 and len(row_fb["calls"]) == 1, row_fb
    assert row_fb["calls"][0]["tool"] == "get_status" and row_fb["calls"][0]["arguments"] == {"a": 1}, row_fb

    # CARBON-R9-1 / NEON-R9-1: report() and load() reject non-dict settings/usage with path:lineno ValueError
    # (never silently collapsing malformed settings to "none") while accepting legacy records with settings=None/usage=None.
    bad_meta = tmp_path / "bad_meta.jsonl"
    bad_meta.write_text(
        json.dumps(
            {
                "task": "count",
                "seed": 0,
                "agent": "legacy-agent",
                "settings": "not-a-dict",
                "error": None,
                "stop": "finish",
                "success": False,
                "usage": "not-a-dict",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match=f"{bad_meta.name}:1:"):
        runner.report([bad_meta])
    legacy_null = tmp_path / "legacy_null.jsonl"
    legacy_null.write_text(
        json.dumps(
            {
                "task": "count",
                "seed": 0,
                "agent": "legacy-agent",
                "settings": None,
                "error": None,
                "stop": "finish",
                "success": False,
                "usage": None,
            }
        )
        + "\n"
    )
    table = runner.report([legacy_null])
    assert "legacy-agent" in table and "| none |" in table, table

    # _BudgetSteppingLink and Episode.done fail closed on non-finite sim.data.time.
    for bad_t in (math.nan, math.inf, -math.inf):
        ep = Episode(TASKS["count"], seed=0)
        try:
            ep.sim.data.time = bad_t
            assert ep.done is True, bad_t
            status = ep._link.call("status")
            assert isinstance(status, dict) and ep._link.exhausted is True, (bad_t, status)
            ep._link._should_cancel = lambda: True
            with pytest.raises(Cancelled):
                ep._link.call("status")
            assert ep.stop({"stop": "end_turn"}, None) == "time", bad_t
            rec = ep.record(TASKS["count"].score(ep), "clock-test", {"stop": "end_turn"})
            strict = json.loads(json.dumps(rec, allow_nan=False), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            assert strict["success"] is False and strict["score"] == 0.0 and math.isfinite(strict["robot_seconds"]), strict
        finally:
            ep.close()


def test_kinebench_r5_scorers_fail_closed_on_robot_qpos_qvel_count_and_collapsed_height() -> None:
    """CARBON-R5-1: All KineBench scorers (_count_score, STAND tasks, and LEGS tasks) must fail closed on
    non-finite robot qpos/qvel/clock and on vertically collapsed base_height (< 0.28 m) in walk tasks."""
    import math

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    non_finite = (math.nan, math.inf, -math.inf)

    # 1. _count_score fails closed on non-finite base.xmat, item qvel, robot qpos/qvel, or sim clock.
    ep_c = Episode(TASKS["count"], seed=0)
    try:
        TASKS["count"].oracle(ep_c)
        assert TASKS["count"].score(ep_c).success is True
        saved_xmat = ep_c.sim.data.body("base").xmat.copy()
        saved_qpos = ep_c.sim.data.qpos.copy()
        saved_qvel = ep_c.sim.data.qvel.copy()
        saved_time = float(ep_c.sim.data.time)
        first_item = ep_c.setup.truth["items"][0].name
        for bad in non_finite:
            try:
                ep_c.sim.data.body("base").xmat[8] = bad
                res = TASKS["count"].score(ep_c)
                assert not res.success and res.score == 0.0, ("count xmat", bad, res)
                ep_c.sim.data.body("base").xmat[:] = saved_xmat

                ep_c.sim.data.joint(first_item).qvel[0] = bad
                res = TASKS["count"].score(ep_c)
                assert not res.success and res.score == 0.0, ("count item qvel", bad, res)
                ep_c.sim.data.qvel[:] = saved_qvel

                ep_c.sim.data.qpos[ep_c.sim._qpos["left_elbow"]] = bad
                res = TASKS["count"].score(ep_c)
                assert not res.success and res.score == 0.0, ("count robot qpos", bad, res)
                ep_c.sim.data.qpos[:] = saved_qpos

                ep_c.sim.data.qvel[ep_c.sim._dof["left_elbow"]] = bad
                res = TASKS["count"].score(ep_c)
                assert not res.success and res.score == 0.0, ("count robot qvel", bad, res)
                ep_c.sim.data.qvel[:] = saved_qvel

                ep_c.sim.data.time = bad
                res = TASKS["count"].score(ep_c)
                assert not res.success and res.score == 0.0, ("count time", bad, res)
            finally:
                ep_c.sim.data.body("base").xmat[:] = saved_xmat
                ep_c.sim.data.qpos[:] = saved_qpos
                ep_c.sim.data.qvel[:] = saved_qvel
                ep_c.sim.data.time = saved_time
    finally:
        ep_c.close()

    # 2. STAND task (place-on-pad) fails closed on non-finite robot arm qpos/qvel even while item stands on pad.
    ep_p = Episode(TASKS["place-on-pad"], seed=0)
    try:
        TASKS["place-on-pad"].oracle(ep_p)
        assert TASKS["place-on-pad"].score(ep_p).success is True
        saved_qpos = ep_p.sim.data.qpos.copy()
        saved_qvel = ep_p.sim.data.qvel.copy()
        for bad in non_finite:
            try:
                ep_p.sim.data.qpos[ep_p.sim._qpos["left_elbow"]] = bad
                res = TASKS["place-on-pad"].score(ep_p)
                assert not res.success and res.score == 0.0, ("place robot qpos", bad, res)
                ep_p.sim.data.qpos[:] = saved_qpos

                ep_p.sim.data.qvel[ep_p.sim._dof["left_elbow"]] = bad
                res = TASKS["place-on-pad"].score(ep_p)
                assert not res.success and res.score == 0.0, ("place robot qvel", bad, res)
            finally:
                ep_p.sim.data.qpos[:] = saved_qpos
                ep_p.sim.data.qvel[:] = saved_qvel
    finally:
        ep_p.close()

    # 3. LEGS tasks (walk-to-ball & walk-and-pick) fail closed on non-finite root/leg qpos/qvel, collapsed base_height,
    #    and excessive root sliding velocity while reporting behaviour == 'stand'.
    for task_id in ("walk-to-ball", "walk-and-pick"):
        ep_w = Episode(TASKS[task_id], seed=0)
        try:
            TASKS[task_id].oracle(ep_w)
            assert TASKS[task_id].score(ep_w).success is True, task_id
            saved_qpos = ep_w.sim.data.qpos.copy()
            saved_qvel = ep_w.sim.data.qvel.copy()
            saved_xpos = ep_w.sim.data.body("base").xpos.copy()
            for bad in non_finite:
                try:
                    ep_w.sim.data.joint("root").qvel[0] = bad
                    res = TASKS[task_id].score(ep_w)
                    assert not res.success and res.score == 0.0, (task_id, "root qvel", bad, res)
                    ep_w.sim.data.qvel[:] = saved_qvel

                    ep_w.sim.data.qpos[ep_w.sim._qpos["left_knee"]] = bad
                    res = TASKS[task_id].score(ep_w)
                    assert not res.success and res.score == 0.0, (task_id, "leg qpos", bad, res)
                finally:
                    ep_w.sim.data.qpos[:] = saved_qpos
                    ep_w.sim.data.qvel[:] = saved_qvel

            for collapsed_z in (0.1, -5.0):
                try:
                    ep_w.sim.data.body("base").xpos[2] = collapsed_z
                    res = TASKS[task_id].score(ep_w)
                    assert not res.success and res.score == 0.0, (task_id, collapsed_z, res)
                finally:
                    ep_w.sim.data.body("base").xpos[:] = saved_xpos

            try:
                ep_w.sim.data.joint("root").qvel[0] = 0.5
                res = TASKS[task_id].score(ep_w)
                assert not res.success, (task_id, "fast root qvel", res)
            finally:
                ep_w.sim.data.qvel[:] = saved_qvel
        finally:
            ep_w.close()


def test_sim_actuator_r5_temperature_output_torque_negative_timeout_and_pack_overflow() -> None:
    """NEON-R5-2 & CARBON-R5-3:
    1. SimActuator.output_torque() zeroes torque and resets on non-finite temperature (including inside SimRobot.step())
       and on negative can_timeout.
    2. READ_PARAM and _feedback() fail closed without raising OverflowError/struct.error on float64 values exceeding
       float32 / byte / u16 ranges, and short CAN frames never raise IndexError/struct.error."""
    import math

    from lowlevel.bus import Frame
    from spec.actuators import RS03
    from spec.robot import STAND

    # 1. Non-finite temperature in output_torque() fails closed immediately (before heat() runs)
    for bad in (math.nan, math.inf, -math.inf):
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, command=rs.Command(0.5, 0.0, 50.0, 2.0, 1.0))
        node.temperature = bad
        out = node.output_torque(0.01)
        assert out == 0.0 and node.applied_torque == 0.0 and node.mode == rs.Mode.RESET, (bad, out, node)

    # 2. SimRobot.step() delivers zero ctrl and zero joint_torque on the exact tick temperature becomes non-finite
    sim = SimRobot(body=STAND)
    try:
        node = sim.actuators["left_elbow"]
        node.mode = rs.Mode.RUN
        node.command = rs.Command(0.5, 0.0, 20.0, 1.0, 2.0)
        node.temperature = math.nan
        sim.step()
        assert node.mode == rs.Mode.RESET
        assert node.applied_torque == 0.0
        assert sim.data.ctrl[sim._ctrl["left_elbow"]] == 0.0
        assert sim.joint_torque("left_elbow") == 0.0
    finally:
        sim.close()

    # 3. Negative can_timeout fails closed in output_torque() instead of silently disabling the watchdog
    for neg in (-0.1, -1.0):
        node = SimActuator(
            11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, command=rs.Command(0.5, 0.0, 50.0, 2.0, 1.0), can_timeout=neg
        )
        out = node.output_torque(0.01)
        assert out == 0.0 and node.applied_torque == 0.0 and node.mode == rs.Mode.RESET, (neg, out, node)

    # 4. READ_PARAM fails closed on float32 overflow (1e40), byte overflow (zero_sta=999), and huge can_timeout
    for kwargs, param in (
        ({"bus_voltage": 1e40}, rs.Param.VBUS),
        ({"position": 1e40}, rs.Param.MECH_POS),
        ({"velocity": -1e40}, rs.Param.MECH_VEL),
        ({"zero_sta": 999}, rs.Param.ZERO_STA),
        ({"can_timeout": 1e308}, rs.Param.CAN_TIMEOUT),
    ):
        node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, **kwargs)
        replies = node.handle(rs.read_param(HOST_CAN_ID, 11, param))
        assert replies == [] and node.mode == rs.Mode.RESET and node.applied_torque == 0.0, (kwargs, param, replies)

    # 5. _feedback() via CONTROL/ENABLE fails closed on huge finite temperature (1e308 / -1e308) without OverflowError
    ctrl = rs.control(11, rs.Command(0.0, 0.0, 0.0, 0.0, 0.0), RS03.can)
    enable = rs.enable(HOST_CAN_ID, 11)
    for huge_temp in (1e308, -1e308):
        for frame in (ctrl, enable):
            node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN, temperature=huge_temp)
            replies = node.handle(frame)
            assert replies == [] and node.mode == rs.Mode.RESET and node.applied_torque == 0.0, (huge_temp, replies)

    # 6. Short STOP / READ_PARAM / CONTROL / WRITE_PARAM and unknown WRITE_PARAM frames do not raise (NEON-R6-5, CARBON-R6-4)
    from lowlevel.bus import LocalBus

    node = SimActuator(11, RS03, HOST_CAN_ID, mode=rs.Mode.RUN)
    bus = LocalBus([node])
    short_stop = Frame((rs.Type.STOP << 24) | (HOST_CAN_ID << 8) | 11, b"")
    short_read = Frame((rs.Type.READ_PARAM << 24) | (HOST_CAN_ID << 8) | 11, b"\x01")
    short_ctrl = Frame((rs.Type.CONTROL << 24) | 11, b"\x00\x01")
    short_write_2 = Frame((rs.Type.WRITE_PARAM << 24) | (HOST_CAN_ID << 8) | 11, b"\x01\x02")
    short_write_4 = Frame((rs.Type.WRITE_PARAM << 24) | (HOST_CAN_ID << 8) | 11, b"\x01\x02\x03\x04")
    unknown_write = Frame((rs.Type.WRITE_PARAM << 24) | (HOST_CAN_ID << 8) | 11, b"\x99\x99\x00\x00\x00\x00\x00\x00")
    for bad_frame in (short_ctrl, short_write_2, short_write_4, unknown_write):
        assert node.handle(bad_frame) == []
        bus.send(bad_frame)
        assert bus.receive() == []
    node.handle(short_stop)
    assert node.mode == rs.Mode.RESET
    assert node.handle(short_read) == []
    assert node.handle(short_ctrl) == []



def test_opus_r5_1_and_r5_2_sim_divergence_latch_and_validate_errored_oracle(tmp_path, monkeypatch) -> None:
    """OPUS-R5-1 & OPUS-R5-2:
    1. SimRobot.step() latches sim.diverged=True on MuJoCo BADQPOS/BADQVEL/BADQACC or auto-reset,
       never silently rewinds sim.data.time, and stops sleep_until() immediately.
    2. KineBench Episode.record() reports a diverged episode as error='simulation diverged',
       stop='error', success=False (harness error, not a model miss).
    3. kinebench validate returns 1 when the oracle run succeeds on the task but exits with an error."""
    import math

    from kinebench import __main__ as runner
    from kinebench import agents as kb_agents
    from kinebench import tasks as kb_tasks
    from kinebench.episode import Episode
    from sim.world import SimRobot
    from spec.robot import LEGS

    # 1. SimRobot.step() catches NaN QVEL divergence without rewinding the clock or re-stepping physics.
    sim = SimRobot(body=LEGS)
    try:
        sim.sleep_until(0.2)
        t_before = sim.now()
        assert t_before >= 0.199 and not sim.diverged
        sim.data.qvel[sim._dof["left_knee"]] = math.nan
        sim.step()
        assert sim.diverged is True
        assert sim.now() >= t_before, f"clock rewound from {t_before} to {sim.now()}"
        assert sim.read_imu() is None
        phys_before = sim.physics_seconds
        sim.sleep_until(10.0)
        assert sim.now() == 10.0 and (sim.physics_seconds - phys_before) < 0.05
    finally:
        sim.close()

    # 2. KineBench Episode reports a diverged physics step (1e12 N BADQACC blow-up on a free prop during settle)
    #    as error='simulation diverged', stop='error'.
    ep = Episode(kb_tasks.TASKS["pick-named"], seed=0)
    try:
        ep.think(0.05)
        free_prop = ep.setup.props[-1].name
        ep.sim.data.xfrc_applied[ep.sim.model.body(free_prop).id, 2] = 1e12
        score = ep.task.score(ep)
        rec = ep.record(score, "test-agent", {"stop": "finish"})
        assert ep.sim.diverged is True and ep.done is True
        assert rec["error"] == "simulation diverged", rec
        assert rec["stop"] == "error", rec
        assert rec["success"] is False and rec["score"] == 0.0, rec
    finally:
        ep.close()

    # 3. OPUS-R5-2: validate rejects an oracle that solves the task (success=True) but raises an error.
    class ErroredOracle(kb_agents.OracleAgent):
        def run(self, episode):
            super().run(episode)
            raise RuntimeError("injected oracle harness failure")

    monkeypatch.setattr(kb_agents, "OracleAgent", ErroredOracle)
    monkeypatch.setattr(runner, "TASKS", {"count": kb_tasks.TASKS["count"]})
    monkeypatch.setattr("sys.argv", ["kinebench", "validate", "--seeds", "1"])
    assert runner.main() == 1


def test_r6_sim_divergence_silences_actuators_cancels_skills_and_guards_badctrl_and_nan_clock() -> None:
    """NEON-R6-1, CARBON-R6-1, CARBON-R6-4, OPUS-R6-1:
    1. Divergence on STAND (balancing=False) and LEGS (balancing=True) silences all SimActuators, cuts motor power,
       trips Supervisor immediately with 'simulation diverged', refuses stand()/ENABLE until sim.reset(), and advances
       actuator clocks consistently across sleep_until().
    2. KineBench _BudgetSteppingLink.call('status') marks exhausted, stops stepping, and raises Cancelled on divergence
       while an active skill is running.
    3. set_servo() rejects non-finite angles cleanly without poisoning data.ctrl; direct mjWARN_BADCTRL latches
       sim.diverged; sleep_until() with NaN clock or non-finite target latches sim.diverged with finite time."""
    import math

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS
    from lowlevel.control import ControlLoop
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from lowlevel.safety import Mode as SafetyMode
    from skills.robot import Cancelled

    # 1. STAND (balancing=False) with free prop divergence trips Supervisor immediately with 'simulation diverged'
    prop = Prop("can", "cylinder", (0.03, 0.05), (0.35, 0.0, 0.55), 0.15)
    sim = SimRobot(body=STAND, props=(prop,))
    try:
        loop = ControlLoop(sim, None, balancing=False)
        loop.start()
        assert loop.stand() is None
        loop.run(0.1)
        t_div = sim.now()
        sim.data.qvel[0] = 1e12
        for _ in range(25):  # 0.1 s at 250 Hz
            loop.tick()
            if loop.robot.supervisor.mode == SafetyMode.DAMPING:
                break
        assert sim.diverged is True
        assert loop.robot.supervisor.mode == SafetyMode.DAMPING, loop.robot.supervisor.reason
        assert "simulation diverged" in loop.robot.supervisor.reason.lower(), loop.robot.supervisor.reason
        assert sim.now() - t_div <= 0.01 + 1e-6
        assert sim._motor_power_on() is False
        assert all(not n.powered and n.mode == rs.Mode.RESET and n.applied_torque == 0.0 for n in sim.actuators.values())
        # Cannot re-enable or stand while diverged
        stand_refused = loop.stand()
        assert stand_refused is not None and "simulation diverged" in stand_refused.lower(), stand_refused
        sample_node = next(iter(sim.actuators.values()))
        assert sample_node.handle(rs.enable(HOST_CAN_ID, sample_node.motor_id)) == []
        assert sample_node.mode == rs.Mode.RESET
        # Recovers cleanly after sim.reset()
        sim.reset()
        assert sim.diverged is False and sim._motor_power_on() is True
        assert all(n.powered for n in sim.actuators.values())
    finally:
        sim.close()

    # 2. LEGS (balancing=True) divergence drops actuators to RESET, trips immediately with 'simulation diverged', and advances clocks
    sim2 = SimRobot(body=LEGS)
    try:
        loop2 = ControlLoop(sim2, OnnxPolicy(DEFAULT_POLICY), balancing=True)
        loop2.start()
        assert loop2.stand() is None
        loop2.run(0.1)
        t_div2 = sim2.now()
        sim2.data.qvel[6] = 1e12
        for _ in range(25):  # 0.1 s at 250 Hz
            loop2.tick()
            if loop2.robot.supervisor.mode == SafetyMode.DAMPING:
                break
        assert sim2.diverged is True
        assert loop2.robot.supervisor.mode == SafetyMode.DAMPING, loop2.robot.supervisor.reason
        assert "simulation diverged" in loop2.robot.supervisor.reason.lower(), loop2.robot.supervisor.reason
        assert sim2.now() - t_div2 <= 0.01 + 1e-6
        assert all(not n.powered and n.mode == rs.Mode.RESET for n in sim2.actuators.values())
        stand_refused2 = loop2.stand()
        assert stand_refused2 is not None and "simulation diverged" in stand_refused2.lower(), stand_refused2
        target_t = sim2.now() + 0.5
        sim2.sleep_until(target_t)
        assert {n.mode for n in sim2.actuators.values()} == {rs.Mode.RESET}
        assert all(n.now == pytest.approx(target_t) for n in sim2.actuators.values())
    finally:
        sim2.close()

    # 3. KineBench _BudgetSteppingLink cancels active skills immediately on STAND divergence and stops stepping
    ep = Episode(TASKS["pick-named"], seed=0)
    try:
        ep.call("stand", {})
        free_prop = ep.setup.props[-1].name
        ep.sim.data.xfrc_applied[ep.sim.model.body(free_prop).id, 2] = 1e12
        ep._link._should_cancel = lambda: True
        with pytest.raises(Cancelled):
            ep._link.call("status")
        assert ep.sim.diverged is True and ep._link.exhausted is True and ep.done is True
        t_after_cancel = ep.sim.now()
        ep._link._should_cancel = lambda: False
        status = ep._link.call("status")
        assert isinstance(status, dict)
        assert ep.sim.now() == t_after_cancel, "must not keep stepping once diverged"
        assert status["safety"] == "damping", status
    finally:
        ep.close()

    # 4. set_servo rejects non-finite angles cleanly without poisoning data.ctrl or triggering mjWARN_BADCTRL
    sim3 = SimRobot(body=STAND)
    try:
        ctrl_idx = sim3._servo_ctrl["left_gripper"]
        before_val = float(sim3.data.ctrl[ctrl_idx])
        for bad in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="finite"):
                sim3.set_servo("left_gripper", bad)
            assert float(sim3.data.ctrl[ctrl_idx]) == before_val
        sim3.step()
        assert sim3.diverged is False
        assert int(sim3.data.warning[int(mujoco.mjtWarning.mjWARN_BADCTRL)].number) == 0

        # Direct mjWARN_BADCTRL on data.ctrl latches sim.diverged and silences actuators
        sim3.data.ctrl[ctrl_idx] = math.nan
        sim3.step()
        assert sim3.diverged is True
        assert all(not n.powered and n.mode == rs.Mode.RESET for n in sim3.actuators.values())
    finally:
        sim3.close()

    # 5. sleep_until() with NaN clock or non-finite target latches sim.diverged and keeps sim.now() finite
    for start_t, until_t in ((math.nan, 0.1), (math.nan, math.nan), (0.05, math.nan), (0.05, math.inf)):
        sim4 = SimRobot(body=STAND)
        try:
            sim4.data.time = start_t
            sim4.sleep_until(until_t)
            assert sim4.diverged is True, (start_t, until_t)
            assert math.isfinite(sim4.now()), (start_t, until_t, sim4.now())
            assert all(not n.powered and n.mode == rs.Mode.RESET for n in sim4.actuators.values())
        finally:
            sim4.close()


def test_r6_walk_env_sanitizes_non_finite_actions_and_catches_substep_divergence(monkeypatch) -> None:
    """NEON-R6-2 & CARBON-R6-2:
    1. WalkEnv.step() detects and sanitizes NaN/Inf actions across delay=0,1,2 before building ctrl/last_action/torque,
       keeping obs, priv, reward, torque_square, previous_ctrl, last_action, and terms finite.
    2. WalkEnv.step() detects substep 2/3 rollout stalls (< before_time + DT - 0.5 * TRAINING_TIMESTEP), non-finite
       intermediate states, and non-finite sensors, and never lets fallen mask diverged out of truncation."""
    from sim.train.env import DT, SUBSTEPS, TRAINING_TIMESTEP

    env = WalkEnv(num_envs=5, threads=1, seed=0, variants=2)
    try:
        env._reset(np.arange(5))
        env.step(np.zeros((5, 12), dtype=np.float32))
        env.delay[:] = [0, 1, 2, 2, 2]
        action = np.zeros((5, 12), dtype=np.float32)
        action[0, 0] = np.nan
        action[1, 0] = np.nan
        action[2, 0] = np.nan
        action[3, 3] = np.inf
        obs, priv, rew, done, trunc = env.step(action)
        assert done[:4].all() and not done[4], done
        assert trunc[:4].all() and not trunc[4], trunc
        assert np.all(rew[:4] == 0.0) and np.isfinite(rew).all(), rew
        assert np.isfinite(obs).all() and np.isfinite(priv).all()
        assert np.isfinite(env.torque_square).all()
        assert np.isfinite(env.previous_ctrl).all()
        assert np.isfinite(env.last_action).all()
        for name, val in env.terms.items():
            arr = np.broadcast_to(val, (5,))
            assert np.isfinite(arr).all() and np.all(arr[:4] == 0.0), (name, arr)

        # Substep-2 and substep-3 rollout early-abort with corrupted finite z < 0.28 must still truncate (not mask via fallen)
        real_rollout = env._pool.rollout
        for stall_k in (2, 3):
            env._reset(np.arange(5))
            env.state[:, 0] = 1.0

            def stalled_rollout(models, data, state, control, nstep=SUBSTEPS, _k=stall_k):
                st, sn = real_rollout(models, data, state, control, nstep=nstep)
                st[0, :, 0] = [1.0 + min(j + 1, _k + 1) * TRAINING_TIMESTEP for j in range(nstep)]
                st[0, -1, 1 + 2] = 0.1  # finite corrupted z < 0.28 -> would set fallen=True if unguarded
                return st, sn

            with monkeypatch.context() as patch:
                patch.setattr(env._pool, "rollout", stalled_rollout)
                obs, priv, rew, done, trunc = env.step(np.zeros((5, 12), dtype=np.float32))
            assert done[0] and trunc[0], (stall_k, done, trunc)
            assert rew[0] == 0.0 and np.isfinite(rew).all()
            assert env.state[0, 0] == 0.0 and env.state[1, 0] == pytest.approx(1.0 + DT)

        # Non-finite intermediate substep state and non-finite final sensor must both trigger diverged + truncation
        env._reset(np.arange(5))
        env.state[:, 0] = 1.0

        def bad_intermediate_and_sensor(models, data, state, control, nstep=SUBSTEPS):
            st, sn = real_rollout(models, data, state, control, nstep=nstep)
            st[0, 1, 5] = np.nan  # intermediate substep NaN, final substep finite
            sn[1, -1, 0] = np.nan  # non-finite sensor reading
            return st, sn

        with monkeypatch.context() as patch:
            patch.setattr(env._pool, "rollout", bad_intermediate_and_sensor)
            obs, priv, rew, done, trunc = env.step(np.zeros((5, 12), dtype=np.float32))
        assert done[0] and trunc[0] and done[1] and trunc[1], (done, trunc)
        assert rew[0] == 0.0 and rew[1] == 0.0 and np.isfinite(rew).all()
        assert np.isfinite(obs).all() and np.isfinite(priv).all()
        assert np.isfinite(env.torque_square).all()
    finally:
        env.close()


def test_r6_kinebench_empty_error_string_normalized_and_counted_as_errored(tmp_path, monkeypatch) -> None:
    """NEON-R6-4: empty error strings from AgentError(''), _fallback_record(..., error=''), Episode.record(..., error=''),
    and legacy JSONL rows with 'error': '' must never be miscounted as scored misses by errored(), report(), or validate."""
    import json
    import sys

    from kinebench import __main__ as runner
    from kinebench import agents as kb_agents
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    # 1. AgentError("") produces non-empty error string and errored() == 1
    class EmptyAgentError:
        name = "empty-err"
        settings = {}

        def run(self, _episode):
            raise kb_agents.AgentError("", {"stop": "max_tokens", "input_tokens": 100})

    rec = runner.run_one(EmptyAgentError(), "count", 0)
    assert isinstance(rec["error"], str) and bool(rec["error"]), rec
    assert rec["stop"] == "error", rec
    assert runner.errored([rec]) == 1

    # 2. _fallback_record(..., error="") normalizes empty string to non-empty fallback
    fb = runner._fallback_record("count", 0, "empty-err", {}, "")
    assert isinstance(fb["error"], str) and bool(fb["error"]), fb
    assert fb["stop"] == "error" and fb["detail"] == fb["error"], fb
    assert runner.errored([fb]) == 1

    # 3. Episode.record(..., error="") normalizes both normal and diverged episodes
    ep = Episode(TASKS["count"], seed=0)
    try:
        score = TASKS["count"].score(ep)
        rec_ep = ep.record(score, "empty-err", {"stop": "finish"}, error="")
        assert rec_ep["error"] == "error" and rec_ep["stop"] == "error", rec_ep
        assert runner.errored([rec_ep]) == 1
        ep.sim.diverged = True
        rec_div = ep.record(score, "empty-err", {"stop": "finish"}, error="")
        assert rec_div["error"] == "simulation diverged" and rec_div["stop"] == "error", rec_div
    finally:
        ep.close()

    # 4. report() and errored() exclude both normalized and legacy literal "" error rows from scored rates
    won = {
        "task": "count",
        "seed": 1,
        "agent": "empty-err",
        "settings": {},
        "error": None,
        "stop": "finish",
        "success": True,
        "usage": {"stop": "finish"},
    }
    legacy_empty = {
        "task": "count",
        "seed": 2,
        "agent": "empty-err",
        "settings": {},
        "error": "",
        "stop": "error",
        "success": False,
        "usage": {"stop": "error"},
    }
    rows = [won, rec, legacy_empty]
    assert runner.errored(rows) == 2
    path = tmp_path / "empty_err.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = runner.report([path])
    assert "1/1 (2 errored)" in table and "| 100% | 2 errored |" in table, table
    monkeypatch.setattr(sys, "argv", ["kinebench", "report", str(path)])
    assert runner.main() == 1

    # 5. validate rejects an episode record whose error field is literal ""
    monkeypatch.setattr(runner, "TASKS", {"count": TASKS["count"]})
    monkeypatch.setattr(
        runner,
        "run_one",
        lambda agent, _tid, _seed: (
            {"error": "", "success": True, "detail": "ok"}
            if isinstance(agent, kb_agents.OracleAgent)
            else {"error": None, "success": False, "detail": "miss"}
        ),
    )
    monkeypatch.setattr(sys, "argv", ["kinebench", "validate", "--seeds", "1"])
    assert runner.main() == 1


def test_r6_sim_phone_pose_and_base_on_floor_fail_closed_on_divergence_and_non_finite() -> None:
    """CARBON-R6-5:
    1. SimRobot.phone_pose() returns [] and SimPhone.pose() returns None when sim is diverged or camera state is non-finite.
    2. SimPhone.pose() routes through _camera_pose() so malformed or non-finite link replies return None.
    3. base_on_floor() raises ValueError on non-finite camera_pose or neck servos instead of returning (nan, nan, nan).
    4. Robot._on_floor() returns None (falls back to dead reckoning) when neck servos are non-finite."""
    import math
    from types import SimpleNamespace

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from skills.phone import SimPhone, base_on_floor
    from skills.robot import Robot

    # 1. Healthy vs diverged & non-finite camera state via Daemon + SimPhone
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        phone = SimPhone(link)
        healthy = phone.pose()
        assert healthy is not None and healthy.shape == (4, 4) and np.isfinite(healthy).all()

        # Corrupt camera xpos directly (not yet diverged) -> phone_pose returns [], SimPhone.pose() returns None
        cam_id = sim.model.camera("phone_rear").id
        saved_xpos = sim.data.cam_xpos[cam_id].copy()
        try:
            sim.data.cam_xpos[cam_id, 0] = math.nan
            assert sim.phone_pose() == []
            assert phone.pose() is None
        finally:
            sim.data.cam_xpos[cam_id] = saved_xpos

        # Diverge simulator -> phone_pose returns [], SimPhone.pose() returns None
        sim.data.qvel[0] = 1e12
        sim.step()
        assert sim.diverged is True
        assert sim.phone_pose() == []
        assert phone.pose() is None
    finally:
        daemon.stop()
        sim.close()

    # 2. Direct SimPhone.pose() rejects malformed or non-finite link replies
    for bad_reply in ([math.nan] * 16, [math.inf] * 16, [], None, [1.0] * 15):
        bad_phone = SimPhone(SimpleNamespace(call=lambda _m, r=bad_reply: r))
        assert bad_phone.pose() is None, bad_reply

    # 3. base_on_floor() raises ValueError on non-finite servos or camera_pose
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            base_on_floor(healthy, {"neck_pan": bad, "neck_tilt": 0.0})
        with pytest.raises(ValueError, match="finite"):
            base_on_floor(healthy, {"neck_pan": 0.0, "neck_tilt": bad})
        bad_pose = healthy.copy()
        bad_pose[0, 3] = bad
        with pytest.raises(ValueError, match="finite"):
            base_on_floor(bad_pose, {"neck_pan": 0.0, "neck_tilt": 0.0})

    # 4. Robot._on_floor() returns None on non-finite neck servos while pose is finite
    finite_phone = SimpleNamespace(pose=lambda: healthy)
    no_link = SimpleNamespace(call=lambda *_a, **_k: None, pause=lambda _s: None)
    robot = Robot(no_link, phone=finite_phone)
    assert robot._on_floor({"neck_pan": 0.0, "neck_tilt": 0.0}) is not None
    for bad in (math.nan, math.inf, -math.inf):
        assert robot._on_floor({"neck_pan": bad, "neck_tilt": 0.0}) is None, bad
        assert robot._on_floor({"neck_pan": 0.0, "neck_tilt": bad}) is None, bad


def test_opus_r6_1_daemon_non_balancing_stand_harness_and_zero_can_trip_on_divergence() -> None:
    """OPUS-R6-1:
    1. On `--body stand` (balancing=False, README quick start) and `--harness` (LEGS, balancing=False), a physics
       blow-up (`xfrc_applied[left_hand, 2] = 1e30`) immediately transitions Supervisor/ControlLoop out of RUNNING
       into DAMPING with reason 'simulation diverged', reports non-running fault state in Daemon status, and causes
       subsequent motion/enable RPCs (stand, set_arms, set_servos, walk, set_velocity) to refuse cleanly.
    2. Direct pre-tick divergence (sim.step() diverges before daemon.step() runs) also immediately fails closed on
       status and RPCs.
    3. Hardware with zero CAN joints (`body.joints == ()`) and `balancing=False` still trips to DAMPING with reason
       'simulation diverged' when `hardware.diverged` becomes True (not relying on CAN feedback_timeout or IMU)."""
    import math
    from types import SimpleNamespace

    from lowlevel.daemon import Daemon
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.policy import OnnxPolicy
    from lowlevel.safety import Mode as SafetyMode
    from spec.robot import SERVO_JOINTS

    # 1. --body stand (balancing=False) & --harness (LEGS, balancing=False) on real Daemon + SimRobot
    cases = [
        ("stand", STAND, None),
        ("harness", LEGS, OnnxPolicy(DEFAULT_POLICY)),
    ]
    for label, body, policy in cases:
        sim = SimRobot(body=body)
        daemon = Daemon(sim, policy, balancing=False)
        daemon.start(threaded=False)
        try:
            assert daemon.call("stand", {})["ok"] is True, label
            daemon.step(25)  # 0.1 s standing cleanly
            healthy = daemon.call("status", {})
            assert healthy["safety"] == "running" and healthy["behaviour"] == "stand", (label, healthy)

            # Inject Opus R6 P2 blow-up (BADQACC on left_hand)
            sim.data.xfrc_applied[sim.model.body("left_hand").id, 2] = 1e30
            daemon.step(1)  # Single tick: must trip immediately, not stay running for 50 ms
            assert sim.diverged is True, label
            assert daemon.loop.robot.supervisor.mode == SafetyMode.DAMPING, label

            st1 = daemon.call("status", {})
            assert st1["safety"] != "running" and st1["safety"] == "damping", (label, st1)
            assert "simulation diverged" in st1["fault"].lower(), (label, st1)
            assert st1["behaviour"] == "idle", (label, st1)

            for method, params in (
                ("stand", {}),
                ("set_arms", {"angles": {"left_shoulder_pitch": 0.1}}),
                ("set_servos", {"angles": {"neck_pan": 0.1}}),
                ("walk", {}),
                ("set_velocity", {"forward": 0.1}),
            ):
                reply = daemon.call(method, params)
                assert reply["ok"] is False, (label, method, reply)
                assert "simulation diverged" in reply["reason"].lower(), (label, method, reply)

            # After 0.5 s of further ticks, status and RPCs remain faulted with divergence named
            daemon.step(125)
            st2 = daemon.call("status", {})
            assert st2["safety"] == "damping", (label, st2)
            assert "simulation diverged" in st2["fault"].lower(), (label, st2)
            stand_later = daemon.call("stand", {})
            assert stand_later["ok"] is False and "simulation diverged" in stand_later["reason"].lower(), (
                label,
                stand_later,
            )
            arms_later = daemon.call("set_arms", {"angles": {"left_shoulder_pitch": 0.1}})
            assert arms_later["ok"] is False and "simulation diverged" in arms_later["reason"].lower(), (
                label,
                arms_later,
            )
        finally:
            daemon.stop()
            sim.close()

    # 2. Pre-tick divergence (sim.step() diverges directly before daemon.step() runs) still refuses RPCs immediately
    sim_pre = SimRobot(body=STAND)
    daemon_pre = Daemon(sim_pre, None, balancing=False)
    daemon_pre.start(threaded=False)
    try:
        assert daemon_pre.call("stand", {})["ok"] is True
        daemon_pre.step(10)
        sim_pre.data.qvel[0] = math.nan
        sim_pre.step()
        assert sim_pre.diverged is True
        st_pre = daemon_pre.call("status", {})
        assert st_pre["safety"] == "damping" and "simulation diverged" in st_pre["fault"].lower(), st_pre
        for method, params in (
            ("stand", {}),
            ("set_arms", {"angles": {"left_shoulder_pitch": 0.1}}),
            ("set_servos", {"angles": {"neck_pan": 0.1}}),
        ):
            reply = daemon_pre.call(method, params)
            assert reply["ok"] is False and "simulation diverged" in reply["reason"].lower(), (method, reply)
    finally:
        daemon_pre.stop()
        sim_pre.close()

    # 3. Zero-CAN-joint hardware with balancing=False cannot rely on feedback_timeout or IMU; must trip on .diverged
    class ZeroCanHardware:
        body = SimpleNamespace(lower="stand", lower_joints=(), joints=(), floating=False, base_height=0.8)
        buses: dict[int, object] = {}

        def __init__(self) -> None:
            self._t = 0.0
            self.diverged = False
            self._servos = {s.name: 0.0 for s in SERVO_JOINTS}

        def now(self) -> float:
            return self._t

        def sleep_until(self, target: float) -> None:
            if target > self._t:
                self._t = target

        def pace(self, _target: float) -> None:
            pass

        def read_imu(self):
            return None

        def imu_report(self) -> dict:
            return {}

        def estop_pressed(self) -> bool:
            return False

        def bridge_alive(self) -> bool:
            return True

        def resistor_hot(self) -> bool:
            return False

        def battery(self) -> BatteryReading:
            return BatteryReading(46.0, self._t)

        def motor_power(self) -> MotorPowerReading:
            return MotorPowerReading(True, self._t)

        def cut_motor_power(self) -> None:
            pass

        def board_report(self) -> dict:
            return {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}

        def set_servo(self, name: str, angle: float) -> None:
            self._servos[name] = angle

        def servo_angles(self) -> dict[str, float]:
            return dict(self._servos)

        def servo_faults(self) -> dict[str, str]:
            return {}

        def close(self) -> None:
            pass

    hw = ZeroCanHardware()
    daemon_zero = Daemon(hw, None, balancing=False, walk_arming=False)  # type: ignore[arg-type]
    daemon_zero.start(threaded=False)
    try:
        assert daemon_zero.call("stand", {})["ok"] is True
        daemon_zero.step(5)
        assert daemon_zero.call("status", {})["safety"] == "running"
        hw.diverged = True
        daemon_zero.step(1)
        st_zero = daemon_zero.call("status", {})
        assert st_zero["safety"] == "damping", st_zero
        assert "simulation diverged" in st_zero["fault"].lower(), st_zero
        assert daemon_zero.call("stand", {})["ok"] is False
        assert daemon_zero.call("set_servos", {"angles": {"neck_pan": 0.1}})["ok"] is False
    finally:
        daemon_zero.stop()


def test_opus_r6_2_first_two_steps_warn_grew_and_kinebench_error_docs() -> None:
    """OPUS-R6-2:
    1. SimRobot.step() latches divergence on the first physics step (now=0.0, after_time=0.002 >= now) AND the second
       physics step (now=0.002, after_time=0.002 == now), where only `warn_grew` catches MuJoCo's auto-reset.
    2. docs/kinebench.md, kinebench/__main__.py (--help docstring and report() docstring), and Episode.record()
       all explicitly document MuJoCo physics divergence as a reason an episode errors."""
    import math
    import subprocess
    import sys
    from pathlib import Path

    from kinebench import __main__ as kb_main
    from kinebench.episode import Episode

    # 1. First-step (t=0.0) and second-step (t=0.002) MuJoCo auto-reset blow-ups on both LEGS and STAND
    for body in (LEGS, STAND):
        # Step 1: now == 0.0 -> MuJoCo auto-resets qpos/qvel finite and sets time == dt (after_time > now)
        sim1 = SimRobot(body=body)
        try:
            assert sim1.now() == 0.0 and not sim1.diverged
            sim1.data.qvel[:] = math.nan
            sim1.step()
            assert sim1.diverged is True, f"{body.lower} first step failed to latch via warn_grew"
            assert sim1.read_imu() is None, body.lower
        finally:
            sim1.close()

        # Step 2: now == dt -> MuJoCo auto-resets qpos/qvel finite and sets time == dt (after_time == now)
        sim2 = SimRobot(body=body)
        try:
            sim2.step()
            t_before = sim2.now()
            assert t_before > 0.0 and not sim2.diverged
            sim2.data.qvel[:] = math.nan
            sim2.step()
            assert sim2.diverged is True, f"{body.lower} second step failed to latch via warn_grew"
            assert sim2.now() >= t_before, body.lower
            assert sim2.read_imu() is None, body.lower
        finally:
            sim2.close()

    # 2. KineBench docs, docstrings, and CLI --help explicitly list physics divergence as an errored cause
    repo = Path(__file__).resolve().parent.parent
    kb_doc = (repo / "docs" / "kinebench.md").read_text()
    assert "physics divergence" in kb_doc.lower(), "docs/kinebench.md must list MuJoCo physics divergence as errored"
    assert "physics divergence" in (kb_main.__doc__ or "").lower(), "kinebench.__main__.__doc__ must mention divergence"
    assert "physics divergence" in (kb_main.report.__doc__ or "").lower(), (
        "kinebench.__main__.report.__doc__ must mention divergence"
    )
    assert "physics divergence" in (Episode.record.__doc__ or "").lower(), (
        "Episode.record.__doc__ must mention divergence"
    )
    help_out = subprocess.run(
        [sys.executable, "-m", "kinebench", "--help"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "physics divergence" in help_out.lower(), help_out


def test_r8_carbon_r7_1_non_finite_data_time_latches_without_rewind_or_nan() -> None:
    """CARBON-R7-1: Non-finite SimRobot.data.time (NaN/+Inf/-Inf) or Hardware.now() must latch divergence immediately
    on now() / diverged / pre-tick RPCs without emitting NaN in status, without accepting motion RPCs, and without
    rewinding simulated time back to 0.0 on step() or sleep_until(nan)."""
    import json
    import math
    from types import SimpleNamespace

    from lowlevel.daemon import Daemon
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from spec.robot import SERVO_JOINTS

    # 1. Pre-tick NaN data.time at t > 2.0 s on LEGS daemon: status fails closed with strict JSON, RPCs refuse, no rewind
    sim = SimRobot(body=LEGS)
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY), balancing=True, walk_arming=False)
    daemon.start(threaded=False)
    try:
        assert daemon.call("stand", {})["ok"] is True
        daemon.step(550)
        assert daemon.call("walk", {})["ok"] is True
        daemon.step(10)
        t_before = sim.now()
        assert t_before >= 2.0, t_before
        assert daemon.call("status", {})["safety"] == "running"

        sim.data.time = math.nan
        st = daemon.call("status", {})
        assert st["safety"] == "damping", st
        assert "simulation diverged" in st["fault"].lower(), st
        assert st["time"] == pytest.approx(t_before, abs=1e-9), st
        json.dumps(st, allow_nan=False)

        for method, params in (
            ("set_arms", {"angles": {"left_shoulder_pitch": 0.2}}),
            ("set_servos", {"angles": {"neck_pan": 0.2}}),
            ("set_velocity", {"forward": 0.2}),
            ("stand", {}),
            ("walk", {}),
        ):
            reply = daemon.call(method, params)
            assert reply["ok"] is False, (method, reply)
            assert "simulation diverged" in reply["reason"].lower(), (method, reply)
        assert math.isfinite(daemon._velocity_until), daemon._velocity_until

        sim.step()
        assert sim.now() >= t_before, f"sim.step() rewound time from {t_before} to {sim.now()}"
        sim.sleep_until(math.nan)
        assert sim.now() >= t_before, f"sim.sleep_until(nan) rewound time from {t_before} to {sim.now()}"
        sim.sleep_until(0.5)
        assert sim.now() >= t_before, f"sim.sleep_until(past) rewound time from {t_before} to {sim.now()}"
        assert sim.diverged is True
    finally:
        daemon.stop()
        sim.close()

    # 2. Direct SimRobot.step(), sleep_until(), and diverged property preserve last finite clock without calling now() first
    for bad_time, trigger in ((math.nan, "step"), (math.inf, "sleep_nan"), (-math.inf, "prop")):
        sim2 = SimRobot(body=STAND)
        try:
            for _ in range(1000):  # 2.0 s of 2 ms physics steps without calling now() after the final step
                sim2.step()
            t_expected = float(sim2.data.time)
            assert t_expected >= 2.0
            sim2.data.time = bad_time
            if trigger == "step":
                sim2.step()
            elif trigger == "sleep_nan":
                sim2.sleep_until(math.nan)
            else:
                assert sim2.diverged is True
            assert sim2.diverged is True, (bad_time, trigger)
            assert sim2.now() == pytest.approx(t_expected, abs=1e-9), (bad_time, trigger, sim2.now(), t_expected)
            assert all(not n.powered and n.mode == rs.Mode.RESET for n in sim2.actuators.values())
            sim2.reset()
            assert sim2.diverged is False and sim2.now() == 0.0
        finally:
            sim2.close()

    # 3. Non-SimRobot Hardware returning NaN from now() still trips SafeRobot.check_diverged() and emits strict JSON
    class BadClockHardware:
        body = SimpleNamespace(lower="stand", lower_joints=(), joints=(), floating=False, base_height=0.8)
        buses: dict[int, object] = {}

        def __init__(self) -> None:
            self.t = 1.0
            self._servos = {s.name: 0.0 for s in SERVO_JOINTS}

        def now(self) -> float:
            return self.t

        def sleep_until(self, target: float) -> None:
            if math.isfinite(target) and math.isfinite(self.t) and target > self.t:
                self.t = target

        def pace(self, _target: float) -> None:
            pass

        def read_imu(self):
            return None

        def imu_report(self) -> dict:
            return {}

        def estop_pressed(self) -> bool:
            return False

        def bridge_alive(self) -> bool:
            return True

        def resistor_hot(self) -> bool:
            return False

        def battery(self) -> BatteryReading:
            return BatteryReading(46.0, self.t)

        def motor_power(self) -> MotorPowerReading:
            return MotorPowerReading(True, self.t)

        def cut_motor_power(self) -> None:
            pass

        def board_report(self) -> dict:
            return {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}

        def set_servo(self, name: str, angle: float) -> None:
            self._servos[name] = angle

        def servo_angles(self) -> dict[str, float]:
            return dict(self._servos)

        def servo_faults(self) -> dict[str, str]:
            return {}

        def close(self) -> None:
            pass

    hw = BadClockHardware()
    daemon_bad = Daemon(hw, None, balancing=False, walk_arming=False)  # type: ignore[arg-type]
    daemon_bad.start(threaded=False)
    try:
        assert daemon_bad.loop.robot.reset() is None
        assert daemon_bad.call("status", {})["safety"] == "running"
        hw.t = math.nan
        st_bad = daemon_bad.call("status", {})
        assert st_bad["safety"] == "damping", st_bad
        assert "simulation diverged" in st_bad["fault"].lower(), st_bad
        json.dumps(st_bad, allow_nan=False)
        ref = daemon_bad.call("set_servos", {"angles": {"neck_pan": 0.1}})
        assert ref["ok"] is False and "simulation diverged" in ref["reason"].lower(), ref
    finally:
        daemon_bad.stop()


def test_r8_carbon_r7_2_opus_r7_2_post_divergence_servos_camera_payload(tmp_path) -> None:
    """CARBON-R7-2 & OPUS-R7-2: After MuJoCo auto-resets on divergence:
    1. SimRobot.servo_angles() returns {} so _watch_grips does not falsely drop held/payload, freeze_servos does not
       overwrite servo targets with 0.0, and status.servos never reports wiped qpos0 angles contradicting status.joints.
    2. SimRobot.set_servo() still rejects non-finite angles and no-ops on finite angles once diverged.
    3. SimRobot.render() and Daemon.rpc_camera() raise RuntimeError('simulation diverged...') so LinkCameras raises
       CameraUnavailable, Robot.locate() returns ok=False, SimPhone.photo()/depth() raise RuntimeError, and MCP look
       returns Failed text instead of a fake qpos0 photo.
    4. Daemon.rpc_set_payload() refuses on divergence for kg=None, kg>0, and kg=0 without mutating targets.payload."""
    import asyncio
    import math

    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from mcp_server import server as mcp
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import CameraUnavailable, LinkCameras

    # 1. Carbon R7-2 exact scenario: held/payload preserved, neck_tilt target preserved, camera/locate/set_payload fail closed
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, None, balancing=False)
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        phone = SimPhone(link)
        rob = Robot(link, LinkCameras(link), phone)

        assert daemon.call("stand", {})["ok"] is True
        daemon.step(10)
        sim.data.qpos[sim._servo_qpos["left_gripper"]] = 0.5
        assert daemon.call("set_servos", {"angles": {"left_gripper": 0.2, "neck_tilt": 0.6}})["ok"] is True
        assert daemon.call("set_held", {"side": "left", "width": 0.03})["ok"] is True
        assert daemon.call("set_payload", {"side": "left", "kg": 0.15})["ok"] is True

        sim.data.xfrc_applied[sim.model.body("left_hand").id, 2] = 1e30
        daemon.step(60)  # > 0.2 s DROP_SECONDS
        assert sim.diverged is True

        assert sim.servo_angles() == {}
        st = daemon.call("status", {})
        assert st["servos"] == {}, st
        assert daemon.loop.targets.held == {"left": 0.03}
        assert daemon.loop.targets.payload == {"left": 0.15}
        assert daemon.loop.dropped == set()
        assert daemon.loop.targets.servos["neck_tilt"] == pytest.approx(0.6)

        ctrl_idx = sim._servo_ctrl["neck_tilt"]
        before_ctrl = float(sim.data.ctrl[ctrl_idx])
        with pytest.raises(ValueError, match="finite"):
            sim.set_servo("neck_tilt", math.nan)
        sim.set_servo("neck_tilt", 0.123)
        assert float(sim.data.ctrl[ctrl_idx]) == before_ctrl

        with pytest.raises(RuntimeError, match="simulation diverged"):
            sim.render("phone_rear")
        with pytest.raises(RuntimeError, match="simulation diverged"):
            daemon.call("camera", {"name": "phone_rear"})

        located = rob.locate(320, 240)
        assert located.ok is False and "simulation diverged" in located.detail.lower(), located
        with pytest.raises(CameraUnavailable, match="simulation diverged"):
            rob.look("depth")
        with pytest.raises(RuntimeError, match="simulation diverged"):
            rob.look("rear")
        with pytest.raises(RuntimeError, match="simulation diverged"):
            phone.photo()
        with pytest.raises(RuntimeError, match="simulation diverged"):
            phone.depth()
        assert phone.pose() is None

        for params in ({"side": "left", "kg": 0.5}, {"side": "left", "kg": 0.0}, {"side": "left"}):
            rep = daemon.call("set_payload", params)
            assert rep["ok"] is False and "simulation diverged" in rep["reason"].lower(), (params, rep)
        assert daemon.loop.targets.payload == {"left": 0.15}
    finally:
        daemon.stop()
        sim.close()

    # 2. Opus R7-2 scenario: posed arm + neck before blowup; MCP look fails closed without serving a qpos0 image
    sim2 = SimRobot(body=STAND)
    daemon2 = Daemon(sim2, None, balancing=False)
    daemon2.start(threaded=False)
    prev_robot, prev_log, prev_err = mcp._robot, mcp.LOG, mcp._log_error
    try:
        mcp.LOG = tmp_path / "mcp_calls.jsonl"
        mcp._log_error = None
        link2 = SteppingLink(daemon2)
        rob2 = Robot(link2, LinkCameras(link2), SimPhone(link2))
        assert daemon2.call("stand", {})["ok"] is True
        assert daemon2.call("set_arms", {"angles": {"left_shoulder_pitch": 0.5}})["ok"] is True
        assert daemon2.call("set_servos", {"angles": {"neck_pan": 0.8, "neck_tilt": 0.44}})["ok"] is True
        daemon2.step(200)
        before = daemon2.call("status", {})
        assert before["servos"]["neck_pan"] > 0.5 and before["joints"]["left_shoulder_pitch"]["angle"] > 0.25

        sim2.data.xfrc_applied[sim2.model.body("left_hand").id, 2] = 1e30
        daemon2.step(1)
        assert sim2.diverged is True
        after = daemon2.call("status", {})
        assert after["servos"] == {}, after

        mcp.attach(rob2)
        res = asyncio.run(mcp.server.call_tool("look", {"camera": "depth"}))
        assert all(getattr(item, "type", "") != "image" for item in res.content), res.content
        text = " ".join(getattr(item, "text", "") for item in res.content)
        assert "simulation diverged" in text.lower(), text
    finally:
        mcp.attach(prev_robot)
        mcp.LOG = prev_log
        mcp._log_error = prev_err
        daemon2.stop()
        sim2.close()


def test_r8_opus_r7_1_divergence_surfaced_after_stop_and_estop_with_restart_hint(tmp_path) -> None:
    """OPUS-R7-1: A simulation divergence that occurs after an earlier stop or e-stop must surface in status,
    MCP get_status, and KineBench record.fault with simulation_diverged=True and a daemon-restart recovery hint."""
    import asyncio
    import json

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from mcp_server import server as mcp
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import WHEELS

    def _call_get_status(rob: Robot) -> dict:
        prev_robot, prev_log, prev_err = mcp._robot, mcp.LOG, mcp._log_error
        try:
            mcp.LOG = tmp_path / "mcp_calls.jsonl"
            mcp._log_error = None
            mcp.attach(rob)
            res = asyncio.run(mcp.server.call_tool("get_status", {}))
            text = " ".join(getattr(item, "text", "") for item in res.content)
            return json.loads(text)
        finally:
            mcp.attach(prev_robot)
            mcp.LOG = prev_log
            mcp._log_error = prev_err

    # 1. STAND & WHEELS: stop RPC or hardware e-stop BEFORE divergence must still surface divergence + restart hint
    for label, body, balancing, mode in (
        ("stand-stop", STAND, False, "stop"),
        ("stand-estop", STAND, False, "estop"),
        ("wheels-stop", WHEELS, True, "stop"),
    ):
        sim = SimRobot(body=body)
        daemon = Daemon(sim, None, balancing=balancing)
        daemon.start(threaded=False)
        try:
            link = SteppingLink(daemon)
            rob = Robot(link, LinkCameras(link), SimPhone(link))
            assert daemon.call("stand", {})["ok"] is True, label
            daemon.step(10)
            healthy = daemon.call("status", {})
            assert healthy["simulation_diverged"] is False, (label, healthy)
            assert _call_get_status(rob)["simulation_diverged"] is False, label

            if mode == "stop":
                assert daemon.call("stop", {})["ok"] is True, label
                prior = daemon.call("status", {})
                assert prior["safety"] == "damping" and prior["fault"] == "stop requested", (label, prior)
            else:
                sim.estop = True
                daemon.step(2)
                prior = daemon.call("status", {})
                assert prior["safety"] == "damping" and prior["fault"] == "emergency stop pressed", (label, prior)

            sim.data.xfrc_applied[sim.model.body("left_hand").id, 2] = 1e30
            daemon.step(1)
            assert sim.diverged is True, label

            st = daemon.call("status", {})
            assert st["safety"] == "damping", (label, st)
            assert st["simulation_diverged"] is True, (label, st)
            assert "simulation diverged" in st["fault"].lower(), (label, st)
            assert "restart" in st["fault"].lower() and "daemon" in st["fault"].lower(), (label, st)

            summary = _call_get_status(rob)
            assert summary["safety"] == "damping", (label, summary)
            assert summary["simulation_diverged"] is True, (label, summary)
            assert "simulation diverged" in summary["fault"].lower(), (label, summary)
            assert "restart" in summary["fault"].lower() and "daemon" in summary["fault"].lower(), (label, summary)

            stand_rep = daemon.call("stand", {})
            assert stand_rep["ok"] is False, (label, stand_rep)
            assert "simulation diverged" in stand_rep["reason"].lower(), (label, stand_rep)
            assert "restart" in stand_rep["reason"].lower() and "daemon" in stand_rep["reason"].lower(), (
                label,
                stand_rep,
            )

            servos_rep = daemon.call("set_servos", {"angles": {"neck_pan": 0.1}})
            assert servos_rep["ok"] is False and "simulation diverged" in servos_rep["reason"].lower(), (
                label,
                servos_rep,
            )

            # A subsequent stop RPC must not overwrite the unrecoverable divergence reason
            daemon.call("stop", {})
            st_after_stop = daemon.call("status", {})
            assert st_after_stop["simulation_diverged"] is True
            assert "simulation diverged" in st_after_stop["fault"].lower(), (label, st_after_stop)
        finally:
            daemon.stop()
            sim.close()

    # 2. KineBench record.fault surfaces divergence even when the agent called stop first
    ep = Episode(TASKS["count"], seed=0)
    try:
        ep.call("stop", {})
        ep.sim.data.xfrc_applied[ep.sim.model.body("left_hand").id, 2] = 1e30
        ep.daemon.step(2)
        assert ep.sim.diverged is True
        rec = ep.record(TASKS["count"].score(ep), "opus-r7-1", {"stop": "end_turn"})
        assert rec["error"] == "simulation diverged", rec
        assert "simulation diverged" in rec["fault"].lower(), rec
        assert "restart" in rec["fault"].lower() and "daemon" in rec["fault"].lower(), rec
    finally:
        ep.close()


def test_r8_carbon_r7_3_seeing_agent_handles_missing_image_or_text_without_stop_iteration(monkeypatch) -> None:
    """CARBON-R7-3: SeeingAgent.run() must never raise unhandled StopIteration or IndexError when look returns no
    image block (budget exhaustion or camera error) or locate returns no text block — budget/camera misses must record
    error=None instead of a harness ERR."""
    import dataclasses

    from kinebench import __main__ as kb_main
    from kinebench import agents as kb_agents
    from kinebench.episode import Block, Episode
    from kinebench.tasks import TASKS

    # 1. max_calls=2 exhausts budget before look -> scored miss with stop='calls', error=None
    short_calls = dataclasses.replace(TASKS["pick-named"], max_calls=2)
    monkeypatch.setitem(kb_main.TASKS, "r8-short-calls", short_calls)
    rec_calls = kb_main.run_one(kb_agents.SeeingAgent(), "r8-short-calls", 0)
    assert rec_calls["error"] is None, rec_calls
    assert rec_calls["stop"] == "calls", rec_calls
    assert rec_calls["success"] is False and rec_calls["tool_calls"] == 2, rec_calls

    # 2. robot_seconds=2.0 exhausts time budget before look -> scored miss with stop='time', error=None
    short_time = dataclasses.replace(TASKS["pick-named"], robot_seconds=2.0)
    monkeypatch.setitem(kb_main.TASKS, "r8-short-time", short_time)
    rec_time = kb_main.run_one(kb_agents.SeeingAgent(), "r8-short-time", 0)
    assert rec_time["error"] is None, rec_time
    assert rec_time["stop"] == "time", rec_time
    assert rec_time["success"] is False, rec_time

    # 3. Erroring look reply (no image block while not done) -> scored miss with error=None
    ep = Episode(TASKS["pick-named"], seed=0)
    try:
        orig_call = ep.call

        def fail_look(tool, arguments):
            if tool == "look":
                return [Block("text", "Failed: camera unavailable")]
            return orig_call(tool, arguments)

        monkeypatch.setattr(ep, "call", fail_look)
        usage = kb_agents.SeeingAgent().run(ep)
        assert usage["stop"] == "lost", usage
        rec_look = ep.record(TASKS["pick-named"].score(ep), "seer", usage, error=None)
        assert rec_look["error"] is None and rec_look["success"] is False, rec_look
    finally:
        ep.close()

    # 4. Empty locate reply -> returns cleanly without IndexError, error=None
    ep2 = Episode(TASKS["pick-named"], seed=0)
    try:
        orig_call2 = ep2.call

        def empty_locate(tool, arguments):
            if tool == "locate":
                return []
            return orig_call2(tool, arguments)

        monkeypatch.setattr(ep2, "call", empty_locate)
        usage2 = kb_agents.SeeingAgent().run(ep2)
        assert usage2["stop"] == "lost", usage2
        rec_loc = ep2.record(TASKS["pick-named"].score(ep2), "seer", usage2, error=None)
        assert rec_loc["error"] is None and rec_loc["success"] is False, rec_loc
    finally:
        ep2.close()


def test_r8_carbon_r7_4_strict_jsonl_load_blank_lines_and_success_validation(tmp_path, monkeypatch) -> None:
    """CARBON-R7-4: kinebench.__main__.load() and report() must reject non-RFC-8259 NaN/Infinity/-Infinity/1e400,
    skip blank/whitespace-only JSONL lines, and validate scored `success` values (bool or strict 0/1) so report()
    never emits `nan/1` or `nan%`."""
    import json
    import math

    from kinebench import __main__ as kb_main

    # 1. Reject NaN / Infinity / -Infinity / 1e400 in load() and report()
    for bad_line in (
        '{"task":"count","seed":0,"agent":"t","settings":{"temp":NaN},"error":null,"stop":"finish","success":false}\n',
        '{"task":"count","seed":0,"agent":"t","settings":{},"error":null,"stop":"finish","success":NaN}\n',
        '{"task":"count","seed":0,"agent":"t","settings":{},"error":null,"stop":"finish","success":Infinity}\n',
        '{"task":"count","seed":0,"agent":"t","settings":{},"error":null,"stop":"finish","success":-Infinity}\n',
        '{"task":"count","seed":0,"agent":"t","settings":{"x":1e400},"error":null,"stop":"finish","success":true}\n',
    ):
        p = tmp_path / "bad_const.jsonl"
        p.write_text(bad_line)
        with pytest.raises(ValueError):
            kb_main.load([p])
        with pytest.raises(ValueError):
            kb_main.report([p])

    # 2. Skip blank and whitespace-only lines cleanly
    p_blank = tmp_path / "blanks.jsonl"
    row_win = {
        "task": "count",
        "seed": 0,
        "agent": "clean",
        "settings": {},
        "error": None,
        "stop": "finish",
        "success": True,
    }
    row_loss = {
        "task": "count",
        "seed": 1,
        "agent": "clean",
        "settings": {},
        "error": None,
        "stop": "finish",
        "success": 0,
    }
    row_int_win = {
        "task": "count",
        "seed": 2,
        "agent": "clean",
        "settings": {},
        "error": None,
        "stop": "finish",
        "success": 1,
    }
    p_blank.write_text(
        "\n   \n"
        + json.dumps(row_win)
        + "\n\t \n"
        + json.dumps(row_loss)
        + "\n\n"
        + json.dumps(row_int_win)
        + "\n   \n"
    )
    loaded = kb_main.load([p_blank])
    assert len(loaded) == 3
    table = kb_main.report([p_blank])
    assert "2/3" in table and "| 67% |" in table and "nan" not in table.lower(), table

    # 3. Reject non-object JSONL rows
    p_nonobj = tmp_path / "nonobj.jsonl"
    p_nonobj.write_text("[1, 2, 3]\n")
    with pytest.raises(ValueError):
        kb_main.load([p_nonobj])

    # 4. Reject invalid scored `success` values in both JSONL load() and in-memory report()
    for bad_success in ("yes", None, 2, -1, 1.5):
        p_bad = tmp_path / "bad_success.jsonl"
        p_bad.write_text(
            json.dumps(
                {
                    "task": "count",
                    "seed": 0,
                    "agent": "t",
                    "settings": {},
                    "error": None,
                    "stop": "finish",
                    "success": bad_success,
                }
            )
            + "\n"
        )
        with pytest.raises(ValueError):
            kb_main.load([p_bad])
        with pytest.raises(ValueError):
            kb_main.report([p_bad])

    # Missing `success` on a scored record also raises ValueError
    p_missing = tmp_path / "missing_success.jsonl"
    p_missing.write_text(
        json.dumps({"task": "count", "seed": 0, "agent": "t", "settings": {}, "error": None, "stop": "finish"}) + "\n"
    )
    with pytest.raises(ValueError):
        kb_main.load([p_missing])

    # Direct report() defense-in-depth if load() yields float('nan') in `success`
    monkeypatch.setattr(
        kb_main,
        "load",
        lambda _paths: [
            {
                "task": "count",
                "seed": 0,
                "agent": "t",
                "settings": {},
                "error": None,
                "stop": "finish",
                "success": math.nan,
            }
        ],
    )
    with pytest.raises(ValueError):
        kb_main.report([p_blank])


def test_r9_opus_r8_1_2_and_neon_r8_1_strict_jsonl_unicode_schema_and_docs(tmp_path):
    """OPUS-R8-1/2 & NEON-R8-1:
    1. Valid RFC-8259 UTF-8 JSON lines containing U+2028, U+2029, or U+0085 load intact
       (never split by str.splitlines()), and all parse/schema errors name `{path}:{lineno}:`.
    2. `load()` validates `agent`, `task`, `stop`, and `usage.stop` types; historical/unknown
       task IDs are tabulated in their own column and counted in Overall, Errored, and exit status.
    3. `docs/plan.md` matches the 7 KineBench tasks and `docs/kinebench.md` includes `release`.
    """
    import json
    import re
    from pathlib import Path

    from kinebench import __main__ as kb_main
    from kinebench.tasks import TASKS

    repo_root = Path(__file__).resolve().parent.parent

    base_row = {
        "task": "count",
        "seed": 0,
        "agent": "a",
        "settings": {},
        "error": None,
        "stop": "finish",
        "success": True,
        "detail": "ok",
    }

    # 1. Valid RFC-8259 lines containing Unicode line separators (ensure_ascii=False) load intact.
    for sep in ("\u2028", "\u2029", "\u0085"):
        p_sep = tmp_path / f"sep_{ord(sep):04x}.jsonl"
        payload = {**base_row, "detail": f"a{sep}b"}
        p_sep.write_text(json.dumps(payload, ensure_ascii=False) + "\r\n", encoding="utf-8")
        recs = kb_main.load([p_sep])
        assert len(recs) == 1 and recs[0]["detail"] == f"a{sep}b"

    # Malformed line 2 reports exact file path and line number.
    p_trunc = tmp_path / "trunc.jsonl"
    p_trunc.write_text(json.dumps(base_row) + "\n" + json.dumps(base_row)[:-1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{p_trunc}:2:")):
        kb_main.load([p_trunc])

    # 2. Invalid schema fields (`agent`, `task`, `stop`, `usage.stop`) raise path:lineno ValueError.
    bad_rows = [
        {k: v for k, v in base_row.items() if k != "agent"},
        {k: v for k, v in base_row.items() if k != "task"},
        {**base_row, "agent": 7},
        {**base_row, "agent": "   "},
        {**base_row, "agent": ["a"]},
        {**base_row, "task": 99},
        {**base_row, "task": ""},
        {**base_row, "stop": ["finish"]},
        {**base_row, "stop": {"why": "finish"}},
        {**base_row, "stop": None, "usage": {"stop": ["finish"]}},
    ]
    for idx, bad in enumerate(bad_rows):
        p_bad = tmp_path / f"bad_schema_{idx}.jsonl"
        p_bad.write_text(json.dumps(base_row) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"{p_bad}:2:")):
            kb_main.load([p_bad])

    # Unknown / historical task IDs are tabulated cleanly: Overall, Errored, and errored() all match.
    p_hist = tmp_path / "hist.jsonl"
    hist_rows = [
        base_row,
        {**base_row, "task": "old-task", "seed": 0, "success": False},
        {**base_row, "task": "old-task", "seed": 1, "success": False},
        {**base_row, "task": "old-task", "seed": 2, "success": False, "error": "rate limit", "stop": "error"},
    ]
    p_hist.write_text("".join(json.dumps(r) + "\n" for r in hist_rows), encoding="utf-8")
    recs = kb_main.load([p_hist])
    assert len(recs) == 4 and kb_main.errored(recs) == 1
    table = kb_main.report([p_hist])
    assert "| old-task |" in table, table
    assert "0/2 (1 errored)" in table, table
    assert "| 33% |" in table, table  # 1/3 scored wins
    assert "| 1 errored |" in table, table

    # 3. NEON-R8-1: docs/plan.md task count and docs/kinebench.md tool summary stay in sync.
    plan_text = (repo_root / "docs" / "plan.md").read_text(encoding="utf-8")
    assert len(TASKS) == 7
    assert "seven seeded tasks in simulation" in plan_text
    assert "six seeded tasks in simulation" not in plan_text
    kb_doc = (repo_root / "docs" / "kinebench.md").read_text(encoding="utf-8")
    tool_table = kb_doc.split("| Tool | Does |", 1)[1].split("## Tasks", 1)[0]
    for tool_name in (
        "get_status", "stand", "point_head", "look", "locate", "walk_to",
        "turn", "pick", "place", "release", "show_face", "stop", "finish",
    ):
        assert f"`{tool_name}`" in tool_table, f"docs/kinebench.md tool table missing `{tool_name}`"


def test_r10_neon_r9_1_carbon_r9_1_strict_record_schema_whitespace_utf8_and_usage_stop(tmp_path, monkeypatch) -> None:
    """NEON-R9-1 & CARBON-R9-1:
    1. _validate_record() validates error (None|str, preserving legacy ''), settings (None|strict JSON dict),
       usage (None|dict with usage.stop None|str), and seed (omitted|None|non-bool int).
    2. load() uses RFC-8259 ASCII horizontal whitespace for blank lines (rejecting bare U+0085/U+2028/U+2029/FF),
       and wraps UTF-8 decode errors ({path}:) and deep-JSON RecursionError ({path}:{lineno}:) as ValueError.
    3. Episode.record(), _fallback_record(), run_one(), and run() coerce non-string usage.stop so run() never
       writes a JSONL record that report([path]) rejects."""
    import json
    import re
    import sys

    from kinebench import __main__ as kb_main
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    base_row = {
        "task": "count",
        "seed": 0,
        "agent": "a",
        "settings": {"effort": "high"},
        "error": None,
        "stop": "finish",
        "success": True,
        "usage": {"stop": "finish"},
    }

    # 1. Invalid error, settings, usage, usage.stop, and seed all fail with {path}:2: ValueError.
    invalid_rows = [
        {**base_row, "error": False, "success": "garbage"},
        {**base_row, "error": 0},
        {**base_row, "error": []},
        {**base_row, "error": {}},
        {**base_row, "settings": "fast"},
        {**base_row, "settings": [1, 2]},
        {**base_row, "settings": 123},
        {**base_row, "usage": 123},
        {**base_row, "usage": [1]},
        {**base_row, "usage": "finish"},
        {**base_row, "usage": {"stop": 123}},
        {**base_row, "usage": {"stop": False}},
        {**base_row, "usage": {"stop": ["finish"]}},
        {**base_row, "seed": True},
        {**base_row, "seed": False},
        {**base_row, "seed": "0"},
        {**base_row, "seed": 1.5},
        {**base_row, "seed": [0]},
    ]
    for idx, bad in enumerate(invalid_rows):
        p = tmp_path / f"bad_r10_{idx}.jsonl"
        p.write_text(json.dumps(base_row) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"{p}:2:")):
            kb_main.load([p])
        with pytest.raises(ValueError, match=re.escape(f"{p}:2:")):
            kb_main.report([p])

    # Overly nested settings (depth > MAX_ARG_DEPTH) and in-memory non-JSON-serializable settings are rejected too.
    deep_settings: dict = {}
    cursor = deep_settings
    for _ in range(70):
        nxt: dict = {}
        cursor["a"] = nxt
        cursor = nxt
    p_deep_settings = tmp_path / "deep_settings.jsonl"
    p_deep_settings.write_text(json.dumps({**base_row, "settings": deep_settings}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{p_deep_settings}:1:")):
        kb_main.load([p_deep_settings])
    with pytest.raises(ValueError):
        kb_main._validate_record({**base_row, "settings": {1: "int-key"}})
    with pytest.raises(ValueError):
        kb_main._validate_record({**base_row, "settings": {"bad": float("nan")}})
    with pytest.raises(ValueError):
        kb_main._validate_record({**base_row, "settings": {"bad": object()}})

    # Legacy empty-string error: "" stays valid and errored, and omitted/None optional fields stay valid.
    p_legacy = tmp_path / "legacy_valid.jsonl"
    legacy_rows = [
        {"task": "count", "agent": "a", "success": True},
        {"task": "count", "seed": None, "agent": "a", "settings": None, "usage": None, "error": None, "success": 1},
        {"task": "count", "seed": 2, "agent": "a", "settings": {}, "usage": {"stop": None}, "error": "", "stop": "error"},
    ]
    p_legacy.write_text("".join(json.dumps(r) + "\n" for r in legacy_rows), encoding="utf-8")
    loaded_legacy = kb_main.load([p_legacy])
    assert len(loaded_legacy) == 3 and kb_main.errored(loaded_legacy) == 1

    # 2. Bare non-RFC-8259 whitespace lines are rejected with {path}:2:, while ASCII blank lines are skipped.
    for ch in ("\u0085", "\u2028", "\u2029", "\x0c"):
        p_ws = tmp_path / f"ws_{ord(ch):04x}.jsonl"
        p_ws.write_text(json.dumps(base_row) + "\n" + ch + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"{p_ws}:2:")):
            kb_main.load([p_ws])

    # Deeply nested JSON line triggering RecursionError is wrapped as ValueError with {path}:2:.
    depth = max(sys.getrecursionlimit() * 3, 5000)
    p_rec = tmp_path / "rec.jsonl"
    p_rec.write_text(json.dumps(base_row) + "\n" + ("[" * depth + "]" * depth) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{p_rec}:2:")):
        kb_main.load([p_rec])

    # Invalid UTF-8 file raises ValueError naming {path}:.
    p_utf8 = tmp_path / "bad_utf8.jsonl"
    p_utf8.write_bytes(b"\xff\xfe\x00\n")
    with pytest.raises(ValueError, match=re.escape(f"{p_utf8}:")):
        kb_main.load([p_utf8])

    # Markdown cell sanitization prevents raw pipes or newlines from breaking table row structure.
    md = kb_main._format_report(
        [
            {
                **base_row,
                "agent": "model|a\nb",
                "task": "old|task",
                "stop": "end|turn\r\n",
                "settings": {"note": "x|y\nz"},
            }
        ]
    )
    md_lines = md.splitlines()
    assert len(md_lines) == 4, md
    assert r"model\|a b" in md_lines[-1] and r"old\|task" in md_lines[0], md

    # 3. Writer/reader round-trip: non-string usage.stop is sanitized in Episode.record(), _fallback_record(), run_one(), run().
    ep = Episode(TASKS["count"], seed=0)
    try:
        rec = ep.record(TASKS["count"].score(ep), "num-stop", {"stop": 123, "turns": 1})
        assert rec["usage"]["stop"] == "123"
        kb_main._validate_record(rec)
    finally:
        ep.close()

    fb = kb_main._fallback_record("count", 0, "num-stop", {}, "boom", usage={"stop": 456})
    assert fb["usage"]["stop"] == "456"
    kb_main._validate_record(fb)

    class IntStopAgent:
        name = "int-stop"
        settings = {"effort": "low"}

        def run(self, episode: Episode) -> dict:
            episode.call("finish", {"answer": "1"})
            return {"stop": 123, "turns": 1}

    monkeypatch.setattr(kb_main.agents, "make", lambda _spec: IntStopAgent())
    out_path = kb_main.run("int-stop", ["count"], [0], tmp_path / "out_int_stop")
    loaded_run = kb_main.load([out_path])
    assert len(loaded_run) == 1 and loaded_run[0]["usage"]["stop"] == "123"
    assert (out_path.parent / "summary.md").exists()


def test_r10_carbon_r9_2_sim_clock_rewind_pre_step_nan_and_set_hand_payload() -> None:
    """CARBON-R9-2:
    1. SimRobot.now() latches divergence and returns _last_finite_time on any finite rewind (data.time < _last_finite_time),
       including negative data.time at t=0, pre-divergence rewind, and post-divergence rewind.
    2. SimRobot.diverged detects pre-step() non-finite qpos/qvel and latches divergence so unthreaded Daemon status/camera
       fail closed immediately.
    3. SimRobot.set_hand_payload() checks self.diverged before mutating hand mass or calling mj_forward."""
    import math

    from lowlevel.daemon import Daemon

    # 1a. Pre-divergence finite rewind (-10.0 and 0.0) latches divergence and never rewinds.
    for rewound in (-10.0, 0.0):
        sim = SimRobot(body=STAND)
        try:
            for _ in range(100):
                sim.step()
            t_before = sim.now()
            assert t_before >= 0.2 and not sim.diverged
            sim.data.time = rewound
            assert sim.now() == pytest.approx(t_before, abs=1e-9), (rewound, sim.now(), t_before)
            assert sim.diverged is True, rewound
            assert float(sim.data.time) == pytest.approx(t_before, abs=1e-9)
            assert all(not n.powered and n.mode == rs.Mode.RESET for n in sim.actuators.values())
            sim.step()
            assert sim.now() == pytest.approx(t_before, abs=1e-9)
        finally:
            sim.close()

    # 1b. Negative data.time at t=0.0 latches divergence and clamps to 0.0.
    sim_neg = SimRobot(body=STAND)
    try:
        sim_neg.data.time = -1.0
        assert sim_neg.now() == 0.0 and sim_neg.diverged is True
        assert float(sim_neg.data.time) == 0.0
    finally:
        sim_neg.close()

    # 1c. Post-divergence finite rewind clamps data.time back to _last_finite_time.
    sim_post = SimRobot(body=STAND)
    try:
        for _ in range(100):
            sim_post.step()
        t_before = sim_post.now()
        sim_post.data.xfrc_applied[sim_post.model.body("left_hand").id, 2] = 1e30
        sim_post.step()
        assert sim_post.diverged is True
        t_div = sim_post.now()
        assert t_div >= t_before
        for rewound in (-5.0, 0.0, t_div - 0.01):
            sim_post.data.time = rewound
            assert sim_post.now() == pytest.approx(t_div, abs=1e-9), (rewound, sim_post.now(), t_div)
            assert float(sim_post.data.time) == pytest.approx(t_div, abs=1e-9)
    finally:
        sim_post.close()

    # 2. Pre-step() non-finite qpos/qvel detected immediately by .diverged and unthreaded Daemon status/camera.
    for which in ("qpos", "qvel"):
        sim_nan = SimRobot(body=STAND)
        daemon = Daemon(sim_nan, None, balancing=False)
        daemon.start(threaded=False)
        try:
            assert daemon.call("stand", {})["ok"] is True
            daemon.step(10)
            assert daemon.call("status", {})["simulation_diverged"] is False
            if which == "qpos":
                sim_nan.data.qpos[0] = math.nan
            else:
                sim_nan.data.qvel[0] = math.inf
            st = daemon.call("status", {})
            assert sim_nan.diverged is True, which
            assert st["simulation_diverged"] is True and st["safety"] == "damping", (which, st)
            assert "simulation diverged" in st["fault"].lower(), (which, st)
            with pytest.raises(RuntimeError, match="simulation diverged"):
                daemon.call("camera", {"name": "depth"})
        finally:
            daemon.stop()
            sim_nan.close()

    # 3. SimRobot.set_hand_payload() refuses post-divergence without mutating model.body_mass or calling mj_forward.
    sim_pl = SimRobot(body=STAND)
    try:
        hand_id = sim_pl.model.body("left_hand").id
        bare_mass = float(sim_pl.model.body_mass[hand_id])
        for _ in range(20):
            sim_pl.step()
        sim_pl.data.qpos[0] = math.nan
        with pytest.raises(RuntimeError, match="simulation diverged"):
            sim_pl.set_hand_payload("left", 0.4)
        assert sim_pl.diverged is True
        assert float(sim_pl.model.body_mass[hand_id]) == pytest.approx(bare_mass, abs=1e-9)
    finally:
        sim_pl.close()


def test_r10_neon_r9_2_next_period_and_daemon_non_finite_clocks() -> None:
    """NEON-R9-2: next_period() and ControlLoop.tick() handle ±inf/nan/extreme clocks without infinite looping
    under Daemon.lock or raising ValueError on finite-to-+inf transitions."""
    import json
    import math
    from types import SimpleNamespace

    from lowlevel.control import next_period
    from lowlevel.daemon import Daemon
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import SIMULATION_DIVERGED
    from spec.robot import SERVO_JOINTS

    # 1. Direct next_period() edge cases must all return immediately without raising or looping.
    for scheduled, now, dt in (
        (math.inf, math.inf, 0.004),
        (-math.inf, -math.inf, 0.004),
        (0.0, math.inf, 0.004),
        (0.0, -math.inf, 0.004),
        (0.0, math.nan, 0.004),
        (math.nan, math.nan, 0.004),
        (math.inf, 1.0, 0.004),
        (-1e308, 1e308, 0.004),
        (0.0, 1e20, 0.004),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, math.nan),
    ):
        nxt, missed = next_period(scheduled, now, dt)
        assert isinstance(nxt, float) and isinstance(missed, int) and missed >= 0

    class NonFiniteClockHw:
        body = SimpleNamespace(lower="stand", lower_joints=(), joints=(), floating=False, base_height=0.8)
        buses: dict[int, object] = {}

        def __init__(self, initial_t: float) -> None:
            self.t = initial_t
            self._servos = {s.name: 0.0 for s in SERVO_JOINTS}

        def now(self) -> float:
            return self.t

        def sleep_until(self, target: float) -> None:
            if math.isfinite(target) and math.isfinite(self.t) and target > self.t:
                self.t = target

        def pace(self, _target: float) -> None:
            pass

        def read_imu(self):
            return None

        def imu_report(self) -> dict:
            return {}

        def estop_pressed(self) -> bool:
            return False

        def bridge_alive(self) -> bool:
            return True

        def resistor_hot(self) -> bool:
            return False

        def battery(self) -> BatteryReading:
            return BatteryReading(46.0, self.t)

        def motor_power(self) -> MotorPowerReading:
            return MotorPowerReading(True, self.t)

        def cut_motor_power(self) -> None:
            pass

        def board_report(self) -> dict:
            return {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}

        def set_servo(self, name: str, angle: float) -> None:
            self._servos[name] = angle

        def servo_angles(self) -> dict[str, float]:
            return dict(self._servos)

        def servo_faults(self) -> dict[str, str]:
            return {}

        def close(self) -> None:
            pass

    # 2. Starting directly at ±inf/nan and stepping never hangs or sets loop_error.
    for bad_t in (math.inf, -math.inf, math.nan):
        hw = NonFiniteClockHw(bad_t)
        d = Daemon(hw, None, balancing=False, walk_arming=False)  # type: ignore[arg-type]
        d.start(threaded=False)
        try:
            d.step(2)
            assert d.loop_error is None, (bad_t, d.loop_error)
            st = d.call("status", {})
            assert st["simulation_diverged"] is True and st["fault"] == SIMULATION_DIVERGED, (bad_t, st)
            json.dumps(st, allow_nan=False)
        finally:
            d.stop()

    # 3. Finite-to-±inf/nan mid-run transition trips SIMULATION_DIVERGED with loop_error=None.
    for bad_t in (math.inf, -math.inf, math.nan):
        hw = NonFiniteClockHw(0.0)
        d = Daemon(hw, None, balancing=False, walk_arming=False)  # type: ignore[arg-type]
        d.start(threaded=False)
        try:
            assert d.call("stand", {})["ok"] is True
            d.step(2)
            hw.t = bad_t
            d.step(2)
            assert d.loop_error is None, (bad_t, d.loop_error)
            st = d.call("status", {})
            assert st["simulation_diverged"] is True and st["fault"] == SIMULATION_DIVERGED, (bad_t, st)
            stand_rep = d.call("stand", {})
            assert stand_rep["ok"] is False and stand_rep["reason"] == SIMULATION_DIVERGED, (bad_t, stand_rep)
            json.dumps(st, allow_nan=False)
        finally:
            d.stop()


def test_r10_neon_r9_3_episode_think_breaks_on_loop_error_and_stalled_clock(monkeypatch) -> None:
    """NEON-R9-3: Episode.think() breaks immediately when daemon.loop_error latches or robot_time stops advancing,
    while preserving normal sub-tick think() advancement across the initial scheduled=0.0 tick."""
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    # 1. Failing control loop tick sets daemon.loop_error and Episode.think() exits promptly (no infinite loop).
    ep1 = Episode(TASKS["count"], seed=0)
    try:
        def boom() -> None:
            raise RuntimeError("injected tick failure")

        monkeypatch.setattr(ep1.daemon.loop, "tick", boom)
        ep1.think(0.5)
        assert ep1.daemon.loop_error is not None
        assert ep1.daemon.loop_errors == 1, ep1.daemon.loop_errors
    finally:
        ep1.close()

    # 2. Stalled robot_time without loop_error breaks promptly after at most 2 stalled iterations.
    ep2 = Episode(TASKS["count"], seed=0)
    try:
        step_calls = 0

        def noop_step(ticks: int = 1) -> None:
            nonlocal step_calls
            step_calls += ticks

        monkeypatch.setattr(ep2.daemon, "step", noop_step)
        ep2.think(0.002)
        assert step_calls == 2, step_calls
    finally:
        ep2.close()

    # 3. Healthy brand-new episode at t=0.0 calling think(0.002) still advances past initial scheduled=0.0 tick.
    ep3 = Episode(TASKS["count"], seed=0)
    try:
        assert ep3.robot_time == 0.0
        ep3.think(0.002)
        assert ep3.robot_time >= 0.002, ep3.robot_time
        assert ep3.thinking_seconds >= 0.002, ep3.thinking_seconds
    finally:
        ep3.close()


def test_r10_carbon_r9_3_zero_can_hardware_stand_and_set_arms() -> None:
    """CARBON-R9-3: ControlLoop and Daemon.rpc_set_arms filter ARM_JOINTS against hardware.body.joints so 0-CAN-joint
    Hardware can stand, step, and cleanly reject unknown arm joints without KeyError."""
    from types import SimpleNamespace

    from lowlevel.daemon import Daemon
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from spec.robot import SERVO_JOINTS

    class ZeroCanHw:
        body = SimpleNamespace(lower="stand", lower_joints=(), joints=(), floating=False, base_height=0.8)
        buses: dict[int, object] = {}
        diverged = False

        def __init__(self) -> None:
            self._t = 0.0
            self._servos = {s.name: 0.0 for s in SERVO_JOINTS}

        def now(self) -> float:
            return self._t

        def sleep_until(self, target: float) -> None:
            if target > self._t:
                self._t = target

        def pace(self, _target: float) -> None:
            pass

        def read_imu(self):
            return None

        def imu_report(self) -> dict:
            return {}

        def estop_pressed(self) -> bool:
            return False

        def bridge_alive(self) -> bool:
            return True

        def resistor_hot(self) -> bool:
            return False

        def battery(self) -> BatteryReading:
            return BatteryReading(46.0, self._t)

        def motor_power(self) -> MotorPowerReading:
            return MotorPowerReading(True, self._t)

        def cut_motor_power(self) -> None:
            pass

        def set_servo(self, name: str, angle: float) -> None:
            self._servos[name] = angle

        def servo_angles(self) -> dict[str, float]:
            return dict(self._servos)

        def servo_faults(self) -> dict[str, str]:
            return {}

    hw = ZeroCanHw()
    d = Daemon(hw, None, balancing=False, walk_arming=False)  # type: ignore[arg-type]
    d.start(threaded=False)
    try:
        stand_rep = d.call("stand", {})
        assert stand_rep["ok"] is True, stand_rep
        d.step(5)
        st = d.call("status", {})
        assert st["behaviour"] == "stand" and st["safety"] == "running", st
        assert st["joints"] == {} and st["hottest_joint"] is None, st

        bad_arms = d.call("set_arms", {"angles": {"left_shoulder_pitch": 0.2}})
        assert bad_arms["ok"] is False and "left_shoulder_pitch" in bad_arms["reason"], bad_arms
        empty_arms = d.call("set_arms", {"angles": {}})
        assert empty_arms["ok"] is True and empty_arms["applied"] == {}, empty_arms
    finally:
        d.stop()


def test_r10_carbon_r9_4_daemon_rpc_status_strict_json_on_non_finite_telemetry() -> None:
    """CARBON-R9-4: Daemon.rpc_status sanitizes NaN/±Inf in battery_volts, hottest_joint (order-independently),
    joints, overload, and settle_last to None, and _Handler writes strict RFC-8259 JSON (allow_nan=False)."""
    import dataclasses
    import json
    import math
    import socket
    import threading

    from lowlevel.daemon import Daemon, Server

    sim = SimRobot(body=STAND)
    d = Daemon(sim, None, balancing=False)
    d.start(threaded=False)
    server = Server(d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        joints = list(sim.body.joints)
        assert len(joints) >= 2
        j0, j1 = joints[0].name, joints[1].name

        for bad in (math.nan, math.inf, -math.inf):
            sim.battery_volts = bad
            d.loop.settle_last = bad
            d.loop.robot.supervisor.overload[j1] = bad
            # Put non-finite telemetry on a NON-FIRST joint to verify order-independent hottest_joint handling.
            orig = d.loop.robot.states[j1]
            d.loop.robot.states[j1] = dataclasses.replace(orig, position=bad, torque=bad, temperature=bad)
            try:
                st = d.call("status", {})
                assert st["battery_volts"] is None, (bad, st["battery_volts"])
                assert st["settle_last"] is None, (bad, st["settle_last"])
                assert st["hottest_joint"] is None, (bad, st["hottest_joint"])
                assert st["overload"][j1] is None, (bad, st["overload"][j1])
                # CARBON-R10-1: joints with non-finite readings are omitted rather than emitting None-valued angles.
                assert j1 not in st["joints"], (bad, st["joints"])
                assert st["joints"][j0]["celsius"] is not None
                raw = json.dumps(st, allow_nan=False)
                json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

                # Verify live TCP _Handler also emits strict RFC-8259 JSON.
                with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=2.0) as sock:
                    sock.sendall(b'{"id": 1, "method": "status", "params": {}}\n')
                    line = sock.makefile("r").readline()
                parsed = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
                assert parsed["id"] == 1 and "result" in parsed, parsed
                assert parsed["result"]["battery_volts"] is None
                assert parsed["result"]["hottest_joint"] is None
            finally:
                d.loop.robot.states[j1] = orig
                d.loop.robot.supervisor.overload[j1] = 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        d.stop()
        sim.close()


def test_r10_carbon_r9_5_walk_eval_long_helpers_close_sim_robots(tmp_path, monkeypatch) -> None:
    """CARBON-R9-5: walk_eval.paced_laps(), clock_runs(), and gate_runs() close every SimRobot created via standing(),
    including when endurance() raises."""
    from types import SimpleNamespace

    created: list[SimpleNamespace] = []

    def fake_standing(_policy_path):
        hw = SimpleNamespace(closed=0)

        def close() -> None:
            hw.closed += 1

        hw.close = close
        created.append(hw)
        return SimpleNamespace(hardware=hw)

    dummy_endurance = walk_eval.Endurance("dummy", 1.0, "", {j.name: 0.0 for j in LEGS.lower_joints})

    monkeypatch.setattr(walk_eval, "standing", fake_standing)
    monkeypatch.setattr(walk_eval, "endurance", lambda *_a, **_k: dummy_endurance)
    monkeypatch.setattr(walk_eval, "lap_rest", lambda *_a, **_k: (10.0, dummy_endurance))

    policy = tmp_path / "walk.onnx"
    walk_eval.paced_laps(policy, laps=1, metres=5.0)
    walk_eval.clock_runs(policy, rest=10.0)
    walk_eval.gate_runs(policy)
    assert len(created) == 6, len(created)
    assert all(hw.closed == 1 for hw in created), [hw.closed for hw in created]

    # Exception path inside endurance() must still close the SimRobot.
    created.clear()

    def boom(*_a, **_k):
        raise RuntimeError("endurance failed")

    monkeypatch.setattr(walk_eval, "endurance", boom)
    with pytest.raises(RuntimeError, match="endurance failed"):
        walk_eval.paced_laps(policy, laps=1, metres=5.0)
    assert len(created) == 1 and created[0].closed == 1


def test_r11_neon_r10_1_set_payload_rejects_non_finite_weigh_without_mutating_or_crashing_tcp() -> None:
    """NEON-R10-1: Daemon.rpc_set_payload in weigh mode (kg=None) and direct non-finite calls must validate finiteness
    before clamping/assigning targets.payload, leaving live targets.payload intact and returning strict RFC-8259 JSON
    over live TCP."""
    import dataclasses
    import json
    import math
    import socket
    import threading

    from lowlevel.daemon import Daemon, Server
    from lowlevel.hardware import ImuSample

    sim = SimRobot(body=STAND)
    d = Daemon(sim, None, balancing=False)
    d.start(threaded=False)
    server = Server(d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert d.call("stand", {})["ok"] is True
        d.step(5)

        def tcp_call(req_id: int, method: str, params: dict) -> dict:
            with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=2.0) as sock:
                sock.sendall((json.dumps({"id": req_id, "method": method, "params": params}) + "\n").encode())
                line = sock.makefile("r").readline()
            return json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

        # Seed a known live payload so we verify refusal preserves existing targets.payload intact.
        assert d.call("set_payload", {"side": "left", "kg": 0.25})["ok"] is True
        assert d.loop.targets.payload == {"left": 0.25}

        # 1. Non-finite arm torque (nan, +inf, -inf) and non-finite arm position on left_elbow.
        orig_elbow = d.loop.robot.states["left_elbow"]
        for req_id, patch in enumerate(
            [
                {"torque": math.nan},
                {"torque": math.inf},
                {"torque": -math.inf},
                {"position": math.nan},
                {"position": math.inf},
            ],
            start=10,
        ):
            d.loop.robot.states["left_elbow"] = dataclasses.replace(orig_elbow, **patch)
            try:
                reply = tcp_call(req_id, "set_payload", {"side": "left"})
                assert "result" in reply and "error" not in reply, (patch, reply)
                res = reply["result"]
                assert res["ok"] is False and res["measured"] is None, (patch, res)
                assert res["applied"] == pytest.approx(0.25), (patch, res)
                assert d.loop.targets.payload == {"left": 0.25}, (patch, d.loop.targets.payload)
            finally:
                d.loop.robot.states["left_elbow"] = orig_elbow

        # 2. Non-finite or degenerate IMU quaternion while standing with empty right payload must not set 0.5 kg.
        orig_imu = d.loop.robot.imu
        assert orig_imu is not None
        for req_id, bad_quat in enumerate(
            [
                (math.nan, 0.0, 0.0, 1.0),
                (math.inf, 0.0, 0.0, 1.0),
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 10.0, 0.0, 0.0),
            ],
            start=20,
        ):
            d.loop.robot.imu = ImuSample(orig_imu.time, bad_quat, (0.0, 0.0, 0.0))
            try:
                reply = tcp_call(req_id, "set_payload", {"side": "right"})
                assert "result" in reply and "error" not in reply, (bad_quat, reply)
                res = reply["result"]
                assert res["ok"] is False and res["measured"] is None and res["applied"] == 0.0, (bad_quat, res)
                assert "right" not in d.loop.targets.payload, (bad_quat, d.loop.targets.payload)
            finally:
                d.loop.robot.imu = orig_imu

        # 3. Direct in-process rpc_set_payload call with non-finite kg refuses cleanly without mutating payload.
        for bad_kg in (math.nan, math.inf, -math.inf):
            direct = d.rpc_set_payload("left", bad_kg)
            assert direct["ok"] is False and direct["measured"] is None and direct["applied"] == pytest.approx(0.25)
            json.dumps(direct, allow_nan=False)
            assert d.loop.targets.payload == {"left": 0.25}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        d.stop()
        sim.close()


def test_r11_neon_r10_2_kinebench_load_splits_lf_only_and_preserves_physical_line_numbers(tmp_path) -> None:
    """NEON-R10-2: kinebench.__main__.load() must read without universal-newline translation so bare CR never splits
    multiple objects on one physical line and stray CR before CRLF never shifts {path}:{lineno}: diagnostics."""
    import json
    import re

    from kinebench import __main__ as kb_main

    row = json.dumps({"task": "count", "agent": "a", "success": True})

    # 1. Bare CR separating two JSON objects on physical line 1 must fail at {path}:1:, not load 2 records.
    p_bare_cr = tmp_path / "bare_cr.jsonl"
    p_bare_cr.write_bytes(f"{row}\r{row}\n".encode())
    with pytest.raises(ValueError, match=re.escape(f"{p_bare_cr}:1:")):
        kb_main.load([p_bare_cr])

    # 2. Stray CR before CRLF (\r\r\n) on physical line 1 must not expand into a phantom blank line shifting line 2 to 3.
    p_cr_shift = tmp_path / "cr_shift.jsonl"
    bad_line2 = json.dumps({"task": "count", "agent": "a"})  # missing success
    p_cr_shift.write_bytes(f"{row}\r\r\n{bad_line2}\n".encode())
    with pytest.raises(ValueError, match=re.escape(f"{p_cr_shift}:2:")):
        kb_main.load([p_cr_shift])

    # 3. Standard CRLF records and CRLF blank lines still load cleanly.
    p_crlf = tmp_path / "crlf_ok.jsonl"
    p_crlf.write_bytes(f"{row}\r\n  \t\r\n{row}\r\n".encode())
    assert len(kb_main.load([p_crlf])) == 2


def test_r11_neon_r10_3_daemon_status_rejects_non_finite_and_degenerate_imu_quaternions() -> None:
    """NEON-R10-3: Daemon.rpc_status must report tilt_degrees=None, yaw=None, and gravity=None for non-finite or
    non-unit/zero IMU quaternions while keeping gyro independently gated on finiteness."""
    import json
    import math

    from lowlevel.daemon import Daemon
    from lowlevel.hardware import ImuSample

    sim = SimRobot(body=STAND)
    d = Daemon(sim, None, balancing=False)
    d.start(threaded=False)
    try:
        d.step(5)
        now = sim.now()
        bad_quats = [
            (math.nan, 0.0, 0.0, 1.0),
            (math.inf, 0.0, 0.0, 1.0),
            (-math.inf, 0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0, math.nan),
            (0.0, 0.0, 0.0, 0.0),
            (1e200, 0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0, 0.0),
            (1e-8, 0.0, 0.0, 0.0),
        ]
        for quat in bad_quats:
            d.loop.robot.imu = ImuSample(now, quat, (0.1, -0.2, 0.3))
            st = d.call("status", {})
            assert st["tilt_degrees"] is None, (quat, st["tilt_degrees"])
            assert st["yaw"] is None, (quat, st["yaw"])
            assert st["gravity"] is None, (quat, st["gravity"])
            assert st["gyro"] == [0.1, -0.2, 0.3], (quat, st["gyro"])
            json.dumps(st, allow_nan=False)

        # Valid unit quaternion with non-finite gyro keeps orientation fields and nulls gyro only.
        d.loop.robot.imu = ImuSample(now, (1.0, 0.0, 0.0, 0.0), (math.nan, 0.0, 0.0))
        st_valid_q = d.call("status", {})
        assert st_valid_q["tilt_degrees"] == pytest.approx(0.0)
        assert st_valid_q["yaw"] == pytest.approx(0.0)
        assert st_valid_q["gravity"] == [0.0, 0.0, -1.0]
        assert st_valid_q["gyro"] is None
        json.dumps(st_valid_q, allow_nan=False)
    finally:
        d.stop()
        sim.close()


def test_r11_neon_r10_4_supervisor_walk_rest_handles_huge_and_non_finite_torques() -> None:
    """NEON-R10-4: Supervisor.walk_rest must fail closed with a refusal string (never OverflowError) on huge finite
    torques (±1e200) and non-finite torques (NaN, ±Inf)."""
    import dataclasses
    import math

    from lowlevel.robot import JointState
    from lowlevel.safety import Supervisor

    sup = Supervisor()
    joint = sup.joints[0]
    base_states = {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), 1.0) for j in sup.joints}
    sup.overload[joint.name] = sup.limits.overload_walk + 0.1

    for bad_torque in (1e200, -1e200, math.nan, math.inf, -math.inf, joint.actuator.stall_torque):
        states = dict(base_states)
        states[joint.name] = dataclasses.replace(base_states[joint.name], torque=bad_torque)
        refusal = sup.walk_rest(states)
        assert isinstance(refusal, str) and joint.name in refusal and "does not recover" in refusal, (
            bad_torque,
            refusal,
        )

    # Below stall torque still computes a finite recovery wait.
    ok_refusal = sup.walk_rest(base_states)
    assert isinstance(ok_refusal, str) and "stand for about" in ok_refusal, ok_refusal


def test_r11_carbon_r10_1_daemon_status_omits_non_finite_entries_and_skills_survive_safely() -> None:
    """CARBON-R10-1: Daemon.rpc_status omits non-finite entries from servos/held/payload/joints (no None values) and
    sanitizes velocity_command to 0.0; ControlLoop.set_held rejects non-finite widths; skills/robot.py never raises
    TypeError on non-finite telemetry or synthetic None fields and halts safely mid-walk."""
    import dataclasses
    import json
    import math

    from kinebench.tasks import TABLE
    from lowlevel.client import SteppingLink
    from lowlevel.daemon import Daemon
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import CameraUnavailable, LinkCameras

    # 1. ControlLoop.set_held and Daemon.rpc_set_held reject non-finite widths without mutating targets.held.
    sim_held = SimRobot(body=STAND)
    d_held = Daemon(sim_held, None, balancing=False)
    d_held.start(threaded=False)
    try:
        for bad in (math.nan, math.inf, -math.inf):
            refused = d_held.loop.set_held("left", bad)
            assert isinstance(refused, str) and refused, (bad, refused)
            assert "left" not in d_held.loop.targets.held, (bad, d_held.loop.targets.held)

            rep = d_held.rpc_set_held("left", bad)
            assert rep["ok"] is False and "left" not in rep["held"], (bad, rep)
            json.dumps(rep, allow_nan=False)

        # Even if internal targets are corrupted directly, rpc_status omits non-finite entries and zeros velocity_command.
        d_held.loop.targets.held["left"] = math.nan
        d_held.loop.targets.payload["right"] = math.inf
        d_held.loop.targets.velocity = (math.nan, math.inf, -math.inf)
        j_bad = sim_held.body.joints[0].name
        orig_j = d_held.loop.robot.states[j_bad]
        d_held.loop.robot.states[j_bad] = dataclasses.replace(orig_j, position=math.nan)
        orig_servos = sim_held.servo_angles
        sim_held.servo_angles = lambda: {**orig_servos(), "neck_pan": math.nan}  # type: ignore[method-assign]
        try:
            st = d_held.call("status", {})
            assert "neck_pan" not in st["servos"], st["servos"]
            assert "left" not in st["held"], st["held"]
            assert "right" not in st["payload"], st["payload"]
            assert j_bad not in st["joints"], st["joints"]
            assert st["velocity_command"] == [0.0, 0.0, 0.0], st["velocity_command"]
            json.dumps(st, allow_nan=False)
        finally:
            sim_held.servo_angles = orig_servos  # type: ignore[method-assign]
            d_held.loop.robot.states[j_bad] = orig_j
            d_held.loop.targets.held.clear()
            d_held.loop.targets.payload.clear()
            d_held.loop.targets.velocity = (0.0, 0.0, 0.0)
    finally:
        d_held.stop()
        sim_held.close()

    # 2. skills/robot.py survives non-finite servos, omitted/None joint angles, and None clock without TypeError.
    sim = SimRobot(body=STAND, props=[TABLE])
    d = Daemon(sim, None, balancing=False)
    d.start(threaded=False)
    try:
        link = SteppingLink(d)
        r = Robot(link, LinkCameras(link), SimPhone(link))
        assert r.stand().ok and r.point_head(0.0, 34.0).ok

        orig_servo = sim.servo_angles
        sim.servo_angles = lambda: {**orig_servo(), "neck_pan": math.nan}  # type: ignore[method-assign]
        try:
            st = d.call("status", {})
            assert "neck_pan" not in st["servos"], st["servos"]
            loc = r.locate(320, 240)
            assert not loc.ok and "neck" in loc.detail.lower(), loc
            # _look_from must not raise TypeError on omitted or synthetic None neck_pan
            r._look_from(st, 0.0)
            r._look_from({**st, "servos": {**st["servos"], "neck_pan": None}}, 0.0)
        finally:
            sim.servo_angles = orig_servo  # type: ignore[method-assign]

        # Non-finite arm joint angles via Daemon.rpc_status AND synthetic None-valued joint dicts
        for bad_j in ("left_shoulder_pitch", "left_wrist_roll"):
            orig = d.loop.robot.states[bad_j]
            d.loop.robot.states[bad_j] = dataclasses.replace(orig, position=math.nan)
            try:
                st_j = {**d.call("status", {}), "held": {"left": 0.04}}
                assert bad_j not in st_j["joints"]
                r._fold_held_arms(st_j)
                # Synthetic None angle must also not raise TypeError
                st_none = {**st_j, "joints": {**st_j["joints"], bad_j: {"angle": None}}}
                r._fold_held_arms(st_none)
            finally:
                d.loop.robot.states[bad_j] = orig

        assert r.point_head(0.0, 34.0).ok
        orig_el = d.loop.robot.states["left_elbow"]
        d.loop.robot.states["left_elbow"] = dataclasses.replace(orig_el, position=math.nan)
        try:
            st_el = d.call("status", {})
            assert "left_elbow" not in st_el["joints"]
            # Must execute through _own_body without raising TypeError on omitted joint
            r._path_blocked(st_el, 0.5)
            # Synthetic None angle inside joints must raise CameraUnavailable (not TypeError)
            st_el_none = {**st_el, "joints": {**st_el["joints"], "left_elbow": {"angle": None}}}
            with pytest.raises(CameraUnavailable, match="no finite reading of joint angle"):
                r._path_blocked(st_el_none, 0.5)
            # pick() must fail cleanly via Outcome(ok=False) (not KeyError/TypeError)
            pick_out = r.pick(0.30, 0.15, 0.0)
            assert not pick_out.ok, pick_out
        finally:
            d.loop.robot.states["left_elbow"] = orig_el

        # _hold() must still send set_arms for healthy arm joints when one arm joint has angle=None
        captured_arms: list[dict] = []

        class _SyntheticLink:
            def call(self, method: str, **params):
                if method == "status":
                    return {
                        "time": 1.0,
                        "safety": "running",
                        "joints": {
                            "left_elbow": {"angle": None},
                            "right_elbow": {"angle": -0.4},
                        },
                    }
                if method == "set_arms":
                    captured_arms.append(params["angles"])
                return {"ok": True}

            def pause(self, _seconds: float) -> None:
                pass

        Robot(_SyntheticLink())._hold()  # type: ignore[arg-type]
        assert captured_arms == [{"right_elbow": -0.4}], captured_arms

        # Non-finite / None robot clock in status raises Stopped -> Outcome(ok=False), never TypeError in _wait
        class _NullTimeLink:
            def call(self, method: str, **params):
                if method == "status":
                    return {"time": None, "safety": "damping", "fault": "clock lost", "stop_count": 0, "epoch": 1}
                return {"ok": True, "applied": {"neck_pan": 0.0, "neck_tilt": 0.0}}

            def pause(self, _seconds: float) -> None:
                pass

        null_out = Robot(_NullTimeLink()).point_head(0.0, 0.0)  # type: ignore[arg-type]
        assert not null_out.ok and "clock lost" in null_out.detail, null_out
    finally:
        d.stop()
        sim.close()

    # 3. Non-finite servo_angles mid-walk_to (backward beyond BACK_STEP) must halt cleanly instead of crashing.
    sim3 = SimRobot(body=LEGS)
    d3 = Daemon(sim3, OnnxPolicy(DEFAULT_POLICY), balancing=True)
    d3.start(threaded=False)
    try:
        link3 = SteppingLink(d3)
        r3 = Robot(link3, LinkCameras(link3), SimPhone(link3))
        assert r3.stand().ok
        orig_s3 = sim3.servo_angles
        sim3.servo_angles = (  # type: ignore[method-assign]
            lambda: {**orig_s3(), "neck_pan": math.nan}
            if any(v != 0.0 for v in d3.loop.targets.velocity)
            else orig_s3()
        )
        out = r3.walk_to(-0.35, 0.0)
        assert not out.ok, out
        st3 = d3.call("status", {})
        assert st3["velocity_command"] == [0.0, 0.0, 0.0], st3["velocity_command"]
        assert st3["behaviour"] == "stand", st3["behaviour"]
    finally:
        d3.stop()
        sim3.close()


def test_r11_carbon_r10_2_supervisor_fails_closed_on_non_finite_overload_and_clock() -> None:
    """CARBON-R10-2: Supervisor._fault and walk_rest fail closed order-independently on NaN/±Inf overload tallies,
    and _track_overload ignores non-finite clocks before updating _last_update (without erasing NaN overload)."""
    import math

    from lowlevel.hardware import BatteryReading
    from lowlevel.robot import JointState
    from lowlevel.safety import Supervisor

    sup = Supervisor(joints=STAND.joints)
    j0, j1 = STAND.joints[0].name, STAND.joints[1].name
    states = {j.name: JointState(0.0, 0.0, 0.0, 25.0, True, (), 0.01) for j in STAND.joints}
    battery = BatteryReading(46.0, 0.01)

    # 1. _fault trips on NaN, +Inf, -Inf overload on both first and non-first joints.
    for target_j in (j0, j1):
        for bad in (math.nan, math.inf, -math.inf):
            sup_f = Supervisor(joints=STAND.joints)
            sup_f.overload[target_j] = bad
            reason = sup_f._fault(0.01, 0.01, states, None, False, False, battery)
            assert isinstance(reason, str) and target_j in reason and "overload" in reason, (target_j, bad, reason)

    # 2. walk_rest fails closed order-independently (NaN never masked behind finite wait or inf).
    for o0, o1 in (
        (0.51, math.nan),
        (math.nan, 0.51),
        (math.nan, 0.7),
        (0.51, math.inf),
        (0.51, -math.inf),
        (-math.inf, 0.0),
    ):
        sup_w = Supervisor(joints=STAND.joints)
        sup_w.overload[j0] = o0
        sup_w.overload[j1] = o1
        refusal = sup_w.walk_rest(states)
        assert isinstance(refusal, str) and "does not recover" in refusal, (o0, o1, refusal)

    # 3. _track_overload guards non-finite `now` BEFORE overwriting _last_update, and does not wipe NaN overload.
    sup._track_overload(1.0, states)
    assert sup._last_update == 1.0
    for bad_now in (math.nan, math.inf, -math.inf):
        sup._track_overload(bad_now, states)
        assert sup._last_update == 1.0, (bad_now, sup._last_update)

    sup.overload[j0] = math.nan
    sup._track_overload(1.05, states)
    assert math.isnan(sup.overload[j0]), f"cooling must not silently reset NaN overload to {sup.overload[j0]}"


def test_r11_opus_r10_2_walk_eval_standing_closes_sim_on_setup_and_base_exception(monkeypatch) -> None:
    """OPUS-R10-2: real walk_eval.standing() closes its SimRobot on stand refusal, BaseException (KeyboardInterrupt),
    and post-settling divergence (kills Mutant M15)."""
    from lowlevel.control import ControlLoop
    from lowlevel.policy import DEFAULT_POLICY

    if not DEFAULT_POLICY.exists():
        pytest.skip("no walking policy is shipped")

    built: list[SimRobot] = []
    close_calls: list[int] = []

    class RecordingSim(SimRobot):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

        def close(self) -> None:
            close_calls.append(1)
            super().close()

    monkeypatch.setattr(walk_eval, "SimRobot", RecordingSim)

    # 1. ControlLoop.stand() refusal closes SimRobot and detaches all bus nodes.
    with monkeypatch.context() as patch:
        patch.setattr(ControlLoop, "stand", lambda self: "probe: refused")
        with pytest.raises(RuntimeError, match="refused to stand"):
            walk_eval.standing(DEFAULT_POLICY)
    assert len(built) == 1 and len(close_calls) == 1
    assert sum(len(bus.nodes) for bus in built[-1].buses.values()) == 0

    # 2. BaseException (KeyboardInterrupt) inside loop.run() still closes SimRobot.
    built.clear()
    close_calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(ControlLoop, "stand", lambda self: None)

        def interrupt(_self, _seconds: float) -> None:
            raise KeyboardInterrupt("operator abort")

        patch.setattr(ControlLoop, "run", interrupt)
        with pytest.raises(KeyboardInterrupt, match="operator abort"):
            walk_eval.standing(DEFAULT_POLICY)
    assert len(built) == 1 and len(close_calls) == 1
    assert sum(len(bus.nodes) for bus in built[-1].buses.values()) == 0

    # 3. Divergence detected after loop.run() still closes SimRobot.
    built.clear()
    close_calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(ControlLoop, "stand", lambda self: None)

        def diverge(self, _seconds: float) -> None:
            self.hardware.diverged = True

        patch.setattr(ControlLoop, "run", diverge)
        with pytest.raises(RuntimeError, match="simulation diverged"):
            walk_eval.standing(DEFAULT_POLICY)
    assert len(built) == 1 and len(close_calls) == 1


def test_r11_deep_sim_m2_i3_arena_overflow_warnings_and_estimated_hand_sameframe() -> None:
    """DEEP-SIM-M2 & OPUS-R11-2:
    1. SimRobot latches diverged and cuts actuator power on mjWARN_CONTACTFULL and mjWARN_CNSTRFULL.
    2. set_hand_payload() relies on mj_setConst to recompute body_sameframe from the updated body_ipos/body_iquat
       on estimated-inertia models, keeping both ximat and mj_fullM exact for kg=0 and non-zero payloads."""
    import mujoco
    import numpy as np

    from sim import model as sim_model
    from sim.estimate import estimated_bodies

    # 1. DEEP-SIM-M2: arena overflow warnings latch divergence immediately.
    for warn in (mujoco.mjtWarning.mjWARN_CONTACTFULL, mujoco.mjtWarning.mjWARN_CNSTRFULL):
        sim = SimRobot(body=STAND)
        try:
            for node in sim.actuators.values():
                node.powered = True
            assert not sim.diverged
            sim.data.warning[int(warn)].number += 1
            assert sim.diverged is True, warn
            assert all(not node.powered for node in sim.actuators.values()), warn
        finally:
            sim.close()

    # 2. OPUS-R11-2: estimated hand starts with BODYROT; mj_setConst recomputes body_sameframe and keeps mj_fullM exact.
    bodies = estimated_bodies()
    xml = sim_model.build_mjcf(bodies, LEGS)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    hand_id = model.body("left_hand").id
    assert int(model.body_sameframe[hand_id]) == int(mujoco.mjtSameFrame.mjSAMEFRAME_BODYROT)

    arm_pose = (
        ("left_shoulder_pitch", 0.6),
        ("left_shoulder_roll", 0.35),
        ("left_arm_yaw", -0.4),
        ("left_elbow", -0.8),
        ("left_wrist_roll", 0.5),
    )
    for name, angle in arm_pose:
        data.qpos[int(model.joint(name).qposadr[0])] = angle
    mujoco.mj_forward(model, data)
    m_before = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, m_before)

    bare = sim_model.body_inertial(model, "left_hand")
    sim_model.set_hand_payload(model, data, "left", 0.0, bare=bare)
    assert int(model.body_sameframe[hand_id]) == int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
    m_after = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, m_after)
    assert np.allclose(m_before, m_after, atol=1e-12, rtol=0.0), float(np.max(np.abs(m_before - m_after)))

    # Pin MuJoCo's mj_setConst recomputation: even if body_sameframe is explicitly preset to BODYROT,
    # set_hand_payload(kg=0.5) must leave body_sameframe == mjSAMEFRAME_NONE with exact ximat and mj_fullM.
    model.body_sameframe[hand_id] = int(mujoco.mjtSameFrame.mjSAMEFRAME_BODYROT)
    sim_model.set_hand_payload(model, data, "left", 0.5, bare=bare)
    assert int(model.body_sameframe[hand_id]) == int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
    iquat_rot = np.zeros(9)
    mujoco.mju_quat2Mat(iquat_rot, model.body_iquat[hand_id])
    expected_ximat = data.xmat[hand_id].reshape(3, 3) @ iquat_rot.reshape(3, 3)
    assert np.allclose(data.ximat[hand_id].reshape(3, 3), expected_ximat, atol=1e-12, rtol=0.0)

    # Compare mj_fullM against a freshly compiled model with the combined hand+payload LinkBody at the same pose
    # (XML serialization rounds inertia entries to 6-7 significant digits, so allow 1e-6 vs ~1e-3 for an axis swap).
    ref_bodies = dict(bodies)
    ref_bodies["left_hand"] = sim_model.combine(bare, sim_model.LinkBody(0.5, sim_model.GRIP, (0.0,) * 6))
    ref_model = mujoco.MjModel.from_xml_string(sim_model.build_mjcf(ref_bodies, LEGS))
    ref_data = mujoco.MjData(ref_model)
    for name, angle in arm_pose:
        ref_data.qpos[int(ref_model.joint(name).qposadr[0])] = angle
    mujoco.mj_forward(ref_model, ref_data)
    m_payload = np.zeros((model.nv, model.nv))
    m_ref = np.zeros((ref_model.nv, ref_model.nv))
    mujoco.mj_fullM(model, data, m_payload)
    mujoco.mj_fullM(ref_model, ref_data, m_ref)
    assert np.allclose(m_payload, m_ref, atol=1e-6, rtol=0.0), float(np.max(np.abs(m_payload - m_ref)))


def test_r12_neon_r11_1_supervisor_and_saferobot_fail_closed_on_non_finite_timestamps(monkeypatch) -> None:
    """NEON-R11-1: Supervisor._fault, reset, note_timing, _arm_blocked, battery_missing, battery_cut_due,
    resistor_cut_due, check_stop_path, SafeRobot.reset, and SafeRobot.command must fail closed cleanly on NaN/±Inf
    timestamps without poisoning any latch timers or firing premature cuts."""
    import dataclasses
    import math

    from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
    from lowlevel.robot import NEVER, JointCommand, JointState
    from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
    from spec.robot import JOINTS

    upright = (1.0, 0.0, 0.0, 0.0)

    def healthy_states(t: float) -> dict[str, JointState]:
        return {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), t) for j in JOINTS}

    def hold_commands() -> dict[str, JointCommand]:
        return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}

    def make_running(t: float = 1.0) -> Supervisor:
        sup = Supervisor()
        imu = ImuSample(t, upright, (0.0, 0.0, 0.0))
        assert sup.reset(t, healthy_states(t), imu, False, True, BatteryReading(46.0, t)) is None
        return sup

    def all_damping(sent: dict[str, JointCommand]) -> bool:
        return all(
            c.kp == 0.0
            and c.torque == 0.0
            and c.kd > 0.0
            and all(math.isfinite(v) for v in (c.position, c.kp, c.kd, c.velocity, c.torque))
            for c in sent.values()
        )

    for bad in (math.nan, math.inf, -math.inf):
        # PROBE A: now=bad with everything 10s stale -> must trip to damping, never emit active gains.
        sup_a = make_running(10.0)
        sent_a = sup_a.filter(
            bad,
            hold_commands(),
            0.0,
            healthy_states(0.0),
            ImuSample(0.0, upright, (0.0, 0.0, 0.0)),
            False,
            True,
            BatteryReading(46.0, 0.0),
        )
        assert sup_a.mode == Mode.DAMPING and sup_a.tripped and all_damping(sent_a), (bad, sup_a.mode, sup_a.reason)

        # PROBE B: reset(now=bad, everything stale) -> must refuse and stay DAMPING.
        sup_b = Supervisor()
        refused_b = sup_b.reset(
            bad,
            healthy_states(0.0),
            ImuSample(0.0, upright, (0.0, 0.0, 0.0)),
            False,
            True,
            BatteryReading(46.0, 0.0),
        )
        assert refused_b is not None and sup_b.mode == Mode.DAMPING, (bad, refused_b, sup_b.mode)

        # PROBE C: state.time=bad -> filter trips and reset refuses.
        sup_c = make_running(1.0)
        bad_states = healthy_states(1.0)
        j0 = JOINTS[0].name
        bad_states[j0] = dataclasses.replace(bad_states[j0], time=bad)
        sent_c = sup_c.filter(
            1.0,
            hold_commands(),
            1.0,
            bad_states,
            ImuSample(1.0, upright, (0.0, 0.0, 0.0)),
            False,
            True,
            BatteryReading(46.0, 1.0),
        )
        assert sup_c.mode == Mode.DAMPING and sup_c.tripped and all_damping(sent_c), (bad, sup_c.reason)
        assert "no feedback" in sup_c.reason
        refused_c = Supervisor().reset(
            1.0, bad_states, ImuSample(1.0, upright, (0.0, 0.0, 0.0)), False, True, BatteryReading(46.0, 1.0)
        )
        assert refused_c is not None and "no feedback" in refused_c, (bad, refused_c)

        # PROBE D: imu.time=bad -> filter trips and reset refuses when balancing.
        sup_d = make_running(1.0)
        sent_d = sup_d.filter(
            1.0,
            hold_commands(),
            1.0,
            healthy_states(1.0),
            ImuSample(bad, upright, (0.0, 0.0, 0.0)),
            False,
            True,
            BatteryReading(46.0, 1.0),
        )
        assert sup_d.mode == Mode.DAMPING and sup_d.tripped and all_damping(sent_d), (bad, sup_d.reason)
        assert sup_d.reason == "no IMU data"
        refused_d = Supervisor().reset(
            1.0, healthy_states(1.0), ImuSample(bad, upright, (0.0, 0.0, 0.0)), False, True, BatteryReading(46.0, 1.0)
        )
        assert refused_d == "no IMU data", (bad, refused_d)

        # PROBE E: command_time=bad -> filter trips.
        sup_e = make_running(1.0)
        sent_e = sup_e.filter(
            1.0,
            hold_commands(),
            bad,
            healthy_states(1.0),
            ImuSample(1.0, upright, (0.0, 0.0, 0.0)),
            False,
            True,
            BatteryReading(46.0, 1.0),
        )
        assert sup_e.mode == Mode.DAMPING and sup_e.tripped and all_damping(sent_e), (bad, sup_e.reason)
        assert "command time" in sup_e.reason

        # PROBE F: battery_missing and battery_cut_due with non-finite now / battery.time / power.time.
        sup_f = Supervisor()
        assert sup_f.battery_missing(bad, BatteryReading(46.0, 1.0)) is not None
        assert sup_f.battery_missing(1.0, BatteryReading(46.0, bad)) is not None
        assert not sup_f.battery_cut_due(
            bad, BatteryReading(39.0, 1.0), MotorPowerReading(True, 1.0), voltage_untrusted=False
        )
        assert sup_f._low_since is None and sup_f.battery_cut is None and sup_f._cut_sent == NEVER
        # Finite countdown works and non-finite power.time never triggers bogus retry.
        assert not sup_f.battery_cut_due(
            10.0, BatteryReading(39.0, 10.0), MotorPowerReading(True, 10.0), voltage_untrusted=False
        )
        assert sup_f._low_since == 10.0
        assert not sup_f.battery_cut_due(
            bad, BatteryReading(46.0, 10.0), MotorPowerReading(True, 10.0), voltage_untrusted=False
        )
        assert sup_f._low_since == 10.0, "non-finite now must not clear _low_since"
        cut_t = 10.0 + LIMITS.battery_cut_after
        assert sup_f.battery_cut_due(
            cut_t, BatteryReading(39.0, cut_t), MotorPowerReading(True, cut_t), voltage_untrusted=False
        )
        assert not sup_f.battery_cut_due(
            cut_t + LIMITS.battery_cut_retry + 1.0,
            BatteryReading(39.0, cut_t + LIMITS.battery_cut_retry + 1.0),
            MotorPowerReading(True, bad),
            voltage_untrusted=False,
        ), f"non-finite power.time={bad!r} must not fire battery cut retry"

        # PROBE G: resistor_cut_due with non-finite now / power.time never skips 2s damp or poisons latches.
        sup_g = Supervisor()
        assert not sup_g.resistor_cut_due(bad, True, MotorPowerReading(True, 1.0))
        assert sup_g._resistor_hot_since is None and sup_g._resistor_cut_sent is None
        assert not sup_g.resistor_cut_due(10.0, True, MotorPowerReading(True, 10.0))
        assert sup_g._resistor_hot_since == 10.0 and sup_g._resistor_cut_sent is None
        assert not sup_g.resistor_cut_due(bad, True, MotorPowerReading(True, 10.0))
        assert sup_g._resistor_cut_sent is None
        rcut_t = 10.0 + LIMITS.resistor_cut_after
        assert sup_g.resistor_cut_due(rcut_t, True, MotorPowerReading(True, rcut_t))
        assert not sup_g.resistor_cut_due(
            rcut_t + LIMITS.resistor_cut_retry + 1.0, True, MotorPowerReading(True, bad)
        ), f"non-finite power.time={bad!r} must not fire resistor cut retry"

        # PROBE H: check_stop_path and _arm_blocked never poison _stop_since / _stalled_since or false-latch wiring_fault.
        sup_h = make_running(1.0)
        sup_h.check_stop_path(bad, True, MotorPowerReading(True, 1.0))
        assert sup_h._stop_since is None and sup_h.wiring_fault is None
        sup_h.check_stop_path(10.0, True, MotorPowerReading(True, bad))
        assert sup_h._stop_since == 10.0 and sup_h.wiring_fault is None
        sup_h.check_stop_path(11.0, True, MotorPowerReading(True, 10.0 + LIMITS.stop_cut_timeout + 0.1))
        assert sup_h.wiring_fault is not None

        arm_fault = sup_h._arm_blocked(bad, hold_commands(), healthy_states(1.0))
        assert arm_fault is not None and sup_h._stalled_since == {}

        # PROBE I: note_timing(now=bad, missed=10) then 1000s clean never wedges _misses or latches loop_overloaded.
        sup_i = Supervisor()
        sup_i.note_timing(bad, 10)
        assert not sup_i.loop_overloaded and len(sup_i._misses) == 0, (bad, sup_i.loop_overloaded, sup_i._misses)
        sup_i.note_timing(1000.0, 0)
        assert not sup_i.loop_overloaded and len(sup_i._misses) == 0
        # Also verify valid misses are not evicted by now=+inf / -inf / nan.
        sup_i.note_timing(10.0, LIMITS.overload_missed + 1)
        assert sup_i.loop_overloaded
        sup_i.note_timing(bad, 0)
        assert sup_i.loop_overloaded and len(sup_i._misses) == 1

    # SafeRobot.reset with non-finite power.time treats power as stale (never clears brownout on NaN/+Inf power.time).
    sim_rst = SimRobot(body=STAND)
    try:
        robot_rst = SafeRobot(sim_rst)
        robot_rst.balancing = False
        robot_rst.start()
        robot_rst.command(None)
        for bad in (math.nan, math.inf, -math.inf):
            seen_clear: list[bool] = []
            orig_reenable = robot_rst._io.reenable

            def _wrapped_reenable(*args, _seen=seen_clear, _orig=orig_reenable, **kwargs):
                _seen.append(bool(kwargs.get("clear_brownout")))
                return _orig(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(sim_rst, "motor_power", lambda b=bad: MotorPowerReading(True, b))
                patch.setattr(robot_rst._io, "reenable", _wrapped_reenable)
                assert robot_rst.reset() is None
            assert seen_clear == [False], (bad, seen_clear)
            robot_rst.supervisor.trip("re-trip")
    finally:
        sim_rst.close()

    # Live SafeRobot.command() probe from Neon R11: 1 NaN-clock tick with estop + wiring_broken + resistor_hot + 39V,
    # followed by 100s on a finite clock with motor power kept ON (cut_motor_power intercepted to simulate lost CAN cut).
    sim_live = SimRobot(body=STAND)
    try:
        robot = SafeRobot(sim_live)
        robot.balancing = False
        robot.start()
        assert robot.reset() is None
        sim_live.estop = True
        sim_live.stop_wiring_broken = True
        sim_live.resistor_cutoff_open = True
        sim_live.battery_volts = 39.0

        cuts_fired = 0

        def count_cut() -> None:
            nonlocal cuts_fired
            cuts_fired += 1

        monkeypatch.setattr(sim_live, "cut_motor_power", count_cut)
        orig_now = sim_live.now
        clock = [math.nan]
        monkeypatch.setattr(sim_live, "now", lambda: clock[0])

        # 1 NaN-clock tick: must trip & damp without firing an immediate cut or poisoning any timer latch.
        sent = robot.command({j.name: JointCommand(j.default, j.kp, j.kd) for j in STAND.joints})
        assert all_damping(sent)
        assert robot.supervisor.mode == Mode.DAMPING and robot.supervisor.tripped
        assert cuts_fired == 0, f"skipped 2s damp & 60s grace: {cuts_fired}"
        assert robot.supervisor._stop_since is None
        assert robot.supervisor._low_since is None
        assert robot.supervisor._cut_sent == NEVER
        assert robot.supervisor._resistor_hot_since is None
        assert robot.supervisor._resistor_cut_sent is None

        # Resume finite clock for 100 s with motor power STILL ON (simulating lost CAN cut frames).
        t0 = orig_now()
        for step_idx in range(1, 1001):
            t = t0 + step_idx * 0.1
            clock[0] = t
            monkeypatch.setattr(sim_live, "battery", lambda ts=t: BatteryReading(39.0, ts))
            monkeypatch.setattr(sim_live, "motor_power", lambda ts=t: MotorPowerReading(True, ts))
            robot.command(None)

        assert robot.supervisor.wiring_fault is not None, "stop-wiring fault must latch after NaN tick"
        assert robot.supervisor.battery_cut is not None, "battery_cut must latch after 60s grace"
        assert cuts_fired >= 20, f"expected initial cut + retries over 100s, got {cuts_fired}"
    finally:
        sim_live.close()


def test_r12_neon_r11_2_servo_non_finite_guards_in_freeze_tick_and_feetech(monkeypatch) -> None:
    """NEON-R11-2:
    1. ControlLoop.freeze_servos() skips non-finite servo_angles() entries without aborting before freezing healthy
       closing grippers or poisoning targets.servos / _servo_now / _frozen.
    2. ControlLoop.tick() skips non-finite servo_angles() / targets.servos / _servo_now without latching Daemon.loop_error.
    3. ServoBus.set_angle() rejects NaN/±Inf/overflowing angles up front without mutating _targets or killing _run."""
    import math
    import sys
    import threading
    import time
    import types

    from lowlevel import feetech
    from lowlevel.daemon import Daemon
    from tests.test_neon_2026_12_control_m6 import MOUNTS, HalfDuplex

    # 1. freeze_servos() with neck_pan=NaN still freezes closing left_gripper at 0.9 and leaves neck_pan unpoisoned.
    for bad in (math.nan, math.inf, -math.inf):
        sim = SimRobot(body=STAND)
        d = Daemon(sim, policy=None, balancing=False)
        d.start(threaded=False)
        try:
            d.loop.targets.servos["neck_pan"] = 0.2
            d.loop.targets.servos["left_gripper"] = 0.05  # closing!
            set_calls: list[tuple[str, float]] = []
            orig_set_servo = sim.set_servo

            def record_set_servo(name: str, angle: float, _orig=orig_set_servo, _calls=set_calls) -> None:
                _calls.append((name, angle))
                _orig(name, angle)

            monkeypatch.setattr(sim, "set_servo", record_set_servo)
            monkeypatch.setattr(
                sim,
                "servo_angles",
                lambda b=bad: {"neck_pan": b, "neck_tilt": 0.1, "left_gripper": 0.9, "right_gripper": 0.8},
            )

            d.loop.freeze_servos()
            assert ("left_gripper", 0.9) in set_calls, set_calls
            assert all(name != "neck_pan" for name, _ in set_calls), set_calls
            assert d.loop.targets.servos["left_gripper"] == pytest.approx(0.9)
            assert d.loop._servo_now["left_gripper"] == pytest.approx(0.9)
            # CARBON-R5-1 drops pre-stop non-holding targets (neck_pan) so stale goals never replay;
            # non-finite readings never poison targets.servos or _servo_now.
            assert "neck_pan" not in d.loop.targets.servos
            assert "neck_pan" not in d.loop._servo_now
            assert "neck_pan" not in d.loop._frozen
            assert not d.loop._servos_frozen

            # Once neck_pan returns a finite reading while still locked, freeze_servos() freezes it cleanly.
            monkeypatch.setattr(
                sim,
                "servo_angles",
                lambda: {"neck_pan": 0.35, "neck_tilt": 0.1, "left_gripper": 0.9, "right_gripper": 0.8},
            )
            d.loop.freeze_servos()
            assert ("neck_pan", 0.35) in set_calls
            assert d.loop.targets.servos["neck_pan"] == pytest.approx(0.35)
            assert d.loop._servos_frozen
        finally:
            d.stop()
            sim.close()

    # 2. ControlLoop.tick() with non-finite servo_angles() never latches Daemon.loop_error and still drives healthy servos.
    sim2 = SimRobot(body=STAND)
    d2 = Daemon(sim2, policy=None, balancing=False)
    d2.start(threaded=False)
    try:
        assert d2.call("stand", {})["ok"]
        d2.step(5)
        assert d2.call("set_servos", {"angles": {"neck_pan": 0.4, "left_gripper": 0.5}})["ok"]
        orig_angles = sim2.servo_angles
        monkeypatch.setattr(sim2, "servo_angles", lambda: {**orig_angles(), "neck_pan": math.nan})
        d2.step(3)
        st = d2.call("status", {})
        assert st["loop_error"] is None and st["safety"] == "running", st
        assert "neck_pan" not in d2.loop._servo_now
        assert "left_gripper" in d2.loop._servo_now and math.isfinite(d2.loop._servo_now["left_gripper"])

        # Also guard non-finite targets.servos and _servo_now entries if mutated directly.
        d2.loop.targets.servos["neck_tilt"] = math.nan
        d2.loop._servo_now["left_gripper"] = math.nan
        monkeypatch.setattr(sim2, "servo_angles", orig_angles)
        d2.step(3)
        st2 = d2.call("status", {})
        assert st2["loop_error"] is None and st2["safety"] == "running", st2
        assert math.isfinite(d2.loop._servo_now["neck_pan"])
        assert math.isfinite(d2.loop._servo_now["left_gripper"])
    finally:
        d2.stop()
        sim2.close()

    # 3. ServoBus.set_angle() rejects NaN/±Inf/overflowing values up front without killing the background thread.
    raised: list[type[BaseException]] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: raised.append(args.exc_type))
    port = HalfDuplex(1, 3)
    fake_serial = types.ModuleType("serial")
    fake_serial.Serial = lambda *args, **kwargs: port
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    bus = feetech.ServoBus("/dev/null", dict(MOUNTS), period=0.001, eeprom_settle=0.0)
    try:
        for bad_angle in (math.nan, math.inf, -math.inf, 10**400, 1e308):
            with pytest.raises(ValueError):
                bus.set_angle("neck_pan", bad_angle)
        assert "neck_pan" not in bus._targets
        bus.set_angle("neck_pan", 0.25)
        deadline = time.monotonic() + 1.0
        want = MOUNTS["neck_pan"].counts(0.25)
        while port.register(1, feetech.ADDR_GOAL_POSITION, 2) != want and time.monotonic() < deadline:
            time.sleep(0.002)
        assert port.register(1, feetech.ADDR_GOAL_POSITION, 2) == want
        assert bus._thread.is_alive()
    finally:
        bus.close()
    assert raised == [], raised


def test_r12_neon_r11_3_direct_rpc_setters_and_non_finite_reject_nan_inf_and_huge_ints() -> None:
    """NEON-R11-3: Direct calls to Daemon.rpc_set_velocity, rpc_set_arms, and rpc_set_servos must refuse NaN/±Inf/huge
    ints without clamping to full speed or joint limits and without mutating targets; non_finite() must reject
    oversized ints like 10**400 cleanly instead of letting float() raise OverflowError."""
    import json
    import math

    from lowlevel.daemon import Daemon, non_finite
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from spec.robot import LEGS

    # 1. non_finite() catches oversized integers cleanly while preserving bools and finite ints.
    assert non_finite({"kg": 10**400}) == "params.kg"
    assert non_finite({"width": -(10**400)}) == "params.width"
    assert non_finite({"ok": True, "flag": False, "n": 42}) is None

    # 2. Daemon.call() turns oversized ints into ValueError (never OverflowError) at ingress.
    bare = Daemon.__new__(Daemon)
    for method, params in (
        ("set_payload", {"side": "left", "kg": 10**400}),
        ("set_held", {"side": "left", "width": 10**400}),
        ("set_velocity", {"forward": 10**400}),
        ("set_arms", {"angles": {"left_elbow": -(10**400)}}),
        ("set_servos", {"angles": {"neck_pan": 10**400}}),
    ):
        with pytest.raises(ValueError, match="not a finite number"):
            bare.call(method, params)

    # 3. Direct in-process calls refuse NaN/±Inf/huge ints without mutating targets.
    sim = SimRobot(body=LEGS)
    policy = OnnxPolicy(DEFAULT_POLICY) if DEFAULT_POLICY.exists() else None
    d = Daemon(sim, policy=policy, balancing=True)
    d.start(threaded=False)
    try:
        assert d.call("stand", {})["ok"]
        d.step(5)
        # Seed known arm & servo targets to verify atomic refusal leaves targets untouched.
        assert d.rpc_set_arms({"left_elbow": -0.5})["ok"]
        assert d.rpc_set_servos({"neck_pan": 0.1})["ok"]
        arms_before = dict(d.loop.targets.arms)
        servos_before = dict(d.loop.targets.servos)

        for bad in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
            # rpc_set_arms (mixed valid + bad entry must be rejected atomically).
            res_arm = d.rpc_set_arms({"left_shoulder_pitch": 0.2, "left_elbow": bad})
            assert res_arm["ok"] is False and "finite" in res_arm["reason"].lower(), (bad, res_arm)
            json.dumps(res_arm, allow_nan=False)
            assert d.loop.targets.arms == arms_before, (bad, d.loop.targets.arms)

            # rpc_set_servos (mixed valid + bad entry must be rejected atomically).
            res_srv = d.rpc_set_servos({"neck_tilt": 0.15, "neck_pan": bad})
            assert res_srv["ok"] is False and "finite" in res_srv["reason"].lower(), (bad, res_srv)
            json.dumps(res_srv, allow_nan=False)
            assert d.loop.targets.servos == servos_before, (bad, d.loop.targets.servos)

            # Direct rpc_set_payload and rpc_set_held also refuse oversized ints cleanly (no OverflowError).
            res_pay = d.rpc_set_payload("left", bad)
            assert res_pay["ok"] is False
            json.dumps(res_pay, allow_nan=False)
            res_held = d.rpc_set_held("left", bad)
            assert res_held["ok"] is False
            json.dumps(res_held, allow_nan=False)

        # rpc_set_velocity while WALKING refuses NaN/±Inf/huge ints on any axis without mutating velocity.
        if policy is not None:
            d.step(round(2.1 / d.loop.dt))
            assert d.call("walk", {})["ok"]
            assert d.rpc_set_velocity(0.15, 0.0, 0.0)["ok"]
            vel_before = d.loop.targets.velocity
            for bad in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
                for kwargs in ({"forward": bad}, {"sideways": bad}, {"turn": bad}):
                    res_vel = d.rpc_set_velocity(**kwargs)
                    assert res_vel["ok"] is False and "finite" in res_vel["reason"].lower(), (kwargs, res_vel)
                    json.dumps(res_vel, allow_nan=False)
                    assert d.loop.targets.velocity == vel_before, (kwargs, d.loop.targets.velocity)
    finally:
        d.stop()
        sim.close()


def test_r12_opus_r11_3_and_r11_4_grip_nan_drop_watch_and_status_per_field_sanitization(monkeypatch) -> None:
    """OPUS-R11-3 & OPUS-R11-4:
    1. Non-finite left_gripper reading at set_held() does not poison _grip_contact or blind drop detection (kills M17).
    2. Unread jaw at set_held() followed by a non-finite reading in _watch_grips() does not blind drop detection (kills M16).
    3. Non-finite torque or temperature alone on a joint preserves its finite angle in Daemon.rpc_status() (nulling
       only the non-finite torque/celsius sub-field under strict RFC-8259 JSON, killing M18/M25) so skills/robot.py
       _path_blocked() feeds the true finite angle to _own_body() instead of defaulting that joint to 0 rad."""
    import dataclasses
    import json
    import math
    import socket
    import threading

    from kinebench.tasks import TABLE
    from lowlevel.client import SteppingLink
    from lowlevel.control import DROP_SECONDS, GRIP_REACHED
    from lowlevel.daemon import Daemon, Server
    from skills import robot as skills_robot
    from skills.phone import SimPhone
    from skills.robot import Robot
    from skills.vision import LinkCameras
    from spec.robot import CONTROL_RATE_HZ

    closed = 0.05
    drop_steps = round(2 * DROP_SECONDS * CONTROL_RATE_HZ)

    # 1. OPUS-R11-3 (M17): NaN / -Inf gripper angle during set_held() must still detect drop when jaw empties.
    for bad in (math.nan, -math.inf):
        sim = SimRobot(body=STAND)
        d = Daemon(sim, policy=None, balancing=False)
        d.start(threaded=False)
        try:
            d.loop.targets.servos["left_gripper"] = closed
            d.hardware.servo_angles = lambda b=bad: {"left_gripper": b}  # type: ignore[method-assign]
            assert d.call("set_held", {"side": "left", "width": 0.04})["ok"]
            d.loop.targets.payload["left"] = 0.25
            d.hardware.servo_angles = lambda: {"left_gripper": closed + 0.5 * GRIP_REACHED}  # type: ignore[method-assign]
            d.step(drop_steps)
            st = d.call("status", {})
            assert st["dropped"] == ["left"], (bad, st)
            assert "left" not in st["held"] and "left" not in st["payload"], (bad, st)
        finally:
            d.stop()
            sim.close()

    # 2. OPUS-R11-3 (M16): unread at set_held(), then NaN / -Inf in _watch_grips(), then jaw empties -> must drop.
    for bad in (math.nan, -math.inf):
        sim = SimRobot(body=STAND)
        d = Daemon(sim, policy=None, balancing=False)
        d.start(threaded=False)
        try:
            d.loop.targets.servos["left_gripper"] = closed
            d.hardware.servo_angles = dict  # type: ignore[method-assign]
            assert d.call("set_held", {"side": "left", "width": 0.04})["ok"]
            d.loop.targets.payload["left"] = 0.25
            d.hardware.servo_angles = lambda b=bad: {"left_gripper": b}  # type: ignore[method-assign]
            d.step(1)
            d.hardware.servo_angles = lambda: {"left_gripper": closed + 0.5 * GRIP_REACHED}  # type: ignore[method-assign]
            d.step(drop_steps)
            st = d.call("status", {})
            assert st["dropped"] == ["left"], (bad, st)
            assert "left" not in st["held"] and "left" not in st["payload"], (bad, st)
        finally:
            d.stop()
            sim.close()

    # 3. OPUS-R11-3 (M18/M25) & OPUS-R11-4: torque-only and temperature-only non-finite readings preserve finite angle
    #    in rpc_status(), null only the bad sub-field in strict JSON, and feed the true angle to _own_body().
    sim = SimRobot(body=STAND, props=[TABLE])
    d = Daemon(sim, policy=None, balancing=False)
    d.start(threaded=False)
    server = Server(d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        link = SteppingLink(d)
        r = Robot(link, LinkCameras(link), SimPhone(link))
        assert r.stand().ok and r.point_head(0.0, 34.0).ok
        assert d.call("set_arms", {"angles": {"left_elbow": -0.8}})["ok"]
        d.step(150)

        def tcp_status() -> dict:
            with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=2.0) as sock:
                sock.sendall(b'{"id": 1, "method": "status", "params": {}}\n')
                line = sock.makefile("r").readline()
            parsed = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            return parsed["result"]

        healthy_st = d.call("status", {})
        orig_el = d.loop.robot.states["left_elbow"]
        expected_angle = round(orig_el.position, 4)
        assert abs(expected_angle) > 0.3, expected_angle

        for bad in (math.nan, math.inf, -math.inf):
            # 3a. Torque-only non-finite -> finite angle & celsius preserved, torque is None (kills M25).
            d.loop.robot.states["left_elbow"] = dataclasses.replace(orig_el, torque=bad)
            try:
                st = d.call("status", {})
                assert "left_elbow" in st["joints"], (bad, st["joints"])
                el = st["joints"]["left_elbow"]
                assert el["angle"] == pytest.approx(expected_angle), (bad, el)
                assert el["torque"] is None, (bad, el)
                assert el["celsius"] == pytest.approx(round(orig_el.temperature, 1)), (bad, el)
                json.dumps(st, allow_nan=False)
                wire = tcp_status()
                assert wire["joints"]["left_elbow"]["angle"] == pytest.approx(expected_angle)
                assert wire["joints"]["left_elbow"]["torque"] is None
            finally:
                d.loop.robot.states["left_elbow"] = orig_el

            # 3b. Temperature-only non-finite -> finite angle & torque preserved, celsius is None (kills M18).
            d.loop.robot.states["left_elbow"] = dataclasses.replace(orig_el, temperature=bad)
            try:
                st = d.call("status", {})
                assert "left_elbow" in st["joints"], (bad, st["joints"])
                el = st["joints"]["left_elbow"]
                assert el["angle"] == pytest.approx(expected_angle), (bad, el)
                assert el["torque"] == pytest.approx(round(orig_el.torque, 2)), (bad, el)
                assert el["celsius"] is None, (bad, el)
                assert st["hottest_joint"] is None, (bad, st["hottest_joint"])
                json.dumps(st, allow_nan=False)
                wire = tcp_status()
                assert wire["joints"]["left_elbow"]["angle"] == pytest.approx(expected_angle)
                assert wire["joints"]["left_elbow"]["celsius"] is None
            finally:
                d.loop.robot.states["left_elbow"] = orig_el

        # 3c. End-to-end _path_blocked() receives left_elbow's true finite angle on real daemon NaN-temp/torque output.
        seen_angles: list[dict[str, float]] = []
        orig_own_body = skills_robot._own_body

        def spy_own_body(angles: dict[str, float]):
            seen_angles.append(dict(angles))
            return orig_own_body(angles)

        monkeypatch.setattr(skills_robot, "_own_body", spy_own_body)
        healthy_blocked = r._path_blocked(healthy_st, 0.5)
        for field in ("temperature", "torque"):
            seen_angles.clear()
            d.loop.robot.states["left_elbow"] = dataclasses.replace(orig_el, **{field: math.nan})
            try:
                bad_st = d.call("status", {})
                got_blocked = r._path_blocked(bad_st, 0.5)
            finally:
                d.loop.robot.states["left_elbow"] = orig_el
            assert len(seen_angles) == 1
            assert seen_angles[0].get("left_elbow") == pytest.approx(expected_angle), (field, seen_angles[0])
            assert got_blocked == healthy_blocked, (field, got_blocked, healthy_blocked)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        d.stop()
        sim.close()


def test_r13_carbon_r12_1_non_balancing_imu_validation_and_freshness(monkeypatch) -> None:
    """CARBON-R12-1: On non-balancing runs (STAND and LEGS --harness), _arm_commands(), weigh(), rpc_set_payload(),
    and rpc_status() must validate quaternion_valid()/imu_valid() and imu_timeout before consuming SafeRobot.imu:
    1. Non-unit quaternion (2,2,0,0) on STAND must produce nominal 1g upright arm holding torque (not multi-g ~1.72 N·m)
       and refuse rpc_set_payload(kg=None).
    2. A single NaN IMU sample followed by read_imu() -> None on STAND must not drive NaN arm torques or break stand()
       recovery on subsequent ticks.
    3. A 45-degree tilted IMU that goes stale (> LIMITS.imu_timeout, e.g. 10 s) on LEGS --harness must expire from
       _arm_commands(), weigh(), rpc_set_payload(), and rpc_status() orientation fields while preserving imu_age_ms."""
    import json
    import math

    from lowlevel.daemon import Daemon
    from lowlevel.hardware import ImuSample
    from spec.robot import LEGS

    # 1. Non-unit quaternion (2,2,0,0) on STAND (balancing=False).
    sim = SimRobot(body=STAND)
    d = Daemon(sim, policy=None, balancing=False)
    d.start(threaded=False)
    try:
        assert d.call("stand", {})["ok"] is True
        d.step(10)
        # Measure baseline nominal 1g upright holding torque & weigh with upright IMU.
        upright_now = sim.now()
        d.loop.robot.imu = ImuSample(upright_now, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        nominal_arm_cmds = d.loop._arm_commands()
        nominal_torque = nominal_arm_cmds["left_shoulder_pitch"].torque
        nominal_weigh = d.loop.weigh("left")

        # Inject non-unit quaternion (2,2,0,0) via read_imu() and step.
        monkeypatch.setattr(sim, "read_imu", lambda: ImuSample(sim.now(), (2.0, 2.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        d.step(2)
        st = d.call("status", {})
        assert st["safety"] == "running", st
        assert st["gravity"] is None and st["tilt_degrees"] is None and st["yaw"] is None, st
        assert d.loop.sent["left_shoulder_pitch"].torque == pytest.approx(nominal_torque, abs=0.05)
        assert abs(d.loop.sent["left_shoulder_pitch"].torque) < 0.5, d.loop.sent["left_shoulder_pitch"]
        assert d.loop.weigh("left") == pytest.approx(nominal_weigh, abs=1e-3)
        pay_refused = d.call("set_payload", {"side": "left"})
        assert pay_refused["ok"] is False and pay_refused["measured"] is None, pay_refused
        json.dumps(st, allow_nan=False)
    finally:
        d.stop()
        sim.close()

    # 2. Single NaN IMU sample followed by imu_connected=False (read_imu -> None) on STAND + stand() recovery.
    sim2 = SimRobot(body=STAND)
    d2 = Daemon(sim2, policy=None, balancing=False)
    d2.start(threaded=False)
    try:
        assert d2.call("stand", {})["ok"] is True
        d2.step(5)
        samples = [ImuSample(sim2.now(), (math.nan, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]

        def one_nan_then_none():
            return samples.pop(0) if samples else None

        monkeypatch.setattr(sim2, "read_imu", one_nan_then_none)
        d2.step(3)
        st_after_nan = d2.call("status", {})
        assert st_after_nan["safety"] == "running", st_after_nan
        assert math.isfinite(d2.loop.sent["left_shoulder_pitch"].torque)

        # Even after a stop() with the cached NaN IMU still in robot.imu, stand() recovers and stays running!
        assert d2.call("stop", {})["ok"] is True
        assert d2.call("stand", {})["ok"] is True
        d2.step(5)
        st_recovered = d2.call("status", {})
        assert st_recovered["safety"] == "running" and st_recovered["fault"] == "", st_recovered
        assert math.isfinite(d2.loop.sent["left_shoulder_pitch"].torque)
        assert st_recovered["gravity"] is None and st_recovered["tilt_degrees"] is None
        json.dumps(st_recovered, allow_nan=False)
    finally:
        d2.stop()
        sim2.close()

    # 3. Stale 45-degree tilted IMU (> LIMITS.imu_timeout) on LEGS --harness (balancing=False) expires cleanly.
    sim3 = SimRobot(body=LEGS, floating=False)
    d3 = Daemon(sim3, policy=None, balancing=False)
    d3.start(threaded=False)
    try:
        assert d3.call("stand", {})["ok"] is True
        d3.step(10)
        upright_torque = d3.loop._arm_commands()["left_shoulder_pitch"].torque

        # Tilt IMU 45 deg about roll (x) at current time; while fresh it is reflected in status and arm FF.
        tilted_quat = (math.cos(math.radians(22.5)), math.sin(math.radians(22.5)), 0.0, 0.0)
        tilted_at = sim3.now()
        d3.loop.robot.imu = ImuSample(tilted_at, tilted_quat, (0.0, 0.0, 0.0))
        st_fresh = d3.call("status", {})
        assert st_fresh["tilt_degrees"] == pytest.approx(45.0, abs=0.1), st_fresh
        assert st_fresh["gravity"] is not None

        # Freeze IMU updates (read_imu -> None) and advance clock past LIMITS.imu_timeout.
        monkeypatch.setattr(sim3, "read_imu", lambda: None)
        d3.step(50)  # 0.2 s > 0.05 s imu_timeout
        st_stale = d3.call("status", {})
        assert st_stale["safety"] == "running", st_stale
        assert st_stale["imu_age_ms"] is not None and st_stale["imu_age_ms"] > 100.0, st_stale
        assert st_stale["tilt_degrees"] is None, st_stale
        assert st_stale["gravity"] is None, st_stale
        assert st_stale["yaw"] is None, st_stale
        assert st_stale["gyro"] is None, st_stale
        assert d3.loop.sent["left_shoulder_pitch"].torque == pytest.approx(upright_torque, abs=0.05)
        pay_stale = d3.call("set_payload", {"side": "left"})
        assert pay_stale["ok"] is False and pay_stale["measured"] is None, pay_stale

        # Future-dated IMU timestamp (now + 10.0) is also refused by fresh_imu().
        d3.loop.robot.imu = ImuSample(sim3.now() + 10.0, tilted_quat, (0.0, 0.0, 0.0))
        assert d3.loop.robot.fresh_imu() is None
    finally:
        d3.stop()
        sim3.close()


def test_r13_carbon_r12_4_and_opus_nits_kinebench_agents_and_daemon_wire(tmp_path, monkeypatch) -> None:
    """CARBON-R12-4 + Opus R12 nits:
    1. kinebench.agents.make() rejects bare/empty openai/gemini/claude specs with ValueError even when keys are set,
       raises descriptive RuntimeError (never raw KeyError) when OPENAI_API_KEY/GEMINI_API_KEY is unset, and
       kinebench CLI turns invalid --agent into parser.error (SystemExit(2)).
    2. KineBench strict JSON loader rejects duplicate object keys and lone UTF-16 surrogates with path:line ValueError.
    3. Daemon TCP handler sanitizes non-finite request id ({"id": NaN}) instead of dropping connection (kills D8),
       rejects bool coercion in set_held/set_payload, and keeps huge-int refusal strings bounded."""
    import json
    import re
    import socket
    import sys
    import threading

    from kinebench import __main__ as kb_main
    from kinebench import agents as kb_agents
    from lowlevel.daemon import Daemon, Server

    # 1. Empty/bare provider specs -> ValueError (both with and without API keys set).
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    for bad_spec in ("openai", "openai:", "openai:   ", "gemini", "gemini:", "gemini:\t", "claude:"):
        with pytest.raises(ValueError, match="model"):
            kb_agents.make(bad_spec)
    with pytest.raises(ValueError, match="model"):
        kb_agents.ChatCompletionsAgent("", "openai", client=object())

    # Unset / blank API keys -> RuntimeError naming env var (never raw KeyError).
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        kb_agents.make("openai:gpt-5")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        kb_agents.make("gemini:gemini-2.5-pro")
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        kb_agents.make("openai:gpt-5")

    # CLI converts invalid --agent ValueError to SystemExit(2) via parser.error.
    monkeypatch.setattr(sys, "argv", ["kinebench", "run", "--agent", "openai:", "--tasks", "count", "--seeds", "1"])
    with pytest.raises(SystemExit) as exc:
        kb_main.main()
    assert exc.value.code == 2

    # 2. KineBench load() rejects duplicate JSON object keys and JSON-escaped lone surrogates with path:line errors.
    dup_path = tmp_path / "dup_keys.jsonl"
    dup_path.write_text('{"task":"count","agent":"a","agent":"b","success":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{dup_path}:1:")):
        kb_main.load([dup_path])

    surrogate_path = tmp_path / "lone_surrogate.jsonl"
    surrogate_path.write_text('{"task":"count","agent":"\\ud800","success":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{surrogate_path}:1:")):
        kb_main.load([surrogate_path])

    # 3. Daemon TCP request-id guard (kills D8), bool rejection, and bounded refusal on 10**400.
    sim = SimRobot(body=STAND)
    d = Daemon(sim, policy=None, balancing=False)
    d.start(threaded=False)
    server = Server(d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=2.0) as sock:
            sock.sendall(b'{"id": NaN, "method": "status", "params": {}}\n')
            line = sock.makefile("r").readline()
        assert line, "daemon dropped TCP connection on NaN request id (mutant D8)"
        parsed = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["id"] is None and "result" in parsed, parsed

        huge_refusal = d.loop.set_held("left", 10**400)
        assert huge_refusal is not None and len(huge_refusal) < 120, huge_refusal

        assert d.rpc_set_held("left", True)["ok"] is False  # type: ignore[arg-type]
        assert d.rpc_set_payload("left", True)["ok"] is False  # type: ignore[arg-type]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        d.stop()
        sim.close()


def test_r13_neon_r12_2_nonfinite_clock_never_aborts_emergency_damping_or_sleep_until(
    tmp_path, monkeypatch
) -> None:
    """NEON-R12-2: Non-finite (+inf/-inf/NaN) clocks or OverflowError from hardware.pace() must never crash
    RealHardware.sleep_until() or abort emergency damping / STOP frames in Daemon.rpc_stop(), Daemon.stop(),
    Daemon._latch(), or RobotIO.stop()."""
    import math
    import time as time_mod
    from types import SimpleNamespace

    from lowlevel.daemon import Daemon
    from lowlevel.real import RealHardware
    from lowlevel.robot import RobotIO

    # 1. RealHardware.sleep_until() / pace() ignore non-finite deadlines and suppress OverflowError on huge finite targets.
    hw = RealHardware.__new__(RealHardware)
    sleep_calls: list[float] = []
    monkeypatch.setattr(time_mod, "sleep", lambda s: sleep_calls.append(s))
    for bad_until in (math.inf, -math.inf, math.nan):
        hw.sleep_until(bad_until)
        hw.pace(bad_until)
    assert sleep_calls == [], f"sleep_until must never call time.sleep on non-finite deadlines: {sleep_calls}"

    def raising_sleep(_s: float) -> None:
        raise OverflowError("timestamp out of range for platform time_t")

    monkeypatch.setattr(time_mod, "sleep", raising_sleep)
    hw.sleep_until(1e30)
    hw.pace(1e30)
    monkeypatch.undo()

    # 2. Daemon.call('stop'), Daemon._latch(), and Daemon.stop() ALWAYS send command(None) & close recorder under
    #    +inf clock, NaN clock, and a pace() that raises OverflowError.
    def strict_real_pace(until: float) -> None:
        # Mimic an unguarded platform sleep(inf) -> OverflowError so this fails if Daemon calls pace(non_finite).
        if not math.isfinite(until):
            raise OverflowError("timestamp out of range for platform time_t")

    def always_failing_pace(_until: float) -> None:
        raise OverflowError("timestamp out of range for platform time_t")

    for label, bad_now, pace_fn in (
        ("pos_inf", math.inf, strict_real_pace),
        ("nan", math.nan, strict_real_pace),
        ("pace_raises", 1.0, always_failing_pace),
    ):
        # 2a. rpc_stop()
        sim = SimRobot(body=STAND)
        d = Daemon(sim, policy=None, balancing=False)
        d.start(threaded=False)
        try:
            assert d.call("stand", {})["ok"] is True
            d.step(5)
            cmd_args: list[object] = []
            orig_cmd = d.loop.robot.command

            def spy_cmd(commands, command_time=None, _orig=orig_cmd, _log=cmd_args):
                _log.append(commands)
                return _orig(commands, command_time)

            monkeypatch.setattr(d.loop.robot, "command", spy_cmd)
            monkeypatch.setattr(sim, "now", lambda v=bad_now: v)
            monkeypatch.setattr(sim, "pace", pace_fn)

            res = d.call("stop", {})
            assert res["ok"] is True, (label, res)
            assert d.stop_count == 1, label
            assert None in cmd_args, f"{label}: rpc_stop failed to call robot.command(None): {cmd_args}"
            assert d.loop.sent and all(c.kp == 0.0 and c.kd > 0.0 for c in d.loop.sent.values()), (label, d.loop.sent)
        finally:
            monkeypatch.undo()
            d.stop()
            sim.close()

        # 2b. _latch()
        sim_l = SimRobot(body=STAND)
        d_l = Daemon(sim_l, policy=None, balancing=False)
        d_l.start(threaded=False)
        try:
            assert d_l.call("stand", {})["ok"] is True
            d_l.step(5)
            latch_cmds: list[object] = []
            orig_cmd_l = d_l.loop.robot.command

            def spy_cmd_l(commands, command_time=None, _orig=orig_cmd_l, _log=latch_cmds):
                _log.append(commands)
                return _orig(commands, command_time)

            monkeypatch.setattr(d_l.loop.robot, "command", spy_cmd_l)
            monkeypatch.setattr(sim_l, "now", lambda v=bad_now: v)
            monkeypatch.setattr(sim_l, "pace", pace_fn)

            with d_l.lock:
                d_l._latch(RuntimeError("injected fault"))
            assert None in latch_cmds, f"{label}: _latch failed to call robot.command(None): {latch_cmds}"
        finally:
            monkeypatch.undo()
            d_l.stop()
            sim_l.close()

        # 2c. Daemon.stop() (both damping blocks, RobotIO.stop(), and recorder.close())
        log_dir = tmp_path / f"stop_log_{label}"
        sim_s = SimRobot(body=STAND)
        d_s = Daemon(sim_s, policy=None, balancing=False, log_dir=log_dir)
        d_s.start(threaded=False)
        try:
            assert d_s.call("stand", {})["ok"] is True
            d_s.step(5)
            stop_cmds: list[object] = []
            orig_cmd_s = d_s.loop.robot.command

            def spy_cmd_s(commands, command_time=None, _orig=orig_cmd_s, _log=stop_cmds):
                _log.append(commands)
                return _orig(commands, command_time)

            shutdown_called = [0]
            orig_shutdown = d_s.loop.robot.shutdown

            def spy_shutdown(_orig=orig_shutdown, _cnt=shutdown_called):
                _cnt[0] += 1
                return _orig()

            recorder_closed = [0]
            assert d_s.recorder is not None
            orig_close = d_s.recorder.close

            def spy_close(_orig=orig_close, _cnt=recorder_closed):
                _cnt[0] += 1
                return _orig()

            monkeypatch.setattr(d_s.loop.robot, "command", spy_cmd_s)
            monkeypatch.setattr(d_s.loop.robot, "shutdown", spy_shutdown)
            monkeypatch.setattr(d_s.recorder, "close", spy_close)
            monkeypatch.setattr(sim_s, "now", lambda v=bad_now: v)
            monkeypatch.setattr(sim_s, "pace", pace_fn)

            d_s.stop()
            assert stop_cmds.count(None) >= 2, f"{label}: Daemon.stop skipped command(None): {stop_cmds}"
            assert shutdown_called[0] == 1, label
            assert recorder_closed[0] == 1, label
        finally:
            monkeypatch.undo()
            sim_s.close()

    # 3. RobotIO.stop() still sends rs.stop CAN frames to every joint under +inf/NaN clock or raising pace().
    class FakeBus:
        def __init__(self, log: list[object]) -> None:
            self._log = log

        def send(self, frame) -> None:
            self._log.append(frame)

        def receive(self) -> list:
            return []

    for bad_now, pace_fn in (
        (math.inf, strict_real_pace),
        (math.nan, strict_real_pace),
        (1.0, always_failing_pace),
    ):
        sent_frames: list[object] = []
        buses = {j.can_bus: FakeBus(sent_frames) for j in STAND.joints}
        fake_hw = SimpleNamespace(buses=buses, now=lambda v=bad_now: v, pace=pace_fn)
        io = RobotIO(fake_hw, STAND.joints)  # type: ignore[arg-type]
        io.stop()
        assert len(sent_frames) == len(STAND.joints), (bad_now, len(sent_frames))


def test_r13_neon_r12_6_daemon_parse_finite_rejects_booleans() -> None:
    """NEON-R12-6: lowlevel.daemon._parse_finite() and all numeric Daemon RPCs reject bool and np.bool_."""
    import math

    from lowlevel.control import RAMP_SECONDS
    from lowlevel.daemon import Daemon, _parse_finite
    from spec.robot import WHEELS

    assert _parse_finite(True) is None
    assert _parse_finite(False) is None
    assert _parse_finite(np.bool_(True)) is None
    assert _parse_finite(np.bool_(False)) is None
    assert _parse_finite(0) == 0.0
    assert _parse_finite(1.25) == 1.25

    sim = SimRobot(body=WHEELS)
    d = Daemon(sim, policy=None)
    d.start(threaded=False)
    try:
        assert d.call("stand", {})["ok"] is True
        d.step(math.ceil(RAMP_SECONDS / d.loop.dt) + 20)
        for bad in (True, False):
            r_arms = d.call("set_arms", {"angles": {"left_elbow": bad}})
            assert r_arms["ok"] is False and "must be finite" in r_arms["reason"], r_arms
            r_servos = d.call("set_servos", {"angles": {"neck_pan": bad}})
            assert r_servos["ok"] is False and "must be finite" in r_servos["reason"], r_servos
            r_pay = d.call("set_payload", {"side": "left", "kg": bad})
            assert r_pay["ok"] is False and "must be finite" in r_pay["reason"], r_pay
            r_held = d.call("set_held", {"side": "left", "width": bad})
            assert r_held["ok"] is False and "must be finite" in r_held["reason"], r_held

        walk_res = d.call("walk", {})
        assert walk_res["ok"] is True, walk_res
        for params in ({"forward": True}, {"sideways": False}, {"turn": True}):
            r_vel = d.call("set_velocity", params)
            assert r_vel["ok"] is False and "must be finite" in r_vel["reason"], (params, r_vel)
    finally:
        d.stop()
        sim.close()


def test_r14_neon_r13_1_carbon_r13_1_future_imu_trips_and_tick_clock_ordering(monkeypatch) -> None:
    """NEON-R13-1 + CARBON-R13-1:
    1. On a balancing walking legged robot, a future-dated IMU (now + 10.0) trips Supervisor to Mode.DAMPING
       ('no IMU data') on the very first tick instead of freezing Legs.walk() while staying Mode.RUNNING.
    2. Supervisor._fault(), Supervisor.reset(), battery_missing(), battery_cut_due(), and SafeRobot.reset()
       reject future-dated sensor timestamps consistently with SafeRobot.imu_is_fresh().
    3. ControlLoop.tick() samples post-read time so a real-hardware IMU packet stamped 100 us after tick() entry
       during robot.read() is accepted by fresh_imu(), Legs.walk(), _arm_commands(), and Supervisor._fault();
       SafeRobot.command() samples post-telemetry time so a battery report stamped during battery() is accepted."""
    from dataclasses import replace

    from lowlevel.control import Behaviour, ControlLoop
    from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
    from lowlevel.safety import LIMITS, Mode, SafeRobot, Supervisor
    from spec.robot import LEGS

    # 1. Balancing walking LEGS: future-dated IMU trips on the very next tick (no policy freeze in Mode.RUNNING).
    sim = SimRobot(body=LEGS)
    loop = ControlLoop(sim, OnnxPolicy(DEFAULT_POLICY))
    try:
        loop.start()
        assert loop.stand() is None
        loop.run(2.5)
        assert loop.walk() is None
        loop.targets.velocity = (0.25, 0.0, 0.0)
        loop.run(0.2)
        assert loop.robot.supervisor.mode == Mode.RUNNING
        assert loop.behaviour == Behaviour.WALK

        future_imu = ImuSample(sim.now() + 10.0, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        sim.imu_connected = False
        loop.robot.imu = future_imu
        assert loop.robot.fresh_imu() is None

        loop.tick()
        assert loop.robot.supervisor.mode == Mode.DAMPING
        assert loop.robot.supervisor.reason == "no IMU data", loop.robot.supervisor.reason
        assert loop.behaviour == Behaviour.IDLE

        # reset() must also refuse the same future-dated IMU.
        refused = loop.robot.reset()
        assert refused == "no IMU data", refused
    finally:
        sim.close()

    # 2. Supervisor unit checks: future-dated imu, joint feedback, battery, and SafeRobot.reset() power/states.
    sup = Supervisor(LIMITS, LEGS.joints)
    now = 5.0
    upright = (1.0, 0.0, 0.0, 0.0)
    ok_states = {
        j.name: replace(loop.robot.states[j.name], position=j.default, velocity=0.0, torque=0.0, temperature=30.0, enabled=True, faults=(), time=now)
        for j in LEGS.joints
    }
    ok_imu = ImuSample(now, upright, (0.0, 0.0, 0.0))
    ok_bat = BatteryReading(46.0, now)

    assert sup.reset(now, ok_states, ImuSample(now + 0.5, upright, (0.0, 0.0, 0.0)), False, True, ok_bat) == "no IMU data"
    bad_fb_states = dict(ok_states)
    bad_fb_states["left_knee"] = replace(ok_states["left_knee"], time=now + 0.5)
    fb_err = sup.reset(now, bad_fb_states, ok_imu, False, True, ok_bat)
    assert fb_err is not None and "no feedback" in fb_err, fb_err

    future_bat = BatteryReading(46.0, now + 0.5)
    bat_err = sup.battery_missing(now, future_bat)
    assert bat_err is not None and "no battery reading" in bat_err, bat_err
    assert sup.reset(now, ok_states, ok_imu, False, True, future_bat) == bat_err

    sup_cut = Supervisor(LIMITS, LEGS.joints)
    assert not sup_cut.battery_cut_due(
        now, BatteryReading(39.0, now + 0.5), MotorPowerReading(True, now), voltage_untrusted=False
    )
    assert sup_cut._low_since is None

    # SafeRobot.reset() treats future-dated power.time as stale (never blocks stand as 'motor power is off').
    sim_r = SimRobot(body=STAND)
    robot_r = SafeRobot(sim_r)
    robot_r.balancing = False
    robot_r.start()
    try:
        monkeypatch.setattr(sim_r, "motor_power", lambda: MotorPowerReading(False, sim_r.now() + 10.0))
        assert robot_r.reset() is None
    finally:
        monkeypatch.undo()
        sim_r.close()

    # 3. ControlLoop.tick() & SafeRobot.command() clock ordering: real-hardware-like async timestamps arriving
    #    100 us after tick() entry during robot.read() or telemetry poll must NEVER trigger spurious age < 0 faults.
    sim_t = SimRobot(body=LEGS)
    loop_t = ControlLoop(sim_t, OnnxPolicy(DEFAULT_POLICY))
    try:
        loop_t.start()
        assert loop_t.stand() is None
        loop_t.run(2.5)
        assert loop_t.walk() is None
        loop_t.targets.velocity = (0.25, 0.0, 0.0)

        clock_offset = [0.0]
        orig_now = sim_t.now
        orig_read_imu = sim_t.read_imu
        orig_battery = sim_t.battery

        def advancing_now() -> float:
            return orig_now() + clock_offset[0]

        def async_read_imu() -> ImuSample | None:
            sample = orig_read_imu()
            if sample is None:
                return None
            # Simulate an IMU packet arriving 100 us after tick()'s entry now() during robot.read().
            clock_offset[0] += 0.0001
            return replace(sample, time=advancing_now())

        def async_battery() -> BatteryReading | None:
            reading = orig_battery()
            if reading is None:
                return None
            # Simulate power board CAN frame arriving 50 us into SafeRobot.command() telemetry poll.
            clock_offset[0] += 0.00005
            return BatteryReading(reading.volts, advancing_now())

        monkeypatch.setattr(sim_t, "now", advancing_now)
        monkeypatch.setattr(sim_t, "read_imu", async_read_imu)
        monkeypatch.setattr(sim_t, "battery", async_battery)

        seen_fresh: list[ImuSample | None] = []
        orig_fresh = loop_t.robot.fresh_imu

        def spy_fresh(at: float | None = None):
            res = orig_fresh(at)
            seen_fresh.append(res)
            return res

        monkeypatch.setattr(loop_t.robot, "fresh_imu", spy_fresh)
        before_policy_time = loop_t.locomotion._policy_time

        for _ in range(10):
            loop_t.tick()

        assert loop_t.robot.supervisor.mode == Mode.RUNNING, loop_t.robot.supervisor.reason
        assert loop_t.behaviour == Behaviour.WALK
        assert seen_fresh and all(s is not None for s in seen_fresh), seen_fresh
        assert loop_t.locomotion._policy_time != before_policy_time
    finally:
        monkeypatch.undo()
        sim_t.close()


def test_r14_neon_r13_2_carbon_r13_2_kinebench_surrogates_sanitized_on_write_and_rejected_on_load(
    tmp_path,
) -> None:
    """NEON-R13-2 + CARBON-R13-2:
    1. kinebench.run() with lone UTF-16 surrogates in error, settings, usage.stop, agent.name, or finish answer
       never crashes with UnicodeEncodeError/ValueError, completes all seeds, and writes valid episodes.jsonl + summary.md.
    2. _fallback_record() with surrogates in error/settings/usage/agent always satisfies _validate_record().
    3. kinebench.load() rejects JSON-escaped lone surrogates (\\ud800) in detail, answer, instruction, calls,
       usage.*, and object keys with path:line ValueError.
    4. _load_strict_json() rejects JSON-escaped lone surrogates (also protecting ChatCompletionsAgent tool args)."""
    import re
    from types import SimpleNamespace

    from kinebench import __main__ as kb_main
    from kinebench import agents as kb_agents
    from kinebench.episode import Episode, _clean_utf8
    from kinebench.tasks import TASKS

    # 0. _clean_utf8 replaces lone UTF-16 surrogates with U+FFFD (matching its docstring) and preserves valid astral chars.
    assert _clean_utf8("a\ud800b") == "a\ufffdb"
    assert _clean_utf8("a\ud800b").encode("utf-8") == b"a\xef\xbf\xbdb"
    assert _clean_utf8("ok \U0001f916") == "ok \U0001f916"

    # 1. _fallback_record() with surrogates in every field satisfies _validate_record().
    fb_cases = [
        kb_main._fallback_record("count", 0, "ok-agent", {}, "bad \ud800 byte"),
        kb_main._fallback_record("count", 0, "ok-agent", {"mode": "ok", "bad": "\ud800"}, "err"),
        kb_main._fallback_record("count", 0, "ok-agent", {"bad\ud800": "val"}, "err"),
        kb_main._fallback_record("count", 0, "ok-agent", {}, "err", usage={"stop": "end\ud800", "turns": 1}),
        kb_main._fallback_record("count", 0, "agent\ud800", {}, "err"),
        kb_main._fallback_record("count", 0, "ok-agent", {}, "err", calls=[{"tool": "look\ud800", "reply": "r\ud800"}]),
    ]
    for fb in fb_cases:
        kb_main._validate_record(fb)

    # 2. kinebench.run() completes cleanly across multiple seeds for every surrogate-producing agent.
    class SurrogateErrorAgent:
        name = "surr-err"
        settings = {"effort": "high"}

        def run(self, ep: Episode) -> dict:
            raise RuntimeError("api failure \ud800")

    class SurrogateSettingsAgent:
        name = "surr-settings"
        settings = {"effort": "\ud800", "mode": "ok"}

        def run(self, ep: Episode) -> dict:
            ep.call("finish", {"answer": "1"})
            return {"stop": "finish"}

    class SurrogateUsageStopAgent:
        name = "surr-usage"
        settings = {"effort": "high"}

        def run(self, ep: Episode) -> dict:
            return {"stop": "end\ud800", "turns": 1}

    class SurrogateNameAgent:
        name = "agent\ud800name"
        settings = {}

        def run(self, ep: Episode) -> dict:
            ep.call("finish", {"answer": "1"})
            return {"stop": "finish"}

    class SurrogateAnswerAgent:
        name = "surr-answer"
        settings = {}

        def run(self, ep: Episode) -> dict:
            ep.call("finish", {"answer": "1\ud800"})
            return {"stop": "finish"}

    expected_checks = [
        (
            SurrogateErrorAgent(),
            lambda rec, tbl: (
                rec["agent"] == "surr-err"
                and rec["error"] == "RuntimeError: api failure \ufffd"
                and rec["stop"] == "error"
                and rec["settings"] == {"effort": "high"}
            ),
        ),
        (
            SurrogateSettingsAgent(),
            lambda rec, tbl: (
                rec["agent"] == "surr-settings"
                and rec["error"] is None
                and rec["settings"] == {"effort": "\ufffd", "mode": "ok"}
                and rec["stop"] == "finish"
            ),
        ),
        (
            SurrogateUsageStopAgent(),
            lambda rec, tbl: (
                rec["agent"] == "surr-usage"
                and rec["error"] is None
                and rec["usage"] == {"stop": "end\ufffd", "turns": 1}
                and rec["stop"] == "end\ufffd"
            ),
        ),
        (
            SurrogateNameAgent(),
            lambda rec, tbl: (
                rec["agent"] == "agent\ufffdname"
                and rec["error"] is None
                and "| agent\ufffdname |" in tbl
            ),
        ),
        (
            SurrogateAnswerAgent(),
            lambda rec, tbl: (
                rec["agent"] == "surr-answer"
                and rec["error"] is None
                and rec["stop"] == "finish"
                and bool(rec["calls"])
                and rec["calls"][0]["error"] is True
                and "not valid JSON" in rec["calls"][0]["reply"]
            ),
        ),
    ]
    for idx, (agent, check) in enumerate(expected_checks):
        out_path = kb_main.run(agent, ["count"], [0, 1], tmp_path / f"run_{idx}")
        loaded = kb_main.load([out_path])
        assert len(loaded) == 2, (agent.name, loaded)
        table = kb_main.report([out_path])
        assert "| Agent |" in table
        assert (out_path.parent / "summary.md").read_text(encoding="utf-8") == table
        for rec in loaded:
            assert check(rec, table), (agent.name, rec, table)

    # 3. kinebench.load() rejects JSON-escaped lone surrogates in ALL fields with path:line ValueError.
    surrogate_lines = [
        '{"task":"count","agent":"a","success":true,"detail":"\\ud800"}',
        '{"task":"count","agent":"a","success":true,"answer":"\\ud800"}',
        '{"task":"count","agent":"a","success":true,"instruction":"\\ud800"}',
        '{"task":"count","agent":"a","success":true,"calls":[{"tool":"\\ud800"}]}',
        '{"task":"count","agent":"a","success":true,"usage":{"extra":"\\ud800"}}',
        '{"task":"count","agent":"a","success":true,"\\ud800":"badkey"}',
    ]
    for idx, line in enumerate(surrogate_lines):
        p = tmp_path / f"surr_field_{idx}.jsonl"
        p.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"{p}:1:")):
            kb_main.load([p])

    # 4. _load_strict_json() rejects lone surrogates directly, so ChatCompletionsAgent treats them as InvalidArguments.
    with pytest.raises(ValueError, match="surrogate"):
        kb_agents._load_strict_json('{"answer": "\\ud800"}')

    class SurrogateChatClient:
        def __init__(self) -> None:
            self.turns = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_req):
            self.turns += 1
            if self.turns == 1:
                call = SimpleNamespace(id="c1", function=SimpleNamespace(name="finish", arguments='{"answer":"\\ud800"}'))
                msg = SimpleNamespace(tool_calls=[call], model_dump=lambda exclude_none: {"role": "assistant"})
                choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
            else:
                msg = SimpleNamespace(tool_calls=[], model_dump=lambda exclude_none: {"role": "assistant"})
                choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    ep = Episode(TASKS["count"], seed=0)
    try:
        kb_agents.ChatCompletionsAgent("m", "openai", client=SurrogateChatClient()).run(ep)
        assert ep.calls and ep.calls[0].error is True and "not valid JSON" in ep.calls[0].reply
    finally:
        ep.close()


def test_r14_neon_r13_4_carbon_r13_3_claude_spec_and_init_validation(monkeypatch) -> None:
    """NEON-R13-4 + CARBON-R13-3: kinebench.agents.make() rejects bare 'claude' and malformed 'claude:@...' /
    'claude:model@' specs, and ClaudeAgent.__init__() rejects empty/whitespace/non-str model or effort."""
    from kinebench import agents as kb_agents

    for bad_spec in (
        "claude",
        "claude:",
        "claude:   ",
        "claude:@",
        "claude:@low",
        "claude:@high",
        "claude:claude-opus-5-5@",
        "claude:claude-opus-5-5@   ",
        "claude:   @   ",
    ):
        with pytest.raises(ValueError):
            kb_agents.make(bad_spec)

    for bad_model, bad_effort in (
        ("", "high"),
        ("   ", "high"),
        (None, "high"),
        ("claude-opus-5-5", ""),
        ("claude-opus-5-5", "   "),
        ("claude-opus-5-5", None),
    ):
        with pytest.raises(ValueError):
            kb_agents.ClaudeAgent(bad_model, bad_effort, client=object())  # type: ignore[arg-type]

    # Valid specs strip whitespace and default effort to 'high' when '@' is omitted.
    created: list[tuple[str, str]] = []

    class StubClaude(kb_agents.ClaudeAgent):
        def __init__(self, model: str = "claude-opus-5-5", effort: str = "high") -> None:
            super().__init__(model, effort, client=object())
            created.append((self.model, self.effort))

    monkeypatch.setattr(kb_agents, "ClaudeAgent", StubClaude)
    a1 = kb_agents.make("claude:claude-sonnet-4-6")
    a2 = kb_agents.make("claude: claude-opus-5-5 @ low ")
    assert (a1.name, a2.name) == ("claude-sonnet-4-6@high", "claude-opus-5-5@low")
    assert created == [("claude-sonnet-4-6", "high"), ("claude-opus-5-5", "low")]


def test_r14_neon_r13_5_set_held_rejects_numpy_bool() -> None:
    """NEON-R13-5: ControlLoop.set_held() rejects np.bool_ alongside Python bool."""
    from lowlevel.control import ControlLoop

    sim = SimRobot(body=STAND)
    loop = ControlLoop(sim, policy=None, balancing=False)
    try:
        for bad in (np.bool_(True), np.bool_(False)):
            refused = loop.set_held("left", bad)  # type: ignore[arg-type]
            assert refused is not None and "finite" in refused, (bad, refused)
        assert "left" not in loop.targets.held
    finally:
        sim.close()


def test_r14_opus_r13_2_kinebench_cli_missing_keys_and_malformed_report_exit_2_without_traceback(
    tmp_path, monkeypatch, capsys
) -> None:
    """OPUS-R13-2:
    1. `kinebench run` with unset/blank OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY (and no ant auth login
       profile) exits with status 2 via parser.error naming the env var with ZERO Python traceback, leaving exit 1
       exclusively for errored episodes (docs/kinebench.md:79-82).
    2. `kinebench report` on malformed JSONL (bad UTF-8, lone surrogate, invalid JSON) or missing file exits with
       status 2 via parser.error naming path:line with ZERO Python traceback."""
    from kinebench import __main__ as kb_main

    # 1. Missing OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY -> SystemExit(2), no traceback, no folder created.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_PROFILE", raising=False)
    monkeypatch.delenv("ANTHROPIC_IDENTITY_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_IDENTITY_TOKEN_FILE", raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "empty_anthropic_cfg"))

    out_dir = tmp_path / "kb_out"
    for spec, env_var in (
        ("openai:gpt-5", "OPENAI_API_KEY"),
        ("gemini:gemini-2.5-pro", "GEMINI_API_KEY"),
        ("claude:claude-opus-5-5", "ANTHROPIC_API_KEY"),
    ):
        with pytest.raises(SystemExit) as exc:
            kb_main.main(["run", "--agent", spec, "--tasks", "count", "--seeds", "1", "--out", str(out_dir)])
        assert exc.value.code == 2, (spec, exc.value.code)
        err = capsys.readouterr().err
        assert env_var in err, (spec, err)
        assert "Traceback" not in err, (spec, err)

    # Whitespace-only ANTHROPIC_API_KEY also fails cleanly with exit 2.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    with pytest.raises(SystemExit) as exc:
        kb_main.main(["run", "--agent", "claude:claude-opus-5-5", "--tasks", "count", "--seeds", "1", "--out", str(out_dir)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err and "Traceback" not in err, err
    assert not out_dir.exists()

    # 2. `kinebench report` on malformed JSONL or missing path exits 2 with path:line and ZERO traceback.
    bad_jsonl = tmp_path / "bad_report.jsonl"
    bad_jsonl.write_text('{"task":"count\\ud800","agent":"a","success":true}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        kb_main.main(["report", str(bad_jsonl)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"{bad_jsonl}:1:" in err and "Traceback" not in err, err

    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(SystemExit) as exc:
        kb_main.main(["report", str(missing)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and str(missing) in err, err


def test_stale_imu_blocks_walking_policy_stand_lean_and_recorder_logging(tmp_path) -> None:
    """Stale IMU skips Legs.walk policy.act, zeroes Recorder.add IMU fields, prevents balancing stand lean,
    and rejects raw-IMU fakes lacking fresh_imu()."""
    import math
    from types import SimpleNamespace

    from lowlevel import log as ll_log
    from lowlevel.control import Behaviour, ControlLoop, Legs
    from lowlevel.hardware import ImuSample
    from lowlevel.robot import JointState
    from lowlevel.safety import LIMITS, SafeRobot

    tilted_pitch_quat = (math.cos(math.radians(15.0)), 0.0, math.sin(math.radians(15.0)), 0.0)
    upright_quat = (1.0, 0.0, 0.0, 0.0)

    # Legs.walk skips policy.act on stale IMU and rejects fakes without fresh_imu().
    act_calls = [0]

    class SpyPolicy:
        def act(self, obs):
            act_calls[0] += 1
            return np.zeros(len(LEG_JOINTS), dtype=np.float32)

    legs = Legs(SpyPolicy())
    assert legs.begin_walking() is None
    now = 5.0
    fake_hw = SimpleNamespace(body=LEGS, now=lambda: now)
    safe_robot = SafeRobot(fake_hw)  # type: ignore[arg-type]
    safe_robot.states = {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in LEG_JOINTS}
    safe_robot.imu = ImuSample(now - LIMITS.imu_timeout - 0.1, upright_quat, (0.0, 0.0, 0.0))
    legs.walk((0.2, 0.0, 0.0), safe_robot, now)
    assert act_calls[0] == 0, "Legs.walk must not run policy on stale IMU"

    raw_only_robot = SimpleNamespace(
        supervisor=safe_robot.supervisor,
        imu=ImuSample(0.0, upright_quat, (0.0, 0.0, 0.0)),
        states=safe_robot.states,
    )
    with pytest.raises(AttributeError):
        legs.walk((0.2, 0.0, 0.0), raw_only_robot, now)  # type: ignore[arg-type]

    # Recorder.add logs zeros for stale IMU and rejects fakes without fresh_imu().
    sim_log = SimRobot(body=STAND)
    loop_log = ControlLoop(sim_log, policy=None, balancing=False)
    loop_log.start()
    rec_dir = tmp_path / "rec_stale"
    recorder = ll_log.Recorder(rec_dir, STAND)
    try:
        t_log = sim_log.now() + 2.0
        loop_log.robot.imu = ImuSample(t_log, tilted_pitch_quat, (0.5, -0.3, 0.2))
        recorder.add(t_log, loop_log)
        loop_log.robot.imu = ImuSample(t_log - LIMITS.imu_timeout - 0.5, tilted_pitch_quat, (0.5, -0.3, 0.2))
        recorder.add(t_log + 0.004, loop_log)
        bad_loop = SimpleNamespace(
            robot=SimpleNamespace(
                imu=loop_log.robot.imu,
                supervisor=loop_log.robot.supervisor,
                states=loop_log.robot.states,
            ),
            behaviour=loop_log.behaviour,
            targets=loop_log.targets,
            sent=loop_log.sent,
        )
        with pytest.raises(AttributeError):
            recorder.add(t_log + 0.008, bad_loop)  # type: ignore[arg-type]
    finally:
        recorder.close()
        sim_log.close()

    cols, data = ll_log.load(recorder.folder)
    imu_idx = [cols.index(c) for c in ("gx", "gy", "gz", "wx", "wy", "wz")]
    assert np.any(np.abs(data[0, imu_idx]) > 0.1), f"fresh IMU row should be non-zero: {data[0, imu_idx]}"
    assert np.all(data[1, imu_idx] == 0.0), f"stale IMU row must be zero: {data[1, imu_idx]}"

    # Balancing stand hold does not lean on a stale tilted IMU.
    sim_lean = SimRobot(body=LEGS, floating=False)
    loop_lean = ControlLoop(sim_lean, policy=None, balancing=True)
    try:
        loop_lean.start()
        assert loop_lean.stand() is None
        assert loop_lean.behaviour == Behaviour.STAND and loop_lean._lean_hold is True
        t_now = sim_lean.now() + 2.0
        loop_lean.robot.imu = None
        base_cmds = loop_lean._lower_commands(t_now)
        loop_lean.robot.imu = ImuSample(t_now, tilted_pitch_quat, (0.0, 0.0, 0.0))
        fresh_cmds = loop_lean._lower_commands(t_now)
        assert abs(fresh_cmds["left_ankle_pitch"].position - base_cmds["left_ankle_pitch"].position) > 0.1
        loop_lean.robot.imu = ImuSample(t_now - LIMITS.imu_timeout - 0.5, tilted_pitch_quat, (0.0, 0.0, 0.0))
        stale_cmds = loop_lean._lower_commands(t_now)
        assert stale_cmds["left_ankle_pitch"].position == pytest.approx(base_cmds["left_ankle_pitch"].position)
    finally:
        sim_lean.close()


def test_pace_failure_still_sends_enable_recovery_and_damping_commands(monkeypatch) -> None:
    """When hardware.pace() raises, RobotIO._enable still sends retry relaxed and STOP frames, and
    SafeRobot.command still sends damping after a CAN write failure."""
    from types import SimpleNamespace

    from lowlevel.bus import BusError
    from lowlevel.control import default_commands
    from lowlevel.robot import RobotIO
    from lowlevel.safety import Mode, SafeRobot

    joint = STAND.joints[0]

    def raising_pace(_until: float) -> None:
        raise OverflowError("timestamp out of range for platform time_t")

    class ScriptedBus:
        def __init__(self, fail_indices: set[int]) -> None:
            self.fail_indices = fail_indices
            self.attempts = 0
            self.sent: list[object] = []

        def send(self, frame) -> None:
            self.attempts += 1
            if self.attempts in self.fail_indices:
                raise BusError("tx queue full")
            self.sent.append(frame)

        def receive(self) -> list:
            return []

    bus_retry = ScriptedBus({3})
    hw_retry = SimpleNamespace(buses={joint.can_bus: bus_retry}, now=lambda: 1.0, pace=raising_pace)
    io_retry = RobotIO(hw_retry, (joint,))  # type: ignore[arg-type]
    with pytest.raises(BusError):
        io_retry._enable(bus_retry, joint)  # type: ignore[arg-type]
    assert bus_retry.attempts == 4 and len(bus_retry.sent) == 3, (
        f"retry relaxed was skipped when pace() raised: attempts={bus_retry.attempts}"
    )

    bus_stop = ScriptedBus({3, 4})
    hw_stop = SimpleNamespace(buses={joint.can_bus: bus_stop}, now=lambda: 1.0, pace=raising_pace)
    io_stop = RobotIO(hw_stop, (joint,))  # type: ignore[arg-type]
    with pytest.raises(BusError):
        io_stop._enable(bus_stop, joint)  # type: ignore[arg-type]
    assert bus_stop.attempts == 5 and len(bus_stop.sent) == 3, (
        f"STOP frame was skipped when pace() raised: attempts={bus_stop.attempts}"
    )
    stop_kind = rs.split_identifier(bus_stop.sent[-1].can_id)[0]  # type: ignore[attr-defined]
    assert stop_kind == rs.Type.STOP, stop_kind

    sim_damp = SimRobot(body=STAND)
    robot_damp = SafeRobot(sim_damp)
    robot_damp.balancing = False
    robot_damp.start()
    try:
        assert robot_damp.reset() is None
        assert robot_damp.supervisor.mode == Mode.RUNNING
        writes: list[dict] = []

        def flaky_write(cmds):
            writes.append(dict(cmds))
            if len(writes) == 1:
                return {1: "tx error"}
            return {}

        monkeypatch.setattr(robot_damp._io, "write", flaky_write)
        monkeypatch.setattr(sim_damp, "pace", raising_pace)
        sent = robot_damp.command(default_commands(STAND))
        assert robot_damp.supervisor.mode == Mode.DAMPING
        assert len(writes) == 2, f"damping write after CAN failure skipped when pace() raised: {len(writes)}"
        assert sent and all(c.kp == 0.0 and c.kd > 0.0 for c in sent.values()), sent
        assert all(c.kp == 0.0 and c.kd > 0.0 for c in writes[1].values()), writes[1]
    finally:
        monkeypatch.undo()
        sim_damp.close()


def test_daemon_stop_runs_shutdown_and_recorder_close_on_error(tmp_path, monkeypatch) -> None:
    """Daemon.stop calls robot.shutdown() and recorder.close() even when final command or shutdown raises."""
    from lowlevel.daemon import Daemon

    for fail_target in ("command", "shutdown"):
        sim_s = SimRobot(body=STAND)
        d_s = Daemon(sim_s, policy=None, balancing=False, log_dir=tmp_path / f"daemon_stop_{fail_target}")
        d_s.start(threaded=False)
        shutdown_cnt = [0]
        close_cnt = [0]
        cmd_cnt = [0]
        orig_cmd = d_s.loop.robot.command
        orig_shutdown = d_s.loop.robot.shutdown
        assert d_s.recorder is not None
        orig_close = d_s.recorder.close

        def spy_cmd(cmds, command_time=None, _orig=orig_cmd, _cnt=cmd_cnt, _fail=fail_target):
            _cnt[0] += 1
            if _fail == "command" and _cnt[0] == 2:
                raise RuntimeError("injected final damping failure")
            return _orig(cmds, command_time)

        def spy_shutdown(_orig=orig_shutdown, _cnt=shutdown_cnt, _fail=fail_target):
            _cnt[0] += 1
            if _fail == "shutdown":
                raise RuntimeError("injected shutdown failure")
            return _orig()

        def spy_close(_orig=orig_close, _cnt=close_cnt):
            _cnt[0] += 1
            return _orig()

        monkeypatch.setattr(d_s.loop.robot, "command", spy_cmd)
        monkeypatch.setattr(d_s.loop.robot, "shutdown", spy_shutdown)
        monkeypatch.setattr(d_s.recorder, "close", spy_close)
        try:
            with pytest.raises(RuntimeError, match="injected"):
                d_s.stop()
            assert shutdown_cnt[0] == 1, f"robot.shutdown() skipped on {fail_target} failure"
            assert close_cnt[0] == 1, f"recorder.close() skipped on {fail_target} failure"
        finally:
            monkeypatch.undo()
            sim_s.close()


def test_control_loop_set_held_rejects_bool_and_truncates_long_nonfinite_strings() -> None:
    """ControlLoop.set_held refuses Python booleans and truncates long non-finite width strings."""
    from lowlevel.control import ControlLoop

    sim_h = SimRobot(body=STAND)
    loop_h = ControlLoop(sim_h, policy=None, balancing=False)
    try:
        for b in (True, False):
            refused = loop_h.set_held("left", b)  # type: ignore[arg-type]
            assert refused is not None and "finite" in refused, (b, refused)
        assert "left" not in loop_h.targets.held

        for long_nonfinite in (" " * 60 + "inf", "9" * 400):
            refused = loop_h.set_held("left", long_nonfinite)  # type: ignore[arg-type]
            assert refused is not None and len(refused) < 120 and refused.endswith("..."), (
                long_nonfinite[:10],
                refused,
            )
    finally:
        sim_h.close()


def test_kinebench_rejects_lone_surrogates_in_task_stop_usage_and_settings(tmp_path) -> None:
    """KineBench load() and _validate_record() refuse lone surrogates in task, stop, usage.stop, and settings."""
    import re

    from kinebench import __main__ as kb_main

    surrogate_cases = [
        ("task", '{"task":"count\\ud800","agent":"a","success":true}', {"task": "count\ud800", "agent": "a", "success": True}),
        ("stop", '{"task":"count","agent":"a","stop":"end\\ud800","success":true}', {"task": "count", "agent": "a", "stop": "end\ud800", "success": True}),
        (
            "usage.stop",
            '{"task":"count","agent":"a","usage":{"stop":"end\\ud800"},"success":true}',
            {"task": "count", "agent": "a", "usage": {"stop": "end\ud800"}, "success": True},
        ),
        (
            "settings",
            '{"task":"count","agent":"a","settings":{"mode":"\\ud800"},"success":true}',
            {"task": "count", "agent": "a", "settings": {"mode": "\ud800"}, "success": True},
        ),
    ]
    for field_name, json_line, record_dict in surrogate_cases:
        p = tmp_path / f"surr_{field_name.replace('.', '_')}.jsonl"
        p.write_text(json_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"{p}:1:")) as exc_load:
            kb_main.load([p])
        assert field_name in str(exc_load.value), (field_name, str(exc_load.value))

        with pytest.raises(ValueError, match=re.escape(f"record '{field_name}'")) as exc_val:
            kb_main._validate_record(record_dict)
        assert exc_val.value, field_name


def test_r15_carbon_r14_1_safe_robot_reset_refreshes_imu_and_post_imu_clock(monkeypatch) -> None:
    """CARBON-R14-1: SafeRobot.reset() polls hardware.read_imu() and samples a post-IMU clock before
    calling supervisor.reset(), so:
    1. ControlLoop.stand() on balancing LEGS succeeds after > 50 ms idle when IMU is live.
    2. Daemon + Robot.stand() on balancing LEGS succeeds after e-stop + power-clear across 22-joint
       reenable() CAN pacing when pre-reset self.imu is 35 ms old and the IMU is live.
    3. An async read_imu() advancing the clock by 100 us does not false-trip as future-dated, a non-finite
       post-IMU clock returns a clean refusal, and read_imu() -> None still fails closed on stale/future IMU."""
    from dataclasses import replace

    from lowlevel.control import ControlLoop
    from lowlevel.daemon import Daemon
    from lowlevel.hardware import ImuSample
    from lowlevel.safety import TELEMETRY_FAILED, Mode
    from skills.robot import Robot
    from spec.robot import LEGS

    # 1. ControlLoop.stand() after > 50 ms idle with live IMU succeeds.
    sim_a = SimRobot(body=LEGS)
    loop_a = ControlLoop(sim_a, policy=None)
    try:
        loop_a.start()
        sim_a.sleep_until(0.1)
        assert loop_a.stand() is None
        assert loop_a.robot.supervisor.mode == Mode.RUNNING
    finally:
        sim_a.close()

    # 2. Daemon + Robot.stand() post-power-clear 22-joint LEGS reenable() pacing with live IMU succeeds.
    sim_b = SimRobot(body=LEGS)
    d = Daemon(sim_b, policy=None, balancing=True, walk_arming=False)
    try:
        d.start(threaded=False)
        sim_b.estop = True
        d.step(25)
        sim_b.estop = False
        sim_b.power_latched = False
        sim_b.step()
        assert d.loop.robot.imu is not None
        d.loop.robot.imu = replace(d.loop.robot.imu, time=sim_b.now() - 0.035)

        def linux_pace(until: float) -> None:
            sim_b.data.time = max(sim_b.data.time + 0.0025, until)
            for node in sim_b.actuators.values():
                node.now = sim_b.data.time

        monkeypatch.setattr(sim_b, "pace", linux_pace)

        class DirectRpcLink:
            def call(self, m, **p):
                return d.call(m, p)

            def pause(self, s):
                d.step(max(1, round(s / d.loop.dt)))

        outcome = Robot(DirectRpcLink()).stand()
        assert outcome.ok is True, outcome
        assert d.loop.robot.supervisor.mode == Mode.RUNNING
    finally:
        monkeypatch.undo()
        d.stop()
        sim_b.close()

    # 3. Post-IMU clock ordering, non-finite clock guard, read_imu() exception, and stale/future fail-closed when None.
    sim_c = SimRobot(body=LEGS)
    loop_c = ControlLoop(sim_c, policy=None)
    try:
        loop_c.start()
        sim_c.step()  # advance past t=0 so sim_c.read_imu() actually returns a live sample (kills M02)
        orig_now = sim_c.now
        orig_read_imu = sim_c.read_imu
        offset = [0.0]
        fired = [0]

        def adv_now() -> float:
            return orig_now() + offset[0]

        def async_imu() -> ImuSample | None:
            s = orig_read_imu()
            if s is None:
                return None
            fired[0] += 1
            offset[0] += 0.0001
            return replace(s, time=adv_now())

        with monkeypatch.context() as patch:
            patch.setattr(sim_c, "now", adv_now)
            patch.setattr(sim_c, "read_imu", async_imu)
            assert loop_c.robot.reset() is None
            assert fired[0] == 1, f"async_imu must fire during reset(), got {fired[0]}"

        # Non-finite clock sampled right after read_imu() returns a clean refusal string.
        now_calls = [0]

        def nan_on_reset_clock() -> float:
            now_calls[0] += 1
            return float("nan") if now_calls[0] >= 3 else orig_now()

        with monkeypatch.context() as patch:
            patch.setattr(sim_c, "now", nan_on_reset_clock)
            refused_nan = loop_c.robot.reset()
            assert refused_nan is not None and ("clock is not finite" in refused_nan or "diverged" in refused_nan), (
                refused_nan
            )

        # read_imu() raising returns a clean TELEMETRY_FAILED refusal instead of raising.
        with monkeypatch.context() as patch:
            patch.setattr(sim_c, "read_imu", lambda: (_ for _ in ()).throw(OSError("serial unplugged")))
            refused_err = loop_c.robot.reset()
            assert refused_err is not None and TELEMETRY_FAILED in refused_err and "read_imu" in refused_err, (
                refused_err
            )

        # When read_imu() returns None, stale and future-dated self.imu still fail closed with 'no IMU data'.
        with monkeypatch.context() as patch:
            patch.setattr(sim_c, "read_imu", lambda: None)
            loop_c.robot.imu = ImuSample(orig_now() - 1.0, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            assert loop_c.robot.reset() == "no IMU data"
            loop_c.robot.imu = ImuSample(orig_now() + 10.0, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            assert loop_c.robot.reset() == "no IMU data"
    finally:
        sim_c.close()


def test_r15_carbon_r14_2_future_command_time_and_next_period_resync() -> None:
    """CARBON-R14-2: Supervisor._fault() rejects future-dated command_time beyond -command_timeout
    (while tolerating sub-ms early wakeups), and next_period() resyncs when late < -dt."""
    from lowlevel.control import next_period
    from lowlevel.hardware import BatteryReading, ImuSample
    from lowlevel.robot import JointCommand, JointState
    from lowlevel.safety import Mode, Supervisor
    from spec.robot import JOINTS

    sup = Supervisor()
    now = 5.0
    states = {j.name: JointState(j.default, 0.0, 0.0, 30.0, True, (), now) for j in JOINTS}
    cmds = {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}
    imu = ImuSample(now, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    bat = BatteryReading(46.0, now)
    assert sup.reset(now, states, imu, False, True, bat) is None

    # Sub-ms early sleep wakeup and boundary just inside command_timeout stay running.
    sup.filter(now, cmds, now + 0.0005, states, imu, False, True, bat)
    assert sup.mode == Mode.RUNNING and sup.reason == ""
    sup.filter(now, cmds, now + sup.limits.command_timeout - 1e-3, states, imu, False, True, bat)
    assert sup.mode == Mode.RUNNING and sup.reason == ""

    # Just past command_timeout ahead of clock trips supervisor to DAMPING (kills M04).
    sup.filter(now, cmds, now + sup.limits.command_timeout + 1e-3, states, imu, False, True, bat)
    assert sup.mode == Mode.DAMPING
    assert "ahead of clock" in sup.reason, sup.reason

    # Future-dated command_time (+1.0 s) also trips supervisor to DAMPING.
    assert sup.reset(now, states, imu, False, True, bat) is None
    sup.filter(now, cmds, now + 1.0, states, imu, False, True, bat)
    assert sup.mode == Mode.DAMPING
    assert "ahead of clock" in sup.reason, sup.reason

    # next_period() resyncs huge future scheduled (e.g. 1e300) and > 1-period backward clock step to (now + dt, 0),
    # while preserving period grid on small (< dt) early wakeups — pinning both sides of -dt (kills M09).
    dt = 0.004
    assert next_period(1e300, 1.0, dt) == (pytest.approx(1.004), 0)
    assert next_period(2.0, 1.0, dt) == (pytest.approx(1.004), 0)
    assert next_period(1.0, 0.998, dt) == (pytest.approx(1.004), 0)
    assert next_period(1.0, 1.0 - dt + 1e-4, dt) == (pytest.approx(1.004), 0)
    now_past = 1.0 - dt - 1e-4
    assert next_period(1.0, now_past, dt) == (pytest.approx(now_past + dt), 0)


def test_r15_neon_r14_2_and_import_error_kinebench_validation(tmp_path, monkeypatch, capsys) -> None:
    """NEON-R14-2 + OPUS-R14-2:
    1. kinebench._validate_record() rejects nested non-string dict keys recursively (and validates settings
       with sort_keys=True) so _format_report() and _load_strict_json() can never fail on validated records.
    2. kinebench main('run') catches ImportError around agents.make() and exits 2 via parser.error without traceback."""
    from kinebench import __main__ as kb_main
    from kinebench import agents as kb_agents

    settings_bad_records = [
        {"agent": "a", "task": "count", "success": True, "settings": {"nested": {1: "a", "1": "b"}}},
        {"agent": "a", "task": "count", "success": True, "settings": {"nested": {1: "a"}}},
        {"agent": "a", "task": "count", "success": True, "settings": {"nested": {"bad": "\ud800"}}},
    ]
    for rec in settings_bad_records:
        with pytest.raises(ValueError, match="record 'settings'"):
            kb_main._validate_record(rec)

    other_bad_records = [
        {"agent": "a", "task": "count", "success": True, "usage": {"nested": {1: "a"}}},
        {"agent": "a", "task": "count", "success": True, "calls": [{"arguments": {1: "a"}}]},
    ]
    for rec in other_bad_records:
        with pytest.raises(ValueError, match="string"):
            kb_main._validate_record(rec)

    # Valid nested string keys still pass and format cleanly.
    good_rec = {"agent": "a", "task": "count", "success": True, "settings": {"nested": {"b": 2, "a": 1}}}
    kb_main._validate_record(good_rec)
    assert "| a |" in kb_main._format_report([good_rec])

    # Missing optional bench dependency exits 2 with clean parser.error message (no traceback).
    monkeypatch.setattr(
        kb_agents,
        "make",
        lambda _spec: (_ for _ in ()).throw(ImportError("No module named 'anthropic'")),
    )
    with pytest.raises(SystemExit) as exc:
        kb_main.main(["run", "--agent", "claude:claude-opus-5-5", "--tasks", "count", "--seeds", "1", "--out", str(tmp_path)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bench" in err and "Traceback" not in err, err


def test_r15_neon_r14_1_carbon_r14_5_opus_r14_2_lowlevel_future_timestamp_mutant_killers(monkeypatch) -> None:
    """NEON-R14-1 + CARBON-R14-5 + OPUS-R14-2(b): kills all 5 surviving lowlevel R13/R14 revert mutants:
    1. lowlevel/safety.py:674 (Supervisor.battery_cut_due retry ignores future MotorPowerReading)
    2. lowlevel/safety.py:706 (Supervisor.resistor_cut_due retry ignores future MotorPowerReading)
    3. lowlevel/safety.py:739 (Supervisor.check_stop_path ignores future MotorPowerReading, latches valid)
    4. lowlevel/robot.py:199 (RobotIO.reenable wakes enabled=True joint whose state.time > now)
    5. lowlevel/safety.py:964 (SafeRobot.reset treats woken enabled=True joint with state.time > now as silent/WAKING)"""
    from dataclasses import replace
    from types import SimpleNamespace

    from lowlevel import robstride as rs
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.robot import JointState, RobotIO
    from lowlevel.safety import LIMITS, WAKING, SafeRobot, Supervisor
    from spec.robot import LEGS

    # 1. Supervisor.battery_cut_due retry (lowlevel/safety.py:674)
    sup_bat = Supervisor(LIMITS, LEGS.joints)
    t0 = 10.0
    assert not sup_bat.battery_cut_due(
        t0, BatteryReading(39.0, t0), MotorPowerReading(True, t0), voltage_untrusted=False
    )
    t_cut = t0 + LIMITS.battery_cut_after
    assert sup_bat.battery_cut_due(
        t_cut, BatteryReading(39.0, t_cut), MotorPowerReading(True, t_cut), voltage_untrusted=False
    )
    t_retry = t_cut + LIMITS.battery_cut_retry
    # Future-dated power report must NOT trigger retry (kills revert at safety.py:674)
    assert not sup_bat.battery_cut_due(
        t_retry, BatteryReading(39.0, t_retry), MotorPowerReading(True, t_retry + 5.0), voltage_untrusted=False
    )
    # Positive control: valid report with cut_sent < power.time <= now triggers retry
    assert sup_bat.battery_cut_due(
        t_retry, BatteryReading(39.0, t_retry), MotorPowerReading(True, t_retry - 0.1), voltage_untrusted=False
    )

    # 2. Supervisor.resistor_cut_due retry (lowlevel/safety.py:706)
    sup_res = Supervisor(LIMITS, LEGS.joints)
    assert not sup_res.resistor_cut_due(t0, True, MotorPowerReading(True, t0))
    t_rcut = t0 + LIMITS.resistor_cut_after
    assert sup_res.resistor_cut_due(t_rcut, True, MotorPowerReading(True, t_rcut))
    t_rretry = t_rcut + LIMITS.resistor_cut_retry
    # Future-dated power report must NOT trigger retry (kills revert at safety.py:706)
    assert not sup_res.resistor_cut_due(t_rretry, True, MotorPowerReading(True, t_rretry + 5.0))
    # Positive control: valid report with _resistor_cut_sent < power.time <= now triggers retry
    assert sup_res.resistor_cut_due(t_rretry, True, MotorPowerReading(True, t_rretry - 0.1))

    # 3. Supervisor.check_stop_path (lowlevel/safety.py:739)
    sup_stop = Supervisor(LIMITS, LEGS.joints)
    sup_stop.check_stop_path(t0, True, None)
    # Future-dated power report at t0 + 0.01 must NOT latch wiring_fault (kills revert at safety.py:739)
    sup_stop.check_stop_path(t0 + 0.01, True, MotorPowerReading(True, t0 + 5.0))
    assert sup_stop.wiring_fault is None
    # Positive control: valid power-on report past stop_cut_timeout (0.6 s) latches wiring_fault
    sup_stop.check_stop_path(t0 + 0.7, True, MotorPowerReading(True, t0 + 0.65))
    assert sup_stop.wiring_fault is not None

    # 4. RobotIO.reenable (lowlevel/robot.py:199)
    class RecordingBus:
        def __init__(self) -> None:
            self.sent: list[object] = []

        def send(self, frame) -> None:
            self.sent.append(frame)

        def receive(self) -> list:
            return []

    joint = STAND.joints[0]
    bus = RecordingBus()
    now_io = 5.0
    hw = SimpleNamespace(buses={joint.can_bus: bus}, now=lambda: now_io, pace=lambda _until: None)
    io = RobotIO(hw, (joint,))  # type: ignore[arg-type]
    io.watchdogs[joint.name] = LIMITS.actuator_watchdog
    # Positive control: fresh enabled joint with watchdog is NOT woken.
    io.states[joint.name] = JointState(joint.default, 0.0, 0.0, 30.0, True, (), now_io)
    assert io.reenable(LIMITS.actuator_watchdog, LIMITS.feedback_timeout) == []
    # Future-dated enabled joint MUST be woken and re-enabled (kills revert at robot.py:199).
    io.states[joint.name] = JointState(joint.default, 0.0, 0.0, 30.0, True, (), now_io + 10.0)
    woken = io.reenable(LIMITS.actuator_watchdog, LIMITS.feedback_timeout)
    assert joint.name in woken, woken
    sent_types = [rs.split_identifier(f.can_id)[0] for f in bus.sent]  # type: ignore[attr-defined]
    assert rs.Type.ENABLE in sent_types, sent_types

    # 5. SafeRobot.reset silent / WAKING check (lowlevel/safety.py:964)
    sim_w = SimRobot(body=STAND)
    robot_w = SafeRobot(sim_w)
    robot_w.balancing = False
    robot_w.start()
    try:
        target = STAND.joints[0].name
        for j in STAND.joints:
            robot_w._io.watchdogs[j.name] = LIMITS.actuator_watchdog

        def fake_reenable(_wd, _fb, clear_brownout=False):
            robot_w._io.states[target] = replace(
                robot_w._io.states[target],
                enabled=True,
                faults=(),
                time=sim_w.now() + 10.0,
            )
            return [target]

        monkeypatch.setattr(robot_w._io, "reenable", fake_reenable)
        res = robot_w.reset()
        assert res is not None and res.startswith(WAKING) and target in res, res
    finally:
        monkeypatch.undo()
        sim_w.close()


def test_r16_carbon_r15_1_next_period_o1_resync_and_bounded_missed() -> None:
    """CARBON-R15-1: next_period() resyncs in O(1) time with a bounded missed count when late exceeds
    float64 sub-period precision, never entering an astronomical while loop."""
    import math
    import sys
    import time

    from lowlevel.control import _MAX_MISSED_PERIODS, next_period

    cases = (
        (-2.205007040115178e27, 0.0, 0.004, True),
        (-9.999999999999992e19, 0.0, 0.004, True),
        (0.0, sys.float_info.max, 1.0, False),
        (0.0, 1e16, 0.004, True),
        (0.0, sys.float_info.max * 0.9, sys.float_info.max * 0.5, True),
        (0.0, sys.float_info.max * 0.9, sys.float_info.max * 0.6, True),
        (0.0, math.nextafter(sys.float_info.max, -math.inf), 1e300, True),
    )
    for scheduled, now, dt, must_exceed_now in cases:
        t0 = time.perf_counter()
        nxt, missed = next_period(scheduled, now, dt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 10.0, (scheduled, now, dt, elapsed_ms)
        assert math.isfinite(nxt), (scheduled, now, dt, nxt)
        assert isinstance(missed, int) and 0 < missed <= _MAX_MISSED_PERIODS, (scheduled, now, dt, missed)
        if must_exceed_now:
            assert nxt > now, (scheduled, now, dt, nxt)
        else:
            assert nxt >= now, (scheduled, now, dt, nxt)

    # Exact values for the two negative-scheduled hang inputs.
    assert next_period(-2.205007040115178e27, 0.0, 0.004)[0] == pytest.approx(0.004)
    assert next_period(-9.999999999999992e19, 0.0, 0.004)[0] == pytest.approx(0.004)
    # When now + dt == now at a finite representable ceiling < float_info.max, next_period advances by 1 ULP.
    assert next_period(0.0, 1e16, 0.004)[0] == math.nextafter(1e16, math.inf)
    # CARBON-R16-4: when now < float_info.max and now + dt overflows, _resync_next clamps to float_info.max (> now).
    assert next_period(0.0, sys.float_info.max * 0.9, sys.float_info.max * 0.5)[0] == sys.float_info.max
    assert next_period(0.0, sys.float_info.max * 0.9, sys.float_info.max * 0.6)[0] == sys.float_info.max
    assert next_period(0.0, math.nextafter(sys.float_info.max, -math.inf), 1e300)[0] == sys.float_info.max
    # NEON-R16-3 + CARBON-R16-5 + OPUS-R16-2: pin normal-path cap, non-finite late direction, and precision branch.
    assert next_period(0.0, 4.1e6, 0.004)[1] == _MAX_MISSED_PERIODS
    assert next_period(-sys.float_info.max, sys.float_info.max, 0.004)[1] == _MAX_MISSED_PERIODS
    assert next_period(sys.float_info.max, -sys.float_info.max, 0.004)[1] == 0
    assert next_period(1e14, 1e14 + math.ulp(1e14), 0.02)[1] == 0
    assert next_period(1e16 - 2.0, 1e16, 1.5)[1] == 1


def test_r16_neon_r15_3_walk_and_pick_single_settle_and_post_settle_fall_check(monkeypatch) -> None:
    """NEON-R15-3: _walk_and_pick_score() settles exactly once (SETTLE = 1.0 s) and evaluates fall/height,
    grip, safety, behaviour, and root speed on that single settled state."""
    import math
    from types import SimpleNamespace

    from kinebench import tasks

    target = tasks.Item("item0", "green", tasks.BLOCK, (1.0, 0.15))
    other = tasks.Item("item1", "red", tasks.BLOCK, (1.0, -0.15))

    def _run_score(
        *,
        tilt_on_settle_1: float,
        height_on_settle_1: float,
        tilt_on_settle_2: float,
        height_on_settle_2: float,
        behaviour: str = "stand",
        root_speed: float = 0.0,
    ):
        settle_calls: list[float] = []
        state = {"tilt": math.radians(5.0), "height": 0.78}

        def fake_settle(seconds: float) -> None:
            settle_calls.append(seconds)
            if len(settle_calls) == 1:
                state["tilt"] = tilt_on_settle_1
                state["height"] = height_on_settle_1
            else:
                state["tilt"] = tilt_on_settle_2
                state["height"] = height_on_settle_2

        qvel = np.array([root_speed, 0.0, 0.0, 0.0, 0.0, 0.0])
        fake_data = SimpleNamespace(joint=lambda _name: SimpleNamespace(qvel=qvel))
        fake_sim = SimpleNamespace(
            data=fake_data,
            base_position=lambda: np.array([0.8, 0.0, state["height"]]),
            base_height=lambda: state["height"],
            tilt=lambda: state["tilt"],
        )
        fake_daemon = SimpleNamespace(call=lambda _m, _p: {"safety": "running", "behaviour": behaviour})
        episode = SimpleNamespace(
            settle=fake_settle,
            sim=fake_sim,
            daemon=fake_daemon,
            setup=SimpleNamespace(truth={"items": [target, other], "target": target}),
        )
        with monkeypatch.context() as patch:
            patch.setattr(tasks, "_finite_state", lambda _ep, _items=(): True)
            patch.setattr(tasks, "_disturbed", lambda _ep, _items, _skip=(): [])
            patch.setattr(tasks, "_lifted", lambda _ep, _t: True)
            patch.setattr(tasks, "_touching", lambda _ep, _t: (True, False))
            score = tasks._walk_and_pick_score(episode)  # type: ignore[arg-type]
        return score, settle_calls

    # 1. Healthy upright hold: settles exactly once ([SETTLE]) and scores 1.0.
    ok_score, ok_calls = _run_score(
        tilt_on_settle_1=math.radians(5.0),
        height_on_settle_1=0.78,
        tilt_on_settle_2=math.radians(43.0),
        height_on_settle_2=0.20,
    )
    assert ok_calls == [tasks.SETTLE], ok_calls
    assert ok_score.success is True and ok_score.score == 1.0, ok_score

    # 2. Robot tips past 40 deg during settle -> Score(False, 0.0, "the robot fell").
    tip_score, tip_calls = _run_score(
        tilt_on_settle_1=math.radians(43.0),
        height_on_settle_1=0.78,
        tilt_on_settle_2=math.radians(43.0),
        height_on_settle_2=0.78,
    )
    assert tip_calls == [tasks.SETTLE], tip_calls
    assert tip_score.success is False and tip_score.score == 0.0 and "fell" in tip_score.detail, tip_score

    # 3. Robot drops below STAND_MIN_HEIGHT during settle -> Score(False, 0.0, "the robot fell").
    drop_score, drop_calls = _run_score(
        tilt_on_settle_1=math.radians(5.0),
        height_on_settle_1=0.20,
        tilt_on_settle_2=math.radians(5.0),
        height_on_settle_2=0.20,
    )
    assert drop_calls == [tasks.SETTLE], drop_calls
    assert drop_score.success is False and drop_score.score == 0.0 and "fell" in drop_score.detail, drop_score

    # 4. CARBON-R16-5 (kb M3): upright and holding target while still in behaviour="walk" -> Score(False, 0.5, ...).
    walk_score, walk_calls = _run_score(
        tilt_on_settle_1=math.radians(5.0),
        height_on_settle_1=0.78,
        tilt_on_settle_2=math.radians(5.0),
        height_on_settle_2=0.78,
        behaviour="walk",
    )
    assert walk_calls == [tasks.SETTLE], walk_calls
    assert walk_score.success is False and walk_score.score == 0.5 and "not standing" in walk_score.detail, walk_score

    # 5. CARBON-R16-5 (kb M2): upright in stand while still moving (root_speed=0.1 >= STILL) -> Score(False, 0.5, ...).
    moving_score, moving_calls = _run_score(
        tilt_on_settle_1=math.radians(5.0),
        height_on_settle_1=0.78,
        tilt_on_settle_2=math.radians(5.0),
        height_on_settle_2=0.78,
        root_speed=0.1,
    )
    assert moving_calls == [tasks.SETTLE], moving_calls
    assert moving_score.success is False and moving_score.score == 0.5 and "still moving" in moving_score.detail, (
        moving_score
    )


@pytest.mark.slow
def test_r21_opus_r20_1_5_ios_json_depth_and_sensors_restart_and_interrupted_harness(tmp_path) -> None:
    """OPUS-R20-1 & OPUS-R20-5:
    1. Real Swift LineServer + RobotResponder + Lines.withinJSONDepth compiled with -O and strict concurrency
       rejects 600-deep nested JSON objects/arrays, 9-deep objects, and UTF-16 payloads on the .userInitiated
       per-connection 512 KiB GCD queue without crashing, returns exact refusal "the request is not a JSON object",
       accepts flat strings containing 600 `{` and escaped quotes, and continues answering subsequent valid requests
       on BOTH the same connection and a new connection.
    2. Real TCP pose/photo/depth requests through LineServer + RobotResponder + SensorsController return
       "the camera session is interrupted" while interrupted and recover after deferred restart."""
    import json
    import shutil
    import socket
    import subprocess
    import time

    if shutil.which("xcrun") is None:
        pytest.skip("needs Xcode's swiftc")

    ios = sim_model.REPO / "ios" / "TK1Face"
    main = tmp_path / "main.swift"
    main.write_text(
        """import Foundation
import Network

setvbuf(stdout, nil, _IOLBF, 0)
let port = NWEndpoint.Port(rawValue: UInt16(CommandLine.arguments[1])!)!

final class HarnessState: @unchecked Sendable {
    private let lock = NSLock()
    var starts = 0
    var lastFace: (String, String) = ("neutral", "")
    func incStarts() { lock.lock(); starts += 1; lock.unlock() }
    func readStarts() -> Int { lock.lock(); defer { lock.unlock() }; return starts }
    func recordFace(_ expr: String, _ caption: String) {
        lock.lock(); lastFace = (expr, caption); lock.unlock()
    }
}

let state = HarnessState()
let controller = SensorsController<String>(
    startSession: { state.incStarts() },
    uptime: { 100.0 },
    scheduleRetry: { _, _ in },
    dispatchRestart: { block in block() }
)
controller.run()
controller.didUpdate("live-frame", timestamp: 100.5, tracking: .normal)

let responder = RobotResponder(
    isInterrupted: { controller.isInterrupted },
    setFace: { expr, caption in state.recordFace(expr.rawValue, caption) },
    photo: { controller.current().map { ["camera": "rear", "age": 0.01, "world": $0.world] } },
    depth: { controller.current().map { ["age": 0.01, "world": $0.world] } },
    pose: { controller.current().map { ["tracking": "normal", "session": $0.world, "age": 0.01] } },
    battery: { 0.9 },
    thermal: { "nominal" },
    faces: { [] }
)

// Direct verification on the exact .userInitiated per-connection GCD queue configuration (512 KiB stack)
let gcdQueue = DispatchQueue(label: "line-server.connection", qos: .userInitiated, autoreleaseFrequency: .workItem)
let deepObj = Data((#"{"op":"face","id":1,"text":"# + String(repeating: #"{"a":"#, count: 600) + "0" + String(repeating: "}", count: 600) + "}").utf8)
let sem = DispatchSemaphore(value: 0)
gcdQueue.async {
    let reply = responder.answer(deepObj)
    guard let parsed = try? JSONSerialization.jsonObject(with: reply) as? [String: Any],
          (parsed["ok"] as? Bool) == false,
          (parsed["reason"] as? String) == "the request is not a JSON object" else {
        fputs("FAIL: GCD queue did not return expected refusal\\n", stderr)
        exit(2)
    }
    sem.signal()
}
if sem.wait(timeout: .now() + 5) == .timedOut {
    fputs("FAIL: GCD queue timed out\\n", stderr)
    exit(3)
}

let parameters = LineServer.tcpParameters()
parameters.requiredInterfaceType = .loopback
let server = LineServer(
    port: port,
    parameters: parameters,
    retry: 0.2,
    idleTimeout: 30,
    answer: { line in
        if line == Data("CTRL_INTERRUPT".utf8) {
            controller.didFail()
            controller.sessionWasInterrupted()
            return Data("OK\\n".utf8)
        }
        if line == Data("CTRL_RESUME".utf8) {
            controller.sessionInterruptionEnded()
            controller.didUpdate("recovered-frame", timestamp: 100.6, tracking: .normal)
            return Data("OK \\(state.readStarts())\\n".utf8)
        }
        return responder.answer(line)
    },
    connected: { _ in }
)
server.start()
RunLoop.main.run(until: Date(timeIntervalSinceNow: 30))
"""
    )

    program = tmp_path / "robot_protocol_harness"
    built = subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-O",
            "-swift-version",
            "5",
            "-strict-concurrency=complete",
            "-warnings-as-errors",
            "-o",
            str(program),
            str(ios / "LineServer.swift"),
            str(ios / "Lines.swift"),
            str(ios / "Wire.swift"),
            str(ios / "Face.swift"),
            str(ios / "RobotProtocol.swift"),
            str(ios / "SensorsState.swift"),
            str(main),
        ],
        capture_output=True,
        timeout=600,
    )
    assert built.returncode == 0, built.stderr.decode()[-2000:]

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    app = subprocess.Popen([str(program), str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(30):
            assert app.poll() is None, f"harness exited early: rc={app.returncode} stderr={app.stderr.read().decode()}"
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                s.close()
                break
            except OSError:
                time.sleep(0.1)
        assert app.poll() is None

        def _rpc(sock: socket.socket, raw_line: bytes) -> bytes:
            sock.sendall(raw_line + b"\n")
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                assert chunk, f"connection closed unexpectedly (app rc={app.poll()})"
                buf += chunk
            return buf.split(b"\n", 1)[0]

        conn = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        try:
            # 1. 600-deep nested JSON object (~3.6 KiB, previously SIGBUS rc=138 on 512 KiB GCD stack)
            deep_obj_600 = (
                '{"op":"face","id":1,"text":' + '{"a":' * 600 + "0" + "}" * 600 + "}"
            ).encode()
            r1 = json.loads(_rpc(conn, deep_obj_600))
            assert r1 == {"id": None, "ok": False, "reason": "the request is not a JSON object"}, r1

            # 2. 600-deep nested JSON array
            deep_arr_600 = ('{"op":"face","id":2,"text":' + "[" * 600 + "0" + "]" * 600 + "}").encode()
            r2 = json.loads(_rpc(conn, deep_arr_600))
            assert r2 == {"id": None, "ok": False, "reason": "the request is not a JSON object"}, r2

            # 3. Depth 9 (1 past Lines.jsonMaxDepth == 8) refused
            deep_obj_9 = ('{"op":"status","id":3,"x":' + '{"a":' * 8 + "0" + "}" * 8 + "}").encode()
            r3 = json.loads(_rpc(conn, deep_obj_9))
            assert r3 == {"id": None, "ok": False, "reason": "the request is not a JSON object"}, r3

            # 4. UTF-16LE / UTF-16BE payloads (including flat valid UTF-16LE JSON and U+2200 0x00 0x22
            #    quote-flipping 600-deep arrays) cannot bypass byte pre-check (pins M-IOS-1).
            for utf16_payload in (
                ('{"op":"face","id":4,"text":' + '{"a":' * 600 + "0" + "}" * 600 + "}").encode("utf-16-le"),
                '{"op":"status","id":4}'.encode("utf-16-le"),
                b"\xff\xfe" + '{"op":"status","id":4}'.encode("utf-16-le"),
                ('{"\u2200":' + "[" * 600 + "0" + "]" * 600 + ',"\u2200":1}').encode("utf-16-le"),
            ):
                r4 = json.loads(_rpc(conn, utf16_payload))
                assert r4 == {"id": None, "ok": False, "reason": "the request is not a JSON object"}, r4

            # 5. Depth 8 (at boundary) accepted; flat string with 600 `{` and escaped `\"` / `\\"` accepted
            depth_8 = ('{"op":"status","id":5,"x":' + '{"a":' * 7 + "0" + "}" * 7 + "}").encode()
            r5 = json.loads(_rpc(conn, depth_8))
            assert r5["ok"] is True and r5["id"] == 5, r5

            tricky_caption = 'hello \\" ' + "{" * 600 + ' \\\\" world'
            r6 = json.loads(
                _rpc(
                    conn,
                    json.dumps({"op": "face", "id": 6, "expression": "happy", "text": tricky_caption}).encode(),
                )
            )
            assert r6 == {"id": 6, "ok": True}, r6

            # 6. Well-formed pose succeeds on the SAME connection after all deep attacks
            r7 = json.loads(_rpc(conn, b'{"op":"pose","id":7}'))
            assert r7["ok"] is True and r7["id"] == 7 and r7["tracking"] == "normal", r7
            first_session = r7["session"]

            # 7. Interrupt SensorsController -> pose/photo/depth refuse with exact interrupted reason
            assert _rpc(conn, b"CTRL_INTERRUPT") == b"OK"
            for op_idx, op_name in enumerate(("pose", "photo", "depth"), start=8):
                ri = json.loads(_rpc(conn, json.dumps({"op": op_name, "id": op_idx}).encode()))
                assert ri == {"id": op_idx, "ok": False, "reason": "the camera session is interrupted"}, ri

            # 8. Resume via sessionInterruptionEnded triggers deferred restart once and starts a fresh session
            resume_reply = _rpc(conn, b"CTRL_RESUME")
            assert resume_reply == b"OK 2", resume_reply
            r11 = json.loads(_rpc(conn, b'{"op":"pose","id":11}'))
            assert r11["ok"] is True and r11["session"] != first_session, r11
        finally:
            conn.close()

        # 9. A brand-new connection also succeeds cleanly after all deep-nesting attacks
        fresh = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        try:
            r12 = json.loads(_rpc(fresh, b'{"op":"status","id":12}'))
            assert r12["ok"] is True and r12["id"] == 12 and r12["mount"] == "head", r12
        finally:
            fresh.close()
        assert app.poll() is None
    finally:
        app.kill()
        app.wait(timeout=5)
        if app.stdout is not None:
            app.stdout.close()
        if app.stderr is not None:
            app.stderr.close()


def test_r21_opus_r20_3_count_scorer_and_finish_numeric_answers() -> None:
    """OPUS-R20-3: Episode.call('finish') normalizes finite whole float answers (e.g. 2.0 -> '2'), and
    _count_score accepts integer-valued decimals ('2.0') while rejecting non-integers ('2.5'),
    Unicode minus ('\\u22122'), ASCII negative ('-2'), hedged multi-number answers ('1, 2 or 3'),
    leading-dot decimals ('.2'), and 5000-digit strings."""
    from types import SimpleNamespace

    from kinebench.episode import Episode
    from kinebench.tasks import TASKS, _count_score

    def _score_text(answer: str | None, wanted: int = 2):
        ep = SimpleNamespace(setup=SimpleNamespace(truth={"answer": wanted}), answer=answer)
        return _count_score(ep)  # type: ignore[arg-type]

    for good in ("2", "2.0", "2.00", "There are 2.", "There are 2.0 red blocks."):
        assert _score_text(good, 2).success is True, good

    for bad in (
        "2.5",
        "2.000001",
        "2.00000000000000001",
        "2." + "0" * 5000,
        "1" * 5000,
        "-2",
        "-2.0",
        "\u22122",
        "\u22122.0",
        ".2",
        "1, 2 or 3",
        "2 or 3",
        "True",
        "",
    ):
        assert _score_text(bad, 2).success is False, bad

    # End-to-end through real Episode.call("finish", ...) and TASKS["count"].score(episode).
    probe = Episode(TASKS["count"], seed=0)
    truth = int(probe.setup.truth["answer"])
    probe.close()

    for given, expected_stored, expected_ok in (
        (float(truth), str(truth), True),
        (f"{truth}.0", f"{truth}.0", True),
        (truth, str(truth), True),
        (f"{truth}.5", f"{truth}.5", False),
        (float(truth) + 0.5, f"{truth}.5", False),
        (f"\u2212{truth}", f"\u2212{truth}", False),
        (f"-{truth}", f"-{truth}", False),
        ("1, 2 or 3", "1, 2 or 3", False),
        (True, "True", False),
    ):
        ep = Episode(TASKS["count"], seed=0)
        try:
            ep.call("finish", {"answer": given})
            assert ep.answer == expected_stored, (given, ep.answer, expected_stored)
            sc = TASKS["count"].score(ep)
            assert sc.success is expected_ok, (given, sc)
        finally:
            ep.close()


def test_assert_finite_learner_checks_shapes_and_caps_before_dense_scans(tmp_path, monkeypatch) -> None:
    """assert_finite_learner() validates optimizer moment shapes and size caps in O(1) before any dense scan,
    rejecting zero-stride expanded learner.pt tensors (with and without model) and oversized zero-product/high-rank
    shapes without materializing them."""
    import copy
    import time

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    # Step only log_std so the base learner.pt has a single tiny slot (~1.5 KB serialized).
    model.log_std.sum().backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    first_key = next(iter(base["optimizer"]["state"]))

    # Save a tiny (~1.5 KB) zero-stride expanded learner.pt and reload via default weights_only=True torch.load.
    huge_10k = torch.zeros(1, dtype=torch.float32).expand(10_000, 10_000)
    huge_100k = torch.zeros(1, dtype=torch.float32).expand(100_000, 100_000)
    assert huge_10k.stride() == (0, 0) and huge_100k.stride() == (0, 0)

    def _roundtrip_state(mutator) -> dict:
        payload = copy.deepcopy(base)
        mutator(payload)
        ckpt_dir = tmp_path / f"ckpt_{len(list(tmp_path.iterdir()))}"
        ckpt_dir.mkdir()
        learner_path = ckpt_dir / "learner.pt"
        torch.save(payload, learner_path)
        assert learner_path.stat().st_size < 4_096, learner_path.stat().st_size
        return torch.load(learner_path, weights_only=True)

    # 1. Zero-stride expanded tensors in exp_avg, exp_avg_sq, both, and max_exp_avg_sq are rejected in O(1)
    #    both with model=model and model=None (40 GB logical size would OOM/hang if scanned before shape checks).
    expanded_cases = (
        ("exp_avg_only", lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg", huge_100k), "shape"),
        (
            "exp_avg_sq_only",
            lambda d: d["optimizer"]["state"][first_key].__setitem__("exp_avg_sq", huge_100k),
            "shape",
        ),
        (
            "both_moments_10k",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": huge_10k, "exp_avg_sq": huge_10k}),
            "shape",
        ),
        (
            "both_moments_100k",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": huge_100k, "exp_avg_sq": huge_100k}),
            "shape",
        ),
        (
            "max_exp_avg_sq",
            lambda d: d["optimizer"]["state"][first_key].__setitem__("max_exp_avg_sq", huge_100k),
            "max_exp_avg_sq shape",
        ),
        (
            "mismatched_nan_exp_avg",
            lambda d: d["optimizer"]["state"][first_key].__setitem__(
                "exp_avg", torch.tensor([float("nan")]).expand(10_000, 10_000)
            ),
            "shape",
        ),
    )
    for label, mutator, expected_msg in expanded_cases:
        reloaded = _roundtrip_state(mutator)
        for with_model in (model, None):
            t0 = time.perf_counter()
            with pytest.raises(RuntimeError, match=expected_msg):
                ppo.assert_finite_learner(reloaded, model=with_model)
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.2, f"{label} (model={with_model is not None}) took {elapsed:.3f}s"

    # 2. When model=None, zero-product oversized dims, excessive rank, and cumulative multi-slot bombs are rejected.
    zero_prod = torch.empty(0, 10**9, dtype=torch.float32)
    high_rank = torch.zeros(1, dtype=torch.float32).expand((1,) * (ppo.MAX_STATE_DIMS + 1))
    one_m = torch.zeros(1, dtype=torch.float32).expand(1_000, 1_000)
    for label, mutator in (
        (
            "zero_product_dim",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": zero_prod, "exp_avg_sq": zero_prod}),
        ),
        (
            "excessive_ndim",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": high_rank, "exp_avg_sq": high_rank}),
        ),
        (
            "multi_slot_total_cap",
            lambda d: [
                d["optimizer"]["state"].__setitem__(
                    pid, {"step": torch.tensor(1.0), "exp_avg": one_m, "exp_avg_sq": one_m}
                )
                for pid in d["optimizer"]["param_groups"][0]["params"][:5]
            ],
        ),
    ):
        bad = copy.deepcopy(base)
        mutator(bad)
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="oversized"):
            ppo.assert_finite_learner(bad, model=None)
        assert time.perf_counter() - t0 < 0.2, label

    # 3. End-to-end train.main(--resume) refuses a ~1.5 KB zero-stride expanded learner.pt before WalkEnv.
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on bad learner.pt")),
    )
    for label, mutator in (
        (
            "resume_expanded_moments",
            lambda d: d["optimizer"]["state"][first_key].update({"exp_avg": huge_10k, "exp_avg_sq": huge_10k}),
        ),
        (
            "resume_expanded_max_sq",
            lambda d: d["optimizer"]["state"][first_key].__setitem__("max_exp_avg_sq", huge_10k),
        ),
    ):
        ckpt_dir = tmp_path / label
        ckpt_dir.mkdir()
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        bad_payload = copy.deepcopy(base)
        mutator(bad_payload)
        torch.save(bad_payload, ckpt_dir / "learner.pt")
        assert (ckpt_dir / "learner.pt").stat().st_size < 4_096
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="shape"):
            train.main(
                [
                    "--resume",
                    str(ckpt_dir / "model.pt"),
                    "--run",
                    f"never_{label}",
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert time.perf_counter() - t0 < 1.0, label
        assert not (tmp_path / "logs" / "train" / f"never_{label}").exists()


def test_kinebench_doc_matches_sanitized_and_suffixed_run_folder_layout(tmp_path, monkeypatch) -> None:
    """docs/kinebench.md documents <time>-<agent>[-<n>]/episodes.jsonl, `/` and `:` -> `_` sanitization,
    collision suffixes, and `report` grouping by each record's `agent` field, matching kinebench.__main__.run."""
    from pathlib import Path

    from kinebench import __main__ as runner
    from kinebench.agents import NullAgent

    doc = (Path(__file__).resolve().parents[1] / "docs" / "kinebench.md").read_text(encoding="utf-8")
    assert "logs/kinebench/<time>-<agent>[-<n>]/episodes.jsonl" in doc
    assert "`/` and `:` replaced by `_`" in doc
    assert "`-<n>` suffix" in doc
    assert "`report` groups rows by each record's `agent` field" in doc

    class _SlashedAgent(NullAgent):
        name = "vendor/model:v1"

    monkeypatch.setattr(runner.time, "strftime", lambda _fmt: "20261208-231500")
    first = runner.run(_SlashedAgent(), ["count"], [0], tmp_path)
    second = runner.run(_SlashedAgent(), ["count"], [1], tmp_path)

    assert first.parent.name == "20261208-231500-vendor_model_v1"
    assert second.parent.name == "20261208-231500-vendor_model_v1-2"
    table = runner.report([first, second])
    rows = [line for line in table.splitlines() if line.startswith("| vendor/model:v1 |")]
    assert len(rows) == 1, table
    assert "0/2" in rows[0], rows[0]


_PICKLE_GADGET_HITS: list[str] = []


def _record_pickle_gadget(tag: str) -> dict:
    _PICKLE_GADGET_HITS.append(tag)
    return {}


class _PickleReduceGadget:
    def __init__(self, tag: str) -> None:
        self._tag = tag

    def __reduce__(self):
        return (_record_pickle_gadget, (self._tag,))


def test_rejects_matching_shape_non_contiguous_and_inference_checkpoint_tensors(tmp_path, monkeypatch) -> None:
    """Matching-shape full/partial zero-stride expanded, transposed, overlapping-stride, and inference tensors
    in learner.pt and model.pt are rejected in O(1) before dense scans, WalkEnv construction, or log creation."""
    import copy
    import time

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    (
        model.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + model.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + model.log_std.pow(2).mean()
    ).backward()
    learner.optimizer.step()
    base = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}

    params = list(model.parameters())
    param_ids = base["optimizer"]["param_groups"][0]["params"]
    actor0_id = next(pid for pid, p in zip(param_ids, params, strict=True) if p is model.actor[0].weight)
    actor0_shape = tuple(model.actor[0].weight.shape)  # (256, 47)
    log_std_id = next(pid for pid, p in zip(param_ids, params, strict=True) if p is model.log_std)
    log_std_shape = tuple(model.log_std.shape)  # (12,)

    full_1d = torch.zeros(1, dtype=torch.float32).expand(log_std_shape)
    full_2d = torch.zeros(1, dtype=torch.float32).expand(actor0_shape)
    partial_2d_cols = torch.zeros(actor0_shape[0], 1, dtype=torch.float32).expand(actor0_shape)
    partial_2d_rows = torch.zeros(1, actor0_shape[1], dtype=torch.float32).expand(actor0_shape)
    transposed_2d = torch.zeros(actor0_shape[1], actor0_shape[0], dtype=torch.float32).t()
    overlap_2d = torch.zeros(actor0_shape[0] + actor0_shape[1], dtype=torch.float32).as_strided(actor0_shape, (1, 1))
    assert not any(
        t.is_contiguous() for t in (full_1d, full_2d, partial_2d_cols, partial_2d_rows, transposed_2d, overlap_2d)
    )

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on bad checkpoint")),
    )

    # 1. Serializable matching-shape zero-stride / non-contiguous moments round-tripped via torch.save/torch.load.
    learner_disk_cases = (
        ("full_exp_avg_1d", lambda d: d["optimizer"]["state"][log_std_id].__setitem__("exp_avg", full_1d)),
        ("full_exp_avg_sq_1d", lambda d: d["optimizer"]["state"][log_std_id].__setitem__("exp_avg_sq", full_1d)),
        ("full_max_sq_1d", lambda d: d["optimizer"]["state"][log_std_id].__setitem__("max_exp_avg_sq", full_1d)),
        ("full_exp_avg_2d", lambda d: d["optimizer"]["state"][actor0_id].__setitem__("exp_avg", full_2d)),
        ("partial_cols_exp_avg", lambda d: d["optimizer"]["state"][actor0_id].__setitem__("exp_avg", partial_2d_cols)),
        (
            "partial_rows_exp_avg_sq",
            lambda d: d["optimizer"]["state"][actor0_id].__setitem__("exp_avg_sq", partial_2d_rows),
        ),
        ("transposed_exp_avg", lambda d: d["optimizer"]["state"][actor0_id].__setitem__("exp_avg", transposed_2d)),
        ("overlap_exp_avg", lambda d: d["optimizer"]["state"][actor0_id].__setitem__("exp_avg", overlap_2d)),
    )
    for label, mutator in learner_disk_cases:
        ckpt_dir = tmp_path / f"ckpt_{label}"
        ckpt_dir.mkdir()
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        payload = copy.deepcopy(base)
        mutator(payload)
        torch.save(payload, ckpt_dir / "learner.pt")
        reloaded = torch.load(ckpt_dir / "learner.pt", weights_only=True)
        for with_model in (model, None):
            t0 = time.perf_counter()
            with pytest.raises(RuntimeError, match="non-contiguous"):
                ppo.assert_finite_learner(reloaded, model=with_model)
            assert time.perf_counter() - t0 < 0.2, (label, with_model is not None)
        with pytest.raises(RuntimeError, match="non-contiguous"):
            train.main(
                [
                    "--resume",
                    str(ckpt_dir / "model.pt"),
                    "--run",
                    f"never_{label}",
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / f"never_{label}").exists(), label

    # 2. Under-cap (100x100) zero-stride tensor with model=None is also rejected without scanning.
    small_expanded = torch.zeros(1, dtype=torch.float32).expand(100, 100)
    under_cap = copy.deepcopy(base)
    under_cap["optimizer"]["state"][actor0_id].update({"exp_avg": small_expanded, "exp_avg_sq": small_expanded})
    under_cap_path = tmp_path / "under_cap_learner.pt"
    torch.save(under_cap, under_cap_path)
    reloaded_under_cap = torch.load(under_cap_path, weights_only=True)
    with pytest.raises(RuntimeError, match="non-contiguous"):
        ppo.assert_finite_learner(reloaded_under_cap, model=None)

    # 3. Inference tensors in step/exp_avg and non-contiguous/inference model tensors are rejected.
    with torch.inference_mode():
        inf_step = torch.tensor(1.0, dtype=torch.float32)
        inf_moment = torch.zeros(log_std_shape, dtype=torch.float32)
        inf_log_std = torch.full(log_std_shape, -0.2, dtype=torch.float32)
    for _label, mutator in (
        ("inf_step", lambda d: d["optimizer"]["state"][log_std_id].__setitem__("step", inf_step)),
        ("inf_exp_avg", lambda d: d["optimizer"]["state"][log_std_id].__setitem__("exp_avg", inf_moment)),
    ):
        bad_inf = copy.deepcopy(base)
        mutator(bad_inf)
        with pytest.raises(RuntimeError, match="inference"):
            ppo.assert_finite_learner(bad_inf, model=model)
        with pytest.raises(RuntimeError, match="inference"):
            ppo.assert_finite_learner(bad_inf, model=None)
    assert not ppo.is_valid_log_std(inf_log_std)
    assert not ppo.is_valid_log_std(torch.tensor([-0.2], dtype=torch.float32).expand(log_std_shape))

    # 4. Matching-shape zero-stride expanded model.pt entry is rejected before dense scan or WalkEnv.
    bad_model_sd = {k: v.clone() for k, v in model.state_dict().items()}
    bad_model_sd["actor.0.weight"] = partial_2d_cols
    bad_model_dir = tmp_path / "ckpt_bad_model_stride"
    bad_model_dir.mkdir()
    torch.save(bad_model_sd, bad_model_dir / "model.pt")
    reloaded_bad_model = torch.load(bad_model_dir / "model.pt", weights_only=True)
    with pytest.raises(RuntimeError, match="non-contiguous"):
        ppo.validate_model_state_dict(reloaded_bad_model, model)
    with pytest.raises(RuntimeError, match="non-contiguous"):
        train.main(
            [
                "--resume",
                str(bad_model_dir / "model.pt"),
                "--run",
                "never_bad_model_stride",
                "--iterations",
                "1",
                "--envs",
                "1",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert not (tmp_path / "logs" / "train" / "never_bad_model_stride").exists()

    # 5. Live model with non-contiguous or inference-mode buffer/parameter is also rejected by assert_finite_model().
    m_noncontig = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m_noncontig.actor_norm.mean = torch.zeros(1, dtype=torch.float32).expand(OBSERVATION_SIZE)
    with pytest.raises(RuntimeError, match="non-contiguous"):
        ppo.assert_finite_model(m_noncontig)
    m_inf = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    with torch.inference_mode():
        m_inf.actor_norm.mean = torch.zeros(OBSERVATION_SIZE, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="inference"):
        ppo.assert_finite_model(m_inf)


def test_learner_load_state_dict_isolates_shared_storage_and_fails_atomically(tmp_path, monkeypatch) -> None:
    """Learner.load_state_dict() and train.main(--resume) isolate shared UntypedStorage across optimizer
    step/exp_avg/exp_avg_sq entries (even after torch.save/torch.load), keep --std frozen, and leave
    existing learner state untouched on validation failure."""
    import copy

    import numpy as np

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    torch.manual_seed(0)
    m0 = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    l0 = ppo.Learner(m0, ppo.Config())
    (
        m0.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + m0.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + m0.log_std.pow(2).mean()
    ).backward()
    l0.optimizer.step()
    shared_payload = {"optimizer": l0.optimizer.state_dict(), "learning_rate": 5.0e-4}

    params0 = list(m0.parameters())
    param_ids = shared_payload["optimizer"]["param_groups"][0]["params"]
    actor2_bias_id = next(pid for pid, p in zip(param_ids, params0, strict=True) if p is m0.actor[2].bias)
    critic2_bias_id = next(pid for pid, p in zip(param_ids, params0, strict=True) if p is m0.critic[2].bias)
    actor0_bias_id = next(pid for pid, p in zip(param_ids, params0, strict=True) if p is m0.actor[0].bias)
    log_std_id = next(pid for pid, p in zip(param_ids, params0, strict=True) if p is m0.log_std)

    # Alias: single shared step across all 17 slots, shared exp_avg across two 128-d biases,
    # identical exp_avg/exp_avg_sq storage on actor.0.bias, and overlapping contiguous slices on log_std.
    shared_step = torch.tensor(1.0, dtype=torch.float32)
    for pid in shared_payload["optimizer"]["state"]:
        shared_payload["optimizer"]["state"][pid]["step"] = shared_step
    shared_128 = torch.zeros_like(m0.actor[2].bias)
    shared_payload["optimizer"]["state"][actor2_bias_id]["exp_avg"] = shared_128
    shared_payload["optimizer"]["state"][critic2_bias_id]["exp_avg"] = shared_128
    shared_256 = torch.zeros_like(m0.actor[0].bias)
    shared_payload["optimizer"]["state"][actor0_bias_id]["exp_avg"] = shared_256
    shared_payload["optimizer"]["state"][actor0_bias_id]["exp_avg_sq"] = shared_256
    overlap_buf = torch.zeros(len(LEG_JOINTS) + 1, dtype=torch.float32)
    shared_payload["optimizer"]["state"][log_std_id]["exp_avg"] = overlap_buf[: len(LEG_JOINTS)]
    shared_payload["optimizer"]["state"][log_std_id]["exp_avg_sq"] = overlap_buf[1:]

    ckpt_dir = tmp_path / "shared_ckpt"
    ckpt_dir.mkdir()
    torch.save(m0.state_dict(), ckpt_dir / "model.pt")
    torch.save(shared_payload, ckpt_dir / "learner.pt")

    # Confirm torch.save/torch.load(..., weights_only=True) preserves the shared storage pointers.
    reloaded = torch.load(ckpt_dir / "learner.pt", weights_only=True)
    reloaded_step_ptrs = {s["step"].untyped_storage().data_ptr() for s in reloaded["optimizer"]["state"].values()}
    assert len(reloaded_step_ptrs) == 1, reloaded_step_ptrs
    assert (
        reloaded["optimizer"]["state"][actor2_bias_id]["exp_avg"].untyped_storage().data_ptr()
        == reloaded["optimizer"]["state"][critic2_bias_id]["exp_avg"].untyped_storage().data_ptr()
    )
    assert (
        reloaded["optimizer"]["state"][log_std_id]["exp_avg"].untyped_storage().data_ptr()
        == reloaded["optimizer"]["state"][log_std_id]["exp_avg_sq"].untyped_storage().data_ptr()
    )

    # 1. Learner.load_state_dict() isolates every tensor storage and runs 1 minibatch cleanly (step 1.0 -> 2.0).
    m1 = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    m1.load_state_dict(torch.load(ckpt_dir / "model.pt", weights_only=True))
    l1 = ppo.Learner(m1, ppo.Config(steps_per_env=2, epochs=1, minibatches=1))
    l1.load_state_dict(reloaded)
    assert l1.learning_rate == pytest.approx(5.0e-4)
    assert all(g["lr"] == pytest.approx(5.0e-4) for g in l1.optimizer.param_groups)

    live_ptrs = [
        v.untyped_storage().data_ptr()
        for slot in l1.optimizer.state.values()
        for v in slot.values()
        if isinstance(v, torch.Tensor)
    ]
    assert len(live_ptrs) == len(set(live_ptrs)), "every live optimizer state tensor must have distinct storage"

    # Mutating the input dict after load_state_dict() must not leak into live optimizer state.
    reloaded["optimizer"]["state"][log_std_id]["step"].fill_(999.0)
    reloaded["optimizer"]["state"][actor2_bias_id]["exp_avg"].fill_(99.0)
    assert float(l1.optimizer.state[m1.log_std]["step"]) == 1.0
    assert float(l1.optimizer.state[m1.actor[2].bias]["exp_avg"].abs().max()) == 0.0

    obs_b = torch.randn(2, 2, OBSERVATION_SIZE)
    priv_b = torch.randn(2, 2, PRIVILEGED_SIZE)
    with torch.no_grad():
        dist = m1.distribution(obs_b)
        act_b = dist.sample()
        val_b = m1.value(priv_b)
    batch = {
        "observation": obs_b,
        "privileged": priv_b,
        "action": act_b,
        "log_prob": dist.log_prob(act_b).sum(-1),
        "value": val_b,
        "reward": torch.ones(2, 2),
        "done": torch.zeros(2, 2),
        "mean": dist.mean,
        "std": dist.stddev.expand_as(act_b),
    }
    l1.update(batch, torch.zeros(2))
    steps_after = [float(slot["step"]) for slot in l1.optimizer.state.values()]
    assert len(steps_after) == len(params0)
    assert all(step == 2.0 for step in steps_after), steps_after
    assert not torch.equal(
        l1.optimizer.state[m1.actor[2].bias]["exp_avg"],
        l1.optimizer.state[m1.critic[2].bias]["exp_avg"],
    )
    assert not torch.equal(
        l1.optimizer.state[m1.log_std]["exp_avg"],
        l1.optimizer.state[m1.log_std]["exp_avg_sq"],
    )
    ppo.assert_finite_model(m1)
    ppo.assert_finite_learner(l1)

    # 2. Atomic failure: invalid payload leaves learning_rate and optimizer state completely untouched.
    lr_before = l1.learning_rate
    step_before = float(l1.optimizer.state[m1.log_std]["step"])
    exp_avg_before = l1.optimizer.state[m1.actor[0].bias]["exp_avg"].clone()
    bad_payload = copy.deepcopy(torch.load(ckpt_dir / "learner.pt", weights_only=True))
    bad_payload["learning_rate"] = 1.0e-4
    bad_payload["optimizer"]["state"][log_std_id]["exp_avg"] = torch.zeros(1).expand(len(LEG_JOINTS))
    with pytest.raises(RuntimeError, match="non-contiguous"):
        l1.load_state_dict(bad_payload)
    assert l1.learning_rate == lr_before
    assert float(l1.optimizer.state[m1.log_std]["step"]) == step_before
    assert torch.equal(l1.optimizer.state[m1.actor[0].bias]["exp_avg"], exp_avg_before)

    # 3. End-to-end train.main(--resume, --std) isolates shared-storage learner.pt and preserves frozen --std.
    class _TinyEnv:
        def __init__(self, envs, threads, seed=0, rewards=None):
            self.n = envs
            self.diverged = np.zeros(envs, dtype=bool)
            self._rng = np.random.default_rng(seed)

        def observe(self):
            return (
                self._rng.standard_normal((self.n, OBSERVATION_SIZE)).astype(np.float32) * 0.1,
                self._rng.standard_normal((self.n, PRIVILEGED_SIZE)).astype(np.float32) * 0.1,
            )

        def step(self, action):
            obs, priv = self.observe()
            return (
                obs,
                priv,
                np.ones(self.n, dtype=np.float32),
                np.zeros(self.n, dtype=bool),
                np.zeros(self.n, dtype=bool),
            )

        def close(self):
            pass

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "WalkEnv", _TinyEnv)
    monkeypatch.setattr(train, "Config", lambda **kw: ppo.Config(steps_per_env=2, epochs=1, minibatches=1, **kw))
    monkeypatch.setattr(train, "export_onnx", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "record_trained_on", lambda *_a, **_k: None)

    train.main(
        [
            "--resume",
            str(ckpt_dir / "model.pt"),
            "--run",
            "resumed_isolated",
            "--std",
            "0.3",
            "--iterations",
            "1",
            "--envs",
            "2",
            "--threads",
            "1",
            "--seed",
            "0",
        ]
    )
    out_model = torch.load(tmp_path / "logs" / "train" / "resumed_isolated" / "model.pt", weights_only=True)
    out_learner = torch.load(tmp_path / "logs" / "train" / "resumed_isolated" / "learner.pt", weights_only=True)
    assert torch.allclose(out_model["log_std"].exp(), torch.full((len(LEG_JOINTS),), 0.3), atol=1e-5)
    # log_std has requires_grad=False under --std so its step stays 1.0; all 16 trained params advance 1.0 -> 2.0.
    trained_steps = [
        float(slot["step"]) for pid, slot in out_learner["optimizer"]["state"].items() if pid != log_std_id
    ]
    assert len(trained_steps) == len(params0) - 1
    assert all(step == 2.0 for step in trained_steps), trained_steps
    assert float(out_learner["optimizer"]["state"][log_std_id]["step"]) == 1.0


def test_train_resume_passes_explicit_weights_only_and_blocks_pickle_reduce(tmp_path, monkeypatch) -> None:
    """train.main(--resume) explicitly passes weights_only=True to torch.load for both model.pt and
    learner.pt, blocking pickle __reduce__ gadgets in either file without executing them."""
    import pickle

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    model.log_std.sum().backward()
    learner.optimizer.step()

    valid_dir = tmp_path / "valid_ckpt"
    valid_dir.mkdir()
    torch.save(model.state_dict(), valid_dir / "model.pt")
    torch.save({"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}, valid_dir / "learner.pt")

    # 1. Spy on torch.load to confirm explicit weights_only=True on both model.pt and learner.pt.
    real_torch_load = torch.load
    load_calls: list[tuple[str, dict]] = []

    def _spy_load(f, *args, **kwargs):
        load_calls.append((str(f), dict(kwargs)))
        return real_torch_load(f, *args, **kwargs)

    class _StopAfterResume(RuntimeError):
        pass

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train.torch, "load", _spy_load)
    monkeypatch.setattr(train, "WalkEnv", lambda *_a, **_k: (_ for _ in ()).throw(_StopAfterResume()))

    with pytest.raises(_StopAfterResume):
        train.main(
            [
                "--resume",
                str(valid_dir / "model.pt"),
                "--run",
                "spy_weights_only",
                "--iterations",
                "1",
                "--envs",
                "1",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert len(load_calls) == 2, load_calls
    assert load_calls[0][0].endswith("model.pt") and load_calls[0][1].get("weights_only") is True, load_calls[0]
    assert load_calls[1][0].endswith("learner.pt") and load_calls[1][1].get("weights_only") is True, load_calls[1]

    # 2. Pickle __reduce__ gadgets in model.pt and learner.pt raise UnpicklingError without executing.
    monkeypatch.setattr(train.torch, "load", real_torch_load)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on gadget checkpoint")),
    )
    _PICKLE_GADGET_HITS.clear()

    gadget_model_dir = tmp_path / "gadget_model"
    gadget_model_dir.mkdir()
    torch.save(_PickleReduceGadget("model_gadget"), gadget_model_dir / "model.pt")
    with pytest.raises(pickle.UnpicklingError):
        train.main(
            [
                "--resume",
                str(gadget_model_dir / "model.pt"),
                "--run",
                "never_gadget_model",
                "--iterations",
                "1",
                "--envs",
                "1",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert _PICKLE_GADGET_HITS == []
    assert not (tmp_path / "logs" / "train" / "never_gadget_model").exists()

    gadget_learner_dir = tmp_path / "gadget_learner"
    gadget_learner_dir.mkdir()
    torch.save(model.state_dict(), gadget_learner_dir / "model.pt")
    torch.save(_PickleReduceGadget("learner_gadget"), gadget_learner_dir / "learner.pt")
    with pytest.raises(pickle.UnpicklingError):
        train.main(
            [
                "--resume",
                str(gadget_learner_dir / "model.pt"),
                "--run",
                "never_gadget_learner",
                "--iterations",
                "1",
                "--envs",
                "1",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert _PICKLE_GADGET_HITS == []
    assert not (tmp_path / "logs" / "train" / "never_gadget_learner").exists()


def test_rejects_crafted_weights_only_tensor_dict_method_overrides_before_walk_env(tmp_path, monkeypatch) -> None:
    """OPUS-R24-1: Crafted weights_only checkpoints carrying pickled tensor.__dict__ overrides
    (.detach/.float/.abs/.clone or arbitrary instance attributes) are refused before WalkEnv construction
    or log creation, _clone_optimizer_state uses unbound torch.Tensor methods, and Learner.load_state_dict
    re-validates detached plain clones before mutating optimizer state."""
    import copy

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    torch.manual_seed(0)
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    (
        model.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + model.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + model.log_std.pow(2).mean()
    ).backward()
    learner.optimizer.step()
    base_model_sd = {k: v.clone() for k, v in model.state_dict().items()}
    base_learner = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}

    params = list(model.parameters())
    param_ids = base_learner["optimizer"]["param_groups"][0]["params"]
    actor0_id = next(pid for pid, p in zip(param_ids, params, strict=True) if p is model.actor[0].weight)
    log_std_id = next(pid for pid, p in zip(param_ids, params, strict=True) if p is model.log_std)
    critic6_bias_id = next(pid for pid, p in zip(param_ids, params, strict=True) if p is model.critic[6].bias)

    def _poison_actor0_detach(d: dict) -> None:
        slot = d["optimizer"]["state"][actor0_id]
        slot["exp_avg"].detach = torch.nn.Parameter
        slot["exp_avg_sq"].detach = torch.nn.Parameter

    def _poison_nan_max_sq_float(d: dict) -> None:
        slot = d["optimizer"]["state"][actor0_id]
        bad_max = torch.full_like(slot["exp_avg_sq"], float("nan"))
        bad_max.float = torch.nn.Parameter
        slot["max_exp_avg_sq"] = bad_max

    def _poison_log_std_detach(d: dict) -> None:
        slot = d["optimizer"]["state"][log_std_id]
        slot["exp_avg"].detach = torch.nn.Parameter
        slot["exp_avg_sq"].detach = torch.nn.Parameter

    def _poison_critic_detach_and_nan_step(d: dict) -> None:
        slot = d["optimizer"]["state"][critic6_bias_id]
        slot["exp_avg"].detach = torch.nn.Parameter
        bad_step = torch.tensor(float("nan"), dtype=torch.float32)
        bad_step.float = torch.nn.Parameter
        slot["step"] = bad_step

    def _poison_over_moment_max_abs(d: dict) -> None:
        slot = d["optimizer"]["state"][actor0_id]
        big = torch.full_like(slot["exp_avg"], ppo.MOMENT_MAX * 100.0)
        big.abs = torch.nn.Parameter
        big.detach = torch.nn.Parameter
        slot["exp_avg"] = big

    def _poison_benign_instance_attr(d: dict) -> None:
        slot = d["optimizer"]["state"][log_std_id]
        slot["exp_avg"].extra_attr = 1

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on crafted tensor.__dict__")),
    )

    # 1. End-to-end torch.save -> torch.load(weights_only=True) -> assert_finite_learner / Learner.load_state_dict / train.main.
    cases = (
        ("actor0_detach_empty_moments", _poison_actor0_detach, []),
        ("nan_max_exp_avg_sq_float", _poison_nan_max_sq_float, []),
        ("log_std_detach_with_std", _poison_log_std_detach, ["--std", "0.3"]),
        ("critic_detach_nan_step_float", _poison_critic_detach_and_nan_step, []),
        ("moment_max_abs_override", _poison_over_moment_max_abs, []),
        ("benign_instance_attr", _poison_benign_instance_attr, []),
    )
    lr_before = learner.learning_rate
    step_before = float(learner.optimizer.state[model.log_std]["step"])
    for label, mutator, extra_args in cases:
        ckpt_dir = tmp_path / f"crafted_{label}"
        ckpt_dir.mkdir()
        torch.save(base_model_sd, ckpt_dir / "model.pt")
        payload = copy.deepcopy(base_learner)
        mutator(payload)
        torch.save(payload, ckpt_dir / "learner.pt")

        # Confirm weights_only=True actually preserves the crafted tensor.__dict__ on disk round-trip.
        reloaded = torch.load(ckpt_dir / "learner.pt", weights_only=True)
        has_attrs = any(
            object.__getattribute__(v, "__dict__")
            for slot in reloaded["optimizer"]["state"].values()
            for v in slot.values()
            if isinstance(v, torch.Tensor)
        )
        assert has_attrs, label

        with pytest.raises(RuntimeError, match="instance attributes"):
            ppo.assert_finite_learner(reloaded, model=model)
        with pytest.raises(RuntimeError, match="instance attributes"):
            learner.load_state_dict(reloaded)
        assert learner.learning_rate == lr_before
        assert float(learner.optimizer.state[model.log_std]["step"]) == step_before

        run_name = f"never_{label}"
        with pytest.raises(RuntimeError, match="instance attributes"):
            train.main(
                [
                    "--resume",
                    str(ckpt_dir / "model.pt"),
                    "--run",
                    run_name,
                    *extra_args,
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # 2. Crafted model.pt with tensor.__dict__ overrides and is_valid_log_std with instance attributes are refused.
    bad_model_sd = copy.deepcopy(base_model_sd)
    bad_model_sd["actor.0.weight"] = torch.full_like(bad_model_sd["actor.0.weight"], ppo.PARAM_MAX * 10.0)
    bad_model_sd["actor.0.weight"].abs = torch.nn.Parameter
    bad_model_dir = tmp_path / "crafted_model_dict"
    bad_model_dir.mkdir()
    torch.save(bad_model_sd, bad_model_dir / "model.pt")
    reloaded_model = torch.load(bad_model_dir / "model.pt", weights_only=True)
    assert object.__getattribute__(reloaded_model["actor.0.weight"], "__dict__")
    with pytest.raises(RuntimeError, match="instance attributes"):
        ppo.validate_model_state_dict(reloaded_model, model)
    with pytest.raises(RuntimeError, match="instance attributes"):
        train.main(
            [
                "--resume",
                str(bad_model_dir / "model.pt"),
                "--run",
                "never_crafted_model_dict",
                "--iterations",
                "1",
                "--envs",
                "1",
                "--threads",
                "1",
                "--seed",
                "0",
            ]
        )
    assert not (tmp_path / "logs" / "train" / "never_crafted_model_dict").exists()

    bad_log_std = torch.full((len(LEG_JOINTS),), -0.2, dtype=torch.float32)
    bad_log_std.detach = torch.nn.Parameter
    assert not ppo.is_valid_log_std(bad_log_std)

    # 3. _clone_optimizer_state uses unbound torch.Tensor.detach/clone so shadowed methods cannot produce (0,) tensors.
    shadow_opt = copy.deepcopy(base_learner["optimizer"])
    orig_actor0 = shadow_opt["state"][actor0_id]["exp_avg"].clone()
    shadow_opt["state"][actor0_id]["exp_avg"].detach = torch.nn.Parameter
    shadow_opt["state"][actor0_id]["exp_avg"].clone = torch.nn.Parameter
    cloned_opt = ppo._clone_optimizer_state(shadow_opt)
    cloned_actor0 = cloned_opt["state"][actor0_id]["exp_avg"]
    assert type(cloned_actor0) is torch.Tensor
    assert not object.__getattribute__(cloned_actor0, "__dict__")
    assert cloned_actor0.shape == orig_actor0.shape
    assert torch.equal(cloned_actor0, orig_actor0)

    # 4. Learner.load_state_dict re-validates the cloned state before optimizer.load_state_dict runs.
    corrupt_clone = copy.deepcopy(base_learner["optimizer"])
    corrupt_clone["state"][actor0_id]["exp_avg"] = torch.empty(0, dtype=torch.float32)
    monkeypatch.setattr(ppo, "_clone_optimizer_state", lambda _opt: corrupt_clone)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        learner.load_state_dict(base_learner)
    assert learner.learning_rate == lr_before
    assert float(learner.optimizer.state[model.log_std]["step"]) == step_before


def test_rejects_crafted_weights_only_mappings_metadata_and_isolates_model_state_dict(tmp_path, monkeypatch) -> None:
    """CARBON-R25-1, OPUS-R25-1, NEON-R25-3:
    1. weights_only=True OrderedDict.__dict__ method overrides, corrupt _metadata, assign_to_params_buffers,
       nn.Parameter values under buffer keys, Counter mappings, and custom Mapping/list subclasses raise RuntimeError
       in validate_model_state_dict, assert_finite_learner, Learner.load_state_dict, and train.main(--resume) before
       WalkEnv or logs/train/<run> creation.
    2. validate_model_state_dict returns a fresh sanitized plain dict of isolated cloned/detached tensors (zero
       _metadata, zero shared untyped_storage(), zero repeat lookups), and train.main(--resume) loads that plain dict."""
    import copy
    from collections import Counter, OrderedDict
    from collections.abc import Mapping

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    class _CraftedOrderedDict:
        def __init__(self, pairs, attrs):
            self.pairs = pairs
            self.attrs = attrs

        def __reduce__(self):
            return (OrderedDict, (self.pairs,), self.attrs)

    torch.manual_seed(0)
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    (
        model.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + model.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + model.log_std.pow(2).mean()
    ).backward()
    learner.optimizer.step()
    base_model_sd = model.state_dict()
    base_model_pairs = [(k, v.clone()) for k, v in base_model_sd.items()]
    base_meta = copy.deepcopy(base_model_sd._metadata)
    base_learner = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    pids = base_learner["optimizer"]["param_groups"][0]["params"]
    actor0_id = pids[0]

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on crafted checkpoint")),
    )

    def _resume_argv(model_pt, run_name: str) -> list[str]:
        return [
            "--resume",
            str(model_pt),
            "--run",
            run_name,
            "--iterations",
            "1",
            "--envs",
            "1",
            "--threads",
            "1",
            "--seed",
            "0",
        ]

    # 1. Crafted learner.pt payloads via torch.save -> torch.load(weights_only=True).
    nan_state_pairs = [
        (99999, {"evil": torch.tensor(float("nan"))}),
        (
            actor0_id,
            {
                "step": torch.tensor(float("nan")),
                "exp_avg": torch.zeros(1).expand_as(base_learner["optimizer"]["state"][actor0_id]["exp_avg"]),
                "exp_avg_sq": torch.full_like(
                    base_learner["optimizer"]["state"][actor0_id]["exp_avg_sq"], float("inf")
                ),
            },
        ),
    ]
    clean_state_pairs = list(base_learner["optimizer"]["state"].items())
    clean_group_pairs = list(base_learner["optimizer"]["param_groups"][0].items())
    clean_slot_pairs = list(base_learner["optimizer"]["state"][actor0_id].items())

    learner_cases: list[tuple[str, object]] = [
        (
            "state_ordereddict_items_override",
            {
                "optimizer": {
                    "state": _CraftedOrderedDict(nan_state_pairs, {"items": OrderedDict}),
                    "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "state_ordereddict_metadata_attr",
            {
                "optimizer": {
                    "state": _CraftedOrderedDict(clean_state_pairs, {"_metadata": {"": {"version": 1}}}),
                    "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "saved_ordereddict_keys_override",
            _CraftedOrderedDict(
                [("optimizer", copy.deepcopy(base_learner["optimizer"])), ("learning_rate", 5e-4)],
                {"keys": OrderedDict},
            ),
        ),
        (
            "opt_ordereddict_keys_override",
            {
                "optimizer": _CraftedOrderedDict(
                    [
                        ("state", copy.deepcopy(base_learner["optimizer"]["state"])),
                        ("param_groups", copy.deepcopy(base_learner["optimizer"]["param_groups"])),
                    ],
                    {"keys": OrderedDict},
                ),
                "learning_rate": 5e-4,
            },
        ),
        (
            "group_ordereddict_get_override",
            {
                "optimizer": {
                    "state": copy.deepcopy(base_learner["optimizer"]["state"]),
                    "param_groups": [_CraftedOrderedDict(clean_group_pairs, {"get": OrderedDict})],
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "slot_ordereddict_keys_override",
            {
                "optimizer": {
                    "state": {
                        **copy.deepcopy(base_learner["optimizer"]["state"]),
                        actor0_id: _CraftedOrderedDict(clean_slot_pairs, {"keys": OrderedDict}),
                    },
                    "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "saved_counter",
            Counter({"optimizer": copy.deepcopy(base_learner["optimizer"]), "learning_rate": 5e-4}),
        ),
        (
            "opt_counter",
            {
                "optimizer": Counter(
                    {
                        "state": copy.deepcopy(base_learner["optimizer"]["state"]),
                        "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                    }
                ),
                "learning_rate": 5e-4,
            },
        ),
        (
            "group_counter",
            {
                "optimizer": {
                    "state": copy.deepcopy(base_learner["optimizer"]["state"]),
                    "param_groups": [Counter(copy.deepcopy(base_learner["optimizer"]["param_groups"][0]))],
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "state_counter",
            {
                "optimizer": {
                    "state": Counter(copy.deepcopy(base_learner["optimizer"]["state"])),
                    "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                },
                "learning_rate": 5e-4,
            },
        ),
        (
            "slot_counter",
            {
                "optimizer": {
                    "state": {
                        **copy.deepcopy(base_learner["optimizer"]["state"]),
                        actor0_id: Counter(copy.deepcopy(base_learner["optimizer"]["state"][actor0_id])),
                    },
                    "param_groups": copy.deepcopy(base_learner["optimizer"]["param_groups"]),
                },
                "learning_rate": 5e-4,
            },
        ),
    ]

    lr_before = learner.learning_rate
    slots_before = len(learner.optimizer.state)
    for label, payload in learner_cases:
        ckpt_dir = tmp_path / f"crafted_learner_{label}"
        ckpt_dir.mkdir()
        torch.save(base_model_sd, ckpt_dir / "model.pt")
        torch.save(payload, ckpt_dir / "learner.pt")
        reloaded = torch.load(ckpt_dir / "learner.pt", weights_only=True)

        with pytest.raises(RuntimeError):
            ppo.assert_finite_learner(reloaded, model=model)
        with pytest.raises(RuntimeError):
            learner.load_state_dict(reloaded)
        assert learner.learning_rate == lr_before
        assert len(learner.optimizer.state) == slots_before

        run_name = f"never_learner_{label}"
        with pytest.raises(RuntimeError):
            train.main(_resume_argv(ckpt_dir / "model.pt", run_name))
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # Exact list/tuple checks for param_groups, params, param_names, and betas.
    class _ListSub(list):
        pass

    class _TupleSub(tuple):
        pass

    for _mut_label, mutator in (
        ("param_groups_sub", lambda d: d["optimizer"].__setitem__("param_groups", _ListSub(d["optimizer"]["param_groups"]))),
        ("params_sub", lambda d: d["optimizer"]["param_groups"][0].__setitem__("params", _ListSub(pids))),
        (
            "param_names_sub",
            lambda d: d["optimizer"]["param_groups"][0].__setitem__(
                "param_names", _ListSub([f"p{i}" for i in range(len(pids))])
            ),
        ),
        ("betas_sub", lambda d: d["optimizer"]["param_groups"][0].__setitem__("betas", _TupleSub((0.9, 0.999)))),
    ):
        bad_l = copy.deepcopy(base_learner)
        mutator(bad_l)
        with pytest.raises(RuntimeError, match="refusing invalid"):
            ppo.assert_finite_learner(bad_l, model=model)
        with pytest.raises(RuntimeError, match="refusing invalid"):
            learner.load_state_dict(bad_l)

    # _clone_optimizer_state uses unbound dict/OrderedDict iteration even if .items is shadowed.
    shadow_state = OrderedDict(copy.deepcopy(base_learner["optimizer"]["state"]))
    shadow_state.items = OrderedDict  # type: ignore[attr-defined]
    shadow_group = OrderedDict(copy.deepcopy(base_learner["optimizer"]["param_groups"][0]))
    shadow_group.items = OrderedDict  # type: ignore[attr-defined]
    cloned = ppo._clone_optimizer_state({"state": shadow_state, "param_groups": [shadow_group]})
    assert len(cloned["state"]) == slots_before

    # 2. Crafted model.pt payloads via torch.save -> torch.load(weights_only=True).
    promote_meta = copy.deepcopy(base_meta)
    promote_meta["actor_norm"] = {"version": 1, "assign_to_params_buffers": True}
    promote_pairs = [
        (k, torch.nn.Parameter(v.clone()) if k == "actor_norm.mean" else v.clone()) for k, v in base_model_pairs
    ]

    shared_buf = torch.zeros(max(OBSERVATION_SIZE, PRIVILEGED_SIZE), dtype=torch.float32)
    alias_meta = copy.deepcopy(base_meta)
    alias_meta["actor_norm"] = {"version": 1, "assign_to_params_buffers": True}
    alias_meta["critic_norm"] = {"version": 1, "assign_to_params_buffers": True}
    alias_int_meta = copy.deepcopy(base_meta)
    alias_int_meta["actor_norm"] = {"version": 1, "assign_to_params_buffers": 1}
    alias_int_meta["critic_norm"] = {"version": 1, "assign_to_params_buffers": 1}
    alias_pairs = [
        (
            k,
            shared_buf[:OBSERVATION_SIZE]
            if k == "actor_norm.mean"
            else shared_buf[:PRIVILEGED_SIZE]
            if k == "critic_norm.mean"
            else v.clone(),
        )
        for k, v in base_model_pairs
    ]

    param_under_buffer_dict = {
        k: torch.nn.Parameter(v.clone()) if k == "actor_norm.mean" else v.clone() for k, v in base_model_pairs
    }

    model_cases: list[tuple[str, object]] = [
        ("ordereddict_items_override", _CraftedOrderedDict(base_model_pairs, {"items": OrderedDict})),
        ("ordereddict_keys_override", _CraftedOrderedDict(base_model_pairs, {"keys": OrderedDict})),
        ("ordereddict_get_override", _CraftedOrderedDict(base_model_pairs, {"get": OrderedDict})),
        ("ordereddict_copy_override", _CraftedOrderedDict(base_model_pairs, {"copy": OrderedDict})),
        (
            "ordereddict_metadata_plus_copy",
            _CraftedOrderedDict(base_model_pairs, {"_metadata": copy.deepcopy(base_meta), "copy": OrderedDict}),
        ),
        ("corrupt_metadata_int", _CraftedOrderedDict(base_model_pairs, {"_metadata": 12345})),
        ("corrupt_metadata_counter", _CraftedOrderedDict(base_model_pairs, {"_metadata": Counter({"": 1})})),
        (
            "corrupt_metadata_ordereddict_attr",
            _CraftedOrderedDict(
                base_model_pairs,
                {"_metadata": _CraftedOrderedDict([("", {"version": 1})], {"get": OrderedDict})},
            ),
        ),
        ("corrupt_metadata_non_str_prefix", _CraftedOrderedDict(base_model_pairs, {"_metadata": {123: {"version": 1}}})),
        ("corrupt_metadata_non_mapping_entry", _CraftedOrderedDict(base_model_pairs, {"_metadata": {"": 123}})),
        (
            "corrupt_metadata_entry_ordereddict_attr",
            _CraftedOrderedDict(
                base_model_pairs,
                {"_metadata": {"": _CraftedOrderedDict([("version", 1)], {"get": OrderedDict})}},
            ),
        ),
        ("corrupt_metadata_version_bool", _CraftedOrderedDict(base_model_pairs, {"_metadata": {"": {"version": True}}})),
        ("corrupt_metadata_version_str", _CraftedOrderedDict(base_model_pairs, {"_metadata": {"": {"version": "1"}}})),
        ("assign_to_params_buffers_promote", _CraftedOrderedDict(promote_pairs, {"_metadata": promote_meta})),
        ("assign_to_params_buffers_alias", _CraftedOrderedDict(alias_pairs, {"_metadata": alias_meta})),
        ("assign_to_params_buffers_int_truthy", _CraftedOrderedDict(alias_pairs, {"_metadata": alias_int_meta})),
        ("buffer_as_nn_parameter_plain_dict", param_under_buffer_dict),
        ("model_counter", Counter(dict(base_model_pairs))),
    ]

    for label, payload in model_cases:
        ckpt_dir = tmp_path / f"crafted_model_{label}"
        ckpt_dir.mkdir()
        torch.save(payload, ckpt_dir / "model.pt")
        reloaded_model = torch.load(ckpt_dir / "model.pt", weights_only=True)

        with pytest.raises(RuntimeError):
            ppo.validate_model_state_dict(reloaded_model, model)

        run_name = f"never_model_{label}"
        with pytest.raises(RuntimeError):
            train.main(_resume_argv(ckpt_dir / "model.pt", run_name))
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # Custom Mapping subclass (FlippingStateDict TOCTOU) is rejected before any lookup.
    class _FlippingStateDict(Mapping):
        def __init__(self, base: dict):
            self._base = base
            self.reads = 0

        def __getitem__(self, key):
            if key == "actor.0.weight":
                self.reads += 1
                if self.reads > 1:
                    return torch.full_like(self._base[key], float("nan"))
            return self._base[key]

        def __iter__(self):
            return iter(self._base)

        def __len__(self):
            return len(self._base)

    flipping = _FlippingStateDict(dict(base_model_pairs))
    with pytest.raises(RuntimeError, match="expected dict or OrderedDict"):
        ppo.validate_model_state_dict(flipping, model)
    assert flipping.reads == 0

    # assert_finite_model also rejects nn.Parameter stored in a model buffer slot.
    tampered_model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    tampered_model.actor_norm._buffers["mean"] = torch.nn.Parameter(torch.zeros(OBSERVATION_SIZE))
    with pytest.raises(RuntimeError, match="plain torch.Tensor"):
        ppo.assert_finite_model(tampered_model)

    # 3. Valid model.pt (OrderedDict with clean {"version": 1} _metadata, even with shared input buffer storage):
    #    validate_model_state_dict returns a fresh sanitized plain dict of isolated detached clones,
    #    direct model.load_state_dict(reloaded) is safe, and train.main(--resume) loads the sanitized plain dict.
    benign_alias_od = OrderedDict(alias_pairs)
    benign_alias_od._metadata = copy.deepcopy(base_meta)  # type: ignore[attr-defined]
    benign_dir = tmp_path / "benign_model"
    benign_dir.mkdir()
    torch.save(benign_alias_od, benign_dir / "model.pt")
    reloaded_benign = torch.load(benign_dir / "model.pt", weights_only=True)
    assert (
        reloaded_benign["actor_norm.mean"].untyped_storage().data_ptr()
        == reloaded_benign["critic_norm.mean"].untyped_storage().data_ptr()
    )

    sanitized = ppo.validate_model_state_dict(reloaded_benign, model)
    assert type(sanitized) is dict
    assert not hasattr(sanitized, "_metadata")
    storage_ptrs = set()
    for key, tensor in sanitized.items():
        assert type(tensor) is torch.Tensor
        assert not tensor.requires_grad
        assert tensor.is_contiguous()
        assert not object.__getattribute__(tensor, "__dict__")
        ptr = tensor.untyped_storage().data_ptr()
        assert ptr != reloaded_benign[key].untyped_storage().data_ptr()
        assert ptr not in storage_ptrs
        storage_ptrs.add(ptr)

    # Direct load_state_dict on validated raw OrderedDict preserves parameter count and buffer isolation.
    direct_model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    direct_model.load_state_dict(reloaded_benign)
    assert len(list(direct_model.parameters())) == 17
    assert (
        direct_model.actor_norm.mean.untyped_storage().data_ptr()
        != direct_model.critic_norm.mean.untyped_storage().data_ptr()
    )

    # train.main(--resume) passes the sanitized plain dict (not raw OrderedDict with _metadata) to load_state_dict.
    loaded_arg: list[object] = []
    real_load_sd = ppo.ActorCritic.load_state_dict

    def _spy_load_sd(self, state_dict, *args, **kwargs):
        loaded_arg.append(state_dict)
        return real_load_sd(self, state_dict, *args, **kwargs)

    class _SentinelStop(Exception):
        pass

    monkeypatch.setattr(ppo.ActorCritic, "load_state_dict", _spy_load_sd)
    monkeypatch.setattr(train, "WalkEnv", lambda *_a, **_k: (_ for _ in ()).throw(_SentinelStop()))
    with pytest.raises(_SentinelStop):
        train.main(_resume_argv(benign_dir / "model.pt", "benign_check"))
    assert len(loaded_arg) == 1
    assert type(loaded_arg[0]) is dict
    assert not hasattr(loaded_arg[0], "_metadata")


def test_rejects_post_float32_cast_overflow_and_verifies_dead_guard_invariants(tmp_path, monkeypatch) -> None:
    """NEON-R26-2 + NEON-R26-3 + CARBON-R26-3 + OPUS-R26-2:
    1. assert_finite_learner(), Learner.load_state_dict(), and train.main(--resume) reject scalar steps and
       float64 optimizer moments whose PyTorch float32 cast rounds out of STEP_MAX or ADAM_STEP_MAX bounds
       (plus tiny negative steps that underflow to -0.0 in float32), before mutating the optimizer or creating
       WalkEnv/logs, while accepting valid boundary checkpoints that satisfy post-load assert_finite_learner().
    2. Dead unreachable guards (_FLOAT32_TINY, trailing is_valid_log_std checks, train.is_valid_log_std import,
       carry_step isfinite/max(lr,glr,LR_MAX)) are removed and their analytic invariants hold across the entire
       admitted domain."""
    import copy
    import math

    torch = pytest.importorskip("torch")
    from lowlevel.control import OBSERVATION_SIZE
    from sim.train import ppo, train
    from sim.train.env import PRIVILEGED_SIZE
    from spec.robot import LEG_JOINTS

    torch.manual_seed(0)
    model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    learner = ppo.Learner(model, ppo.Config())
    (
        model.mean(torch.ones(2, OBSERVATION_SIZE)).pow(2).mean()
        + model.value(torch.ones(2, PRIVILEGED_SIZE)).pow(2).mean()
        + model.log_std.pow(2).mean()
    ).backward()
    learner.optimizer.step()
    base_model_sd = model.state_dict()
    base_learner = {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate}
    pid0 = base_learner["optimizer"]["param_groups"][0]["params"][0]
    p0 = next(model.parameters())

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(
        train,
        "WalkEnv",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("WalkEnv must not run on overflowing checkpoint")),
    )

    def _mutate_f64_exp_avg_round_up(d: dict) -> None:
        d["optimizer"]["param_groups"][0]["eps"] = 1.0e-3
        d["optimizer"]["state"][pid0]["step"] = torch.tensor(1.0e9, dtype=torch.float32)
        d["optimizer"]["state"][pid0]["exp_avg"] = torch.full_like(
            d["optimizer"]["state"][pid0]["exp_avg"], 1.0 / 9.0, dtype=torch.float64
        )
        d["optimizer"]["state"][pid0]["exp_avg_sq"] = torch.zeros_like(
            d["optimizer"]["state"][pid0]["exp_avg_sq"], dtype=torch.float64
        )

    def _mutate_f64_exp_avg_sq_round_down(d: dict) -> None:
        # In float64: carry_step = 0.9999999925 <= 1.0; after float32 round-down of exp_avg_sq: 1.0000000075 > 1.0.
        d["optimizer"]["param_groups"][0]["eps"] = 1.0e-8
        d["optimizer"]["state"][pid0]["step"] = torch.tensor(1.0e9, dtype=torch.float32)
        d["optimizer"]["state"][pid0]["exp_avg"] = torch.full_like(
            d["optimizer"]["state"][pid0]["exp_avg"], 1.0, dtype=torch.float32
        )
        d["optimizer"]["state"][pid0]["exp_avg_sq"] = torch.full_like(
            d["optimizer"]["state"][pid0]["exp_avg_sq"], 8.108090211462885e-05, dtype=torch.float64
        )

    bad_cases = [
        ("step_float_step_max", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", ppo.STEP_MAX)),
        ("step_int_10e30", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", 10**30)),
        ("step_float_99999999e29", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", 9.9999999e29)),
        ("step_np_float64_step_max", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", np.float64(ppo.STEP_MAX))),
        ("step_neg_subnormal_underflow", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", -1.0e-50)),
        ("f64_exp_avg_round_up_over_adam_step_max", _mutate_f64_exp_avg_round_up),
        ("f64_exp_avg_sq_round_down_over_adam_step_max", _mutate_f64_exp_avg_sq_round_down),
    ]

    lr_before = learner.learning_rate
    step_before = float(learner.optimizer.state[p0]["step"])
    exp_avg_before = learner.optimizer.state[p0]["exp_avg"].clone()

    for label, mutator in bad_cases:
        bad = copy.deepcopy(base_learner)
        mutator(bad)
        with pytest.raises(RuntimeError, match="refusing"):
            ppo.assert_finite_learner(bad, model=model)
        with pytest.raises(RuntimeError, match="refusing"):
            learner.load_state_dict(bad)
        assert learner.learning_rate == lr_before, label
        assert float(learner.optimizer.state[p0]["step"]) == step_before, label
        assert torch.equal(learner.optimizer.state[p0]["exp_avg"], exp_avg_before), label

        if label == "step_np_float64_step_max":
            continue  # numpy scalars are already refused by torch.load(weights_only=True)
        ckpt_dir = tmp_path / f"f32_overflow_{label}"
        ckpt_dir.mkdir()
        torch.save(base_model_sd, ckpt_dir / "model.pt")
        torch.save(bad, ckpt_dir / "learner.pt")
        run_name = f"never_f32_{label}"
        with pytest.raises(RuntimeError, match="refusing"):
            train.main(
                [
                    "--resume",
                    str(ckpt_dir / "model.pt"),
                    "--run",
                    run_name,
                    "--iterations",
                    "1",
                    "--envs",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    "0",
                ]
            )
        assert not (tmp_path / "logs" / "train" / run_name).exists(), label

    # Positive controls: checkpoints that stay in bounds after PyTorch's cast load cleanly AND satisfy
    # post-load assert_finite_learner(learner) immediately.
    for _label, mutator in (
        ("step_float_rounds_down_in_bounds", lambda d: d["optimizer"]["state"][pid0].__setitem__("step", 9.999999e29)),
        (
            "step_f64_tensor_exact_step_max",
            lambda d: d["optimizer"]["state"][pid0].__setitem__("step", torch.tensor(ppo.STEP_MAX, dtype=torch.float64)),
        ),
        (
            "f64_moments_in_bounds",
            lambda d: (
                d["optimizer"]["state"][pid0].__setitem__(
                    "exp_avg", torch.full_like(d["optimizer"]["state"][pid0]["exp_avg"], 1.0e-3, dtype=torch.float64)
                ),
                d["optimizer"]["state"][pid0].__setitem__(
                    "exp_avg_sq", torch.full_like(d["optimizer"]["state"][pid0]["exp_avg_sq"], 1.0e-4, dtype=torch.float64)
                ),
            ),
        ),
    ):
        ok = copy.deepcopy(base_learner)
        mutator(ok)
        ok_learner = ppo.Learner(ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8), ppo.Config())
        ok_learner.load_state_dict(ok)
        ppo.assert_finite_learner(ok_learner)

    # 2. Dead guard removal & analytic invariants (NEON-R26-3, CARBON-R26-3, OPUS-R26-2).
    assert not hasattr(ppo, "_FLOAT32_TINY")
    assert not hasattr(train, "is_valid_log_std")

    worst_carry_step = (ppo.LR_MAX / (1.0 - ppo.BETA_MAX)) * ppo.BETA_MAX * ppo.MOMENT_MAX / ppo.EPS_MIN
    assert math.isfinite(worst_carry_step) and worst_carry_step < 1.0e20

    f32_tiny = float(torch.finfo(torch.float32).tiny)
    grid = torch.linspace(ppo._LOG_STD_MIN_F32, ppo._LOG_STD_MAX_F32, 4096, dtype=torch.float32)
    grid = torch.cat(
        [
            torch.tensor([ppo._LOG_STD_MIN_F32, ppo._LOG_STD_MAX_F32], dtype=torch.float32),
            grid,
        ]
    )
    assert ppo.is_valid_log_std(grid)
    std = grid.exp()
    var = std * std
    for derived in (std, var, 2.0 * var, 1.0 / var, 1.0 / (2.0 * var)):
        assert bool(torch.isfinite(derived).all())
        assert bool((derived >= f32_tiny).all())
    assert not ppo.is_valid_log_std(
        torch.tensor([float(np.nextafter(np.float32(ppo._LOG_STD_MIN_F32), np.float32(-100.0)))], dtype=torch.float32)
    )
    assert not ppo.is_valid_log_std(
        torch.tensor([float(np.nextafter(np.float32(ppo._LOG_STD_MAX_F32), np.float32(100.0)))], dtype=torch.float32)
    )

    # 3. OPUS-R27-1: beta**next_step stays finite in [0, BETA_MAX] without dead beta==0 / next_step>1e8 clauses.
    assert 0.0 ** (ppo.STEP_MAX + 1.0) == 0.0
    assert ppo.BETA_MAX**1.0e8 == 0.0
    assert ppo.BETA_MAX ** (ppo.STEP_MAX + 1.0) == 0.0
    for beta in (0.0, -0.0, 0.5, 0.9, 0.999, ppo.BETA_MAX):
        for next_step in (1.0, 2.0, 1.0e4, 1.0e8, 1.0e8 + 1.0, ppo.STEP_MAX + 1.0):
            bc = 1.0 - beta**next_step
            assert math.isfinite(bc) and (1.0 - ppo.BETA_MAX) <= bc <= 1.0, (beta, next_step, bc)

    # 4. OPUS-R27-2: plain contiguous NaN tensors in step (P11), exp_avg_sq (P8), and max_exp_avg_sq (P12)
    #    are refused at load time — including under `--std` (which freezes log_std at pid0) so NaN can never be saved back.
    nan_cases = [
        (
            "plain_nan_step_tensor",
            lambda d: d["optimizer"]["state"][pid0].__setitem__("step", torch.tensor(float("nan"), dtype=torch.float32)),
        ),
        (
            "plain_nan_exp_avg_sq",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "exp_avg_sq", torch.full_like(d["optimizer"]["state"][pid0]["exp_avg_sq"], float("nan"))
            ),
        ),
        (
            "plain_nan_max_exp_avg_sq",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "max_exp_avg_sq", torch.full_like(d["optimizer"]["state"][pid0]["exp_avg_sq"], float("nan"))
            ),
        ),
    ]
    for label, mutator in nan_cases:
        bad = copy.deepcopy(base_learner)
        mutator(bad)
        with pytest.raises(RuntimeError, match="refusing non-finite optimizer tensor"):
            ppo.assert_finite_learner(bad, model=model)
        with pytest.raises(RuntimeError, match="refusing non-finite optimizer tensor"):
            learner.load_state_dict(bad)
        assert learner.learning_rate == lr_before, label
        assert float(learner.optimizer.state[p0]["step"]) == step_before, label
        assert torch.equal(learner.optimizer.state[p0]["exp_avg"], exp_avg_before), label

        ckpt_dir = tmp_path / f"nan_ckpt_{label}"
        ckpt_dir.mkdir()
        torch.save(base_model_sd, ckpt_dir / "model.pt")
        torch.save(bad, ckpt_dir / "learner.pt")
        for extra_args, suffix in (([], "default"), (["--std", "0.2"], "fixed_std")):
            run_name = f"never_nan_{label}_{suffix}"
            with pytest.raises(RuntimeError, match="refusing non-finite optimizer tensor"):
                train.main(
                    [
                        "--resume",
                        str(ckpt_dir / "model.pt"),
                        "--run",
                        run_name,
                        "--iterations",
                        "1",
                        "--envs",
                        "1",
                        "--threads",
                        "1",
                        "--seed",
                        "0",
                        *extra_args,
                    ]
                )
            assert not (tmp_path / "logs" / "train" / run_name).exists(), (label, suffix)

    # 5. CARBON-R27-4:
    #    (a) ActorCritic.__init__ enforces exact [STD_MIN, STD_MAX] bounds (no float32-log rounding slip).
    for bad_std in (
        math.nextafter(ppo.STD_MIN, 0.0),
        9.999999e-7,
        1_000_000.4,
        math.nextafter(ppo.STD_MAX, math.inf),
    ):
        with pytest.raises(ValueError, match="initial_std"):
            ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), initial_std=bad_std)
    for ok_std in (ppo.STD_MIN, ppo.STD_MAX):
        ac_ok = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), initial_std=ok_std)
        assert ppo.is_valid_log_std(ac_ok.log_std)
        ppo.assert_finite_model(ac_ok)

    #    (b) assert_finite_learner rejects nn.Parameter (even with requires_grad=False) and requires_grad=True plain
    #        tensors in step/exp_avg/exp_avg_sq/max_exp_avg_sq, and validate_model_state_dict / assert_finite_model
    #        reject requires_grad=True on model buffers.
    param_or_rg_cases = [
        (
            "step_parameter",
            "expected plain torch.Tensor",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "step", torch.nn.Parameter(d["optimizer"]["state"][pid0]["step"].clone(), requires_grad=False)
            ),
        ),
        (
            "step_requires_grad",
            "requires_grad=True",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "step", d["optimizer"]["state"][pid0]["step"].clone().requires_grad_(True)
            ),
        ),
        (
            "exp_avg_parameter",
            "expected plain torch.Tensor",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "exp_avg", torch.nn.Parameter(d["optimizer"]["state"][pid0]["exp_avg"].clone(), requires_grad=False)
            ),
        ),
        (
            "exp_avg_requires_grad",
            "requires_grad=True",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "exp_avg", d["optimizer"]["state"][pid0]["exp_avg"].clone().requires_grad_(True)
            ),
        ),
        (
            "exp_avg_sq_parameter",
            "expected plain torch.Tensor",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "exp_avg_sq",
                torch.nn.Parameter(d["optimizer"]["state"][pid0]["exp_avg_sq"].clone(), requires_grad=False),
            ),
        ),
        (
            "exp_avg_sq_requires_grad",
            "requires_grad=True",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "exp_avg_sq", d["optimizer"]["state"][pid0]["exp_avg_sq"].clone().requires_grad_(True)
            ),
        ),
        (
            "max_exp_avg_sq_parameter",
            "expected plain torch.Tensor",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "max_exp_avg_sq",
                torch.nn.Parameter(d["optimizer"]["state"][pid0]["exp_avg_sq"].clone(), requires_grad=False),
            ),
        ),
        (
            "max_exp_avg_sq_requires_grad",
            "requires_grad=True",
            lambda d: d["optimizer"]["state"][pid0].__setitem__(
                "max_exp_avg_sq", d["optimizer"]["state"][pid0]["exp_avg_sq"].clone().requires_grad_(True)
            ),
        ),
    ]
    for label, expected_msg, mutator in param_or_rg_cases:
        bad = copy.deepcopy(base_learner)
        mutator(bad)
        with pytest.raises(RuntimeError, match=expected_msg):
            ppo.assert_finite_learner(bad, model=model)
        with pytest.raises(RuntimeError, match=expected_msg):
            learner.load_state_dict(bad)
        assert learner.learning_rate == lr_before, label

    bad_buf_sd = {k: v.clone() for k, v in base_model_sd.items()}
    bad_buf_sd["actor_norm.mean"] = bad_buf_sd["actor_norm.mean"].clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="requires_grad=True"):
        ppo.validate_model_state_dict(bad_buf_sd, model)
    bad_buf_model = ppo.ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), 0.8)
    bad_buf_model.actor_norm.var.requires_grad_(True)
    with pytest.raises(RuntimeError, match="requires_grad=True"):
        ppo.assert_finite_model(bad_buf_model)


def test_r29_kinebench_safe_dir_blank_name_close_and_reach_cache_cleanup(tmp_path, monkeypatch) -> None:
    """Fast-lane pins for NEON-R28-3, CARBON-R28-2, OPUS-R28-3, OPUS-R28-4, NEON-R28-4:
    1. `_safe_agent_dir()` strips trailing `.` / `_` exposed by the 120-char length cap (kills B4/M32/M34).
    2. `run_one()` maps blank/whitespace/control-only `agent.name` to 'unknown' without losing a scored win.
    3. `run_one()` closes its `Episode` on every path (success, agent crash, scorer crash, raising settings; kills B6).
    4. `_save_reach_cache()` closes the raw FD on `os.fchmod` OSError/BaseException and unlinks `.tmp` on BaseException."""
    import dataclasses
    import os
    from typing import NoReturn

    from kinebench import __main__ as runner
    from kinebench import tasks as kb_tasks
    from kinebench.agents import NullAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    # 1. Post-slice rstrip("._") pin (kills B4 / M32 / M34).
    assert runner._safe_agent_dir("a" * 119 + "." + "b" * 10) == "a" * 119
    assert runner._safe_agent_dir("a" * 118 + "._" + "b" * 10) == "a" * 118
    assert runner._safe_agent_dir("a" * 115 + "." * 20 + "z") == "a" * 115

    # 2 & 3. Blank-name win preservation + Episode.close() on every run_one() path (kills B6).
    closed: list[int] = []
    real_close = Episode.close

    def _counting_close(self: Episode) -> None:
        closed.append(1)
        real_close(self)

    class _BlankWinningAgent:
        def __init__(self, name: str) -> None:
            self.name = name

        def run(self, episode: Episode) -> dict:
            episode.call("finish", {"answer": str(episode.setup.truth["answer"])})
            return {"stop": "finish"}

    class _CrashingAgent:
        name = "crashing"

        def run(self, _episode: Episode) -> dict:
            raise RuntimeError("agent boom")

    class _RaisingSettingsAgent:
        name = "bad-settings"

        @property
        def settings(self) -> NoReturn:
            raise RuntimeError("settings boom")

        def run(self, _episode: Episode) -> dict:
            return {"stop": "end_turn"}

    def _crashing_score(_episode: Episode) -> NoReturn:
        raise ValueError("scorer boom")

    with monkeypatch.context() as mp:
        mp.setattr(Episode, "close", _counting_close)
        for blank_name in ("", "   ", "\n\r\t"):
            rec = runner.run_one(_BlankWinningAgent(blank_name), "count", 0)
            assert rec["error"] is None, (blank_name, rec)
            assert rec["success"] is True, (blank_name, rec)
            assert rec["agent"] == "unknown", (blank_name, rec)
        class _RaisingNameWinningAgent:
            @property
            def name(self) -> NoReturn:
                raise RuntimeError("name boom")

            def run(self, episode: Episode) -> dict:
                episode.call("finish", {"answer": str(episode.setup.truth["answer"])})
                return {"stop": "finish"}

        raising_name_rec = runner.run_one(_RaisingNameWinningAgent(), "count", 0)
        assert raising_name_rec["error"] is None and raising_name_rec["success"] is True
        assert raising_name_rec["agent"] == "unknown"
        assert runner.run_one(_CrashingAgent(), "count", 0)["error"] == "RuntimeError: agent boom"
        with pytest.raises(RuntimeError, match="settings boom"):
            runner.run_one(_RaisingSettingsAgent(), "count", 0)
        mp.setitem(runner.TASKS, "count", dataclasses.replace(TASKS["count"], score=_crashing_score))
        assert runner.run_one(NullAgent(), "count", 0)["error"] == "ValueError: scorer boom"
    assert len(closed) == 7

    # 4. _save_reach_cache FD and .tmp cleanup on OSError and BaseException (NEON-R28-4).
    cache_dir = tmp_path / "reach_cache"
    cache_dir.mkdir()
    cache_file = cache_dir / "reach.json"
    real_mkstemp = kb_tasks.tempfile.mkstemp
    opened_fds: list[int] = []

    def _tracking_mkstemp(*args, **kwargs):
        fd, name = real_mkstemp(*args, **kwargs)
        opened_fds.append(fd)
        return fd, name

    # 4a. os.fchmod raises OSError -> FD closed, .tmp unlinked, returns cleanly.
    with monkeypatch.context() as mp:
        mp.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
        mp.setattr(kb_tasks.tempfile, "mkstemp", _tracking_mkstemp)
        mp.setattr(kb_tasks.os, "fchmod", lambda _fd, _mode: (_ for _ in ()).throw(OSError("fchmod failed")))
        kb_tasks._save_reach_cache(cache_file, {"k": True})
    assert len(opened_fds) == 1
    with pytest.raises(OSError):
        os.fstat(opened_fds[-1])
    assert list(cache_dir.iterdir()) == []

    # 4b. os.fchmod raises KeyboardInterrupt -> FD closed, .tmp unlinked, KI propagates.
    with monkeypatch.context() as mp:
        mp.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
        mp.setattr(kb_tasks.tempfile, "mkstemp", _tracking_mkstemp)
        mp.setattr(kb_tasks.os, "fchmod", lambda _fd, _mode: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c fchmod")))
        with pytest.raises(KeyboardInterrupt, match="ctrl-c fchmod"):
            kb_tasks._save_reach_cache(cache_file, {"k": True})
    assert len(opened_fds) == 2
    with pytest.raises(OSError):
        os.fstat(opened_fds[-1])
    assert list(cache_dir.iterdir()) == []

    # 4c. os.fdopen raises OSError -> FD closed, .tmp unlinked.
    with monkeypatch.context() as mp:
        mp.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
        mp.setattr(kb_tasks.tempfile, "mkstemp", _tracking_mkstemp)
        mp.setattr(kb_tasks.os, "fdopen", lambda *_a, **_k: (_ for _ in ()).throw(OSError("fdopen failed")))
        kb_tasks._save_reach_cache(cache_file, {"k": True})
    assert len(opened_fds) == 3
    with pytest.raises(OSError):
        os.fstat(opened_fds[-1])
    assert list(cache_dir.iterdir()) == []

    # 4d. json.dump raises KeyboardInterrupt -> .tmp unlinked, KI propagates.
    with monkeypatch.context() as mp:
        mp.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
        mp.setattr(kb_tasks.json, "dump", lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c dump")))
        with pytest.raises(KeyboardInterrupt, match="ctrl-c dump"):
            kb_tasks._save_reach_cache(cache_file, {"k": True})
    assert list(cache_dir.iterdir()) == []

    # 4e. os.replace raises KeyboardInterrupt -> .tmp unlinked, KI propagates.
    with monkeypatch.context() as mp:
        mp.setenv("TK1_REACH_CACHE_DIR", str(cache_dir))
        mp.setattr(kb_tasks.os, "replace", lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c replace")))
        with pytest.raises(KeyboardInterrupt, match="ctrl-c replace"):
            kb_tasks._save_reach_cache(cache_file, {"k": True})
    assert list(cache_dir.iterdir()) == []


def test_r29_episode_and_sim_robot_close_isolate_teardown_errors(monkeypatch) -> None:
    """NEON-R28-5 + Opus Episode.__post_init__ note:
    1. Episode.close() always closes SimRobot (and stops RenderThread) even when daemon.stop() raises Exception
       or BaseException, prioritizing non-Exception BaseException.
    2. SimRobot.close() isolates Exception/BaseException across every bus.close() and always sets _closed and stops
       RenderThread.
    3. Episode.__post_init__() rolls back Daemon and SimRobot if initialization raises after SimRobot creation."""
    from kinebench import episode as kb_episode
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS
    from sim.world import SimRobot
    from spec.robot import STAND

    # 1a. Episode.close() with daemon.stop() raising KeyboardInterrupt still stops real RenderThread.
    ep = Episode(TASKS["count"], seed=0)
    ep.sim.render("eye_left", width=64, height=48)
    render_thread = ep.sim._render_thread
    assert render_thread is not None and render_thread._thread.is_alive()
    real_stop = ep.daemon.stop

    def _ki_stop() -> None:
        real_stop()
        raise KeyboardInterrupt("ctrl-c in daemon.stop")

    ep.daemon.stop = _ki_stop  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in daemon.stop"):
        ep.close()
    assert ep.sim._closed is True
    assert ep.sim._render_thread is None
    assert not render_thread._thread.is_alive()

    # 1b. Episode.close() with daemon.stop() raising RuntimeError and sim.close() raising KeyboardInterrupt
    #     runs both and re-raises KeyboardInterrupt; reversed order preserves KeyboardInterrupt.
    ep2 = Episode(TASKS["count"], seed=0)
    sim_closed: list[str] = []
    real_sim_close = ep2.sim.close
    real_stop2 = ep2.daemon.stop

    def _err_stop() -> None:
        real_stop2()
        raise RuntimeError("daemon stop error")

    def _ki_sim_close() -> None:
        sim_closed.append("closed")
        real_sim_close()
        raise KeyboardInterrupt("ctrl-c in sim.close")

    ep2.daemon.stop = _err_stop  # type: ignore[method-assign]
    ep2.sim.close = _ki_sim_close  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="ctrl-c in sim.close"):
        ep2.close()
    assert sim_closed == ["closed"] and ep2.sim._closed is True

    ep3 = Episode(TASKS["count"], seed=0)
    real_sim_close3 = ep3.sim.close
    real_stop3 = ep3.daemon.stop
    ep3.daemon.stop = lambda: (real_stop3(), (_ for _ in ()).throw(KeyboardInterrupt("daemon ki")))  # type: ignore[method-assign]
    ep3.sim.close = lambda: (real_sim_close3(), (_ for _ in ()).throw(RuntimeError("sim err")))  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="daemon ki"):
        ep3.close()
    assert ep3.sim._closed is True

    # 2a. SimRobot.close() with first bus raising KeyboardInterrupt closes remaining buses and stops real RenderThread.
    sim = SimRobot(body=STAND)
    sim.render("eye_left", width=64, height=48)
    rt = sim._render_thread
    assert rt is not None and rt._thread.is_alive()
    bus_closed: list[int] = []
    bus_ids = list(sim.buses)
    assert len(bus_ids) >= 2
    for idx, bid in enumerate(bus_ids):
        orig_bus_close = sim.buses[bid].close

        def _make_bus_close(b_idx=idx, b_id=bid, orig=orig_bus_close):
            def _close() -> None:
                bus_closed.append(b_id)
                orig()
                if b_idx == 0:
                    raise KeyboardInterrupt("ctrl-c in bus 0")

            return _close

        sim.buses[bid].close = _make_bus_close()  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt, match="ctrl-c in bus 0"):
        sim.close()
    assert bus_closed == bus_ids
    assert sim._closed is True
    assert sim._render_thread is None
    assert not rt._thread.is_alive()

    # 2b. SimRobot.close() with bus raising RuntimeError and thread.stop() raising KeyboardInterrupt runs all and raises KI.
    sim2 = SimRobot(body=STAND)
    sim2.render("eye_left", width=64, height=48)
    rt2 = sim2._render_thread
    assert rt2 is not None
    orig_rt2_stop = rt2.stop
    first_bid = next(iter(sim2.buses))
    orig_first_close = sim2.buses[first_bid].close
    sim2.buses[first_bid].close = lambda: (orig_first_close(), (_ for _ in ()).throw(RuntimeError("bus err")))  # type: ignore[method-assign]
    rt2.stop = lambda: (orig_rt2_stop(), (_ for _ in ()).throw(KeyboardInterrupt("render ki")))  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="render ki"):
        sim2.close()
    assert sim2._closed is True and not rt2._thread.is_alive()

    # 3. Episode.__post_init__() closes SimRobot and stops Daemon on both Exception and BaseException (pins M-KB-1).
    created_sims: list[SimRobot] = []
    daemon_stopped: list[int] = []
    real_sim_cls = kb_episode.SimRobot
    real_daemon_stop = kb_episode.Daemon.stop

    def _tracking_sim(*args, **kwargs):
        s = real_sim_cls(*args, **kwargs)
        created_sims.append(s)
        return s

    def _tracking_daemon_stop(self) -> None:
        daemon_stopped.append(1)
        real_daemon_stop(self)

    with monkeypatch.context() as mp:
        mp.setattr(kb_episode, "SimRobot", _tracking_sim)
        mp.setattr(
            kb_episode.Daemon,
            "start",
            lambda self, **_k: (_ for _ in ()).throw(RuntimeError("daemon start failed")),
        )
        with pytest.raises(RuntimeError, match="daemon start failed"):
            Episode(TASKS["count"], seed=0)
    assert len(created_sims) == 1 and created_sims[0]._closed is True

    # 3b. KeyboardInterrupt in Daemon.start rolls back SimRobot (kills M-KB-1: BaseException -> Exception).
    with monkeypatch.context() as mp:
        mp.setattr(kb_episode, "SimRobot", _tracking_sim)
        mp.setattr(
            kb_episode.Daemon,
            "start",
            lambda self, **_k: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c in daemon.start")),
        )
        with pytest.raises(KeyboardInterrupt, match="ctrl-c in daemon.start"):
            Episode(TASKS["count"], seed=0)
    assert len(created_sims) == 2 and created_sims[1]._closed is True

    # 3c. KeyboardInterrupt AFTER Daemon.start succeeds calls daemon.stop() AND closes SimRobot.
    with monkeypatch.context() as mp:
        mp.setattr(kb_episode, "SimRobot", _tracking_sim)
        mp.setattr(kb_episode.Daemon, "stop", _tracking_daemon_stop)
        mp.setattr(
            kb_episode,
            "Robot",
            lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c after daemon.start")),
        )
        with pytest.raises(KeyboardInterrupt, match="ctrl-c after daemon.start"):
            Episode(TASKS["count"], seed=0)
    assert len(created_sims) == 3 and created_sims[2]._closed is True and len(daemon_stopped) == 1


def test_r30_ios_lines_utf16_bom_and_blink_open_margin_guards(tmp_path) -> None:
    """NEON-R29-8 fast executable Swift guard pins (kills M-IOS-1 and M-IOS-4 even under `-m 'not slow'`):
    1. Lines.withinJSONDepth rejects 0x00, 0xFE, 0xFF individually and UTF-16LE/BE U+2200 quote-flipping
       nested payloads while accepting valid UTF-8 JSON.
    2. Blink.isShut applies openMargin (0.005 s) so early TimelineView wakeups before 0.125 s read as open."""
    import shutil
    import subprocess

    if shutil.which("xcrun") is None:
        pytest.skip("needs Xcode's swiftc")

    ios = sim_model.REPO / "ios" / "TK1Face"
    main = tmp_path / "main.swift"
    main.write_text(
        """import Foundation
import SwiftUI

func expect(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \\(msg)\\n", stderr)
        exit(1)
    }
}

// M-IOS-1: NUL (0x00) and illegal UTF-8 / UTF-16 BOM bytes (0xFE, 0xFF) must all be rejected.
expect(Lines.withinJSONDepth(Data(#"{"op":"status","id":1}"#.utf8)), "valid UTF-8 accepted")
expect(!Lines.withinJSONDepth(Data([0x7B, 0x00, 0x7D])), "0x00 rejected")
expect(!Lines.withinJSONDepth(Data([0xFE, 0x7B, 0x7D])), "0xFE rejected")
expect(!Lines.withinJSONDepth(Data([0xFF, 0x7B, 0x7D])), "0xFF rejected")

let nested = #"{"\\u{2200}":"# + String(repeating: "[", count: 20) + "0" + String(repeating: "]", count: 20) + #","\\u{2200}":1}"#
let utf16le = nested.data(using: .utf16LittleEndian)!
let utf16be = nested.data(using: .utf16BigEndian)!
let flatUtf16le = #"{"op":"status","id":1}"#.data(using: .utf16LittleEndian)!
expect(!Lines.withinJSONDepth(utf16le), "UTF-16LE U+2200 quote-flipping depth bypass rejected")
expect(!Lines.withinJSONDepth(utf16be), "UTF-16BE U+2200 quote-flipping depth bypass rejected")
expect(!Lines.withinJSONDepth(flatUtf16le), "flat UTF-16LE rejected")
expect(Lines.parseRequest(flatUtf16le) == nil, "parseRequest rejects flat UTF-16LE")

// M-IOS-4: Blink.isShut must apply openMargin (0.005 s) for early TimelineView wakeups before 0.125 s.
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: 1000.0)) == true, "shut at 0.0")
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: 1000.119)) == true, "shut at 0.119")
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: 1000.120)) == false, "open at 0.120 margin edge")
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: 1000.124)) == false, "open at 0.124 early wakeup")
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: -3.876)) == false, "open at negative date early wakeup")
expect(Blink.isShut(at: Date(timeIntervalSinceReferenceDate: 1_073_741_824.124)) == false, "open at far-future early wakeup")
print("OK")
"""
    )
    program = tmp_path / "r30_ios_guards"
    built = subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-swift-version",
            "5",
            "-strict-concurrency=complete",
            "-warnings-as-errors",
            "-o",
            str(program),
            str(ios / "Lines.swift"),
            str(ios / "Blink.swift"),
            str(main),
        ],
        capture_output=True,
        timeout=300,
    )
    assert built.returncode == 0, built.stderr.decode()[-2000:]
    ran = subprocess.run([str(program)], capture_output=True, timeout=60)
    assert ran.returncode == 0 and ran.stdout.decode().strip() == "OK", ran.stderr.decode()[-2000:]


def test_r30_chat_completions_agent_nullable_usage_tokens() -> None:
    """NEON-R29-I2 fast-lane pin: ChatCompletionsAgent.run handles None prompt_tokens/completion_tokens."""
    from types import SimpleNamespace

    from kinebench.agents import ChatCompletionsAgent
    from kinebench.episode import Episode
    from kinebench.tasks import TASKS

    for prompt_tok, comp_tok, exp_in, exp_out in ((None, None, 0, 0), (15, None, 15, 0), (None, 9, 0, 9)):
        message = SimpleNamespace(
            content="done",
            tool_calls=None,
            model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"},
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=prompt_tok, completion_tokens=comp_tok),
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda _r=response, **_k: _r))
        )
        agent = ChatCompletionsAgent("test-model", "openai", client=fake_client)
        episode = Episode(TASKS["count"], seed=0)
        try:
            usage = agent.run(episode)
        finally:
            episode.close()
        assert usage["input_tokens"] == exp_in and usage["output_tokens"] == exp_out


