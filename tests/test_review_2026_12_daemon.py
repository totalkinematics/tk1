"""The daemon, supervisor and control loop fixes from the 2026-12-01 review (TKS-5, TKC-1, TKS-6, TKS-1, TKC-4, TKC-6,
TKC-8, TKC-10)."""

from __future__ import annotations

import inspect
import io
import math
import os
import time
from pathlib import Path

import pytest

from lowlevel import client
from lowlevel import daemon as daemon_module
from lowlevel.client import DirectLink
from lowlevel.control import Behaviour
from lowlevel.daemon import WALK_NOT_ARMED, Daemon, Server
from lowlevel.safety import LIMITS, Mode, arm_lag_limit
from sim.world import SimRobot
from spec.robot import LEGS

REPO = Path(__file__).resolve().parent.parent
HOIST = "walking on legs needs an operator to arm it at the robot, with the robot in the hoist"
"""The start of the refusal: the MCP server's tool text and the skills read it."""


def _legs(walk_arming: bool, arming: Path | None = None) -> Daemon:
    """A legs daemon whose arming file is `arming`, owned by this test's own uid in place of root."""
    daemon = Daemon(
        SimRobot(body=LEGS), policy=None, walk_arming=walk_arming, arming_file=arming or Path("/nonexistent"),
        arming_owner=os.getuid(),
    )  # fmt: skip
    daemon.start(threaded=False)
    daemon.step(2)
    return daemon


def _arm(path: Path, seconds: float, mode: int = 0o644) -> None:
    """Write an arming that runs out `seconds` from now, as `sudo tee` would."""
    path.unlink(missing_ok=True)
    path.write_text(f"{time.time() + seconds!r}\n")
    path.chmod(mode)
    now = time.time()
    os.utime(path, (now, now))  # the kernel's file clock can trail time.time() by a tick


def test_walking_on_the_robots_legs_needs_a_live_operator_arming(tmp_path) -> None:  # TKS-5, CRC-1
    assert WALK_NOT_ARMED.startswith(HOIST)
    arming = tmp_path / "walk-armed"
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_armed_until"] is None
        _arm(arming, 60.0 * LIMITS.walk_arm_minutes)
        armed = daemon.call("status", {})
        assert armed["walk_armed_until"] == pytest.approx(time.time() + 60.0 * LIMITS.walk_arm_minutes, abs=5.0)
        assert armed["walk_not_armed"] is None
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED, "armed, the walk goes on to the loop's own rules"
        _arm(arming, 0.2)
        assert daemon.call("status", {})["walk_armed_until"] is not None
        time.sleep(0.3)
        daemon.loop.behaviour = Behaviour.WALK  # a walk under way when the arming runs out stops taking velocities
        assert daemon.call("set_velocity", {"turn": 0.3})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_not_armed"] == "the arming has run out"
        daemon.loop.behaviour = Behaviour.STAND
        _arm(arming, 300.0)
        assert daemon.call("status", {})["walk_armed_until"] is not None
        assert daemon.call("disarm_walk", {}) == {"ok": True, "reason": ""}
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED, "a disarm voids the arming already written"
        _arm(arming, 300.0)
        assert daemon.call("status", {})["walk_armed_until"] is not None, "a new arming after it counts"
    finally:
        daemon.stop()


def test_no_rpc_arms_walking_and_only_a_file_only_root_writes_does(tmp_path) -> None:  # CRC-1
    for words in ("lowlevel.client", "arm-walk", "--minutes", "sudo"):
        assert words not in WALK_NOT_ARMED, "a model reads the refusal: it names no command"
    assert daemon_module.WALK_ARMING == Path("/run/tk1-walk-armed")
    assert inspect.signature(Daemon).parameters["arming_owner"].default == 0, "root, on the robot"
    arming = tmp_path / "walk-armed"
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        with pytest.raises(ValueError, match="unknown method 'arm_walk'"):
            daemon.call("arm_walk", {"minutes": 30})
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED, "the RPC alone allows no walk"

        def refused(why: str) -> None:
            status = daemon.call("status", {})
            assert status["walk_armed_until"] is None and why in status["walk_not_armed"], status["walk_not_armed"]
            assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED

        _arm(arming, 300.0, mode=0o664)
        refused("only uid")  # group-writable
        _arm(arming, 300.0, mode=0o646)
        refused("only uid")  # writable by others
        _arm(arming, 60.0 * LIMITS.walk_arm_max_minutes + 60.0)
        refused("more than 60 minutes")
        _arm(arming, -1.0)
        refused("run out")
        arming.write_text("nan\n")
        os.utime(arming, (time.time(), time.time()))
        refused("run out")
        real = tmp_path / "real"
        _arm(real, 300.0)
        arming.unlink()
        arming.symlink_to(real)
        refused(str(arming))  # not followed: O_NOFOLLOW
        arming.unlink()
        _arm(arming, 300.0)
        assert daemon.call("status", {})["walk_armed_until"] is not None, "a good file arms"
        daemon.arming_owner = os.getuid() + 1
        refused("only uid")  # owned by anyone but the owner the daemon was given: root on the robot
    finally:
        daemon.stop()
    _arm(arming, 300.0)
    restarted = _legs(walk_arming=True, arming=arming)
    try:
        assert restarted.call("walk", {})["reason"] == WALK_NOT_ARMED, "a daemon started after the arming is disarmed"
    finally:
        restarted.stop()


def test_the_simulator_walks_without_an_arming_and_any_other_hardware_is_gated() -> None:  # TKS-5, CRC-6
    daemon = _legs(walk_arming=False)
    try:
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED
    finally:
        daemon.stop()
    sim = SimRobot(body=LEGS)

    class Other:  # any hardware but the simulator: the robot's, or one a script builds
        def __getattr__(self, name: str):
            return getattr(sim, name)

    assert Daemon(sim, policy=None).walk_arming is False, "the simulator opts out"
    assert Daemon(Other(), policy=None).walk_arming is True, "left out, the gate is on"
    assert "walk_arming" not in inspect.getsource(daemon_module.main), "main leaves it to the hardware"


def test_a_trip_or_a_stop_voids_an_arming_made_before_it(tmp_path) -> None:  # CRC-6
    arming = tmp_path / "walk-armed"
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        assert daemon.call("stand", {})["ok"]
        daemon.step(2)
        for trip in (lambda: daemon.call("stop", {}), lambda: daemon.loop.robot.supervisor.trip("tilted over 45")):
            _arm(arming, 300.0)
            assert daemon.call("status", {})["walk_armed_until"] is not None
            trip()
            daemon.step(1)
            assert daemon.call("stand", {})["ok"]
            daemon.step(2)
            status = daemon.call("status", {})
            assert status["walk_armed_until"] is None and "the last trip" in status["walk_not_armed"]
            assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
        _arm(arming, 300.0)
        assert daemon.call("status", {})["walk_armed_until"] is not None, "armed again after the stand"
    finally:
        daemon.stop()


def test_the_operator_arms_from_the_client_and_no_model_can(tmp_path, monkeypatch) -> None:  # TKS-5, CRC-1
    assert client.build_parser().parse_args(["arm-walk"]).minutes == LIMITS.walk_arm_minutes
    arming = tmp_path / "walk-armed"
    written: list[Path] = []

    def sudo_write(path: Path, text: str) -> bool:
        written.append(path)
        arming.write_text(text)
        return True

    monkeypatch.setattr(client, "_sudo_write", sudo_write)
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        out = io.StringIO()
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "30"])
        time.sleep(0.01)  # the kernel's file clock can trail time.time() by a tick
        assert client._run(DirectLink(daemon), args, out) == 0 and "armed for 30 min" in out.getvalue()
        assert written == [daemon_module.WALK_ARMING] and daemon.call("status", {})["walk_armed_until"] is not None
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "600"])
        assert client._run(DirectLink(daemon), args, io.StringIO()) == 1 and len(written) == 1
        out = io.StringIO()
        assert client._run(DirectLink(daemon), client.build_parser().parse_args(["arm-walk", "--minutes", "0"]), out) == 0
        assert "disarmed" in out.getvalue() and daemon.call("status", {})["walk_armed_until"] is None
        monkeypatch.setattr(client, "_sudo_write", lambda path, text: False)  # no password: nothing is written
        out = io.StringIO()
        assert client._run(DirectLink(daemon), client.build_parser().parse_args(["arm-walk"]), out) == 1
        assert "sudo" in out.getvalue()
    finally:
        daemon.stop()
    for path in (REPO / "mcp_server").glob("*.py"):
        assert "arm_walk" not in path.read_text(), f"{path.name} must not let a model arm walking"
    server = Server(None, port=0)
    try:
        assert server.server_address[0] == daemon_module.HOST == "127.0.0.1", "the RPC answers on localhost only"
    finally:
        server.server_close()


def _arm_lagging(supervisor, start: float, seconds: float, lag: float, velocity: float = 0.0, name="left_shoulder_pitch"):
    from dataclasses import replace

    from lowlevel.robot import JointCommand
    from spec.robot import JOINT_BY_NAME
    from tests.test_safety import healthy, hold, run

    joint = JOINT_BY_NAME[name]
    now = start
    while now < start + seconds and supervisor.mode == Mode.RUNNING:
        commands = hold()
        commands[name] = JointCommand(joint.default + lag, joint.kp, joint.kd)
        states = healthy(now)
        states[name] = replace(states[name], velocity=velocity)
        run(supervisor, now, commands=commands, command_time=now, states=states)
        now += 0.004
    return now - start


def test_an_arm_joint_held_back_from_its_command_trips_after_half_a_second() -> None:  # TKC-1
    from spec.robot import JOINT_BY_NAME
    from tests.test_safety import running

    share = arm_lag_limit(JOINT_BY_NAME["left_shoulder_pitch"])
    assert share == pytest.approx(0.15)
    supervisor = running()
    assert _arm_lagging(supervisor, 1.0, 0.6, lag=0.3) == pytest.approx(LIMITS.arm_stall_seconds, abs=0.01)
    assert supervisor.mode == Mode.DAMPING and "blocked" in supervisor.reason
    for kept_running in (
        dict(lag=share * 0.9),  # trailing inside the share, as tracking at ARM_SPEED does
        dict(lag=0.3, velocity=1.0),  # far behind but on its way
        dict(lag=0.5, name="left_knee"),  # the legs keep the rules the policy was trained with
    ):
        supervisor = running()
        _arm_lagging(supervisor, 1.0, 2.0, **kept_running)
        assert supervisor.mode == Mode.RUNNING, (kept_running, supervisor.reason)


def test_an_arm_joint_faster_than_three_times_arm_speed_trips() -> None:  # TKC-1
    from lowlevel.control import ARM_SPEED
    from tests.test_safety import running

    assert LIMITS.arm_speed_trip == pytest.approx(3 * ARM_SPEED)
    supervisor = running()
    _arm_lagging(supervisor, 1.0, 0.01, lag=0.0, velocity=LIMITS.arm_speed_trip + 0.1)
    assert supervisor.mode == Mode.DAMPING and "rad/s" in supervisor.reason
    supervisor = running()
    _arm_lagging(supervisor, 1.0, 0.01, lag=0.0, velocity=LIMITS.arm_speed_trip + 0.1, name="left_knee")
    assert supervisor.mode == Mode.RUNNING


def test_a_blocked_arm_on_the_simulated_robot_trips_and_its_target_waits_for_it() -> None:  # TKC-1
    from lowlevel.control import ARM_SPEED, ControlLoop
    from spec.robot import JOINT_BY_NAME, STAND

    sim = SimRobot(body=STAND)
    loop = ControlLoop(sim, balancing=False)
    loop.start()
    assert loop.stand() is None
    loop.run(0.2)
    name = "left_shoulder_pitch"
    joint = sim.model.joint(name)
    dof, adr = joint.dofadr[0], joint.qposadr[0]
    block = float(sim.data.qpos[adr])
    loop.targets.arms[name] = JOINT_BY_NAME[name].default - 0.8
    seconds = 0.0
    while loop.robot.supervisor.mode == Mode.RUNNING and seconds < 3.0:
        # a foam block: a stiff spring holds the joint where the move began
        sim.data.qfrc_applied[dof] = -300.0 * (sim.data.qpos[adr] - block) - 5.0 * sim.data.qvel[dof]
        lag = abs(loop._arm_now[name] - loop.robot.states[name].position)
        assert lag <= arm_lag_limit(JOINT_BY_NAME[name]) + 2 * ARM_SPEED * loop.dt, "the target ran on past the block"
        loop.tick()
        seconds += loop.dt
    assert "blocked" in loop.robot.supervisor.reason and seconds < 1.0, (seconds, loop.robot.supervisor.reason)


def test_the_position_term_and_the_feed_forward_together_stay_inside_the_torque_limit() -> None:  # TKC-6
    from lowlevel.robot import JointCommand, JointState
    from lowlevel.safety import Supervisor
    from spec.robot import JOINT_BY_NAME

    supervisor = Supervisor()
    for name in ("left_shoulder_pitch", "left_elbow", "left_knee"):
        joint = JOINT_BY_NAME[name]
        q = (joint.lower + joint.upper) / 2
        state = JointState(q, 0.0, 0.0, 30.0, True, (), 1.0)
        for ahead, torque in ((1.0, 99.0), (-1.0, -99.0), (1.0, -99.0), (0.01, 0.5 * joint.torque_limit)):
            sent = supervisor._clamp(joint, JointCommand(q + ahead, joint.kp, joint.kd, 0.0, torque), state)
            total = sent.kp * (sent.position - q) + sent.torque
            assert abs(total) <= joint.torque_limit + 1e-9, (name, ahead, torque, total)
        small = supervisor._clamp(joint, JointCommand(q + 0.01, joint.kp, joint.kd, 0.0, 1.0), state)
        assert small.position == pytest.approx(q + 0.01), "a command inside the limit is not touched"


def test_a_trim_measured_with_the_torso_level_makes_the_imu_read_level(tmp_path) -> None:  # TKS-6
    from lowlevel.hardware import ImuSample
    from lowlevel.imu import level_trim, rotate, trimmed
    from lowlevel.real import ConfigError, RealConfig

    mount = (0.0, 1.0, 0.0, 0.0)  # face down in its carrier, as config/robot.yaml has it
    seated = trimmed(mount, (2.0, -1.5))  # the board sits 2 degrees nose down and 1.5 rolled in its carrier
    level = seated  # world-from-sensor with the base level is the board's true base-from-sensor
    untrimmed = ImuSample(0.0, rotate(level, mount), (0.0, 0.0, 0.0)).gravity
    assert untrimmed[0] == pytest.approx(math.sin(math.radians(2.0)))
    assert level_trim(untrimmed) == pytest.approx((2.0, -1.5))
    path = tmp_path / "robot.yaml"
    path.write_text("imu_mount: [0.0, 1.0, 0.0, 0.0]\nimu_trim: [2.0, -1.5]\n")
    config = RealConfig.load(path)
    assert config.imu_trim == (2.0, -1.5)
    assert ImuSample(0.0, rotate(level, config.imu_mount), (0.0, 0.0, 0.0)).gravity == pytest.approx((0.0, 0.0, -1.0))
    part = trimmed(mount, (1.0, 0.0))  # measured again with a trim already in: the full trim comes back
    assert level_trim(ImuSample(0.0, rotate(level, part), (0, 0, 0)).gravity, (1.0, 0.0)) == pytest.approx((2.0, -1.5))
    for bad in ("[30.0, 0.0]", "[2.1, 0.0]", "[0.0, -2.1]", "[1.0]", "[.nan, 0.0]"):
        path.write_text(f"imu_trim: {bad}\n")
        with pytest.raises(ConfigError, match="imu_trim"):
            RealConfig.load(path)
    assert LIMITS.imu_trim_max == 2.0, "4 degrees fells a stand from rest; 2 and 3 stand (CRC-5)"
    path.write_text("imu_trim: [3.0, 0.0]\n")
    with pytest.raises(ConfigError, match="Reseat it"):
        RealConfig.load(path)
    shipped = RealConfig.load(REPO / "config" / "robot.yaml")
    assert shipped.imu_trim == (0.0, 0.0) and shipped.imu_mount == pytest.approx(mount)


def test_level_imu_prints_the_trim_to_paste_and_status_shows_the_trim() -> None:  # TKS-6
    class Level:
        def call(self, method: str, **params):
            return {"gravity": [math.sin(math.radians(1.0)), 0.0, -math.cos(math.radians(1.0))], "imu_trim": [0.5, 0.0]}

        def pause(self, seconds: float) -> None:
            pass

    out = io.StringIO()
    args = client.build_parser().parse_args(["level-imu", "--seconds", "0.05"])
    assert client._run(Level(), args, out) == 1, "1 degree off level fails"
    assert "imu_trim: [1.50, 0.00]" in out.getvalue()

    class Tipped(Level):
        def call(self, method: str, **params):
            return {"gravity": [math.sin(math.radians(2.5)), 0.0, -math.cos(math.radians(2.5))], "imu_trim": [0.0, 0.0]}

    out = io.StringIO()
    assert client._run(Tipped(), args, out) == 1
    assert "reseat the board" in out.getvalue() and "imu_trim:" not in out.getvalue(), "no line the daemon would refuse"
    sim = SimRobot(body=LEGS)
    sim.imu_trim = [1.5, 0.0]
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    try:
        daemon.step(2)
        assert daemon.call("status", {})["imu_trim"] == [1.5, 0.0]
    finally:
        daemon.stop()


@pytest.mark.slow
@pytest.mark.parametrize("error", [3.0, -3.0])
def test_the_legs_stand_from_rest_with_three_degrees_of_imu_pitch_error_either_way(error: float) -> None:  # TKS-6
    from lowlevel.control import ControlLoop
    from lowlevel.hardware import ImuSample
    from lowlevel.imu import rotate

    sim = SimRobot(body=LEGS)
    true_imu, worst = sim.read_imu, [0.0]
    half = math.radians(error) / 2.0
    board = (math.cos(half), 0.0, -math.sin(half), 0.0)  # the board reads `error` degrees nose down

    def read() -> ImuSample | None:
        sample = true_imu()
        if sample is None:
            return None
        worst[0] = max(worst[0], math.degrees(math.acos(max(-1.0, min(1.0, -sample.gravity[2])))))
        return ImuSample(sample.time, rotate(sample.quaternion, board), sample.gyro)

    sim.read_imu = read
    loop = ControlLoop(sim)
    loop.start()
    assert loop.stand() is None, loop.robot.supervisor.reason
    loop.run(6.0)
    assert loop.robot.supervisor.mode == Mode.RUNNING, loop.robot.supervisor.reason
    assert worst[0] < 8.0, f"leaned {worst[0]:.1f} degrees"


def _standing_on_the_stand() -> Daemon:
    from spec.robot import STAND

    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.step(2)
    assert daemon.call("stand", {})["ok"]
    return daemon


def test_the_daemon_forgets_an_object_that_slipped_out_of_a_held_hand() -> None:  # TKS-1
    from lowlevel.control import DROP_SECONDS, GRIP_REACHED
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, grip_holds

    assert grip_holds(1.0 + GRIP_REACHED, 1.0) and not grip_holds(1.0 + 0.9 * GRIP_REACHED, 1.0), "one line for both"
    daemon = _standing_on_the_stand()
    try:
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})
        daemon.step(250)
        sim = daemon.hardware
        jaw = sim.model.joint("left_gripper").dofadr[0]
        sim.data.qfrc_applied[jaw] = 20.0  # an object holds the jaws open
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        assert daemon.call("set_held", {"side": "left", "width": 0.05})["ok"]  # as pick: once the jaws close (M11)
        daemon.call("set_payload", {"side": "left", "kg": 0.3})
        daemon.step(round(4 * DROP_SECONDS * 250))
        assert daemon.call("status", {})["dropped"] == [], "a jaw held off its target holds something"
        assert sim.servo_angles()["left_gripper"] > GRIP_CLOSED + GRIP_REACHED
        sim.data.qfrc_applied[jaw] = 0.0  # it slips out: the jaws close on nothing
        daemon.step(500)
        status = daemon.call("status", {})
        assert status["dropped"] == ["left"] and "left" not in status["held"] and "left" not in status["payload"]
        # the object back between the jaws: they stand off their closing target again, and only then is the hand held
        # (a jaw at or past its target holds nothing, Neon re-check 2026-12-02, tk1-control-4 R4-2)
        sim.data.qfrc_applied[jaw] = 20.0
        daemon.step(250)
        assert daemon.call("set_held", {"side": "left", "width": 0.05})["held"] == {"left": 0.05}
        assert daemon.call("status", {})["dropped"] == [], "held set again for the side clears it"
        daemon.step(500)
        assert daemon.call("status", {})["dropped"] == [] and daemon.call("status", {})["held"] == {"left": 0.05}
    finally:
        daemon.stop()


def test_a_stop_leaves_a_holding_grippers_squeeze_and_freezes_the_rest() -> None:  # TKC-8
    from skills.robot import GRIP_OPEN

    daemon = _standing_on_the_stand()
    sim = daemon.hardware
    try:
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN}})
        daemon.step(250)
        squeeze = GRIP_OPEN - 0.1
        daemon.call("set_servos", {"angles": {"left_gripper": squeeze, "neck_pan": 0.4}})
        assert daemon.call("set_held", {"side": "left", "width": 0.05})["ok"]  # the jaws closing on it (M11)
        daemon.step(2)
        sent: list[tuple[str, float]] = []
        sim.set_servo = lambda name, angle: sent.append((name, angle))
        daemon.call("stop", {})
        assert daemon.loop.targets.servos["left_gripper"] == pytest.approx(squeeze), "the held object keeps its squeeze"
        assert "left_gripper" not in {name for name, _ in sent}, "no goal at the jaw's own angle"
        assert {name for name, _ in sent} == {"neck_pan", "neck_tilt", "right_gripper"}
    finally:
        daemon.stop()


def test_lower_stand_with_motor_power_on_refuses_to_start_if_legs_answer() -> None:  # TKC-10
    from lowlevel.real import choose_body
    from spec.robot import ARM_JOINTS, STAND
    from tests.test_modules import _buses, _no_wait

    legs = _buses(LEGS.joints)
    with pytest.raises(RuntimeError, match="lower: stand, but the legs answer \\(LL1, RL1\\)"):
        choose_body(legs, "stand", True, _no_wait)
    assert [len(legs[bus].sent) for bus in (1, 2, 3, 4)] == [2, 2, 0, 0], (
        "one leg + one wheel probe per leg bus (tk1-ctrl-15), none elsewhere"
    )
    assert choose_body(_buses(ARM_JOINTS), "stand", True, _no_wait) == STAND
    quiet = _buses(LEGS.joints)
    for bus in quiet.values():
        bus.fail_sends = True  # nothing acknowledges: the frames are refused
    assert choose_body(quiet, "stand", True, _no_wait) == STAND
    off = _buses(LEGS.joints)
    assert choose_body(off, "stand", False, _no_wait) == STAND and not any(bus.sent for bus in off.values())


def test_slow_loris_chunked_rpc_line_times_out_on_total_line_deadline() -> None:
    """NEON-R1-8: _Handler._next_line() must enforce a single monotonic deadline per line rather than resetting
    line_timeout on every byte chunk."""
    import socket
    import threading

    from lowlevel.daemon import _Handler

    server_sock, client_sock = socket.socketpair()
    handler = object.__new__(_Handler)
    handler.connection = server_sock
    handler.max_line = 4096
    handler.line_timeout = 0.2

    def drip() -> None:
        try:
            for ch in (b"h", b"e", b"l", b"l", b"o", b"\n"):
                client_sock.sendall(ch)
                time.sleep(0.10)
        except OSError:
            pass

    sender = threading.Thread(target=drip, daemon=True)
    sender.start()
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            handler._next_line(bytearray())
        elapsed = time.monotonic() - t0
        assert elapsed < 0.45, f"line timeout took {elapsed:.2f}s for 0.2s limit"
    finally:
        server_sock.close()
        client_sock.close()
        sender.join(timeout=2.0)
