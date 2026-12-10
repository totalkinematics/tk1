"""`python -m skills.check`: the commands behind C7's 1 cm line, C7a's open-hand reach and C9's phone displacement
(Fable R4 R4-SN-6), against the simulated robot and against fakes of what can go wrong on the real one."""

from __future__ import annotations

import io
import math
import re
import shlex
import socketserver
import threading

import numpy as np
import pytest

from lowlevel import client
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon, Server
from mcp_server import server
from sim.model import Prop
from sim.world import SimRobot
from skills import check, kinematics
from skills.phone import Phone, SimPhone
from skills.robot import APPROACH, GRIP_OPEN, Robot
from skills.vision import LinkCameras
from spec.robot import DIMENSIONS, STAND, WHEELS
from tests.test_phone import FakeApp
from tests.test_review_r4_order2 import BUILD, _flat, _rows, _section

TABLE_TOP = 0.55


@pytest.fixture
def at_table():
    """The top half on its stand at a table, standing, with its cameras and phone."""
    table = Prop("table", "box", (0.2, 0.35, TABLE_TOP / 2), (0.35, 0.0, TABLE_TOP / 2), 20.0, fixed=True)
    sim = SimRobot(body=STAND, props=(table,))
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link))
    assert robot.stand().ok
    yield sim, daemon, robot
    daemon.stop()
    sim.close()


def _jaw_tip(sim: SimRobot, side: str) -> np.ndarray:
    """Where the middle of the fixed jaw's end is in the robot's frame, from the simulation's own bodies."""
    hand = sim.data.body(f"{side}_hand")
    return hand.xpos + hand.xmat.reshape(3, 3) @ kinematics.FIXED_JAW_TIP[:3] - sim.base_position()


@pytest.mark.parametrize(("x", "y"), [(0.25, 0.13), (0.28, -0.15)], ids=["left", "right"])
def test_reach_holds_the_open_jaws_end_on_the_point_and_goes_back_up(at_table, x, y) -> None:
    sim, daemon, robot = at_table
    side = "left" if y > 0 else "right"
    target = np.array([x, y, TABLE_TOP - sim.base_position()[2] + 0.04])  # 4 cm over a cross on the table
    held: dict = {}

    def measured(prompt: str) -> None:
        held["prompt"] = prompt
        held["tip"] = _jaw_tip(sim, side)
        held["grip"] = daemon.call("status", {})["servos"][f"{side}_gripper"]

    out = io.StringIO()
    code = check.main(["reach", "--x", str(x), "--y", str(y), "--z", str(target[2])], robot, out, measured)
    text = out.getvalue()
    assert code == 0, text
    assert np.linalg.norm(held["tip"] - target) < 0.003, "the hand waits with the jaw's end on the point, for the ruler"
    assert held["grip"] > GRIP_OPEN - 0.1, "the hand is open"
    assert "fixed jaw's end" in held["prompt"]
    assert _jaw_tip(sim, side)[2] > target[2] + APPROACH - 0.01, "and goes back up before the command returns"
    assert f"asked:   x {x:.3f}, y {y:.3f}, z {target[2]:.3f} m for the middle of the {side} fixed jaw's end" in text
    off = float(re.search(r"reached: .* ([\d.]+) mm off", text).group(1))
    assert off < check.REACHED * 1000 and f"PASS: the joints put the jaw {off:.1f} mm from the point" in text
    for joint in (*kinematics.joint_names(side), f"{side}_wrist_roll"):
        assert re.search(rf"{joint}: sent +-?[\d.]+, reads +-?[\d.]+ degrees", text), joint
    assert check.REACHED == 0.01, "C7: within 1 cm"


def _arms(daemon: Daemon) -> dict[str, float]:
    return {name: joint["angle"] for name, joint in daemon.call("status", {})["joints"].items()}


def test_reach_moves_nothing_when_it_cannot_or_must_not(at_table) -> None:
    sim, daemon, robot = at_table
    before, open_before = _arms(daemon), daemon.call("status", {})["servos"]["left_gripper"]

    def never(prompt: str) -> None:
        raise AssertionError("it reached for something")

    out = io.StringIO()
    assert check.main(["reach", "--x", "0.34", "--y", "0.25", "--z", "0.095"], robot, out, never) == 1
    assert "out of the arm's reach" in out.getvalue()
    assert daemon.call("set_held", {"side": "left", "width": 0.04})["ok"]
    out = io.StringIO()
    assert check.main(["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, out, never) == 1
    assert "the left hand holds something" in out.getvalue()
    daemon.call("set_held", {"side": "left"})
    assert robot.stop().ok
    out = io.StringIO()
    assert check.main(["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, out, never) == 1
    assert "not standing still" in out.getvalue()
    after = _arms(daemon)
    assert all(abs(after[name] - before[name]) < 0.05 for name in before if name.startswith("left")), "no arm command"
    assert daemon.call("status", {})["servos"]["left_gripper"] == pytest.approx(open_before, abs=0.02), "nor the gripper"


class _StuckArm:
    """A daemon whose arm takes its commands and does not move: a joint at its torque limit, or a wrong zero."""

    def __init__(self) -> None:
        self.time = 0.0
        self.sent: list[str] = []

    def call(self, method: str, **params):
        self.sent.append(method)
        if method == "status":
            self.time += 0.1
            names = (*kinematics.joint_names("left"), "left_wrist_roll")
            return {
                "time": self.time,
                "behaviour": "stand",
                "joints": {name: {"angle": 0.0} for name in names},
                "servos": {},
            }
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_reach_fails_when_the_joints_do_not_arrive() -> None:
    out = io.StringIO()
    code = check.main(["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], Robot(_StuckArm()), out, lambda prompt: None)
    text = out.getvalue()
    off = float(re.search(r"FAIL: the joints put the jaw ([\d.]+) mm from the point, against 10 mm", text).group(1))
    assert code == 1 and off > 100.0, text


def test_a_refused_arm_command_ends_the_check_by_name(capsys) -> None:
    class Refusing(_StuckArm):
        def call(self, method: str, **params):
            reply = super().call(method, **params)
            return {"ok": False, "reason": "the right arm's bus is down"} if method == "set_arms" else reply

    code = check.main(["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], Robot(Refusing()), io.StringIO())
    assert code == 2 and "the robot refused a command: the right arm's bus is down" in capsys.readouterr().err


def test_reach_rejects_torso_colliding_path_and_routes_transit_clear() -> None:
    """CARBON-4: reach_check must reject vertical segments passing through the torso/head without sending set_arms,
    and _reach_and_measure must route to high via _transit_arm so tuck -> high detours clear of the chassis."""
    tip = kinematics.FIXED_JAW_TIP

    def never(prompt: str) -> None:
        raise AssertionError("it prompted the operator on a colliding reach")

    # 1. (0.14, 0.0, 0.055): endpoint IK succeeds, but above -> at collides with the torso chassis.
    spy = _StuckArm()
    out = io.StringIO()
    code = check.main(["reach", "--x", "0.14", "--y", "0.0", "--z", "0.055"], Robot(spy), out, never)
    assert code == 1 and "torso or head" in out.getvalue(), out.getvalue()
    assert "set_arms" not in spy.sent and "set_servos" not in spy.sent, spy.sent

    # 2. (0.14, 0.0, 0.025): vertical descent is clear, but tuck -> high collides directly and needs a waypoint detour.
    class _TrackingArm:
        def __init__(self) -> None:
            self.time = 0.0
            names = (*kinematics.joint_names("left"), "left_wrist_roll")
            self.angles = {name: 0.0 for name in names}
            self.poses: list[dict[str, float]] = [dict(self.angles)]

        def call(self, method: str, **params):
            if method == "status":
                self.time += 0.1
                return {
                    "time": self.time,
                    "behaviour": "stand",
                    "joints": {name: {"angle": angle} for name, angle in self.angles.items()},
                    "servos": {},
                }
            if method == "set_arms":
                self.angles.update(params["angles"])
                self.poses.append(dict(self.angles))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    tracker = _TrackingArm()
    out2 = io.StringIO()
    code2 = check.main(["reach", "--x", "0.14", "--y", "0.0", "--z", "0.025"], Robot(tracker), out2, lambda prompt: None)
    assert code2 == 0, out2.getvalue()
    for a, b in zip(tracker.poses, tracker.poses[1:], strict=False):
        assert not kinematics.path_in_torso("left", a, b, tip), f"arm move collided with torso/head: {a} -> {b}"


def test_reach_from_below_routes_clear_of_torso_and_prechecks_untuckable_starts(monkeypatch) -> None:
    """NEON-R2-1 & CARBON-R2-3: _tuck_from_below must never drive an inward-yawed low pose into CHASSIS, and
    reach_check must pre-check start -> back -> tuck before opening the gripper or sending any set_arms."""
    from skills.robot import carry_pose, reach

    tip = kinematics.FIXED_JAW_TIP
    aim = kinematics.aim(0.04)
    neon_start = reach("left", np.array([0.18, 0.10, 0.06]), carry_pose("left"), aim)
    assert neon_start is not None and not kinematics.arm_in_torso("left", neon_start, tip)
    carbon_start = {
        "left_shoulder_pitch": -0.8,
        "left_shoulder_roll": -0.04,
        "left_arm_yaw": -1.5,
        "left_elbow": -0.5,
        "left_wrist_roll": 0.0,
    }
    assert not kinematics.arm_in_torso("left", carbon_start, tip)

    class _TrackingArm:
        def __init__(self, start: dict[str, float]) -> None:
            self.time = 0.0
            self.angles = dict(start)
            self.poses: list[dict[str, float]] = [dict(start)]
            self.sent: list[str] = []

        def call(self, method: str, **params):
            self.sent.append(method)
            if method == "status":
                self.time += 0.1
                return {
                    "time": self.time,
                    "stop_count": 0,
                    "epoch": 1,
                    "safety": "running",
                    "behaviour": "stand",
                    "held": {},
                    "joints": {name: {"angle": angle} for name, angle in self.angles.items()},
                    "servos": {},
                }
            if method == "set_arms":
                self.angles.update(params["angles"])
                self.poses.append(dict(self.angles))
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            pass

    for start, target in ((neon_start, ("0.24", "0.15", "0.10")), (carbon_start, ("0.25", "0.13", "0.095"))):
        tr = _TrackingArm(start)
        out = io.StringIO()
        code = check.main(
            ["reach", "--x", target[0], "--y", target[1], "--z", target[2]],
            Robot(tr),
            out,
            lambda prompt: None,
        )
        assert code == 0, out.getvalue()
        for a, b in zip(tr.poses, tr.poses[1:], strict=False):
            assert not kinematics.path_in_torso("left", a, b, tip), f"colliding move {a} -> {b}"
            assert not kinematics.arm_in_torso("left", b, tip), f"colliding endpoint {b}"

    # When from_below tuck transit has no collision-free path, reach_check must reject with exit 1 BEFORE any command
    orig_transit = kinematics.transit_clear
    tuck = carry_pose("left")
    monkeypatch.setattr(
        kinematics,
        "transit_clear",
        lambda side, a, b, grip=kinematics.GRIP_OFFSET: False if a == neon_start or b == tuck else orig_transit(side, a, b, grip),
    )
    spy = _TrackingArm(neon_start)
    out_blocked = io.StringIO()
    code_blocked = check.main(
        ["reach", "--x", "0.24", "--y", "0.15", "--z", "0.10"],
        Robot(spy),
        out_blocked,
        lambda prompt: (_ for _ in ()).throw(AssertionError("prompted on untuckable start")),
    )
    assert code_blocked == 1 and "torso or head" in out_blocked.getvalue(), out_blocked.getvalue()
    assert "set_arms" not in spy.sent and "set_servos" not in spy.sent, spy.sent


@pytest.mark.cad
@pytest.mark.filterwarnings("ignore:warn_ungrouped_named_tokens_in_collection:UserWarning:pyparsing")
def test_the_jaw_end_reach_aims_with_is_the_so101_fixed_jaws() -> None:
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    from cad import arm

    body = next(c for c in arm.hand().components if "gripper body" in c.key)
    private_copy = cq.Shape.cast(BRepBuilderAPI_Copy(body.solid.wrapped, True, False).Shape())
    vertices, _ = private_copy.tessellate(0.2, 0.2)
    points = np.array([(p.x, p.y, p.z) for p in vertices]) / 1000.0
    end = points[points[:, 2] < points[:, 2].min() + 0.001]  # the hand points along -Z: the lowest face is the jaw's end
    tip = kinematics.FIXED_JAW_TIP
    assert tip[2] == pytest.approx(points[:, 2].min(), abs=0.0005)
    assert tip[0] == pytest.approx((end[:, 0].min() + end[:, 0].max()) / 2, abs=0.001)
    assert end[:, 0].max() - end[:, 0].min() < 0.006 and end[:, 1].max() - end[:, 1].min() < 0.006, "a 5 mm end"
    assert tip[1] == 0.0 and abs((end[:, 1].min() + end[:, 1].max()) / 2) < 0.0035, "within 3 mm of the hand's plane"
    assert end[:, 0].max() < 0.0, "it is the fixed jaw: the moving one is on +X"


def test_locate_and_look_run_over_the_daemons_socket_as_the_mcp_server_connects(at_table, tmp_path, monkeypatch) -> None:
    """The command builds its Robot the way the tools do (mcp_server.server.robot), so it checks the link, cameras and
    phone the model will use. Here that is `daemon --sim` behind its real socket, with TK1_SIM=1."""
    sim, daemon, robot = at_table
    serving = Server(daemon, port=0)
    threading.Thread(target=serving.serve_forever, daemon=True).start()
    monkeypatch.setenv("TK1_SIM", "1")
    monkeypatch.setattr(server, "_robot", None)
    monkeypatch.setattr(server, "TcpLink", lambda: client.TcpLink(port=serving.server_address[1]))
    try:
        out = io.StringIO()
        assert check.main(["locate", "--u", "320", "--v", "460"], out=out) == 0
        assert server._robot is None
        x, y, z = (float(v) for v in re.fullmatch(r"x ([-\d.]+), y ([-\d.]+), z ([-\d.]+) m\n", out.getvalue()).groups())
        assert z == pytest.approx(TABLE_TOP - sim.base_position()[2], abs=0.01), "a pixel on the table is at its height"
        assert (x, y, z) == pytest.approx(tuple(robot.locate(320, 460).data.values()), abs=1e-3)
        out = io.StringIO()
        assert check.main(["locate", "--u", "900", "--v", "400"], out=out) == 1
        assert server._robot is None
        assert "outside the 640 x 480 image" in out.getvalue()

        out = io.StringIO()
        code = check.main(["look", "--camera", "depth", "left_wrist", "head", "rear", "--out", str(tmp_path)], out=out)
        assert server._robot is None
        lines = out.getvalue().splitlines()
        assert code == 1, "one camera failed"
        assert lines[1].startswith("left_wrist: FAILED: the simulated robot has no camera 'left_wrist'")
        for line, name in zip((lines[0], lines[2], lines[3]), ("depth", "head", "rear"), strict=True):
            assert re.fullmatch(rf"{name}: 640 x 480, mean brightness \d+ of 255, saved {tmp_path}/{name}.png", line), line
            assert (tmp_path / f"{name}.png").stat().st_size > 1000
        assert not (tmp_path / "left_wrist.png").exists()
        assert check.main(["look", "--camera", "depth"], out=io.StringIO()) == 0, "without --out nothing is saved"
        assert server._robot is None
        assert check.build_parser().parse_args(["look"]).camera == list(check.CAMERAS), "every camera by default"
    finally:
        if server._robot is not None and hasattr(server._robot.link, "close"):
            server._robot.link.close()
        serving.shutdown()
        serving.server_close()


def test_without_a_daemon_the_command_says_so(monkeypatch, capsys) -> None:
    monkeypatch.setattr(server, "_robot", None)
    monkeypatch.setattr(server, "TcpLink", lambda: client.TcpLink(port=1))
    assert check.main(["locate", "--u", "1", "--v", "1"]) == 2
    assert "Is the daemon running?" in capsys.readouterr().err


def test_phone_track_reads_the_displacement_a_tape_measure_would() -> None:
    """C9 rolls the hoist 0.5 m along a tape and passes within 2 cm. Here the wheeled base drives it."""
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)

    class Driving(SteppingLink):
        def call(self, method: str, **params):
            if method == "status" and sim.base_position()[0] < 0.5:
                super().call("set_velocity", forward=0.2)
            return super().call(method, **params)

    try:
        still = SteppingLink(daemon)
        assert Robot(still).stand().ok and still.call("walk")["ok"]
        link = Driving(daemon)
        start = sim.base_position().copy()
        out = io.StringIO()
        code = check.main(["phone-track", "--seconds", "6", "--every", "0.5"], Robot(link, phone=SimPhone(link)), out)
        travelled = float(np.linalg.norm((sim.base_position() - start)[:2]))
    finally:
        daemon.stop()
        sim.close()
    lines = out.getvalue().splitlines()
    assert code == 0 and travelled > 0.5
    assert re.fullmatch(r" +0\.0 s  moved 0\.000 m \(\+0\.000 ahead, [+-]0\.000 left\), turned [+-]0\.0 degrees, tracking normal", lines[0])
    assert len(lines) >= 8, "a line about every half second, then the total"
    total = re.fullmatch(
        r"moved ([\d.]+) m \(([+-][\d.]+) ahead, ([+-][\d.]+) left\), turned ([+-][\d.]+) degrees since the first "
        r"reading; 0 of (\d+) readings had no pose",
        lines[-1],
    )
    moved, ahead, left, turned, readings = (float(v) for v in total.groups())
    assert moved == pytest.approx(travelled, abs=0.02) and ahead == pytest.approx(travelled, abs=0.02)
    assert abs(left) < 0.02 and abs(turned) < 2.0 and readings == len(lines) - 1


class _Standing:
    """A daemon that only reports the time and the neck."""

    def __init__(self, servos: dict[str, float]) -> None:
        self.time, self.servos = 0.0, servos

    def call(self, method: str, **params):
        self.time += 0.25
        return {"time": self.time, "servos": self.servos}

    def pause(self, seconds: float) -> None:
        pass


NECK = {"neck_pan": 0.0, "neck_tilt": 0.0}


def test_phone_track_says_why_there_is_no_pose() -> None:
    """A walk falls back to dead reckoning in silence; the person checking the phone needs the reason."""
    app = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeApp)
    app.daemon_threads = True  # a handler waits on the phone's open socket: it must not hold a failed run open
    threading.Thread(target=app.serve_forever, daemon=True).start()
    phone = Phone("127.0.0.1", app.server_address[1])
    try:
        out = io.StringIO()
        assert check.phone_track(Robot(_Standing(NECK), phone=phone), 0.5, 0.5, out) == 0
        assert "tracking normal, frame 0.01 s old" in out.getvalue().splitlines()[0]
        FakeApp.age = 0.5  # the app left the foreground: it answers from its last frame
        out = io.StringIO()
        assert check.phone_track(Robot(_Standing(NECK), phone=phone), 0.5, 0.5, out) == 1
        lines = out.getvalue().splitlines()
        assert lines[0].endswith("no pose: tracking normal, frame 0.50 s old")
        assert re.fullmatch(r"FAIL: no pose at the end; (\d+) of \1 readings had none", lines[-1])
    finally:
        FakeApp.age = 0.01
        phone.close()
        app.shutdown()
        app.server_close()
    out = io.StringIO()
    with Phone("127.0.0.1", 1) as missing_phone:
        assert check.phone_track(Robot(_Standing(NECK), phone=missing_phone), 0.0, 0.5, out) == 1
    assert "no pose: the phone is not answering" in out.getvalue(), "no app is listening"
    out = io.StringIO()
    assert check.phone_track(Robot(_Standing({"neck_pan": 0.0}), phone=SimPhone(_Pose())), 0.0, 0.5, out) == 1
    assert "no pose: no current reading of the neck angles" in out.getvalue()
    out = io.StringIO()
    assert check.phone_track(Robot(_Standing(NECK)), 0.0, 0.5, out) == 1 and "no phone is on the head" in out.getvalue()


class _Pose:
    def call(self, method: str, **params):
        return [float(v) for v in np.eye(4).reshape(-1)]


def test_phone_track_fails_when_the_pose_is_lost_at_the_end() -> None:
    """The last line is the one read against the tape, so a pose lost by then is not a displacement."""

    class Fading:
        last_pose = {"tracking": "limited", "age": 0.01}

        def __init__(self) -> None:
            self.reads = 0

        def pose(self) -> np.ndarray | None:
            self.reads += 1
            return np.eye(4) if self.reads < 3 else None

    out = io.StringIO()
    assert check.phone_track(Robot(_Standing(NECK), phone=Fading()), 1.0, 0.25, out) == 1
    lines = out.getvalue().splitlines()
    assert "moved 0.000 m" in lines[0] and lines[2].endswith("no pose: tracking limited, frame 0.01 s old")
    assert lines[-1].startswith("FAIL: no pose at the end; ") and "of" in lines[-1]


def _quoted(row: str) -> list[list[str]]:
    """The arguments of every `python -m skills.check` command a row of the commissioning table quotes."""
    return [shlex.split(command) for command in re.findall(r"`uv run --frozen python -m skills\.check ([^`]+)`", row)]


def test_c7_c7a_and_c9_name_the_command_that_gives_each_number() -> None:
    """R4-SN-6: 'arms reach where they are sent within 1 cm', 'send the open hand to each cross' and the phone's
    displacement were lines with no command behind them, two of them gate lines."""
    rows = _rows()
    parser = check.build_parser()
    quoted = {step: _quoted(rows[step]) for step in ("C7", "C7a", "C9")}
    assert [argv[0] for argv in quoted["C7"]] == ["reach", "reach", "look", "phone-track", "reach", "reach"]
    assert [argv[0] for argv in quoted["C7a"]] == ["look", "locate", "reach"]
    assert [argv[0] for argv in quoted["C9"]] == ["phone-track", "coast"]
    for step, commands in quoted.items():
        for argv in commands:
            parser.parse_args([re.sub(r"<\w+>", "0.1", word) for word in argv])  # exits on an option it does not take
        assert len(rows[step].split("|")) == 6, f"{step}: a pipe inside a cell breaks the table"
    assert "both `skills.check reach` runs end in `PASS`" in rows["C7"].split("|")[4]
    assert f"within {check.REACHED * 100:.0f} cm" in rows["C7"].split("|")[4]
    what, passes = rows["C7a"].split("|")[3:5]
    assert f"less {DIMENSIONS.working_height:.3f} m" in what and "`working_height` in `spec.robot`" in what
    assert "plus 0.04" in what and "40 mm over the cross" in what and "40 mm above each cross" in passes
    assert "middle of the fixed jaw's end" in what and "middle of the fixed jaw's end" in passes
    assert "no MCP client connected" in what and "no MCP client connected" in rows["C7"]
    assert "within 2 cm" in rows["C9"] and "`ahead` positive" in rows["C9"] and "`no pose`" in rows["C9"]
    assert "(`skills.check phone-track`)" in _flat(_section("## 9. Gates"))
    assert "send the open hand to each cross and measure" not in BUILD.read_text(), "the line with no command"


def test_the_two_reaches_c7_quotes_pass_on_the_simulated_robot(at_table) -> None:
    sim, _, robot = at_table
    for argv in _quoted(_rows()["C7"])[:2]:
        assert argv[0] == "reach"
        out = io.StringIO()
        assert check.main(argv, robot, out, lambda prompt: None) == 0, out.getvalue()
        assert "PASS" in out.getvalue().splitlines()[-1]


def test_phone_track_reads_an_age_past_a_floats_range_as_no_age() -> None:
    """tk1-skills-5 R5-2: the phone's raw age, an integer past a float's range, raised OverflowError in the line."""

    class Huge:
        last_pose = {"tracking": "normal", "age": 10**400}

        def pose(self) -> np.ndarray | None:
            return None

    pose, state = check._on_floor(Robot(_Standing(NECK), phone=Huge()), {})
    assert pose is None and state == "tracking normal"
    Huge.last_pose = {"tracking": "normal", "age": False}
    assert check._on_floor(Robot(_Standing(NECK), phone=Huge()), {})[1] == "tracking normal"


def _coasting(phone_class=SimPhone):
    sim = SimRobot()
    from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy

    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), phone_class(link))
    assert robot.stand().ok
    return sim, daemon, robot


@pytest.mark.slow
@pytest.mark.parametrize("speed", [0.1, 0.3])
def test_coast_reads_the_furthest_the_legs_walk_on_after_the_hold(speed: float) -> None:
    """tk1-skills-12 F2, tk1-skills-13 F2: C9 taped the coast from a standstill, where the walk's slow start hid it, and the
    check then read it where the legs came to rest, after a rock back hid half of it. It reads the furthest the phone saw
    the base go after the velocity hold ran out, 1.4 to 7 cm on the simulated gait, inside COAST, and ends standing."""
    from skills.robot import COAST

    sim, daemon, robot = _coasting()
    try:
        out = io.StringIO()
        code = check.main(["coast", "--speed", str(speed)], robot, out)
        behaviour = robot.status()["behaviour"]
    finally:
        daemon.stop()
        sim.close()
    last = out.getvalue().splitlines()[-1]
    walked = re.fullmatch(rf"walked on (-?[\d.]+) m after the velocity hold ran out, at {speed:.2f} m/s \(COAST is ([\d.]+) m\)", last)
    assert code == 0 and walked, out.getvalue()
    coast, have = (float(v) for v in walked.groups())
    assert 0.005 < coast <= have == COAST and behaviour == "stand"


class _Losing(SimPhone):
    """A phone whose pose is lost from its read `after` on."""

    after = 10**6
    reads = 0

    def pose(self):
        self.reads += 1
        return None if self.reads > self.after else super().pose()


@pytest.mark.slow
@pytest.mark.parametrize("after", [0, 5, 14])  # none; lost on the walk; lost as the legs come to a stop
def test_coast_does_not_walk_blind_and_ends_standing(after: int) -> None:
    """tk1-skills-13 F1: with no pose it walked 2 s blind, and when the pose went it returned with the legs still walking
    out a 0.3 m/s hold, 0.18 m more. No pose, none: lost mid-walk or while the legs come to a stop, the legs stop."""
    sim, daemon, robot = _coasting(type("Phone", (_Losing,), {"after": after}))
    try:
        start = float(sim.base_position()[0])
        out = io.StringIO()
        code = check.main(["coast"], robot, out)
        moved = float(sim.base_position()[0]) - start
        status = robot.status()
    finally:
        daemon.stop()
        sim.close()
    assert code == 1 and "FAIL" in out.getvalue(), out.getvalue()
    assert status["behaviour"] == "stand" and not any((status.get("velocity_command") or [0.0])[:3])
    if after == 0:
        assert abs(moved) < 0.02, f"walked {moved:.3f} m with no pose"


class _Stopping(SimPhone):
    """A phone that stops or trips the robot on its read `at`."""

    at, how, reads = 10**6, "stop", 0

    def pose(self):
        self.reads += 1
        if self.reads == self.at:
            daemon = self._link._daemon
            daemon.call("stop", {}) if self.how == "stop" else daemon.loop.robot.supervisor.trip("test: overload")
        return super().pose()


@pytest.mark.slow
@pytest.mark.parametrize("how", ["stop", "trip"])
@pytest.mark.parametrize("at", [4, 19])  # on the walk; while the legs come to a stop (a run reads the pose 20 times)
def test_coast_leaves_a_stop_or_a_trip_as_it_is(how: str, at: int) -> None:
    """tk1-skills-14 F1: a stop or a trip during skills.check coast was undone by its stand at the end, which took a new
    baseline after the stop and powered every joint again; a trip while the legs came to a stop was measured as coast."""
    sim, daemon, robot = _coasting(type("Phone", (_Stopping,), {"at": at, "how": how}))
    try:
        out = io.StringIO()
        code = check.main(["coast"], robot, out)
        status = robot.status()
    finally:
        daemon.stop()
        sim.close()
    assert code == 1 and "FAIL: stopped" in out.getvalue(), out.getvalue()
    assert "set COAST" not in out.getvalue() and "walked on" not in out.getvalue(), out.getvalue()
    assert status["safety"] != "running" and status["behaviour"] == "idle", status


@pytest.mark.slow
def test_coast_refuses_a_speed_the_legs_cannot_walk() -> None:
    """tk1-skills-14 F2: the daemon clamps a speed above the legs' top to it, and the reading named the speed asked for."""
    sim, daemon, robot = _coasting()
    try:
        out = io.StringIO()
        code = check.coast_check(robot, 1.0, 2.0, out)
        status = robot.status()
    finally:
        daemon.stop()
        sim.close()
    assert code == 1 and "at most" in out.getvalue() and status["behaviour"] == "stand", out.getvalue()


def test_coast_refuses_what_it_cannot_measure() -> None:
    out = io.StringIO()
    assert check.coast_check(Robot(_Standing(NECK)), 0.3, 2.0, out) == 1
    assert "no phone is on the head" in out.getvalue()
    for speed, seconds in ((0.0, 2.0), (-0.3, 2.0), (0.3, 0.0), (math.inf, 2.0), (0.3, math.inf), (math.nan, 2.0)):
        out = io.StringIO()
        assert check.coast_check(Robot(_Standing(NECK), phone=SimPhone(_Standing(NECK))), speed, seconds, out) == 1
        assert "above 0" in out.getvalue()
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    try:
        out = io.StringIO()
        assert check.coast_check(Robot(link, phone=SimPhone(link)), 0.3, 2.0, out) == 1
    finally:
        daemon.stop()
        sim.close()
    assert "wheeled base" in out.getvalue()


def test_r11_neon_r10_4_reach_check_parked_stow_is_abortable_and_holds_on_ctrl_c(at_table) -> None:
    """NEON-R10-4 + CARBON-R10-1:
    1. KeyboardInterrupt during parked-arm `_stow_empty_side()` inside `reach_check` calls `robot._hold()` and
       propagates without prompting `measured`.
    2. `stop` during parked-arm `_stow_empty_side()` returns 1 with `FAIL: stopped` (never uncaught `Refused`).
    3. `stop` + `stand` during parked-arm `_stow_empty_side()` is caught by `@_abortable` (`stop_count`/`epoch`
       baseline) and returns 1 with `FAIL: stopped` without invoking `measured`.
    4. On `lower: stand` (`max_speed == []`), an un-stowable parked arm prints a stand-accurate hint without
       telling the operator to call `walk_to(-0.2)`."""
    import numpy as np

    sim, daemon, robot = at_table
    spot = np.array([0.22, 0.04, 0.20])

    # 1. KeyboardInterrupt during parked stow calls _hold() and never calls measured
    robot._set_parked("left", spot, 0.04, 0.45)
    hold_calls: list[bool] = []
    measured_calls: list[str] = []
    orig_hold = robot._hold
    orig_stow = robot._stow_empty_side

    def spy_hold() -> None:
        hold_calls.append(True)
        orig_hold()

    def raise_ctrlc(side, status, *a, **k):
        raise KeyboardInterrupt

    robot._hold = spy_hold  # type: ignore[method-assign]
    robot._stow_empty_side = raise_ctrlc  # type: ignore[method-assign]
    try:
        with pytest.raises(KeyboardInterrupt):
            check.reach_check(robot, "left", np.array([0.25, 0.13, 0.095]), io.StringIO(), measured_calls.append)
        prev_holds = len(hold_calls)
        assert prev_holds >= 1 and not measured_calls
        rc_ctrlc = check.main(
            ["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, io.StringIO(), measured_calls.append
        )
        assert rc_ctrlc == 130 and len(hold_calls) > prev_holds and not measured_calls
    finally:
        robot._hold = orig_hold  # type: ignore[method-assign]
        robot._stow_empty_side = orig_stow  # type: ignore[method-assign]

    # 2. stop during parked stow returns 1 with FAIL: stopped
    assert robot.stand().ok
    robot._set_parked("left", spot, 0.04, 0.45)
    measured_calls.clear()

    def stop_mid_stow(side, status, *a, **k):
        daemon.call("stop", {})
        robot.status()
        return True

    robot._stow_empty_side = stop_mid_stow  # type: ignore[method-assign]
    try:
        out_stop = io.StringIO()
        rc_stop = check.main(["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, out_stop, measured_calls.append)
    finally:
        robot._stow_empty_side = orig_stow  # type: ignore[method-assign]
    assert rc_stop == 1 and "FAIL: stopped" in out_stop.getvalue() and not measured_calls, out_stop.getvalue()

    # 3. stop + stand during parked stow must still abort under @_abortable (never invoke measured)
    assert robot.stand().ok
    robot._set_parked("left", spot, 0.04, 0.45)
    measured_calls.clear()

    def stop_then_stand_mid_stow(side, status, *a, **k):
        daemon.call("stop", {})
        daemon.call("stand", {})
        robot.status()
        return True

    robot._stow_empty_side = stop_then_stand_mid_stow  # type: ignore[method-assign]
    try:
        out_restand = io.StringIO()
        rc_restand = check.main(
            ["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, out_restand, measured_calls.append
        )
    finally:
        robot._stow_empty_side = orig_stow  # type: ignore[method-assign]
    assert rc_restand == 1 and "FAIL: stopped" in out_restand.getvalue() and not measured_calls, out_restand.getvalue()

    # 4. CARBON-R10-1: un-stowable parked arm on STAND prints stand-accurate hint without walk_to(-0.2)
    assert robot.stand().ok
    robot._set_parked("left", spot, 0.04, 0.45)
    robot._stow_empty_side = lambda *a, **k: False  # type: ignore[method-assign]
    try:
        out_parked = io.StringIO()
        rc_parked = check.main(
            ["reach", "--x", "0.25", "--y", "0.13", "--z", "0.095"], robot, out_parked, measured_calls.append
        )
    finally:
        robot._stow_empty_side = orig_stow  # type: ignore[method-assign]
    assert rc_parked == 1 and "walk_to" not in out_parked.getvalue() and "clear the spot" in out_parked.getvalue(), (
        out_parked.getvalue()
    )


def test_r14_reach_check_avoids_opposite_parked_arm_and_obstacle() -> None:
    """CARBON-R13-4: `skills.check reach` must avoid `other_side` when it is parked (obstacle + parked arm) and
    fail closed when the parked opposite arm's joints are unreadable, sending zero arm/servo commands."""
    from lowlevel.control import ARM_JOINTS
    from skills.robot import carry_pose, reach

    tip = kinematics.FIXED_JAW_TIP
    spot_l = np.array([0.24, -0.01, 0.10])
    p_l = reach("left", np.array([0.24, 0.09, 0.10]), carry_pose("left"), kinematics.aim(0.04))
    assert p_l is not None

    class _DualLink:
        def __init__(self, joints: dict[str, float | None]) -> None:
            self.time = 0.0
            self.joints = dict(joints)
            self.sent: list[str] = []

        def call(self, method: str, **params):
            self.sent.append(method)
            if method == "status":
                self.time += 0.05
                return {
                    "time": self.time,
                    "stop_count": 0,
                    "epoch": 1,
                    "safety": "running",
                    "behaviour": "stand",
                    "body": "stand",
                    "held": {},
                    "joints": {name: {"angle": angle} for name, angle in self.joints.items()},
                    "servos": {"left_gripper": GRIP_OPEN, "right_gripper": GRIP_OPEN},
                }
            return {"ok": True, "reason": ""}

        def pause(self, seconds: float) -> None:
            self.time += seconds

    def never(prompt: str) -> None:
        raise AssertionError("reach_check prompted the operator despite colliding opposite parked arm")

    # 1. Left parked at midline (0.24, 0.04, 0.10) with 0.04 x 0.30 obstacle -> right reach at (0.24, -0.02, 0.095) refuses
    base_j = {j.name: j.default for j in ARM_JOINTS} | p_l | carry_pose("right")
    link_obs = _DualLink(base_j)
    rob_obs = Robot(link_obs)
    rob_obs._set_parked("left", spot_l, 0.04, 0.30)
    out_obs = io.StringIO()
    rc_obs = check.main(["reach", "--x", "0.24", "--y", "-0.02", "--z", "0.095"], rob_obs, out_obs, never)
    assert rc_obs == 1 and "left" in out_obs.getvalue(), out_obs.getvalue()
    assert "set_arms" not in link_obs.sent and "set_servos" not in link_obs.sent, link_obs.sent

    # 2. Opposite parked arm has unreadable joint angle -> fails closed with exit 1 and zero arm/servo commands
    bad_j: dict[str, float | None] = dict(base_j)
    bad_j["left_elbow"] = None
    link_bad = _DualLink(bad_j)
    rob_bad = Robot(link_bad)
    rob_bad._set_parked("left", np.array([0.28, 0.18, 0.10]), 0.04, 0.20)
    out_bad = io.StringIO()
    rc_bad = check.main(["reach", "--x", "0.25", "--y", "-0.13", "--z", "0.095"], rob_bad, out_bad, never)
    assert rc_bad == 1 and "unreadable" in out_bad.getvalue(), out_bad.getvalue()
    assert "set_arms" not in link_bad.sent and "set_servos" not in link_bad.sent, link_bad.sent
    assert tip.shape == (4,)



def test_check_main_closes_owned_real_resources_and_preserves_existing_robot(monkeypatch) -> None:
    """NEON-R26-1 + CARBON-R26-1 + OPUS-R26-1:
    1. On the non-sim path (TK1_SIM != '1'), check.main() closes LazyCameras (RealCameras), Phone, and TcpLink
       independently after detaching server._robot under _robot_lock, so repeated calls never hit a busy camera.
    2. An escaping exception whose traceback keeps local references alive still closes RealCameras before exit,
       so a subsequent check.main() never opens a duplicate pipeline alongside an unclosed one.
    3. RuntimeError or OSError raised by any resource's close() never aborts closing the remaining resources,
       never leaks server._robot, and preserves check.main()'s return code.
    4. A pre-installed server._robot (or one concurrently attached mid-run) is left intact and unclosed."""
    from skills import phone as phone_mod
    from skills import vision as vision_mod
    from skills.vision import Intrinsics

    monkeypatch.delenv("TK1_SIM", raising=False)
    monkeypatch.setenv("TK1_PHONE", "127.0.0.1")

    state: dict = {
        "active_pipelines": 0,
        "max_active_pipelines": 0,
        "cameras_opened": 0,
        "cameras_closed": 0,
        "phones_closed": 0,
        "links_closed": 0,
        "close_order_robot_is_none": [],
        "fail_camera_close": None,
        "fail_phone_close": None,
        "fail_link_close": None,
        "on_color": None,
    }

    class _ExclusiveRealCameras:
        def __init__(self) -> None:
            if state["active_pipelines"] > 0:
                raise RuntimeError("RealSense device already open / busy")
            state["active_pipelines"] += 1
            state["max_active_pipelines"] = max(state["max_active_pipelines"], state["active_pipelines"])
            state["cameras_opened"] += 1
            self._open = True

        def color(self, name: str) -> np.ndarray:
            callback = state["on_color"]
            if callback is not None:
                callback()
            return np.full((8, 8, 3), 128, dtype=np.uint8)

        def depth(self) -> tuple[np.ndarray, Intrinsics]:
            return np.ones((8, 8), dtype=np.float32), Intrinsics.from_fov(8, 8, 60.0)

        def intrinsics(self, name: str) -> Intrinsics:
            return Intrinsics.from_fov(8, 8, 60.0)

        def close(self) -> None:
            state["close_order_robot_is_none"].append(("cameras", server._robot is None))
            if self._open:
                self._open = False
                state["active_pipelines"] -= 1
            state["cameras_closed"] += 1
            err = state["fail_camera_close"]
            if err is not None:
                raise err

    class _RecordingPhone:
        def __init__(self, host: str) -> None:
            self.host = host

        def close(self) -> None:
            state["close_order_robot_is_none"].append(("phone", server._robot is None))
            state["phones_closed"] += 1
            err = state["fail_phone_close"]
            if err is not None:
                raise err

    class _RecordingLink:
        def call(self, method: str, **params):
            return {"ok": True}

        def close(self) -> None:
            state["close_order_robot_is_none"].append(("link", server._robot is None))
            state["links_closed"] += 1
            err = state["fail_link_close"]
            if err is not None:
                raise err

    monkeypatch.setattr(server, "_robot", None)
    monkeypatch.setattr(server, "TcpLink", _RecordingLink)
    monkeypatch.setattr(vision_mod, "RealCameras", _ExclusiveRealCameras)
    monkeypatch.setattr(phone_mod, "Phone", _RecordingPhone)

    # 1. Two consecutive real-mode check.main() runs open and explicitly close cameras, phone, and link
    #    after detaching server._robot, so the exclusive camera stub never sees a busy device.
    for expected_count in (1, 2):
        out = io.StringIO()
        rc = check.main(["look", "--camera", "depth"], out=out)
        assert rc == 0, out.getvalue()
        assert "depth: 8 x 8, mean brightness 128 of 255" in out.getvalue()
        assert server._robot is None
        assert state["active_pipelines"] == 0
        assert state["cameras_opened"] == expected_count
        assert state["cameras_closed"] == expected_count
        assert state["phones_closed"] == expected_count
        assert state["links_closed"] == expected_count
    assert state["max_active_pipelines"] == 1
    assert all(is_none for _, is_none in state["close_order_robot_is_none"]), state["close_order_robot_is_none"]

    # 2. An escaping OSError (--out /dev/null/check) whose traceback keeps local frames alive still explicitly
    #    closes RealCameras before propagating, so a retry in the same process never opens a second pipeline.
    saved_exc: BaseException | None = None
    with pytest.raises(OSError) as exc_info:
        check.main(["look", "--camera", "depth", "--out", "/dev/null/check"], out=io.StringIO())
    saved_exc = exc_info.value
    assert saved_exc is not None
    assert server._robot is None
    assert state["active_pipelines"] == 0
    assert state["cameras_opened"] == 3 and state["cameras_closed"] == 3
    assert state["phones_closed"] == 3 and state["links_closed"] == 3

    retry_out = io.StringIO()
    assert check.main(["look", "--camera", "depth"], out=retry_out) == 0, retry_out.getvalue()
    assert saved_exc is not None  # kept alive across the retry so refcount cannot close the first instance
    assert server._robot is None
    assert state["active_pipelines"] == 0 and state["max_active_pipelines"] == 1
    assert state["cameras_opened"] == 4 and state["cameras_closed"] == 4
    assert state["phones_closed"] == 4 and state["links_closed"] == 4

    # 3. RuntimeError or OSError from any resource's close() is isolated so all other resources still close,
    #    server._robot is cleared, and check.main() returns cleanly.
    for key, err in (
        ("fail_camera_close", RuntimeError("RealSense device disconnected")),
        ("fail_phone_close", RuntimeError("phone teardown fault")),
        ("fail_link_close", OSError("broken pipe")),
    ):
        before = (state["cameras_closed"], state["phones_closed"], state["links_closed"])
        state[key] = err
        try:
            assert check.main(["look", "--camera", "depth"], out=io.StringIO()) == 0
        finally:
            state[key] = None
        assert server._robot is None
        assert state["active_pipelines"] == 0
        assert (state["cameras_closed"], state["phones_closed"], state["links_closed"]) == (
            before[0] + 1,
            before[1] + 1,
            before[2] + 1,
        )

    # 4. Pre-installed server._robot is preserved untouched and none of its resources are closed.
    pre_counts = {"cameras": 0, "phone": 0, "link": 0}

    class _PreCameras:
        def color(self, name: str) -> np.ndarray:
            return np.full((8, 8, 3), 64, dtype=np.uint8)

        def depth(self) -> tuple[np.ndarray, Intrinsics]:
            return np.ones((8, 8), dtype=np.float32), Intrinsics.from_fov(8, 8, 60.0)

        def intrinsics(self, name: str) -> Intrinsics:
            return Intrinsics.from_fov(8, 8, 60.0)

        def close(self) -> None:
            pre_counts["cameras"] += 1

    class _PrePhone:
        def close(self) -> None:
            pre_counts["phone"] += 1

    class _PreLink:
        def call(self, method: str, **params):
            return {"ok": True}

        def close(self) -> None:
            pre_counts["link"] += 1

    pre_robot = Robot(_PreLink(), _PreCameras(), _PrePhone())
    server.attach(pre_robot)
    try:
        out = io.StringIO()
        assert check.main(["look", "--camera", "depth"], out=out) == 0, out.getvalue()
        assert "mean brightness 64 of 255" in out.getvalue()
        assert server._robot is pre_robot
        assert pre_counts == {"cameras": 0, "phone": 0, "link": 0}
    finally:
        monkeypatch.setattr(server, "_robot", None)

    # 5. If another robot is attached via server.attach() mid-command, teardown closes only the robot check.main()
    #    created and preserves the newly attached server._robot.
    replacement = Robot(_PreLink(), _PreCameras(), _PrePhone())
    before = (state["cameras_closed"], state["phones_closed"], state["links_closed"])
    state["on_color"] = lambda: server.attach(replacement)
    try:
        assert check.main(["look", "--camera", "depth"], out=io.StringIO()) == 0
        assert server._robot is replacement
        assert pre_counts == {"cameras": 0, "phone": 0, "link": 0}
        assert (state["cameras_closed"], state["phones_closed"], state["links_closed"]) == (
            before[0] + 1,
            before[1] + 1,
            before[2] + 1,
        )
    finally:
        state["on_color"] = None
        monkeypatch.setattr(server, "_robot", None)


def test_acquire_robot_rolls_back_partial_init_and_serializes_concurrent_callers(monkeypatch) -> None:
    """NEON-R27-1 + CARBON-R27-1:
    1. Partial initialization failures in _acquire_robot() (Phone() or Robot() raising Exception or BaseException)
       always close every already-constructed resource (cameras, phone, live TcpLink socket) with zero ResourceWarning
       and leave server._robot as None.
    2. Concurrent callers racing _acquire_robot() are serialized by _robot_lock so TcpLink() / Robot() run once."""
    import gc
    import socket
    import threading
    import warnings

    from mcp_server import server
    from skills import phone as phone_mod
    from skills import vision as vision_mod

    monkeypatch.delenv("TK1_SIM", raising=False)
    monkeypatch.setattr(server, "_robot", None)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    port = listener.getsockname()[1]
    peers: list[socket.socket] = []
    stop_accept = threading.Event()

    def _accept_loop() -> None:
        listener.settimeout(0.05)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                peers.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    accepter = threading.Thread(target=_accept_loop, daemon=True)
    accepter.start()
    orig_tcp = server.TcpLink
    opened_links: list[object] = []

    def _local_tcp():
        link = orig_tcp(host="127.0.0.1", port=port)
        opened_links.append(link)
        return link

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)

            # 1a. Phone() raises RuntimeError -> live TcpLink socket and LazyCameras are closed cleanly.
            cam_closed: list[str] = []

            class _TrackedLazyCameras:
                def __init__(self, _factory) -> None:
                    pass

                def close(self) -> None:
                    cam_closed.append("cameras")

            with monkeypatch.context() as mp:
                mp.setattr(server, "TcpLink", _local_tcp)
                mp.setattr(vision_mod, "LazyCameras", _TrackedLazyCameras)
                mp.setattr(phone_mod, "Phone", lambda _host: (_ for _ in ()).throw(RuntimeError("Phone init failed")))
                with pytest.raises(RuntimeError, match="Phone init failed"):
                    server._acquire_robot()
            assert server._robot is None
            assert cam_closed == ["cameras"]
            assert opened_links[-1]._main._socket is None

            # 1b. Robot() raises RuntimeError (and KeyboardInterrupt) after Phone() succeeded -> all 3 closed.
            closed_order: list[str] = []

            class _TrackedPhone:
                def __init__(self, _host: str) -> None:
                    pass

                def close(self) -> None:
                    closed_order.append("phone")

            class _TrackedCams2:
                def __init__(self, _factory) -> None:
                    pass

                def close(self) -> None:
                    closed_order.append("cameras")

            for exc_cls, msg in ((RuntimeError, "boom during Robot init"), (KeyboardInterrupt, "ctrl-c in Robot")):
                closed_order.clear()
                with monkeypatch.context() as mp:
                    mp.setattr(server, "TcpLink", _local_tcp)
                    mp.setattr(vision_mod, "LazyCameras", _TrackedCams2)
                    mp.setattr(phone_mod, "Phone", _TrackedPhone)
                    mp.setattr(
                        server,
                        "Robot",
                        lambda *_a, _exc=exc_cls, _msg=msg, **_k: (_ for _ in ()).throw(_exc(_msg)),
                    )
                    with pytest.raises(exc_cls, match=msg):
                        server._acquire_robot()
                assert server._robot is None
                assert closed_order == ["cameras", "phone"]
                assert opened_links[-1]._main._socket is None

            # 1c. Rollback isolates BaseException in cameras.close() so phone and live TcpLink still close.
            closed_order.clear()

            class _InterruptCams:
                def __init__(self, _factory) -> None:
                    pass

                def close(self) -> None:
                    closed_order.append("cameras")
                    raise KeyboardInterrupt("ctrl-c during rollback cameras.close")

            with monkeypatch.context() as mp:
                mp.setattr(server, "TcpLink", _local_tcp)
                mp.setattr(vision_mod, "LazyCameras", _InterruptCams)
                mp.setattr(phone_mod, "Phone", _TrackedPhone)
                mp.setattr(server, "Robot", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("Robot failed")))
                with pytest.raises(KeyboardInterrupt, match="ctrl-c during rollback cameras.close"):
                    server._acquire_robot()
            assert server._robot is None
            assert closed_order == ["cameras", "phone"]
            assert opened_links[-1]._main._socket is None

            gc.collect()
            res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
            assert res_warnings == [], [str(w.message) for w in res_warnings]

        # 2. Concurrent _acquire_robot() callers serialize under _robot_lock (kills server_acquire_no_lock).
        first_entered = threading.Event()
        second_entered = threading.Event()
        tcp_calls = 0
        count_lock = threading.Lock()

        class _SlowLink:
            def __init__(self) -> None:
                nonlocal tcp_calls
                with count_lock:
                    tcp_calls += 1
                    idx = tcp_calls
                if idx == 1:
                    first_entered.set()
                    # If _robot_lock is missing, thread 2 enters TcpLink() immediately and triggers second_entered.
                    second_entered.wait(0.08)
                else:
                    second_entered.set()

            def close(self) -> None:
                pass

        class _StubPhone:
            def __init__(self, _host: str) -> None:
                pass

            def close(self) -> None:
                pass

        results: list[tuple[object, bool]] = []
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                results.append(server._acquire_robot())
            except BaseException as exc:
                errors.append(exc)

        with monkeypatch.context() as mp:
            mp.setattr(server, "_robot", None)
            mp.setattr(server, "TcpLink", _SlowLink)
            mp.setattr(phone_mod, "Phone", _StubPhone)
            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            assert first_entered.wait(2.0)
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
        assert not errors, errors
        assert tcp_calls == 1, f"concurrent _acquire_robot constructed {tcp_calls} links"
        assert len(results) == 2
        assert results[0][0] is results[1][0]
        assert sorted(created for _, created in results) == [False, True]
    finally:
        monkeypatch.setattr(server, "_robot", None)
        stop_accept.set()
        accepter.join(timeout=2.0)
        for conn in peers:
            conn.close()
        listener.close()


def test_check_main_handles_keyboard_interrupt_and_base_exception_teardown(monkeypatch) -> None:
    """NEON-R27-2 + CARBON-R27-3 + OPUS mutant C7:
    1. KeyboardInterrupt raised by a check subcommand returns exit code 130 and closes owned resources.
    2. KeyboardInterrupt raised inside cameras.close() or phone.close() during finally teardown still closes all
       remaining resources before re-raising the first BaseException."""
    from mcp_server import server
    from skills import phone as phone_mod
    from skills import vision as vision_mod

    monkeypatch.delenv("TK1_SIM", raising=False)
    monkeypatch.setattr(server, "_robot", None)

    events: list[str] = []
    cam_close_exc: list[BaseException | None] = [None]
    phone_close_exc: list[BaseException | None] = [None]

    class _StubCameras:
        def __init__(self, _factory) -> None:
            pass

        def close(self) -> None:
            events.append("cameras")
            if cam_close_exc[0] is not None:
                raise cam_close_exc[0]

    class _StubPhone:
        def __init__(self, _host: str) -> None:
            pass

        def close(self) -> None:
            events.append("phone")
            if phone_close_exc[0] is not None:
                raise phone_close_exc[0]

    class _StubLink:
        def close(self) -> None:
            events.append("link")

    real_lazy = vision_mod.LazyCameras
    monkeypatch.setattr(server, "TcpLink", _StubLink)
    monkeypatch.setattr(vision_mod, "LazyCameras", _StubCameras)
    monkeypatch.setattr(phone_mod, "Phone", _StubPhone)

    # 1. Subcommand KeyboardInterrupt -> returns 130 (kills mutant C7) and tears down cleanly.
    with monkeypatch.context() as mp:
        mp.setattr(check, "phone_track", lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            rc = check.main(["phone-track"], out=io.StringIO())
        except KeyboardInterrupt:
            pytest.fail("check.main must catch KeyboardInterrupt and return 130")
    assert rc == 130
    assert server._robot is None
    assert events == ["cameras", "phone", "link"]

    # 2. KeyboardInterrupt in cameras.close() still closes phone and link before propagating.
    events.clear()
    cam_close_exc[0] = KeyboardInterrupt("ctrl-c during cameras.close")
    phone_close_exc[0] = None
    with monkeypatch.context() as mp:
        mp.setattr(check, "phone_track", lambda *_a, **_k: 0)
        with pytest.raises(KeyboardInterrupt, match="ctrl-c during cameras.close"):
            check.main(["phone-track"], out=io.StringIO())
    assert server._robot is None
    assert events == ["cameras", "phone", "link"]

    # 3. RuntimeError in cameras.close() + KeyboardInterrupt in phone.close() still closes link and propagates KI.
    events.clear()
    cam_close_exc[0] = RuntimeError("camera unplug")
    phone_close_exc[0] = KeyboardInterrupt("ctrl-c during phone.close")
    with monkeypatch.context() as mp:
        mp.setattr(check, "phone_track", lambda *_a, **_k: 0)
        with pytest.raises(KeyboardInterrupt, match="ctrl-c during phone.close"):
            check.main(["phone-track"], out=io.StringIO())
    assert server._robot is None
    assert events == ["cameras", "phone", "link"]

    # 4. BaseException in both cameras.close() and phone.close() still closes link and re-raises the FIRST one.
    events.clear()
    cam_close_exc[0] = KeyboardInterrupt("first interrupt")
    phone_close_exc[0] = KeyboardInterrupt("second interrupt")
    with monkeypatch.context() as mp:
        mp.setattr(check, "phone_track", lambda *_a, **_k: 0)
        with pytest.raises(KeyboardInterrupt, match="first interrupt"):
            check.main(["phone-track"], out=io.StringIO())
    assert server._robot is None
    assert events == ["cameras", "phone", "link"]

    # 5. CARBON-R28-1 witness: KeyboardInterrupt in RealCameras.__init__ wait_for_frames() via `check.main look`
    #    stops the started RealSense pipeline, tears down owned resources, and returns exit code 130.
    import sys
    from unittest import mock

    rs = mock.MagicMock()
    rs.pipeline.return_value.wait_for_frames.side_effect = KeyboardInterrupt("ctrl-c during RealSense start")
    events.clear()
    phone_close_exc[0] = None
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "pyrealsense2", rs)
        mp.setitem(sys.modules, "cv2", mock.MagicMock())
        mp.setattr(vision_mod, "LazyCameras", real_lazy)
        mp.setattr(server, "_robot", None)
        rc = check.main(["look", "--camera", "depth"], out=io.StringIO())
    assert rc == 130
    assert rs.pipeline.return_value.stop.called
    assert server._robot is None
    assert events == ["phone", "link"]


def test_phone_track_rejects_invalid_seconds_and_every() -> None:
    """NEON-R29-1: phone_track refuses negative/non-finite --seconds and non-positive/non-finite --every
    upfront without touching the robot (no infinite loop, no 0-sleep tight spin, no silent exit-0)."""

    class _SpyLink:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def call(self, method: str, **params):
            self.calls.append(method)
            raise AssertionError(f"robot should not be queried on invalid arguments, got {method}")

        def pause(self, seconds: float) -> None:
            raise AssertionError("pause should not be called on invalid arguments")

    class _SpyPhone:
        def new_origin(self) -> None:
            raise AssertionError("new_origin should not be called on invalid arguments")

        def pose(self):
            raise AssertionError("pose should not be called on invalid arguments")

    for bad_seconds in (-1.0, -1e-6, float("nan"), float("inf"), float("-inf")):
        link = _SpyLink()
        out = io.StringIO()
        assert check.phone_track(Robot(link, phone=_SpyPhone()), bad_seconds, 0.5, out) == 1
        assert "seconds" in out.getvalue().lower() and link.calls == [], (bad_seconds, out.getvalue())

    for bad_every in (0.0, -1.0, -1e-6, float("nan"), float("inf"), float("-inf")):
        link = _SpyLink()
        out = io.StringIO()
        assert check.phone_track(Robot(link, phone=_SpyPhone()), 1.0, bad_every, out) == 1
        assert "every" in out.getvalue().lower() and link.calls == [], (bad_every, out.getvalue())

    # CLI path through check.main refuses invalid flags cleanly with rc=1.
    for argv in (
        ["phone-track", "--seconds", "-1"],
        ["phone-track", "--seconds", "nan"],
        ["phone-track", "--seconds", "inf"],
        ["phone-track", "--every", "0"],
        ["phone-track", "--every", "-0.5"],
        ["phone-track", "--every", "nan"],
        ["phone-track", "--every", "inf"],
    ):
        out = io.StringIO()
        assert check.main(argv, Robot(_SpyLink(), phone=_SpyPhone()), out) == 1, argv

    # Valid single-shot seconds=0.0 still takes one reading and exits 0 cleanly.
    out = io.StringIO()
    assert check.phone_track(Robot(_Standing(NECK), phone=SimPhone(_Pose())), 0.0, 0.5, out) == 0
    assert "moved 0.000 m" in out.getvalue()


def test_on_floor_handles_overflow_pose_non_finite_neck_and_bad_shapes_over_live_tcp() -> None:
    """NEON-R29-2: _on_floor catches ValueError from base_on_floor so phone_track and coast_check never crash
    uncaught on valid finite wire poses that overflow float64 or on non-finite/invalid neck servo angles."""
    import json

    from skills.phone import _rear_camera

    inv_rear_t = np.linalg.inv(_rear_camera(NECK))[:3, 3]
    huge = np.eye(4, dtype=np.float64)
    for col in range(3):
        huge[0, col] = math.copysign(1.7e308, inv_rear_t[col] if inv_rear_t[col] != 0.0 else 1.0)
    huge[0, 3] = 1.7e308
    huge[1, 1] = 1.0
    col_major = [float(v) for v in huge.T.reshape(-1)]

    class _OverflowApp(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            for raw in self.rfile:
                req = json.loads(raw)
                reply = {
                    "id": req["id"],
                    "ok": True,
                    "tracking": "normal",
                    "age": 0.01,
                    "session": "s1",
                    "transform": col_major,
                }
                self.wfile.write((json.dumps(reply) + "\n").encode())
                self.wfile.flush()

    app = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _OverflowApp)
    app.daemon_threads = True
    threading.Thread(target=app.serve_forever, daemon=True).start()
    phone = Phone("127.0.0.1", app.server_address[1])
    try:
        # 1. phone_track fails closed (rc=1) instead of raising uncaught ValueError over live TCP.
        out = io.StringIO()
        assert check.phone_track(Robot(_Standing(NECK), phone=phone), 0.25, 0.25, out) == 1
        assert "base_on_floor produced a non-finite pose" in out.getvalue(), out.getvalue()

        # 2. coast_check fails closed (rc=1) without commanding any walk velocity.
        class _WalkableStanding(_Standing):
            def __init__(self) -> None:
                super().__init__(NECK)
                self.methods: list[str] = []

            def call(self, method: str, **params):
                self.methods.append(method)
                base = super().call(method, **params)
                return base | {"max_speed": [0.4, 0.2], "body": "legs"}

        walk_link = _WalkableStanding()
        coast_out = io.StringIO()
        assert check.coast_check(Robot(walk_link, phone=phone), 0.2, 0.5, coast_out) == 1
        assert "base_on_floor produced a non-finite pose" in coast_out.getvalue()
        assert "set_velocity" not in walk_link.methods
    finally:
        phone.close()
        app.shutdown()
        app.server_close()

    # 3. Non-finite / bool / string / non-mapping servos fail closed as (None, reason).
    robot = Robot(_Standing(NECK), phone=SimPhone(_Pose()))
    for bad in (float("nan"), float("inf"), float("-inf"), True, "0.0"):
        floor_p, reason_p = check._on_floor(robot, {"neck_pan": bad, "neck_tilt": 0.0})
        floor_t, reason_t = check._on_floor(robot, {"neck_pan": 0.0, "neck_tilt": bad})
        assert floor_p is None and "neck_pan" in reason_p, (bad, reason_p)
        assert floor_t is None and "neck_tilt" in reason_t, (bad, reason_t)
    for bad_servos in ("not-a-mapping", None, 123):
        floor_m, reason_m = check._on_floor(robot, bad_servos)  # type: ignore[arg-type]
        assert floor_m is None and "neck angles" in reason_m, (bad_servos, reason_m)

    # 4. Wrong-shape, non-numeric, and non-finite poses return (None, state) cleanly.
    for bad_pose in (np.eye(3), np.full((4, 4), "x", dtype=object), np.full((4, 4), np.nan)):

        class _BadPosePhone:
            last_pose = {"tracking": "normal", "age": 0.02}

            def pose(self, _p=bad_pose):
                return _p

        floor_b, state_b = check._on_floor(Robot(_Standing(NECK), phone=_BadPosePhone()), NECK)
        assert floor_b is None and state_b == "tracking normal, frame 0.02 s old", (bad_pose, state_b)


def test_reach_check_rejects_non_finite_target_without_warnings() -> None:
    """NEON-R29-I1: reach_check validates finite 3-vector targets upfront before querying the robot or invoking IK."""
    import warnings

    class _NoTouchLink:
        def call(self, method: str, **params):
            raise AssertionError(f"robot should not be called on non-finite target: {method}")

        def pause(self, seconds: float) -> None:
            raise AssertionError("pause should not be called")

    robot = Robot(_NoTouchLink())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bad in (
            np.array([float("inf"), 0.15, 0.04]),
            np.array([0.25, float("nan"), 0.04]),
            np.array([0.25, 0.15, float("-inf")]),
            np.array([0.25, 0.15]),
        ):
            out = io.StringIO()
            assert check.reach_check(robot, "left", bad, out) == 1
            assert "finite" in out.getvalue().lower(), (bad, out.getvalue())

        cli_out = io.StringIO()
        assert check.main(["reach", "--x", "inf", "--y", "0.15", "--z", "0.04"], robot, cli_out) == 1
        assert "finite" in cli_out.getvalue().lower()

