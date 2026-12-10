"""Commissioning checks a person runs by hand: each prints the number a line of docs/build.md section 8 asks for.

    python -m skills.check reach --x 0.30 --y 0.15 --z 0.04     C7, C7a: the open hand to a point, held for a ruler
    python -m skills.check locate --u 320 --v 240               C7a: where the depth camera puts a pixel
    python -m skills.check look --out logs/check                C7: one photo from every camera, in one process
    python -m skills.check phone-track --seconds 60             C9: how far the phone says the robot has moved
    python -m skills.check phone-status                         C7: the phone's thermal state, battery, mount and faces
    python -m skills.check coast                                C9: how far the legs walk on after a velocity hold

They drive the Robot the MCP tools drive, built the same way (the daemon's link, the cameras, the phone; TK1_SIM=1 for
the simulated robot), and send nothing a skill could not: arms move through the daemon's `set_arms`, inside the safety
supervisor's limits. Run them with no MCP client connected, since one process at a time can stream the cameras.
Before any of this existed these lines had no command behind them (Fable R4 R4-SN-6).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lowlevel.client import DaemonNotAnswering
from lowlevel.control import MIN_COMMAND
from lowlevel.daemon import VELOCITY_HOLD
from skills import kinematics
from skills.phone import base_on_floor
from skills.robot import (
    APPROACH,
    COAST,
    GRIP_OPEN,
    NECK,
    RAISE,
    TUCK,
    Outcome,
    Refused,
    Robot,
    _abortable,
    _parked_hint,
    _path_hits_arm,
    _path_hits_object,
    _transit_hits_arm,
    _transit_hits_object,
    carry_pose,
    reach,
    tuck_from_below_clear,
)
from spec.kinematics import link_transforms
from spec.robot import Side

CAMERAS = ("depth", "head", "eye_right", "left_wrist", "right_wrist", "rear")
"""What `look` offers on the real robot. The simulated robot has no wrist cameras."""
REACHED = 0.01
"""Metres. C7: 'arms reach where they are sent within 1 cm', by the arm's own joint readings."""
UP = np.array([0.0, 0.0, 1.0])


def reach_check(robot: Robot, side: Side, target: np.ndarray, out: Any, measured=input) -> int:
    """Bring the open hand down from above until the middle of the fixed jaw's end is on `target`, hold it there for
    a ruler, and go back up. Prints where the arm's own angles put that point."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        print("give finite --x, --y and --z coordinates", file=out)
        return 1
    try:
        result = _reach_and_measure(robot, side, target, out, measured)
    except KeyboardInterrupt:
        robot._hold()
        raise
    if isinstance(result, Outcome):
        if result.kind == "refused":
            reason = (result.data or {}).get("reason", result.detail)
            raise Refused(str(reason))
        print(f"FAIL: {result.detail}", file=out)
        return 1
    return result


@_abortable
def _reach_and_measure(
    robot: Robot,
    side: Side,
    target: np.ndarray,
    out: Any,
    measured: Any,
) -> int:
    """Under the skill baseline so any safety trip, stop, or Ctrl-C during parked-arm stowing or reaching ends
    reach_check immediately without prompting the operator (NEON-R10-4)."""
    status = robot.status()
    if status["behaviour"] != "stand":
        print("the robot is not standing still: run `python -m lowlevel.client stand` first", file=out)
        return 1
    if side in (status.get("held") or {}):
        print(f"the {side} hand holds something, and this opens it: place or release it first", file=out)
        return 1
    if side in robot._parked:
        if not robot._stow_empty_side(side, status):
            print(
                f"cannot stow the {side} arm without hitting an object it is parked beside; {_parked_hint(status)}",
                file=out,
            )
            return 1
        status = robot.status()
    other_side: Side = "right" if side == "left" else "left"
    ok_other, kind_other, avoid_obstacles, _other_angles, other_arm_pts = robot._other_arm_avoidance(side, status)
    if not ok_other:
        print(
            f"cannot plan reach with the {side} arm because the {other_side} arm's joint angles are unreadable",
            file=out,
        )
        return 1
    tip = kinematics.FIXED_JAW_TIP
    start = robot._arm_angles(side)
    at = reach(side, target, start, tip)
    plan = [None if at is None else reach(side, target + lift * UP, at, tip) for lift in (APPROACH + RAISE, APPROACH)]
    if at is None or None in plan:
        print(f"that point, or the way down to it from {(APPROACH + RAISE) * 100:.0f} cm above, is out of the arm's reach", file=out)
        return 1
    high, above = plan
    from_below = bool((link_transforms(start)[f"{side}_hand"] @ tip)[2] < target[2])
    tuck = robot._tuck(side)
    detour_tuck = carry_pose(side, start.get(f"{side}_wrist_roll", TUCK["wrist_roll"]))

    def _obs_transit_ok(a: dict[str, float], b: dict[str, float]) -> bool:
        if any(_transit_hits_object(side, a, b, sp, ow, oh, tip) for sp, ow, oh in avoid_obstacles):
            return False
        return not _transit_hits_arm(side, a, b, tip, other_arm_pts)

    def _obs_leg_ok(a: dict[str, float], b: dict[str, float]) -> bool:
        if any(
            _path_hits_object(side, a, b, sp, ow, oh, tip, r_pad=0.008, z_pad=0.008)
            for sp, ow, oh in avoid_obstacles
        ):
            return False
        return not _path_hits_arm(side, a, b, other_arm_pts)

    if from_below:
        torso_ok = tuck_from_below_clear(side, start, tip) and kinematics.transit_clear(side, tuck, high, tip)
        other_ok = tuck_from_below_clear(
            side, start, tip, extra_obstacles=avoid_obstacles, other_arm_pts=other_arm_pts
        ) and _obs_transit_ok(tuck, high)
    else:
        direct_torso = kinematics.transit_clear(side, start, high, tip)
        detour_torso = kinematics.transit_clear(side, start, detour_tuck, tip) and kinematics.transit_clear(
            side, detour_tuck, high, tip
        )
        torso_ok = direct_torso or detour_torso
        other_ok = (direct_torso and _obs_transit_ok(start, high)) or (
            detour_torso and _obs_transit_ok(start, detour_tuck) and _obs_transit_ok(detour_tuck, high)
        )
    if (
        kinematics.path_in_torso(side, high, above, tip)
        or kinematics.path_in_torso(side, above, at, tip)
        or not torso_ok
    ):
        print(
            f"that point, or the way down to it from {(APPROACH + RAISE) * 100:.0f} cm above, "
            "passes too close to the torso or head",
            file=out,
        )
        return 1
    if not (other_ok and _obs_leg_ok(high, above) and _obs_leg_ok(above, at)):
        if kind_other == "parked":
            print(
                f"that reach with the {side} arm would clip the parked {other_side} arm or obstacle; {_parked_hint(status)}",
                file=out,
            )
        else:
            print(
                f"that reach with the {side} arm would clip the {other_side} arm or what it holds",
                file=out,
            )
        return 1
    robot._send("set_servos", angles={f"{side}_gripper": GRIP_OPEN})
    if from_below:
        robot._tuck_from_below(side, tip, avoid_obstacles=avoid_obstacles, other_arm_pts=other_arm_pts)  # as pick does: a hand below the point comes up folded, clear of a table
    robot._transit_arm(side, high, tip)
    robot._move_arm(side, above, 1.5)
    robot._move_arm(side, at, 1.5)
    got = robot._arm_angles(side)
    point = (link_transforms(got)[f"{side}_hand"] @ tip)[:3]
    miss = float(np.linalg.norm(point - target))
    print(f"asked:   x {target[0]:.3f}, y {target[1]:.3f}, z {target[2]:.3f} m for the middle of the {side} fixed jaw's end", file=out)
    print(f"reached: x {point[0]:.3f}, y {point[1]:.3f}, z {point[2]:.3f} m by the arm's own angles, {miss * 1000:.1f} mm off", file=out)
    for name in sorted(at):
        print(f"  {name}: sent {math.degrees(at[name]):7.2f}, reads {math.degrees(got[name]):7.2f} degrees", file=out)
    measured("Measure from the middle of the fixed jaw's end, then press Enter: the hand goes back up. ")
    robot._move_arm(side, above, 1.5)
    robot._transit_arm(side, high, tip)
    verdict = "PASS" if miss <= REACHED else "FAIL"
    print(f"{verdict}: the joints put the jaw {miss * 1000:.1f} mm from the point, against {REACHED * 1000:.0f} mm", file=out)
    return 0 if miss <= REACHED else 1


def locate_check(robot: Robot, u: float, v: float, out: Any) -> int:
    outcome = robot.locate(u, v)
    print(outcome.detail if outcome.data is None else "x {x:.3f}, y {y:.3f}, z {z:.3f} m".format(**outcome.data), file=out)
    return 0 if outcome.ok else 1


def look_check(robot: Robot, cameras: list[str], folder: Path | None, out: Any) -> int:
    """One photo from each camera, all opened in this one process as the MCP server opens them."""
    failed = 0
    for name in cameras:
        try:
            image = robot.look(name)
        except DaemonNotAnswering:
            raise
        except (RuntimeError, OSError, ValueError) as error:
            print(f"{name}: FAILED: {error}", file=out)
            failed += 1
            continue
        line = f"{name}: {image.shape[1]} x {image.shape[0]}, mean brightness {image.mean():.0f} of 255"
        if folder is not None:
            from PIL import Image

            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(folder / f"{name}.png")
            line += f", saved {folder / name}.png"
        print(line, file=out)
    return 1 if failed else 0


def _on_floor(robot: Robot, servos: Mapping[str, float]) -> tuple[tuple[float, float, float] | None, str]:
    """Where the phone puts the base, as walk_to reads it, and what the phone said about the frame it came from."""
    try:
        pose = robot.phone.pose()
    except DaemonNotAnswering:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        return None, str(error)
    said = getattr(robot.phone, "last_pose", None) or {}
    age = said.get("age")
    try:  # the phone's own number: a bool, or an integer past a float's range, is not an age (tk1-skills-5 R5-2)
        old = f", frame {float(age):.2f} s old" if isinstance(age, (int, float)) and not isinstance(age, bool) else ""
    except OverflowError:
        old = ""
    state = f"tracking {said.get('tracking', 'normal')}" + old
    if pose is None or not isinstance(pose, np.ndarray) or pose.shape != (4, 4):
        return None, state
    try:
        if not np.all(np.isfinite(pose)):
            return None, state
    except TypeError:
        return None, state
    if not isinstance(servos, Mapping) or not all(name in servos for name in NECK):
        return None, "no current reading of the neck angles, so the phone's pose cannot be carried to the base"
    try:
        return base_on_floor(pose, servos), state
    except ValueError as error:
        return None, str(error)


def phone_status(robot: Robot, out: Any) -> int:
    """Print the phone's thermal state, battery, mount and faces count (C7 tethered session check)."""
    if robot.phone is None:
        print("no phone is on the head", file=out)
        return 1
    try:
        info = robot.phone.status()
    except DaemonNotAnswering:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        print(f"FAIL: {error}", file=out)
        return 1
    thermal = str(info.get("thermal", "unknown"))
    battery = info.get("battery")
    batt = str(battery)
    if isinstance(battery, (int, float)) and not isinstance(battery, bool):
        try:
            battery_val = float(battery)
        except OverflowError:
            battery_val = math.nan
        if math.isfinite(battery_val):
            batt = f"{battery_val * 100:.0f}%"
    mount = info.get("mount", "unknown")
    raw_faces = info.get("faces")
    faces = len(raw_faces) if isinstance(raw_faces, (list, tuple)) else 0
    print(f"thermal: {thermal}, battery: {batt}, mount: {mount}, faces: {faces}", file=out)
    if thermal not in ("nominal", "fair"):
        print(f"FAIL: phone thermal state is {thermal} (C7 requires nominal or fair)", file=out)
        return 1
    return 0


def phone_track(robot: Robot, seconds: float, every: float, out: Any) -> int:
    """Print how far the base has moved since the first reading, by the phone's tracking, in that reading's frame."""
    if not (math.isfinite(seconds) and seconds >= 0.0):
        print("give finite --seconds >= 0", file=out)
        return 1
    if not (math.isfinite(every) and every > 0.0):
        print("give finite --every > 0", file=out)
        return 1
    if robot.phone is None:
        print("no phone is on the head", file=out)
        return 1
    status = robot.status()
    if hasattr(robot.phone, "new_origin"):
        robot.phone.new_origin()  # the track counts from the ARKit world its first pose is in
    began, origin, moved, readings, missing = status["time"], None, None, 0, 0
    while True:
        floor, state = _on_floor(robot, status["servos"])
        readings += 1
        clock = f"{status['time'] - began:6.1f} s"
        if floor is None:
            missing += 1
            moved = None
            print(f"{clock}  no pose: {state}", file=out)
        else:
            origin = origin or floor
            (x0, y0, heading0), (x, y, heading) = origin, floor
            c, s = math.cos(heading0), math.sin(heading0)
            ahead, left = c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)
            turned = math.degrees((heading - heading0 + math.pi) % (2.0 * math.pi) - math.pi)
            moved = f"moved {math.hypot(ahead, left):.3f} m ({ahead:+.3f} ahead, {left:+.3f} left), turned {turned:+.1f} degrees"
            print(f"{clock}  {moved}, {state}", file=out)
        if status["time"] - began >= seconds:
            break
        status = robot._wait(every)
    if moved is None:
        print(f"FAIL: no pose at the end; {missing} of {readings} readings had none", file=out)
        return 1
    print(f"{moved} since the first reading; {missing} of {readings} readings had no pose", file=out)
    return 0


def coast_check(robot: Robot, speed: float, seconds: float, out: Any) -> int:
    """Walk ahead at `speed` for `seconds`, then stop sending, as a stalled walk_to does, and print the furthest the phone
    saw the legs walk on after the daemon's velocity hold ran out against COAST in skills/robot.py, metres. Taped
    from a standstill the walk's slow start hid the coast, and read as negative (Neon re-check 2026-12-02, tk1-skills-12
    F2); read where the legs came to rest, a rock back as they stood hid half of it (tk1-skills-13 F2). It walks only on
    the phone's pose and ends with the velocity zeroed (tk1-skills-13 F1), standing unless a stop or a trip ended it,
    which it leaves as it is (tk1-skills-14 F1)."""
    if robot.phone is None:
        print("no phone is on the head: the coast is read by its tracking", file=out)
        return 1
    if not (math.isfinite(speed) and math.isfinite(seconds) and speed > 0.0 and seconds > 0.0):
        print("give --speed and --seconds above 0", file=out)
        return 1
    if speed < MIN_COMMAND:
        print(f"give --speed at least {MIN_COMMAND:.2f} m/s (slower commands are zeroed by the controller)", file=out)
        return 1
    status = robot.status()
    top = list(status.get("max_speed") or (0.0, 0.0))
    if not any(top):
        print(f"the robot is on its {status.get('body', 'stand')} and cannot walk", file=out)
        return 1
    if not top[1] > 0.0:
        print("a wheeled base ramps down at Wheels.ACCELERATION and walk_to allows for that: COAST is the legs'", file=out)
        return 1
    if speed > top[0]:  # the daemon clamps to its top speed, and the reading would name a speed it never walked
        print(f"give --speed at most {top[0]:.2f} m/s, the legs' top speed", file=out)
        return 1
    if hasattr(robot.phone, "new_origin"):
        robot.phone.new_origin()
    began, origin = status["time"], None

    def ahead(status: dict[str, Any]) -> float | None:
        nonlocal origin
        floor, state = _on_floor(robot, status["servos"])
        if floor is None:
            print(f"{status['time'] - began:6.1f} s  no pose: {state}", file=out)
            return None
        origin = origin or floor
        (x0, y0, heading0), (x, y, _) = origin, floor
        return math.cos(heading0) * (x - x0) + math.sin(heading0) * (y - y0)

    if ahead(status) is None:
        print("FAIL: no pose from the phone, so it did not walk", file=out)
        return 1
    result = _coast_and_stand(robot, speed, seconds, ahead, out)
    if isinstance(result, Outcome):  # a stop or a trip while it ran: left as it is, never stood back up
        print(f"FAIL: {result.detail}", file=out)
        return 1
    return result


@_abortable
def _coast_and_stand(robot: Robot, speed: float, seconds: float, ahead: Any, out: Any) -> int:
    """Under the skill baseline, so a stop or a trip while it runs ends it: its stand after once let the stand clear an
    operator's stop or a fault mid-walk and power every joint again (Neon re-check 2026-12-02, tk1-skills-14 F1)."""
    robot.status()
    refused = robot._ensure_walking()
    if refused:
        print(f"did not walk: {refused}", file=out)
        return 1
    try:
        code = _coast(robot, speed, seconds, ahead, out)
    finally:
        robot.link.call("set_velocity")
    robot.status()  # a stop or trip since the start raises Stopped here, before the stand could clear it
    stood = robot.stand()
    if not stood.ok:
        print(f"FAIL: it did not stand after: {stood.detail}", file=out)
        return 1
    return code


def _coast(robot: Robot, speed: float, seconds: float, ahead: Any, out: Any) -> int:
    status = robot.status()
    began, sent, track = status["time"], status["time"], []
    while status["time"] - began < seconds:
        sent = status["time"]
        reply = robot.link.call("set_velocity", forward=speed, sideways=0.0, turn=0.0)
        if isinstance(reply, dict) and reply.get("ok") is False:
            print(f"stopped: {reply.get('reason')}", file=out)
            return 1
        where = ahead(status)
        if where is None:
            print("FAIL: the phone lost its pose while the legs walked; stopped them. Run it again", file=out)
            return 1
        track.append((status["time"], where))
        status = robot._wait(0.1, since=status)
    ends = sent + VELOCITY_HOLD
    while status["time"] < ends + 3.0:  # until the legs stand: the peak may come before a rock back
        where = ahead(status)
        if where is None:
            print("FAIL: the phone gave no pose while the legs came to a stop; run it again", file=out)
            return 1
        track.append((status["time"], where))
        if status["time"] > ends and status.get("behaviour") == "stand":
            break
        status = robot._wait(0.1, since=status)
    before = [p for p in track if p[0] <= ends]
    after = [p for p in track if p[0] > ends]
    if not before or not after:
        print("FAIL: no pose either side of the end of the velocity hold; run it again", file=out)
        return 1
    (t0, x0), (t1, x1) = before[-1], after[0]
    at_end = x0 + (x1 - x0) * (ends - t0) / max(t1 - t0, 1e-6)
    coast = max(x for _, x in after) - at_end
    print(f"walked on {coast:.3f} m after the velocity hold ran out, at {speed:.2f} m/s (COAST is {COAST:.3f} m)", file=out)
    if coast > COAST:
        print(f"FAIL: set COAST in skills/robot.py to {math.ceil(coast * 100.0) / 100.0:.2f}", file=out)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m skills.check", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    arm = commands.add_parser("reach", help="send the open hand to a point in the robot's frame and hold it there")
    arm.add_argument("--side", choices=("left", "right"), default=None, help="default: the side the point is on")
    for axis in ("x", "y", "z"):
        arm.add_argument(f"--{axis}", type=float, required=True, help="metres: x ahead, y left, z above the hips")
    pixel = commands.add_parser("locate", help="the 3D point at a pixel of the depth camera's photo")
    pixel.add_argument("--u", type=float, required=True)
    pixel.add_argument("--v", type=float, required=True)
    photo = commands.add_parser("look", help="one photo from each camera, with its size and brightness")
    photo.add_argument("--camera", nargs="+", default=list(CAMERAS), help=f"default: {' '.join(CAMERAS)}")
    photo.add_argument("--out", type=Path, default=None, help="a folder to save <camera>.png in")
    track = commands.add_parser("phone-track", help="the base's displacement by the phone's tracking, as it moves")
    track.add_argument("--seconds", type=float, default=60.0)
    track.add_argument("--every", type=float, default=0.5)
    commands.add_parser("phone-status", help="the phone's thermal state, battery, mount and faces count (C7)")
    coast = commands.add_parser("coast", help="how far the legs walk on once a velocity hold runs out, by the phone")
    coast.add_argument("--speed", type=float, default=0.3, help="m/s ahead")
    coast.add_argument("--seconds", type=float, default=2.0, help="how long to walk before the hold runs out")
    return parser


def main(argv: list[str] | None = None, robot: Robot | None = None, out: Any = None, measured=input) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout if out is None else out
    owned: tuple[Any, Robot] | None = None
    try:
        if robot is None:
            from mcp_server import server  # the Robot the tools drive: this checks that one

            robot, created = server._acquire_robot()
            if created:
                owned = (server, robot)
        if args.command == "reach":
            side: Side = args.side or ("left" if args.y >= 0.0 else "right")
            return reach_check(robot, side, np.array([args.x, args.y, args.z]), out, measured)
        if args.command == "locate":
            return locate_check(robot, args.u, args.v, out)
        if args.command == "look":
            return look_check(robot, args.camera, args.out, out)
        if args.command == "coast":
            return coast_check(robot, args.speed, args.seconds, out)
        if args.command == "phone-status":
            return phone_status(robot, out)
        return phone_track(robot, args.seconds, args.every, out)
    except DaemonNotAnswering as error:
        print(f"{error}. Is the daemon running? (sudo systemctl start tk1-daemon)", file=sys.stderr)
        return 2
    except Refused as error:
        print(f"the robot refused a command: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        if owned is not None:
            owned_server, owned_robot = owned
            with owned_server._robot_lock:
                if owned_server._robot is owned_robot:
                    owned_server._robot = None
            owned_server._close_resources(owned_robot.cameras, owned_robot.phone, owned_robot.link)


if __name__ == "__main__":
    raise SystemExit(main())
