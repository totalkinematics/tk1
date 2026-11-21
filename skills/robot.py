"""The skills: what the robot can be asked to do in one sentence.

Each skill is a bounded action with its limits written here in code. The MCP tools are thin wrappers
over these methods. Time is always the robot's own clock from `status`, so the same code paces itself
correctly on the real robot and on a simulation that runs faster than real time.
"""

from __future__ import annotations

import contextlib
import functools
import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from lowlevel.client import RobotLink
from lowlevel.control import (
    ARM_JOINTS,
    RAMP_SECONDS,
    RAMPING,
    START_SPEED,
    START_TURN,
    STEPPING,
)
from lowlevel.safety import LIMITS, WAKING
from skills import kinematics
from skills.phone import PhoneLike, base_on_floor
from skills.vision import Cameras, CameraUnavailable, pixel_to_base
from spec.robot import Side

WALK_SPEED = 0.3
ARRIVED = 0.08
MAX_WALK_DISTANCE = 2.0
TRAVEL_MARGIN = 0.3
"""walk_to stops once the speeds it has commanded add up to the goal distance plus this, metres, whatever its position
reading says. A frozen phone pose reads as 'not moved' and would otherwise walk on to the deadline: 6.4 m on a 2 m
call (Fable R3 R3-SN-7)."""
MAX_TURN = math.radians(90.0)
OBSTACLE_DISTANCE = 0.4
REAR_CAMERA_AHEAD = 0.10
"""The phone's rear camera sits this far in front of the robot's back panel, metres."""
PAYLOAD_KG = 0.5
GRIP_OPEN, GRIP_CLOSED = 1.2, 0.05
GRIP_SQUEEZE = 0.1
JAW_MOVED = 0.1
"""Radians the jaw must close from its open reading before contact counts. The widest object the gripper takes, 7 cm,
meets the jaws at about 0.95 rad, 0.25 rad inside GRIP_OPEN, so a real grasp always passes; a jaw that ignores its
goals (limp, or a dead servo) stays where it was and would otherwise read as holding (Fable R3 R3-SW-5)."""
GRIP_SETTLE = 0.01
"""A gripper reading counts as settled once two readings 0.1 s apart agree within this many radians. One reading taken
straight after a command can predate it: the servo bus reads each servo in turn."""


def grip_holds(measured: float, target: float) -> bool:
    """Whether an object holds the gripper off its commanded target. A servo that reached its target holds nothing."""
    return measured - target >= GRIP_SQUEEZE / 2
"""Radians past the measured contact angle that a gripper holds during a carry. Holding at GRIP_CLOSED would leave the
servo pushing at stall against the object for the whole carry, near 2.7 A on the 12 V servo rail."""
APPROACH = 0.08
"""How far above the object the open hand stops before coming down onto it, metres."""
LIFT = 0.06
RAISE = 0.06
TUCK = {"shoulder_pitch": 0.6, "shoulder_roll": 0.15, "arm_yaw": 0.0, "elbow": -2.0, "wrist_roll": 0.0}
"""Forearm folded up in front of the chest. Passing through it brings a hanging hand up without swinging it
under the edge of a table the robot stands at."""
CARRY_TOLERANCE = 0.05
"""rad. An arm this close to its carry pose on every joint is not moved again before a walk."""


def carry_pose(side: Side, wrist_roll: float = 0.0) -> dict[str, float]:
    """The arm folded to the body for walking with something in the hand: TUCK's shoulder, arm yaw and elbow angles,
    with the wrist roll left where the grasp put it so the object stays upright.

    Walking with the arm as pick leaves it moved the centre of mass 14 mm forward and tripped ankle pitch at 57 s
    with 0.5 kg in the hand, against 117 s empty; folded, about 102 s (Fable R1 actuation re-run, R1L-1).
    """
    mirror = {"shoulder_roll": -1.0, "arm_yaw": -1.0} if side == "right" else {}
    pose = {f"{side}_{name}": angle * mirror.get(name, 1.0) for name, angle in TUCK.items() if name != "wrist_roll"}
    pose[f"{side}_wrist_roll"] = wrist_roll
    return pose
DROP = 0.01
"""place lets go this far above the spot, so the object is not pressed into the surface."""
MIN_WIDTH, MAX_WIDTH = 0.01, 0.07
HAND_PITCH = np.radians(15.0)
"""The gripper comes in this far below level, the most the arm allows across the whole reach at a 0.55 m table."""
POLL = 0.1


def reach(
    side: Side, target: np.ndarray, start: dict[str, float], grip: np.ndarray = kinematics.GRIP_OFFSET
) -> dict[str, float] | None:
    """Arm angles that put the grip point on `target` with the hand coming in nearly level and the jaws closing
    horizontally, or None when the arm cannot. `start` is the arm's current pose; the answer stays near it."""
    away = target - kinematics.shoulder(side)
    away[2] = 0.0
    level = away / max(float(np.linalg.norm(away)), 1e-6)
    pointing = np.cos(HAND_PITCH) * level - np.sin(HAND_PITCH) * np.array([0.0, 0.0, 1.0])
    wrist = f"{side}_wrist_roll"
    roll = start.get(wrist, 0.0)
    for _ in range(4):
        angles = kinematics.solve(side, target, start | {wrist: roll}, pointing, grip=grip)
        if angles is None:
            return None
        flat = kinematics.level_jaws(side, angles | {wrist: roll})
        if abs(flat - roll) < 0.01:
            return angles | {wrist: roll}
        roll, start = flat, start | angles
    return None


def grasp_plan(
    side: Side, target: np.ndarray, width: float, start: dict[str, float]
) -> list[dict[str, float]] | None:
    """High over the object, just above it, around it, and lifted. Coming down from above keeps the hand clear of
    the table edge and out of the space near the shoulder that the folded arm cannot reach."""
    grip = kinematics.aim(width)
    grasp = reach(side, target, start, grip)
    if grasp is None:
        return None
    up = np.array([0.0, 0.0, 1.0])
    plan = [
        reach(side, target + (APPROACH + RAISE) * up, grasp, grip),
        reach(side, target + APPROACH * up, grasp, grip),
        grasp,
        reach(side, target + LIFT * up, grasp, grip),
    ]
    return None if any(step is None for step in plan) else plan  # type: ignore[return-value]


def place_plan(
    side: Side, target: np.ndarray, width: float, start: dict[str, float]
) -> list[dict[str, float]] | None:
    """Above the spot and down onto it, holding an object `width` wide; `target` is where its centre should go."""
    held = kinematics.held(width)
    down = reach(side, target, start, held)
    above = None if down is None else reach(side, target + np.array([0.0, 0.0, LIFT]), down, held)
    return None if above is None or down is None else [above, down]


@dataclass(frozen=True)
class Outcome:
    ok: bool
    detail: str
    data: dict[str, Any] | None = None


NECK = ("neck_pan", "neck_tilt")
"""Servos whose angles place the head cameras. Without current readings of both, a pixel cannot be placed."""


def _not_finite(**values: float) -> str | None:
    """Why a skill must refuse its arguments, or None. NaN compares False with every limit, so it would pass them all."""
    for name, value in values.items():
        if not math.isfinite(float(value)):
            return f"{name} is not a finite number"
    return None


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Stopped(Exception):
    """The robot stopped while a skill was running: a stop, an e-stop, any trip, or a stand from elsewhere."""


class Refused(Exception):
    """The daemon refused a command a skill depends on, so the skill cannot go on as planned."""


class Cancelled(Exception):
    """The tool call running this skill was cancelled by the client."""


ARM_NAMES = frozenset(j.name for j in ARM_JOINTS)


def _abortable(skill):
    """Run a skill so that anything that stops the robot while it runs ends it with a failed Outcome.

    MCP tools run on worker threads over one Robot. The skill's first status read records the daemon's stop count,
    its epoch (which changes on every trip and every stand) and whether the robot was running. A later read that sees
    either counter change, or a running robot no longer running, raises Stopped. A refused command raises Refused. A
    cancelled tool call raises Cancelled, after which the robot holds where it is. The baseline is per thread, so a
    get_status on another thread is never affected.
    """

    @functools.wraps(skill)
    def run(self: Robot, *args, **kwargs):
        if getattr(self._skill, "base", None) is not None:  # nested (turn calls walk_to): the outer call owns it
            return skill(self, *args, **kwargs)
        self._skill.base = {}
        try:
            self.status()  # the baseline, read before the skill sends anything
            return skill(self, *args, **kwargs)
        except Stopped as why:
            return Outcome(False, f"stopped: {why}. Call stand to go on")
        except Refused as why:
            return Outcome(False, f"the robot refused a command: {why}")
        except Cancelled:
            self._skill.base = None
            self._skill.cancel = None
            self._hold()
            return Outcome(False, "cancelled: the robot holds where it is")
        finally:
            self._skill.base = None

    return run


class Robot:
    def __init__(
        self, link: RobotLink, cameras: Cameras | None = None, phone: PhoneLike | None = None
    ) -> None:
        self.link = link
        self.cameras = cameras
        self.phone = phone
        self._skill = threading.local()  # what each hand holds lives in the daemon (status 'held'), R3-SW-6

    def status(self) -> dict[str, Any]:
        cancel = getattr(self._skill, "cancel", None)
        if cancel is not None and cancel.is_set():
            raise Cancelled
        status = self.link.call("status")
        base = getattr(self._skill, "base", None)
        if base is not None and isinstance(status, dict):
            if not base:
                base.update(
                    stop_count=status.get("stop_count"),
                    epoch=status.get("epoch"),
                    running=status.get("safety") == "running",
                )
            elif status.get("stop_count") != base["stop_count"]:
                raise Stopped("a stop was requested while it ran")
            elif base["epoch"] is not None and status.get("epoch") != base["epoch"]:
                fault = status.get("fault") or "a stand from elsewhere"
                raise Stopped(f"the robot was stopped or stood up again while it ran ({fault})")
            elif base["running"] and status.get("safety") != "running":
                raise Stopped(f"the robot stopped while it ran ({status.get('fault')})")
        return status

    @contextlib.contextmanager
    def cancel_on(self, event: threading.Event):
        """While this block runs on this thread, setting `event` ends the running skill (see Cancelled)."""
        self._skill.cancel = event
        try:
            yield
        finally:
            self._skill.cancel = None

    def _send(self, method: str, **params: Any) -> Any:
        """Send a command a skill depends on. A refusal raises Refused instead of being ignored."""
        reply = self.link.call(method, **params)
        if isinstance(reply, dict) and reply.get("ok") is False:
            raise Refused(reply.get("reason") or method)
        return reply

    def _hold(self) -> None:
        """Best effort after a cancelled tool call: stop walking and hold the arms where they are."""
        try:
            self.link.call("set_velocity")
            joints = self.status().get("joints", {})
            arms = {name: joint["angle"] for name, joint in joints.items() if name in ARM_NAMES}
            if arms:
                self.link.call("set_arms", angles=arms)
        except Exception:
            pass  # the robot keeps what it was last told; stop is always available

    def _wait(self, seconds: float) -> dict[str, Any]:
        """Block for `seconds` of robot time and return the status at the end."""
        status = self.status()
        end = status["time"] + seconds
        while status["time"] < end:
            self.link.pause(end - status["time"])
            status = self.status()
        return status

    def _settled_grip(self, gripper: str, timeout: float = 1.0) -> float | None:
        """The gripper's angle once two readings 0.1 s apart agree, or None if it still moves after `timeout`."""
        status = self.status()
        start, last = status["time"], status["servos"].get(gripper)
        while status["time"] - start < timeout:
            status = self._wait(0.1)
            now = status["servos"].get(gripper)  # absent while the servo gives no current reading
            if now is not None and last is not None and abs(now - last) <= GRIP_SETTLE:
                return now
            last = now
        return None

    def show_face(self, expression: str, text: str = "") -> Outcome:
        if self.phone is None:
            return Outcome(False, "no phone is on the head")
        try:
            self.phone.face(expression, text)
        except (OSError, RuntimeError, ValueError) as failure:
            return Outcome(False, f"the phone did not take it: {failure}")
        return Outcome(True, f"showing {expression}" + (f" with '{text}'" if text else ""))

    @_abortable
    def point_head(self, pan_degrees: float, tilt_degrees: float) -> Outcome:
        """Turn the head: pan left positive, tilt down positive. Limited to the neck's range."""
        bad = _not_finite(pan_degrees=pan_degrees, tilt_degrees=tilt_degrees)
        if bad:
            return Outcome(False, bad)
        reply = self.link.call(
            "set_servos",
            angles={"neck_pan": math.radians(pan_degrees), "neck_tilt": math.radians(tilt_degrees)},
        )
        if not reply["ok"]:
            return Outcome(False, reply["reason"])
        self._wait(0.8)
        pan, tilt = (math.degrees(reply["applied"][name]) for name in ("neck_pan", "neck_tilt"))
        return Outcome(True, f"head at pan {pan:.0f}, tilt {tilt:.0f} degrees", {"pan": pan, "tilt": tilt})

    def stop(self) -> Outcome:
        reply = self.link.call("stop")
        if not (isinstance(reply, dict) and reply.get("ok")):
            return Outcome(False, f"the daemon did not confirm the stop: {reply}")
        return Outcome(True, "every actuator is damped")

    @_abortable
    def stand(self) -> Outcome:
        base = self._skill.base
        since = base.get("stop_count")
        guard = {"stop_count": since} if isinstance(since, int) else {}  # the daemon refuses if a stop came since
        reply = self.link.call("stand", **guard)
        if not reply["ok"] and reply["reason"] == STEPPING:
            self.link.call("set_velocity")  # the loop takes the stand hold itself once both feet are down
            status = self.status()
            deadline = status["time"] + LIMITS.still_timeout
            while status.get("behaviour") == "walk" and status["time"] < deadline:
                status = self._wait(POLL)
            # standing now, this changes nothing; still walking, it refuses and names the stillness gate (NOT_STILL)
            reply = self.link.call("stand", **guard)
        if not reply["ok"] and reply["reason"].startswith(WAKING):
            self._wait(0.2)  # the daemon re-armed actuators after a power-clear; real ones answer a little late
            reply = self.link.call("stand", **guard)
        if not reply["ok"]:
            return Outcome(False, f"cannot stand: {reply['reason']}")
        if "epoch" in reply:  # this stand's own reset moved the epoch: watch for changes from here
            base.update(epoch=reply["epoch"], running=True)
        self._wait(2.5)  # a trip during the wait now ends the skill instead of reporting 'standing'
        return Outcome(True, "standing")

    def _ensure_walking(self) -> str | None:
        status = self.status()
        if not any(status["max_speed"]):
            return f"the robot is on its {status['body']} and cannot move"
        if status["safety"] != "running" or status["behaviour"] == "idle":
            return f"the robot is not standing ({status['fault'] or 'idle'}). Call stand first."
        if status["behaviour"] != "walk":
            reply = self.link.call("walk")
            if not reply["ok"] and reply["reason"] == RAMPING:
                self._wait(RAMP_SECONDS)  # the legs took the stand hold a moment ago: let its ramp finish
                reply = self.link.call("walk")
            if not reply["ok"]:
                return reply["reason"]
        return None

    def _path_blocked(self) -> float | None:
        """Distance to the nearest thing in the corridor ahead, if it is closer than the stop distance."""
        if self.cameras is None:
            return None
        depth, _ = self.cameras.depth()
        height, width = depth.shape
        corridor = depth[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3]
        if np.all(np.isnan(corridor)):
            return None
        nearest = float(np.nanpercentile(corridor, 2))
        return nearest if nearest < OBSTACLE_DISTANCE else None

    @_abortable
    def walk_to(self, forward: float, left: float = 0.0, heading_degrees: float = 0.0) -> Outcome:
        """Walk to a point given in the robot's current frame, then face `heading_degrees` relative to the start."""
        bad = _not_finite(forward=forward, left=left, heading_degrees=heading_degrees)
        if bad:
            return Outcome(False, bad)
        distance = math.hypot(forward, left)
        if not distance <= MAX_WALK_DISTANCE:  # written to fail closed: NaN compares False
            return Outcome(
                False, f"{distance:.1f} m is more than the {MAX_WALK_DISTANCE:.0f} m allowed per call"
            )
        before = self.status()
        if any(before.get("max_speed") or ()) and before.get("safety") == "running" and before.get("behaviour") != "idle":
            self._fold_held_arms(before)  # a hand holding something walks with its arm folded to the body (R1L-1)
        refused = self._ensure_walking()
        if refused:
            return Outcome(False, refused)
        status = self.status()
        start_yaw, last_time = status["yaw"], status["time"]
        # Legs step sideways; a wheeled base cannot, so it turns toward the goal and drives.
        holonomic = status["max_speed"][1] > 0.0
        position = np.zeros(2)
        goal = np.array([forward, left])
        deadline = status["time"] + distance / (0.5 * WALK_SPEED) + 8.0
        origin = self._on_floor(status["servos"])
        if origin is None and start_yaw is None:
            return Outcome(False, "no heading from the IMU, so the robot cannot steer. Check get_status")
        # Obstacles are checked the way the robot is driving: ahead going forward, behind backing up.
        moving = math.copysign(1.0, forward) if abs(forward) > 0.05 else 0.0
        commanded_travel = 0.0
        blind = 0.0  # seconds steered on commanded speeds although the walk began on the phone's tracking
        while True:
            try:
                blocked = (
                    self._path_blocked() if moving > 0.0 else self._behind_blocked() if moving < 0.0 else None
                )
            except CameraUnavailable as error:
                self.link.call("set_velocity")
                return Outcome(
                    False,
                    f"stopped: {error}, so the way ahead cannot be checked",
                    {"travelled": position.tolist()},
                )
            if blocked is not None:
                self.link.call("set_velocity")
                return Outcome(
                    False,
                    f"stopped: something is {blocked:.2f} m {'ahead' if forward > 0 else 'behind'}",
                    {"travelled": position.tolist()},
                )
            status = self._wait(POLL)
            if status["safety"] != "running":
                return Outcome(
                    False,
                    f"stopped by the safety supervisor: {status['fault']}",
                    {"travelled": position.tolist()},
                )
            if status.get("loop_overloaded"):  # SN2-3: the gait cannot keep time; stop and stand
                self.link.call("set_velocity")
                settled = self.stand()
                then = "" if settled.ok else f", then {settled.detail}"
                return Outcome(
                    False,
                    "stopped: the control loop is overloaded and cannot keep the gait's time "
                    f"({status.get('loop_missed_periods')} control periods missed so far){then}",
                    {"travelled": position.tolist()},
                )
            dt, last_time = status["time"] - last_time, status["time"]
            commanded_travel += dt * float(np.linalg.norm((status.get("velocity_command") or [0.0, 0.0])[:2]))
            if commanded_travel > distance + TRAVEL_MARGIN:
                self.link.call("set_velocity")
                return Outcome(
                    False,
                    f"stopped: it was told to travel {commanded_travel:.1f} m for a {distance:.1f} m goal, so its "
                    "position reading cannot be trusted (the phone's tracking may have stalled). Look again",
                    {"travelled": position.tolist()},
                )
            measured = self._on_floor(status["servos"]) if origin is not None else None
            if measured is not None and origin is not None:
                (x0, y0, heading0), (x, y, heading) = origin, measured
                c0, s0 = math.cos(heading0), math.sin(heading0)
                position = np.array([c0 * (x - x0) + s0 * (y - y0), -s0 * (x - x0) + c0 * (y - y0)])
                yaw = _wrap(heading - heading0)
                cos, sin = math.cos(yaw), math.sin(yaw)
            else:
                if status["yaw"] is None or start_yaw is None:
                    self.link.call("set_velocity")
                    return Outcome(False, "lost the IMU heading while walking", {"travelled": position.tolist()})
                yaw = _wrap(status["yaw"] - start_yaw)
                cos, sin = math.cos(yaw), math.sin(yaw)
                commanded = np.array(status["velocity_command"][:2])
                blind += dt if origin is not None else 0.0
                position += dt * np.array(
                    [cos * commanded[0] - sin * commanded[1], sin * commanded[0] + cos * commanded[1]]
                )
            remaining_world = goal - position
            remaining = np.array(
                [
                    cos * remaining_world[0] + sin * remaining_world[1],
                    -sin * remaining_world[0] + cos * remaining_world[1],
                ]
            )
            heading_error = _wrap(math.radians(heading_degrees) - yaw)
            arrived = np.linalg.norm(remaining) < ARRIVED
            if arrived and abs(heading_error) < math.radians(6.0):
                break
            if status["time"] > deadline:
                self.link.call("set_velocity")
                return Outcome(False, "timed out before reaching the goal", {"travelled": position.tolist()})
            speed = float(np.clip(1.5 * np.linalg.norm(remaining), START_SPEED, WALK_SPEED))
            velocity = (
                np.zeros(2) if arrived else remaining / max(float(np.linalg.norm(remaining)), 1e-6) * speed
            )
            if arrived:
                turn = float(np.clip(1.5 * heading_error, -0.6, 0.6))
                if abs(turn) < START_TURN:
                    turn = math.copysign(START_TURN, heading_error)
            elif not holonomic:
                # A goal behind is backed up to, keeping the heading, as a driver would.
                bearing = math.atan2(remaining[1], remaining[0])
                reverse = math.cos(bearing) < 0.0
                aim = _wrap(bearing - math.pi) if reverse else bearing
                turn = float(np.clip(2.0 * aim, -0.8, 0.8))
                velocity = np.array([speed * math.cos(bearing) if abs(aim) < 1.2 else 0.0, 0.0])
            else:
                turn = float(np.clip(-yaw, -0.3, 0.3))
            moving = 0.0 if abs(velocity[0]) < 0.05 else math.copysign(1.0, float(velocity[0]))
            self.link.call(
                "set_velocity",
                forward=float(velocity[0]),
                sideways=float(np.clip(velocity[1], -0.15, 0.15)),
                turn=turn,
            )
        self.link.call("set_velocity")
        how = "by the phone's tracking" if origin is not None else "by dead reckoning"
        if blind > 0.0:
            # The outcome said 'by the phone's tracking' whenever the walk began on it, however much of it the phone
            # then missed (Fable R4 R4-SN-11). A position that was dead-reckoned part of the way is worth a look.
            how += f" except for {blind:.1f} s by dead reckoning, when the phone gave no pose"
        travelled = {"travelled": position.tolist(), "dead_reckoned_seconds": round(blind, 2)}
        # R2-5, AR2-7: settle and stand here, so the next call never stands mid-step and the legs do not wait braced.
        settled = self.stand()
        if not settled.ok:
            return Outcome(False, f"walked {distance:.2f} m, measured {how}, then {settled.detail}", travelled)
        return Outcome(True, f"walked {distance:.2f} m, measured {how}, and stands still", travelled)

    @_abortable
    def turn(self, degrees: float) -> Outcome:
        if not abs(math.radians(degrees)) <= MAX_TURN + 1e-6:  # fails closed for NaN
            return Outcome(False, "at most 90 degrees per call")
        return self.walk_to(0.0, 0.0, degrees)

    def look(self, camera: str = "depth") -> np.ndarray:
        """A colour photo. The default is the depth camera's, the one `locate` reads pixels from."""
        if camera == "rear":
            if self.phone is None:
                raise RuntimeError("no phone is on the head")
            return self.phone.photo()[0]
        if self.cameras is None:
            raise RuntimeError("no cameras are attached")
        return self.cameras.color(camera)

    def locate(self, u: float, v: float) -> Outcome:
        """The 3D position, in the robot's frame, of what is at pixel (u, v) of the depth camera's image."""
        bad = _not_finite(u=u, v=v)
        if bad:
            return Outcome(False, bad)
        if self.cameras is None:
            return Outcome(False, "no cameras are attached")
        try:
            depth, intrinsics = self.cameras.depth()
        except CameraUnavailable as error:
            return Outcome(False, str(error))
        row, column = round(v), round(u)
        if not (0 <= row < intrinsics.height and 0 <= column < intrinsics.width):
            return Outcome(
                False,
                f"pixel ({u:.0f}, {v:.0f}) is outside the {intrinsics.width} x {intrinsics.height} image",
            )
        window = depth[max(row - 3, 0) : row + 4, max(column - 3, 0) : column + 4]
        if np.all(np.isnan(window)):
            return Outcome(False, "no depth reading at that pixel. Pick a point on the object's surface.")
        servos = self.status()["servos"]
        if not all(name in servos for name in NECK):
            return Outcome(False, "no current reading of the neck angles, so the camera's pose is unknown. Check get_status")
        point = pixel_to_base(u, v, float(np.nanmedian(window)), intrinsics, "depth", servos)
        return Outcome(
            True,
            f"x {point[0]:.2f} m ahead, y {point[1]:.2f} m left, z {point[2]:.2f} m above the hips",
            {"x": float(point[0]), "y": float(point[1]), "z": float(point[2])},
        )

    def _move_arm(self, side: Side, angles: dict[str, float], seconds: float = 2.0) -> None:
        self._send("set_arms", angles=angles)
        self._wait(seconds)

    def _behind_blocked(self) -> float | None:
        """How far behind the robot's back the nearest thing is, from the phone's rear LiDAR, if within reach.

        The rear camera is on the head, REAR_CAMERA_AHEAD in front of the back panel, so a reading that far less is
        the gap behind the robot. Without a phone there is nothing to look with, and backing up is not checked.
        """
        if self.phone is None:
            return None
        try:
            depth, _ = self.phone.depth()
        except (OSError, RuntimeError, ValueError):
            return None
        rows, columns = depth.shape
        window = depth[rows // 3 : 2 * rows // 3, columns // 3 : 2 * columns // 3]
        valid = window[np.isfinite(window) & (window > 0.05)]
        if valid.size == 0:
            return None
        gap = float(np.percentile(valid, 5)) - REAR_CAMERA_AHEAD
        return gap if gap < OBSTACLE_DISTANCE else None

    def _on_floor(self, servos: dict[str, float]) -> tuple[float, float, float] | None:
        """Where the base is on the floor and which way it faces, from the phone's tracking, or None without it.

        With it, walk_to steers on measured position; without it, on the speeds it commanded.
        """
        if self.phone is None:
            return None
        try:
            pose = self.phone.pose()
        except (OSError, RuntimeError, ValueError):
            return None
        if pose is None or not np.all(np.isfinite(pose)) or not all(name in servos for name in NECK):
            return None  # a bad ARKit frame or no neck reading: fall back to dead reckoning rather than steer on it
        return base_on_floor(pose, servos)

    def _fold_held_arms(self, status: dict[str, Any]) -> None:
        """Before walking, bring every arm whose hand holds something to its carry pose (R1L-1)."""
        held = status.get("held") or {}
        joints = status.get("joints") or {}
        for side in ("left", "right"):
            if side not in held:
                continue
            roll = joints.get(f"{side}_wrist_roll", {}).get("angle", TUCK["wrist_roll"])
            pose = carry_pose(side, roll)  # type: ignore[arg-type]
            there = all(
                abs(joints.get(name, {}).get("angle", math.inf) - angle) < CARRY_TOLERANCE
                for name, angle in pose.items()
            )
            if not there:
                self._move_arm(side, pose)  # type: ignore[arg-type]

    def _tuck(self, side: Side) -> dict[str, float]:
        mirror = {"shoulder_roll": -1.0, "arm_yaw": -1.0, "wrist_roll": -1.0} if side == "right" else {}
        return {f"{side}_{name}": angle * mirror.get(name, 1.0) for name, angle in TUCK.items()}

    def _arm_angles(self, side: Side) -> dict[str, float]:
        joints = self.status()["joints"]
        names = [*kinematics.joint_names(side), f"{side}_wrist_roll"]
        return {name: joints[name]["angle"] for name in names}

    @_abortable
    def pick(self, x: float, y: float, z: float, width: float = 0.05) -> Outcome:
        """Grasp the object whose middle is at (x, y, z) in the robot's frame and lift it.

        The open hand comes down over the object, nearly level, and the jaws close on its sides. Aim at its centre,
        at least 4 cm above what it stands on. `width` is the object's width across the jaws, 1 to 7 cm.
        """
        bad = _not_finite(x=x, y=y, z=z, width=width)
        if bad:
            return Outcome(False, bad)
        status = self.status()
        if status["behaviour"] != "stand":
            return Outcome(False, "pick works only while standing still. Call stand first.")
        side: Side = "left" if y >= 0.0 else "right"
        if side in (status.get("held") or {}):
            return Outcome(
                False, f"the {side} hand already holds something. place it, or release the {side} hand to drop it"
            )
        if not MIN_WIDTH <= width <= MAX_WIDTH:
            return Outcome(
                False, f"the gripper takes objects {MIN_WIDTH * 100:.0f} to {MAX_WIDTH * 100:.0f} cm wide"
            )
        plan = grasp_plan(side, np.array([x, y, z]), width, self._arm_angles(side))
        if plan is None:
            return Outcome(
                False,
                "that point is out of the arm's reach: it must be 0.22 to 0.42 m from the shoulder on that side, "
                "below it and in front of it. Walk closer, or use the other hand.",
            )
        high, above, grasp, lifted = plan
        gripper = f"{side}_gripper"
        self._send("set_servos", angles={gripper: GRIP_OPEN})
        if kinematics.grip_point(side, self._arm_angles(side))[2] < z:
            self._move_arm(side, self._tuck(side))
        self._move_arm(side, high)
        self._move_arm(side, above, 1.5)
        self._move_arm(side, grasp, 1.5)
        opened = self._settled_grip(gripper)
        if opened is None:
            return Outcome(
                False, "the gripper gives no steady reading, so a grip cannot be checked. Check get_status", {"hand": side}
            )
        self._send("set_servos", angles={gripper: GRIP_CLOSED})
        self._wait(1.0)
        contact = self._settled_grip(gripper)
        if contact is None:
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False, "the gripper did not settle after closing, so the grip cannot be trusted. Retry.", {"hand": side}
            )
        if opened - contact < JAW_MOVED:
            self._send("set_servos", angles={gripper: GRIP_OPEN})
            return Outcome(
                False,
                f"the gripper did not close: it read {opened:.2f} rad open and {contact:.2f} rad after closing. "
                "Check servo_faults in get_status",
                {"hand": side},
            )
        # R3-SW-6: the jaws are on something. The daemon remembers it from here, so a stop, a trip or a cancel during
        # the lift leaves the hand known to hold it: place can still set it down and a new pick will not drop it.
        self._send("set_held", side=side, width=width)
        target = max(GRIP_CLOSED, contact - GRIP_SQUEEZE)
        self._send("set_servos", angles={gripper: target})
        self._move_arm(side, lifted, 1.5)
        held = self._settled_grip(gripper)
        if held is None or not grip_holds(held, target):
            self._send("set_held", side=side)
            return Outcome(
                False, "the gripper reached its target, so it holds nothing. Look again and retry.", {"hand": side}
            )
        weighed = self._send("set_payload", side=side)  # AR2-6: the arm's feed-forward carries what the hand holds
        self._wait(1.0)  # the arm rises back to its target as the feed-forward takes the load
        kg = float(weighed["applied"])
        return Outcome(True, f"holding it in the {side} hand, about {kg:.2f} kg", {"hand": side, "kg": kg})

    @_abortable
    def place(self, x: float, y: float, z: float) -> Outcome:
        """Put the held object down with its middle at (x, y, z), let go, and draw the hand back."""
        bad = _not_finite(x=x, y=y, z=z)
        if bad:
            return Outcome(False, bad)
        status = self.status()
        holding = status.get("held") or {}
        side: Side | None = next((s for s in ("left", "right") if s in holding), None)  # type: ignore[assignment]
        if side is None:
            return Outcome(False, "neither hand holds anything")
        if status["behaviour"] != "stand":
            return Outcome(False, "place works only while standing still. Call stand first.")
        plan = place_plan(side, np.array([x, y, z + DROP]), float(holding[side]), self._arm_angles(side))
        if plan is None:
            return Outcome(False, "that point is out of the arm's reach")
        above, down = plan
        self._move_arm(side, above)
        self._move_arm(side, down, 1.5)
        self._send("set_servos", angles={f"{side}_gripper": GRIP_OPEN})
        self._wait(0.8)
        self._send("set_payload", side=side, kg=0.0)  # let go: the feed-forward drops the object's weight
        self._send("set_held", side=side)
        self._move_arm(side, above, 1.5)
        return Outcome(True, f"released it from the {side} hand")

    @_abortable
    def release(self, hand: str) -> Outcome:
        """Open one gripper where the hand is and forget what it held, clearing the arm's payload feed-forward.

        For a hand left closed on something by a pick that ended early. Whatever it holds drops where it is, so set an
        object down with place when place can reach the spot (Fable R3 R3-SW-6).
        """
        if hand not in ("left", "right"):
            return Outcome(False, f"no hand '{hand}': left or right")
        self._send("set_servos", angles={f"{hand}_gripper": GRIP_OPEN})
        self._wait(0.8)
        self._send("set_payload", side=hand, kg=0.0)
        self._send("set_held", side=hand)
        return Outcome(True, f"opened the {hand} hand; it holds nothing now")
