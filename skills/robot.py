"""The skills: what the robot can be asked to do in one sentence.

Each skill is a bounded action with its limits written here in code. The MCP tools are thin wrappers
over these methods. Time is always the robot's own clock from `status`, so the same code paces itself
correctly on the real robot and on a simulation that runs faster than real time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from lowlevel.client import RobotLink
from lowlevel.control import START_SPEED, START_TURN
from skills import kinematics
from skills.vision import Cameras, pixel_to_base
from spec.robot import Side

WALK_SPEED = 0.3
ARRIVED = 0.08
MAX_WALK_DISTANCE = 2.0
MAX_TURN = math.radians(90.0)
OBSTACLE_DISTANCE = 0.4
PAYLOAD_KG = 0.5
GRIP_OPEN, GRIP_CLOSED = 1.2, 0.05
APPROACH = 0.08
LIFT = 0.06
POLL = 0.1


@dataclass(frozen=True)
class Outcome:
    ok: bool
    detail: str
    data: dict[str, Any] | None = None


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Robot:
    def __init__(self, link: RobotLink, cameras: Cameras | None = None) -> None:
        self.link = link
        self.cameras = cameras
        self.holding: dict[str, bool] = {"left": False, "right": False}

    def status(self) -> dict[str, Any]:
        return self.link.call("status")

    def _wait(self, seconds: float) -> dict[str, Any]:
        """Block for `seconds` of robot time and return the status at the end."""
        status = self.status()
        end = status["time"] + seconds
        while status["time"] < end:
            status = self.status()
        return status

    def stop(self) -> Outcome:
        self.link.call("stop")
        return Outcome(True, "every actuator is damped")

    def stand(self) -> Outcome:
        reply = self.link.call("stand")
        if not reply["ok"]:
            return Outcome(False, f"cannot stand: {reply['reason']}")
        self._wait(2.5)
        return Outcome(True, "standing")

    def _ensure_walking(self) -> str | None:
        status = self.status()
        if not any(status["max_speed"]):
            return f"the robot is on its {status['body']} and cannot move"
        if status["safety"] != "running" or status["behaviour"] == "idle":
            return f"the robot is not standing ({status['fault'] or 'idle'}). Call stand first."
        if status["behaviour"] != "walk":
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

    def walk_to(self, forward: float, left: float = 0.0, heading_degrees: float = 0.0) -> Outcome:
        """Walk to a point given in the robot's current frame, then face `heading_degrees` relative to the start."""
        distance = math.hypot(forward, left)
        if distance > MAX_WALK_DISTANCE:
            return Outcome(
                False, f"{distance:.1f} m is more than the {MAX_WALK_DISTANCE:.0f} m allowed per call"
            )
        refused = self._ensure_walking()
        if refused:
            return Outcome(False, refused)
        status = self.status()
        start_yaw, last_time = status["yaw"], status["time"]
        position = np.zeros(2)
        goal = np.array([forward, left])
        deadline = status["time"] + distance / (0.5 * WALK_SPEED) + 8.0
        while True:
            blocked = self._path_blocked() if forward > 0.05 else None
            if blocked is not None:
                self.link.call("set_velocity")
                return Outcome(
                    False, f"stopped: something is {blocked:.2f} m ahead", {"travelled": position.tolist()}
                )
            status = self._wait(POLL)
            if status["safety"] != "running":
                return Outcome(
                    False,
                    f"stopped by the safety supervisor: {status['fault']}",
                    {"travelled": position.tolist()},
                )
            yaw = _wrap(status["yaw"] - start_yaw)
            dt, last_time = status["time"] - last_time, status["time"]
            cos, sin = math.cos(yaw), math.sin(yaw)
            commanded = np.array(status["velocity_command"][:2])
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
            else:
                turn = float(np.clip(-yaw, -0.3, 0.3))
            self.link.call(
                "set_velocity",
                forward=float(velocity[0]),
                sideways=float(np.clip(velocity[1], -0.15, 0.15)),
                turn=turn,
            )
        self.link.call("set_velocity")
        return Outcome(True, f"walked {distance:.2f} m by dead reckoning", {"travelled": position.tolist()})

    def turn(self, degrees: float) -> Outcome:
        if abs(math.radians(degrees)) > MAX_TURN + 1e-6:
            return Outcome(False, "at most 90 degrees per call")
        return self.walk_to(0.0, 0.0, degrees)

    def look(self, camera: str = "head") -> np.ndarray:
        if self.cameras is None:
            raise RuntimeError("no cameras are attached")
        return self.cameras.color(camera)

    def locate(self, u: float, v: float) -> Outcome:
        """The 3D position, in the robot's frame, of what is at pixel (u, v) of the depth camera's image."""
        if self.cameras is None:
            return Outcome(False, "no cameras are attached")
        depth, intrinsics = self.cameras.depth()
        row, column = round(v), round(u)
        if not (0 <= row < intrinsics.height and 0 <= column < intrinsics.width):
            return Outcome(
                False,
                f"pixel ({u:.0f}, {v:.0f}) is outside the {intrinsics.width} x {intrinsics.height} image",
            )
        window = depth[max(row - 3, 0) : row + 4, max(column - 3, 0) : column + 4]
        if np.all(np.isnan(window)):
            return Outcome(False, "no depth reading at that pixel. Pick a point on the object's surface.")
        point = pixel_to_base(u, v, float(np.nanmedian(window)), intrinsics, "depth", self.status()["servos"])
        return Outcome(
            True,
            f"x {point[0]:.2f} m ahead, y {point[1]:.2f} m left, z {point[2]:.2f} m above the hips",
            {"x": float(point[0]), "y": float(point[1]), "z": float(point[2])},
        )

    def _move_arm(self, side: Side, angles: dict[str, float], seconds: float = 2.0) -> None:
        self.link.call("set_arms", angles=angles)
        self._wait(seconds)

    def _arm_angles(self, side: Side) -> dict[str, float]:
        joints = self.status()["joints"]
        return {name: joints[name]["angle"] for name in kinematics.joint_names(side)}

    def _reach(self, side: Side, target: np.ndarray) -> dict[str, float] | None:
        return kinematics.solve(side, target, self._arm_angles(side))

    def pick(self, x: float, y: float, z: float) -> Outcome:
        """Scripted grasp of something at a point in the robot's frame: approach level from the shoulder side, close, lift."""
        status = self.status()
        if status["behaviour"] != "stand":
            return Outcome(False, "pick works only while standing still. Call stand first.")
        side: Side = "left" if y >= 0.0 else "right"
        if self.holding[side]:
            return Outcome(False, f"the {side} hand already holds something")
        target = np.array([x, y, z])
        away = target - kinematics.shoulder(side)
        away[2] = 0.0
        direction = away / max(np.linalg.norm(away), 1e-6)
        approach, lifted = target - APPROACH * direction, target + np.array([0.0, 0.0, LIFT])
        plan = [self._reach(side, approach), self._reach(side, target), self._reach(side, lifted)]
        if any(step is None for step in plan):
            return Outcome(
                False, "that point is out of the arm's reach. Walk closer: within 0.35 m, at chest height."
            )
        gripper = f"{side}_gripper"
        self.link.call("set_servos", angles={gripper: GRIP_OPEN})
        self._move_arm(side, plan[0])
        self._move_arm(side, plan[1], 1.5)
        self.link.call("set_servos", angles={gripper: GRIP_CLOSED})
        self._wait(1.0)
        self._move_arm(side, plan[2], 1.5)
        closed = self.status()["servos"][gripper]
        self.holding[side] = closed > GRIP_CLOSED + 0.08
        if not self.holding[side]:
            return Outcome(
                False, "the gripper closed fully, so it holds nothing. Look again and retry.", {"hand": side}
            )
        return Outcome(True, f"holding it in the {side} hand", {"hand": side})

    def place(self, x: float, y: float, z: float) -> Outcome:
        side: Side | None = next((s for s in ("left", "right") if self.holding[s]), None)  # type: ignore[assignment]
        if side is None:
            return Outcome(False, "neither hand holds anything")
        if self.status()["behaviour"] != "stand":
            return Outcome(False, "place works only while standing still. Call stand first.")
        target = np.array([x, y, z])
        above = self._reach(side, target + np.array([0.0, 0.0, LIFT]))
        down = self._reach(side, target)
        if above is None or down is None:
            return Outcome(False, "that point is out of the arm's reach")
        self._move_arm(side, above)
        self._move_arm(side, down, 1.5)
        self.link.call("set_servos", angles={f"{side}_gripper": GRIP_OPEN})
        self._wait(0.8)
        self._move_arm(side, above, 1.5)
        self.holding[side] = False
        return Outcome(True, f"released it from the {side} hand")
