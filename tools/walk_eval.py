"""Walk the simulated robot through the real control stack and judge the result.

The policy runs exactly as it will on the robot: ONNX file, control loop, safety supervisor, CAN frames
to simulated actuators. Two verdicts come out. Does it walk: no supervisor trip, and it tracks the speed
asked for. Do the actuators cope: the plan's torque gate, rated torque at least 1.3 times each joint's
RMS torque and peak torque at least 1.2 times its maximum.

Usage: uv run python -m tools.walk_eval [--policy assets/policies/walk.onnx] [--seconds 40]
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lowlevel.control import MAX_SPEED, START_SPEED, START_TURN, ControlLoop
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from lowlevel.safety import Mode
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, JOINTS, LEG_JOINTS

RATED_MARGIN = 1.3
PEAK_MARGIN = 1.2
TRACKING_TOLERANCE = 0.35
"""Achieved speed must be within this fraction of the commanded speed, averaged over a segment."""

SEGMENTS: tuple[tuple[str, float, tuple[float, float, float]], ...] = (
    ("forward 0.3 m/s", 0.30, (0.3, 0.0, 0.0)),
    ("stand", 0.10, (0.0, 0.0, 0.0)),
    ("turn 0.5 rad/s", 0.20, (0.0, 0.0, 0.5)),
    ("sideways 0.15 m/s", 0.15, (0.0, 0.15, 0.0)),
    ("forward and turn", 0.15, (0.25, 0.0, -0.4)),
    ("backward 0.2 m/s", 0.10, (-0.2, 0.0, 0.0)),
)
"""Name, share of the run, and (forward, sideways, turn) command."""


@dataclass(frozen=True)
class Segment:
    name: str
    command: tuple[float, float, float]
    achieved: tuple[float, float, float]

    @property
    def ok(self) -> bool:
        for wanted, got in zip(self.command, self.achieved, strict=True):
            if abs(wanted) > 0.05 and abs(got - wanted) > TRACKING_TOLERANCE * abs(wanted):
                return False
            if abs(wanted) <= 0.05 and abs(got) > 0.08:
                return False
        return True


@dataclass(frozen=True)
class Result:
    survived: bool
    fault: str
    segments: tuple[Segment, ...]
    rms: dict[str, float]
    peak: dict[str, float]
    poses: tuple[dict[str, float], ...] = ()
    """Joint angles sampled every half second of walking, for the clash replay."""

    @property
    def walks(self) -> bool:
        return self.survived and all(segment.ok for segment in self.segments)

    @property
    def torque_failures(self) -> list[str]:
        failures = []
        for joint in LEG_JOINTS:
            if self.rms[joint.name] * RATED_MARGIN > joint.actuator.rated_torque:
                failures.append(
                    f"{joint.name}: RMS {self.rms[joint.name]:.1f} N·m against {joint.actuator.rated_torque:.0f} rated"
                )
            if self.peak[joint.name] * PEAK_MARGIN > joint.actuator.peak_torque:
                failures.append(
                    f"{joint.name}: peak {self.peak[joint.name]:.1f} N·m against {joint.actuator.peak_torque:.0f}"
                )
        return failures


def run(policy_path: Path, seconds: float) -> Result:
    sim = SimRobot()
    loop = ControlLoop(sim, OnnxPolicy(policy_path))
    loop.start()
    refused = loop.stand()
    if refused:
        return Result(False, refused, (), {}, {})
    loop.run(3.0)
    refused = loop.walk()
    if refused:
        return Result(False, refused, (), {}, {})
    torques: dict[str, list[float]] = {joint.name: [] for joint in JOINTS}
    sampled: list[dict[str, float]] = []
    segments = []
    for name, share, command in SEGMENTS:
        loop.targets.velocity = command
        ticks = round(share * seconds * CONTROL_RATE_HZ)
        settle = min(ticks // 3, round(1.5 * CONTROL_RATE_HZ))
        odometer = None
        for tick in range(ticks):
            loop.tick()
            if loop.robot.supervisor.mode != Mode.RUNNING:
                return Result(
                    False, f"during '{name}': {loop.robot.supervisor.reason}", tuple(segments), {}, {}
                )
            for joint in JOINTS:
                torques[joint.name].append(loop.robot.states[joint.name].torque)
            if tick % round(0.5 * CONTROL_RATE_HZ) == 0:
                sampled.append({name: sim.joint_angle(name) for name in sim.actuators})
            if tick == settle:
                odometer = Odometer(sim)
            elif odometer:
                odometer.update()
        segments.append(Segment(name, command, odometer.velocity()))
    rms = {name: float(np.sqrt(np.mean(np.square(values)))) for name, values in torques.items()}
    peak = {name: float(np.max(np.abs(values))) for name, values in torques.items()}
    return Result(True, "", tuple(segments), rms, peak, tuple(sampled))


START_GRID: tuple[tuple[float, float, float], ...] = (
    (START_SPEED, 0.0, 0.0),
    (0.2, 0.0, 0.0),
    (MAX_SPEED[0], 0.0, 0.0),
    (-START_SPEED, 0.0, 0.0),
    (0.0, START_SPEED, 0.0),
    (0.0, -START_SPEED, 0.0),
    (0.7 * START_SPEED, 0.7 * START_SPEED, 0.0),
    (0.0, 0.0, START_TURN),
    (0.0, 0.0, -START_TURN),
    (0.0, 0.0, MAX_SPEED[2]),
)
"""Commands the robot must start from standing still: the slowest the skills send, each way, and the fastest."""
START_SHARE = 0.6
"""Achieved speed over the 4 s after a 1.5 s start must reach this share of the command."""


@dataclass(frozen=True)
class Start:
    command: tuple[float, float, float]
    achieved: float
    fell: str

    @property
    def wanted(self) -> float:
        return abs(self.command[2]) if self.command[2] else float(np.hypot(self.command[0], self.command[1]))

    @property
    def ok(self) -> bool:
        return not self.fell and self.achieved >= START_SHARE * self.wanted


def starts(policy_path: Path) -> list[Start]:
    """Start from rest for each command in START_GRID, on a fresh robot each time."""
    policy = OnnxPolicy(policy_path)
    out = []
    for command in START_GRID:
        sim = SimRobot()
        loop = ControlLoop(sim, policy)
        loop.start()
        loop.stand()
        loop.run(3.0)
        loop.walk()
        loop.targets.velocity = command
        loop.run(1.5)
        odometer = Odometer(sim)
        for _ in range(round(4.0 * CONTROL_RATE_HZ)):
            loop.tick()
            odometer.update()
        if loop.robot.supervisor.mode != Mode.RUNNING:
            out.append(Start(command, 0.0, loop.robot.supervisor.reason))
            continue
        out.append(Start(command, _along(odometer.velocity(), command), ""))
    return out


@dataclass(frozen=True)
class Stress:
    name: str
    base_mass: float = 0.0
    friction: float | None = None
    strength: float = 1.0
    shove: float = 0.0
    """Newtons applied sideways to the torso for 0.1 s every 4 s."""


STRESSES = (
    Stress("torso 1.5 kg heavier", base_mass=1.5),
    Stress("slippery floor, friction 0.5", friction=0.5),
    Stress("actuators 15% weaker", strength=0.85),
    Stress("40 N sideways shove every 4 s", shove=40.0),
    Stress("60 N sideways shove every 4 s", shove=60.0),
)


def stress(policy_path: Path, case: Stress, seconds: float = 20.0) -> tuple[bool, str]:
    """Walk forward at 0.25 m/s under one disturbance. True if it never trips."""
    sim = SimRobot()
    model = sim.model
    base = model.body("base").id
    model.body_mass[base] += case.base_mass
    if case.friction is not None:
        model.geom_friction[:, 0] = case.friction
    for node in sim.actuators.values():
        node.strength = case.strength
    loop = ControlLoop(sim, OnnxPolicy(policy_path))
    loop.start()
    loop.stand()
    loop.run(3.0)
    loop.walk()
    loop.targets.velocity = (0.25, 0.0, 0.0)
    start = sim.base_position().copy()
    period, push = round(4 * CONTROL_RATE_HZ), round(0.1 * CONTROL_RATE_HZ)
    for tick in range(round(seconds * CONTROL_RATE_HZ)):
        phase = tick % period - period // 2
        sim.data.xfrc_applied[base, 1] = case.shove if 0 <= phase < push else 0.0
        loop.tick()
        if loop.robot.supervisor.mode != Mode.RUNNING:
            return False, f"fell after {tick / CONTROL_RATE_HZ:.1f} s: {loop.robot.supervisor.reason}"
    travelled = float(np.linalg.norm((sim.base_position() - start)[:2]))
    return True, f"walked {travelled:.1f} m in {seconds:.0f} s"


def gait_clashes(poses: tuple[dict[str, float], ...]) -> list[str]:
    """Replay walking poses through the CAD clash check. The simulation itself only lets the feet touch."""
    from cad import check

    found = []
    for index, pose in enumerate(poses):
        found += [
            f"pose {index}: {c.first} x {c.second}, {c.volume:.0f} mm3"
            for c in check.clashes(pose, f"gait {index}", True)
        ]
    return found


class Odometer:
    """Ground-truth motion in the robot's own frame, summed every control tick.

    Summing per tick keeps a long turn from wrapping at pi and measures a curved path along its length,
    not its chord, so a segment that turns while it walks is measured in the frame the command is in.
    """

    def __init__(self, sim: SimRobot) -> None:
        self.sim = sim
        self.start = sim.now()
        self.position = sim.base_position()[:2].copy()
        self.yaw = _yaw(sim)
        self.travelled = np.zeros(3)
        """Forward m, sideways m, turn rad."""

    def update(self) -> None:
        position, yaw = self.sim.base_position()[:2].copy(), _yaw(self.sim)
        step = position - self.position
        turn = (yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
        heading = self.yaw + turn / 2.0
        c, s = math.cos(heading), math.sin(heading)
        self.travelled += (c * step[0] + s * step[1], -s * step[0] + c * step[1], turn)
        self.position, self.yaw = position, yaw

    def velocity(self) -> tuple[float, float, float]:
        duration = self.sim.now() - self.start
        return tuple(float(v / duration) for v in self.travelled)


def _along(velocity: tuple[float, float, float], command: tuple[float, float, float]) -> float:
    """Speed achieved in the commanded direction: turn rate for a turn, else speed along the command."""
    if command[2]:
        return math.copysign(1.0, command[2]) * velocity[2]
    direction = np.array(command[:2]) / np.linalg.norm(command[:2])
    return float(np.dot(velocity[:2], direction))


def _yaw(sim: SimRobot) -> float:
    matrix = sim.data.body("base").xmat
    return math.atan2(matrix[3], matrix[0])


def report(result: Result) -> None:
    if not result.survived:
        print(f"FELL or tripped: {result.fault}")
    for segment in result.segments:
        wanted = " ".join(f"{v:+.2f}" for v in segment.command)
        got = " ".join(f"{v:+.2f}" for v in segment.achieved)
        print(f"  {'ok  ' if segment.ok else 'MISS'} {segment.name:<20} asked [{wanted}] got [{got}]")
    if result.rms:
        print(f"  {'joint':<22}{'model':<6}{'RMS':>7}{'rated':>7}{'peak':>8}{'limit':>7}")
        for joint in LEG_JOINTS:
            if joint.name.startswith("right"):
                continue
            print(
                f"  {joint.name:<22}{joint.actuator.model:<6}{result.rms[joint.name]:>7.2f}{joint.actuator.rated_torque:>7.1f}{result.peak[joint.name]:>8.2f}{joint.actuator.peak_torque:>7.1f}"
            )
        for failure in result.torque_failures:
            print(f"  TORQUE {failure}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument(
        "--stress", action="store_true", help="also walk under disturbances (reported, not gated)"
    )
    args = parser.parse_args()
    if not args.policy.exists():
        print(f"{args.policy} does not exist. Train one: uv run --extra train python -m sim.train.train")
        return 2
    result = run(args.policy, args.seconds)
    report(result)
    print("  starting from rest:")
    started = starts(args.policy)
    for start in started:
        print(
            f"  {'ok  ' if start.ok else 'MISS'} {str(start.command):20} wanted {start.wanted:.2f} got {start.achieved:.2f} {start.fell}"
        )
    clashes = gait_clashes(result.poses)
    print(f"  {len(result.poses)} walking poses replayed through cad.check: {len(clashes)} clash(es)")
    for clash in clashes[:10]:
        print(f"  CLASH {clash}")
    verdict = (
        result.walks and not result.torque_failures and all(start.ok for start in started) and not clashes
    )
    if args.stress:
        print("  under disturbance, forward 0.25 m/s:")
        for case in STRESSES:
            survived, detail = stress(args.policy, case)
            print(f"  {'ok  ' if survived else 'FELL'} {case.name:32} {detail}")
    print("walks and the actuators cope" if verdict else "NOT passing")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
