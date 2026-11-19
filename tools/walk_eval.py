"""Walk the simulated robot through the real control stack and judge the result.

The policy runs exactly as it will on the robot: ONNX file, control loop, safety supervisor, CAN frames
to simulated actuators. Two verdicts come out. Does it walk: no supervisor trip, and it tracks the speed
asked for. Do the actuators cope: the plan's torque gate, rated torque at least 1.3 times each joint's
RMS torque and peak torque at least 1.2 times its maximum.

Usage: uv run python -m tools.walk_eval [--policy assets/policies/walk.onnx] [--seconds 40] [--stress]
       uv run python -m tools.walk_eval --long [--rest 30]

Every run also walks with 0.5 kg in the left hand and that arm in the carry pose walk_to uses, and judges every
joint, the arms too, by the same RMS and peak rules (Fable R1 actuation re-run, R1L-1).

`--long` adds the runs the 40 s gate cannot see (Fable R3 R3-AC-1): ten minutes of walking at 0.3 m/s, the legs
gate's ten 5 m laps with a fixed rest between them, and the same laps paced by the thermal model: one lap is walked,
the allowance it used is measured, and each rest is as long as `lowlevel.safety`'s cooling rule needs to drain that
much while standing. It fails on any supervisor trip and prints how fast each leg joint uses up its standstill
overload allowance, and the hottest joint at the end: a joint with a rising allowance trips sooner or later.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lowlevel.control import (
    MAX_SPEED,
    RAMP_SECONDS,
    RAMPING,
    START_SPEED,
    START_TURN,
    Behaviour,
    ControlLoop,
)
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from lowlevel.safety import LIMITS, Mode, allowed_seconds
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, JOINT_BY_NAME, JOINTS, LEG_JOINTS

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
    """RMS torque per joint over the ticks spent walking. Ticks in the stand hold are left out: 28 s of standing in
    a 40 s run would dilute every number the torque gate reads (Fable R3 R3-AC-10)."""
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


def begin_walking(loop: ControlLoop) -> str | None:
    """Walk, as a skill does it: the loop takes the stand hold by itself after a second of zero command, so a segment
    that follows a stand must ask to walk again, and wait out the stand ramp first. Returns the reason if refused."""
    if loop.behaviour == Behaviour.WALK:
        return None
    refused = loop.walk()
    while refused == RAMPING and loop.robot.supervisor.mode == Mode.RUNNING:
        loop.tick()
        refused = loop.walk()
    return refused


def run(policy_path: Path, seconds: float) -> Result:
    sim = SimRobot()
    loop = ControlLoop(sim, OnnxPolicy(policy_path))
    loop.start()
    refused = loop.stand()
    if refused:
        return Result(False, refused, (), {}, {})
    loop.run(3.0)
    torques: dict[str, list[float]] = {joint.name: [] for joint in JOINTS}
    sampled: list[dict[str, float]] = []
    segments = []
    for name, share, command in SEGMENTS:
        if any(command):
            refused = begin_walking(loop)
            if refused:
                return Result(False, f"before '{name}': {refused}", tuple(segments), {}, {})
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
            if loop.behaviour == Behaviour.WALK:
                for joint in JOINTS:
                    torques[joint.name].append(loop.robot.states[joint.name].torque)
                if len(torques[JOINTS[0].name]) % round(0.5 * CONTROL_RATE_HZ) == 1:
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


CARRY_KG = 0.5
"""What the legs gate's 'bring me the bottle' puts in one hand."""


def carry(policy_path: Path, seconds: float = 20.0, kg: float = CARRY_KG) -> tuple[list[str], str]:
    """Walk at LONG_SPEED with `kg` in the left hand and that arm in skills.robot.carry_pose, as walk_to carries what
    pick lifted (Fable R1 actuation re-run, R1L-1). Every joint, the arms too, is judged by the gate's RMS and peak
    rules over the ticks spent walking. Returns the failures and a one-line summary."""
    from skills.robot import carry_pose

    sim = SimRobot()
    sim.model.body_mass[sim.model.body("left_hand").id] += kg
    loop = ControlLoop(sim, OnnxPolicy(policy_path))
    loop.start()
    refused = loop.stand()
    if refused:
        return [f"refused to stand: {refused}"], "did not stand"
    loop.targets.arms.update(carry_pose("left"))
    loop.targets.payload["left"] = kg  # the feed-forward a weighed pick sets
    loop.run(4.0)
    refused = begin_walking(loop)
    if refused:
        return [f"refused to walk: {refused}"], "did not walk"
    loop.targets.velocity = (LONG_SPEED, 0.0, 0.0)
    samples: dict[str, list[float]] = {j.name: [] for j in loop.body.joints}
    for tick in range(round(seconds * CONTROL_RATE_HZ)):
        loop.tick()
        if loop.robot.supervisor.mode != Mode.RUNNING:
            reason = loop.robot.supervisor.reason
            return [f"tripped after {tick / CONTROL_RATE_HZ:.1f} s: {reason}"], f"carrying {kg:g} kg: tripped"
        if loop.behaviour == Behaviour.WALK:
            for joint in loop.body.joints:
                samples[joint.name].append(loop.robot.states[joint.name].torque)
    failures = []
    rms: dict[str, float] = {}
    for joint in loop.body.joints:
        values = np.asarray(samples[joint.name])
        rms[joint.name] = float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0
        peak = float(np.max(np.abs(values))) if values.size else 0.0
        if rms[joint.name] * RATED_MARGIN > joint.actuator.rated_torque:
            failures.append(f"{joint.name}: RMS {rms[joint.name]:.1f} N·m against {joint.actuator.rated_torque:g} rated")
        if peak * PEAK_MARGIN > joint.actuator.peak_torque:
            failures.append(f"{joint.name}: peak {peak:.1f} N·m against {joint.actuator.peak_torque:g}")
    ankles = ", ".join(f"{name} {rms[name]:.2f}" for name in ("left_ankle_pitch", "right_ankle_pitch") if name in rms)
    worst_arm = max((j.name for j in loop.body.joints if j.name.startswith("left_") and j not in LEG_JOINTS),
                    key=lambda name: rms[name] / JOINT_BY_NAME[name].actuator.rated_torque)
    summary = (
        f"carrying {kg:g} kg in the carry pose for {seconds:.0f} s: ankle pitch RMS {ankles} N·m; "
        f"busiest left arm joint {worst_arm} RMS {rms[worst_arm]:.2f} N·m"
    )
    return failures, summary


LONG_SECONDS = 600.0
LONG_SPEED = MAX_SPEED[0]
LAPS, LAP_METRES = 10, 5.0
"""The legs gate in docs/build.md section 9: 5 m ten times in a row."""
Phase = tuple[tuple[float, float, float], float]
"""A velocity command and how long it is held, seconds. A zero command is a rest: the loop takes the stand hold."""


def lap_schedule(rest: float, laps: int = LAPS, metres: float = LAP_METRES) -> list[Phase]:
    """The legs gate as commands: walk `metres` at LONG_SPEED, rest `rest` seconds standing, `laps` times."""
    return [((LONG_SPEED, 0.0, 0.0), metres / LONG_SPEED), ((0.0, 0.0, 0.0), rest)] * laps


def thermal_rest(gained: Mapping[str, float], torque: Mapping[str, float]) -> float:
    """Seconds of standing that drain the overload allowance one lap used, by the supervisor's own cooling rule.

    `gained` is each joint's allowance used by one lap, `torque` its RMS torque in the stand hold (0 if left out).
    lowlevel.safety drains a joint below its standstill rating at (1 - (torque / stall)^2) / cooling_time per second,
    so the rest is gained * cooling_time / that margin, for the slowest joint, rounded up to a whole second. inf when
    no rest can do it: one lap alone reaches the trip, or a joint stands at or above its rating.
    """
    rest = 0.0
    for name, used in gained.items():
        if used <= 0.0:
            continue
        if used >= LIMITS.overload_trip:
            return math.inf
        actuator = JOINT_BY_NAME[name].actuator
        held = abs(torque.get(name, 0.0))
        margin = 1.0 - (held / actuator.stall_torque) ** 2
        if not math.isinf(allowed_seconds(actuator, held)) or margin <= 0.0:
            return math.inf
        rest = max(rest, used * LIMITS.cooling_time / margin)
    return float(math.ceil(rest))


@dataclass(frozen=True)
class Endurance:
    name: str
    seconds: float
    """Seconds run: the whole schedule, or up to the trip."""
    tripped: str
    """The supervisor's reason, or empty if it never tripped."""
    allowance: dict[str, float]
    """Each leg joint's share of its standstill overload allowance used at the end; the supervisor trips at
    LIMITS.overload_trip."""
    hottest: tuple[str, float] = ("", 0.0)
    """The joint with the highest winding temperature at the end, and that temperature in C."""

    @property
    def ok(self) -> bool:
        return not self.tripped

    def slope(self, joint: str) -> float:
        """Allowance gained per second over the run."""
        return self.allowance[joint] / self.seconds if self.seconds > 0.0 else 0.0

    def seconds_to_trip(self, joint: str) -> float:
        """How long the same duty takes to use the allowance up from zero. inf for a joint that gains nothing."""
        return LIMITS.overload_trip / self.slope(joint) if self.slope(joint) > 0.0 else math.inf


def endurance(name: str, loop: ControlLoop, schedule: list[Phase]) -> Endurance:
    """Run `schedule` on a standing robot and read the supervisor's overload tally. It ends at the first trip."""
    overload = loop.robot.supervisor.overload
    start = loop.hardware.now()
    tripped = ""
    for command, seconds in schedule:
        if any(command):
            tripped = begin_walking(loop) or ""
        loop.targets.velocity = command
        for _ in range(round(seconds * CONTROL_RATE_HZ)):
            if tripped:
                break
            loop.tick()
            if loop.robot.supervisor.mode != Mode.RUNNING:
                tripped = loop.robot.supervisor.reason
        if tripped:
            break
    return Endurance(
        name, loop.hardware.now() - start, tripped, {j.name: overload[j.name] for j in LEG_JOINTS}, _hottest(loop)
    )


def _hottest(loop: ControlLoop) -> tuple[str, float]:
    states = loop.robot.states
    joint = max(loop.body.joints, key=lambda j: states[j.name].temperature)
    return joint.name, float(states[joint.name].temperature)


def standing_torque(loop: ControlLoop, seconds: float = 2.0) -> dict[str, float]:
    """RMS torque of each leg joint in the stand hold: settle out of the walk, finish the ramp, then sample."""
    loop.targets.velocity = (0.0, 0.0, 0.0)
    for _ in range(round(10.0 * CONTROL_RATE_HZ)):
        if loop.behaviour != Behaviour.WALK:
            break
        loop.tick()
    loop.run(RAMP_SECONDS)
    samples: dict[str, list[float]] = {j.name: [] for j in LEG_JOINTS}
    for _ in range(round(seconds * CONTROL_RATE_HZ)):
        loop.tick()
        for joint in LEG_JOINTS:
            samples[joint.name].append(loop.robot.states[joint.name].torque)
    return {name: float(np.sqrt(np.mean(np.square(values)))) for name, values in samples.items()}


def paced_laps(policy_path: Path, laps: int = LAPS, metres: float = LAP_METRES) -> tuple[float, Endurance]:
    """The legs gate with the rests the thermal model allows: walk one lap, measure the allowance it used and the
    stand hold's torque, take thermal_rest of them, then run `laps` laps with that rest on a fresh robot. Returns the
    rest and the run; the rest is inf, and the run a failure, when no rest drains one lap (Fable R3 R3-AC-1)."""
    loop = standing(policy_path)
    before = dict(loop.robot.supervisor.overload)
    lap = endurance("one lap", loop, [((LONG_SPEED, 0.0, 0.0), metres / LONG_SPEED)])
    title = f"{laps} laps of {metres:g} m, rests from the thermal model"
    if not lap.ok:
        return math.inf, Endurance(title, lap.seconds, f"the first lap: {lap.tripped}", lap.allowance, lap.hottest)
    gained = {name: used - before[name] for name, used in lap.allowance.items()}
    rest = thermal_rest(gained, standing_torque(loop))
    if math.isinf(rest):
        return rest, Endurance(
            title, lap.seconds, "the thermal model allows no rest that drains one lap", lap.allowance, lap.hottest
        )
    title = f"{laps} laps of {metres:g} m, {rest:.0f} s rests from the thermal model"
    return rest, endurance(title, standing(policy_path), lap_schedule(rest, laps, metres))


def standing(policy_path: Path) -> ControlLoop:
    loop = ControlLoop(SimRobot(), OnnxPolicy(policy_path))
    loop.start()
    refused = loop.stand()
    if refused:
        raise RuntimeError(f"the simulated robot refused to stand: {refused}")
    loop.run(3.0)
    return loop


def long_runs(policy_path: Path, rest: float) -> list[Endurance]:
    return [
        endurance(
            f"{LONG_SECONDS:.0f} s at {LONG_SPEED} m/s", standing(policy_path), [((LONG_SPEED, 0.0, 0.0), LONG_SECONDS)]
        ),
        endurance(
            f"{LAPS} laps of {LAP_METRES:.0f} m, {rest:.0f} s rests", standing(policy_path), lap_schedule(rest)
        ),
        paced_laps(policy_path)[1],
    ]


def report_endurance(result: Endurance) -> None:
    how = f"TRIP after {result.seconds:.0f} s: {result.tripped}" if result.tripped else f"ok, {result.seconds:.0f} s"
    print(f"  {result.name}: {how}")
    print(f"  {'joint':<22}{'allowance':>10}{'per 1000 s':>12}{'trips after':>13}")
    for joint in LEG_JOINTS:
        after = result.seconds_to_trip(joint.name)
        print(
            f"  {joint.name:<22}{result.allowance[joint.name]:>10.2f}{1000.0 * result.slope(joint.name):>12.2f}"
            f"{'never' if math.isinf(after) else f'{after:.0f} s':>13}"
        )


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument(
        "--stress", action="store_true", help="also walk under disturbances (reported, not gated)"
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help=f"also walk {LONG_SECONDS:.0f} s at {LONG_SPEED} m/s and the legs gate's {LAPS} laps; any trip fails",
    )
    parser.add_argument("--rest", type=float, default=30.0, help="seconds standing between the laps of --long")
    args = parser.parse_args(argv)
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
    carried, carry_summary = carry(args.policy)
    print(f"  {'ok  ' if not carried else 'FAIL'} {carry_summary}")
    for failure in carried:
        print(f"  CARRY {failure}")
    verdict = (
        result.walks
        and not result.torque_failures
        and all(start.ok for start in started)
        and not clashes
        and not carried
    )
    if args.stress:
        print("  under disturbance, forward 0.25 m/s:")
        for case in STRESSES:
            survived, detail = stress(args.policy, case)
            print(f"  {'ok  ' if survived else 'FELL'} {case.name:32} {detail}")
    if args.long:
        print(f"  long runs (allowance trips at {LIMITS.overload_trip}):")
        for long_run in long_runs(args.policy, args.rest):
            report_endurance(long_run)
            verdict = verdict and long_run.ok
    print("walks and the actuators cope" if verdict else "NOT passing")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
