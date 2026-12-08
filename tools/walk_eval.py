"""Walk the simulated robot through the real control stack and judge the result.

The policy runs exactly as it will on the robot: ONNX file, control loop, safety supervisor, CAN frames
to simulated actuators. Two verdicts come out. Does it walk: no supervisor trip, and it tracks the speed
asked for. Do the actuators cope: the plan's torque gate, rated torque at least 1.3 times each joint's
RMS torque and peak torque at least 1.2 times its maximum.

Usage: uv run python -m tools.walk_eval [--policy assets/policies/walk.onnx] [--seconds 40] [--stress]
       uv run python -m tools.walk_eval --long [--rest 30]

Every run also walks with 0.5 kg in each hand in turn and that arm in the carry pose walk_to uses, and judges every
joint, the arms too, by the same RMS and peak rules (Fable R1 actuation re-run, R1L-1; R4-AC-7). Torque is what
each drive applied in every physics step, two per control period, not the feedback read once a period (R4-AC-6).

`--long` adds the runs the 40 s gate cannot see (Fable R3 R3-AC-1, R4 R4-AC-1). First what walking by the clock
does, reported and not gated: ten minutes at 0.3 m/s, 60 s walks with 30 s stands, and the legs gate's ten 5 m laps
with a fixed rest; each ends in a trip or in a walk the supervisor refuses. Then the runs that must not: the legs
gate as docs/build.md section 9 gives it, ten laps and ten bottle tries, standing whenever `walk` refuses for as long
as it says, each try's walk back made with the bottle in the hand as `carry` models it, left and right in turn; and
the laps paced by the thermal model, where one lap is walked, the allowance it used is measured, and
each rest is as long as `lowlevel.safety`'s cooling rule needs to drain that much while standing. Each run prints how
fast each leg joint uses up its standstill overload allowance.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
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
from sim.model import set_hand_payload, trained_model_drift
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, JOINT_BY_NAME, JOINTS, LEG_JOINTS

RATED_MARGIN = 1.3
PEAK_MARGIN = 1.2
TRACKING_TOLERANCE = 0.35
"""Achieved speed must be within this fraction of the commanded speed, averaged over a segment."""
MAX_SECONDS = 86400.0
MAX_REST = 86400.0
"""Upper bounds on CLI and library durations, preventing tick-count overflow or indefinite hangs."""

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
            if not (math.isfinite(wanted) and math.isfinite(got)):
                return False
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
            rms = self.rms.get(joint.name, math.nan)
            peak = self.peak.get(joint.name, math.nan)
            if not math.isfinite(rms) or rms * RATED_MARGIN > joint.actuator.rated_torque:
                failures.append(
                    f"{joint.name}: RMS {rms:.1f} N·m against {joint.actuator.rated_torque:.0f} rated"
                )
            if not math.isfinite(peak) or peak * PEAK_MARGIN > joint.actuator.peak_torque:
                failures.append(
                    f"{joint.name}: peak {peak:.1f} N·m against {joint.actuator.peak_torque:.0f}"
                )
        return failures


class Torques:
    """Each drive's applied torque after every physics step, kept only while the loop walks.

    The physics steps twice per control period and a drive closes its own loop each step, so the feedback the loop
    reads once per period misses half the torque a joint sees: the knee's peak read 41.5 N·m per period against
    50.4 N·m per step (Fable R4 R4-AC-6). The gate judges what the drive applied.
    """

    def __init__(self, loop: ControlLoop, joints) -> None:
        self.samples: dict[str, list[float]] = {joint.name: [] for joint in joints}
        self._sim = loop.hardware
        self._had_instance_step = "step" in loop.hardware.__dict__
        self._prev_step = loop.hardware.step
        self._active = False

        def recorded() -> None:
            self._prev_step()
            if loop.behaviour == Behaviour.WALK:
                for name, values in self.samples.items():
                    values.append(self._sim.actuators[name].applied_torque)

        self._recorded = recorded
        self._attach()

    def _attach(self) -> None:
        if not self._active:
            self._sim.step = self._recorded
            self._active = True

    def close(self) -> None:
        if self._active:
            if self._sim.step is self._recorded:
                if self._had_instance_step:
                    self._sim.step = self._prev_step
                else:
                    del self._sim.step
            self._active = False

    def __enter__(self) -> Torques:
        self._attach()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def rms(self) -> dict[str, float]:
        return {name: float(np.sqrt(np.mean(np.square(v)))) if v else 0.0 for name, v in self.samples.items()}

    def peak(self) -> dict[str, float]:
        return {name: float(np.max(np.abs(v))) if v else 0.0 for name, v in self.samples.items()}


def _diverged(loop: ControlLoop) -> bool:
    """True when the simulated hardware behind `loop` has latched numerical divergence."""
    return bool(getattr(loop.hardware, "diverged", False))


def begin_walking(loop: ControlLoop, wait: bool = False) -> str | None:
    """Walk, as a skill does it: the loop takes the stand hold by itself after a second of zero command, so a segment
    that follows a stand must ask to walk again, and wait out the stand ramp first. Returns the reason if refused.

    With `wait`, a refusal for the overload allowance is stood out too, as docs/build.md section 9 tells a person to:
    stand until `walk` allows it. It gives up, and returns the refusal, once a second of standing drains nothing."""
    if _diverged(loop):
        return "simulation diverged"
    if loop.behaviour == Behaviour.WALK:
        return None
    supervisor = loop.robot.supervisor
    refused = loop.walk()
    while supervisor.mode == Mode.RUNNING and refused is not None:
        if _diverged(loop):
            return "simulation diverged"
        resting = wait and refused == supervisor.walk_rest(loop.robot.states)
        if refused != RAMPING and not resting:
            break
        if resting and not all(math.isfinite(v) for v in supervisor.overload.values()):
            break
        before = _peak(0.0, supervisor.overload.values())
        loop.run(1.0 if resting else loop.dt)
        if _diverged(loop):
            return "simulation diverged"
        if resting:
            if not all(math.isfinite(v) for v in supervisor.overload.values()):
                break
            after = _peak(0.0, supervisor.overload.values())
            if not math.isfinite(after) or after >= before:
                break
        refused = loop.walk()
    return "simulation diverged" if _diverged(loop) else refused


def run(policy_path: Path, seconds: float) -> Result:
    if not math.isfinite(seconds) or seconds < 1.0 or seconds > MAX_SECONDS:
        raise ValueError(f"seconds must be finite and between 1.0 and {MAX_SECONDS:g}, got {seconds!r}")
    sim = SimRobot()
    try:
        loop = ControlLoop(sim, OnnxPolicy(policy_path))
        loop.start()
        refused = loop.stand()
        if refused:
            return Result(False, refused, (), {}, {})
        loop.run(3.0)
        if _diverged(loop):
            return Result(False, "during stand: simulation diverged", (), {}, {})
        if loop.robot.supervisor.mode != Mode.RUNNING:
            return Result(False, f"during stand: {loop.robot.supervisor.reason}", (), {}, {})
        with Torques(loop, JOINTS) as torques:
            walking = 0
            sampled: list[dict[str, float]] = []
            segments = []
            for name, share, command in SEGMENTS:
                if any(command):
                    refused = begin_walking(loop)
                    if refused:
                        return Result(False, f"before '{name}': {refused}", tuple(segments), {}, {})
                if _diverged(loop):
                    return Result(False, f"before '{name}': simulation diverged", tuple(segments), {}, {})
                loop.targets.velocity = command
                ticks = round(share * seconds * CONTROL_RATE_HZ)
                settle = min(ticks // 3, round(1.5 * CONTROL_RATE_HZ))
                odometer = None
                for tick in range(ticks):
                    loop.tick()
                    if _diverged(loop):
                        return Result(False, f"during '{name}': simulation diverged", tuple(segments), {}, {})
                    if loop.robot.supervisor.mode != Mode.RUNNING:
                        return Result(
                            False, f"during '{name}': {loop.robot.supervisor.reason}", tuple(segments), {}, {}
                        )
                    if loop.behaviour == Behaviour.WALK:
                        walking += 1
                        if walking % round(0.5 * CONTROL_RATE_HZ) == 1:
                            sampled.append({name: sim.joint_angle(name) for name in sim.actuators})
                    if tick == settle:
                        odometer = Odometer(sim)
                    elif odometer:
                        odometer.update()
                if _diverged(loop):
                    return Result(False, f"during '{name}': simulation diverged", tuple(segments), {}, {})
                velocity = odometer.velocity() if odometer is not None else (math.nan, math.nan, math.nan)
                segments.append(Segment(name, command, velocity))
            if _diverged(loop):
                return Result(False, "simulation diverged", tuple(segments), {}, {})
            return Result(True, "", tuple(segments), torques.rms(), torques.peak(), tuple(sampled))
    finally:
        sim.close()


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
        return (
            not self.fell
            and math.isfinite(self.achieved)
            and math.isfinite(self.wanted)
            and self.achieved >= START_SHARE * self.wanted
        )


def starts(policy_path: Path) -> list[Start]:
    """Start from rest for each command in START_GRID, on a fresh robot each time."""
    policy = OnnxPolicy(policy_path)
    out = []
    for command in START_GRID:
        sim = SimRobot()
        try:
            loop = ControlLoop(sim, policy)
            loop.start()
            refused = loop.stand()
            if refused:
                out.append(Start(command, 0.0, refused))
                continue
            loop.run(3.0)
            if _diverged(loop):
                out.append(Start(command, 0.0, "simulation diverged"))
                continue
            refused = loop.walk()
            if refused:
                out.append(Start(command, 0.0, refused))
                continue
            loop.targets.velocity = command
            loop.run(1.5)
            if _diverged(loop):
                out.append(Start(command, 0.0, "simulation diverged"))
                continue
            odometer = Odometer(sim)
            diverged = False
            for _ in range(round(4.0 * CONTROL_RATE_HZ)):
                loop.tick()
                if _diverged(loop):
                    diverged = True
                    break
                odometer.update()
            if diverged or _diverged(loop):
                out.append(Start(command, 0.0, "simulation diverged"))
                continue
            if loop.robot.supervisor.mode != Mode.RUNNING:
                out.append(Start(command, 0.0, loop.robot.supervisor.reason))
                continue
            out.append(Start(command, _along(odometer.velocity(), command), ""))
        finally:
            sim.close()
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
    """Walk forward at 0.25 m/s under one disturbance. True if it walks without tripping."""
    if not math.isfinite(seconds) or seconds < 1.0 or seconds > MAX_SECONDS:
        raise ValueError(f"seconds must be finite and between 1.0 and {MAX_SECONDS:g}, got {seconds!r}")
    sim = SimRobot()
    try:
        model = sim.model
        base = model.body("base").id
        if case.base_mass:
            model.body_mass[base] += case.base_mass
            mujoco.mj_setConst(model, mujoco.MjData(model))
            mujoco.mj_forward(model, sim.data)
        if case.friction is not None:
            model.geom_friction[:, 0] = case.friction
        for node in sim.actuators.values():
            node.strength = case.strength
        loop = ControlLoop(sim, OnnxPolicy(policy_path))
        loop.start()
        refused = loop.stand()
        if refused:
            return False, f"refused to stand: {refused}"
        loop.run(3.0)
        if _diverged(loop):
            return False, "during stand: simulation diverged"
        refused = begin_walking(loop)
        if refused:
            return False, f"refused to walk: {refused}"
        loop.targets.velocity = (0.25, 0.0, 0.0)
        start = sim.base_position().copy()
        period, push = round(4 * CONTROL_RATE_HZ), round(0.1 * CONTROL_RATE_HZ)
        for tick in range(round(seconds * CONTROL_RATE_HZ)):
            phase = tick % period - period // 2
            sim.data.xfrc_applied[base, 1] = case.shove if 0 <= phase < push else 0.0
            loop.tick()
            if _diverged(loop):
                return False, f"fell after {tick / CONTROL_RATE_HZ:.1f} s: simulation diverged"
            if loop.robot.supervisor.mode != Mode.RUNNING:
                return False, f"fell after {tick / CONTROL_RATE_HZ:.1f} s: {loop.robot.supervisor.reason}"
        if _diverged(loop):
            return False, "simulation diverged"
        travelled = float(np.linalg.norm((sim.base_position() - start)[:2]))
        if not math.isfinite(travelled) or travelled < 0.08 * seconds:
            return False, f"stalled: walked {travelled:.1f} m in {seconds:.0f} s"
        return True, f"walked {travelled:.1f} m in {seconds:.0f} s"
    finally:
        sim.close()


CARRY_KG = 0.5
"""What the legs gate's 'bring me the bottle' puts in one hand."""


HANDS = ("left", "right")
"""pick uses the hand on the object's side, and the shipped gait is not symmetric: both are judged (R4-AC-7)."""


def carry(policy_path: Path, seconds: float = 20.0, kg: float = CARRY_KG, side: str = "left") -> tuple[list[str], str]:
    """Walk at LONG_SPEED with `kg` in the `side` hand and that arm in skills.robot.carry_pose, as walk_to carries what
    pick lifted (Fable R1 actuation re-run, R1L-1). Every joint, the arms too, is judged by the gate's RMS and peak
    rules on the torque applied in every physics step of walking. Returns the failures and a one-line summary."""
    from skills.robot import carry_pose

    if not math.isfinite(seconds) or seconds <= 0.0 or seconds > MAX_SECONDS or round(seconds * CONTROL_RATE_HZ) < 1:
        raise ValueError(
            f"seconds must be finite, at least one control tick, and at most {MAX_SECONDS:g}, got {seconds!r}"
        )
    sim = SimRobot()
    try:
        sim.set_hand_payload(side, kg)
        loop = ControlLoop(sim, OnnxPolicy(policy_path))
        loop.start()
        refused = loop.stand()
        if refused:
            return [f"refused to stand: {refused}"], "did not stand"
        loop.targets.arms.update(carry_pose(side))
        loop.targets.payload[side] = kg  # the feed-forward a weighed pick sets
        loop.run(4.0)
        if _diverged(loop):
            return ["simulation diverged"], f"carrying {kg:g} kg {side}: simulation diverged"
        refused = begin_walking(loop)
        if refused:
            return [f"refused to walk: {refused}"], "did not walk"
        loop.targets.velocity = (LONG_SPEED, 0.0, 0.0)
        with Torques(loop, loop.body.joints) as torques:
            for tick in range(round(seconds * CONTROL_RATE_HZ)):
                loop.tick()
                if _diverged(loop):
                    return (
                        [f"tripped after {tick / CONTROL_RATE_HZ:.1f} s: simulation diverged"],
                        f"carrying {kg:g} kg {side}: simulation diverged",
                    )
                if loop.robot.supervisor.mode != Mode.RUNNING:
                    reason = loop.robot.supervisor.reason
                    return [f"tripped after {tick / CONTROL_RATE_HZ:.1f} s: {reason}"], f"carrying {kg:g} kg {side}: tripped"
            if _diverged(loop):
                return ["simulation diverged"], f"carrying {kg:g} kg {side}: simulation diverged"
            rms, peaks = torques.rms(), torques.peak()
        failures = []
        for joint in loop.body.joints:
            rms_val = rms.get(joint.name, math.nan)
            peak_val = peaks.get(joint.name, math.nan)
            if not math.isfinite(rms_val) or rms_val * RATED_MARGIN > joint.actuator.rated_torque:
                failures.append(
                    f"{joint.name}: RMS {rms_val:.2f} N·m against {joint.actuator.rated_torque:g} rated"
                )
            if not math.isfinite(peak_val) or peak_val * PEAK_MARGIN > joint.actuator.peak_torque:
                failures.append(f"{joint.name}: peak {peak_val:.1f} N·m against {joint.actuator.peak_torque:g}")
        ankles = ", ".join(f"{name} {rms[name]:.2f}" for name in ("left_ankle_pitch", "right_ankle_pitch") if name in rms)
        worst_arm = max(
            (j.name for j in loop.body.joints if j.name.startswith(f"{side}_") and j not in LEG_JOINTS),
            key=lambda name: math.inf if not math.isfinite(rms[name]) else rms[name] / JOINT_BY_NAME[name].actuator.rated_torque,
        )
        summary = (
            f"carrying {kg:g} kg in the {side} hand, carry pose, {seconds:.0f} s: ankle pitch RMS {ankles} N·m; "
            f"busiest {side} arm joint {worst_arm} RMS {rms[worst_arm]:.2f} N·m"
        )
        return failures, summary
    finally:
        sim.close()


LONG_SECONDS = 600.0
LONG_SPEED = MAX_SPEED[0]
LAPS, LAP_METRES = 10, 5.0
"""The legs gate in docs/build.md section 9: 5 m ten times in a row."""
Phase = tuple[tuple[float, float, float], float] | tuple[tuple[float, float, float], float, str]
"""A velocity command and how long it is held, seconds. A zero command is a rest: the loop takes the stand hold. A
third item names the hand that holds CARRY_KG through the phase."""


def hold(loop: ControlLoop, side: str = "", kg: float = CARRY_KG) -> None:
    """Put `kg` in the `side` hand as `carry` does: the mass on the hand, the arm in skills.robot.carry_pose, and the
    feed-forward a weighed pick sets. The other hand, or both with no side, is emptied and hangs again."""
    from skills.robot import carry_pose

    for hand in HANDS:
        wanted, had = (kg if hand == side else 0.0), loop.targets.payload.get(hand, 0.0)
        if wanted == had:
            continue
        if hasattr(loop.hardware, "set_hand_payload"):
            loop.hardware.set_hand_payload(hand, wanted)
        else:
            set_hand_payload(loop.hardware.model, loop.hardware.data, hand, wanted)
        loop.targets.payload[hand] = wanted
        for name, angle in carry_pose(hand).items():
            loop.targets.arms[name] = angle if wanted else JOINT_BY_NAME[name].default


def lap_schedule(rest: float, laps: int = LAPS, metres: float = LAP_METRES) -> list[Phase]:
    """The legs gate as commands: walk `metres` at LONG_SPEED, rest `rest` seconds standing, `laps` times."""
    if not math.isfinite(rest) or rest < 0.0 or rest > MAX_REST:
        raise ValueError(f"rest must be finite and between 0.0 and {MAX_REST:g}, got {rest!r}")
    return [((LONG_SPEED, 0.0, 0.0), metres / LONG_SPEED), ((0.0, 0.0, 0.0), rest)] * laps


def thermal_rest(gained: Mapping[str, float], torque: Mapping[str, float]) -> float:
    """Seconds of standing that drain the overload allowance one lap used, by the supervisor's own cooling rule.

    `gained` is each joint's allowance used by one lap, `torque` its RMS torque in the stand hold (0 if left out).
    lowlevel.safety drains a joint below its standstill rating at (1 - (torque / stall)^2) / cooling_time per second,
    so the rest is gained * cooling_time / that margin, for the slowest joint, rounded up to a whole second. inf when
    no rest can do it: one lap alone reaches the trip, a joint stands at or above its rating, or an input is non-finite.
    """
    for value in torque.values():
        if not math.isfinite(value):
            return math.inf
    rest = 0.0
    for name, used in gained.items():
        if not math.isfinite(used):
            return math.inf
        if used <= 0.0:
            continue
        if used >= LIMITS.overload_trip:
            return math.inf
        actuator = JOINT_BY_NAME[name].actuator
        held = abs(torque.get(name, 0.0))
        if held >= actuator.stall_torque or not math.isinf(allowed_seconds(actuator, held)):
            return math.inf
        margin = 1.0 - (held / actuator.stall_torque) ** 2
        if not math.isfinite(margin) or margin <= 0.0:
            return math.inf
        needed = used * LIMITS.cooling_time / margin
        if not math.isfinite(needed):
            return math.inf
        rest = max(rest, needed)
    return float(math.ceil(rest))


def _peak(current: float, values: Iterable[float]) -> float:
    """Maximum over `current` and `values`, propagating NaN instead of Python's `max()` silently dropping it."""
    best = current
    for value in values:
        if math.isnan(value):
            return math.nan
        if not math.isnan(best) and value > best:
            best = value
    return best


@dataclass(frozen=True)
class Endurance:
    name: str
    seconds: float
    """Seconds run: the whole schedule, or up to the trip."""
    tripped: str
    """The supervisor's reason for a trip or for refusing a walk, or empty if the schedule ran to its end."""
    allowance: dict[str, float]
    """Each leg joint's share of its standstill overload allowance used at the end; the supervisor trips at
    LIMITS.overload_trip."""
    hottest: tuple[str, float] = ("", 0.0)
    """The joint with the highest winding temperature at the end, and that temperature in C."""
    walks: int = 0
    """Walk phases begun. A run that ended early ended in this walk, or was refused the one after it."""
    refused: bool = False
    """It ended because `walk` refused to start, not because the supervisor tripped."""
    longest_wait: float = 0.0
    """The longest stand waited for `walk` to allow the next walk, seconds. Zero unless the run waits."""
    peak: float = 0.0
    """The highest allowance any leg joint reached during the run."""
    rms: Mapping[str, float] | None = None
    """RMS torque of each leg joint over the physics steps spent walking."""

    @property
    def ok(self) -> bool:
        leg_names = {j.name for j in LEG_JOINTS}
        return (
            not self.tripped
            and not self.refused
            and math.isfinite(self.seconds)
            and self.seconds >= 0.0
            and math.isfinite(self.peak)
            and math.isfinite(self.longest_wait)
            and math.isfinite(self.hottest[1])
            and leg_names <= self.allowance.keys()
            and all(math.isfinite(v) for v in self.allowance.values())
            and (
                self.rms is None
                or (leg_names <= self.rms.keys() and all(math.isfinite(v) for v in self.rms.values()))
            )
        )

    def slope(self, joint: str) -> float:
        """Allowance gained per second over the run; nan when inputs are invalid or non-finite."""
        used = self.allowance[joint]
        if not (math.isfinite(used) and math.isfinite(self.seconds)) or self.seconds < 0.0:
            return math.nan
        if self.seconds == 0.0:
            return 0.0 if used == 0.0 else math.nan
        rate = used / self.seconds
        return rate if math.isfinite(rate) else math.nan

    def seconds_to_trip(self, joint: str) -> float:
        """How long the same duty takes to use the allowance up from zero. inf for a joint that gains nothing;
        nan when the slope is non-finite."""
        rate = self.slope(joint)
        if not math.isfinite(rate):
            return math.nan
        return LIMITS.overload_trip / rate if rate > 0.0 else math.inf


def endurance(name: str, loop: ControlLoop, schedule: list[Phase], wait: bool = False) -> Endurance:
    """Run `schedule` on a standing robot and read the supervisor's overload tally. It ends at the first trip, or at
    the first walk the supervisor refuses. With `wait` a walk refused for the allowance is stood out instead, as the
    legs gate tells a person to (Fable R4 R4-AC-1)."""
    for _, phase_seconds, *_ in schedule:
        if not math.isfinite(phase_seconds) or phase_seconds < 0.0 or phase_seconds > MAX_SECONDS:
            raise ValueError(
                f"phase seconds must be finite and between 0.0 and {MAX_SECONDS:g}, got {phase_seconds!r}"
            )
    overload = loop.robot.supervisor.overload
    start = loop.hardware.now()
    tripped, refused, walks, longest, peak = "", False, 0, 0.0, _peak(0.0, overload.values())
    if _diverged(loop):
        tripped = "simulation diverged"
    with Torques(loop, LEG_JOINTS) as torques:
        for command, seconds, *hand in schedule:
            if tripped or _diverged(loop):
                tripped = tripped or "simulation diverged"
                break
            hold(loop, *hand)
            if any(command):
                asked = loop.hardware.now()
                tripped = begin_walking(loop, wait) or ""
                if _diverged(loop):
                    tripped = "simulation diverged"
                refused = bool(tripped) and not _diverged(loop) and loop.robot.supervisor.mode == Mode.RUNNING
                walks += not tripped
                if wait and not tripped:
                    longest = max(longest, loop.hardware.now() - asked)
            loop.targets.velocity = command
            for _ in range(round(seconds * CONTROL_RATE_HZ)):
                if tripped:
                    break
                loop.tick()
                peak = _peak(peak, overload.values())
                if _diverged(loop):
                    tripped = "simulation diverged"
                elif loop.robot.supervisor.mode != Mode.RUNNING:
                    tripped = loop.robot.supervisor.reason
            peak = _peak(peak, overload.values())
            if _diverged(loop) and not tripped:
                tripped = "simulation diverged"
            if tripped:
                break
        rms = torques.rms()
    if _diverged(loop) and not tripped:
        tripped = "simulation diverged"
    return Endurance(
        name,
        loop.hardware.now() - start,
        tripped,
        {j.name: overload[j.name] for j in LEG_JOINTS},
        _hottest(loop),
        walks,
        refused,
        longest,
        peak,
        rms,
    )


def _hottest(loop: ControlLoop) -> tuple[str, float]:
    states = loop.robot.states
    for joint in loop.body.joints:
        temp = float(states[joint.name].temperature)
        if not math.isfinite(temp):
            return joint.name, temp
    joint = max(loop.body.joints, key=lambda j: states[j.name].temperature)
    return joint.name, float(states[joint.name].temperature)


def standing_torque(loop: ControlLoop, seconds: float = 2.0) -> dict[str, float]:
    """RMS torque of each leg joint in the stand hold: settle out of the walk, finish the ramp, then sample.
    Fails closed with NaN torques if the supervisor trips or the robot does not settle into Behaviour.STAND."""
    if not math.isfinite(seconds) or seconds <= 0.0 or seconds > MAX_SECONDS or round(seconds * CONTROL_RATE_HZ) < 1:
        raise ValueError(
            f"seconds must be finite, at least one control tick, and at most {MAX_SECONDS:g}, got {seconds!r}"
        )
    failed = {j.name: math.nan for j in LEG_JOINTS}
    if _diverged(loop) or loop.robot.supervisor.mode != Mode.RUNNING:
        return failed
    loop.targets.velocity = (0.0, 0.0, 0.0)
    for _ in range(round(10.0 * CONTROL_RATE_HZ)):
        if _diverged(loop) or loop.robot.supervisor.mode != Mode.RUNNING:
            return failed
        if loop.behaviour != Behaviour.WALK:
            break
        loop.tick()
    for _ in range(round(RAMP_SECONDS * CONTROL_RATE_HZ)):
        if _diverged(loop) or loop.robot.supervisor.mode != Mode.RUNNING or loop.behaviour != Behaviour.STAND:
            return failed
        loop.tick()
    if _diverged(loop) or loop.robot.supervisor.mode != Mode.RUNNING or loop.behaviour != Behaviour.STAND:
        return failed
    samples: dict[str, list[float]] = {j.name: [] for j in LEG_JOINTS}
    for _ in range(round(seconds * CONTROL_RATE_HZ)):
        loop.tick()
        if _diverged(loop) or loop.robot.supervisor.mode != Mode.RUNNING or loop.behaviour != Behaviour.STAND:
            return failed
        for joint in LEG_JOINTS:
            samples[joint.name].append(loop.robot.states[joint.name].torque)
    if _diverged(loop):
        return failed
    return {name: float(np.sqrt(np.mean(np.square(values)))) for name, values in samples.items()}


def _failed_stand_endurance(name: str, exc: RuntimeError) -> Endurance:
    return Endurance(
        name=name,
        seconds=0.0,
        tripped=str(exc) or "standing failed",
        allowance={j.name: math.nan for j in LEG_JOINTS},
        peak=math.nan,
        rms=None,
    )


def lap_rest(policy_path: Path, metres: float = LAP_METRES) -> tuple[float, Endurance]:
    """The rest the thermal model gives one lap: walk it, measure the allowance it used and the stand hold's torque,
    and take thermal_rest of them. Returns the rest and the lap; the rest is inf when no rest drains one lap."""
    try:
        loop = standing(policy_path)
    except RuntimeError as exc:
        return math.inf, _failed_stand_endurance("one lap", exc)
    try:
        before = dict(loop.robot.supervisor.overload)
        lap = endurance("one lap", loop, [((LONG_SPEED, 0.0, 0.0), metres / LONG_SPEED)])
        if not lap.ok:
            reason = lap.tripped or "non-finite endurance telemetry"
            return math.inf, dataclasses.replace(lap, tripped=f"the first lap: {reason}")
        gained = {name: used - before[name] for name, used in lap.allowance.items()}
        stand_torque = standing_torque(loop)
        if _diverged(loop):
            return math.inf, dataclasses.replace(lap, tripped="settling after the first lap: simulation diverged")
        if loop.robot.supervisor.mode != Mode.RUNNING:
            reason = loop.robot.supervisor.reason or "tripped during stand settle"
            return math.inf, dataclasses.replace(lap, tripped=f"settling after the first lap: {reason}")
        if loop.behaviour != Behaviour.STAND:
            return math.inf, dataclasses.replace(
                lap, tripped=f"settling after the first lap: robot in '{loop.behaviour.value}', not stand"
            )
        rest = thermal_rest(gained, stand_torque)
        if math.isinf(rest):
            return rest, dataclasses.replace(lap, tripped="the thermal model allows no rest that drains one lap")
        return rest, lap
    finally:
        loop.hardware.close()


def _endurance_on_fresh_stand(
    name: str, policy_path: Path, schedule: list[Phase], wait: bool = False
) -> Endurance:
    try:
        loop = standing(policy_path)
    except RuntimeError as exc:
        return _failed_stand_endurance(name, exc)
    try:
        return endurance(name, loop, schedule, wait=wait)
    finally:
        loop.hardware.close()


def paced_laps(policy_path: Path, laps: int = LAPS, metres: float = LAP_METRES) -> tuple[float, Endurance]:
    """The legs gate with the rests the thermal model allows: `laps` laps on a fresh robot, each followed by lap_rest.
    Returns the rest and the run; the rest is inf, and the run a failure, when no rest drains one lap (Fable R3
    R3-AC-1)."""
    rest, lap = lap_rest(policy_path, metres)
    if math.isinf(rest) or rest > MAX_REST:
        reason = lap.tripped or f"the thermal model requires {rest:.0f} s rest (> {MAX_REST:g} s limit)"
        return math.inf, dataclasses.replace(
            lap,
            name=f"{laps} laps of {metres:g} m, rests from the thermal model",
            tripped=reason,
        )
    title = f"{laps} laps of {metres:g} m, {rest:.0f} s rests from the thermal model"
    return rest, _endurance_on_fresh_stand(title, policy_path, lap_schedule(rest, laps, metres))


def standing(policy_path: Path) -> ControlLoop:
    policy = OnnxPolicy(policy_path)
    sim = SimRobot()
    try:
        loop = ControlLoop(sim, policy)
        loop.start()
        refused = loop.stand()
        if refused:
            raise RuntimeError(f"the simulated robot refused to stand: {refused}")
        loop.run(3.0)
        if _diverged(loop):
            raise RuntimeError("the simulated robot diverged while standing: simulation diverged")
        if loop.robot.supervisor.mode != Mode.RUNNING:
            reason = loop.robot.supervisor.reason
            raise RuntimeError(f"the simulated robot tripped while standing: {reason}")
        return loop
    except BaseException:
        sim.close()
        raise


RULE_WALK, RULE_STAND = 60.0, 30.0
"""The clock rule docs/build.md section 9 used to give: no walk longer than 60 s without a 30 s stand."""
CLOCK_REST = 30.0
"""The rest between laps section 9 used to give."""
BOTTLE_TRIES = 10
BOTTLE_TRY: tuple[tuple[float, float, bool], ...] = (
    (2.0, 5.0, False),
    (1.0, 16.0, False),
    (0.0, 4.0, True),
    (2.0, 5.0, True),
    (1.0, 4.0, True),
    (0.0, 16.0, False),
)
"""One 'bring me the bottle' from 3 m as metres walked, seconds stood after them, and whether the bottle is in the
hand: 2 m, a look, 1 m, the pick, and the same back to hand it over. The pick's last 4 s lift the bottle and fold the
arm, as `carry` stands before it walks, and the bottle leaves the hand 4 s after the walk back ends, in the stand
hold."""


def gate_schedule(laps: int = LAPS, tries: int = BOTTLE_TRIES) -> list[Phase]:
    """The legs gate: the laps with no rest but the one `walk` asks for, then the bottle tries. pick takes the hand on
    the bottle's side, so the tries carry it left and right in turn."""
    lap: list[Phase] = [((LONG_SPEED, 0.0, 0.0), LAP_METRES / LONG_SPEED), ((0.0, 0.0, 0.0), 2.0)]
    schedule = lap * laps
    for number in range(tries):
        for metres, stood, held in BOTTLE_TRY:
            hand = (HANDS[number % len(HANDS)],) if held else ()
            if metres:
                schedule.append(((LONG_SPEED, 0.0, 0.0), metres / LONG_SPEED, *hand))
            schedule.append(((0.0, 0.0, 0.0), stood, *hand))
    return schedule


def clock_runs(policy_path: Path, rest: float = CLOCK_REST) -> list[Endurance]:
    """What walking by the clock does, through the shipped supervisor: a continuous walk, the old 60 s walk and 30 s
    stand rule, and the laps with a fixed rest. Each is expected to end early, in a trip or in a walk the supervisor
    refuses; they are printed to show why the gate's rule is `status` and no clock, and they gate nothing. Section
    9's numbers are these (tests/test_review_r4_guide.py reads them)."""
    laps_schedule = lap_schedule(rest)
    return [
        _endurance_on_fresh_stand(
            f"{LONG_SECONDS:.0f} s at {LONG_SPEED} m/s", policy_path, [((LONG_SPEED, 0.0, 0.0), LONG_SECONDS)]
        ),
        _endurance_on_fresh_stand(
            f"{RULE_WALK:.0f} s walks, {RULE_STAND:.0f} s stands",
            policy_path,
            [((LONG_SPEED, 0.0, 0.0), RULE_WALK), ((0.0, 0.0, 0.0), RULE_STAND)] * 4,
        ),
        _endurance_on_fresh_stand(
            f"{LAPS} laps of {LAP_METRES:.0f} m, {rest:.0f} s rests", policy_path, laps_schedule
        ),
    ]


def gate_runs(policy_path: Path) -> list[Endurance]:
    """The runs that must not trip: the legs gate as section 9 gives it, standing until `walk` allows each walk, and
    the laps with the thermal model's own rest."""
    return [
        _endurance_on_fresh_stand(
            f"the legs gate: {LAPS} laps of {LAP_METRES:.0f} m, then {BOTTLE_TRIES} bottle tries carrying {CARRY_KG:g} kg "
            "back, standing until walk is allowed",
            policy_path,
            gate_schedule(),
            wait=True,
        ),
        paced_laps(policy_path)[1],
    ]


def report_endurance(result: Endurance) -> None:
    if result.refused:
        how = f"walk {result.walks + 1} REFUSED after {result.seconds:.0f} s: {result.tripped}"
    elif result.tripped:
        how = f"TRIP after {result.seconds:.0f} s, in walk {result.walks}: {result.tripped}"
    elif not result.ok:
        how = f"FAIL after {result.seconds:.0f} s: non-finite telemetry"
    else:
        how = f"ok, {result.seconds:.0f} s"
    print(f"  {result.name}: {how}")
    print(f"  highest allowance reached {result.peak:.2f}; longest stand waiting for walk {result.longest_wait:.0f} s")
    print(f"  {'joint':<22}{'RMS N·m':>9}{'allowance':>10}{'per 1000 s':>12}{'trips after':>13}")
    for joint in LEG_JOINTS:
        after = result.seconds_to_trip(joint.name)
        rms_val = result.rms[joint.name] if result.rms is not None else math.nan
        trip_str = "nan" if math.isnan(after) else "never" if math.isinf(after) else f"{after:.0f} s"
        print(
            f"  {joint.name:<22}{rms_val:>9.2f}{result.allowance[joint.name]:>10.2f}"
            f"{1000.0 * result.slope(joint.name):>12.2f}{trip_str:>13}"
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
        if not math.isfinite(duration) or duration <= 0.0:
            return (math.nan, math.nan, math.nan)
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
        help=f"also walk by the clock (reported) and the legs gate's {LAPS} laps and bottle tries; a trip there fails",
    )
    parser.add_argument(
        "--rest", type=float, default=CLOCK_REST, help="seconds standing between the fixed-rest laps of --long"
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds < 1.0 or args.seconds > MAX_SECONDS:
        print(
            f"--seconds must be finite and between 1.0 and {MAX_SECONDS:g}, got {args.seconds!r}",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.rest) or args.rest < 0.0 or args.rest > MAX_REST:
        print(
            f"--rest must be finite and between 0.0 and {MAX_REST:g}, got {args.rest!r}",
            file=sys.stderr,
        )
        return 2
    if not args.policy.exists():
        print(f"{args.policy} does not exist. Train one: uv run --extra train python -m sim.train.train")
        return 2
    drift = trained_model_drift(args.policy.with_suffix(".trained_model.json"))
    if drift:
        print("  note: policy model drift:")
        for line in drift:
            print(f"    {line}")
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
    carried = []
    for side in HANDS:
        failures, carry_summary = carry(args.policy, side=side)
        print(f"  {'ok  ' if not failures else 'FAIL'} {carry_summary}")
        for failure in failures:
            print(f"  CARRY {side} hand, {failure}")
        carried += failures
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
        print(f"  by the clock (reported, not gated; a walk starts at {LIMITS.overload_walk} or less, the trip is at "
              f"{LIMITS.overload_trip}):")
        for clock_run in clock_runs(args.policy, args.rest):
            report_endurance(clock_run)
        print("  the legs gate (any trip or refusal fails):")
        for gate_run in gate_runs(args.policy):
            report_endurance(gate_run)
            verdict = verdict and gate_run.ok
    print("walks and the actuators cope" if verdict else "NOT passing")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
