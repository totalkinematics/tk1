"""Fit an actuator model to a bench step log and hand it to the simulator.

Model of a free output: J * acceleration = torque - b * velocity - tau_c * sign(velocity).
J is the reflected rotor inertia, b the viscous damping, tau_c the Coulomb friction. The fit sees only the torque and
speed the actuator reports, so it cannot see a wrong torque constant: that scales all three numbers and leaves the
residual alone. C4's hold against a hanging weight checks the torque constant (`sysid.bench hold` prints the ratio).

  uv run python -m sysid.fit logs/bench/LL4_step.csv --model RS03
prints PASS, PASS WITH NOTE or FAIL, the bench gate's one verdict. Two questions go into it:
- Does the model explain the log? The fit's RMS residual is judged against the log's own RMS torque: at most
  RESIDUAL_SHARE passes, up to RESIDUAL_NOTE passes with a note that gives the unexplained torque in N·m, more
  fails. A tolerance set against rated torque passed every log, an empty model included, because the step test's
  torque is a few percent of rated (Fable R3 R3-AC-3, R3-SW-13). This gates every model.
- Is the actuator the one the walking policy was trained on? Inertia, friction and damping inside the ranges
  training randomised (`sim.train.env.Ranges`) around the values recorded beside the policy when it was trained
  (`sim.model.TRAINED_ON_JSON`). Outside them is a FAIL for a model only the legs use (TRAINED_GATES) and a note
  for the others, which a retrain clears: the record then holds the measured values.
It also prints the loop delay, the time from a torque step in the log's commanded column to the reported torque plus
one control period, against the action delay training randomised: longer is a note, as inertia is for the arm models.
A model that explains its log is written to assets/actuator_models_<date>.json whatever the second answer. The
simulator reads assets/actuator_models.json only, so nothing changes under the shipped policy until that file is
committed with a policy retrained on it (Fable R4 R4-AC-8).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np

from sim.model import (
    ACTUATOR_MODELS_JSON,
    ARMATURE,
    FRICTION_LOSS,
    JOINT_DAMPING,
    TRAINED_ON_JSON,
    TRAINING_TIMESTEP,
    trained_model_drift,
)
from spec.actuators import ACTUATORS
from spec.robot import ARM_JOINTS, CONTROL_RATE_HZ, GAINS, LEG_JOINTS

RESIDUAL_SHARE = 0.20
"""A fit whose RMS residual is at most this share of the RMS of the torque it fits passes outright. On a noiseless
simulated free output the true model leaves 5 to 9%, and a model that explains nothing leaves 100%."""
RESIDUAL_NOTE = 0.40
"""Up to this share it passes with a note. 20% of the step log's torque is 0.2 N·m on the RS03 and under 0.1 N·m on
the RS02, and torque ripple of 2 to 3% of rated, which every manual's cogging calibration says to expect, leaves 25
to 28% (Fable R4 R4-AC-8). No real log exists yet: at C4, record the share each healthy actuator leaves and set
RESIDUAL_SHARE from them; this band goes then."""
TRAINED_GATES = frozenset(j.actuator.model for j in LEG_JOINTS) - frozenset(j.actuator.model for j in ARM_JOINTS)
"""Models only the legs use (RS03, RS06). The walking policy is the only thing trained, so for these a value outside
its ranges fails the gate. The RS02 and RS00 also sit in the arms, which order 2 buys on the RS02's verdict, and the
EL05 is in no leg: for them it is a note, to retrain before the legs."""
ARMATURE_BAND = (0.7, 1.5)
FRICTION_BAND = (0.5, 2.0)
"""Fitted value over the simulator's. These are the ranges `sim.train.env.Ranges` randomises armature and friction
loss over (tests/test_bench.py holds the two equal): outside them the shipped policy never saw this actuator."""
DAMPING_SHARE = 0.15
"""Training varies each joint's kd by this share either way (`Ranges.gain`). The fitted viscous damping may differ
from the simulator's by at most this share of the joint's kd; more is damping the policy never saw."""
DELAY_SUBSTEPS = (0, 2)
"""The action delay training randomises, in physics steps of TRAINING_TIMESTEP (`sim.train.env.Ranges.delay_substeps`;
tests/test_bench.py holds the two equal)."""
SMOOTH = 9
"""Samples in the moving average. Speed and torque get the same one: smoothing the speed alone smears each torque
step over 18 ms of acceleration that the unsmoothed torque does not show, which was most of the old residual."""


@dataclass(frozen=True)
class Fit:
    armature: float
    damping: float
    friction_loss: float
    residual: float
    """RMS torque error of the fit, N·m."""
    samples: int
    signal: float = 0.0
    """RMS of the torque the fit was made on, N·m: what a model that explains nothing would leave as its residual."""


def fit(time: np.ndarray, torque: np.ndarray, velocity: np.ndarray, extra_inertia: float = 0.0) -> Fit:
    """Least squares on torque = J*a + b*v + tau_c*sign(v), over samples where the output is moving.

    `extra_inertia` is the inertia of anything bolted to the output, such as the lever arm. It is subtracted.

    Of samples that share a timestamp only the last is kept: a burst of feedback frames recorded with one time made
    the time step zero, and the acceleration divided by it was thousands of times too large (Neon review 2026-12-02,
    M9). run_profile now records one sample a period; this keeps older logs fit to read.
    """
    if len(time) == 0:
        raise ValueError("the log has no samples")
    if not (np.all(np.isfinite(time)) and np.all(np.isfinite(torque)) and np.all(np.isfinite(velocity))):
        raise ValueError("the log contains non-finite samples")
    if not math.isfinite(extra_inertia):
        raise ValueError("extra_inertia must be finite")
    keep = np.append(np.diff(time) > 1.0e-4, True)
    time, torque, velocity = time[keep], torque[keep], velocity[keep]
    if len(time) < max(SMOOTH, 2):  # np.gradient and the smoothing window raised shape errors (tk1-control-3 R3-6)
        raise ValueError(f"the log holds {len(time)} distinct times, fewer than {max(SMOOTH, 2)}: run the step test again")
    dt = np.maximum(np.gradient(time), 1.0e-6)
    window = np.ones(SMOOTH) / SMOOTH
    smooth = np.convolve(velocity, window, mode="same")
    measured = np.convolve(torque, window, mode="same")
    acceleration = np.gradient(smooth) / dt
    moving = np.abs(smooth) > 0.05
    moving[:8] = moving[-8:] = False
    if moving.sum() < 50:
        raise ValueError("the output barely moved. Run the step test with the output free to turn.")
    design = np.column_stack([acceleration[moving], smooth[moving], np.sign(smooth[moving])])
    solution, *_ = np.linalg.lstsq(design, measured[moving], rcond=None)
    residual = float(np.sqrt(np.mean((design @ solution - measured[moving]) ** 2)))
    return Fit(
        float(solution[0] - extra_inertia),
        float(solution[1]),
        float(solution[2]),
        residual,
        int(moving.sum()),
        float(np.sqrt(np.mean(measured[moving] ** 2))),
    )


def unexplained(result: Fit) -> str | None:
    """Why the model does not explain its log, or None. Nothing fixes this but a better log."""
    if result.armature <= 0 or result.damping < 0 or result.friction_loss < 0:
        return (
            f"the fit is not physical (J {result.armature:.4f}, b {result.damping:.3f}, friction "
            f"{result.friction_loss:.3f}). Check the log and the extra inertia"
        )
    if not result.residual <= RESIDUAL_NOTE * result.signal:
        share = result.residual / result.signal if result.signal > 0.0 else float("inf")
        return (
            f"residual {result.residual:.3f} N·m is {share:.0%} of the log's {result.signal:.3f} N·m RMS torque, over the "
            f"{RESIDUAL_NOTE:.0%} allowed: the model does not explain this log"
        )
    return None


def trained_on(model: str, record: Path = TRAINED_ON_JSON) -> tuple[float, float, float]:
    """(inertia, friction, damping) the walking policy was trained on: the record written beside it, else the
    simulator's placeholders, which is what a policy with no record was trained on."""
    if record.exists():
        known = json.loads(record.read_text()).get(model)
        if known:
            return known["armature"], known["friction_loss"], known["damping"]
    return ARMATURE[model], FRICTION_LOSS[model], JOINT_DAMPING[model]


def untrained(result: Fit, model: str, record: Path = TRAINED_ON_JSON) -> list[str]:
    """Each fitted number outside the range the walking policy was trained on, with the value it was trained on."""
    inertia, friction, damping = trained_on(model, record)
    out = []
    for name, value, reference, (low, high) in (
        ("inertia", result.armature, inertia, ARMATURE_BAND),
        ("friction", result.friction_loss, friction, FRICTION_BAND),
    ):
        if not low * reference <= value <= high * reference:
            out.append(
                f"{name} {value:.4f} is {value / reference:.1f} times the {reference:g} the policy was trained on "
                f"(it saw {low} to {high} times)"
            )
    allowed = DAMPING_SHARE * GAINS[model].kd
    if abs(result.damping - damping) > allowed:
        out.append(
            f"damping {result.damping:.3f} N·m·s/rad against the {damping:g} the policy was trained on "
            f"(it saw within {allowed:.3f} of it)"
        )
    return out


def failures(result: Fit, model: str, record: Path = TRAINED_ON_JSON) -> list[str]:
    """Why this actuator fails the bench gate. Empty for PASS and for PASS WITH NOTE."""
    bad_fit = unexplained(result)
    if bad_fit is not None:
        return [bad_fit]
    return untrained(result, model, record) if model in TRAINED_GATES else []


def notes(result: Fit, model: str, record: Path = TRAINED_ON_JSON) -> list[str]:
    """What a passing verdict still has to say: torque the model has no term for, and, for a model the arms also
    use, numbers outside what the walking policy was trained on."""
    if unexplained(result) is not None:
        return []  # a model that does not explain its log has no numbers worth a note
    out = []
    if result.residual > RESIDUAL_SHARE * result.signal:
        out.append(
            f"{result.residual:.3f} N·m of torque the model has no term for (ripple, cogging or reading noise), "
            f"{result.residual / result.signal:.0%} of the log's RMS torque. Over {RESIDUAL_SHARE:.0%} this passes only "
            f"until real logs set the limit: write the share in the build log"
        )
    if model not in TRAINED_GATES:
        legs = sorted({j.name.split("_", 1)[1] for j in LEG_JOINTS if j.actuator.model == model})
        then = f"it also drives the {' and '.join(legs)}: retrain on the measured model before the legs" if legs else (
            "no leg joint uses it, so nothing is retrained for it"
        )
        out += [f"{problem}; {then}" for problem in untrained(result, model, record)]
    return out


def verdict(result: Fit, model: str, record: Path = TRAINED_ON_JSON) -> bool:
    """True when this actuator passes the bench gate, with or without notes."""
    return not failures(result, model, record)


def step_delay(time: np.ndarray, command: np.ndarray, torque: np.ndarray, window: float = 0.1) -> float | None:
    """Seconds from a step in the commanded torque to the first reported torque that has moved half the step, the
    median over the log's steps, or None if no step shows within `window`. The bench sends and reads at 500 Hz, so
    this is the time from a command frame to torque at the drive, to 2 ms (review 2026-12-01, TKC-5)."""
    delays = []
    for i in np.flatnonzero(np.abs(np.diff(command)) > 1e-6) + 1:
        jump = command[i] - command[i - 1]
        moved = (torque[i:] - torque[i - 1]) * np.sign(jump) >= 0.5 * abs(jump)
        hits = np.flatnonzero(moved & (time[i:] - time[i] <= window))
        if hits.size:
            delays.append(time[i + hits[0]] - time[i])
    return float(np.median(delays)) if delays else None


def loop_delay(delay: float | None) -> tuple[str, str | None]:
    """The line on the loop delay, and a note if it is longer than the walking policy was trained on. On the robot the
    policy also acts on a reading one control period old, so that is added to what the bench measured."""
    if delay is None:
        # It printed PASS: a drive that never shows its torque within 100 ms is slower than training ever saw (M9)
        line = "loop delay: no torque step in the log shows in the reported torque within 100 ms"
        return line, f"{line}, so the delay is unknown. Rerun the step test; if it repeats, the drive is slower than the walking policy ever saw"
    trained = DELAY_SUBSTEPS[1] * TRAINING_TIMESTEP
    total = delay + 1.0 / CONTROL_RATE_HZ
    line = (
        f"loop delay: {delay * 1000:.0f} ms from a torque command to the reported torque, {total * 1000:.0f} ms with "
        f"one {1000 / CONTROL_RATE_HZ:.0f} ms control period; training randomised {DELAY_SUBSTEPS[0] * TRAINING_TIMESTEP * 1000:.0f} "
        f"to {trained * 1000:.0f} ms"
    )
    if total <= trained + 1e-9:
        return line, None
    return line, f"{line}: longer than the walking policy ever saw. Retrain with a longer delay before the legs"


def load_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(time, reported torque, velocity, commanded torque) of a bench log."""
    with path.open() as handle:
        rows = [
            (float(r["time"]), float(r["torque"]), float(r["velocity"]), float(r["torque_command"]))
            for r in csv.DictReader(handle)
        ]
    if not rows:
        raise ValueError(f"{path} holds no samples: the step test stopped before its first, or the file is not its log")
    data = np.array(rows)
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3]


def dated(today: date | None = None) -> Path:
    """Where today's measured models go: beside the file the simulator reads, never that file."""
    return ACTUATOR_MODELS_JSON.with_name(f"actuator_models_{(today or date.today()).isoformat()}.json")


def save(model: str, result: Fit, path: Path) -> None:
    known = json.loads(path.read_text()) if path.exists() else {}
    known[model] = asdict(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, indent=1) + "\n")


def main(argv: list[str] | None = None, models_json: Path | None = None, record: Path = TRAINED_ON_JSON) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", type=Path)
    parser.add_argument("--model", required=True, choices=sorted(ACTUATORS))
    parser.add_argument(
        "--extra-inertia", type=float, default=0.0, help="kg·m² of whatever is bolted to the output"
    )
    args = parser.parse_args(argv)
    models_json = models_json or dated()
    try:
        time, torque, velocity, command = load_log(args.log)
        result = fit(time, torque, velocity, extra_inertia=args.extra_inertia)
    except ValueError as error:
        raise SystemExit(f"FAIL {args.model}: {error}") from None
    failed, noted = failures(result, args.model, record), notes(result, args.model, record)
    delay, slow = loop_delay(step_delay(time, command, torque))
    noted += [slow] if slow else []
    inertia, friction, damping = trained_on(args.model, record)
    print(
        f"{'FAIL' if failed else 'PASS WITH NOTE' if noted else 'PASS'} {args.model}: residual {result.residual:.3f} N·m, "
        f"{result.residual / max(result.signal, 1e-9):.0%} of the log's {result.signal:.3f} N·m RMS torque "
        f"({RESIDUAL_SHARE:.0%} passes, {RESIDUAL_NOTE:.0%} with a note), over {result.samples} samples. "
        f"J {result.armature:.4f} kg·m² (trained on {inertia:g}), b {result.damping:.3f} N·m·s/rad ({damping:g}), "
        f"friction {result.friction_loss:.3f} N·m ({friction:g})"
    )
    if slow is None:
        print(delay)
    for line in noted:
        print(f"note: {line}")
    drift = trained_model_drift() if record == TRAINED_ON_JSON else []
    if drift:
        print("trained model drift (shipped policy vs current model):")
        for line in drift:
            print(f"  - {line}")
    if unexplained(result) is not None:
        raise SystemExit(f"not saved: {failed[0]}. Rerun the step test with the output free and nothing touching it.")
    save(args.model, result, models_json)
    print(
        f"measured model written to {models_json}. The simulator does not read it: to train on it, copy it to "
        f"{ACTUATOR_MODELS_JSON.name}, retrain, and commit both with the new policy (docs/software.md)."
    )
    if failed:
        raise SystemExit(
            "the bench gate fails on this actuator, outside what the walking policy was trained on: "
            + "; ".join(failed)
            + ". Return it inside its window, or retrain on the measured model and run this again: it then compares "
            "with what the new policy was trained on."
        )


if __name__ == "__main__":
    main()
