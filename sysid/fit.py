"""Fit an actuator model to a bench step log and hand it to the simulator.

Model of a free output: J * acceleration = torque - b * velocity - tau_c * sign(velocity).
J is the reflected rotor inertia, b the viscous damping, tau_c the Coulomb friction. The fit sees only the torque and
speed the actuator reports, so it cannot see a wrong torque constant: that scales all three numbers and leaves the
residual alone. C4's hold against a hanging weight checks the torque constant (`sysid.bench hold` prints the ratio).

  uv run python -m sysid.fit logs/bench/LL4_step.csv --model RS03
prints PASS or FAIL, the bench gate's one verdict. PASS needs both of:
- the model explains the log: the fit's RMS residual is at most RESIDUAL_SHARE of the log's own RMS torque. A tolerance
  set against rated torque passed every log, an empty model included, because the step test's torque is a few percent
  of rated (Fable R3 R3-AC-3, R3-SW-13);
- the actuator is the one the walking policy was trained on: inertia, friction and damping inside the ranges training
  randomised around the simulator's values (`sim.model`, `sim.train.env.Ranges`).
On PASS it writes assets/actuator_models.json, which sim.model reads in place of its placeholder values. A model that
explains its log but sits outside the trained ranges is written only with --accept: retrain before the legs.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sim.model import ARMATURE, FRICTION_LOSS, JOINT_DAMPING
from spec.actuators import ACTUATORS
from spec.robot import GAINS

MODELS_JSON = Path(__file__).resolve().parent.parent / "assets" / "actuator_models.json"
RESIDUAL_SHARE = 0.20
"""The fit's RMS residual may be at most this share of the RMS of the torque it fits. On a noiseless simulated free
output the true model leaves 5 to 9%, and a model that explains nothing leaves 100%."""
ARMATURE_BAND = (0.7, 1.5)
FRICTION_BAND = (0.5, 2.0)
"""Fitted value over the simulator's. These are the ranges `sim.train.env.Ranges` randomises armature and friction
loss over (tests/test_bench.py holds the two equal): outside them the shipped policy never saw this actuator."""
DAMPING_SHARE = 0.15
"""Training varies each joint's kd by this share either way (`Ranges.gain`). The fitted viscous damping may differ
from the simulator's by at most this share of the joint's kd; more is damping the policy never saw."""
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
    """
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
    if not result.residual <= RESIDUAL_SHARE * result.signal:
        share = result.residual / result.signal if result.signal > 0.0 else float("inf")
        return (
            f"residual {result.residual:.3f} N·m is {share:.0%} of the log's {result.signal:.3f} N·m RMS torque, over the "
            f"{RESIDUAL_SHARE:.0%} allowed: the model does not explain this log"
        )
    return None


def untrained(result: Fit, model: str) -> list[str]:
    """Each fitted number outside the range the walking policy was trained on, with the simulator's value."""
    out = []
    for name, value, reference, (low, high) in (
        ("inertia", result.armature, ARMATURE[model], ARMATURE_BAND),
        ("friction", result.friction_loss, FRICTION_LOSS[model], FRICTION_BAND),
    ):
        if not low * reference <= value <= high * reference:
            out.append(
                f"{name} {value:.4f} is {value / reference:.1f} times the simulator's {reference} "
                f"(trained on {low} to {high} times)"
            )
    allowed = DAMPING_SHARE * GAINS[model].kd
    if abs(result.damping - JOINT_DAMPING[model]) > allowed:
        out.append(
            f"damping {result.damping:.3f} N·m·s/rad against the simulator's {JOINT_DAMPING[model]} "
            f"(trained within {allowed:.3f} of it)"
        )
    return out


def verdict(result: Fit, model: str) -> bool:
    """True when the model explains its log and the actuator is one the walking policy was trained on."""
    return unexplained(result) is None and not untrained(result, model)


def load_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open() as handle:
        rows = [(float(r["time"]), float(r["torque"]), float(r["velocity"])) for r in csv.DictReader(handle)]
    data = np.array(rows)
    return data[:, 0], data[:, 1], data[:, 2]


def save(model: str, result: Fit, path: Path = MODELS_JSON) -> None:
    known = json.loads(path.read_text()) if path.exists() else {}
    known[model] = asdict(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, indent=1) + "\n")


def main(argv: list[str] | None = None, models_json: Path = MODELS_JSON) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", type=Path)
    parser.add_argument("--model", required=True, choices=sorted(ACTUATORS))
    parser.add_argument(
        "--extra-inertia", type=float, default=0.0, help="kg·m² of whatever is bolted to the output"
    )
    parser.add_argument(
        "--accept",
        action="store_true",
        help="write a model that explains its log but is outside the trained ranges. Retrain before the legs",
    )
    args = parser.parse_args(argv)
    result = fit(*load_log(args.log), extra_inertia=args.extra_inertia)
    bad_fit, off_model = unexplained(result), untrained(result, args.model)
    print(
        f"{'PASS' if bad_fit is None and not off_model else 'FAIL'} {args.model}: residual {result.residual:.3f} N·m, "
        f"{result.residual / max(result.signal, 1e-9):.0%} of the log's {result.signal:.3f} N·m RMS torque "
        f"({RESIDUAL_SHARE:.0%} allowed), over {result.samples} samples. J {result.armature:.4f} kg·m² "
        f"(simulator {ARMATURE[args.model]}), b {result.damping:.3f} N·m·s/rad ({JOINT_DAMPING[args.model]}), "
        f"friction {result.friction_loss:.3f} N·m ({FRICTION_LOSS[args.model]})"
    )
    if bad_fit is not None:
        raise SystemExit(f"not saved: {bad_fit}. Rerun the step test with the output free, or refit.")
    if off_model:
        print("outside what the walking policy was trained on: " + "; ".join(off_model))
        if not args.accept:
            raise SystemExit(
                "not saved: the bench gate fails on this actuator. Return it inside its window, or rerun with "
                "--accept to save the measured model and retrain before the legs (docs/software.md)."
            )
        print("saved with --accept. This is still a FAIL of the bench gate until the policy is retrained on it.")
    save(args.model, result, models_json)


if __name__ == "__main__":
    main()
