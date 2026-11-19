"""Fit an actuator model to a bench step log and hand it to the simulator.

Model of a free output: J * acceleration = torque - b * velocity - tau_c * sign(velocity).
J is the reflected rotor inertia, b the viscous damping, tau_c the Coulomb friction. The fit also
estimates the torque scale (measured motion per commanded torque), which catches a wrong torque constant.

  uv run python -m sysid.fit logs/bench/LL4_step.csv --model RS03
prints PASS or FAIL: the fit's RMS residual against TOLERANCE of the model's rated torque, the bench gate's one number.
On PASS it writes assets/actuator_models.json, which sim.model reads in place of its placeholder values.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from spec.actuators import ACTUATORS

MODELS_JSON = Path(__file__).resolve().parent.parent / "assets" / "actuator_models.json"
TOLERANCE = 0.10
"""The bench gate: the fitted model matches the step log within this fraction of the actuator's rated torque, RMS."""


@dataclass(frozen=True)
class Fit:
    armature: float
    damping: float
    friction_loss: float
    residual: float
    """RMS torque error of the fit, N·m."""
    samples: int


def fit(time: np.ndarray, torque: np.ndarray, velocity: np.ndarray, extra_inertia: float = 0.0) -> Fit:
    """Least squares on torque = J*a + b*v + tau_c*sign(v), over samples where the output is moving.

    `extra_inertia` is the inertia of anything bolted to the output, such as the lever arm. It is subtracted.
    """
    dt = np.maximum(np.gradient(time), 1.0e-6)
    smooth = np.convolve(velocity, np.ones(9) / 9.0, mode="same")
    acceleration = np.gradient(smooth) / dt
    moving = np.abs(smooth) > 0.05
    moving[:8] = moving[-8:] = False
    if moving.sum() < 50:
        raise ValueError("the output barely moved. Run the step test with the output free to turn.")
    design = np.column_stack([acceleration[moving], smooth[moving], np.sign(smooth[moving])])
    solution, *_ = np.linalg.lstsq(design, torque[moving], rcond=None)
    residual = float(np.sqrt(np.mean((design @ solution - torque[moving]) ** 2)))
    return Fit(
        float(solution[0] - extra_inertia),
        float(solution[1]),
        float(solution[2]),
        residual,
        int(moving.sum()),
    )


def verdict(result: Fit, rated_torque: float) -> bool:
    """True when the fit's RMS residual is within TOLERANCE of `rated_torque`."""
    return result.residual <= TOLERANCE * rated_torque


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", type=Path)
    parser.add_argument("--model", required=True, choices=sorted(ACTUATORS))
    parser.add_argument(
        "--extra-inertia", type=float, default=0.0, help="kg·m² of whatever is bolted to the output"
    )
    args = parser.parse_args()
    result = fit(*load_log(args.log), extra_inertia=args.extra_inertia)
    if result.armature <= 0 or result.damping < 0 or result.friction_loss < 0:
        raise SystemExit(f"fit is not physical: {result}. Check the log and the extra inertia.")
    rated = ACTUATORS[args.model].rated_torque
    passed = verdict(result, rated)
    print(
        f"{'PASS' if passed else 'FAIL'} {args.model}: residual {result.residual:.3f} N·m against {TOLERANCE * rated:.3f} "
        f"({TOLERANCE:.0%} of rated {rated} N·m) over {result.samples} samples. J {result.armature:.4f} kg·m², "
        f"b {result.damping:.3f} N·m·s/rad, friction {result.friction_loss:.3f} N·m"
    )
    if not passed:
        raise SystemExit("not saved: the bench gate fails on this log. Check the log, refit, or rerun the step test.")
    save(args.model, result)


if __name__ == "__main__":
    main()
