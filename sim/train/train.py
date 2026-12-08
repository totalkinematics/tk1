"""Train the walking policy on this machine's CPU.

Usage: uv run --extra train python -m sim.train.train --iterations 2000 --run walk
Writes logs/train/<run>/progress.csv, checkpoints, and the deployable assets/policies/<run>.onnx.

Isaac Lab on an NVIDIA GPU trains the same task faster. This trainer exists so the repo can produce
and check a policy with nothing but a laptop.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from lowlevel.control import OBSERVATION_SIZE
from sim.model import record_trained_on
from sim.train.env import DT, PRIVILEGED_SIZE, Rewards, WalkEnv
from sim.train.ppo import ActorCritic, Config, Learner, export_onnx, update_normalizers
from spec.robot import LEG_JOINTS

REPO = Path(__file__).resolve().parents[2]
STORED = ("observation", "privileged", "action", "log_prob", "value", "reward", "done", "mean", "std")
PROGRESS_COLUMNS = (
    "iteration",
    "seconds",
    "reward_per_step",
    "episode_seconds",
    "fall_share",
    "diverged",
    "diverged_share",
    "std",
    "learning_rate",
    "kl",
)


def _prepare_progress_csv(path: Path, columns: tuple[str, ...] = PROGRESS_COLUMNS) -> None:
    """Align an existing progress.csv with `columns` before appending resumed rows (OPUS-R10-1).

    If an existing file has an older subset header (e.g. the legacy 8-column header before `diverged` and
    `diverged_share` were added), rewrite it atomically under `columns` with old rows mapped by column name and
    padded with empty strings for new columns. If it has unrecognized columns, rotate it aside cleanly so new
    rows are never misaligned under an incompatible header.
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    existing_header = rows[0]
    if tuple(existing_header) == columns:
        with path.open("rb") as raw:
            raw.seek(-1, os.SEEK_END)
            if raw.read(1) != b"\n":
                with path.open("ab") as append:
                    append.write(b"\n")
        return
    if len(existing_header) == len(set(existing_header)) and set(existing_header).issubset(columns):
        tmp = path.with_name(f".{path.name}.migrate.{os.getpid()}.tmp")
        try:
            with tmp.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(columns)
                for old_row in rows[1:]:
                    by_col = dict(zip(existing_header, old_row, strict=False))
                    writer.writerow([by_col.get(col, "") for col in columns])
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return
    suffix = 0
    while True:
        backup = path.with_name(f"progress.legacy{'' if suffix == 0 else f'.{suffix}'}.csv")
        if not backup.exists():
            os.replace(path, backup)
            return
        suffix += 1


class RolloutStats:
    """Rolling episode statistics written to progress.csv.

    Diverged episodes are counted separately (`diverged`, `diverged_share`) and excluded from `ended` and
    `finished` so simulator blow-ups never deflate `fall_share` or skew `episode_seconds`.
    """

    def __init__(self, num_envs: int) -> None:
        self.episode_length = np.zeros(num_envs)
        self.finished: deque[float] = deque(maxlen=2000)
        self.falls = 0
        self.ended = 0
        self.diverged = 0

    def record(self, outcomes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> float:
        reward_sum = 0.0
        for reward, done, timed_out, diverged in outcomes:
            done_mask = np.asarray(done, dtype=bool)
            timed_out_mask = np.asarray(timed_out, dtype=bool)
            diverged_mask = np.asarray(diverged, dtype=bool)
            valid_done = done_mask & ~diverged_mask
            reward_sum += float(reward.mean())
            self.episode_length += 1
            self.finished.extend(self.episode_length[valid_done].tolist())
            self.falls += int((valid_done & ~timed_out_mask).sum())
            self.ended += int(valid_done.sum())
            self.diverged += int((done_mask & diverged_mask).sum())
            self.episode_length[done_mask] = 0
        return reward_sum

    @property
    def episode_seconds(self) -> float:
        return round(float(np.mean(self.finished)) * DT if self.finished else 0.0, 2)

    @property
    def fall_share(self) -> float:
        return round(self.falls / max(self.ended, 1), 3)

    @property
    def diverged_share(self) -> float:
        return round(self.diverged / max(self.ended + self.diverged, 1), 3)

    def reset_window(self) -> None:
        self.falls = 0
        self.ended = 0
        self.diverged = 0


def warm_up(
    env: WalkEnv,
    model: ActorCritic,
    observation: torch.Tensor,
    privileged: torch.Tensor,
    steps: int,
    symmetry: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give a fresh model's normalizers a first rollout's statistics, step by step and storing nothing, before the first
    rollout that is learned from. Primed from one observation, a channel constant in it (the last action, all zero)
    was scaled by 400 in the next and the first update's KL ran to thousands."""
    for _ in range(steps):
        update_normalizers(model, observation, privileged, symmetry > 0.0)
        with torch.no_grad():
            action = model.distribution(observation).sample()
        observation, privileged = (torch.from_numpy(x) for x in env.step(action.numpy())[:2])
    return observation, privileged


def collect(
    env: WalkEnv,
    model: ActorCritic,
    observation: torch.Tensor,
    privileged: torch.Tensor,
    steps: int,
    gamma: float,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """One rollout of `steps` policy steps in every environment: the batch Learner.update takes, the observations to
    go on from, and each step's (reward, done, timed out, diverged) for the progress log.

    The normalizers hold still through the rollout and the update, and take the rollout after it (update_normalizers).
    They took each step's observations before acting on them, so the log probabilities stored early in a rollout came
    from other statistics than the ones the update recomputes them with: on a fresh model the ratios before any step
    ran from 0.70 to 1.53, and the adaptive learning rate read the drift as a step (Neon review 2026-12-02, M13)."""
    storage: dict[str, list[torch.Tensor]] = {key: [] for key in STORED}
    outcomes = []
    for _ in range(steps):
        with torch.no_grad():
            distribution = model.distribution(observation)
            action = distribution.sample()
            value = model.value(privileged)
        next_observation, next_privileged, reward, done, timed_out = env.step(action.numpy())
        diverged = np.asarray(getattr(env, "diverged", np.zeros_like(done, dtype=bool)), dtype=bool).copy()
        reward_t = torch.from_numpy(reward)
        reward_t = reward_t + gamma * value * torch.from_numpy(timed_out.astype(np.float32))
        storage["observation"].append(observation)
        storage["privileged"].append(privileged)
        storage["action"].append(action)
        storage["log_prob"].append(distribution.log_prob(action).sum(-1))
        storage["value"].append(value)
        storage["reward"].append(reward_t)
        storage["done"].append(torch.from_numpy(done.astype(np.float32)))
        storage["mean"].append(distribution.mean)
        storage["std"].append(distribution.stddev.expand_as(action))
        outcomes.append((reward, done, timed_out, diverged))
        observation, privileged = torch.from_numpy(next_observation), torch.from_numpy(next_privileged)
    return {key: torch.stack(value) for key, value in storage.items()}, observation, privileged, outcomes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="walk")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--minutes", type=float, default=float("inf"), help="checkpoint and stop after this long")
    parser.add_argument("--reward", action="append", default=[], metavar="NAME=WEIGHT", help="override a reward weight")
    parser.add_argument("--std", type=float, default=None, help="hold the exploration noise at this, not learned")
    parser.add_argument("--symmetry", type=float, default=1.0, help="weight of the left-right symmetry loss")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = Config(symmetry=args.symmetry)
    rewards = Rewards(**{name: float(weight) for name, weight in (item.split("=") for item in args.reward)})
    env = WalkEnv(args.envs, args.threads, seed=args.seed, rewards=rewards)
    model = ActorCritic(OBSERVATION_SIZE, PRIVILEGED_SIZE, len(LEG_JOINTS), config.initial_std)
    if args.resume is not None:
        model.load_state_dict(torch.load(args.resume))
    if args.std is not None:
        # Learned, the noise grew to 0.62 on a warm start, and under that much the policy cannot balance in the
        # default pose at zero command: it stands locked at the knee and hip stops, 13 degrees forward.
        model.log_std.data.fill_(float(np.log(args.std)))
        model.log_std.requires_grad_(False)
    learner = Learner(model, config)
    if args.resume is not None and (state := args.resume.with_name("learner.pt")).exists():
        # a run trained in chunks keeps its optimizer and learning rate, not a fresh 1e-3 step every chunk
        saved = torch.load(state)
        learner.optimizer.load_state_dict(saved["optimizer"])
        learner.learning_rate = saved["learning_rate"]
    out = REPO / "logs" / "train" / args.run
    out.mkdir(parents=True, exist_ok=True)
    policy_path = REPO / "assets" / "policies" / f"{args.run}.onnx"

    observation, privileged = (torch.from_numpy(x) for x in env.observe())
    if args.resume is None:
        observation, privileged = warm_up(env, model, observation, privileged, config.steps_per_env, config.symmetry)
    rollout_stats = RolloutStats(args.envs)
    progress_path = out / "progress.csv"
    _prepare_progress_csv(progress_path)
    with progress_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(PROGRESS_COLUMNS)
        start = time.time()
        for iteration in range(args.iterations):
            batch, observation, privileged, outcomes = collect(
                env, model, observation, privileged, config.steps_per_env, config.gamma
            )
            reward_sum = rollout_stats.record(outcomes)
            with torch.no_grad():
                last_value = model.value(privileged)
            stats = learner.update(batch, last_value)
            update_normalizers(model, batch["observation"], batch["privileged"], config.symmetry > 0.0)
            row = [
                iteration,
                round(time.time() - start, 1),
                round(reward_sum / config.steps_per_env, 4),
                rollout_stats.episode_seconds,
                rollout_stats.fall_share,
                rollout_stats.diverged,
                rollout_stats.diverged_share,
                round(float(model.log_std.detach().exp().mean()), 3),
                f"{stats['learning_rate']:.2e}",
                round(stats["kl"], 4),
            ]
            writer.writerow(row)
            handle.flush()
            if iteration % 20 == 0:
                print(" ".join(str(v) for v in row), flush=True)
                rollout_stats.reset_window()
            last = iteration == args.iterations - 1 or time.time() - start > 60.0 * args.minutes
            if iteration % 100 == 99 or last:
                torch.save(model.state_dict(), out / "model.pt")
                torch.save(
                    {"optimizer": learner.optimizer.state_dict(), "learning_rate": learner.learning_rate},
                    out / "learner.pt",
                )
                export_onnx(model, policy_path, OBSERVATION_SIZE)
                record_trained_on(policy_path)
            if last:
                break
    env.close()
    print(f"wrote {policy_path}")


if __name__ == "__main__":
    main()
