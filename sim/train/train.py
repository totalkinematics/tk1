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
from pathlib import Path

import numpy as np
import torch

from lowlevel.control import OBSERVATION_SIZE
from sim.model import record_trained_on
from sim.train.env import PRIVILEGED_SIZE, Rewards, WalkEnv
from sim.train.ppo import ActorCritic, Config, Learner, export_onnx
from spec.robot import LEG_JOINTS

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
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
    args = parser.parse_args()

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
    episode_length = np.zeros(args.envs)
    finished: list[float] = []
    falls = 0
    ended = 0
    with (out / "progress.csv").open("a", newline="") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(
                [
                    "iteration",
                    "seconds",
                    "reward_per_step",
                    "episode_seconds",
                    "fall_share",
                    "std",
                    "learning_rate",
                    "kl",
                ]
            )
        start = time.time()
        for iteration in range(args.iterations):
            storage: dict[str, list[torch.Tensor]] = {
                k: []
                for k in (
                    "observation",
                    "privileged",
                    "action",
                    "log_prob",
                    "value",
                    "reward",
                    "done",
                    "mean",
                    "std",
                )
            }
            reward_sum = 0.0
            for _ in range(config.steps_per_env):
                model.actor_norm.update(observation)
                model.critic_norm.update(privileged)
                with torch.no_grad():
                    distribution = model.distribution(observation)
                    action = distribution.sample()
                    value = model.value(privileged)
                next_observation, next_privileged, reward, done, timed_out = env.step(action.numpy())
                reward_t = torch.from_numpy(reward)
                reward_t = reward_t + config.gamma * value * torch.from_numpy(timed_out.astype(np.float32))
                storage["observation"].append(observation)
                storage["privileged"].append(privileged)
                storage["action"].append(action)
                storage["log_prob"].append(distribution.log_prob(action).sum(-1))
                storage["value"].append(value)
                storage["reward"].append(reward_t)
                storage["done"].append(torch.from_numpy(done.astype(np.float32)))
                storage["mean"].append(distribution.mean)
                storage["std"].append(distribution.stddev.expand_as(action))
                observation, privileged = (
                    torch.from_numpy(next_observation),
                    torch.from_numpy(next_privileged),
                )
                reward_sum += float(reward.mean())
                episode_length += 1
                finished.extend(episode_length[done].tolist())
                falls += int((done & ~timed_out).sum())
                ended += int(done.sum())
                episode_length[done] = 0
            with torch.no_grad():
                last_value = model.value(privileged)
            stats = learner.update({k: torch.stack(v) for k, v in storage.items()}, last_value)
            recent = finished[-2000:]
            row = [
                iteration,
                round(time.time() - start, 1),
                round(reward_sum / config.steps_per_env, 4),
                round(float(np.mean(recent)) * 0.02 if recent else 0.0, 2),
                round(falls / max(ended, 1), 3),
                round(float(model.log_std.exp().mean()), 3),
                f"{stats['learning_rate']:.2e}",
                round(stats["kl"], 4),
            ]
            writer.writerow(row)
            handle.flush()
            if iteration % 20 == 0:
                print(" ".join(str(v) for v in row), flush=True)
                falls = ended = 0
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
