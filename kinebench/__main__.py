"""KineBench command line.

  uv run python -m kinebench list
  uv run python -m kinebench validate                      every task: the oracle succeeds, a null agent fails
  uv run python -m kinebench run --agent oracle --seeds 3
  uv run --extra bench python -m kinebench run --agent claude:claude-opus-5-5@high --seeds 5
  uv run python -m kinebench report logs/kinebench/*/episodes.jsonl

Model agents call paid APIs and need their key in the environment: ANTHROPIC_API_KEY (or an `ant auth login`
profile), OPENAI_API_KEY or GEMINI_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from kinebench import agents
from kinebench.episode import Episode
from kinebench.tasks import TASKS

OUT = Path("logs/kinebench")


def run_one(agent: agents.Agent, task_id: str, seed: int) -> dict:
    episode = Episode(TASKS[task_id], seed)
    try:
        try:
            usage = agent.run(episode)
        except Exception as failure:
            usage = {"stop": "error", "error": f"{type(failure).__name__}: {failure}"}
        return episode.record(episode.task.score(episode), agent.name, usage)
    finally:
        episode.close()


def run(agent_spec: str, task_ids: list[str], seeds: list[int], out: Path) -> Path:
    agent = agents.make(agent_spec)
    folder = out / f"{time.strftime('%Y%m%d-%H%M%S')}-{agent.name.replace('/', '_').replace(':', '_')}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "episodes.jsonl"
    with path.open("w") as handle:
        for task_id in task_ids:
            for seed in seeds:
                record = run_one(agent, task_id, seed)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                mark = "ok  " if record["success"] else "MISS"
                print(
                    f"{mark} {task_id:14} seed {seed:<3} {record['detail']}  ({record['tool_calls']} calls, {record['robot_seconds']:.0f} s)"
                )
    (folder / "summary.md").write_text(report([path]))
    return path


def report(paths: list[Path]) -> str:
    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            rows[(record["agent"], record["task"])].append(record)
    agent_names = sorted({a for a, _ in rows})
    lines = ["| Agent | " + " | ".join(TASKS) + " | Overall |", "|---" * (len(TASKS) + 2) + "|"]
    for name in agent_names:
        cells, everything = [], []
        for task_id in TASKS:
            records = rows.get((name, task_id), [])
            everything += records
            if records:
                wins = sum(r["success"] for r in records)
                cells.append(f"{wins}/{len(records)}")
            else:
                cells.append("")
        overall = f"{sum(r['success'] for r in everything) / len(everything):.0%}" if everything else ""
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {overall} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    validate = commands.add_parser("validate")
    validate.add_argument("--seeds", type=int, default=3)
    go = commands.add_parser("run")
    go.add_argument("--agent", required=True)
    go.add_argument("--tasks", default="all", help="comma-separated task ids, or all")
    go.add_argument("--seeds", type=int, default=3)
    go.add_argument("--out", type=Path, default=OUT)
    show = commands.add_parser("report")
    show.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()

    if args.command == "list":
        for task in TASKS.values():
            print(f"{task.id:14} {task.summary}")
        return 0
    if args.command == "report":
        print(report(args.paths), end="")
        return 0
    if args.command == "validate":
        bad = []
        for task_id in TASKS:
            for seed in range(args.seeds):
                oracle = run_one(agents.OracleAgent(), task_id, seed)
                null = run_one(agents.NullAgent(), task_id, seed)
                fine = oracle["success"] and not null["success"]
                print(
                    f"{'ok  ' if fine else 'BAD '} {task_id:14} seed {seed}: oracle {oracle['detail']}; null {null['detail']}"
                )
                if not fine:
                    bad.append((task_id, seed))
        return 1 if bad else 0
    task_ids = list(TASKS) if args.tasks == "all" else args.tasks.split(",")
    path = run(args.agent, task_ids, list(range(args.seeds)), args.out)
    print(f"\nwrote {path}\n")
    print(report([path]), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
