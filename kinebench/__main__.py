"""KineBench command line.

  uv run python -m kinebench list
  uv run python -m kinebench validate                      every task: the oracle succeeds, a null agent fails
  uv run python -m kinebench run --agent oracle --seeds 3
  uv run --extra bench python -m kinebench run --agent claude:claude-opus-5-5@high --seeds 5
  uv run python -m kinebench report logs/kinebench/*/episodes.jsonl

Model agents call paid APIs and need their key in the environment: ANTHROPIC_API_KEY (or an `ant auth login`
profile), OPENAI_API_KEY or GEMINI_API_KEY.

`run` and `report` exit 1 if any episode errored (an API failure, a response cut off at the token limit): such an
episode is recorded, counted in the table and left out of the success rates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from kinebench import agents
from kinebench.episode import Episode, _sanitize_arguments
from kinebench.tasks import TASKS

OUT = Path("logs/kinebench")


def _safe_settings(settings: Any) -> dict:
    """Return a strict-JSON-serializable plain dict for `settings`, falling back to `{}`."""
    if not isinstance(settings, dict):
        return {}
    try:
        clean = _sanitize_arguments(settings)
        if isinstance(clean, dict):
            return clean
    except Exception:
        pass
    return {}


def _safe_calls(calls: Any) -> list[dict]:
    """Return a strict-JSON-serializable list of call dicts from `Episode.calls`."""
    out: list[dict] = []
    if not calls:
        return out
    for c in calls:
        try:
            args = _sanitize_arguments(c.arguments) if isinstance(c.arguments, dict) else {}
            item = {
                "tool": str(c.tool),
                "arguments": args if args is not None else {},
                "reply": str(c.reply)[:400],
                "t": round(float(c.robot_time), 2),
                "error": bool(c.error),
            }
            json.dumps(item, allow_nan=False)
            out.append(item)
        except Exception:
            out.append({"tool": str(getattr(c, "tool", "")), "arguments": {}, "reply": "", "t": 0.0, "error": True})
    return out


def _fallback_record(
    task_id: str,
    seed: int,
    agent_name: str,
    settings: Any,
    error: str,
    usage: Any = None,
    calls: Any = None,
) -> dict:
    safe_usage = _safe_settings(usage) if isinstance(usage, dict) else {"stop": "error"}
    if not safe_usage:
        safe_usage = {"stop": "error"}
    safe_calls = _safe_calls(calls)
    return {
        "task": str(task_id),
        "seed": int(seed),
        "agent": str(agent_name),
        "settings": _safe_settings(settings),
        "instruction": "",
        "error": str(error),
        "stop": "error",
        "success": False,
        "score": 0.0,
        "detail": str(error),
        "answer": None,
        "finished": False,
        "tool_calls": len(safe_calls),
        "robot_seconds": 0.0,
        "thinking_seconds": 0.0,
        "wall_seconds": 0.0,
        "safety": "unknown",
        "fault": None,
        "usage": safe_usage,
        "calls": safe_calls,
    }


def run_one(agent: agents.Agent, task_id: str, seed: int, log_path: Path | None = None) -> dict:
    episode = Episode(TASKS[task_id], seed) if log_path is None else Episode(TASKS[task_id], seed, log_path=log_path)
    settings = getattr(agent, "settings", None)
    try:
        error = None
        try:
            usage = agent.run(episode)
        except agents.AgentError as failure:
            usage, error = failure.usage, str(failure)
        except Exception as failure:  # a rate limit, a timeout, a dropped connection, a bad key
            usage, error = {"stop": "error"}, f"{type(failure).__name__}: {failure}"
        try:
            score = episode.task.score(episode)
            return episode.record(score, agent.name, usage, error, settings)
        except Exception as failure:
            record_err = f"{type(failure).__name__}: {failure}"
            return _fallback_record(
                task_id, seed, agent.name, settings, error or record_err, usage=usage, calls=episode.calls
            )
    finally:
        episode.close()


def run(agent_spec: str, task_ids: list[str], seeds: list[int], out: Path) -> Path:
    if not task_ids:
        raise ValueError("task_ids must be non-empty")
    unknown = [t for t in task_ids if t not in TASKS]
    if unknown:
        raise ValueError(f"unknown task(s): {', '.join(unknown)}; see `kinebench list`")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    agent = agents.make(agent_spec)
    settings = getattr(agent, "settings", None)
    folder = out / f"{time.strftime('%Y%m%d-%H%M%S')}-{agent.name.replace('/', '_').replace(':', '_')}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "episodes.jsonl"
    with path.open("w") as handle:
        for task_id in task_ids:
            for seed in seeds:
                record = run_one(agent, task_id, seed, log_path=folder / "mcp_calls.jsonl")
                try:
                    encoded = json.dumps(record, allow_nan=False)
                except (ValueError, TypeError, RecursionError) as failure:
                    record = _fallback_record(
                        task_id, seed, agent.name, settings, f"{type(failure).__name__}: {failure}"
                    )
                    encoded = json.dumps(record, allow_nan=False)
                handle.write(encoded + "\n")
                handle.flush()
                mark = "ERR " if record["error"] else "ok  " if record["success"] else "MISS"
                detail = record["error"] or record["detail"]
                print(
                    f"{mark} {task_id:14} seed {seed:<3} {detail}  ({record['tool_calls']} calls, {record['robot_seconds']:.0f} s)"
                )
    (folder / "summary.md").write_text(report([path]))
    return path


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(line) for path in paths for line in path.read_text().splitlines()]


def errored(records: list[dict]) -> int:
    """Episodes that ended for the harness's reason. Records written before the `error` field count as scored."""
    return sum(1 for record in records if record.get("error"))


def report(paths: list[Path]) -> str:
    """The summary table. An errored episode (an API failure, a response cut off at the token limit) is not the
    model's miss: it is left out of every rate and counted beside it. `Stops` says why each agent's episodes ended."""
    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in load(paths):
        rows[(record["agent"], record["task"])].append(record)
    agent_names = sorted({a for a, _ in rows})
    lines = [
        "| Agent | " + " | ".join(TASKS) + " | Overall | Errored | Stops | Settings |",
        "|---" * (len(TASKS) + 5) + "|",
        "| chance | " + " | ".join(f"{task.chance:.0%}" for task in TASKS.values()) + " | | | | |",
    ]
    for name in agent_names:
        cells, everything = [], []
        for task_id in TASKS:
            records = rows.get((name, task_id), [])
            everything += records
            scored = [r for r in records if not r.get("error")]
            cell = f"{sum(r['success'] for r in scored)}/{len(scored)}" if records else ""
            if len(scored) < len(records):
                cell += f" ({len(records) - len(scored)} errored)"
            cells.append(cell)
        scored = [r for r in everything if not r.get("error")]
        overall = f"{sum(r['success'] for r in scored) / len(scored):.0%}" if scored else "none scored"
        stops: dict[str, int] = defaultdict(int)
        for record in everything:
            stops[record.get("stop") or (record.get("usage") or {}).get("stop") or "unknown"] += 1
        told = ", ".join(f"{why} {count}" for why, count in sorted(stops.items()))
        settings = sorted({json.dumps(r.get("settings") or {}, sort_keys=True) for r in everything})
        how = "; ".join(
            ", ".join(f"{key} {value}" for key, value in json.loads(one).items()) or "none" for one in settings
        )
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | {overall} | {errored(everything)} errored | {told} | {how} |"
        )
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
        return 1 if errored(load(args.paths)) else 0
    if args.command == "validate":
        if args.seeds < 1:
            parser.error("--seeds must be >= 1")
        bad = []
        for task_id in TASKS:
            for seed in range(args.seeds):
                oracle = run_one(agents.OracleAgent(), task_id, seed)
                null = run_one(agents.NullAgent(), task_id, seed)
                fine = (not oracle.get("error")) and (not null.get("error")) and oracle["success"] and not null["success"]
                print(
                    f"{'ok  ' if fine else 'BAD '} {task_id:14} seed {seed}: oracle {oracle['detail']}; null {null['detail']}"
                )
                if not fine:
                    bad.append((task_id, seed))
        return 1 if bad else 0
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    task_ids = list(TASKS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",")]
    unknown = [t for t in task_ids if t not in TASKS]
    if not task_ids or unknown:
        parser.error(f"unknown task(s): {', '.join(unknown)}; see `kinebench list`")
    path = run(args.agent, task_ids, list(range(args.seeds)), args.out)
    print(f"\nwrote {path}\n")
    print(report([path]), end="")
    failed = errored(load([path]))
    if failed:
        print(f"\n{failed} episode(s) errored and are not in the rates above. Run them again before comparing models.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
