"""KineBench command line.

  uv run python -m kinebench list
  uv run python -m kinebench validate                      every task: the oracle succeeds, a null agent fails
  uv run python -m kinebench run --agent oracle --seeds 3
  uv run --extra bench python -m kinebench run --agent claude:claude-opus-5-5@high --seeds 5
  uv run python -m kinebench report logs/kinebench/*/episodes.jsonl

Model agents call paid APIs and need their key in the environment: ANTHROPIC_API_KEY (or an `ant auth login`
profile), OPENAI_API_KEY or GEMINI_API_KEY.

`run` and `report` exit 1 if any episode errored (an API failure, a response cut off at the token limit, or a MuJoCo
physics divergence): such an episode is recorded, counted in the table and left out of the success rates.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from kinebench import agents
from kinebench.episode import (
    MAX_ARG_DEPTH,
    Episode,
    _assert_valid_utf8,
    _clean_utf8,
    _exceeds_depth,
    _sanitize_dict,
    _sanitize_usage,
)
from kinebench.tasks import TASKS

OUT = Path("logs/kinebench")
_UNSAFE_DIR_CHAR_RE = re.compile(r"[^A-Za-z0-9._@-]")
_MAX_AGENT_DIR_LEN = 120


def _safe_text(value: Any, default: str = "") -> str:
    try:
        text = _clean_utf8(str(value))
        json.dumps(text, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return text
    except Exception:
        return default


def _safe_nonempty_text(value: Any, default: str = "unknown") -> str:
    text = _safe_text(value, default)
    return text if text.strip() else default


def _safe_agent_dir(name: Any) -> str:
    """Sanitize an agent name into a bounded ASCII path component safe across filesystems."""
    cleaned = _UNSAFE_DIR_CHAR_RE.sub("_", _safe_text(name, "agent")).strip("._")
    if len(cleaned) > _MAX_AGENT_DIR_LEN:
        cleaned = cleaned[:_MAX_AGENT_DIR_LEN].rstrip("._")
    return cleaned or "agent"


def _safe_settings(settings: Any) -> dict:
    """Return a strict-JSON-serializable plain dict for `settings`, falling back to `{}`."""
    return _sanitize_dict(settings)


def _safe_usage(usage: Any) -> dict:
    """Return a strict-JSON-serializable plain dict for `usage` with `usage.stop` coerced to `str | None`."""
    return _sanitize_usage(usage)


def _safe_calls(calls: Any) -> list[dict]:
    """Return a strict-JSON-serializable list of call dicts from `Episode.calls` or serialized call dicts."""
    out: list[dict] = []
    if not calls or not isinstance(calls, (list, tuple)):
        return out
    for c in calls:
        try:
            if isinstance(c, dict):
                tool = _safe_text(c.get("tool", ""))
                raw_args = c.get("arguments")
                reply = _safe_text(c.get("reply", ""))[:400]
                raw_t = c.get("t", c.get("robot_time", 0.0))
                err = bool(c.get("error", False))
            else:
                tool = _safe_text(c.tool)
                raw_args = c.arguments
                reply = _safe_text(c.reply)[:400]
                raw_t = c.robot_time
                err = bool(c.error)
            args = _safe_settings(raw_args) if isinstance(raw_args, dict) else {}
            t_val = float(raw_t)
            item = {
                "tool": tool,
                "arguments": args,
                "reply": reply,
                "t": round(t_val, 2) if math.isfinite(t_val) else 0.0,
                "error": err,
            }
            json.dumps(item, allow_nan=False, ensure_ascii=False).encode("utf-8")
            out.append(item)
        except Exception:
            raw_tool = c.get("tool", "") if isinstance(c, dict) else getattr(c, "tool", "")
            out.append({"tool": _safe_text(raw_tool), "arguments": {}, "reply": "", "t": 0.0, "error": True})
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
    safe_usage = _safe_usage(usage) if isinstance(usage, dict) else {}
    if not safe_usage:
        safe_usage = {"stop": "error"}
    safe_calls = _safe_calls(calls)
    safe_error = _safe_text(error, "error") or "error"
    safe_task = _safe_nonempty_text(task_id, "unknown")
    safe_agent = _safe_nonempty_text(agent_name, "unknown")
    return {
        "task": safe_task,
        "seed": int(seed),
        "agent": safe_agent,
        "settings": _safe_settings(settings),
        "instruction": "",
        "error": safe_error,
        "stop": "error",
        "success": False,
        "score": 0.0,
        "detail": safe_error,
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
    try:
        settings = getattr(agent, "settings", None)
        try:
            raw_name: Any = agent.name
        except Exception:
            raw_name = "unknown"
        safe_agent = _safe_nonempty_text(raw_name, "unknown")
        error: str | None = None
        try:
            usage = agent.run(episode)
        except agents.AgentError as failure:
            usage, error = failure.usage, _safe_text(failure, "AgentError") or "AgentError"
        except Exception as failure:  # a rate limit, a timeout, a dropped connection, a bad key
            usage, error = {"stop": "error"}, f"{type(failure).__name__}: {_safe_text(failure)}"
        try:
            score = episode.task.score(episode)
            safe_usage = _safe_usage(usage) if isinstance(usage, dict) else {}
            record = episode.record(score, safe_agent, safe_usage, error, _safe_settings(settings))
            _validate_record(record)
            json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
            return record
        except Exception as failure:
            record_err = f"{type(failure).__name__}: {_safe_text(failure)}"
            return _fallback_record(
                task_id, seed, safe_agent, settings, error or record_err, usage=usage, calls=episode.calls
            )
    finally:
        episode.close()


def run(agent_spec: str | agents.Agent, task_ids: list[str], seeds: list[int], out: Path) -> Path:
    if not task_ids:
        raise ValueError("task_ids must be non-empty")
    unknown = [t for t in task_ids if t not in TASKS]
    if unknown:
        raise ValueError(f"unknown task(s): {', '.join(unknown)}; see `kinebench list`")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    agent = agents.make(agent_spec) if isinstance(agent_spec, str) else agent_spec
    settings = getattr(agent, "settings", None)
    safe_agent_dir = _safe_agent_dir(agent.name)
    base_name = f"{time.strftime('%Y%m%d-%H%M%S')}-{safe_agent_dir}"
    out.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while True:
        folder = out / (base_name if suffix == 1 else f"{base_name}-{suffix}")
        try:
            folder.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            suffix += 1
    path = folder / "episodes.jsonl"
    with path.open("x", encoding="utf-8") as handle:
        for task_id in task_ids:
            for seed in seeds:
                record = run_one(agent, task_id, seed, log_path=folder / "mcp_calls.jsonl")
                try:
                    _validate_record(record)
                    encoded = json.dumps(record, allow_nan=False, ensure_ascii=False)
                    encoded.encode("utf-8")
                except (ValueError, TypeError, RecursionError, UnicodeEncodeError) as failure:
                    prior_error = record.get("error") if isinstance(record, dict) else None
                    prior_usage = record.get("usage") if isinstance(record, dict) else None
                    prior_calls = record.get("calls") if isinstance(record, dict) else None
                    record = _fallback_record(
                        task_id,
                        seed,
                        agent.name,
                        settings,
                        (_safe_text(prior_error) if prior_error is not None else "")
                        or f"{type(failure).__name__}: {_safe_text(failure)}",
                        usage=prior_usage,
                        calls=prior_calls,
                    )
                    _validate_record(record)
                    encoded = json.dumps(record, allow_nan=False, ensure_ascii=False)
                    encoded.encode("utf-8")
                handle.write(encoded + "\n")
                handle.flush()
                mark = "ERR " if _is_errored(record) else "ok  " if record["success"] else "MISS"
                detail = record["error"] or record["detail"]
                robot_secs = record.get("robot_seconds")
                secs = float(robot_secs) if isinstance(robot_secs, (int, float)) and math.isfinite(robot_secs) else 0.0
                print(f"{mark} {task_id:14} seed {seed:<3} {detail}  ({record['tool_calls']} calls, {secs:.0f} s)")
    (folder / "summary.md").write_text(report([path]), encoding="utf-8")
    return path


def _record_success(record: dict) -> bool:
    """Validate and return a scored record's boolean `success` value (bool or strict 0/1)."""
    value = record.get("success")
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"record 'success' must be bool or 0/1, got {value!r}")


def _check_utf8(text: str, field: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"record '{field}' contains invalid UTF-8 surrogate") from exc


def _validate_record(record: object) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"expected JSON object, got {type(record).__name__}")
    agent = record.get("agent")
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError(f"record 'agent' must be a non-empty string, got {agent!r}")
    _check_utf8(agent, "agent")
    task = record.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"record 'task' must be a non-empty string, got {task!r}")
    _check_utf8(task, "task")
    if "seed" in record and record["seed"] is not None:
        seed = record["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"record 'seed' must be int or null, got {type(seed).__name__}")
    error = record.get("error")
    if error is not None:
        if not isinstance(error, str):
            raise ValueError(f"record 'error' must be string or null, got {type(error).__name__}")
        _check_utf8(error, "error")
    stop = record.get("stop")
    if stop is not None:
        if not isinstance(stop, str):
            raise ValueError(f"record 'stop' must be string or null, got {type(stop).__name__}")
        _check_utf8(stop, "stop")
    raw_settings = record.get("settings")
    if raw_settings is not None:
        if not isinstance(raw_settings, dict):
            raise ValueError(f"record 'settings' must be object or null, got {type(raw_settings).__name__}")
        if any(not isinstance(k, str) for k in raw_settings):
            raise ValueError("record 'settings' keys must be strings")
        if _exceeds_depth(raw_settings):
            raise ValueError("record 'settings' exceeds maximum nesting depth")
        try:
            _assert_valid_utf8(raw_settings)
            json.dumps(raw_settings, sort_keys=True, allow_nan=False, ensure_ascii=False).encode("utf-8")
        except (ValueError, TypeError, RecursionError, UnicodeEncodeError) as exc:
            raise ValueError(f"record 'settings' must be strict JSON-serializable: {exc}") from exc
    raw_usage = record.get("usage")
    if raw_usage is not None:
        if not isinstance(raw_usage, dict):
            raise ValueError(f"record 'usage' must be object or null, got {type(raw_usage).__name__}")
        usage_stop = raw_usage.get("stop")
        if usage_stop is not None:
            if not isinstance(usage_stop, str):
                raise ValueError(f"record 'usage.stop' must be string or null, got {type(usage_stop).__name__}")
            _check_utf8(usage_stop, "usage.stop")
    if not _is_errored(record):
        _record_success(record)
    if _exceeds_depth(record, MAX_ARG_DEPTH + 8):
        raise ValueError("record exceeds maximum nesting depth")
    try:
        _assert_valid_utf8(record)
        json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError, UnicodeEncodeError) as exc:
        raise ValueError(f"record must be strict UTF-8 JSON-serializable: {exc}") from exc
    return record


def load(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                text = handle.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: invalid UTF-8: {exc}") from exc
        # JSON Lines separates records with LF/CRLF only — never universal newlines or str.splitlines(),
        # which split on bare CR or valid RFC 8259 string literals containing U+2028, U+2029, or U+0085
        # (OPUS-R8-1, NEON-R10-2), and blank lines use RFC 8259 ASCII horizontal whitespace only (CARBON-R9-1).
        for lineno, raw_line in enumerate(text.split("\n"), start=1):
            line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
            if not line.strip(" \t"):
                continue
            try:
                record = _validate_record(agents._load_strict_json(line))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            records.append(record)
    return records


def _is_errored(record: dict) -> bool:
    """True if `record` carries a harness error (including legacy empty-string error entries)."""
    return record.get("error") is not None


def errored(records: list[dict]) -> int:
    """Episodes that ended for the harness's reason. Records written before the `error` field count as scored."""
    return sum(1 for record in records if _is_errored(record))


def _md_cell(text: str) -> str:
    """Escape Markdown table separators and collapse line breaks inside a table cell."""
    return text.replace("|", r"\|").replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _format_report(records: list[dict]) -> str:
    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for raw in records:
        record = _validate_record(raw)
        rows[(record["agent"], record["task"])].append(record)
    extra_tasks = sorted({task_id for _, task_id in rows if task_id not in TASKS})
    task_ids = [*TASKS, *extra_tasks]
    agent_names = sorted({a for a, _ in rows})
    chance_cells = [f"{TASKS[tid].chance:.0%}" if tid in TASKS else "" for tid in task_ids]
    lines = [
        "| Agent | " + " | ".join(_md_cell(tid) for tid in task_ids) + " | Overall | Errored | Stops | Settings |",
        "|---" * (len(task_ids) + 5) + "|",
        "| chance | " + " | ".join(chance_cells) + " | | | | |",
    ]
    for name in agent_names:
        cells, everything = [], []
        for task_id in task_ids:
            task_records = rows.get((name, task_id), [])
            everything += task_records
            scored = [r for r in task_records if not _is_errored(r)]
            wins = sum(1 for r in scored if _record_success(r))
            cell = f"{wins}/{len(scored)}" if task_records else ""
            if len(scored) < len(task_records):
                cell += f" ({len(task_records) - len(scored)} errored)"
            cells.append(cell)
        scored = [r for r in everything if not _is_errored(r)]
        wins = sum(1 for r in scored if _record_success(r))
        overall = f"{wins / len(scored):.0%}" if scored else "none scored"
        stops: dict[str, int] = defaultdict(int)
        for record in everything:
            raw_usage = record.get("usage")
            usage_stop = raw_usage.get("stop") if isinstance(raw_usage, dict) else None
            stops[record.get("stop") or usage_stop or "unknown"] += 1
        told = _md_cell(", ".join(f"{why} {count}" for why, count in sorted(stops.items())))
        settings = sorted(
            {
                json.dumps(r.get("settings") or {}, sort_keys=True, allow_nan=False)
                for r in everything
            }
        )
        how = _md_cell(
            "; ".join(
                ", ".join(f"{key} {value}" for key, value in agents._load_strict_json(one).items()) or "none"
                for one in settings
            )
        )
        lines.append(
            f"| {_md_cell(name)} | "
            + " | ".join(cells)
            + f" | {overall} | {errored(everything)} errored | {told} | {how} |"
        )
    return "\n".join(lines) + "\n"


def report(paths: list[Path]) -> str:
    """The summary table. An errored episode (an API failure, a response cut off at the token limit, or a MuJoCo
    physics divergence) is not the model's miss: it is left out of every rate and counted beside it. `Stops` says why
    each agent's episodes ended."""
    return _format_report(load(paths))


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

    if args.command == "list":
        for task in TASKS.values():
            print(f"{task.id:14} {task.summary}")
        return 0
    if args.command == "report":
        try:
            records = load(args.paths)
            table = _format_report(records)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(table, end="")
        return 1 if errored(records) else 0
    if args.command == "validate":
        if args.seeds < 1:
            parser.error("--seeds must be >= 1")
        bad = []
        for task_id in TASKS:
            for seed in range(args.seeds):
                oracle = run_one(agents.OracleAgent(), task_id, seed)
                null = run_one(agents.NullAgent(), task_id, seed)
                fine = (not _is_errored(oracle)) and (not _is_errored(null)) and oracle["success"] and not null["success"]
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
    try:
        agent = agents.make(args.agent)
    except ImportError as exc:
        parser.error(f"missing optional bench dependency ({exc}); install the bench extra: uv sync --extra bench")
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    path = run(agent, task_ids, list(range(args.seeds)), args.out)
    print(f"\nwrote {path}\n")
    print(report([path]), end="")
    failed = errored(load([path]))
    if failed:
        print(f"\n{failed} episode(s) errored and are not in the rates above. Run them again before comparing models.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
