"""One KineBench episode: a seeded scene on the simulated tk1, served through the robot's real MCP tools.

The agent sees exactly what any model driving the real robot sees: the MCP server's tool names, descriptions and
argument schemas, and its replies, photos included. KineBench adds one tool, `finish`. Simulated time advances
only while the robot acts or while the agent thinks, and `think` charges the agent's own deliberation to the
robot's clock, so a slow model is slow in the world too.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from kinebench.tasks import Score, Setup, Task
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from mcp_server import server as mcp
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import Cancelled, Robot
from skills.vision import LinkCameras
from spec.robot import CONTROL_RATE_HZ

HIDDEN = {"say", "listen"}
"""MCP tools KineBench leaves out: they need a speaker and microphone, and no task uses them."""
FINISH = {
    "name": "finish",
    "description": "End the task. Call it once you have done what was asked, giving any answer the task asks for.",
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "The answer, if the task asks a question."}
        },
        "required": ["answer"],
    },
}


SERVING = threading.Lock()
"""The MCP server serves one robot (mcp_server.server.attach). An episode attached its own once, when it was made, so
a call to an episode made earlier was answered by a later one's robot, and a closed episode's robot stayed served
(Neon review 2026-12-02, M13). Each call now attaches its episode's robot under this lock and leaves CLOSED after."""


class _Closed:
    """Served between episode calls: a tool call from outside an episode fails instead of reaching a closed robot or
    connecting to a real daemon, which is what the server does with no robot attached."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("no KineBench episode is serving the robot: it is closed or between calls")


CLOSED = _Closed()
TIME_EPS = 1e-6
"""Float tolerance when comparing simulated time against task.robot_seconds."""


class _BudgetSteppingLink(SteppingLink):
    """A SteppingLink that stops stepping at `deadline` and cancels in-flight skills once robot_seconds runs out."""

    def __init__(self, daemon: Any, deadline: float, ticks_per_poll: int = 25) -> None:
        super().__init__(daemon, ticks_per_poll=ticks_per_poll)
        self._deadline = deadline
        self._should_cancel: Callable[[], bool] = lambda: False
        self.exhausted = False

    def bind(self, robot: Robot) -> None:
        # _abortable sets robot._skill.base on the worker thread while a motion skill runs and clears it before
        # _hold(), so active skills cancel cleanly while _hold() and non-motion status reads still get current state.
        self._should_cancel = lambda: getattr(robot._skill, "base", None) is not None

    def call(self, method: str, **params: Any) -> Any:
        if method == "status":
            if getattr(self._daemon.hardware, "diverged", False):
                self.exhausted = True
                if self._should_cancel():
                    raise Cancelled
                return self._daemon.call(method, params)
            now = self._daemon.hardware.now()
            remaining = self._deadline - now
            if not (math.isfinite(now) and math.isfinite(remaining)):
                self.exhausted = True
                if self._should_cancel():
                    raise Cancelled
                return self._daemon.call(method, params)
            if remaining <= 0.0:
                step_ticks = 0
            elif remaining >= self._ticks / CONTROL_RATE_HZ:
                step_ticks = self._ticks
            else:
                step_ticks = min(self._ticks, max(0, int(math.floor((remaining + TIME_EPS) * CONTROL_RATE_HZ))))
            if step_ticks > 0:
                self._daemon.step(step_ticks)
            now_after = self._daemon.hardware.now()
            rem_after = self._deadline - now_after
            if (
                getattr(self._daemon.hardware, "diverged", False)
                or not (math.isfinite(now_after) and math.isfinite(rem_after))
                or rem_after < (1.0 / CONTROL_RATE_HZ) - TIME_EPS
            ):
                self.exhausted = True
                if self._should_cancel():
                    raise Cancelled
            return self._daemon.call(method, params)
        return super().call(method, **params)


@dataclass(frozen=True)
class InvalidArguments:
    """Raw tool argument text that could not be decoded as JSON, passed to Episode.call so it is recorded and counted."""

    raw: str


@dataclass(frozen=True)
class Block:
    """One piece of a tool reply: text, or an image as base64."""

    kind: Literal["text", "image"]
    text: str = ""
    data: str = ""
    media_type: str = ""


@dataclass
class Call:
    tool: str
    arguments: dict[str, Any]
    reply: str
    robot_time: float
    error: bool


MAX_ARG_DEPTH = 64
"""Maximum container nesting depth allowed in tool arguments so `mcp._plain` and `json.dumps` can never hit RecursionError."""


def _exceeds_depth(value: Any, limit: int = MAX_ARG_DEPTH) -> bool:
    """Iterative container depth check (immune to Python recursion limits)."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > limit:
            return True
        if isinstance(cur, dict):
            next_depth = depth + 1
            for item in cur.values():
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, next_depth))
        elif isinstance(cur, (list, tuple)):
            next_depth = depth + 1
            for item in cur:
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, next_depth))
    return False


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _clean_utf8(text: str) -> str:
    """Replace any unpaired UTF-16 surrogates with U+FFFD so text is always valid UTF-8."""
    return _SURROGATE_RE.sub("\ufffd", text)


def _assert_valid_utf8(value: Any) -> None:
    """Iteratively reject non-string dict keys and unpaired UTF-16 surrogates (immune to Python recursion limits)."""
    stack: list[tuple[Any, str]] = [(value, "")]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, str):
            try:
                cur.encode("utf-8")
            except UnicodeEncodeError as exc:
                label = f"field '{path}'" if path else "JSON"
                raise ValueError(f"{label} contains invalid UTF-8 surrogate") from exc
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    label = f"key under '{path}'" if path else "JSON key"
                    raise ValueError(f"{label} must be string, got {type(k).__name__}")
                try:
                    k.encode("utf-8")
                except UnicodeEncodeError as exc:
                    label = f"key under '{path}'" if path else "JSON key"
                    raise ValueError(f"{label} contains invalid UTF-8 surrogate") from exc
                child_path = f"{path}.{k}" if path else k
                if isinstance(v, (str, dict, list, tuple)):
                    stack.append((v, child_path))
        elif isinstance(cur, (list, tuple)):
            for idx, item in enumerate(cur):
                if isinstance(item, (str, dict, list, tuple)):
                    child_path = f"{path}[{idx}]" if path else f"[{idx}]"
                    stack.append((item, child_path))


def _clean_utf8_tree(value: Any, depth: int = 0, limit: int = MAX_ARG_DEPTH) -> Any:
    """Replace lone UTF-16 surrogates in strings and container keys/items within `limit` depth."""
    if depth > limit:
        return value
    if isinstance(value, str):
        return _clean_utf8(value)
    if isinstance(value, dict):
        return {
            (_clean_utf8(k) if isinstance(k, str) else k): _clean_utf8_tree(v, depth + 1, limit)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean_utf8_tree(v, depth + 1, limit) for v in value]
    return value


def _sanitize_arguments(arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Return a strict-UTF-8 JSON-serializable plain copy of `arguments`, or None if overly nested or invalid."""
    if _exceeds_depth(arguments):
        return None
    try:
        plain = mcp._plain(arguments)
        _assert_valid_utf8(plain)
        json.dumps(plain, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError, UnicodeEncodeError):
        return None
    return plain


def _sanitize_dict(value: Any) -> dict[str, Any]:
    """Return a strict-UTF-8 JSON-serializable plain dict, keeping valid keys and dropping unserializable ones."""
    if not isinstance(value, dict):
        return {}
    try:
        clean = _sanitize_arguments(value)
        if isinstance(clean, dict):
            return clean
    except Exception:
        pass
    out: dict[str, Any] = {}
    try:
        items = list(value.items())
    except Exception:
        return {}
    for k, v in items:
        try:
            key = _clean_utf8(str(k))
            cleaned_v = v if _exceeds_depth(v) else _clean_utf8_tree(v)
            item = _sanitize_arguments({key: cleaned_v})
            if isinstance(item, dict) and key in item:
                out[key] = item[key]
        except Exception:
            continue
    try:
        _assert_valid_utf8(out)
        json.dumps(out, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except Exception:
        return {}
    return out


def _sanitize_usage(value: Any) -> dict[str, Any]:
    """Return a strict-UTF-8 JSON-serializable usage dict whose optional `stop` field is `str | None`."""
    clean = _sanitize_dict(value)
    if "stop" in clean and clean["stop"] is not None and not isinstance(clean["stop"], str):
        try:
            text = _clean_utf8(str(clean["stop"]))
            json.dumps(text, allow_nan=False, ensure_ascii=False).encode("utf-8")
            clean["stop"] = text
        except Exception:
            clean["stop"] = "unknown"
    return clean


def _safe_round(value: float, ndigits: int = 2) -> float:
    val = float(value)
    return round(val, ndigits) if math.isfinite(val) else 0.0


@dataclass
class Episode:
    task: Task
    seed: int
    log_path: Path = field(default_factory=lambda: Path(os.devnull))
    """Where MCP calls during this episode are logged; defaults to os.devnull so episodes never pollute logs/mcp_calls.jsonl."""
    setup: Setup = field(init=False)
    sim: SimRobot = field(init=False)
    answer: str | None = None
    finished: bool = False
    calls: list[Call] = field(default_factory=list)
    thinking_seconds: float = 0.0
    _settled: bool = field(default=False, init=False, repr=False)
    _ended_at: float = field(default=0.0, init=False, repr=False)
    _log_error: str | None = field(default=None, init=False, repr=False)
    _link: _BudgetSteppingLink = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.setup = self.task.setup(np.random.default_rng(self.seed))
        self.sim = SimRobot(body=self.setup.body, props=self.setup.props)
        daemon: Daemon | None = None
        try:
            policy = OnnxPolicy(DEFAULT_POLICY) if self.setup.body.lower_joints else None
            daemon = Daemon(self.sim, policy, balancing=self.setup.body.floating)
            daemon.start(threaded=False)
            self.daemon = daemon
            self._link = _BudgetSteppingLink(self.daemon, self.task.robot_seconds)
            self.robot = Robot(self._link, LinkCameras(self._link), SimPhone(self._link))
            self._link.bind(self.robot)
            self._started = time.monotonic()
        except BaseException:
            try:
                if daemon is not None:
                    try:
                        daemon.stop()
                    except Exception:
                        pass
            finally:
                try:
                    self.sim.close()
                except Exception:
                    pass
            raise

    def _serve(self, request: Callable[[], Awaitable[Any]]) -> Any:
        """Run one MCP server request with this episode's robot and log attached, and nobody's after."""
        with SERVING:
            prev_log, prev_err = mcp.LOG, mcp._log_error
            mcp.LOG = self.log_path
            mcp._log_error = self._log_error
            mcp.attach(self.robot)
            try:
                return asyncio.run(request())
            finally:
                self._log_error = mcp._log_error
                mcp.LOG = prev_log
                mcp._log_error = prev_err
                mcp.attach(CLOSED)  # type: ignore[arg-type]

    @property
    def robot_time(self) -> float:
        return self.sim.now()

    @property
    def done(self) -> bool:
        now = self.robot_time
        return (
            self.finished
            or self.sim.diverged
            or len(self.calls) >= self.task.max_calls
            or self._link.exhausted
            or not math.isfinite(now)
            or now >= self.task.robot_seconds - TIME_EPS
        )

    def tools(self) -> list[dict[str, Any]]:
        """Tool definitions as the MCP server lists them, plus `finish`."""
        listed = self._serve(mcp.server.list_tools)
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in listed
            if t.name not in HIDDEN
        ]
        return [*tools, FINISH]

    def think(self, seconds: float) -> None:
        """Advance the robot's clock by the agent's deliberation time, holding its current behaviour."""
        now = self.robot_time
        if (
            self.sim.diverged
            or self.daemon.loop_error is not None
            or not (math.isfinite(now) and math.isfinite(seconds))
        ):
            return
        remaining = max(0.0, self.task.robot_seconds - now)
        wanted = min(max(0.0, seconds), remaining)
        if wanted <= 0.0:
            return
        target = now + wanted
        before = now
        stalled = 0
        while (
            not self.sim.diverged
            and self.daemon.loop_error is None
            and math.isfinite(self.robot_time)
            and self.robot_time < target - 1e-9
        ):
            prev = self.robot_time
            self.daemon.step(1)
            cur = self.robot_time
            if not math.isfinite(cur) or cur <= prev:
                stalled += 1
                if stalled >= 2:
                    break
            else:
                stalled = 0
        if math.isfinite(self.robot_time):
            self.thinking_seconds += max(0.0, self.robot_time - before)

    def settle(self, seconds: float) -> None:
        """Run the scene on for `seconds`, the robot holding whatever it is doing, once per episode: what a scorer
        judges after an object in flight or still sliding comes to rest."""
        if not self._settled:
            self._settled = True
            self._ended_at = self.robot_time
            if (
                not self.sim.diverged
                and math.isfinite(self.robot_time)
                and np.isfinite(self.sim.data.qpos).all()
                and np.isfinite(self.sim.data.qvel).all()
            ):
                self.daemon.step(round(seconds * CONTROL_RATE_HZ))

    @property
    def episode_time(self) -> float:
        """The robot seconds the agent had: the settling a scorer runs afterwards is not the agent's, and counted, it
        turned an end_turn within 1 s of the limit into a time-out (Neon re-check 2026-12-02, tk1-skills-4 R3)."""
        return self._ended_at if self._settled else self.robot_time

    def call(self, tool: str, arguments: dict[str, Any] | InvalidArguments) -> list[Block]:
        if self.done:
            return [Block("text", "The episode is over: no more tool calls.")]
        safe_tool = _clean_utf8(str(tool))
        if isinstance(arguments, InvalidArguments):
            blocks = [Block("text", "Error: the arguments were not valid JSON.")]
            self.calls.append(Call(safe_tool, {}, blocks[0].text, self.robot_time, True))
            return blocks
        if not isinstance(arguments, dict):
            blocks = [Block("text", "Error: tool arguments must be a JSON object.")]
            self.calls.append(Call(safe_tool, {}, blocks[0].text, self.robot_time, True))
            return blocks
        plain_args = _sanitize_arguments(arguments)
        if plain_args is None:
            blocks = [Block("text", "Error: the arguments were not valid JSON.")]
            self.calls.append(Call(safe_tool, {}, blocks[0].text, self.robot_time, True))
            return blocks
        if safe_tool == "finish":
            raw_answer = plain_args.get("answer", "")
            if isinstance(raw_answer, float) and math.isfinite(raw_answer) and raw_answer.is_integer():
                self.answer = str(int(raw_answer))
            elif not isinstance(raw_answer, bool) and isinstance(raw_answer, int):
                self.answer = str(raw_answer)
            else:
                self.answer = _clean_utf8(str(raw_answer))
            self.finished = True
            self.calls.append(Call(safe_tool, plain_args, "finished", self.robot_time, False))
            return [Block("text", "Finished.")]
        if safe_tool in HIDDEN:
            blocks, error = [Block("text", f"Error: {safe_tool} is not available in KineBench.")], True
        else:
            try:
                result = self._serve(lambda: mcp.server.call_tool(safe_tool, plain_args))
                blocks = [_block(item) for item in result.content]
                error = bool(result.is_error)
            except Exception as failure:
                blocks, error = [Block("text", _clean_utf8(f"Error: {failure}"))], True
        reply = _clean_utf8(" ".join(b.text if b.kind == "text" else f"[{b.media_type} image]" for b in blocks))
        self.calls.append(Call(safe_tool, plain_args, reply, self.robot_time, error))
        return blocks

    def close(self) -> None:
        pending: BaseException | None = None
        try:
            self.daemon.stop()
        except BaseException as exc:
            pending = exc
        try:
            self.sim.close()
        except BaseException as exc:
            if pending is None or (isinstance(pending, Exception) and not isinstance(exc, Exception)):
                pending = exc
        if pending is not None:
            raise pending

    def stop(self, usage: dict[str, Any], error: str | None) -> str:
        """Why the episode ended, one word for the summary table: error, finish, time, calls, or the model's own stop
        reason (end_turn when it stopped calling tools, refusal, ...)."""
        if error is not None:
            return "error"
        if self.finished:
            return "finish"
        ep_time = self.episode_time
        if self._link.exhausted or not math.isfinite(ep_time) or ep_time >= self.task.robot_seconds - TIME_EPS:
            return "time"
        if len(self.calls) >= self.task.max_calls:
            return "calls"
        return str((usage.get("stop") if isinstance(usage, dict) else None) or "end_turn")

    def record(
        self,
        score: Score,
        agent: str,
        usage: dict[str, Any],
        error: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`error` is why the harness, not the model, ended the episode (an API failure, a response cut off at the
        token limit, or a MuJoCo physics divergence): such an episode is recorded but left out of the success rate.
        `settings` is how the model was asked to think, so a table never puts two different settings under one label
        unseen."""
        if error is not None:
            error = _clean_utf8(error if isinstance(error, str) else (str(error) or "error"))
        if self.sim.diverged:
            if not error:
                error = "simulation diverged"
            score = Score(False, 0.0, "simulation diverged")
        elif error is not None and not error:
            error = "error"
        status = self.daemon.call("status", {})
        safe_usage = _sanitize_usage(usage)
        safe_settings = _sanitize_dict(settings)
        safe_agent = _clean_utf8(str(agent))
        safe_answer = _clean_utf8(self.answer) if isinstance(self.answer, str) else self.answer
        safe_fault = _clean_utf8(status["fault"]) if isinstance(status["fault"], str) else status["fault"]
        safe_safety = _clean_utf8(status["safety"]) if isinstance(status["safety"], str) else status["safety"]
        return mcp._plain(
            {
                "task": _clean_utf8(self.task.id),
                "seed": self.seed,
                "agent": safe_agent,
                "settings": safe_settings,
                "instruction": _clean_utf8(self.setup.instruction),
                "error": error,
                "stop": _clean_utf8(self.stop(safe_usage, error)),
                "success": score.success,
                "score": score.score,
                "detail": _clean_utf8(score.detail),
                "answer": safe_answer,
                "finished": self.finished,
                "tool_calls": len(self.calls),
                "robot_seconds": _safe_round(self.episode_time, 2),
                "thinking_seconds": _safe_round(self.thinking_seconds, 2),
                "wall_seconds": _safe_round(time.monotonic() - self._started, 2),
                "safety": safe_safety,
                "fault": safe_fault,
                "usage": safe_usage,
                "calls": [
                    {
                        "tool": _clean_utf8(str(c.tool)),
                        "arguments": _sanitize_dict(c.arguments),
                        "reply": _clean_utf8(str(c.reply))[:400],
                        "t": _safe_round(c.robot_time, 2),
                        "error": c.error,
                    }
                    for c in self.calls
                ],
            }
        )


def _block(item: Any) -> Block:
    if getattr(item, "type", "") == "image":
        return Block("image", data=item.data, media_type=item.mime_type)
    text = getattr(item, "text", None)
    return Block("text", text if text is not None else mcp._json(item.model_dump()))
