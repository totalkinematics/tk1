"""Agents that take KineBench episodes: two baselines and adapters for frontier models.

`oracle` reads the scene's ground truth and solves the task through the same tools, an upper bound that proves
the task is possible. `null` does nothing, the floor. Model adapters run a plain tool loop: send the instruction
and the MCP tool list, run each tool call on the robot, send the results back (photos as images), until the model
calls `finish`, stops calling tools, or the episode runs out of robot time or tool calls. Each response's latency
is charged to the robot's clock, so deliberation costs time in the world as it would on the real robot.

A failure of the harness is not a miss by the model. An adapter raises AgentError when a response was cut off at the
token limit, and lets API errors through; the runner records either as an errored episode, outside the success rate.

Refusal fallbacks are deliberately not enabled for Claude: a fallback model finishing the episode would credit
one model with another's work. A refusal ends the episode and is recorded.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from typing import Any, Protocol

import numpy as np
from PIL import Image

from kinebench.episode import Block, Episode, InvalidArguments, _assert_valid_utf8
from kinebench.tasks import COLOURS, TABLE
from mcp_server import server as mcp

SYSTEM = (
    "This is a KineBench episode: the tk1 robot and its surroundings are simulated, and you control the robot through "
    "the same tools you would use on the real one. Complete the task in the user's message, then call finish. "
    "Time passes on the robot's clock while you think as well as while it moves, and the episode ends when its time "
    "or tool calls run out. About the robot: "
)


def system_prompt() -> str:
    return SYSTEM + (getattr(mcp.server, "instructions", None) or "")


class AgentError(RuntimeError):
    """The episode ended for the harness's reason, not the model's. Carries the usage so far."""

    def __init__(self, reason: str, usage: dict[str, Any]) -> None:
        super().__init__(reason)
        self.usage = usage


class Agent(Protocol):
    name: str

    def run(self, episode: Episode) -> dict[str, Any]:
        """Act on the episode until done. Returns usage: tokens, turns, why it stopped."""
        ...


class NullAgent:
    name = "null"

    def run(self, episode: Episode) -> dict[str, Any]:
        episode.call("finish", {"answer": ""})
        return {"stop": "finish"}


class OracleAgent:
    name = "oracle"

    def run(self, episode: Episode) -> dict[str, Any]:
        episode.task.oracle(episode)
        return {"stop": "finish"}


LOCATED = re.compile(r"x (-?[\d.]+) m ahead, y (-?[\d.]+) m left, z (-?[\d.]+) m")


class SeeingAgent:
    """A scripted baseline with no privileged knowledge: it sees its way to the object, as a model would have to.

    It reads the colour from the instruction, tilts the head down, looks through the depth camera, finds the pixels
    of that colour, and uses `locate` on the blob's middle, its edges and the table just below it to judge where the
    object is, how wide and how tall. Then it picks. It handles pick-named; on other tasks it gives up. If it can
    succeed, the tools are enough for a model that sees as well.
    """

    name = "seer"

    def run(self, episode: Episode) -> dict[str, Any]:
        wanted = re.search(r"Pick up the (\w+) (\w+)", episode.setup.instruction)
        if wanted is None or wanted.group(1) not in COLOURS:
            episode.call("finish", {"answer": ""})
            return {"stop": "unsupported"}
        episode.call("stand", {})
        episode.call("point_head", {"pan_degrees": 0.0, "tilt_degrees": 34.0})
        photo = next((b for b in episode.call("look", {"camera": "depth"}) if b.kind == "image"), None)
        if photo is None:
            if not episode.done:
                episode.call("finish", {"answer": "could not see it"})
            return {"stop": "lost"}
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(photo.data))).convert("RGB"), dtype=float)
        rows, columns = np.nonzero(_colour_mask(image, wanted.group(1)))
        if rows.size < 30:
            if not episode.done:
                episode.call("finish", {"answer": "not found"})
            return {"stop": "not found"}

        def locate(u: float, v: float) -> np.ndarray | None:
            reply = next(
                (b.text for b in episode.call("locate", {"u": float(u), "v": float(v)}) if b.kind == "text"), ""
            )
            found = LOCATED.search(reply)
            return None if found is None else np.array([float(g) for g in found.groups()])

        u, v = float(np.median(columns)), float(np.median(rows))
        middle, top = locate(u, v), locate(u, rows.min() + 2)
        left, right = locate(columns.min() + 2, v), locate(columns.max() - 2, v)
        table = locate(u, rows.max() + 8)
        if any(p is None for p in (middle, top, left, right, table)):
            if not episode.done:
                episode.call("finish", {"answer": "could not locate it"})
            return {"stop": "lost"}
        width = float(np.clip(abs(left[1] - right[1]), 0.01, 0.07))
        centre = (middle[0] + width / 2, middle[1], (top[2] + table[2]) / 2)
        episode.call("pick", {"x": centre[0], "y": centre[1], "z": centre[2], "width": width})
        if not episode.done:
            episode.call("finish", {"answer": "done"})
        return {"stop": "finish"}


def _colour_mask(image: np.ndarray, colour: str) -> np.ndarray:
    """Pixels nearer the named colour than any other in the scene, by colour proportions, so lighting does not matter."""
    references = {name: np.array(rgba[:3]) for name, rgba in COLOURS.items()}
    references |= {"table": np.array(TABLE.rgba[:3]), "grey": np.array([0.5, 0.5, 0.5])}
    total = image.sum(axis=2, keepdims=True) + 1e-6
    chroma = image / total
    distances = {name: np.linalg.norm(chroma - ref / ref.sum(), axis=2) for name, ref in references.items()}
    nearest = np.argmin(np.stack(list(distances.values())), axis=0)
    saturated = image.max(axis=2) - image.min(axis=2) > 40.0
    return (nearest == list(distances).index(colour)) & saturated


def _claude_content(blocks: list[Block]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in blocks:
        if block.kind == "image":
            out.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": block.media_type, "data": block.data},
                }
            )
        else:
            out.append({"type": "text", "text": block.text})
    return out


CLAUDE_MAX_TOKENS = 64000
"""Thinking and the tool call share this. At 16,000 a turn at xhigh or max effort could spend it all thinking and end
the episode; a response this size has to be streamed, which the adapter does."""


class ClaudeAgent:
    """A Claude model through the Anthropic Messages API, with adaptive thinking at a chosen effort.

    Thinking is asked for by name. Left out, Opus 5.x thinks adaptively and Opus 4.8, 4.7, 4.6 and Sonnet 4.6 do not
    think at all, so one label, `<model>@high`, covered a thinking model and a non-thinking one. A model that cannot
    take adaptive thinking or `effort` (Haiku 4.5) now fails its request, which is recorded as an error, not a score.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", client: Any = None) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("agent model must be non-empty: use 'claude:<model>[@effort]'")
        if not isinstance(effort, str) or not effort.strip():
            raise ValueError("agent effort must be non-empty: use 'claude:<model>[@effort]'")
        model, effort = model.strip(), effort.strip()
        if client is None:
            import anthropic

            try:
                client = anthropic.Anthropic()
            except anthropic.CredentialsError as exc:
                raise RuntimeError(
                    f"ANTHROPIC_API_KEY is not set and Anthropic credentials could not be loaded: {exc}"
                ) from exc
            has_key = isinstance(client.api_key, str) and bool(client.api_key.strip())
            has_token = isinstance(client.auth_token, str) and bool(client.auth_token.strip())
            has_creds = getattr(client, "credentials", None) is not None
            if not (has_key or has_token or has_creds):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set in the environment (and no active `ant auth login` profile was found)"
                )
        self.client, self.model, self.effort = client, model, effort
        self.name = f"{model}@{effort}"
        self.settings = {"thinking": "adaptive", "effort": effort, "max_tokens": CLAUDE_MAX_TOKENS}

    def run(self, episode: Episode) -> dict[str, Any]:
        tools = episode.tools()
        messages: list[dict[str, Any]] = [{"role": "user", "content": episode.setup.instruction}]
        usage: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "turns": 0,
            "stop": "",
        }
        while not episode.done:
            started = time.monotonic()
            with self.client.messages.stream(
                model=self.model,
                max_tokens=CLAUDE_MAX_TOKENS,
                system=system_prompt(),
                tools=tools,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
            ) as stream:
                response = stream.get_final_message()
            episode.think(time.monotonic() - started)
            usage["turns"] += 1
            usage["input_tokens"] += response.usage.input_tokens
            usage["output_tokens"] += response.usage.output_tokens
            usage["cache_read_tokens"] += getattr(response.usage, "cache_read_input_tokens", 0) or 0
            usage["stop"] = response.stop_reason
            if response.stop_reason == "max_tokens":
                # cut off mid-thought or mid-call: nothing the model chose, and its tool call may be incomplete
                raise AgentError(f"the response was cut off at max_tokens ({CLAUDE_MAX_TOKENS})", usage)
            if episode.done:
                break
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                break
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": _claude_content(episode.call(block.name, block.input)),
                }
                for block in response.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})
        return usage


PROVIDERS = {
    "openai": (None, "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
}
"""OpenAI-compatible chat completions endpoints: base URL and the environment variable holding the key."""


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float: {text!r}")
    return value


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-RFC-8259 JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        out[key] = value
    return out


def _load_strict_json(raw: str) -> Any:
    parsed = json.loads(
        raw,
        parse_float=_parse_finite_float,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    _assert_valid_utf8(parsed)
    return parsed


def _assistant_turn(message: Any) -> dict[str, Any]:
    """Keep only request-valid assistant message fields, dropping response-only fields such as annotations."""
    dumped = message.model_dump(exclude_none=True)
    turn: dict[str, Any] = {"role": dumped.get("role", "assistant")}
    for key in ("content", "tool_calls", "extra_content"):
        if key in dumped and dumped[key] is not None:
            turn[key] = dumped[key]
    return turn


class ChatCompletionsAgent:
    """Any model behind an OpenAI-compatible chat completions endpoint: OpenAI, Gemini and others.

    Tool messages there carry text only, so photos from a turn's tools follow in one user message.
    """

    def __init__(
        self, model: str, provider: str = "openai", base_url: str | None = None, client: Any = None
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"agent model must be non-empty: use '{provider}:<model>'")
        if client is None:
            if provider not in PROVIDERS:
                raise ValueError(
                    f"unknown provider {provider!r}: expected one of {', '.join(sorted(PROVIDERS))}"
                )
            default_url, key = PROVIDERS[provider]
            api_key = os.environ.get(key, "").strip()
            if not api_key:
                raise RuntimeError(f"{key} is not set in the environment")
            from openai import OpenAI

            client = OpenAI(base_url=base_url or default_url, api_key=api_key)
        self.client, self.model = client, model.strip()
        self.name = f"{provider}:{self.model}"
        self.settings = {"thinking": "provider default", "effort": "provider default"}

    def run(self, episode: Episode) -> dict[str, Any]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in episode.tools()
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": episode.setup.instruction},
        ]
        usage: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "turns": 0, "stop": ""}
        while not episode.done:
            started = time.monotonic()
            response = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools)
            episode.think(time.monotonic() - started)
            usage["turns"] += 1
            if response.usage is not None:
                usage["input_tokens"] += getattr(response.usage, "prompt_tokens", 0) or 0
                usage["output_tokens"] += getattr(response.usage, "completion_tokens", 0) or 0
            choice = response.choices[0]
            usage["stop"] = choice.finish_reason
            if choice.finish_reason == "length":
                raise AgentError("the response was cut off at the provider's token limit", usage)
            if episode.done:
                break
            message = choice.message
            messages.append(_assistant_turn(message))
            if not message.tool_calls:
                break
            images: list[Block] = []
            for call in message.tool_calls:
                raw = call.function.arguments
                if raw is None or raw == "":
                    arguments: Any = {}
                elif isinstance(raw, str):
                    try:
                        arguments = _load_strict_json(raw)
                    except (ValueError, RecursionError):
                        arguments = InvalidArguments(raw)
                else:
                    arguments = raw
                blocks = episode.call(call.function.name, arguments)
                images += [b for b in blocks if b.kind == "image"]
                text = "\n".join(b.text for b in blocks if b.kind == "text") or "(the photo follows)"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            if images:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Photos returned by the tools above, in order:"},
                            *(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{b.media_type};base64,{b.data}"},
                                }
                                for b in images
                            ),
                        ],
                    }
                )
        return usage


def make(spec: str) -> Agent:
    """An agent from a name: null, oracle, seer, claude:<model>[@effort], openai:<model>, gemini:<model>."""
    if spec in ("null", "oracle", "seer"):
        return {"null": NullAgent, "oracle": OracleAgent, "seer": SeeingAgent}[spec]()
    provider, sep, rest = spec.partition(":")
    if provider == "claude":
        if not sep:
            raise ValueError(f"missing model in agent spec {spec!r}: use claude:<model>[@effort]")
        model, at_sep, effort = rest.partition("@")
        if not model.strip():
            raise ValueError(f"missing model in agent spec {spec!r}: use claude:<model>[@effort]")
        if at_sep and not effort.strip():
            raise ValueError(f"missing effort in agent spec {spec!r}: use claude:<model>[@effort]")
        return ClaudeAgent(model.strip(), effort.strip() if at_sep else "high")
    if provider in PROVIDERS:
        if not sep or not rest.strip():
            raise ValueError(f"missing model in agent spec {spec!r}: use {provider}:<model>")
        return ChatCompletionsAgent(rest.strip(), provider)
    raise ValueError(
        f"unknown agent {spec!r}: use null, oracle, seer, claude:<model>[@effort], openai:<model> or gemini:<model>"
    )
