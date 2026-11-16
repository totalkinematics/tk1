"""Agents that take KineBench episodes: two baselines and adapters for frontier models.

`oracle` reads the scene's ground truth and solves the task through the same tools, an upper bound that proves
the task is possible. `null` does nothing, the floor. Model adapters run a plain tool loop: send the instruction
and the MCP tool list, run each tool call on the robot, send the results back (photos as images), until the model
calls `finish`, stops calling tools, or the episode runs out of robot time or tool calls. Each response's latency
is charged to the robot's clock, so deliberation costs time in the world as it would on the real robot.

Refusal fallbacks are deliberately not enabled for Claude: a fallback model finishing the episode would credit
one model with another's work. A refusal ends the episode and is recorded.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Protocol

from kinebench.episode import Block, Episode
from mcp_server import server as mcp

SYSTEM = (
    "This is a KineBench episode: the TK1 robot and its surroundings are simulated, and you control the robot through "
    "the same tools you would use on the real one. Complete the task in the user's message, then call finish. "
    "Time passes on the robot's clock while you think as well as while it moves, and the episode ends when its time "
    "or tool calls run out. About the robot: "
)


def system_prompt() -> str:
    return SYSTEM + (getattr(mcp.server, "instructions", None) or "")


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


class ClaudeAgent:
    """A Claude model through the Anthropic Messages API, with adaptive thinking at a chosen effort."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort = client, model, effort
        self.name = f"{model}@{effort}"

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
            response = self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system_prompt(),
                tools=tools,
                messages=messages,
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
            )
            episode.think(time.monotonic() - started)
            usage["turns"] += 1
            usage["input_tokens"] += response.usage.input_tokens
            usage["output_tokens"] += response.usage.output_tokens
            usage["cache_read_tokens"] += getattr(response.usage, "cache_read_input_tokens", 0) or 0
            usage["stop"] = response.stop_reason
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


class ChatCompletionsAgent:
    """Any model behind an OpenAI-compatible chat completions endpoint: OpenAI, Gemini and others.

    Tool messages there carry text only, so photos from a turn's tools follow in one user message.
    """

    def __init__(
        self, model: str, provider: str = "openai", base_url: str | None = None, client: Any = None
    ) -> None:
        if client is None:
            from openai import OpenAI

            default_url, key = PROVIDERS[provider]
            client = OpenAI(base_url=base_url or default_url, api_key=os.environ[key])
        self.client, self.model = client, model
        self.name = f"{provider}:{model}"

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
                usage["input_tokens"] += response.usage.prompt_tokens
                usage["output_tokens"] += response.usage.completion_tokens
            choice = response.choices[0]
            usage["stop"] = choice.finish_reason
            message = choice.message
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                break
            images: list[Block] = []
            for call in message.tool_calls:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = None
                if arguments is None:
                    text = "Error: the arguments were not valid JSON."
                else:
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
    """An agent from a name: null, oracle, claude:<model>[@effort], openai:<model>, gemini:<model>."""
    if spec in ("null", "oracle"):
        return NullAgent() if spec == "null" else OracleAgent()
    provider, _, rest = spec.partition(":")
    if provider == "claude":
        model, _, effort = rest.partition("@")
        return ClaudeAgent(model or "claude-opus-5-5", effort or "high")
    if provider in PROVIDERS:
        return ChatCompletionsAgent(rest, provider)
    raise ValueError(
        f"unknown agent {spec!r}: use null, oracle, claude:<model>[@effort], openai:<model> or gemini:<model>"
    )
