"""KineBench: every task is possible and not free, and the model adapters drive episodes through the real tools."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from kinebench.agents import ChatCompletionsAgent, ClaudeAgent, NullAgent, OracleAgent, SeeingAgent
from kinebench.episode import HIDDEN, Episode
from kinebench.tasks import TASKS
from mcp_server import server as mcp

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("task_id", list(TASKS))
def test_the_oracle_solves_the_task_and_doing_nothing_does_not(task_id: str) -> None:
    for agent, should_pass in ((OracleAgent(), True), (NullAgent(), False)):
        episode = Episode(TASKS[task_id], seed=3)
        try:
            agent.run(episode)
            score = TASKS[task_id].score(episode)
        finally:
            episode.close()
        assert score.success is should_pass, f"{agent.name}: {score.detail}"


def test_agents_see_the_mcp_tools_and_finish() -> None:
    episode = Episode(TASKS["count"], seed=0)
    try:
        names = {tool["name"] for tool in episode.tools()}
    finally:
        episode.close()
    served = {tool.name for tool in asyncio.run(mcp.server.list_tools())}
    assert names == (served - HIDDEN) | {"finish"}


class FakeClaude:
    """Answers like the Messages API: first asks for a photo, then finishes with a scripted answer."""

    def __init__(self, answer: str) -> None:
        self.answer, self.requests = answer, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(copy.deepcopy(request))
        turn = len(self.requests)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0)
        if turn == 1:
            call = SimpleNamespace(type="tool_use", id="t1", name="look", input={"camera": "head"})
        else:
            call = SimpleNamespace(type="tool_use", id="t2", name="finish", input={"answer": self.answer})
        return SimpleNamespace(content=[call], stop_reason="tool_use", usage=usage)


def test_the_claude_adapter_returns_photos_as_images_and_scores_the_answer() -> None:
    episode = Episode(TASKS["count"], seed=0)
    client = FakeClaude(str(episode.setup.truth["answer"]))
    try:
        usage = ClaudeAgent(client=client).run(episode)
        score = TASKS["count"].score(episode)
    finally:
        episode.close()
    assert score.success
    assert usage["turns"] == 2
    first = client.requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert {t["name"] for t in first["tools"]} >= {"look", "pick", "finish"}
    returned = client.requests[1]["messages"][-1]["content"][0]
    assert returned["type"] == "tool_result"
    assert returned["content"][0]["type"] == "image"
    assert returned["content"][0]["source"]["media_type"] == "image/jpeg"


class FakeChat:
    """Answers like an OpenAI-compatible chat completions endpoint."""

    def __init__(self, answer: str) -> None:
        self.answer, self.requests = answer, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(json.loads(json.dumps(request, default=str)))
        name, arguments = (
            ("look", {"camera": "head"}) if len(self.requests) == 1 else ("finish", {"answer": self.answer})
        )
        call = SimpleNamespace(
            id=f"c{len(self.requests)}", function=SimpleNamespace(name=name, arguments=json.dumps(arguments))
        )
        message = SimpleNamespace(
            tool_calls=[call], model_dump=lambda exclude_none: {"role": "assistant", "tool_calls": []}
        )
        choice = SimpleNamespace(message=message, finish_reason="tool_calls")
        return SimpleNamespace(
            choices=[choice], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        )


def test_the_chat_completions_adapter_sends_photos_after_the_tool_message() -> None:
    episode = Episode(TASKS["count"], seed=0)
    client = FakeChat(str(episode.setup.truth["answer"]))
    try:
        ChatCompletionsAgent("gemini-test", "gemini", client=client).run(episode)
        score = TASKS["count"].score(episode)
    finally:
        episode.close()
    assert score.success
    second = client.requests[1]["messages"]
    assert second[-2]["role"] == "tool"
    assert second[-1]["role"] == "user"
    assert second[-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_a_robot_that_only_sees_can_pick_up_the_named_object() -> None:
    episode = Episode(TASKS["pick-named"], seed=0)
    try:
        SeeingAgent().run(episode)
        score = TASKS["pick-named"].score(episode)
    finally:
        episode.close()
    assert score.success, score.detail
    assert {"point_head", "look", "locate", "pick"} <= {call.tool for call in episode.calls}
