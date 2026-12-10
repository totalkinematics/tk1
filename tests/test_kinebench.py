"""KineBench: every task is possible and not free, and the model adapters drive episodes through the real tools."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import math
from types import SimpleNamespace
from typing import NoReturn

import pytest

from kinebench import __main__ as runner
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
    """Answers like the Messages API's stream helper: first asks for a photo, then finishes with a scripted answer.
    `fail_on` raises on that turn, as a rate limit or a dropped connection does; `cut_on` ends that turn at the
    token limit."""

    def __init__(self, answer: str, fail_on: int = 0, cut_on: int = 0) -> None:
        self.answer, self.requests, self.fail_on, self.cut_on = answer, [], fail_on, cut_on
        self.messages = SimpleNamespace(stream=self._stream)

    @contextlib.contextmanager
    def _stream(self, **request):
        self.requests.append(copy.deepcopy(request))
        turn = len(self.requests)
        if turn == self.fail_on:
            raise ConnectionError("the API dropped the connection")
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0)
        if turn == self.cut_on:
            thought = SimpleNamespace(type="thinking", thinking="")
            final = SimpleNamespace(content=[thought], stop_reason="max_tokens", usage=usage)
        else:
            if turn == 1:
                call = SimpleNamespace(type="tool_use", id="t1", name="look", input={"camera": "head"})
            else:
                call = SimpleNamespace(type="tool_use", id="t2", name="finish", input={"answer": self.answer})
            final = SimpleNamespace(content=[call], stop_reason="tool_use", usage=usage)
        yield SimpleNamespace(get_final_message=lambda: final)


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
    assert first["thinking"] == {"type": "adaptive"}, "asked for by name: left out, older models do not think at all"
    assert first["output_config"] == {"effort": "high"}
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


# Fable R4 R4-SW-6 and R4-SW-13: the harness's failures are not the model's misses, and the table says so


def test_an_api_failure_is_an_errored_episode_outside_the_rate(tmp_path, monkeypatch) -> None:
    failing = ClaudeAgent(client=FakeClaude("0", fail_on=2))
    record = runner.run_one(failing, "count", 0)
    assert record["error"] == "ConnectionError: the API dropped the connection" and record["stop"] == "error"
    assert record["settings"] == {"thinking": "adaptive", "effort": "high", "max_tokens": 64000}
    assert record["tool_calls"] == 1, "the call made before the failure is still on record"

    cut = runner.run_one(ClaudeAgent(effort="max", client=FakeClaude("0", cut_on=1)), "count", 0)
    assert cut["error"] == "the response was cut off at max_tokens (64000)" and cut["stop"] == "error"
    assert cut["usage"]["stop"] == "max_tokens" and cut["usage"]["turns"] == 1

    episode = Episode(TASKS["count"], seed=1)
    answer = str(episode.setup.truth["answer"])
    episode.close()
    won = runner.run_one(ClaudeAgent(client=FakeClaude(answer)), "count", 1)
    assert won["error"] is None and won["stop"] == "finish" and won["success"]
    idle = runner.run_one(NullAgent(), "count", 0)
    assert idle["error"] is None and idle["stop"] == "finish" and idle["settings"] == {}

    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (record, won, cut, idle)))
    table = runner.report([path])
    header, _, chance, *rows = table.splitlines()
    assert header.endswith("| Overall | Errored | Stops | Settings |")
    by_agent = {row.split("|")[1].strip(): [cell.strip() for cell in row.split("|")[2:-1]] for row in rows}
    high = by_agent["claude-opus-5-5@high"]
    assert high[list(TASKS).index("count")] == "1/1 (1 errored)", "the errored episode is not a miss"
    assert high[-4:] == ["100%", "1 errored", "error 1, finish 1", "effort high, max_tokens 64000, thinking adaptive"]
    assert by_agent["claude-opus-5-5@max"][-4:-2] == ["none scored", "1 errored"]
    assert by_agent["null"][-4:-1] == ["0%", "0 errored", "finish 1"]
    assert chance.startswith("| chance |") and chance.split("|")[2 + list(TASKS).index("count")].strip() == "33%"

    monkeypatch.setattr("sys.argv", ["kinebench", "report", str(path)])
    assert runner.main() == 1, "a run with an errored episode does not exit clean"
    path.write_text(json.dumps(won) + "\n")
    assert runner.main() == 0


def test_a_chat_completion_cut_off_at_the_token_limit_is_an_error() -> None:
    client = FakeChat("0")
    create = client.chat.completions.create

    def cut(**request):
        response = create(**request)
        response.choices[0].finish_reason = "length"
        return response

    client.chat.completions.create = cut
    record = runner.run_one(ChatCompletionsAgent("gemini-test", "gemini", client=client), "count", 0)
    assert record["error"] == "the response was cut off at the provider's token limit" and record["stop"] == "error"
    assert record["settings"] == {"thinking": "provider default", "effort": "provider default"}


def test_an_episode_that_runs_out_of_calls_or_time_says_which() -> None:
    episode = Episode(TASKS["count"], seed=0)
    try:
        assert episode.stop({"stop": "end_turn"}, None) == "end_turn", "the model stopped calling tools"
        assert episode.stop({"stop": "refusal"}, None) == "refusal"
        for _ in range(TASKS["count"].max_calls):
            episode.call("get_status", {})
        assert episode.done and episode.stop({"stop": "tool_use"}, None) == "calls"
    finally:
        episode.close()
    episode = Episode(TASKS["count"], seed=0)
    try:
        episode.think(TASKS["count"].robot_seconds)
        assert episode.done and episode.stop({"stop": "tool_use"}, None) == "time"
    finally:
        episode.close()


def test_walking_into_the_ball_or_not_stopping_is_not_reaching_it() -> None:
    """The score was the distance to where the ball was placed, and nothing checked that the robot had stopped."""
    task = TASKS["walk-to-ball"]
    aimed = {}
    for blind in (False, True):
        episode = Episode(task, seed=3)
        try:
            x, y = episode.setup.truth["ball"]
            reach = math.hypot(x, y)
            heading = math.degrees(math.atan2(y, x))
            episode.call("stand", {})
            if blind:  # as the old obstacle check was to anything under 0.75 m (review 2026-12-01, TKS-2)
                episode.robot.cameras = None
            # the oracle stops 0.4 m short; this one aims at the ball itself, as a model that misjudged the distance does
            episode.call("walk_to", {"forward": x, "left": y, "heading_degrees": heading})
            aimed[blind] = (task.score(episode), episode.calls[-1].reply)
        finally:
            episode.close()
    (stopped, reply), (kicked, _) = aimed[False], aimed[True]
    # A walk that stops by itself ends where the ball crossed the 0.4 m stop line within a look 0.3 s long: 0.51 or
    # 0.56 m from its centre on this seed, either side of the task's 0.56 m, so what counts here is that it stopped.
    assert "something is" in str(reply) and "knocked" not in stopped.detail, (stopped.detail, reply)
    assert stopped.score > 0.99, (stopped.detail, reply)
    assert not kicked.success and "knocked the ball" in kicked.detail, kicked.detail

    episode = Episode(task, seed=3)
    try:
        scale = (reach - 0.4) / reach
        episode.call("stand", {})
        episode.call("walk_to", {"forward": x * scale, "left": y * scale, "heading_degrees": heading})
        assert task.score(episode).success
        assert episode.daemon.call("walk", {})["ok"]  # in place beside the ball, still on the walking policy
        episode.daemon.call("set_velocity", {"turn": 0.3})
        episode.daemon.step(25)
        stepping = task.score(episode)
    finally:
        episode.close()
    assert not stepping.success and "not stopped" in stepping.detail, stepping.detail


def test_same_second_runs_use_distinct_folders_and_aggregate_cleanly(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner.time, "strftime", lambda _fmt: "20261208-195215")
    first = runner.run("null", ["count"], [0], tmp_path)
    second = runner.run("null", ["count"], [1], tmp_path)

    assert first.parent != second.parent
    assert first.parent.name == "20261208-195215-null"
    assert second.parent.name == "20261208-195215-null-2"
    assert {p.name for p in tmp_path.iterdir()} == {"20261208-195215-null", "20261208-195215-null-2"}

    first_records = runner.load([first])
    second_records = runner.load([second])
    assert len(first_records) == 1 and first_records[0]["seed"] == 0
    assert len(second_records) == 1 and second_records[0]["seed"] == 1

    table = runner.report([first, second])
    rows = [line for line in table.splitlines() if line.startswith("| null |")]
    assert len(rows) == 1, table
    cells = [cell.strip() for cell in rows[0].split("|")[2:-1]]
    assert cells[list(TASKS).index("count")] == "0/2"
    assert cells[-4:-1] == ["0%", "0 errored", "finish 2"]


def test_run_sanitizes_hostile_and_overlong_agent_folder_names(tmp_path, monkeypatch) -> None:
    """CARBON-R27-5: NUL bytes, control/path characters, all-punctuation names, and 300-char model IDs
    must sanitize cleanly to bounded ASCII folder names while preserving the agent identifier in records."""
    monkeypatch.setattr(runner.time, "strftime", lambda _fmt: "20261209-120000")

    class _NamedAgent:
        def __init__(self, name: str) -> None:
            self.name = name

        def run(self, _episode: Episode) -> dict[str, str]:
            return {"stop": "end_turn"}

    cases = [
        ("agent\x00null", "20261209-120000-agent_null"),
        ("../evil\\dir\n\r\t:v1", "20261209-120000-evil_dir____v1"),
        ("claude:" + "x" * 300, "20261209-120000-" + ("claude_" + "x" * 113)),
        ("\x00\x00", "20261209-120000-agent"),
        ("...", "20261209-120000-agent"),
        ("a" * 115 + "." * 20, "20261209-120000-" + "a" * 115),
        ("a" * 119 + "." + "b" * 10, "20261209-120000-" + "a" * 119),
        ("a" * 118 + "._" + "b" * 10, "20261209-120000-" + "a" * 118),
        ("   ", "20261209-120000-agent"),
        ("\n\r\t", "20261209-120000-agent"),
    ]
    for idx, (raw_name, expected_folder) in enumerate(cases):
        out_dir = tmp_path / f"case_{idx}"
        ep_path = runner.run(_NamedAgent(raw_name), ["count"], [0], out_dir)
        assert ep_path.exists()
        assert ep_path.parent.parent == out_dir
        assert ep_path.parent.name == expected_folder, (raw_name, ep_path.parent.name)
        assert len(ep_path.parent.name.encode("utf-8")) <= 200
        records = runner.load([ep_path])
        assert len(records) == 1
        assert records[0]["error"] is None, (raw_name, records[0])
        if not raw_name.strip():
            assert records[0]["agent"] == "unknown", (raw_name, records[0])
        assert (ep_path.parent / "summary.md").exists()


def test_run_one_closes_its_episode_on_every_path_and_preserves_blank_name_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPUS-R28-4 + CARBON-R28-2 (pins B6 and blank-name fallback): run_one() closes its Episode on success,
    agent crash, scorer crash, and raising agent.settings, and blank/whitespace agent names keep scored wins."""
    closed: list[int] = []
    real_close = Episode.close

    def counting_close(self: Episode) -> None:
        closed.append(1)
        real_close(self)

    class _CrashingAgent:
        name = "crashing"

        def run(self, _episode: Episode) -> dict:
            raise RuntimeError("the agent crashed")

    class _BadSettingsAgent:
        name = "bad-settings"

        @property
        def settings(self) -> NoReturn:
            raise RuntimeError("settings property failed")

        def run(self, _episode: Episode) -> dict:
            return {"stop": "end_turn"}

    class _BlankWinningAgent:
        def __init__(self, name: str) -> None:
            self.name = name

        def run(self, episode: Episode) -> dict:
            episode.call("finish", {"answer": str(episode.setup.truth["answer"])})
            return {"stop": "finish"}

    def _crashing_score(_episode: Episode) -> NoReturn:
        raise ValueError("the scorer crashed")

    monkeypatch.setattr(Episode, "close", counting_close)
    assert runner.run_one(NullAgent(), "count", 0)["error"] is None
    assert runner.run_one(_CrashingAgent(), "count", 0)["error"] == "RuntimeError: the agent crashed"
    with pytest.raises(RuntimeError, match="settings property failed"):
        runner.run_one(_BadSettingsAgent(), "count", 0)
    win = runner.run_one(_BlankWinningAgent("   "), "count", 0)
    assert win["error"] is None and win["success"] is True and win["agent"] == "unknown"

    class _RaisingNameWinningAgent:
        @property
        def name(self) -> NoReturn:
            raise RuntimeError("name property failed")

        def run(self, episode: Episode) -> dict:
            episode.call("finish", {"answer": str(episode.setup.truth["answer"])})
            return {"stop": "finish"}

    raising_win = runner.run_one(_RaisingNameWinningAgent(), "count", 0)
    assert raising_win["error"] is None and raising_win["success"] is True and raising_win["agent"] == "unknown"

    monkeypatch.setitem(runner.TASKS, "count", dataclasses.replace(TASKS["count"], score=_crashing_score))
    assert runner.run_one(NullAgent(), "count", 0)["error"] == "ValueError: the scorer crashed"
    assert len(closed) == 6, "every run_one path must close its episode"


def test_chat_completions_agent_handles_nullable_usage_token_counts() -> None:
    """NEON-R29-I2: ChatCompletionsAgent.run guards None prompt_tokens / completion_tokens without TypeError."""
    for prompt_tok, comp_tok, exp_in, exp_out in (
        (None, None, 0, 0),
        (12, None, 12, 0),
        (None, 7, 0, 7),
    ):
        message = SimpleNamespace(
            content="done",
            tool_calls=None,
            model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"},
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=prompt_tok, completion_tokens=comp_tok),
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda _r=response, **_k: _r))
        )
        agent = ChatCompletionsAgent("test-model", "openai", client=fake_client)
        episode = Episode(TASKS["count"], seed=0)
        try:
            usage = agent.run(episode)
        finally:
            episode.close()
        assert usage["input_tokens"] == exp_in and usage["output_tokens"] == exp_out

