"""A NaN or infinite argument is refused at every layer before anything moves (review finding F1).

min/max clamps return the limit when handed NaN, and `nan > cap` is False, so before this a NaN distance walked the
robot at full speed past its 2 m cap and its deadline.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from lowlevel.daemon import Daemon, non_finite
from skills.robot import Robot

NAN, INF = math.nan, math.inf


def test_non_finite_finds_the_first_bad_number_anywhere():
    assert non_finite({"forward": 0.2, "angles": {"a": 1.0}}) is None
    assert non_finite({"forward": NAN}) == "params.forward"
    assert non_finite({"angles": {"left_elbow": INF}}) == "params.angles.left_elbow"
    assert non_finite({"points": [0.0, -INF]}) == "params.points[1]"
    assert non_finite({"name": "head", "depth": True, "count": 3}) is None
    assert non_finite({"forward": "nan"}) == "params.forward", "handlers float() strings"
    assert non_finite({"angles": {"a": "-Infinity"}}) == "params.angles.a"


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("set_velocity", {"forward": NAN}),
        ("set_velocity", {"sideways": INF}),
        ("set_velocity", {"turn": -INF}),
        ("set_arms", {"angles": {"left_elbow": NAN}}),
        ("set_servos", {"angles": {"neck_pan": INF}}),
        ("set_velocity", {"forward": "nan"}),
        ("set_arms", {"angles": {"left_elbow": "Infinity"}}),
    ],
)
def test_the_daemon_refuses_non_finite_parameters_before_any_handler(method, params):
    daemon = Daemon.__new__(Daemon)  # the check runs before the lock or any state is touched
    with pytest.raises(ValueError, match="not a finite number"):
        daemon.call(method, params)


class _RecordingLink:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def call(self, method: str, **params):
        if method == "status":  # skills read the stop count first; reading is allowed, sending is not
            return {"time": 0.0, "stop_count": 0}
        self.calls.append(method)
        raise AssertionError(f"a skill sent '{method}' after a non-finite argument")

    def pause(self, seconds: float) -> None:
        pass


@pytest.mark.parametrize(
    ("skill", "args"),
    [
        ("walk_to", (NAN, 0.0, 0.0)),
        ("walk_to", (0.5, INF, 0.0)),
        ("walk_to", (0.5, 0.0, NAN)),
        ("turn", (NAN,)),
        ("point_head", (NAN, 0.0)),
        ("locate", (320.0, NAN)),
        ("pick", (0.3, 0.1, NAN, 0.05)),
        ("pick", (0.3, 0.1, 0.0, INF)),
        ("place", (NAN, 0.1, 0.0)),
    ],
)
def test_skills_fail_before_sending_anything(skill, args):
    link = _RecordingLink()
    outcome = getattr(Robot(link), skill)(*args)
    assert not outcome.ok
    assert link.calls == []


def test_every_mcp_tool_number_is_finite():
    from mcp_server import server

    adapter = TypeAdapter(server.Finite)
    for raw in (NAN, INF, "nan", "NaN", "Infinity", "-inf"):
        with pytest.raises(ValidationError):
            adapter.validate_python(raw)
    assert adapter.validate_python(0.25) == 0.25

    source = Path(server.__file__).read_text()
    bare = []
    for node in ast.walk(ast.parse(source)):
        tool = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))  # motion tools are async
        if tool and any("tool" in ast.unparse(d) for d in node.decorator_list):
            for arg in node.args.args:
                if arg.annotation is not None and ast.unparse(arg.annotation) == "float":
                    bare.append(f"{node.name}({arg.arg})")
    assert bare == [], f"use Finite, not float, for tool parameters: {bare}"
