"""The daemon, supervisor and control loop fixes from the 2026-12-01 review (TKS-5, TKC-1, TKS-6, TKS-1, TKC-4, TKC-6,
TKC-8, TKC-10)."""

from __future__ import annotations

import inspect
import io
from pathlib import Path

from lowlevel import client
from lowlevel import daemon as daemon_module
from lowlevel.client import DirectLink
from lowlevel.control import Behaviour
from lowlevel.daemon import WALK_NOT_ARMED, Daemon, Server
from lowlevel.safety import LIMITS
from sim.world import SimRobot
from spec.robot import LEGS

REPO = Path(__file__).resolve().parent.parent
HOIST = "walking on legs needs an operator to arm it at the robot, with the robot in the hoist"
"""The start of the refusal: the MCP server's tool text and the skills read it."""


def _legs(walk_arming: bool) -> Daemon:
    daemon = Daemon(SimRobot(body=LEGS), policy=None, walk_arming=walk_arming)
    daemon.start(threaded=False)
    daemon.step(2)
    return daemon


def test_walking_on_the_robots_legs_needs_a_live_operator_arming() -> None:  # TKS-5
    assert WALK_NOT_ARMED.startswith(HOIST)
    daemon = _legs(walk_arming=True)
    try:
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_armed_until"] is None
        assert not daemon.call("arm_walk", {"minutes": LIMITS.walk_arm_max_minutes + 1})["ok"]
        armed = daemon.call("arm_walk", {})
        assert armed["ok"] and armed["walk_armed_until"] == daemon.hardware.now() + 60.0 * LIMITS.walk_arm_minutes
        assert daemon.call("status", {})["walk_armed_until"] == armed["walk_armed_until"]
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED, "armed, the walk goes on to the loop's own rules"
        daemon.walk_armed_until = daemon.hardware.now() + 0.006
        daemon.step(2)
        daemon.loop.behaviour = Behaviour.WALK  # a walk under way when the arming runs out stops taking velocities
        assert daemon.call("set_velocity", {"turn": 0.3})["reason"] == WALK_NOT_ARMED
        assert daemon.call("status", {})["walk_armed_until"] is None
        daemon.loop.behaviour = Behaviour.STAND
        assert daemon.call("arm_walk", {"minutes": 5})["ok"]
        assert daemon.call("arm_walk", {"minutes": 0}) == {"ok": True, "reason": "", "walk_armed_until": None}
        assert daemon.call("walk", {})["reason"] == WALK_NOT_ARMED
    finally:
        daemon.stop()


def test_the_simulator_walks_without_an_arming_and_only_the_real_robot_is_gated() -> None:  # TKS-5
    daemon = _legs(walk_arming=False)
    try:
        assert daemon.call("walk", {})["reason"] != WALK_NOT_ARMED
    finally:
        daemon.stop()
    assert "walk_arming=bool(args.real)" in inspect.getsource(daemon_module.main)


def test_the_operator_arms_from_the_client_and_no_model_can() -> None:  # TKS-5
    assert client.build_parser().parse_args(["arm-walk"]).minutes == LIMITS.walk_arm_minutes
    daemon = _legs(walk_arming=True)
    try:
        out = io.StringIO()
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "30"])
        assert client._run(DirectLink(daemon), args, out) == 0 and "armed for 30 min" in out.getvalue()
        assert daemon.call("status", {})["walk_armed_until"] is not None
        args = client.build_parser().parse_args(["arm-walk", "--minutes", "600"])
        assert client._run(DirectLink(daemon), args, io.StringIO()) == 1
    finally:
        daemon.stop()
    for path in (REPO / "mcp_server").glob("*.py"):
        assert "arm_walk" not in path.read_text(), f"{path.name} must not let a model arm walking"
    server = Server(None, port=0)
    try:
        assert server.server_address[0] == daemon_module.HOST == "127.0.0.1", "the RPC answers on localhost only"
    finally:
        server.server_close()
