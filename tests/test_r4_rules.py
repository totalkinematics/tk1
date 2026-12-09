"""Rules the docs promise that no test held (Fable R4 R4-SW-12): with any one of them deleted the suite stayed green.

The speed caps, the forward obstacle stop, the stand-ramp gate on walk, the walk, turn and grasp-width caps, the
skill's watch on the supervisor epoch, and the daemon's hardware taking the actuator lock. Plus `stop` through the
MCP server's own dispatch while a motion tool runs, which worked by hand and was one SDK upgrade from not working."""

from __future__ import annotations

import time
from types import SimpleNamespace

import anyio
import numpy as np
import pytest

from lowlevel import bus, real
from lowlevel.client import DirectLink, SteppingLink
from lowlevel.control import MAX_SPEED, RAMP_SECONDS, RAMPING, Wheels
from lowlevel.daemon import Daemon
from mcp_server import server
from sim.model import Prop
from sim.world import SimRobot
from skills.robot import MAX_WALK_DISTANCE, MAX_WIDTH, MIN_WIDTH, OBSTACLE_DISTANCE, Robot
from skills.vision import LinkCameras
from spec.robot import LEG_JOINTS, STAND, WHEELS


class _Still:
    """A walking policy that asks for the standing pose."""

    def act(self, observation: np.ndarray) -> np.ndarray:
        return np.zeros(len(LEG_JOINTS), dtype=np.float32)


@pytest.fixture
def wheels():
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    yield daemon, sim
    daemon.stop()
    sim.close()


def _walking(daemon: Daemon) -> None:
    assert daemon.call("stand", {})["ok"]
    daemon.step(round(RAMP_SECONDS / daemon.loop.dt) + 1)
    assert daemon.call("walk", {})["ok"]


@pytest.mark.parametrize(
    ("body", "caps"), [(None, MAX_SPEED), (WHEELS, Wheels.max_speed)], ids=["legs", "wheels"]
)
def test_no_client_can_command_more_than_the_speed_caps(body, caps) -> None:
    """lowlevel/control.py: 'Hard caps on commanded forward m/s, sideways m/s and turn rad/s. The MCP layer cannot
    raise them.' Held twice: the RPC clamps what a client asks, and the loop clamps whatever reached its targets."""
    sim = SimRobot() if body is None else SimRobot(body=body)
    daemon = Daemon(sim, policy=_Still())
    daemon.start(threaded=False)
    try:
        assert tuple(daemon.call("status", {})["max_speed"]) == caps
        _walking(daemon)
        reply = daemon.call("set_velocity", {"forward": 5.0, "sideways": -5.0, "turn": 5.0})
        assert reply["ok"] and reply["applied"] == [caps[0], -caps[1], caps[2]], reply
        assert daemon.loop.targets.velocity == (caps[0], -caps[1], caps[2])
        daemon.loop.targets.velocity = (5.0, -5.0, 5.0)  # past the RPC: a later code path that sets it directly
        assert daemon.loop._limited_velocity() == (caps[0], -caps[1], caps[2])
    finally:
        daemon.stop()
        sim.close()


def test_walking_forward_stops_for_something_the_depth_camera_sees() -> None:
    """mcp_server/server.py tells the model it 'stops by itself 0.4 m short of anything 3 cm to 1.15 m tall'. Only the rear
    check had a test; nothing was ever put in front of the robot."""
    crate = Prop("crate", "box", (0.15, 0.3, 0.6), (0.95, 0.0, 0.6), 30.0, fixed=True)  # chest height, face at 0.8 m
    sim = SimRobot(body=WHEELS, props=(crate,))
    daemon = Daemon(sim, policy=None)
    daemon.start(threaded=False)
    try:
        link = SteppingLink(daemon)
        robot = Robot(link, LinkCameras(link))
        assert robot.stand().ok
        assert robot.point_head(0.0, 34.4).ok  # walk_to looks from full tilt (review 2026-12-01, TKS-2)
        assert robot._path_blocked(robot.status(), 1.5) is None, "nothing within the stop distance at the start"
        outcome = robot.walk_to(1.5)
        gap = 0.8 - sim.base_position()[0]
        assert not outcome.ok and "something is" in outcome.detail and "ahead" in outcome.detail, outcome.detail
        assert 0.1 < gap, f"stopped {gap:.2f} m short of the crate's face"
        assert sim.base_position()[0] > 0.1, "it did drive toward the crate first"
        assert float(outcome.detail.split("something is ")[1].split(" m")[0]) < OBSTACLE_DISTANCE
    finally:
        daemon.stop()
        sim.close()


def test_walk_is_refused_until_the_stand_ramp_has_finished(wheels) -> None:
    """The walking policy must start from the standing pose, not from one still moving toward it."""
    daemon, _ = wheels
    assert daemon.call("stand", {})["ok"]
    daemon.step(round(0.5 / daemon.loop.dt))
    reply = daemon.call("walk", {})
    assert not reply["ok"] and reply["reason"] == RAMPING, reply
    assert daemon.call("status", {})["behaviour"] == "stand"
    daemon.step(round((RAMP_SECONDS - 0.5) / daemon.loop.dt) + 1)
    assert daemon.call("walk", {})["ok"]


def test_walk_to_turn_and_pick_refuse_more_than_their_caps_by_name(wheels) -> None:
    daemon, sim = wheels
    robot = Robot(SteppingLink(daemon))
    assert robot.stand().ok
    start = sim.base_position().copy()
    far = robot.walk_to(MAX_WALK_DISTANCE + 0.5)
    assert not far.ok and f"more than the {MAX_WALK_DISTANCE:.0f} m allowed per call" in far.detail, far.detail
    diagonal = robot.walk_to(1.5, 1.5)
    assert not diagonal.ok and "allowed per call" in diagonal.detail, "the cap is on the distance, not on each axis"
    spin = robot.turn(120.0)
    assert not spin.ok and spin.detail == "at most 90 degrees per call", spin.detail
    assert not robot.turn(-120.0).ok
    assert daemon.call("status", {})["behaviour"] == "stand", "nothing began to move"
    assert np.allclose(sim.base_position(), start, atol=1e-3)
    for width in (MAX_WIDTH + 0.02, MIN_WIDTH / 2):
        wide = robot.pick(0.3, 0.2, 0.0, width=width)
        assert not wide.ok and f"the gripper takes objects {MIN_WIDTH * 100:.0f} to {MAX_WIDTH * 100:.0f} cm wide" in wide.detail, wide.detail


class _EpochMoves:
    """A daemon that tripped and was stood up again by another client inside one skill: the epoch moves while the stop
    count stays and the supervisor reads running at every poll."""

    def __init__(self) -> None:
        self.reads = 0
        self.time = 0.0

    def call(self, method: str, **params):
        if method == "status":
            self.reads += 1
            self.time += 0.05
            return {
                "time": self.time,
                "stop_count": 0,
                "epoch": 4 if self.reads < 4 else 6,
                "safety": "running",
                "behaviour": "stand",
                "fault": "",
            }
        if method == "set_servos":
            return {"ok": True, "reason": "", "applied": params["angles"]}
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_a_skill_gives_up_when_the_supervisor_epoch_moves_under_it() -> None:
    link = _EpochMoves()
    outcome = Robot(link).point_head(10.0, 5.0)
    assert not outcome.ok and "stopped or stood up again while it ran" in outcome.detail, outcome.detail
    assert link.reads == 4, "it ended at the poll that showed the new epoch, not at the end of its wait"


def test_the_daemons_hardware_takes_the_actuator_lock_before_any_can_socket(tmp_path, monkeypatch) -> None:
    """SW7: a bench command beside a running daemon. tests/test_lock.py tests the lock itself; nothing failed when
    RealHardware never took it."""
    opened: list[str] = []

    class FakeBus:
        def __init__(self, channel: str) -> None:
            opened.append(channel)

        def send(self, frame) -> None:  # with no board status the leg buses are asked whether legs are fitted (M7)
            pass

        def receive(self) -> list:
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(bus, "ACTUATOR_LOCK", tmp_path / "tk1-actuators.lock")
    monkeypatch.setattr(real, "SocketCanBus", FakeBus)
    monkeypatch.setattr(real.powerboard, "read_status", lambda *a: None)
    monkeypatch.setattr(
        real.powerboard,
        "configure",
        lambda *a, **k: real.powerboard.Setup(
            full_charge=50.4,
            stored=50.4,
            overcurrent=k["overcurrent"],
            overcurrent_stored=k["overcurrent"],
            input_volts=48.0,
        ),
    )
    monkeypatch.setattr(real, "SerialReader", lambda port, clock: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(real, "ServoBus", lambda port, mounts: SimpleNamespace(close=lambda: None))
    config = real.RealConfig(lower="stand")

    held = bus.claim_actuators()  # a bench command that is moving an actuator
    with pytest.raises(bus.ActuatorsBusy):
        real.RealHardware(config)
    assert opened == [], "refused before a single CAN socket was opened"
    bus.release_actuators(held)

    hardware = real.RealHardware(config)
    assert len(opened) == 5
    with pytest.raises(bus.ActuatorsBusy):
        bus.claim_actuators()  # and the other way round: nothing else gets the actuators while the daemon runs
    hardware.close()
    bus.release_actuators(bus.claim_actuators())


def test_stop_through_the_mcp_dispatch_ends_a_running_motion_tool(tmp_path, monkeypatch) -> None:
    """Sync tools run on worker threads and stop never takes the motion lock, so stop answers while a motion tool
    runs, the motion tool ends as stopped, and a second motion tool is refused by name meanwhile."""
    monkeypatch.setattr(server, "LOG", tmp_path / "calls.jsonl")
    sim = SimRobot(body=STAND, realtime=True)
    daemon = Daemon(sim, None, balancing=False)
    daemon.start()
    monkeypatch.setattr(server, "_robot", Robot(DirectLink(daemon)))
    results: dict[str, tuple[float, str]] = {}

    async def timed(name: str, tool: str, arguments: dict, delay: float = 0.0) -> None:
        await anyio.sleep(delay)
        began = time.monotonic()
        result = await server.server.call_tool(tool, arguments)
        text = " ".join(getattr(item, "text", "") for item in result.content)
        results[name] = (time.monotonic() - began, text)

    async def scenario() -> None:
        await timed("stand", "stand", {})
        async with anyio.create_task_group() as group:
            group.start_soon(timed, "motion", "point_head", {"pan_degrees": 40.0, "tilt_degrees": 20.0})
            group.start_soon(timed, "second", "stand", {}, 0.1)
            group.start_soon(timed, "stop", "stop", {}, 0.2)

    try:
        anyio.run(scenario)
        status = daemon.call("status", {})
    finally:
        daemon.stop()
        sim.close()
    assert results["stand"][1] == "Done: standing", results
    took, text = results["stop"]
    assert text == "Done: every actuator is damped" and took < 0.3, "stop does not queue behind the motion tool"
    assert "point_head is still running; call stop to end it" in results["second"][1], results["second"]
    assert results["motion"][1].startswith("Failed: stopped: a stop was requested while it ran"), results["motion"]
    assert status["stop_count"] == 1 and status["safety"] == "damping"
