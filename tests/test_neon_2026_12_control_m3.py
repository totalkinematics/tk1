"""Neon review 2026-12-02, M3: a stop that damps last, and a behaviour that outlives the trip that ended it.

(1) `rpc_stop` and `Daemon.stop` froze the servos before they sent the damping frames and counted the stop, so a
servo read that raised left the legs and arms on their last command until the next period, and the stop uncounted.
(2) `ControlLoop.tick` set the behaviour to IDLE on a damped supervisor before `robot.command`, where nearly every trip
happens, so for the rest of the period the loop still said STAND or WALK and `walk` answered ok on a damping robot.
"""

from __future__ import annotations

import pytest

from lowlevel.client import SteppingLink
from lowlevel.control import RAMP_SECONDS, Behaviour
from lowlevel.daemon import Daemon
from lowlevel.safety import Mode
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND, WHEELS


@pytest.fixture
def stand_rig():
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    yield daemon
    daemon.stop()


def _broken_freeze(monkeypatch, daemon: Daemon) -> None:
    def freeze():
        raise OSError("servo adapter gone")

    monkeypatch.setattr(daemon.loop, "freeze_servos", freeze)


def test_a_stop_damps_and_counts_before_it_freezes_the_servos(stand_rig, monkeypatch) -> None:
    daemon = stand_rig
    assert Robot(SteppingLink(daemon)).stand().ok
    _broken_freeze(monkeypatch, daemon)
    try:
        daemon.rpc_stop()
    except OSError:
        pass
    supervisor = daemon.loop.robot.supervisor
    assert daemon.loop.sent == supervisor.damping(daemon.loop.robot.states), "damping went out first"
    assert daemon.stop_count == 1


def test_the_daemons_own_stop_damps_before_it_freezes_the_servos(monkeypatch) -> None:
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    assert Robot(SteppingLink(daemon)).stand().ok
    _broken_freeze(monkeypatch, daemon)
    sent = []
    monkeypatch.setattr(daemon, "_stand_down", lambda seconds: sent.append(dict(daemon.loop.sent)))
    daemon.stop(1.0)
    supervisor = daemon.loop.robot.supervisor
    assert sent and sent[0] == supervisor.damping(daemon.loop.robot.states), "damped before the stand-down"


@pytest.fixture
def wheels_rig():
    sim = SimRobot(body=WHEELS)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield daemon, sim
    daemon.stop()


def _standing(daemon: Daemon) -> None:
    assert Robot(SteppingLink(daemon)).stand().ok
    daemon.step(round(RAMP_SECONDS / daemon.loop.dt) + 5)
    assert daemon.loop.behaviour == Behaviour.STAND


def test_a_trip_inside_a_period_leaves_the_loop_idle_when_the_period_ends(wheels_rig) -> None:
    daemon, sim = wheels_rig
    _standing(daemon)
    sim.estop = True
    daemon.step(1)
    assert daemon.loop.robot.supervisor.mode == Mode.DAMPING
    assert daemon.loop.behaviour == Behaviour.IDLE, "status would say standing on a damping robot"
    assert daemon.loop.walk() is not None


def test_walk_refuses_a_damping_robot_whatever_the_behaviour_says(wheels_rig) -> None:
    daemon, _ = wheels_rig
    _standing(daemon)
    daemon.loop.robot.supervisor.trip("test stop")
    assert daemon.loop.walk() is not None
    assert daemon.loop.behaviour != Behaviour.WALK
