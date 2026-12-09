"""Neon re-check 2026-12-02, tk1-control-2.

F1: a joint position that is not a number tripped the supervisor, whose damping carried it into the frame; no frame
can encode it, so RobotIO.write raised there and the joints after it got no damping. A NaN battery time read as fresh
and a NaN voltage started the low-pack cut's count.
F2: a wall clock stepped back between an arming and a stop or disarm left the void line under the file's time.
F3: rpc_stop answered a servo error with a daemon error after the joints were already damped.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

from lowlevel import daemon as daemon_module
from lowlevel.hardware import BatteryReading
from lowlevel.safety import SafeRobot, Supervisor
from sim.world import SimRobot
from tests.test_neon_2026_12_control_m2 import healthy, running
from tests.test_neon_2026_12_control_m3 import _broken_freeze, stand_rig  # noqa: F401
from tests.test_review_2026_12_daemon import _arm, _legs


def test_damping_reaches_every_joint_when_one_position_is_not_a_number() -> None:
    sim = SimRobot()
    robot = SafeRobot(sim)
    robot.start()
    first = next(iter(robot.states))
    robot._io.states[first] = replace(robot._io.states[first], position=math.nan)
    sent = []
    original = robot._io.write
    robot._io.write = lambda commands: sent.append(dict(commands)) or original(commands)
    robot.command(None)
    assert sent and set(sent[-1]) == {j.name for j in robot.supervisor.joints}
    assert all(math.isfinite(c.position) and c.kp == 0.0 for c in sent[-1].values())


def test_damping_sends_a_position_that_is_not_a_number_as_zero() -> None:
    supervisor = running()
    states = healthy(1.004)
    name = supervisor.joints[0].name
    states[name] = replace(states[name], position=math.nan)
    damping = supervisor.damping(states)
    assert damping[name].position == 0.0 and damping[name].kp == 0.0


def test_a_corrupt_battery_reading_neither_starts_the_cut_nor_reads_as_fresh() -> None:
    supervisor = Supervisor()
    assert supervisor.battery_cut_due(1.0, BatteryReading(math.nan, 1.0), voltage_untrusted=False) is False
    assert supervisor._low_since is None
    assert supervisor.battery_missing(1.0, BatteryReading(48.0, math.nan)) is not None


def test_a_clock_stepped_back_before_a_stop_still_voids_the_arming(tmp_path, monkeypatch) -> None:
    for method in ("disarm_walk", "stop"):
        arming = tmp_path / f"walk-armed-{method}"
        daemon = _legs(walk_arming=True, arming=arming)
        try:
            _arm(arming, 600)
            assert daemon.call("status", {})["walk_armed_until"] is not None
            stepped = time.time() - 30.0
            monkeypatch.setattr(daemon_module.time, "time", lambda stepped=stepped: stepped)
            daemon.call(method, {})
            assert daemon.call("status", {})["walk_armed_until"] is None, method
        finally:
            monkeypatch.undo()
            daemon.stop()


def test_a_stop_whose_servo_freeze_fails_still_answers_ok(stand_rig, monkeypatch) -> None:  # noqa: F811
    _broken_freeze(monkeypatch, stand_rig)
    reply = stand_rig.rpc_stop()
    assert reply["ok"] is True and "damped" in reply["reason"]
    assert stand_rig.stop_count == 1
