"""Neon review 2026-12-02, M1: the walk arming's clock, its write and its disarm.

(1) Every trip set `_walk_void_before = time.time()`, again on every period it lasted, so a wall clock stepped back
(an NTP step) moved the line back past an arming made before the trip, and that arming counted again. A void now also
records the arming file it finds by identity, which never counts again whatever the clock reads (tk1-control-5 R5-1).
(2) `arm-walk` wrote the file with `sudo tee`: a password cached by an earlier sudo at that terminal armed without
one, and tee truncates before it writes. It now runs `sudo -k` and renames a whole file into place.
(3) A disarm, or a velocity refused for want of an arming, left the last velocity driving the legs until the 0.5 s hold
ran out. Both now zero it at once.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from lowlevel import client
from lowlevel import daemon as daemon_module
from lowlevel.control import Behaviour
from tests.test_review_2026_12_daemon import _arm, _legs


def test_a_clock_stepped_back_does_not_revive_an_arming_a_trip_voided(tmp_path, monkeypatch) -> None:
    arming = tmp_path / "walk-armed"
    daemon = _legs(walk_arming=True, arming=arming)
    try:
        _arm(arming, 600)
        assert daemon.call("status", {})["walk_armed_until"] is not None
        time.sleep(0.01)
        daemon.call("stop", {})
        assert daemon.call("status", {})["walk_armed_until"] is None
        stepped = time.time() - 60.0
        monkeypatch.setattr(daemon_module.time, "time", lambda: stepped)
        daemon.step(2)  # still tripped: each period voids again, now on the stepped-back clock
        assert daemon.call("status", {})["walk_armed_until"] is None, "the arming made before the stop counts again"
    finally:
        monkeypatch.undo()
        daemon.stop()


def test_a_disarm_stops_the_legs_driving_at_once(tmp_path) -> None:
    daemon = _legs(walk_arming=True, arming=tmp_path / "walk-armed")
    try:
        daemon.loop.targets.velocity = (0.2, 0.0, 0.1)
        daemon._velocity_until = daemon.hardware.now() + daemon_module.VELOCITY_HOLD
        assert daemon.call("disarm_walk", {})["ok"]
        assert daemon.loop.targets.velocity == (0.0, 0.0, 0.0)
    finally:
        daemon.stop()


def test_a_velocity_refused_for_want_of_an_arming_stops_the_legs_driving(tmp_path) -> None:
    daemon = _legs(walk_arming=True, arming=tmp_path / "walk-armed")
    try:
        daemon.loop.behaviour = Behaviour.WALK
        daemon.loop.targets.velocity = (0.2, 0.0, 0.0)
        daemon._velocity_until = daemon.hardware.now() + daemon_module.VELOCITY_HOLD
        reply = daemon.call("set_velocity", {"forward": 0.2})
        assert reply["ok"] is False
        assert daemon.loop.targets.velocity == (0.0, 0.0, 0.0)
    finally:
        daemon.loop.behaviour = Behaviour.IDLE
        daemon.stop()


def test_the_arming_asks_for_the_password_every_time_and_lands_whole(tmp_path, monkeypatch) -> None:
    ran: list[list[str]] = []

    def run(argv, **kwargs):
        ran.append(list(argv))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(client.subprocess, "run", run)
    target = tmp_path / "walk-armed"
    assert client._sudo_write(target, "123.0\n")
    argv = ran[0]
    assert argv[:2] == ["sudo", "-k"], "a cached sudo password must not arm walking"
    assert "tee" not in argv
    monkeypatch.undo()
    target.write_text("stale\n")
    done = subprocess.run(argv[2:], input="456.0\n", text=True)  # the same command, as this user, on a scratch path
    assert done.returncode == 0 and target.read_text() == "456.0\n"
    assert not Path(f"{target}.tmp").exists()
