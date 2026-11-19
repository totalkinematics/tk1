"""Only one process commands the actuators: a second daemon, or a bench command that moves an actuator, started beside
a running robot fails before it sends a frame (SW7)."""

from __future__ import annotations

import os
import sys

import pytest

from lowlevel import bus
from lowlevel.bus import ActuatorsBusy, claim_actuators, release_actuators


def test_a_second_claim_is_refused_until_the_first_is_released(tmp_path):
    path = tmp_path / "actuators.lock"
    held = claim_actuators(path)
    with pytest.raises(ActuatorsBusy, match=f"pid {os.getpid()}"):
        claim_actuators(path)
    release_actuators(held)
    release_actuators(claim_actuators(path))


def test_real_hardware_lets_go_of_the_lock_when_it_cannot_start(tmp_path, monkeypatch):
    from lowlevel import real

    monkeypatch.setattr(bus, "ACTUATOR_LOCK", tmp_path / "actuators.lock")

    def broken():
        raise real.ConfigError("config/robot.yaml: test")

    monkeypatch.setattr(real.RealConfig, "load", staticmethod(broken))
    with pytest.raises(real.ConfigError):
        real.RealHardware()
    release_actuators(claim_actuators())


def test_moving_bench_commands_claim_the_actuators_and_power_clear_does_not():
    from sysid import bench

    assert {"set-id", "zero", "step", "sweep", "hold", "power-setup"} <= bench.CLAIMS
    assert not {"power-clear", "power-status", "power-log", "scan"} & bench.CLAIMS


def test_a_second_daemon_exits_before_it_builds_any_hardware(monkeypatch):
    import sim.world
    from lowlevel import daemon

    def taken(*args, **kwargs):
        raise OSError(48, "Address already in use")

    def built(*args, **kwargs):
        raise AssertionError("hardware was built before the port was bound")

    monkeypatch.setattr(daemon, "Server", taken)
    monkeypatch.setattr(sim.world, "SimRobot", built)
    monkeypatch.setattr(sys, "argv", ["daemon", "--sim", "--body", "stand"])
    with pytest.raises(SystemExit, match="already running"):
        daemon.main()
