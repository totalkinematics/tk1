"""Minor findings from the cross-family review of r2-fixes at eca2f2b: RL-1 and RL-2."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lowlevel.bus import BusError, SocketCanBus, claim_actuators, release_actuators


def test_a_receive_error_is_a_bus_error():  # RL-1
    class Down:
        def recv(self, timeout):
            raise OSError("Network is down")

    bus = object.__new__(SocketCanBus)
    bus._can = SimpleNamespace(CanError=type("CanError", (Exception,), {}))
    bus.channel = "can4"
    bus._bus = Down()
    with pytest.raises(BusError, match="can4"):
        bus.receive()


def test_close_releases_the_actuator_lock_even_if_a_close_raises(tmp_path):  # RL-2
    from lowlevel import real

    class Broken:
        def close(self):
            raise OSError("already down")

    path = tmp_path / "actuators.lock"
    quiet = SimpleNamespace(close=lambda: None)
    hardware = object.__new__(real.RealHardware)
    hardware.buses = {1: Broken()}
    hardware._power = hardware._imu = hardware._servos = quiet
    hardware._lock = claim_actuators(path)
    with pytest.raises(OSError):
        hardware.close()
    release_actuators(claim_actuators(path))
