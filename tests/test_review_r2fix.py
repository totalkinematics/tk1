"""Minor findings from the cross-family review of r2-fixes at eca2f2b: RL-1 and RL-2."""

from __future__ import annotations

from contextlib import ExitStack, closing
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
    hardware._opened = ExitStack()  # what a start opened, closed in turn (Neon review 2026-12-02, M7)
    for part in (Broken(), quiet, quiet, quiet):
        hardware._opened.enter_context(closing(part))
    hardware._lock = claim_actuators(path)
    with pytest.raises(OSError):
        hardware.close()
    release_actuators(claim_actuators(path))


def test_a_receive_error_on_one_bus_is_recorded_and_the_others_still_read():  # RC-1
    from lowlevel.robot import JointCommand, RobotIO
    from sim.world import SimRobot
    from spec.robot import STAND

    class Down:
        def receive(self):
            raise BusError("can2: Network is down")

        def send(self, frame):
            pass

        def close(self):
            pass

    sim = SimRobot(body=STAND)
    try:
        io = RobotIO(sim, sim.body.joints)
        io.start(0.1)
        broken = sim.body.joints[0].can_bus
        healthy = [j for j in sim.body.joints if j.can_bus != broken]
        assert healthy, "the test needs joints on a second bus"
        sim.buses[broken] = Down()
        sim.step()
        io.write({j.name: JointCommand(0.0, 0.0, 0.0) for j in sim.body.joints})
        io.read()  # must not raise
        assert io.bus_faults[broken] == "can2: Network is down"
        assert all(io.states[j.name].time == sim.now() for j in healthy), "the healthy bus was still drained"
    finally:
        sim.close()
