"""A silent IMU bridge damps the robot and says so; it never latches a false wiring fault, and the reader survives a
serial error (review finding F5)."""

from __future__ import annotations

import time

import pytest

from lowlevel import imu
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


@pytest.mark.slow
def test_a_silent_bridge_damps_names_itself_and_latches_no_wiring_fault():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    robot = Robot(SteppingLink(daemon))
    try:
        assert robot.stand().ok
        sim.bridge_connected = False  # motor power stays on: nothing was pressed
        daemon.step(750)  # 3 s, past the 0.6 s stop-cut window
        status = daemon.call("status", {})
        assert status["safety"] == "damping"
        assert "IMU bridge silent" in status["fault"]
        assert status["wiring_fault"] is None
        refused = daemon.call("stand", {})
        assert not refused["ok"] and "IMU bridge silent" in refused["reason"]
        sim.bridge_connected = True
        daemon.step(10)
        assert robot.stand().ok, "no restart needed once the bridge talks again"
    finally:
        daemon.stop()


def test_the_reader_reopens_the_port_after_a_serial_error(monkeypatch):
    serial = pytest.importorskip("serial")

    class Flaky:
        opened = 0

        def __init__(self, port, baud, timeout):
            type(self).opened += 1
            self.broken = type(self).opened == 1
            self.sequence = 0

        def read(self, size):
            if self.broken:
                raise serial.SerialException("device disconnected")
            time.sleep(0.005)
            self.sequence += 1
            return imu.encode(imu.Packet(self.sequence & 0xFF, False, True, UPRIGHT, (0.0, 0.0, 0.0)))

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Flaky)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.01)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    try:
        deadline = time.monotonic() + 2.0
        while not reader.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reader.alive()
        assert reader.reopens >= 1
        assert not reader.estop()
    finally:
        reader.close()
