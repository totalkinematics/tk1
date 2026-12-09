"""Fixes from the review of the round-1 batch: Carbon C-1 to C-7, Hydrogen H-F4, Luna R1-1 (= C-7)."""

from __future__ import annotations

import time

import pytest

from lowlevel import imu
from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.safety import BRIDGE_SILENT, WAKING, Mode, Supervisor
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import STAND


@pytest.fixture
def rig():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    yield sim, daemon, Robot(SteppingLink(daemon))
    daemon.stop()


def _cut_and_restore(sim, daemon, during=None, settle=10):
    """A real stop: the board cuts the motor branches and latches; then power-clear and `settle` daemon ticks."""
    sim.estop = True
    sim.power_latched = True
    daemon.step(50)
    if during is not None:
        during()
    sim.estop = False
    sim.power_latched = False
    daemon.step(settle)


@pytest.mark.slow
def test_a_fault_that_appeared_while_unpowered_is_not_cleared(rig):  # C-1
    sim, daemon, robot = rig
    assert robot.stand().ok
    node = next(iter(sim.actuators.values()))
    _cut_and_restore(sim, daemon, during=lambda: node.faults.add("overtemperature"))
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "fault" in refused["reason"]
    assert node.faults == {"overtemperature"} and node.mode == rs.Mode.RESET


@pytest.mark.slow
def test_a_fault_that_appeared_while_unpowered_is_not_cleared_with_no_tick_before_stand(rig):  # C-8-NEW
    sim, daemon, robot = rig
    assert robot.stand().ok
    node = next(iter(sim.actuators.values()))
    _cut_and_restore(sim, daemon, during=lambda: node.faults.add("overtemperature"), settle=0)
    sim.step()  # power reaches the actuators; the daemon has read nothing since, so stand drains the bus first
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "fault" in refused["reason"], refused
    assert node.faults == {"overtemperature"} and node.mode == rs.Mode.RESET


@pytest.mark.slow
def test_nothing_is_re_enabled_while_a_wiring_fault_is_latched(rig):  # C-1
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut_and_restore(sim, daemon)
    daemon.loop.robot.supervisor.wiring_fault = "test: latched wiring fault"
    refused = daemon.call("stand", {})
    assert not refused["ok"] and "latched wiring fault" in refused["reason"]
    assert all(node.mode == rs.Mode.RESET for node in sim.actuators.values())


class _Delayed:
    """A bus whose replies arrive late: the next `skip` receives return nothing, as right after a real send."""

    def __init__(self, bus) -> None:
        self.bus, self.skip = bus, 0

    def receive(self):
        if self.skip > 0:
            self.skip -= 1
            return []
        return self.bus.receive()

    def __getattr__(self, name):
        return getattr(self.bus, name)


@pytest.mark.slow
def test_stand_after_a_cut_says_waking_while_replies_are_late(rig):  # C-2
    sim, daemon, robot = rig
    assert robot.stand().ok
    _cut_and_restore(sim, daemon)
    delayed = {index: _Delayed(bus) for index, bus in sim.buses.items()}
    sim.buses.update(delayed)
    for bus in delayed.values():
        bus.skip = 100  # every read inside reset comes back empty: one before the wake and one per paced round
    refused = daemon.call("stand", {})
    assert not refused["ok"] and refused["reason"].startswith(WAKING)
    for bus in delayed.values():
        bus.skip = 0
    daemon.step(5)
    assert daemon.call("stand", {})["ok"]


class _WakingLink:
    def __init__(self) -> None:
        self.time = 0.0
        self.stands: list[dict] = []

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            return {"time": self.time, "stop_count": 3}
        assert method == "stand"
        self.stands.append(params)
        first = len(self.stands) == 1
        return {"ok": not first, "reason": WAKING if first else ""}

    def pause(self, seconds: float) -> None:
        pass


def test_the_stand_skill_retries_on_waking_and_passes_its_stop_count():  # C-2, C-3
    link = _WakingLink()
    assert Robot(link).stand().ok
    assert link.stands == [{"stop_count": 3}, {"stop_count": 3}]


@pytest.mark.slow
def test_a_stand_begun_before_a_stop_is_refused(rig):  # C-3
    sim, daemon, robot = rig
    seen = daemon.call("status", {})["stop_count"]
    daemon.call("stop", {})
    refused = daemon.call("stand", {"stop_count": seen})
    assert not refused["ok"] and "stop was requested" in refused["reason"]
    assert daemon.call("stand", {})["ok"], "a fresh stand still works"


def test_bridge_silence_renames_the_imu_timeout_and_leaves_an_unstarted_robot_alone():  # C-4, C-6
    tripped = Supervisor()
    tripped.mode, tripped.reason, tripped.tripped = Mode.DAMPING, "no IMU data", True
    tripped.bridge_silent()
    assert tripped.reason == BRIDGE_SILENT
    fresh = Supervisor()
    fresh.bridge_silent()
    assert not fresh.tripped and fresh.reason == "not started"


@pytest.mark.slow
def test_stop_freezes_the_servos_inside_the_call(rig):  # C-5
    sim, daemon, robot = rig
    assert robot.stand().ok
    daemon.call("set_servos", {"angles": {"neck_pan": 0.5}})
    daemon.call("stop", {})
    assert daemon.loop._servos_frozen
    assert daemon.loop.targets.servos == pytest.approx(sim.servo_angles())


@pytest.mark.slow
def test_a_bridge_silent_at_boot_does_not_trip_the_supervisor():  # C-6
    sim = SimRobot(body=STAND)
    sim.bridge_connected = False
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(10)
        refused = daemon.call("stand", {})
        assert not refused["ok"] and refused["reason"] == BRIDGE_SILENT
        sim.bridge_connected = True
        daemon.step(10)
        assert not daemon.loop.robot.supervisor.tripped
        assert daemon.call("set_servos", {"angles": {"neck_pan": 0.2}})["ok"], "servos free before the first stand"
    finally:
        daemon.stop()


def test_close_during_the_reopen_wait_opens_nothing(monkeypatch):  # C-7, R1-1
    serial = pytest.importorskip("serial")

    class Gone:
        opened = 0
        in_waiting = 0

        def __init__(self, port, baud, timeout, **kwargs):
            type(self).opened += 1

        def read(self, size):
            raise serial.SerialException("device disconnected")

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Gone)
    monkeypatch.setattr(imu, "REOPEN_SECONDS", 0.5)
    reader = imu.SerialReader("/dev/tk1-imu-fake", time.monotonic)
    time.sleep(0.05)  # inside the reopen wait
    start = time.monotonic()
    reader.close()
    assert time.monotonic() - start < 0.4, "close ends the wait instead of sitting it out"
    time.sleep(0.6)
    assert Gone.opened == 1, "no port is opened after close"


class _NoHeading:
    def __init__(self) -> None:
        self.time = 0.0
        self.sent: list[str] = []

    def call(self, method: str, **params):
        if method == "status":
            self.time += 0.1
            return {
                "time": self.time,
                "stop_count": 0,
                "max_speed": [0.3, 0.15, 0.6],
                "safety": "running",
                "behaviour": "walk",
                "fault": "",
                "body": "legs",
                "yaw": None,
                "servos": {},
            }
        self.sent.append(method)
        return {"ok": True, "reason": ""}

    def pause(self, seconds: float) -> None:
        pass


def test_walk_to_without_a_heading_fails_instead_of_raising():  # H-F4
    link = _NoHeading()
    outcome = Robot(link).walk_to(0.5)
    assert not outcome.ok and "heading" in outcome.detail
    # It commands no motion, and ends standing: a bare return left the legs stepping in place (Neon re-check
    # 2026-12-02, tk1-skills-1 F4), so the one set_velocity it sends is the zero one before the stand
    assert link.sent[-2:] == ["set_velocity", "stand"], link.sent
