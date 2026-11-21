"""Starting the daemon on dead or shallow buses (Fable R3 R3-SW-1, R3-SN-5).

Motor power is usually off when the daemon starts: the stop is in, or the board latched one. Unpowered actuators
acknowledge nothing, so SocketCAN refuses frames once its 10-frame transmit queue fills. That must end in a damped
robot that names the bus, not a traceback, and a healthy bus must never see more frames at once than the queue holds.
"""

from __future__ import annotations

import pytest

from lowlevel import daemon as daemon_module
from lowlevel.bus import BusError, Frame, LocalBus
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.real import BodyUnknown, choose_body
from lowlevel.robot import detect_body
from sim.actuator import SimActuator
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, LEGS, STAND

QUEUE = 10
"""The kernel's default txqueuelen, which config/80-can.network keeps."""


class ShallowBus:
    """A bus whose transmit queue holds QUEUE frames and drains only when the host reads, as a real queue drains
    only while time passes. A burst longer than the queue is refused, as SocketCAN refuses it with ENOBUFS."""

    def __init__(self, inner: LocalBus) -> None:
        self.inner, self.queued, self.deepest = inner, 0, 0

    def send(self, frame: Frame) -> None:
        if self.queued >= QUEUE:
            raise BusError("shallow bus: No buffer space available")
        self.queued += 1
        self.deepest = max(self.deepest, self.queued)
        self.inner.send(frame)

    def receive(self) -> list[Frame]:
        self.queued = 0
        return self.inner.receive()

    def close(self) -> None:
        self.inner.close()


def _no_wait(_seconds: float) -> None:
    pass


def _buses(joints) -> dict[int, LocalBus]:
    return {
        bus: LocalBus([SimActuator(j.can_id, j.actuator) for j in joints if j.can_bus == bus]) for bus in range(1, 5)
    }


def test_a_start_on_dead_buses_damps_and_names_the_bus_then_stands_once_they_answer():
    sim = SimRobot(body=STAND)
    for bus in sim.buses.values():
        bus.fail_sends = True
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)  # raised BusError before the fix
    try:
        status = daemon.call("status", {})
        assert status["safety"] == "damping"
        assert "CAN bus" in status["fault"]
        refused = daemon.call("stand", {})
        assert not refused["ok"] and "CAN bus" in refused["reason"]
        for bus in sim.buses.values():
            bus.fail_sends = False
        daemon.step(5)
        assert Robot(SteppingLink(daemon)).stand().ok, "no restart needed once the buses carry frames"
    finally:
        daemon.stop()


@pytest.mark.parametrize("body", [STAND, LEGS], ids=lambda body: body.lower)
def test_start_and_a_stand_after_a_cut_never_outrun_a_ten_frame_queue(body):
    sim = SimRobot(body=body, floating=False)
    shallow = {index: ShallowBus(bus) for index, bus in sim.buses.items()}
    sim.buses = shallow
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        assert daemon.loop.robot._io.bus_faults == {}
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        sim.power_latched = True  # a branch cut: every actuator comes back in reset, its watchdog forgotten
        daemon.step(100)
        sim.power_latched = False
        daemon.step(5)
        assert robot.stand().ok, daemon.call("status", {})["fault"]
        assert max(bus.deepest for bus in shallow.values()) <= QUEUE
    finally:
        daemon.stop()


def test_a_scan_on_a_bus_that_refuses_frames_reads_as_nothing_there():
    buses = _buses(ARM_JOINTS)
    buses[1].fail_sends = buses[2].fail_sends = True  # the stand: nothing is wired to the leg buses
    assert detect_body(buses, _no_wait) == STAND


def test_the_stand_named_in_the_config_is_never_scanned():
    """On the stand nothing acknowledges on the leg buses, so every start's scan frames would stay queued until the
    interface refuses the next start."""
    buses = _buses(ARM_JOINTS)
    assert choose_body(buses, "stand", True, _no_wait) == STAND
    assert not buses[1].sent and not buses[2].sent


def test_legs_with_motor_power_off_are_taken_from_the_config_not_guessed():
    buses = _buses(())  # unpowered actuators answer nothing
    assert choose_body(buses, "legs", False, _no_wait) == LEGS
    assert not buses[1].sent, "a scan nobody can answer only fills the queue"
    for power in (False, None):
        with pytest.raises(BodyUnknown, match="lower:"):
            choose_body(_buses(()), None, power, _no_wait)


def test_a_module_that_answers_needs_no_config_and_a_wrong_one_is_refused():
    assert choose_body(_buses(LEGS.joints), None, True, _no_wait) == LEGS
    assert choose_body(_buses(ARM_JOINTS), None, True, _no_wait) == STAND
    with pytest.raises(RuntimeError, match="expects the legs module"):
        choose_body(_buses(ARM_JOINTS), "legs", True, _no_wait)


def _missing_port():
    import serial

    return serial.SerialException("[Errno 2] could not open port /dev/tk1-servos: No such file or directory")


def _missing_channel():
    import can

    return can.CanInitializationError("Failed to create socket for can2: No such device")


@pytest.mark.parametrize(
    ("error", "named"),
    [
        (lambda: BusError("can0: Failed to transmit: No buffer space available"), "No buffer space available"),
        # Fable R4 R4-SW-8: an unplugged IMU bridge, servo adapter or CAN hub was a traceback
        (_missing_port, "/dev/tk1-servos"),
        (_missing_channel, "can2"),
    ],
    ids=["bus error", "serial port missing", "CAN channel missing"],
)
def test_main_turns_an_error_at_start_into_one_line_that_names_the_device(monkeypatch, error, named):
    import lowlevel.real as real

    def refuse():
        raise error()

    monkeypatch.setattr(real, "RealHardware", refuse)
    monkeypatch.setattr("sys.argv", ["daemon", "--real", "--port", "0", "--no-realtime"])
    with pytest.raises(SystemExit, match=f"refused to start, no actuator enabled: .*{named}"):
        daemon_module.main()
