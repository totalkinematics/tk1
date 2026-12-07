"""Starting the daemon on dead or shallow buses (Fable R3 R3-SW-1, R3-SN-5).

Motor power is usually off when the daemon starts: the stop is in, or the board latched one. Unpowered actuators
acknowledge nothing, so SocketCAN refuses frames once its 10-frame transmit queue fills. That must end in a damped
robot that names the bus, not a traceback, and a healthy bus must never see more frames at once than the queue holds.
"""

from __future__ import annotations

import pytest

from lowlevel import daemon as daemon_module
from lowlevel import robstride as rs
from lowlevel.bus import BusError, Frame, LocalBus
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.real import BodyUnknown, choose_body
from lowlevel.robot import detect_body
from sim.actuator import SimActuator
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, HOST_CAN_ID, LEGS, STAND

QUEUE = 10
"""The kernel's default txqueuelen, which config/80-can.network keeps."""


FRAME_SECONDS = 0.00028
"""Wire time one queued frame needs before the next can leave: itself and the reply it draws, about 0.14 ms each at
1 Mbit/s (a 29-bit identifier, 8 data bytes, stuffing)."""


class ShallowBus:
    """A bus whose transmit queue holds QUEUE frames and drains only as time passes on the wire, one frame every
    FRAME_SECONDS of `clock`. A burst longer than the queue is refused, as SocketCAN refuses it with ENOBUFS.

    Fable R4 R4-SW-5: it used to empty on every read, whatever time had passed, so it proved that the driver reads
    between joints and nothing about the 1 ms it waits; with that wait deleted every test still passed."""

    def __init__(self, inner: LocalBus, clock) -> None:
        self.inner, self.clock = inner, clock
        self.queued, self.deepest, self.at = 0.0, 0.0, clock()

    def send(self, frame: Frame) -> None:
        now = self.clock()
        self.queued = max(0.0, self.queued - (now - self.at) / FRAME_SECONDS)
        self.at = now
        if self.queued > QUEUE - 1:
            raise BusError("shallow bus: No buffer space available")
        self.queued += 1
        self.deepest = max(self.deepest, self.queued)
        self.inner.send(frame)

    def receive(self) -> list[Frame]:
        return self.inner.receive()

    def close(self) -> None:
        self.inner.close()


def _waited(sim: SimRobot):
    """A clock of the time the driver itself waits: every `pace` adds what it asked for. The simulated robot's own
    clock stands still while the driver arms the actuators, where the real one sleeps."""
    total = [0.0]
    pace = sim.pace

    def counted(until: float) -> None:
        total[0] += max(0.0, until - sim.now())
        pace(until)

    sim.pace = counted
    return lambda: total[0]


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
    clock = _waited(sim)
    shallow = {index: ShallowBus(bus, clock) for index, bus in sim.buses.items()}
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
        assert daemon.loop.robot._io.bus_faults == {}
        deepest = max(bus.deepest for bus in shallow.values())
        assert 1 < deepest <= QUEUE, f"deepest {deepest:.1f} frames"
    finally:
        daemon.stop()


def test_a_stand_after_a_cut_enables_each_joint_between_two_no_torque_frames():
    """Check 2026-12-02, CRC-3: the stand after a branch cut sent a plain ENABLE, so a drive that ignores frames while in
    reset ran on the setpoint it held from before the cut, the stand hold, until the next tick."""
    sim = SimRobot(body=STAND, floating=False)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        robot = Robot(SteppingLink(daemon))
        assert robot.stand().ok
        sim.power_latched = True
        daemon.step(100)
        sim.power_latched = False
        daemon.step(5)
        for bus in sim.buses.values():
            bus.sent.clear()
        assert daemon.call("stand", {})["ok"], daemon.call("status", {})["fault"]
        for joint in STAND.joints:
            frames = list(sim.buses[joint.can_bus].sent)
            at = frames.index(rs.enable(HOST_CAN_ID, joint.can_id))
            relaxed = rs.relaxed(joint.can_id, joint.actuator.can)
            assert frames[at - 1] == relaxed and frames[at + 1] == relaxed, joint.code
    finally:
        daemon.stop()


def test_a_scan_on_a_bus_that_refuses_frames_reads_as_nothing_there():
    buses = _buses(ARM_JOINTS)
    buses[1].fail_sends = buses[2].fail_sends = True  # the stand: nothing is wired to the leg buses
    assert detect_body(buses, _no_wait) == STAND


def test_the_stand_named_in_the_config_is_not_scanned_beyond_one_frame_per_leg_bus():
    """On the stand nothing acknowledges on the leg buses, so a full scan's frames would stay queued until the interface
    refuses the next start. One GET_ID per lower-module type (leg + wheel, 2 frames) per leg bus, sent only with motor
    power on, asks whether legs or wheels are fitted (review 2026-12-01, TKC-10; TK1-CTRL-15); a refused one reads as
    nothing there."""
    buses = _buses(ARM_JOINTS)
    assert choose_body(buses, "stand", True, _no_wait) == STAND
    assert len(buses[1].sent) == len(buses[2].sent) == 2
    buses[1].fail_sends = buses[2].fail_sends = True
    assert choose_body(buses, "stand", True, _no_wait) == STAND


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
