"""Neon review 2026-12-02, the tk1 minors in the control stack's own files.

Each test failed before its fix: the stop reason grew by a sentence at every failed cut retry; the supervisor let
kd times the commanded speed past a joint's torque limit, and read an arm resting at its range's end, below a target
past that end, as blocked; a stop and a bus fault sent 12 frames at once into a healthy bus's 10-frame queue; an
overload hid the velocity target instead of dropping it; the wheels ramped one period per call, however long passed;
a CAN timeout under one tick wrote 0, which switches the actuator's watchdog off; the actuator lock file a root daemon
made could not be opened by a bench command; robot.yaml took a servo direction of 0, YAML booleans as IMU trim, and
one CAN bus named alone as the whole map; the units killed a stop that was still saving its log; ModemManager's port
flag was missing; and the timing check timed a lost reply as free, leaked a socket and passed a run of no time."""

from __future__ import annotations

import math
import os
import stat
import types
from pathlib import Path

import pytest

from lowlevel import bus as bus_module
from lowlevel import daemon as daemon_module
from lowlevel import log as log_module
from lowlevel import robstride as rs
from lowlevel.client import SteppingLink
from lowlevel.control import Wheels
from lowlevel.daemon import Daemon
from lowlevel.real import ConfigError, RealConfig
from lowlevel.robot import JointCommand, JointState
from lowlevel.safety import LIMITS, Supervisor
from sim.world import SimRobot
from skills.robot import Robot
from spec.robot import ARM_JOINTS, CONTROL_RATE_HZ, LEGS, STAND, WHEELS
from tests.test_r3_start import QUEUE, ShallowBus, _waited
from tools import timing_check

REPO = Path(__file__).resolve().parent.parent


def test_a_cut_that_keeps_failing_adds_one_sentence_to_the_reason() -> None:
    sim = SimRobot(body=STAND)

    def refused() -> None:
        raise OSError("no reply from the power board")

    sim.cut_motor_power = refused
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        sim.resistor_cutoff_open = True
        daemon.step(round((LIMITS.resistor_cut_after + 6 * LIMITS.resistor_cut_retry) * CONTROL_RATE_HZ))
        reason = daemon.loop.robot.supervisor.reason
    finally:
        daemon.stop()
    assert reason.count("did not take the cut") == 1, reason


def _state(position: float = 0.0, velocity: float = 0.0) -> JointState:
    return JointState(position, velocity, 0.0, 30.0, True, (), 0.0)


def test_kd_times_the_commanded_speed_stays_inside_the_torque_limit() -> None:
    wheel = next(j for j in WHEELS.joints if j.name == "left_wheel")
    supervisor = Supervisor(joints=WHEELS.joints)
    sent = supervisor._clamp(wheel, JointCommand(0.0, 0.0, wheel.kd, velocity=1000.0), _state())
    assert sent.kd * sent.velocity <= wheel.torque_limit + 1e-9, sent
    legs = next(j for j in LEGS.joints if j.name == "left_hip_pitch")
    still = Supervisor(joints=LEGS.joints)._clamp(legs, JointCommand(0.3, legs.kp, legs.kd), _state(0.25, 4.0))
    assert still.velocity == 0.0, "a command with no speed in it is unchanged"


def test_an_arm_resting_at_the_end_of_its_range_is_not_blocked() -> None:
    joint = ARM_JOINTS[0]
    supervisor = Supervisor()
    end = joint.upper - LIMITS.position_margin
    commands = {joint.name: JointCommand(joint.upper + 1.0, joint.kp, joint.kd)}
    states = {joint.name: _state(end)}
    for step in range(round((LIMITS.arm_stall_seconds + 1.0) * CONTROL_RATE_HZ)):
        assert supervisor._arm_blocked(step / CONTROL_RATE_HZ, commands, states) is None


class Counting(ShallowBus):
    """ShallowBus that counts what it refuses instead of only raising."""

    refused = 0

    def send(self, frame) -> None:
        try:
            super().send(frame)
        except Exception:
            self.refused += 1
            raise


def _legs_on_shallow_buses() -> tuple[SimRobot, Daemon, dict[int, Counting]]:
    sim = SimRobot(body=LEGS, floating=False)
    waited = _waited(sim)
    shallow = {index: Counting(bus, lambda: sim.now() + waited()) for index, bus in sim.buses.items()}
    sim.buses = shallow
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    return sim, daemon, shallow


@pytest.mark.slow
def test_a_stop_never_outruns_a_ten_frame_queue() -> None:
    sim, daemon, shallow = _legs_on_shallow_buses()
    assert Robot(SteppingLink(daemon)).stand().ok
    daemon.stop()
    assert {i: b.refused for i, b in shallow.items()} == dict.fromkeys(shallow, 0), "frames refused at the stop"
    assert all(bus.deepest <= QUEUE for bus in shallow.values())


@pytest.mark.slow
def test_a_bus_fault_while_running_damps_the_healthy_buses_without_overfilling_them() -> None:
    sim, daemon, shallow = _legs_on_shallow_buses()
    try:
        assert Robot(SteppingLink(daemon)).stand().ok
        dead = shallow[1]
        dead.inner.fail_sends = True
        daemon.step(1)
        assert "CAN bus 1" in daemon.loop.robot.supervisor.reason
        healthy = {i: b.refused for i, b in shallow.items() if b is not dead}
        assert healthy == dict.fromkeys(healthy, 0), "the damping frames found a healthy bus's queue full"
    finally:
        dead.inner.fail_sends = False
        daemon.stop()


def test_an_overload_drops_the_velocity_target() -> None:
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        loop = daemon.loop
        loop.targets.velocity = (0.2, 0.0, 0.0)
        loop.robot.supervisor.loop_overloaded = True
        assert loop._walk_velocity() == (0.0, 0.0, 0.0)
        loop.robot.supervisor.loop_overloaded = False
        assert loop.targets.velocity == (0.0, 0.0, 0.0), "walked on again on the old command once the overload cleared"
    finally:
        daemon.stop()


def test_the_wheels_ramp_on_the_time_that_passed() -> None:
    wheels, robot = Wheels(), types.SimpleNamespace(states={})
    wheels.begin_walking()
    wheels.walk((0.5, 0.0, 0.0), robot, 10.0)
    wheels.walk((0.5, 0.0, 0.0), robot, 10.1)  # 25 periods missed
    first = Wheels.ACCELERATION / CONTROL_RATE_HZ
    assert wheels._forward == pytest.approx(first + Wheels.ACCELERATION * 0.1)


def test_a_can_timeout_under_one_tick_is_one_tick_and_never_zero() -> None:
    assert rs.can_timeout_ticks(0.00002) == 1
    assert rs.can_timeout_ticks(0.0) == 0, "the watchdog off, as a simulated actuator in reset reports it"
    for seconds in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            rs.can_timeout_ticks(seconds)
    assert rs.can_timeout_ticks(1.0) == 20000


def test_the_actuator_lock_is_left_open_to_every_user(tmp_path) -> None:
    path = tmp_path / "tk1-actuators.lock"
    old = os.umask(0o022)  # systemd's, for the daemon
    try:
        fd = bus_module.claim_actuators(path)
    finally:
        os.umask(old)
    bus_module.release_actuators(fd)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666
    path.chmod(0o444)  # as the root daemon left it before: not writable by the bench user
    fd = bus_module.claim_actuators(path)
    try:
        with pytest.raises(bus_module.ActuatorsBusy):
            bus_module.claim_actuators(path)
    finally:
        bus_module.release_actuators(fd)


@pytest.mark.parametrize(
    "text",
    [
        "imu_trim: [true, false]\n",
        "servos:\n  neck_pan:\n    direction: 0\n",
        "servos:\n  neck_pan:\n    direction: 2.0\n",
        "servos:\n  neck_pan:\n    zero_counts: 5000\n",
        "can_channels:\n  7: can9\n",
        "imu_mount: [1, 0, 0]\n",
        "imu_mount: [2, 0, 0, 0]\n",
    ],
)
def test_robot_yaml_refuses_a_setting_it_cannot_mean(tmp_path, text: str) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        RealConfig.load(path)


def test_one_can_bus_named_alone_keeps_the_others(tmp_path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text("can_channels:\n  1: can9\n")
    channels = RealConfig.load(path).can_channels
    assert channels == {**RealConfig().can_channels, 1: "can9"}


def test_the_units_wait_out_the_longest_stop() -> None:
    longest = (
        3.0 * daemon_module.STAND_DOWN_SECONDS + 2.0 + log_module.CLOSE_TIMEOUT + log_module.JOIN_TIMEOUT
    )
    for unit in ("tk1-daemon", "tk1-timing", "tk1-daemon-harness"):
        lines = (REPO / "config" / f"{unit}.service").read_text().splitlines()
        timeout = next(float(line.split("=")[1]) for line in lines if line.startswith("TimeoutStopSec="))
        assert timeout > longest, (unit, timeout, longest)


def test_modemmanager_is_told_to_leave_both_ports_alone() -> None:
    rules = [line for line in (REPO / "config" / "99-tk1.rules").read_text().splitlines() if line and line[0] != "#"]
    ttys = [line for line in rules if 'SUBSYSTEM=="tty"' in line]
    assert len(ttys) == 2 and all('ENV{ID_MM_PORT_IGNORE}="1"' in line for line in ttys)
    usb = [line for line in rules if 'SUBSYSTEM=="usb"' in line]
    assert len(usb) == 2 and all('ENV{ID_MM_DEVICE_IGNORE}="1"' in line for line in usb)


class Socket:
    def __init__(self, keep: bool = True) -> None:
        self.inbox: list = []
        self.keep, self.closed = keep, False
        self.peer: Socket | None = None

    def send(self, frame) -> None:
        if self.keep and self.peer is not None:
            self.peer.inbox.append(frame)

    def receive(self) -> list:
        frames, self.inbox = self.inbox, []
        return frames

    def close(self) -> None:
        self.closed = True


def test_the_can_cost_is_not_measured_when_frames_go_missing() -> None:
    opened: list[Socket] = []

    def lossy(channel: str) -> Socket:
        socket = Socket(keep=not opened)  # the actuators' side never answers
        if opened:
            socket.peer, opened[0].peer = opened[0], socket
        opened.append(socket)
        return socket

    line, p99 = timing_check.vcan_cost(open_bus=lossy, platform="linux", ticks=5)
    assert p99 is None and "not measured" in line, line


def test_the_can_cost_closes_the_first_socket_when_the_second_fails() -> None:
    opened: list[Socket] = []

    def second_fails(channel: str) -> Socket:
        if opened:
            raise OSError(105, "No buffer space available")
        opened.append(Socket())
        return opened[0]

    line, p99 = timing_check.vcan_cost(open_bus=second_fails, platform="linux", ticks=5)
    assert p99 is None and opened[0].closed


def test_a_timing_run_of_no_time_measures_nothing() -> None:
    class Link:
        def call(self, method, **params):
            raise AssertionError("nothing is asked of the daemon")

    assert isinstance(timing_check.measure(Link(), 0.0), str)


def test_an_enable_whose_closing_frame_is_refused_is_not_left_on_an_old_setpoint() -> None:
    from lowlevel.bus import BusError

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    io, joint = daemon.loop.robot._io, STAND.joints[0]

    class RefusesOnce:
        """Takes ENABLE, then refuses the next frame once, as a queue that filled up between them."""

        def __init__(self) -> None:
            self.sent: list = []
            self.enabled = self.refused = False

        def send(self, frame) -> None:
            if self.enabled and not self.refused:
                self.refused = True
                raise BusError("No buffer space available")
            self.enabled = self.enabled or rs.split_identifier(frame.can_id)[0] == rs.Type.ENABLE
            self.sent.append(frame)

    bus = RefusesOnce()
    try:
        with pytest.raises(BusError):
            io._enable(bus, joint)
    finally:
        sim.close()
    relaxed = rs.relaxed(joint.can_id, joint.actuator.can)
    assert bus.sent[-1] == relaxed, "enabled, and nothing took the old setpoint away"


def test_an_enable_refused_twice_after_it_ends_in_a_stop() -> None:
    """Neon re-check 2026-12-02, tk1-control-1 F3: the STOP after a refused retry went out with no pause, into the queue
    that had just refused twice, and no test reached it."""
    from lowlevel.bus import BusError

    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    io, joint = daemon.loop.robot._io, STAND.joints[0]
    paces: list = []
    sim_pace = sim.pace
    sim.pace = lambda until: (paces.append(until), sim_pace(until))[1]

    class RefusesTwice:
        def __init__(self) -> None:
            self.sent: list = []
            self.enabled = False
            self.refusals = 0

        def send(self, frame) -> None:
            if self.enabled and self.refusals < 2:
                self.refusals += 1
                raise BusError("No buffer space available")
            self.enabled = self.enabled or rs.split_identifier(frame.can_id)[0] == rs.Type.ENABLE
            self.sent.append(frame)

    bus = RefusesTwice()
    try:
        with pytest.raises(BusError):
            io._enable(bus, joint)
    finally:
        sim.close()
    assert rs.split_identifier(bus.sent[-1].can_id)[0] == rs.Type.STOP
    assert len(paces) == 2, "a pause before the retry and before the STOP"
