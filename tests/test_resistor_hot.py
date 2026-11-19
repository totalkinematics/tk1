"""A hot dump resistor is its own stop, never a wiring fault (Fable R3 R3-PW-6).

Cutoff 1 sat in series with e-stop NC 1 on the bridge's GPIO 4, so a hot resistor read as a press. The damping that
followed ended regen, the resistor cooled, cutoff 2 in the hardware loop need never open, and the stop cross-check saw
"pressed" with motor power on and latched wiring_fault: a daemon restart, not the documented stop. Cutoff 1 now has its
own bridge input and flag bit; the daemon damps, switches motor power off at the board itself, and recovery is the
documented one (let it cool, power-clear, then stand)."""

from __future__ import annotations

import threading
from pathlib import Path

from lowlevel import imu
from lowlevel.robot import JointCommand
from lowlevel.safety import LIMITS, Mode, SafeRobot
from sim.world import SimRobot
from spec.robot import JOINTS
from tools import wiring

FIRMWARE = Path(__file__).resolve().parents[1] / "lowlevel" / "firmware" / "imu_bridge"
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
STILL = (0.0, 0.0, 0.0)
PERIOD = 0.004


def hold() -> dict[str, JointCommand]:
    return {j.name: JointCommand(j.default, j.kp, j.kd) for j in JOINTS}


def tick(sim: SimRobot, robot: SafeRobot, periods: int = 1) -> None:
    for _ in range(periods):
        sim.sleep_until(sim.now() + PERIOD)
        robot.read()
        robot.command(hold())


def standing() -> tuple[SimRobot, SafeRobot]:
    sim = SimRobot(floating=False)
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    return sim, robot


def test_a_hot_resistor_damps_cuts_motor_power_and_latches_no_wiring_fault() -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    tick(sim, robot)
    assert robot.supervisor.mode == Mode.DAMPING
    assert "dump resistor hot" in robot.supervisor.reason
    assert sim.power_latched, "the daemon switches motor power off at the board, as the documented stop does"
    tick(sim, robot, int(LIMITS.stop_cut_timeout / PERIOD) + 50)
    assert robot.supervisor.wiring_fault is None, "a hot resistor is not a failed hardware stop path"
    assert "dump resistor hot" in (robot.reset() or ""), "no stand while the cutoff is open"

    sim.resistor_cutoff_open = False  # cooled
    tick(sim, robot)
    refused = robot.reset() or ""
    assert "the power board latched the stop" in refused and "power-clear" in refused, refused
    sim.power_latched = False  # power-clear
    tick(sim, robot)
    robot.command(None)
    assert robot.reset() is None
    assert robot.supervisor.wiring_fault is None


def test_a_power_clear_while_still_hot_is_cut_again() -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    tick(sim, robot)
    assert sim.power_latched
    sim.power_latched = False  # power-clear before it cooled
    tick(sim, robot, int(LIMITS.resistor_cut_retry / PERIOD) + 5)
    assert sim.power_latched, "motor power stays off while the resistor is hot"


def test_the_bridge_reports_the_cutoff_on_its_own_flag() -> None:
    data = imu.encode(imu.Packet(3, False, True, UPRIGHT, STILL, resistor_hot=True))
    assert data[3] == imu.RESISTOR_HOT_FLAG | imu.RC_RUN_FLAG
    assert imu.RESISTOR_HOT_FLAG not in (imu.ESTOP_FLAG, imu.RC_RUN_FLAG)
    (parsed,) = imu.Parser().feed(data)
    assert parsed.resistor_hot and not parsed.estop
    (old,) = imu.Parser().feed(imu.encode(imu.Packet(4, False, True, UPRIGHT, STILL)))
    assert not old.resistor_hot, "bit 2 clear reads as cool"


def test_the_reader_tells_a_hot_resistor_from_a_press_and_from_silence() -> None:
    reader = imu.SerialReader.__new__(imu.SerialReader)
    reader._lock = threading.Lock()
    reader._clock = lambda: 10.0
    reader._latest = None
    assert not reader.resistor_hot(), "no data yet: the bridge is named as silent instead"
    hot = imu.Packet(1, False, True, UPRIGHT, STILL, resistor_hot=True)
    reader._latest = (9.95, hot)
    assert reader.resistor_hot() and not reader.estop()
    reader._latest = (9.5, hot)
    assert not reader.resistor_hot(), "a quiet bridge is BRIDGE_SILENT, not a hot resistor"


def test_the_sketch_reads_cutoff_1_on_its_own_pin() -> None:
    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert "const int PIN_CUTOFF = 6;" in sketch
    assert "pinMode(PIN_CUTOFF, INPUT_PULLUP);" in sketch
    (flags,) = [line for line in sketch.splitlines() if "packet[3] =" in line]
    assert "PIN_ESTOP" in flags and "PIN_CUTOFF" in flags and "0x04" in flags


class _Link:
    def __init__(self, reply: dict) -> None:
        self.reply = reply

    def call(self, method: str, **params) -> dict:
        return self.reply


class _HotReader:
    def estop(self) -> bool:
        return False

    def resistor_hot(self) -> bool:
        return True


def test_power_clear_is_held_while_the_resistor_is_hot() -> None:
    """With cutoff 1 off the e-stop flag, power-clear must read its own flag, through the daemon or the bridge."""
    from sysid import bench

    assert not bench.daemon_released(_Link({"emergency_stop": False, "resistor_hot": True}))()
    assert bench.daemon_released(_Link({"emergency_stop": False, "resistor_hot": False}))()
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    assert not bench.bridge_released(_HotReader(), lambda: clock[0], sleep)


def test_the_diagram_gives_cutoff_1_its_own_bridge_input() -> None:
    svg = wiring.OUT.read_text()
    assert "NC 1 + cutoff 1" not in svg
    assert "NC 1: GPIO 4 to GND" in svg
    assert "cutoff 1: GPIO 6 to GND" in svg
