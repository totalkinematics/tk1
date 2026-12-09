"""A hot dump resistor is its own stop, never a wiring fault (Fable R3 R3-PW-6).

Cutoff 1 sat in series with e-stop NC 1 on the bridge's GPIO 4, so a hot resistor read as a press. The damping that
followed ended regen, the resistor cooled, cutoff 2 in the hardware loop need never open, and the stop cross-check saw
"pressed" with motor power on and latched wiring_fault: a daemon restart, not the documented stop. Cutoff 1 now has its
own bridge input and flag bit; the daemon damps, switches motor power off at the board itself, and recovery is the
documented one (let it cool, power-clear, then stand).

Fable R4 R4-PW-2: that cut went out in the control period of the first open sample, so arms held level fell at
2.96 m/s, and one sample of noise did the same. The reader now needs ten open packets in a row, and the cut waits
2 s of damping (0.55 m/s)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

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


CUT_AFTER = round(LIMITS.resistor_cut_after / PERIOD)
"""Control periods of damping before the cut."""


def test_a_hot_resistor_damps_at_once_cuts_motor_power_2_s_later_and_latches_no_wiring_fault() -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    began = sim.now()
    tick(sim, robot)
    assert robot.supervisor.mode == Mode.DAMPING
    assert "dump resistor hot" in robot.supervisor.reason
    assert not sim.power_latched, "damping first: unpowered actuators are limp and the arms would drop"
    tick(sim, robot, CUT_AFTER - 5)
    assert not sim.power_latched, "still damping just short of resistor_cut_after"
    tick(sim, robot, 6)
    assert sim.power_latched, "then the daemon switches motor power off at the board, as the documented stop does"
    assert sim.now() - began == pytest.approx(LIMITS.resistor_cut_after, abs=3 * PERIOD)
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


def test_a_single_open_reading_of_cutoff_1_cuts_nothing() -> None:
    """One reading that passed the reader's count, or 60 ms of them: the robot damps, motor power stays on, and
    `stand` goes on with no power-clear."""
    for periods in (1, 15):
        sim, robot = standing()
        sim.resistor_cutoff_open = True
        tick(sim, robot, periods)
        assert robot.supervisor.mode == Mode.DAMPING
        sim.resistor_cutoff_open = False
        tick(sim, robot, CUT_AFTER + 250)
        assert not sim.power_latched, f"{periods} open period(s) switched motor power off"
        assert robot.reset() is None, "nothing to clear: stand goes on"


def test_an_opening_that_closes_and_opens_again_waits_the_full_time_again() -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    tick(sim, robot, CUT_AFTER - 25)
    sim.resistor_cutoff_open = False
    tick(sim, robot)
    sim.resistor_cutoff_open = True
    tick(sim, robot, CUT_AFTER - 25)
    assert not sim.power_latched
    tick(sim, robot, 30)
    assert sim.power_latched


def _reader_after(monkeypatch, flags: str) -> imu.SerialReader:
    """A reader that has parsed one packet per character of `flags`: 'h' with cutoff 1 open, 'c' closed."""
    from tests.test_imu_timing import Scripted

    serial = pytest.importorskip("serial")
    script = [
        (50.0 + 0.005 * index, imu.encode(imu.Packet(index, False, True, UPRIGHT, STILL, resistor_hot=flag == "h")))
        for index, flag in enumerate(flags)
    ]
    monkeypatch.setattr(Scripted, "script", script)
    monkeypatch.setattr(Scripted, "now", [0.0])
    monkeypatch.setattr(serial, "Serial", Scripted)
    reader = imu.SerialReader("/dev/tk1-imu-fake", lambda: Scripted.now[0])
    deadline = time.monotonic() + 2.0
    while reader._serial.left and time.monotonic() < deadline:
        time.sleep(0.001)
    time.sleep(0.02)
    reader.close()
    return reader


def test_the_reader_needs_ten_open_packets_in_a_row(monkeypatch) -> None:
    count = LIMITS.resistor_hot_packets
    assert count == 10
    # a closed packet first: before one, a fresh reader reads an open packet as hot (Neon review 2026-12-02, C6)
    assert not _reader_after(monkeypatch, "c" + "h").resistor_hot(), "one open sample is not a hot resistor"
    assert not _reader_after(monkeypatch, "c" + "h" * (count - 1)).resistor_hot()
    assert _reader_after(monkeypatch, "c" + "h" * count).resistor_hot()
    assert not _reader_after(monkeypatch, "c" + "h" * (count - 1) + "c" + "h" * (count - 1)).resistor_hot(), (
        "a closed packet starts the count again"
    )
    assert not _reader_after(monkeypatch, "h" * count + "c").resistor_hot(), "closed again reads cool at once"


def test_a_power_clear_while_still_hot_is_cut_again() -> None:
    sim, robot = standing()
    sim.resistor_cutoff_open = True
    tick(sim, robot, CUT_AFTER + 1)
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
    reader._cool_seen = True
    assert not reader.resistor_hot(), "no data yet: the bridge is named as silent instead"
    hot = imu.Packet(1, False, True, UPRIGHT, STILL, resistor_hot=True)
    reader._hot_run = LIMITS.resistor_hot_packets
    reader._latest = (9.95, hot)
    assert reader.resistor_hot() and not reader.estop()
    reader._latest = (9.5, hot)
    assert not reader.resistor_hot(), "a quiet bridge is BRIDGE_SILENT, not a hot resistor"


def test_the_sketch_reads_cutoff_1_on_its_own_pin(tmp_path: Path) -> None:
    """Compile imu_bridge.ino on the host and verify PIN_CUTOFF (GPIO 6) debounces into flag bit 2 (0x04)
    independently of PIN_ESTOP (GPIO 4, bit 0 / 0x01) (OPUS-R2-2)."""
    import shutil
    import subprocess

    sketch = (FIRMWARE / "imu_bridge.ino").read_text()
    assert "const int PIN_CUTOFF = 6;" in sketch
    assert "pinMode(PIN_CUTOFF, INPUT_PULLUP);" in sketch
    assert "(void)pressed;" not in sketch and "(void)hot;" not in sketch

    cxx = next((shutil.which(name) for name in ("c++", "clang++", "g++") if shutil.which(name)), None)
    if cxx is None:
        pytest.skip("no C++ compiler on this machine")
    tests_dir = Path(__file__).resolve().parent
    body = "\n".join(
        line if not line.startswith("#include <") else f"// {line}" for line in sketch.splitlines()
    )
    harness = (
        '#include <cstdio>\n#include <cstdlib>\n#include "imu_bridge_stub.h"\n#line 1 "imu_bridge.ino"\n'
        + body
        + r"""
static void step_pkt(uint32_t t_us) {
  stub::now_us = t_us;
  stub::queued_events.push_back({SH2_GYROSCOPE_CALIBRATED, 0.0f, 0.0f, 0.0f, 0.0f});
  stub::queued_events.push_back({SH2_GAME_ROTATION_VECTOR, 1.0f, 0.0f, 0.0f, 0.0f});
  loop();
}
int main() {
  if (PIN_CUTOFF != 6 || PIN_ESTOP != 4) return 2;
  stub::reset_all();
  stub::pins[PIN_ESTOP] = LOW;
  stub::pins[PIN_CUTOFF] = LOW;
  setup();
  step_pkt(0); step_pkt(5000); step_pkt(10000);
  if (stub::written_packets.size() != 1 || (stub::written_packets.back()[3] & 0x05) != 0x00) return 3;
  // Cutoff opens (HIGH): debounced for 2 samples, sets bit 2 (0x04) on 3rd while estop bit 0 stays clear
  stub::pins[PIN_CUTOFF] = HIGH;
  step_pkt(15000);
  if ((stub::written_packets.back()[3] & 0x05) != 0x00) return 4;
  step_pkt(20000);
  if ((stub::written_packets.back()[3] & 0x05) != 0x00) return 5;
  step_pkt(25000);
  if ((stub::written_packets.back()[3] & 0x05) != 0x04) return 6;
  // Cutoff closes (LOW): clears on 3rd sample
  stub::pins[PIN_CUTOFF] = LOW;
  step_pkt(30000); step_pkt(35000); step_pkt(40000);
  if ((stub::written_packets.back()[3] & 0x05) != 0x00) return 7;
  // E-stop opens (HIGH): sets bit 0 (0x01) on 3rd sample while cutoff bit 2 stays clear
  stub::pins[PIN_ESTOP] = HIGH;
  step_pkt(45000); step_pkt(50000); step_pkt(55000);
  if ((stub::written_packets.back()[3] & 0x05) != 0x01) return 8;
  return 0;
}
"""
    )
    src = tmp_path / "cutoff_harness.cpp"
    exe = tmp_path / "cutoff_harness"
    src.write_text(harness)
    built = subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(FIRMWARE), "-I", str(tests_dir), str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0, f"cutoff harness exited {ran.returncode}: {ran.stderr}"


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
    from lowlevel import powerboard
    from sysid import bench

    with pytest.raises(powerboard.ResistorHot):
        bench.daemon_released(_Link({"emergency_stop": False, "resistor_hot": True}))()
    assert bench.daemon_released(_Link({"emergency_stop": False, "resistor_hot": False}))()
    assert not bench.daemon_released(_Link({"emergency_stop": True, "resistor_hot": True}))(), "a press is a press"
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    with pytest.raises(powerboard.ResistorHot):
        bench.bridge_released(_HotReader(), lambda: clock[0], sleep)


def test_the_refusal_names_the_stop_that_holds_power_off(monkeypatch) -> None:
    """R4-PW-9: with GPIO 6 open, as the bench leaves it before C3b, power-clear said to release an e-stop and
    switch on a transmitter that were both released and on."""
    from lowlevel import powerboard
    from sysid import bench

    sent: list = []

    class Bus:
        def send(self, frame) -> None:
            sent.append(frame)

        def receive(self) -> list:
            return []

    def hot() -> bool:
        raise powerboard.ResistorHot

    with pytest.raises(powerboard.StopActive) as stop:
        powerboard.clear_faults(Bus(), lambda: 0.0, lambda s: None, stops_released=hot)
    assert sent == [], "nothing goes out"
    text = bench.refusal(stop.value)
    assert "cutoff 1 reads open" in text and "GPIO 6 is open or not fitted yet" in text
    assert "Release the e-stop" not in text and "the e-stop is released and the transmitter is at run" in text
    generic = bench.refusal(powerboard.StopActive(powerboard.STOP_ACTIVE))
    assert "the e-stop is pressed" in generic and "Release the e-stop, switch the transmitter on" in generic
    # power-vmbus and power-restart go through the same check and the same words
    monkeypatch.setattr(bench, "stop_check", lambda imu, no_bridge: (hot, lambda: None))
    with pytest.raises(SystemExit, match="cutoff 1 reads open"):
        bench.switch_on(Bus(), "/dev/none", False, restart=True)
    monkeypatch.setattr(bench, "stop_check", lambda imu, no_bridge: (lambda: False, lambda: None))
    with pytest.raises(SystemExit, match="Release the e-stop"):
        bench.switch_on(Bus(), "/dev/none", False)
    assert sent == [], "nothing goes out"


def test_the_diagram_gives_cutoff_1_its_own_bridge_input() -> None:
    svg = wiring.OUT.read_text()
    assert "NC 1 + cutoff 1" not in svg
    assert "NC 1: GPIO 4 to GND" in svg
    assert "cutoff 1: GPIO 6 to GND" in svg
