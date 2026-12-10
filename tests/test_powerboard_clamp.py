"""C1's discriminating clamp test and the board's restart byte (Fable R2 BP2-05, PWR-01)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from lowlevel import powerboard as pb
from lowlevel.hardware import BatteryReading, MotorPowerReading
from lowlevel.safety import LIMITS, Mode, SafeRobot


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class Board:
    """A power board on a bus: answers status queries and parameter reads, keeps every frame sent to it."""

    def __init__(self, input_volts: float, stores_writes: bool = True, clock: Clock | None = None) -> None:
        self.input_volts, self.stores_writes, self._clock = input_volts, stores_writes, clock
        self.sent: list[pb.Frame] = []
        self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 20.0}
        self.pending: list[pb.Frame] = []
        self._off_window: tuple[float, float] | None = None
        self._on_power_return: object = None

    def schedule_key_pull(self, clock: Clock, duration: float = 5.5, on_return=None) -> None:
        """Model pulling the XT90-S key for `duration` seconds while `--wait-cycle` watches CAN."""
        self._clock = clock
        self._off_window = (clock.time + 0.3, clock.time + 0.3 + duration)
        self._on_power_return = on_return

    def _is_off(self) -> bool:
        if self._off_window is None or self._clock is None:
            return False
        start, end = self._off_window
        if start <= self._clock.time < end:
            return True
        if self._clock.time >= end:
            self._off_window = None
            cb, self._on_power_return = self._on_power_return, None
            if callable(cb):
                cb()
        return False

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)
        if self._is_off():
            return
        kind = frame.can_id >> 24
        if kind == pb.Type.QUERY:
            status = pb.Status(self.input_volts, self.input_volts, 0.2, 30.0, True, ())
            self.pending.append(pb.status_frame(status))
        elif kind == pb.Type.WRITE_PARAM and self.stores_writes:
            index = struct.unpack_from("<H", frame.data)[0]
            self.params[index] = struct.unpack_from("<f", frame.data, 4)[0]
        elif kind == pb.Type.READ_PARAM:
            index = struct.unpack_from("<H", frame.data)[0]
            self.pending.append(pb.param_reply_frame(pb.Param(index), self.params[index]))

    def receive(self) -> list[pb.Frame]:
        if self._is_off():
            self.pending.clear()
            return []
        frames, self.pending = self.pending, []
        return frames

    def writes(self) -> list[pb.Frame]:
        return [f for f in self.sent if f.can_id >> 24 == pb.Type.WRITE_PARAM]


def test_the_clamp_test_writes_its_value_and_reads_it_back():
    board, clock = Board(input_volts=48.0), Clock()
    result = pb.clamp_test(board, clock.now, clock.sleep)
    assert result.written == pb.CLAMP_TEST_FULL_CHARGE
    assert result.read_back == pytest.approx(pb.CLAMP_TEST_FULL_CHARGE)
    assert result.took


def test_a_write_the_board_ignored_shows_in_the_read_back():
    board, clock = Board(input_volts=48.0, stores_writes=False), Clock()
    result = pb.clamp_test(board, clock.now, clock.sleep)
    assert result.read_back == pytest.approx(50.4)
    assert not result.took, "the old value came back: the write did not take, or takes only after a power cycle"


def test_the_clamp_test_refuses_with_a_pack_fitted_and_writes_nothing():
    """At 45 V the dump would start at 51 V, inside a full pack's regen range: a bench-only test."""
    board, clock = Board(input_volts=50.2), Clock()
    with pytest.raises(pb.PowerSetupRefused, match="bench"):
        pb.clamp_test(board, clock.now, clock.sleep)
    assert board.writes() == []


def test_the_clamp_test_refuses_without_a_status_and_writes_nothing():
    class Silent(Board):
        def send(self, frame: pb.Frame) -> None:
            self.sent.append(frame)

    board, clock = Silent(input_volts=48.0), Clock()
    with pytest.raises(pb.PowerSetupRefused):
        pb.clamp_test(board, clock.now, clock.sleep)
    assert board.writes() == []


def test_no_read_reply_reads_as_unknown():
    class Mute(Board):
        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 != pb.Type.READ_PARAM:
                super().send(frame)

    board, clock = Mute(input_volts=48.0), Clock()
    assert pb.read_discharge_voltage(board, clock.now, clock.sleep) is None


def test_the_restart_byte_is_the_control_frames_fourth():
    assert pb.control(motor_power=True, restart=True).data[3] == pb.ON
    assert pb.control(motor_power=True).data[3] == pb.OFF


# Fable R3 R3-SW-11, R3-PW-10: the clamp is read before it is written, so a changed setting is reported


def test_configure_reads_the_clamp_before_it_writes_and_reports_a_change():
    board, clock = Board(input_volts=48.0), Clock()  # holds the pack setting, 50.4 V, from the last pack session
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    kinds = [(f.can_id >> 24, struct.unpack_from("<H", f.data)[0]) for f in board.sent]
    read = kinds.index((pb.Type.READ_PARAM, pb.Param.DISCHARGE_VOLTAGE))
    assert read < kinds.index((pb.Type.WRITE_PARAM, pb.Param.DISCHARGE_VOLTAGE))
    assert setup.stored == pytest.approx(50.4) and setup.full_charge == pytest.approx(48.0)
    assert "pull the XT90-S key for 5 s" in setup.key_cycle_owed


def test_an_unchanged_clamp_or_an_unanswered_read_owes_no_key_cycle():
    board, clock = Board(input_volts=50.2), Clock()
    assert pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=20.0).key_cycle_owed is None

    class Mute(Board):
        def send(self, frame: pb.Frame) -> None:
            if frame.can_id >> 24 != pb.Type.READ_PARAM:
                super().send(frame)

    board = Mute(input_volts=48.0)
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    assert setup.stored is None and setup.key_cycle_owed is None, "no reply is unknown, not changed"


def test_configure_reads_the_overcurrent_trip_before_it_writes_and_reports_a_change():
    """R4-PW-6: read back at start, as the clamp is. A factory board holds 80 A."""
    board, clock = Board(input_volts=50.2), Clock()
    board.params[pb.Param.OVERCURRENT] = 80.0
    setup = pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=40.0)
    kinds = [(f.can_id >> 24, struct.unpack_from("<H", f.data)[0]) for f in board.sent]
    assert kinds.index((pb.Type.READ_PARAM, pb.Param.OVERCURRENT)) < kinds.index((pb.Type.WRITE_PARAM, pb.Param.OVERCURRENT))
    assert setup.overcurrent_stored == pytest.approx(80.0) and setup.overcurrent == 40.0
    assert board.params[pb.Param.OVERCURRENT] == pytest.approx(40.0)
    assert "branch overcurrent trip was 80 A and 40 A was written" in setup.key_cycle_owed
    assert "pull the XT90-S key for 5 s" in setup.key_cycle_owed
    again = pb.configure(board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=40.0)
    assert again.overcurrent_stored == pytest.approx(40.0) and again.key_cycle_owed is None


def test_c1s_overcurrent_test_writes_the_lowest_trip_and_reads_it_back():
    board, clock = Board(input_volts=48.0), Clock()
    board.params[pb.Param.OVERCURRENT] = 80.0
    result = pb.overcurrent_test(board, clock.now, clock.sleep)
    assert result.written == pb.OVERCURRENT_TEST == 10.0 and result.took
    ignored = Board(input_volts=48.0, stores_writes=False)
    ignored.params[pb.Param.OVERCURRENT] = 80.0
    result = pb.overcurrent_test(ignored, clock.now, clock.sleep)
    assert result.read_back == pytest.approx(80.0) and not result.took


def test_the_monitor_reports_a_clamp_a_restarted_board_lost():
    board, clock = Board(input_volts=48.0), Clock()
    monitor = pb.Monitor(board, pb.PowerSource.BENCH, clock.now, silence=3.0, overcurrent=20.0)
    assert monitor.key_cycle_owed is None
    clock.time = 5.0  # silent since start: the board restarted and holds its default again
    board.send(pb.query_status())
    monitor.poll()  # immediate baseline writes 0x8001/0x6004/auto_report; 0x8003 awaits 0.8 s continuous <=49 V
    assert monitor.restarts == 0 and board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] != pytest.approx(48.0)
    for step_t in (5.2, 5.4, 5.6, 5.8):
        clock.time = step_t
        board.send(pb.query_status())
        monitor.poll()
    assert monitor.restarts == 1
    clock.time = 5.804
    monitor.poll()  # the reply to the 0x8003 pre-write read
    assert "pull the XT90-S key for 5 s" in monitor.key_cycle_owed
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)


def test_power_read_clamp_only_reads():
    from sysid import bench

    args = bench.build_parser().parse_args(["power-read-clamp", "--channel", "can4"])
    assert args.action == "power-read-clamp"
    assert "power-read-clamp" not in bench.CLAIMS, "it writes nothing, so it runs beside the daemon"


def test_disabling_clamp_key_cycle_keeps_trip_cycle_owed_in_setup_and_monitor(tmp_path, monkeypatch):
    """R5 OPUS-1: C1 outcomes (a)/(b) prove 0x8003 acts at once, not 0x8001; deleting only the clamp
    half (CLAMP_NEEDS_KEY_CYCLE = False) must keep trip_cycle_owed active in both Setup and Monitor."""
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
    board, clock = Board(input_volts=48.0), Clock()
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    board.params[pb.Param.OVERCURRENT] = 80.0
    setup = pb.configure(board, pb.PowerSource.BENCH, clock.now, clock.sleep, overcurrent=20.0)
    assert setup.clamp_cycle_owed is None
    assert setup.trip_cycle_owed is not None and "80 A and 20 A was written" in setup.trip_cycle_owed
    assert setup.key_cycle_owed == setup.trip_cycle_owed

    # Monitor restart re-setup: clamp changed (50.4 -> 48.0) is silenced, trip changed (80 -> 20) still warns
    board2, clock2 = Board(input_volts=48.0), Clock()
    board2.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    board2.params[pb.Param.OVERCURRENT] = 80.0
    monitor = pb.Monitor(
        board2, pb.PowerSource.BENCH, clock2.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "m2"
    )
    assert monitor.key_cycle_owed is None
    clock2.time = 5.0
    board2.send(pb.query_status())
    monitor.poll()
    clock2.time = 5.004
    monitor.poll()
    assert monitor.key_cycle_owed is not None
    assert "branch overcurrent trip was 80 A and 20 A was written" in monitor.key_cycle_owed
    assert "full-charge setting" not in monitor.key_cycle_owed

    # Docstring accuracy checks (R5 OPUS-1 & OPUS-8)
    assert "retention" in (pb.overcurrent_test.__doc__ or "").lower()
    pb_src = (pb.__file__ and open(pb.__file__).read()) or ""
    assert "54.2 V" not in pb_src and "54.0 V" in pb_src


def test_all_c1_outcomes_and_0x8001_retention_states_avoid_boot_loops(monkeypatch):
    """R6 NEON-1 / CARBON-R5-1 & CARBON-R5-2: across C1 outcomes (a)..(c) and both 0x8001 retention
    states (persistent 10 A vs volatile 80 A proven immediate), every recommended flag pair clears
    key_cycle_owed in at most one key cycle with zero boot loop — including stand (20 A) <-> legs/wheels (40 A)
    swaps — whereas keeping TRIP_NEEDS_KEY_CYCLE=True on a volatile 0x8001 board loops forever."""
    from pathlib import Path

    class CyclingBoard(Board):
        def __init__(
            self,
            input_volts: float,
            *,
            clamp_persists: bool,
            trip_persists: bool,
            clamp_init: float = 58.0,
            trip_init: float = 80.0,
        ) -> None:
            super().__init__(input_volts)
            self.clamp_persists = clamp_persists
            self.trip_persists = trip_persists
            self.params[pb.Param.DISCHARGE_VOLTAGE] = clamp_init
            self.params[pb.Param.OVERCURRENT] = trip_init

        def power_cycle(self) -> None:
            if not self.clamp_persists:
                self.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
            if not self.trip_persists:
                self.params[pb.Param.OVERCURRENT] = 80.0

    # First prove why volatile 0x8001 MUST NOT keep TRIP_NEEDS_KEY_CYCLE=True (reproduces the R5 loop bug)
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", True)
    loop_board, clock = CyclingBoard(50.2, clamp_persists=False, trip_persists=False), Clock()
    for _ in range(3):
        s = pb.configure(loop_board, pb.PowerSource.PACK, clock.now, clock.sleep, overcurrent=20.0)
        assert s.clamp_cycle_owed is None
        assert s.trip_cycle_owed is not None and "80 A and 20 A was written" in s.trip_cycle_owed
        loop_board.power_cycle()

    # Now verify every valid C1 outcome + 0x8001 retention combination clears cleanly with NO boot loop
    cases = [
        # (label, clamp_persists, trip_persists, clamp_flag, trip_flag, expect_trip_warn_on_change)
        ("a+persistent", True, True, False, True, True),
        ("a+volatile_proven_immediate", True, False, False, False, False),
        ("b+persistent", False, True, False, True, True),
        ("b+volatile_proven_immediate", False, False, False, False, False),
        ("c+persistent", True, True, True, True, True),
        ("c+volatile_proven_immediate", True, False, True, False, False),
    ]
    for label, clamp_p, trip_p, clamp_flag, trip_flag, expect_trip_warn in cases:
        monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
        monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", trip_flag)
        b, clk = CyclingBoard(48.0, clamp_persists=clamp_p, trip_persists=trip_p), Clock()

        # Boot 1: bench + stand (20 A) from factory defaults (58 V, 80 A)
        s1 = pb.configure(b, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0)
        assert (s1.clamp_cycle_owed is not None) == clamp_flag, label
        assert (s1.trip_cycle_owed is not None) == expect_trip_warn, label
        if s1.key_cycle_owed is not None:
            b.power_cycle()
        # Boot 2: after at most one key cycle, key_cycle_owed MUST be None (no loop!)
        s2 = pb.configure(b, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0)
        assert s2.key_cycle_owed is None, f"{label} looped after boot 1 key cycle: {s2.key_cycle_owed}"

        # Pack session + stand -> legs swap (20 A -> 40 A)
        b.input_volts = 50.2
        s3 = pb.configure(b, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=40.0)
        assert (s3.clamp_cycle_owed is not None) == clamp_flag, label
        assert (s3.trip_cycle_owed is not None) == expect_trip_warn, label
        if s3.key_cycle_owed is not None:
            b.power_cycle()
        s4 = pb.configure(b, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=40.0)
        assert s4.key_cycle_owed is None, f"{label} looped after stand->legs key cycle: {s4.key_cycle_owed}"

        # Legs -> stand swap (40 A -> 20 A)
        s5 = pb.configure(b, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=20.0)
        assert s5.clamp_cycle_owed is None, label
        assert (s5.trip_cycle_owed is not None) == expect_trip_warn, label
        if s5.key_cycle_owed is not None:
            b.power_cycle()
        s6 = pb.configure(b, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=20.0)
        assert s6.key_cycle_owed is None, f"{label} looped after legs->stand key cycle: {s6.key_cycle_owed}"

        # Monitor restart on volatile board must never emit a loop warning when its flag is False
        if not trip_p:
            b.power_cycle()
            mon = pb.Monitor(b, pb.PowerSource.PACK, clk.now, silence=3.0, overcurrent=20.0)
            clk.time += 5.0
            b.send(pb.query_status())
            mon.poll()
            clk.time += 0.004
            mon.poll()
            assert "branch overcurrent trip" not in (mon.key_cycle_owed or ""), label

    # Verify sysid/bench.py power-overcurrent-test guidance covers all outcomes (a)-(d) for volatile 80 A
    bench_src = (Path(__file__).resolve().parents[1] / "sysid" / "bench.py").read_text()
    assert "in clamp outcome (c) an 80 A read-back" not in bench_src
    assert "(a)-(d)" in bench_src and "TRIP_NEEDS_KEY_CYCLE = False" in bench_src


@pytest.mark.parametrize("trip_fault", ["branch overcurrent", "sampled overcurrent"])
def test_c1_direct_0x8001_proof_requires_baseline_key_cycle_and_fault_disambiguation(trip_fault: str):
    """R8 OPUS-2 / NEON-3 / OPUS-4: drive a simulated persistent cycle-only board directly from the
    parsed C1 Step 1-5 procedure in docs/build.md and the real CLI guidance in sysid/bench.py.

    Tests real production artifacts (not a self-checking mock):
    1. Parses Steps 1-5 of C1's direct proof from docs/build.md and executes them against a
       CycleOnlyPersistentBoard that raises either bit 12 ('branch overcurrent') or bit 3
       ('sampled overcurrent') on a ~30 ms software overcurrent cut, with a 2-3 Sa/s UT210E clamp
       meter that reads ~11.7 A on a non-tripping 1 s pulse and 0.0 A during a 30 ms trip.
    2. Proves the real docs/build.md procedure classifies BOTH bit 12 and bit 3 cycle-only boards
       cleanly as 'cycle-only' (never falsely 'inconclusive') and leaves active_trip=20 A at exit.
    3. Proves deleting Step 1's baseline key cycle from the parsed docs/build.md text flips the
       simulated outcome into the R6 false positive ('acts at once').
    4. Proves the real sysid/bench.py power-overcurrent-test guidance tells the operator
       'do NOT pull the key yet' BEFORE any 'pull the key' retention hint and accepts both bit 3
       and bit 12.
    """
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    build_text = (repo / "docs" / "build.md").read_text()
    c1_row = next(line for line in build_text.splitlines() if line.startswith("| C1 |"))
    direct_text = c1_row[c1_row.index("Direct proof of 0x8001 act-timing") : c1_row.index("If the read-back says no reply")]

    def _step(num: int) -> str:
        marker = f"Step {num}:"
        start = direct_text.index(marker)
        nxt = direct_text.find(f"Step {num + 1}:", start + len(marker))
        return direct_text[start : nxt if nxt > 0 else None]

    steps = {n: _step(n) for n in range(1, 6)}

    class CycleOnlyPersistentBoard(Board):
        def __init__(self, *, fault_name: str, precharge_ohm: float = 10.0) -> None:
            super().__init__(input_volts=48.0)
            self.params[pb.Param.OVERCURRENT] = 80.0
            self.active_trip = 80.0
            self.fault_name = fault_name
            self.precharge_ohm = precharge_ohm
            self.motor_power_on = True
            self.faults: tuple[str, ...] = ()
            self.supply_led_lit = True

        def power_cycle(self, *, load_ohm: float | None = None) -> pb.Status:
            self.active_trip = self.params[pb.Param.OVERCURRENT]
            self.supply_led_lit = True
            if load_ohm is not None:
                v_div = self.input_volts * load_ohm / (self.precharge_ohm + load_ohm)
                assert v_div < 20.0
                self.motor_power_on = False
                self.faults = ("soft start fault",)
            else:
                self.motor_power_on = True
                self.faults = ()
            return pb.Status(
                self.input_volts, self.input_volts if self.motor_power_on else 0.0, 0.2, 30.0, self.motor_power_on, self.faults
            )

        def apply_switched_load(
            self, load_ohm: float, *, supply_ocp_amps: float = 13.1
        ) -> tuple[pb.Status, float]:
            """Apply the switched <= 1 s load. Returns (board_status, ut210e_clamp_reading_amps).
            A ~30 ms overcurrent trip beats the UT210E's 2-3 Sa/s (333-500 ms) display, reading 0.0 A."""
            assert self.motor_power_on, "branch must be energized before closing load switch"
            amps = self.input_volts / load_ohm
            if amps > supply_ocp_amps:
                self.supply_led_lit = False
                self.motor_power_on = False
                self.faults = ()
                clamp_reading = 0.0
            elif amps > self.active_trip:
                self.motor_power_on = False
                self.faults = (self.fault_name,)
                clamp_reading = 0.0  # 30 ms trip is faster than UT210E 2-3 Sa/s refresh
            else:
                clamp_reading = amps  # full 1 s non-tripping pulse settles on UT210E
            status = pb.Status(
                self.input_volts,
                self.input_volts if self.motor_power_on else 0.0,
                amps if self.motor_power_on else 0.0,
                30.0,
                self.motor_power_on,
                self.faults,
            )
            return status, clamp_reading

    def _accepted_faults(step_text: str) -> set[str]:
        """Parse which overcurrent fault names the documented step accepts as a valid trip."""
        accepted: set[str] = set()
        low = step_text.lower()
        # Only fault names explicitly listed as valid trips (not rejected ones like 'soft start fault')
        if "only bit 12" in low:
            return {"branch overcurrent"}
        if '"branch overcurrent"' in low or "bit 12" in low:
            accepted.add("branch overcurrent")
        if '"sampled overcurrent"' in low or "bit 3" in low:
            accepted.add("sampled overcurrent")
        return accepted

    def _requires_clamp_during_trip(step_text: str) -> bool:
        """True if the doc wrongly rejects a clean trip when the 2-3 Sa/s clamp meter misses ~11.7 A."""
        return "no ~11.7 a draw on the clamp meter" in step_text.lower()

    def execute_c1_direct_proof(parsed_steps: dict[int, str], fault_name: str) -> tuple[str, float]:
        board, clk = CycleOnlyPersistentBoard(fault_name=fault_name), Clock()
        load_ohm = 4.1
        # Prior retention check left 10 A stored and active on a persistent cycle-only board
        pb.overcurrent_test(board, clk.now, clk.sleep)
        board.power_cycle()
        assert pb.read_setting(board, pb.Param.OVERCURRENT, clk.now, clk.sleep) == pytest.approx(10.0)

        # Step 1: parse whether docs/build.md restores 20 A AND key-cycles AND acknowledges (with --wait-cycle on bench PC) before Step 2
        assert "power-setup --channel can4 --source bench" in parsed_steps[1]
        pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0)
        step1_persistent = parsed_steps[1].lower().split("on a volatile 0x8001 board", 1)[0]
        if "power-key-cycled --channel can4 --wait-cycle" in step1_persistent and "pull the key for 5 s" in step1_persistent:
            board.schedule_key_pull(clk, on_return=lambda: board.power_cycle(load_ohm=None))
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, wait_for_cycle=True)
        else:
            if "pull the key for 5 s" in step1_persistent:
                board.power_cycle(load_ohm=None)
            if "power-key-cycled" in step1_persistent:
                pb.acknowledge_key_cycle(board, clk.now, clk.sleep)

        # Step 2 & Step 3: switched load fitted with switch open -> 1 s negative control
        assert "open dc-rated switch" in parsed_steps[2].lower()
        neg, neg_clamp = board.apply_switched_load(load_ohm)
        if not (neg.motor_power_on and neg.faults == () and board.supply_led_lit and neg_clamp > 10.5):
            return "neg_control_failed", board.active_trip

        # Step 4: write 10 A without pulling key -> before-key-cycle switched pulse
        assert "power-overcurrent-test" in parsed_steps[4]
        pb.overcurrent_test(board, clk.now, clk.sleep)
        assert "do not pull the key" in parsed_steps[4].lower()
        s4, c4 = board.apply_switched_load(load_ohm)
        accepted4 = _accepted_faults(parsed_steps[4])
        valid_trip_4 = (
            not s4.motor_power_on
            and board.supply_led_lit
            and any(f in accepted4 for f in s4.faults)
            and not (_requires_clamp_during_trip(parsed_steps[4]) and c4 < 10.5)
        )
        if valid_trip_4:
            verdict = "acts_at_once"
        elif not s4.motor_power_on or c4 < 10.5:
            verdict = "inconclusive"
        else:
            # Step 5: persistent board -> 5 s key cycle with switch open -> repeat switched pulse
            assert "pull the key for 5 s" in parsed_steps[5]
            board.power_cycle(load_ohm=None)
            s5, c5 = board.apply_switched_load(load_ohm)
            accepted5 = _accepted_faults(parsed_steps[5])
            # Step 5 repeats Step 4's pulse rules: check both Step 4 and Step 5 for false clamp-during-trip requirement
            valid_trip_5 = (
                not s5.motor_power_on
                and board.supply_led_lit
                and any(f in accepted5 for f in s5.faults)
                and not (_requires_clamp_during_trip(parsed_steps[4] + " " + parsed_steps[5]) and c5 < 10.5)
            )
            verdict = "cycle_only" if valid_trip_5 else "inconclusive"

        # Soft-start confound sanity check: closed load across key-in produces bit 14, never accepted
        confound = board.power_cycle(load_ohm=load_ohm)
        assert "soft start fault" in confound.faults and not any(f in _accepted_faults(parsed_steps[4]) for f in confound.faults)

        # Exit restore from Step 5
        assert "power-setup --source bench" in parsed_steps[5]
        pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0)
        exit_tail = parsed_steps[5][parsed_steps[5].index("power-setup --source bench") :]
        if "power-key-cycled --channel can4 --wait-cycle" in exit_tail and "pull the key for 5 s" in exit_tail:
            board.schedule_key_pull(clk, on_return=lambda: board.power_cycle(load_ohm=None))
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, wait_for_cycle=True)
        else:
            if "pull the key for 5 s" in exit_tail:
                board.power_cycle(load_ohm=None)
            if "power-key-cycled" in exit_tail:
                pb.acknowledge_key_cycle(board, clk.now, clk.sleep)
        return verdict, board.active_trip

    # 1) Real docs/build.md procedure must classify BOTH bit 12 and bit 3 cycle-only boards accurately
    verdict, exit_trip = execute_c1_direct_proof(steps, trip_fault)
    assert verdict == "cycle_only", f"docs/build.md misclassified {trip_fault!r} cycle-only board as {verdict!r}"
    assert exit_trip == pytest.approx(20.0)

    # 2) Mutation check: deleting Step 1's baseline key cycle breaks the negative control / causes false positive
    broken_steps = {
        **steps,
        1: steps[1].replace("pull the key for 5 s", "(omitted)").replace("power-key-cycled", "(omitted)"),
    }
    broken_verdict, _ = execute_c1_direct_proof(broken_steps, trip_fault)
    assert broken_verdict != "cycle_only", "omitting Step 1 baseline key cycle must fail the parsed procedure"

    # 3) Real sysid/bench.py power-overcurrent-test output must NOT print 'pull the key' before 'do NOT pull the key yet'
    bench_src = (repo / "sysid" / "bench.py").read_text()
    oc_block = bench_src[
        bench_src.index('elif args.action == "power-overcurrent-test":') : bench_src.index(
            'elif args.action == "power-read-clamp":'
        )
    ]
    assert "do NOT pull the key yet" in oc_block
    assert oc_block.index("do NOT pull the key yet") < oc_block.index("pull the key for 5 s"), (
        "CLI must print 'do NOT pull the key yet' before any 'pull the key for 5 s' retention hint"
    )
    assert "sampled overcurrent" in oc_block and "branch overcurrent" in oc_block
    assert pb.FAULTS[3] == "sampled overcurrent" and pb.FAULTS[12] == "branch overcurrent" and pb.FAULTS[14] == "soft start fault"


@pytest.mark.parametrize(
    "clamp_outcome,clamp_persists,clamp_immediate,trip_persists,trip_immediate",
    [
        ("a", True, True, True, False),
        ("b", False, True, True, False),
        ("c", True, False, True, False),
        ("a", True, True, False, True),
        ("b", False, True, False, True),
        ("c", True, False, False, True),
        ("a", True, True, True, True),
        ("b", False, True, True, True),
        ("c", True, False, True, True),
    ],
)
def test_c1_end_to_end_persistent_and_volatile_boards_never_strand_key_cycle_or_wipe_settings(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    clamp_outcome: str,
    clamp_persists: bool,
    clamp_immediate: bool,
    trip_persists: bool,
    trip_immediate: bool,
) -> None:
    """R9 NEON-1 & CARBON-R8-1: execute the real parsed docs/build.md C1 sequence (retention check ->
    Direct Proof Steps 1-5 -> Step 5 exit -> Dump-fuse test & exit -> daemon Monitor start) across
    all 9 valid persistent/volatile clamp x trip hardware combinations.

    Every single combination must:
    1. Never hit a PowerSetupRefused deadlock from power-key-cycled in Step 1, Step 5 exit, or dump-fuse exit.
    2. Leave active_clamp == 48.0 V and active_trip == 20.0 A live entering C3/C4 (never wiped to 58 V / 80 A).
    3. Leave /var/lib/tk1/key-cycle-owed cleanly cleared and Monitor(key_cycle_owed) == None.
    """
    from pathlib import Path

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", True)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", True)

    repo = Path(__file__).resolve().parents[1]
    build_text = (repo / "docs" / "build.md").read_text()
    c1_row = next(line for line in build_text.splitlines() if line.startswith("| C1 |"))
    direct_text = c1_row[c1_row.index("Direct proof of 0x8001 act-timing") : c1_row.index("If the read-back says no reply")]
    step1_text = direct_text[direct_text.index("Step 1:") : direct_text.index("Step 2:")]
    step5_text = direct_text[direct_text.index("Step 5:") :]
    step5_exit_text = step5_text[step5_text.index("With motor power off") :]
    dump_fuse_text = c1_row[c1_row.index("Dump fuse:") : c1_row.index("Stage 3 opens")]
    dump_exit_text = dump_fuse_text[dump_fuse_text.index("fit a new fuse of the passing rating") :]

    # Verify docs/build.md explicitly splits persistent vs volatile in Step 1, Step 5 exit, and dump-fuse exit
    assert "on a persistent 0x8001 board" in step1_text.lower()
    assert "on a volatile 0x8001 board" in step1_text.lower()
    step1_persistent, step1_volatile = step1_text.lower().split("on a volatile 0x8001 board", 1)
    assert "power-key-cycled" in step1_persistent
    assert "do not run `power-key-cycled`" in step1_volatile
    assert "update `clamp_needs_key_cycle` and `trip_needs_key_cycle`" in step5_exit_text.lower()
    assert "do not pull the key after `power-setup --source bench`" in step5_exit_text.lower()
    assert "without pulling the key" in step5_exit_text.lower()
    assert "power-key-cycled" in dump_exit_text
    assert "without pulling the key" in dump_exit_text.lower()

    # Verify sysid/bench.py power-overcurrent-test exit guidance matches the persistent-vs-volatile split
    bench_src = (repo / "sysid" / "bench.py").read_text()
    oc_block = bench_src[
        bench_src.index('elif args.action == "power-overcurrent-test":') : bench_src.index(
            'elif args.action == "power-read-clamp":'
        )
    ]
    assert "do not pull the key after `sysid.bench power-setup --channel {args.channel} --source bench`" in oc_block.lower()
    assert "without pulling the key" in oc_block.lower() or "with no key pull" in oc_block.lower()

    class RealisticBoard(Board):
        def __init__(self) -> None:
            super().__init__(input_volts=48.0)
            self.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
            self.params[pb.Param.OVERCURRENT] = 80.0
            self.active_clamp = 58.0
            self.active_trip = 80.0

        def send(self, frame: pb.Frame) -> None:
            super().send(frame)
            if frame.can_id >> 24 == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                val = struct.unpack_from("<f", frame.data, 4)[0]
                if idx == pb.Param.DISCHARGE_VOLTAGE and clamp_immediate:
                    self.active_clamp = val
                if idx == pb.Param.OVERCURRENT and trip_immediate:
                    self.active_trip = val

        def power_cycle(self) -> None:
            if clamp_persists:
                self.active_clamp = self.params[pb.Param.DISCHARGE_VOLTAGE]
            else:
                self.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
                self.active_clamp = 58.0
            if trip_persists:
                self.active_trip = self.params[pb.Param.OVERCURRENT]
            else:
                self.params[pb.Param.OVERCURRENT] = 80.0
                self.active_trip = 80.0

    board, clk = RealisticBoard(), Clock()

    # Phase 0: Clamp test + 0x8001 retention test (both flags still True initially)
    pb.clamp_test(board, clk.now, clk.sleep, state_file=state_file)
    board.power_cycle()
    pb.overcurrent_test(board, clk.now, clk.sleep, state_file=state_file)
    board.power_cycle()
    trip_after_retention = pb.read_setting(board, pb.Param.OVERCURRENT, clk.now, clk.sleep)
    assert trip_after_retention == pytest.approx(10.0 if trip_persists else 80.0)
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)

    # Apply clamp verdict before Direct Proof Step 1 (outcomes (a)/(b) set CLAMP_NEEDS_KEY_CYCLE=False)
    if clamp_outcome in ("a", "b"):
        monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)

    # Step 1: branch directly from parsed docs/build.md persistent vs volatile instructions (on fixed Linux boot_id!)
    if trip_persists:
        pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
        if "power-key-cycled --channel can4 --wait-cycle" in step1_persistent and "pull the key for 5 s" in step1_persistent:
            board.schedule_key_pull(clk, on_return=board.power_cycle)
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file, wait_for_cycle=True)
        else:
            if "pull the key for 5 s" in step1_persistent:
                board.power_cycle()
            if "power-key-cycled" in step1_persistent:
                pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
        assert not state_file.exists()
        assert pb.read_setting(board, pb.Param.OVERCURRENT, clk.now, clk.sleep) == pytest.approx(20.0)
    else:
        # Volatile 0x8001: execute parsed volatile branch (if docs wrongly ran power-key-cycled here, this fails!)
        if "pull the key for 5 s" in step1_volatile:
            board.power_cycle()
        if "power-key-cycled" in step1_volatile and "do not run `power-key-cycled`" not in step1_volatile:
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
        assert pb.read_setting(board, pb.Param.OVERCURRENT, clk.now, clk.sleep) == pytest.approx(80.0)
        # Prove why skipping power-key-cycled is mandatory: calling it while TRIP_NEEDS_KEY_CYCLE=True refuses!
        with pytest.raises(pb.PowerSetupRefused, match="80 A"):
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
        assert state_file.exists()

    # Step 3 negative control: active_trip >= 20 A -> 11.7 A load does NOT trip
    assert board.active_trip >= 20.0
    assert 48.0 / 4.1 < board.active_trip

    # Step 4: power-overcurrent-test (writes 10 A), NO key pull -> check before-cycle trip
    pb.overcurrent_test(board, clk.now, clk.sleep, state_file=state_file)
    tripped_before_cycle = (48.0 / 4.1) > board.active_trip
    assert tripped_before_cycle == trip_immediate
    if not tripped_before_cycle:
        # Step 5: persistent board -> 5 s key cycle -> after-cycle trip
        assert trip_persists
        board.power_cycle()
        assert (48.0 / 4.1) > board.active_trip

    # Step 5 exit driven directly by parsed docs/build.md clauses:
    # 1) Update CLAMP_NEEDS_KEY_CYCLE and TRIP_NEEDS_KEY_CYCLE per proven verdict FIRST
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_outcome == "c")
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", not tripped_before_cycle)
    # 2) Run power-setup --source bench
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    # 3) Pull key + acknowledge ONLY when parsed branch calls for it (fixed Linux boot_id!)
    exit_low = step5_exit_text.lower()
    if pb.CLAMP_NEEDS_KEY_CYCLE or pb.TRIP_NEEDS_KEY_CYCLE:
        cycled = "pull the key for 5 s" in exit_low
        use_wait = "power-key-cycled --channel can4 --wait-cycle" in exit_low
        if cycled and use_wait:
            board.schedule_key_pull(clk, on_return=board.power_cycle)
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file, wait_for_cycle=True)
        else:
            if cycled:
                board.power_cycle()
            if "power-key-cycled" in exit_low:
                pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    else:
        cycled = "do not pull the key after `power-setup --source bench`" not in exit_low
        if cycled:
            board.power_cycle()
        if "power-key-cycled" in exit_low:
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    assert not state_file.exists(), "Step 5 exit must clear /var/lib/tk1/key-cycle-owed"
    # 5) If a key cycle happened and either register is volatile, re-run power-setup --source bench without key pull
    if cycled and (not clamp_persists or not trip_persists) and "without pulling the key" in exit_low:
        pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    assert board.active_clamp == pytest.approx(48.0), "Step 5 exit must leave 48.0 V active"
    assert board.active_trip == pytest.approx(20.0), "Step 5 exit must leave 20.0 A active"
    assert not state_file.exists()

    # Phase 3: Dump-fuse test & exit driven directly by parsed docs/build.md clauses (fixed Linux boot_id!)
    board.power_cycle()  # swap fuse + 20 key-ins
    pb.clamp_test(board, clk.now, clk.sleep, state_file=state_file)
    if clamp_outcome == "c":
        board.power_cycle()
    board.power_cycle()  # pull key after fuse opens, fit new passing fuse, key in
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    dump_low = dump_exit_text.lower()
    dump_cycled = False
    if (pb.CLAMP_NEEDS_KEY_CYCLE or pb.TRIP_NEEDS_KEY_CYCLE) and "power-key-cycled" in dump_low:
        if "power-key-cycled --channel can4 --wait-cycle" in dump_low and "pull the key for 5 s" in dump_low:
            dump_cycled = True
            board.schedule_key_pull(clk, on_return=board.power_cycle)
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file, wait_for_cycle=True)
        else:
            if clamp_outcome == "c" and "pull the key for 5 s" in dump_low:
                dump_cycled = True
                board.power_cycle()
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    if dump_cycled and (not clamp_persists or not trip_persists) and "without pulling the key" in dump_low:
        if (not clamp_persists and "volatile 0x8003" in dump_low) or (not trip_persists and "volatile 0x8001" in dump_low):
            pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)

    # Final state entering C3/C4 and daemon start:
    assert board.active_clamp == pytest.approx(48.0), "Dump-fuse exit must leave 48.0 V active"
    assert board.active_trip == pytest.approx(20.0), "Dump-fuse exit must leave 20.0 A active"
    assert not state_file.exists(), "Dump-fuse exit must not strand /var/lib/tk1/key-cycle-owed"
    mon = pb.Monitor(board, pb.PowerSource.BENCH, clk.now, silence=3.0, overcurrent=20.0, state_file=state_file)
    assert mon.key_cycle_owed is None


def test_c1_skipped_direct_proof_and_volatile_key_cycled_note(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R9 NEON-1 & CARBON-R8-1: (1) persistent 10 A boards skipping the optional direct proof still
    clear key-cycle-owed cleanly at dump-fuse exit; (2) power-key-cycled prints a volatile-register
    reminder when a disabled *_NEEDS_KEY_CYCLE register reverted to factory default (58 V / 80 A)."""
    from sysid import bench

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)

    # (1) Outcome (b) volatile clamp + persistent 10 A trip, skipping direct proof -> dump-fuse exit clears record
    # on a wall-powered Ubuntu bench PC (constant Linux boot_id) via --wait-cycle + restoring volatile 0x8003!
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", True)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", True)
    board, clk = Board(input_volts=48.0), Clock()
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
    board.params[pb.Param.OVERCURRENT] = 80.0
    pb.overcurrent_test(board, clk.now, clk.sleep, state_file=state_file)
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    assert state_file.exists()
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
    # Dump-fuse test key pulls reset volatile clamp to 58 V while persistent trip stays 20 A
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    # Bare power-key-cycled on same Linux boot_id MUST refuse (wall-powered PC did not reboot!)
    with pytest.raises(pb.PowerSetupRefused, match="boot ID"):
        pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    assert state_file.exists()
    # --wait-cycle witnesses >= 5 s key pull (which wipes volatile 0x8003 back to 58 V), clears record,
    # then one final power-setup --source bench without pulling the key restores 48.0 V!
    board.schedule_key_pull(clk, on_return=lambda: board.params.__setitem__(pb.Param.DISCHARGE_VOLTAGE, 58.0))
    pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file, wait_for_cycle=True)
    assert not state_file.exists()
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(58.0)
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    assert not state_file.exists()
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)

    # (2) Outcome (c) persistent clamp + volatile immediate trip: power-key-cycled --wait-cycle clears clamp record and warns about 80 A
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", True)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
    pb.record_key_cycle_owed(clamp=(45.0, 48.0, "clamp owed"), state_file=state_file)
    clk2 = Clock()
    board2 = Board(input_volts=48.0)
    board2.params[pb.Param.DISCHARGE_VOLTAGE] = 48.0
    board2.params[pb.Param.OVERCURRENT] = 20.0
    board2.close = lambda: None  # type: ignore[attr-defined]
    board2.schedule_key_pull(clk2, on_return=lambda: board2.params.__setitem__(pb.Param.OVERCURRENT, 80.0))
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board2)
    monkeypatch.setattr(bench.time, "monotonic", clk2.now)
    monkeypatch.setattr(bench.time, "sleep", clk2.sleep)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--wait-cycle"])
    bench.main()
    out = capsys.readouterr().out
    assert "pending key-cycle record cleared" in out
    assert "NOTE:" in out and "power-setup" in out and "without pulling the key" in out
    assert not state_file.exists()


@pytest.mark.parametrize("clamp_needs_cycle", [False, True])
def test_acknowledge_key_cycle_gives_volatile_0x8001_hint_and_clears_once_flag_disabled(
    tmp_path, monkeypatch: pytest.MonkeyPatch, clamp_needs_cycle: bool
) -> None:
    """R9 OPUS-1 / R11 NEON-3: when 0x8001 reads back factory 80 A while wanted != 80 A and
    TRIP_NEEDS_KEY_CYCLE is True, acknowledge_key_cycle() must include the actionable volatile-board
    C1 Step 4 / TRIP_NEEDS_KEY_CYCLE = False hint (noting `--wait-cycle` when CLAMP_NEEDS_KEY_CYCLE
    is still True in outcome (c) on the constant-boot_id bench PC), keep the record, and clear once
    TRIP_NEEDS_KEY_CYCLE = False (via bare ack when clamp_needs_cycle=False, or via --wait-cycle when
    clamp_needs_cycle=True)."""
    from pathlib import Path

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_needs_cycle)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", True)

    board, clk = Board(input_volts=48.0), Clock()
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 45.0 if clamp_needs_cycle else 48.0
    board.params[pb.Param.OVERCURRENT] = 80.0
    pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=state_file)
    assert state_file.exists()

    # Volatile 0x8001 reverted to factory 80 A across key pull (clamp persisted at 48.0 V)
    board.params[pb.Param.OVERCURRENT] = 80.0
    with pytest.raises(pb.PowerSetupRefused) as exc_info:
        pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    msg = str(exc_info.value)
    assert "80 A instead of 20 A" in msg
    assert "volatile" in msg.lower()
    assert "C1 Step 4" in msg
    assert "TRIP_NEEDS_KEY_CYCLE = False" in msg
    assert "--wait-cycle" in msg and "CLAMP_NEEDS_KEY_CYCLE" in msg
    assert "power-setup" in msg and "without pulling the key" in msg
    assert state_file.exists()

    # docs/build.md section 12 mirrors the --wait-cycle note for Outcome (c)
    sec12 = (Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text().split("## 12. Tethered mode")[1]
    vol_clause = sec12[sec12.index("On a volatile `0x8001` board") : sec12.index("The daemon reads both settings")]
    assert "--wait-cycle" in vol_clause and "CLAMP_NEEDS_KEY_CYCLE" in vol_clause

    # Non-80 A mismatch (e.g. board still holds 10 A instead of 20 A) must refuse without the volatile 80 A hint
    board.params[pb.Param.OVERCURRENT] = 10.0
    with pytest.raises(pb.PowerSetupRefused) as exc_non_vol:
        pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    non_vol_msg = str(exc_non_vol.value)
    assert "10 A instead of 20 A" in non_vol_msg
    assert "volatile 0x8001" not in non_vol_msg.lower()
    assert state_file.exists()

    # Once C1 Step 4 proves immediate action and TRIP_NEEDS_KEY_CYCLE = False is set:
    board.params[pb.Param.OVERCURRENT] = 80.0
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
    if clamp_needs_cycle:
        # Constant Linux boot_id (wall-powered bench PC): bare ack refuses on active clamp record, --wait-cycle clears!
        with pytest.raises(pb.PowerSetupRefused, match="boot ID"):
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
        assert state_file.exists()
        board.schedule_key_pull(clk, on_return=lambda: board.params.__setitem__(pb.Param.OVERCURRENT, 80.0))
        clamp_v, trip_a, had = pb.acknowledge_key_cycle(
            board, clk.now, clk.sleep, state_file=state_file, wait_for_cycle=True
        )
    else:
        clamp_v, trip_a, had = pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=state_file)
    assert had and clamp_v == pytest.approx(48.0) and trip_a == pytest.approx(80.0)
    assert not state_file.exists()


def test_volatile_post_key_cycle_note_uses_requested_channel(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R11 NEON-3 sibling: sysid/bench.py's volatile-defaults NOTE must interpolate args.channel, not hardcode can4."""
    from sysid import bench

    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    monkeypatch.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", True)
    monkeypatch.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
    pb.record_key_cycle_owed(clamp=(45.0, 48.0, "clamp owed"), state_file=state_file)

    clk = Clock()
    board = Board(input_volts=48.0)
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 48.0
    board.params[pb.Param.OVERCURRENT] = 20.0
    board.close = lambda: None  # type: ignore[attr-defined]
    board.schedule_key_pull(clk, on_return=lambda: board.params.__setitem__(pb.Param.OVERCURRENT, 80.0))
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr(bench.time, "monotonic", clk.now)
    monkeypatch.setattr(bench.time, "sleep", clk.sleep)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can2", "--wait-cycle"])
    bench.main()
    out = capsys.readouterr().out
    note_line = next(line for line in out.splitlines() if line.startswith("NOTE:"))
    assert "--channel can2 --source bench" in note_line
    assert "--channel can4" not in note_line


def test_c1_documents_not_taken_test_write_branch_and_probe_c_reconciles(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R9 OPUS-3: docs/build.md C1 must include an explicit NOT TAKEN branch matching sysid/bench.py's
    power-clamp-test / power-overcurrent-test output, and Probe C (ignored 10 A test write ->
    power-setup --source bench -> key cycle -> power-key-cycled) must refresh NOTE and clear cleanly."""
    from pathlib import Path

    from sysid import bench

    repo = Path(__file__).resolve().parents[1]
    build_text = (repo / "docs" / "build.md").read_text()
    c1_row = next(line for line in build_text.splitlines() if line.startswith("| C1 |"))
    assert "NOT TAKEN" in c1_row, "C1 must document what to do when power-clamp-test or power-overcurrent-test prints NOT TAKEN"
    not_taken_clause = c1_row[c1_row.index("NOT TAKEN") : c1_row.index("Dump fuse:")]
    assert "power-clamp-test" in not_taken_clause or "0x8003" in not_taken_clause
    assert "power-overcurrent-test" in not_taken_clause or "0x8001" in not_taken_clause
    assert "power-setup --channel can4 --source bench" in not_taken_clause
    assert "power-key-cycled --channel can4 --wait-cycle" in not_taken_clause
    assert "stop and ask" in not_taken_clause.lower()

    # Probe C end-to-end through sysid.bench.main() on constant Linux boot_id (wall-powered bench PC)
    state_file = tmp_path / "key-cycle-owed"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", state_file)
    board, clk = Board(input_volts=48.0, stores_writes=False), Clock()
    board.params[pb.Param.DISCHARGE_VOLTAGE] = 48.0
    board.params[pb.Param.OVERCURRENT] = 20.0
    board.close = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda ch: board)
    monkeypatch.setattr(bench.time, "monotonic", clk.now)
    monkeypatch.setattr(bench.time, "sleep", clk.sleep)

    monkeypatch.setattr("sys.argv", ["bench", "power-overcurrent-test", "--channel", "can4"])
    bench.main()
    out_oc = capsys.readouterr().out
    assert "read back 20 A: NOT TAKEN" in out_oc
    assert state_file.exists()

    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--channel", "can4", "--source", "bench"])
    bench.main()
    out_setup = capsys.readouterr().out
    assert "NOTE:" in out_setup and "updated to 20 A" in out_setup
    assert "was 20 A and 10 A was written" not in out_setup

    # Bare power-key-cycled on same Linux boot_id refuses; --wait-cycle clears cleanly!
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4"])
    with pytest.raises(SystemExit) as exc_bare:
        bench.main()
    assert "boot ID" in str(exc_bare.value) and "--wait-cycle" in str(exc_bare.value)
    assert state_file.exists()

    board.schedule_key_pull(clk)
    monkeypatch.setattr("sys.argv", ["bench", "power-key-cycled", "--channel", "can4", "--wait-cycle"])
    bench.main()
    out_ack = capsys.readouterr().out
    assert "pending key-cycle record cleared" in out_ack
    assert ">= 5 s board silence witnessed" in out_ack
    assert not state_file.exists()


def test_c1_all_active_key_cycles_use_wait_cycle_and_bench_hints_match() -> None:
    """R10 NEON-1 / CARBON-R9-1 / OPUS-1: on C1's Order-1 bench topology the Ubuntu mini PC runs from its own
    wall adapter so Linux boot_id never changes across a key pull. Every active-flag `power-key-cycled` in C1
    (and `sysid/bench.py`'s `power-overcurrent-test` / `power-clamp-test` guidance and `powerboard.py`'s same-boot
    refusal hint) must instruct `--wait-cycle` before pulling the key, except the negative 'do not run' clause
    and the explicit both-flags-False no-key-pull cleanup."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    build_text = (repo / "docs" / "build.md").read_text()
    c1_row = next(line for line in build_text.splitlines() if line.startswith("| C1 |"))

    # Inspect every occurrence of power-key-cycled across the entire C1 row
    pos = 0
    hits = 0
    while True:
        idx = c1_row.find("power-key-cycled", pos)
        if idx < 0:
            break
        hits += 1
        before = c1_row[max(0, idx - 180) : idx].lower()
        after = c1_row[idx : min(len(c1_row), idx + 80)].lower()
        is_wait = "--wait-cycle" in after
        is_shut_down = "shut the mini pc down" in before
        is_do_not_run = "do not run `" in before[-20:]
        is_both_flags_false = "do not pull the key" in before
        assert is_wait or is_shut_down or is_do_not_run or is_both_flags_false, (
            f"C1 power-key-cycled hit #{hits} lacks --wait-cycle on wall-powered bench PC: "
            f"...{c1_row[max(0, idx - 80) : idx + 60]}..."
        )
        pos = idx + len("power-key-cycled")
    assert hits >= 8

    # Verify bench.py power-overcurrent-test and power-clamp-test guidance name --wait-cycle
    bench_src = (repo / "sysid" / "bench.py").read_text()
    oc_block = bench_src[
        bench_src.index('elif args.action == "power-overcurrent-test":') : bench_src.index(
            'elif args.action == "power-read-clamp":'
        )
    ]
    assert "power-key-cycled --channel {args.channel} --wait-cycle" in oc_block
    ct_block = bench_src[
        bench_src.index('elif args.action == "power-clamp-test":') : bench_src.index(
            'elif args.action == "power-overcurrent-test":'
        )
    ]
    assert "--wait-cycle" in ct_block

    # Verify powerboard refusal hint names the Order-1 bench wall adapter explicitly
    pb_src = (repo / "lowlevel" / "powerboard.py").read_text()
    assert "bench" in pb_src[pb_src.index("cannot confirm a power cycle:") : pb_src.index("cannot confirm a power cycle:") + 500].lower()
    assert "this warning stays until" in pb_src and "tk1-daemon" in pb_src
    # R11 OPUS-2: §12 documents readback_lost and how restarting tk1-daemon clears it
    build_md = (repo / "docs" / "build.md").read_text()
    sec12 = build_md[build_md.index("## 12."):]
    assert "readback_lost" in sec12 and "restart `tk1-daemon`" in sec12


def test_monitor_transient_bus_error_retry_does_not_latch_readback_lost(tmp_path) -> None:
    """R10 NEON-4 / R11 OPUS-1: when _set_up_again() sends READ_PARAM at t=5.0 and then hits BusError before any
    WRITE_PARAM goes out, the retry at t=6.0 (>= READ_REPLY_TIMEOUT) must NOT permanently latch
    readback_lost once the retry's clean readbacks arrive. Also verify partial writes flag ONLY the
    written parameter if its pre-write readback is lost, and a later post-write re-setup readback
    does NOT clear readback_lost."""
    from lowlevel.bus import BusError

    class RetryBoard:
        def __init__(self, *, fail_write_once: pb.Param | None = None, drop_first_read: pb.Param | None = None) -> None:
            self.params = {pb.Param.DISCHARGE_VOLTAGE: 48.0, pb.Param.OVERCURRENT: 20.0}
            self.pending: list[pb.Frame] = []
            self.fail_write_once = fail_write_once
            self.drop_first_read = drop_first_read

        def push_status(self) -> None:
            self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.drop_first_read is not None and idx == self.drop_first_read:
                    self.drop_first_read = None
                    return
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.fail_write_once is not None and idx == self.fail_write_once:
                    self.fail_write_once = None
                    raise BusError("tx queue full")
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    # Case 1 (Probe 4): baseline succeeds at t=5.0; after 0.8 s continuous 48.0 V confirmation (t=5.8),
    # READ_PARAM(0x8003) goes out and WRITE_PARAM(0x8003) raises BusError (no 0x8003 write sent);
    # no replies arrive before t=6.8; retry at t=6.8 succeeds and clean reply arrives at t=6.85.
    clk = Clock()
    b1 = RetryBoard(fail_write_once=pb.Param.DISCHARGE_VOLTAGE)
    mon1 = pb.Monitor(b1, pb.PowerSource.BENCH, clk.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "s1")
    for step_t in (5.0, 5.2, 5.4, 5.6):
        clk.time = step_t
        b1.push_status()
        mon1.poll()
    clk.time = 5.8
    b1.push_status()
    mon1.poll()  # sends 0x8003 read, hits BusError on WRITE_PARAM(0x8003)
    b1.pending.clear()  # simulate replies dropped during the queue hiccup
    assert mon1.restarts == 0 and mon1.setup_error is not None and "tx queue full" in mon1.setup_error
    for step_t in (6.0, 6.2, 6.4, 6.6):
        clk.time = step_t
        b1.push_status()
        mon1.poll()
    clk.time = 6.8  # QUERY_EVERY == READ_REPLY_TIMEOUT after BusError with continuous fresh 48.0 V
    b1.push_status()
    mon1.poll()  # retry succeeds!
    assert mon1.restarts == 1 and mon1.setup_error is None
    clk.time = 6.85
    mon1.poll()  # clean readback replies arrive
    rep1 = mon1.report()
    assert mon1.readback_lost is None and "readback_lost" not in rep1
    assert mon1.key_cycle_owed is None

    # Case 2 (partial write): 0x8003 written at t=5.0 with its reply dropped, 0x8001 hits BusError;
    # at t=6.0 only 0x8003 was written-and-lost (NOT 0x8001). A later post-write re-setup at t=12.0
    # can only read back what t=5.0 already wrote, so it MUST NOT clear readback_lost (R11 OPUS-1).
    clk2 = Clock()
    b2 = RetryBoard(fail_write_once=pb.Param.OVERCURRENT, drop_first_read=pb.Param.DISCHARGE_VOLTAGE)
    b2.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    mon2 = pb.Monitor(b2, pb.PowerSource.PACK, clk2.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "s2")
    clk2.time = 5.0
    b2.push_status()
    mon2.poll()  # 0x8003 read dropped & 0x8003 written; 0x8001 read queued, 0x8001 write raises BusError
    b2.pending.clear()  # also drop 0x8001's pre-BusError read reply
    clk2.time = 6.0
    b2.push_status()
    mon2.poll()  # 0x8003 readback WAS lost (write went out); 0x8001 was NOT written yet so retried cleanly
    clk2.time = 6.05
    mon2.poll()
    assert mon2.readback_lost is not None and "0x8003" in mon2.readback_lost and "0x8001" not in mon2.readback_lost
    # Later post-write re-setup after silence -> readback_lost MUST remain visible (post-write read cannot resolve it)
    clk2.time = 12.0
    b2.push_status()
    mon2.poll()
    clk2.time = 12.05
    mon2.poll()
    assert mon2.readback_lost is not None and "0x8003" in mon2.readback_lost and "0x8001" not in mon2.readback_lost
    assert "readback_lost" in mon2.report()


def test_monitor_readback_lost_keeps_real_change_warning_and_resets_written_params_on_new_silence(tmp_path) -> None:
    """R11 OPUS-1 (Probe B + new-silence reset):
    1. Board holds 0x8003=45.0 V and monitor writes 48.0 V (real obligation), pre-write 0x8003 reply is dropped
       and 0x8001 hits BusError; retry completes at t=6.0 with readback_lost warning; a routine >3 s report gap
       at t=12.0 (e.g. kill -STOP 5 s) must NOT erase readback_lost via a post-write 48.0 V readback.
    2. If a new silence episode (>3 s) occurs while a partial-write retry is still pending, _written_params must
       be cleared so the fresh re-setup re-reads both parameters (while expiring any lost readback first)."""
    from lowlevel.bus import BusError

    class ProbeBBoard:
        def __init__(self, clamp: float, trip: float, *, fail_write_once: pb.Param | None, drop_first_read: pb.Param | None) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.pending: list[pb.Frame] = []
            self.fail_write_once = fail_write_once
            self.drop_first_read = drop_first_read

        def push_status(self) -> None:
            self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.drop_first_read is not None and idx == self.drop_first_read:
                    self.drop_first_read = None
                    return
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.fail_write_once is not None and idx == self.fail_write_once:
                    self.fail_write_once = None
                    raise BusError("tx queue full")
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    # 1) Probe B: real 45.0 -> 50.4 V change keeps readback_lost across routine >3 s report gap
    clk = Clock()
    board = ProbeBBoard(45.0, 20.0, fail_write_once=pb.Param.OVERCURRENT, drop_first_read=pb.Param.DISCHARGE_VOLTAGE)
    sf = tmp_path / "probe_b"
    mon = pb.Monitor(board, pb.PowerSource.PACK, clk.now, silence=3.0, overcurrent=20.0, state_file=sf)
    clk.time = 5.0
    board.push_status()
    mon.poll()
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    clk.time = 6.0
    board.push_status()
    mon.poll()
    clk.time = 6.05
    mon.poll()
    assert mon.restarts == 1 and mon.readback_lost is not None and "0x8003" in mon.readback_lost
    # Routine >3 s gap (e.g. kill -STOP 5 s) -> post-write 50.4 V readback arrives
    clk.time = 12.0
    board.push_status()
    mon.poll()
    clk.time = 12.05
    mon.poll()
    assert mon.restarts == 2
    assert mon.readback_lost is not None and "0x8003" in mon.readback_lost
    assert "readback_lost" in mon.report()

    # 2) New silence during pending partial-write retry clears _written_params and re-reads freshly rebooted board
    clk2 = Clock()
    board2 = ProbeBBoard(50.4, 20.0, fail_write_once=pb.Param.OVERCURRENT, drop_first_read=pb.Param.DISCHARGE_VOLTAGE)
    sf2 = tmp_path / "probe_new_silence"
    mon2 = pb.Monitor(board2, pb.PowerSource.PACK, clk2.now, silence=3.0, overcurrent=20.0, state_file=sf2)
    clk2.time = 5.0
    board2.push_status()
    mon2.poll()  # 0x8003 written (reply dropped), 0x8001 hits BusError; _setup_owed=True
    board2.pending.clear()
    # Board restarts again during >3 s silence, reverting to 58.0 V
    board2.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
    clk2.time = 10.0
    board2.push_status()
    mon2.poll()  # expires t=5.0 lost readback for 0x8003, clears _written_params, re-reads BOTH params!
    clk2.time = 10.05
    mon2.poll()
    assert mon2.readback_lost is not None and "0x8003" in mon2.readback_lost
    assert mon2.key_cycle_owed is not None and "58.0 V" in mon2.key_cycle_owed
    assert sf2.exists() and "clamp" in json.loads(sf2.read_text())


def test_monitor_read_reply_does_not_persist_unwritten_params_after_bus_error(tmp_path) -> None:
    """R11 NEON-2 (Probe C + partial write): when _set_up_again() sends READ_PARAMs and then
    WRITE_PARAM raises BusError, replies arriving before the 1 s retry must NOT set key_cycle_owed
    or persist unwritten parameters to the state file. Written parameters in a partial write ARE
    persisted, while unwritten parameters wait until the retry actually sends their WRITE_PARAM."""
    from lowlevel.bus import BusError

    class PreWriteFailBoard:
        def __init__(self, fail_write: pb.Param) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: 58.0, pb.Param.OVERCURRENT: 80.0}
            self.pending: list[pb.Frame] = []
            self.fail_write: pb.Param | None = fail_write

        def push_status(self) -> None:
            self.pending.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if self.fail_write is not None and idx == self.fail_write:
                    self.fail_write = None
                    raise BusError("tx queue full")
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    # Subcase A: full pre-write BusError (0 WRITE_PARAMs sent) -> 0 state persisted when replies arrive at t=5.05
    clk1 = Clock()
    b1 = PreWriteFailBoard(fail_write=pb.Param.DISCHARGE_VOLTAGE)
    sf1 = tmp_path / "full_fail"
    mon1 = pb.Monitor(b1, pb.PowerSource.PACK, clk1.now, silence=3.0, overcurrent=20.0, state_file=sf1)
    clk1.time = 5.0
    b1.push_status()
    mon1.poll()  # READ_PARAMs sent, WRITE_PARAM(0x8003) raises BusError -> 0 writes sent
    assert b1.params == {pb.Param.DISCHARGE_VOLTAGE: 58.0, pb.Param.OVERCURRENT: 80.0}
    clk1.time = 5.05
    mon1.poll()  # READ_PARAM replies arrive while 0 writes went out
    assert mon1.key_cycle_owed is None
    assert not sf1.exists(), "must not persist phantom key-cycle obligation when 0 WRITE_PARAMs left the socket"
    # Retry at t=6.0 writes both and replies at t=6.05 persist both
    clk1.time = 6.0
    b1.push_status()
    mon1.poll()
    assert mon1.restarts == 1
    clk1.time = 6.05
    mon1.poll()
    assert mon1.key_cycle_owed is not None and sf1.exists()
    persisted1 = json.loads(sf1.read_text())
    assert set(persisted1) == {"clamp", "trip"}

    # Subcase B: partial write (0x8003 written, 0x8001 raises BusError) -> ONLY clamp persisted at t=5.05, trip at t=6.05
    clk2 = Clock()
    b2 = PreWriteFailBoard(fail_write=pb.Param.OVERCURRENT)
    sf2 = tmp_path / "partial_fail"
    mon2 = pb.Monitor(b2, pb.PowerSource.PACK, clk2.now, silence=3.0, overcurrent=20.0, state_file=sf2)
    clk2.time = 5.0
    b2.push_status()
    mon2.poll()  # 0x8003 written, 0x8001 raises BusError
    assert b2.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert b2.params[pb.Param.OVERCURRENT] == pytest.approx(80.0)
    clk2.time = 5.05
    mon2.poll()  # both replies arrive: clamp WAS written (persisted), trip was NOT written (not persisted)
    assert sf2.exists()
    persisted2_partial = json.loads(sf2.read_text())
    assert set(persisted2_partial) == {"clamp"}, f"unwritten trip must not be persisted yet: {persisted2_partial}"
    assert mon2.key_cycle_owed is not None and "58.0 V" in mon2.key_cycle_owed and "80 A" not in mon2.key_cycle_owed
    # Retry at t=6.0 writes 0x8001 and reply at t=6.05 merges trip
    clk2.time = 6.0
    b2.push_status()
    mon2.poll()
    clk2.time = 6.05
    mon2.poll()
    persisted2_full = json.loads(sf2.read_text())
    assert set(persisted2_full) == {"clamp", "trip"}
    assert "80 A" in (mon2.key_cycle_owed or "")


def test_monitor_new_silence_while_pre_write_reads_in_flight_preserves_obligation_and_readback_lost(tmp_path) -> None:
    """R12 NEON-R11-1: clearing _written_params on a new silence must NEVER drop key_cycle_owed or
    readback_lost for pre-write _reads whose WRITE_PARAMs already went out in the previous episode.
    Covers Variants 2a (replies arrive after new-silence status), 2b (replies dropped on wire ->
    readback_lost), and 2c (zero BusErrors with silence < READ_REPLY_TIMEOUT)."""
    from lowlevel.bus import BusError

    def status_at(v: float = 48.0) -> pb.Frame:
        return pb.status_frame(pb.Status(v, v, 0.0, 25.0, True, ()))

    def param_reply(param: pb.Param, value: float) -> pb.Frame:
        return pb.Frame((pb.Type.READ_PARAM << 24) | 0xFD, struct.pack("<HHf", int(param), 0, value))

    class FakeBus:
        def __init__(self, fail_indices: frozenset[int] = frozenset(), drop_reads: bool = False) -> None:
            self.clamp, self.trip, self.rx = 48.0, 80.0, []
            self.fail_indices, self.drop_reads, self.idx = set(fail_indices), drop_reads, 0

        def send(self, frame: pb.Frame) -> None:
            i = self.idx
            self.idx += 1
            if i in self.fail_indices:
                raise BusError(f"injected BusError at frame #{i}")
            kind = (frame.can_id >> 24) & 0x1F
            if kind in (pb.Type.READ_PARAM, pb.Type.WRITE_PARAM):
                param = int.from_bytes(frame.data[0:2], "little")
                if kind == pb.Type.READ_PARAM and not self.drop_reads:
                    val = self.clamp if param == pb.Param.DISCHARGE_VOLTAGE else self.trip
                    self.rx.append(param_reply(pb.Param(param), val))
                elif kind == pb.Type.WRITE_PARAM:
                    val = struct.unpack_from("<f", frame.data, 4)[0]
                    if param == pb.Param.DISCHARGE_VOLTAGE:
                        self.clamp = val
                    elif param == pb.Param.OVERCURRENT:
                        self.trip = val

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # Variant 2a (R20 NEON-R19-2 / R28 NEON-R27-2: live status authorizes retry at t=2.0 so _reads populate without
    # firing blindly into a silent bus, then a new >silence status arrives ahead of replies within READ_REPLY_TIMEOUT):
    # BusError on REMOTE_CONTROL (#5) after reads (#1,#2) & writes (#3,#4); new silence status ahead of replies
    sf_a = tmp_path / "var_2a"
    t_a = [0.0]
    bus_a = FakeBus(fail_indices=frozenset({0, 5}))
    mon_a = pb.Monitor(bus_a, pb.PowerSource.PACK, now=lambda: t_a[0], silence=0.5, overcurrent=20.0, state_file=sf_a)
    t_a[0] = 1.0
    bus_a.rx.append(status_at(48.0))
    mon_a.poll()
    t_a[0] = 2.0
    bus_a.rx.append(status_at(48.0))
    mon_a.poll()
    assert len(mon_a._reads) == 2 and all(len(q) == 1 and q[0].written for q in mon_a._reads.values())
    t_a[0] = 2.6
    bus_a.rx.insert(0, status_at(48.0))
    mon_a.poll()
    t_a[0] = 3.5
    bus_a.rx.append(status_at(48.0))
    mon_a.poll()
    t_a[0] = 3.6
    mon_a.poll()
    assert bus_a.clamp == pytest.approx(50.4) and bus_a.trip == pytest.approx(20.0)
    assert mon_a.key_cycle_owed is not None and "48.0 V" in mon_a.key_cycle_owed and "80 A" in mon_a.key_cycle_owed
    assert sf_a.exists() and set(json.loads(sf_a.read_text())) == {"clamp", "trip"}

    # Variant 2b: Same + pre-write replies dropped on wire -> readback_lost must fire for both 0x8003 and 0x8001
    sf_b = tmp_path / "var_2b"
    t_b = [0.0]
    bus_b = FakeBus(fail_indices=frozenset({0, 5}), drop_reads=True)
    mon_b = pb.Monitor(bus_b, pb.PowerSource.PACK, now=lambda: t_b[0], silence=0.5, overcurrent=20.0, state_file=sf_b)
    t_b[0] = 1.0
    bus_b.rx.append(status_at(48.0))
    mon_b.poll()
    t_b[0] = 2.0
    bus_b.rx.append(status_at(48.0))
    mon_b.poll()
    assert len(mon_b._reads) == 2 and all(len(q) == 1 and q[0].written for q in mon_b._reads.values())
    t_b[0] = 2.6
    bus_b.rx.append(status_at(48.0))
    mon_b.poll()
    t_b[0] = 3.05
    bus_b.drop_reads = False
    bus_b.rx.append(status_at(48.0))
    mon_b.poll()
    t_b[0] = 3.1
    mon_b.poll()
    rep_b = mon_b.report()
    assert mon_b.readback_lost is not None and "readback_lost" in rep_b
    assert "0x8003" in mon_b.readback_lost and "0x8001" in mon_b.readback_lost

    # Variant 2c: Zero BusErrors when silence < READ_REPLY_TIMEOUT (e.g. silence=0.5)
    sf_c = tmp_path / "var_2c"
    t_c = [0.0]
    bus_c = FakeBus()
    mon_c = pb.Monitor(bus_c, pb.PowerSource.PACK, now=lambda: t_c[0], silence=0.5, overcurrent=20.0, state_file=sf_c)
    t_c[0] = 1.0
    bus_c.rx.append(status_at(48.0))
    mon_c.poll()
    assert len(mon_c._reads) == 2 and all(len(q) == 1 and q[0].written for q in mon_c._reads.values())
    t_c[0] = 1.6
    bus_c.rx.insert(0, status_at(48.0))
    mon_c.poll()
    t_c[0] = 2.5
    mon_c.poll()
    t_c[0] = 2.6
    mon_c.poll()
    assert mon_c.key_cycle_owed is not None and "48.0 V" in mon_c.key_cycle_owed and "80 A" in mon_c.key_cycle_owed
    assert sf_c.exists() and set(json.loads(sf_c.read_text())) == {"clamp", "trip"}


def test_monitor_partial_write_retry_rereads_when_full_charge_changes(tmp_path, monkeypatch) -> None:
    """R12 NEON-R11-2 & CARBON-R11-2: Monitor._written_params must track the exact value written per
    Param so if full_charge changes across a partial-write BusError retry (battery_voltage crosses
    BENCH_MAX_INPUT = 49.0 V), _set_up_again() re-reads 0x8003 rather than skipping it — never
    silently dropping key_cycle_owed or wedging key-cycle-owed at a stale target."""
    from lowlevel.bus import BusError

    class SimBoard:
        def __init__(self, clamp: float, trip: float = 20.0) -> None:
            self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: clamp, pb.Param.OVERCURRENT: trip}
            self.pending: list[pb.Frame] = []
            self.fail_oc_once = True

        def push_status(self, v: float) -> None:
            self.pending.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                self.pending.append(pb.param_reply_frame(pb.Param(idx), self.params[idx]))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx == pb.Param.OVERCURRENT and self.fail_oc_once:
                    self.fail_oc_once = False
                    raise BusError("tx queue full")
                if idx in self.params:
                    self.params[idx] = struct.unpack_from("<f", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

    boot_file = tmp_path / "boot_id"
    boot_file.write_text("boot-1\n", encoding="utf-8")
    monkeypatch.setattr(pb, "BOOT_ID_PATH", boot_file)

    # Case 1 (NEON-R11-2 + CARBON-R16-1 + OPUS-R16-1): board starts at 50.4 V; sustained 50.0 V across
    # BENCH_REGEN_WINDOW confirms pack (writes 50.4 V -> no obligation, 0x8001 hits BusError); a mid-retry 48.0 V dip
    # WITHOUT silence MUST NOT downgrade 50.4 V -> 48.0 V; then AFTER a real >silence outage with 48.0 V bench supply,
    # re-setup writes 48.0 V and records the 50.4 -> 48.0 V obligation!
    t0 = [0.0]
    b0 = SimBoard(clamp=50.4)
    sf0 = tmp_path / "neon_r11_2"
    m0 = pb.Monitor(b0, pb.PowerSource.BENCH, lambda: t0[0], silence=3.0, overcurrent=20.0, state_file=sf0)
    for step_t in (4.0, 4.2, 4.4, 4.6, 4.8):
        t0[0] = step_t
        b0.push_status(50.0)
        m0.poll()
    t0[0] = 4.85
    m0.poll()
    assert m0.key_cycle_owed is None and not sf0.exists()
    t0[0] = 5.3
    b0.push_status(48.0)
    m0.poll()
    t0[0] = 5.9
    m0.poll()
    t0[0] = 6.0
    m0.poll()
    assert b0.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m0.setup_error is not None and "bench" in m0.setup_error
    # Genuine > silence outage: pack unplugged and 48.0 V bench supply plugged in (0.8 s continuous <=49 V confirms)
    for step_t in (9.5, 9.7, 9.9, 10.1, 10.3):
        t0[0] = step_t
        b0.push_status(48.0)
        m0.poll()
    t0[0] = 10.35
    m0.poll()
    assert b0.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m0.key_cycle_owed is not None and "50.4 V" in m0.key_cycle_owed and "48.0 V" in m0.key_cycle_owed
    assert sf0.exists() and json.loads(sf0.read_text())["clamp"]["wanted"] == pytest.approx(48.0)

    # Case 2 (CARBON-R11-2 Dir 1 + CARBON-R16-1): board starts at 48.0 V; sustained 49.5 V across BENCH_REGEN_WINDOW
    # writes 50.4 V (records wanted=50.4), 0x8001 fails; a mid-retry 48.0 V sag MUST keep 50.4 V latched; AFTER a real
    # >silence outage with 48.0 V bench supply, Monitor writes 48.0 V and reconciles wanted=48.0 so post-reboot ack clears!
    t1 = [0.0]
    b1 = SimBoard(clamp=48.0)
    b1.fail_oc_once = False
    sf1 = tmp_path / "carbon_dir1"
    m1 = pb.Monitor(b1, pb.PowerSource.BENCH, lambda: t1[0], silence=3.0, overcurrent=20.0, state_file=sf1)
    for step_t in (5.0, 5.2, 5.4, 5.6):
        t1[0] = step_t
        b1.push_status(49.5)
        m1.poll()
    b1.fail_oc_once = True
    t1[0] = 5.8
    b1.push_status(49.5)
    m1.poll()
    t1[0] = 5.85
    m1.poll()
    assert sf1.exists() and json.loads(sf1.read_text())["clamp"]["wanted"] == pytest.approx(50.4)
    t1[0] = 6.9
    b1.push_status(48.0)
    m1.poll()
    t1[0] = 6.95
    m1.poll()
    assert b1.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert json.loads(sf1.read_text())["clamp"]["wanted"] == pytest.approx(50.4)
    # Genuine > silence outage with 48.0 V bench supply confirms across 0.8 s and reconciles wanted back to 48.0 V
    for step_t in (10.5, 10.7, 10.9, 11.1, 11.3):
        t1[0] = step_t
        b1.push_status(48.0)
        m1.poll()
    t1[0] = 11.35
    m1.poll()
    assert b1.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert json.loads(sf1.read_text())["clamp"]["wanted"] == pytest.approx(48.0)
    boot_file.write_text("boot-2\n", encoding="utf-8")
    ack = pb.acknowledge_key_cycle(b1, lambda: t1[0], lambda _s: None, state_file=sf1)
    assert ack.clamp_volts == pytest.approx(48.0) and not sf1.exists()

    # Case 3 (CARBON-R11-2 Dir 2): board starts at 48.0 V; after 0.8 s continuous 48.0 V confirms at t=5.0
    # (writes 48.0 V -> no obligation), 0x8001 fails; sustained 49.5 V across BENCH_REGEN_WINDOW (no new silence!)
    # upgrades full_charge to 50.4 V -> retry MUST re-read 0x8003, write 50.4 V, set key_cycle_owed & persist wanted=50.4!
    t2 = [0.0]
    b2 = SimBoard(clamp=48.0)
    b2.fail_oc_once = False
    sf2 = tmp_path / "carbon_dir2"
    m2 = pb.Monitor(b2, pb.PowerSource.BENCH, lambda: t2[0], silence=3.0, overcurrent=20.0, state_file=sf2)
    for step_t in (4.2, 4.4, 4.6, 4.8):
        t2[0] = step_t
        b2.push_status(48.0)
        m2.poll()
    b2.fail_oc_once = True
    t2[0] = 5.0
    b2.push_status(48.0)
    m2.poll()
    t2[0] = 5.05
    m2.poll()
    assert m2.key_cycle_owed is None and not sf2.exists()
    for step_t in (5.2, 5.4, 5.6, 5.8, 6.0):
        t2[0] = step_t
        b2.push_status(49.5)
        m2.poll()
    t2[0] = 6.05
    m2.poll()
    assert b2.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m2.key_cycle_owed is not None and "50.4 V" in m2.key_cycle_owed
    assert sf2.exists() and json.loads(sf2.read_text())["clamp"]["wanted"] == pytest.approx(50.4)


def test_monitor_reconciles_stale_wanted_even_when_readback_reply_is_dropped(tmp_path, monkeypatch) -> None:
    """R13 CARBON-R12-1: when Monitor._set_up_again() succeeds in sending WRITE_PARAM for a new
    `wanted` that differs from an existing persisted key-cycle-owed record, the on-disk `wanted`
    must be reconciled immediately — even if the pre-write READ_PARAM reply is later dropped into
    `readback_lost` — so post-reboot acknowledge_key_cycle() never deadlocks on a false mismatch.
    Covers 50.4 -> 48.0 V, 48.0 -> 50.4 V, and 40 A -> 20 A."""
    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD

    class DropReadBus:
        def __init__(self, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.rx: list[pb.Frame] = []
            self.drop_reads = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def send(self, frame: pb.Frame) -> None:
            kind = (frame.can_id >> 24) & 0x1F
            if kind in (pb.Type.READ_PARAM, pb.Type.WRITE_PARAM):
                idx = struct.unpack_from("<H", frame.data, 0)[0]
                if idx not in pb.Param._value2member_map_:
                    return
                p = pb.Param(idx)
                if kind == pb.Type.READ_PARAM and not self.drop_reads:
                    fmt = "<H2xf" if p in pb.FLOAT_PARAMS else "<H2xI"
                    self.rx.append(pb.Frame(reply_id, struct.pack(fmt, idx, self.params[p])))
                elif kind == pb.Type.WRITE_PARAM:
                    fmt = "<f" if p in pb.FLOAT_PARAMS else "<I"
                    self.params[p] = struct.unpack_from(fmt, frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    st = lambda v: pb.status_frame(pb.Status(v, v, 0.5, 25.0, True, ()))  # noqa: E731
    boot_file = tmp_path / "boot_id"
    monkeypatch.setattr(pb, "BOOT_ID_PATH", boot_file)

    # Case 1 (50.4 V -> 48.0 V with dropped second READ_PARAM reply)
    boot_file.write_text("boot-1\n", encoding="utf-8")
    sf1, t1, bus1 = tmp_path / "c1", [0.0], DropReadBus(clamp=48.0)
    mon1 = pb.Monitor(bus1, pb.PowerSource.BENCH, lambda: t1[0], silence=3.0, overcurrent=20.0, state_file=sf1)
    bus1.rx.append(st(48.0))
    mon1.poll()
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        t1[0] = step_t
        bus1.rx.append(st(49.5))
        mon1.poll()  # sustained >49 V across BENCH_REGEN_WINDOW -> writes 50.4 V
    t1[0] = 5.85
    mon1.poll()  # READ reply 48.0 V -> persists wanted=50.4 V
    assert json.loads(sf1.read_text())["clamp"]["wanted"] == pytest.approx(50.4)
    bus1.drop_reads = True
    for step_t in (9.5, 9.7, 9.9, 10.1, 10.3):
        t1[0] = step_t
        bus1.rx.append(st(48.0))
        mon1.poll()  # normal 48.0 V confirms over 0.8 s -> writes 48.0 V, READ reply dropped
    bus1.drop_reads = False
    t1[0] = 11.4
    mon1.poll()  # readback_lost set, yet persisted wanted MUST already be reconciled to 48.0 V!
    assert mon1.readback_lost is not None and "0x8003" in mon1.readback_lost
    assert json.loads(sf1.read_text())["clamp"]["wanted"] == pytest.approx(48.0)
    boot_file.write_text("boot-2\n", encoding="utf-8")
    ack1 = pb.acknowledge_key_cycle(bus1, lambda: t1[0], lambda _s: None, state_file=sf1)
    assert ack1.clamp_volts == pytest.approx(48.0) and not sf1.exists()

    # Case 2 (48.0 V -> 50.4 V with dropped second READ_PARAM reply)
    boot_file.write_text("boot-3\n", encoding="utf-8")
    sf2, t2, bus2 = tmp_path / "c2", [0.0], DropReadBus(clamp=50.4)
    mon2 = pb.Monitor(bus2, pb.PowerSource.BENCH, lambda: t2[0], silence=3.0, overcurrent=20.0, state_file=sf2)
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        t2[0] = step_t
        bus2.rx.append(st(48.0))
        mon2.poll()  # confirms 48.0 V over 0.8 s -> writes 48.0 V over 50.4 V
    t2[0] = 5.85
    mon2.poll()  # persists wanted=48.0 V
    assert json.loads(sf2.read_text())["clamp"]["wanted"] == pytest.approx(48.0)
    bus2.drop_reads = True
    for step_t in (9.0, 9.2, 9.4, 9.6, 9.8):
        t2[0] = step_t
        bus2.rx.append(st(49.5))
        mon2.poll()  # sustained >49 V across BENCH_REGEN_WINDOW -> writes 50.4 V, READ reply dropped
    bus2.drop_reads = False
    t2[0] = 10.9
    mon2.poll()
    assert mon2.readback_lost is not None and "0x8003" in mon2.readback_lost
    assert json.loads(sf2.read_text())["clamp"]["wanted"] == pytest.approx(50.4)
    boot_file.write_text("boot-4\n", encoding="utf-8")
    ack2 = pb.acknowledge_key_cycle(bus2, lambda: t2[0], lambda _s: None, state_file=sf2)
    assert ack2.clamp_volts == pytest.approx(50.4) and not sf2.exists()

    # Case 3 (OVERCURRENT stale 40 A -> 20 A with dropped READ_PARAM reply)
    boot_file.write_text("boot-5\n", encoding="utf-8")
    sf3, t3, bus3 = tmp_path / "c3", [0.0], DropReadBus(clamp=48.0, trip=20.0)
    pb.record_key_cycle_owed(trip=(20.0, 40.0, "stale 40 A"), state_file=sf3)
    mon3 = pb.Monitor(bus3, pb.PowerSource.BENCH, lambda: t3[0], silence=3.0, overcurrent=20.0, state_file=sf3)
    bus3.drop_reads = True
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        t3[0] = step_t
        bus3.rx.append(st(48.0))
        mon3.poll()
    bus3.drop_reads = False
    t3[0] = 6.9
    mon3.poll()
    assert json.loads(sf3.read_text())["trip"]["wanted"] == pytest.approx(20.0)
    boot_file.write_text("boot-6\n", encoding="utf-8")
    ack3 = pb.acknowledge_key_cycle(bus3, lambda: t3[0], lambda _s: None, state_file=sf3)
    assert ack3.trip_amps == pytest.approx(20.0) and not sf3.exists()


def test_inspect_state_rejects_out_of_range_wanted_and_oversized_files(tmp_path) -> None:
    """R13 CARBON-R12-2: _inspect_state() must reject out-of-range finite `wanted` values
    (outside VOLTS_RANGE for clamp / OVERCURRENT_RANGE for trip) AND regular files > 16384 bytes
    as recoverable corrupt (so `--reset-corrupt` recovers cleanly instead of Catch-22 deadlocking),
    and record_key_cycle_owed() must enforce the same range bounds."""
    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD
    clk = Clock()

    class GoodBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.off_window: tuple[float, float] | None = None

        def send(self, frame: pb.Frame) -> None:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                val = 48.0 if idx == pb.Param.DISCHARGE_VOLTAGE else 20.0
                self.rx.append(pb.Frame(reply_id, struct.pack("<H2xf", idx, val)))

        def receive(self) -> list[pb.Frame]:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                self.rx.clear()
                return []
            out, self.rx = self.rx, []
            return out

    # 1) Out-of-range wanted in clamp and trip -> corrupt (recoverable=True) and recoverable via --reset-corrupt
    for payload in (
        {"clamp": {"reason": "corrupt", "wanted": 999.0}},
        {"clamp": {"reason": "corrupt", "wanted": 0.0}},
        {"clamp": {"reason": "corrupt", "wanted": -5.0}},
        {"trip": {"reason": "corrupt", "wanted": 99.0}},
        {"trip": {"reason": "corrupt", "wanted": 5.0}},
    ):
        sf = tmp_path / "oor-state"
        sf.write_text(json.dumps(payload), encoding="utf-8")
        data, err, recoverable = pb._inspect_state(sf)
        assert data is None and err is not None and "--reset-corrupt" in err and recoverable is True, payload

        # Both two-step stage_corrupt_key_cycle_recovery() and --wait-cycle --reset-corrupt work cleanly
        bus = GoodBus()
        clamp_v, trip_a = pb.stage_corrupt_key_cycle_recovery(bus, clk.now, clk.sleep, state_file=sf)
        assert clamp_v == pytest.approx(48.0) and trip_a == pytest.approx(20.0)
        staged = json.loads(sf.read_text(encoding="utf-8"))
        assert staged["clamp"]["wanted"] == pytest.approx(48.0) and staged["trip"]["wanted"] == pytest.approx(20.0)

        sf.write_text(json.dumps(payload), encoding="utf-8")
        bus.off_window = (clk.time + 0.3, clk.time + 5.8)
        ack = pb.acknowledge_key_cycle(
            bus, clk.now, clk.sleep, state_file=sf, reset_corrupt=True, wait_for_cycle=True
        )
        assert ack.had_record and not sf.exists()

    # 2) record_key_cycle_owed() rejects out-of-range wanted
    sf_rec = tmp_path / "rec-oor"
    for bad_clamp in (0.0, 14.9, 70.1, 999.0):
        with pytest.raises(ValueError, match="wanted"):
            pb.record_key_cycle_owed(clamp=(48.0, bad_clamp, "bad"), state_file=sf_rec)
    for bad_trip in (0.0, 9.9, 80.1, 999.0):
        with pytest.raises(ValueError, match="wanted"):
            pb.record_key_cycle_owed(trip=(20.0, bad_trip, "bad"), state_file=sf_rec)
    assert not sf_rec.exists()

    # 3) > 16384-byte regular files (including VALID >16384-byte JSON) -> recoverable corrupt naming size cap
    big = tmp_path / "big-state"
    prefix = '{"clamp": {"reason": "r", "wanted": 48.0}}'
    big.write_text(prefix + (" " * (16384 - len(prefix))) + "CORRUPT_TAIL", encoding="utf-8")
    assert big.stat().st_size > 16384
    b_data, b_err, b_rec = pb._inspect_state(big)
    assert (
        b_data is None
        and b_err is not None
        and "exceeds 16384 bytes" in b_err
        and "--reset-corrupt" in b_err
        and b_rec is True
    )
    # Trailing corruption starting past byte 16385 (bytes 0..16384 are valid JSON + spaces) must still reject
    big_past = tmp_path / "big-past-16385"
    big_past.write_text(prefix + (" " * (16385 - len(prefix))) + "CORRUPT_TAIL", encoding="utf-8")
    assert big_past.stat().st_size > 16385
    bp_data, bp_err, bp_rec = pb._inspect_state(big_past)
    assert (
        bp_data is None
        and bp_err is not None
        and "exceeds 16384 bytes" in bp_err
        and "--reset-corrupt" in bp_err
        and bp_rec is True
    )
    # Valid 16385-byte JSON (whitespace-padded) and valid >16 KB string payload MUST fail if _MAX_STATE_BYTES is removed
    for name, content in (
        ("valid-16385-ws", prefix + (" " * (16385 - len(prefix)))),
        ("valid-17k-str", json.dumps({"clamp": {"reason": "r" * 17000, "wanted": 48.0}})),
    ):
        valid_big = tmp_path / name
        valid_big.write_text(content, encoding="utf-8")
        assert valid_big.stat().st_size > 16384
        assert isinstance(json.loads(content), dict), "test fixture must be valid JSON"
        vb_data, vb_err, vb_rec = pb._inspect_state(valid_big)
        assert (
            vb_data is None
            and vb_err is not None
            and "exceeds 16384 bytes" in vb_err
            and "--reset-corrupt" in vb_err
            and vb_rec is True
        ), name
    # Exact 16384-byte valid JSON still parses cleanly
    exact = tmp_path / "exact-16k"
    exact.write_text(prefix + (" " * (16384 - len(prefix))), encoding="utf-8")
    assert exact.stat().st_size == 16384
    e_data, e_err, e_rec = pb._inspect_state(exact)
    assert e_data is not None and e_err is None and e_rec is False

    # 4) R14 OPUS-R13-2: huge JSON integers (309..4300 digits) in wanted or stored must NOT raise OverflowError
    huge_int = "9" * 400
    for raw_huge in (
        f'{{"clamp": {{"reason": "corrupt", "wanted": {huge_int}}}}}',
        f'{{"clamp": {{"reason": "corrupt", "wanted": -{huge_int}}}}}',
        f'{{"trip": {{"reason": "corrupt", "wanted": {huge_int}}}}}',
        f'{{"clamp": {{"reason": "corrupt", "wanted": 48.0, "stored": {huge_int}}}}}',
        f'{{"trip": {{"reason": "corrupt", "wanted": 20.0, "stored": {huge_int}}}}}',
    ):
        sf_huge = tmp_path / "huge-int-state"
        sf_huge.write_text(raw_huge, encoding="utf-8")
        h_data, h_err, h_rec = pb._inspect_state(sf_huge)
        assert h_data is None and h_err is not None and "--reset-corrupt" in h_err and h_rec is True
        loaded_err = pb.load_key_cycle_owed(state_file=sf_huge)
        assert loaded_err is not None and "--reset-corrupt" in loaded_err
        mon_huge = pb.Monitor(GoodBus(), pb.PowerSource.BENCH, clk.now, silence=3.0, overcurrent=20.0, state_file=sf_huge)
        assert mon_huge.key_cycle_owed is not None and "--reset-corrupt" in mon_huge.key_cycle_owed
        bus_h = GoodBus()
        bus_h.off_window = (clk.time + 0.3, clk.time + 5.8)
        ack_h = pb.acknowledge_key_cycle(
            bus_h, clk.now, clk.sleep, state_file=sf_huge, reset_corrupt=True, wait_for_cycle=True
        )
        assert ack_h.had_record and not sf_huge.exists()
    with pytest.raises(ValueError, match="finite"):
        pb.record_key_cycle_owed(clamp=(10**400, 48.0, "bad"), state_file=tmp_path / "rec-huge")
    with pytest.raises(ValueError, match="finite"):
        pb.record_key_cycle_owed(trip=(20.0, 10**400, "bad"), state_file=tmp_path / "rec-huge")


@pytest.mark.parametrize("auto_report_survives", [False, True])
@pytest.mark.parametrize("restart_duration", [0.1, 0.5, 1.0, 2.0])
def test_monitor_detects_short_restarts_with_production_constants(
    tmp_path, auto_report_survives: bool, restart_duration: float
) -> None:
    """R13 OPUS-R12-1: Monitor with production constants (silence=LIMITS.battery_timeout=3.0,
    query_after=LIMITS.battery_query_after=2.2) must detect short 0.1..2.0 s power-board restarts
    both when auto-report turns off after restart AND when auto-report stays on, rewriting 20 A
    trip, full-charge clamp, REMOTE_CONTROL=1, and auto_report(True), blocking via setup_pending()
    until pre-write read-backs arrive, and recording key_cycle_owed."""
    from lowlevel.safety import LIMITS

    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD

    class VolatileBoard:
        def __init__(self) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.auto_report = True
            self.rx: list[pb.Frame] = []
            self.off_until: float | None = None
            self.now_t = 0.0

        def trigger_restart(self, duration: float) -> None:
            self.off_until = self.now_t + duration

        def tick(self, t: float, emit_periodic: bool) -> None:
            self.now_t = t
            if self.off_until is not None:
                if t < self.off_until:
                    self.rx.clear()
                    return
                # Came back from restart: volatile registers revert to factory defaults
                self.off_until = None
                self.params[pb.Param.DISCHARGE_VOLTAGE] = 54.0
                self.params[pb.Param.OVERCURRENT] = 80.0
                self.params[pb.Param.REMOTE_CONTROL] = 0
                self.auto_report = auto_report_survives
            if emit_periodic and self.auto_report:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            if self.off_until is not None and self.now_t < self.off_until:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                p = pb.Param(idx)
                fmt = "<H2xf" if p in pb.FLOAT_PARAMS else "<H2xI"
                self.rx.append(pb.Frame(reply_id, struct.pack(fmt, idx, self.params[p])))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                p = pb.Param(idx)
                fmt = "<f" if p in pb.FLOAT_PARAMS else "<I"
                self.params[p] = struct.unpack_from(fmt, frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            if self.off_until is not None and self.now_t < self.off_until:
                self.rx.clear()
                return []
            out, self.rx = self.rx, []
            return out

    board = VolatileBoard()
    sf = tmp_path / f"short-{auto_report_survives}-{restart_duration}"
    mon = pb.Monitor(
        board,
        pb.PowerSource.BENCH,
        lambda: board.now_t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf,
    )

    saw_setup_pending = False
    first_restart_t: float | None = None
    last_emit = -1.0
    dt = 0.02
    for step in range(int(20.0 / dt)):
        t = round(step * dt, 6)
        if step == int(3.02 / dt):
            board.trigger_restart(restart_duration)
        emit = t - last_emit >= 1.0 - 1e-9
        if emit:
            last_emit = t
        board.tick(t, emit_periodic=emit)
        mon.poll()
        if mon.restarts == 1 and first_restart_t is None:
            first_restart_t = t
        if mon.restarts == 1 and mon.setup_pending() is not None:
            saw_setup_pending = True

    assert mon.restarts == 1
    if not auto_report_survives:
        assert first_restart_t is not None and first_restart_t < pb.VERIFY_EVERY - 1.0, (
            f"auto-report-off restart must be caught by _queried_replies before VERIFY_EVERY, got t={first_restart_t}"
        )
    assert saw_setup_pending, "setup_pending() must be non-null until pre-write read-backs arrive"
    assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert board.params[pb.Param.REMOTE_CONTROL] == 1
    assert board.auto_report is True
    assert mon.key_cycle_owed is not None
    assert "54.0 V" in mon.key_cycle_owed and "80 A" in mon.key_cycle_owed
    assert mon.setup_pending() is None


def test_monitor_detects_short_restart_with_persistent_params_via_queried_replies(tmp_path) -> None:
    """R14 CARBON-R13-3 / OPUS-R13-4 (M10): on a board whose parameter registers persist across a short
    restart (0x8003/0x8001/0x6004 still match expected values) while runtime auto-report resets to False,
    ONLY `_queried_replies >= 2` detects the restart and restores auto-report before VERIFY_EVERY (10.0 s).
    A single dropped report causing one queried reply must NOT trigger a spurious restart."""
    from lowlevel.safety import LIMITS

    class PersistentParamBoard:
        def __init__(self) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.auto_report = True
            self.rx: list[pb.Frame] = []
            self.off_until: float | None = None
            self.now_t = 0.0

        def trigger_restart(self, duration: float) -> None:
            self.off_until = self.now_t + duration

        def tick(self, t: float, emit_periodic: bool) -> None:
            self.now_t = t
            if self.off_until is not None:
                if t < self.off_until:
                    self.rx.clear()
                    return
                # Came back from restart: flash params persist unchanged, only runtime auto_report resets to False
                self.off_until = None
                self.auto_report = False
            if emit_periodic and self.auto_report:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            if self.off_until is not None and self.now_t < self.off_until:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                fmt = "<f" if p in pb.FLOAT_PARAMS else "<I"
                self.params[p] = struct.unpack_from(fmt, frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            if self.off_until is not None and self.now_t < self.off_until:
                self.rx.clear()
                return []
            out, self.rx = self.rx, []
            return out

    # Part A: one queried reply followed by a resumed unsolicited report does NOT trigger a restart
    board_a = PersistentParamBoard()
    mon_a = pb.Monitor(
        board_a,
        pb.PowerSource.BENCH,
        lambda: board_a.now_t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=tmp_path / "single-query",
    )
    board_a.tick(0.0, emit_periodic=True)
    mon_a.poll()
    # Quiet until 2.3 s -> triggers 1 query_status()
    board_a.tick(2.3, emit_periodic=False)
    mon_a.poll()
    board_a.tick(2.32, emit_periodic=False)
    mon_a.poll()  # receives 1 queried reply
    # Unsolicited report resumes -> resets _queried_replies to 0
    board_a.tick(2.5, emit_periodic=True)
    mon_a.poll()
    assert mon_a.restarts == 0 and mon_a._queried_replies == 0

    # Part B: 0.5 s restart drops auto_report=False while keeping 48.0 V / 20 A / 1 intact; caught < 9.0 s (< VERIFY_EVERY)
    board = PersistentParamBoard()
    mon = pb.Monitor(
        board,
        pb.PowerSource.BENCH,
        lambda: board.now_t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=tmp_path / "persistent-short",
    )
    dt = 0.02
    last_emit = -1.0
    for step in range(int(9.0 / dt)):
        t = round(step * dt, 6)
        if step == int(1.02 / dt):
            board.trigger_restart(0.5)
        emit = t - last_emit >= 0.5 - 1e-9
        if emit:
            last_emit = t
        board.tick(t, emit_periodic=emit)
        mon.poll()

    assert mon.restarts == 1, "two consecutive queried replies must detect auto-report-off restart before VERIFY_EVERY"
    assert board.auto_report is True
    assert mon.key_cycle_owed is None
    assert mon.setup_error is None
    assert mon.setup_pending() is None


def test_monitor_verify_ignores_bench_regen_spikes_but_catches_real_reversions(tmp_path) -> None:
    """R14 CARBON-R13-1 & OPUS-R13-1: periodic VERIFY_EVERY probes on a healthy BENCH Monitor must compare
    0x8003 against the active configured clamp, NOT recompute from instantaneous battery_voltage. Normal
    49.1..54.0 V arm-braking regen spikes (both single 4 ms 49.2 V and 300 ms 51.0 V / 54.0 V bursts) across
    t = 10.0 s / 20.0 s must send zero writes, increment zero restarts, set no setup_error/setup_pending,
    record no key-cycle-owed, and keep SafeRobot in Mode.RUNNING. Genuine short reversions and post-silence
    pack-plugged events must still be caught cleanly."""
    from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class HealthyBenchBoard:
        def __init__(self, delay_replies: bool = False) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.delay_replies = delay_replies
            self.rx: list[pb.Frame] = []
            self.next_rx: list[pb.Frame] = []
            self.writes: list[tuple[str, float]] = []

        def advance_delay(self) -> None:
            if self.next_rx:
                self.rx.extend(self.next_rx)
                self.next_rx = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                reply = pb.param_reply_frame(p, self.params[p])
                (self.next_rx if self.delay_replies else self.rx).append(reply)
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                self.writes.append((p.name, round(float(val), 2)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # Case 1: Single 4 ms 49.2 V spike exactly at t = 10.000 s (both same-tick and next-tick delayed replies)
    for delay_replies in (False, True):
        sf = tmp_path / f"spike-4ms-{delay_replies}"
        t = [0.0]
        bus = HealthyBenchBoard(delay_replies=delay_replies)
        mon = pb.Monitor(
            bus,
            pb.PowerSource.BENCH,
            lambda clock=t: clock[0],
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=LIMITS.branch_overcurrent_stand,
            state_file=sf,
        )
        for step in range(1, 2500):
            t[0] = round(step * 0.004, 6)
            bus.advance_delay()
            bus.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.5, 30.0, True, ())))
            mon.poll()
            mon.poll()
        for tick_t, volts in ((10.000, 49.2), (10.004, 48.0), (10.008, 48.0), (10.012, 48.0)):
            t[0] = tick_t
            bus.advance_delay()
            bus.rx.append(pb.status_frame(pb.Status(volts, volts, 0.0, 30.0, True, ())))
            mon.poll()
            mon.poll()
            rep = mon.report()
            assert rep["setup_error"] is None, (delay_replies, tick_t, rep)
            assert rep["key_cycle_owed"] is None, (delay_replies, tick_t, rep)
        assert bus.writes == []
        assert mon.restarts == 0
        assert bus.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
        assert not sf.exists()

    # Case 2: 300 ms 51.0 V braking burst spanning t = 10.0 s AND 54.0 V burst spanning t = 20.0 s with SafeRobot RUNNING
    sf_run = tmp_path / "regen-300ms"
    t_run = [0.0]
    bus_run = HealthyBenchBoard()
    mon_run = pb.Monitor(
        bus_run,
        pb.PowerSource.BENCH,
        lambda: t_run[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_run,
    )

    sim = SimRobot(body=STAND)
    sim.now = lambda: t_run[0]  # type: ignore[method-assign]
    sim.read_imu = lambda: ImuSample(t_run[0], (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # type: ignore[method-assign]
    sim.battery = lambda: None if (rep := mon_run.poll()) is None else BatteryReading(rep.status.battery_voltage, rep.time)  # type: ignore[method-assign]
    sim.motor_power = lambda: None if (rep := mon_run.poll()) is None else MotorPowerReading(rep.status.motor_power_on, rep.time)  # type: ignore[method-assign]
    sim.board_report = mon_run.report  # type: ignore[method-assign]

    bus_run.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.5, 30.0, True, ())))
    mon_run.poll()
    robot = SafeRobot(sim)
    robot.balancing = False
    robot.start()
    assert robot.reset() is None
    assert robot.supervisor.mode is Mode.RUNNING
    for step in range(1, 5200):  # 20.8 s at 250 Hz (covers both t = 10.0 s and t = 20.0 s verify probes)
        t_run[0] = round(step * 0.004, 6)
        if 9.900 <= t_run[0] <= 10.200:
            volts = 51.0
        elif 19.900 <= t_run[0] <= 20.200:
            volts = 54.0
        else:
            volts = 48.0
        bus_run.rx.append(pb.status_frame(pb.Status(volts, volts, 0.0, 30.0, True, ())))
        robot.read()
        robot.command({})
        assert robot.supervisor.mode is Mode.RUNNING, f"false trip at t={t_run[0]}: {robot.supervisor.reason}"
    assert bus_run.writes == []
    assert mon_run.restarts == 0
    assert mon_run.setup_error is None
    assert mon_run.key_cycle_owed is None
    assert not sf_run.exists()
    assert bus_run.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)

    # Case 3: Genuine register reversion (0x8003 -> 50.4 V, 0x8001 -> 40 A) while auto-report stays on is STILL caught
    sf_rev = tmp_path / "real-reversion"
    t_rev = [0.0]
    bus_rev = HealthyBenchBoard()
    mon_rev = pb.Monitor(
        bus_rev,
        pb.PowerSource.BENCH,
        lambda: t_rev[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_rev,
    )
    for step in range(1, 2800):
        t_rev[0] = round(step * 0.004, 6)
        if step == 1000:
            bus_rev.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
            bus_rev.params[pb.Param.OVERCURRENT] = 40.0
        bus_rev.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.5, 30.0, True, ())))
        mon_rev.poll()
    assert mon_rev.restarts == 1
    assert bus_rev.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert bus_rev.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert mon_rev.key_cycle_owed is not None
    assert "50.4 V" in mon_rev.key_cycle_owed and "40 A" in mon_rev.key_cycle_owed

    # Case 4: Post-silence pack plugged while BENCH-configured -> baseline trip/RF-off immediate, clamp blocked
    # during BENCH_REGEN_WINDOW, then writes 50.4 V, sets setup_error, and stays latched even as the pack sags
    sf_pack = tmp_path / "pack-post-silence"
    t_pack = [0.0]
    bus_pack = HealthyBenchBoard()
    mon_pack = pb.Monitor(
        bus_pack,
        pb.PowerSource.BENCH,
        lambda: t_pack[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_pack,
    )
    t_pack[0] = 5.0  # > silence (3.0 s)
    bus_pack.rx.append(pb.status_frame(pb.Status(50.5, 50.5, 0.5, 30.0, True, ())))
    mon_pack.poll()
    assert mon_pack.restarts == 0 and [w for w in bus_pack.writes if w[0] == "DISCHARGE_VOLTAGE"] == []
    assert bus_pack.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and bus_pack.params[pb.Param.REMOTE_CONTROL] == 1
    assert mon_pack.setup_error is not None and "bench" in mon_pack.setup_error
    for step_t in (5.2, 5.4, 5.6, 5.8):
        t_pack[0] = step_t
        bus_pack.rx.append(pb.status_frame(pb.Status(50.5, 50.5, 0.5, 30.0, True, ())))
        mon_pack.poll()
    assert mon_pack.restarts == 1
    assert bus_pack.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert mon_pack.setup_error is not None and "bench" in mon_pack.setup_error
    # Over the next 15 s (past VERIFY_EVERY), even if the pack sags to 48.8 V, verify must NOT clear setup_error or write 48.0 V
    for step in range(1, 30):
        t_pack[0] = round(5.8 + step * 0.5, 6)
        volts = 50.5 if step < 15 else 48.8
        bus_pack.rx.append(pb.status_frame(pb.Status(volts, volts, 0.5, 30.0, True, ())))
        mon_pack.poll()
    assert mon_pack.restarts == 1
    assert bus_pack.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert mon_pack.setup_error is not None and "bench" in mon_pack.setup_error


def test_invalid_param_reply_diagnosed_in_ack_and_caught_by_monitor_verify(tmp_path) -> None:
    """R14 OPUS-R13-3: a real board READ_PARAM reply holding erased flash (0xFFFFFFFF -> NaN) or an
    out-of-range value (75.0 V / 85.0 A) must produce the 'non-finite or outside' refusal in
    acknowledge_key_cycle() (not misleading 'no reply') AND be caught as a mismatch by Monitor periodic
    verify, while local SocketCAN echoes of read_param() are still ignored."""
    from lowlevel.safety import LIMITS

    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID

    class RawInvalidBoard:
        def __init__(self, clamp_raw: bytes, trip_raw: bytes) -> None:
            self.raw: dict[pb.Param, bytes] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp_raw,
                pb.Param.OVERCURRENT: trip_raw,
                pb.Param.REMOTE_CONTROL: struct.pack("<I", 1),
            }
            self.rx: list[pb.Frame] = []
            self.writes: list[pb.Param] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                # Echo the outgoing request ahead of the real board reply
                self.rx.append(pb.read_param(p))
                self.rx.append(pb.Frame(reply_id, struct.pack("<H2x", p) + self.raw[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.writes.append(p)
                self.raw[p] = frame.data[4:8]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) acknowledge_key_cycle() reports 'non-finite or outside' rather than 'no reply'
    sf = tmp_path / "ack-invalid"
    pb.record_key_cycle_owed(clamp=(50.4, 48.0, "clamp owed"), trip=(80.0, 20.0, "trip owed"), state_file=sf)
    clk = Clock()
    for bad_clamp, bad_trip, expected_phrase in (
        (b"\xff\xff\xff\xff", struct.pack("<f", 20.0), "full-charge readback"),
        (struct.pack("<f", 75.0), struct.pack("<f", 20.0), "full-charge readback"),
        (struct.pack("<f", 48.0), struct.pack("<f", 85.0), "overcurrent readback"),
    ):
        board = RawInvalidBoard(bad_clamp, bad_trip)
        with pytest.raises(pb.PowerSetupRefused) as exc_info:
            pb.acknowledge_key_cycle(board, clk.now, clk.sleep, state_file=sf)
        msg = str(exc_info.value)
        assert "non-finite or outside" in msg and expected_phrase in msg and "no reply" not in msg
        assert sf.exists()

    # 2) Monitor periodic verify catches erased-flash / out-of-range registers mid-run, re-sets up,
    #    persists valid strict RFC-8259 JSON key-cycle-owed (omitting "stored"), blocks SafeRobot,
    #    and does NOT fall into advisory readback_lost (R15 NEON-R14-1 / CARBON-R14-1).
    from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
    from lowlevel.safety import SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    for name, bad_param, bad_bytes, state_key in (
        ("erased-clamp", pb.Param.DISCHARGE_VOLTAGE, b"\xff\xff\xff\xff", "clamp"),
        ("oor-clamp", pb.Param.DISCHARGE_VOLTAGE, struct.pack("<f", 75.0), "clamp"),
        ("oor-trip", pb.Param.OVERCURRENT, struct.pack("<f", 85.0), "trip"),
    ):
        board = RawInvalidBoard(struct.pack("<f", 48.0), struct.pack("<f", 20.0))
        t = [0.0]
        sf_case = tmp_path / name
        mon = pb.Monitor(
            board,
            pb.PowerSource.BENCH,
            lambda clock=t: clock[0],
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=LIMITS.branch_overcurrent_stand,
            state_file=sf_case,
        )
        sim = SimRobot(body=STAND)
        sim.now = lambda clock=t: clock[0]  # type: ignore[method-assign]
        sim.read_imu = lambda clock=t: ImuSample(clock[0], (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # type: ignore[method-assign]
        sim.battery = lambda m=mon: None if (rep := m.poll()) is None else BatteryReading(rep.status.battery_voltage, rep.time)  # type: ignore[method-assign]
        sim.motor_power = lambda m=mon: None if (rep := m.poll()) is None else MotorPowerReading(rep.status.motor_power_on, rep.time)  # type: ignore[method-assign]
        sim.board_report = mon.report  # type: ignore[method-assign]
        board.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        mon.poll()
        robot = SafeRobot(sim)
        robot.balancing = False
        robot.start()
        assert robot.reset() is None
        for step in range(1, 60):
            t[0] = round(step * 0.2, 6)
            if step == 25:
                board.raw[bad_param] = bad_bytes
            board.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            robot.read()
            robot.command({})
        assert mon.restarts == 1, f"{name}: verify must catch invalid register"
        assert pb.Param.DISCHARGE_VOLTAGE in board.writes and pb.Param.OVERCURRENT in board.writes
        assert mon.readback_lost is None, f"{name}: valid board reply must not latch readback_lost"
        assert mon.key_cycle_owed is not None, f"{name}: invalid pre-write reply must owe key cycle"
        assert sf_case.exists(), f"{name}: key-cycle-owed must be persisted to disk"
        parsed = json.loads(sf_case.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
        inspected, err, rec = pb._inspect_state(sf_case)
        assert inspected == parsed and err is None and rec is False
        assert state_key in parsed and "stored" not in parsed[state_key]
        assert robot.board_block() is not None and robot.reset() is not None, f"{name}: SafeRobot must stay blocked"


def test_monitor_ignores_local_read_param_echo_and_enforces_timeout_invariant(tmp_path) -> None:
    """R13 OPUS-R12-2 & OPUS-R12-3: Monitor with an in-flight pre-write READ_PARAM receiving a
    local-socket echo of read_param() ahead of the real board reply must NOT fabricate a 0.0 V /
    0 A key_cycle_owed obligation, and READ_REPLY_TIMEOUT <= QUERY_EVERY must hold."""
    assert pb.READ_REPLY_TIMEOUT <= pb.QUERY_EVERY
    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | 0xFD

    class EchoMonitorBus:
        def __init__(self) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                p = pb.Param(idx)
                # Local SocketCAN loopback echo of the outgoing request arrives BEFORE the real board reply
                self.rx.append(pb.read_param(p))
                fmt = "<H2xf" if p in pb.FLOAT_PARAMS else "<H2xI"
                self.rx.append(pb.Frame(reply_id, struct.pack(fmt, idx, self.params[p])))
            elif kind == pb.Type.WRITE_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                if idx in pb.Param._value2member_map_:
                    p = pb.Param(idx)
                    fmt = "<f" if p in pb.FLOAT_PARAMS else "<I"
                    self.params[p] = struct.unpack_from(fmt, frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    t = [0.0]
    bus = EchoMonitorBus()
    sf = tmp_path / "echo-mon"
    mon = pb.Monitor(bus, pb.PowerSource.BENCH, lambda: t[0], silence=3.0, overcurrent=20.0, state_file=sf)
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        t[0] = step_t
        bus.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
        mon.poll()
    t[0] = 5.81
    mon.poll()
    assert mon.restarts == 1
    assert mon.key_cycle_owed is None and not sf.exists()
    assert mon.readback_lost is None and mon.setup_pending() is None

    # Also exercise periodic verify-probe edge cases: BusError on send, dropped verify reply expiring
    # cleanly without readback_lost, and an echo queued ahead of a real verify reply (no false restart).
    from lowlevel.bus import BusError

    t_v = [0.0]

    class VerifyEdgeBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.fail_next_send = True
            self.drop_next_reads = True

        def send(self, frame: pb.Frame) -> None:
            if self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            if frame.can_id >> 24 == pb.Type.READ_PARAM:
                if self.drop_next_reads:
                    return
                idx = struct.unpack_from("<H", frame.data)[0]
                p = pb.Param(idx)
                val: float | int = (
                    48.0 if p is pb.Param.DISCHARGE_VOLTAGE else (20.0 if p is pb.Param.OVERCURRENT else 1)
                )
                self.rx.append(pb.read_param(p))
                self.rx.append(pb.param_reply_frame(p, val))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    vbus = VerifyEdgeBus()
    vmon = pb.Monitor(
        vbus, pb.PowerSource.BENCH, lambda: t_v[0], silence=3.0, overcurrent=20.0, state_file=tmp_path / "vmon"
    )
    st = pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ()))
    # t=10.0: verify probe hits BusError -> ignored without setup_error or restarts
    for step_t in (1.0, 3.0, 5.0, 7.0, 9.0, 10.0):
        t_v[0] = step_t
        vbus.rx.append(st)
        vmon.poll()
    assert vmon.restarts == 0 and vmon.setup_error is None
    # t=20.0: verify reads sent and dropped -> expire cleanly at t=21.5 without readback_lost
    for step_t in (12.0, 14.0, 16.0, 18.0, 20.0, 21.5):
        t_v[0] = step_t
        vbus.rx.append(st)
        vmon.poll()
    assert vmon.restarts == 0 and vmon.readback_lost is None and not vmon._verify_reads
    # t=30.0: verify reads answered with request echoes ahead of real replies -> all match, 0 restarts
    vbus.drop_next_reads = False
    for step_t in (23.0, 25.0, 27.0, 29.0, 30.0, 30.02):
        t_v[0] = step_t
        vbus.rx.append(st)
        vmon.poll()
    assert vmon.restarts == 0 and vmon.key_cycle_owed is None and not vmon._verify_reads


def test_configure_real_monitor_and_tests_handle_invalid_and_dropped_pre_write_reads(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R15 NEON-R14-1, CARBON-R14-1, NEON-R14-3:
    1. configure() on 0xFFFFFFFF (NaN) or out-of-range (75.0 V / 85.0 A) pre-write replies persists
       valid strict RFC-8259 JSON key-cycle-owed (omitting 'stored') BEFORE sending WRITE_PARAM,
       answers cleanly without timing out, and blocks SafeRobot via Monitor / RealHardware.
    2. configure() on a live board that genuinely drops pre-write READ_PARAM replies surfaces
       setup.readback_lost / setup.lost_readbacks and propagates it through RealHardware._open()
       into Monitor so Monitor(answered=False) never silently clears a blind startup write.
    3. clamp_test() and overcurrent_test() decode 0xFFFFFFFF / 75.0 V / 85.0 A immediately (< 0.5 s),
       persist valid strict RFC-8259 JSON key-cycle-owed before writing, ignore SocketCAN request
       echoes, and set result.took=False when post-write readback is non-finite or out of range."""
    import math

    from lowlevel import real
    from lowlevel.safety import LIMITS, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID

    class RawStartupBoard:
        def __init__(
            self,
            clamp_raw: bytes | None,
            trip_raw: bytes | None,
            *,
            stores_writes: bool = True,
            state_file_check=None,
        ) -> None:
            self.raw: dict[pb.Param, bytes | None] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp_raw,
                pb.Param.OVERCURRENT: trip_raw,
                pb.Param.REMOTE_CONTROL: struct.pack("<I", 1),
            }
            self.stores_writes = stores_writes
            self.state_file_check = state_file_check
            self.state_existed_on_first_write: bool | None = None
            self.rx: list[pb.Frame] = []
            self.drop_next_reads = False

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.read_param(p))  # local SocketCAN echo must still be ignored
                raw_val = None if self.drop_next_reads else self.raw[p]
                if raw_val is not None:
                    self.rx.append(pb.Frame(reply_id, struct.pack("<H2x", p) + raw_val))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if self.state_file_check is not None and self.state_existed_on_first_write is None:
                    self.state_existed_on_first_write = self.state_file_check.exists()
                if self.stores_writes:
                    self.raw[p] = frame.data[4:8]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    # 1) configure() + Monitor on 0xFFFFFFFF (NaN) and 75.0 V / 85.0 A
    for label, clamp_raw, trip_raw in (
        ("nan", b"\xff\xff\xff\xff", b"\xff\xff\xff\xff"),
        ("oor", struct.pack("<f", 75.0), struct.pack("<f", 85.0)),
    ):
        sf = tmp_path / f"cfg-{label}"
        clk = Clock()
        board = RawStartupBoard(clamp_raw, trip_raw, state_file_check=sf)
        setup = pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=sf)
        assert clk.time < 0.5, f"{label}: invalid reply must not wait out 1 s read timeout"
        assert board.state_existed_on_first_write is True, f"{label}: key-cycle-owed must persist BEFORE WRITE_PARAM"
        assert setup.answered is True
        assert setup.readback_lost is None and setup.lost_readbacks == ()
        assert setup.key_cycle_owed is not None and "48.0 V" in setup.key_cycle_owed and "20 A" in setup.key_cycle_owed
        assert sf.exists()
        parsed = json.loads(sf.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
        inspected, err, rec = pb._inspect_state(sf)
        assert inspected == parsed and err is None and rec is False
        assert "stored" not in parsed["clamp"] and "stored" not in parsed["trip"]
        assert parsed["clamp"]["wanted"] == pytest.approx(48.0) and parsed["trip"]["wanted"] == pytest.approx(20.0)

        mon = pb.Monitor(
            board,
            pb.PowerSource.BENCH,
            clk.now,
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=20.0,
            key_cycle_owed=setup.key_cycle_owed,
            answered=setup.answered,
            lost_readbacks=setup.lost_readbacks,
            state_file=sf,
        )
        clk.time += 0.2
        board.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        mon.poll()
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None

    # 2) Live board dropping pre-write READ_PARAM in configure() -> propagated through RealHardware._open() into Monitor
    sf_drop = tmp_path / "cfg-drop"
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", sf_drop)
    drop_board = RawStartupBoard(struct.pack("<f", 50.4), struct.pack("<f", 80.0))
    drop_board.drop_next_reads = True
    clk_d = Clock()
    monkeypatch.setattr(real, "SocketCanBus", lambda ch: drop_board)
    monkeypatch.setattr(real, "claim_actuators", lambda: 0)
    monkeypatch.setattr(real, "release_actuators", lambda fd: None)
    monkeypatch.setattr(real, "SerialReader", lambda port, clock: drop_board)
    monkeypatch.setattr(real, "ServoBus", lambda port, mounts: drop_board)
    monkeypatch.setattr(real.time, "monotonic", clk_d.now)
    monkeypatch.setattr(real.time, "sleep", clk_d.sleep)
    hw = real.RealHardware(real.RealConfig(lower="stand", power_source=pb.PowerSource.BENCH))
    try:
        assert hw._board.readback_lost is not None
        assert "0x8003" in hw._board.readback_lost and "0x8001" in hw._board.readback_lost
        # Even once board answers READ_PARAM on Monitor's first-frame re-setup (reading back overwritten 48 V / 20 A),
        # readback_lost from the blind startup write MUST stay set!
        drop_board.drop_next_reads = False
        clk_d.time += 0.05
        drop_board.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        hw._board.poll()
        clk_d.time += 0.05
        hw._board.poll()
        rep = hw.board_report()
        assert "readback_lost" in rep and "0x8003" in rep["readback_lost"] and "0x8001" in rep["readback_lost"]
    finally:
        hw.close()

    # 3) clamp_test() and overcurrent_test() with 0xFFFFFFFF (NaN) and 75.0 V / 85.0 A (both taking and ignored writes)
    for stores_writes in (True, False):
        sf_ct = tmp_path / f"ct-{stores_writes}"
        clk_ct = Clock()
        b_ct = RawStartupBoard(b"\xff\xff\xff\xff", struct.pack("<f", 20.0), stores_writes=stores_writes, state_file_check=sf_ct)
        res_ct = pb.clamp_test(b_ct, clk_ct.now, clk_ct.sleep, state_file=sf_ct)
        assert clk_ct.time < 0.5, "clamp_test must not wait out 1 s timeouts on 0xFFFFFFFF reply"
        assert b_ct.state_existed_on_first_write is True
        assert sf_ct.exists()
        parsed_ct = json.loads(sf_ct.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
        assert pb._inspect_state(sf_ct)[1:] == (None, False) and "stored" not in parsed_ct["clamp"]
        if stores_writes:
            assert res_ct.took is True and res_ct.read_back == pytest.approx(45.0)
        else:
            assert res_ct.took is False and res_ct.read_back is not None and math.isnan(res_ct.read_back)

        sf_oc = tmp_path / f"oc-{stores_writes}"
        clk_oc = Clock()
        b_oc = RawStartupBoard(struct.pack("<f", 48.0), struct.pack("<f", 85.0), stores_writes=stores_writes, state_file_check=sf_oc)
        res_oc = pb.overcurrent_test(b_oc, clk_oc.now, clk_oc.sleep, state_file=sf_oc)
        assert clk_oc.time < 0.5, "overcurrent_test must not wait out 1 s timeouts on 85 A reply"
        assert b_oc.state_existed_on_first_write is True
        assert sf_oc.exists()
        parsed_oc = json.loads(sf_oc.read_text(encoding="utf-8"), parse_constant=pb._reject_json_constant)
        assert pb._inspect_state(sf_oc)[1:] == (None, False) and "stored" not in parsed_oc["trip"]
        if stores_writes:
            assert res_oc.took is True and res_oc.read_back == pytest.approx(10.0)
        else:
            assert res_oc.took is False and res_oc.read_back == pytest.approx(85.0)


def test_witness_power_cycle_rejects_process_stalls_on_always_on_board() -> None:
    """R15 NEON-R14-2: on an always-on auto-report-off board with a realistic non-zero CAN reply delay
    (2 ms), a >= 5 s process stall/suspend at t=0, mid-run, or after a brief 0.2 s glitch must NEVER
    falsely satisfy witness_power_cycle(), while genuine continuous >= 5 s silence still succeeds."""

    class DelayedReplyBoard:
        def __init__(self, reply_delay: float = 0.002) -> None:
            self.reply_delay = reply_delay
            self.time = 0.0
            self.in_flight: list[tuple[float, pb.Frame]] = []
            self.off_window: tuple[float, float] | None = None

        def _is_off(self) -> bool:
            return self.off_window is not None and self.off_window[0] <= self.time < self.off_window[1]

        def send(self, frame: pb.Frame) -> None:
            if self._is_off():
                return
            if frame.can_id >> 24 == pb.Type.QUERY:
                reply = pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ()))
                self.in_flight.append((self.time + self.reply_delay, reply))

        def receive(self) -> list[pb.Frame]:
            if self._is_off():
                self.in_flight.clear()
                return []
            ready = [f for ready_at, f in self.in_flight if ready_at <= self.time]
            self.in_flight = [(ready_at, f) for ready_at, f in self.in_flight if ready_at > self.time]
            return ready

    # 1) 5.1 s stall on iteration 1 (t = 0.0 -> 5.1) on always-on board must NOT witness silence
    b1 = DelayedReplyBoard()
    calls1 = [0]

    def sleep1(s: float) -> None:
        calls1[0] += 1
        b1.time += 5.1 if calls1[0] == 1 else s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b1, lambda: b1.time, sleep1, min_silence=5.0, timeout=10.0)

    # 2) 5.2 s stall mid-run (iteration 7, right after a probe goes out) on always-on board must NOT witness
    b2 = DelayedReplyBoard()
    calls2 = [0]

    def sleep2(s: float) -> None:
        calls2[0] += 1
        b2.time += 5.2 if calls2[0] == 7 else s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b2, lambda: b2.time, sleep2, min_silence=5.0, timeout=12.0)

    # 3) Short 0.2 s glitch (arms silence) followed by 5.2 s process stall while board is back on must NOT witness
    b3 = DelayedReplyBoard()
    b3.off_window = (0.25, 0.45)
    stalled3 = [False]

    def sleep3(s: float) -> None:
        if not stalled3[0] and b3.time >= 0.40:
            stalled3[0] = True
            b3.time += 5.2
        else:
            b3.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b3, lambda: b3.time, sleep3, min_silence=5.0, timeout=12.0)

    # 4) Genuine continuous 5.5 s silence with realistic 2 ms CAN reply delay succeeds cleanly
    b4 = DelayedReplyBoard()
    b4.off_window = (0.3, 5.8)
    witnessed = pb.witness_power_cycle(
        b4, lambda: b4.time, lambda s: setattr(b4, "time", b4.time + s), min_silence=5.0, timeout=15.0
    )
    assert witnessed >= 5.0

    # 5) OPUS-R15-1 exact n3 case: 2.0 s pull banking >= 5 silent probes + 4.0 s stall from t >= 2.0 must NOT witness
    b5 = DelayedReplyBoard()
    b5.off_window = (0.3, 2.3)
    stalled5 = [False]

    def sleep5(s: float) -> None:
        if not stalled5[0] and b5.time >= 2.0:
            stalled5[0] = True
            b5.time += 4.0
        else:
            b5.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b5, lambda: b5.time, sleep5, min_silence=5.0, timeout=12.0)


def test_witness_power_cycle_rejects_unobserved_post_silence_gaps_and_pins_every_guard() -> None:
    """R16 NEON-R15-2 & OPUS-R15-1:
    - Never credit unobserved post-silence poll/reply gaps as silence (reject 4.81 s no-stall,
      4.06 s with one 0.99 s pause, 3.31 s with two 0.99 s pauses, and 4.15 s auto-report-on).
    - Kill M4 (t - prev_t > max_poll_gap) independently even when last_silent_at is tracked:
      two brief pulls separated by a 4.0 s process stall while the board is ON must never stitch.
    - Kill M5 (silent_probes >= min_silent_probes) independently: repeated 0.95 s steps
      (<= max_poll_gap so M4 never fires) that fail to collect min_silent_probes must refuse."""

    class MultiWindowBoard:
        def __init__(self, windows: list[tuple[float, float]], *, reply_delay: float = 0.002, auto_report: bool = False) -> None:
            self.windows = windows
            self.reply_delay = reply_delay
            self.auto_report = auto_report
            self.time = 0.0
            self.in_flight: list[tuple[float, pb.Frame]] = []

        def _is_off(self) -> bool:
            return any(a <= self.time < b for a, b in self.windows)

        def send(self, frame: pb.Frame) -> None:
            if self._is_off():
                return
            if frame.can_id >> 24 == pb.Type.QUERY:
                self.in_flight.append(
                    (self.time + self.reply_delay, pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
                )

        def receive(self) -> list[pb.Frame]:
            if self._is_off():
                self.in_flight.clear()
                return []
            ready = [f for ready_at, f in self.in_flight if ready_at <= self.time]
            self.in_flight = [(ready_at, f) for ready_at, f in self.in_flight if ready_at > self.time]
            if self.auto_report:
                ready.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            return ready

    # 1) Unobserved post-silence gap inflation killers
    # 1a) No stalls, actual_off = 4.81 s (< 5.0 s; rounded clock avoids float accumulation masking 5.00 s)
    b_481 = MultiWindowBoard([(0.30, 5.11)])
    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(
            b_481,
            lambda: b_481.time,
            lambda s: setattr(b_481, "time", round(b_481.time + s, 6)),
            min_silence=5.0,
            timeout=10.0,
        )

    # 1b) 1x 0.99 s pause (<= max_poll_gap), actual_off = 4.06 s (< 5.0 s)
    b_406 = MultiWindowBoard([(0.30, 4.36)])
    paused_406 = [False]

    def sleep_406(s: float) -> None:
        if not paused_406[0] and b_406.time >= 4.35:
            paused_406[0] = True
            b_406.time += 0.99
        else:
            b_406.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b_406, lambda: b_406.time, sleep_406, min_silence=5.0, timeout=10.0)

    # 1c) 2x 0.99 s pauses (<= max_poll_gap), actual_off = 3.31 s (< 5.0 s)
    b_331 = MultiWindowBoard([(0.30, 3.61)])
    pauses_331 = [0]

    def sleep_331(s: float) -> None:
        if pauses_331[0] < 2 and b_331.time >= 3.60:
            pauses_331[0] += 1
            b_331.time += 0.99
        else:
            b_331.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b_331, lambda: b_331.time, sleep_331, min_silence=5.0, timeout=10.0)

    # 1d) Auto-report ON + 1x 0.99 s pause, actual_off = 4.15 s (< 5.0 s)
    b_auto = MultiWindowBoard([(0.30, 4.45)], auto_report=True)
    paused_auto = [False]

    def sleep_auto(s: float) -> None:
        if not paused_auto[0] and b_auto.time >= 4.40:
            paused_auto[0] = True
            b_auto.time += 0.99
        else:
            b_auto.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b_auto, lambda: b_auto.time, sleep_auto, min_silence=5.0, timeout=10.0)

    # 2) Independent M4 (max_poll_gap) killer: pull 1 (0.30..3.00, banks >= 10 probes), board ON during 3.00..6.80,
    #    4.0 s process stall at t >= 2.95 jumping across ON period into brief glitch (6.80..7.15) -> must NOT stitch!
    b_m4 = MultiWindowBoard([(0.30, 3.00), (6.80, 7.15)])
    stalled_m4 = [False]

    def sleep_m4(s: float) -> None:
        if not stalled_m4[0] and b_m4.time >= 2.95:
            stalled_m4[0] = True
            b_m4.time += 4.0
        else:
            b_m4.time += s

    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(b_m4, lambda: b_m4.time, sleep_m4, min_silence=5.0, timeout=12.0)

    # 3) Independent M5 (min_silent_probes) killer: repeated 0.95 s steps (<= max_poll_gap=1.0 s so M4 never fires)
    #    over a 6.0 s off window collect only ~6 probes (< min_silent_probes) -> must refuse!
    b_m5 = MultiWindowBoard([(0.30, 6.50)])
    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(
            b_m5, lambda: b_m5.time, lambda _s: setattr(b_m5, "time", b_m5.time + 0.95), min_silence=5.0, timeout=12.0
        )

    # 4) Positive control: genuine 5.5 s off window with mild 0.15 s jitter still succeeds with witnessed >= 5.0 s
    b_ok = MultiWindowBoard([(0.30, 5.80)])
    witnessed = pb.witness_power_cycle(
        b_ok, lambda: b_ok.time, lambda _s: setattr(b_ok, "time", b_ok.time + 0.15), min_silence=5.0, timeout=15.0
    )
    assert witnessed >= 5.0


def test_whitespace_only_reason_rejected_as_corrupt_and_in_record(tmp_path) -> None:
    """R15 CARBON-R14-2: whitespace-only 'reason' strings ('   ', '\\n\\t') must be rejected as
    recoverable corrupt in _inspect_state() (so SafeRobot never returns a blank refusal and
    --reset-corrupt recovers cleanly) and rejected with ValueError in record_key_cycle_owed()."""
    from lowlevel.safety import SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    clk = Clock()

    class GoodBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.off_window: tuple[float, float] | None = None

        def send(self, frame: pb.Frame) -> None:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                val = 48.0 if idx == pb.Param.DISCHARGE_VOLTAGE else 20.0
                self.rx.append(pb.param_reply_frame(pb.Param(idx), val))

        def receive(self) -> list[pb.Frame]:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                self.rx.clear()
                return []
            out, self.rx = self.rx, []
            return out

    sf_rec = tmp_path / "ws-rec"
    for blank in ("", "   ", "\n\t  "):
        with pytest.raises(ValueError, match="reason"):
            pb.record_key_cycle_owed(clamp=(50.4, 48.0, blank), state_file=sf_rec)
        with pytest.raises(ValueError, match="reason"):
            pb.record_key_cycle_owed(trip=(80.0, 20.0, blank), state_file=sf_rec)
    assert not sf_rec.exists()

    for idx, payload in enumerate(
        (
            {"clamp": {"reason": "   ", "wanted": 48.0, "stored": 50.4}},
            {"trip": {"reason": "\n\t", "wanted": 20.0, "stored": 80.0}},
        )
    ):
        sf = tmp_path / f"ws-state-{idx}"
        sf.write_text(json.dumps(payload), encoding="utf-8")
        data, err, recoverable = pb._inspect_state(sf)
        assert data is None and err is not None and "--reset-corrupt" in err and recoverable is True
        owed = pb.load_key_cycle_owed(state_file=sf)
        assert owed is not None and owed.strip() and "--reset-corrupt" in owed

        sim = SimRobot(body=STAND)
        sim.board_report = lambda o=owed: {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": o}  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        refused = robot.reset()
        assert refused is not None and refused.strip() and "--reset-corrupt" in refused

        bus = GoodBus()
        bus.off_window = (clk.time + 0.3, clk.time + 5.8)
        ack = pb.acknowledge_key_cycle(
            bus, clk.now, clk.sleep, state_file=sf, reset_corrupt=True, wait_for_cycle=True
        )
        assert ack.had_record and not sf.exists()


def test_monitor_resetup_during_bench_regen_burst_keeps_bench_clamp_and_no_false_latch(tmp_path) -> None:
    """R15 OPUS-R14-1: a genuine live-run re-setup (via periodic verify mismatch or queried-replies
    auto-report-off detection) that lands during a transient bench braking regen spike (> 49.0 V)
    must preserve the active 48.0 V bench clamp, write 48.0 V (never 50.4 V), leave setup_error
    None, and record a 48.0 V key-cycle obligation. Post-silence BusError retries with a regen
    spike in a streaming bench window must also stay at 48.0 V, while an already-latched pack
    refusal or wrong-endian out-of-range voltage must remain refused."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS

    class RestartRegenBoard:
        def __init__(self, *, auto_report_survives: bool, burst_center: float, burst_half: float, burst_v: float = 51.0) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.auto_report = True
            self.auto_report_survives = auto_report_survives
            self.burst_center = burst_center
            self.burst_half = burst_half
            self.burst_v = burst_v
            self.now_t = 0.0
            self.down_until: float | None = None
            self.rx: list[pb.Frame] = []
            self.writes: list[tuple[float, pb.Param, float]] = []

        def voltage_at(self, t: float) -> float:
            if abs(t - self.burst_center) <= self.burst_half + 1e-9:
                return self.burst_v
            return 48.0

        def trigger_restart(self, duration: float) -> None:
            self.down_until = self.now_t + duration
            self.rx.clear()

        def tick(self, t: float, emit_periodic: bool) -> None:
            self.now_t = t
            if self.down_until is not None:
                if t < self.down_until:
                    return
                self.down_until = None
                self.params[pb.Param.DISCHARGE_VOLTAGE] = 54.0
                self.params[pb.Param.OVERCURRENT] = 80.0
                self.params[pb.Param.REMOTE_CONTROL] = 0
                self.auto_report = self.auto_report_survives
            if emit_periodic and self.auto_report:
                v = self.voltage_at(t)
                self.rx.append(pb.status_frame(pb.Status(v, v, 0.0, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            if self.down_until is not None and self.now_t < self.down_until:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                v = self.voltage_at(self.now_t)
                self.rx.append(pb.status_frame(pb.Status(v, v, 0.0, 30.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                self.writes.append((self.now_t, p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) Opus R14 exact scenarios: verify path (t=10.005) and queried-replies path (t=9.415),
    #    with +/-20 ms and +/-100 ms bursts at 51.0 V (and 54.0 V).
    for path_name, auto_survives, center_t, burst_v in (
        ("verify-20ms-51v", True, 10.005, 51.0),
        ("verify-100ms-51v", True, 10.005, 51.0),
        ("verify-100ms-54v", True, 10.005, 54.0),
        ("queried-20ms-51v", False, 9.415, 51.0),
        ("queried-100ms-51v", False, 9.415, 51.0),
    ):
        half_w = 0.02 if "20ms" in path_name else 0.10
        sf = tmp_path / f"regen-{path_name}"
        board = RestartRegenBoard(
            auto_report_survives=auto_survives, burst_center=center_t, burst_half=half_w, burst_v=burst_v
        )
        mon = pb.Monitor(
            board,
            pb.PowerSource.BENCH,
            lambda b=board: b.now_t,
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=LIMITS.branch_overcurrent_stand,
            state_file=sf,
        )
        dt = 0.005
        last_emit = -1.0
        for step in range(int(12.0 / dt)):
            t = round(step * dt, 6)
            if step == int(5.0 / dt):
                board.trigger_restart(0.5)
            emit = t - last_emit >= 0.02 - 1e-9
            if emit:
                last_emit = t
            board.tick(t, emit_periodic=emit)
            mon.poll()
        clamp_writes = [val for _, p, val in board.writes if p is pb.Param.DISCHARGE_VOLTAGE]
        assert mon.restarts == 1, f"{path_name}: expected 1 restart, got {mon.restarts}"
        assert clamp_writes == [pytest.approx(48.0)], f"{path_name}: wrote {clamp_writes} instead of [48.0]"
        assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
        assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
        assert board.params[pb.Param.REMOTE_CONTROL] == 1
        assert mon.setup_error is None, f"{path_name}: false refusal {mon.setup_error!r}"
        assert mon.report()["setup_error"] is None
        assert mon.key_cycle_owed is not None
        assert "54.0 V" in mon.key_cycle_owed and "48.0 V" in mon.key_cycle_owed
        assert json.loads(sf.read_text(encoding="utf-8"))["clamp"]["wanted"] == pytest.approx(48.0)

    # 2) Post-silence BusError retry on streaming 48.0 V bench robot overlapping a 100 ms 51.0 V spike
    class RetrySpikeBus:
        def __init__(self) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 54.0,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }
            self.rx: list[pb.Frame] = []
            self.fail_oc_once = True

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.OVERCURRENT and self.fail_oc_once:
                    self.fail_oc_once = False
                    raise BusError("ENOBUFS")
                self.params[p] = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    sf_retry = tmp_path / "retry-spike"
    t_r = [0.0]
    b_r = RetrySpikeBus()
    b_r.fail_oc_once = False
    m_r = pb.Monitor(
        b_r, pb.PowerSource.BENCH, lambda: t_r[0], silence=3.0, overcurrent=20.0, state_file=sf_retry
    )
    # Come back from > 3.0 s silence at 48.0 V: confirm across 0.8 s (4.2..5.0); at t=5.0 0x8003 writes 48.0 V,
    # 0x8001 hits BusError!
    for step_t in (4.2, 4.4, 4.6, 4.8):
        t_r[0] = step_t
        b_r.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m_r.poll()
    b_r.fail_oc_once = True
    t_r[0] = 5.0
    b_r.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
    m_r.poll()
    assert m_r.setup_error is not None and "ENOBUFS" in m_r.setup_error
    # Stream 48.0 V through t=5.90, then a 100 ms 51.0 V spike (5.95..6.05) across the t=6.0 retry:
    # Monitor holds confirmation while 51.0 V is active, then cleanly finishes at 48.0 V once 48.0 V holds
    # across BENCH_REGEN_WINDOW (never falsely latching 50.4 V).
    for step in range(1, 22):
        t_r[0] = round(5.0 + step * 0.05, 6)
        v = 51.0 if t_r[0] >= 5.95 else 48.0
        b_r.rx.append(pb.status_frame(pb.Status(v, v, 0.0, 30.0, True, ())))
        m_r.poll()
    assert m_r.restarts == 0 and b_r.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m_r.setup_error is not None and "confirming" in m_r.setup_error
    for step in range(22, 40):
        t_r[0] = round(5.0 + step * 0.05, 6)
        b_r.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.0, 30.0, True, ())))
        m_r.poll()
    assert m_r.restarts == 1
    assert b_r.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m_r.setup_error is None

    # 3) Already-latched post-silence pack refusal MUST stay latched across a later live-run verify reversion
    #    even if the pack has sagged to 48.8 V; AND out-of-range voltage (491.7 V) on live-run re-setup still refuses.
    sf_latch = tmp_path / "pack-stays-latched"
    t_l = [0.0]
    b_l = RestartRegenBoard(auto_report_survives=True, burst_center=-99.0, burst_half=0.0)
    m_l = pb.Monitor(
        b_l, pb.PowerSource.BENCH, lambda: t_l[0], silence=3.0, overcurrent=20.0, state_file=sf_latch
    )
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):  # > silence, sustained across BENCH_REGEN_WINDOW
        t_l[0] = step_t
        b_l.now_t = step_t
        b_l.rx.append(pb.status_frame(pb.Status(50.5, 50.5, 0.5, 30.0, True, ())))
        m_l.poll()
    assert m_l.restarts == 1 and b_l.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m_l.setup_error is not None and "bench" in m_l.setup_error
    # Pack sags to 48.8 V and board reverts 0x8003 -> 54.0 V mid-run -> verify re-setup rewrites 50.4 V & keeps refusal!
    for step in range(1, 55):
        t_l[0] = round(5.8 + step * 0.2, 6)
        b_l.now_t = t_l[0]
        if step == 20:
            b_l.params[pb.Param.DISCHARGE_VOLTAGE] = 54.0
        b_l.rx.append(pb.status_frame(pb.Status(48.8, 48.8, 0.5, 30.0, True, ())))
        m_l.poll()
    assert m_l.restarts == 2
    assert b_l.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m_l.setup_error is not None and "bench" in m_l.setup_error

    # Out-of-range voltage (491.7 V) on live-run verify re-setup after valid 48.0 V frames already proved VOLTS_ORDER
    # is still refused (50.4 V clamp), blaming the CAN link / telemetry rather than falsely blaming VOLTS_ORDER.
    sf_oor = tmp_path / "oor-live-resetup"
    t_o = [0.0]
    b_o = RestartRegenBoard(auto_report_survives=True, burst_center=-99.0, burst_half=0.0)
    m_o = pb.Monitor(
        b_o, pb.PowerSource.BENCH, lambda: t_o[0], silence=3.0, overcurrent=20.0, state_file=sf_oor
    )
    for step in range(1, 55):
        t_o[0] = round(step * 0.2, 6)
        b_o.now_t = t_o[0]
        if step == 20:
            b_o.params[pb.Param.DISCHARGE_VOLTAGE] = 54.0
        if t_o[0] >= 9.9:
            fault_bits = (1 << 22).to_bytes(3, "little")
            b_o.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, struct.pack(">HH", 4800, 4800) + bytes([30]) + fault_bits))
        else:
            b_o.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m_o.poll()
    assert m_o.restarts == 1
    assert b_o.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m_o.setup_error is not None and "491.7 V" in m_o.setup_error and "outside 15 to 70 V" in m_o.setup_error
    assert "sysid.bench power-raw" in m_o.setup_error and "VOLTS_ORDER" not in m_o.setup_error


def test_inspect_state_handles_deeply_nested_json_recursion_error_as_recoverable_corrupt(tmp_path) -> None:
    """R15 OPUS-R14-2: deeply nested 16 KiB JSON payloads ('[' * 16384, '{' * 16384, nested objects)
    must be classified as recoverable-corrupt by _inspect_state() instead of raising RecursionError
    out of load_key_cycle_owed(), Monitor.__init__(), configure(), stage_corrupt_key_cycle_recovery(),
    or acknowledge_key_cycle(reset_corrupt=True)."""
    import os
    import stat

    clk = Clock()

    class GoodBus:
        def __init__(self, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.clamp, self.trip = clamp, trip
            self.rx: list[pb.Frame] = []
            self.off_window: tuple[float, float] | None = None

        def send(self, frame: pb.Frame) -> None:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                idx = struct.unpack_from("<H", frame.data)[0]
                val = self.clamp if idx == pb.Param.DISCHARGE_VOLTAGE else self.trip
                self.rx.append(pb.param_reply_frame(pb.Param(idx), val))

        def receive(self) -> list[pb.Frame]:
            if self.off_window and self.off_window[0] <= clk.time < self.off_window[1]:
                self.rx.clear()
                return []
            out, self.rx = self.rx, []
            return out

    payloads = (
        ("open-brackets-16k", "[" * pb._MAX_STATE_BYTES),
        ("open-braces-16k", "{" * pb._MAX_STATE_BYTES),
        ("nested-objects", '{"a":' * 2500 + "1" + "}" * 2500),
    )
    for name, raw in payloads:
        assert len(raw.encode("utf-8")) <= pb._MAX_STATE_BYTES
        sf = tmp_path / f"rec-{name}"
        sf.write_text(raw, encoding="utf-8")

        data, err, recoverable = pb._inspect_state(sf)
        assert data is None and err is not None and recoverable is True, (name, data, err, recoverable)
        assert "--reset-corrupt" in err

        owed = pb.load_key_cycle_owed(state_file=sf)
        assert owed == err

        mon = pb.Monitor(GoodBus(), pb.PowerSource.BENCH, clk.now, silence=3.0, overcurrent=20.0, state_file=sf)
        assert mon.key_cycle_owed == err

        with pytest.raises(OSError, match="refusing to overwrite"):
            pb.configure(
                GoodBus(clamp=50.4, trip=80.0), pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=sf
            )

        # Robot-side staged recovery replaces corrupt file cleanly with a valid 0644 record
        c_val, t_val = pb.stage_corrupt_key_cycle_recovery(GoodBus(), clk.now, clk.sleep, state_file=sf)
        assert c_val == pytest.approx(48.0) and t_val == pytest.approx(20.0)
        assert pb._inspect_state(sf)[1:] == (None, False)
        assert stat.S_IMODE(os.stat(sf).st_mode) == 0o644

        # Wall-powered --wait-cycle --reset-corrupt clears the corrupt file cleanly
        sf.write_text(raw, encoding="utf-8")
        bus = GoodBus()
        bus.off_window = (clk.time + 0.3, clk.time + 5.8)
        ack = pb.acknowledge_key_cycle(
            bus, clk.now, clk.sleep, state_file=sf, reset_corrupt=True, wait_for_cycle=True
        )
        assert ack.had_record and not sf.exists()


def test_monitor_verify_isolated_reversions_race_guard_and_state_file_mode(tmp_path) -> None:
    """R15 OPUS-R14-3: direct revert-killing tests for the 4 lowlevel/powerboard.py mutants:
    1. q (`> CLAMP_TOLERANCE`): PACK 50.4 -> 54.0 V clamp-only reversion AND BENCH 48.0 -> 48.1 V
       (must re-setup) vs 48.0 -> 48.03 V (must NOT re-setup), with 0x8001 & 0x6004 untouched.
    2. r (`(Param.REMOTE_CONTROL, 1)` in verify): 0x6004-only reversion 1 -> 0 triggers re-setup.
    3. i (`verify_blocks_setup`): in-flight 0x8003 verify read delays _set_up_again() until the
       verify reply arrives (consuming the stale pre-change value as verify, not pre-write read!)
       or expires at READ_REPLY_TIMEOUT, so the post-change 54.0 V value is read and persisted.
    4. v (`os.chmod(tmp_path, 0o644)`): recorded state file has mode 0o644 (world-readable)."""
    import os
    import stat

    from lowlevel.safety import LIMITS

    class IsolatedBoard:
        def __init__(self, clamp: float, trip: float = 20.0, remote: int = 1) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }
            self.rx: list[pb.Frame] = []
            self.writes: list[tuple[pb.Param, float | int]] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                self.writes.append((p, val))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def run_verify_case(
        source: pb.PowerSource,
        init_clamp: float,
        new_clamp: float,
        new_remote: int,
        bus_volts: float,
        sf_name: str,
    ) -> tuple[IsolatedBoard, pb.Monitor]:
        t = [0.0]
        board = IsolatedBoard(clamp=init_clamp)
        mon = pb.Monitor(
            board,
            source,
            lambda: t[0],
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=20.0,
            state_file=tmp_path / sf_name,
        )
        for step in range(1, 60):
            t[0] = round(step * 0.2, 6)
            if step == 25:
                board.params[pb.Param.DISCHARGE_VOLTAGE] = new_clamp
                board.params[pb.Param.REMOTE_CONTROL] = new_remote
            board.rx.append(pb.status_frame(pb.Status(bus_volts, bus_volts, 0.2, 30.0, True, ())))
            mon.poll()
        return board, mon

    # 1a) Mutant q: PACK clamp-only reversion 50.4 -> 54.0 V (delta 3.6 V < 5.0 V; 0x8001 & 0x6004 untouched)
    b_pack, m_pack = run_verify_case(pb.PowerSource.PACK, 50.4, 54.0, 1, 50.0, "mut-q-pack")
    assert m_pack.restarts == 1
    assert b_pack.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m_pack.key_cycle_owed is not None and "54.0 V" in m_pack.key_cycle_owed and "50.4 V" in m_pack.key_cycle_owed

    # 1b) Mutant q: BENCH clamp-only tolerance from both sides (48.1 triggers; 48.03 does NOT)
    b_hi, m_hi = run_verify_case(pb.PowerSource.BENCH, 48.0, 48.1, 1, 48.0, "mut-q-bench-hi")
    assert m_hi.restarts == 1
    assert b_hi.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m_hi.key_cycle_owed is not None and "48.1 V" in m_hi.key_cycle_owed

    b_lo, m_lo = run_verify_case(pb.PowerSource.BENCH, 48.0, 48.03, 1, 48.0, "mut-q-bench-lo")
    assert m_lo.restarts == 0
    assert b_lo.writes == []
    assert m_lo.key_cycle_owed is None

    # 2) Mutant r: 0x6004-only reversion 1 -> 0 (0x8003 & 0x8001 untouched)
    b_rem, m_rem = run_verify_case(pb.PowerSource.BENCH, 48.0, 48.0, 0, 48.0, "mut-r-remote")
    assert m_rem.restarts == 1
    assert b_rem.params[pb.Param.REMOTE_CONTROL] == 1
    assert m_rem.key_cycle_owed is None and m_rem.setup_error is None

    # 3) Mutant i: verify_blocks_setup guards against consuming a delayed pre-change verify reply as
    #    _set_up_again()'s pre-write readback (both delayed-arrival and timeout-expiry paths).
    for mode in ("delayed_reply", "timeout_expiry"):
        t_i = [0.0]
        sf_i = tmp_path / f"mut-i-{mode}"

        class DelayedVerifyBus:
            def __init__(self, clock_ref: list[float]) -> None:
                self._clock = clock_ref
                self.params: dict[pb.Param, float | int] = {
                    pb.Param.DISCHARGE_VOLTAGE: 48.0,
                    pb.Param.OVERCURRENT: 20.0,
                    pb.Param.REMOTE_CONTROL: 1,
                }
                self.rx: list[pb.Frame] = []
                self.held_verify_clamp: pb.Frame | None = None
                self.writes: list[pb.Param] = []

            def send(self, frame: pb.Frame) -> None:
                kind = frame.can_id >> 24
                if kind == pb.Type.READ_PARAM:
                    p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                    reply = pb.param_reply_frame(p, self.params[p])
                    if (
                        p is pb.Param.DISCHARGE_VOLTAGE
                        and self.held_verify_clamp is None
                        and self._clock[0] == pytest.approx(10.0)
                    ):
                        self.held_verify_clamp = reply  # hold pre-change 48.0 V verify reply in flight!
                    else:
                        self.rx.append(reply)
                elif kind == pb.Type.WRITE_PARAM:
                    p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                    self.writes.append(p)
                    self.params[p] = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]

            def receive(self) -> list[pb.Frame]:
                out, self.rx = self.rx, []
                return out

        b_i = DelayedVerifyBus(t_i)
        m_i = pb.Monitor(
            b_i,
            pb.PowerSource.BENCH,
            lambda clock=t_i: clock[0],
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=20.0,
            state_file=sf_i,
        )
        # Normal reports up to t=5.5, then auto-report stops -> query #1 at t=7.8 answered at t=7.85
        for step_t in (1.0, 3.0, 5.5):
            t_i[0] = step_t
            b_i.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            m_i.poll()
        t_i[0] = 7.8  # > 5.5 + 2.2 -> sends query #1
        m_i.poll()
        t_i[0] = 7.85
        b_i.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m_i.poll()
        assert m_i._queried_replies == 1

        # At t=10.0: verify probe fires (0x8003 verify reply carrying stale 48.0 V is held in flight!)
        t_i[0] = 10.0
        m_i.poll()
        assert b_i.held_verify_clamp is not None
        assert pb.Param.DISCHARGE_VOLTAGE in m_i._verify_reads

        # At t=10.06: > 7.85 + 2.2 -> sends query #2; board reverts 0x8003 -> 54.0 V and answers query #2 at t=10.10
        t_i[0] = 10.06
        m_i.poll()
        b_i.params[pb.Param.DISCHARGE_VOLTAGE] = 54.0
        t_i[0] = 10.10
        b_i.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m_i.poll()
        # With verify_blocks_setup intact, _set_up_again MUST wait while 0x8003 verify read is in flight!
        assert m_i.restarts == 0 and b_i.writes == [], f"{mode}: re-setup must wait for in-flight verify read"

        if mode == "delayed_reply":
            # Stale 48.0 V verify reply arrives at t=10.15 -> consumed by _verify_reads; once 0.8 s continuous
            # 48.0 V confirms (10.10..10.90), _set_up_again reads the real post-reversion 54.0 V!
            t_i[0] = 10.15
            b_i.rx.append(b_i.held_verify_clamp)
            m_i.poll()
            for step_t in (10.30, 10.50, 10.70, 10.90):
                t_i[0] = step_t
                b_i.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
                m_i.poll()
            t_i[0] = 10.91
            m_i.poll()
        else:
            # Verify reply never arrives -> still blocked at t=10.95, unblocked once expired at t=11.05
            # (baseline 0x8001/0x6004 go out at 11.05, while 0x8003 waits for 0.8 s fresh 48.0 V confirmation)
            t_i[0] = 10.95
            m_i.poll()
            assert m_i.restarts == 0 and b_i.writes == []
            t_i[0] = 11.05
            m_i.poll()
            assert m_i.restarts == 0 and pb.Param.DISCHARGE_VOLTAGE not in b_i.writes and m_i.setup_error is not None
            for step_t in (11.06, 11.26, 11.46, 11.66, 11.86):
                b_i.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
                t_i[0] = step_t
                m_i.poll()
            t_i[0] = 11.87
            m_i.poll()

        assert m_i.restarts == 1, f"{mode}: re-setup must complete once verify read clears"
        assert b_i.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
        assert m_i.key_cycle_owed is not None and "54.0 V" in m_i.key_cycle_owed and "48.0 V" in m_i.key_cycle_owed
        assert sf_i.exists()

    # 4) Mutant v: _write_state sets mode 0o644 so non-robot readers do not fail closed with EACCES
    sf_mode = tmp_path / "mode-check"
    pb.record_key_cycle_owed(clamp=(50.4, 48.0, "clamp owed"), state_file=sf_mode)
    assert stat.S_IMODE(os.stat(sf_mode).st_mode) == 0o644


def test_monitor_refuses_sustained_pack_swap_and_overtrim_under_silence_while_keeping_regen_tolerance(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R16 NEON-R15-1 & CARBON-R15-1: Monitor on PowerSource.BENCH must evaluate discharge_setting()
    against the settled _recent_volts window minimum on live-run re-setups AND trigger re-setup when
    _recent_volts stays > BENCH_MAX_INPUT across >= BENCH_REGEN_WINDOW (0.8 s):
    - < 3.0 s bench-to-50.4V-pack swaps on queried-replies (auto_report=False), auto_report=True
      volatile boards, auto_report=True persistent boards, and mid-run supply over-trims must write
      50.4 V (NEVER 48.0 V), latch setup_error, stay at restarts==1 (no retry loop), and trip SafeRobot
      even post-C1 when CLAMP_NEEDS_KEY_CYCLE=False.
    - Transient < 0.8 s braking regen bursts (0.6 s at 51.0 V) still keep 48.0 V with zero false latches."""
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class LiveSwapBoard:
        def __init__(self, *, auto_report_after: bool, volatile: bool, init_volts: float = 48.0) -> None:
            self.auto_report = True
            self.auto_report_after = auto_report_after
            self.volatile = volatile
            self.volts = init_volts
            self.t = 0.0
            self.down = False
            self.rx: list[pb.Frame] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def swap_to_pack(self, volts: float = 50.4) -> None:
            self.down = False
            self.volts = volts
            self.auto_report = self.auto_report_after
            if self.volatile:
                self.params[pb.Param.DISCHARGE_VOLTAGE] = 58.0
                self.params[pb.Param.OVERCURRENT] = 80.0
                self.params[pb.Param.REMOTE_CONTROL] = 0

        def send(self, frame: pb.Frame) -> None:
            if self.down:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                self.writes.append((round(self.t, 3), p, round(float(val), 2)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # Test both pre-C1 (default True) and post-C1 (CLAMP_NEEDS_KEY_CYCLE=False)
    for clamp_flag in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", clamp_flag)
            for mode, auto_after, volatile, gap in (
                ("queried-2.0s-swap", False, True, 2.0),
                ("queried-1.5s-swap", False, True, 1.5),
                ("verify-2.0s-volatile-swap", True, True, 2.0),
                ("verify-0.5s-volatile-swap", True, True, 0.5),
                ("persistent-1.5s-swap", True, False, 1.5),
                ("live-overtrim-no-gap", True, False, 0.0),
            ):
                sf = tmp_path / f"swap-{mode}-{clamp_flag}"
                board = LiveSwapBoard(auto_report_after=auto_after, volatile=volatile)
                mon = pb.Monitor(
                    board,
                    pb.PowerSource.BENCH,
                    lambda b=board: b.t,
                    silence=LIMITS.battery_timeout,
                    query_after=LIMITS.battery_query_after,
                    overcurrent=LIMITS.branch_overcurrent_stand,
                    state_file=sf,
                    verify_every=10.0,
                )
                # Normal 48.0 V bench operation for 1.0 s
                for step in range(21):
                    board.t = round(step * 0.05, 6)
                    board.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
                    mon.poll()
                swapped = False
                for step in range(1, 240):  # t = 1.05..13.00
                    board.t = round(1.0 + step * 0.05, 6)
                    if board.t < 1.0 + gap - 1e-9:
                        board.down = True
                        board.rx.clear()
                        mon.poll()
                        continue
                    if not swapped:
                        board.swap_to_pack(50.4)
                        swapped = True
                    if board.auto_report and step % 2 == 0:
                        board.rx.append(pb.status_frame(pb.Status(50.4, 50.4, 0.2, 30.0, True, ())))
                    mon.poll()
                clamp_writes = [v for _, p, v in board.writes if p is pb.Param.DISCHARGE_VOLTAGE]
                assert clamp_writes == [pytest.approx(50.4)], (
                    f"{mode} (flag={clamp_flag}): expected only [50.4], got {clamp_writes}"
                )
                assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
                assert mon.restarts == 0 and mon.resetups == 1, (
                    f"{mode}: pure sustained pack latch must not increment restarts or loop resetups "
                    f"(restarts={mon.restarts}, resetups={mon.resetups})"
                )
                rep = mon.report()
                assert rep["restarts"] == 0 and rep["resetups"] == 1
                assert rep["setup_error"] is not None and "50.4 V" in rep["setup_error"] and "bench" in rep["setup_error"]

                # SafeRobot must refuse stand/reset even when CLAMP_NEEDS_KEY_CYCLE=False!
                sim = SimRobot(body=STAND)
                sim.board_report = mon.report  # type: ignore[method-assign]
                robot = SafeRobot(sim)
                robot.start()
                assert robot.board_block() is not None and robot.reset() is not None
                assert robot.supervisor.mode is not Mode.RUNNING

    # Transient 0.6 s braking regen burst (< BENCH_REGEN_WINDOW=0.8 s) on BENCH must NOT trigger false latch
    sf_regen = tmp_path / "transient-0.6s-regen"
    b_reg = LiveSwapBoard(auto_report_after=True, volatile=False)
    m_reg = pb.Monitor(
        b_reg,
        pb.PowerSource.BENCH,
        lambda: b_reg.t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_regen,
        verify_every=10.0,
    )
    for step in range(1, 250):  # 0.05..12.45 s
        b_reg.t = round(step * 0.05, 6)
        v = 51.0 if 9.75 <= b_reg.t <= 10.35 else 48.0  # 0.60 s burst overlapping verify at t=10.0
        b_reg.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))
        m_reg.poll()
    assert m_reg.restarts == 0 and b_reg.writes == []
    assert m_reg.setup_error is None and m_reg.report()["setup_error"] is None

    # Short custom silence (< BENCH_REGEN_WINDOW) clears _recent_volts immediately on post-silence pack report (r15h)
    sf_short = tmp_path / "short-silence-clear"
    b_short = LiveSwapBoard(auto_report_after=True, volatile=True)
    m_short = pb.Monitor(
        b_short,
        pb.PowerSource.BENCH,
        lambda: b_short.t,
        silence=0.5,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_short,
    )
    for t_step in (0.3, 0.6, 0.9, 1.0):
        b_short.t = t_step
        b_short.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m_short.poll()
    assert m_short.restarts == 0
    b_short.swap_to_pack(50.4)
    b_short.t = 1.6  # > 0.5 s silence, < 0.8 s BENCH_REGEN_WINDOW
    b_short.rx.append(pb.status_frame(pb.Status(50.4, 50.4, 0.2, 30.0, True, ())))
    m_short.poll()
    # Pre-silence 48.0 V was cleared on >silence: baseline 0x8001/0x6004 go out immediately, 0x8003 holds for BENCH_REGEN_WINDOW
    assert [w for w in b_short.writes if w[1] is pb.Param.DISCHARGE_VOLTAGE] == []
    assert b_short.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b_short.params[pb.Param.REMOTE_CONTROL] == 1
    assert m_short.setup_error is not None and "50.4 V" in m_short.setup_error
    for step_t in (1.8, 2.0, 2.2, 2.4):
        b_short.t = step_t
        b_short.rx.append(pb.status_frame(pb.Status(50.4, 50.4, 0.2, 30.0, True, ())))
        m_short.poll()
    assert b_short.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert [v for _, p, v in b_short.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_short.setup_error is not None and "50.4 V" in m_short.setup_error

    # Two isolated 50 ms regen spikes separated by a > BENCH_REGEN_WINDOW/2 gap must NOT stitch into sustained pack latch
    sf_gap = tmp_path / "two-spikes-gap"
    b_gap = LiveSwapBoard(auto_report_after=False, volatile=False)
    m_gap = pb.Monitor(
        b_gap,
        pb.PowerSource.BENCH,
        lambda: b_gap.t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf_gap,
    )
    for t_s, v_s in ((0.2, 48.0), (0.25, 52.0), (0.30, 52.0)):
        b_gap.t = t_s
        b_gap.rx.append(pb.status_frame(pb.Status(v_s, v_s, 0.2, 30.0, True, ())))
        m_gap.poll()
    # 2.25 s gap (auto-report stopped) -> query #1 lands on a second transient 51.5 V spike, then bus returns to 48.0 V
    b_gap.volts = 51.5
    b_gap.t = 2.55
    m_gap.poll()  # sends query #1
    b_gap.t = 2.60
    m_gap.poll()  # receives 51.5 V reply; gap 2.30 s > BENCH_REGEN_WINDOW/2 resets _high_volts_since
    b_gap.volts = 48.0
    for step in range(1, 10):
        b_gap.t = round(2.60 + step * 0.1, 6)
        m_gap.poll()
    assert b_gap.writes == [] and m_gap.setup_error is None and m_gap.restarts == 0


def test_readback_lost_propagates_across_clamp_tests_refusals_daemon_and_docs(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R16 NEON-R15-3 & CARBON-R15-2:
    1. clamp_test() and overcurrent_test() populate ClampTest.readback_lost when pre-write READ_PARAM
       times out while the corresponding *_NEEDS_KEY_CYCLE flag is True (and leave it None when False).
    2. configure() attaches readback_lost onto PowerSetupRefused when raising after blind writes to a
       live board, and leaves it None when the board was offline (no status).
    3. daemon.main() prints WARNING: <readback_lost> both on startup with lost startup readbacks and
       when RealHardware() raises PowerSetupRefused with readback_lost.
    4. docs/build.md §12, lowlevel/hardware.py, and lowlevel/powerboard.py reflect both startup setup
       and mid-run re-setup read-back timeouts."""
    from pathlib import Path

    from lowlevel import daemon as daemon_mod
    from lowlevel import real

    class DropFirstReadBoard:
        def __init__(self, *, volts: float = 48.0, drop_all_reads: bool = False, offline: bool = False) -> None:
            self.volts = volts
            self.drop_all_reads = drop_all_reads
            self.offline = offline
            self.reads_seen = 0
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            if self.offline:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                self.reads_seen += 1
                if self.drop_all_reads or self.reads_seen == 1:
                    return
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.params[p] = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    # 1) clamp_test() and overcurrent_test() set readback_lost on dropped pre-write READ_PARAM
    clk = Clock()
    res_ct = pb.clamp_test(DropFirstReadBoard(), clk.now, clk.sleep, state_file=tmp_path / "ct")
    assert res_ct.took is True and res_ct.read_back == pytest.approx(45.0)
    assert res_ct.readback_lost is not None and "0x8003" in res_ct.readback_lost

    res_oc = pb.overcurrent_test(DropFirstReadBoard(), clk.now, clk.sleep, state_file=tmp_path / "oc")
    assert res_oc.took is True and res_oc.read_back == pytest.approx(10.0)
    assert res_oc.readback_lost is not None and "0x8001" in res_oc.readback_lost

    with monkeypatch.context() as mp:
        mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
        mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
        assert pb.clamp_test(DropFirstReadBoard(), clk.now, clk.sleep, state_file=tmp_path / "ct-off").readback_lost is None
        assert pb.overcurrent_test(DropFirstReadBoard(), clk.now, clk.sleep, state_file=tmp_path / "oc-off").readback_lost is None

    # 2) configure() attaches readback_lost on PowerSetupRefused for live board, None for offline board
    with pytest.raises(pb.PowerSetupRefused) as exc_live:
        pb.configure(
            DropFirstReadBoard(volts=50.4, drop_all_reads=True),
            pb.PowerSource.BENCH,
            clk.now,
            clk.sleep,
            overcurrent=20.0,
            state_file=tmp_path / "cfg-live-refused",
        )
    assert exc_live.value.readback_lost is not None
    assert "0x8003" in exc_live.value.readback_lost and "0x8001" in exc_live.value.readback_lost

    with pytest.raises(pb.PowerSetupRefused) as exc_off:
        pb.configure(
            DropFirstReadBoard(offline=True),
            pb.PowerSource.BENCH,
            clk.now,
            clk.sleep,
            overcurrent=20.0,
            state_file=tmp_path / "cfg-off-refused",
        )
    assert exc_off.value.readback_lost is None

    # 3a) daemon.main() prints WARNING: readback_lost when RealHardware() raises PowerSetupRefused
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "daemon-state")
    with monkeypatch.context() as mp:
        def fail_refused():
            raise pb.PowerSetupRefused("pack fitted", readback_lost="LOST_REFUSED_0x8003_0x8001")

        mp.setattr(real, "RealHardware", fail_refused)
        mp.setattr("sys.argv", ["daemon", "--real", "--port", "0"])
        with pytest.raises(SystemExit, match="pack fitted"):
            daemon_mod.main()
    out_ref = capsys.readouterr().out
    assert "WARNING: LOST_REFUSED_0x8003_0x8001" in out_ref

    # 3b) daemon.main() prints WARNING: readback_lost when RealHardware() opens with startup lost_readbacks
    class FakeHardwareWithLostReadback:
        body = __import__("spec.robot", fromlist=["STAND"]).STAND

        def board_report(self) -> dict:
            return {
                "faults": [],
                "restarts": 0,
                "setup_error": None,
                "key_cycle_owed": None,
                "readback_lost": "LOST_STARTUP_0x8003_0x8001",
            }

        def close(self) -> None:
            pass

    class RefusingDaemon:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            raise daemon_mod.SchedulingRefused("test stop after startup banner")

    with monkeypatch.context() as mp:
        mp.setattr(real, "RealHardware", FakeHardwareWithLostReadback)
        mp.setattr(daemon_mod, "Daemon", RefusingDaemon)
        mp.setattr("sys.argv", ["daemon", "--real", "--port", "0"])
        with pytest.raises(SystemExit, match="test stop after startup banner"):
            daemon_mod.main()
    out_open = capsys.readouterr().out
    assert "WARNING: LOST_STARTUP_0x8003_0x8001" in out_open

    # 4) Docs and docstrings reflect BOTH startup setup and mid-run re-setup read-back timeouts
    repo = Path(__file__).resolve().parents[1]
    build_sec12 = (repo / "docs" / "build.md").read_text().split("## 12.")[1]
    assert "before startup setup" in build_sec12 and "mid-run re-setup" in build_sec12
    hw_src = (repo / "lowlevel" / "hardware.py").read_text()
    assert "startup setup" in hw_src and "re-setup" in hw_src
    pb_src = (repo / "lowlevel" / "powerboard.py").read_text()
    state_doc = pb_src[pb_src.index("KEY_CYCLE_STATE = DEFAULT_KEY_CYCLE_STATE") : pb_src.index("READ_REPLY_TIMEOUT =")]
    assert "readback_lost" in state_doc and "startup" in state_doc


def test_clamp_overcurrent_bus_error_rollback_offline_setup_and_public_validators(tmp_path) -> None:
    """R16 NEON-R15-4 & CARBON-R15-3:
    1. Kill M16: clamp_test() and overcurrent_test() roll back state_file (both newly created and
       pre-existing records) when bus.send(write_param(...)) raises BusError.
    2. Kill M22: configure(..., PowerSource.PACK) on an offline/silent board returns empty
       lost_readbacks / None readback_lost so Monitor starts cleanly without a spurious warning.
    3. Pin CARBON-R15-3: public validators is_finite_number / is_valid_discharge_voltage /
       is_valid_overcurrent work cleanly and sysid/bench.py has zero private powerboard._ calls."""
    from pathlib import Path

    from lowlevel.bus import BusError

    clk = Clock()

    # 1) M16: clamp_test & overcurrent_test BusError rollback (both absent and pre-existing state file)
    class WriteFailBoard:
        def __init__(self, clamp: float = 50.4, trip: float = 80.0) -> None:
            self.params: dict[pb.Param, float] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                raise BusError("ENOBUFS on test write")

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # Absent prior file -> must remain absent after BusError
    sf_ct_new = tmp_path / "m16-ct-new"
    with pytest.raises(BusError):
        pb.clamp_test(WriteFailBoard(), clk.now, clk.sleep, state_file=sf_ct_new)
    assert not sf_ct_new.exists()

    sf_oc_new = tmp_path / "m16-oc-new"
    with pytest.raises(BusError):
        pb.overcurrent_test(WriteFailBoard(), clk.now, clk.sleep, state_file=sf_oc_new)
    assert not sf_oc_new.exists()

    # Pre-existing valid file -> must be restored byte-for-byte after BusError
    sf_pre = tmp_path / "m16-preexisting"
    pb.record_key_cycle_owed(
        clamp=(50.4, 48.0, "ORIGINAL_CLAMP"), trip=(80.0, 20.0, "ORIGINAL_TRIP"), state_file=sf_pre
    )
    before_bytes = sf_pre.read_bytes()
    with pytest.raises(BusError):
        pb.clamp_test(WriteFailBoard(), clk.now, clk.sleep, state_file=sf_pre)
    assert sf_pre.read_bytes() == before_bytes
    with pytest.raises(BusError):
        pb.overcurrent_test(WriteFailBoard(), clk.now, clk.sleep, state_file=sf_pre)
    assert sf_pre.read_bytes() == before_bytes

    # 2) M22: offline board in configure(..., PACK) must NOT set lost_readbacks or readback_lost
    class SilentBoard:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

    setup_off = pb.configure(
        SilentBoard(), pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=20.0, state_file=tmp_path / "m22"
    )
    assert setup_off.input_volts is None and setup_off.answered is False
    assert setup_off.lost_readbacks == () and setup_off.readback_lost is None
    mon_off = pb.Monitor(
        SilentBoard(),
        pb.PowerSource.PACK,
        clk.now,
        silence=3.0,
        overcurrent=20.0,
        answered=setup_off.answered,
        lost_readbacks=setup_off.lost_readbacks,
        state_file=tmp_path / "m22",
    )
    assert mon_off.readback_lost is None and "readback_lost" not in mon_off.report()

    # 3) CARBON-R15-3: public helpers and zero private powerboard._ calls in sysid/bench.py
    assert pb.is_finite_number(48.0) and pb.is_finite_number(20)
    assert not pb.is_finite_number(float("nan")) and not pb.is_finite_number(float("inf"))
    assert not pb.is_finite_number(True) and not pb.is_finite_number(10**400)
    assert pb.is_valid_discharge_voltage(48.0) and not pb.is_valid_discharge_voltage(75.0)
    assert not pb.is_valid_discharge_voltage(float("nan"))
    assert pb.is_valid_overcurrent(20.0) and not pb.is_valid_overcurrent(85.0)
    assert not pb.is_valid_overcurrent(float("nan"))

    bench_src = (Path(__file__).resolve().parents[1] / "sysid" / "bench.py").read_text()
    assert "powerboard._" not in bench_src


def test_monitor_expires_high_volts_confirm_query_during_silence_and_preserves_query_after(tmp_path) -> None:
    """R17 NEON-R16-1: Monitor.poll() must expire _high_volts_since and _awaiting_confirm_query once
    silence exceeds BENCH_REGEN_WINDOW / 2.0 (0.4 s) so a silent bus is NEVER flooded at 5 Hz,
    SocketCAN's 10-frame TX queue is never exhausted, query_after fires normally at 1 Hz with
    _awaiting_query_reply=True, and a short-restart auto_report=False board recovery increments
    _queried_replies cleanly instead of being swallowed by stale _awaiting_confirm_query."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS

    class TxQueueBus:
        def __init__(self, *, tx_limit: int = 10) -> None:
            self.tx_limit = tx_limit
            self.unacked = 0
            self.enobufs = 0
            self.query_times: list[float] = []
            self.rx: list[pb.Frame] = []
            self.t = 0.0

        def send(self, frame: pb.Frame) -> None:
            if (frame.can_id >> 24) == pb.Type.QUERY:
                if self.unacked >= self.tx_limit:
                    self.enobufs += 1
                    raise BusError("No buffer space available (ENOBUFS)")
                self.unacked += 1
                self.query_times.append(self.t)

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) 250 Hz tick: single 49.5 V frame followed by 5.0 s silence -> <=2 confirm queries in [0.2, 0.4],
    #    0 queries in (0.4, 2.2], query_after fires at 1 Hz with _awaiting_query_reply=True, 0 ENOBUFS!
    bus1 = TxQueueBus(tx_limit=10)
    mon1 = pb.Monitor(
        bus1,
        pb.PowerSource.BENCH,
        lambda: bus1.t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=tmp_path / "neon-r16-1a",
        verify_every=None,
    )
    bus1.rx.append(pb.status_frame(pb.Status(49.5, 49.5, 0.2, 30.0, True, ())))
    mon1.poll()
    assert mon1._high_volts_since == pytest.approx(0.0)

    saw_cleared_after_half = False
    saw_awaiting_query_reply = False
    for step in range(1, 1251):  # t = 0.004..5.000 at 250 Hz
        bus1.t = round(step * 0.004, 6)
        mon1.poll()
        if bus1.t == pytest.approx(0.404):
            saw_cleared_after_half = (
                mon1._high_volts_since is None and mon1._awaiting_confirm_query is False
            )
        if mon1._awaiting_query_reply:
            saw_awaiting_query_reply = True

    confirm_queries = [t for t in bus1.query_times if t <= pb.BENCH_REGEN_WINDOW / 2.0 + 1e-9]
    mid_gap_queries = [
        t for t in bus1.query_times if pb.BENCH_REGEN_WINDOW / 2.0 + 1e-9 < t <= LIMITS.battery_query_after
    ]
    silence_queries = [t for t in bus1.query_times if t > LIMITS.battery_query_after]
    assert saw_cleared_after_half is True
    assert saw_awaiting_query_reply is True
    assert 1 <= len(confirm_queries) <= 2, f"expected <=2 confirm queries, got {confirm_queries}"
    assert mid_gap_queries == [], f"no queries may fire in (0.4 s, query_after]: {mid_gap_queries}"
    assert len(silence_queries) == 3, f"expected 1 Hz query_after queries at ~2.2/3.2/4.2 s, got {silence_queries}"
    assert bus1.enobufs == 0, "must never saturate 10-frame SocketCAN TX queue during silence"

    # 2) Short (< 3.0 s) restart with auto_report=False after a 49.5 V spike -> query_after reply is NOT swallowed!
    class ShortRestartBoard:
        def __init__(self) -> None:
            self.t = 0.0
            self.down_until = 1.5
            self.auto_report = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 58.0,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            if self.t < self.down_until:
                return
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    b2 = ShortRestartBoard()
    m2 = pb.Monitor(
        b2,
        pb.PowerSource.BENCH,
        lambda: b2.t,
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=tmp_path / "neon-r16-1b",
        verify_every=None,
    )
    b2.rx.append(pb.status_frame(pb.Status(49.5, 49.5, 0.2, 30.0, True, ())))
    m2.poll()
    saw_first_queried = False
    for step in range(1, 1400):  # t = 0.004..5.596 at 250 Hz (includes 0.8 s bench confirmation after 2nd query)
        b2.t = round(step * 0.004, 6)
        m2.poll()
        if m2._queried_replies == 1:
            saw_first_queried = True
    assert saw_first_queried is True, "first query_after reply must increment _queried_replies"
    assert m2.restarts == 1, "two query_after replies must re-set up short-restarted auto_report=False board"
    assert b2.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert b2.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert b2.auto_report is True


def test_monitor_latches_sustained_overvoltage_refusal_immediately_before_bus_send(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R17 NEON-R16-2 & CARBON-R16-1: once sustained > BENCH_MAX_INPUT reaches BENCH_REGEN_WINDOW,
    Monitor must latch _expected_clamp=50.4, _source_refused, and setup_error IMMEDIATELY inside
    poll() and before bus.send() — under both CLAMP_NEEDS_KEY_CYCLE=True and False — so none of:
    1A (20 ms verify_every turnaround + sag), 1B (BusError on OVERCURRENT after 50.4 V sent + sag),
    1C (QUERY_EVERY cooldown + sag), 1D (same-batch [50.4 V, 48.9 V]), 1E (same-timestamp
    [48.0 V, 50.4 V] at window start), or 1F (post-silence BusError + sag) can ever overwrite 50.4 V
    back to 48.0 V or clear setup_error, while a genuine >silence outage still allows recovery."""
    from lowlevel.bus import BusError
    from lowlevel.safety import Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class ScriptedBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.tx: list[pb.Frame] = []
            self.fail_on: set[pb.Param] = set()

        def send(self, frame: pb.Frame) -> None:
            if (frame.can_id >> 24) & 0x1F == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data, 0)[0])
                if p in self.fail_on:
                    raise BusError(f"ENOBUFS {p.name}")
            self.tx.append(frame)

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def push_status(self, volts: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(volts, volts, 0.5, 30.0, True, ())))

    def clamp_writes(tx: list[pb.Frame]) -> list[float]:
        out: list[float] = []
        for f in tx:
            if (f.can_id >> 24) & 0x1F == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", f.data, 0)[0])
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    out.append(round(struct.unpack_from("<f", f.data, 4)[0], 3))
        return out

    def assert_safe_robot_blocked(mon: pb.Monitor) -> None:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None
        assert robot.supervisor.mode is not Mode.RUNNING

    for clamp_flag in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", clamp_flag)

            # 1A: 20 ms verify_every turnaround + sag to 48.8 V
            t1a = [0.0]
            b1a = ScriptedBus()
            m1a = pb.Monitor(
                b1a,
                pb.PowerSource.BENCH,
                lambda c=t1a: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=tmp_path / f"1a-{clamp_flag}",
                verify_every=10.0,
            )
            for t_step in (0.0, 2.0, 4.0, 6.0, 8.0, 9.0):
                t1a[0] = t_step
                b1a.push_status(48.0)
                m1a.poll()
            for t_step in (9.30, 9.50, 9.70, 9.90, 10.00, 10.10):
                t1a[0] = t_step
                b1a.push_status(50.4)
                m1a.poll()
            # Refusal MUST already be latched at t=10.10 even while verify read is in flight!
            assert m1a._source_refused is not None and m1a._expected_clamp == pytest.approx(50.4)
            assert m1a.setup_error is not None and "50.4 V" in m1a.setup_error
            t1a[0] = 10.12
            b1a.rx += [
                pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0),
                pb.param_reply_frame(pb.Param.OVERCURRENT, 20.0),
                pb.param_reply_frame(pb.Param.REMOTE_CONTROL, 1),
            ]
            b1a.push_status(48.8)
            m1a.poll()
            assert clamp_writes(b1a.tx) == [pytest.approx(50.4)]
            assert m1a._expected_clamp == pytest.approx(50.4)
            assert m1a.setup_error is not None and "50.4 V" in m1a.setup_error
            assert_safe_robot_blocked(m1a)

            # 1B: BusError on OVERCURRENT after 50.4 V written + sag to 48.8 V
            sf1b = tmp_path / f"1b-{clamp_flag}"
            t1b = [0.0]
            b1b = ScriptedBus()
            m1b = pb.Monitor(
                b1b,
                pb.PowerSource.BENCH,
                lambda c=t1b: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=sf1b,
                verify_every=None,
            )
            b1b.push_status(48.0)
            m1b.poll()
            b1b.fail_on.add(pb.Param.OVERCURRENT)
            for t_step in (1.00, 1.20, 1.40, 1.60, 1.80):
                t1b[0] = t_step
                b1b.push_status(50.4)
                m1b.poll()
            assert m1b.setup_error is not None and "50.4 V" in m1b.setup_error and "ENOBUFS" in m1b.setup_error
            b1b.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0))
            t1b[0] = 2.00
            b1b.push_status(48.8)
            m1b.poll()
            b1b.fail_on.clear()
            t1b[0] = 2.85
            b1b.push_status(48.8)
            m1b.poll()
            b1b.rx += [
                pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 50.4),
                pb.param_reply_frame(pb.Param.OVERCURRENT, 20.0),
            ]
            t1b[0] = 2.90
            m1b.poll()
            assert clamp_writes(b1b.tx) == [pytest.approx(50.4), pytest.approx(50.4)]
            assert m1b._expected_clamp == pytest.approx(50.4)
            assert m1b.setup_error is not None and "50.4 V" in m1b.setup_error
            if clamp_flag:
                assert sf1b.exists() and json.loads(sf1b.read_text())["clamp"]["wanted"] == pytest.approx(50.4)
            assert_safe_robot_blocked(m1b)

            # 1C: QUERY_EVERY cooldown after restart + sustained 50.4 V + sag to 48.8 V
            t1c = [0.0]
            b1c = ScriptedBus()
            m1c = pb.Monitor(
                b1c,
                pb.PowerSource.BENCH,
                lambda c=t1c: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=tmp_path / f"1c-{clamp_flag}",
                verify_every=None,
            )
            for t_step in (4.7, 4.9, 5.1, 5.3, 5.5):
                t1c[0] = t_step
                b1c.push_status(48.0)
                m1c.poll()
            assert clamp_writes(b1c.tx) == [pytest.approx(48.0)]
            b1c.tx.clear()
            for t_step in (5.55, 5.75, 5.95, 6.15, 6.35):
                t1c[0] = t_step
                b1c.push_status(50.4)
                m1c.poll()
            assert clamp_writes(b1c.tx) == []  # still inside QUERY_EVERY cooldown
            assert m1c._source_refused is not None and m1c.setup_error is not None
            t1c[0] = 6.45
            b1c.push_status(48.8)
            m1c.poll()
            t1c[0] = 6.55
            b1c.push_status(48.8)
            m1c.poll()
            assert clamp_writes(b1c.tx) == [pytest.approx(50.4)]
            assert m1c._expected_clamp == pytest.approx(50.4)
            assert m1c.setup_error is not None and "50.4 V" in m1c.setup_error
            assert_safe_robot_blocked(m1c)

            # 1D: Same-batch [50.4 V, 48.9 V] right at t=0.8 s
            t1d = [0.0]
            b1d = ScriptedBus()
            m1d = pb.Monitor(
                b1d,
                pb.PowerSource.BENCH,
                lambda c=t1d: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=tmp_path / f"1d-{clamp_flag}",
                verify_every=None,
            )
            for t_step in (0.0, 0.2, 0.4, 0.6):
                t1d[0] = t_step
                b1d.push_status(50.4)
                m1d.poll()
            t1d[0] = 0.8
            b1d.push_status(50.4)
            b1d.push_status(48.9)
            m1d.poll()
            assert clamp_writes(b1d.tx) == [pytest.approx(50.4)]
            assert m1d._expected_clamp == pytest.approx(50.4)
            assert m1d.setup_error is not None and "50.4 V" in m1d.setup_error
            assert_safe_robot_blocked(m1d)

            # 1E: Same-timestamp [48.0 V, 50.4 V] at window start followed by 0.8 s of 50.4 V
            t1e = [0.0]
            b1e = ScriptedBus()
            m1e = pb.Monitor(
                b1e,
                pb.PowerSource.BENCH,
                lambda c=t1e: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=tmp_path / f"1e-{clamp_flag}",
                verify_every=None,
            )
            b1e.push_status(48.0)
            b1e.push_status(50.4)
            m1e.poll()
            for t_step in (0.2, 0.4, 0.6, 0.8):
                t1e[0] = t_step
                b1e.push_status(50.4)
                m1e.poll()
            assert clamp_writes(b1e.tx) == [pytest.approx(50.4)]
            assert m1e._expected_clamp == pytest.approx(50.4)
            assert m1e.setup_error is not None and "50.4 V" in m1e.setup_error
            assert_safe_robot_blocked(m1e)

            # 1F: Post-silence BusError + sag MUST keep 50.4 V; subsequent genuine >silence bench recovery restores 48.0 V
            t1f = [0.0]
            b1f = ScriptedBus()
            m1f = pb.Monitor(
                b1f,
                pb.PowerSource.BENCH,
                lambda c=t1f: c[0],
                silence=3.0,
                overcurrent=20.0,
                state_file=tmp_path / f"1f-{clamp_flag}",
                verify_every=None,
            )
            for t_step in (5.0, 5.2, 5.4, 5.6):
                t1f[0] = t_step
                b1f.push_status(50.4)
                m1f.poll()
            b1f.fail_on.add(pb.Param.OVERCURRENT)
            t1f[0] = 5.8
            b1f.push_status(50.4)
            m1f.poll()
            assert clamp_writes(b1f.tx) == [pytest.approx(50.4)]
            assert m1f._source_refused is not None
            b1f.fail_on.clear()
            t1f[0] = 6.0
            b1f.push_status(48.8)
            m1f.poll()
            t1f[0] = 6.9
            b1f.push_status(48.8)
            m1f.poll()
            assert clamp_writes(b1f.tx) == [pytest.approx(50.4), pytest.approx(50.4)]
            assert m1f._expected_clamp == pytest.approx(50.4)
            assert m1f.setup_error is not None and "50.4 V" in m1f.setup_error
            assert_safe_robot_blocked(m1f)
            # Genuine >silence outage: pack unplugged and 48.0 V bench supply plugged back in (0.8 s confirms)
            for t_step in (10.5, 10.7, 10.9, 11.1, 11.3):
                t1f[0] = t_step
                b1f.push_status(48.0)
                m1f.poll()
            assert clamp_writes(b1f.tx) == [pytest.approx(50.4), pytest.approx(50.4), pytest.approx(48.0)]
            assert m1f._expected_clamp == pytest.approx(48.0)
            assert m1f._source_refused is None and m1f.setup_error is None


def test_monitor_post_silence_bench_regen_spike_does_not_falsely_latch_pack_refusal(tmp_path) -> None:
    """R17 OPUS-R16-1: a transient 40 ms 51.0 V braking spike right after >= 3 s silence on BENCH
    must keep the robot blocked during the brief confirmation window without writing 48.0 V or 50.4 V
    or persisting a key-cycle record, and then cleanly write 48.0 V with setup_error=None once 48.0 V
    returns; whereas a sustained 50.4 V pack after silence (auto_report True or False) confirms within
    BENCH_REGEN_WINDOW, writes 50.4 V, and stays latched across subsequent load sags."""
    from lowlevel.safety import LIMITS

    class PostSilenceBoard:
        def __init__(self, *, auto_report: bool = True, volts: float = 48.0) -> None:
            self.auto_report = auto_report
            self.volts = volts
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.writes: list[tuple[pb.Param, float]] = []
            self.queries = 0

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.queries += 1
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, True, ())))
            elif kind == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                self.writes.append((p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) Exact Opus R16 scenario: 200 Hz steady 48.0 V -> 3.5 s silence -> 40 ms 51.0 V spike -> 20 s steady 48.0 V
    sf1 = tmp_path / "opus-spike40ms"
    t1 = [0.0]
    b1 = PostSilenceBoard(auto_report=True)
    m1 = pb.Monitor(
        b1,
        pb.PowerSource.BENCH,
        lambda: t1[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf1,
    )
    for step in range(200):  # 0.000..0.995 s at 200 Hz
        t1[0] = round(step * 0.005, 6)
        b1.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m1.poll()
    # 3.5 s silence, then 40 ms 51.0 V spike (4.505..4.540 s)
    for step in range(8):
        t1[0] = round(4.505 + step * 0.005, 6)
        b1.rx.append(pb.status_frame(pb.Status(51.0, 51.0, 0.2, 30.0, True, ())))
        m1.poll()
        assert [v for p, v in b1.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [], (
            "must write neither 48.0 V nor 50.4 V during 40 ms post-silence spike"
        )
        assert b1.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b1.params[pb.Param.REMOTE_CONTROL] == 1
        assert m1.setup_error is not None and "bench" in m1.setup_error
        assert not sf1.exists()
    # Steady 48.0 V returns for 20 s
    for step in range(4000):
        t1[0] = round(4.545 + step * 0.005, 6)
        b1.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        m1.poll()
    assert m1.restarts == 1
    assert [round(v, 2) for p, v in b1.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [48.0]
    assert b1.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m1.setup_error is None and m1.key_cycle_owed is None and not sf1.exists()

    # 2) Post-silence 40 ms 51.0 V spike on auto_report=False board: confirm query gets 48.0 V -> writes 48.0 V
    sf2 = tmp_path / "opus-spike-no-auto"
    t2 = [0.0]
    b2 = PostSilenceBoard(auto_report=False, volts=48.0)
    m2 = pb.Monitor(
        b2,
        pb.PowerSource.BENCH,
        lambda: t2[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=sf2,
    )
    t2[0] = 4.5
    b2.rx.append(pb.status_frame(pb.Status(51.0, 51.0, 0.2, 30.0, True, ())))
    m2.poll()
    assert [v for p, v in b2.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [] and m2.setup_error is not None
    t2[0] = 4.70  # confirm query goes out; board answers 48.0 V
    m2.poll()
    t2[0] = 4.71  # single 48.0 V frame does not clear yet (could be a pack load sag inside the window)
    m2.poll()
    assert [v for p, v in b2.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [] and m2.setup_error is not None
    # Subsequent confirm queries confirm continuous 48.0 V across BENCH_REGEN_WINDOW, then write 48.0 V
    for q_t in (4.91, 4.92, 5.12, 5.13, 5.33, 5.34, 5.54, 5.55):
        t2[0] = q_t
        m2.poll()
    assert m2.restarts == 1 and b2.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m2.setup_error is None and not sf2.exists()

    # 3) Single post-silence 51.0 V frame followed by permanent silence -> stops fast confirm queries, stays blocked, 0 clamp writes
    class DeadAfterFirstBus(PostSilenceBoard):
        def send(self, frame: pb.Frame) -> None:
            if (frame.can_id >> 24) == pb.Type.QUERY:
                self.queries += 1
            elif (frame.can_id >> 24) == pb.Type.WRITE_PARAM:
                super().send(frame)

    t3 = [0.0]
    b3 = DeadAfterFirstBus()
    m3 = pb.Monitor(
        b3,
        pb.PowerSource.BENCH,
        lambda: t3[0],
        silence=LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after,
        overcurrent=LIMITS.branch_overcurrent_stand,
        state_file=tmp_path / "opus-dead-after-spike",
    )
    t3[0] = 4.5
    b3.rx.append(pb.status_frame(pb.Status(51.0, 51.0, 0.2, 30.0, True, ())))
    m3.poll()
    for step in range(1, 1000):  # +4.0 s at 250 Hz
        t3[0] = round(4.5 + step * 0.004, 6)
        m3.poll()
    assert [v for p, v in b3.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [] and m3.restarts == 0 and m3.setup_error is not None
    assert b3.queries <= 5, f"must not flood confirm queries during post-silence outage, got {b3.queries}"

    # 4) Sustained 50.4 V pack after 3.5 s silence (both auto_report=True and False) writes 50.4 V & stays latched on sag
    for auto_rep in (True, False):
        sf4 = tmp_path / f"opus-sustained-pack-{auto_rep}"
        t4 = [0.0]
        b4 = PostSilenceBoard(auto_report=auto_rep, volts=50.4)
        m4 = pb.Monitor(
            b4,
            pb.PowerSource.BENCH,
            lambda c=t4: c[0],
            silence=LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after,
            overcurrent=LIMITS.branch_overcurrent_stand,
            state_file=sf4,
        )
        t4[0] = 4.5
        b4.rx.append(pb.status_frame(pb.Status(50.4, 50.4, 0.2, 30.0, True, ())))
        m4.poll()
        assert [v for p, v in b4.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [] and m4.setup_error is not None
        for step in range(1, 250):  # 4.505..5.750 s at 200 Hz
            t4[0] = round(4.5 + step * 0.005, 6)
            if auto_rep and step % 4 == 0:
                b4.rx.append(pb.status_frame(pb.Status(50.4, 50.4, 0.2, 30.0, True, ())))
            m4.poll()
        assert m4.restarts == 1
        assert [round(v, 2) for p, v in b4.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [50.4]
        assert m4.setup_error is not None and "50.4 V" in m4.setup_error
        # Subsequent load sag to 48.8 V must NEVER clear refusal or write 48.0 V
        for step in range(1, 40):
            t4[0] = round(5.8 + step * 0.1, 6)
            b4.rx.append(pb.status_frame(pb.Status(48.8, 48.8, 0.2, 30.0, True, ())))
            m4.poll()
        assert [round(v, 2) for p, v in b4.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [50.4]
        assert m4.setup_error is not None and "50.4 V" in m4.setup_error


def test_monitor_resets_high_volts_since_on_out_of_range_status_frames(tmp_path) -> None:
    """R17 NEON-R16-3 & CARBON-R16-3: out-of-range status frames (< 15 V or > 70 V) arriving between
    two isolated > 49.0 V bench spikes must reset _high_volts_since (and _awaiting_confirm_query) so
    non-continuous spikes separated by corrupt/brownout telemetry never stitch into a false pack refusal."""

    class RecordingBus:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.writes: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            if (frame.can_id >> 24) == pb.Type.WRITE_PARAM:
                self.writes.append(frame)

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    for bad_v in (0.0, 14.0, 75.0, 491.7):
        t = [0.0]
        bus = RecordingBus()
        mon = pb.Monitor(
            bus,
            pb.PowerSource.BENCH,
            lambda c=t: c[0],
            silence=3.0,
            overcurrent=20.0,
            state_file=tmp_path / f"oor-{bad_v}",
            verify_every=None,
        )
        t[0] = 1.00
        bus.rx.append(pb.status_frame(pb.Status(50.0, 50.0, 0.2, 30.0, True, ())))
        mon.poll()
        assert mon._high_volts_since == pytest.approx(1.00)
        for step_t in (1.25, 1.50, 1.75):
            t[0] = step_t
            bus.rx.append(pb.status_frame(pb.Status(bad_v, bad_v, 0.2, 30.0, True, ())))
            mon.poll()
            assert mon._high_volts_since is None, f"OOR frame {bad_v} V must reset _high_volts_since"
        t[0] = 1.85
        bus.rx.append(pb.status_frame(pb.Status(50.0, 50.0, 0.2, 30.0, True, ())))
        mon.poll()
        assert mon._source_refused is None
        assert mon.setup_error is None
        assert mon.restarts == 0
        assert bus.writes == []


def test_configure_partial_reply_live_board_surfaces_lost_readbacks(tmp_path) -> None:
    """R17 CARBON-R16-2: Setup.lost_readbacks must return () ONLY when all three startup probes
    (input_volts, stored, overcurrent_stored) timed out (offline board, keeping M22 killed), while a
    partial-reply live board that drops read_status() + one READ_PARAM while answering the other
    must surface lost_readbacks / readback_lost on both PACK and BENCH."""

    class PartialBoard:
        def __init__(self, *, answer_params: set[pb.Param]) -> None:
            self.answer_params = answer_params
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.answer_params:
                    self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    clk = Clock()

    # 1) read_status() and 0x8003 drop while 0x8001 answers -> PACK surfaces lost 0x8003 into Monitor.report()
    b_pack = PartialBoard(answer_params={pb.Param.OVERCURRENT})
    setup_pack = pb.configure(
        b_pack, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=20.0, state_file=tmp_path / "part-pack"
    )
    assert setup_pack.input_volts is None and setup_pack.stored is None and setup_pack.overcurrent_stored == pytest.approx(20.0)
    assert setup_pack.lost_readbacks == (pb.Param.DISCHARGE_VOLTAGE,)
    assert setup_pack.readback_lost is not None and "0x8003" in setup_pack.readback_lost and "0x8001" not in setup_pack.readback_lost
    mon_pack = pb.Monitor(
        b_pack,
        pb.PowerSource.PACK,
        clk.now,
        silence=3.0,
        overcurrent=20.0,
        answered=setup_pack.answered,
        lost_readbacks=setup_pack.lost_readbacks,
        state_file=tmp_path / "part-pack",
    )
    assert mon_pack.readback_lost is not None and "0x8003" in mon_pack.readback_lost
    assert "readback_lost" in mon_pack.report()

    # 2) Same partial-reply live board on BENCH -> PowerSetupRefused carries readback_lost for 0x8003
    b_bench = PartialBoard(answer_params={pb.Param.OVERCURRENT})
    with pytest.raises(pb.PowerSetupRefused) as exc_bench:
        pb.configure(
            b_bench, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0, state_file=tmp_path / "part-bench"
        )
    assert exc_bench.value.readback_lost is not None
    assert "0x8003" in exc_bench.value.readback_lost and "0x8001" not in exc_bench.value.readback_lost

    # 3) Symmetric: read_status() and 0x8001 drop while 0x8003 answers -> lost_readbacks == (OVERCURRENT,)
    b_sym = PartialBoard(answer_params={pb.Param.DISCHARGE_VOLTAGE})
    setup_sym = pb.configure(
        b_sym, pb.PowerSource.PACK, clk.now, clk.sleep, overcurrent=20.0, state_file=tmp_path / "part-sym"
    )
    assert setup_sym.lost_readbacks == (pb.Param.OVERCURRENT,)
    assert setup_sym.readback_lost is not None and "0x8001" in setup_sym.readback_lost and "0x8003" not in setup_sym.readback_lost

    # 4) Completely offline board (all three None) still returns empty lost_readbacks (M22)
    setup_off = pb.configure(
        PartialBoard(answer_params=set()),
        pb.PowerSource.PACK,
        clk.now,
        clk.sleep,
        overcurrent=20.0,
        state_file=tmp_path / "part-off",
    )
    assert setup_off.lost_readbacks == () and setup_off.readback_lost is None


def test_witness_power_cycle_resets_silence_on_intervening_board_replies() -> None:
    """R17 OPUS-R16-2: kill mutant M6 (deleting the silence_since / last_silent_at / silent_probes
    reset on saw_status in witness_power_cycle()). Short OFF bursts separated by board replies MUST
    NEVER stitch together into a false >= 5 s witnessed power cycle, while a genuine >= 5 s pull
    after an earlier short pull still succeeds."""

    class PullScheduleBoard:
        def __init__(self, off_windows: list[tuple[float, float]]) -> None:
            self.off_windows = off_windows
            self.time = 0.0
            self.in_flight: list[tuple[float, pb.Frame]] = []

        def _is_off(self) -> bool:
            return any(a <= self.time < b for a, b in self.off_windows)

        def send(self, frame: pb.Frame) -> None:
            if self._is_off():
                return
            if (frame.can_id >> 24) == pb.Type.QUERY:
                self.in_flight.append(
                    (self.time + 0.002, pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
                )

        def receive(self) -> list[pb.Frame]:
            if self._is_off():
                self.in_flight.clear()
                return []
            ready = [f for ready_at, f in self.in_flight if ready_at <= self.time]
            self.in_flight = [(ready_at, f) for ready_at, f in self.in_flight if ready_at > self.time]
            return ready

    # 1) Two 3.0 s pulls separated by 1.0 s ON -> must refuse (M6 falsely witnesses ~6.95 s!)
    b_two3 = PullScheduleBoard([(0.30, 3.30), (4.30, 7.30)])
    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(
            b_two3, lambda: b_two3.time, lambda s: setattr(b_two3, "time", round(b_two3.time + s, 6)),
            min_silence=5.0, timeout=12.0,
        )

    # 2) Two 2.6 s pulls separated by 0.5 s ON -> must refuse (M6 falsely witnesses ~5.60 s!)
    b_two26 = PullScheduleBoard([(0.30, 2.90), (3.40, 6.00)])
    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(
            b_two26, lambda: b_two26.time, lambda s: setattr(b_two26, "time", round(b_two26.time + s, 6)),
            min_silence=5.0, timeout=12.0,
        )

    # 3) Five 1.2 s pulls separated by 0.5 s ON -> must refuse (M6 falsely witnesses ~6.25 s!)
    b_five = PullScheduleBoard([(round(0.30 + i * 1.70, 6), round(1.50 + i * 1.70, 6)) for i in range(5)])
    with pytest.raises(pb.PowerSetupRefused):
        pb.witness_power_cycle(
            b_five, lambda: b_five.time, lambda s: setattr(b_five, "time", round(b_five.time + s, 6)),
            min_silence=5.0, timeout=12.0,
        )

    # 4) Positive control: a short 2.0 s pull followed by 0.5 s ON and then a genuine 5.5 s continuous pull succeeds
    b_good = PullScheduleBoard([(0.30, 2.30), (2.80, 8.30)])
    witnessed = pb.witness_power_cycle(
        b_good, lambda: b_good.time, lambda s: setattr(b_good, "time", round(b_good.time + s, 6)),
        min_silence=5.0, timeout=15.0,
    )
    assert witnessed >= 5.0


def test_monitor_sub_silence_bench_to_pack_swap_confirms_before_writing_across_all_resetup_paths(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R18/R19/R20 CARBON-R17-1/R18-1/R19-1 & OPUS-R18-1/R19-1/R19-2: Monitor uses unified time-ordered
    voltage confirmation on EVERY pending PowerSource.BENCH re-setup — applying the clamp-independent baseline
    (0x8001 trip, 0x6004=1 RF-off, auto_report(True)) immediately while ALWAYS requiring BENCH_REGEN_WINDOW of
    unbroken observed fresh <= BENCH_MAX_INPUT readings before writing 0x8003=48.0 V. Live-run bench-to-50.4V-pack
    swaps (both > 0.4 s sub-silence and <= 0.4 s fast swaps, across verify_every, auto_report=False queried
    replies, BusError retries, OOR brownout frames, pre-charge 48.8 V frames, and mid-window load sags) never
    write 48.0 V onto a 50.4 V pack, immediately block SafeRobot during confirmation, and write ONLY 50.4 V once
    confirmed; while a transient 100 ms braking spike after a 0.45 s gap still cleanly settles to 48.0 V."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class LiveSwapBoard:
        def __init__(self, *, fail_first_write: bool = False) -> None:
            self.v = 48.0
            self.now = 0.0
            self.fail_first_write = fail_first_write
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.clamp_writes: list[tuple[float, float]] = []
            self.pending: list[pb.Frame] = []

        def emit_status(self, volts: float | None = None) -> None:
            v = self.v if volts is None else volts
            self.pending.append(pb.status_frame(pb.Status(v, v, 0.5, 25.0, True, ())))

        def swap_to_pack(self, volts: float = 50.4, *, oc: float = 20.0) -> None:
            self.v = volts
            self.params = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: oc,
                pb.Param.REMOTE_CONTROL: 0,
            }

        def receive(self) -> list[pb.Frame]:
            out, self.pending = self.pending, []
            return out

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.emit_status()
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.pending.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                if self.fail_first_write:
                    self.fail_first_write = False
                    raise BusError("can4 TX transient error")
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

    def assert_safe_robot_blocked(mon: pb.Monitor) -> None:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None
        assert robot.supervisor.mode is not Mode.RUNNING

    for clamp_flag in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", clamp_flag)

            # 1) verify_every + 0.45 s swap (9.50 -> 9.95 s): blocks SafeRobot during confirmation,
            #    writes ZERO 48.0 V frames, confirms 50.4 V at +0.8 s, and stays latched on load sag.
            b1 = LiveSwapBoard()
            m1 = pb.Monitor(
                b1,
                pb.PowerSource.BENCH,
                lambda b=b1: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-v045-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                b1.now = t
                b1.emit_status()
                m1.poll()
                t = round(t + 0.05, 3)
            b1.swap_to_pack(50.4, oc=20.0)
            for t_step in (9.95, 10.00, 10.05, 10.10):
                b1.now = t_step
                b1.emit_status()
                m1.poll()
            assert b1.clamp_writes == [], f"must not write 48.0 V during confirmation: {b1.clamp_writes}"
            assert b1.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
            assert m1.setup_error is not None and "50.4 V" in m1.setup_error and "confirming" in m1.setup_error
            assert_safe_robot_blocked(m1)
            # Sustained 50.4 V confirms at t=10.75 (9.95 + 0.80) and writes ONLY 50.4 V
            for step in range(1, 20):
                b1.now = round(10.10 + step * 0.05, 3)
                b1.emit_status()
                m1.poll()
            assert [v for _, v in b1.clamp_writes] == [pytest.approx(50.4)]
            assert m1.restarts == 1 and m1.resetups == 1
            assert m1.setup_error is not None and "50.4 V" in m1.setup_error
            # Subsequent load sag to 48.8 V never clears refusal or writes 48.0 V
            b1.v = 48.8
            for step in range(60):
                b1.now = round(11.10 + step * 0.05, 3)
                b1.emit_status()
                m1.poll()
            assert [v for _, v in b1.clamp_writes] == [pytest.approx(50.4)]
            assert b1.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
            assert_safe_robot_blocked(m1)

            # 2) verify_every + 0.95 s swap (9.00 -> 9.95 s) with oc=80.0: single 50.4 V write, restarts==1
            b2 = LiveSwapBoard()
            m2 = pb.Monitor(
                b2,
                pb.PowerSource.BENCH,
                lambda b=b2: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-v095-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 9.00 + 1e-9:
                b2.now = t
                b2.emit_status()
                m2.poll()
                t = round(t + 0.05, 3)
            b2.swap_to_pack(50.4, oc=80.0)
            for step in range(30):
                b2.now = round(9.95 + step * 0.05, 3)
                b2.emit_status()
                m2.poll()
            assert [v for _, v in b2.clamp_writes] == [pytest.approx(50.4)]
            assert b2.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
            assert m2.restarts == 1 and m2.resetups == 1

            # 3) auto_report=False short restart: query #1 sees 48.0 V, query #2 sees 50.4 V -> 0x8003 writes ONLY 50.4 V
            b3 = LiveSwapBoard()
            m3 = pb.Monitor(
                b3,
                pb.PowerSource.BENCH,
                lambda b=b3: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-noauto-{clamp_flag}",
                verify_every=None,
            )
            b3.now = 0.0
            b3.emit_status()
            m3.poll()
            # Query #1 at t=2.25 sees 48.0 V (_queried_replies=1)
            b3.now = 2.25
            m3.poll()
            b3.now = 2.30
            m3.poll()
            assert m3._queried_replies == 1
            # Swap to 50.4 V pack with auto_report=False; query #2 at t=4.55 sees 50.4 V (_queried_replies=2)
            b3.swap_to_pack(50.4, oc=80.0)
            b3.now = 4.55
            m3.poll()
            b3.now = 4.60
            m3.poll()
            assert b3.clamp_writes == [], f"auto_report=False query #2 must confirm before writing: {b3.clamp_writes}"
            assert m3.setup_error is not None and "50.4 V" in m3.setup_error
            assert_safe_robot_blocked(m3)
            for step in range(1, 30):
                b3.now = round(4.60 + step * 0.05, 3)
                m3.poll()
            assert [v for _, v in b3.clamp_writes] == [pytest.approx(50.4)]
            assert m3.restarts == 1 and m3.resetups == 1

            # 4) BusError retry on already-pending _setup_owed + 0.55 s swap to 50.4 V before 1.0 s QUERY_EVERY retry
            b4 = LiveSwapBoard(fail_first_write=True)
            m4 = pb.Monitor(
                b4,
                pb.PowerSource.BENCH,
                lambda b=b4: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-buserr-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 9.95 + 1e-9:
                b4.now = t
                if t == 9.50:
                    b4.params[pb.Param.OVERCURRENT] = 80.0
                b4.emit_status()
                m4.poll()
                t = round(t + 0.05, 3)
            for t_step in (10.00, 10.05, 10.45):
                b4.now = t_step
                b4.emit_status()
                m4.poll()
            assert b4.clamp_writes == [] and m4.setup_error is not None and "can4 TX transient error" in m4.setup_error
            # 0.55 s swap (10.45 -> 11.00) to 50.4 V pack before 11.05 retry
            b4.swap_to_pack(50.4, oc=80.0)
            b4.now = 11.00
            b4.emit_status()
            m4.poll()
            assert b4.clamp_writes == []
            assert m4.setup_error is not None and "can4 TX transient error" in m4.setup_error and "50.4 V" in m4.setup_error
            for t_step in (11.05, 11.10):
                b4.now = t_step
                b4.emit_status()
                m4.poll()
            assert b4.clamp_writes == [], f"BusError retry after 0.55 s swap must confirm first: {b4.clamp_writes}"
            assert b4.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b4.params[pb.Param.REMOTE_CONTROL] == 1
            assert m4.setup_error is not None and "50.4 V" in m4.setup_error
            for step in range(1, 20):
                b4.now = round(11.10 + step * 0.05, 3)
                b4.emit_status()
                m4.poll()
            assert [v for _, v in b4.clamp_writes] == [pytest.approx(50.4)]
            assert m4.restarts == 1 and m4.resetups == 1

            # 5) OOR brownout frame (0.0 V) at t=9.95 bridging a swap -> pre-gap 48.0 V cleared, writes ONLY 50.4 V
            b5 = LiveSwapBoard()
            m5 = pb.Monitor(
                b5,
                pb.PowerSource.BENCH,
                lambda b=b5: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-oor-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                b5.now = t
                b5.emit_status()
                m5.poll()
                t = round(t + 0.05, 3)
            b5.swap_to_pack(50.4, oc=80.0)
            b5.now = 9.95
            b5.emit_status(0.0)  # brownout OOR frame right after 0.45 s gap
            m5.poll()
            for t_step in (10.00, 10.05, 10.10):
                b5.now = t_step
                b5.emit_status(50.4)
                m5.poll()
            assert b5.clamp_writes == [], f"OOR brownout must not let stale 48.0 V slip through: {b5.clamp_writes}"
            for step in range(1, 20):
                b5.now = round(10.10 + step * 0.05, 3)
                b5.emit_status(50.4)
                m5.poll()
            assert [v for _, v in b5.clamp_writes] == [pytest.approx(50.4)]
            assert m5.restarts == 1 and m5.resetups == 1

            # 6) Negative control: 0.45 s gap + transient 100 ms 51.0 V spike returning to 48.0 V settles cleanly to 48.0 V
            b6 = LiveSwapBoard()
            m6 = pb.Monitor(
                b6,
                pb.PowerSource.BENCH,
                lambda b=b6: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-spike-ok-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                b6.now = t
                b6.emit_status()
                m6.poll()
                t = round(t + 0.05, 3)
            b6.params[pb.Param.OVERCURRENT] = 80.0
            for t_step in (9.95, 10.00, 10.05):
                b6.now = t_step
                b6.emit_status(51.0)
                m6.poll()
            assert b6.clamp_writes == [] and m6.setup_error is not None
            for t_step in (10.10, 10.15):
                b6.now = t_step
                b6.emit_status(48.0)
                m6.poll()
            assert b6.clamp_writes == [] and m6.setup_error is not None
            for step in range(2, 20):
                b6.now = round(10.10 + step * 0.05, 3)
                b6.emit_status(48.0)
                m6.poll()
            assert [v for _, v in b6.clamp_writes] == [pytest.approx(48.0)]
            assert m6.setup_error is None and m6.restarts == 1 and m6.resetups == 1

            # 7) Sub-silence swap to auto_report=False 50.4 V pack where verify_every fires BEFORE query_after
            #    (no status since pre-swap 48.0 V > 0.4 s ago): must NOT write 48.0 V on stale pre-gap voltage!
            b7 = LiveSwapBoard()
            m7 = pb.Monitor(
                b7,
                pb.PowerSource.BENCH,
                lambda b=b7: b.now,
                silence=LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after,
                overcurrent=20.0,
                state_file=tmp_path / f"swap-stale-verify-{clamp_flag}",
                verify_every=10.0,
            )
            t = 0.0
            while t <= 7.95 + 1e-9:
                b7.now = t
                b7.emit_status()
                m7.poll()
                t = round(t + 0.05, 3)
            # 2.00 s swap (7.95 -> 9.95) to 50.4 V pack with auto_report=False (no unsolicited status frames!)
            b7.swap_to_pack(50.4, oc=80.0)
            # verify_every fires at t=10.00 (2.05 s since last status < query_after=2.2 s); reply arrives at t=10.05
            for t_step in (10.00, 10.05):
                b7.now = t_step
                m7.poll()
            assert b7.clamp_writes == [], f"stale pre-gap status must NEVER authorize 48.0 V write: {b7.clamp_writes}"
            assert m7.setup_error is not None
            assert_safe_robot_blocked(m7)
            for step in range(1, 30):
                b7.now = round(10.05 + step * 0.05, 3)
                m7.poll()
            assert [v for _, v in b7.clamp_writes] == [pytest.approx(50.4)]
            assert m7.restarts == 1 and m7.resetups == 1
            assert m7.setup_error is not None and "50.4 V" in m7.setup_error


def test_real_hardware_and_daemon_propagate_readback_lost_on_post_configure_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R18 NEON-R17-2: when SerialReader or ServoBus raises OSError/FileNotFoundError inside
    RealHardware._open() AFTER powerboard.configure() already sent blind writes (setup.readback_lost != None),
    RealHardware must attach readback_lost onto the escaping exception and daemon.main() must print
    WARNING: <readback_lost> before SystemExit (and similarly if configure() hits BusError after
    sending 0x8003 blind)."""
    from lowlevel import daemon as daemon_mod
    from lowlevel import real
    from lowlevel.bus import BusError

    class DummyCanBus:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

        def close(self) -> None:
            pass

    class DropOneReadBoard:
        def __init__(
            self,
            *,
            drop_param: pb.Param | None,
            volts: float = 48.0,
            fail_oc_write: bool = False,
        ) -> None:
            self.drop_param = drop_param
            self.volts = volts
            self.fail_oc_write = fail_oc_write
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is self.drop_param:
                    return
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if self.fail_oc_write and p is pb.Param.OVERCURRENT:
                    raise BusError("can4 ENOBUFS on 0x8001")
                self.params[p] = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    def run_daemon_start(
        *,
        board: DropOneReadBoard,
        source: pb.PowerSource,
        imu_fail: bool = False,
        servo_fail: bool = False,
        state_name: str,
    ) -> tuple[str, str]:
        t = [0.0]
        sf = tmp_path / state_name
        cfg = real.RealConfig(lower="stand", power_source=source)
        with monkeypatch.context() as mp:
            mp.setattr(pb, "KEY_CYCLE_STATE", sf)
            mp.setattr(real.RealConfig, "load", staticmethod(lambda: cfg))
            mp.setattr(real, "claim_actuators", lambda: 0)
            mp.setattr(real, "release_actuators", lambda fd: None)
            mp.setattr(real, "SocketCanBus", lambda ch: board if ch == cfg.power_channel else DummyCanBus())
            mp.setattr(real.time, "monotonic", lambda: t[0])
            mp.setattr(real.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))

            def make_imu(port, clock):
                if imu_fail:
                    raise FileNotFoundError(f"could not open port {port}")
                return DummyCanBus()

            def make_servos(port, mounts):
                if servo_fail:
                    raise OSError(f"could not open port {port}")
                return DummyCanBus()

            mp.setattr(real, "SerialReader", make_imu)
            mp.setattr(real, "ServoBus", make_servos)
            mp.setattr("sys.argv", ["daemon", "--real", "--port", "0"])
            with pytest.raises(SystemExit) as exc_info:
                daemon_mod.main()
        return capsys.readouterr().out, str(exc_info.value.code)

    # 1) Dropped 0x8003 pre-write read + SerialReader FileNotFoundError -> WARNING names 0x8003
    b_imu = DropOneReadBoard(drop_param=pb.Param.DISCHARGE_VOLTAGE, volts=48.0)
    out_imu, exit_imu = run_daemon_start(
        board=b_imu, source=pb.PowerSource.BENCH, imu_fail=True, state_name="r18-imu-fail"
    )
    assert b_imu.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert "/dev/tk1-imu" in exit_imu
    assert "WARNING:" in out_imu and "0x8003" in out_imu and "0x8001" not in out_imu

    # 2) Dropped 0x8001 pre-write read + ServoBus OSError -> WARNING names 0x8001
    b_srv = DropOneReadBoard(drop_param=pb.Param.OVERCURRENT, volts=48.0)
    out_srv, exit_srv = run_daemon_start(
        board=b_srv, source=pb.PowerSource.PACK, servo_fail=True, state_name="r18-servo-fail"
    )
    assert b_srv.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert "/dev/tk1-servos" in exit_srv
    assert "WARNING:" in out_srv and "0x8001" in out_srv and "0x8003" not in out_srv

    # 3) Clean pre-write reads + SerialReader failure -> no spurious readback_lost warning
    b_ok = DropOneReadBoard(drop_param=None, volts=48.0)
    b_ok.params[pb.Param.DISCHARGE_VOLTAGE] = 48.0
    b_ok.params[pb.Param.OVERCURRENT] = 20.0
    out_ok, exit_ok = run_daemon_start(
        board=b_ok, source=pb.PowerSource.BENCH, imu_fail=True, state_name="r18-clean-fail"
    )
    assert "/dev/tk1-imu" in exit_ok
    assert "WARNING:" not in out_ok

    # 4) Dropped 0x8003 read + BusError on OVERCURRENT write -> WARNING still names 0x8003
    b_bus = DropOneReadBoard(drop_param=pb.Param.DISCHARGE_VOLTAGE, volts=48.0, fail_oc_write=True)
    out_bus, exit_bus = run_daemon_start(
        board=b_bus, source=pb.PowerSource.BENCH, state_name="r18-buserr-fail"
    )
    assert "can4 ENOBUFS on 0x8001" in exit_bus
    assert "WARNING:" in out_bus and "0x8003" in out_bus and "0x8001" not in out_bus


def test_monitor_restarts_excludes_no_silence_bench_overvoltage_latch_and_tracks_resetups(tmp_path) -> None:
    """R18 OPUS-R17-1 & OPUS-R17-2: a live (no-silence) BENCH monitor held at 50.4 V latches
    without incrementing `restarts` (`latched=True`, `restarts==0`, `resetups==1`, exposed in
    `report()['resetups']`), while genuine silence / detected restart-reversion re-setups increment
    both `restarts` and `resetups`, and all API docstrings/docs agree without `getattr` workarounds."""

    class LiveBenchBoard:
        def __init__(self) -> None:
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.clamp_writes: list[float] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = struct.unpack_from("<f" if p in pb.FLOAT_PARAMS else "<I", frame.data, 4)[0]
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append(round(float(val), 2))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) Exact Opus R17 probe: continuous 8 ms frames (max gap 0.008 s << silence 3.0 s), 50.4 V from t=5.0 s
    t = [0.0]
    bus = LiveBenchBoard()
    mon = pb.Monitor(
        bus,
        pb.PowerSource.BENCH,
        lambda: t[0],
        silence=3.0,
        overcurrent=20.0,
        state_file=tmp_path / "opus-r17-1",
    )
    for step in range(800):  # t = 0.000..6.392 s at 125 Hz (8 ms spacing, zero silence)
        t[0] = round(step * 0.008, 6)
        v = 50.4 if t[0] >= 5.0 else 48.0
        bus.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))
        mon.poll()
    assert mon._source_refused is not None
    assert bus.clamp_writes == [50.4]
    assert mon.restarts == 0 and mon.resetups == 1
    rep = mon.report()
    assert rep["restarts"] == 0 and rep["resetups"] == 1
    assert rep["setup_error"] is not None and "50.4 V" in rep["setup_error"]

    # 2) Subsequent genuine > silence recovery to 48.0 V confirms over 0.8 s and increments BOTH restarts and resetups
    for step_t in (10.5, 10.7, 10.9, 11.1, 11.3):
        t[0] = step_t
        bus.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        mon.poll()
    t[0] = 11.31
    mon.poll()
    assert bus.clamp_writes == [50.4, 48.0]
    assert mon.restarts == 1 and mon.resetups == 2
    rep2 = mon.report()
    assert rep2["restarts"] == 1 and rep2["resetups"] == 2
    assert rep2["setup_error"] is None

    # 3) Pure silence restart keeps base 4-key report (resetups omitted when equal to restarts)
    t_s = [0.0]
    bus_s = LiveBenchBoard()
    mon_s = pb.Monitor(
        bus_s, pb.PowerSource.BENCH, lambda: t_s[0], silence=3.0, overcurrent=20.0, state_file=tmp_path / "pure-sil"
    )
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        t_s[0] = step_t
        bus_s.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 30.0, True, ())))
        mon_s.poll()
    assert mon_s.restarts == 1 and mon_s.resetups == 1
    assert "resetups" not in mon_s.report()

    # 4) OPUS-R17-2 & R18-2 (M22): behavioral RealHardware test verifying setup.lost_readbacks flows into board_report()
    from lowlevel import real

    class _NoopDevice:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

        def close(self) -> None:
            pass

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "m22-state")
        mp.setattr(real, "claim_actuators", lambda: 0)
        mp.setattr(real, "release_actuators", lambda fd: None)
        mp.setattr(real, "SocketCanBus", lambda ch: _NoopDevice())
        mp.setattr(real.powerboard, "read_status", lambda *a, **k: None)
        mp.setattr(
            real.powerboard,
            "configure",
            lambda *a, **k: pb.Setup(
                full_charge=48.0,
                stored=None,
                overcurrent=k["overcurrent"],
                overcurrent_stored=k["overcurrent"],
                input_volts=48.0,
            ),
        )
        mp.setattr(real, "SerialReader", lambda port, clock: _NoopDevice())
        mp.setattr(real, "ServoBus", lambda port, mounts: _NoopDevice())
        hw = real.RealHardware(real.RealConfig(lower="stand", power_source=pb.PowerSource.BENCH))
        try:
            hw_rep = hw.board_report()
            assert "readback_lost" in hw_rep and hw_rep["readback_lost"] is not None
            assert "0x8003" in hw_rep["readback_lost"] and "0x8001" not in hw_rep["readback_lost"]
        finally:
            hw.close()


def test_monitor_time_ordered_bench_confirm_blocks_precharge_fast_swap_sag_and_periodic_dips(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R19/R20 CARBON-R18-1/R19-1, OPUS-R18-1/R19-1/R19-2, OPUS-R18-2 (M6) & N5: unified continuous-low bench
    confirmation (always requiring BENCH_REGEN_WINDOW of unbroken observed <= 49.0 V before writing 0x8003=48.0 V,
    while sending 0x8001/0x6004/auto_report immediately and bounding hover/periodic dips via BENCH_CONFIRM_TIMEOUT
    and rolling high-voltage accumulation) must never write 48.0 V onto a 50.4 V pack across:
    - Case A: 1.5 s sub-silence swap with 48.8 V pre-charge frame followed by continuous 50.4 V;
    - Case B / Opus S2: <= 0.4 s fast swap (0.30 s gap) 48.0 V -> 50.4 V with verify mismatch;
    - Case C: > 3.0 s post-silence BusError retry on 48.8 V followed by 50.4 V (both > 0.4 s and <= 0.4 s gap);
    - Opus S3: 0.45 s swap -> 50.4 V -> 48.8 V load sag inside the 0.8 s window -> rebound to 50.4 V;
    - Opus N5: periodic 0.50 s dips to 48.7 V after swap to 50.4 V (baseline immediate, latches 50.4 V <= 2.4 s);
    - M6: 0.0 V OOR brownout inside a 0.30 s gap followed by 50.4 V, plus OOR resetting _high_volts_since."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class ScriptedBoard:
        def __init__(self) -> None:
            self.v = 48.0
            self.now = 0.0
            self.fail_writes = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.clamp_writes: list[tuple[float, float]] = []

        def emit_status(self, volts: float | None = None) -> None:
            val = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def swap_to_pack(self, volts: float = 50.4) -> None:
            self.v = volts
            self.params = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.emit_status()
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                if self.fail_writes:
                    raise BusError("tx full")
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def assert_blocked(mon: pb.Monitor) -> None:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None
        assert robot.supervisor.mode is not Mode.RUNNING

    for clamp_flag in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", clamp_flag)

            # Carbon Case A: 1.5 s sub-silence swap; first pre-charge frame 48.8 V then continuous 50.4 V
            ba = ScriptedBoard()
            ma = pb.Monitor(
                ba, pb.PowerSource.BENCH, lambda b=ba: b.now,
                silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                overcurrent=20.0, state_file=tmp_path / f"ca-{clamp_flag}", verify_every=10.0,
            )
            t = 0.0
            while t <= 8.00 + 1e-9:
                ba.now = t
                ba.emit_status(48.0)
                ma.poll()
                t = round(t + 0.05, 3)
            ba.swap_to_pack(50.4)
            ba.now = 9.50
            ba.emit_status(48.8)
            ma.poll()
            for step in range(1, 25):
                ba.now = round(9.50 + step * 0.05, 3)
                ba.emit_status(50.4)
                ma.poll()
            assert [v for _, v in ba.clamp_writes] == [pytest.approx(50.4)]
            assert ma.setup_error is not None and "50.4 V" in ma.setup_error
            assert_blocked(ma)

            # Carbon Case B / Opus S2: <= 0.4 s fast swap (0.30 s gap) 48.0 V -> 50.4 V with verify mismatch
            bb = ScriptedBoard()
            mb = pb.Monitor(
                bb, pb.PowerSource.BENCH, lambda b=bb: b.now,
                silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                overcurrent=20.0, state_file=tmp_path / f"cb-{clamp_flag}", verify_every=0.25,
            )
            bb.now = 0.0
            bb.emit_status(48.0)
            mb.poll()
            bb.swap_to_pack(50.4)
            for step in range(25):
                bb.now = round(0.30 + step * 0.05, 3)
                bb.emit_status(50.4)
                mb.poll()
                if bb.now < 1.10 - 1e-9:
                    assert bb.clamp_writes == [], f"S2 wrote early at t={bb.now}: {bb.clamp_writes}"
            assert [v for _, v in bb.clamp_writes] == [pytest.approx(50.4)]
            assert mb.restarts == 1 and mb.resetups == 1
            assert_blocked(mb)

            # Carbon Case C: > 3.0 s post-silence BusError on 48.8 V pre-charge, then retry at 50.4 V
            for pre_t in (4.30, 4.70):  # covers both > 0.4 s and <= 0.4 s gap to t=5.00
                bc = ScriptedBoard()
                mc = pb.Monitor(
                    bc, pb.PowerSource.BENCH, lambda b=bc: b.now,
                    silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                    overcurrent=20.0, state_file=tmp_path / f"cc-{pre_t}-{clamp_flag}", verify_every=None,
                )
                bc.now = 0.0
                bc.emit_status(48.0)
                mc.poll()
                bc.fail_writes = True
                bc.now = 4.00
                bc.emit_status(48.8)
                mc.poll()
                bc.now = pre_t
                bc.emit_status(48.8)
                mc.poll()
                bc.fail_writes = False
                for step in range(20):
                    bc.now = round(5.00 + step * 0.05, 3)
                    bc.emit_status(50.4)
                    mc.poll()
                    if bc.now < 5.80 - 1e-9:
                        assert bc.clamp_writes == [], f"Case C wrote early at t={bc.now}: {bc.clamp_writes}"
                assert [v for _, v in bc.clamp_writes] == [pytest.approx(50.4)]
                assert mc.restarts == 1 and mc.resetups == 1
                assert_blocked(mc)

            # Opus S3: 0.45 s swap -> 50.4 V -> 48.8 V sag at +0.55 s -> rebound at +0.75 s (ZERO 48.0 V writes!)
            bs3 = ScriptedBoard()
            ms3 = pb.Monitor(
                bs3, pb.PowerSource.BENCH, lambda b=bs3: b.now,
                silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                overcurrent=20.0, state_file=tmp_path / f"s3-{clamp_flag}", verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                bs3.now = t
                bs3.emit_status(48.0)
                ms3.poll()
                t = round(t + 0.05, 3)
            bs3.swap_to_pack(50.4)
            # 9.95..10.45: 50.4 V (verify mismatch at 10.05); 10.50..10.65: 48.8 V sag; 10.70..11.60: 50.4 V rebound
            for step in range(34):
                bs3.now = round(9.95 + step * 0.05, 3)
                v = 48.8 if 10.50 - 1e-9 <= bs3.now <= 10.65 + 1e-9 else 50.4
                bs3.emit_status(v)
                ms3.poll()
                if bs3.now >= 10.05 - 1e-9:
                    assert ms3.setup_error is not None
                    assert_blocked(ms3)
                if bs3.now <= 10.65 + 1e-9:
                    assert bs3.clamp_writes == [], f"Opus S3 wrote during sag at t={bs3.now}: {bs3.clamp_writes}"
                assert all(v == pytest.approx(50.4) for _, v in bs3.clamp_writes), bs3.clamp_writes
            assert [v for _, v in bs3.clamp_writes] == [pytest.approx(50.4)]
            assert bs3.clamp_writes[0][0] <= 10.70 + 0.85
            assert ms3.restarts == 1 and ms3.resetups == 1
            assert_blocked(ms3)

            # Opus N5 (updated R20 OPUS-R19-2): periodic 0.50 s dips to 48.7 V after swap to 50.4 V ->
            # writes 0x8001=20 A & 0x6004=1 immediately, NEVER writes 48.0 V, and latches safe 50.4 V within <= 2.4 s!
            bn5 = ScriptedBoard()
            mn5 = pb.Monitor(
                bn5, pb.PowerSource.BENCH, lambda b=bn5: b.now,
                silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                overcurrent=20.0, state_file=tmp_path / f"n5-{clamp_flag}", verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                bn5.now = t
                bn5.emit_status(48.0)
                mn5.poll()
                t = round(t + 0.05, 3)
            bn5.swap_to_pack(50.4)
            for step in range(100):  # 5.0 s of 0.30 s @ 50.4 V / 0.50 s @ 48.7 V cycles
                bn5.now = round(9.95 + step * 0.05, 3)
                phase = (bn5.now - 9.95) % 0.80
                bn5.emit_status(50.4 if phase < 0.30 - 1e-9 else 48.7)
                mn5.poll()
                if bn5.now >= 10.05 - 1e-9:
                    assert bn5.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
                    assert bn5.params[pb.Param.REMOTE_CONTROL] == 1
            assert [v for _, v in bn5.clamp_writes] == [pytest.approx(50.4)], (
                f"Opus N5 periodic dips must latch safe 50.4 V with ZERO 48.0 V writes: {bn5.clamp_writes}"
            )
            assert bn5.clamp_writes[0][0] <= 10.05 + pb.BENCH_CONFIRM_TIMEOUT + 0.1
            assert mn5.setup_error is not None
            assert_blocked(mn5)

            # M6: 0.0 V OOR brownout frame inside a 0.30 s gap followed by 50.4 V -> ZERO 48.0 V writes
            bm6 = ScriptedBoard()
            mm6 = pb.Monitor(
                bm6, pb.PowerSource.BENCH, lambda b=bm6: b.now,
                silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
                overcurrent=20.0, state_file=tmp_path / f"m6-{clamp_flag}", verify_every=10.0,
            )
            t = 0.0
            while t <= 9.50 + 1e-9:
                bm6.now = t
                bm6.emit_status(48.0)
                mm6.poll()
                t = round(t + 0.05, 3)
            bm6.swap_to_pack(50.4)
            bm6.now = 9.80  # 0.30 s gap <= 0.40 s
            bm6.emit_status(0.0)
            mm6.poll()
            for step in range(1, 22):
                bm6.now = round(9.80 + step * 0.05, 3)
                bm6.emit_status(50.4)
                mm6.poll()
            assert [v for _, v in bm6.clamp_writes] == [pytest.approx(50.4)]
            assert mm6.restarts == 1 and mm6.resetups == 1

    # OOR 0.0 V frame resets _high_volts_since so two 0.40 s high bursts separated by 0.0 V do not stitch into a latch
    boor = ScriptedBoard()
    moor = pb.Monitor(
        boor, pb.PowerSource.BENCH, lambda: boor.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m6-oor-reset", verify_every=None,
    )
    for step_t, volts in (
        (0.0, 50.4), (0.2, 50.4), (0.4, 50.4),
        (0.5, 0.0),  # OOR breaks the continuous high run
        (0.6, 50.4), (0.8, 50.4), (1.0, 50.4), (1.1, 48.0),
    ):
        boor.now = step_t
        boor.emit_status(volts)
        moor.poll()
    assert boor.clamp_writes == [] and moor._source_refused is None

    # Continuous-low confirmation must require an OBSERVED <=49.0 V status at >= _confirm_low_since + 0.8 s,
    # never crediting trailing unobserved silence (0.40 s without status) as continuous low voltage!
    bsil = ScriptedBoard()
    msil = pb.Monitor(
        bsil, pb.PowerSource.BENCH, lambda: bsil.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "no-silence-credit", verify_every=None,
    )
    bsil.now = 5.0
    bsil.emit_status(51.0)  # post-silence spike -> _confirm_saw_high = True
    msil.poll()
    bsil.now = 5.10
    bsil.emit_status(48.0)  # _confirm_low_since = 5.10
    msil.poll()
    bsil.now = 5.50
    bsil.emit_status(48.0)  # _contact = 5.50 (0.40 s observed low)
    msil.poll()
    bsil.now = 5.90  # NO status frame (now - _contact == 0.40 s <= 0.40 s, now - low_since == 0.80 s)
    msil.poll()
    assert bsil.clamp_writes == [], f"must not credit unobserved silence as BENCH_REGEN_WINDOW low: {bsil.clamp_writes}"
    bsil.now = 5.90
    bsil.emit_status(48.0)  # observed 48.0 V at t=5.90 -> _contact - low_since == 0.80 s -> now confirms!
    msil.poll()
    assert [v for _, v in bsil.clamp_writes] == [pytest.approx(48.0)]


def test_monitor_auto_report_off_fresh_status_and_stale_contact_boundary(tmp_path) -> None:
    """R19 CARBON-R18-2 & OPUS-R18-2 (M3, M17, M18, M20):
    1. auto_report=False verify mismatch at t=0.30 s (<= 0.4 s) requests fresh status within 0.2 s and
       never writes 48.0 V onto a 50.4 V pack (kills CARBON-R18-2 & M17).
    2. BusError on the first query_status() at t=0.55 s (> 0.4 s) keeps _need_fresh_status=True and
       retries within 0.2 s (0.16 s), never stalling until query_after (kills CARBON-R18-2 & M3).
    3. Status arrival (48.0 V) on an auto_report=False bench board clears _need_fresh_status and allows
       immediate 48.0 V recovery (kills M3, M17, M18).
    4. Dead board after verify mismatch stays fail-closed without TX flooding (<= 6 queries over 4 s).
    5. Stale-contact boundary with _need_fresh_status=False at 0.45 s and 0.75 s gaps pins
       BENCH_REGEN_WINDOW / 2 (0.4 s) and never writes 48.0 V (kills M20)."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class QuietBoard:
        def __init__(self, *, volts: float = 48.0, answer_queries: bool = True) -> None:
            self.v = volts
            self.now = 0.0
            self.answer_queries = answer_queries
            self.fail_next_query = False
            self.hold_verify_params: set[pb.Param] = set()
            self.held_replies: list[pb.Frame] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.query_times: list[float] = []
            self.clamp_writes: list[tuple[float, float]] = []

        def emit_status(self, volts: float | None = None) -> None:
            val = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.query_times.append(round(self.now, 3))
                if self.fail_next_query:
                    self.fail_next_query = False
                    raise BusError("tx full")
                if self.answer_queries:
                    self.emit_status()
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                reply = pb.param_reply_frame(p, self.params[p])
                if p in self.hold_verify_params:
                    self.held_replies.append(reply)
                else:
                    self.rx.append(reply)
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) auto_report=False verify mismatch at t=0.30 s (<= 0.4 s) on 50.4 V pack
    b1 = QuietBoard()
    m1 = pb.Monitor(
        b1, pb.PowerSource.BENCH, lambda: b1.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "q-fast", verify_every=0.25,
    )
    b1.now = 0.0
    b1.emit_status(48.0)
    m1.poll()
    b1.v = 50.4
    b1.params = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b1.now = 0.25
    m1.poll()  # sends verify reads
    b1.now = 0.30
    m1.poll()  # mismatch reply arrives without status frame in tick
    assert b1.clamp_writes == [], f"<= 0.4 s auto_report=False mismatch must not write 48.0 V: {b1.clamp_writes}"
    assert m1._need_fresh_status is True
    assert b1.query_times == [0.30], f"must query fresh status immediately on mismatch: {b1.query_times}"
    for step in range(1, 30):
        b1.now = round(0.30 + step * 0.05, 3)
        m1.poll()
    assert [v for _, v in b1.clamp_writes] == [pytest.approx(50.4)]
    assert m1.restarts == 1 and m1.resetups == 1

    # 2) auto_report=False verify mismatch at t=0.55 s (> 0.4 s) + BusError on first query_status()
    b2 = QuietBoard()
    m2 = pb.Monitor(
        b2, pb.PowerSource.BENCH, lambda: b2.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "q-buserr", verify_every=0.50,
    )
    b2.now = 0.0
    b2.emit_status(48.0)
    m2.poll()
    b2.v = 50.4
    b2.params = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b2.now = 0.50
    m2.poll()  # sends verify reads
    b2.now = 0.55
    b2.fail_next_query = True
    m2.poll()  # mismatch arrives; first query_status() hits BusError
    assert b2.clamp_writes == []
    assert m2._need_fresh_status is True, "_need_fresh_status must stay True after BusError until status arrives"
    assert b2.query_times == [0.55]
    # Retry MUST fire within 0.2 s (at 0.55 + 0.16 = 0.71 s), not wait for query_after = 2.2 s!
    for step in range(1, 5):
        b2.now = round(0.55 + step * 0.05, 3)  # 0.60, 0.65, 0.70, 0.75
        m2.poll()
    assert len(b2.query_times) >= 2 and b2.query_times[1] - 0.55 <= 0.20 + 1e-9, b2.query_times
    for step in range(5, 35):
        b2.now = round(0.55 + step * 0.05, 3)
        m2.poll()
    assert [v for _, v in b2.clamp_writes] == [pytest.approx(50.4)]
    assert m2.restarts == 1 and m2.resetups == 1

    # 3) auto_report=False verify mismatch on genuine 48.0 V bench board -> baseline restores 20 A immediately,
    #    query within 0.2 s clears _need_fresh_status without writing 48.0 V on 1 sample, and continuous 0.8 s
    #    confirm queries finish 48.0 V setup cleanly (kills M3, M17, M18 & CARBON-R19-1)
    b3 = QuietBoard(volts=48.0)
    m3 = pb.Monitor(
        b3, pb.PowerSource.BENCH, lambda: b3.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "q-bench-ok", verify_every=0.50,
    )
    b3.now = 0.0
    b3.emit_status(48.0)
    m3.poll()
    b3.params[pb.Param.OVERCURRENT] = 80.0
    b3.now = 0.50
    m3.poll()  # sends verify reads
    b3.now = 0.55
    m3.poll()  # mismatch -> baseline writes 20 A & RF-off immediately, queries fresh status immediately
    assert b3.query_times == [0.55] and m3._need_fresh_status is True and b3.clamp_writes == []
    assert b3.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b3.params[pb.Param.REMOTE_CONTROL] == 1
    b3.now = 0.60
    m3.poll()  # single 48.0 V sample clears _need_fresh_status but MUST NOT write 48.0 V yet!
    assert m3._need_fresh_status is False and b3.clamp_writes == []
    for step in range(1, 25):  # fast confirm queries confirm 0.8 s continuous 48.0 V
        b3.now = round(0.60 + step * 0.05, 3)
        m3.poll()
    assert [v for _, v in b3.clamp_writes] == [pytest.approx(48.0)]
    assert b3.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert m3.setup_error is None and m3.restarts == 1

    # 4) Dead board after verify mismatch -> stays fail-closed, no 6.25 Hz TX flood
    b4 = QuietBoard(volts=48.0, answer_queries=False)
    m4 = pb.Monitor(
        b4, pb.PowerSource.BENCH, lambda: b4.now,
        silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "q-dead", verify_every=0.50,
    )
    b4.now = 0.0
    b4.emit_status(48.0)
    m4.poll()
    b4.params[pb.Param.OVERCURRENT] = 80.0
    b4.now = 0.50
    m4.poll()
    for step in range(81):  # 0.55..4.55 s at 20 Hz
        b4.now = round(0.55 + step * 0.05, 3)
        m4.poll()
    assert b4.clamp_writes == [] and m4._need_fresh_status is True and m4.setup_error is not None
    assert len(b4.query_times) <= 6, f"dead bus after verify mismatch flooded queries: {b4.query_times}"

    # 5) M20 killer: stale-contact boundary at 0.45 s and 0.75 s gaps with _need_fresh_status == False
    for gap in (0.45, 0.75):
        b5 = QuietBoard(volts=48.0)
        m5 = pb.Monitor(
            b5, pb.PowerSource.BENCH, lambda b=b5: b.now,
            silence=LIMITS.battery_timeout, query_after=LIMITS.battery_query_after,
            overcurrent=20.0, state_file=tmp_path / f"m20-{gap}", verify_every=0.25,
        )
        b5.now = 0.0
        b5.emit_status(48.0)
        m5.poll()
        # Hold 0x8001 verify reply so verify_blocks_setup stays True at t=0.26 while 0x8003 mismatch arrives with 48.0 V
        b5.hold_verify_params = {pb.Param.OVERCURRENT}
        b5.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
        b5.now = 0.25
        m5.poll()  # sends verify reads; 0x8003 & 0x6004 reply queued, 0x8001 held
        b5.now = 0.26
        b5.emit_status(48.0)  # fresh status in same tick -> _contact=0.26, _need_fresh_status stays False!
        m5.poll()
        assert m5._setup_owed is True and m5._need_fresh_status is False
        # Swap to auto_report=False 50.4 V pack; delayed matching 0x8001 reply arrives after `gap` (0.45 or 0.75 s)
        b5.v = 50.4
        b5.hold_verify_params.clear()
        b5.now = round(0.26 + gap, 3)
        b5.rx.extend(b5.held_replies)
        b5.held_replies.clear()
        m5.poll()
        assert m5._need_fresh_status is False
        assert b5.clamp_writes == [], f"M20: stale {gap} s status must NOT authorize 48.0 V write: {b5.clamp_writes}"
        assert m5.setup_error is not None and "stale" in m5.setup_error
        sim = SimRobot(body=STAND)
        sim.board_report = m5.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None
        assert robot.supervisor.mode is not Mode.RUNNING
        # Once query_after fetches 50.4 V and confirms across BENCH_REGEN_WINDOW, writes ONLY 50.4 V
        for step in range(1, 80):
            b5.now = round(0.26 + gap + step * 0.05, 3)
            m5.poll()
        assert [v for _, v in b5.clamp_writes] == [pytest.approx(50.4)]
        assert m5.restarts == 1 and m5.resetups == 1


def test_post_write_bus_error_and_typed_readback_lost_across_powerboard_and_real(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R19 NEON-R18-1, OPUS-R18-2 (M16) & OPUS-R18-3:
    1. configure() BusError on frames[2] (REMOTE_CONTROL) after dropped 0x8003 pre-read raises typed
       PowerSetupFailed(BusError) with write_sent=True and readback_lost naming 0x8003 (kills M16).
    2. clamp_test() and overcurrent_test() post-write BusError raises typed PowerSetupFailed(BusError)
       with write_sent=True, preserves persisted state_file when stored != written, and carries
       readback_lost when stored is None and *_NEEDS_KEY_CYCLE is True (kills NEON-R18-1).
    3. RealHardware post-configure failure wraps in typed PowerStartupFailed when setup.readback_lost
       is set and re-raises original exception when setup.readback_lost is None (OPUS-R18-3).
    4. Zero readback_lost `# type: ignore[attr-defined]` or raw `getattr(..., 'readback_lost'` hacks
       remain in lowlevel/ or sysid/."""
    from pathlib import Path

    from lowlevel import real
    from lowlevel.bus import BusError

    clk = Clock()

    # 1) M16: configure() frames[2] (REMOTE_CONTROL) BusError after dropped 0x8003 pre-read
    class FailRemoteBoard:
        def __init__(self) -> None:
            self.rx: list[pb.Frame] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 20.0,
            }

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.OVERCURRENT:
                    self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif kind == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.REMOTE_CONTROL:
                    raise BusError("ENOBUFS on 0x6004")

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    with pytest.raises(pb.PowerSetupFailed) as exc_m16:
        pb.configure(
            FailRemoteBoard(), pb.PowerSource.BENCH, clk.now, clk.sleep,
            overcurrent=20.0, state_file=tmp_path / "m16-cfg",
        )
    assert isinstance(exc_m16.value, BusError) and exc_m16.value.write_sent is True
    rbl_m16 = pb.readback_lost_of(exc_m16.value)
    assert rbl_m16 is not None and "0x8003" in rbl_m16 and "0x8001" not in rbl_m16

    # 2) NEON-R18-1: clamp_test() and overcurrent_test() post-write BusError
    class PostWriteReadFailBoard:
        def __init__(self, *, stored_clamp: float | None, stored_oc: float | None) -> None:
            self.stored_clamp = stored_clamp
            self.stored_oc = stored_oc
            self.wrote = False
            self.rx: list[pb.Frame] = []

        def send(self, frame: pb.Frame) -> None:
            kind = frame.can_id >> 24
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(48.0, 48.0, 0.2, 25.0, True, ())))
            elif kind == pb.Type.READ_PARAM:
                if self.wrote:
                    raise BusError("ENOBUFS on post-write readback")
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = self.stored_clamp if p is pb.Param.DISCHARGE_VOLTAGE else self.stored_oc
                if val is not None:
                    self.rx.append(pb.param_reply_frame(p, val))
            elif kind == pb.Type.WRITE_PARAM:
                self.wrote = True

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 2a) clamp_test stored=48.0 != 45.0 -> state file kept, write_sent=True, readback_lost=None
    sf_ct_owed = tmp_path / "ct-post-owed"
    with pytest.raises(pb.PowerSetupFailed) as exc_ct_owed:
        pb.clamp_test(PostWriteReadFailBoard(stored_clamp=48.0, stored_oc=20.0), clk.now, clk.sleep, state_file=sf_ct_owed)
    assert isinstance(exc_ct_owed.value, BusError) and exc_ct_owed.value.write_sent is True
    assert pb.readback_lost_of(exc_ct_owed.value) is None
    owed_ct = pb.load_key_cycle_owed(state_file=sf_ct_owed)
    assert owed_ct is not None and "45.0 V" in owed_ct

    # 2b) clamp_test stored=None -> write_sent=True, readback_lost names 0x8003 (and None when flag False)
    with pytest.raises(pb.PowerSetupFailed) as exc_ct_lost:
        pb.clamp_test(PostWriteReadFailBoard(stored_clamp=None, stored_oc=20.0), clk.now, clk.sleep, state_file=tmp_path / "ct-post-lost")
    assert exc_ct_lost.value.write_sent is True
    rbl_ct = pb.readback_lost_of(exc_ct_lost.value)
    assert rbl_ct is not None and "0x8003" in rbl_ct
    with monkeypatch.context() as mp:
        mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
        with pytest.raises(pb.PowerSetupFailed) as exc_ct_flag_off:
            pb.clamp_test(PostWriteReadFailBoard(stored_clamp=None, stored_oc=20.0), clk.now, clk.sleep, state_file=tmp_path / "ct-post-off")
        assert exc_ct_flag_off.value.write_sent is True and pb.readback_lost_of(exc_ct_flag_off.value) is None

    # 2c) overcurrent_test stored=20.0 != 10.0 -> state file kept, write_sent=True, readback_lost=None
    sf_oc_owed = tmp_path / "oc-post-owed"
    with pytest.raises(pb.PowerSetupFailed) as exc_oc_owed:
        pb.overcurrent_test(PostWriteReadFailBoard(stored_clamp=48.0, stored_oc=20.0), clk.now, clk.sleep, state_file=sf_oc_owed)
    assert isinstance(exc_oc_owed.value, BusError) and exc_oc_owed.value.write_sent is True
    assert pb.readback_lost_of(exc_oc_owed.value) is None
    owed_oc = pb.load_key_cycle_owed(state_file=sf_oc_owed)
    assert owed_oc is not None and "10 A" in owed_oc

    # 2d) overcurrent_test stored=None -> write_sent=True, readback_lost names 0x8001 (and None when flag False)
    with pytest.raises(pb.PowerSetupFailed) as exc_oc_lost:
        pb.overcurrent_test(PostWriteReadFailBoard(stored_clamp=48.0, stored_oc=None), clk.now, clk.sleep, state_file=tmp_path / "oc-post-lost")
    assert exc_oc_lost.value.write_sent is True
    rbl_oc = pb.readback_lost_of(exc_oc_lost.value)
    assert rbl_oc is not None and "0x8001" in rbl_oc
    with monkeypatch.context() as mp:
        mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
        with pytest.raises(pb.PowerSetupFailed) as exc_oc_flag_off:
            pb.overcurrent_test(PostWriteReadFailBoard(stored_clamp=48.0, stored_oc=None), clk.now, clk.sleep, state_file=tmp_path / "oc-post-off")
        assert exc_oc_flag_off.value.write_sent is True and pb.readback_lost_of(exc_oc_flag_off.value) is None

    # 3) RealHardware post-configure failure wraps in PowerStartupFailed iff setup.readback_lost is set
    class _CloseOnly:
        def send(self, frame: pb.Frame) -> None:
            pass

        def receive(self) -> list[pb.Frame]:
            return []

        def close(self) -> None:
            pass

    for stored_val, expected_cls in ((None, pb.PowerStartupFailed), (48.0, FileNotFoundError)):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "KEY_CYCLE_STATE", tmp_path / f"real-wrap-{stored_val}")
            mp.setattr(real, "claim_actuators", lambda: 0)
            mp.setattr(real, "release_actuators", lambda fd: None)
            mp.setattr(real, "SocketCanBus", lambda ch: _CloseOnly())
            mp.setattr(real.time, "sleep", lambda _s: None)
            mp.setattr(real.powerboard, "read_status", lambda *a, **k: None)
            mp.setattr(
                real.powerboard,
                "configure",
                lambda *a, sv=stored_val, **k: pb.Setup(
                    full_charge=48.0,
                    stored=sv,
                    overcurrent=k["overcurrent"],
                    overcurrent_stored=k["overcurrent"],
                    input_volts=48.0,
                ),
            )
            mp.setattr(real, "SerialReader", lambda port, clock: (_ for _ in ()).throw(FileNotFoundError(port)))
            with pytest.raises(expected_cls) as exc_real:
                real.RealHardware(real.RealConfig(lower="stand", power_source=pb.PowerSource.BENCH))
            if stored_val is None:
                assert isinstance(exc_real.value.__cause__, FileNotFoundError)
                rbl = pb.readback_lost_of(exc_real.value)
                assert rbl is not None and "0x8003" in rbl
            else:
                assert pb.readback_lost_of(exc_real.value) is None

    # 4) OPUS-R18-3 hygiene: no monkeypatched readback_lost attribute writes or raw getattr reads in lowlevel/ or sysid/
    repo = Path(__file__).resolve().parents[1]
    for rel in ("lowlevel/powerboard.py", "lowlevel/real.py", "lowlevel/daemon.py", "sysid/bench.py"):
        src = (repo / rel).read_text(encoding="utf-8")
        assert 'getattr(error, "readback_lost"' not in src, rel
        assert "error.readback_lost =" not in src, rel


def test_monitor_r20_unified_bench_confirm_baseline_hover_and_periodic_dips(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R20 CARBON-R19-1, OPUS-R19-1 & OPUS-R19-2:
    1. First-contact <= 49.0 V pre-charge / load-sag frames after any restart (shifted Carbon Case A,
       post-silence XT90-S pre-charge, Opus V1/V4, and auto_report=False query sag seeds 113/174/244)
       must NEVER write 48.0 V onto a 50.4 V pack (0x8001=20 A, 0x6004=1, auto_report(True) go out
       immediately; 0x8003 latches 50.4 V with SafeRobot blocked).
    2. Live-run (no restart) periodic < 0.8 s walking dips (0.56/0.39 s and 0.30/0.50 s) latch 50.4 V
       without falsely latching two separate 0.60 s bench braking bursts separated by >= 0.8 s of 48.0 V.
    3. Hover near 49.0 V (Opus L6 49.3/48.8 V, Opus V5 49.00 +/- 0.02 V, and low-duty 49.1/48.9 V)
       applies 0x8001=20 A & 0x6004=1 immediately on tick 0 and latches safe 50.4 V within
       BENCH_CONFIRM_TIMEOUT (2.4 s), never leaving the board at 80 A / RF-enabled or stalling forever;
       while a 0.60 s post-silence bench braking spike followed by steady 48.0 V still settles to 48.0 V."""
    import random

    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class R20Board:
        def __init__(self, *, auto_report: bool = True) -> None:
            self.now = 0.0
            self.v = 48.0
            self.auto_report = auto_report
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.clamp_writes: list[tuple[float, float]] = []

        def emit(self, v: float | None = None) -> None:
            val = self.v if v is None else v
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def swap_to_pack(self, v: float = 50.4, *, auto_report: bool = True) -> None:
            self.v = v
            self.auto_report = auto_report
            self.params = {
                pb.Param.DISCHARGE_VOLTAGE: 50.4,
                pb.Param.OVERCURRENT: 80.0,
                pb.Param.REMOTE_CONTROL: 0,
            }

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.QUERY:
                self.emit()
            elif k == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def assert_blocked(mon: pb.Monitor) -> None:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        assert robot.board_block() is not None and robot.reset() is not None
        assert robot.supervisor.mode is not Mode.RUNNING

    for clamp_flag in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", clamp_flag)

            # 1a) Exact Carbon R19-1 repro: 1.5 s sub-silence swap to t=10.00, 2 pre-charge frames + 0.65/0.05 s dips
            bc = R20Board()
            mc = pb.Monitor(
                bc, pb.PowerSource.BENCH, lambda b=bc: b.now, LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after, overcurrent=20.0,
                state_file=tmp_path / f"carbon-r19-1-{clamp_flag}", verify_every=10.0,
            )
            t = 0.0
            while t <= 8.50 + 1e-9:
                bc.now = t
                bc.emit(48.0)
                mc.poll()
                t = round(t + 0.05, 3)
            bc.swap_to_pack(50.4)
            bc.now = 10.00
            bc.emit(48.8)
            mc.poll()
            bc.now = 10.02
            bc.emit(48.9)
            mc.poll()
            for step in range(1, 200):
                bc.now = round(10.02 + step * 0.05, 3)
                phase = round((bc.now - 10.07) % 0.70, 3)
                bc.emit(48.8 if phase >= 0.65 - 1e-9 else 50.4)
                mc.poll()
            assert [v for _, v in bc.clamp_writes] == [pytest.approx(50.4)], bc.clamp_writes
            assert bc.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and bc.params[pb.Param.REMOTE_CONTROL] == 1
            assert mc.setup_error is not None
            assert_blocked(mc)

            # 1b) Opus V1 & V4: S3 timeline with k=3 pre-charge frames (V1 steady 50.4 V, V4 + N5 walking dips)
            for label, with_dips in (("v1", False), ("v4", True)):
                bv = R20Board()
                mv = pb.Monitor(
                    bv, pb.PowerSource.BENCH, lambda b=bv: b.now, LIMITS.battery_timeout,
                    query_after=LIMITS.battery_query_after, overcurrent=20.0,
                    state_file=tmp_path / f"opus-{label}-{clamp_flag}", verify_every=10.0,
                )
                t = 0.0
                while t <= 9.50 + 1e-9:
                    bv.now = t
                    bv.emit(48.0)
                    mv.poll()
                    t = round(t + 0.05, 3)
                bv.swap_to_pack(50.4)
                for pre_t in (9.95, 10.00, 10.05):
                    bv.now = pre_t
                    bv.emit(48.8)
                    mv.poll()
                for step in range(1, 160):
                    bv.now = round(10.05 + step * 0.05, 3)
                    if with_dips:
                        phase = (bv.now - 10.10) % 0.80
                        bv.emit(50.4 if phase < 0.30 - 1e-9 else 48.7)
                    else:
                        bv.emit(50.4)
                    mv.poll()
                assert [v for _, v in bv.clamp_writes] == [pytest.approx(50.4)], (label, bv.clamp_writes)
                assert bv.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
                assert bv.params[pb.Param.REMOTE_CONTROL] == 1
                assert mv.setup_error is not None
                assert_blocked(mv)

            # 1c) Post-silence (> 3.0 s) XT90-S pre-charge (1..3 frames of 48.8 V) then 50.4 V
            for k_pre in (1, 3):
                bp = R20Board()
                mp_mon = pb.Monitor(
                    bp, pb.PowerSource.BENCH, lambda b=bp: b.now, LIMITS.battery_timeout,
                    query_after=LIMITS.battery_query_after, overcurrent=20.0,
                    state_file=tmp_path / f"post-sil-pre-{k_pre}-{clamp_flag}", verify_every=10.0,
                )
                bp.now = 0.0
                bp.emit(48.0)
                mp_mon.poll()
                bp.swap_to_pack(50.4)
                for i in range(k_pre):
                    bp.now = round(5.0 + i * 0.05, 3)
                    bp.emit(48.8)
                    mp_mon.poll()
                assert bp.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
                assert bp.params[pb.Param.REMOTE_CONTROL] == 1
                for step in range(k_pre, k_pre + 30):
                    bp.now = round(5.0 + step * 0.05, 3)
                    bp.emit(50.4)
                    mp_mon.poll()
                assert [v for _, v in bp.clamp_writes] == [pytest.approx(50.4)], bp.clamp_writes
                assert mp_mon.setup_error is not None

            # 1d) auto_report=False reboot onto 50.4 V pack + 120 ms sag on first queried sample + 0.56/0.39 s dips
            ba = R20Board(auto_report=False)
            ma = pb.Monitor(
                ba, pb.PowerSource.BENCH, lambda b=ba: b.now, LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after, overcurrent=20.0,
                state_file=tmp_path / f"auto-off-sag-{clamp_flag}", verify_every=6.0,
            )
            for step in range(60):
                ba.now = round(step * 0.05, 3)
                ba.emit(48.0)
                ma.poll()
            ba.swap_to_pack(50.4, auto_report=False)
            for step in range(1, 200):
                ba.now = round(5.95 + step * 0.05, 3)
                # First queried sample lands during 120 ms sag (6.00..6.12 -> 48.6 V), then 0.56/0.39 s dips
                if 6.00 - 1e-9 <= ba.now <= 6.12 + 1e-9:
                    ba.v = 48.6
                else:
                    phase = (ba.now - 6.15) % 0.95
                    ba.v = 50.4 if phase < 0.56 - 1e-9 else 48.6
                if ba.auto_report:
                    ba.emit()
                ma.poll()
            assert [v for _, v in ba.clamp_writes] == [pytest.approx(50.4)], ba.clamp_writes
            assert ba.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and ba.params[pb.Param.REMOTE_CONTROL] == 1
            assert ba.auto_report is True and ma.setup_error is not None

    # 2) Live-run (NO restart) pack walking dips (high duty >= 50%, lows > 48.5 V, low dwell < 0.40 s) latch 50.4 V
    #    with honest cumulative message; two 0.60 s braking bursts 0.85 s apart do NOT latch
    for hi_dur, lo_dur, lo_v in ((0.56, 0.39, 48.6), (0.65, 0.05, 48.8)):
        bl = R20Board()
        ml = pb.Monitor(
            bl, pb.PowerSource.BENCH, lambda b=bl: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"live-dip-{hi_dur}", verify_every=None,
        )
        period = hi_dur + lo_dur
        for step in range(200):
            bl.now = round(step * 0.05, 3)
            if bl.now < 1.0:
                bl.emit(48.0)
            else:
                phase = (bl.now - 1.0) % period
                bl.emit(50.4 if phase < hi_dur - 1e-9 else lo_v)
            ml.poll()
        assert [v for _, v in bl.clamp_writes] == [pytest.approx(50.4)], (hi_dur, bl.clamp_writes)
        assert ml.restarts == 0 and ml.resetups == 1 and ml.setup_error is not None
        assert "stayed above 49.0 V" in ml.setup_error and "a pack is fitted" not in ml.setup_error

    b_neg = R20Board()
    m_neg = pb.Monitor(
        b_neg, pb.PowerSource.BENCH, lambda: b_neg.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "two-braking-ok", verify_every=None,
    )
    for step in range(120):  # 0.00..5.95 s: 0.60 s spikes at 1.0..1.6 and 2.5..3.1 (0.90 s low between)
        b_neg.now = round(step * 0.05, 3)
        in_spike = (1.0 <= b_neg.now <= 1.6) or (2.5 <= b_neg.now <= 3.1)
        b_neg.emit(51.5 if in_spike else 48.0)
        m_neg.poll()
    assert b_neg.clamp_writes == [] and m_neg.setup_error is None and m_neg.resetups == 0

    # 3) OPUS-R19-2: hover near 49.0 V (L6, V5, and 5%-duty 49.1/48.9 V) writes 0x8001/0x6004/auto_report on tick 0
    #    and latches safe 50.4 V within <= BENCH_CONFIRM_TIMEOUT (2.4 s), never writing 48.0 V!
    rng_v5 = random.Random(42)
    hover_cases = (
        ("L6", lambda step: 49.3 if step % 4 < 2 else 48.8),
        ("V5", lambda step: 49.02 if step == 0 else round(49.00 + rng_v5.uniform(-0.02, 0.02), 4)),
        ("low-duty", lambda step: 49.1 if step % 14 == 0 else 48.9),  # 50 ms / 650 ms -> tests timeout directly
    )
    for name, volt_fn in hover_cases:
        bh = R20Board()
        mh = pb.Monitor(
            bh, pb.PowerSource.BENCH, lambda b=bh: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"hover-{name}", verify_every=10.0,
        )
        bh.now = 0.0
        bh.emit(48.0)
        mh.poll()
        bh.swap_to_pack(49.0, auto_report=False)
        for step in range(600):  # 30.0 s of hover after silence at t=5.0
            bh.now = round(5.0 + step * 0.05, 3)
            bh.emit(volt_fn(step))
            mh.poll()
            if step == 0:
                assert bh.params[pb.Param.OVERCURRENT] == pytest.approx(20.0), name
                assert bh.params[pb.Param.REMOTE_CONTROL] == 1, name
                assert bh.auto_report is True, name
        assert [v for _, v in bh.clamp_writes] == [pytest.approx(50.4)], (name, bh.clamp_writes)
        assert bh.clamp_writes[0][0] <= 5.0 + pb.BENCH_CONFIRM_TIMEOUT + 0.15, (name, bh.clamp_writes)
        assert mh.setup_error is not None
        assert_blocked(mh)

    # Positive control: 0.60 s post-silence braking spike then steady 48.0 V still settles cleanly to 48.0 V
    bs = R20Board()
    ms = pb.Monitor(
        bs, pb.PowerSource.BENCH, lambda: bs.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "post-sil-600ms-spike", verify_every=None,
    )
    bs.now = 0.0
    bs.emit(48.0)
    ms.poll()
    for step in range(50):
        bs.now = round(5.0 + step * 0.05, 3)
        bs.emit(51.0 if bs.now <= 5.60 + 1e-9 else 48.0)
        ms.poll()
    assert [v for _, v in bs.clamp_writes] == [pytest.approx(48.0)]
    assert ms.setup_error is None and ms.key_cycle_owed is None and ms.restarts == 1


def test_monitor_r20_bus_error_retry_resends_writes_and_verify_clears_written_params(tmp_path) -> None:
    """R20 CARBON-R19-2:
    1. Sub-silence board brownout to factory 60 V / 80 A defaults during a BusError re-setup retry
       MUST NOT skip resending WRITE_PARAM(0x8003) and WRITE_PARAM(0x8001) on retry (both PACK and BENCH).
    2. Periodic verify mismatch in _read_reply() MUST clear _written_params so pre-write reads are never skipped."""
    from lowlevel.bus import BusError

    class BrownoutBoard:
        def __init__(self, init_clamp: float = 50.4) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.fail_6004 = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: init_clamp,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float = 48.0) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.REMOTE_CONTROL and self.fail_6004:
                    self.fail_6004 = False
                    raise BusError("ENOBUFS on 0x6004")
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) Exact Carbon R19-2 / NEON-R20-1 / CARBON-R20-1 repro on PACK (verifies key_cycle_owed + state_file!)
    sf_p = tmp_path / "c2-p"
    bp = BrownoutBoard(init_clamp=50.4)
    mp = pb.Monitor(bp, pb.PowerSource.PACK, lambda: bp.now, silence=3.0, overcurrent=20.0, state_file=sf_p)
    bp.now = 0.0
    bp.emit(48.0)
    mp.poll()
    bp.now = 4.0
    bp.fail_6004 = True
    bp.emit(48.0)
    mp.poll()
    assert mp.setup_error is not None and "ENOBUFS" in mp.setup_error
    bp.now = 4.05
    mp.poll()  # initial pre-write reads reply 50.4 V / 20.0 A and clear _reads
    # Sub-silence brownout reverts board to factory 60.0 V / 80.0 A / RF-on
    bp.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    bp.now = 5.0
    bp.emit(48.0)
    mp.poll()
    bp.now = 5.05
    mp.poll()
    assert mp.setup_error is None
    assert bp.params == {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 20.0, pb.Param.REMOTE_CONTROL: 1}
    assert mp.key_cycle_owed is not None and "60.0 V" in mp.key_cycle_owed and "80 A" in mp.key_cycle_owed
    assert sf_p.exists() and set(json.loads(sf_p.read_text())) == {"clamp", "trip"}

    # 2) Same sub-silence brownout during retry on BENCH (after 0.8 s confirm)
    sf_b = tmp_path / "c2-b"
    bb = BrownoutBoard(init_clamp=48.0)
    mb = pb.Monitor(bb, pb.PowerSource.BENCH, lambda: bb.now, silence=3.0, overcurrent=20.0, state_file=sf_b)
    bb.now = 0.0
    bb.emit(48.0)
    mb.poll()
    for step_t in (4.0, 4.2, 4.4, 4.6):
        bb.now = step_t
        bb.emit(48.0)
        mb.poll()
    bb.fail_6004 = True
    bb.now = 4.8
    bb.emit(48.0)
    mb.poll()
    assert mb.setup_error is not None and "ENOBUFS" in mb.setup_error
    bb.now = 4.85
    mb.poll()
    bb.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8, 5.85):
        bb.now = step_t
        bb.emit(48.0)
        mb.poll()
    assert mb.setup_error is None
    assert bb.params == {pb.Param.DISCHARGE_VOLTAGE: 48.0, pb.Param.OVERCURRENT: 20.0, pb.Param.REMOTE_CONTROL: 1}
    assert mb.key_cycle_owed is not None and "60.0 V" in mb.key_cycle_owed and "80 A" in mb.key_cycle_owed
    assert sf_b.exists() and set(json.loads(sf_b.read_text())) == {"clamp", "trip"}

    # 3) Verify mismatch always sends pre-write READ_PARAM (no _written_params cache exists to suppress it)
    bv = BrownoutBoard(init_clamp=60.0)
    mv = pb.Monitor(
        bv, pb.PowerSource.PACK, lambda: bv.now, silence=3.0, overcurrent=20.0,
        state_file=tmp_path / "c2-v", verify_every=10.0,
    )
    assert not hasattr(mv, "_written_params")
    bv.now = 0.0
    bv.emit(48.0)
    mv.poll()
    mv._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (50.4, 10.0)
    bv.now = 10.05
    bv.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    mv.poll()  # mismatch triggers _set_up_again() which pre-reads 0x8003 (60.0 V -> 50.4 V)
    bv.now = 10.10
    mv.poll()
    assert mv.key_cycle_owed is not None and "60.0 V" in mv.key_cycle_owed

    # 4) _set_up_again() BusError resets _baseline_sent AND sets _last_baseline=now for 1.0 s backoff (kills M15 & F02)
    b15 = BrownoutBoard(init_clamp=48.0)
    m15 = pb.Monitor(b15, pb.PowerSource.BENCH, lambda: b15.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "m15")
    for step_t in (4.0, 4.2, 4.4, 4.6):
        b15.now = step_t
        b15.emit(48.0)
        m15.poll()
    b15.fail_6004 = True
    b15.now = 4.8
    b15.emit(48.0)
    m15.poll()  # _set_up_again hits BusError on 0x6004 -> resets _baseline_sent=False and sets _last_baseline=4.8
    # Board browns out to 80 A / RF-on and voltage spikes to 51.0 V (awaiting_confirm=True at t=5.6..5.8)
    b15.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    for step_t in (5.0, 5.2, 5.4, 5.6):
        b15.now = step_t
        b15.emit(51.0 if step_t >= 5.6 else 48.0)
        m15.poll()
    assert b15.params[pb.Param.OVERCURRENT] == pytest.approx(80.0), "must respect 1.0 s BusError backoff at 5.6"
    b15.now = 5.8
    b15.emit(51.0)
    m15.poll()
    b15.now = 5.85
    m15.poll()
    assert b15.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b15.params[pb.Param.REMOTE_CONTROL] == 1
    assert m15.key_cycle_owed is not None and "80 A" in m15.key_cycle_owed

    # 5) Baseline BusError sets _last_setup so _set_up_again respects QUERY_EVERY=1.0 s backoff (kills M16)
    b16 = BrownoutBoard(init_clamp=48.0)
    m16 = pb.Monitor(b16, pb.PowerSource.BENCH, lambda: b16.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "m16")
    b16.fail_6004 = True
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        b16.now = step_t
        b16.emit(50.4)
        m16.poll()
    assert b16.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0), "must respect 1.0 s BusError backoff at 5.8"
    b16.now = 6.0
    b16.emit(50.4)
    m16.poll()
    assert b16.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)

    # 6) New >silence during pending confirmation resets _baseline_sent so rebooted board gets 20 A / RF-off immediately (M24)
    b24 = BrownoutBoard(init_clamp=48.0)
    m24 = pb.Monitor(b24, pb.PowerSource.BENCH, lambda: b24.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "m24")
    b24.now = 5.0
    b24.emit(48.0)
    m24.poll()  # baseline sent (_baseline_sent=True), 0x8003 still confirming
    b24.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b24.now = 8.5  # new > 3.0 s silence!
    b24.emit(48.0)
    m24.poll()
    assert b24.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b24.params[pb.Param.REMOTE_CONTROL] == 1


def test_monitor_r20_auto_report_off_stale_contact_polling_and_confirm_gap_mutants(tmp_path) -> None:
    """R20 NEON-R19-1, NEON-R19-2 & CARBON-R19-3:
    1. Stale-contact awaiting_confirm on auto_report=False BENCH boards actively polls at QUERY_EVERY (1 Hz)
       across all 4 Neon R19-1 paths (post-silence BusError retry with query_after=2.2 and query_after=None,
       verify mismatch with dropped 0x8001 reply, and 2 dropped fast confirm queries) without stalling to
       query_after or crossing silence, while staying strictly 1 Hz on a dead bus.
    2. M13 mutant killer: a single-step 0.50 s unobserved blind gap (no intermediate empty poll()) between
       48.0 V frames resets _confirm_low_since and never writes 48.0 V after only 0.30 s of post-gap low.
    3. M17 mutant killer: an intermediate empty poll() at > 0.40 s silence resets _confirm_low_since so a
       subsequent 48.0 V frame requires a full new 0.80 s continuous window."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS

    class PollingBoard:
        def __init__(self, *, volts: float = 48.0, answer_queries: bool = True) -> None:
            self.now = 0.0
            self.v = volts
            self.answer_queries = answer_queries
            self.drop_queries_remaining = 0
            self.fail_clamp_once = False
            self.drop_verify_oc = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.query_times: list[float] = []
            self.clamp_writes: list[tuple[float, float]] = []

        def emit(self, v: float | None = None) -> None:
            val = self.v if v is None else v
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.QUERY:
                self.query_times.append(round(self.now, 3))
                if self.drop_queries_remaining > 0:
                    self.drop_queries_remaining -= 1
                    return
                if self.answer_queries:
                    self.emit()
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if self.drop_verify_oc and p is pb.Param.OVERCURRENT:
                    self.drop_verify_oc = False
                    return
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.DISCHARGE_VOLTAGE and self.fail_clamp_once:
                    self.fail_clamp_once = False
                    raise BusError("simulated ENOBUFS")
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1a & 1b) Post-silence BusError retry on auto_report=False with query_after=2.2 AND query_after=None
    for label, q_after in (("qa22", LIMITS.battery_query_after), ("qaNone", None)):
        b = PollingBoard(volts=48.0)
        m = pb.Monitor(
            b, pb.PowerSource.BENCH, lambda b=b: b.now, silence=3.0, query_after=q_after,
            overcurrent=20.0, state_file=tmp_path / f"neon1-{label}", verify_every=None,
        )
        b.now = 0.0
        b.emit(48.0)
        m.poll()
        b.fail_clamp_once = True
        b.now = 5.0
        b.emit(48.0)
        m.poll()
        max_gap_seen = 0.0
        for step in range(1, 100):  # 5.05..10.00
            b.now = round(5.0 + step * 0.05, 3)
            max_gap_seen = max(max_gap_seen, b.now - m._contact)
            m.poll()
            if m.restarts == 1:
                break
        assert m.restarts == 1 and m.setup_error is None, (label, b.now, m.setup_error)
        assert b.now <= 8.0, f"{label}: stalled waiting for query_after/silence (finished at t={b.now})"
        assert max_gap_seen < 2.0, f"{label}: contact gap grew to {max_gap_seen} s (stalled past 1 Hz)"

    # 1c) Verify mismatch on 0x8003 with dropped 0x8001 reply (auto_report=False, query_after=2.2)
    bv = PollingBoard(volts=48.0)
    mv = pb.Monitor(
        bv, pb.PowerSource.BENCH, lambda: bv.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "neon1-verify-drop", verify_every=10.0,
    )
    bv.now = 0.0
    bv.emit(48.0)
    mv.poll()
    for step_t in (2.0, 4.0, 6.0, 8.0, 9.95):
        bv.now = step_t
        bv.emit(48.0)
        mv.poll()
    bv.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    bv.drop_verify_oc = True
    bv.now = 10.00
    mv.poll()  # sends verify reads; 0x8001 reply dropped
    bv.now = 10.02
    mv.poll()  # 0x8003 mismatch -> _need_fresh_status=True -> query sent
    bv.now = 10.05
    mv.poll()  # fresh 48.0 V arrives -> _need_fresh_status=False, verify_blocks_setup still True until 11.0
    assert mv._need_fresh_status is False
    for step in range(1, 50):  # 10.10..12.55
        bv.now = round(10.05 + step * 0.05, 3)
        mv.poll()
        if mv.restarts == 1:
            break
    assert mv.restarts == 1 and bv.now <= 12.0, f"verify dropped 0x8001 stalled to t={bv.now}"

    # 1d) Two dropped fast confirm queries during confirmation (query_after=None, silence=3.0)
    bd = PollingBoard(volts=48.0)
    md = pb.Monitor(
        bd, pb.PowerSource.BENCH, lambda: bd.now, silence=3.0, query_after=None,
        overcurrent=20.0, state_file=tmp_path / "neon1-drop2", verify_every=None,
    )
    bd.now = 0.0
    bd.emit(48.0)
    md.poll()
    bd.drop_queries_remaining = 2
    bd.now = 5.0
    bd.emit(51.0)
    md.poll()
    for step in range(1, 80):  # 5.05..9.00
        bd.now = round(5.0 + step * 0.05, 3)
        md.poll()
        if md.restarts == 1:
            break
    assert md.restarts == 1 and bd.now <= 7.5, f"2 dropped confirm queries stalled past silence to t={bd.now}"
    assert [v for _, v in bd.clamp_writes] == [pytest.approx(48.0)]

    # 1e) Dead bus TX rate stays strictly 1 Hz while stale awaiting_confirm (no TX flood)
    bdead = PollingBoard(volts=48.0, answer_queries=False)
    mdead = pb.Monitor(
        bdead, pb.PowerSource.BENCH, lambda: bdead.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "neon1-dead", verify_every=None,
    )
    bdead.now = 5.0
    bdead.emit(48.0)
    mdead.poll()
    for step in range(1, 401):  # 20.0 s at 20 Hz
        bdead.now = round(5.0 + step * 0.05, 3)
        mdead.poll()
    assert len(bdead.query_times) <= 22, f"dead bus flooded queries: {len(bdead.query_times)}"

    # 2) M13 mutant killer (NEON-R19-2 & CARBON-R19-3): single-step 0.50 s blind gap (no intermediate empty poll)
    bm13 = PollingBoard(volts=48.0)
    mm13 = pb.Monitor(
        bm13, pb.PowerSource.BENCH, lambda: bm13.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m13", verify_every=None,
    )
    for step_t, volts in ((5.0, 50.4), (5.1, 48.0), (5.6, 48.0), (5.9, 48.0)):
        bm13.now = step_t
        bm13.emit(volts)
        mm13.poll()
    assert mm13._confirm_low_since == pytest.approx(5.6)
    assert bm13.clamp_writes == [], f"M13: 0.50 s blind gap must reset _confirm_low_since: {bm13.clamp_writes}"
    for step_t in (6.2, 6.4):
        bm13.now = step_t
        bm13.emit(48.0)
        mm13.poll()
    assert [v for _, v in bm13.clamp_writes] == [pytest.approx(48.0)]

    # 3) M17 mutant killer (CARBON-R19-3): intermediate empty poll past 0.40 s resets _confirm_low_since
    bm17 = PollingBoard(volts=48.0)
    mm17 = pb.Monitor(
        bm17, pb.PowerSource.BENCH, lambda: bm17.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m17", verify_every=None,
    )
    bm17.now = 5.0
    bm17.emit(50.4)
    mm17.poll()
    bm17.now = 5.1
    bm17.emit(48.0)
    mm17.poll()
    assert mm17._confirm_low_since == pytest.approx(5.1)
    bm17.now = 5.55  # 0.45 s silence (> 0.40 s) with NO status frame
    bm17.answer_queries = False
    mm17.poll()
    assert mm17._confirm_low_since is None
    bm17.now = 5.60  # 48.0 V returns -> must start a brand-new 0.80 s window (not finish at 5.90!)
    bm17.emit(48.0)
    mm17.poll()
    bm17.now = 5.90
    bm17.emit(48.0)
    mm17.poll()
    assert mm17._confirm_low_since == pytest.approx(5.60)
    assert bm17.clamp_writes == [], f"M17: post-silence 48.0 V must require full 0.80 s window: {bm17.clamp_writes}"
    for step_t in (6.20, 6.40):
        bm17.now = step_t
        bm17.emit(48.0)
        mm17.poll()
    assert [v for _, v in bm17.clamp_writes] == [pytest.approx(48.0)]

    # 4) M06 killer: same-batch [status(0.0 V OOR), status(48.0 V)] at t=5.80 must reset _confirm_low_since
    bm06 = PollingBoard(volts=48.0)
    mm06 = pb.Monitor(
        bm06, pb.PowerSource.BENCH, lambda: bm06.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m06", verify_every=None,
    )
    for step_t in (5.0, 5.2, 5.4, 5.6):
        bm06.now = step_t
        bm06.emit(48.0)
        mm06.poll()
    bm06.now = 5.8
    bm06.emit(0.0)
    bm06.emit(48.0)
    mm06.poll()
    assert mm06._confirm_low_since == pytest.approx(5.8) and bm06.clamp_writes == []

    # 5) M12 killer: single-step 0.50 s blind gap (no intermediate empty poll) between two 0.45 s 50.4 V bursts
    bm12 = PollingBoard(volts=48.0)
    mm12 = pb.Monitor(
        bm12, pb.PowerSource.BENCH, lambda: bm12.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m12", verify_every=None,
    )
    for step_t in (0.0, 0.20, 0.45, 0.95, 1.20, 1.40):
        bm12.now = step_t
        bm12.emit(50.4)
        mm12.poll()
    assert bm12.clamp_writes == [] and mm12._source_refused is None

    # 6) M22 killer: completing 0.80 s continuous low on the exact BENCH_CONFIRM_TIMEOUT (2.40 s) boundary confirms 48.0 V
    bm22 = PollingBoard(volts=48.0)
    mm22 = pb.Monitor(
        bm22, pb.PowerSource.BENCH, lambda: bm22.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m22", verify_every=None,
    )
    for step in range(49):  # 5.00..7.40 at 0.05 s: spikes at 5.00, 5.75, 6.55; unbroken 48.0 V on 6.60..7.40 (0.80 s!)
        bm22.now = round(5.00 + step * 0.05, 3)
        bm22.emit(51.0 if bm22.now in (5.00, 5.75, 6.55) else 48.0)
        mm22.poll()
    assert [v for _, v in bm22.clamp_writes] == [pytest.approx(48.0)] and mm22.setup_error is None

    # 7) M25 killer: same-tick [status(48.0 V), verify_mismatch] seeds _confirm_low_since=now identically to reversed order
    bm25 = PollingBoard(volts=48.0)
    mm25 = pb.Monitor(
        bm25, pb.PowerSource.BENCH, lambda: bm25.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "m25", verify_every=10.0,
    )
    for step_t in (0.0, 2.0, 4.0, 6.0, 8.0, 9.5):
        bm25.now = step_t
        bm25.emit(48.0)
        mm25.poll()
    mm25._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 10.0)
    bm25.now = 10.0
    bm25.emit(48.0)
    bm25.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 54.0))
    mm25.poll()
    assert mm25._confirm_low_since == pytest.approx(10.0) and mm25._need_fresh_status is False


def test_monitor_r20_randomized_safety_and_liveness_fuzz(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R20 CARBON-R19-1 / OPUS-R19-1 / OPUS-R19-2: 600-seed randomized state-machine fuzzer proving
    zero 48.0 V writes onto a 50.4 V pack, zero factory 80 A / RF-on linger on hover or restart,
    zero indefinite hover stalls, zero false latches on transient bench braking spikes, and bounded
    query TX rates across auto_report=True/False, pre-charge frames, fast/sub/post-silence swaps,
    mid-window sags, periodic walking dips, OOR frames, BusError brownouts, and dead buses."""
    import random

    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS

    class FuzzBoard:
        def __init__(self, *, auto_report: bool) -> None:
            self.now = 0.0
            self.v = 48.0
            self.on_pack = False
            self.auto_report = auto_report
            self.down = False
            self.fail_next_6004 = False
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }
            self.rx: list[pb.Frame] = []
            self.query_times: list[float] = []
            self.bad_48_on_pack: list[float] = []

        def emit(self, v: float | None = None) -> None:
            if self.down:
                return
            val = self.v if v is None else v
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.QUERY:
                self.query_times.append(self.now)
                if not self.down:
                    self.emit()
            elif self.down:
                return
            elif k == pb.Type.AUTO_REPORT:
                self.auto_report = bool(frame.data[0])
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.REMOTE_CONTROL and self.fail_next_6004:
                    self.fail_next_6004 = False
                    raise BusError("ENOBUFS")
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE and self.on_pack and abs(float(val) - 48.0) <= 0.05:
                    self.bad_48_on_pack.append(round(self.now, 3))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    sf_dir = tmp_path / "fuzz"
    sf_dir.mkdir()
    scenarios = (
        "sub_swap_precharge",
        "fast_swap_precharge",
        "post_silence_precharge",
        "pack_dips_precharge",
        "auto_off_pack_sag",
        "hover_near_49",
        "transient_spike",
        "bench_reboot",
        "bus_error_brownout",
        "dead_bus",
    )
    with monkeypatch.context() as mp:
        for seed in range(600):
            rng = random.Random(seed)
            scenario = scenarios[seed % len(scenarios)]
            flag = bool(seed & 1)
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", flag)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", flag)
            auto_after = rng.choice((True, False))
            board = FuzzBoard(auto_report=True)
            verify_every = rng.choice((2.0, 5.0, 10.0))
            mon = pb.Monitor(
                board, pb.PowerSource.BENCH, lambda b=board: b.now, LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after, overcurrent=20.0,
                state_file=sf_dir / f"s-{seed % 8}", verify_every=verify_every,
            )
            dt = 0.05
            swap_at = round(rng.uniform(1.0, 3.0), 2)
            if scenario == "fast_swap_precharge":
                gap_dur = round(rng.uniform(0.05, 0.35), 2)
            elif scenario in ("post_silence_precharge", "hover_near_49", "bench_reboot", "bus_error_brownout"):
                gap_dur = round(rng.uniform(3.1, 4.0), 2)
            else:
                gap_dur = round(rng.uniform(0.45, 2.8), 2)
            pre_frames = rng.randint(0, 3)
            pre_sent = 0
            swapped = False
            browned_out = False
            dip_hi = round(rng.uniform(0.30, 0.65), 2)
            dip_lo = round(rng.uniform(0.10, 0.50), 2)
            spike_len = round(rng.uniform(0.05, 0.55), 2)

            for step in range(280):  # 14.0 s
                t = round(step * dt, 3)
                board.now = t
                if t < swap_at:
                    board.v = 48.0
                    board.emit(48.0)
                    mon.poll()
                    continue
                if scenario == "dead_bus":
                    board.down = True
                    mon.poll()
                    continue
                if scenario == "transient_spike":
                    board.v = 51.5 if swap_at <= t < swap_at + spike_len else 48.0
                    board.emit()
                    mon.poll()
                    continue
                if t < swap_at + gap_dur:
                    board.down = True
                    mon.poll()
                    continue
                if not swapped:
                    swapped = True
                    board.down = False
                    if scenario in ("bench_reboot", "bus_error_brownout"):
                        board.on_pack = False
                        board.v = 48.0
                        board.auto_report = auto_after
                        board.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
                        if scenario == "bus_error_brownout":
                            board.fail_next_6004 = True
                    elif scenario == "hover_near_49":
                        board.on_pack = True
                        board.auto_report = auto_after
                        board.params = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
                    else:
                        board.on_pack = True
                        board.auto_report = False if scenario == "auto_off_pack_sag" else auto_after
                        board.params = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
                elapsed = round(t - (swap_at + gap_dur), 3)
                if scenario == "bench_reboot":
                    board.v = 48.0
                elif scenario == "bus_error_brownout":
                    board.v = 48.0
                    if not browned_out and elapsed >= 0.25 and not board.fail_next_6004:
                        browned_out = True
                        board.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
                elif scenario == "hover_near_49":
                    board.v = round(49.0 + rng.choice((-0.02, 0.02, -0.1, 0.2)), 3)
                elif pre_sent < pre_frames:
                    board.v = round(rng.uniform(48.6, 48.95), 2)
                    pre_sent += 1
                elif scenario == "pack_dips_precharge":
                    phase = elapsed % (dip_hi + dip_lo)
                    board.v = 50.4 if phase < dip_hi - 1e-9 else 48.7
                elif scenario == "auto_off_pack_sag" and elapsed < 0.15:
                    board.v = 48.6
                else:
                    board.v = 50.4
                if board.auto_report:
                    board.emit()
                mon.poll()

            assert board.bad_48_on_pack == [], f"seed={seed} ({scenario}): wrote 48.0 V onto pack at {board.bad_48_on_pack}"
            if scenario == "transient_spike":
                assert mon.setup_error is None and mon._source_refused is None, f"seed={seed}: false spike latch"
            elif scenario == "hover_near_49":
                assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0), f"seed={seed}: left at 80 A"
                assert board.params[pb.Param.REMOTE_CONTROL] == 1, f"seed={seed}: RF remote left enabled"
                assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4), f"seed={seed}: hover stalled"
                assert mon.setup_error is not None
            elif scenario in ("bench_reboot", "bus_error_brownout"):
                assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0), f"seed={seed}: {board.params}"
                assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0), f"seed={seed}: {board.params}"
                assert board.params[pb.Param.REMOTE_CONTROL] == 1, f"seed={seed}: {board.params}"
                assert mon.setup_error is None
                if flag:
                    assert mon.key_cycle_owed is not None and "60.0 V" in mon.key_cycle_owed and "80 A" in mon.key_cycle_owed, (
                        f"seed={seed} ({scenario}): brownout lost key_cycle_owed={mon.key_cycle_owed!r}"
                    )
                else:
                    assert mon.key_cycle_owed is None
            elif scenario in ("sub_swap_precharge", "fast_swap_precharge", "post_silence_precharge", "pack_dips_precharge", "auto_off_pack_sag"):
                assert board.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4), f"seed={seed}: {board.params}"
                assert board.params[pb.Param.OVERCURRENT] == pytest.approx(20.0), f"seed={seed}: {board.params}"
                assert board.params[pb.Param.REMOTE_CONTROL] == 1, f"seed={seed}: {board.params}"
                assert mon.setup_error is not None
            # Bounded TX query rate across any 1.0 s window (<= 7 queries/s)
            for idx_q, qt in enumerate(board.query_times):
                in_win = sum(1 for q2 in board.query_times[idx_q:] if q2 - qt < 1.0)
                assert in_win <= 7, f"seed={seed} ({scenario}): TX query flood {in_win}/s"
            for sf_p in sf_dir.iterdir():
                sf_p.unlink(missing_ok=True)


def test_monitor_r21_brownout_key_cycle_and_pending_read_no_clobber(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R21 NEON-R20-1, CARBON-R20-1, NEON-R20-2 & CARBON-R20-2:
    1. Deleting `_written_params` ensures sub-silence brownouts during the 0.8 s `PowerSource.BENCH` confirm
       window (with zero BusErrors) always send a fresh pre-write `READ_PARAM(0x8001)`, recording `trip` in
       `key_cycle_owed` & `state_file`, keeping `SafeRobot.board_block()` non-None even when
       `CLAMP_NEEDS_KEY_CYCLE=False`, and ensuring `acknowledge_key_cycle()` refuses a volatile 80 A board.
    2. `_prepare_pre_write_read()` queues a per-parameter FIFO `deque[_PendingRead]` so BOTH forward
       (`_send_bench_baseline -> _set_up_again` at default `silence=3.0` with zero BusErrors) and reverse
       (`_set_up_again -> _send_bench_baseline` with `silence=0.5`) `< READ_REPLY_TIMEOUT` handoffs ALWAYS send
       a fresh pre-write `READ_PARAM(0x8001)` while never clobbering an earlier unanswered `written=True` entry
       (so `readback_lost` still fires after `READ_REPLY_TIMEOUT` when one reply is lost)."""
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class R21Board:
        def __init__(self) -> None:
            self.now = 0.0
            self.v = 48.0
            self.auto = True
            self.drop_q = False
            self.drop_oc = False
            self.rx: list[pb.Frame] = []
            self.read_counts: dict[pb.Param, int] = {pb.Param.DISCHARGE_VOLTAGE: 0, pb.Param.OVERCURRENT: 0}
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float | None = None) -> None:
            val = self.v if v is None else v
            if self.auto or v is not None:
                self.rx.append(pb.status_frame(pb.Status(val, val, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.QUERY:
                if self.drop_q:
                    self.drop_q = False
                    return
                self.rx.append(pb.status_frame(pb.Status(self.v, self.v, 0.2, 30.0, True, ())))
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.read_counts:
                    self.read_counts[p] += 1
                if p is pb.Param.OVERCURRENT and self.drop_oc:
                    self.drop_oc = False
                    return
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = (
                    struct.unpack_from("<I", frame.data, 4)[0]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
            elif k == pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) NEON-R20-1 Path 1B & CARBON-R20-1 P1a: zero-BusError sub-silence brownout during 0.8 s BENCH confirm
    boot_file = tmp_path / "boot_id"
    boot_file.write_text("boot-1\n", encoding="utf-8")
    monkeypatch.setattr(pb, "BOOT_ID_PATH", boot_file)
    for clamp_kc in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", clamp_kc)
            mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", True)
            sf = tmp_path / f"p1a-bench-{clamp_kc}"
            b1 = R21Board()
            m1 = pb.Monitor(
                b1, pb.PowerSource.BENCH, lambda b=b1: b.now, LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False, state_file=sf,
            )
            b1.now = 0.05
            b1.emit()
            m1.poll()  # _send_bench_baseline reads 20.0 A & writes 20.0 A
            b1.now = 0.10
            b1.emit()
            m1.poll()  # reply clears self._reads
            # Sub-silence brownout during 0.8 s confirm reverts board to factory 60.0 V / 80.0 A / RF-on
            b1.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
            b1.auto = False
            b1.now = 0.35
            m1.poll()
            for step in range(12, 71):
                b1.now = round(step * 0.05, 2)
                b1.emit()
                m1.poll()
            assert m1.setup_error is None and m1.key_cycle_owed is not None and "80 A" in m1.key_cycle_owed
            persisted = json.loads(sf.read_text())
            assert "trip" in persisted and (clamp_kc == ("clamp" in persisted))
            sim = SimRobot(body=STAND)
            sim.board_report = m1.report  # type: ignore[method-assign]
            robot = SafeRobot(sim)
            robot.start()
            assert robot.board_block() is not None and robot.reset() is not None
            assert robot.supervisor.mode is not Mode.RUNNING
            # Volatile board rebooting back to 80.0 A MUST be refused by acknowledge_key_cycle()!
            boot_file.write_text(f"boot-next-{clamp_kc}\n", encoding="utf-8")
            b1.params[pb.Param.OVERCURRENT] = 80.0
            with pytest.raises(RuntimeError, match="80"):
                pb.acknowledge_key_cycle(b1, lambda b=b1: b.now, lambda _s: None, state_file=sf)
            assert sf.exists()

    # 2) CARBON-R20-2 P2 (forward clobber: _send_bench_baseline -> _set_up_again < 1.0 s, default silence=3.0, 0 BusErrors)
    sf2 = tmp_path / "p2-forward"
    b2 = R21Board()
    m2 = pb.Monitor(
        b2, pb.PowerSource.BENCH, lambda: b2.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf2, verify_every=10.0,
    )
    for step in range(1, 142):
        b2.now = round(step * 0.05, 2)
        b2.emit()
        m2.poll()
    b2.params[pb.Param.OVERCURRENT] = 80.0
    b2.auto = False
    b2.drop_q = True
    b2.now = 10.00
    m2.poll()  # verify reads sent
    b2.drop_oc = True
    b2.now = 10.05
    reads_before = b2.read_counts[pb.Param.OVERCURRENT]
    m2.poll()  # verify mismatch -> _send_bench_baseline drops 0x8001 reply, writes 20.0 A
    assert b2.read_counts[pb.Param.OVERCURRENT] == reads_before + 1
    # 10.10 (> 3.0 s silence since 7.05) + 0.80 s confirm runs _set_up_again at 10.90 (< 1.0 s after 10.05!)
    for step in range(202, 220):  # 10.10 .. 10.95
        b2.now = round(step * 0.05, 2)
        b2.emit()
        m2.poll()
    assert b2.read_counts[pb.Param.OVERCURRENT] == reads_before + 2, "every write must send a fresh pre-write 0x8001 read"
    for step in range(220, 251):  # crosses 11.90 -> unanswered queued entry expires and fires readback_lost
        b2.now = round(step * 0.05, 2)
        b2.emit()
        m2.poll()
    assert m2.readback_lost is not None and "0x8001" in m2.readback_lost

    # 3) NEON-R20-2 Path 2B (reverse handoff: _set_up_again -> _send_bench_baseline < 1.0 s, silence=0.5, 0 BusErrors)
    sf2b = tmp_path / "p2-reverse"
    b2b = R21Board()
    b2b.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    m2b = pb.Monitor(
        b2b, pb.PowerSource.BENCH, lambda: b2b.now, silence=0.5, query_after=0.4,
        overcurrent=20.0, state_file=sf2b, verify_every=None,
    )
    for step_t in (4.0, 4.2, 4.4, 4.6):
        b2b.now = step_t
        b2b.emit(48.0)
        m2b.poll()
    b2b.drop_oc = True
    reads_before_rev = b2b.read_counts[pb.Param.OVERCURRENT]
    b2b.now = 4.8
    b2b.emit(48.0)
    m2b.poll()  # _set_up_again at 4.8 drops 0x8001 pre-write reply and writes 20.0 A
    assert b2b.read_counts[pb.Param.OVERCURRENT] == reads_before_rev + 1
    assert pb.Param.OVERCURRENT in m2b._reads and len(m2b._reads[pb.Param.OVERCURRENT]) == 1
    assert m2b._reads[pb.Param.OVERCURRENT][0].written
    # New > 0.5 s silence at t=5.4 (< 1.0 s after 4.8) runs _send_bench_baseline -> queues fresh read while keeping 4.8!
    b2b.now = 5.4
    b2b.emit(48.0)
    m2b.poll()
    assert b2b.read_counts[pb.Param.OVERCURRENT] == reads_before_rev + 2, "baseline must send a fresh 0x8001 read"
    assert [r.sent_at for r in m2b._reads[pb.Param.OVERCURRENT]] == [pytest.approx(4.8), pytest.approx(5.4)]
    b2b.now = 5.85  # drains 5.4's reply (pops 4.8), leaving 5.4 awaiting its reply
    b2b.emit(48.0)
    m2b.poll()
    assert pb.Param.OVERCURRENT in m2b._reads and len(m2b._reads[pb.Param.OVERCURRENT]) == 1
    b2b.now = 6.45  # 5.4 + 1.0 s -> remaining unanswered queued entry expires and fires readback_lost
    b2b.emit(48.0)
    m2b.poll()
    assert m2b.readback_lost is not None and "0x8001" in m2b.readback_lost


def test_monitor_r21_braking_bumps_zero_false_latch_and_oor_confirm_window(tmp_path) -> None:
    """R21 OPUS-R20-1 & OPUS-R20-2:
    1. All 46 Opus p1 periodic arm-braking patterns on a genuine 48.0 V bench supply (d in 0.1..0.7 s,
       p in 0.5..3.0 s, d < p, 50.0 V peaks returning to 48.0 V) produce 0/46 false latches or 50.4 V writes.
    2. High-trimmed 48.6 V bench negative controls pin BOTH the 0.40 s low-dwell clear (3 x 0.60 s bursts
       separated by 0.45 s at 48.6 V) AND the 50% duty threshold (0.30 s / 0.35 s at 48.6 V), while a genuine
       walking pack (0.56 s / 0.39 s at 50.4 / 48.6 V) still latches with an honest cumulative message and
       continuous >= 0.80 s overvoltage still uses the continuous refusal message.
    3. A single transient 0.0 V out-of-range status frame at any tau in {0.0, 0.1, 0.3, 0.5, 0.7} s during
       the BENCH confirm window never latches VOLTS_ORDER (confirms cleanly to 48.0 V), whereas sustained
       >= 0.80 s OOR latches 50.4 V + VOLTS_ORDER, alternating [0.0 V, 48.0 V] past BENCH_CONFIRM_TIMEOUT
       latches 50.4 V with an intermittent-OOR diagnostic (without blaming VOLTS_ORDER),
       and > 0.40 s gaps / stale contact reset `_oor_since`."""
    from lowlevel.safety import LIMITS

    class BumpBoard:
        def __init__(self) -> None:
            self.now = 0.0
            self.v = 48.0
            self.rx: list[pb.Frame] = []
            self.clamp_writes: list[tuple[float, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float | None = None) -> None:
            val = self.v if v is None else v
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.QUERY:
                self.emit()
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) All 46 Opus p1 patterns on a genuine 48.0 V bench supply -> 0/46 latches (also kills <= BENCH_SETTLED_INPUT clear!)
    patterns = [(d, p) for p in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0) for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7) if d < p]
    assert len(patterns) == 46
    for idx_p, (d, p) in enumerate(patterns):
        b = BumpBoard()
        m = pb.Monitor(
            b, pb.PowerSource.BENCH, lambda b=b: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"p1-{idx_p}", verify_every=None,
        )
        for step in range(1, 501):  # 10.0 s at dt=0.02 s (> 3x BENCH_HIGH_WINDOW)
            t = round(step * 0.02, 4)
            b.now = t
            phase = (t - 1.0) % p if t >= 1.0 else p
            b.emit(50.0 if phase < d - 1e-9 else 48.0)
            m.poll()
        assert b.clamp_writes == [] and m.setup_error is None, (d, p, b.clamp_writes, m.setup_error)

    # 2a) High-trimmed 48.6 V bench: 3 x 0.60 s bursts separated by 0.45 s at 48.6 V (> 48.5 V, >= 0.40 s low dwell)
    #     must NOT latch (kills removing or raising _live_low_since >= BENCH_REGEN_WINDOW / 2.0 clear!)
    bl_dwell = BumpBoard()
    ml_dwell = pb.Monitor(
        bl_dwell, pb.PowerSource.BENCH, lambda: bl_dwell.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "dwell-486", verify_every=None,
    )
    for step in range(200):  # 0.00..9.95 s, period 1.05 s (0.60 s high, 0.45 s low at 48.6 V)
        t = round(step * 0.05, 3)
        bl_dwell.now = t
        phase = round((t - 1.0) % 1.05, 3) if t >= 1.0 else 1.05
        bl_dwell.emit(50.4 if phase < 0.60 - 1e-9 else 48.6)
        ml_dwell.poll()
    assert bl_dwell.clamp_writes == [] and ml_dwell.setup_error is None

    # 2b) High-trimmed 48.6 V bench: 0.30 s high / 0.35 s low (< 0.40 s low dwell, 46% < 50% duty) AND
    #     alternating single-sample [50.4 V, 48.6 V] spikes every 0.10 s must NOT latch (kills M07 & M01!)
    bl_duty = BumpBoard()
    ml_duty = pb.Monitor(
        bl_duty, pb.PowerSource.BENCH, lambda: bl_duty.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "duty-486", verify_every=None,
    )
    for step in range(200):
        t = round(step * 0.05, 3)
        bl_duty.now = t
        phase = round((t - 1.0) % 0.65, 3) if t >= 1.0 else 0.65
        bl_duty.emit(50.4 if phase < 0.30 - 1e-9 else 48.6)
        ml_duty.poll()
    assert bl_duty.clamp_writes == [] and ml_duty.setup_error is None

    bl_alt = BumpBoard()
    ml_alt = pb.Monitor(
        bl_alt, pb.PowerSource.BENCH, lambda: bl_alt.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "alt-486", verify_every=None,
    )
    for step in range(60):  # 6.0 s at 0.10 s: single-sample 50.4 V alternating with 48.6 V (kills M01 prev_was_high!)
        bl_alt.now = round(step * 0.10, 3)
        bl_alt.emit(50.4 if step % 2 == 1 else 48.6)
        ml_alt.poll()
    assert bl_alt.clamp_writes == [] and ml_alt.setup_error is None

    # 2c) Continuous >= 0.80 s overvoltage still uses the continuous "a pack is fitted" refusal message
    bc = BumpBoard()
    mc = pb.Monitor(
        bc, pb.PowerSource.BENCH, lambda: bc.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "cont-hi", verify_every=None,
    )
    for step in range(25):
        bc.now = round(step * 0.05, 3)
        bc.emit(50.4)
        mc.poll()
    assert [v for _, v in bc.clamp_writes] == [pytest.approx(50.4)]
    assert mc.setup_error is not None and "a pack is fitted" in mc.setup_error

    # 3a) OPUS-R20-2 p5: single transient 0.0 V OOR frame at tau in {0.0, 0.1, 0.3, 0.5, 0.7} s -> confirms 48.0 V!
    for tau in (0.0, 0.1, 0.3, 0.5, 0.7):
        bo = BumpBoard()
        mo = pb.Monitor(
            bo, pb.PowerSource.BENCH, lambda b=bo: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"oor-tau-{tau}", verify_every=None,
        )
        bo.now = 0.0
        bo.emit(48.0)
        mo.poll()
        saw_oor_confirm = False
        back = 5.0
        for step in range(100):  # 5.00..6.98 s at dt=0.02 s
            t = round(back + step * 0.02, 4)
            bo.now = t
            is_oor = abs(t - (back + tau)) < 0.01
            bo.emit(0.0 if is_oor else 48.0)
            mo.poll()
            if is_oor:
                assert mo.setup_error is not None and "transient out-of-range" in mo.setup_error
                assert "at or below 49.0 V" not in mo.setup_error
                saw_oor_confirm = True
        assert saw_oor_confirm
        assert [v for _, v in bo.clamp_writes] == [pytest.approx(48.0)], (tau, bo.clamp_writes)
        assert mo.setup_error is None and mo.restarts == 1

    # 3b) Sustained >= 0.80 s OOR (0.0 V and 491.7 V) post-silence latches 50.4 V: 491.7 V blames VOLTS_ORDER while
    #     0.0 V blames CAN link / telemetry without falsely blaming VOLTS_ORDER, and same-batch [491.7 V, 48.0 V]
    #     still latches VOLTS_ORDER (kills M16!)
    for oor_v in (0.0, 491.7):
        bs = BumpBoard()
        ms = pb.Monitor(
            bs, pb.PowerSource.BENCH, lambda b=bs: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"oor-sust-{oor_v}", verify_every=None,
        )
        bs.now = 0.0
        bs.emit(48.0)
        ms.poll()
        for step in range(25):
            bs.now = round(5.0 + step * 0.05, 3)
            bs.emit(oor_v)
            ms.poll()
        assert [v for _, v in bs.clamp_writes] == [pytest.approx(50.4)]
        assert ms.setup_error is not None
        if oor_v == 0.0:
            assert "0.0 V" in ms.setup_error and "outside 15 to 70 V" in ms.setup_error
            assert "sysid.bench power-raw" in ms.setup_error and "VOLTS_ORDER" not in ms.setup_error
        else:
            assert "VOLTS_ORDER" in ms.setup_error

    bs_batch = BumpBoard()
    ms_batch = pb.Monitor(
        bs_batch, pb.PowerSource.BENCH, lambda: bs_batch.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "oor-batch", verify_every=None,
    )
    bs_batch.now = 0.0
    bs_batch.emit(48.0)
    ms_batch.poll()
    for t_o in (5.0, 5.2, 5.4, 5.6):
        bs_batch.now = t_o
        bs_batch.emit(491.7)
        ms_batch.poll()
    bs_batch.now = 5.8
    bs_batch.emit(491.7)
    bs_batch.emit(48.0)  # same-batch 48.0 V after 0.80 s OOR reached must NOT erase in-loop latch!
    ms_batch.poll()
    assert ms_batch._source_refused is not None and "VOLTS_ORDER" in ms_batch._source_refused

    # 3c) Alternating [0.0 V, 48.0 V] every tick never stalls and latches 50.4 V with intermittent-OOR refusal (not VOLTS_ORDER)
    ba = BumpBoard()
    ma = pb.Monitor(
        ba, pb.PowerSource.BENCH, lambda: ba.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "oor-alt", verify_every=None,
    )
    ba.now = 0.0
    ba.emit(48.0)
    ma.poll()
    for step in range(70):  # 3.5 s
        ba.now = round(5.0 + step * 0.05, 3)
        ba.emit(0.0 if step % 2 == 0 else 48.0)
        ma.poll()
    assert [v for _, v in ba.clamp_writes] == [pytest.approx(50.4)]
    assert ba.clamp_writes[0][0] <= 5.0 + pb.BENCH_CONFIRM_TIMEOUT + 0.15
    assert ma.setup_error is not None and "intermittently" in ma.setup_error and "VOLTS_ORDER" not in ma.setup_error

    # 3c-batched) OPUS-R22-2: mid-batch OOR [0.0 V, 48.0 V] inside the SAME poll() on every tick arms
    #             _confirm_oor_volts (kills HOVER_OOR_NOT_ARMED mutant deleting per-frame OOR arming)
    ba_batch = BumpBoard()
    ma_batch = pb.Monitor(
        ba_batch, pb.PowerSource.BENCH, lambda: ba_batch.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "oor-alt-batch", verify_every=None,
    )
    ba_batch.now = 0.0
    ba_batch.emit(48.0)
    ma_batch.poll()
    for step in range(70):  # 3.5 s
        ba_batch.now = round(5.0 + step * 0.05, 3)
        ba_batch.emit(0.0)
        ba_batch.emit(48.0)
        ma_batch.poll()
    assert [v for _, v in ba_batch.clamp_writes] == [pytest.approx(50.4)]
    assert ba_batch.clamp_writes[0][0] <= 5.0 + pb.BENCH_CONFIRM_TIMEOUT + 0.15
    assert (
        ma_batch.setup_error is not None
        and "intermittently" in ma_batch.setup_error
        and "VOLTS_ORDER" not in ma_batch.setup_error
    )

    # 3d) > 0.40 s blind gap AND stale empty poll reset _oor_since so two 0.45 s OOR bursts do not stitch into 0.80 s
    for with_empty_poll in (False, True):
        bg = BumpBoard()
        mg = pb.Monitor(
            bg, pb.PowerSource.BENCH, lambda b=bg: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"oor-gap-{with_empty_poll}", verify_every=None,
        )
        bg.now = 0.0
        bg.emit(48.0)
        mg.poll()
        for t_o in (5.0, 5.2, 5.45):
            bg.now = t_o
            bg.emit(0.0)
            mg.poll()
        if with_empty_poll:
            bg.now = 5.90  # > 0.40 s empty poll resets _oor_since
            mg.poll()
            assert mg._oor_since is None
        for t_o in (5.95, 6.20, 6.40):
            bg.now = t_o
            bg.emit(0.0)
            mg.poll()
        assert bg.clamp_writes == [] and mg._source_refused is None

    # 3e) Same-tick [status(OOR), verify_mismatch] seeds _confirm_oor_volts (and latches immediately if OOR >= 0.80 s)
    bvm = BumpBoard()
    mvm = pb.Monitor(
        bvm, pb.PowerSource.BENCH, lambda: bvm.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "oor-same-tick", verify_every=10.0,
    )
    bvm.now = 0.0
    bvm.emit(48.0)
    mvm.poll()
    mvm._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 2.0)
    bvm.now = 2.0
    bvm.emit(0.0)
    bvm.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    mvm.poll()
    assert mvm._confirm_oor_volts == pytest.approx(0.0) and mvm._source_refused is None
    bvm2 = BumpBoard()
    mvm2 = pb.Monitor(
        bvm2, pb.PowerSource.BENCH, lambda: bvm2.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "oor-same-tick-sust", verify_every=10.0,
    )
    for t_o in (0.0, 0.2, 0.4, 0.6):
        bvm2.now = t_o
        bvm2.emit(491.7)
        mvm2.poll()
    mvm2._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 0.8)
    bvm2.now = 0.8
    bvm2.emit(491.7)
    bvm2.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    mvm2.poll()
    assert mvm2._source_refused is not None and "VOLTS_ORDER" in mvm2._source_refused


def test_monitor_r21_survivor_mutant_killers(tmp_path) -> None:
    """R21 NEON-R20-3, CARBON-R20-3 & OPUS-R20-4: kills every surviving non-equivalent R20/R21 mutant:
    1. R20-M6 / B02: a single 2.5 s stall (< silence=3.0 s) after transient 51.0 V spike does NOT trigger hover timeout.
    2. R20-M23 / B07: same-tick [status(50.4 V), verify_mismatch] seeds _confirm_peak_high and advances _confirm_elapsed.
    3. R20-M20: _send_bench_baseline() clears _verify_reads so a late stale 0x6004=0 verify reply does NOT re-trigger mismatch.
    4. R20-M21 / C06: _send_bench_baseline() reconciles a stale 'trip' record immediately before 0x8003 confirms.
    5. M_confirm_query_flag_2097: fast confirm query reply on auto_report=False board preserves _queried_replies == 1.
    6. M_baseline_sent_flag_2195 / C01: hover confirmation sends WRITE_PARAM(0x8001) baseline exactly once (not every 1.0 s).
    7. C08: baseline success after a baseline BusError clears 'could not be sent' from setup_error while awaiting confirm.
    8. E01: a second verify mismatch while _setup_owed is already True preserves _confirm_peak_high, _confirm_elapsed,
       and _fresh_status_since.
    9. Settled-low reset (P3 seed 108): completing 0.80 s low before a BusError resets _confirm_peak_high/_confirm_elapsed
       so a later isolated braking spike does not falsely fire BENCH_CONFIRM_TIMEOUT.
    10. _baseline_sent resets on _queried_replies >= 2 AND on _set_up_again() success (2nd restart sends baseline immediately).
    11. NEON-R21-2 M08: 0.80 s clean 48.0 V during BusError retry clears `_confirm_oor_volts` so later clean 48.0 V bursts do not latch.
    12. NEON-R21-2 M22: `_clear_bench_confirm_state()` on a new silence clears `_confirm_oor_volts` across episodes.
    13. NEON-R21-2 M13: transient 0.80 s OOR during PowerSource.PACK BusError backoff does not latch `_source_refused`."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS

    class KillerBoard:
        def __init__(self, *, answer_queries: bool = True) -> None:
            self.now = 0.0
            self.v = 48.0
            self.answer_queries = answer_queries
            self.fail_next_6004 = False
            self.fail_next_auto = False
            self.rx: list[pb.Frame] = []
            self.oc_writes: list[float] = []
            self.clamp_writes: list[tuple[float, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: 48.0,
                pb.Param.OVERCURRENT: 20.0,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float | None = None) -> None:
            val = self.v if v is None else v
            self.rx.append(pb.status_frame(pb.Status(val, val, 0.5, 25.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = frame.can_id >> 24
            if k == pb.Type.QUERY:
                if self.answer_queries:
                    self.emit()
            elif k == pb.Type.AUTO_REPORT:
                if self.fail_next_auto:
                    self.fail_next_auto = False
                    raise BusError("ENOBUFS on auto_report")
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.REMOTE_CONTROL and self.fail_next_6004:
                    self.fail_next_6004 = False
                    raise BusError("ENOBUFS on 0x6004")
                val = frame.data[4] if p is pb.Param.REMOTE_CONTROL else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                self.params[p] = val
                if p is pb.Param.OVERCURRENT:
                    self.oc_writes.append(round(self.now, 3))
                elif p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    # 1) R20-M6 / B02: 2.5 s stall (< silence=3.0 s) after 51.0 V spike does NOT trigger BENCH_CONFIRM_TIMEOUT
    b1 = KillerBoard(answer_queries=False)
    m1 = pb.Monitor(b1, pb.PowerSource.BENCH, lambda: b1.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k1", verify_every=None)
    b1.now = 0.0
    b1.emit(48.0)
    m1.poll()
    b1.now = 5.0
    b1.emit(51.0)
    m1.poll()
    b1.now = 7.5  # 2.5 s single stall (< 3.0 s silence, > 0.4 s cap, >= 2.4 s BENCH_CONFIRM_TIMEOUT)
    b1.emit(48.0)
    m1.poll()
    assert m1._confirm_elapsed == pytest.approx(0.0) and m1._source_refused is None
    for step_t in (7.7, 7.9, 8.1, 8.3):
        b1.now = step_t
        b1.emit(48.0)
        m1.poll()
    assert [v for _, v in b1.clamp_writes] == [pytest.approx(48.0)] and m1.setup_error is None

    # 2) R20-M23 / B07: same-tick [status(50.4 V), verify_mismatch] seeds _confirm_peak_high
    b2 = KillerBoard()
    m2 = pb.Monitor(b2, pb.PowerSource.BENCH, lambda: b2.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k2", verify_every=10.0)
    b2.now = 0.0
    b2.emit(48.0)
    m2.poll()
    m2._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 2.0)
    b2.now = 2.0
    b2.emit(50.4)
    b2.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 54.0))
    m2.poll()
    assert m2._confirm_peak_high == pytest.approx(50.4)
    b2.now = 2.2
    b2.emit(48.9)
    m2.poll()
    assert m2._confirm_elapsed == pytest.approx(0.2)
    assert m2.setup_error is not None and "exceeded 49.0 V" in m2.setup_error

    # 3) R20-M20 / M22: _send_bench_baseline() clears unexpired _verify_reads so stale 0x6004=0 reply does NOT re-trigger mismatch
    b3 = KillerBoard()
    m3 = pb.Monitor(b3, pb.PowerSource.BENCH, lambda: b3.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k3", verify_every=10.0)
    b3.now = 0.0
    b3.emit(48.0)
    m3.poll()
    m3._verify_reads[pb.Param.REMOTE_CONTROL] = (1, 4.9)  # unexpired (< 1.0 s) at t=5.0!
    b3.now = 5.0  # > silence -> _send_bench_baseline() runs and MUST clear _verify_reads
    b3.emit(48.0)
    m3.poll()
    assert not m3._verify_reads
    b3.now = 5.2
    b3.rx.append(pb.param_reply_frame(pb.Param.REMOTE_CONTROL, 0))  # stale verify reply
    m3.poll()
    assert m3._need_fresh_status is False

    # 4) R20-M21 / C06: _send_bench_baseline() reconciles stale 'trip' record immediately before 0x8003 confirms
    sf4 = tmp_path / "k4"
    pb.record_key_cycle_owed(trip=(80.0, 40.0, "stale 40 A trip"), state_file=sf4)
    b4 = KillerBoard()
    m4 = pb.Monitor(b4, pb.PowerSource.BENCH, lambda: b4.now, silence=3.0, overcurrent=20.0, state_file=sf4, verify_every=None)
    b4.now = 5.0
    b4.emit(50.4)  # awaiting confirm -> ONLY _send_bench_baseline() runs (NOT _set_up_again!)
    m4.poll()
    assert json.loads(sf4.read_text())["trip"]["wanted"] == pytest.approx(20.0)

    # 5) M_confirm_query_flag_2097: fast confirm query preserves _queried_replies == 1 on auto_report=False board
    b5 = KillerBoard(answer_queries=True)
    m5 = pb.Monitor(
        b5, pb.PowerSource.BENCH, lambda: b5.now, silence=3.0, query_after=LIMITS.battery_query_after,
        overcurrent=20.0, state_file=tmp_path / "k5", verify_every=None,
    )
    b5.now = 0.0
    b5.emit(48.0)
    m5.poll()
    b5.v = 50.2
    b5.now = 2.25  # 1st query_after query sent
    m5.poll()
    b5.now = 2.30  # 1st query_after reply (50.2 V) parsed -> _queried_replies=1, _high_volts_since=2.30
    m5.poll()
    assert m5._queried_replies == 1
    b5.v = 48.0
    b5.now = 2.55  # fast confirm query sent (_awaiting_confirm_query=True)
    m5.poll()
    b5.now = 2.60  # confirm query reply (48.0 V) MUST preserve _queried_replies == 1!
    m5.poll()
    assert m5._queried_replies == 1
    b5.now = 4.85  # 2nd query_after query sent
    m5.poll()
    b5.now = 4.90  # 2nd query_after reply triggers _setup_owed immediately!
    m5.poll()
    assert m5._setup_owed is True and m5._restart_detected is True

    # 6) M_baseline_sent_flag_2195 / C01: hover confirmation sends baseline WRITE_PARAM(0x8001) ONCE across 2.4 s
    b6 = KillerBoard()
    m6 = pb.Monitor(b6, pb.PowerSource.BENCH, lambda: b6.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k6", verify_every=None)
    b6.now = 0.0
    b6.emit(48.0)
    m6.poll()
    for step in range(47):  # 5.00..7.30 s (just before 7.40 hover timeout)
        b6.now = round(5.0 + step * 0.05, 3)
        b6.emit(49.1 if step % 14 == 0 else 48.9)
        m6.poll()
    assert len(b6.oc_writes) == 1, f"baseline 0x8001 must be sent once during hover confirm, got {b6.oc_writes}"

    # 7) C08: baseline success clears stale 'could not be sent' error while still awaiting 0x8003 confirm
    b7 = KillerBoard()
    m7 = pb.Monitor(b7, pb.PowerSource.BENCH, lambda: b7.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k7", verify_every=None)
    b7.fail_next_6004 = True
    b7.now = 5.0
    b7.emit(48.0)
    m7.poll()
    assert m7.setup_error is not None and "ENOBUFS" in m7.setup_error
    for step_t in (5.2, 5.4, 5.6, 5.8, 6.0):
        b7.now = step_t
        b7.emit(51.0 if step_t == 5.6 else 48.0)  # spike at 5.6 keeps awaiting_confirm=True at 6.0
        m7.poll()
    assert m7._baseline_sent is True
    assert m7.setup_error is not None and "ENOBUFS" not in m7.setup_error and "could not be sent" not in m7.setup_error

    # 8) E01: second verify mismatch while _setup_owed=True preserves _confirm_peak_high, _confirm_elapsed, _fresh_status_since
    b8 = KillerBoard(answer_queries=False)
    m8 = pb.Monitor(b8, pb.PowerSource.BENCH, lambda: b8.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k8", verify_every=10.0)
    b8.now = 0.0
    b8.emit(48.0)
    m8.poll()
    m8._verify_reads = {
        pb.Param.DISCHARGE_VOLTAGE: (48.0, 2.0),
        pb.Param.OVERCURRENT: (20.0, 2.0),
        pb.Param.REMOTE_CONTROL: (1, 2.0),
    }
    b8.now = 2.05
    b8.rx.append(pb.param_reply_frame(pb.Param.REMOTE_CONTROL, 0))
    m8.poll()  # mismatch #1 (0x8003/0x8001 still block setup) -> _setup_owed=True, _fresh_status_since=2.05
    assert m8._fresh_status_since == pytest.approx(2.05)
    b8.now = 2.15
    b8.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    m8.poll()  # mismatch #2 before fresh status -> MUST preserve _fresh_status_since=2.05
    assert m8._fresh_status_since == pytest.approx(2.05)
    b8.now = 2.20
    b8.emit(50.4)
    m8.poll()
    b8.now = 2.40
    b8.emit(48.9)
    m8.poll()
    assert m8._confirm_peak_high == pytest.approx(50.4) and m8._confirm_elapsed == pytest.approx(0.2)
    b8.now = 2.45
    b8.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))  # mismatch #3 while owed
    m8.poll()
    assert m8._confirm_peak_high == pytest.approx(50.4) and m8._confirm_elapsed == pytest.approx(0.2)

    # 9) Settled-low reset (P3 seed 108): 0.80 s unbroken 48.0 V clears _confirm_peak_high/_confirm_elapsed even if _set_up_again hits BusError
    b9 = KillerBoard()
    m9 = pb.Monitor(b9, pb.PowerSource.BENCH, lambda: b9.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k9", verify_every=None)
    b9.now = 0.0
    b9.emit(48.0)
    m9.poll()
    b9.now = 5.0
    b9.emit(50.3)
    m9.poll()
    b9.fail_next_auto = True
    for step in range(1, 35):  # 5.05..6.70: > 0.80 s of 48.0 V, hits BusError on auto_report at 5.85
        b9.now = round(5.0 + step * 0.05, 3)
        b9.emit(48.0)
        m9.poll()
        if b9.now >= 5.85 and b9.now <= 6.70 and b9.fail_next_auto is False and m9._setup_owed:
            # Force second retry window at 6.85 with another 1.0 s of 48.0 V then single spike
            break
    assert m9._confirm_peak_high is None and m9._confirm_elapsed == pytest.approx(0.0)
    # Keep failing until t=7.70 (> 2.4 s after 5.0 spike) then send one 50.2 V bump -> MUST NOT falsely trip hover timeout!
    b9.now = 6.85
    b9.fail_next_auto = True
    b9.emit(48.0)
    m9.poll()
    for step in range(1, 18):  # 6.90..7.75
        b9.now = round(6.85 + step * 0.05, 3)
        b9.emit(48.0)
        m9.poll()
    b9.now = 7.80
    b9.emit(50.2)
    m9.poll()
    assert m9._source_refused is None and m9._confirm_elapsed == pytest.approx(0.0)
    for step in range(1, 20):
        b9.now = round(7.80 + step * 0.05, 3)
        b9.emit(48.0)
        m9.poll()
    assert m9.setup_error is None and m9.restarts == 1 and b9.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)

    # 10) _baseline_sent resets on _queried_replies >= 2 AND after _set_up_again() success (2nd restart sends baseline on tick 0)
    b10 = KillerBoard()
    m10 = pb.Monitor(
        b10, pb.PowerSource.BENCH, lambda: b10.now, silence=3.0, query_after=1.0,
        overcurrent=20.0, state_file=tmp_path / "k10", verify_every=None,
    )
    for step_t in (5.0, 5.2, 5.4, 5.6, 5.8):
        b10.now = step_t
        b10.emit(48.0)
        m10.poll()
    assert m10.restarts == 1 and m10._baseline_sent is False
    # 2nd restart via >silence: baseline MUST go out on tick 0 (t=9.5)
    b10.params[pb.Param.OVERCURRENT] = 80.0
    b10.now = 9.5
    b10.emit(48.0)
    m10.poll()
    assert b10.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and m10._baseline_sent is True
    # Mid-confirm restart via 2 queried replies: _baseline_sent MUST reset so 80 A is immediately clamped again
    b10.answer_queries = True
    b10.now = 10.6
    m10.poll()  # 1st query_after query sent
    b10.now = 10.65
    m10.poll()  # 1st reply
    b10.params[pb.Param.OVERCURRENT] = 80.0
    b10.now = 11.7
    m10.poll()  # 2nd query_after query sent
    b10.now = 11.75
    m10.poll()  # 2nd reply -> _queried_replies >= 2 resets _baseline_sent=False -> sends baseline immediately!
    assert b10.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)

    # 11) NEON-R21-2 M08: 0.80 s clean 48.0 V clears _confirm_oor_volts even when _set_up_again() hits BusError
    b11 = KillerBoard(answer_queries=False)
    m11 = pb.Monitor(b11, pb.PowerSource.BENCH, lambda: b11.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k11", verify_every=None)
    b11.now = 0.0
    b11.emit(48.0)
    m11.poll()
    b11.now = 5.0
    b11.emit(0.0)  # single OOR glitch on tick 0 sets _confirm_oor_volts = 0.0
    m11.poll()
    assert m11._confirm_oor_volts == pytest.approx(0.0)
    b11.fail_next_auto = True
    for step in range(1, 18):  # 5.05..5.85: 0.80 s clean 48.0 V -> clears _confirm_oor_volts; _set_up_again hits BusError
        b11.now = round(5.0 + step * 0.05, 3)
        b11.emit(48.0)
        m11.poll()
    assert m11._setup_owed is True and m11._confirm_oor_volts is None and m11._source_refused is None
    # Subsequent clean 48.0 V bursts (0.60 s separated by 0.45 s pauses) must NOT accumulate _confirm_elapsed or latch!
    t_cur = 6.30  # 0.45 s pause (> 0.40 s) resets _confirm_low_since
    for _ in range(5):
        for i in range(13):  # 0.60 s burst at dt=0.05 s (< 0.80 s confirm)
            b11.now = round(t_cur + i * 0.05, 3)
            b11.emit(48.0)
            m11.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)
    assert m11._source_refused is None and m11._confirm_elapsed == pytest.approx(0.0)
    for i in range(17):  # final 0.80 s continuous clean 48.0 V confirms cleanly
        b11.now = round(t_cur + i * 0.05, 3)
        b11.emit(48.0)
        m11.poll()
    assert m11.setup_error is None and m11.restarts == 1 and b11.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert [v for _, v in b11.clamp_writes] == [pytest.approx(48.0), pytest.approx(48.0)]

    # 12) NEON-R21-2 M22: _clear_bench_confirm_state() on new silence clears _confirm_oor_volts across episodes
    b12 = KillerBoard(answer_queries=False)
    m12 = pb.Monitor(b12, pb.PowerSource.BENCH, lambda: b12.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k12", verify_every=None)
    b12.now = 0.0
    b12.emit(48.0)
    m12.poll()
    # Episode 1: OOR glitch at 5.0 followed by brief 48.0 V at 5.2 (never completes 0.80 s low)
    b12.now = 5.0
    b12.emit(0.0)
    m12.poll()
    assert m12._confirm_oor_volts == pytest.approx(0.0)
    b12.now = 5.2
    b12.emit(48.0)
    m12.poll()
    # Episode 2: new > 3.0 s silence at 10.0 MUST clear _confirm_oor_volts via _clear_bench_confirm_state()
    t_cur = 10.0
    for _ in range(5):
        for i in range(13):  # pure 48.0 V bursts (0.60 s separated by 0.45 s pauses, zero OOR frames in episode 2)
            b12.now = round(t_cur + i * 0.05, 3)
            b12.emit(48.0)
            m12.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)
    assert m12._confirm_oor_volts is None and m12._source_refused is None and m12._confirm_elapsed == pytest.approx(0.0)
    for i in range(17):
        b12.now = round(t_cur + i * 0.05, 3)
        b12.emit(48.0)
        m12.poll()
    assert m12.setup_error is None and [v for _, v in b12.clamp_writes] == [pytest.approx(48.0)]

    # 13) NEON-R21-2 M13: transient >= 0.80 s OOR during PowerSource.PACK BusError retry backoff must NOT latch _source_refused
    b13 = KillerBoard(answer_queries=False)
    b13.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    m13 = pb.Monitor(b13, pb.PowerSource.PACK, lambda: b13.now, silence=3.0, overcurrent=20.0, state_file=tmp_path / "k13", verify_every=None)
    b13.now = 0.0
    b13.emit(50.4)
    m13.poll()
    b13.fail_next_auto = True
    b13.now = 5.0  # > silence -> _set_up_again hits BusError, _setup_owed=True, 1.0 s retry backoff
    b13.emit(48.0)
    m13.poll()
    assert m13._setup_owed is True
    for step in range(1, 18):  # 5.05..5.85: 0.80 s of transient 0.0 V OOR frames during backoff
        b13.now = round(5.0 + step * 0.05, 3)
        b13.emit(0.0)
        m13.poll()
    assert m13._source_refused is None and m13._oor_since is None
    b13.now = 6.05  # recovers cleanly to 48.0 V -> retry succeeds with 50.4 V and no setup_error!
    b13.emit(48.0)
    m13.poll()
    assert m13._source_refused is None and m13.setup_error is None
    assert m13._confirm_oor_volts == pytest.approx(0.0) and m13.voltage_untrusted is True
    for step in range(1, 18):  # 6.10..6.90: 0.80 s of unbroken 48.0 V clears OOR recovery untrusted
        b13.now = round(6.05 + step * 0.05, 3)
        b13.emit(48.0)
        m13.poll()
    assert m13._confirm_oor_volts is None and m13.voltage_untrusted is False
    assert b13.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)


def test_monitor_r22_fifo_readback_stall_and_intermittent_oor_fixes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22 NEON-R21-1, OPUS-R21-1 & OPUS-R21-2:
    1. NEON-R21-1 Variants 1, 1B, and 2B: per-param FIFO `deque[_PendingRead]` guarantees every write sends a fresh
       pre-write `READ_PARAM(0x8001)` across rapid `< 1.0 s` baseline/setup handoffs (both forward at production
       `silence=3.0` and reverse at `silence=0.5`, with dropped OR delayed replies), catching sub-silence `80.0 A`
       brownouts into `key_cycle_owed`, `state_file`, and `SafeRobot.board_block()`, plus FIFO queue edge cases
       (FIFO vs LIFO ordering, multi-entry expiry in one `poll()`, overlapping `[written=False, written=True]` and
       differing-`wanted` targets).
    2. OPUS-R21-1: `setup_pending()` is strictly read-only (never expires `_reads` before `poll()` drains the CAN
       bus), so a `>= 1.0 s` control-loop stall with `board_block()` / `report()` RPCs preserves already-queued
       factory `60.0 V / 80.0 A` replies into `key_cycle_owed` & `state_file` with `readback_lost is None`.
    3. OPUS-R21-2 (Scenario N): intermittent `0.0 V` OOR frames among valid `48.0 V` frames during bench confirmation
       still fail closed (`50.4 V` + `SafeRobot.board_block()`), but report intermittent out-of-range telemetry
       without falsely blaming `VOLTS_ORDER`."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class R22Board:
        def __init__(self, *, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.delayed: list[tuple[float, pb.Frame]] = []
            self.drop_next_oc_read = False
            self.delay_next_oc_read_until: float | None = None
            self.hold_all_reads = False
            self.fail_next_oc_write = False
            self.oc_read_times: list[float] = []
            self.oc_writes: list[tuple[float, float]] = []
            self.clamp_writes: list[tuple[float, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.OVERCURRENT:
                    self.oc_read_times.append(round(self.now, 3))
                    if self.drop_next_oc_read:
                        self.drop_next_oc_read = False
                        return
                    if self.delay_next_oc_read_until is not None:
                        deliver_at = self.delay_next_oc_read_until
                        self.delay_next_oc_read_until = None
                        self.delayed.append((deliver_at, pb.param_reply_frame(p, self.params[p])))
                        return
                reply = pb.param_reply_frame(p, self.params[p])
                if self.hold_all_reads:
                    self.delayed.append((float("inf"), reply))
                else:
                    self.rx.append(reply)
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p is pb.Param.OVERCURRENT and self.fail_next_oc_write:
                    self.fail_next_oc_write = False
                    raise BusError("ENOBUFS on 0x8001 write")
                val = (
                    struct.unpack_from("<I", frame.data, 4)[0]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                if p is pb.Param.OVERCURRENT:
                    self.oc_writes.append((round(self.now, 3), float(val)))
                elif p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            due = [f for t_due, f in self.delayed if t_due <= self.now + 1e-9]
            self.delayed = [(t_due, f) for t_due, f in self.delayed if t_due > self.now + 1e-9]
            out, self.rx = self.rx + due, []
            return out

    def check_blocked(mon: pb.Monitor) -> SafeRobot:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        return robot

    # 1a) NEON-R21-1 Variant 1: forward handoff baseline(10.0) -> setup(10.8), production silence=3.0, 0 BusErrors,
    #     10.0 read dropped, board browns out to 60.0 V / 80.0 A during 0.8 s confirm
    sf_v1 = tmp_path / "r22-v1"
    b_v1 = R22Board()
    m_v1 = pb.Monitor(
        b_v1, pb.PowerSource.BENCH, lambda: b_v1.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_v1, verify_every=None,
    )
    b_v1.now = 0.0
    b_v1.emit(48.0)
    m_v1.poll()
    b_v1.drop_next_oc_read = True
    b_v1.now = 10.0  # > 3.0 s silence -> _send_bench_baseline drops 0x8001 read, writes 20.0 A
    b_v1.emit(48.0)
    m_v1.poll()
    assert b_v1.oc_read_times == [10.0] and b_v1.oc_writes == [(10.0, 20.0)]
    # Mid-confirm sub-silence brownout resets live board to factory 60.0 V / 80.0 A
    b_v1.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_v1.params[pb.Param.OVERCURRENT] = 80.0
    for step in range(1, 18):  # 10.05..10.85 -> _set_up_again runs at 10.80 (< 1.0 s after 10.0!)
        b_v1.now = round(10.0 + step * 0.05, 3)
        b_v1.emit(48.0)
        m_v1.poll()
    assert b_v1.oc_read_times == [10.0, 10.8], "setup(10.8) must send a fresh pre-write 0x8001 read"
    assert m_v1.key_cycle_owed is not None and "80 A" in m_v1.key_cycle_owed and "60.0 V" in m_v1.key_cycle_owed
    assert sf_v1.exists() and set(json.loads(sf_v1.read_text())) == {"clamp", "trip"}
    rob_v1 = check_blocked(m_v1)
    assert rob_v1.board_block() is not None and rob_v1.supervisor.mode is Mode.DAMPING

    # 1b) NEON-R21-1 Variant 1B + FIFO-vs-LIFO proof: 10.0's pre-brownout 20.0 A reply arrives delayed at 10.85,
    #     and 10.8's post-brownout 80.0 A reply arrives at 11.20 (> 10.0 + 1.0 s, < 10.8 + 1.0 s!).
    #     FIFO pops 10.0 at 10.85 so 10.8 survives past 11.0 to catch 80.0 A at 11.20 with readback_lost=None!
    sf_v1b = tmp_path / "r22-v1b"
    b_v1b = R22Board()
    m_v1b = pb.Monitor(
        b_v1b, pb.PowerSource.BENCH, lambda: b_v1b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_v1b, verify_every=None,
    )
    b_v1b.now = 0.0
    b_v1b.emit(48.0)
    m_v1b.poll()
    b_v1b.delay_next_oc_read_until = 10.85  # pre-brownout 20.0 A reply arrives AFTER 10.80 setup
    b_v1b.now = 10.0
    b_v1b.emit(48.0)
    m_v1b.poll()
    b_v1b.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_v1b.params[pb.Param.OVERCURRENT] = 80.0
    for step in range(1, 16):  # 10.05..10.75
        b_v1b.now = round(10.0 + step * 0.05, 3)
        b_v1b.emit(48.0)
        m_v1b.poll()
    b_v1b.delay_next_oc_read_until = 11.20  # post-brownout 80.0 A reply arrives at 11.20 (> 10.0 + 1.0!)
    b_v1b.now = 10.80
    b_v1b.emit(48.0)
    m_v1b.poll()
    assert b_v1b.oc_read_times == [10.0, 10.8]
    for t_poll in (10.85, 11.05, 11.20):
        b_v1b.now = t_poll
        b_v1b.emit(48.0)
        m_v1b.poll()
    assert m_v1b.key_cycle_owed is not None and "80 A" in m_v1b.key_cycle_owed and "60.0 V" in m_v1b.key_cycle_owed
    assert m_v1b.readback_lost is None
    assert sf_v1b.exists() and set(json.loads(sf_v1b.read_text())) == {"clamp", "trip"}
    assert check_blocked(m_v1b).board_block() is not None

    # 1c) NEON-R21-1 Variant 2B: reverse handoff setup(4.8) -> baseline(5.4) with silence=0.5, 0 BusErrors,
    #     4.8 read dropped, board reboots to 80.0 A during 0.6 s silence -> baseline(5.4) reads 80.0 A before writing 20.0 A
    sf_v2b = tmp_path / "r22-v2b"
    b_v2b = R22Board()
    m_v2b = pb.Monitor(
        b_v2b, pb.PowerSource.BENCH, lambda: b_v2b.now, silence=0.5, query_after=0.4,
        overcurrent=20.0, state_file=sf_v2b, verify_every=None,
    )
    for step_t in (4.0, 4.2, 4.4, 4.6):
        b_v2b.now = step_t
        b_v2b.emit(48.0)
        m_v2b.poll()
    b_v2b.drop_next_oc_read = True
    b_v2b.now = 4.8
    b_v2b.emit(48.0)
    m_v2b.poll()
    # Board reboots to factory 60.0 V / 80.0 A across the 0.6 s silence
    b_v2b.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_v2b.params[pb.Param.OVERCURRENT] = 80.0
    b_v2b.now = 5.4
    b_v2b.emit(48.0)
    m_v2b.poll()
    assert b_v2b.oc_read_times == [4.0, 4.8, 5.4]
    b_v2b.now = 5.45
    b_v2b.emit(48.0)
    m_v2b.poll()
    assert m_v2b.key_cycle_owed is not None and "80 A" in m_v2b.key_cycle_owed
    assert sf_v2b.exists() and "trip" in json.loads(sf_v2b.read_text())
    assert check_blocked(m_v2b).board_block() is not None
    # Unanswered first entry still expires at 5.4 + 1.0 -> readback_lost surfaces honestly for the dropped frame
    b_v2b.now = 6.45
    b_v2b.emit(48.0)
    m_v2b.poll()
    assert m_v2b.readback_lost is not None and "0x8001" in m_v2b.readback_lost

    # 1d) FIFO queue expiry & overlapping-entry mutant killers:
    #     (i) mute board with [4.8, 5.4]: t=5.85 pops 4.8 immediately (kills LIFO in _expire_reads);
    #         jumping straight from 5.4 to 6.5 expires BOTH in one poll (kills `if` vs `while` in _expire_reads).
    b_exp = R22Board()
    b_exp.hold_all_reads = True
    m_exp = pb.Monitor(
        b_exp, pb.PowerSource.BENCH, lambda: b_exp.now, silence=0.5, query_after=0.4,
        overcurrent=20.0, state_file=tmp_path / "r22-exp1", verify_every=None,
    )
    for step_t in (4.0, 4.2, 4.4, 4.6, 4.8):
        b_exp.now = step_t
        b_exp.emit(48.0)
        m_exp.poll()
    b_exp.now = 5.4
    b_exp.emit(48.0)
    m_exp.poll()
    assert [r.sent_at for r in m_exp._reads[pb.Param.OVERCURRENT]] == [pytest.approx(4.8), pytest.approx(5.4)]
    b_exp.now = 5.85  # >= 4.8 + 1.0, < 5.4 + 1.0
    b_exp.emit(48.0)
    m_exp.poll()
    assert m_exp.readback_lost is not None and "0x8001" in m_exp.readback_lost
    assert [r.sent_at for r in m_exp._reads[pb.Param.OVERCURRENT]] == [pytest.approx(5.4)]

    b_exp2 = R22Board()
    b_exp2.hold_all_reads = True
    m_exp2 = pb.Monitor(
        b_exp2, pb.PowerSource.BENCH, lambda: b_exp2.now, silence=0.5, query_after=0.4,
        overcurrent=20.0, state_file=tmp_path / "r22-exp2", verify_every=None,
    )
    for step_t in (4.0, 4.2, 4.4, 4.6, 4.8):
        b_exp2.now = step_t
        b_exp2.emit(48.0)
        m_exp2.poll()
    b_exp2.now = 5.4
    b_exp2.emit(48.0)
    m_exp2.poll()
    # Jump straight past BOTH 4.8 + 1.0 and 5.4 + 1.0 without triggering a new setup -> one poll() clears whole queue
    m_exp2._setup_owed = False
    b_exp2.now = 6.5
    m_exp2.poll()
    assert not m_exp2._reads and m_exp2.setup_pending() is None

    #     (ii) overlapping [written=False, written=True] and [wanted=48.0, wanted=50.4] when READ_REPLY_TIMEOUT > QUERY_EVERY
    with monkeypatch.context() as mp:
        mp.setattr(pb, "READ_REPLY_TIMEOUT", 2.0)
        sf_ov = tmp_path / "r22-ov"
        b_ov = R22Board(trip=80.0)
        m_ov = pb.Monitor(
            b_ov, pb.PowerSource.BENCH, lambda: b_ov.now, silence=3.0,
            overcurrent=20.0, state_file=sf_ov, verify_every=None,
        )
        b_ov.now = 0.0
        b_ov.emit(48.0)
        m_ov.poll()
        b_ov.drop_next_oc_read = True
        b_ov.fail_next_oc_write = True
        b_ov.now = 5.0  # baseline sends 0x8001 read (dropped!) then BusError on 0x8001 write -> written=False
        b_ov.emit(48.0)
        m_ov.poll()
        assert len(m_ov._reads[pb.Param.OVERCURRENT]) == 1 and not m_ov._reads[pb.Param.OVERCURRENT][0].written
        b_ov.hold_all_reads = True
        b_ov.now = 6.0  # retry succeeds -> queue is [written=False, written=True]
        b_ov.emit(48.0)
        m_ov.poll()
        assert [r.written for r in m_ov._reads[pb.Param.OVERCURRENT]] == [False, True]
        m_ov._setup_owed = False  # isolate setup_pending() queue scan: must check any(written), not queue[0]
        assert m_ov.setup_pending() is not None and "0x8001" in m_ov.setup_pending()
        # Deliver the 2nd read's 80.0 A reply (first was dropped): must still catch 80 A against written=True entry!
        b_ov.rx.extend(f for _, f in b_ov.delayed)
        b_ov.delayed.clear()
        b_ov.now = 6.05
        m_ov.poll()
        assert m_ov.key_cycle_owed is not None and "80 A" in m_ov.key_cycle_owed
        assert sf_ov.exists() and "trip" in json.loads(sf_ov.read_text())

        # Differing wanted targets [48.0, 50.4] on 0x8003 when first read dropped and second replies 48.0 V
        sf_diff = tmp_path / "r22-diff"
        b_diff = R22Board(clamp=48.0, trip=20.0)
        m_diff = pb.Monitor(
            b_diff, pb.PowerSource.BENCH, lambda: b_diff.now, silence=3.0,
            overcurrent=20.0, state_file=sf_diff, verify_every=None,
        )
        m_diff._reads[pb.Param.DISCHARGE_VOLTAGE] = pb.deque([
            pb._PendingRead(wanted=48.0, sent_at=5.0, written=True),
            pb._PendingRead(wanted=50.4, sent_at=6.0, written=True),
        ])
        b_diff.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0))
        b_diff.now = 6.05
        m_diff.poll()
        assert m_diff.key_cycle_owed is not None and "48.0 V" in m_diff.key_cycle_owed and "50.4 V" in m_diff.key_cycle_owed
        assert json.loads(sf_diff.read_text())["clamp"]["wanted"] == pytest.approx(50.4)

    # 2) OPUS-R21-1: >= 1.0 s control-loop stall with replies already queued on the bus + board_block()/report() RPCs
    sf_stall = tmp_path / "r22-stall"
    b_stall = R22Board(clamp=60.0, trip=80.0)
    m_stall = pb.Monitor(
        b_stall, pb.PowerSource.PACK, lambda: b_stall.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_stall, verify_every=None,
    )
    b_stall.now = 0.0
    b_stall.emit(50.4)
    m_stall.poll()
    # Silence restart at t=8.5 sends pre-write reads; board immediately queues 60.0 V & 80.0 A replies in b_stall.rx!
    b_stall.now = 8.5
    b_stall.emit(50.4)
    m_stall.poll()
    assert len(b_stall.rx) == 2 and len(m_stall._reads) == 2
    rob_stall = check_blocked(m_stall)
    # Control loop stalls 1.3 s (8.6..9.8) while board_block() / report() RPCs land every 0.1 s past READ_REPLY_TIMEOUT!
    for step in range(1, 14):
        b_stall.now = round(8.5 + step * 0.1, 2)
        assert m_stall.setup_pending() is not None
        assert rob_stall.board_block() is not None
        assert m_stall.readback_lost is None
        assert "readback_lost" not in m_stall.report()
    # Control loop resumes at t=9.8 -> poll() drains already-queued replies BEFORE _expire_reads()!
    m_stall.poll()
    assert m_stall.readback_lost is None
    assert m_stall.key_cycle_owed is not None and "60.0 V" in m_stall.key_cycle_owed and "80 A" in m_stall.key_cycle_owed
    assert sf_stall.exists() and set(json.loads(sf_stall.read_text())) == {"clamp", "trip"}
    assert rob_stall.board_block() == m_stall.key_cycle_owed

    # 3) OPUS-R21-2 (Scenario N): intermittent 0.0 V OOR frames (1 every 0.3 s among 200 Hz 48.0 V frames) after
    #    silence restart -> latches 50.4 V + blocks robot, naming intermittent OOR telemetry without blaming VOLTS_ORDER
    sf_oor = tmp_path / "r22-oor-n"
    b_oor = R22Board(clamp=48.0, trip=20.0)
    m_oor = pb.Monitor(
        b_oor, pb.PowerSource.BENCH, lambda: b_oor.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_oor, verify_every=None,
    )
    b_oor.now = 0.0
    b_oor.emit(48.0)
    m_oor.poll()
    for step in range(800):  # 10.000..13.995 s at 200 Hz (5 ms), 1 x 0.0 V frame every 60 ticks (0.3 s)
        b_oor.now = round(10.0 + step * 0.005, 4)
        b_oor.emit(0.0 if step % 60 == 0 else 48.0)
        m_oor.poll()
    assert [v for _, v in b_oor.clamp_writes] == [pytest.approx(50.4)]
    assert m_oor.setup_error is not None
    assert "intermittently" in m_oor.setup_error
    assert "outside 15 to 70 V" in m_oor.setup_error
    assert "CAN" in m_oor.setup_error
    assert "VOLTS_ORDER" not in m_oor.setup_error
    assert check_blocked(m_oor).board_block() == m_oor.setup_error


def test_monitor_r23_fifo_conservation_verify_record_hover_and_docs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R23 closures for Round 22 Blind Council findings:
    1. NEON-R22-1 / CARBON-R22-1 / OPUS-R22-1: FIFO conservation on `[written=True, written=False]` queues
       (a) dropped baseline reply + BusError on _set_up_again() -> readback_lost names 0x8001 (forward & reverse),
       (b) zero-drop reordered reply (E1's 20.0 A before E0's 80.0 A) -> E0's 80.0 A caught with readback_lost=None,
       (c) CARBON-R8-2 aborted differing-wanted write [E0(48.0, T), E1(50.4, F)] -> no false key_cycle_owed on 50.4,
           plus 3-element [E0(48.0, T), E1(50.4, T), E2(48.0, F)] -> state_file stays aligned with newest 50.4.
    2. OPUS-R22-5 (refined in R24 for NEON-R23-1/CARBON-R23-1): mismatching periodic verify read for 0x8001 / 0x8003
       caches pre-write readback and persists key_cycle_owed + state_file the instant WRITE_PARAM leaves bus.send()
       (surviving dropped follow-up pre-write replies & BusErrors, respecting *_NEEDS_KEY_CYCLE flags, and handling
       NaN/OOR strictly without persisting before a write leaves the socket).
    3. NEON-R22-2 / CARBON-R22-2 (refined in R24 for OPUS-R23-1): _latch_bench_hover_timeout() delegates 100%-OOR
       paused non-zero episodes with zero in-range proof to discharge_setting() (VOLTS_ORDER, never 'among in-range
       readings'), keeps _ever_saw_in_range_volts across 0.80 s settle so later OOR never blames VOLTS_ORDER,
       and reports both >49.0 V excursion and OOR telemetry on mixed high+OOR episodes without advising power_source: pack.
    4. OPUS-R22-3: pins the multi-target loop in _read_reply() ([50.4, 48.0] with reply 48.0 -> records unacknowledged
       50.4 V write and aligns state_file to 48.0, killing TARGETS_LAST_ONLY).
    5. OPUS-R22-4: docs/build.md section 12 & C1 warn to pull only the XT90-S key during --wait-cycle."""
    from pathlib import Path

    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class R23Board:
        def __init__(self, *, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.delayed: list[tuple[float, pb.Frame]] = []
            self.drop_next_read: set[pb.Param] = set()
            self.delay_next_read_until: dict[pb.Param, float] = {}
            self.fail_next_write: set[pb.Param] = set()
            self.fail_next_auto = False
            self.clamp_writes: list[tuple[float, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.AUTO_REPORT and self.fail_next_auto:
                self.fail_next_auto = False
                raise BusError("ENOBUFS on auto_report")
            if k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.drop_next_read:
                    self.drop_next_read.remove(p)
                    return
                reply = pb.param_reply_frame(p, self.params[p])
                if p in self.delay_next_read_until:
                    self.delayed.append((self.delay_next_read_until.pop(p), reply))
                    return
                self.rx.append(reply)
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.fail_next_write:
                    self.fail_next_write.remove(p)
                    raise BusError(f"ENOBUFS on 0x{int(p):04x}")
                val = (
                    struct.unpack_from("<I", frame.data, 4)[0]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                if p is pb.Param.DISCHARGE_VOLTAGE:
                    self.clamp_writes.append((round(self.now, 3), float(val)))

        def receive(self) -> list[pb.Frame]:
            due = [f for t_due, f in self.delayed if t_due <= self.now + 1e-9]
            self.delayed = [(t_due, f) for t_due, f in self.delayed if t_due > self.now + 1e-9]
            out, self.rx = self.rx + due, []
            return out

    def check_blocked(mon: pb.Monitor) -> SafeRobot:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        return robot

    # 1a) Dropped baseline reply + BusError on _set_up_again() (both 0x8003 and 0x8001 fail points, production defaults)
    for fail_param in (pb.Param.DISCHARGE_VOLTAGE, pb.Param.OVERCURRENT):
        sf_1a = tmp_path / f"r23-1a-{int(fail_param):04x}"
        b_1a = R23Board(clamp=48.0, trip=20.0)
        m_1a = pb.Monitor(
            b_1a, pb.PowerSource.BENCH, lambda b=b_1a: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_1a, verify_every=None,
        )
        b_1a.now = 0.0
        b_1a.emit(48.0)
        m_1a.poll()
        b_1a.params[pb.Param.OVERCURRENT] = 80.0
        b_1a.drop_next_read.add(pb.Param.OVERCURRENT)
        b_1a.now = 5.0  # > 3.0 s silence -> baseline drops 0x8001 read, writes 20.0 A
        b_1a.emit(48.0)
        m_1a.poll()
        for step in range(1, 16):  # 5.05..5.75
            b_1a.now = round(5.0 + step * 0.05, 3)
            b_1a.emit(48.0)
            m_1a.poll()
        b_1a.fail_next_write.add(fail_param)
        b_1a.now = 5.80  # _set_up_again queues [written=True, written=False] on 0x8001 then raises BusError
        b_1a.emit(48.0)
        m_1a.poll()
        assert [r.written for r in m_1a._reads[pb.Param.OVERCURRENT]] == [True, False]
        b_1a.now = 5.85  # E1's 20.0 A reply pops E0 and MUST promote E1 to written=True!
        b_1a.emit(48.0)
        m_1a.poll()
        assert pb.Param.OVERCURRENT in m_1a._reads
        assert [r.written for r in m_1a._reads[pb.Param.OVERCURRENT]] == [True]
        for step in range(2, 46):  # crosses 5.80 + 1.0 -> promoted entry expires into readback_lost
            b_1a.now = round(5.80 + step * 0.05, 3)
            b_1a.emit(48.0)
            m_1a.poll()
        assert m_1a.readback_lost is not None and "0x8001" in m_1a.readback_lost
        assert "readback_lost" in m_1a.report()

    # 1a-reverse) Reverse handoff setup(4.8) -> baseline(5.4) with BusError on baseline 0x8001 write
    b_rev = R23Board(clamp=48.0, trip=20.0)
    m_rev = pb.Monitor(
        b_rev, pb.PowerSource.BENCH, lambda: b_rev.now, silence=0.5, query_after=0.4,
        overcurrent=20.0, state_file=tmp_path / "r23-1a-rev", verify_every=None,
    )
    for step_t in (4.0, 4.2, 4.4, 4.6):
        b_rev.now = step_t
        b_rev.emit(48.0)
        m_rev.poll()
    b_rev.params[pb.Param.OVERCURRENT] = 80.0
    b_rev.drop_next_read.add(pb.Param.OVERCURRENT)
    b_rev.now = 4.8  # _set_up_again drops 0x8001 read, writes 20.0 A
    b_rev.emit(48.0)
    m_rev.poll()
    b_rev.fail_next_write.add(pb.Param.OVERCURRENT)
    b_rev.now = 5.4  # > 0.5 s silence -> _send_bench_baseline queues written=False, fails write
    b_rev.emit(48.0)
    m_rev.poll()
    assert [r.written for r in m_rev._reads[pb.Param.OVERCURRENT]] == [True, False]
    b_rev.now = 5.45  # 5.4's 20.0 A reply pops 4.8, promotes 5.4
    b_rev.emit(48.0)
    m_rev.poll()
    assert [r.written for r in m_rev._reads[pb.Param.OVERCURRENT]] == [True]
    b_rev.now = 6.45
    b_rev.emit(48.0)
    m_rev.poll()
    assert m_rev.readback_lost is not None and "0x8001" in m_rev.readback_lost

    # 1b) Zero-drop reordered reply: E1's 20.0 A arrives at 5.85 BEFORE E0's delayed 80.0 A arrives at 5.90
    sf_1b = tmp_path / "r23-1b"
    b_1b = R23Board(clamp=48.0, trip=20.0)
    m_1b = pb.Monitor(
        b_1b, pb.PowerSource.BENCH, lambda: b_1b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_1b, verify_every=None,
    )
    b_1b.now = 0.0
    b_1b.emit(48.0)
    m_1b.poll()
    b_1b.params[pb.Param.OVERCURRENT] = 80.0
    b_1b.delay_next_read_until[pb.Param.OVERCURRENT] = 5.90  # E0's 80.0 A arrives AFTER E1's 20.0 A!
    b_1b.now = 5.0
    b_1b.emit(48.0)
    m_1b.poll()
    for step in range(1, 16):
        b_1b.now = round(5.0 + step * 0.05, 3)
        b_1b.emit(48.0)
        m_1b.poll()
    b_1b.fail_next_write.add(pb.Param.DISCHARGE_VOLTAGE)
    b_1b.now = 5.80
    b_1b.emit(48.0)
    m_1b.poll()
    assert [r.written for r in m_1b._reads[pb.Param.OVERCURRENT]] == [True, False]
    for step in range(1, 26):  # 5.85..7.05 at 20 Hz: catches 80.0 A at 5.90 and completes retry at 6.80
        b_1b.now = round(5.80 + step * 0.05, 3)
        b_1b.emit(48.0)
        m_1b.poll()
    assert m_1b.setup_error is None
    assert m_1b.key_cycle_owed is not None and "80 A" in m_1b.key_cycle_owed and "20 A" in m_1b.key_cycle_owed
    assert sf_1b.exists() and "trip" in json.loads(sf_1b.read_text())
    assert m_1b.readback_lost is None
    rob_1b = check_blocked(m_1b)
    assert rob_1b.board_block() == m_1b.key_cycle_owed and rob_1b.supervisor.mode is Mode.DAMPING

    # 1c) CARBON-R8-2: [E0(48.0, T), E1(50.4, F)] aborted differing-wanted write -> NO false key_cycle_owed on 50.4
    sf_1c = tmp_path / "r23-1c"
    b_1c = R23Board(clamp=48.0, trip=20.0)
    m_1c = pb.Monitor(
        b_1c, pb.PowerSource.BENCH, lambda: b_1c.now, LIMITS.battery_timeout,
        overcurrent=20.0, state_file=sf_1c, verify_every=None,
    )
    m_1c._reads[pb.Param.DISCHARGE_VOLTAGE] = pb.deque([
        pb._PendingRead(wanted=48.0, sent_at=5.0, written=True),
        pb._PendingRead(wanted=50.4, sent_at=5.8, written=False),
    ])
    for step_t in (5.85, 5.90, 7.0):
        b_1c.now = step_t
        if step_t < 6.0:
            b_1c.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0))
        m_1c.poll()
    assert m_1c.key_cycle_owed is None and m_1c.readback_lost is None and not sf_1c.exists()

    # 1c-3elem) 3-element [E0(48.0, T), E1(50.4, T), E2(48.0, F)] -> promoted E2 preserves newest written target 50.4
    sf_3e = tmp_path / "r23-1c-3e"
    b_3e = R23Board(clamp=50.4, trip=20.0)
    m_3e = pb.Monitor(
        b_3e, pb.PowerSource.BENCH, lambda: b_3e.now, LIMITS.battery_timeout,
        overcurrent=20.0, state_file=sf_3e, verify_every=None,
    )
    m_3e._reads[pb.Param.DISCHARGE_VOLTAGE] = pb.deque([
        pb._PendingRead(wanted=48.0, sent_at=5.0, written=True),
        pb._PendingRead(wanted=50.4, sent_at=5.4, written=True),
        pb._PendingRead(wanted=48.0, sent_at=5.8, written=False),
    ])
    for step_t, val in ((5.85, 50.4), (5.90, 48.0), (5.95, 50.4)):
        b_3e.now = step_t
        b_3e.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, val))
        m_3e.poll()
    assert m_3e.key_cycle_owed is not None and m_3e.readback_lost is None
    assert json.loads(sf_3e.read_text())["clamp"]["wanted"] == pytest.approx(50.4)

    # 2) OPUS-R22-5 + NEON-R23-1: mismatching periodic verify read for 0x8001 & 0x8003 caches stored value and persists
    #    key_cycle_owed + state_file the instant WRITE_PARAM leaves bus.send() (never before), surviving dropped
    #    follow-up pre-write replies + BusError on the sibling write
    for param, reverted, expected_str, key_name in (
        (pb.Param.OVERCURRENT, 80.0, "80 A", "trip"),
        (pb.Param.DISCHARGE_VOLTAGE, 60.0, "60.0 V", "clamp"),
    ):
        sf_v = tmp_path / f"r23-verify-{key_name}"
        b_v = R23Board(clamp=48.0, trip=20.0)
        m_v = pb.Monitor(
            b_v, pb.PowerSource.BENCH, lambda b=b_v: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_v, verify_every=10.0,
        )
        b_v.now = 0.0
        b_v.emit(48.0)
        m_v.poll()
        for step_t in (2.5, 5.0, 7.5):
            b_v.now = step_t
            b_v.emit(48.0)
            m_v.poll()
        b_v.params[param] = reverted
        b_v.now = 10.0  # triggers _send_verify_reads(); replies queued in b_v.rx
        b_v.emit(48.0)
        m_v.poll()
        # Drop the follow-up pre-write read reply too AND inject BusError on the sibling write!
        b_v.drop_next_read.add(param)
        b_v.now = 10.05  # parses verify mismatch -> baseline writes 0x8001 immediately, 0x8003 awaits 0.8 s confirm
        b_v.emit(48.0)
        m_v.poll()
        assert m_v._setup_owed is True and m_v._restart_detected is True
        assert check_blocked(m_v).board_block() is not None
        if param is pb.Param.OVERCURRENT:
            # 0x8001 WRITE_PARAM already left bus.send() via _send_bench_baseline() in the same poll
            assert m_v.key_cycle_owed is not None and expected_str in m_v.key_cycle_owed
            assert sf_v.exists() and key_name in json.loads(sf_v.read_text())
        else:
            # 0x8003 WRITE_PARAM has NOT left bus.send() yet during 0.8 s bench confirmation
            assert m_v.key_cycle_owed is None and not sf_v.exists()
        # Once 0x8003 actually writes after 0.8 s (even with dropped pre-write reply + sibling BusError), it persists!
        other_param = pb.Param.DISCHARGE_VOLTAGE if param is pb.Param.OVERCURRENT else pb.Param.OVERCURRENT
        b_v.fail_next_write.add(other_param)
        for step in range(1, 50):  # 10.10..12.55
            b_v.now = round(10.05 + step * 0.05, 3)
            b_v.emit(48.0)
            m_v.poll()
        assert m_v.key_cycle_owed is not None and expected_str in m_v.key_cycle_owed
        assert sf_v.exists() and key_name in json.loads(sf_v.read_text())
        assert m_v.readback_lost is not None and f"0x{int(param):04x}" in m_v.readback_lost

    # 2b) OPUS-R22-5 negative controls: flags=False records nothing; REMOTE_CONTROL records nothing; NaN writes valid JSON
    with monkeypatch.context() as mp:
        mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
        mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
        sf_nf = tmp_path / "r23-verify-noflag"
        b_nf = R23Board(clamp=48.0, trip=20.0)
        m_nf = pb.Monitor(
            b_nf, pb.PowerSource.BENCH, lambda: b_nf.now, LIMITS.battery_timeout,
            overcurrent=20.0, state_file=sf_nf, verify_every=None,
        )
        for step_t in (0.0, 2.5, 5.0, 7.5, 10.0):
            b_nf.now = step_t
            b_nf.emit(48.0)
            m_nf.poll()
        m_nf._verify_reads[pb.Param.OVERCURRENT] = (20.0, 10.0)
        b_nf.now = 10.05
        b_nf.emit(48.0)
        b_nf.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
        m_nf.poll()
        assert m_nf._setup_owed is True and m_nf.key_cycle_owed is None and not sf_nf.exists()

    sf_nan = tmp_path / "r23-verify-nan"
    b_nan = R23Board(clamp=48.0, trip=20.0)
    m_nan = pb.Monitor(
        b_nan, pb.PowerSource.BENCH, lambda: b_nan.now, LIMITS.battery_timeout,
        overcurrent=20.0, state_file=sf_nan, verify_every=None,
    )
    for step_t in (0.0, 2.5, 5.0, 7.5, 10.0):
        b_nan.now = step_t
        b_nan.emit(48.0)
        m_nan.poll()
    m_nan._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 10.0)
    m_nan._verify_reads[pb.Param.REMOTE_CONTROL] = (1, 10.0)
    b_nan.now = 10.05
    b_nan.emit(48.0)
    b_nan.rx.append(pb.param_reply_frame(pb.Param.REMOTE_CONTROL, 0))
    m_nan.poll()
    assert m_nan._setup_owed is True and m_nan.key_cycle_owed is None and not sf_nan.exists()
    reply_id = (pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID
    b_nan.drop_next_read.add(pb.Param.DISCHARGE_VOLTAGE)
    b_nan.rx.append(pb.Frame(reply_id, struct.pack("<HHI", int(pb.Param.DISCHARGE_VOLTAGE), 0, 0xFFFFFFFF)))
    m_nan.poll()
    assert m_nan.key_cycle_owed is None and not sf_nan.exists()
    for step in range(1, 20):  # 0.80 s settle -> WRITE_PARAM(0x8003, 48.0) leaves socket with dropped pre-write read
        b_nan.now = round(10.05 + step * 0.05, 3)
        b_nan.emit(48.0)
        m_nan.poll()
    assert m_nan.key_cycle_owed is not None and sf_nan.exists()
    nan_data = json.loads(sf_nan.read_text())
    assert "clamp" in nan_data and "stored" not in nan_data["clamp"]

    # 3a) NEON-R22-2 / CARBON-R22-2: 100%-OOR paused episode (491.7 V with 0.45 s gaps, ZERO in-range frames)
    #     must report VOLTS_ORDER and NEVER claim "among in-range readings"
    b_oor_only = R23Board()
    m_oor_only = pb.Monitor(
        b_oor_only, pb.PowerSource.BENCH, lambda: b_oor_only.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r23-all-oor", verify_every=None,
    )
    b_oor_only.now = 0.0
    b_oor_only.emit(48.0)
    m_oor_only.poll()
    t_cur = 5.0
    for _ in range(5):  # 5 x 0.60 s bursts = 3.0 s > BENCH_CONFIRM_TIMEOUT (2.4 s), each burst < 0.80 s
        for i in range(13):
            b_oor_only.now = round(t_cur + i * 0.05, 3)
            b_oor_only.emit(491.7)
            m_oor_only.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)  # 0.45 s gap resets _oor_since before 0.80 s
    assert [v for _, v in b_oor_only.clamp_writes] == [pytest.approx(50.4)]
    assert m_oor_only.setup_error is not None
    assert "VOLTS_ORDER" in m_oor_only.setup_error and "491.7 V" in m_oor_only.setup_error
    assert "among in-range readings" not in m_oor_only.setup_error
    assert check_blocked(m_oor_only).board_block() == m_oor_only.setup_error

    # 3a-reset) OPUS-R23-1: After 0.80 s clean 48.0 V settle during BusError backoff, _ever_saw_in_range_volts MUST
    #           stay True so subsequent 491.7 V bursts blame CAN link / telemetry and NEVER falsely blame VOLTS_ORDER
    b_oor_rst = R23Board()
    m_oor_rst = pb.Monitor(
        b_oor_rst, pb.PowerSource.BENCH, lambda: b_oor_rst.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r23-all-oor-reset", verify_every=None,
    )
    b_oor_rst.now = 0.0
    b_oor_rst.emit(48.0)
    m_oor_rst.poll()
    b_oor_rst.fail_next_auto = True
    for i in range(17):  # 5.00..5.80: 0.80 s clean 48.0 V settles, _set_up_again hits BusError on auto_report
        b_oor_rst.now = round(5.0 + i * 0.05, 3)
        b_oor_rst.emit(48.0)
        m_oor_rst.poll()
    assert m_oor_rst._setup_owed is True and m_oor_rst._ever_saw_in_range_volts is True
    t_cur = 6.25  # 0.45 s gap -> now 100%-OOR paused 491.7 V bursts
    for _ in range(5):
        for i in range(13):
            b_oor_rst.now = round(t_cur + i * 0.05, 3)
            b_oor_rst.emit(491.7)
            m_oor_rst.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)
    assert [v for _, v in b_oor_rst.clamp_writes] == [pytest.approx(50.4)]
    assert m_oor_rst.setup_error is not None
    assert "intermittently" in m_oor_rst.setup_error and "among in-range readings" in m_oor_rst.setup_error
    assert "sysid.bench power-raw --channel can4" in m_oor_rst.setup_error and "VOLTS_ORDER" not in m_oor_rst.setup_error
    assert check_blocked(m_oor_rst).board_block() == m_oor_rst.setup_error

    # 3b) NEON-R22-2 / CARBON-R22-2: single high spike (49.2 V / 49.5 V) + repeated 0.0 V OOR glitches among 48.0 V
    #     must report BOTH >49.0 V excursion AND OOR reading, and never advise `power_source: pack`
    for peak_v in (49.2, 49.5):
        b_mix = R23Board()
        m_mix = pb.Monitor(
            b_mix, pb.PowerSource.BENCH, lambda b=b_mix: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r23-mix-{peak_v}", verify_every=None,
        )
        b_mix.now = 0.0
        b_mix.emit(48.0)
        m_mix.poll()
        b_mix.now = 5.0
        b_mix.emit(peak_v)  # single braking spike > 49.0 V
        m_mix.poll()
        for step in range(1, 60):  # 5.05..7.95: 48.0 V with 0.0 V OOR every 0.3 s
            b_mix.now = round(5.0 + step * 0.05, 3)
            b_mix.emit(0.0 if step % 6 == 0 else 48.0)
            m_mix.poll()
        assert [v for _, v in b_mix.clamp_writes] == [pytest.approx(50.4)]
        assert m_mix.setup_error is not None
        assert f"{peak_v:.1f} V" in m_mix.setup_error and "49.0 V" in m_mix.setup_error
        assert "0.0 V" in m_mix.setup_error and "outside 15 to 70 V" in m_mix.setup_error
        assert "sysid.bench power-raw --channel can4" in m_mix.setup_error
        assert "power_source: pack" not in m_mix.setup_error
        assert "VOLTS_ORDER" not in m_mix.setup_error
        assert check_blocked(m_mix).board_block() == m_mix.setup_error

    # 4) OPUS-R22-3: multi-target loop pin ([50.4, 48.0] queued, reply 48.0 -> kills TARGETS_LAST_ONLY mutant)
    sf_mt = tmp_path / "r23-multi-target"
    b_mt = R23Board(clamp=48.0, trip=20.0)
    m_mt = pb.Monitor(
        b_mt, pb.PowerSource.BENCH, lambda: b_mt.now, LIMITS.battery_timeout,
        overcurrent=20.0, state_file=sf_mt, verify_every=None,
    )
    m_mt._reads[pb.Param.DISCHARGE_VOLTAGE] = pb.deque([
        pb._PendingRead(wanted=50.4, sent_at=5.0, written=True),
        pb._PendingRead(wanted=48.0, sent_at=5.8, written=True),
    ])
    b_mt.now = 5.85
    b_mt.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0))
    m_mt.poll()
    assert m_mt.key_cycle_owed is not None
    assert "50.4 V" in m_mt.key_cycle_owed and "48.0 V" in m_mt.key_cycle_owed
    assert "replacing an unacknowledged 50.4 V write" in m_mt.key_cycle_owed
    assert sf_mt.exists() and json.loads(sf_mt.read_text())["clamp"]["wanted"] == pytest.approx(48.0)

    # 5) OPUS-R22-4: docs/build.md section 12 & C1 clarify pulling only the XT90-S key during --wait-cycle
    build_md = (Path(__file__).resolve().parents[1] / "docs" / "build.md").read_text()
    c1_row = next(line for line in build_md.splitlines() if line.startswith("| C1 |"))
    sec12 = build_md[build_md.index("## 12."):]
    for label, text in (("C1", c1_row), ("section 12", sec12)):
        low = " ".join(text.lower().split())
        assert "pull only the xt90-s key" in low, f"{label} missing XT90-S-only --wait-cycle note"
        assert "never the can lead or usb-can hub" in low, f"{label} missing CAN unplug warning"
        assert "restart signature" in low and "volatile" in low, f"{label} missing restart signature / volatile note"


def test_monitor_r24_verify_write_gated_persistence_and_volts_order_proof(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R24 closures for Round 23 Blind Council findings:
    1. NEON-R23-1 / CARBON-R23-1 / OPUS-R23-2: cache verify-mismatch `stored` ONLY for (DISCHARGE_VOLTAGE, OVERCURRENT)
       and persist ONLY when WRITE_PARAM actually leaves bus.send(), evaluated against the actual written target:
       (a) BENCH verify 0x8003=50.4 V + 50.4 V pack latch -> writes 50.4 V, ZERO phantom 48.0 V obligation/state_file;
           verify 0x8003=60.0 V + 50.4 V pack latch -> persists 60.0 -> 50.4 (never mentions 48.0 V); delayed verify
           reply after pack latch -> ZERO phantom obligation; pre-existing stale 48.0 V record reconciled to 50.4 V.
       (b) Verify 0x8001=80.0 A + WRITE_PARAM BusError -> ZERO phantom record (acknowledge_key_cycle() cannot
           misdiagnose volatile 0x8001); subsequent retry write with dropped pre-write reply DOES persist immediately.
       (c) BENCH verify 0x8003=50.4 V / 60.0 V stopped during 0.8 s confirm BEFORE write -> ZERO phantom disk record
           while setup_error / board_block() still fail closed, and acknowledge_key_cycle() sees no phantom record.
       (d) Verify 0x8001=80.0 A (and PACK 0x8003=60.0 V) + successful WRITE_PARAM + dropped pre-write READ_PARAM ->
           blocking key_cycle_owed + state_file immediately persisted (OPUS-R22-5 100% preserved); clean verify match
           and > silence clear cached _verify_stored.
       (e) OPUS-R23-2: Param.REPORT_INTERVAL (0x8004) verify mismatch re-sets up without raising or persisting, and
           _persist_record rejects non-(0x8003, 0x8001) params explicitly.
    2. OPUS-R23-1: track _ever_saw_in_range_volts (never cleared by 0.8 s settle; cleared on > silence and queried
       restart) and blame VOLTS_ORDER ONLY when not _ever_saw_in_range_volts and oor_volts != 0.0 across hover timeout,
       sustained OOR (:2011/:2032), _set_up_again, and transient confirm_error."""
    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS, Mode, SafeRobot
    from sim.world import SimRobot
    from spec.robot import STAND

    class R24Board:
        def __init__(self, *, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.delayed: list[tuple[float, pb.Frame]] = []
            self.drop_next_read: set[pb.Param] = set()
            self.delay_next_read_until: dict[pb.Param, float] = {}
            self.fail_writes: set[pb.Param] = set()
            self.fail_next_write: set[pb.Param] = set()
            self.fail_next_auto = False
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.query_v: float | None = None
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.QUERY and self.query_v is not None:
                self.emit(self.query_v)
                return
            if k == pb.Type.AUTO_REPORT and self.fail_next_auto:
                self.fail_next_auto = False
                raise BusError("ENOBUFS on auto_report")
            if k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.drop_next_read:
                    self.drop_next_read.remove(p)
                    return
                reply = pb.param_reply_frame(p, self.params[p])
                if p in self.delay_next_read_until:
                    self.delayed.append((self.delay_next_read_until.pop(p), reply))
                    return
                self.rx.append(reply)
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.fail_writes:
                    raise BusError(f"ENOBUFS persistent on 0x{int(p):04x}")
                if p in self.fail_next_write:
                    self.fail_next_write.remove(p)
                    raise BusError(f"ENOBUFS once on 0x{int(p):04x}")
                val = (
                    struct.unpack_from("<I", frame.data, 4)[0]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            due = [f for t_due, f in self.delayed if t_due <= self.now + 1e-9]
            self.delayed = [(t_due, f) for t_due, f in self.delayed if t_due > self.now + 1e-9]
            out, self.rx = self.rx + due, []
            return out

    def check_blocked(mon: pb.Monitor) -> SafeRobot:
        sim = SimRobot(body=STAND)
        sim.board_report = mon.report  # type: ignore[method-assign]
        robot = SafeRobot(sim)
        robot.start()
        return robot

    # 1a-i) BENCH verify sees 0x8003=50.4 V -> 50.4 V pack arrives -> latches & writes 50.4 V:
    #       stored == wanted == 50.4 V -> ZERO phantom "48.0 V was written" obligation, state_file NOT created!
    sf_a1 = tmp_path / "r24-1a-pack504"
    b_a1 = R24Board(clamp=48.0, trip=20.0)
    m_a1 = pb.Monitor(
        b_a1, pb.PowerSource.BENCH, lambda: b_a1.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_a1, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_a1.now = t
        b_a1.emit(48.0)
        m_a1.poll()
    b_a1.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    b_a1.writes.clear()
    b_a1.now = 10.0
    b_a1.emit(50.4)
    m_a1.poll()
    b_a1.now = 10.05
    b_a1.emit(50.4)
    m_a1.poll()
    assert m_a1.key_cycle_owed is None and not sf_a1.exists()
    assert check_blocked(m_a1).board_block() is not None
    for step in range(1, 25):  # 10.10..11.25 -> pack latch writes 50.4 V (never 48.0 V)
        b_a1.now = round(10.05 + step * 0.05, 3)
        b_a1.emit(50.4)
        m_a1.poll()
    clamp_w_a1 = [v for _, p, v in b_a1.writes if p is pb.Param.DISCHARGE_VOLTAGE]
    assert clamp_w_a1 == [pytest.approx(50.4)]
    assert m_a1.key_cycle_owed is None and not sf_a1.exists()
    assert m_a1.setup_error is not None and "50.4 V" in m_a1.setup_error

    # 1a-ii) BENCH verify sees 0x8003=60.0 V -> 50.4 V pack latches & writes 50.4 V (with pre-write read dropped!):
    #        records 60.0 -> 50.4 ONLY, never mentions 48.0 V or "replacing an unacknowledged 48.0 V write"!
    sf_a3 = tmp_path / "r24-1a-pack600"
    b_a3 = R24Board(clamp=48.0, trip=20.0)
    m_a3 = pb.Monitor(
        b_a3, pb.PowerSource.BENCH, lambda: b_a3.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_a3, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_a3.now = t
        b_a3.emit(48.0)
        m_a3.poll()
    b_a3.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_a3.now = 10.0
    b_a3.emit(50.4)
    m_a3.poll()
    b_a3.drop_next_read.add(pb.Param.DISCHARGE_VOLTAGE)
    b_a3.now = 10.05
    b_a3.emit(50.4)
    m_a3.poll()
    assert m_a3.key_cycle_owed is None and not sf_a3.exists()
    for step in range(1, 25):
        b_a3.now = round(10.05 + step * 0.05, 3)
        b_a3.emit(50.4)
        m_a3.poll()
    assert m_a3.key_cycle_owed is not None
    assert "60.0 V" in m_a3.key_cycle_owed and "50.4 V" in m_a3.key_cycle_owed
    assert "48.0 V" not in m_a3.key_cycle_owed and "replacing" not in m_a3.key_cycle_owed
    data_a3 = json.loads(sf_a3.read_text())
    assert data_a3["clamp"]["stored"] == pytest.approx(60.0)
    assert data_a3["clamp"]["wanted"] == pytest.approx(50.4)

    # 1a-iii) Delayed verify reply 0x8003=50.4 V arriving AFTER sustained pack latch already set _expected_clamp=50.4:
    #         ZERO phantom key_cycle_owed and state_file NOT created!
    sf_sb = tmp_path / "r24-1a-delayed"
    b_sb = R24Board(clamp=48.0, trip=20.0)
    m_sb = pb.Monitor(
        b_sb, pb.PowerSource.BENCH, lambda: b_sb.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_sb, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_sb.now = t
        b_sb.emit(48.0)
        m_sb.poll()
    b_sb.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    b_sb.delay_next_read_until[pb.Param.DISCHARGE_VOLTAGE] = 10.85
    b_sb.now = 10.0
    b_sb.emit(50.2)
    m_sb.poll()
    for step in range(1, 22):  # 10.05..11.05: latches 50.4 at 10.80, delayed verify arrives at 10.85, writes 50.4
        b_sb.now = round(10.0 + step * 0.05, 3)
        b_sb.emit(50.2)
        m_sb.poll()
    assert m_sb.key_cycle_owed is None and not sf_sb.exists()

    # 1a-iv) Pre-existing stale 48.0 V disk record + verify mismatch 50.4 V + pack latch writing 50.4 V ->
    #        reconciles stale record to wanted=50.4 V via _reconcile_stale_record fallback!
    sf_rec = tmp_path / "r24-1a-reconcile"
    pb.record_key_cycle_owed(clamp=(60.0, 48.0, "prior 48.0 V write"), state_file=sf_rec)
    b_rec = R24Board(clamp=48.0, trip=20.0)
    m_rec = pb.Monitor(
        b_rec, pb.PowerSource.BENCH, lambda: b_rec.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_rec, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_rec.now = t
        b_rec.emit(48.0)
        m_rec.poll()
    b_rec.params[pb.Param.DISCHARGE_VOLTAGE] = 50.4
    b_rec.now = 10.0
    b_rec.emit(50.4)
    m_rec.poll()
    b_rec.drop_next_read.add(pb.Param.DISCHARGE_VOLTAGE)  # drop pre-write read so _record_after_write fallback must reconcile!
    for step in range(1, 25):
        b_rec.now = round(10.0 + step * 0.05, 3)
        b_rec.emit(50.4)
        m_rec.poll()
    assert json.loads(sf_rec.read_text())["clamp"]["wanted"] == pytest.approx(50.4)

    # 1b) Periodic verify sees 0x8001=80.0 A, WRITE_PARAM(0x8001, 20.0) raises BusError -> ZERO phantom record,
    #     acknowledge_key_cycle() cannot misdiagnose volatile 0x8001; later successful write with dropped read persists!
    sf_b = tmp_path / "r24-1b-buserr"
    b_b = R24Board(clamp=50.4, trip=20.0)
    m_b = pb.Monitor(
        b_b, pb.PowerSource.PACK, lambda: b_b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_b, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_b.now = t
        b_b.emit(50.0)
        m_b.poll()
    b_b.params[pb.Param.OVERCURRENT] = 80.0
    b_b.fail_writes.add(pb.Param.OVERCURRENT)
    b_b.writes.clear()
    b_b.now = 10.0
    b_b.emit(50.0)
    m_b.poll()
    b_b.now = 10.05
    b_b.emit(50.0)
    m_b.poll()
    assert [p for _, p, _ in b_b.writes if p is pb.Param.OVERCURRENT] == []
    assert m_b.key_cycle_owed is None and not sf_b.exists()
    assert m_b.setup_error is not None and "could not be sent" in m_b.setup_error
    t_ack = [0.0]
    ack_b = pb.acknowledge_key_cycle(
        R24Board(clamp=50.4, trip=80.0), lambda: t_ack[0], lambda dt: t_ack.__setitem__(0, t_ack[0] + dt),
        state_file=sf_b,
    )
    assert ack_b.had_record is False
    # Retry 1 s later succeeds with pre-write READ_PARAM dropped -> cached _verify_stored persists immediately!
    b_b.fail_writes.clear()
    b_b.drop_next_read.add(pb.Param.OVERCURRENT)
    b_b.now = 11.10
    b_b.emit(50.0)
    m_b.poll()
    assert m_b.key_cycle_owed is not None and "80 A" in m_b.key_cycle_owed and "20 A" in m_b.key_cycle_owed
    assert sf_b.exists() and json.loads(sf_b.read_text())["trip"]["stored"] == pytest.approx(80.0)

    # 1c) Periodic verify sees 0x8003=50.4 V / 60.0 V, operator stops monitor during 0.8 s bench confirmation BEFORE
    #     any 48.0 V write -> ZERO phantom obligation on disk, board_block() still blocks, ack never falsely fails!
    for reverted_v in (50.4, 60.0):
        sf_c = tmp_path / f"r24-1c-stop-{reverted_v}"
        b_c = R24Board(clamp=48.0, trip=20.0)
        m_c = pb.Monitor(
            b_c, pb.PowerSource.BENCH, lambda b=b_c: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_c, verify_every=10.0,
        )
        for t in (0.0, 2.5, 5.0, 7.5):
            b_c.now = t
            b_c.emit(48.0)
            m_c.poll()
        b_c.params[pb.Param.DISCHARGE_VOLTAGE] = reverted_v
        b_c.writes.clear()
        b_c.now = 10.0
        b_c.emit(48.0)
        m_c.poll()
        b_c.now = 10.05
        b_c.emit(48.0)
        m_c.poll()
        assert [p for _, p, _ in b_c.writes if p is pb.Param.DISCHARGE_VOLTAGE] == []
        assert m_c.key_cycle_owed is None and not sf_c.exists()
        assert check_blocked(m_c).board_block() is not None
        t_ac = [0.0]
        ack_c = pb.acknowledge_key_cycle(
            R24Board(clamp=reverted_v, trip=20.0),
            lambda clk=t_ac: clk[0],
            lambda dt, clk=t_ac: clk.__setitem__(0, clk[0] + dt),
            state_file=sf_c,
        )
        assert ack_c.had_record is False

    # 1d) Verify 0x8001=80.0 A (and PACK 0x8003=60.0 V) + WRITE_PARAM succeeds + dropped pre-write READ_PARAM ->
    #     blocking key_cycle_owed persisted immediately; clean verify match and > silence clear _verify_stored!
    sf_d = tmp_path / "r24-1d-pack"
    b_d = R24Board(clamp=50.4, trip=20.0)
    m_d = pb.Monitor(
        b_d, pb.PowerSource.PACK, lambda: b_d.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_d, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_d.now = t
        b_d.emit(50.0)
        m_d.poll()
    b_d.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_d.params[pb.Param.OVERCURRENT] = 80.0
    b_d.now = 10.0
    b_d.emit(50.0)
    m_d.poll()
    b_d.drop_next_read.update({pb.Param.DISCHARGE_VOLTAGE, pb.Param.OVERCURRENT})
    b_d.now = 10.05
    b_d.emit(50.0)
    m_d.poll()
    assert m_d.key_cycle_owed is not None and "60.0 V" in m_d.key_cycle_owed and "80 A" in m_d.key_cycle_owed
    d_json = json.loads(sf_d.read_text())
    assert d_json["clamp"]["stored"] == pytest.approx(60.0) and d_json["clamp"]["wanted"] == pytest.approx(50.4)
    assert d_json["trip"]["stored"] == pytest.approx(80.0) and d_json["trip"]["wanted"] == pytest.approx(20.0)
    assert check_blocked(m_d).board_block() is not None
    b_d.now = 11.10  # dropped pre-write reads expire -> key_cycle_owed remains the blocking reason!
    b_d.emit(50.0)
    m_d.poll()
    rob_d = check_blocked(m_d)
    assert rob_d.board_block() == m_d.key_cycle_owed and rob_d.supervisor.mode is Mode.DAMPING

    # Clean verify match clears cached _verify_stored; > silence clears cached _verify_stored
    sf_cl = tmp_path / "r24-1d-clear"
    b_cl = R24Board(clamp=48.0, trip=20.0)
    m_cl = pb.Monitor(
        b_cl, pb.PowerSource.BENCH, lambda: b_cl.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_cl, verify_every=None,
    )
    b_cl.now = 0.0
    b_cl.emit(48.0)
    m_cl.poll()
    m_cl._verify_stored[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    m_cl._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 1.0)
    b_cl.now = 1.05
    b_cl.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 48.0))
    m_cl.poll()
    assert pb.Param.DISCHARGE_VOLTAGE not in m_cl._verify_stored
    m_cl._verify_stored[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_cl.now = 5.0  # > silence=3.0 s clears stale pre-silence _verify_stored
    b_cl.emit(48.0)
    m_cl.poll()
    assert m_cl._verify_stored == {}

    # 1e) OPUS-R23-2: Param.REPORT_INTERVAL (0x8004) in _verify_reads re-sets up without raising or persisting,
    #     and _persist_record() rejects unsupported parameters explicitly without mutating state
    sf_ri = tmp_path / "r24-1e-ri"
    b_ri = R24Board(clamp=48.0, trip=20.0)
    m_ri = pb.Monitor(
        b_ri, pb.PowerSource.BENCH, lambda: b_ri.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_ri, verify_every=None,
    )
    b_ri.now = 0.0
    b_ri.emit(48.0)
    m_ri.poll()
    m_ri._verify_reads[pb.Param.REPORT_INTERVAL] = (1.0, 1.0)
    b_ri.now = 1.05
    b_ri.rx.append(pb.param_reply_frame(pb.Param.REPORT_INTERVAL, 2.0))
    m_ri.poll()
    assert m_ri._setup_owed is True and m_ri._restart_detected is True
    assert pb.Param.REPORT_INTERVAL not in m_ri._verify_stored
    assert m_ri.key_cycle_owed is None and not sf_ri.exists()
    with pytest.raises(ValueError, match="unsupported key-cycle parameter"):
        m_ri._persist_record(pb.Param.REPORT_INTERVAL, (2.0, 1.0, "bad"))
    assert m_ri.key_cycle_owed is None and not sf_ri.exists()

    # 2a) OPUS-R23-1 (c6): baseline auto_report BusError holds _set_up_again off until t0+1.0; 0.8 s of 48.0 V settles
    #     at t0+0.8, then paused 491.7 V bursts begin -> MUST NOT blame VOLTS_ORDER!
    b_c6 = R24Board()
    m_c6 = pb.Monitor(
        b_c6, pb.PowerSource.BENCH, lambda: b_c6.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "r24-c6", verify_every=None,
    )
    b_c6.now = 0.0
    b_c6.emit(48.0)
    m_c6.poll()
    b_c6.fail_next_auto = True  # baseline auto_report BusError at t=4.50 -> holds _set_up_again until t=5.50
    for step in range(17):  # 4.50..5.30: 0.80 s of 48.0 V settles while setup is held off!
        b_c6.now = round(4.50 + step * 0.05, 3)
        b_c6.emit(48.0)
        m_c6.poll()
    assert m_c6._setup_owed is True and m_c6._ever_saw_in_range_volts is True
    t_cur = 5.35
    for _ in range(8):  # 0.35 s bursts with 0.45 s pauses -> hover timeout
        for i in range(8):
            b_c6.now = round(t_cur + i * 0.05, 3)
            b_c6.emit(491.7)
            m_c6.poll()
        t_cur = round(t_cur + 0.35 + 0.45, 3)
    assert [v for _, p, v in b_c6.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_c6.setup_error is not None and "491.7 V" in m_c6.setup_error
    assert "sysid.bench power-raw --channel can4" in m_c6.setup_error and "VOLTS_ORDER" not in m_c6.setup_error
    assert check_blocked(m_c6).board_block() == m_c6.setup_error

    # 2a-ii) OPUS-R23-1 (c7): _set_up_again()'s own auto_report hits BusError at the 0.80 s settle instant (after
    #        48.0 V was written), then paused 491.7 V bursts begin -> MUST NOT blame VOLTS_ORDER!
    b_c7 = R24Board()
    m_c7 = pb.Monitor(
        b_c7, pb.PowerSource.BENCH, lambda: b_c7.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "r24-c7", verify_every=None,
    )
    b_c7.now = 0.0
    b_c7.emit(48.0)
    m_c7.poll()
    for step in range(16):  # 4.50..5.25: baseline succeeds at 4.50, 0.75 s of 48.0 V
        b_c7.now = round(4.50 + step * 0.05, 3)
        b_c7.emit(48.0)
        m_c7.poll()
    b_c7.fail_next_auto = True  # fails _set_up_again()'s auto_report at t=5.30!
    b_c7.now = 5.30
    b_c7.emit(48.0)
    m_c7.poll()
    assert m_c7._setup_owed is True and m_c7._ever_saw_in_range_volts is True
    t_cur = 5.35
    for _ in range(8):
        for i in range(8):
            b_c7.now = round(t_cur + i * 0.05, 3)
            b_c7.emit(491.7)
            m_c7.poll()
        t_cur = round(t_cur + 0.35 + 0.45, 3)
    assert [v for _, p, v in b_c7.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(48.0), pytest.approx(50.4)]
    assert m_c7.setup_error is not None and "491.7 V" in m_c7.setup_error
    assert "sysid.bench power-raw --channel can4" in m_c7.setup_error and "VOLTS_ORDER" not in m_c7.setup_error
    assert check_blocked(m_c7).board_block() == m_c7.setup_error

    # 2b) OPUS-R23-1 (c8): 0.30 s of 48.0 V then continuous 491.7 V (>= 0.80 s sustained OOR at :2011) ->
    #     fails closed to 50.4 V, blames CAN link / telemetry, NEVER blames VOLTS_ORDER!
    b_c8 = R24Board()
    m_c8 = pb.Monitor(
        b_c8, pb.PowerSource.BENCH, lambda: b_c8.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "r24-c8", verify_every=None,
    )
    b_c8.now = 0.0
    b_c8.emit(48.0)
    m_c8.poll()
    for i in range(7):  # 5.00..5.30: 0.30 s of valid 48.0 V proves VOLTS_ORDER
        b_c8.now = round(5.0 + i * 0.05, 3)
        b_c8.emit(48.0)
        m_c8.poll()
    saw_transient_msg = False
    for i in range(20):  # 5.35..6.30: continuous 491.7 V -> sustained OOR latch
        b_c8.now = round(5.35 + i * 0.05, 3)
        b_c8.emit(491.7)
        m_c8.poll()
        if i == 0 and m_c8.setup_error is not None:
            assert "VOLTS_ORDER" not in m_c8.setup_error
            saw_transient_msg = True
    assert saw_transient_msg
    assert [v for _, p, v in b_c8.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_c8.setup_error is not None and "491.7 V" in m_c8.setup_error and "outside 15 to 70 V" in m_c8.setup_error
    assert "continuously read" in m_c8.setup_error
    assert "sysid.bench power-raw --channel can4" in m_c8.setup_error and "VOLTS_ORDER" not in m_c8.setup_error
    assert check_blocked(m_c8).board_block() == m_c8.setup_error

    # 2c) OPUS-R23-1 (c9, c10, same-tick :2032, PACK :2317): first-frame 0.0 V (sustained OOR, paused hover OOR,
    #     same-tick verify+OOR, and PACK) NEVER blames VOLTS_ORDER (and paused 0.0 V never claims "among in-range")!
    # Sustained first-frame 0.0 V (answered=False -> first frame triggers re-setup with ZERO prior in-range frames)
    b_z_sust = R24Board()
    m_z_sust = pb.Monitor(
        b_z_sust, pb.PowerSource.BENCH, lambda: b_z_sust.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
        state_file=tmp_path / "r24-0v-sust", verify_every=None,
    )
    saw_zero_transient = False
    for i in range(20):
        b_z_sust.now = round(i * 0.05, 3)
        b_z_sust.emit(0.0)
        m_z_sust.poll()
        if i == 0:
            assert m_z_sust._source_refused is None and m_z_sust.setup_error is not None
            assert "a telemetry fault" in m_z_sust.setup_error and "VOLTS_ORDER" not in m_z_sust.setup_error
            saw_zero_transient = True
    assert saw_zero_transient
    assert [v for _, p, v in b_z_sust.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_z_sust.setup_error is not None and "0.0 V" in m_z_sust.setup_error
    assert "continuously read" in m_z_sust.setup_error
    assert "sysid.bench power-raw --channel can4" in m_z_sust.setup_error and "VOLTS_ORDER" not in m_z_sust.setup_error
    assert check_blocked(m_z_sust).board_block() == m_z_sust.setup_error

    # Paused first-frame 0.0 V hover timeout (c10): ZERO in-range frames -> neither VOLTS_ORDER nor "among in-range"
    b_z_hov = R24Board()
    m_z_hov = pb.Monitor(
        b_z_hov, pb.PowerSource.BENCH, lambda: b_z_hov.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
        state_file=tmp_path / "r24-0v-hov", verify_every=None,
    )
    t_cur = 0.0
    for _ in range(5):
        for i in range(13):
            b_z_hov.now = round(t_cur + i * 0.05, 3)
            b_z_hov.emit(0.0)
            m_z_hov.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)
    assert [v for _, p, v in b_z_hov.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_z_hov.setup_error is not None and "0.0 V" in m_z_hov.setup_error
    assert "did not report valid in-range telemetry" in m_z_hov.setup_error
    assert "sysid.bench power-raw --channel can4" in m_z_hov.setup_error and "VOLTS_ORDER" not in m_z_hov.setup_error
    assert "among in-range readings" not in m_z_hov.setup_error

    # Same-tick [status(0.0 V at >=0.8 s), verify_mismatch] (hits :2032) AND after prior 48.0 V with 491.7 V (:2032)
    for label, seed_48, oor_v in (("0v-same-tick", False, 0.0), ("491v-after-48v-same-tick", True, 491.7)):
        b_st = R24Board()
        m_st = pb.Monitor(
            b_st, pb.PowerSource.BENCH, lambda b=b_st: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r24-{label}", verify_every=10.0,
        )
        t0 = 0.0
        if seed_48:
            b_st.now = 0.0
            b_st.emit(48.0)
            m_st.poll()
            t0 = 0.2
        for k in range(4):
            b_st.now = round(t0 + k * 0.2, 3)
            b_st.emit(oor_v)
            m_st.poll()
        t_end = round(t0 + 0.8, 3)
        m_st._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, t_end)
        b_st.now = t_end
        b_st.emit(oor_v)
        b_st.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
        m_st.poll()
        assert m_st._source_refused is not None and "continuously read" in m_st._source_refused
        assert "sysid.bench power-raw --channel can4" in m_st._source_refused
        assert "VOLTS_ORDER" not in m_st._source_refused

    # PACK first-frame 0.0 V (hits _set_up_again :2317): fails closed without blaming VOLTS_ORDER
    b_pk0 = R24Board(clamp=50.4, trip=20.0)
    m_pk0 = pb.Monitor(
        b_pk0, pb.PowerSource.PACK, lambda: b_pk0.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
        state_file=tmp_path / "r24-pack-0v", verify_every=None,
    )
    b_pk0.now = 0.0
    b_pk0.emit(0.0)
    m_pk0.poll()
    assert m_pk0.setup_error is not None and "0.0 V" in m_pk0.setup_error
    assert "sysid.bench power-raw --channel can4" in m_pk0.setup_error and "VOLTS_ORDER" not in m_pk0.setup_error

    # 2d) Contrast + M16 reset killers: first-frame 491.7 V, post-silence 491.7 V after prior 48.0 V,
    #     AND post-queried-restart (_queried_replies >= 2) 491.7 V after prior 48.0 V ALL DO blame VOLTS_ORDER!
    b_ff491 = R24Board()
    m_ff491 = pb.Monitor(
        b_ff491, pb.PowerSource.BENCH, lambda: b_ff491.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
        state_file=tmp_path / "r24-ff-491", verify_every=None,
    )
    saw_ff491_transient = False
    for i in range(20):
        b_ff491.now = round(i * 0.05, 3)
        b_ff491.emit(491.7)
        m_ff491.poll()
        if i == 0:
            assert m_ff491._source_refused is None and m_ff491.setup_error is not None
            assert "wrong VOLTS_ORDER" in m_ff491.setup_error
            saw_ff491_transient = True
    assert saw_ff491_transient
    assert m_ff491.setup_error is not None and "VOLTS_ORDER" in m_ff491.setup_error
    assert "sysid.bench power-raw --channel can4" in m_ff491.setup_error

    b_qr = R24Board()
    m_qr = pb.Monitor(
        b_qr, pb.PowerSource.BENCH, lambda: b_qr.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r24-qr-491", verify_every=None,
    )
    b_qr.now = 0.0
    b_qr.emit(48.0)  # proves VOLTS_ORDER initially
    m_qr.poll()
    assert m_qr._ever_saw_in_range_volts is True
    # Auto-report stops; two consecutive queried replies with 491.7 V clear _ever_saw_in_range_volts!
    b_qr.query_v = 491.7
    b_qr.now = 2.30  # > query_after=2.2 -> query #1
    m_qr.poll()
    b_qr.now = 2.35  # receives query #1 reply (491.7 V)
    m_qr.poll()
    assert m_qr._queried_replies == 1
    b_qr.now = 4.65  # > 2.35 + 2.2 -> query #2
    m_qr.poll()
    b_qr.now = 4.70  # receives query #2 reply (491.7 V) -> _queried_replies >= 2 clears _ever_saw_in_range_volts!
    m_qr.poll()
    assert m_qr._setup_owed is True and m_qr._ever_saw_in_range_volts is False
    for i in range(1, 20):  # 4.75..5.65: sustained 491.7 V after queried restart -> blames VOLTS_ORDER!
        b_qr.now = round(4.70 + i * 0.05, 3)
        b_qr.emit(491.7)
        m_qr.poll()
    assert [v for _, p, v in b_qr.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert m_qr.setup_error is not None and "VOLTS_ORDER" in m_qr.setup_error
    assert "sysid.bench power-raw --channel can4" in m_qr.setup_error
    assert check_blocked(m_qr).board_block() == m_qr.setup_error


def test_monitor_r25_power_raw_channel_swap_explains_and_baseline_bus_error(tmp_path) -> None:
    """R25 closures for Round 24 Blind Council findings:
    1. OPUS-R24-1: every standalone `sysid.bench power-*` diagnostic hint in `lowlevel/powerboard.py` specifies
       `--channel can4` (matching `sysid/bench.py` and `config/robot.yaml`) and parses cleanly with `build_parser()`.
    2. NEON-R24-1 + OPUS-R24-2 + NEON-R24-2: `_volts_order_explains()` gates `VOLTS_ORDER` uniformly across
       `discharge_setting()`, `power_on()`, `_oor_refusal()`, `_latch_bench_hover_timeout()`, and transient
       `_confirm_error` (never falsely blaming `VOLTS_ORDER` on 0x0000/0xFFFF/0x0101/0x0505/0x0001/NaN), and
       `_confirm_oor_volts` lets a subsequent swap-explainable `491.7 V` reading supersede an initial 0.0 V / 0xFFFF
       / 0x0001 reading.
    3. OPUS-R24-3: a `BusError` on the BENCH baseline `0x8001` write persists NO phantom trip record (kills R15),
       preserves cached `_verify_stored`, and persists the `80 -> 20` trip record once when the retry succeeds."""
    import re
    import shlex
    from pathlib import Path

    from lowlevel.bus import BusError
    from lowlevel.safety import LIMITS
    from sysid import bench

    # 1) OPUS-R24-1 + CARBON-R25-4: scan every standalone `sysid.bench power-*` command across
    #    lowlevel/powerboard.py, lowlevel/real.py, lowlevel/safety.py, and sysid/bench.py!
    power_raw_hint = pb._power_raw_hint()
    assert power_raw_hint == "sysid.bench power-raw --channel can4"
    assert pb._power_raw_hint("can9") == "sysid.bench power-raw --channel can9"
    parser = bench.build_parser()
    assert parser.parse_args(shlex.split(power_raw_hint)[1:]).channel == "can4"
    repo = Path(pb.__file__).resolve().parents[1]
    pb_src = Path(pb.__file__).read_text()
    assert "`sysid.bench power-raw`" not in pb_src
    standalone_cmds: list[tuple[str, str]] = [("_power_raw_hint()", power_raw_hint)]
    for rel in ("lowlevel/powerboard.py", "lowlevel/real.py", "lowlevel/safety.py", "sysid/bench.py"):
        src_text = (repo / rel).read_text()
        for lineno, line in enumerate(src_text.splitlines(), 1):
            # Whitelist only the KEY_CYCLE_STATE docstring cross-reference
            if line.strip() == '(`sysid.bench power-key-cycled`)."""':
                continue
            found_backticked = False
            for match in re.finditer(r"`(sysid\.bench power-[^`]*)`", line):
                found_backticked = True
                raw_cmd = match.group(1)
                norm_cmd = (
                    raw_cmd.replace("{args.channel}", "can4")
                    .replace("{power_channel}", "can4")
                    .replace("{channel}", "can4")
                )
                assert "--channel can4" in norm_cmd, f"{rel}:{lineno} missing --channel: {raw_cmd!r}"
                standalone_cmds.append((f"{rel}:{lineno}", norm_cmd))
            if not found_backticked:
                for match in re.finditer(
                    r"(?<![`])(sysid\.bench power-[a-z-]+(?:\s+(?:--(?:channel|source|seconds|out|motor-power|imu|port)\s+[^\s,;.)\"'`]+|--(?:no-bridge|wait-cycle|reset-corrupt)))*)",
                    line,
                ):
                    raw_cmd = match.group(1).strip()
                    norm_cmd = (
                        raw_cmd.replace("{args.channel}", "can4")
                        .replace("{power_channel}", "can4")
                        .replace("{channel}", "can4")
                    )
                    assert "--channel can4" in norm_cmd, f"{rel}:{lineno} missing --channel: {raw_cmd!r}"
                    standalone_cmds.append((f"{rel}:{lineno}", norm_cmd))
    assert len(standalone_cmds) >= 35
    for loc, cmd in standalone_cmds:
        argv = shlex.split(cmd)[1:]
        args = parser.parse_args(argv)
        bench.check_args(parser, args)
        assert args.channel == "can4", f"{loc}: {cmd!r} resolved to {args.channel!r}"

    # Verify runtime hints in lowlevel/real.py (choose_body) and sysid/bench.py interpolate channel cleanly
    from lowlevel.real import BodyUnknown, choose_body

    for expected_ch, kwargs in (("can4", {}), ("can5", {"power_channel": "can5"})):
        with pytest.raises(BodyUnknown) as body_exc:
            choose_body({}, None, False, lambda _s: None, **kwargs)
        expected_clear = f"`sysid.bench power-clear --channel {expected_ch}`"
        assert expected_clear in str(body_exc.value)
        parsed_clear = parser.parse_args(shlex.split(expected_clear.strip("`"))[1:])
        bench.check_args(parser, parsed_clear)
        assert parsed_clear.channel == expected_ch
    for summary_msg in (bench.power_summary([]), bench.board_summary([])):
        assert "`sysid.bench power-setup --channel can4 --source bench`" in summary_msg
    bench_src = (repo / "sysid" / "bench.py").read_text()
    ct_block = bench_src[
        bench_src.index('elif args.action == "power-clamp-test":') : bench_src.index(
            'elif args.action == "power-overcurrent-test":'
        )
    ]
    oc_block = bench_src[
        bench_src.index('elif args.action == "power-overcurrent-test":') : bench_src.index(
            'elif args.action == "power-read-clamp":'
        )
    ]
    rc_block = bench_src[
        bench_src.index('elif args.action == "power-read-clamp":') : bench_src.index(
            'elif args.action == "power-key-cycled":'
        )
    ]
    assert "`sysid.bench power-read-clamp --channel {args.channel}`" in ct_block
    assert "`sysid.bench power-setup --channel {args.channel} --source bench`" in ct_block
    assert "`sysid.bench power-key-cycled --channel {args.channel} --wait-cycle`" in ct_block
    assert "`sysid.bench power-status --channel {args.channel}`" in oc_block
    assert "`sysid.bench power-read-clamp --channel {args.channel}`" in oc_block
    assert oc_block.count("`sysid.bench power-setup --channel {args.channel} --source bench`") == 3
    assert "`sysid.bench power-key-cycled --channel {args.channel} --wait-cycle`" in oc_block
    assert "`sysid.bench power-key-cycled --channel {args.channel}`" in oc_block
    assert "`sysid.bench power-raw --channel {args.channel}`" in rc_block

    # 2a) Pure helper `_volts_order_explains()` boundary, symmetry, and uint16 upper-bound (NEON-R25-2) coverage
    for not_explained in (
        0.0, -0.0, 655.35, 2.57, 12.85, 87.38, 0.01, 2.56, 300.0, 560.69, 228.11,
        48.0, 46.26, 15.0, 70.0, -1.0, 655.51, 655.54, 6553.5, float("nan"), float("inf"), float("-inf"),
    ):
        assert pb._volts_order_explains(not_explained) is False, f"unexpected True for {not_explained!r}"
    for explained in (491.7, 12.98, 563.25, 225.55):
        assert pb._volts_order_explains(explained) is True, f"unexpected False for {explained!r}"

    # 2b) discharge_setting() across BENCH & PACK for byte-symmetric, non-swap-explainable, non-finite, and swapped
    for source in (pb.PowerSource.BENCH, pb.PowerSource.PACK):
        for bad_v in (0.0, 655.35, 2.57, 12.85, 87.38, 0.01, 2.56, 655.54, 6553.5, float("nan"), float("inf")):
            fc, refused = pb.discharge_setting(source, bad_v)
            assert fc == pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK])
            assert refused is not None and "VOLTS_ORDER" not in refused
            assert power_raw_hint in refused
        for swapped_v in (491.7, 12.98):
            fc, refused = pb.discharge_setting(source, swapped_v)
            assert fc == pytest.approx(pb.FULL_CHARGE[pb.PowerSource.PACK])
            assert refused is not None and "VOLTS_ORDER" in refused and power_raw_hint in refused

    # 2c) power_on() across non-swap-explainable and swap-explainable OOR values
    class StatusBoard:
        def __init__(self, volts: float) -> None:
            self.volts, self.t, self.rx, self.controls = volts, 0.0, [], []

        def send(self, frame: pb.Frame) -> None:
            kind = (frame.can_id >> 24) & 0x1F
            if kind == pb.Type.QUERY:
                self.rx.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, False, ())))
            elif kind == pb.Type.CONTROL:
                self.controls.append(frame)

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    for bad_v in (0.0, 655.35, 2.57, 12.85, 0.01, 2.56):
        sb = StatusBoard(bad_v)
        with pytest.raises(pb.PackLow) as exc_info:
            pb.power_on(sb, lambda b=sb: b.t, lambda dt, b=sb: setattr(b, "t", b.t + dt), stops_released=lambda: True)
        msg = str(exc_info.value)
        assert "VOLTS_ORDER" not in msg and power_raw_hint in msg and "Motor power stays off" in msg
        assert sb.controls == []
    for swapped_v in (491.7, 12.98):
        sb = StatusBoard(swapped_v)
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
            pb.power_on(sb, lambda b=sb: b.t, lambda dt, b=sb: setattr(b, "t", b.t + dt), stops_released=lambda: True)
        assert sb.controls == []

    # 2d) Monitor post-silence restart on BOTH PACK & BENCH with raw wire bytes:
    #     0x0000 (0.00 V), 0xFFFF (655.35 V), 0x0101 (2.57 V), 0x0505 (12.85 V), 0x0001 (0.01 V), 0x0100 (2.56 V)
    #     NEVER blame VOLTS_ORDER at transient confirm_error, sustained OOR, hover timeout, or PACK re-setup;
    #     control 0xC012 (491.70 V <-> 48.00 V) DOES blame VOLTS_ORDER at every site!
    class R25Board:
        def __init__(self, *, clamp: float = 48.0, trip: float = 20.0) -> None:
            self.now = 0.0
            self.rx: list[pb.Frame] = []
            self.drop_next_read: set[pb.Param] = set()
            self.fail_next_write: set[pb.Param] = set()
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: 1,
            }

        def emit(self, v: float) -> None:
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.2, 30.0, True, ())))

        def emit_raw(self, raw_two_bytes: bytes) -> None:
            data = raw_two_bytes + raw_two_bytes + bytes([30]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | (20 << 8) | pb.HOST_ID, data))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.drop_next_read:
                    self.drop_next_read.remove(p)
                    return
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.fail_next_write:
                    self.fail_next_write.remove(p)
                    raise BusError(f"ENOBUFS once on 0x{int(p):04x}")
                val = (
                    struct.unpack_from("<I", frame.data, 4)[0]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    raw_cases = (
        (b"\x00\x00", False),  # 0.00 V
        (b"\xff\xff", False),  # 655.35 V
        (b"\x01\x01", False),  # 2.57 V
        (b"\x05\x05", False),  # 12.85 V
        (b"\x01\x00", False),  # 0.01 V (<H) <-> 2.56 V (>H)
        (b"\x00\x01", False),  # 2.56 V (<H) <-> 0.01 V (>H)
        (b"\x12\xc0", True),   # 491.70 V (<H) <-> 48.00 V (>H)
    )
    for raw_bytes, expect_volts_order in raw_cases:
        tag = raw_bytes.hex()
        # PACK after > silence restart
        bp = R25Board(clamp=50.4, trip=20.0)
        mp = pb.Monitor(
            bp, pb.PowerSource.PACK, lambda b=bp: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r25-pack-{tag}", verify_every=None,
        )
        bp.now = 0.0
        bp.emit(48.0)
        mp.poll()
        bp.now = 4.0  # > silence clears _ever_saw_in_range_volts
        bp.emit_raw(raw_bytes)
        mp.poll()
        assert mp.setup_error is not None and power_raw_hint in mp.setup_error
        assert ("VOLTS_ORDER" in mp.setup_error) is expect_volts_order
        assert [v for _, p, v in bp.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

        # BENCH after > silence restart: transient confirm_error + sustained >= 0.8 s OOR
        bs = R25Board()
        ms = pb.Monitor(
            bs, pb.PowerSource.BENCH, lambda b=bs: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r25-bench-sust-{tag}", verify_every=None,
        )
        bs.now = 0.0
        bs.emit(48.0)
        ms.poll()
        for i in range(20):
            bs.now = round(4.0 + i * 0.05, 3)
            bs.emit_raw(raw_bytes)
            ms.poll()
            if i == 0:
                assert ms._source_refused is None and ms.setup_error is not None
                if expect_volts_order:
                    assert "wrong VOLTS_ORDER" in ms.setup_error
                else:
                    assert "a telemetry fault" in ms.setup_error and "VOLTS_ORDER" not in ms.setup_error
        assert ms.setup_error is not None and power_raw_hint in ms.setup_error
        assert ("VOLTS_ORDER" in ms.setup_error) is expect_volts_order
        if not expect_volts_order:
            assert "continuously read" in ms.setup_error
        assert [v for _, p, v in bs.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

        # BENCH after > silence restart: paused hover timeout
        bh = R25Board()
        mh = pb.Monitor(
            bh, pb.PowerSource.BENCH, lambda b=bh: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r25-bench-hov-{tag}", verify_every=None,
        )
        bh.now = 0.0
        bh.emit(48.0)
        mh.poll()
        t_cur = 4.0
        for _ in range(5):
            for i in range(13):
                bh.now = round(t_cur + i * 0.05, 3)
                bh.emit_raw(raw_bytes)
                mh.poll()
            t_cur = round(t_cur + 0.60 + 0.45, 3)
        assert mh.setup_error is not None and power_raw_hint in mh.setup_error
        assert ("VOLTS_ORDER" in mh.setup_error) is expect_volts_order
        assert "among in-range readings" not in mh.setup_error
        if not expect_volts_order:
            assert "did not report valid in-range telemetry" in mh.setup_error
        assert [v for _, p, v in bh.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # 2e) NEON-R24-1 Probe 1: initial 0.0 V / 0xFFFF / 0x0001 frame must NOT mask later paused 491.7 V bursts
    for init_label, init_v in (("0v", 0.0), ("ffff", 655.35), ("0001", 0.01)):
        bu = R25Board()
        mu = pb.Monitor(
            bu, pb.PowerSource.BENCH, lambda b=bu: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
            state_file=tmp_path / f"r25-upgrade-{init_label}", verify_every=None,
        )
        bu.now = 0.0
        bu.emit(init_v)
        mu.poll()
        assert mu._source_refused is None and mu._confirm_oor_volts == pytest.approx(init_v)
        assert mu.setup_error is not None and "VOLTS_ORDER" not in mu.setup_error
        t_cur = 0.05
        for _ in range(6):  # paused 0.55 s bursts with 0.45 s pauses -> hover timeout
            for i in range(12):
                bu.now = round(t_cur + i * 0.05, 3)
                bu.emit(491.7)
                mu.poll()
            t_cur = round(t_cur + 0.55 + 0.45, 3)
        assert [v for _, p, v in bu.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
        assert mu.setup_error is not None and "VOLTS_ORDER" in mu.setup_error and "491.7 V" in mu.setup_error
        assert power_raw_hint in mu.setup_error

    # Same-tick [status(0.0 V), verify_mismatch] seeds _confirm_oor_volts=0.0, then paused 491.7 V upgrades it!
    bst_u = R25Board()
    mst_u = pb.Monitor(
        bst_u, pb.PowerSource.BENCH, lambda: bst_u.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r25-upgrade-same-tick", verify_every=10.0,
    )
    mst_u._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 0.0)
    bst_u.now = 0.0
    bst_u.emit(0.0)
    bst_u.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    mst_u.poll()
    assert mst_u._confirm_oor_volts == pytest.approx(0.0) and mst_u._source_refused is None
    t_cur = 0.05
    for _ in range(6):
        for i in range(12):
            bst_u.now = round(t_cur + i * 0.05, 3)
            bst_u.emit(491.7)
            mst_u.poll()
        t_cur = round(t_cur + 0.55 + 0.45, 3)
    assert mst_u.setup_error is not None and "VOLTS_ORDER" in mst_u.setup_error and "491.7 V" in mst_u.setup_error

    # Trailing 0.0 V on the exact 0.80 s sustained-OOR tick after 0.75 s of 491.7 V still diagnoses 491.7 V / VOLTS_ORDER
    btr = R25Board()
    mtr = pb.Monitor(
        btr, pb.PowerSource.BENCH, lambda: btr.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
        state_file=tmp_path / "r25-trailing-0v", verify_every=None,
    )
    for i in range(16):  # 0.00..0.75: 491.7 V
        btr.now = round(i * 0.05, 3)
        btr.emit(491.7)
        mtr.poll()
    btr.now = 0.80
    btr.emit(0.0)
    mtr.poll()
    assert mtr._source_refused is not None and "VOLTS_ORDER" in mtr._source_refused and "491.7 V" in mtr._source_refused

    # 3) OPUS-R24-3 (kills mutant R15): BENCH baseline 0x8001 BusError after cached OC verify mismatch must NOT
    #    persist a trip record before bus.send() succeeds; subsequent baseline retry with dropped read persists once!
    sf_r15 = tmp_path / "r25-r15-baseline-buserr"
    b_r15 = R25Board(clamp=48.0, trip=20.0)
    m_r15 = pb.Monitor(
        b_r15, pb.PowerSource.BENCH, lambda: b_r15.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=sf_r15, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5):
        b_r15.now = t
        b_r15.emit(48.0)
        m_r15.poll()
    # Sub-silence factory reset to 60.0 V / 80.0 A while auto-report continues
    b_r15.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b_r15.params[pb.Param.OVERCURRENT] = 80.0
    b_r15.writes.clear()
    b_r15.now = 10.0  # sends periodic verify reads; board queues 60.0 V and 80.0 A replies
    b_r15.emit(48.0)
    m_r15.poll()
    # Baseline 0x8001 WRITE_PARAM raises BusError once on the next poll
    b_r15.fail_next_write.add(pb.Param.OVERCURRENT)
    b_r15.now = 10.05
    b_r15.emit(48.0)
    m_r15.poll()
    assert [p for _, p, _ in b_r15.writes if p is pb.Param.OVERCURRENT] == []
    assert m_r15.key_cycle_owed is None
    assert not sf_r15.exists() and pb.load_key_cycle_owed(sf_r15) is None
    assert m_r15.setup_error is not None and "could not be sent" in m_r15.setup_error
    assert m_r15._verify_stored[pb.Param.OVERCURRENT] == pytest.approx(80.0)
    # Consuming the pre-write READ_PARAM(0x8001) reply from the aborted baseline write must STILL not persist!
    b_r15.now = 10.10
    b_r15.emit(48.0)
    m_r15.poll()
    assert m_r15.key_cycle_owed is None
    assert not sf_r15.exists() and pb.load_key_cycle_owed(sf_r15) is None
    # Keep awaiting_confirm=True (0.45 s gap resets confirm_low_since) so _send_bench_baseline() itself retries at 11.10;
    # drop the retry's pre-write READ_PARAM(0x8001) so persistence proves cached _verify_stored survived the BusError!
    b_r15.drop_next_read.add(pb.Param.OVERCURRENT)
    b_r15.now = 11.10
    b_r15.emit(48.0)
    m_r15.poll()
    assert [v for _, p, v in b_r15.writes if p is pb.Param.OVERCURRENT] == [pytest.approx(20.0)]
    assert m_r15._baseline_sent is True
    assert m_r15.key_cycle_owed is not None and "80 A" in m_r15.key_cycle_owed and "20 A" in m_r15.key_cycle_owed
    assert m_r15.key_cycle_owed.count("80 A") == 1
    persisted_after_base = json.loads(sf_r15.read_text())
    assert "trip" in persisted_after_base and "clamp" not in persisted_after_base
    assert persisted_after_base["trip"]["stored"] == pytest.approx(80.0)
    assert persisted_after_base["trip"]["wanted"] == pytest.approx(20.0)
    # Finish 0.8 s confirm -> _set_up_again() writes 0x8003=48.0 and persists 60.0 -> 48.0 once without duplicating trip
    b_r15.drop_next_read.add(pb.Param.DISCHARGE_VOLTAGE)
    for step in range(1, 22):  # 11.15..12.20
        b_r15.now = round(11.10 + step * 0.05, 3)
        b_r15.emit(48.0)
        m_r15.poll()
    assert [v for _, p, v in b_r15.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(48.0)]
    persisted_final = json.loads(sf_r15.read_text())
    assert persisted_final["clamp"]["stored"] == pytest.approx(60.0)
    assert persisted_final["clamp"]["wanted"] == pytest.approx(48.0)
    assert persisted_final["trip"]["stored"] == pytest.approx(80.0)
    assert persisted_final["trip"]["wanted"] == pytest.approx(20.0)
    assert m_r15.key_cycle_owed is not None and m_r15.key_cycle_owed.count("80 A") == 1
    assert m_r15.setup_error is None and m_r15.restarts == 1


def test_monitor_r26_fast_swap_buserror_queried_restart_pack_oor_and_mutants(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R26 closures for Round 25 Blind Council findings:
    1. CARBON-R25-1: `_awaiting_bench_confirm(now)` respects `_need_fresh_status` and `now > _contact`, and
       `_set_up_again()`'s `BusError` branch clears `_confirm_low_since`, blocking 48.0 V writes onto a live
       52.0 V `auto_report=False` pack across `<= 0.40 s` fast swaps (both pre-confirm and post-confirm holdoff).
    2. CARBON-R25-2: `_queried_replies >= 2` runs the same restart state reset as `gap > self.silence` (while
       keeping `_verify_reads` intact), preventing 50.4 V writes onto a 48.0 V bench supply, wedged
       `SafeRobot.board_block()`, and phantom `key-cycle-owed` obligations from stale `_verify_stored`.
    3. OPUS-R25-1: on `PowerSource.PACK`, a single transient OOR status frame after silence clears its latched
       `setup_error` (and unblocks `Supervisor.blocked()`) once `>= BENCH_REGEN_WINDOW` (0.8 s) of unbroken
       in-range telemetry arrives, restarts the window on any OOR frame or `> 0.40 s` gap, and keeps BENCH
       pack-refusal latches sticky mid-run.
    4. CARBON-R25-3 (+ M07, M08/M16, M17, M12): `_oor_swap_volts` is scoped strictly to the active `_oor_since`
       window (no pre-gap leak into post-gap 0xFFFF/0.0 V telemetry faults) and populated regardless of
       `_setup_owed` so `:2122` catches unowed 491.7 V + same-tick `[0.0 V, verify_mismatch]`.
    5. NEON-R25-1: in-flight `Param.OVERCURRENT` verify read blocks re-setup under FIFO CAN ordering (both
       delayed-reply and timeout-expiry paths) so an `80 A -> 20 A` `trip` `key_cycle_owed` record is never lost."""
    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND

    class R26Board:
        def __init__(
            self,
            *,
            volts: float = 48.0,
            clamp: float = 48.0,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.on_pack = False
            self.auto = auto_report
            self.down = False
            self.answer_queries = True
            self.fail_next_write: set[pb.Param] = set()
            self.hold_next_read: set[pb.Param] = set()
            self.held_replies: list[pb.Frame] = []
            self.rx: list[pb.Frame] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.pack_48v_writes: list[tuple[float, float, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            if self.down:
                return
            v = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, raw_two_bytes: bytes) -> None:
            if self.down:
                return
            data = raw_two_bytes + raw_two_bytes + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | (40 << 8) | pb.HOST_ID, data))

        def send(self, frame: pb.Frame) -> None:
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.QUERY:
                if not self.down and self.answer_queries:
                    self.emit()
                return
            if self.down:
                return
            if k == pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                reply = pb.param_reply_frame(p, self.params[p])
                if p in self.hold_next_read:
                    self.hold_next_read.remove(p)
                    self.held_replies.append(reply)
                else:
                    self.rx.append(reply)
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.fail_next_write:
                    self.fail_next_write.remove(p)
                    raise BusError(f"ENOBUFS on 0x{int(p):04x}")
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))
                if p is pb.Param.DISCHARGE_VOLTAGE and self.on_pack and abs(float(val) - 48.0) <= 0.05:
                    self.pack_48v_writes.append((round(self.now, 3), self.v, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    sim_stand = SimRobot(body=STAND)

    def safe_block(mon: pb.Monitor) -> str | None:
        sim_stand.board_report = mon.report  # type: ignore[method-assign]
        return SafeRobot(sim_stand, LIMITS).board_block()

    # 1a) CARBON-R25-1 exact reproducer: BusError on 0x8003 at t=4.80 clears _confirm_low_since so a <= 0.40 s
    #     fast swap to a 52.0 V auto_report=False pack at t=5.80 NEVER writes 48.0 V!
    b1a = R26Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    b1a.fail_next_write.add(pb.Param.DISCHARGE_VOLTAGE)
    m1a = pb.Monitor(
        b1a, pb.PowerSource.BENCH, lambda: b1a.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-c1a", verify_every=None,
    )
    b1a.now = 0.0
    b1a.emit()
    m1a.poll()
    for i in range(17):  # 4.00..4.80: 0.80 s clean 48.0 V; _set_up_again hits BusError on 0x8003 at 4.80
        b1a.now = round(4.0 + i * 0.05, 3)
        b1a.emit()
        m1a.poll()
    assert m1a._confirm_low_since is None and m1a._setup_owed is True
    for t in (5.0, 5.2, 5.45):
        b1a.now = t
        b1a.emit()
        m1a.poll()
    b1a.down = True
    b1a.now = 5.60
    m1a.poll()
    b1a.down, b1a.on_pack, b1a.v, b1a.auto = False, True, 52.0, False
    b1a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b1a.now = 5.80
    m1a.poll()
    assert b1a.pack_48v_writes == [], f"CARBON-R25-1: wrote 48.0 V onto 52.0 V pack: {b1a.pack_48v_writes}"
    assert b1a.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b1a.params[pb.Param.REMOTE_CONTROL] == 1
    for i in range(1, 25):  # confirm query + auto-report sees 52.0 V -> latches 50.4 V
        b1a.now = round(5.80 + i * 0.05, 3)
        if b1a.auto:
            b1a.emit()
        m1a.poll()
    assert b1a.pack_48v_writes == []
    assert b1a.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m1a.setup_error is not None and "52.0 V" in m1a.setup_error

    # 1b) CARBON-R25-1 Case B (now > _contact guard): BusError at 4.80, then 0.80 s of 48.0 V at 4.85..5.65
    #     (confirmed while 5.65 - 4.80 < QUERY_EVERY), then 0.15 s fast swap to 52.0 V auto_report=False pack at 5.80
    b1b = R26Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    b1b.fail_next_write.add(pb.Param.DISCHARGE_VOLTAGE)
    m1b = pb.Monitor(
        b1b, pb.PowerSource.BENCH, lambda: b1b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-c1b", verify_every=None,
    )
    b1b.now = 0.0
    b1b.emit()
    m1b.poll()
    for i in range(17):
        b1b.now = round(4.0 + i * 0.05, 3)
        b1b.emit()
        m1b.poll()
    for i in range(1, 18):  # 4.85..5.65: 0.80 s of 48.0 V while still inside 1.0 s QUERY_EVERY holdoff!
        b1b.now = round(4.80 + i * 0.05, 3)
        b1b.emit()
        m1b.poll()
    assert m1b._confirm_low_since is not None and m1b._contact - m1b._confirm_low_since >= pb.BENCH_REGEN_WINDOW - 1e-9
    b1b.down = True
    b1b.now = 5.70
    m1b.poll()
    b1b.down, b1b.on_pack, b1b.v, b1b.auto = False, True, 52.0, False
    b1b.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b1b.now = 5.80  # now > _contact (0.15 s stale) -> MUST NOT write 48.0 V blind!
    m1b.poll()
    assert b1b.pack_48v_writes == [], f"Case B: wrote 48.0 V blind during holdoff swap: {b1b.pack_48v_writes}"
    for i in range(1, 30):
        b1b.now = round(5.80 + i * 0.05, 3)
        if b1b.auto:
            b1b.emit()
        m1b.poll()
    assert b1b.pack_48v_writes == []
    assert b1b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert m1b.setup_error is not None and "52.0 V" in m1b.setup_error

    # 1c) Direct _need_fresh_status guard in _awaiting_bench_confirm()
    b1c = R26Board()
    m1c = pb.Monitor(
        b1c, pb.PowerSource.BENCH, lambda: b1c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-c1c", verify_every=None,
    )
    b1c.now = 0.0
    b1c.emit(48.0)
    m1c.poll()
    m1c._confirm_low_since = -1.0  # _contact - _confirm_low_since = 1.0 >= 0.80
    assert m1c._awaiting_bench_confirm() is False
    m1c._need_fresh_status = True
    assert m1c._awaiting_bench_confirm() is True

    # 2a) CARBON-R25-2 Failure Mode A (BENCH): after pack refusal OR OOR refusal, < 3.0 s queried restart
    #     (_queried_replies >= 2) onto a genuine 48.0 V factory bench board MUST write 48.0 V (NEVER 50.4 V)
    #     and unblock SafeRobot.board_block()!
    with monkeypatch.context() as mp:
        mp.setattr(pb, "CLAMP_NEEDS_KEY_CYCLE", False)
        mp.setattr(pb, "TRIP_NEEDS_KEY_CYCLE", False)
        for mode_label, bad_volts in (("pack_refusal", 52.0), ("oor_refusal", 0.0)):
            b2a = R26Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
            m2a = pb.Monitor(
                b2a, pb.PowerSource.BENCH, lambda b=b2a: b.now, LIMITS.battery_timeout,
                query_after=LIMITS.battery_query_after, overcurrent=20.0,
                state_file=tmp_path / f"r26-c2a-{mode_label}", verify_every=None,
            )
            b2a.now = 0.0
            b2a.emit(48.0)
            m2a.poll()
            # Trigger refusal after silence
            for i in range(18):
                b2a.now = round(4.0 + i * 0.05, 3)
                b2a.emit(bad_volts)
                m2a.poll()
            assert m2a._source_refused is not None and b2a.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
            assert safe_block(m2a) is not None
            # 1.5 s swap (< 3.0 s silence!) to a genuine 48.0 V bench board at factory defaults (auto_report=False)
            b2a.v = 48.0
            b2a.auto = False
            b2a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
            b2a.writes.clear()
            t_start = 4.85
            for step in range(1, 140):  # 4.90..11.85: query #1 (~7.1), query #2 (~9.35 -> _queried_replies >= 2), 0.8 s confirm
                b2a.now = round(t_start + step * 0.05, 3)
                if b2a.auto:
                    b2a.emit(48.0)
                m2a.poll()
            assert [v for _, p, v in b2a.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(48.0)]
            assert b2a.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
            assert b2a.params[pb.Param.OVERCURRENT] == pytest.approx(20.0) and b2a.params[pb.Param.REMOTE_CONTROL] == 1
            assert m2a.setup_error is None and safe_block(m2a) is None

        # 2b) CARBON-R25-2 Failure Mode A (PACK): single-frame 0.0 V refusal + < 3.0 s queried restart onto clean 49.0 V board
        b2p = R26Board(volts=49.0, clamp=50.4, trip=20.0, remote=1, auto_report=True)
        m2p = pb.Monitor(
            b2p, pb.PowerSource.PACK, lambda: b2p.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / "r26-c2p", verify_every=None,
        )
        b2p.now = 0.0
        b2p.emit(49.0)
        m2p.poll()
        b2p.now = 4.0  # > silence, single 0.0 V frame latches _source_refused
        b2p.emit(0.0)
        m2p.poll()
        assert m2p._source_refused is not None and m2p.setup_error is not None
        # Immediate restart to clean 49.0 V board with auto_report=False (no silence > 3.0 s)
        b2p.v, b2p.auto = 49.0, False
        b2p.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
        for t in (6.25, 6.30, 8.55, 8.60):  # query #1 at 6.25/6.30, query #2 at 8.55/8.60 -> _queried_replies >= 2
            b2p.now = t
            m2p.poll()
        assert m2p.restarts == 2 and m2p._source_refused is None and m2p.setup_error is None
        assert safe_block(m2p) is None and b2p.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)

    # 2c) CARBON-R25-2 Failure Mode B: stale _verify_stored cleared on _queried_replies >= 2 (zero phantom obligation!)
    sf2c = tmp_path / "r26-c2c"
    b2c = R26Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m2c = pb.Monitor(
        b2c, pb.PowerSource.BENCH, lambda: b2c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=sf2c, verify_every=10.0,
    )
    for t in (0.0, 2.5, 5.0, 7.5, 9.95):
        b2c.now = t
        b2c.emit(48.0)
        m2c.poll()
    # Periodic verify at t=10.0 sees 60.0 V -> caches _verify_stored[DISCHARGE_VOLTAGE] = 60.0
    b2c.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
    b2c.now = 10.0
    m2c.poll()
    # Disconnect during the swap so the confirm query at t=10.05 sees no reply, then plug in an already-configured
    # 48.0 V / 20.0 A board with auto_report=False before t=12.25 (queried restart < 3.0 s, zero dropped frames!)
    b2c.down = True
    b2c.now = 10.05
    m2c.poll()
    assert m2c._verify_stored.get(pb.Param.DISCHARGE_VOLTAGE) == pytest.approx(60.0)
    b2c.down = False
    b2c.auto = False
    b2c.params = {pb.Param.DISCHARGE_VOLTAGE: 48.0, pb.Param.OVERCURRENT: 20.0, pb.Param.REMOTE_CONTROL: 1}
    b2c.writes.clear()
    for t in (12.25, 12.30, 14.55, 14.60):
        b2c.now = t
        m2c.poll()
    assert m2c._verify_stored == {}
    for i in range(1, 25):
        b2c.now = round(14.60 + i * 0.05, 3)
        if b2c.auto:
            b2c.emit(48.0)
        m2c.poll()
    assert m2c.restarts == 1 and m2c.setup_error is None
    assert m2c.key_cycle_owed is None and not sf2c.exists()

    # 3a) OPUS-R25-1 deterministic P7 on PACK: single OOR frame (0x0000, 0xFFFF, 0x12C0) after silence clears
    #     after >= 0.80 s of unbroken 49.0 V frames, unblocking Supervisor.blocked() with exactly one 50.4 V write!
    sup = Supervisor(LIMITS)
    for raw_bytes in (b"\x00\x00", b"\xff\xff", b"\x12\xc0"):
        tag = raw_bytes.hex()
        bp7 = R26Board(volts=49.0, clamp=50.4, trip=20.0, remote=1, auto_report=True)
        mp7 = pb.Monitor(
            bp7, pb.PowerSource.PACK, lambda b=bp7: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r26-p7-{tag}", verify_every=pb.VERIFY_EVERY,
        )
        for i in range(101):  # 0.0..5.0: clean 49.0 V
            bp7.now = round(i * 0.05, 3)
            bp7.emit(49.0)
            mp7.poll()
        # 3.6 s silence -> factory board 60 V / 80 A / RF=0
        bp7.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
        bp7.writes.clear()
        bp7.now = 8.60
        bp7.emit_raw(raw_bytes)
        mp7.poll()
        assert mp7.setup_error is not None and mp7.restarts == 1
        assert [v for _, p, v in bp7.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
        # Inside 0.80 s window (t=8.65..9.40 -> 0.75 s elapsed): still blocked!
        for i in range(1, 17):
            bp7.now = round(8.60 + i * 0.05, 3)
            bp7.emit(49.0)
            mp7.poll()
            if abs(bp7.now - 9.00) < 1e-6:
                assert mp7.setup_error is not None
                assert sup.blocked(BatteryReading(49.0, bp7.now), setup_error=mp7.setup_error) is not None
        assert mp7.setup_error is not None  # at t=9.40: 9.40 - 8.65 = 0.75 s < 0.80 s
        # At t=9.45: 9.45 - 8.65 = 0.80 s unbroken in-range -> clears cleanly!
        bp7.now = 9.45
        bp7.emit(49.0)
        mp7.poll()
        assert mp7.setup_error is None and mp7._source_refused is None
        assert sup.blocked(BatteryReading(49.0, bp7.now), setup_error=mp7.setup_error) is None
        assert [v for _, p, v in bp7.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # 3b) OPUS-R25-1: OOR glitch, stale empty poll > 0.40 s, OR direct > 0.40 s gap restarts _pack_valid_since!
    for interrupt_kind in ("oor_glitch", "stale_poll_over_040", "direct_gap_over_040"):
        b3b = R26Board(volts=49.0, clamp=50.4, trip=20.0, remote=1, auto_report=True)
        m3b = pb.Monitor(
            b3b, pb.PowerSource.PACK, lambda b=b3b: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=tmp_path / f"r26-p7-int-{interrupt_kind}", verify_every=None,
        )
        b3b.now = 0.0
        b3b.emit(49.0)
        m3b.poll()
        b3b.now = 4.0
        b3b.emit(0.0)
        m3b.poll()
        assert m3b.setup_error is not None
        for i in range(1, 11):  # 4.05..4.50: 0.45 s of 49.0 V
            b3b.now = round(4.0 + i * 0.05, 3)
            b3b.emit(49.0)
            m3b.poll()
        assert m3b.setup_error is not None
        if interrupt_kind == "oor_glitch":
            b3b.now = 4.55
            b3b.emit(0.0)
            m3b.poll()
            resume_t = 4.60
        elif interrupt_kind == "stale_poll_over_040":
            b3b.now = 4.95  # empty poll > 0.40 s stale clears _pack_valid_since
            m3b.poll()
            assert m3b._pack_valid_since is None
            resume_t = 5.00
        else:
            # Direct status arrival across > 0.40 s gap (NO intermediate empty poll!) resets _pack_valid_since to 4.95
            resume_t = 4.95
        for i in range(16):  # 0.75 s (< 0.80 s): MUST still be latched!
            b3b.now = round(resume_t + i * 0.05, 3)
            b3b.emit(49.0)
            m3b.poll()
        assert m3b.setup_error is not None, f"{interrupt_kind}: window failed to restart"
        b3b.now = round(resume_t + 0.80, 3)
        b3b.emit(49.0)
        m3b.poll()
        assert m3b.setup_error is None

    # 3c) BENCH pack-refusal latch MUST STILL stay sticky mid-run even after 5.0 s of 48.0 V!
    b3c = R26Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m3c = pb.Monitor(
        b3c, pb.PowerSource.BENCH, lambda: b3c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-bench-sticky", verify_every=None,
    )
    b3c.now = 0.0
    b3c.emit(48.0)
    m3c.poll()
    for i in range(18):  # 4.0..4.85: sustained 52.0 V latches pack refusal
        b3c.now = round(4.0 + i * 0.05, 3)
        b3c.emit(52.0)
        m3c.poll()
    assert m3c._source_refused is not None
    for i in range(1, 105):  # 5.2 s of 48.0 V must NOT clear BENCH pack refusal
        b3c.now = round(4.85 + i * 0.05, 3)
        b3c.emit(48.0)
        m3c.poll()
    assert m3c._source_refused is not None and m3c.setup_error is not None

    # 4a) CARBON-R25-3: pre-gap 491.7 V MUST NOT leak across a > 0.40 s gap into a continuous 0xFFFF / 0.0 V fault!
    for fault_label, fault_raw, fault_str in (
        ("ffff", b"\xff\xff", "655.4 V"),
        ("0000", b"\x00\x00", "0.0 V"),
    ):
        b4a = R26Board()
        m4a = pb.Monitor(
            b4a, pb.PowerSource.BENCH, lambda b=b4a: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=False,
            state_file=tmp_path / f"r26-c3-gap-{fault_label}", verify_every=None,
        )
        b4a.now = 0.0
        b4a.emit(491.7)
        m4a.poll()
        assert m4a._oor_swap_volts == pytest.approx(491.7)
        # 0.50 s gap (> 0.40 s) clears _oor_since and _oor_swap_volts
        for i in range(17):  # 0.50..1.30: 0.80 s continuous telemetry fault
            b4a.now = round(0.50 + i * 0.05, 3)
            b4a.emit_raw(fault_raw)
            m4a.poll()
            if i < 16:
                assert m4a.setup_error is not None and "a telemetry fault" in m4a.setup_error
                assert "VOLTS_ORDER" not in m4a.setup_error
        assert m4a._source_refused is not None and m4a.setup_error is not None
        assert "VOLTS_ORDER" not in m4a.setup_error
        assert f"continuously read {fault_str}" in m4a.setup_error

    # 4b) CARBON-R25-3 M07 killer (exercises live :2122 path): 0.75 s unowed 491.7 V (_setup_owed=False) +
    #     same-tick [status(0.0 V), verify_mismatch(0x8003=60.0)] at t=0.80 s MUST diagnose 491.7 V / VOLTS_ORDER!
    b4b = R26Board()
    m4b = pb.Monitor(
        b4b, pb.PowerSource.BENCH, lambda: b4b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r26-m07", verify_every=10.0,
    )
    m4b._verify_reads[pb.Param.DISCHARGE_VOLTAGE] = (48.0, 0.0)
    for i in range(16):  # 0.00..0.75: unowed 491.7 V (_setup_owed=False, _ever_saw_in_range_volts=False)
        b4b.now = round(i * 0.05, 3)
        b4b.emit(491.7)
        m4b.poll()
    assert m4b._setup_owed is False and m4b._oor_swap_volts == pytest.approx(491.7)
    b4b.now = 0.80
    b4b.emit(0.0)
    b4b.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    m4b.poll()
    assert m4b._source_refused is not None and "VOLTS_ORDER" in m4b._source_refused and "491.7 V" in m4b._source_refused

    # 4c) CARBON-R25-3 M08 / Opus M16 killer: _ever_saw_in_range_volts=True + 491.7 V then 0.75 s of 0.0 V
    #     MUST report continuously read 0.0 V (NOT 491.7 V and NO VOLTS_ORDER)!
    b4c = R26Board()
    m4c = pb.Monitor(
        b4c, pb.PowerSource.BENCH, lambda: b4c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-m08", verify_every=None,
    )
    b4c.now = 0.0
    b4c.emit(48.0)
    m4c.poll()
    b4c.now = 4.60
    b4c.emit(48.0)  # sets _ever_saw_in_range_volts = True after silence!
    m4c.poll()
    b4c.now = 4.65
    b4c.emit(491.7)
    m4c.poll()
    for i in range(1, 17):  # 4.70..5.45: 0.80 s continuous OOR ending in 0.0 V
        b4c.now = round(4.65 + i * 0.05, 3)
        b4c.emit(0.0)
        m4c.poll()
    assert m4c._source_refused is not None and "VOLTS_ORDER" not in m4c._source_refused
    assert "continuously read 0.0 V" in m4c._source_refused and "491.7 V" not in m4c._source_refused

    # 4d) Opus M17 killer: post-silence 491.7 V (0x12C0) then 0.80 s of 494.26 V (0x12C1 -> swaps to 48.01 V)
    #     MUST quote current reading 494.3 V (not stale 491.7 V)!
    b4d = R26Board()
    m4d = pb.Monitor(
        b4d, pb.PowerSource.BENCH, lambda: b4d.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-m17", verify_every=None,
    )
    b4d.now = 0.0
    b4d.emit(48.0)
    m4d.poll()
    b4d.now = 4.60
    b4d.emit_raw(b"\x12\xc0")  # 491.70 V
    m4d.poll()
    for i in range(1, 17):  # 4.65..5.40: 494.26 V (swaps to 48.01 V)
        b4d.now = round(4.60 + i * 0.05, 3)
        b4d.emit_raw(b"\x12\xc1")
        m4d.poll()
    assert m4d._source_refused is not None and "VOLTS_ORDER" in m4d._source_refused
    assert "494.3 V" in m4d._source_refused and "491.7 V" not in m4d._source_refused

    # 4e) Opus M12 killer (P8): batched [0x0000, 0x12C0, 0x0000] per poll in paused bursts hits hover timeout
    #     and MUST diagnose VOLTS_ORDER / 491.7 V via in-loop _record_confirm_oor!
    b4e = R26Board()
    m4e = pb.Monitor(
        b4e, pb.PowerSource.BENCH, lambda: b4e.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r26-m12", verify_every=None,
    )
    b4e.now = 0.0
    b4e.emit(48.0)
    m4e.poll()
    t_cur = 4.60
    for _ in range(5):
        for i in range(13):  # 0.60 s bursts separated by 0.45 s pauses -> hover timeout
            b4e.now = round(t_cur + i * 0.05, 3)
            b4e.emit_raw(b"\x00\x00")
            b4e.emit_raw(b"\x12\xc0")
            b4e.emit_raw(b"\x00\x00")
            m4e.poll()
        t_cur = round(t_cur + 0.60 + 0.45, 3)
    assert m4e._source_refused is not None and "VOLTS_ORDER" in m4e._source_refused and "491.7 V" in m4e._source_refused

    # 5) NEON-R25-1: Param.OVERCURRENT half of verify_blocks_setup under FIFO CAN ordering (both delayed_reply
    #    and timeout_expiry). Dropping Param.OVERCURRENT from verify_blocks_setup loses the 80 A -> 20 A trip record!
    for mode in ("delayed_reply", "timeout_expiry"):
        sf5 = tmp_path / f"r26-oc-guard-{mode}"
        b5 = R26Board(volts=49.0, clamp=50.4, trip=20.0, remote=1, auto_report=True)
        m5 = pb.Monitor(
            b5, pb.PowerSource.PACK, lambda b=b5: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0,
            state_file=sf5, verify_every=10.0,
        )
        for t in (0.0, 2.5, 5.0, 7.5, 9.5):
            b5.now = t
            b5.emit(49.0)
            m5.poll()
        # At t=10.0: 0x8003 already reverted to 60.0 V, while 0x8001 is still 20.0 A and its verify reply is HELD!
        b5.params[pb.Param.DISCHARGE_VOLTAGE] = 60.0
        b5.hold_next_read.add(pb.Param.OVERCURRENT)
        b5.now = 10.0
        b5.emit(49.0)
        m5.poll()
        assert len(b5.held_replies) == 1 and pb.Param.OVERCURRENT in m5._verify_reads
        # Before t=10.05: sub-silence reversion resets 0x8001 -> 80.0 A on the board!
        b5.params[pb.Param.OVERCURRENT] = 80.0
        b5.writes.clear()
        b5.now = 10.05  # 0x8003 mismatch reply (60.0 V) arrives while 0x8001 verify reply (20.0 A) is still in flight!
        b5.emit(49.0)
        m5.poll()
        assert m5._setup_owed is True and b5.writes == [], f"{mode}: re-setup must wait for in-flight 0x8001 verify read"

        if mode == "delayed_reply":
            # Stale 20.0 A verify reply arrives ahead in FIFO order at t=10.10 -> consumed by _verify_reads,
            # THEN _set_up_again() sends READ_PARAM(0x8001) + WRITE_PARAM(0x8001, 20.0) and reads real 80.0 A!
            b5.now = 10.10
            b5.rx.append(b5.held_replies.pop(0))
            b5.emit(49.0)
            m5.poll()
            b5.now = 10.15
            b5.emit(49.0)
            m5.poll()
        else:
            # Verify reply never arrives -> still blocked at t=10.95, unblocked once expired at t=11.05
            b5.now = 10.95
            b5.emit(49.0)
            m5.poll()
            assert b5.writes == [] and m5.restarts == 0
            b5.now = 11.05
            b5.emit(49.0)
            m5.poll()
            b5.now = 11.10
            b5.emit(49.0)
            m5.poll()

        assert m5.restarts == 1 and b5.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
        assert b5.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
        assert m5.key_cycle_owed is not None and "80 A" in m5.key_cycle_owed and "20 A" in m5.key_cycle_owed
        assert "60.0 V" in m5.key_cycle_owed and "50.4 V" in m5.key_cycle_owed
        persisted = json.loads(sf5.read_text())
        assert sorted(persisted) == ["clamp", "trip"]
        assert persisted["trip"]["stored"] == pytest.approx(80.0)
        assert persisted["trip"]["wanted"] == pytest.approx(20.0)
        assert persisted["clamp"]["stored"] == pytest.approx(60.0)
        assert persisted["clamp"]["wanted"] == pytest.approx(50.4)


def test_monitor_r27_pack_volts_order_latch_cadence_buserror_channel_and_bench_brownout(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R27 CARBON-R26-1, CARBON-R26-2, CARBON-R26-3:
    1. CARBON-R26-1:
       (a) Proven sustained VOLTS_ORDER / OOR refusals on PowerSource.PACK latch per session so 12S big-endian
           byte-swap aliasing bands (including flat 38.58 V = 0x0F12 -> 0x120F = 46.23 V in <H) NEVER clear
           setup_error, NEVER unblock Supervisor.blocked(), NEVER set _ever_saw_in_range_volts, and NEVER reset
           Supervisor.battery_cut (directly via Monitor.poll() and Supervisor.battery_cut_due; full SafeRobot.command()
           end-to-end wiring is pinned in test_monitor_r28_...). Hovering
           alternation between 491.7 V and aliased 46.23 V latches via BENCH_CONFIRM_TIMEOUT (2.4 s). A real
           > silence board restart clears the per-session latch cleanly.
       (b) Valid 0.41..2.0 s 0x8004 report intervals (0.50 s, 1.0 s, 2.0 s) on PowerSource.PACK recover cleanly
           from a single transient 0.0 V startup/post-restart frame via active confirmation query_status().
       (c) BusError on an initial 0.0 V frame on PowerSource.PACK followed by >= 0.80 s of clean 49.0 V clears
           cleanly on retry without re-latching 0.0 V, while BusError on 491.7 V followed by either sustained
           491.7 V or < 0.80 s of aliased 46.23 V keeps VOLTS_ORDER refused!
    2. CARBON-R26-2:
       Custom CAN channel (`can9`) threads cleanly across powerboard.py hint sites, Monitor, SafeRobot.reset(),
       SafeRobot.command() (resistor hot), RealHardware, and sysid.bench CLI subcommands, asserting `--channel can9`
       appears and `can4` NEVER appears!
    3. CARBON-R26-3:
       PowerSource.BENCH sub-silence brownout (0.40..3.0 s) during awaiting_confirm resets _baseline_sent=False
       without firing blind writes while the board is down, and immediately re-writes 20 A / RF=1 / auto_report=True
       when the factory-reset board comes back (both with intermediate empty polls and direct single-step gap)."""
    import struct
    from pathlib import Path

    from lowlevel import real
    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND
    from sysid import bench

    class R27Board:
        def __init__(
            self,
            *,
            volts: float = 49.0,
            clamp: float = 50.4,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
            answer_queries: bool = True,
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.auto = auto_report
            self.answer_queries = answer_queries
            self.down = False
            self.fail_next_send = False
            self.drop_reads: set[pb.Param] = set()
            self.raw_reply_bytes: bytes | None = None
            self.rx: list[pb.Frame] = []
            self.queries: list[float] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.auto_writes: list[tuple[float, bool]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            if self.down:
                return
            v = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, b2: bytes) -> None:
            if self.down:
                return
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            k = (frame.can_id >> 24) & 0x1F
            if k == pb.Type.QUERY:
                self.queries.append(round(self.now, 3))
                if not self.down and self.answer_queries:
                    if self.raw_reply_bytes is not None:
                        self.emit_raw(self.raw_reply_bytes)
                    else:
                        self.emit()
                return
            if self.down:
                return
            if k == pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
                self.auto_writes.append((round(self.now, 3), self.auto))
            elif k == pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p not in self.drop_reads:
                    self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k == pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

        def close(self) -> None:
            pass

    # --- 1a) CARBON-R26-1: Flat 38.58 V = 0x0F12 (46.23 V in <H) & all 6 12S BE-alias bands CANNOT clear
    #         a proven VOLTS_ORDER refusal on PACK, unblock stand/walk, or reset Supervisor.battery_cut! ---
    ba = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    ma = pb.Monitor(
        ba, pb.PowerSource.PACK, lambda: ba.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=False,
        state_file=tmp_path / "r27-c1a", verify_every=None,
    )
    sup = Supervisor(LIMITS)
    assert not sup.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
    assert sup.battery_cut_due(60.0, BatteryReading(40.0, 60.0), voltage_untrusted=False) and sup.battery_cut is not None
    # 10 s of big-endian 48.00 V (0x12C0 -> 491.70 V in <H) proves VOLTS_ORDER wrong and latches _pack_oor_latched
    for i in range(1, 201):
        ba.now = round(60.0 + i * 0.05, 3)
        ba.emit_raw(struct.pack(">H", 4800))
        ma.poll()
    assert ma.setup_error is not None and "VOLTS_ORDER" in ma.setup_error
    assert ma._oor_latched_volts is not None and ma._ever_saw_in_range_volts is False
    # 1.0 s of flat 38.58 V pack (0x0F12 -> 0x120F = 46.23 V in <H) and all 6 12S aliasing bands!
    for band_idx, centivolts in enumerate((3858, 3605, 4110, 4365, 4620, 4880)):
        raw_alias = struct.pack(">H", centivolts)
        decoded_le = struct.unpack("<H", raw_alias)[0] / 100.0
        assert pb.VOLTS_RANGE[0] <= decoded_le <= pb.VOLTS_RANGE[1]
        base_t = 70.0 + band_idx * 1.5
        rep = None
        for i in range(1, 22):  # 1.05 s (> 0.80 s) per aliasing band
            ba.now = round(base_t + i * 0.05, 3)
            ba.emit_raw(raw_alias)
            rep = ma.poll()
        assert rep is not None
        assert ma.setup_error is not None and "VOLTS_ORDER" in ma.setup_error
        assert ma._oor_latched_volts is not None and ma._ever_saw_in_range_volts is False
        bat = BatteryReading(rep.status.battery_voltage, rep.time)
        assert not pb.VOLTS_RANGE[0] <= bat.volts <= pb.VOLTS_RANGE[1]
        sup.battery_cut_due(rep.time, bat, voltage_untrusted=False)
        assert sup.battery_cut is not None, f"aliased {centivolts / 100:.2f} V cleared battery_cut!"
        blocked = sup.blocked(bat, setup_error=ma.report()["setup_error"])
        assert blocked is not None and "VOLTS_ORDER" in blocked

    # Also check Supervisor.battery_cut_due defense-in-depth with typed voltage_untrusted during unlatched windows!
    sup_early = Supervisor(LIMITS)
    assert not sup_early.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
    assert (
        sup_early.battery_cut_due(60.0, BatteryReading(40.0, 60.0), voltage_untrusted=False)
        and sup_early.battery_cut is not None
    )
    assert ma.voltage_untrusted is True and ma.report().get("voltage_untrusted") is True
    assert not sup_early.battery_cut_due(
        60.1, BatteryReading(46.23, 60.1), voltage_untrusted=ma.voltage_untrusted
    )
    assert sup_early.battery_cut is not None

    # Real > silence board restart clears _pack_oor_latched so a fixed board recovers cleanly!
    ba.now = 85.0  # > 3.0 s silence
    ba.emit(49.0)
    rep_fixed = ma.poll()
    assert rep_fixed is not None and rep_fixed.status.battery_voltage == pytest.approx(49.0)
    assert ma._oor_latched_volts is None and ma.setup_error is None

    # Hovering alternation (0.50 s of 491.7 V <-> 0.50 s of aliased 46.23 V) latches via BENCH_CONFIRM_TIMEOUT!
    bh = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    mh = pb.Monitor(
        bh, pb.PowerSource.PACK, lambda: bh.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=False,
        state_file=tmp_path / "r27-c1a-hover", verify_every=None,
    )
    for i in range(1, 70):  # 3.45 s alternating 0.45 s 491.7 V / 0.45 s aliased 46.23 V
        bh.now = round(i * 0.05, 3)
        bh.emit_raw(struct.pack(">H", 4800) if ((i - 1) // 9) % 2 == 0 else struct.pack(">H", 3858))
        mh.poll()
    assert mh._oor_latched_volts is not None and mh.setup_error is not None and "VOLTS_ORDER" in mh.setup_error
    for i in range(1, 25):  # 1.20 s of aliased 46.23 V cannot unlatch it
        bh.now = round(3.50 + i * 0.05, 3)
        bh.emit_raw(struct.pack(">H", 3858))
        mh.poll()
    assert mh._oor_latched_volts is not None and mh.setup_error is not None and "VOLTS_ORDER" in mh.setup_error

    # --- 1b) CARBON-R26-1: Valid 0.41..2.0 s 0x8004 report intervals recover cleanly from a single 0.0 V frame ---
    for interval in (0.50, 1.0, 2.0):
        bi = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True, answer_queries=True)
        mi = pb.Monitor(
            bi, pb.PowerSource.PACK, lambda b=bi: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0,
            state_file=tmp_path / f"r27-c1b-{interval}", verify_every=None,
        )
        bi.now = 0.0
        bi.emit(49.0)
        mi.poll()
        bi.writes.clear()
        bi.queries.clear()
        bi.now = 4.0
        bi.emit_raw(b"\x00\x00")
        mi.poll()
        assert mi.setup_error is not None and "0.0 V" in mi.setup_error
        cleared_at: float | None = None
        next_unsolicited = 4.0 + interval
        for step in range(1, 61):  # 4.05..7.00 (20 Hz poll, unsolicited only every `interval` s)
            bi.now = round(4.0 + step * 0.05, 3)
            if bi.now >= next_unsolicited - 1e-9:
                bi.emit(49.0)
                next_unsolicited = round(next_unsolicited + interval, 3)
            mi.poll()
            if mi.setup_error is None and cleared_at is None:
                cleared_at = bi.now
                break
        assert cleared_at is not None and cleared_at <= 5.30, (interval, cleared_at, mi.setup_error)
        assert len(bi.queries) >= 3, f"expected active confirm queries for 0x8004={interval} s"
        assert [v for _, p, v in bi.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # --- 1c) CARBON-R26-1: BusError on initial 0.0 V frame retry does NOT re-latch 0.0 V after 0.95 s of 49.0 V ---
    bbe = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    mbe = pb.Monitor(
        bbe, pb.PowerSource.PACK, lambda: bbe.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0,
        state_file=tmp_path / "r27-c1c-ok", verify_every=None,
    )
    bbe.now = 0.0
    bbe.emit(49.0)
    mbe.poll()
    bbe.fail_next_send = True
    bbe.now = 4.00
    bbe.emit_raw(b"\x00\x00")
    mbe.poll()
    assert mbe._setup_owed is True and mbe._source_refused is not None and mbe.voltage_untrusted is True
    assert mbe.setup_error is not None and "0.0 V" in mbe.setup_error and "ENOBUFS" in mbe.setup_error
    for i in range(1, 21):  # 4.05..5.00: 0.95 s (> 0.80 s) of clean 49.0 V; retry runs at t=5.00
        bbe.now = round(4.0 + i * 0.05, 3)
        bbe.emit(49.0)
        mbe.poll()
    assert mbe.restarts == 1 and mbe._setup_owed is False
    assert mbe.setup_error is None and mbe._source_refused is None and mbe._oor_latched_volts is None

    # BusError on 491.7 V followed by < 0.80 s of aliased 46.23 V MUST NOT bypass the 0.80 s confirmation window!
    bbe2 = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    mbe2 = pb.Monitor(
        bbe2, pb.PowerSource.PACK, lambda: bbe2.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=False,
        state_file=tmp_path / "r27-c1c-short", verify_every=None,
    )
    bbe2.fail_next_send = True
    bbe2.now = 4.00
    bbe2.emit_raw(struct.pack(">H", 4800))
    mbe2.poll()
    for t in (4.80, 4.85, 4.90, 4.95, 5.00):  # only 0.20 s < 0.80 s of aliased 46.23 V!
        bbe2.now = t
        bbe2.emit_raw(struct.pack(">H", 3858))
        mbe2.poll()
    assert mbe2.restarts == 1 and mbe2.setup_error is not None and "VOLTS_ORDER" in mbe2.setup_error

    # BusError on 491.7 V followed by >= 0.80 s of 491.7 V latches _pack_oor_latched even before retry!
    bbe3 = R27Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    mbe3 = pb.Monitor(
        bbe3, pb.PowerSource.PACK, lambda: bbe3.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=False,
        state_file=tmp_path / "r27-c1c-latch", verify_every=None,
    )
    bbe3.fail_next_send = True
    bbe3.now = 4.00
    bbe3.emit_raw(struct.pack(">H", 4800))
    mbe3.poll()
    for i in range(1, 18):  # 4.05..4.85: 0.85 s continuous 491.7 V during BusError holdoff -> latches!
        bbe3.now = round(4.0 + i * 0.05, 3)
        bbe3.emit_raw(struct.pack(">H", 4800))
        mbe3.poll()
    assert mbe3._oor_latched_volts is not None
    assert mbe3.setup_error is not None and "ENOBUFS" in mbe3.setup_error and "VOLTS_ORDER" in mbe3.setup_error
    for t in (4.90, 4.95, 5.00):
        bbe3.now = t
        bbe3.emit_raw(struct.pack(">H", 3858))
        mbe3.poll()
    assert mbe3.restarts == 1 and mbe3._oor_latched_volts is not None
    assert mbe3.setup_error is not None and "VOLTS_ORDER" in mbe3.setup_error

    # --- 2) CARBON-R26-2: Custom `--channel can9` across powerboard, Monitor, SafeRobot, RealHardware, sysid.bench ---
    ch = "can9"
    ch_texts: list[tuple[str, str]] = []
    for label, text in (
        ("discharge_volts_order", pb.discharge_setting(pb.PowerSource.PACK, 491.7, channel=ch)[1]),
        ("discharge_oor", pb.discharge_setting(pb.PowerSource.PACK, 0.0, channel=ch)[1]),
        ("key_cycle_owed", pb.key_cycle_owed(60.0, 50.4, channel=ch)),
        ("trip_cycle_owed", pb.trip_cycle_owed(80.0, 20.0, channel=ch)),
        ("readback_lost", pb._readback_lost_message((pb.Param.DISCHARGE_VOLTAGE,), "before test write", channel=ch)),
        ("power_summary", bench.power_summary([], channel=ch)),
        ("board_summary", bench.board_summary([], channel=ch)),
    ):
        assert text is not None
        ch_texts.append((label, text))

    # Corrupt + symlink state refusals
    corrupt_sf = tmp_path / "corrupt-can9"
    corrupt_sf.write_text("{not-json")
    corrupt_err = pb.load_key_cycle_owed(corrupt_sf, channel=ch)
    assert corrupt_err is not None
    ch_texts.append(("corrupt_state", corrupt_err))
    sym_sf = tmp_path / "sym-can9"
    sym_sf.symlink_to(tmp_path / "missing-can9")
    sym_err = pb.load_key_cycle_owed(sym_sf, channel=ch)
    assert sym_err is not None
    ch_texts.append(("symlink_state", sym_err))

    # power_on / witness_power_cycle / stage_corrupt_key_cycle_recovery / acknowledge_key_cycle
    b_ch = R27Board(volts=0.0, clamp=60.0, trip=80.0, remote=0, auto_report=True)
    with pytest.raises(pb.PackLow) as exc_po:
        pb.power_on(b_ch, lambda: b_ch.now, lambda s: setattr(b_ch, "now", b_ch.now + s), stops_released=lambda: True, channel=ch)
    ch_texts.append(("power_on_oor", str(exc_po.value)))

    b_wit = R27Board(volts=48.0)
    with pytest.raises(pb.PowerSetupRefused) as exc_wit:
        pb.witness_power_cycle(
            b_wit, lambda: b_wit.now, lambda s: setattr(b_wit, "now", b_wit.now + s), min_silence=5.0, timeout=0.05, channel=ch
        )
    ch_texts.append(("witness_timeout", str(exc_wit.value)))

    b_ack = R27Board(volts=48.0, clamp=50.4, trip=80.0)
    b_ack.drop_reads.add(pb.Param.DISCHARGE_VOLTAGE)
    with pytest.raises(pb.PowerSetupRefused) as exc_ack_miss:
        pb.acknowledge_key_cycle(
            b_ack, lambda: b_ack.now, lambda s: setattr(b_ack, "now", b_ack.now + s), state_file=tmp_path / "none-can9", channel=ch
        )
    ch_texts.append(("ack_missing_read", str(exc_ack_miss.value)))

    b_ack.drop_reads.clear()
    stage_sf = tmp_path / "stage-can9"
    stage_sf.write_text("corrupt!")
    pb.stage_corrupt_key_cycle_recovery(
        b_ack, lambda: b_ack.now, lambda s: setattr(b_ack, "now", b_ack.now + s), state_file=stage_sf, channel=ch
    )
    staged_loaded = pb.load_key_cycle_owed(stage_sf, channel=ch)
    assert staged_loaded is not None
    ch_texts.append(("staged_reason", staged_loaded))
    with pytest.raises(pb.PowerSetupRefused) as exc_not_corrupt:
        pb.acknowledge_key_cycle(
            b_ack,
            lambda: b_ack.now,
            lambda s: setattr(b_ack, "now", b_ack.now + s),
            state_file=stage_sf,
            reset_corrupt=True,
            channel=ch,
        )
    ch_texts.append(("ack_not_corrupt", str(exc_not_corrupt.value)))

    # Volatile 80 A trip refusal hint + same-boot refusal
    vol_sf = tmp_path / "vol-can9"
    pb.record_key_cycle_owed(trip=(80.0, 20.0, pb.trip_cycle_owed(80.0, 20.0, channel=ch) or ""), state_file=vol_sf, channel=ch)
    with pytest.raises(pb.PowerSetupRefused) as exc_vol:
        pb.acknowledge_key_cycle(
            b_ack, lambda: b_ack.now, lambda s: setattr(b_ack, "now", b_ack.now + s), state_file=vol_sf, channel=ch
        )
    ch_texts.append(("ack_volatile_80a", str(exc_vol.value)))

    # Monitor with channel="can9": OOR setup_error, key_cycle_owed, readback_lost
    b_mon = R27Board(volts=49.0, clamp=60.0, trip=80.0)
    b_mon.drop_reads.add(pb.Param.OVERCURRENT)
    m_ch = pb.Monitor(
        b_mon, pb.PowerSource.PACK, lambda: b_mon.now, LIMITS.battery_timeout,
        overcurrent=20.0, answered=False, state_file=tmp_path / "mon-can9", verify_every=None, channel=ch,
    )
    b_mon.now = 0.0
    b_mon.emit_raw(struct.pack(">H", 4800))
    m_ch.poll()
    b_mon.now = 0.05
    m_ch.poll()
    b_mon.now = 1.2
    m_ch.poll()
    assert m_ch.setup_error is not None and m_ch.key_cycle_owed is not None and m_ch.readback_lost is not None
    ch_texts.extend([
        ("monitor_setup_error", m_ch.setup_error),
        ("monitor_key_cycle_owed", m_ch.key_cycle_owed),
        ("monitor_readback_lost", m_ch.readback_lost),
    ])

    # SafeRobot.reset() and SafeRobot.command() with power_channel="can9"
    sim_ch = SimRobot(body=STAND)
    sim_ch.power_channel = ch  # type: ignore[attr-defined]
    safe_ch = SafeRobot(sim_ch, LIMITS)
    monkeypatch.setattr(sim_ch, "motor_power", lambda: MotorPowerReading(False, sim_ch.now()))
    reset_off = safe_ch.reset()
    assert reset_off is not None
    ch_texts.append(("safe_reset_power_off", reset_off))
    monkeypatch.setattr(sim_ch, "resistor_hot", lambda: True)
    reset_hot = safe_ch.reset()
    assert reset_hot is not None
    ch_texts.append(("safe_reset_resistor_hot", reset_hot))
    safe_ch.command(None)
    ch_texts.append(("safe_cmd_resistor_hot", safe_ch.supervisor.reason))

    # RealHardware with RealConfig(power_channel="can9")
    opened_channels: list[str] = []

    class DummyBus:
        def send(self, f):
            pass

        def receive(self):
            return []

        def close(self):
            pass

    class DummyImu:
        def take(self):
            return None

        def report(self):
            return {}

        def estop(self):
            return False

        def alive(self):
            return True

        def resistor_hot(self):
            return False

        def close(self):
            pass

    class DummyServos:
        faults: dict[str, str] = {}
        errors: dict[str, str] = {}

        def set_angle(self, name, angle):
            pass

        def angles(self):
            return {}

        def close(self):
            pass

    power_bus_rh = R27Board(volts=49.0, clamp=60.0, trip=80.0, remote=1)
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "rh-can9-state")
    monkeypatch.setattr(real, "claim_actuators", lambda: object())
    monkeypatch.setattr(real, "release_actuators", lambda lock: None)
    monkeypatch.setattr(
        real,
        "SocketCanBus",
        lambda c: (opened_channels.append(c), power_bus_rh if c == ch else DummyBus())[1],
    )
    monkeypatch.setattr(real, "SerialReader", lambda port, clock: DummyImu())
    monkeypatch.setattr(real, "ServoBus", lambda port, mounts: DummyServos())
    hw = real.RealHardware(real.RealConfig(power_channel=ch, power_source=pb.PowerSource.PACK, lower="stand"))
    try:
        assert ch in opened_channels and "can4" not in opened_channels
        assert hw.power_channel == ch and hw._board.channel == ch
        hw_owed = hw.board_report()["key_cycle_owed"]
        assert hw_owed is not None
        ch_texts.append(("real_hw_key_cycle_owed", hw_owed))
        monkeypatch.setattr(hw, "motor_power", lambda: MotorPowerReading(False, hw.now()))
        monkeypatch.setattr(hw, "battery", lambda: BatteryReading(49.0, hw.now()))
        monkeypatch.setattr(hw, "board_report", lambda: {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None})
        hw_reset = SafeRobot(hw, LIMITS).reset()
        assert hw_reset is not None
        ch_texts.append(("real_hw_safe_reset", hw_reset))
    finally:
        hw.close()

    # sysid.bench.main() with --channel can9 (including Carbon's exact power-clamp-test readback_lost repro!)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    bench_clk = [0.0]

    def adv_mono() -> float:
        bench_clk[0] += 0.25
        return bench_clk[0]

    monkeypatch.setattr(bench.time, "monotonic", adv_mono)

    # power-clamp-test with dropped 0x8003 readback
    b_cli = R27Board(volts=48.0, clamp=60.0, trip=80.0)
    b_cli.drop_reads.add(pb.Param.DISCHARGE_VOLTAGE)
    monkeypatch.setattr(bench, "SocketCanBus", lambda c: b_cli)
    monkeypatch.setattr(pb, "KEY_CYCLE_STATE", tmp_path / "cli-can9-state")
    monkeypatch.setattr("sys.argv", ["bench", "power-clamp-test", "--channel", ch])
    bench.main()
    ch_texts.append(("bench_power_clamp_test", capsys.readouterr().out))

    # power-log and power-raw with empty board (power_summary & board_summary)
    b_empty = R27Board(volts=48.0, answer_queries=False)
    monkeypatch.setattr(bench, "SocketCanBus", lambda c: b_empty)
    for action in ("power-log", "power-raw"):
        monkeypatch.setattr("sys.argv", ["bench", action, "--channel", ch, "--seconds", "0.1"])
        bench.main()
        ch_texts.append((f"bench_{action}", capsys.readouterr().out))

    # power-clear on 0.0 V -> PackLow with --channel can9
    b_zero = R27Board(volts=0.0)
    monkeypatch.setattr(bench, "SocketCanBus", lambda c: b_zero)
    monkeypatch.setattr(bench, "stop_check", lambda imu, nb: (lambda: True, lambda: None))
    monkeypatch.setattr("sys.argv", ["bench", "power-clear", "--channel", ch, "--no-bridge"])
    with pytest.raises(SystemExit) as exc_clear:
        bench.main()
    ch_texts.append(("bench_power_clear_oor", str(exc_clear.value)))

    for label, text in ch_texts:
        assert f"--channel {ch}" in text, f"{label}: expected '--channel {ch}' in {text!r}"
        assert "can4" not in text, f"{label}: leaked hardcoded 'can4' in {text!r}"

    # --- 3) CARBON-R26-3: PowerSource.BENCH 0.40..3.0 s sub-silence brownout during awaiting_confirm ---
    # (3a) Brownout with intermediate empty polls (1.45 s down, factory reset to 60 V / 80 A / RF=0 / auto=False),
    #      returning into a 49.1/48.9 V hover window: baseline MUST NOT fire while down (no phantom readback_lost)
    #      and MUST re-write 20 A / RF=1 / auto_report=True immediately when the board returns!
    b3a = R27Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True, answer_queries=True)
    m3a = pb.Monitor(
        b3a, pb.PowerSource.BENCH, lambda: b3a.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r27-c3a", verify_every=None,
    )
    b3a.now = 0.0
    b3a.emit(48.0)
    m3a.poll()
    # > 3.0 s silence -> enters awaiting_confirm and sends baseline #1 at t=4.00
    b3a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b3a.auto = False
    b3a.now = 4.00
    b3a.emit(48.0)
    m3a.poll()
    assert m3a._baseline_sent is True
    assert b3a.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert b3a.params[pb.Param.REMOTE_CONTROL] == 1 and b3a.auto is True
    # Consume baseline #1 pre-write readback at t=4.05, then board browns out and factory-resets!
    b3a.now = 4.05
    b3a.emit(48.0)
    m3a.poll()
    b3a.down = True
    b3a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b3a.auto = False
    b3a.writes.clear()
    b3a.auto_writes.clear()
    # Poll while board is down across t=4.10..5.40 (1.35 s < 3.0 s silence): _baseline_sent resets at > 0.40 s,
    # and ZERO blind baseline writes fire while down!
    for i in range(1, 28):
        b3a.now = round(4.05 + i * 0.05, 3)
        m3a.poll()
    assert m3a._baseline_sent is False and b3a.writes == [] and m3a.readback_lost is None
    # Board comes back at t=5.45 with auto_report=False and factory 60 V / 80 A / RF=0, hovering at 49.1/48.9 V!
    b3a.down = False
    b3a.v = 48.9
    for i in range(1, 30):  # 5.45..6.90: query wakes board -> baseline re-writes 20 A / RF=1 / auto=True immediately!
        b3a.now = round(5.40 + i * 0.05, 3)
        b3a.v = 49.1 if i % 6 == 0 else 48.9
        if b3a.auto:
            b3a.emit()
        m3a.poll()
        if b3a.now == 6.50:
            assert b3a.params[pb.Param.OVERCURRENT] == pytest.approx(20.0), "80 A factory trip left active in hover!"
            assert b3a.params[pb.Param.REMOTE_CONTROL] == 1, "RF remote left enabled in hover!"
            assert b3a.auto is True, "auto_report left off in hover!"
    assert m3a.readback_lost is None
    assert [v for _, p, v in b3a.writes if p is pb.Param.OVERCURRENT] == [pytest.approx(20.0)]
    assert [v for _, p, v in b3a.writes if p is pb.Param.REMOTE_CONTROL] == [pytest.approx(1.0)]
    assert (True in [on for _, on in b3a.auto_writes])

    # (3b) Direct single-step 0.55 s sub-silence brownout (NO intermediate empty poll!) during awaiting_confirm
    #      must reset _baseline_sent=False on gap > 0.40 s and re-write 20 A / RF=1 / auto=True BEFORE 0x8003 confirms!
    b3b = R27Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True, answer_queries=True)
    m3b = pb.Monitor(
        b3b, pb.PowerSource.BENCH, lambda: b3b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0,
        state_file=tmp_path / "r27-c3b", verify_every=None,
    )
    b3b.now = 0.0
    b3b.emit(48.0)
    m3b.poll()
    b3b.now = 4.00
    b3b.emit(48.0)
    m3b.poll()
    assert m3b._baseline_sent is True
    # Board browns out directly across a 0.55 s gap (4.00 -> 4.55) to factory 60 V / 80 A / RF=0 / auto=False!
    b3b.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b3b.auto = False
    b3b.writes.clear()
    b3b.auto_writes.clear()
    b3b.now = 4.55
    b3b.emit(48.0)
    m3b.poll()
    assert m3b._baseline_sent is False  # cleared on direct gap > 0.40 s!
    baseline_rewritten_before_clamp = False
    for i in range(1, 20):  # 4.60..5.55
        b3b.now = round(4.55 + i * 0.05, 3)
        if b3b.auto:
            b3b.emit(48.0)
        m3b.poll()
        if (
            b3b.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
            and b3b.params[pb.Param.REMOTE_CONTROL] == 1
            and b3b.auto is True
            and b3b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(60.0)
        ):
            baseline_rewritten_before_clamp = True
    assert baseline_rewritten_before_clamp, "baseline (20 A / RF=1 / auto=True) must re-write before 0x8003 confirms"
    assert m3b.setup_error is None and b3b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)
    assert m3b.key_cycle_owed is not None and "80 A" in m3b.key_cycle_owed and "60.0 V" in m3b.key_cycle_owed
    assert Path(tmp_path / "r27-c3b").exists()


def test_monitor_r28_live_oor_scoped_latch_blind_write_saferobot_and_daemon_channel(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R28 NEON-R27-1..6, CARBON-R27-1..3, OPUS-R27-1..3:
    1. Live + startup/restart VOLTS_ORDER BE-alias latches run uniformly whether _setup_owed is True or False on
       BOTH PACK and BENCH, never letting BE-alias bands poison _ever_saw_in_range_volts, clear Supervisor.battery_cut,
       unblock stand/walk, or keep the 48.0 V bench clamp active (kills M_bench_oor_latched_volts).
    2. Permanent session OOR latching is gated strictly on _volts_order_explains(v): >= 0.8 s 0xFFFF / 0x0000 / 0x0101
       glitches after board restart recover automatically on PACK once normal voltage returns (never wedging stand or
       blinding Supervisor.battery_cut), and never mask Monitor.latest on BENCH.
    3. BENCH awaiting_confirm BE-alias immunity (Probe 7 via SafeRobot.command()) and immediate hover-timeout tick
       masking on BOTH PACK and BENCH (including Carbon fuzzer seed 3777 with 49.5 V trigger frame).
    4. Zero blind writes into silent/dead boards: BENCH _need_fresh_status stops firing 1 Hz blind baselines while down
       (Probe 2, no phantom readback_lost) and PACK refuses blind _set_up_again() during < silence brownouts (Probe 8,
       never leaving factory 80 A / 60 V active with _setup_owed=False).
    5. Typed voltage_untrusted signal wired end-to-end through SafeRobot.command() -> Supervisor.battery_cut_due()
       (Opus p5 sequence killing M26/M12) plus M16 error-preservation killer.
    6. daemon.main() threads configured power_channel into load_key_cycle_owed(channel=...) on startup failures
       (never leaking --channel can4 on can9 robots), and dead private default-channel globals are removed."""
    import struct
    from dataclasses import replace

    from lowlevel import daemon as daemon_mod
    from lowlevel import real
    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND

    class R28Board:
        def __init__(
            self,
            *,
            volts: float = 48.0,
            clamp: float = 48.0,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
            answer_queries: bool = True,
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.auto = auto_report
            self.answer_queries = answer_queries
            self.down = False
            self.fail_next_send = False
            self.rx: list[pb.Frame] = []
            self.sent_types: list[tuple[float, pb.Type]] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            if self.down:
                return
            v = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, b2: bytes) -> None:
            if self.down:
                return
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            k = pb.Type((frame.can_id >> 24) & 0x1F)
            self.sent_types.append((round(self.now, 3), k))
            if k is pb.Type.QUERY:
                if not self.down and self.answer_queries:
                    self.emit()
                return
            if self.down:
                return
            if k is pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
            elif k is pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k is pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def make_safe_with_monitor(mon: pb.Monitor, board: R28Board) -> SafeRobot:
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: board.now)
        monkeypatch.setattr(
            sim,
            "battery",
            lambda: None
            if (rep := mon.poll()) is None
            else BatteryReading(rep.status.battery_voltage, rep.time),
        )
        monkeypatch.setattr(
            sim,
            "motor_power",
            lambda: None
            if (rep := mon.poll()) is None
            else MotorPowerReading(rep.status.motor_power_on, rep.time),
        )
        monkeypatch.setattr(sim, "board_report", mon.report)
        return SafeRobot(sim, LIMITS)

    # --- 1a) Live PACK cold-start in BE alias band (46.25 V BE -> 43.70 V LE & 48.82 V BE -> 46.27 V LE):
    #         _setup_owed=False, >= 0.80 s swap-explainable OOR latches permanently and blocks all 6 12S BE bands! ---
    for start_cv, oor_cv in ((4625, 4600), (4882, 4800)):
        b1a = R28Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
        m1a = pb.Monitor(
            b1a, pb.PowerSource.PACK, lambda b=b1a: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
            state_file=tmp_path / f"r28-1a-{start_cv}", verify_every=None,
        )
        b1a.now = 0.0
        b1a.emit_raw(struct.pack(">H", start_cv))
        r0 = m1a.poll()
        assert r0 is not None and pb.VOLTS_RANGE[0] <= r0.status.battery_voltage <= pb.VOLTS_RANGE[1]
        assert m1a._setup_owed is False and m1a._ever_saw_in_range_volts is False
        sup1a = Supervisor(LIMITS)
        assert not sup1a.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
        assert (
            sup1a.battery_cut_due(60.0, BatteryReading(40.0, 60.0), voltage_untrusted=False)
            and sup1a.battery_cut is not None
        )
        for i in range(1, 20):  # 0.95 s continuous swap-explainable OOR while _setup_owed=False
            b1a.now = round(60.0 + i * 0.05, 3)
            b1a.emit_raw(struct.pack(">H", oor_cv))
            m1a.poll()
        assert m1a._oor_latched_volts is not None
        assert m1a.setup_error is not None and "VOLTS_ORDER" in m1a.setup_error
        assert m1a.voltage_untrusted is True and m1a.report().get("telemetry_latched") is True
        for band_idx, alias_cv in enumerate((3602, 3858, 4110, 4365, 4625, 4882)):
            base_t = 62.0 + band_idx * 1.2
            rep_a = None
            for i in range(1, 20):
                b1a.now = round(base_t + i * 0.05, 3)
                b1a.emit_raw(struct.pack(">H", alias_cv))
                rep_a = m1a.poll()
            assert rep_a is not None and rep_a.voltage_untrusted is True
            assert not pb.VOLTS_RANGE[0] <= rep_a.status.battery_voltage <= pb.VOLTS_RANGE[1]
            assert m1a._ever_saw_in_range_volts is False and m1a._oor_latched_volts is not None
            sup1a.battery_cut_due(
                rep_a.time,
                BatteryReading(rep_a.status.battery_voltage, rep_a.time),
                voltage_untrusted=bool(m1a.report().get("voltage_untrusted", False)),
            )
            assert sup1a.battery_cut is not None
            assert sup1a.blocked(
                BatteryReading(rep_a.status.battery_voltage, rep_a.time),
                setup_error=m1a.report()["setup_error"],
            ) is not None

    # --- 1b) Live BENCH cold-start in BE alias band (48.80 V BE -> 41.15 V LE, answered=True, 48.0 V active):
    #         >= 0.80 s of 50.40 V BE (450.75 V OOR) writes 50.4 V, blames VOLTS_ORDER, and masks 38.58 V BE
    #         (KILLS M_bench_oor_latched_volts at powerboard.py:2022-2023)! ---
    b1b = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m1b = pb.Monitor(
        b1b, pb.PowerSource.BENCH, lambda: b1b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-1b", verify_every=None,
    )
    b1b.now = 0.0
    b1b.emit_raw(struct.pack(">H", 4880))  # 48.80 V BE -> 41.15 V LE (alias!)
    m1b.poll()
    assert m1b._setup_owed is False and m1b._ever_saw_in_range_volts is False
    for i in range(1, 20):  # 0.95 s continuous 50.40 V BE (450.75 V OOR)
        b1b.now = round(i * 0.05, 3)
        b1b.emit_raw(struct.pack(">H", 5040))
        m1b.poll()
    assert m1b._source_refused is not None and "VOLTS_ORDER" in m1b._source_refused
    assert m1b._oor_latched_volts == pytest.approx(450.75)
    assert [v for _, p, v in b1b.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    assert b1b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    # Subsequent 38.58 V BE (46.23 V LE) MUST stay masked at 450.75 V (kills M_bench_oor_latched_volts!)
    b1b.now = 1.05
    b1b.emit_raw(struct.pack(">H", 3858))
    rep_1b = m1b.poll()
    assert rep_1b is not None and rep_1b.status.battery_voltage == pytest.approx(450.75)
    assert rep_1b.voltage_untrusted is True and m1b.report().get("telemetry_latched") is True

    # --- 1c) BENCH post-restart 1 aliased frame (48.80 V BE -> 41.15 V LE) + 1.25 s of 491.7 V -> VOLTS_ORDER! ---
    b1c = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m1c = pb.Monitor(
        b1c, pb.PowerSource.BENCH, lambda: b1c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-1c", verify_every=None,
    )
    b1c.now = 0.0
    b1c.emit(48.0)
    m1c.poll()
    b1c.now = 4.0  # > silence restart
    b1c.emit_raw(struct.pack(">H", 4880))  # 1 aliased frame: MUST NOT poison _ever_saw_in_range_volts!
    m1c.poll()
    assert m1c._ever_saw_in_range_volts is False
    for i in range(1, 26):  # 1.25 s of 491.7 V
        b1c.now = round(4.0 + i * 0.05, 3)
        b1c.emit_raw(struct.pack(">H", 4800))
        m1c.poll()
    assert m1c.setup_error is not None and "VOLTS_ORDER" in m1c.setup_error
    assert [v for _, p, v in b1c.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # --- 1d) Live hovering 491.7 V <-> 38.58 V BE (46.23 V LE) with _setup_owed=False on BOTH PACK & BENCH ---
    for src in (pb.PowerSource.PACK, pb.PowerSource.BENCH):
        b1d = R28Board(volts=48.0, clamp=pb.FULL_CHARGE[src], trip=20.0, remote=1, auto_report=True)
        m1d = pb.Monitor(
            b1d, src, lambda b=b1d: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
            state_file=tmp_path / f"r28-1d-{src.value}", verify_every=None,
        )
        b1d.now = 0.0
        b1d.emit_raw(struct.pack(">H", 4880))  # alias cold-start
        m1d.poll()
        latch_rep = None
        for i in range(1, 60):  # 0.05..2.95 s alternating 0.40 s 491.7 V / 0.40 s aliased 46.23 V
            b1d.now = round(i * 0.05, 3)
            was_latched = m1d._oor_latched_volts is not None
            b1d.emit_raw(struct.pack(">H", 4800) if ((i - 1) // 8) % 2 == 0 else struct.pack(">H", 3858))
            rep = m1d.poll()
            assert m1d.setup_error is not None and m1d.voltage_untrusted is True
            if not was_latched and m1d._oor_latched_volts is not None:
                latch_rep = rep
                # On the EXACT hover-timeout latch tick, Monitor.latest MUST already be masked OOR!
                assert rep is not None and not pb.VOLTS_RANGE[0] <= rep.status.battery_voltage <= pb.VOLTS_RANGE[1]
        assert latch_rep is not None and m1d._oor_latched_volts is not None
        assert "VOLTS_ORDER" in (m1d.setup_error or "")
        if src is pb.PowerSource.BENCH:
            assert b1d.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)

    # --- 1e) BENCH 491.7 V followed by >= 0.80 s aliased 38.60 V BE (51.35 V LE > 49.0 V) keeps _oor_latched_volts! ---
    b1e = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m1e = pb.Monitor(
        b1e, pb.PowerSource.BENCH, lambda: b1e.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-1e", verify_every=None,
    )
    b1e.now = 0.0
    b1e.emit_raw(struct.pack(">H", 4800))  # 491.7 V
    m1e.poll()
    for i in range(1, 20):  # 0.95 s of 38.60 V BE -> 51.35 V LE (> 49.0 V alias!)
        b1e.now = round(i * 0.05, 3)
        b1e.emit_raw(struct.pack(">H", 3860))
        m1e.poll()
    assert m1e._oor_latched_volts == pytest.approx(491.7)
    assert m1e.setup_error is not None and "VOLTS_ORDER" in m1e.setup_error
    assert "power-raw --channel can4" in m1e.setup_error and "set power_source: pack" not in m1e.setup_error
    b1e.now = 1.05
    b1e.emit_raw(struct.pack(">H", 3858))
    rep_1e = m1e.poll()
    assert rep_1e is not None and rep_1e.status.battery_voltage == pytest.approx(491.7)

    # --- 2) OPUS-R27-2 (p4b, p9, p6): >= 0.80 s byte-symmetric 0xFFFF / 0x0000 / 0x0101 after board restart
    #        NEVER permanently latches on PACK, recovers stand cleanly, and NEVER blinds Supervisor.battery_cut! ---
    for raw_tag, raw_glitch in (("ffff", b"\xff\xff"), ("0000", b"\x00\x00"), ("0101", b"\x01\x01")):
        b2 = R28Board(volts=46.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
        m2 = pb.Monitor(
            b2, pb.PowerSource.PACK, lambda b=b2: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
            state_file=tmp_path / f"r28-opus2-{raw_tag}", verify_every=None,
        )
        b2.now = 0.0
        b2.emit(46.0)
        m2.poll()
        # > silence restart at t=14.0 followed by 1.20 s (> 0.80 s) of byte-symmetric glitch
        for i in range(25):  # 14.00..15.20
            b2.now = round(14.0 + i * 0.05, 3)
            b2.emit_raw(raw_glitch)
            m2.poll()
        assert m2._oor_latched_volts is None
        assert m2.setup_error is not None and "VOLTS_ORDER" not in m2.setup_error
        # Clean 46.0 V returns -> immediately reports 46.0 V and clears setup_error after 0.80 s!
        for i in range(1, 20):  # 15.25..16.20
            b2.now = round(15.20 + i * 0.05, 3)
            b2.emit(46.0)
            rep2 = m2.poll()
            assert rep2 is not None and rep2.status.battery_voltage == pytest.approx(46.0)
        assert m2.setup_error is None and m2.voltage_untrusted is False
        assert m2._oor_latched_volts is None
        # Opus p6: pack then sags to 40.0 V -> Supervisor.battery_cut fires right on time!
        sup2 = Supervisor(LIMITS)
        cut_at: float | None = None
        for step in range(130):  # 20.0..84.5 s in 0.5 s steps
            b2.now = round(20.0 + step * 0.5, 3)
            b2.emit(40.0)
            rep2 = m2.poll()
            assert rep2 is not None and rep2.status.battery_voltage == pytest.approx(40.0)
            if sup2.battery_cut_due(
                b2.now,
                BatteryReading(rep2.status.battery_voltage, rep2.time),
                voltage_untrusted=bool(m2.report().get("voltage_untrusted", False)),
            ):
                cut_at = b2.now
                break
        assert cut_at is not None and cut_at == pytest.approx(80.0, abs=0.51), (raw_tag, cut_at)

    # PACK with proven byte order (46.0 V seen) + 1 frame 491.7 V + 0.80 s trailing 0x0000 MUST NOT permanently latch
    # (kills M05b: dropping _volts_order_explains(oor_v) before _latch_pack_oor)!
    b2c = R28Board(volts=46.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    m2c = pb.Monitor(
        b2c, pb.PowerSource.PACK, lambda: b2c.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r28-opus2-m05b", verify_every=None,
    )
    b2c.now = 0.0
    b2c.emit(46.0)
    m2c.poll()
    assert m2c._ever_saw_in_range_volts is True
    b2c.now = 0.05
    b2c.emit_raw(struct.pack(">H", 4800))  # 491.7 V seeds _oor_since / _oor_swap_volts
    m2c.poll()
    for i in range(1, 18):  # 0.10..0.90: 0.85 s continuous trailing 0x0000
        b2c.now = round(0.05 + i * 0.05, 3)
        b2c.emit_raw(b"\x00\x00")
        m2c.poll()
    assert m2c._oor_latched_volts is None
    b2c.now = 0.95
    b2c.emit(46.0)
    rep2c = m2c.poll()
    assert rep2c is not None and rep2c.status.battery_voltage == pytest.approx(46.0)

    # BENCH 1.2 s 0xFFFF still writes safe 50.4 V clamp & blocks stand, but NEVER masks Monitor.latest to 655.35 V!
    b2b = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m2b = pb.Monitor(
        b2b, pb.PowerSource.BENCH, lambda: b2b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-opus2-bench", verify_every=None,
    )
    b2b.now = 0.0
    b2b.emit(48.0)
    m2b.poll()
    for i in range(25):  # 14.00..15.20: 1.2 s 0xFFFF after restart
        b2b.now = round(14.0 + i * 0.05, 3)
        b2b.emit_raw(b"\xff\xff")
        m2b.poll()
    assert m2b._source_refused is not None and m2b._oor_latched_volts is None
    assert b2b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    b2b.now = 15.25
    b2b.emit(40.0)
    rep2b = m2b.poll()
    assert rep2b is not None and rep2b.status.battery_voltage == pytest.approx(40.0)

    # --- 3a) NEON-R27-3 / CARBON-R27-2 (Probe 7 end-to-end via SafeRobot.command()):
    #         BENCH awaiting_confirm after 491.7 V + single aliased 38.58 V BE (46.23 V LE) frame MUST NOT clear
    #         Supervisor.battery_cut or poison _ever_saw_in_range_volts = True! ---
    b3a = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
    m3a = pb.Monitor(
        b3a, pb.PowerSource.BENCH, lambda: b3a.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-probe7", verify_every=None,
    )
    safe3a = make_safe_with_monitor(m3a, b3a)
    safe3a.supervisor.battery_cut_due(0.0, BatteryReading(40.0, 0.0), voltage_untrusted=False)
    assert safe3a.supervisor.battery_cut_due(60.0, BatteryReading(40.0, 60.0), voltage_untrusted=False)
    assert safe3a.supervisor.battery_cut is not None
    b3a.now = 66.0  # > silence restart on BENCH -> awaiting_confirm
    b3a.emit_raw(struct.pack(">H", 4800))  # 491.7 V sets _confirm_oor_volts = 491.7
    safe3a.command(None)
    assert safe3a.supervisor.battery_cut is not None and m3a.voltage_untrusted is True
    b3a.now = 66.2
    b3a.emit_raw(struct.pack(">H", 3858))  # 38.58 V BE -> 46.23 V LE alias during awaiting_confirm!
    safe3a.command(None)
    assert safe3a.supervisor.battery_cut is not None, "BENCH awaiting_confirm BE-alias cleared battery_cut!"
    assert "charge" in (safe3a.reset() or "")
    assert m3a._ever_saw_in_range_volts is False
    assert m3a.voltage_untrusted is True and m3a.report().get("voltage_untrusted") is True
    assert m3a.setup_error is not None and "outside 15 to 70 V" in m3a.setup_error and "VOLTS_ORDER" in m3a.setup_error

    # --- 3b) NEON-R27-4 / CARBON-R27-2 / NEON-R28-1: hover-timeout latch tick on BENCH arriving with
    #         > BENCH_MAX_INPUT BE-alias 51.35 V (38.60 V BE) or 46.23 V (38.58 V BE) immediately stores masked
    #         _oor_latched_volts in Monitor.latest and names VOLTS_ORDER! ---
    for trigger_v in (46.23, 51.35):
        b3b = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True)
        m3b = pb.Monitor(
            b3b, pb.PowerSource.BENCH, lambda b=b3b: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
            state_file=tmp_path / f"r28-3777-{trigger_v}", verify_every=None,
        )
        b3b.now = 0.0
        b3b.emit(48.0)
        m3b.poll()
        b3b.now = 5.0  # > silence restart
        b3b.emit_raw(struct.pack(">H", 4800))  # 491.7 V sets _confirm_oor_volts = 491.7
        m3b.poll()
        # Drive _confirm_elapsed up to 2.35 s alternating 0.30 s 491.7 V / 0.30 s trigger_v, landing on trigger_v at 2.40 s!
        for step in range(1, 48):  # 5.05..7.35 -> _confirm_elapsed = 2.35 s
            b3b.now = round(5.0 + step * 0.05, 3)
            if step % 12 < 6:
                b3b.emit_raw(struct.pack(">H", 4800))
            else:
                b3b.emit(trigger_v)
            m3b.poll()
        assert m3b._oor_latched_volts is None and m3b._confirm_elapsed == pytest.approx(2.35)
        b3b.now = 7.40  # EXACT hover-timeout latch tick arriving with in-range alias trigger_v (46.23 V or 51.35 V)!
        b3b.emit(trigger_v)
        rep3b = m3b.poll()
        assert rep3b is not None and m3b._oor_latched_volts == pytest.approx(491.7)
        assert rep3b.status.battery_voltage == pytest.approx(491.7), (
            f"hover-timeout tick leaked unmasked {trigger_v} V instead of 491.7 V!"
        )
        assert m3b.latest is not None and m3b.latest.status.battery_voltage == pytest.approx(491.7)
        assert rep3b.voltage_untrusted is True
        assert m3b.setup_error is not None and "VOLTS_ORDER" in m3b.setup_error and "power-raw" in m3b.setup_error

    # --- 4a) NEON-R27-2 Probe 2: BENCH _need_fresh_status MUST NOT loop 1 Hz blind baseline writes while board down! ---
    b4a = R28Board(volts=48.0, clamp=48.0, trip=20.0, remote=1, auto_report=True, answer_queries=True)
    m4a = pb.Monitor(
        b4a, pb.PowerSource.BENCH, lambda: b4a.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r28-probe2", verify_every=10.0,
    )
    for t_hb in (0.0, 2.5, 5.0, 7.5):
        b4a.now = t_hb
        b4a.emit(48.0)
        m4a.poll()
    b4a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b4a.now = 10.0
    b4a.emit(48.0)
    m4a.poll()  # sends verify reads
    assert pb.Param.DISCHARGE_VOLTAGE in m4a._verify_reads
    b4a.answer_queries = False  # board answers verify + baseline #1 readback, then drops offline before status!
    b4a.now = 10.05
    m4a.poll()  # board answers verify mismatch without status frame -> baseline #1 fires while board alive!
    assert m4a._need_fresh_status is True and m4a._baseline_sent is True
    # Drain baseline #1 pre-write readback at t=10.06 while board is still alive, then board dies!
    b4a.now = 10.06
    m4a.poll()
    assert m4a.readback_lost is None and m4a._need_fresh_status is True
    b4a.down = True
    b4a.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b4a.auto = False
    b4a.writes.clear()
    for step in range(1, 110):  # 10.10..15.55 s (5.45 s completely down!)
        b4a.now = round(10.05 + step * 0.05, 3)
        m4a.poll()
    assert b4a.writes == [], f"blind baseline WRITE_PARAM fired while board down: {b4a.writes}"
    assert m4a.readback_lost is None and m4a._baseline_sent is False
    # Board powers back up at t=15.60 -> query wakes it, baseline re-writes 20 A/RF=1/auto=True, confirms 48.0 V!
    b4a.down = False
    b4a.answer_queries = True
    for step in range(1, 50):  # 15.60..18.05
        b4a.now = round(15.55 + step * 0.05, 3)
        if b4a.auto:
            b4a.emit(48.0)
        m4a.poll()
    assert m4a.setup_error is None and m4a.readback_lost is None
    assert b4a.params[pb.Param.OVERCURRENT] == pytest.approx(20.0)
    assert b4a.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(48.0)

    # --- 4b) NEON-R27-2 Probe 8: PACK MUST NOT fire blind _set_up_again() into a < silence browned-out board! ---
    b4b = R28Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True, answer_queries=True)
    m4b = pb.Monitor(
        b4b, pb.PowerSource.PACK, lambda: b4b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r28-probe8", verify_every=None,
    )
    b4b.now = 0.0
    b4b.emit(49.0)
    m4b.poll()
    # Restart after silence at t=10.0, factory 60 V / 80 A / RF=0, first _set_up_again hits BusError
    b4b.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    b4b.auto = False
    b4b.fail_next_send = True
    b4b.now = 10.0
    b4b.emit(49.0)
    m4b.poll()
    assert m4b._setup_owed is True and m4b.restarts == 0
    # Board browns out for 1.8 s (< 3.0 s silence): ZERO blind writes may fire, _setup_owed stays True!
    b4b.down = True
    b4b.writes.clear()
    b4b.sent_types.clear()
    for step in range(1, 37):  # 10.05..11.85
        b4b.now = round(10.0 + step * 0.05, 3)
        m4b.poll()
    non_query_sends = [(t, k) for t, k in b4b.sent_types if k is not pb.Type.QUERY]
    assert non_query_sends == [], f"PACK fired blind non-query frames while down: {non_query_sends}"
    assert m4b._setup_owed is True and m4b.restarts == 0 and m4b.setup_pending() is not None
    # Board powers back up at t=12.1 at factory 80 A / 60 V (auto_report=False) -> query wakes it and setup runs!
    b4b.down = False
    for step in range(1, 30):  # 11.90..13.35
        b4b.now = round(11.85 + step * 0.05, 3)
        if b4b.auto:
            b4b.emit(49.0)
        m4b.poll()
    assert m4b._setup_owed is False and m4b.restarts == 1 and m4b.setup_error is None
    assert b4b.params[pb.Param.OVERCURRENT] == pytest.approx(40.0)
    assert b4b.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert b4b.params[pb.Param.REMOTE_CONTROL] == 1 and b4b.auto is True

    # --- 5a) OPUS-R27-1 / NEON-R27-6 (M26 / M12 killer): real end-to-end SafeRobot.command() on Opus p5 sequence!
    #         PACK wrong VOLTS_ORDER restarts at 2..6 s, then alternates 0.5 s of 48.00 V BE (491.7 V) and 0.5 s of
    #         38.58 V BE (46.23 V alias). In the unlatched hover window after restart, 46.23 V arrives unmasked and
    #         ONLY SafeRobot.command() passing voltage_untrusted into Supervisor.battery_cut_due() preserves the cut! ---
    b5a = R28Board(volts=48.0, clamp=50.4, trip=40.0, remote=1, auto_report=True, answer_queries=True)
    m5a = pb.Monitor(
        b5a, pb.PowerSource.PACK, lambda: b5a.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=False,
        state_file=tmp_path / "r28-m26-p5", verify_every=None,
    )
    safe5a = make_safe_with_monitor(m5a, b5a)
    safe5a.supervisor.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
    assert safe5a.supervisor.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
    assert safe5a.supervisor.battery_cut is not None
    saw_unmasked_alias_in_hover = False
    for k in range(1, 241):  # 0.05..12.00 s at 20 Hz
        b5a.now = t = round(k * 0.05, 3)
        if 2.0 <= t < 6.0:
            b5a.down = True
        else:
            if b5a.down:
                b5a.down = False
            cv = 4800 if (t < 6.0 or int((t - 6.0) / 0.5) % 2 == 0) else 3858
            b5a.emit_raw(struct.pack(">H", cv))
        safe5a.command(None)
        if (
            6.5 <= t < 8.0
            and m5a.latest is not None
            and pb.VOLTS_RANGE[0] <= m5a.latest.status.battery_voltage <= pb.VOLTS_RANGE[1]
        ):
            saw_unmasked_alias_in_hover = True
            assert m5a.voltage_untrusted is True
        assert safe5a.supervisor.battery_cut is not None, f"SafeRobot.command() cleared battery_cut at t={t}!"
    assert saw_unmasked_alias_in_hover, "p5 sequence must exercise unmasked 46.23 V alias inside post-restart hover!"
    assert "charge" in (safe5a.reset() or "")

    # --- 5b) NEON-R27-6 (M16 killer): PACK transient 0.0 V OOR clearing during BusError retry backoff preserves
    #         the ENOBUFS send error in setup_error until retry succeeds! ---
    b5b = R28Board(volts=49.0, clamp=50.4, trip=40.0, remote=1, auto_report=True)
    m5b = pb.Monitor(
        b5b, pb.PowerSource.PACK, lambda: b5b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r28-m16", verify_every=10.0,
    )
    b5b.now = 0.0
    b5b.emit(49.0)
    m5b.poll()
    # Post-silence 0.0 V -> sets _source_refused = "the input reads 0.0 V...", _setup_owed = False
    b5b.now = 4.0
    b5b.emit_raw(b"\x00\x00")
    m5b.poll()
    assert m5b._source_refused is not None and m5b._setup_owed is False
    # Verify mismatch at t=5.0 triggers _setup_owed=True and _set_up_again() hits BusError("ENOBUFS")!
    m5b._verify_reads[pb.Param.OVERCURRENT] = (40.0, 4.95)
    b5b.fail_next_send = True
    b5b.now = 5.0
    b5b.emit(49.0)
    b5b.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    m5b.poll()
    assert m5b._setup_owed is True and m5b._source_refused is not None
    assert m5b.setup_error is not None and "ENOBUFS" in m5b.setup_error
    # 0.80 s of clean 49.0 V (5.05..5.85, still < 1.0 s QUERY_EVERY backoff) clears _source_refused while keeping ENOBUFS!
    for step in range(1, 18):
        b5b.now = round(5.0 + step * 0.05, 3)
        b5b.emit(49.0)
        m5b.poll()
    assert m5b._source_refused is None and m5b._setup_owed is True
    assert m5b.setup_error is not None and "ENOBUFS" in m5b.setup_error, (
        "M16: clearing _source_refused wiped active ENOBUFS _setup_send_error!"
    )
    # Retry at t=6.05 succeeds and clears setup_error cleanly
    b5b.now = 6.05
    b5b.emit(49.0)
    m5b.poll()
    assert m5b._setup_owed is False and m5b.setup_error is None

    # --- 6) NEON-R27-5 / CARBON-R27-3 / OPUS-R27-3: daemon.main() threads custom power_channel (can9) into
    #        load_key_cycle_owed(channel=...) on startup failure, falls back cleanly on ConfigError, and dead
    #        default-channel private globals are deleted from powerboard.py! ---
    assert not hasattr(pb, "_CORRUPT_RECOVERY_HINT")
    assert not hasattr(pb, "_NON_REGULAR_RECOVERY")
    corrupt_daemon_sf = tmp_path / "daemon-corrupt-can9"
    corrupt_daemon_sf.write_text("{not-json")
    cfg_can9 = replace(real.RealConfig(), power_channel="can9")
    with monkeypatch.context() as mp:
        mp.setattr(pb, "KEY_CYCLE_STATE", corrupt_daemon_sf)
        mp.setattr(real.RealConfig, "load", staticmethod(lambda path=real.CONFIG: cfg_can9))

        def fail_hw_can9():
            raise BusError("can9: no such device")

        mp.setattr(real, "RealHardware", fail_hw_can9)
        mp.setattr("sys.argv", ["daemon", "--real", "--port", "0", "--no-realtime", "--log", str(tmp_path / "logs")])
        with pytest.raises(SystemExit, match="can9: no such device"):
            daemon_mod.main()
    out_can9 = capsys.readouterr().out
    assert "WARNING:" in out_can9 and "--channel can9" in out_can9
    assert "can4" not in out_can9, f"daemon.main() leaked hardcoded can4: {out_can9!r}"

    # Fallback when RealConfig.load() itself fails with ConfigError: prints warning without secondary crash!
    with monkeypatch.context() as mp:
        mp.setattr(pb, "KEY_CYCLE_STATE", corrupt_daemon_sf)

        def bad_cfg(path=real.CONFIG):
            raise real.ConfigError("config/robot.yaml: bad setting")

        mp.setattr(real.RealConfig, "load", staticmethod(bad_cfg))
        mp.setattr(real, "RealHardware", lambda: (_ for _ in ()).throw(real.ConfigError("config/robot.yaml: bad setting")))
        mp.setattr("sys.argv", ["daemon", "--real", "--port", "0", "--no-realtime", "--log", str(tmp_path / "logs2")])
        with pytest.raises(SystemExit, match="config/robot.yaml: bad setting"):
            daemon_mod.main()
    out_fallback = capsys.readouterr().out
    assert "WARNING:" in out_fallback and "--channel can4" in out_fallback


def test_monitor_r29_proven_order_gate_bench_post_refusal_report_sync_and_guard_killers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R29 root-cause regressions (NEON-R28-1..4, CARBON-R28-1..4, OPUS-R28-1..4):
    1. Proven VOLTS_ORDER (_ever_saw_in_range_volts=True) NEVER sets _oor_latched_volts / _pack_oor_latched on any
       swap-explainable OOR brownout/glitch (0.10 V, 12.86 V, 71.80 V) on PACK or BENCH, never blinding
       Supervisor.battery_cut_due() on a subsequent real 39.0 V / 40.0 V flat pack.
    2. While not _ever_saw_in_range_volts, BENCH post-refusal sessions (0x0000 OOR refusal / Opus E1, or > 49.0 V
       51.35 V BE-alias refusal / Carbon R28-2) keep tracking swap-explainable OOR evidence (sustained & hover),
       upgrade setup_error to VOLTS_ORDER without redundant 50.4 V writes, hold voltage_untrusted=True, and never
       clear Supervisor.battery_cut through SafeRobot.command(); genuine non-alias 50.0 V / 48.0 V proves order and
       drops voltage_untrusted to False cleanly.
    3. _latch_sustained_bench_overvoltage() (both continuous and rolling cumulative duty) emits VOLTS_ORDER +
       power-raw without advising 'set power_source: pack' whenever latching _oor_latched_volts.
    4. Monitor.poll() syncs Report.voltage_untrusted right before return (including exact _set_up_again() refusal
       ticks on PACK 0.0 V and 655.35 V) and preserves voltage_untrusted=True across PACK's 0.8 s recovery window.
    5. Deterministic killers for every surviving R28 guard: M02/P07 (PACK H1b + BENCH pI I4), S02/H3, M06 (live
       BENCH _confirm_oor_volts recovery), M10 (< query_after 1 Hz wakeup), M13/P04, M16 (proven-order alias
       recovery on BENCH & PACK), M17/M14 (post-loop same-batch alias guard), and P20 (_reads reply board_fresh)."""
    import struct

    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND

    class R29Board:
        def __init__(
            self,
            *,
            volts: float = 48.0,
            clamp: float = 48.0,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
            answer_queries: bool = True,
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.auto = auto_report
            self.answer_queries = answer_queries
            self.down = False
            self.fail_next_send = False
            self.fail_next_write: set[pb.Param] = set()
            self.delay_next_read: set[pb.Param] = set()
            self.rx: list[pb.Frame] = []
            self.sent_types: list[tuple[float, pb.Type]] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            if self.down:
                return
            v = self.v if volts is None else volts
            self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, b2: bytes) -> None:
            if self.down:
                return
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def emit_be(self, volts: float) -> None:
            self.emit_raw(struct.pack(">H", round(volts * 100)))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            k = pb.Type((frame.can_id >> 24) & 0x1F)
            self.sent_types.append((round(self.now, 3), k))
            if k is pb.Type.QUERY:
                if not self.down and self.answer_queries:
                    self.emit()
                return
            if self.down:
                return
            if k is pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
            elif k is pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.delay_next_read:
                    self.delay_next_read.remove(p)
                    return
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k is pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                if p in self.fail_next_write:
                    self.fail_next_write.remove(p)
                    raise BusError(f"ENOBUFS on 0x{int(p):04x}")
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def make_safe(mon: pb.Monitor, board: R29Board, *, report_fn=None) -> SafeRobot:
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: board.now)
        monkeypatch.setattr(
            sim,
            "battery",
            lambda: None
            if (rep := mon.poll()) is None
            else BatteryReading(rep.status.battery_voltage, rep.time),
        )
        monkeypatch.setattr(
            sim,
            "motor_power",
            lambda: None
            if (rep := mon.poll()) is None
            else MotorPowerReading(rep.status.motor_power_on, rep.time),
        )
        monkeypatch.setattr(sim, "board_report", mon.report if report_fn is None else report_fn)
        return SafeRobot(sim, LIMITS)

    # --- 1a) NEON-R28-1 / CARBON-R28-1 Probe 2 (PACK): once 46.0 V proves VOLTS_ORDER, 0.90 s of 0.10 V / 12.86 V /
    #         71.80 V brownout or spike NEVER sets _pack_oor_latched / _oor_latched_volts and 40.0 V cuts at 60 s! ---
    for label, cv in (("0.10V", 0x000A), ("12.86V", 0x0506), ("71.80V", 0x1C0C)):
        bp = R29Board(volts=46.0, clamp=50.4, trip=40.0)
        mp = pb.Monitor(
            bp, pb.PowerSource.PACK, lambda b=bp: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
            state_file=tmp_path / f"r29-p2-{label}", verify_every=None,
        )
        bp.now = 0.0
        bp.emit(46.0)
        mp.poll()
        assert mp._ever_saw_in_range_volts is True
        for k in range(1, 20):  # 0.95 s continuous swap-explainable OOR brownout/spike
            bp.now = round(k * 0.05, 3)
            bp.emit_raw(struct.pack("<H", cv))
            mp.poll()
        assert mp._oor_latched_volts is None
        for k in range(1, 22):  # 1.05 s recovery at 46.0 V
            bp.now = round(1.0 + k * 0.05, 3)
            bp.emit(46.0)
            rep = mp.poll()
            assert rep is not None and rep.status.battery_voltage == pytest.approx(46.0)
            if k == 1:
                # CARBON-R30-1 [1C]: proven-order PACK records OOR so a 1-frame bounce keeps voltage_untrusted=True
                # until 0.80 s of unbroken valid telemetry arrives (without arming _oor_since or blaming VOLTS_ORDER).
                assert mp._confirm_oor_volts is not None and mp.voltage_untrusted is True
                assert mp._oor_since is None and mp.setup_error is None
        assert mp.setup_error is None and mp.voltage_untrusted is False
        sup = Supervisor(LIMITS)
        cut_at = None
        for k in range(130):  # 65 s low-battery drain at 39.0 V
            bp.now = round(3.0 + 0.5 * k, 3)
            bp.emit(39.0)
            rep = mp.poll()
            assert rep is not None and rep.status.battery_voltage == pytest.approx(39.0)
            if sup.battery_cut_due(
                bp.now,
                BatteryReading(rep.status.battery_voltage, rep.time),
                voltage_untrusted=bool(mp.report().get("voltage_untrusted", False)),
            ):
                cut_at = bp.now
                break
        assert cut_at == pytest.approx(63.0, abs=0.51), (label, cut_at)

    # PACK hover after order proven (1 frame 0.10 V cold-start -> 46.0 V proves order -> 3.0 s alternating 0.10/46.0 V):
    # MUST NEVER hover-latch _pack_oor_latched / _oor_latched_volts!
    bph = R29Board(volts=46.0, clamp=50.4, trip=40.0)
    mph = pb.Monitor(
        bph, pb.PowerSource.PACK, lambda: bph.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r29-p2-hover", verify_every=None,
    )
    bph.now = 0.0
    bph.emit_raw(struct.pack(">H", 4800))  # 491.7 V before order proven
    mph.poll()
    assert mph._confirm_oor_volts == pytest.approx(491.7)
    bph.now = 0.05
    bph.emit(46.0)  # non-alias proves VOLTS_ORDER right!
    mph.poll()
    assert mph._ever_saw_in_range_volts is True
    for k in range(1, 65):  # 3.20 s alternating 0.30 s 491.7 V / 0.30 s 46.0 V
        bph.now = round(0.05 + k * 0.05, 3)
        if k % 12 < 6:
            bph.emit_raw(struct.pack(">H", 4800))
        else:
            bph.emit(46.0)
        mph.poll()
    assert mph._oor_latched_volts is None

    # Exact t = 2.40 s boundary: PACK drives _confirm_elapsed to 2.35 s on 491.7 V / 46.23 V, then genuine non-alias
    # 46.0 V arrives at t = 2.40 s proving VOLTS_ORDER right on the hover-timeout tick -> MUST NOT latch (kills M23)!
    bph2 = R29Board(volts=46.0, clamp=50.4, trip=40.0)
    mph2 = pb.Monitor(
        bph2, pb.PowerSource.PACK, lambda: bph2.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r29-p2-hover-boundary", verify_every=None,
    )
    bph2.now = 0.0
    bph2.emit_raw(struct.pack(">H", 4800))  # 491.7 V
    mph2.poll()
    for step in range(1, 48):  # 0.05..2.35 -> _confirm_elapsed = 2.35 s
        bph2.now = round(step * 0.05, 3)
        if step % 12 < 6:
            bph2.emit_raw(struct.pack(">H", 4800))
        else:
            bph2.emit(46.23)  # alias does not prove order
        mph2.poll()
    assert mph2._confirm_elapsed == pytest.approx(2.35) and mph2._ever_saw_in_range_volts is False
    bph2.now = 2.40  # genuine non-alias 46.0 V proves VOLTS_ORDER on exact 2.40 s hover-timeout tick!
    bph2.emit(46.0)
    rep_h2 = mph2.poll()
    assert rep_h2 is not None and rep_h2.status.battery_voltage == pytest.approx(46.0)
    assert mph2._ever_saw_in_range_volts is True
    assert mph2._oor_latched_volts is None

    # --- 1b) NEON-R28-1 / CARBON-R28-1 Probe 3 (BENCH): once 48.0 V proves VOLTS_ORDER, 50 ms 0.10 V glitch +
    #         0.90 s 50.0 V pack-fitted, OR 0.90 s sustained 0.10 V OOR, OR 2.50 s hovering 0.10 V NEVER sets
    #         _oor_latched_volts, and subsequent 39.0 V triggers Supervisor.battery_cut_due() at 60 s! ---
    for mode in ("overvoltage_50v", "sustained_oor", "hover_oor"):
        bb = R29Board(volts=48.0, clamp=48.0, trip=20.0)
        mb = pb.Monitor(
            bb, pb.PowerSource.BENCH, lambda b=bb: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
            state_file=tmp_path / f"r29-p3-{mode}", verify_every=None,
        )
        bb.now = 0.0
        bb.emit(48.0)  # proves VOLTS_ORDER == '<H'
        mb.poll()
        assert mb._ever_saw_in_range_volts is True
        if mode == "overvoltage_50v":
            bb.now = 0.05
            bb.emit_raw(struct.pack("<H", 0x000A))  # single 50 ms 0.10 V glitch
            mb.poll()
            for k in range(1, 20):  # 0.95 s of genuine 50.0 V pack fitted
                bb.now = round(0.05 + k * 0.05, 3)
                bb.emit(50.0)
                mb.poll()
            assert mb.setup_error is not None and "a pack is fitted" in mb.setup_error
            assert "VOLTS_ORDER" not in mb.setup_error
            assert mb.voltage_untrusted is False
        elif mode == "sustained_oor":
            for k in range(1, 20):  # 0.95 s of 0.10 V brownout
                bb.now = round(k * 0.05, 3)
                bb.emit_raw(struct.pack("<H", 0x000A))
                mb.poll()
            assert mb.setup_error is not None and "VOLTS_ORDER" not in mb.setup_error
        else:
            for k in range(1, 55):  # 2.70 s alternating 0.30 s 0.10 V / 0.30 s 48.0 V -> hover timeout
                bb.now = round(k * 0.05, 3)
                if k % 12 < 6:
                    bb.emit_raw(struct.pack("<H", 0x000A))
                else:
                    bb.emit(48.0)
                mb.poll()
            assert mb._source_refused is not None and "VOLTS_ORDER" not in (mb.setup_error or "")
        assert mb._oor_latched_volts is None, (mode, mb._oor_latched_volts)
        sup_b = Supervisor(LIMITS)
        cut_at_b = None
        for k in range(260):
            bb.now = round(5.0 + 0.25 * k, 3)
            bb.emit(39.0)
            rep_b = mb.poll()
            assert rep_b is not None and rep_b.status.battery_voltage == pytest.approx(39.0)
            if k >= 4:  # after >= 0.80 s of unbroken 39.0 V recovery (CARBON-R30-1)
                assert rep_b.voltage_untrusted is False
            if sup_b.battery_cut_due(
                bb.now,
                BatteryReading(rep_b.status.battery_voltage, rep_b.time),
                voltage_untrusted=bool(mb.report().get("voltage_untrusted", False)),
            ):
                cut_at_b = bb.now
                break
        assert cut_at_b == pytest.approx(65.0, abs=0.51), (mode, cut_at_b)

    # LE counterpart: genuine non-alias 50.0 V pack fitted on cold-start BENCH proves VOLTS_ORDER (voltage_untrusted=False),
    # 39.0 V cuts at 60 s, and genuine 48.0 V clears battery_cut!
    ble = R29Board(volts=50.0, clamp=48.0, trip=20.0)
    mle = pb.Monitor(
        ble, pb.PowerSource.BENCH, lambda: ble.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-le-50v", verify_every=None,
    )
    for k in range(20):
        ble.now = round(k * 0.05, 3)
        ble.emit(50.0)
        mle.poll()
    assert mle._ever_saw_in_range_volts is True and mle._source_refused is not None
    assert mle.voltage_untrusted is False and mle._oor_latched_volts is None
    sup_le = Supervisor(LIMITS)
    assert not sup_le.battery_cut_due(2.0, BatteryReading(39.0, 2.0), voltage_untrusted=mle.voltage_untrusted)
    assert sup_le.battery_cut_due(62.0, BatteryReading(39.0, 62.0), voltage_untrusted=mle.voltage_untrusted)
    assert sup_le.battery_cut is not None
    ble.now = 63.0
    ble.emit(48.0)
    rep_le = mle.poll()
    assert rep_le is not None and rep_le.voltage_untrusted is False
    sup_le.battery_cut_due(63.0, BatteryReading(rep_le.status.battery_voltage, rep_le.time), voltage_untrusted=rep_le.voltage_untrusted)
    assert sup_le.battery_cut is None

    # --- 2a) OPUS-R28-1 (E1 & E1b via SafeRobot.command()): BENCH 1.2 s 0x0000 refusal -> 15.55 V alias ->
    #         1.5 s 363.70 V (BE 47.50 V) -> 59.07 V (BE 48.87 V alias) upgrades to VOLTS_ORDER, latches
    #         _oor_latched_volts=363.7 without redundant 50.4 V writes, and NEVER clears battery_cut! ---
    be1 = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    me1 = pb.Monitor(
        be1, pb.PowerSource.BENCH, lambda: be1.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-opus-e1", verify_every=None,
    )
    safe_e1 = make_safe(me1, be1)
    safe_e1.supervisor.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
    assert safe_e1.supervisor.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
    assert safe_e1.supervisor.battery_cut is not None
    for k in range(1, 240):  # 0.05..11.95 s at 20 Hz
        be1.now = t = round(k * 0.05, 3)
        if t <= 1.2:
            be1.emit_raw(b"\x00\x00")
        elif t < 2.0:
            be1.emit_be(48.70)  # 15.55 V LE alias
        elif t <= 3.5:
            be1.emit_be(47.50)  # 363.70 V LE swap-explainable OOR
        else:
            be1.emit_be(48.87)  # 59.07 V LE alias >= 43.2 V
        safe_e1.command(None)
        assert safe_e1.supervisor.battery_cut is not None, f"Opus E1 cleared battery_cut at t={t}!"
        if t in (3.6, 11.9):
            assert me1.voltage_untrusted is True and me1._oor_latched_volts == pytest.approx(363.7)
            assert me1.latest is not None and me1.latest.status.battery_voltage == pytest.approx(363.7)
            assert me1.latest.voltage_untrusted is True
    assert me1.setup_error is not None and "VOLTS_ORDER" in me1.setup_error and "power-raw" in me1.setup_error
    assert [v for _, p, v in be1.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # Opus E1b: 1.2 s 0x0000 refusal -> immediate 59.07 V alias (no 363.70 V yet) STILL holds voltage_untrusted & cut!
    be1b = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    me1b = pb.Monitor(
        be1b, pb.PowerSource.BENCH, lambda: be1b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-opus-e1b", verify_every=None,
    )
    safe_e1b = make_safe(me1b, be1b)
    safe_e1b.supervisor.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
    assert safe_e1b.supervisor.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
    for k in range(1, 25):
        be1b.now = round(k * 0.05, 3)
        be1b.emit_raw(b"\x00\x00")
        safe_e1b.command(None)
    be1b.now = 1.25
    be1b.emit_be(48.87)  # 59.07 V LE alias immediately after 0x0000 refusal
    safe_e1b.command(None)
    assert me1b.voltage_untrusted is True and safe_e1b.supervisor.battery_cut is not None

    # --- 2b) CARBON-R28-2: BENCH refused by > 49.0 V BE-alias (38.60 V BE -> 51.35 V LE) followed by above-range OOR
    #         (both sustained 0.9 s AND intermittent hovering) among 38.58 V BE (46.23 V LE) MUST latch
    #         _oor_latched_volts, upgrade setup_error to VOLTS_ORDER, and NEVER clear Supervisor.battery_cut! ---
    for tag, oor_be, intermittent, expected_oor in (
        ("sust_7695", 38.70, False, 76.95),
        ("intermittent_4917_hover", 48.00, True, 491.7),
    ):
        bc = R29Board(volts=48.0, clamp=48.0, trip=20.0)
        mc = pb.Monitor(
            bc, pb.PowerSource.BENCH, lambda b=bc: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
            state_file=tmp_path / f"r29-carbon2-{tag}", verify_every=None,
        )
        safe_c = make_safe(mc, bc)
        safe_c.supervisor.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
        assert safe_c.supervisor.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
        for k in range(1, 21):  # 1.0 s at 38.60 V BE -> 51.35 V LE alias > 49.0 V
            bc.now = round(k * 0.05, 3)
            bc.emit_be(38.60)
            safe_c.command(None)
        assert mc._source_refused is not None and mc._ever_saw_in_range_volts is False
        assert mc.voltage_untrusted is True
        if not intermittent:
            for k in range(1, 20):  # 0.95 s continuous above-range OOR
                bc.now = round(1.0 + k * 0.05, 3)
                bc.emit_be(oor_be)
                safe_c.command(None)
                assert safe_c.supervisor.battery_cut is not None
            t_after = 1.95
        else:
            for k in range(1, 60):  # 2.95 s alternating 0.15 s OOR / 0.35 s 46.23 V alias (hovering!)
                bc.now = round(1.0 + k * 0.05, 3)
                bc.emit_be(oor_be if (k - 1) % 10 < 3 else 38.58)
                safe_c.command(None)
                assert safe_c.supervisor.battery_cut is not None
            t_after = 3.95
        for k in range(1, 60):  # 2.95 s of 38.58 V BE -> 46.23 V LE alias
            bc.now = round(t_after + k * 0.05, 3)
            bc.emit_be(38.58)
            safe_c.command(None)
            assert mc.voltage_untrusted is True
            assert safe_c.supervisor.battery_cut is not None, f"Carbon R28-2 ({tag}) cleared cut at t={bc.now}!"
        assert mc._oor_latched_volts == pytest.approx(expected_oor)
        assert mc.latest is not None and mc.latest.status.battery_voltage == pytest.approx(expected_oor)
        assert mc.setup_error is not None and "VOLTS_ORDER" in mc.setup_error
        assert "set power_source: pack" not in mc.setup_error
        assert [v for _, p, v in bc.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # Post-refusal BENCH: BusError backoff keeps ENOBUFS + preserves _confirm_oor_volts across retry, AND genuine
    # non-alias 48.0 V after 51.35 V refusal + OOR glitch proves VOLTS_ORDER while requiring 0.80 s unbroken in-range
    # frames to clear _confirm_oor_volts & voltage_untrusted (CARBON-R30-1 [1B])!
    bc_rec = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    mc_rec = pb.Monitor(
        bc_rec, pb.PowerSource.BENCH, lambda: bc_rec.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-carbon2-rec", verify_every=None,
    )
    for k in range(1, 20):  # 0.95 s at 51.35 V alias -> refuses BENCH
        bc_rec.now = round(k * 0.05, 3)
        if k == 16:
            bc_rec.fail_next_send = True  # ENOBUFS on initial 50.4 V write -> _setup_owed stays True!
        bc_rec.emit_be(38.60)
        mc_rec.poll()
    assert mc_rec._source_refused is not None and mc_rec._setup_owed is True
    assert mc_rec.setup_error is not None and "ENOBUFS" in mc_rec.setup_error
    bc_rec.now = 1.90  # >= QUERY_EVERY: 76.95 V OOR arrives on exact retry tick where _set_up_again() succeeds!
    bc_rec.emit_be(38.70)
    mc_rec.poll()
    assert mc_rec._setup_owed is False and mc_rec._confirm_oor_volts == pytest.approx(76.95)
    assert mc_rec.voltage_untrusted is True
    # 1 frame of genuine 48.0 V proves VOLTS_ORDER right, but CARBON-R30-1 [1B] holds voltage_untrusted for 0.80 s!
    bc_rec.now = 1.95
    bc_rec.emit(48.0)
    rep_rec = mc_rec.poll()
    assert rep_rec is not None and mc_rec._ever_saw_in_range_volts is True
    assert mc_rec._confirm_oor_volts == pytest.approx(76.95)
    assert mc_rec.voltage_untrusted is True and rep_rec.voltage_untrusted is True
    for k in range(1, 17):  # 2.00..2.75 (0.80 s of unbroken 48.0 V) -> clears _confirm_oor_volts & voltage_untrusted!
        bc_rec.now = round(1.95 + k * 0.05, 3)
        bc_rec.emit(48.0)
        rep_rec = mc_rec.poll()
    assert rep_rec is not None and mc_rec._confirm_oor_volts is None
    assert mc_rec.voltage_untrusted is False and rep_rec.voltage_untrusted is False

    # Post-refusal BENCH BusError backoff upgraded to VOLTS_ORDER keeps ENOBUFS and strips old "set power_source: pack"!
    bc_upg = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    mc_upg = pb.Monitor(
        bc_upg, pb.PowerSource.BENCH, lambda: bc_upg.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-carbon2-upg-err", verify_every=None,
    )
    for k in range(1, 18):  # 0.85 s at 51.35 V alias -> refuses BENCH at t=0.85 with ENOBUFS
        bc_upg.now = round(k * 0.05, 3)
        if k == 17:
            bc_upg.fail_next_send = True
        bc_upg.emit_be(38.60)
        mc_upg.poll()
    assert mc_upg._setup_owed is True and "ENOBUFS" in (mc_upg.setup_error or "")
    for k in range(1, 18):  # 0.85 s of 491.7 V inside QUERY_EVERY backoff (0.90..1.75 < 1.85)
        bc_upg.now = round(0.85 + k * 0.05, 3)
        bc_upg.emit_be(48.00)
        mc_upg.poll()
    assert mc_upg._oor_latched_volts == pytest.approx(491.7) and mc_upg._setup_owed is True
    assert mc_upg.setup_error is not None and "VOLTS_ORDER" in mc_upg.setup_error and "ENOBUFS" in mc_upg.setup_error
    assert "set power_source: pack" not in mc_upg.setup_error

    # --- 3) CARBON-R28-3 rolling cumulative high-duty path with prior 491.7 V also emits VOLTS_ORDER! ---
    bd = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    md = pb.Monitor(
        bd, pb.PowerSource.BENCH, lambda: bd.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-carbon3-duty", verify_every=None,
    )
    bd.now = 0.0
    bd.emit_be(48.00)  # 491.7 V sets _confirm_oor_volts
    md.poll()
    # Alternate 0.55 s of 51.35 V (> 49.0 V alias) and 0.15 s of 48.72 V (<= 49.0 V, > 48.5 V settled, BE alias!)
    # 48.72 V = 0x1308 -> swapped 0x0813 = 20.67 V -> _is_volts_order_alias(48.72) == True!
    assert pb._is_volts_order_alias(48.72) is True
    t_cur = 0.0
    for _ in range(4):
        for _ in range(11):  # 0.55 s > 49.0 V alias (< 0.80 s continuous, accumulates _high_intervals!)
            t_cur = round(t_cur + 0.05, 3)
            bd.now = t_cur
            bd.emit_be(38.60)  # 51.35 V alias
            md.poll()
            if md._source_refused is not None:
                break
        if md._source_refused is not None:
            break
        for _ in range(3):  # 0.15 s at 48.72 V alias (keeps _high_intervals alive)
            t_cur = round(t_cur + 0.05, 3)
            bd.now = t_cur
            bd.emit(48.72)
            md.poll()
    assert md._oor_latched_volts == pytest.approx(491.7)
    assert md.setup_error is not None and "VOLTS_ORDER" in md.setup_error and "power-raw" in md.setup_error
    assert "set power_source: pack" not in md.setup_error

    # --- 4) NEON-R28-2 + M13/P04: Report.voltage_untrusted stays synced on exact _set_up_again() refusal ticks
    #        (PACK post-restart 0.0 V and 655.35 V) AND stays True across the 0.80 s PACK recovery window! ---
    for raw_tag, raw_b in (("0000", b"\x00\x00"), ("ffff", b"\xff\xff")):
        bs = R29Board(volts=46.0, clamp=50.4, trip=40.0)
        ms = pb.Monitor(
            bs, pb.PowerSource.PACK, lambda b=bs: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
            state_file=tmp_path / f"r29-sync-{raw_tag}", verify_every=None,
        )
        bs.now = 0.0
        bs.emit(46.0)
        r0 = ms.poll()
        assert r0 is not None and r0.voltage_untrusted is False
        # > silence restart with 0.0 V / 655.35 V: _set_up_again() sets _source_refused AFTER line 2350!
        bs.now = 4.0
        bs.emit_raw(raw_b)
        r_ref = ms.poll()
        assert r_ref is not None and ms._source_refused is not None
        assert r_ref.voltage_untrusted is True, f"Report.voltage_untrusted stale on {raw_tag} refusal tick!"
        assert r_ref.voltage_untrusted == ms.voltage_untrusted == bool(ms.report().get("voltage_untrusted", False))
        # During 0.80 s recovery with genuine 46.0 V (_ever_saw_in_range_volts=True!), M13/P04 MUST keep untrusted=True!
        sup_s = Supervisor(LIMITS)
        sup_s.battery_cut_due(0.0, BatteryReading(39.0, 0.0), voltage_untrusted=False)
        assert sup_s.battery_cut_due(60.0, BatteryReading(39.0, 60.0), voltage_untrusted=False)
        for k in range(1, 16):  # 4.05..4.75 (0.70 s < 0.80 s)
            bs.now = round(4.0 + k * 0.05, 3)
            bs.emit(46.0)
            r_mid = ms.poll()
            assert r_mid is not None and ms._ever_saw_in_range_volts is True
            assert r_mid.voltage_untrusted is True and ms.voltage_untrusted is True
            assert bool(ms.report().get("voltage_untrusted", False)) is True
            sup_s.battery_cut_due(
                bs.now, BatteryReading(r_mid.status.battery_voltage, r_mid.time), voltage_untrusted=r_mid.voltage_untrusted
            )
            assert sup_s.battery_cut is not None
        # At 4.85 (0.80 s of 46.0 V complete): refusal clears and voltage_untrusted drops to False!
        bs.now = 4.85
        bs.emit(46.0)
        r_done = ms.poll()
        assert r_done is not None and ms._source_refused is None
        assert r_done.voltage_untrusted is False and ms.voltage_untrusted is False
        assert "voltage_untrusted" not in ms.report()

    # --- 5a) M02 / P07 on PACK (Opus H1b) + S02 (Opus H3): 0.5 s of 0.15 V (38.40 V BE) then 3.0 s of 46.23 V
    #         (38.58 V BE alias) MUST NEVER clear _confirm_oor_volts or Supervisor.battery_cut, and latches by 3.0 s! ---
    for with_report_glitch in (False, True):
        bh = R29Board(volts=46.0, clamp=50.4, trip=40.0)
        mh = pb.Monitor(
            bh, pb.PowerSource.PACK, lambda b=bh: b.now, LIMITS.battery_timeout,
            query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
            state_file=tmp_path / f"r29-h1b-{with_report_glitch}", verify_every=None,
        )

        def report_maybe_fail(m=mh, b=bh, glitch=with_report_glitch):
            if glitch and 0.60 <= b.now <= 0.65:
                raise RuntimeError("board report glitch")
            return m.report()

        safe_h = make_safe(mh, bh, report_fn=report_maybe_fail)
        safe_h.supervisor.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
        assert safe_h.supervisor.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
        for k in range(1, 240):  # 0.05..11.95 s
            bh.now = t = round(k * 0.05, 3)
            if t <= 0.50 or (t <= 3.50 and (k - 1) % 10 < 3):
                bh.emit_be(48.00)  # 491.7 V LE above-range swap-explainable OOR hovering among 46.23 V alias
            else:
                bh.emit_be(38.58)  # 46.23 V LE alias
            safe_h.command(None)
            assert safe_h.supervisor.battery_cut is not None, f"H1b/H3 cleared cut at t={t}!"
            if t in (1.40, 3.00, 11.90):
                assert mh.voltage_untrusted is True
                assert mh.latest is not None
                assert safe_h.supervisor.blocked(
                    BatteryReading(mh.latest.status.battery_voltage, mh.latest.time),
                    setup_error=mh.report()["setup_error"],
                    voltage_untrusted=bool(mh.report().get("voltage_untrusted", False)),
                ) is not None
        assert mh._oor_latched_volts == pytest.approx(491.7)
        assert mh.setup_error is not None and "VOLTS_ORDER" in mh.setup_error

    # --- 5b) M02 / P07 on BENCH (Opus pI I4): _setup_owed=True + 0.5 s of 491.7 V + 2.6 s of 28.35 V alias
    #         (48.75 V BE) MUST NEVER write 48.0 V and MUST hover-latch 50.4 V + VOLTS_ORDER! ---
    bi4 = R29Board(volts=48.0, clamp=60.0, trip=80.0, remote=0)
    mi4 = pb.Monitor(
        bi4, pb.PowerSource.BENCH, lambda: bi4.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-i4", verify_every=10.0,
    )
    mi4._verify_reads[pb.Param.OVERCURRENT] = (20.0, 0.0)
    bi4.now = 0.05
    bi4.emit_be(48.00)  # 491.7 V
    bi4.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))  # sets _setup_owed=True
    mi4.poll()
    for k in range(2, 62):  # 0.10..3.05 s: 0.45 s more 491.7 V then 2.55 s of 28.35 V BE-alias
        bi4.now = round(k * 0.05, 3)
        if bi4.now <= 0.50:
            bi4.emit_be(48.00)
        else:
            bi4.emit_be(48.75)  # 28.35 V LE alias (<= 49.0 V!)
        mi4.poll()
    assert [v for _, p, v in bi4.writes if p is pb.Param.DISCHARGE_VOLTAGE and abs(v - 48.0) < 0.05] == []
    assert mi4._oor_latched_volts == pytest.approx(491.7)
    assert bi4.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert mi4.setup_error is not None and "VOLTS_ORDER" in mi4.setup_error

    # --- 5c) M06: live BENCH (_setup_owed=False) recovers cleanly from a single 50 ms 0.0 V glitch during 2.6 s of
    #         clean 48.0 V without ever falsely latching 50.4 V! ---
    bm6 = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    mm6 = pb.Monitor(
        bm6, pb.PowerSource.BENCH, lambda: bm6.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-m06", verify_every=None,
    )
    bm6.now = 0.0
    bm6.emit(48.0)
    mm6.poll()
    bm6.now = 0.05
    bm6.emit_raw(b"\x00\x00")  # single 50 ms 0.0 V glitch while _setup_owed=False
    mm6.poll()
    assert mm6._confirm_oor_volts == pytest.approx(0.0) and mm6._setup_owed is False
    for k in range(1, 55):  # 2.70 s of clean 48.0 V (> 2.40 s hover timeout!)
        bm6.now = round(0.05 + k * 0.05, 3)
        bm6.emit(48.0)
        mm6.poll()
    assert mm6._confirm_oor_volts is None and mm6._source_refused is None
    assert mm6.setup_error is None and mm6.voltage_untrusted is False and bm6.writes == []

    # --- 5d) M10: _setup_owed and not awaiting_confirm and not board_fresh sends 1 Hz QUERY wakeup BEFORE
    #         query_after (2.2 s), restoring factory 80 A / 60 V on a recovered board by t=11.50 s! ---
    bm10 = R29Board(volts=49.0, clamp=50.4, trip=40.0)
    mm10 = pb.Monitor(
        bm10, pb.PowerSource.PACK, lambda: bm10.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r29-m10", verify_every=None,
    )
    bm10.now = 0.0
    bm10.emit(49.0)
    mm10.poll()
    bm10.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    bm10.auto = False
    bm10.fail_next_send = True
    bm10.now = 10.0  # > silence restart, BusError leaves _setup_owed=True
    bm10.emit(49.0)
    mm10.poll()
    assert mm10._setup_owed is True
    bm10.down = True
    bm10.sent_types.clear()
    for step in range(1, 31):  # 10.05..11.50 (strictly < 10.0 + 2.2 query_after!)
        bm10.now = round(10.0 + step * 0.05, 3)
        if bm10.now >= 10.65:
            bm10.down = False  # board back up with auto_report=False!
        mm10.poll()
    assert any(k is pb.Type.QUERY for _, k in bm10.sent_types), "M10: no < query_after 1 Hz wakeup query sent!"
    assert mm10._setup_owed is False and mm10.restarts == 1
    assert bm10.params[pb.Param.OVERCURRENT] == pytest.approx(40.0)
    assert bm10.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)

    # --- 5e) M16: proven-order BENCH & PACK recover cleanly when sitting at genuine 46.23 V after a 491.7 V glitch ---
    bm16_b = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    mm16_b = pb.Monitor(
        bm16_b, pb.PowerSource.BENCH, lambda: bm16_b.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-m16-bench", verify_every=None,
    )
    bm16_b.now = 0.0
    bm16_b.emit(48.0)  # proves VOLTS_ORDER
    mm16_b.poll()
    bm16_b.now = 0.05
    bm16_b.emit_be(48.00)  # 1 frame 491.7 V glitch
    mm16_b.poll()
    for k in range(1, 55):  # 2.70 s at genuine 46.23 V (alias value, but order is proven!)
        bm16_b.now = round(0.05 + k * 0.05, 3)
        bm16_b.emit(46.23)
        mm16_b.poll()
    assert mm16_b._confirm_oor_volts is None and mm16_b._source_refused is None and mm16_b.voltage_untrusted is False

    bm16_p = R29Board(volts=46.0, clamp=50.4, trip=40.0)
    mm16_p = pb.Monitor(
        bm16_p, pb.PowerSource.PACK, lambda: bm16_p.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r29-m16-pack", verify_every=None,
    )
    bm16_p.now = 0.0
    bm16_p.emit_be(48.00)  # 1 frame 491.7 V sets _confirm_oor_volts
    mm16_p.poll()
    bm16_p.now = 0.05
    bm16_p.emit(46.0)  # proves VOLTS_ORDER
    mm16_p.poll()
    for k in range(1, 20):  # 0.95 s at genuine 46.23 V
        bm16_p.now = round(0.05 + k * 0.05, 3)
        bm16_p.emit(46.23)
        mm16_p.poll()
    assert mm16_p._confirm_oor_volts is None and mm16_p.voltage_untrusted is False and mm16_p.setup_error is None

    # --- 5f) M17 / M14: post-loop same-batch [STATUS(46.23 V BE-alias), verify_mismatch] MUST NOT seed
    #         _confirm_low_since while _confirm_oor_volts is active! ---
    bm17 = R29Board(volts=48.0, clamp=48.0, trip=20.0)
    mm17 = pb.Monitor(
        bm17, pb.PowerSource.BENCH, lambda: bm17.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=20.0, answered=True,
        state_file=tmp_path / "r29-m17", verify_every=10.0,
    )
    bm17.now = 0.0
    bm17.emit_be(48.00)  # 491.7 V sets _confirm_oor_volts = 491.7
    mm17.poll()
    mm17._verify_reads[pb.Param.OVERCURRENT] = (20.0, 0.05)
    bm17.now = 0.10
    bm17.emit_be(38.58)  # 46.23 V BE-alias in SAME batch as verify mismatch!
    bm17.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    mm17.poll()
    assert mm17._setup_owed is True and mm17._confirm_low_since is None, (
        "M17: post-loop block seeded _confirm_low_since on same-batch BE-alias!"
    )
    # 0.75 s of genuine 48.0 V (0.15..0.90) MUST NOT write 48.0 V yet; 0.95 (full 0.80 s) DOES write 48.0 V!
    for k in range(1, 17):  # 0.15..0.90
        bm17.now = round(0.10 + k * 0.05, 3)
        bm17.emit(48.0)
        mm17.poll()
    assert [v for _, p, v in bm17.writes if p is pb.Param.DISCHARGE_VOLTAGE] == []
    bm17.now = 0.95
    bm17.emit(48.0)
    mm17.poll()
    assert [v for _, p, v in bm17.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(48.0)]

    # --- 5g) P20: delayed (< READ_REPLY_TIMEOUT) READ_PARAM reply refreshes _last_reply so _set_up_again() retries
    #         immediately at QUERY_EVERY without needing a fresh status frame or QUERY round-trip! ---
    bp20 = R29Board(volts=49.0, clamp=50.4, trip=40.0)
    mp20 = pb.Monitor(
        bp20, pb.PowerSource.PACK, lambda: bp20.now, LIMITS.battery_timeout,
        query_after=LIMITS.battery_query_after, overcurrent=40.0, answered=True,
        state_file=tmp_path / "r29-p20", verify_every=None,
    )
    bp20.now = 0.0
    bp20.emit(49.0)
    mp20.poll()
    bp20.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    bp20.delay_next_read.add(pb.Param.DISCHARGE_VOLTAGE)
    bp20.fail_next_write.add(pb.Param.DISCHARGE_VOLTAGE)
    bp20.now = 10.0  # > silence restart: READ_PARAM(0x8003) sent & delayed, WRITE_PARAM(0x8003) hits BusError
    bp20.emit(49.0)
    mp20.poll()
    assert mp20._setup_owed is True and pb.Param.DISCHARGE_VOLTAGE in mp20._reads
    bp20.sent_types.clear()
    # At t=10.95 (no status frame since 10.0 -> now - _contact = 0.95 > 0.4), delayed READ_PARAM reply arrives!
    bp20.now = 10.95
    bp20.rx.append(pb.param_reply_frame(pb.Param.DISCHARGE_VOLTAGE, 60.0))
    mp20.poll()
    # At t=11.00 (QUERY_EVERY elapsed, now - _last_reply = 0.05 <= 0.4), _set_up_again() fires immediately!
    bp20.now = 11.00
    mp20.poll()
    assert mp20._setup_owed is False and mp20.restarts == 1
    assert not any(k is pb.Type.QUERY for _, k in bp20.sent_types)
    assert bp20.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(50.4)
    assert bp20.params[pb.Param.OVERCURRENT] == pytest.approx(40.0)


def test_monitor_r30_unified_voltage_untrusted_cross_restart_persistence_and_mutant_killers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R30 root-cause regressions (NEON-R29-1..4, CARBON-R29-1..4, OPUS-R29-1..2):
    1. Unified Monitor.voltage_untrusted stays True whenever status telemetry arrived without proving VOLTS_ORDER
       (closing BE-alias dips on BENCH _high_intervals & _confirm_peak_high, PACK live 0x0000->alias, PACK post-restart
       0x0000->0.8 s alias, and cross-stall/cross-restart/fresh-session S7/S7c/S7d/S7e), while staying False before
       any status frame and clearing immediately once a genuine non-alias frame proves VOLTS_ORDER (S9).
    2. _set_up_again() persists _source_refused across BusError for BOTH PACK and BENCH (preserving voltage_untrusted
       and the 0.8 s OOR recovery window), clears stale _confirm_error on BusError (NEON-R29-3), and strips
       `f"{prev_refused} Also: "` on PACK recovery during BusError backoff (CARBON-R29-4 / NEON-R29-2).
    3. Post-refusal BENCH VOLTS_ORDER tracking actively sends confirmation query_status() probes at 0.50 s report
       intervals (CARBON-R29-3).
    4. Deterministic single-guard mutant killers for Opus M30 (:2538), M10 (:2336), M19 (:2816), M17 (:2487),
       M25/Neon M13 (:2139), Neon M08 (:2025), M12 (:2059), M14 (:2139), live BENCH 0.0 V (:2486), and proven BENCH
       _confirm_oor_volts voltage_untrusted (:1878)."""
    import struct

    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND

    class R30Board:
        def __init__(
            self,
            *,
            volts: float = 48.0,
            clamp: float = 48.0,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
            answer_queries: bool = True,
            order: str = "<",
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.order = order
            self.auto = auto_report
            self.answer_queries = answer_queries
            self.down = False
            self.fail_send = False
            self.fail_next_send = False
            self.rx: list[pb.Frame] = []
            self.queries: list[float] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            if self.down:
                return
            v = self.v if volts is None else volts
            if self.order == ">":
                self.emit_be(v)
            else:
                self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, b2: bytes) -> None:
            if self.down:
                return
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def emit_be(self, volts: float) -> None:
            self.emit_raw(struct.pack(">H", round(volts * 100)))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_send or self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            k = pb.Type((frame.can_id >> 24) & 0x1F)
            if k is pb.Type.QUERY:
                self.queries.append(round(self.now, 3))
                if not self.down and self.answer_queries:
                    self.emit()
                return
            if self.down:
                return
            if k is pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
            elif k is pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k is pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def make_safe(mon: pb.Monitor, board: R30Board) -> SafeRobot:
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: board.now)
        monkeypatch.setattr(
            sim,
            "battery",
            lambda: None
            if (rep := mon.poll()) is None
            else BatteryReading(rep.status.battery_voltage, rep.time),
        )
        monkeypatch.setattr(
            sim,
            "motor_power",
            lambda: None
            if (rep := mon.poll()) is None
            else MotorPowerReading(rep.status.motor_power_on, rep.time),
        )
        monkeypatch.setattr(sim, "board_report", mon.report)
        safe = SafeRobot(sim, LIMITS)
        safe.balancing = False
        return safe

    def prelatch_cut(sup: Supervisor) -> None:
        sup.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
        assert sup.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
        assert sup.battery_cut is not None

    # --- 1a) Fresh Monitor before any status frame reports voltage_untrusted=False (kills dropping `latest is not None`) ---
    bf = R30Board()
    mf = pb.Monitor(bf, pb.PowerSource.PACK, lambda: bf.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r30-fresh", verify_every=None)
    assert mf.voltage_untrusted is False and "voltage_untrusted" not in mf.report()

    # --- 1b) NEON-R29-1 Probe 1a / CARBON-R29-2 Probe 2a: live BENCH rolling _high_intervals 10-20 mV BE-alias dips ---
    b1a = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    m1a = pb.Monitor(b1a, pb.PowerSource.BENCH, lambda: b1a.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r30-1a", verify_every=None)
    s1a = make_safe(m1a, b1a)
    prelatch_cut(s1a.supervisor)
    for k in range(1, 12):  # 0.05..0.55 s at 38.60 V BE (51.35 V LE > 49.0 V)
        b1a.now = round(k * 0.05, 3)
        b1a.emit_be(38.60)
        s1a.command(None)
        assert m1a.voltage_untrusted is True and s1a.supervisor.battery_cut is not None
    assert len(m1a._high_intervals) > 0
    for dt_v, dip_be in ((0.60, 38.59), (0.65, 38.58)):  # 48.79 V LE (keeps _high_intervals) & 46.23 V LE (clears it)
        b1a.now = dt_v
        b1a.emit_be(dip_be)
        s1a.command(None)
        assert m1a.voltage_untrusted is True and m1a.latest is not None and m1a.latest.voltage_untrusted is True
        assert s1a.supervisor.battery_cut is not None

    # --- 1c) NEON-R29-1 Probe 1b / CARBON-R29-2 Probe 2b: post-restart BENCH _confirm_peak_high 20 mV BE-alias dip ---
    b1b = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    m1b = pb.Monitor(b1b, pb.PowerSource.BENCH, lambda: b1b.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r30-1b", verify_every=None)
    s1b = make_safe(m1b, b1b)
    b1b.now = 0.0
    b1b.emit(48.0)
    s1b.command(None)
    prelatch_cut(s1b.supervisor)
    b1b.now = 4.05  # > silence restart -> _setup_owed=True, _confirm_peak_high=51.35
    b1b.emit_be(38.60)
    s1b.command(None)
    assert m1b._confirm_peak_high == pytest.approx(51.35) and m1b.voltage_untrusted is True
    b1b.now = 4.10  # 20 mV dip -> 46.23 V LE BE-alias clears _high_volts_since while keeping _confirm_peak_high
    b1b.emit_be(38.58)
    s1b.command(None)
    assert m1b._confirm_peak_high == pytest.approx(51.35) and m1b.voltage_untrusted is True
    assert m1b.latest is not None and m1b.latest.voltage_untrusted is True
    assert s1b.supervisor.battery_cut is not None

    # --- 1d) CARBON-R29-1 (1a, 1b, 1c) + NEON-R29-2 + CARBON-R29-4 (PACK OOR + BusError + alias + Also: strip) ---
    # 1a: Unproven live PACK 0x0000 -> 38.58 V BE (46.23 V LE) preserves battery_cut
    bp1a = R30Board(volts=47.0, clamp=50.4, trip=40.0)
    mp1a = pb.Monitor(bp1a, pb.PowerSource.PACK, lambda: bp1a.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r30-p1a", verify_every=None)
    sp1a = make_safe(mp1a, bp1a)
    prelatch_cut(sp1a.supervisor)
    bp1a.now = 0.0
    bp1a.emit_be(38.58)
    sp1a.command(None)
    for k in range(1, 7):
        bp1a.now = round(k * 0.20, 3)
        bp1a.emit_raw(b"\x00\x00")
        sp1a.command(None)
        assert mp1a.voltage_untrusted is True
    bp1a.now = 1.40
    bp1a.emit_be(38.58)
    sp1a.command(None)
    assert mp1a.voltage_untrusted is True and sp1a.supervisor.battery_cut is not None

    # 1b / NEON-R29-2: Post-restart PACK 0x0000 & 0xFFFF + ENOBUFS persists _source_refused, keeps untrusted=True,
    # does NOT clear setup_error on a single 46.23 V / 46.0 V retry frame, and strips "Also:" after 0.80 s valid!
    for raw_tag, raw_b in (("0000", b"\x00\x00"), ("ffff", b"\xff\xff")):
        bp1b = R30Board(volts=46.0, clamp=50.4, trip=40.0)
        mp1b = pb.Monitor(bp1b, pb.PowerSource.PACK, lambda b=bp1b: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r30-p1b-{raw_tag}", verify_every=None)
        sp1b = make_safe(mp1b, bp1b)
        bp1b.now = 0.0
        bp1b.emit(46.0)
        sp1b.command(None)
        prelatch_cut(sp1b.supervisor)
        bp1b.fail_send = True
        bp1b.now = 4.00
        bp1b.emit_raw(raw_b)
        sp1b.command(None)
        assert mp1b._source_refused is not None and mp1b.voltage_untrusted is True
        assert mp1b.latest is not None and mp1b.latest.voltage_untrusted is True
        # 50 ms later: BE-alias 46.23 V AND < 0.8 s genuine 46.0 V MUST keep battery_cut latched
        bp1b.now = 4.05
        bp1b.emit_be(38.58)
        sp1b.command(None)
        assert mp1b.voltage_untrusted is True and sp1b.supervisor.battery_cut is not None
        # Continuous OOR across 4.10..4.95, then retry succeeds at t=5.00 on a single 46.0 V frame -> refusal MUST remain!
        for k in range(2, 20):
            bp1b.now = round(4.0 + k * 0.05, 3)
            bp1b.emit_raw(raw_b)
            sp1b.command(None)
        bp1b.fail_send = False
        bp1b.now = 5.00
        bp1b.emit(46.0)
        sp1b.command(None)
        assert mp1b._setup_owed is False and mp1b._source_refused is not None
        assert mp1b.setup_error is not None and mp1b.voltage_untrusted is True and sp1b.supervisor.battery_cut is not None

        # Variant: 0.80 s of valid 46.0 V during continuous ENOBUFS backoff strips the OOR refusal prefix, keeping ENOBUFS!
        bp1b2 = R30Board(volts=46.0, clamp=50.4, trip=40.0)
        mp1b2 = pb.Monitor(bp1b2, pb.PowerSource.PACK, lambda b=bp1b2: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r30-p1b2-{raw_tag}", verify_every=None)
        bp1b2.now = 0.0
        bp1b2.emit(46.0)
        mp1b2.poll()
        bp1b2.fail_send = True
        bp1b2.now = 4.00
        bp1b2.emit_raw(raw_b)
        mp1b2.poll()
        assert mp1b2._source_refused is not None and "Also:" in (mp1b2.setup_error or "")
        for k in range(1, 18):  # 4.05..4.85 (0.80 s of unbroken valid 46.0 V inside 1.0 s ENOBUFS backoff!)
            bp1b2.now = round(4.0 + k * 0.05, 3)
            bp1b2.emit(46.0)
            mp1b2.poll()
        assert mp1b2._source_refused is None and mp1b2._setup_owed is True
        assert mp1b2.setup_error is not None and "ENOBUFS" in mp1b2.setup_error
        assert "outside 15 to 70 V" not in mp1b2.setup_error and "Also:" not in mp1b2.setup_error

    # 1c: Post-restart PACK 0x0000 -> 0.80 s of 38.58 V BE (46.23 V LE) keeps cut latched & blocks stand; 50.4 V proves order
    bp1c = R30Board(volts=47.0, clamp=50.4, trip=40.0)
    mp1c = pb.Monitor(bp1c, pb.PowerSource.PACK, lambda: bp1c.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r30-p1c", verify_every=None)
    sp1c = make_safe(mp1c, bp1c)
    bp1c.now = 0.0
    bp1c.emit(47.0)
    sp1c.command(None)
    prelatch_cut(sp1c.supervisor)
    bp1c.now = 4.00
    bp1c.emit_raw(b"\x00\x00")
    sp1c.command(None)
    for k in range(1, 6):  # 4.20..5.00 (0.80 s of 38.58 V BE -> 46.23 V LE)
        bp1c.now = round(4.0 + k * 0.20, 3)
        bp1c.emit_be(38.58)
        sp1c.read()
        sp1c.command(None)
    assert mp1c._ever_saw_in_range_volts is False and mp1c.voltage_untrusted is True
    assert sp1c.supervisor.battery_cut is not None and sp1c.reset() is not None
    bp1c.now = 5.20  # genuine <H 50.4 V proves VOLTS_ORDER and clears cut
    bp1c.emit(50.4)
    sp1c.command(None)
    assert mp1c._ever_saw_in_range_volts is True and mp1c.voltage_untrusted is False
    assert sp1c.supervisor.battery_cut is None

    # --- 1e) OPUS-R29-1 (S7, S7c, S7d, S7e, S9): cross-stall, queried-restart, fresh-session, and S9 liveness ---
    # S7 (PACK) & S7e (BENCH): VOLTS_ORDER + cut latched -> 3.5 s USB stall -> 41.15 V BE (48.80 V LE) keeps cut & blocks stand
    for src, oc in ((pb.PowerSource.PACK, 40.0), (pb.PowerSource.BENCH, 20.0)):
        bs7 = R30Board(volts=48.0, clamp=pb.FULL_CHARGE[src], trip=oc, order=">")
        ms7 = pb.Monitor(bs7, src, lambda b=bs7: b.now, LIMITS.battery_timeout, query_after=LIMITS.battery_query_after, overcurrent=oc, state_file=tmp_path / f"r30-s7-{src.value}", verify_every=None)
        ss7 = make_safe(ms7, bs7)
        for k in range(1, 25):  # 1.20 s of 48.0 V BE (491.7 V LE) -> latches VOLTS_ORDER
            bs7.now = round(k * 0.05, 3)
            bs7.emit(48.0)
            ss7.command(None)
        assert ms7._oor_latched_volts == pytest.approx(491.7)
        prelatch_cut(ss7.supervisor)
        bs7.v = 41.15  # 48.80 V LE alias
        bs7.now = 5.00  # > 3.0 s USB stall wipes session latch
        bs7.emit()
        ss7.command(None)
        for k in range(1, 20):
            bs7.now = round(5.0 + k * 0.05, 3)
            bs7.emit()
            ss7.command(None)
            assert ms7.voltage_untrusted is True and ss7.supervisor.battery_cut is not None
        assert ms7.latest is not None
        assert ss7.supervisor.blocked(
            BatteryReading(ms7.latest.status.battery_voltage, ms7.latest.time),
            setup_error=ms7.report().get("setup_error"),
            key_cycle_owed=ms7.report().get("key_cycle_owed"),
            voltage_untrusted=bool(ms7.report().get("voltage_untrusted", False)),
        ) is not None

    # S7c: Fresh PACK session at 38.58 V BE (46.23 V LE) with no prior cut -> SafeRobot.reset() refuses stand!
    bs7c = R30Board(volts=38.58, clamp=50.4, trip=40.0, order=">")
    ms7c = pb.Monitor(bs7c, pb.PowerSource.PACK, lambda: bs7c.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r30-s7c", verify_every=None)
    ss7c = make_safe(ms7c, bs7c)
    bs7c.now = 0.05
    bs7c.emit()
    ss7c.read()
    ss7c.command(None)
    assert ms7c.voltage_untrusted is True
    ref_s7c = ss7c.reset()
    assert ref_s7c is not None and "VOLTS_ORDER" in ref_s7c and "38.6 V" in ref_s7c

    # S7d: Latched PACK + cut -> short reboot (auto_report=False) taking queried-restart path -> 41.15 V BE keeps cut!
    bs7d = R30Board(volts=48.0, clamp=50.4, trip=40.0, order=">")
    ms7d = pb.Monitor(bs7d, pb.PowerSource.PACK, lambda: bs7d.now, LIMITS.battery_timeout, query_after=LIMITS.battery_query_after, overcurrent=40.0, state_file=tmp_path / "r30-s7d", verify_every=None)
    ss7d = make_safe(ms7d, bs7d)
    for k in range(1, 25):
        bs7d.now = round(k * 0.05, 3)
        bs7d.emit(48.0)
        ss7d.command(None)
    assert ms7d._oor_latched_volts is not None
    prelatch_cut(ss7d.supervisor)
    # Reboot with auto_report=False at real 41.15 V (48.80 V LE alias)
    bs7d.v = 41.15
    bs7d.auto = False
    bs7d.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
    for k in range(1, 120):  # 1.25..7.20 s: two query_after (2.2 s) replies trigger queried restart!
        bs7d.now = round(1.20 + k * 0.05, 3)
        if bs7d.auto:
            bs7d.emit()
        ss7d.command(None)
        assert ss7d.supervisor.battery_cut is not None, f"S7d cleared cut at t={bs7d.now}!"
    assert ms7d.restarts == 1 and ms7d.voltage_untrusted is True

    # S9: Correct-order BENCH at 48.80 V alias -> 0.3 s 49.5 V non-alias braking spike -> 48.80 V drops voltage_untrusted!
    bs9 = R30Board(volts=48.80, clamp=48.0, trip=20.0)
    ms9 = pb.Monitor(bs9, pb.PowerSource.BENCH, lambda: bs9.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r30-s9", verify_every=None)
    bs9.now = 0.05
    bs9.emit(48.80)
    ms9.poll()
    assert ms9.voltage_untrusted is True and ms9.setup_error is None
    bs9.now = 0.10
    bs9.emit(49.5)  # non-alias proves <H!
    ms9.poll()
    bs9.now = 0.15
    bs9.emit(48.80)
    rep9 = ms9.poll()
    assert rep9 is not None and ms9._ever_saw_in_range_volts is True
    assert ms9.voltage_untrusted is False and rep9.voltage_untrusted is False

    # --- 2) NEON-R29-3: PACK 491.7 V restart + ENOBUFS clears _confirm_error & avoids duplicate VOLTS_ORDER ---
    bn3 = R30Board(volts=46.0, clamp=50.4, trip=40.0)
    mn3 = pb.Monitor(bn3, pb.PowerSource.PACK, lambda: bn3.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r30-n3", verify_every=None)
    bn3.now = 0.0
    bn3.emit(46.0)
    mn3.poll()
    bn3.fail_send = True
    bn3.now = 4.00
    bn3.emit_be(48.00)  # 491.7 V + ENOBUFS
    mn3.poll()
    assert mn3._confirm_error is None and mn3.setup_error is not None
    assert mn3.setup_error.count("Also:") == 1 and mn3.setup_error.count("VOLTS_ORDER") == 1
    assert "confirming" not in mn3.setup_error
    for k in range(1, 18):  # 0.85 s of 363.7 V (47.50 V BE) -> sustained latch inside ENOBUFS backoff
        bn3.now = round(4.0 + k * 0.05, 3)
        bn3.emit_be(47.50)
        mn3.poll()
    assert mn3._oor_latched_volts == pytest.approx(363.7) and mn3.setup_error is not None
    assert mn3.setup_error.count("Also:") == 1 and mn3.setup_error.count("VOLTS_ORDER") == 1
    assert "363.7 V" in mn3.setup_error and "491.7 V" not in mn3.setup_error and "ENOBUFS" in mn3.setup_error

    # --- 3) CARBON-R29-3: Post-refusal BENCH VOLTS_ORDER upgrade completes with 0.50 s auto-report spacing ---
    bc3 = R30Board(volts=38.70, clamp=48.0, trip=20.0, order=">")
    mc3 = pb.Monitor(bc3, pb.PowerSource.BENCH, lambda: bc3.now, LIMITS.battery_timeout, query_after=LIMITS.battery_query_after, overcurrent=20.0, state_file=tmp_path / "r30-c3", verify_every=None)
    bc3.now = 0.0
    bc3.emit_be(38.58)
    mc3.poll()
    for k in range(1, 6):  # 1.0 s of 38.60 V BE (51.35 V LE) -> refuses BENCH
        bc3.now = round(k * 0.20, 3)
        bc3.emit_be(38.60)
        mc3.poll()
    assert mc3._source_refused is not None and mc3._oor_latched_volts is None
    bc3.queries.clear()
    for k in range(1, 60):  # 0.50 s auto-report spacing (> 0.40 s) of 38.70 V BE (76.95 V LE above-range OOR)
        bc3.now = round(1.0 + k * 0.05, 3)
        if k % 10 == 0:
            bc3.emit_be(38.70)
        mc3.poll()
    assert len(bc3.queries) >= 3
    assert mc3._oor_latched_volts == pytest.approx(76.95)
    assert mc3.setup_error is not None and "VOLTS_ORDER" in mc3.setup_error

    # --- 4a) OPUS-R29-2 M30 (:2538) + M10 (:2336) + oor_recovering source guard: latched PACK & BENCH reboot detection ---
    for src, oc, clamp_init in (
        (pb.PowerSource.PACK, 40.0, 50.4),
        (pb.PowerSource.BENCH, 20.0, 48.0),
    ):
        bm30 = R30Board(volts=48.0, clamp=clamp_init, trip=oc)
        mm30 = pb.Monitor(bm30, src, lambda b=bm30: b.now, LIMITS.battery_timeout, query_after=LIMITS.battery_query_after, overcurrent=oc, state_file=tmp_path / f"r30-m30-{src.value}", verify_every=None)
        for k in range(1, 20):  # 0.95 s of 491.7 V -> latches VOLTS_ORDER
            bm30.now = round(k * 0.05, 3)
            bm30.emit_be(48.00)
            mm30.poll()
        assert mm30._oor_latched_volts == pytest.approx(491.7)
        # One more 491.7 V frame while ALREADY latched (kills M10 at :2336 if _confirm_oor_volts were re-armed!)
        bm30.now = 1.00
        bm30.emit_be(48.00)
        mm30.poll()
        assert mm30._confirm_oor_volts is None
        # Board reboots with auto_report=False and healthy 48.0 V (<H) in < silence
        bm30.auto = False
        bm30.v = 48.0
        bm30.params = {pb.Param.DISCHARGE_VOLTAGE: 60.0, pb.Param.OVERCURRENT: 80.0, pb.Param.REMOTE_CONTROL: 0}
        bm30.queries.clear()
        bm30.writes.clear()
        # No fast 0.20..0.45 s confirm queries while latched!
        for k in range(1, 15):  # 1.05..1.70 s (< query_after=2.2 s)
            bm30.now = round(1.0 + k * 0.05, 3)
            mm30.poll()
        assert bm30.queries == [], f"M30/M10 ({src.value}): spurious fast queries while latched: {bm30.queries}"
        # Continue through two query_after (2.2 s) replies -> detects reboot and restores config!
        for k in range(15, 160):  # 1.75..9.00 s
            bm30.now = round(1.0 + k * 0.05, 3)
            if bm30.auto:
                bm30.emit(48.0)
            mm30.poll()
        assert mm30.restarts >= 1 and mm30._oor_latched_volts is None
        assert bm30.params[pb.Param.OVERCURRENT] == pytest.approx(oc)
        assert bm30.params[pb.Param.DISCHARGE_VOLTAGE] == pytest.approx(clamp_init)

    # --- 4b) OPUS-R29-2 M19 (:2816 `if refused is None:`): BENCH alias confirm clears _confirm_low_since ---
    bm19 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm19 = pb.Monitor(bm19, pb.PowerSource.BENCH, lambda: bm19.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / "r30-m19", verify_every=10.0)
    for k in range(1, 19):  # 0.05..0.90 s of 46.23 V BE-alias -> confirms 0.80 s with refused=None, _ever_saw=False!
        bm19.now = round(k * 0.05, 3)
        bm19.emit_be(38.58)
        mm19.poll()
    assert mm19._setup_owed is False and mm19._ever_saw_in_range_volts is False
    assert mm19._confirm_low_since is None
    # 0.10 s later, verify mismatch arrives with 46.23 V -> MUST wait a fresh 0.80 s confirm window (not write at 1.00 s!)
    bm19.writes.clear()
    mm19._verify_reads[pb.Param.OVERCURRENT] = (20.0, 0.95)
    bm19.now = 1.00
    bm19.emit_be(38.58)
    bm19.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    mm19.poll()
    assert mm19._setup_owed is True
    assert [p for _, p, _ in bm19.writes if p is pb.Param.DISCHARGE_VOLTAGE] == []

    # --- 4c) OPUS-R29-2 M17 (:2487 `self._setup_send_error is None`) + live BENCH 0.0 V (:2486) ---
    bm17 = R30Board(volts=46.0, clamp=50.4, trip=40.0)
    mm17 = pb.Monitor(bm17, pb.PowerSource.PACK, lambda: bm17.now, LIMITS.battery_timeout, overcurrent=40.0, answered=False, state_file=tmp_path / "r30-m17", verify_every=None)
    bm17.fail_send = True
    bm17.now = 0.0
    bm17.emit_be(38.58)  # in-range alias -> refused=None, ENOBUFS sets _setup_send_error
    mm17.poll()
    assert mm17._source_refused is None and mm17._setup_owed is True
    bm17.now = 0.05
    bm17.emit_be(48.00)  # 491.7 V inside ENOBUFS backoff -> MUST NOT merge "confirming..." onto ENOBUFS!
    mm17.poll()
    assert mm17._confirm_error is None and mm17.setup_error is not None
    assert "ENOBUFS" in mm17.setup_error and "confirming" not in mm17.setup_error and "Also:" not in mm17.setup_error

    # Live unproven BENCH single 0.0 V frame MUST NOT emit "wrong VOLTS_ORDER" confirming text (kills dropping :2486)
    bm2486 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm2486 = pb.Monitor(bm2486, pb.PowerSource.BENCH, lambda: bm2486.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r30-2486", verify_every=None)
    bm2486.now = 0.0
    bm2486.emit_raw(b"\x00\x00")
    mm2486.poll()
    assert mm2486._confirm_oor_volts == pytest.approx(0.0) and mm2486.setup_error is None

    # --- 4d) CARBON-R30-3 + NEON-R29-4 M08 (:2025 `self._setup_send_error != prev_refused`) ---
    # 4d-i) CARBON-R30-3: _latch_bench_refusal() MUST preserve active BusError while _setup_owed=True and tx == 0!
    bm08 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm08 = pb.Monitor(bm08, pb.PowerSource.BENCH, lambda: bm08.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / "r30-m08", verify_every=None)
    bm08.fail_next_send = True
    bm08.now = 0.0
    bm08.emit_be(38.58)  # baseline fails at 0.0 -> _last_baseline=0.0
    mm08.poll()
    for k in range(1, 20):  # 0.05..0.95 s: start >49 V at t=0.30 so sustained latch lands at t=1.10!
        bm08.now = round(k * 0.05, 3)
        bm08.emit_be(38.58 if bm08.now < 0.30 else 38.60)
        mm08.poll()
    bm08.fail_next_send = True
    bm08.now = 1.00  # baseline retry fails at t=1.00 -> sets _last_setup=1.00!
    bm08.emit_be(38.60)
    mm08.poll()
    for t_step in (1.05, 1.10):
        bm08.now = t_step
        bm08.emit_be(38.60)
        mm08.poll()
    assert mm08._setup_owed is True and mm08._setup_send_error is not None
    assert "ENOBUFS" in mm08._setup_send_error and "Also:" in mm08._setup_send_error
    for k in range(1, 18):  # 1.15..1.95 s (0.80 s of 491.7 V strictly inside QUERY_EVERY < 2.00!)
        bm08.now = round(1.10 + k * 0.05, 3)
        bm08.emit_be(48.00)
        mm08.poll()
    assert mm08._oor_latched_volts == pytest.approx(491.7) and mm08.setup_error is not None
    assert "VOLTS_ORDER" in mm08.setup_error and "ENOBUFS" in mm08.setup_error
    assert "set power_source: pack" not in mm08.setup_error and mm08.setup_error.count("Also:") == 1
    # 4d-ii) M08 killer: once 50.4 V setup succeeded (_setup_send_error == prev_refused, NO ENOBUFS),
    #        VOLTS_ORDER upgrade replaces prev_refused cleanly with zero "Also:"!
    bm08_clean = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm08_clean = pb.Monitor(bm08_clean, pb.PowerSource.BENCH, lambda: bm08_clean.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r30-m08-clean", verify_every=None)
    for k in range(1, 18):  # 0.05..0.85 s of 51.35 V BE-alias -> latches 50.4 V and transmits cleanly!
        bm08_clean.now = round(k * 0.05, 3)
        bm08_clean.emit_be(38.60)
        mm08_clean.poll()
    assert mm08_clean._setup_owed is False and mm08_clean._setup_send_error == mm08_clean._source_refused
    for k in range(1, 18):  # 0.90..1.70 s of 491.7 V -> upgrades cleanly without "Also:"!
        bm08_clean.now = round(0.85 + k * 0.05, 3)
        bm08_clean.emit_be(48.00)
        mm08_clean.poll()
    assert mm08_clean._oor_latched_volts == pytest.approx(491.7) and mm08_clean.setup_error is not None
    assert "VOLTS_ORDER" in mm08_clean.setup_error
    assert "set power_source: pack" not in mm08_clean.setup_error and "Also:" not in mm08_clean.setup_error

    # --- 4e) NEON-R29-4 M12 (:2059 `_volts_order_explains(_confirm_oor_volts)` in _latch_sustained_bench_overvoltage) ---
    bm12 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm12 = pb.Monitor(bm12, pb.PowerSource.BENCH, lambda: bm12.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r30-m12", verify_every=None)
    bm12.now = 0.0
    bm12.emit_raw(b"\x00\x00")  # sets _confirm_oor_volts = 0.0 (NOT swap-explainable)
    mm12.poll()
    for k in range(1, 18):  # 0.85 s of 38.60 V BE (51.35 V LE > 49.0 V)
        bm12.now = round(k * 0.05, 3)
        bm12.emit_be(38.60)
        mm12.poll()
    assert mm12._ever_saw_in_range_volts is False and mm12._oor_latched_volts is None
    assert mm12.setup_error is not None and "VOLTS_ORDER" not in mm12.setup_error

    # --- 4f) NEON-R29-4 M13 / OPUS-R29-2 M25 (:2139 `not _ever_saw`) & NEON-R29-4 M14 (:2139 `_volts_order_explains`) ---
    # M13/M25: proven BENCH + verify mismatch + alternating 50.0 V / 491.7 V for 2.5 s -> combined non-VOLTS_ORDER message!
    bm13 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm13 = pb.Monitor(bm13, pb.PowerSource.BENCH, lambda: bm13.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r30-m13", verify_every=10.0)
    bm13.now = 0.0
    bm13.emit(48.0)  # proves <H
    mm13.poll()
    mm13._verify_reads[pb.Param.OVERCURRENT] = (20.0, 0.0)
    bm13.now = 0.05
    bm13.emit(50.0)
    bm13.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    mm13.poll()
    for k in range(2, 54):  # 0.10..2.65 s alternating 50.0 V & 491.7 V every 0.25 s
        bm13.now = round(k * 0.05, 3)
        if (k // 5) % 2 == 0:
            bm13.emit(50.0)
        else:
            bm13.emit_be(48.00)
        mm13.poll()
    assert mm13._ever_saw_in_range_volts is True and mm13._oor_latched_volts is None
    assert mm13.setup_error is not None and "VOLTS_ORDER" not in mm13.setup_error
    assert "Check both the supply/packs" in mm13.setup_error

    # M14: unproven BENCH (answered=False) + alternating 0x0000 & 38.60 V BE (51.35 V LE) for 2.5 s -> non-VOLTS_ORDER!
    bm14 = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mm14 = pb.Monitor(bm14, pb.PowerSource.BENCH, lambda: bm14.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / "r30-m14", verify_every=None)
    for k in range(1, 55):  # 0.05..2.70 s alternating 0x0000 & 51.35 V BE-alias every 0.25 s
        bm14.now = round(k * 0.05, 3)
        if (k // 5) % 2 == 0:
            bm14.emit_raw(b"\x00\x00")
        else:
            bm14.emit_be(38.60)
        mm14.poll()
    assert mm14._ever_saw_in_range_volts is False and mm14._oor_latched_volts is None
    assert mm14.setup_error is not None and "VOLTS_ORDER" not in mm14.setup_error
    assert "Check both the supply/packs" in mm14.setup_error

    # --- 4g) Proven BENCH _confirm_oor_volts keeps voltage_untrusted=True across < 0.8 s recovery (kills dropping :1878) ---
    bmv = R30Board(volts=48.0, clamp=48.0, trip=20.0)
    mmv = pb.Monitor(bmv, pb.PowerSource.BENCH, lambda: bmv.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r30-mv", verify_every=None)
    bmv.now = 0.0
    bmv.emit(48.0)  # proves <H
    mmv.poll()
    assert mmv._ever_saw_in_range_volts is True and mmv.voltage_untrusted is False
    bmv.now = 0.05
    bmv.emit_raw(b"\x00\x00")  # sets _confirm_oor_volts = 0.0
    mmv.poll()
    bmv.now = 0.10
    bmv.emit(48.0)  # < 0.8 s recovery: _ever_saw=True, _source_refused=None, ONLY _confirm_oor_volts keeps untrusted=True!
    rep_mv = mmv.poll()
    assert rep_mv is not None and mmv.voltage_untrusted is True and rep_mv.voltage_untrusted is True


def test_monitor_r31_sub15_oor_high_alias_buserror_and_mutant_killers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R31 root-cause regressions (OPUS-R30-1..3, CARBON-R30-1..4, NEON-R30-1..3):
    1. OPUS-R30-1 (A1, A1b, A1d, A2): real sub-15 V input frames decoded into VOLTS_RANGE never mark VOLTS_ORDER
       proven, never clear battery_cut, and never admit stand.
    2. CARBON-R30-1 ([1A], [1B], [1C]): proven BENCH sustained/hover OOR latch, proven BENCH post-refusal OOR,
       and proven live PACK OOR all hold voltage_untrusted=True across the OOR frame and < 0.80 s bounce frames
       until 0.80 s of unbroken in-range telemetry arrives (for both <= 49 V and > 49 V post-refusal BENCH).
    3. CARBON-R30-2: unproven VOLTS_ORDER high-swap aliases (> BENCH_MAX_INPUT, e.g. 51.38 V -> 46.28 V,
       56.50 V -> 46.30 V) refuse 48.0 V / 45.0 V across discharge_setting(), configure(), clamp_test(), and
       Monitor(PowerSource.BENCH) (both awaiting confirm and live), refuse Supervisor.blocked() from frame 1,
       latch safe 50.4 V at 2.40 s, and clear cleanly once non-alias frames prove VOLTS_ORDER or VOLTS_ORDER_VERIFIED.
    4. OPUS-R30-2: VOLTS_ORDER_VERIFIED=True starts sessions proven across start & restarts; sub-15 V starts/ramps
       (10.40 V, 12.90 V) never latch VOLTS_ORDER (B5); a single 20 ms glitch inside an alias band (46.30 V / 48.85 V)
       recovers within ~1 s without latching VOLTS_ORDER (B6); proven-order OOR recovery refuses without blaming
       VOLTS_ORDER (B4).
    5. CARBON-R30-3: _latch_bench_refusal() preserves active BusError while _setup_owed=True and tx == 0.
    6. Single-guard mutant killers for M28/P38 (:2755), W13 (:2318), W11 (:2282), M20/P14/PB_2254 (K1/K4),
       W06 (:2206), P20 (:2335), plus every new R31 guard."""
    import struct

    from lowlevel.bus import BusError
    from lowlevel.hardware import BatteryReading, MotorPowerReading
    from lowlevel.safety import LIMITS, SafeRobot, Supervisor
    from sim.world import SimRobot
    from spec.robot import STAND

    class R31Board:
        def __init__(
            self,
            *,
            volts: float = 48.0,
            clamp: float = 48.0,
            trip: float = 20.0,
            remote: int = 1,
            auto_report: bool = True,
            answer_queries: bool = True,
            order: str = "<",
        ) -> None:
            self.now = 0.0
            self.v = volts
            self.order = order
            self.auto = auto_report
            self.answer_queries = answer_queries
            self.fail_send = False
            self.fail_next_send = False
            self.rx: list[pb.Frame] = []
            self.tx: list[pb.Frame] = []
            self.queries: list[float] = []
            self.writes: list[tuple[float, pb.Param, float]] = []
            self.params: dict[pb.Param, float | int] = {
                pb.Param.DISCHARGE_VOLTAGE: clamp,
                pb.Param.OVERCURRENT: trip,
                pb.Param.REMOTE_CONTROL: remote,
            }

        def emit(self, volts: float | None = None) -> None:
            v = self.v if volts is None else volts
            if self.order == ">":
                self.emit_be(v)
            else:
                self.rx.append(pb.status_frame(pb.Status(v, v, 0.4, 25.0, True, ())))

        def emit_raw(self, b2: bytes) -> None:
            data = b2 + b2 + bytes([25]) + (1 << 22).to_bytes(3, "little")
            self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, data))

        def emit_be(self, volts: float) -> None:
            self.emit_raw(struct.pack(">H", round(volts * 100)))

        def send(self, frame: pb.Frame) -> None:
            if self.fail_send or self.fail_next_send:
                self.fail_next_send = False
                raise BusError("ENOBUFS")
            self.tx.append(frame)
            k = pb.Type((frame.can_id >> 24) & 0x1F)
            if k is pb.Type.QUERY:
                self.queries.append(round(self.now, 3))
                if self.answer_queries:
                    self.emit()
                return
            if k is pb.Type.AUTO_REPORT:
                self.auto = bool(frame.data[0])
            elif k is pb.Type.READ_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                self.rx.append(pb.param_reply_frame(p, self.params[p]))
            elif k is pb.Type.WRITE_PARAM:
                p = pb.Param(struct.unpack_from("<H", frame.data)[0])
                val = (
                    frame.data[4]
                    if p is pb.Param.REMOTE_CONTROL
                    else round(struct.unpack_from("<f", frame.data, 4)[0], 3)
                )
                self.params[p] = val
                self.writes.append((round(self.now, 3), p, float(val)))

        def receive(self) -> list[pb.Frame]:
            out, self.rx = self.rx, []
            return out

    def make_safe(mon: pb.Monitor, board: R31Board) -> SafeRobot:
        sim = SimRobot(body=STAND)
        monkeypatch.setattr(sim, "now", lambda: board.now)
        monkeypatch.setattr(
            sim,
            "battery",
            lambda: None if (rep := mon.poll()) is None else BatteryReading(rep.status.battery_voltage, rep.time),
        )
        monkeypatch.setattr(
            sim,
            "motor_power",
            lambda: None if (rep := mon.poll()) is None else MotorPowerReading(rep.status.motor_power_on, rep.time),
        )
        monkeypatch.setattr(sim, "board_report", mon.report)
        safe = SafeRobot(sim, LIMITS)
        safe.balancing = False
        safe.start()
        return safe

    def prelatch_cut(sup: Supervisor) -> None:
        sup.battery_cut_due(-100.0, BatteryReading(39.0, -100.0), voltage_untrusted=False)
        assert sup.battery_cut_due(-1.0, BatteryReading(39.0, -1.0), voltage_untrusted=False)
        assert sup.battery_cut is not None

    # --- 1) OPUS-R30-1: real sub-15 V input frames (12.90 -> 25.65, 13.00 -> 51.25, 10.40 -> 41.00) ---
    for sub15_alias in (25.65, 51.25, 41.00, 46.08):
        assert pb._is_volts_order_alias(sub15_alias) is True
    for non_alias in (48.00, 46.00, 49.00, 50.40):
        assert pb._is_volts_order_alias(non_alias) is False

    # A1: >H PACK, cut latched, 0.5 s of 491.7 V, 0.1 s dip to real 12.90 V (25.65 V LE), then 41.15 V & 38.58 V BE
    ba1 = R31Board(volts=48.0, clamp=50.4, trip=40.0, order=">")
    ma1 = pb.Monitor(ba1, pb.PowerSource.PACK, lambda: ba1.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-a1", verify_every=None)
    sa1 = make_safe(ma1, ba1)
    prelatch_cut(sa1.supervisor)
    for k in range(1, 26):  # 0.02..0.50 s of 48.0 V BE (491.7 V LE)
        ba1.now = round(k * 0.02, 3)
        ba1.emit_be(48.00)
        sa1.command(None)
    for k in range(1, 6):  # 0.10 s dip to real 12.90 V (25.65 V LE)
        ba1.now = round(0.50 + k * 0.02, 3)
        ba1.emit_be(12.90)
        sa1.command(None)
    assert ma1._ever_saw_in_range_volts is False and ma1.voltage_untrusted is True
    for real_be in (41.15, 38.58):
        for _k in range(1, 25):
            ba1.now = round(ba1.now + 0.02, 3)
            ba1.emit_be(real_be)
            sa1.read()
            sa1.command(None)
            assert sa1.supervisor.battery_cut is not None and sa1.reset() is not None

    # A1b: >H PACK opens on real 13.00 V (51.25 V LE), then flat 38.58 V (46.23 V LE) -> 0 admits on EVERY tick!
    ba1b = R31Board(volts=13.00, clamp=50.4, trip=40.0, order=">")
    ma1b = pb.Monitor(ba1b, pb.PowerSource.PACK, lambda: ba1b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-a1b", verify_every=None)
    sa1b = make_safe(ma1b, ba1b)
    for k in range(1, 15):
        ba1b.now = round(k * 0.02, 3)
        ba1b.emit_be(13.00 if k <= 5 else 38.58)
        sa1b.read()
        sa1b.command(None)
        assert ma1b._ever_saw_in_range_volts is False and ma1b.voltage_untrusted is True
        assert sa1b.reset() is not None

    # A1d & A2: 0x0000 -> real 10.40 V (41.00 V LE) -> 41.15 V BE keeps cut; BENCH 12.90 V hiccup still blames VOLTS_ORDER
    ba2 = R31Board(volts=48.0, clamp=48.0, trip=20.0, order=">")
    ma2 = pb.Monitor(ba2, pb.PowerSource.BENCH, lambda: ba2.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-a2", verify_every=None)
    for k in range(1, 6):
        ba2.now = round(k * 0.02, 3)
        ba2.emit_be(12.90)  # 25.65 V LE
        ma2.poll()
    assert ma2._ever_saw_in_range_volts is False
    for k in range(1, 20):
        ba2.now = round(0.10 + k * 0.05, 3)
        ba2.emit_be(48.00)  # 491.7 V LE
        ma2.poll()
    assert ma2.setup_error is not None and "VOLTS_ORDER" in ma2.setup_error

    # --- 2) CARBON-R30-1 ([1A], [1B], [1C]): proven BENCH & PACK OOR hold voltage_untrusted across latch & bounces ---
    # [1A] Proven BENCH sustained 0.80 s OOR & 2.40 s hover OOR keep voltage_untrusted=True across latch & 1-frame bounce
    for hover_mode in (False, True):
        b1a = R31Board(volts=48.0, clamp=48.0, trip=20.0)
        m1a = pb.Monitor(b1a, pb.PowerSource.BENCH, lambda b=b1a: b.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / f"r31-c1a-{hover_mode}", verify_every=None)
        sup1a = Supervisor(LIMITS)
        sup1a.battery_cut = "latched cut"
        b1a.now = 0.0
        b1a.emit(48.0)  # proves <H
        m1a.poll()
        if not hover_mode:
            for k in range(1, 18):  # 0.05..0.85 s continuous 0x0000 -> latches at 0.85 s
                b1a.now = round(k * 0.05, 3)
                b1a.emit_raw(b"\x00\x00")
                r = m1a.poll()
                assert r is not None and m1a.voltage_untrusted is True and r.voltage_untrusted is True
            t_end = 0.85
        else:
            for k in range(1, 52):  # 0.05..2.55 s alternating 0.25 s 0x0000 / 0.25 s 48.0 V -> hover latch at 2.45 s
                b1a.now = round(k * 0.05, 3)
                if (k - 1) % 10 < 5:
                    b1a.emit_raw(b"\x00\x00")
                else:
                    b1a.emit(48.0)
                r = m1a.poll()
                assert r is not None and m1a.voltage_untrusted is True and r.voltage_untrusted is True
            t_end = 2.55
        assert m1a._source_refused is not None and m1a._confirm_oor_volts == pytest.approx(0.0)
        # 50 ms later: 1-frame 44.0 V bounce MUST keep voltage_untrusted=True and battery_cut latched!
        b1a.now = round(t_end + 0.05, 3)
        b1a.emit(44.0)
        r_bnc = m1a.poll()
        assert r_bnc is not None and m1a.voltage_untrusted is True and r_bnc.voltage_untrusted is True
        sup1a.battery_cut_due(b1a.now, BatteryReading(r_bnc.status.battery_voltage, r_bnc.time), voltage_untrusted=r_bnc.voltage_untrusted)
        assert sup1a.battery_cut == "latched cut"
        # Full 0.80 s of unbroken in-range telemetry (even 50.0 V > BENCH_MAX_INPUT!) clears OOR recovery cleanly
        for k in range(1, 17):
            b1a.now = round(t_end + 0.05 + k * 0.05, 3)
            b1a.emit(50.0 if hover_mode else 44.0)
            r_rec = m1a.poll()
        assert r_rec is not None and m1a._confirm_oor_volts is None and m1a._source_refused is not None
        assert m1a.voltage_untrusted is False and r_rec.voltage_untrusted is False

    # [1B] Proven BENCH post-refusal (after 50.0 V refusal) OOR sets voltage_untrusted=True on the OOR frame & bounce
    b1b = R31Board(volts=50.0, clamp=48.0, trip=20.0)
    m1b = pb.Monitor(b1b, pb.PowerSource.BENCH, lambda: b1b.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-c1b", verify_every=None)
    sup1b = Supervisor(LIMITS)
    for k in range(20):
        b1b.now = round(k * 0.05, 3)
        b1b.emit(50.0)
        m1b.poll()
    assert m1b._source_refused is not None and m1b.voltage_untrusted is False
    sup1b.battery_cut = "latched cut"
    b1b.now = 1.00
    b1b.emit_raw(b"\x00\x00")
    r_oor_b = m1b.poll()
    assert r_oor_b is not None and r_oor_b.voltage_untrusted is True
    b1b.now = 1.05
    b1b.emit(44.0)
    r_bnc_b = m1b.poll()
    assert r_bnc_b is not None and r_bnc_b.voltage_untrusted is True
    sup1b.battery_cut_due(b1b.now, BatteryReading(r_bnc_b.status.battery_voltage, r_bnc_b.time), voltage_untrusted=r_bnc_b.voltage_untrusted)
    assert sup1b.battery_cut == "latched cut"
    for k in range(1, 17):
        b1b.now = round(1.05 + k * 0.05, 3)
        b1b.emit(44.0)
        r_done_b = m1b.poll()
    assert r_done_b is not None and r_done_b.voltage_untrusted is False and m1b._source_refused is not None

    # [1C] Proven live PACK 0xFFFF / 0x0000 OOR sets voltage_untrusted=True and requires 0.80 s valid recovery
    for raw_tag, raw_b in (("ffff", b"\xff\xff"), ("0000", b"\x00\x00")):
        b1c = R31Board(volts=48.0, clamp=50.4, trip=40.0)
        m1c = pb.Monitor(b1c, pb.PowerSource.PACK, lambda b=b1c: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r31-c1c-{raw_tag}", verify_every=None)
        sup1c = Supervisor(LIMITS)
        b1c.now = 0.0
        b1c.emit(48.0)
        m1c.poll()
        sup1c.battery_cut = "latched cut"
        b1c.now = 0.05
        b1c.emit_raw(raw_b)
        r_oor_c = m1c.poll()
        assert r_oor_c is not None and r_oor_c.voltage_untrusted is True and m1c.voltage_untrusted is True
        b1c.now = 0.10
        b1c.emit(44.0)
        r_bnc_c = m1c.poll()
        assert r_bnc_c is not None and r_bnc_c.voltage_untrusted is True
        sup1c.battery_cut_due(b1c.now, BatteryReading(r_bnc_c.status.battery_voltage, r_bnc_c.time), voltage_untrusted=r_bnc_c.voltage_untrusted)
        assert sup1c.battery_cut == "latched cut"
        for k in range(1, 17):  # 0.15..0.90 (0.80 s unbroken 44.0 V)
            b1c.now = round(0.10 + k * 0.05, 3)
            b1c.emit(44.0)
            r_done_c = m1c.poll()
        assert r_done_c is not None and r_done_c.voltage_untrusted is False
        sup1c.battery_cut_due(b1c.now, BatteryReading(r_done_c.status.battery_voltage, r_done_c.time), voltage_untrusted=r_done_c.voltage_untrusted)
        assert sup1c.battery_cut is None

    # --- 3) CARBON-R30-2: unproven high-swap aliases (> BENCH_MAX_INPUT, 51.38 V -> 46.28 V, 56.50 V -> 46.30 V) ---
    assert pb._is_bench_high_swap_alias(float("nan")) is False
    assert pb._is_bench_high_swap_alias(0.0) is False
    assert pb._is_bench_high_swap_alias(51.40) is False  # > BENCH_MAX_INPUT (0x1414) handled by > BENCH_MAX_INPUT path
    assert pb._is_bench_high_swap_alias(46.28) is True and pb._is_bench_high_swap_alias(48.80) is False
    for alias_le, real_be in ((46.28, 51.38), (46.30, 56.50)):
        fc, ref = pb.discharge_setting(pb.PowerSource.BENCH, alias_le)
        assert fc == pytest.approx(50.4) and ref is not None and "VOLTS_ORDER" in ref and f"{real_be:.1f} V" in ref
        # configure() writes 50.4 V (NEVER 48.0 V) and raises PowerSetupRefused
        b_cfg = R31Board(volts=real_be, clamp=50.4, trip=20.0, order=">")
        with pytest.raises(pb.PowerSetupRefused, match="VOLTS_ORDER"):
            pb.configure(b_cfg, pb.PowerSource.BENCH, lambda b=b_cfg: b.now, lambda dt, b=b_cfg: setattr(b, "now", b.now + dt), overcurrent=20.0, state_file=tmp_path / f"r31-cfg-{alias_le}")
        assert [v for _, p, v in b_cfg.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
        # clamp_test() writes NOTHING (NEVER 45.0 V) and raises PowerSetupRefused
        b_ct = R31Board(volts=real_be, clamp=50.4, trip=20.0, order=">")
        with pytest.raises(pb.PowerSetupRefused, match="VOLTS_ORDER"):
            pb.clamp_test(b_ct, lambda b=b_ct: b.now, lambda dt, b=b_ct: setattr(b, "now", b.now + dt), state_file=tmp_path / f"r31-ct-{alias_le}")
        assert b_ct.writes == []
        # Monitor(PowerSource.BENCH, answered=False): baseline sent, NEVER writes 48.0 V, blocked from frame 1, latches 50.4 V at 2.4 s
        b_m2 = R31Board(volts=real_be, clamp=48.0, trip=20.0, order=">")
        m_m2 = pb.Monitor(b_m2, pb.PowerSource.BENCH, lambda b=b_m2: b.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / f"r31-m2-{alias_le}", verify_every=None)
        sup_m2 = Supervisor(LIMITS)
        for k in range(1, 22):  # 0.05..1.05 s (> 0.80 s)
            b_m2.now = round(k * 0.05, 3)
            b_m2.emit_be(real_be)
            r_m2 = m_m2.poll()
            assert r_m2 is not None and m_m2.voltage_untrusted is True and m_m2.setup_error is not None
            assert sup_m2.blocked(
                BatteryReading(r_m2.status.battery_voltage, r_m2.time),
                setup_error=m_m2.report()["setup_error"],
                voltage_untrusted=r_m2.voltage_untrusted,
            ) is not None
        assert [v for _, p, v in b_m2.writes if p is pb.Param.DISCHARGE_VOLTAGE] == []
        assert [v for _, p, v in b_m2.writes if p is pb.Param.OVERCURRENT] == [pytest.approx(20.0)]
        # Lower alias 46.23 V cannot clear _confirm_high_alias_volts; continuing to 2.45 s latches 50.4 V!
        for k in range(22, 52):
            b_m2.now = round(k * 0.05, 3)
            b_m2.emit_be(38.58 if k % 3 == 0 else real_be)
            m_m2.poll()
        assert m_m2._source_refused is not None and "VOLTS_ORDER" in m_m2._source_refused
        assert [v for _, p, v in b_m2.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # Live BENCH (answered=True) on 51.38 V BE (46.28 V LE) sets _confirm_error from frame 1, queries at 0.5 s spacing,
    # latches 50.4 V at 2.4 s; OR clears immediately when genuine 48.0 V proves <H!
    b_live_hi = R31Board(volts=51.38, clamp=48.0, trip=20.0, order=">")
    m_live_hi = pb.Monitor(b_live_hi, pb.PowerSource.BENCH, lambda: b_live_hi.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r31-live-hi", verify_every=None)
    b_live_hi.now = 0.05
    b_live_hi.emit_be(51.38)
    m_live_hi.poll()
    assert m_live_hi._confirm_high_alias_volts == pytest.approx(46.28)
    assert m_live_hi.setup_error is not None and "VOLTS_ORDER" in m_live_hi.setup_error and "51.4 V" in m_live_hi.setup_error
    for k in range(2, 60):  # 0.50 s auto-report spacing triggers fast queries and latches 50.4 V
        b_live_hi.now = round(k * 0.05, 3)
        if k % 10 == 0:
            b_live_hi.emit_be(51.38)
        m_live_hi.poll()
    assert len(b_live_hi.queries) >= 3 and m_live_hi._source_refused is not None
    assert [v for _, p, v in b_live_hi.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]
    # Clearing via non-alias 48.0 V before 2.4 s
    b_hi_ok = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    m_hi_ok = pb.Monitor(b_hi_ok, pb.PowerSource.BENCH, lambda: b_hi_ok.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r31-hi-ok", verify_every=None)
    for k in range(1, 10):
        b_hi_ok.now = round(k * 0.05, 3)
        b_hi_ok.emit(46.28)
        m_hi_ok.poll()
    assert m_hi_ok._confirm_high_alias_volts == pytest.approx(46.28) and m_hi_ok._confirm_elapsed > 0.0
    b_hi_ok.now = 0.50
    b_hi_ok.emit(48.0)  # proves <H -> clears _confirm_high_alias_volts & _confirm_elapsed!
    m_hi_ok.poll()
    assert m_hi_ok._confirm_high_alias_volts is None and m_hi_ok._confirm_elapsed == pytest.approx(0.0)
    assert m_hi_ok.setup_error is None and m_hi_ok.voltage_untrusted is False
    # Same-batch [status(46.28 V), verify_mismatch] does NOT arm _confirm_low_since (kills :2374 guard)
    b_sb = R31Board(volts=46.28, clamp=48.0, trip=20.0)
    m_sb = pb.Monitor(b_sb, pb.PowerSource.BENCH, lambda: b_sb.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r31-sb", verify_every=10.0)
    m_sb._verify_reads[pb.Param.OVERCURRENT] = (20.0, 0.0)
    b_sb.now = 0.05
    b_sb.emit(46.28)
    b_sb.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    m_sb.poll()
    assert m_sb._setup_owed is True and m_sb._confirm_high_alias_volts == pytest.approx(46.28) and m_sb._confirm_low_since is None
    # Proven-session BENCH restart (_recheck_source=True): 48.0 V proves <H, then 0.80 s of 46.28 V writes 48.0 V!
    b_pr = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    m_pr = pb.Monitor(b_pr, pb.PowerSource.BENCH, lambda: b_pr.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r31-pr", verify_every=None)
    b_pr.now = 0.0
    b_pr.emit(48.0)
    m_pr.poll()
    b_pr.now = 4.0  # > silence restart -> _recheck_source=True
    b_pr.emit(48.0)  # proves <H in this session!
    m_pr.poll()
    for k in range(1, 18):  # 4.05..4.85: 0.80 s of 46.28 V while _ever_saw=True -> writes 48.0 V (kills :2758!)
        b_pr.now = round(4.0 + k * 0.05, 3)
        b_pr.emit(46.28)
        m_pr.poll()
    assert m_pr.setup_error is None and m_pr._source_refused is None
    assert [v for _, p, v in b_pr.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(48.0)]

    # --- 4) OPUS-R30-2: VOLTS_ORDER_VERIFIED, B4, B5 (sub-15 V start/ramp), B6 (single glitch in alias band) ---
    with monkeypatch.context() as mp:
        mp.setattr(pb, "VOLTS_ORDER_VERIFIED", True)
        assert pb.discharge_setting(pb.PowerSource.BENCH, 46.28) == (pytest.approx(48.0), None)
        bv = R31Board(volts=46.20, clamp=50.4, trip=40.0)
        mv = pb.Monitor(bv, pb.PowerSource.PACK, lambda: bv.now, LIMITS.battery_timeout, overcurrent=40.0, answered=True, state_file=tmp_path / "r31-ver", verify_every=None)
        sv = make_safe(mv, bv)
        bv.now = 0.05
        bv.emit(46.20)
        sv.read()
        sv.command(None)
        assert mv._ever_saw_in_range_volts is True and mv.voltage_untrusted is False and sv.reset() is None
        # Survives > silence restart too!
        bv.now = 5.00
        bv.emit(46.20)
        sv.read()
        sv.command(None)
        assert mv._ever_saw_in_range_volts is True and mv.voltage_untrusted is False and sv.reset() is None

    # B4: proven BENCH + 0x0000 glitch + 46.20 V -> refusal names OOR recovery, NEVER VOLTS_ORDER!
    bb4 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    mb4 = pb.Monitor(bb4, pb.PowerSource.BENCH, lambda: bb4.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-b4", verify_every=None)
    sb4 = make_safe(mb4, bb4)
    bb4.now = 0.0
    bb4.emit(48.0)
    sb4.command(None)
    bb4.now = 0.05
    bb4.emit_raw(b"\x00\x00")
    sb4.command(None)
    bb4.now = 0.10
    bb4.emit(46.20)
    sb4.read()
    sb4.command(None)
    assert mb4.report().get("voltage_untrusted_reason") is not None
    ref_b4 = sb4.reset()
    assert ref_b4 is not None and "out-of-range" in ref_b4 and "VOLTS_ORDER" not in ref_b4

    # B5: unverified <H PACK whose first 1.0 s is 10.40 V (or 12.90 V), then 48.00 V -> never latches VOLTS_ORDER, ends admitted!
    for start_sub15 in (10.40, 12.90):
        bf1 = R31Board(volts=48.0, clamp=50.4, trip=40.0)
        mf1 = pb.Monitor(bf1, pb.PowerSource.PACK, lambda b=bf1: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r31-f1-{start_sub15}", verify_every=None)
        sf1 = make_safe(mf1, bf1)
        for k in range(1, 22):  # 0.05..1.05 s at real 10.40 V / 12.90 V
            bf1.now = round(k * 0.05, 3)
            bf1.emit(start_sub15)
            sf1.command(None)
        assert mf1._oor_latched_volts is None and "VOLTS_ORDER" not in (mf1.setup_error or "")
        for k in range(1, 22):  # 1.10..2.10 s at real 48.00 V
            bf1.now = round(1.05 + k * 0.05, 3)
            bf1.emit(48.0)
            sf1.read()
            sf1.command(None)
        assert mf1._oor_latched_volts is None and mf1._ever_saw_in_range_volts is True
        assert mf1.voltage_untrusted is False and mf1.setup_error is None and sf1.reset() is None

    # B6: on an unverified PACK resting in an alias band (46.30 V / 48.85 V):
    # - a non-latching 20 ms glitch (0.00 V / 12.85 V) recovers in 0.80 s without latching;
    # - a latching (> 70 V swap-explainable 363.7 V) reading followed only by alias frames MUST NOT be wiped by
    #   alias frames (R33 NEON-R32-1 / CARBON-R32-2) and latches at 2.4 s, whereas once VOLTS_ORDER_VERIFIED=True
    #   (or a non-alias frame proves <H) a 20 ms 363.7 V glitch recovers in 0.80 s without latching.
    for rest_v in (46.30, 48.85):
        bk38 = R31Board(volts=rest_v, clamp=50.4, trip=40.0)
        mk38 = pb.Monitor(bk38, pb.PowerSource.PACK, lambda b=bk38: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r31-b6-nonlatch-{rest_v}", verify_every=None)
        sk38 = make_safe(mk38, bk38)
        for k in range(1, 25):  # 0.02..0.48 s resting at alias
            bk38.now = round(k * 0.02, 3)
            bk38.emit(rest_v)
            sk38.read()
            sk38.command(None)
        assert sk38.reset() is None
        bk38.now = 0.50
        bk38.emit_raw(b"\x05\x05")  # single 20 ms non-latching 12.85 V glitch
        sk38.command(None)
        assert sk38.reset() is not None
        for k in range(1, 60):  # 0.52..1.68 s resting at alias
            bk38.now = round(0.50 + k * 0.02, 3)
            bk38.emit(rest_v)
            sk38.read()
            sk38.command(None)
            if bk38.now >= 1.35:
                assert mk38._confirm_oor_volts is None and mk38.setup_error is None
        assert mk38._oor_latched_volts is None and sk38.reset() is None

        # Verified session (VOLTS_ORDER_VERIFIED=True): single 20 ms 363.7 V glitch in alias band recovers in 0.80 s!
        with monkeypatch.context() as mp:
            mp.setattr(pb, "VOLTS_ORDER_VERIFIED", True)
            bkv = R31Board(volts=rest_v, clamp=50.4, trip=40.0)
            mkv = pb.Monitor(bkv, pb.PowerSource.PACK, lambda b=bkv: b.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / f"r31-b6-ver-{rest_v}", verify_every=None)
            skv = make_safe(mkv, bkv)
            bkv.now = 0.50
            bkv.emit_be(47.50)  # single 20 ms 363.7 V glitch
            skv.command(None)
            assert skv.reset() is not None
            for k in range(1, 60):
                bkv.now = round(0.50 + k * 0.02, 3)
                bkv.emit(rest_v)
                skv.read()
                skv.command(None)
                if bkv.now >= 1.35:
                    assert mkv._confirm_oor_volts is None and mkv.setup_error is None
            assert mkv._oor_latched_volts is None and skv.reset() is None

    # --- 5) CARBON-R30-3: jammed BENCH bus (tx == 0) preserves ENOBUFS across _latch_bench_refusal() ---
    b3 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    b3.fail_send = True
    m3 = pb.Monitor(b3, pb.PowerSource.BENCH, lambda: b3.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / "r31-c3", verify_every=None)
    b3.now = 0.0
    b3.emit(48.0)
    m3.poll()
    for k in range(1, 23):
        b3.now = round(k * 0.05, 3)
        b3.emit(48.0) if b3.now < 0.30 else b3.emit_raw(b"\x00\x00")
        m3.poll()
    for ts in (1.60, 2.00, 3.00):
        b3.now = ts
        m3.poll()
    assert len(b3.tx) == 0 and m3._setup_owed is True
    assert m3.setup_error is not None and "ENOBUFS" in m3.setup_error and "0.0 V" in m3.setup_error
    # Once bus recovers and status arrives, _set_up_again() transmits 50.4 V and clears ENOBUFS suffix!
    b3.fail_send = False
    b3.now = 3.05
    b3.emit_raw(b"\x00\x00")
    m3.poll()
    assert m3._setup_owed is False and m3.setup_error is not None and "ENOBUFS" not in m3.setup_error

    # --- 6) Remaining R30 single-guard mutant killers: M28/P38, W13, W11, M20/P14/PB_2254 (K1/K4), W06, P20 ---
    # 6a) M28 / P38 (:2755): PACK BusError on alias 46.23 V -> 635.05 V OOR during backoff -> retry on 46.23 V (< 0.8 s)
    bm28 = R31Board(volts=46.0, clamp=50.4, trip=40.0)
    mm28 = pb.Monitor(bm28, pb.PowerSource.PACK, lambda: bm28.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-m28", verify_every=None)
    bm28.fail_next_send = True
    bm28.now = 5.0
    bm28.emit_be(38.58)  # 46.23 V alias + ENOBUFS
    mm28.poll()
    bm28.now = 5.5
    bm28.emit_be(46.00)  # 635.05 V swap-explainable OOR during backoff
    mm28.poll()
    bm28.now = 6.05  # >= QUERY_EVERY, < 0.80 s after 635.05 V -> MUST refuse with VOLTS_ORDER!
    bm28.emit_be(38.58)
    mm28.poll()
    assert mm28._setup_owed is False and mm28._source_refused is not None
    assert mm28.setup_error is not None and "VOLTS_ORDER" in mm28.setup_error and "635.0 V" in mm28.setup_error
    # Proven PACK counterpart: kills dropping `not self._ever_saw_in_range_volts` at :2755!
    bm28p = R31Board(volts=46.0, clamp=50.4, trip=40.0)
    mm28p = pb.Monitor(bm28p, pb.PowerSource.PACK, lambda: bm28p.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-m28p", verify_every=None)
    bm28p.fail_next_send = True
    bm28p.now = 5.0
    bm28p.emit(46.0)  # proves <H + ENOBUFS
    mm28p.poll()
    bm28p.now = 5.5
    bm28p.emit_be(46.00)  # 635.05 V OOR glitch on already-proven board
    mm28p.poll()
    bm28p.now = 6.05
    bm28p.emit(46.0)
    mm28p.poll()
    assert mm28p._setup_owed is False and mm28p._source_refused is None and mm28p.setup_error is None

    # 6b) W13 (:2318): live BENCH clears 0.0 V OOR over 0.80 s of 48.0 V, then verify mismatch at 1.3 MUST wait fresh 0.80 s!
    bw13 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    mw13 = pb.Monitor(bw13, pb.PowerSource.BENCH, lambda: bw13.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-w13", verify_every=10.0)
    bw13.now = 0.0
    bw13.emit(48.0)
    mw13.poll()
    bw13.now = 0.35
    bw13.emit_raw(b"\x00\x00")
    mw13.poll()
    for k in range(17):  # 0.40..1.20 s (0.80 s of 48.0 V clears OOR and MUST reset _confirm_low_since = None!)
        bw13.now = round(0.40 + k * 0.05, 3)
        bw13.emit(48.0)
        mw13.poll()
    assert mw13._confirm_oor_volts is None and mw13._confirm_low_since is None
    mw13._verify_reads[pb.Param.OVERCURRENT] = (20.0, 1.25)
    bw13.now = 1.30
    bw13.emit(48.0)
    bw13.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    mw13.poll()
    assert mw13._setup_owed is True and mw13.resetups == 0 and mw13._confirm_low_since == pytest.approx(1.30)

    # 6c) W11 (:2282): live BENCH 0.2 s 50.0 V braking bump -> 2.6 s 48.0 V -> verify mismatch MUST NOT latch false 50.4 V!
    bw11 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    mw11 = pb.Monitor(bw11, pb.PowerSource.BENCH, lambda: bw11.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-w11", verify_every=10.0)
    bw11.now = 0.0
    bw11.emit(48.0)
    mw11.poll()
    for k in range(1, 5):  # 0.05..0.20 s live braking bump
        bw11.now = round(k * 0.05, 3)
        bw11.emit(50.0)
        mw11.poll()
    assert mw11._confirm_peak_high is None
    for k in range(5, 58):  # 0.25..2.85 s settled at 48.0 V (> 2.4 s)
        bw11.now = round(k * 0.05, 3)
        bw11.emit(48.0)
        mw11.poll()
    mw11._verify_reads[pb.Param.OVERCURRENT] = (20.0, 2.90)
    bw11.now = 2.95
    bw11.rx.append(pb.param_reply_frame(pb.Param.OVERCURRENT, 80.0))
    mw11.poll()
    bw11.now = 3.00
    bw11.emit(48.0)
    mw11.poll()
    assert mw11._source_refused is None and mw11._confirm_peak_high is None
    assert mw11._confirm_elapsed == pytest.approx(0.0) and mw11._setup_owed is True

    # 6d) M20 / P14 / PB_2254 (K1 vs K4): unproven BENCH 0x0000 + 46.20 V recovers without refusal; 491.7 V + 46.20 V refuses!
    bk1 = R31Board(volts=46.20, clamp=48.0, trip=20.0)
    mk1 = pb.Monitor(bk1, pb.PowerSource.BENCH, lambda: bk1.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-k1", verify_every=None)
    sk1 = make_safe(mk1, bk1)
    for k in range(1, 105):  # 0.05..5.20 s: 0.10 s 0x0000, then flat 46.20 V (swap 30.90 V <= 49.0 V)
        bk1.now = round(k * 0.05, 3)
        if bk1.now <= 0.10:
            bk1.emit_raw(b"\x00\x00")
        else:
            bk1.emit(46.20)
        sk1.read()
        sk1.command(None)
        if bk1.now == 1.00:
            assert mk1._confirm_oor_volts is None
    assert mk1._source_refused is None and bk1.writes == []
    ref_k1 = sk1.reset()
    assert ref_k1 is not None and "30.9 V" in ref_k1 and "CAN link" not in ref_k1

    bk4 = R31Board(volts=46.20, clamp=48.0, trip=20.0)
    mk4 = pb.Monitor(bk4, pb.PowerSource.BENCH, lambda: bk4.now, LIMITS.battery_timeout, overcurrent=20.0, state_file=tmp_path / "r31-k4", verify_every=None)
    for k in range(1, 60):  # 0.05..2.95 s: 0.10 s 491.7 V, then flat 46.20 V -> MUST refuse & write 50.4 V!
        bk4.now = round(k * 0.05, 3)
        if bk4.now <= 0.10:
            bk4.emit_be(48.00)
        else:
            bk4.emit(46.20)
        mk4.poll()
    assert mk4._source_refused is not None and "VOLTS_ORDER" in mk4._source_refused
    assert [v for _, p, v in bk4.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]

    # 6e) W06 (:2206): clear_verify_reads=True on gap > silence lets immediate re-setup run despite recent verify read!
    bw06 = R31Board(volts=48.0, clamp=50.4, trip=40.0)
    mw06 = pb.Monitor(bw06, pb.PowerSource.PACK, lambda: bw06.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-w06", verify_every=2.9)
    bw06.now = 0.0
    bw06.emit(48.0)
    mw06.poll()
    bw06.now = 2.9  # <= silence=3.0 -> sends periodic verify reads
    mw06.poll()
    assert pb.Param.DISCHARGE_VOLTAGE in mw06._verify_reads
    bw06.rx.clear()  # drop replies from dead board
    bw06.now = 3.1  # gap=3.1 > silence=3.0, verify age 0.2 s < READ_REPLY_TIMEOUT=1.0 s!
    bw06.emit(48.0)
    mw06.poll()
    assert mw06.restarts == 1 and mw06._setup_owed is False and not mw06._verify_reads

    # 6f) P20 (:2335): two distinct swap-explainable OOR values in one window + trailing 0.0 V quote the FIRST value!
    bp20 = R31Board(volts=48.0, clamp=50.4, trip=40.0)
    mp20 = pb.Monitor(bp20, pb.PowerSource.PACK, lambda: bp20.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-p20", verify_every=None)
    for k in range(1, 18):  # 0.05..0.85 s
        bp20.now = round(k * 0.05, 3)
        if k <= 4:
            bp20.emit_be(48.00)  # 491.7 V first!
        elif k <= 16:
            bp20.emit_be(47.50)  # 363.7 V second
        else:
            bp20.emit_raw(b"\x00\x00")  # trailing 0.0 V triggers _sustained_oor_volts -> must pick 491.7 V!
        mp20.poll()
    assert mp20._oor_latched_volts == pytest.approx(491.7)
    assert mp20.setup_error is not None and "491.7 V" in mp20.setup_error and "363.7 V" not in mp20.setup_error

    # 6g) New R31 mutant killers (PB_37a/b, PB_40, PB_49, PB_56):
    # PB_37a & PB_37b: clearing _confirm_high_alias_volts via 48.0 V MUST NOT wipe _confirm_elapsed while
    # _confirm_oor_volts OR _confirm_peak_high is still active!
    for kind in ("oor", "peak"):
        b37 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
        m37 = pb.Monitor(b37, pb.PowerSource.BENCH, lambda b=b37: b.now, LIMITS.battery_timeout, overcurrent=20.0, answered=False, state_file=tmp_path / f"r31-p37-{kind}", verify_every=None)
        b37.now = 0.05
        if kind == "oor":
            b37.emit_raw(b"\x00\x00")
        else:
            b37.emit_be(38.60)  # 51.35 V alias > 49.0 V -> sets _confirm_peak_high without proving <H!
        m37.poll()
        b37.now = 0.25
        b37.emit(46.28)  # sets _confirm_high_alias_volts=46.28, _confirm_elapsed=0.20
        m37.poll()
        assert m37._confirm_high_alias_volts == pytest.approx(46.28) and m37._confirm_elapsed == pytest.approx(0.20)
        b37.now = 0.45
        b37.emit(48.0)  # proves <H, clears _confirm_high_alias_volts, MUST keep _confirm_elapsed == 0.40!
        m37.poll()
        assert m37._confirm_high_alias_volts is None and m37._confirm_elapsed == pytest.approx(0.40)

    # PB_40: post-refusal unproven BENCH seeing 46.28 V MUST NOT arm _confirm_high_alias_volts or merge _confirm_error!
    b40 = R31Board(volts=48.0, clamp=48.0, trip=20.0)
    m40 = pb.Monitor(b40, pb.PowerSource.BENCH, lambda: b40.now, LIMITS.battery_timeout, overcurrent=20.0, answered=True, state_file=tmp_path / "r31-p40", verify_every=None)
    for k in range(1, 20):  # 0.95 s 0x0000 -> refuses BENCH with _ever_saw=False
        b40.now = round(k * 0.05, 3)
        b40.emit_raw(b"\x00\x00")
        m40.poll()
    assert m40._source_refused is not None and m40._ever_saw_in_range_volts is False
    b40.now = 1.00
    b40.emit(46.28)
    m40.poll()
    assert m40._confirm_high_alias_volts is None and m40._confirm_error is None

    # PB_49: unproven PACK hovering 0.30 s 0x0000 / 0.30 s 46.23 V alias for 2.6 s MUST NOT latch _oor_latched_volts!
    b49 = R31Board(volts=46.0, clamp=50.4, trip=40.0)
    m49 = pb.Monitor(b49, pb.PowerSource.PACK, lambda: b49.now, LIMITS.battery_timeout, overcurrent=40.0, answered=True, state_file=tmp_path / "r31-p49", verify_every=None)
    for k in range(1, 55):  # 0.05..2.70 s (> 2.40 s)
        b49.now = round(k * 0.05, 3)
        if (k - 1) % 12 < 6:
            b49.emit_raw(b"\x00\x00")
        else:
            b49.emit(46.23)
        m49.poll()
    assert m49._oor_latched_volts is None and m49._confirm_elapsed >= pb.BENCH_CONFIRM_TIMEOUT - 1e-9

    # PB_56: unproven PACK BusError on 46.23 V + 0x0000 during backoff + retry on 46.23 V MUST NOT set _source_refused!
    b56 = R31Board(volts=46.0, clamp=50.4, trip=40.0)
    m56 = pb.Monitor(b56, pb.PowerSource.PACK, lambda: b56.now, LIMITS.battery_timeout, overcurrent=40.0, state_file=tmp_path / "r31-p56", verify_every=None)
    b56.fail_next_send = True
    b56.now = 5.0
    b56.emit(46.23)
    m56.poll()
    b56.now = 5.5
    b56.emit_raw(b"\x00\x00")
    m56.poll()
    b56.now = 6.05
    b56.emit(46.23)
    m56.poll()
    assert m56._setup_owed is False and m56._source_refused is None and m56.setup_error is None
    assert m56._confirm_oor_volts == pytest.approx(0.0) and m56.voltage_untrusted is True

    # PB_36: once _oor_latched_volts is latched, a subsequent non-alias 48.0 V frame MUST NOT set
    # _ever_saw_in_range_volts=True or drop voltage_untrusted to False!
    bp20.now = 0.90
    bp20.emit(48.0)
    rep_p36 = mp20.poll()
    assert rep_p36 is not None and rep_p36.status.battery_voltage == pytest.approx(491.7)
    assert mp20._ever_saw_in_range_volts is False and mp20.voltage_untrusted is True


class _R32Board:
    """Minimal power-board bus harness for focused R32 regression and mutant-killer tests."""

    def __init__(self, volts: float = 48.0, clamp: float = 48.0, trip: float = 20.0) -> None:
        self.now = 0.0
        self.volts = volts
        self.params: dict[pb.Param, float | int] = {
            pb.Param.DISCHARGE_VOLTAGE: clamp,
            pb.Param.OVERCURRENT: trip,
            pb.Param.REMOTE_CONTROL: 1,
        }
        self.rx: list[pb.Frame] = []
        self.tx: list[pb.Frame] = []
        self.writes: list[tuple[float, pb.Param, float]] = []

    def emit(self, volts: float, *, motor_power: bool = True) -> None:
        self.rx.append(pb.status_frame(pb.Status(volts, volts, 0.0, 25.0, motor_power, ())))

    def emit_be(self, real_volts: float, *, motor_power: bool = True) -> None:
        b2 = struct.pack(">H", round(real_volts * 100))
        fault_bits = (1 << 22) if motor_power else 0
        self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, b2 + b2 + bytes([25]) + fault_bits.to_bytes(3, "little")))

    def emit_raw(self, b2: bytes, *, motor_power: bool = True) -> None:
        fault_bits = (1 << 22) if motor_power else 0
        self.rx.append(pb.Frame((pb.Type.STATUS << 24) | pb.HOST_ID, b2 + b2 + bytes([25]) + fault_bits.to_bytes(3, "little")))

    def send(self, frame: pb.Frame) -> None:
        self.tx.append(frame)
        kind = (frame.can_id >> 24) & 0x1F
        if kind == pb.Type.QUERY:
            self.emit(self.volts)
        elif kind == pb.Type.READ_PARAM:
            param = pb.Param(struct.unpack_from("<H", frame.data)[0])
            val = self.params[param]
            self.rx.append(pb.param_reply_frame(param, val))
        elif kind == pb.Type.WRITE_PARAM:
            param = pb.Param(struct.unpack_from("<H", frame.data)[0])
            val = struct.unpack_from("<f", frame.data, 4)[0]
            self.params[param] = val
            self.writes.append((self.now, param, val))

    def receive(self) -> list[pb.Frame]:
        out, self.rx = self.rx, []
        return out

    def sleep(self, dt: float) -> None:
        self.now += dt


def _r32_make_safe(monkeypatch: pytest.MonkeyPatch, mon: pb.Monitor, board: _R32Board) -> SafeRobot:
    from sim.world import SimRobot
    from spec.robot import STAND

    sim = SimRobot(body=STAND)
    monkeypatch.setattr(sim, "now", lambda: board.now)
    monkeypatch.setattr(
        sim, "battery", lambda: None if (r := mon.poll()) is None else BatteryReading(r.status.battery_voltage, r.time)
    )
    monkeypatch.setattr(
        sim, "motor_power", lambda: None if (r := mon.poll()) is None else MotorPowerReading(r.status.motor_power_on, r.time)
    )
    monkeypatch.setattr(sim, "board_report", mon.report)
    safe = SafeRobot(sim, LIMITS)
    safe.balancing = False
    safe.start()
    return safe


def test_r32_power_on_and_clear_faults_refuse_unproven_low_swap_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """R32 NEON-R31-1 / CARBON-R31-1 / OPUS-R31-1: power_on() and clear_faults() refuse all 187 < 43.2 V
    big-endian flat-pack & sub-15 V byte-swap aliases while VOLTS_ORDER_VERIFIED is False."""
    from sysid import bench

    assert pb.VOLTS_ORDER_VERIFIED is False
    refused_count = 0
    for raw_be in range(0, 4320):
        raw_le = ((raw_be & 0xFF) << 8) | (raw_be >> 8)
        v_le = raw_le / 100.0
        if pb.PACK_LOW <= v_le <= pb.VOLTS_RANGE[1]:
            refused_count += 1
            b = _R32Board(volts=v_le)
            with pytest.raises(pb.PackLow) as exc:
                pb.power_on(b, lambda b=b: b.now, b.sleep, stops_released=lambda: True, channel="can4")
            msg = str(exc.value)
            assert "VOLTS_ORDER" in msg and "docs/build.md, C2" in msg and "power-raw --channel can4" in msg
            assert f"{raw_be / 100.0:.1f} V" in msg
            assert [f for f in b.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []
    assert refused_count == 187

    # clear_faults() forwards volts_order_verified and refuses flat-pack & sub-15 V aliases by default
    for v_le, _real_be in ((46.23, 38.58), (48.80, 41.15), (51.25, 13.00), (46.08, 0.18)):
        b = _R32Board(volts=v_le)
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
            pb.clear_faults(b, lambda b=b: b.now, b.sleep, stops_released=lambda: True, channel="can9")
        assert [f for f in b.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []
        # Explicit volts_order_verified=True allows energizing motor power
        b_ok = _R32Board(volts=v_le)
        pb.clear_faults(
            b_ok, lambda b=b_ok: b.now, b_ok.sleep, stops_released=lambda: True, volts_order_verified=True
        )
        assert len([f for f in b_ok.tx if (f.can_id >> 24) == pb.Type.CONTROL]) == 1

    # Non-alias 48.00 V and 43.30 V pass with VOLTS_ORDER_VERIFIED=False; 46.23 V passes when module flag is True
    for ok_v in (48.00, 43.30, 48.83):
        b = _R32Board(volts=ok_v)
        pb.power_on(b, lambda b=b: b.now, b.sleep, stops_released=lambda: True)
        assert len([f for f in b.tx if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
    with monkeypatch.context() as mp:
        mp.setattr(pb, "VOLTS_ORDER_VERIFIED", True)
        b_mod = _R32Board(volts=46.23)
        pb.power_on(b_mod, lambda: b_mod.now, b_mod.sleep, stops_released=lambda: True)
        assert len([f for f in b_mod.tx if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
        # Explicit volts_order_verified=False overrides module True
        b_ov = _R32Board(volts=46.23)
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
            pb.power_on(b_ov, lambda: b_ov.now, b_ov.sleep, stops_released=lambda: True, volts_order_verified=False)

    # sysid.bench.switch_on() preserves fail-closed PackLow -> SystemExit with zero CONTROL frames sent
    b_cli = _R32Board(volts=46.23)
    monkeypatch.setattr(bench, "stop_check", lambda port, no_bridge: (lambda: True, lambda: None))
    monkeypatch.setattr(bench.time, "monotonic", lambda: b_cli.now)
    monkeypatch.setattr(bench.time, "sleep", b_cli.sleep)
    with pytest.raises(SystemExit, match="refused, nothing sent:.*VOLTS_ORDER"):
        bench.switch_on(b_cli, "/dev/null", True, clear_faults=True, channel="can4")
    assert [f for f in b_cli.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []


def test_r32_unproven_monitor_oor_recovery_preserves_reason_and_blocks_stand_monotonically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R32 NEON-R31-2 / CARBON-R31-2: Monitor.report() separates voltage_untrusted_reason (active OOR recovery)
    from volts_order_unproven so untrusted alias frames cannot bypass the 0.80 s OOR recovery stand block."""
    # Both PACK and live BENCH: 0x0000 / 0xFFFF / 12.85 V -> alias >= 43.2 V swap MUST stay blocked for 0.80 s
    for src, oor_bytes, v_after in (
        (pb.PowerSource.PACK, b"\x00\x00", 48.83),
        (pb.PowerSource.PACK, b"\xff\xff", 46.27),
        (pb.PowerSource.PACK, b"\x05\x05", 46.26),  # 12.85 V sub-15 V OOR -> byte-symmetric 46.26 V
        (pb.PowerSource.PACK, b"\x00\x00", 43.69),
        (pb.PowerSource.PACK, b"\x00\x00", 46.28),
        (pb.PowerSource.BENCH, b"\x00\x00", 48.83),
        (pb.PowerSource.BENCH, b"\xff\xff", 46.27),
        (pb.PowerSource.BENCH, b"\x00\x00", 48.00),
    ):
        b = _R32Board(volts=v_after, clamp=pb.FULL_CHARGE[src], trip=20.0)
        m = pb.Monitor(
            b, src, lambda b=b: b.now, LIMITS.battery_timeout, overcurrent=20.0,
            answered=True, state_file=tmp_path / f"r32-oor-{src.value}-{v_after}", verify_every=None,
        )
        safe = _r32_make_safe(monkeypatch, m, b)
        b.now = 0.05
        b.emit_raw(oor_bytes)
        safe.command(None)
        b.now = 0.10
        b.emit(v_after)
        safe.read()
        safe.command(None)
        rep = m.report()
        assert rep.get("voltage_untrusted") is True
        assert rep.get("voltage_untrusted_reason") is not None and "out-of-range" in rep["voltage_untrusted_reason"]
        if pb._is_volts_order_alias(v_after):
            assert rep.get("volts_order_unproven") is True
        else:
            assert "volts_order_unproven" not in rep
        ref = safe.reset()
        assert ref is not None and "out-of-range" in ref and safe.supervisor.mode == Mode.DAMPING
        # After 0.80 s of unbroken in-range telemetry (0.10..0.90 s), OOR recovery clears and stand admits
        for k in range(1, 17):
            b.now = round(0.10 + k * 0.05, 3)
            b.emit(v_after)
            safe.read()
            safe.command(None)
        assert m._confirm_oor_volts is None and "voltage_untrusted_reason" not in m.report()
        assert safe.reset() is None and safe.supervisor.mode == Mode.RUNNING

    # Unproven PACK with active OOR recovery + flat-pack alias 46.23 V (swap 38.58 < 43.2) STILL names VOLTS_ORDER!
    bf = _R32Board(volts=46.23, clamp=50.4, trip=40.0)
    mf = pb.Monitor(
        bf, pb.PowerSource.PACK, lambda: bf.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=True, state_file=tmp_path / "r32-oor-flat", verify_every=None,
    )
    safef = _r32_make_safe(monkeypatch, mf, bf)
    bf.now = 0.05
    bf.emit_raw(b"\x00\x00")
    safef.command(None)
    bf.now = 0.10
    bf.emit(46.23)
    safef.read()
    safef.command(None)
    repf = mf.report()
    assert repf.get("voltage_untrusted_reason") is not None and repf.get("volts_order_unproven") is True
    ref_flat = safef.reset()
    assert ref_flat is not None and "VOLTS_ORDER" in ref_flat and "38.6 V" in ref_flat

    # Latched battery_cut + unproven PACK + 0.00 V -> 48.83 V names active OOR recovery during 0.80 s,
    # then transitions cleanly to the alias-band message after 0.80 s (NEON-R31-2 + CARBON-R31-2)
    bc = _R32Board(volts=48.83, clamp=50.4, trip=40.0)
    mc = pb.Monitor(
        bc, pb.PowerSource.PACK, lambda: bc.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=True, state_file=tmp_path / "r32-oor-cut", verify_every=None,
    )
    safec = _r32_make_safe(monkeypatch, mc, bc)
    safec.supervisor.battery_cut = "latched battery cut"
    bc.now = 0.05
    bc.emit_raw(b"\x00\x00")
    safec.command(None)
    bc.now = 0.10
    bc.emit(48.83)
    safec.read()
    safec.command(None)
    msg_during = safec.reset()
    assert msg_during is not None and "recent out-of-range" in msg_during
    for k in range(1, 17):
        bc.now = round(0.10 + k * 0.05, 3)
        bc.emit(48.83)
        safec.read()
        safec.command(None)
    msg_after = safec.reset()
    assert msg_after is not None and "alias band before VOLTS_ORDER is confirmed" in msg_after
    assert "byte-swapped 48.8 V" not in msg_after


def test_r32_live_bench_oor_recovery_uses_volts_range_and_tolerates_brief_braking_bumps(tmp_path: Path) -> None:
    """R32 CARBON-R31-3: live Monitor(BENCH) recovers _confirm_oor_volts over 0.80 s of unbroken in-range
    VOLTS_RANGE telemetry without overwriting 48.0 V -> 50.4 V on normal < 0.80 s arm-braking bumps."""
    state_file = tmp_path / "r32-bench-bump-state"
    b = _R32Board(volts=48.0, clamp=48.0, trip=20.0)
    m = pb.Monitor(
        b, pb.PowerSource.BENCH, lambda: b.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=state_file, verify_every=None,
    )
    b.now = 0.0
    b.emit(48.0)
    m.poll()
    b.now = 0.05
    b.emit_raw(b"\x00\x00")
    m.poll()
    assert m._confirm_oor_volts == pytest.approx(0.0) and m.voltage_untrusted is True
    # 0.10..2.60 s: 48.0 V with brief 50 ms 49.2 V arm-braking bumps every 0.60 s
    for k in range(1, 51):
        b.now = round(0.05 + k * 0.05, 3)
        b.emit(49.2 if k % 12 == 6 else 48.0)
        m.poll()
        if b.now == 0.90:
            assert m._confirm_oor_volts is None and m.voltage_untrusted is False
    assert b.writes == []
    assert m.setup_error is None and m._source_refused is None and m.key_cycle_owed is None
    assert not state_file.exists()

    # Pending _setup_owed=True BENCH MUST still require <= 49.0 V for 0.80 s before writing 48.0 V
    bp = _R32Board(volts=48.0, clamp=58.0, trip=20.0)
    mp = pb.Monitor(
        bp, pb.PowerSource.BENCH, lambda: bp.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=False, state_file=tmp_path / "r32-bench-pending-state", verify_every=None,
    )
    bp.now = 0.0
    bp.emit(48.0)
    mp.poll()
    bp.now = 0.05
    bp.emit_raw(b"\x00\x00")
    mp.poll()
    for k in range(1, 18):  # 0.10..0.90 s with a 49.2 V bump at 0.50 s -> must NOT clear _confirm_oor_volts yet!
        bp.now = round(0.05 + k * 0.05, 3)
        bp.emit(49.2 if bp.now == 0.50 else 48.0)
        mp.poll()
    assert mp._setup_owed is True and mp._confirm_oor_volts is not None
    assert [v for _, p, v in bp.writes if p is pb.Param.DISCHARGE_VOLTAGE] == []

    # Proven live BENCH: 48.0 V -> 491.7 V glitch -> 0.80 s of 46.20 V alias MUST recover (kills dropping not _ever_saw)
    bpr = _R32Board(volts=48.0, clamp=48.0, trip=20.0)
    mpr = pb.Monitor(
        bpr, pb.PowerSource.BENCH, lambda: bpr.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r32-bench-proven-alias-rec", verify_every=None,
    )
    bpr.now = 0.0
    bpr.emit(48.0)
    mpr.poll()
    bpr.now = 0.05
    bpr.emit_be(48.00)  # 491.7 V glitch on already-proven board
    mpr.poll()
    for k in range(1, 18):  # 0.10..0.90 s of 46.20 V alias
        bpr.now = round(0.05 + k * 0.05, 3)
        bpr.emit(46.20)
        mpr.poll()
    assert mpr._confirm_oor_volts is None and mpr._source_refused is None and bpr.writes == []

    # Unproven live BENCH: 0.0 V glitch -> 46.28 V high-swap alias -> 46.20 V MUST stay blocked and latch 50.4 V at 2.4 s
    bha = _R32Board(volts=46.28, clamp=48.0, trip=20.0)
    mha = pb.Monitor(
        bha, pb.PowerSource.BENCH, lambda: bha.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r32-bench-live-ha-oor", verify_every=None,
    )
    bha.now = 0.05
    bha.emit_raw(b"\x00\x00")
    mha.poll()
    bha.now = 0.10
    bha.emit(46.28)
    mha.poll()
    for k in range(2, 55):  # 0.15..2.75 s of 46.20 V alias while _confirm_high_alias_volts is still set
        bha.now = round(0.05 + k * 0.05, 3)
        bha.emit(46.20)
        mha.poll()
    assert mha._source_refused is not None
    assert [v for _, p, v in bha.writes if p is pb.Param.DISCHARGE_VOLTAGE] == [pytest.approx(50.4)]


def test_r32_high_swap_alias_confirm_error_formats_alias_and_current_voltage(tmp_path: Path) -> None:
    """R32 NEON-R31-3 & PB_38: _confirm_error in both awaiting_confirm (answered=False) and live BENCH
    (answered=True) cites _confirm_high_alias_volts alongside its swap and appends '(currently ...)' only on change."""
    # awaiting_confirm branch (kills PB_38 at lowlevel/powerboard.py:2530)
    ba = _R32Board(volts=46.30, clamp=58.0, trip=20.0)
    ma = pb.Monitor(
        ba, pb.PowerSource.BENCH, lambda: ba.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=False, state_file=tmp_path / "r32-ha-await", verify_every=None,
    )
    ba.now = 0.05
    ba.emit(46.30)  # swap 56.50 V
    ma.poll()
    assert ma.setup_error is not None
    assert "input read 46.3 V after silence, which matches a byte-swapped 56.5 V input" in ma.setup_error
    assert "before writing the 48.0 V bench clamp" in ma.setup_error
    assert "currently" not in ma.setup_error
    ba.now = 0.10
    ba.emit(25.65)  # different alias <= 49.0 V
    ma.poll()
    assert ma.setup_error is not None
    assert "input read 46.3 V after silence (currently 25.6 V), which matches a byte-swapped 56.5 V input" in ma.setup_error
    assert "25.6 V after silence, which matches" not in ma.setup_error

    # live BENCH branch (answered=True)
    for follow_v, expected_cur in ((46.28, None), (48.66, "48.7 V"), (0.00, "0.0 V"), (655.35, "655.4 V")):
        bl = _R32Board(volts=46.28, clamp=48.0, trip=20.0)
        ml = pb.Monitor(
            bl, pb.PowerSource.BENCH, lambda b=bl: b.now, LIMITS.battery_timeout, overcurrent=20.0,
            answered=True, state_file=tmp_path / f"r32-ha-live-{follow_v}", verify_every=None,
        )
        bl.now = 0.05
        bl.emit(46.28)  # swap 51.38 V
        ml.poll()
        if follow_v != 46.28:
            bl.now = 0.10
            if follow_v == 0.00:
                bl.emit_raw(b"\x00\x00")
            elif follow_v == 655.35:
                bl.emit_raw(b"\xff\xff")
            else:
                bl.emit(follow_v)
            ml.poll()
        assert ml.setup_error is not None
        assert "byte-swapped 51.4 V input" in ml.setup_error
        if expected_cur is None:
            assert "input read 46.3 V, which matches" in ml.setup_error
            assert "currently" not in ml.setup_error
        else:
            assert f"input read 46.3 V (currently {expected_cur}), which matches" in ml.setup_error


def test_r32_powerboard_r30_r31_mutant_killers(tmp_path: Path) -> None:
    """R32 CARBON-R31-4: kill remaining R30/R31 powerboard guard mutants and pin latched_raw_volts lifecycle."""
    import math

    # 0) Direct helper range boundary checks (kills PB_M04 / OOR/NaN guard on _is_volts_order_alias)
    assert not pb._is_volts_order_alias(0.0)
    assert not pb._is_volts_order_alias(491.7)
    assert not pb._is_volts_order_alias(math.nan)

    # 1) Kills powerboard.py:2106 ([AND->True] not self._ever_saw_in_range_volts in _latch_sustained_bench_overvoltage):
    #    Proven BENCH (_setup_owed=True): 48.0 V -> single 491.7 V glitch -> 0.80 s of 50.2 V MUST report fitted pack,
    #    NOT VOLTS_ORDER, and keep _oor_latched_volts is None!
    bp = _R32Board(volts=48.0, clamp=58.0, trip=20.0)
    mp = pb.Monitor(
        bp, pb.PowerSource.BENCH, lambda: bp.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=False, state_file=tmp_path / "r32-mk-2106", verify_every=None,
    )
    bp.now = 0.05
    bp.emit(48.0)  # proves <H (_ever_saw_in_range_volts=True)
    mp.poll()
    bp.now = 0.10
    bp.emit_be(48.00)  # 491.7 V glitch sets _confirm_oor_volts=491.7 while _setup_owed=True
    mp.poll()
    assert mp._ever_saw_in_range_volts is True and mp._confirm_oor_volts == pytest.approx(491.7)
    for k in range(1, 18):  # 0.15..0.95 s continuous 50.2 V -> sustained overvoltage latch
        bp.now = round(0.10 + k * 0.05, 3)
        bp.emit(50.2)
        mp.poll()
    assert mp._source_refused is not None and "a pack is fitted" in mp._source_refused
    assert "VOLTS_ORDER" not in mp._source_refused and mp._oor_latched_volts is None

    # 2) Kills powerboard.py:2147 (both conjuncts in _record_confirm_oor):
    #    491.7 V first + trailing 0.0 V, 12.85 V, and second latching 363.7 V MUST preserve _confirm_oor_volts == 491.7;
    #    0.0 V first + trailing non-latching 12.85 V MUST preserve 0.0 V, then latching 491.7 V MUST upgrade!
    br1 = _R32Board(volts=48.0, clamp=48.0, trip=20.0)
    mr1 = pb.Monitor(
        br1, pb.PowerSource.BENCH, lambda: br1.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r32-mk-2147a", verify_every=None,
    )
    br1.now = 0.05
    br1.emit_be(48.00)  # 491.7 V (latching)
    mr1.poll()
    br1.now = 0.10
    br1.emit_raw(b"\x00\x00")  # 0.0 V (non-latching)
    mr1.poll()
    br1.now = 0.15
    br1.emit_raw(b"\x05\x05")  # 12.85 V (non-latching)
    mr1.poll()
    br1.now = 0.20
    br1.emit_be(47.50)  # 363.7 V (second latching OOR -> must NOT overwrite first latching 491.7 V!)
    mr1.poll()
    assert mr1._confirm_oor_volts == pytest.approx(491.7)

    br2 = _R32Board(volts=48.0, clamp=48.0, trip=20.0)
    mr2 = pb.Monitor(
        br2, pb.PowerSource.BENCH, lambda: br2.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r32-mk-2147b", verify_every=None,
    )
    br2.now = 0.05
    br2.emit_raw(b"\x00\x00")
    mr2.poll()
    br2.now = 0.10
    br2.emit_raw(b"\x05\x05")  # second non-latching OOR -> must NOT overwrite 0.0 V!
    mr2.poll()
    assert mr2._confirm_oor_volts == pytest.approx(0.0)
    br2.now = 0.15
    br2.emit_be(48.00)  # latching OOR -> upgrades from 0.0 V to 491.7 V!
    mr2.poll()
    assert mr2._confirm_oor_volts == pytest.approx(491.7)

    # 3) Already-sent BENCH high-alias refusal upgraded via _latch_volts_order_oor cleanly replaces setup_error
    bu = _R32Board(volts=46.28, clamp=48.0, trip=20.0)
    mu = pb.Monitor(
        bu, pb.PowerSource.BENCH, lambda: bu.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r32-mk-upgrade", verify_every=None,
    )
    for k in range(1, 52):  # 0.05..2.55 s of 46.28 V -> hover timeout latches and sends 50.4 V cleanly
        bu.now = round(k * 0.05, 3)
        bu.emit(46.28)
        mu.poll()
    assert mu._setup_owed is False and mu._source_refused is not None and "51.4 V" in mu._source_refused
    for k in range(1, 18):  # 2.60..3.40 s of 491.7 V -> upgrades to session VOLTS_ORDER latch
        bu.now = round(2.55 + k * 0.05, 3)
        bu.emit_be(48.00)
        mu.poll()
    assert mu._oor_latched_volts == pytest.approx(491.7)
    assert mu.setup_error is not None and "491.7 V" in mu.setup_error and "Also:" not in mu.setup_error
    # Latched Monitor exposes latched_raw_volts on in-range frame, clears on OOR frame & on restart
    bu.now = 3.45
    bu.emit(38.45)
    rep_in = mu.poll()
    assert rep_in is not None and rep_in.status.battery_voltage == pytest.approx(491.7)
    assert mu.report().get("latched_raw_volts") == pytest.approx(38.45)
    bu.now = 3.50
    bu.emit_be(39.00)  # 153.75 V OOR
    mu.poll()
    assert "latched_raw_volts" not in mu.report()
    bu.now = 3.55
    bu.emit(38.45)
    mu.poll()
    assert mu.report().get("latched_raw_volts") == pytest.approx(38.45)
    bu.now = 8.00  # > silence restart clears latch & latched_raw_volts
    bu.emit(48.0)
    mu.poll()
    assert mu._oor_latched_volts is None and "latched_raw_volts" not in mu.report()


def test_r33_oor_alias_guard_blocks_pack_and_post_refusal_bench_wipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R33 NEON-R32-1 / CARBON-R32-2: byte-swap alias frames NEVER wipe unlatched _volts_order_latch_oor evidence,
    setup_error, or _source_refused on PACK or post-refusal BENCH while VOLTS_ORDER is unproven; non-latching OOR
    and proven boards still recover in 0.80 s."""
    # A1: PACK live (VOLTS_ORDER_VERIFIED=False): 0.40 s of 46.40 V BE (82.10 V LE) -> 48.82 V LE (46.27 V BE alias)
    # MUST NOT wipe _confirm_oor_volts or admit stand; latches _oor_latched_volts = 82.10 V at 2.4 s!
    ba1 = _R32Board(volts=48.82, clamp=50.4, trip=40.0)
    ma1 = pb.Monitor(
        ba1, pb.PowerSource.PACK, lambda: ba1.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=True, state_file=tmp_path / "r33-a1", verify_every=None,
    )
    sa1 = _r32_make_safe(monkeypatch, ma1, ba1)
    for k in range(1, 9):  # 0.05..0.40 s of 46.40 V BE -> 82.10 V LE
        ba1.now = round(k * 0.05, 3)
        ba1.emit_be(46.40)
        sa1.read()
        sa1.command(None)
    assert ma1._confirm_oor_volts == pytest.approx(82.1) and ma1._ever_saw_in_range_volts is False
    assert ma1.setup_error is not None and sa1.reset() is not None and sa1.supervisor.mode == Mode.DAMPING
    for k in range(1, 20):  # 0.45..1.40 s (> 0.80 s) of 48.82 V LE alias
        ba1.now = round(0.40 + k * 0.05, 3)
        ba1.emit_be(46.27)
        sa1.read()
        sa1.command(None)
    assert ma1._confirm_oor_volts == pytest.approx(82.1) and ma1._ever_saw_in_range_volts is False
    assert ma1.setup_error is not None and sa1.reset() is not None and sa1.supervisor.mode == Mode.DAMPING
    for k in range(20, 45):  # 1.45..2.65 s -> passes BENCH_CONFIRM_TIMEOUT (2.4 s) and latches!
        ba1.now = round(0.40 + k * 0.05, 3)
        ba1.emit_be(46.27)
        sa1.read()
        sa1.command(None)
    assert ma1._oor_latched_volts == pytest.approx(82.1)
    assert ma1.report().get("telemetry_latched") is True
    assert ma1.setup_error is not None and "VOLTS_ORDER" in ma1.setup_error and sa1.reset() is not None

    # A2: PACK post-restart (answered=False): 491.70 V LE triggers _set_up_again() refusal -> 0.85 s of 48.82 V alias
    # MUST preserve _source_refused & setup_error, then latch _oor_latched_volts = 491.70 V at 2.4 s!
    ba2 = _R32Board(volts=48.82, clamp=50.4, trip=40.0)
    ma2 = pb.Monitor(
        ba2, pb.PowerSource.PACK, lambda: ba2.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=False, state_file=tmp_path / "r33-a2", verify_every=None,
    )
    ba2.now = 0.05
    ba2.emit_be(48.00)  # 491.70 V LE -> _set_up_again() latches _source_refused blaming VOLTS_ORDER
    ma2.poll()
    assert ma2._source_refused is not None and "VOLTS_ORDER" in ma2._source_refused
    assert ma2._oor_latched_volts is None
    for k in range(1, 20):  # 0.10..1.05 s (> 0.80 s) of 48.82 V alias
        ba2.now = round(0.05 + k * 0.05, 3)
        ba2.emit_be(46.27)
        ma2.poll()
    assert ma2._source_refused is not None and ma2.setup_error is not None
    assert ma2._confirm_oor_volts == pytest.approx(491.7) and ma2._ever_saw_in_range_volts is False
    for k in range(20, 52):  # through 2.65 s -> latches _oor_latched_volts = 491.7 V
        ba2.now = round(0.05 + k * 0.05, 3)
        ba2.emit_be(46.27)
        ma2.poll()
    assert ma2._oor_latched_volts == pytest.approx(491.7) and ma2.report().get("telemetry_latched") is True

    # A2b control (real <H board): single non-alias 48.00 V frame proves <H and clears _source_refused after 0.80 s
    ba2c = _R32Board(volts=48.00, clamp=50.4, trip=40.0)
    ma2c = pb.Monitor(
        ba2c, pb.PowerSource.PACK, lambda: ba2c.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=False, state_file=tmp_path / "r33-a2c", verify_every=None,
    )
    ba2c.now = 0.05
    ba2c.emit_be(48.00)
    ma2c.poll()
    assert ma2c._source_refused is not None
    for k in range(1, 18):  # 0.10..0.95 s of non-alias 48.00 V
        ba2c.now = round(0.05 + k * 0.05, 3)
        ba2c.emit(48.00)
        ma2c.poll()
    assert ma2c._ever_saw_in_range_volts is True and ma2c._source_refused is None and ma2c.setup_error is None

    # A3: Post-refusal BENCH (46.28 V hover timeout sets _source_refused, _ever_saw=False, _oor_latched=None):
    # 0.40 s of 491.70 V -> 46.28 V alias frames MUST NOT wipe _confirm_oor_volts and MUST upgrade to _oor_latched_volts!
    ba3 = _R32Board(volts=46.28, clamp=48.0, trip=20.0)
    ma3 = pb.Monitor(
        ba3, pb.PowerSource.BENCH, lambda: ba3.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r33-a3", verify_every=None,
    )
    for k in range(1, 52):  # 0.05..2.55 s of 46.28 V -> hover timeout refusal
        ba3.now = round(k * 0.05, 3)
        ba3.emit(46.28)
        ma3.poll()
    assert ma3._source_refused is not None and ma3._oor_latched_volts is None and ma3._ever_saw_in_range_volts is False
    for k in range(1, 9):  # 2.60..2.95 s (0.40 s) of 491.70 V
        ba3.now = round(2.55 + k * 0.05, 3)
        ba3.emit_be(48.00)
        ma3.poll()
    assert ma3._confirm_oor_volts == pytest.approx(491.7) and ma3._oor_latched_volts is None
    for k in range(1, 20):  # 3.00..3.95 s (> 0.80 s) of 46.28 V alias -> must NOT wipe!
        ba3.now = round(2.95 + k * 0.05, 3)
        ba3.emit(46.28)
        ma3.poll()
    assert ma3._confirm_oor_volts == pytest.approx(491.7) and ma3._ever_saw_in_range_volts is False
    for k in range(20, 48):  # through 5.35 s -> reaches 2.4 s and upgrades to session VOLTS_ORDER latch!
        ba3.now = round(2.95 + k * 0.05, 3)
        ba3.emit(46.28)
        ma3.poll()
    assert ma3._oor_latched_volts == pytest.approx(491.7)
    assert ma3.setup_error is not None and "491.7 V" in ma3.setup_error and "VOLTS_ORDER" in ma3.setup_error


def test_r33_powerboard_restart_reset_exact_pack_low_and_mutant_killers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R33 NEON-R32-3, CARBON-R32-3, CARBON-R32-4:
    - Exact PACK_LOW (43.20 V allowed, 43.19 V refused) in power_on() and clear_faults() (kills PB_06 / PB_08).
    - Rising-voltage continuous AND cumulative unproven BENCH OOR+overvoltage (kills PB_16 both directions).
    - Post-refusal BENCH with _setup_owed=True (BusError) recovers non-latching OOR across 49.2 V bumps and keeps
      _confirm_low_since=None (kills PB_28 and PB_24).
    - Monitor._reset_for_board_restart() immediately clears _latched_raw_volts=None (CARBON-R32-4).
    - power_on() strict `is True` on stops_released.volts_order_verified and post-second-check verification."""
    # 1) PB_06 / PB_08: exact 43.20 V (0x10E0, swap 573.60 V) allowed; 43.19 V (0x10DF) refused
    for fn in (pb.power_on, pb.clear_faults):
        b_ok = _R32Board(volts=43.20)
        fn(b_ok, lambda b=b_ok: b.now, b_ok.sleep, stops_released=lambda: True)
        assert len([f for f in b_ok.tx if (f.can_id >> 24) == pb.Type.CONTROL]) == 1
        b_lo = _R32Board(volts=43.19)
        with pytest.raises(pb.PackLow, match="43.2 V"):
            fn(b_lo, lambda b=b_lo: b.now, b_lo.sleep, stops_released=lambda: True)
        assert [f for f in b_lo.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # 2) PB_16 continuous branch (kills `if False`): 491.7 V -> 51.20 V opening sample -> 53.76 V for 0.80 s
    #    Opening 51.20 V has prev_was_high=False so it is ONLY in _high_volts_min, NOT in _high_intervals!
    bc = _R32Board(volts=53.76, clamp=58.0, trip=20.0)
    mc = pb.Monitor(
        bc, pb.PowerSource.BENCH, lambda: bc.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=False, state_file=tmp_path / "r33-pb16-cont", verify_every=None,
    )
    bc.now = 0.05
    bc.emit_be(48.00)  # 491.7 V latching OOR
    mc.poll()
    bc.now = 0.10
    bc.emit(51.20)  # alias opening sample (swap 0.20 V <= 70 V) -> _high_volts_min=51.20, NOT in _high_intervals
    mc.poll()
    for k in range(1, 17):  # 0.15..0.90 s continuous 53.76 V (alias, swap 0.21 V) -> 0.80 s continuous
        bc.now = round(0.10 + k * 0.05, 3)
        bc.emit(53.76)
        mc.poll()
    assert mc._oor_latched_volts == pytest.approx(491.7)
    assert mc._source_refused is not None and "at least 51.2 V" in mc._source_refused
    assert "at least 53.8 V" not in mc._source_refused

    # 2b) PB_16 cumulative branch (kills `if True`): 491.7 V -> 0.60 s of 51.20 V -> 48.83 V -> 0.60 s of 53.76 V
    #     -> 48.83 V -> 0.40 s of 53.76 V (hits 1.60 s cumulative duty with _high_volts_min=53.76, min(intervals)=51.20)
    bd = _R32Board(volts=53.76, clamp=58.0, trip=20.0)
    md = pb.Monitor(
        bd, pb.PowerSource.BENCH, lambda: bd.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=False, state_file=tmp_path / "r33-pb16-cum", verify_every=None,
    )
    bd.now = 0.05
    bd.emit_be(48.00)
    md.poll()
    seq = (
        [(round(0.10 + i * 0.05, 3), 51.20) for i in range(13)]  # 0.10..0.70 (0.60 s)
        + [(0.75, 48.83)]  # > 48.5 V alias: resets _high_volts_since, keeps _high_intervals
        + [(round(0.80 + i * 0.05, 3), 53.76) for i in range(13)]  # 0.80..1.40 (0.60 s -> 1.20 s)
        + [(1.45, 48.83)]
        + [(round(1.50 + i * 0.05, 3), 53.76) for i in range(9)]  # 1.50..1.90 (0.40 s -> 1.60 s duty)
    )
    for ts, v in seq:
        bd.now = ts
        bd.emit(v)
        md.poll()
    assert md._oor_latched_volts == pytest.approx(491.7)
    assert md._source_refused is not None and "at least 51.2 V" in md._source_refused
    assert "at least 53.8 V" not in md._source_refused

    # 3) PB_28 + PB_24: post-refusal BENCH with _setup_owed=True (BusError on setup retry):
    #    - 0.0 V non-latching OOR -> 0.80 s of 48.0 V (with a 49.2 V braking bump inside) MUST recover
    #      _confirm_oor_volts=None (kills PB_28) AND keep _confirm_low_since=None throughout (kills PB_24)!
    from lowlevel.bus import BusError

    class _FailOnceSetupBoard(_R32Board):
        def __init__(self) -> None:
            super().__init__(volts=48.0, clamp=48.0, trip=20.0)
            self.fail_writes = False

        def send(self, frame: pb.Frame) -> None:
            if self.fail_writes and (frame.can_id >> 24) == pb.Type.WRITE_PARAM:
                raise BusError("ENOBUFS")
            super().send(frame)

    bp = _FailOnceSetupBoard()
    mp = pb.Monitor(
        bp, pb.PowerSource.BENCH, lambda: bp.now, LIMITS.battery_timeout, overcurrent=20.0,
        answered=True, state_file=tmp_path / "r33-pb28-24", verify_every=None,
    )
    bp.now = 0.0
    bp.emit(48.0)  # proves <H
    mp.poll()
    bp.fail_writes = True
    for k in range(1, 18):  # 0.05..0.85 s of 50.2 V -> sustained bench refusal, BusError leaves _setup_owed=True!
        bp.now = round(k * 0.05, 3)
        bp.emit(50.2)
        mp.poll()
    assert mp._source_refused is not None and mp._setup_owed is True and mp._confirm_low_since is None
    # Straight 48.0 V with no OOR still keeps _confirm_low_since=None (PB_24)
    bp.now = 0.90
    bp.emit(48.0)
    mp.poll()
    assert mp._setup_owed is True and mp._confirm_low_since is None
    # Non-latching 0.0 V OOR -> 0.80 s of in-range frames (with 49.2 V bump at 1.35 s) recovers cleanly!
    bp.now = 0.95
    bp.emit_raw(b"\x00\x00")
    mp.poll()
    assert mp._confirm_oor_volts == pytest.approx(0.0) and mp._setup_owed is True
    for k in range(1, 18):  # 1.00..1.80 s
        bp.now = round(0.95 + k * 0.05, 3)
        bp.emit(49.2 if bp.now == 1.35 else 48.0)
        mp.poll()
        assert mp._confirm_low_since is None  # kills PB_24
    assert mp._confirm_oor_volts is None and "voltage_untrusted_reason" not in mp.report()  # kills PB_28

    # 3b) PACK with _setup_owed=True (BusError on setup retry, _source_refused=None): non-latching 0.0 V OOR
    #     recovers in 0.80 s of 48.0 V (kills dropping `self.source is PowerSource.PACK` in oor_recovering_in_range!)
    bpk = _FailOnceSetupBoard()
    bpk.fail_writes = True
    mpk = pb.Monitor(
        bpk, pb.PowerSource.PACK, lambda: bpk.now, LIMITS.battery_timeout, overcurrent=40.0,
        answered=False, state_file=tmp_path / "r33-pack-owed-oor", verify_every=None,
    )
    bpk.now = 0.05
    bpk.emit(48.0)  # proves <H, BusError keeps _setup_owed=True and _source_refused=None
    mpk.poll()
    assert mpk._setup_owed is True and mpk._source_refused is None
    bpk.now = 0.10
    bpk.emit_raw(b"\x00\x00")  # non-latching 0.0 V OOR
    mpk.poll()
    assert mpk._confirm_oor_volts == pytest.approx(0.0)
    for k in range(1, 18):  # 0.15..0.95 s of 48.0 V while BusError keeps _setup_owed=True
        bpk.now = round(0.10 + k * 0.05, 3)
        bpk.emit(48.0)
        mpk.poll()
    assert mpk._setup_owed is True and mpk._source_refused is None
    assert mpk._confirm_oor_volts is None and "voltage_untrusted_reason" not in mpk.report()

    # 4) CARBON-R32-4: Monitor._reset_for_board_restart() immediately clears _latched_raw_volts=None
    for clear_reads in (True, False):
        br = _R32Board(volts=48.0, clamp=50.4, trip=40.0)
        mr = pb.Monitor(
            br, pb.PowerSource.PACK, lambda b=br: b.now, LIMITS.battery_timeout, overcurrent=40.0,
            answered=True, state_file=tmp_path / f"r33-reset-raw-{clear_reads}", verify_every=None,
        )
        for k in range(1, 18):  # 0.05..0.85 s of 491.7 V latches session
            br.now = round(k * 0.05, 3)
            br.emit_be(48.00)
            mr.poll()
        br.now = 0.90
        br.emit(38.45)
        mr.poll()
        assert mr._oor_latched_volts == pytest.approx(491.7) and mr._latched_raw_volts == pytest.approx(38.45)
        mr._reset_for_board_restart(clear_verify_reads=clear_reads)
        assert mr._oor_latched_volts is None and mr._latched_raw_volts is None

    # 5) power_on() strict `is True` on stops_released.volts_order_verified, explicit override, and second-check drop
    class _Checker:
        def __init__(self, values: list[object]) -> None:
            self._values = list(values)
            self.volts_order_verified: object = False

        def __call__(self) -> bool:
            self.volts_order_verified = self._values.pop(0) if len(self._values) > 1 else self._values[0]
            return True

    for truthy_non_bool in (1, "true"):
        bt = _R32Board(volts=46.23)
        with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
            pb.power_on(bt, lambda b=bt: b.now, bt.sleep, stops_released=_Checker([truthy_non_bool]))
        assert [f for f in bt.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # Explicit volts_order_verified=False overrides stops_released.volts_order_verified=True
    bo = _R32Board(volts=46.23)
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
        pb.power_on(
            bo, lambda: bo.now, bo.sleep, stops_released=_Checker([True]), volts_order_verified=False
        )
    assert [f for f in bo.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # Proof lost between first and second stops_released() call during read_status() MUST refuse 46.23 V
    bd2 = _R32Board(volts=46.23)
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
        pb.power_on(bd2, lambda: bd2.now, bd2.sleep, stops_released=_Checker([True, False]))
    assert [f for f in bd2.tx if (f.can_id >> 24) == pb.Type.CONTROL] == []

    # Session proof True on both checks admits 46.23 V while VOLTS_ORDER_VERIFIED is False
    bp_ok = _R32Board(volts=46.23)
    pb.power_on(bp_ok, lambda: bp_ok.now, bp_ok.sleep, stops_released=_Checker([True, True]))
    assert len([f for f in bp_ok.tx if (f.can_id >> 24) == pb.Type.CONTROL]) == 1

    # Public swapped_low_voltage helper parity check
    assert pb.swapped_low_voltage(46.23) == pytest.approx(38.58)
    assert pb.swapped_low_voltage(48.83) is None







