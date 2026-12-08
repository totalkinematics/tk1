"""C1's discriminating clamp test and the board's restart byte (Fable R2 BP2-05, PWR-01)."""

from __future__ import annotations

import struct

import pytest

from lowlevel import powerboard as pb


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class Board:
    """A power board on a bus: answers status queries and parameter reads, keeps every frame sent to it."""

    def __init__(self, input_volts: float, stores_writes: bool = True) -> None:
        self.input_volts, self.stores_writes = input_volts, stores_writes
        self.sent: list[pb.Frame] = []
        self.params: dict[int, float] = {pb.Param.DISCHARGE_VOLTAGE: 50.4, pb.Param.OVERCURRENT: 20.0}
        self.pending: list[pb.Frame] = []

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)
        kind = frame.can_id >> 24
        if kind == pb.Type.QUERY:
            status = pb.Status(self.input_volts, self.input_volts, 0.2, 30.0, True, ())
            self.pending.append(pb.status_frame(status))
        elif kind == pb.Type.WRITE_PARAM and self.stores_writes:
            index = struct.unpack_from("<H", frame.data)[0]
            self.params[index] = struct.unpack_from("<f", frame.data, 4)[0]
        elif kind == pb.Type.READ_PARAM:
            index = struct.unpack_from("<H", frame.data)[0]
            reply = struct.pack("<H2xf", index, self.params[index])
            self.pending.append(pb.Frame((pb.Type.READ_PARAM << 24) | pb.POWER_ID, reply))

    def receive(self) -> list[pb.Frame]:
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
    monitor.poll()  # the report arrives; the read and the setup go out, nothing is waited for
    assert monitor.restarts == 1 and monitor.key_cycle_owed is None
    clock.time = 5.004
    monitor.poll()  # the reply to the read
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

        # Step 1: parse whether docs/build.md restores 20 A AND key-cycles before Step 2
        assert "power-setup --channel can4 --source bench" in parsed_steps[1]
        pb.configure(board, pb.PowerSource.BENCH, clk.now, clk.sleep, overcurrent=20.0)
        if "pull the key for 5 s" in parsed_steps[1]:
            board.power_cycle(load_ohm=None)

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
        if "pull the key for 5 s" in parsed_steps[5][parsed_steps[5].index("power-setup --source bench") :]:
            board.power_cycle(load_ohm=None)
        return verdict, board.active_trip

    # 1) Real docs/build.md procedure must classify BOTH bit 12 and bit 3 cycle-only boards accurately
    verdict, exit_trip = execute_c1_direct_proof(steps, trip_fault)
    assert verdict == "cycle_only", f"docs/build.md misclassified {trip_fault!r} cycle-only board as {verdict!r}"
    assert exit_trip == pytest.approx(20.0)

    # 2) Mutation check: deleting Step 1's baseline key cycle breaks the negative control / causes false positive
    broken_steps = {**steps, 1: steps[1].replace("pull the key for 5 s", "(omitted)")}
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




