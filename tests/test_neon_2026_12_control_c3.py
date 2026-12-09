"""Neon re-check 2026-12-02, tk1-control-3.

R3-1: the monitor awaited its read-back only once every setup frame was sent, so a bus that refused the last frames
after the writes went out dropped the board's replies, and the retry read back what had been written.
R3-2: with --no-bridge, power_on's two stop checks asked the operator to type the word twice.
R3-3: _drain stopped at a receive that read RECEIVE_MAX error frames and returned nothing.
R3-4: alone_on_bus passed a bus where no actuator answered, so set-id sent blind.
R3-5: power_on checked the flat pack but not a reading past any pack, from a wrong VOLTS_ORDER.
R3-6: fit raised shape errors on a log of fewer distinct times than its smoothing window.
Base note: a board silent through configure that came up within `silence` was never read back or set up again.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from lowlevel import powerboard as pb
from sysid import bench
from sysid import fit as fitting
from tests.test_neon_2026_12_control_m9 import Board


class WritingBoard(Board):
    """A board that keeps what is written to it and refuses the sends whose index is in `refuse`."""

    def __init__(self, refuse: set[int] = frozenset(), **kw) -> None:
        super().__init__(**kw)
        self.refuse, self.count = set(refuse), 0

    def send(self, frame: pb.Frame) -> None:
        index, self.count = self.count, self.count + 1
        if index in self.refuse:
            raise pb.BusError("can4: No buffer space available")
        super().send(frame)
        if frame.can_id >> 24 == pb.Type.WRITE_PARAM:
            param = struct.unpack_from("<H", frame.data)[0]
            if param in self.params:
                self.params[param] = pb.parse_param(
                    pb.Frame((pb.Type.READ_PARAM << 24) | (pb.POWER_ID << 8) | pb.HOST_ID, frame.data), param
                )


def test_a_setup_refused_after_its_writes_still_reads_back_the_trip_the_board_held() -> None:
    board = WritingBoard(refuse={4})  # reads, both writes out; REMOTE_CONTROL finds the queue full
    board.params[pb.Param.OVERCURRENT] = 80.0  # the restarted board's factory trip
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0)
    board.time = 5.0
    board.pending.append(board.status())
    monitor.poll()
    assert "could not be sent" in monitor.setup_error
    for step in range(1, 9):
        board.time = 5.0 + 0.25 * step
        board.pending.append(board.status())
        monitor.poll()
    assert monitor.restarts == 1
    assert monitor.key_cycle_owed is not None, "the 80 A trip the board held went unread"


def test_a_board_silent_through_configure_is_set_up_and_read_back_at_its_first_report() -> None:
    board = WritingBoard()
    board.params[pb.Param.OVERCURRENT] = 80.0
    monitor = pb.Monitor(board, pb.PowerSource.PACK, board.now, silence=3.0, overcurrent=40.0, answered=False)
    board.time = 0.5  # up within the silence
    board.pending.append(board.status())
    monitor.poll()
    board.time = 0.75
    board.pending.append(board.status())
    monitor.poll()
    assert monitor.restarts == 1 and monitor.key_cycle_owed is not None


def test_the_operator_types_the_word_once_per_command() -> None:
    asked = []
    check = bench.confirmed_once(lambda: asked.append(1) or True)
    assert check() and check() and len(asked) == 1
    answers = iter([False, True])
    check = bench.confirmed_once(lambda: next(answers))
    assert check() is False and check() is True, "a refusal is not remembered"


def test_a_drain_goes_on_past_a_receive_that_read_only_error_frames() -> None:
    class Bus:
        def __init__(self) -> None:
            self.batches = [([], True), ([pb.status_frame(pb.Status(40.0, 40.0, 0.0, 30.0, False, ()))], True), ([], False)]
            self.more = False

        def receive(self):
            frames, self.more = self.batches.pop(0) if self.batches else ([], False)
            return frames

    bus = Bus()
    pb._drain(bus)
    assert not bus.batches, "a stale status was left behind the error frames"


def test_an_id_change_refuses_a_bus_where_no_actuator_answers(monkeypatch) -> None:
    monkeypatch.setattr(bench, "scan", lambda bus: [])
    with pytest.raises(SystemExit, match="no actuator answers"):
        bench.alone_on_bus(object(), "can0")
    monkeypatch.setattr(bench, "scan", lambda bus: [7])
    assert bench.alone_on_bus(object(), "can0") == [7]


def test_motor_power_stays_off_when_the_pack_reads_past_any_pack() -> None:
    board = Board(volts=491.7)
    with pytest.raises(pb.PackLow, match="VOLTS_ORDER"):
        pb.power_on(board, board.now, board.sleep, stops_released=lambda: True)
    assert board.controls() == []
    # Non-swap-explainable OOR (300.0 V = 0x7530 -> 124.05 V swapped) still keeps motor power off as a telemetry fault.
    board_telem = Board(volts=300.0)
    with pytest.raises(pb.PackLow, match="sysid\\.bench power-raw --channel can4") as exc_info:
        pb.power_on(board_telem, board_telem.now, board_telem.sleep, stops_released=lambda: True)
    assert "VOLTS_ORDER" not in str(exc_info.value)
    assert board_telem.controls() == []


@pytest.mark.parametrize("n", [0, 1, 5])
def test_a_log_too_short_to_fit_is_refused_with_a_reason(n: int) -> None:
    t = np.arange(n) * 0.01
    with pytest.raises(ValueError, match="no samples|distinct times"):
        fitting.fit(t, np.zeros(n), np.ones(n))


def test_a_receive_stopped_at_its_bound_says_more_is_queued() -> None:
    from types import SimpleNamespace

    from lowlevel.bus import RECEIVE_MAX, SocketCanBus

    queue = [SimpleNamespace(is_error_frame=True, is_extended_id=True, is_remote_frame=False)] * (RECEIVE_MAX + 1)
    bus = object.__new__(SocketCanBus)
    bus.channel, bus.error_frames = "can4", 0
    bus._can = SimpleNamespace(CanError=Exception)
    bus._bus = SimpleNamespace(recv=lambda timeout: queue.pop() if queue else None)
    assert bus.receive() == [] and bus.more is True
    assert bus.receive() == [] and bus.more is False
