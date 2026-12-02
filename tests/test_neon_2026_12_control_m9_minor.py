"""Neon review 2026-12-02, tk1 minors in sysid/bench.py and lowlevel/powerboard.py (tk1-imu-power-sysid #11, #14, #16).

sweep --joint chirped about 0 rad from wherever the joint rested. The one-actuator check zero --id has was missing
from set-id, step, hold and the free sweep, which take --id on whatever bus they are given. --loaded was accepted for
actions that ignore it. zero read back 5 ms after SAVE, inside the flash write. The IMU summary divided by a zero
span. power-setup --source pack printed success with no board answering or with the voltages decoded wrongly."""

from __future__ import annotations

import pytest

from lowlevel import powerboard as pb
from lowlevel import robstride as rs
from lowlevel.bus import LocalBus
from sim.actuator import SimActuator
from spec.actuators import RS03
from sysid import bench
from tests.test_bench import Timed


def test_a_sweep_on_a_joint_is_about_where_it_rests_and_refused_where_the_range_cannot_take_it_there() -> None:
    joint = bench.JOINT_BY_CODE["LA1"]
    guard, wanted = bench.guarded_profile("sweep", joint, 10.0)
    assert wanted(0.0, 0.25) == pytest.approx(0.25), "the first target is where the joint rests, not 0"
    node = SimActuator(joint.can_id, joint.actuator)
    node.position = joint.sign * (guard.upper - 0.1)  # inside the range, but 0.3 rad above it is not
    bus = LocalBus([node])
    clock = [0.0]
    rows, stopped = bench.run_guarded(
        bus, guard, wanted, 10.0, lambda: clock[0], lambda t: clock.__setitem__(0, t), span=bench.SWEEP_SPAN
    )
    assert rows == [] and stopped is not None and "Nothing was enabled" in stopped
    assert rs.Type.ENABLE not in [frame.can_id >> 24 for frame in bus.sent]


@pytest.mark.parametrize(
    "argv",
    [
        "step --id 12 --model RS03 --seconds 0.1",
        "hold --id 12 --model RS03 --torque 2 --seconds 0.1",
        "sweep --id 12 --model RS03 --free-output --seconds 0.1",
        "set-id --from 12 --to 13",
    ],
    ids=lambda a: a.split()[0],
)
def test_actions_by_id_refuse_a_bus_where_more_than_one_actuator_answers(monkeypatch, argv: str) -> None:
    nodes = [SimActuator(11, RS03), SimActuator(12, RS03)]
    bus = LocalBus(nodes)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: bus)
    monkeypatch.setattr("sys.argv", ["bench", *argv.split(), "--channel", "can0"])
    with pytest.raises(SystemExit, match="refused, nothing sent: actuators 11, 12 answer on can0"):
        bench.main()
    kinds = {frame.can_id >> 24 for frame in bus.sent}
    assert kinds <= {rs.Type.GET_ID}, "only the scan went out"


def test_loaded_is_for_the_sweep_only() -> None:
    parser = bench.build_parser()
    with pytest.raises(SystemExit):
        bench.check_args(parser, parser.parse_args("hold --id 14 --model RS03 --torque 5 --loaded".split()))


def test_zero_reads_back_after_the_flash_write_has_had_time() -> None:
    node = SimActuator(14, RS03)
    clock = [0.0]
    bus = Timed([node], lambda: clock[0])
    bench.set_zero(bus, 14, lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s))
    times = [(t, kind) for t, kind in bus.times]
    save = next(t for t, kind in times if kind == rs.Type.SAVE)
    read = next(t for t, kind in times if kind == rs.Type.READ_PARAM and t > save)
    assert read - save >= bench.SAVE_SETTLE >= 0.05


def test_an_imu_log_with_no_time_between_its_packets_is_a_fail_not_a_crash() -> None:
    def packet(sequence: int):
        return bench.imu_link.Packet(sequence, False, True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    samples = [(0.0, packet(0)), (0.0, packet(1))]  # two packets stamped at one instant, as stamp_packets can
    assert not bench.imu_passes(samples, 0, [(0.0, 2)])
    assert bench.imu_summary(samples, 0, [(0.0, 2)]).startswith("FAIL")


class Board:
    """A power board that answers status queries with `volts`, or never answers, and keeps what it is sent."""

    def __init__(self, volts: float | None) -> None:
        self.volts, self.sent, self.pending = volts, [], []

    def send(self, frame: pb.Frame) -> None:
        self.sent.append(frame)
        if frame.can_id >> 24 == pb.Type.QUERY and self.volts is not None:
            self.pending.append(pb.status_frame(pb.Status(self.volts, self.volts, 0.2, 30.0, False, ())))

    def receive(self) -> list[pb.Frame]:
        frames, self.pending = self.pending, []
        return frames

    def close(self) -> None:
        pass


@pytest.mark.parametrize("volts, says", [(None, "no status"), (491.7, "VOLTS_ORDER")])
def test_power_setup_on_the_packs_does_not_print_success_it_cannot_know(monkeypatch, capsys, volts, says) -> None:
    board = Board(volts)
    monkeypatch.setattr(bench, "claim_actuators", lambda: None)
    monkeypatch.setattr(bench, "SocketCanBus", lambda channel: board)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    clock = iter(x * 0.01 for x in range(100000))
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr("sys.argv", ["bench", "power-setup", "--source", "pack", "--channel", "can4"])
    with pytest.raises(SystemExit, match=says):
        bench.main()
    assert "regen dump from" not in capsys.readouterr().out
    writes = [f for f in board.sent if f.can_id >> 24 == pb.Type.WRITE_PARAM and f.data[:2] == b"\x03\x80"]
    assert writes, "the pack setting is still written: it is the safe one"
