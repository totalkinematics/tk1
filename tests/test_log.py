"""The control period never waits on logging, and a late tick never catches up in a burst."""

import enum
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lowlevel import log
from lowlevel.control import next_period


class _Behaviour(enum.Enum):
    IDLE = 0


def _body():
    return SimpleNamespace(joints=[SimpleNamespace(name="a"), SimpleNamespace(name="b")])


def _loop():
    state = SimpleNamespace(position=0.1, velocity=0.0, torque=0.0, temperature=30.0)
    robot = SimpleNamespace(
        imu=None,
        fresh_imu=lambda now=None: None,
        supervisor=SimpleNamespace(mode=SimpleNamespace(value="running")),
        states={"a": state, "b": state},
    )
    return SimpleNamespace(robot=robot, behaviour=_Behaviour.IDLE, targets=SimpleNamespace(velocity=(0.0, 0.0, 0.0)), sent={})


def test_add_never_waits_for_a_slow_writer(tmp_path):
    release = threading.Event()
    entered = threading.Event()
    woke_cleanly = []
    saved = []

    def slow_save(path, arrays):
        entered.set()
        woke_cleanly.append(release.wait(10.0))
        saved.append(len(arrays["data"]))

    recorder = log.Recorder(tmp_path, _body(), save=slow_save)
    loop = _loop()
    worst_cpu = 0.0
    try:
        for i in range(log.FLUSH_ROWS):
            cpu_start = time.thread_time()
            recorder.add(float(i), loop)
            worst_cpu = max(worst_cpu, time.thread_time() - cpu_start)
        assert entered.wait(5.0), "writer never entered slow_save for the first chunk"
        blocked_start = time.monotonic()
        for i in range(log.FLUSH_ROWS, 3 * log.FLUSH_ROWS):
            cpu_start = time.thread_time()
            recorder.add(float(i), loop)
            worst_cpu = max(worst_cpu, time.thread_time() - cpu_start)
        blocked_wall = time.monotonic() - blocked_start
        assert worst_cpu < 0.005, f"add used {worst_cpu * 1000:.1f} ms CPU while the writer was blocked"
        assert blocked_wall < 5.0, f"add loop took {blocked_wall:.2f} s while the writer was blocked"
    finally:
        release.set()
        recorder.close()
    assert woke_cleanly == [True, True, True], "writer timed out instead of being released after add() finished"
    assert saved == [log.FLUSH_ROWS] * 3


def test_chunks_load_back_in_order(tmp_path):
    recorder = log.Recorder(tmp_path, _body())
    loop = _loop()
    for i in range(log.FLUSH_ROWS + 10):
        recorder.add(float(i), loop)
    recorder.close()
    columns, data = log.load(recorder.folder)
    assert columns[:3] == ["time", "behaviour", "running"]
    assert "b.kd" in columns
    assert data.shape == (log.FLUSH_ROWS + 10, len(columns))
    assert list(data[:, 0]) == [float(i) for i in range(log.FLUSH_ROWS + 10)]


def test_a_failed_save_stays_off_the_control_thread(tmp_path):
    def full_disk(path, arrays):
        raise OSError("No space left on device")

    recorder = log.Recorder(tmp_path, _body(), save=full_disk)
    loop = _loop()
    for i in range(2 * log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    recorder.close()
    assert recorder.write_error is not None and "No space left" in recorder.write_error


def test_a_writer_too_far_behind_drops_chunks_instead_of_blocking(tmp_path):
    release = threading.Event()
    saved = []

    def stuck_save(path, arrays):
        release.wait(10.0)
        saved.append(path)

    recorder = log.Recorder(tmp_path, _body(), save=stuck_save)
    loop = _loop()
    pushed = log.QUEUE_CHUNKS + 3
    for i in range(pushed * log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    assert recorder.dropped_chunks >= 1
    release.set()
    recorder.close()
    assert len(saved) + recorder.dropped_chunks == pushed


@pytest.mark.parametrize(
    ("now", "expected_next", "expected_missed"),
    [
        (0.000, 0.004, 0),  # on time
        (0.003, 0.004, 0),  # late, but inside its own period
        (0.004, 0.008, 1),  # exactly one period late: never schedule the present
        (0.005, 0.008, 1),  # more than one period late: skip one
        (0.050, 0.052, 12),  # a 50 ms stall: resume at the next boundary, not 12 ticks in a row
    ],
)
def test_a_late_tick_skips_to_the_next_period(now, expected_next, expected_missed):
    next_time, missed = next_period(0.0, now, 0.004)
    assert missed == expected_missed
    assert next_time == pytest.approx(expected_next)
    assert next_time > now


def test_close_gives_up_on_a_stuck_writer(tmp_path, monkeypatch):
    release = threading.Event()

    def stuck_save(path, arrays):
        release.wait(10.0)

    monkeypatch.setattr(log, "CLOSE_TIMEOUT", 0.2)
    recorder = log.Recorder(tmp_path, _body(), save=stuck_save)
    loop = _loop()
    for i in range(log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    time.sleep(0.1)  # the writer takes the first chunk and sticks on it
    for i in range(log.QUEUE_CHUNKS * log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    start = time.monotonic()
    recorder.close()
    assert time.monotonic() - start < 2.0, "shutdown must not hang on the log"
    assert recorder.write_error is not None and "stuck" in recorder.write_error
    release.set()


def test_time_keeps_microseconds_on_a_machine_up_for_a_day(tmp_path):
    """SN2-8: the robot's clock is seconds since boot. At 100,000 s a float32 time steps in 7.8 ms."""
    recorder = log.Recorder(tmp_path, _body())
    loop = _loop()
    start = 100_000.0
    begun = time.time()
    for i in range(log.FLUSH_ROWS + 10):
        recorder.add(start + 0.004 * i, loop)
    recorder.close()
    _, data = log.load(recorder.folder)
    assert data[0, 0] == 0.0, "time counts from the recorder's first row"
    steps = np.diff(data[:, 0])
    assert np.all(np.abs(steps - 0.004) < 1e-6), f"worst step error {np.max(np.abs(steps - 0.004)) * 1e6:.1f} us"
    chunk = np.load(sorted(recorder.folder.glob("chunk*.npz"))[0])
    assert float(chunk["start_clock"]) == start
    assert begun - 1.0 <= float(chunk["start_wall"]) <= time.time() + 1.0, "row zero's wall time joins it to other logs"


def test_failed_saves_are_counted(tmp_path):
    def full_disk(path, arrays):
        raise OSError("No space left on device")

    recorder = log.Recorder(tmp_path, _body(), save=full_disk)
    loop = _loop()
    for i in range(2 * log.FLUSH_ROWS):
        recorder.add(float(i), loop)
    recorder.close()
    assert recorder.failed_chunks == 2


def test_r15_carbon_r14_3_recorder_nan_tick0_does_not_poison_subsequent_timestamps(tmp_path):
    """CARBON-R14-3: a non-finite clock on tick 0 must not latch self._start=NaN and poison all subsequent rows."""
    import math

    recorder = log.Recorder(tmp_path / "rec_nan0", _body())
    loop = _loop()
    recorder.add(float("nan"), loop)
    recorder.add(1.0, loop)
    recorder.add(1.004, loop)
    recorder.add(float("inf"), loop)
    recorder.add(1.008, loop)
    recorder.close()
    assert recorder.failed_chunks == 0
    assert recorder.write_error is None

    _, data = log.load(recorder.folder)
    times = data[:, 0].tolist()
    assert len(times) == 5
    assert math.isnan(times[0]), times
    assert times[1] == pytest.approx(0.0), times
    assert times[2] == pytest.approx(0.004), times
    assert math.isnan(times[3]), times
    assert times[4] == pytest.approx(0.008), times
    chunk = np.load(sorted(recorder.folder.glob("chunk*.npz"))[0])
    assert float(chunk["start_clock"]) == 1.0
    assert math.isfinite(float(chunk["start_wall"]))

    # An all-NaN recording must also close and save cleanly without writer errors.
    nan_only = log.Recorder(tmp_path / "rec_all_nan", _body())
    nan_only.add(float("nan"), loop)
    nan_only.close()
    assert nan_only.failed_chunks == 0
    assert nan_only.write_error is None
    _, nan_data = log.load(nan_only.folder)
    assert nan_data.shape[0] == 1 and math.isnan(float(nan_data[0, 0]))

    # CARBON-R15-5 (M6c): finite subtraction overflow (1e308 - (-1e308) == +inf) records NaN, not +inf.
    overflow = log.Recorder(tmp_path / "rec_overflow", _body())
    overflow.add(-1e308, loop)
    overflow.add(1e308, loop)
    overflow.close()
    assert overflow.failed_chunks == 0
    assert overflow.write_error is None
    _, ov_data = log.load(overflow.folder)
    assert ov_data.shape[0] == 2
    assert float(ov_data[0, 0]) == 0.0
    assert math.isnan(float(ov_data[1, 0])), ov_data[:, 0]


def test_r16_neon_r15_2_recorder_snapshots_start_metadata_per_chunk(tmp_path):
    """NEON-R15-2: Recorder captures (start_clock, start_wall) atomically when queuing each chunk so
    pre-finite chunks are never stamped with a later finite tick's timestamps or torn pairs."""
    import math

    chunk0_entered = threading.Event()
    release_chunk0 = threading.Event()
    saved: list[tuple[str, np.ndarray, float, float]] = []

    def gated_save(path, arrays):
        if path.name == "chunk0000.npz":
            chunk0_entered.set()
            assert release_chunk0.wait(10.0)
        saved.append(
            (
                path.name,
                arrays["time"].copy(),
                float(arrays["start_clock"]),
                float(arrays["start_wall"]),
            )
        )

    recorder = log.Recorder(tmp_path / "rec_snap", _body(), save=gated_save)
    loop = _loop()
    # Chunk 0 (all-NaN) starts writing and blocks inside gated_save while _start is still None.
    recorder.add(float("nan"), loop)
    recorder.flush()
    assert chunk0_entered.wait(5.0)

    # Chunk 1 (all-NaN) is queued while _start is still None, before any finite tick occurs.
    recorder.add(float("nan"), loop)
    recorder.flush()

    # Chunk 2 sees the first finite timestamp (42.0), setting self._start and self.start_wall.
    recorder.add(42.0, loop)
    recorder.flush()

    # Unblock the writer and finish.
    release_chunk0.set()
    recorder.close()
    assert recorder.failed_chunks == 0
    assert recorder.write_error is None
    assert len(saved) == 3

    name0, t0, sc0, sw0 = saved[0]
    name1, t1, sc1, sw1 = saved[1]
    name2, t2, sc2, sw2 = saved[2]
    assert (name0, name1, name2) == ("chunk0000.npz", "chunk0001.npz", "chunk0002.npz")
    assert math.isnan(float(t0[0])) and math.isnan(sc0) and math.isnan(sw0), saved[0]
    assert math.isnan(float(t1[0])) and math.isnan(sc1) and math.isnan(sw1), saved[1]
    assert float(t2[0]) == 0.0 and sc2 == 42.0 and math.isfinite(sw2), saved[2]


def test_r17_carbon_r16_2_recorder_float32_cast_overflow_no_warning_and_no_inf(tmp_path):
    """CARBON-R16-2: large finite float64 values (e.g. 1e100 in now or joint telemetry) must cast to float32
    with zero RuntimeWarning under -W error and write NaN rather than +-inf into .npz chunk data."""
    import math
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recorder = log.Recorder(tmp_path / "rec_f32_ov", _body())
        loop = _loop()
        recorder.add(0.0, loop)
        loop.robot.states["a"] = SimpleNamespace(position=1e100, velocity=-1e100, torque=0.5, temperature=30.0)
        recorder.add(1e100, loop)
        recorder.close()

        assert recorder.failed_chunks == 0
        assert recorder.write_error is None
        chunks = sorted(recorder.folder.glob("chunk*.npz"))
        assert len(chunks) == 1
        with np.load(chunks[0], allow_pickle=False) as chunk:
            raw_data = chunk["data"]
            raw_time = chunk["time"]
        assert raw_data.dtype == np.float32
        assert not np.isinf(raw_data).any(), raw_data
        assert math.isnan(float(raw_data[1, 0])), raw_data[1, 0]
        assert float(raw_time[1]) == 1e100
        columns, loaded = log.load(recorder.folder)
        pos_col = columns.index("a.q")
        vel_col = columns.index("a.dq")
        tau_col = columns.index("a.tau")
        assert math.isnan(float(raw_data[1, pos_col])) and math.isnan(float(loaded[1, pos_col]))
        assert math.isnan(float(raw_data[1, vel_col])) and math.isnan(float(loaded[1, vel_col]))
        assert float(loaded[1, tau_col]) == pytest.approx(0.5)
        assert float(loaded[1, 0]) == 1e100

