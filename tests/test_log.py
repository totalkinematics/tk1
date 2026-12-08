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
    saved = []

    def slow_save(path, arrays):
        release.wait(10.0)
        saved.append(len(arrays["data"]))

    recorder = log.Recorder(tmp_path, _body(), save=slow_save)
    loop = _loop()
    worst = 0.0
    for i in range(3 * log.FLUSH_ROWS):
        start = time.perf_counter()
        recorder.add(float(i), loop)
        worst = max(worst, time.perf_counter() - start)
    assert worst < 0.005, f"add took {worst * 1000:.1f} ms while the writer was blocked"
    release.set()
    recorder.close()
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
