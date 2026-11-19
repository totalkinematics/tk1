"""The control period never waits on logging, and a late tick never catches up in a burst."""

import enum
import threading
import time
from types import SimpleNamespace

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
        imu=None, supervisor=SimpleNamespace(mode=SimpleNamespace(value="running")), states={"a": state, "b": state}
    )
    return SimpleNamespace(robot=robot, behaviour=_Behaviour.IDLE, targets=SimpleNamespace(velocity=(0.0, 0.0, 0.0)), sent={})


def test_add_never_waits_for_a_slow_writer(tmp_path):
    release = threading.Event()
    saved = []

    def slow_save(path, columns, data):
        release.wait(10.0)
        saved.append(len(data))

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
    def full_disk(path, columns, data):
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

    def stuck_save(path, columns, data):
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
        (0.005, 0.008, 1),  # more than one period late: skip one
        (0.050, 0.052, 12),  # a 50 ms stall: resume at the next boundary, not 12 ticks in a row
    ],
)
def test_a_late_tick_skips_to_the_next_period(now, expected_next, expected_missed):
    next_time, missed = next_period(0.0, now, 0.004)
    assert missed == expected_missed
    assert next_time == pytest.approx(expected_next)
    assert next_time > now
