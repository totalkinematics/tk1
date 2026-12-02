"""Neon review 2026-12-02, M9 (tk1-imu-power-sysid #7, #12) and M10: the fit.

A burst of feedback frames recorded with one timestamp made np.gradient(time) zero, which the fit clamped to 1 us and
divided the acceleration by: one sample two thousand times too large in a least-squares fit. A log whose torque steps
never showed in the reported torque printed PASS, an empty log raised IndexError, and the trained-on test needed torch
in a venv without the train extra."""

from __future__ import annotations

import numpy as np
import pytest

from spec.actuators import RS03
from sysid import bench
from sysid import fit as fitting
from tests.test_bench import Rig


def step_log() -> np.ndarray:
    rig = Rig(14)
    return np.array(bench.run_profile(rig.bus, 14, RS03, bench.step_profile(RS03), 8.0, rig.now, rig.sleep_until))


def test_repeated_timestamps_do_not_wreck_the_fit() -> None:
    rows = step_log()
    clean = fitting.fit(rows[:, 0], rows[:, 4], rows[:, 3])
    burst = rows[:, 0].copy()
    burst[1::40] = burst[0:-1:40]  # every 40th frame arrived with the one before it, as old logs recorded bursts
    dirty = fitting.fit(burst, rows[:, 4], rows[:, 3])
    assert dirty.armature == pytest.approx(clean.armature, rel=0.1), (clean, dirty)
    assert dirty.residual == pytest.approx(clean.residual, rel=0.5)


def test_a_log_where_no_torque_step_shows_is_not_a_plain_pass() -> None:
    line, note = fitting.loop_delay(None)
    assert note is not None and "unknown" in note


def test_an_empty_log_is_refused_with_a_reason(tmp_path) -> None:
    log = tmp_path / "LL4_step.csv"
    bench.write_log([], log)
    with pytest.raises(SystemExit, match="no samples"):
        fitting.main([str(log), "--model", "RS03"], models_json=tmp_path / "out.json")
