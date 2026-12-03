"""Neon review 2026-12-02, tk1 minor: level-imu on a gravity reading with no direction.

A zero mean gravity divided by zero, and a NaN one read as 0 degrees off level, passed, and printed imu_trim: [nan,
nan] to paste into robot.yaml (min(1.0, nan) is 1.0)."""

from __future__ import annotations

import io
import math

import pytest

from lowlevel import client


@pytest.mark.parametrize("gravity", [[0.0, 0.0, 0.0], [math.nan, 0.0, -1.0]])
def test_level_imu_refuses_a_gravity_reading_with_no_direction(gravity) -> None:
    class Link:
        def call(self, method: str, **params):
            return {"gravity": gravity, "imu_trim": [0.0, 0.0]}

        def pause(self, seconds: float) -> None:
            pass

    out = io.StringIO()
    args = client.build_parser().parse_args(["level-imu", "--seconds", "0.01"])
    assert client._run(Link(), args, out) == 1
    assert "refused" in out.getvalue() and "imu_trim:" not in out.getvalue(), out.getvalue()
