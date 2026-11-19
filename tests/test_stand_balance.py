"""The legs' stand hold leans the ankles against the base pitch the IMU reads, and touches nothing else."""

from __future__ import annotations

import math

import pytest

from lowlevel.control import STAND_PITCH_GAIN, Legs


def test_a_level_base_gets_the_plain_hold() -> None:
    legs = Legs(None)
    assert legs.stand(1.0, {}, (0.0, 0.0, -1.0)) == legs.stand(1.0, {})


def test_a_pitched_base_moves_only_the_ankle_pitch_targets() -> None:
    legs = Legs(None)
    lean = math.radians(5.0)
    plain = legs.stand(1.0, {})
    leaning = legs.stand(1.0, {}, (math.sin(lean), 0.0, -math.cos(lean)))
    for name, command in leaning.items():
        shift = command.position - plain[name].position
        if name.endswith("ankle_pitch"):
            assert shift == pytest.approx(STAND_PITCH_GAIN * lean)
        else:
            assert shift == pytest.approx(0.0)
        assert (command.kp, command.kd) == (plain[name].kp, plain[name].kd)
