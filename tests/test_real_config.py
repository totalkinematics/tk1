"""config/robot.yaml is read strictly: a setting the robot does not know is an error, never a silent default."""

from __future__ import annotations

from pathlib import Path

import pytest

from lowlevel.powerboard import PowerSource
from lowlevel.real import ConfigError, RealConfig, choose_body
from spec.robot import STAND


def test_the_shipped_config_loads_and_runs_on_the_packs() -> None:
    assert RealConfig.load().power_source is PowerSource.PACK


def test_the_shipped_config_names_the_lower_module() -> None:
    """Fable R4 R4-SW-7: it shipped with `lower:` commented out, so every start with the stop in, which is how the
    build guide starts the top half, was refused. The stand is the first module built."""
    assert RealConfig.load().lower == "stand"
    assert choose_body({}, RealConfig.load().lower, motor_power=False) == STAND, "a start with the stop in"


def test_bench_is_read(tmp_path: Path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text("power_source: bench\n")
    assert RealConfig.load(path).power_source is PowerSource.BENCH


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("power_sorce: bench\n", "power_sorce"),
        ("power_source: tethered\n", "power_source"),
        ("lower: tracks\n", "lower"),
        ("servos:\n  neck_yaw: {direction: 1.0}\n", "neck_yaw"),
        ("servos:\n  neck_pan: {zero_count: 2000}\n", "zero_count"),
    ],
)
def test_a_bad_setting_is_refused_naming_the_file_and_the_setting(
    tmp_path: Path, text: str, named: str
) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError) as refused:
        RealConfig.load(path)
    assert str(path) in str(refused.value) and named in str(refused.value)
