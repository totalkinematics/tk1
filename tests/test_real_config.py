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


@pytest.mark.parametrize(
    "text",
    [
        "servos:\n  neck_pan: {direction: 1, zero_counts: 300}\n",
        "servos:\n  neck_pan: {direction: 1, zero_counts: 846}\n",
        "servos:\n  neck_pan: {direction: 1, zero_counts: 3249}\n",
        "servos:\n  neck_tilt: {direction: 1, zero_counts: 455}\n",
        "servos:\n  neck_tilt: {direction: -1, zero_counts: 3640}\n",
        "servos:\n  left_gripper: {direction: 1, zero_counts: 63}\n",
        "servos:\n  left_gripper: {direction: 1, zero_counts: 3500}\n",
        "servos:\n  right_gripper: {direction: -1, zero_counts: 976}\n",
        "servos:\n  right_gripper: {direction: -1, zero_counts: 4032}\n",
        "can_channels:\n  1: can0\n  2: can0\n",
        "power_channel: can0\n",
    ],
)
def test_deep_bus_m2_i9_refuses_wrap_straddling_zero_counts_and_duplicate_can_channels(
    tmp_path: Path, text: str
) -> None:
    """Deep W2 M2 & I9: refuse servo zero_counts whose joint range leaves [64, 4031] (encoder 0/4095 wrap hazard),
    and refuse duplicate CAN channels across limbs and power_channel."""
    path = tmp_path / "robot.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        RealConfig.load(path)


@pytest.mark.parametrize(
    "text",
    [
        "servos:\n  neck_pan: {direction: 1, zero_counts: 847}\n",
        "servos:\n  neck_pan: {direction: -1, zero_counts: 3248}\n",
        "servos:\n  neck_tilt: {direction: 1, zero_counts: 456}\n",
        "servos:\n  neck_tilt: {direction: 1, zero_counts: 3639}\n",
        "servos:\n  left_gripper: {direction: 1, zero_counts: 64}\n",
        "servos:\n  left_gripper: {direction: 1, zero_counts: 3118}\n",
        "servos:\n  right_gripper: {direction: -1, zero_counts: 977}\n",
        "servos:\n  right_gripper: {direction: -1, zero_counts: 4031}\n",
    ],
)
def test_deep_bus_m2_accepts_boundary_safe_zero_counts(tmp_path: Path, text: str) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text(text)
    assert RealConfig.load(path) is not None


def test_deep_bus_m1_i10_real_hardware_close_idempotent_and_dead_servo_thread_reported(monkeypatch) -> None:
    """Deep W2 M1 defense-in-depth & I10: second RealHardware.close() must not close the lock fd twice, and
    RealHardware.servo_faults() must report BUS_DOWN if the servo bus thread is dead."""
    import types

    from lowlevel import feetech, real

    released: list[int] = []
    monkeypatch.setattr(real, "release_actuators", released.append)
    hw = object.__new__(real.RealHardware)
    hw._lock = 42
    hw._opened = types.SimpleNamespace(close=lambda: None)
    hw._servos = types.SimpleNamespace(mounts={"neck_pan": feetech.ServoMount(1)}, faults={}, alive=False)

    faults = hw.servo_faults()
    assert "neck_pan" in faults and faults["neck_pan"].startswith(feetech.BUS_DOWN), faults

    hw.close()
    hw.close()
    assert released == [42], f"lock fd released more than once: {released}"
