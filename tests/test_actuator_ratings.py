"""Actuator ratings transcribed from the RobStride manuals in cad/vendor/robstride (sections 1.3 and 1.4).

Each manual has two overload tables. The first is tested at 100 rpm: the rotating rating. The second, "maximum
overload curve of motor stall" ("thermal testing" in some manuals), is the standstill rating, where one phase carries
the heat; it is the one that sizes a standing robot and feeds the supervisor's overload allowance. The spec once took
the EL05's standstill figures from the rotating table (review AR2-2) and its gear ratio from the RS02 (AR2-8). These
tests pin every model to its manual so neither can come back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from spec.actuators import ACTUATORS


@dataclass(frozen=True)
class Manual:
    file: str
    page: int
    """Printed page of the stall table."""
    stall_rated: float
    """N.m, the stall table's 'rated' row."""
    stall_table: dict[float, float]
    """N.m to seconds at standstill before the drive's stall protection trips."""
    rotating_rated: float
    """Section 1.3 item 3, 'tested at 100 rpm'."""
    peak: float
    no_load_rpm: float
    torque_constant: float
    ratio: float
    mass_g: float


MANUALS: dict[str, Manual] = {
    "RS03": Manual(
        "RS03User Manual261013.pdf", 11, 13.0, {60: 1, 50: 4, 40: 9, 30: 25, 20: 190}, 20.0, 60.0, 200.0, 2.36, 9.0, 880
    ),
    "RS06": Manual(
        "RS06User Manual260713.pdf",
        10,
        8.0,
        {36: 1, 30: 1, 25: 5, 20: 11, 17: 15, 11: 200},
        11.0,
        36.0,
        480.0,
        1.09,
        9.0,
        621,
    ),
    "RS02": Manual(
        "RS02User Manual260713.pdf",
        10,
        6.0,
        {17: 6, 15: 10, 13: 22, 11: 40, 9: 174, 7: 867},
        6.0,
        17.0,
        410.0,
        1.22,
        7.75,
        380,
    ),
    "RS00": Manual(
        "RS00User Manual260713.pdf",
        10,
        3.6,
        {14: 1.5, 13: 1.5, 12: 2, 11: 3, 10: 5, 9: 9, 8: 16, 7: 43, 6: 74, 5: 110},
        5.0,
        14.0,
        315.0,
        1.48,
        10.0,
        310,
    ),
    "EL05": Manual(
        "EL05User Manual260713.pdf", 10, 1.1, {6: 1, 5: 2, 4: 6, 3: 13, 1.8: 175}, 1.8, 6.0, 430.0, 0.94, 9.0, 242
    ),
}


def test_every_actuator_in_the_spec_has_a_transcribed_manual() -> None:
    assert set(MANUALS) == set(ACTUATORS)


@pytest.mark.parametrize("model", sorted(MANUALS))
def test_the_standstill_rating_is_the_stall_tables_rated_row(model: str) -> None:
    assert ACTUATORS[model].stall_torque == pytest.approx(MANUALS[model].stall_rated)


@pytest.mark.parametrize("model", sorted(MANUALS))
def test_every_stall_curve_point_is_a_row_of_the_stall_table(model: str) -> None:
    """A point from the rotating table (the EL05's old (2, 300)) is not a row of the stall table, so it fails here."""
    actuator, manual = ACTUATORS[model], MANUALS[model]
    torques = [point.torque for point in actuator.stall_curve]
    assert torques == sorted(torques), "the curve must rise in torque"
    assert torques[0] > actuator.stall_torque
    assert torques[-1] == pytest.approx(actuator.peak_torque), "the curve must reach peak torque"
    for point in actuator.stall_curve:
        match = [seconds for torque, seconds in manual.stall_table.items() if math.isclose(torque, point.torque)]
        assert match, f"{model}: {point.torque} N.m is not a row of the manual's stall table (page {manual.page})"
        assert point.seconds == pytest.approx(match[0]), f"{model}: {point.torque} N.m for {point.seconds} s"


@pytest.mark.parametrize("model", sorted(MANUALS))
def test_rotating_rating_peak_torque_constant_and_ratio_match_the_manual(model: str) -> None:
    actuator, manual = ACTUATORS[model], MANUALS[model]
    assert actuator.rated_torque == pytest.approx(manual.rotating_rated)
    assert actuator.peak_torque == pytest.approx(manual.peak)
    assert actuator.torque_constant == pytest.approx(manual.torque_constant)
    assert actuator.gear_ratio == pytest.approx(manual.ratio)


@pytest.mark.parametrize("model", sorted(MANUALS))
def test_speed_and_mass_differ_from_the_manual_only_on_the_safe_side(model: str) -> None:
    """A lower no-load speed trips the supervisor's speed rule earlier; a heavier actuator loads the torque gate more.
    The RS03 sits on both (195 rpm against 200, 0.90 kg against 0.88)."""
    actuator, manual = ACTUATORS[model], MANUALS[model]
    rpm = actuator.no_load_speed * 60.0 / (2.0 * math.pi)
    assert manual.no_load_rpm * 0.95 <= rpm <= manual.no_load_rpm + 1e-6
    assert manual.mass_g / 1000.0 - 1e-9 <= actuator.mass <= manual.mass_g / 1000.0 + 0.025


def test_the_supervisor_counts_down_an_el05_held_above_its_standstill_rating() -> None:
    """With the rotating figure the allowance stayed at zero up to 1.8 N.m while the drive counted down to its own
    stall fault (AR2-2). Now 1.5 N.m is finite and 1.8 N.m gives the manual's 175 s."""
    from lowlevel.safety import allowed_seconds

    el05 = ACTUATORS["EL05"]
    assert math.isinf(allowed_seconds(el05, 1.1))
    assert math.isfinite(allowed_seconds(el05, 1.5))
    assert allowed_seconds(el05, 1.8) == pytest.approx(175.0)
    assert allowed_seconds(el05, 3.0) == pytest.approx(13.0)
