"""The waist's tab screws have a torque under the clinch nuts' torque-out and a removable threadlocker (R3-ST-5).

At bbffcd1 the tab screws had no torque and took Loctite 243 by default. A PEM S-M4-0 turns out of 5052-H34 at
2.37 N·m, and a screw that binds in a cured 243 thread spins its nut in the plate. On legs that nut sits under P02 and
cannot be held, so the top module could not come off.
"""

from __future__ import annotations

import pytest

from cad import assembly, waist
from cad.lib import build as b

pytestmark = pytest.mark.cad

NUT_FACTOR_CLAMP = b.NUT_FACTOR_CLAMP


def test_the_tab_torque_stays_well_under_the_nuts_torque_out() -> None:
    assert waist.TAB_TORQUE <= 0.7 * waist.NUT_TORQUE_OUT, (
        f"{waist.TAB_TORQUE} N·m against a {waist.NUT_TORQUE_OUT} N·m torque-out"
    )


def test_the_tab_preload_holds_the_catch_load_with_margin() -> None:
    preload = waist.TAB_TORQUE / (NUT_FACTOR_CLAMP * 0.004)
    assert preload >= 5.0 * waist.CATCH_LOAD_PER_TAB, f"{preload:.0f} N against {waist.CATCH_LOAD_PER_TAB} N per tab"


def test_the_catch_load_follows_the_mass_budget_and_bounds_the_cad() -> None:
    """Batch 5: 208 N was typed in from 11.0 of 19.8 kg. It is the hoist's peak times the share of the budget that can
    hang below the waist, and the CAD's legs module, reserve included, weighs less than that share."""
    from cad.export import link_inertials
    from spec.robot import MASS_BUDGET, TARGET_MASS_KG

    below = sum(cap.cap_kg for cap in MASS_BUDGET if cap.group in waist.BELOW_WAIST)
    assert waist.CATCH_LOAD_PER_TAB == pytest.approx(waist.HOIST_CATCH * below / TARGET_MASS_KG / 4)
    assert waist.CATCH_LOAD_PER_TAB > 208.0, "the budget grew; the load a tab is checked against cannot shrink"
    top = assembly.top()
    whole = sum(body.mass for body in link_inertials().values())
    top_kg = sum(body.mass for body in link_inertials(assembly.place(top), assembly.fastener_masses(top)).values())
    assert 10.0 < whole - top_kg < below, f"the legs module is {whole - top_kg:.2f} kg in the CAD"
    assert (whole - top_kg) / whole <= below / TARGET_MASS_KG


def test_the_threadlocker_breaks_away_under_the_torque_out() -> None:
    assert waist.TAB_THREADLOCKER == "Loctite 222"


def test_every_tab_screw_names_its_torque_and_threadlocker() -> None:
    found = 0
    for module in (assembly.robot(), *assembly.lower_modules().values()):
        for fastener in module.fasteners:
            if "tabs into" not in fastener.use:
                continue
            found += 1
            assert f"{waist.TAB_TORQUE:g} N·m" in fastener.use and waist.TAB_THREADLOCKER in fastener.use, fastener.use
            assert "not 243" in fastener.use, fastener.use
    assert found == 3, "legs, stand and wheels each list their tab screws"


def test_every_m4_clinch_nut_screw_caps_torque_and_uses_loctite_222() -> None:
    """CARBON-R11-1: every M4 PEM S-M4-0 clinch-nut joint (P02/S01/W02 waist tabs AND P04 pack-fuse DIN rail)
    must cap torque at <= 0.70x PEM torque-out (1.5 N·m vs 2.37 N·m) and specify Loctite 222, never 243."""
    p04_rail = [
        f for f in assembly.robot().fasteners if f.use.startswith("pack fuse rail down to P04's clinch nuts")
    ]
    assert len(p04_rail) == 1, f"expected 1 P04 pack-fuse clinch-nut fastener entry, got {p04_rail}"
    use = p04_rail[0].use
    assert f"{waist.TAB_TORQUE:g} N·m" in use and waist.TAB_THREADLOCKER in use and "not 243" in use, use
    assert waist.TAB_TORQUE <= 0.70 * waist.NUT_TORQUE_OUT
