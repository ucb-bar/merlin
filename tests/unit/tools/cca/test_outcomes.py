"""Expose selective reporting, parity boundaries and dependence on one large shape."""

import pytest

from merlin.tools.cca.outcomes import Cycles, assess


def test_selected_cases_are_not_the_population():
    rows = {"small": Cycles(200, 100), "large": Cycles(1500, 2000), "tail": Cycles(600, 300)}
    result = assess(rows, {"small": True, "large": True, "tail": False})
    assert result["cases"] == 3 and result["trial_only"]["cases"] == 2
    assert result["trial_only"]["speedup"] == pytest.approx(1.5**0.5)
    assert result["with_fallback"] == pytest.approx(1.5**(1/3))
    assert result["unfiltered"] == pytest.approx(3**(1/3))
    assert result["oracle_upper_bound"] == pytest.approx(4**(1/3))
    assert result["saved_cycles"] == -400 and result["once_each"] == pytest.approx(2300/2700)
    assert result["trial_only"]["losses"] == ["large"] and result["withheld"]["wins"] == ["tail"]
    assert result["leave_one_out"] == pytest.approx({"min": 0.75**0.5, "max": 2**0.5})


def test_parity_is_inclusive_and_abstention_is_not_a_measured_gain():
    assert Cycles(990, 1000).outcome(100) == Cycles(1010, 1000).outcome(100) == "parity"
    assert Cycles(989, 1000).outcome(100) == "loss" and Cycles(1011, 1000).outcome(100) == "win"
    assert Cycles(990, 1000).outcome(0) == "loss"
    result = assess({"work": Cycles(10, 20)}, {"work": False})
    assert result["trial_only"]["speedup"] is None and result["leave_one_out"] is None
    assert result["with_fallback"] == 1 and result["withheld"]["losses"] == ["work"]


def test_missing_cases_and_invalid_units():
    for invalid in (True, 0, -1, 0.75):
        with pytest.raises(ValueError):
            Cycles(100, invalid)
    measure = {"case": Cycles(50, 60)}
    for choices in ({}, {"other": True}, {"case": 1}):
        with pytest.raises(ValueError):
            assess(measure, choices)
    with pytest.raises(ValueError):
        assess(measure, {"case": True}, band_bps=-10)


def test_rtl_separates_the_model_from_static_decisions():
    from merlin.tools.cca.panel import assessment

    cases = {
        "seen": {"trial": True, "before": {"modeled_cycles": 100, "rtl": {"call_cycles": 100}},
                 "after": {"modeled_cycles": 70, "rtl": {"call_cycles": 120}},
                 "static": {"startup_screen": {"decision": "abstain"}}},
        "missed": {"trial": False, "before": {"modeled_cycles": 90, "rtl": {"call_cycles": 120}},
                   "after": {"modeled_cycles": 95, "rtl": {"call_cycles": 100}},
                   "static": {"startup_screen": {"decision": "trial"}}},
    }
    assert "modeled_improvement" not in assessment(cases, rtl=False)
    result = assessment(cases, rtl=True)
    assert result["modeled_improvement"]["trial_only"]["losses"] == ["seen"]
    assert result["modeled_improvement"]["withheld"]["wins"] == ["missed"]
    assert result["startup_screen"]["trial_only"]["wins"] == ["missed"]
