"""Exact complete-plan comparison, fixed and over a declared serial link range."""
from dataclasses import replace
from fractions import Fraction

import pytest

from merlin.compiler.planning.complete_plan_cost import (
    CompletePlanCost,
    CompletePlanCostRange,
    compare_complete_plan_costs,
)


def cost(device, host=0, *, model="fixture-timing"):
    return CompletePlanCost(device, host, 100, 100, "fixture-target", model, ("fixture",))


def ranged(device, link_bytes, rates=(10, 20, 40)):
    return CompletePlanCostRange(cost(device), link_bytes, rates, "fixture-link", ("fixture decomposition",))


def test_fixed_costs_select_the_cheapest_and_break_ties_by_identity():
    result = compare_complete_plan_costs((("a", cost(30)), ("b", cost(20, 5))))
    assert (result["status"], result["selected_identity"]) == ("dominant", "b")
    assert compare_complete_plan_costs((("b", cost(1)), ("a", cost(1))))["selected_identity"] == "a"
    assert cost(1, 1).seconds == Fraction(2, 100)


def test_range_dominance_needs_both_endpoints():
    # b saves 1 s of fixed time and serializes 30 more bytes: cheaper at 40 B/s, dearer at 10 B/s.
    crossing = compare_complete_plan_costs((("a", ranged(200, 0)), ("b", ranged(100, 30))))
    assert crossing["status"] == "nominal_only"
    assert crossing["scenarios"]["lower"]["plans"]["b"]["regret_seconds"] != {"numerator": 0, "denominator": 1}
    # With no extra link bytes, b is cheaper over the whole declared interval.
    dominant = compare_complete_plan_costs((("a", ranged(200, 10)), ("b", ranged(100, 10))))
    assert (dominant["status"], dominant["selected_identity"]) == ("dominant", "b")
    tolerated = compare_complete_plan_costs((("a", ranged(200, 0)), ("b", ranged(100, 30))),
                                            relative_tolerance=Fraction(1))
    assert tolerated["status"] == "within_tolerance"


def test_unknown_or_inconsistent_estimates_make_no_choice():
    unknown = compare_complete_plan_costs((("a", cost(1)), ("b", None)))
    assert (unknown["status"], unknown["selected_identity"], unknown["unknown"]) == ("unknown", None, ["b"])
    with pytest.raises(ValueError, match="different targets"):
        compare_complete_plan_costs((("a", cost(1)), ("b", cost(1, model="other"))))
    with pytest.raises(ValueError, match="distinct"):
        compare_complete_plan_costs((("a", cost(1)), ("a", cost(2))))
    for key, value in (("host_cycles", None), ("device_cycles", -1), ("device_clock_hz", 0)):
        with pytest.raises(ValueError):
            replace(cost(1), **{key: value})
    with pytest.raises(ValueError, match="ordered"):
        ranged(1, 1, (40, 20, 10))
