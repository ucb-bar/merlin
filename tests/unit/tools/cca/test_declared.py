"""A compiler schedule and an expert path can share coordinates while differing in storage or order."""

import pytest

from merlin.tools.cca.products import Products, compare
from merlin.tools.cca.profitability import measured, screen


def products(order=(0, 4), row=0, shared=False):
    trace = Products()
    for issue in (3, 5, 7):
        trace.load(issue)
    for column in order:
        trace.product((0, 0, column), (2, 8, 4), 3, 5 if shared or not column else 7,
                      resident=False, accumulate=False, storage=["local", row, column, "sum", column])
    return trace.summary()


def test_product_comparison_separates_scheduling_placement_and_dependencies():
    original = products()
    assert compare(original, original)["status"] == "matched"
    for field, changed in [("issue_order", products(order=(4, 0))), ("placement", products(row=15)),
                           ("dependencies", products(shared=True))]:
        result = compare(original, changed)
        assert result["status"] == "different"
        assert [k for k, same in result["same"].items() if not same] == [field]
    assert compare(original, products(order=(0,)))["status"] == "different_domain"
    assert compare(original, None)["status"] == "unresolved"
    with pytest.raises(ValueError, match="duplicate"):
        products(order=(4, 4))


def test_screen_never_promotes_issue_separation_to_measured_gain():
    def costs(n):
        return {"weight_staging": {"same_band_preloads": n, "static_commands": 4, "partial_transfers": 0}}

    assert screen(costs(57), costs(1))["decision"] == "abstain"
    assert screen(costs(1), costs(1))["decision"] == "reject"
    checked = dict(status="checked", proposal_effect="observed", emitted_effect="observed",
                   same_command_ir_as_proposal=True)
    assert measured(checked, -10, 5) == measured(checked, 5, -10) == "reject_regression"
    assert measured(checked, -10, 0) == "no_strict_gain"
    assert measured(checked, -10) == "modeled_gain_only"
    assert measured(checked, -10, -2) == "matched_rtl_gain"
    assert measured(dict(checked, same_command_ir_as_proposal=False), -10, -2) == "unestablished"


def test_measurement_priority_preserves_tradeoffs_and_omits_refusals():
    from merlin.tools.cca.profitability import trial_order

    def plan(loads, sites):
        return dict(loads=loads, bytes=100, costs={"static_issue_sites": sites},
                    first_compute=dict(known_bytes=50, loads=2))

    def trial(key, loads, sites):
        return dict(id=key, eligible=True, effect="observed", status="checked", after=plan(loads, sites))

    choices = [trial("shorter", 7, 3), trial("redundant", 7, 4), trial("wider", 5, 6),
               dict(trial("unsafe", 1, 1), eligible=False), dict(status="refused")]
    assert trial_order(plan(9, 3), choices) == [["shorter", "wider"], ["redundant"]]
    assert choices[2]["cost_delta"]["static_issue_sites"] == 3


def test_pool_store_follows_renamed_isa_fields_and_refuses_an_unknown_setting():
    from merlin.contracts.isa.effect_expression import Expr
    from merlin.contracts.isa.pool_store import complete

    def previous(key):
        return ["last", "options", key]

    source = dict(at=["this", "start"], columns=["this", "lanes"], transposed=False)
    dest = dict(at=["this", "base"], stride=previous("pitch"), transposed=False, memory="host", format="u8")
    reads = [source, 1, False, *map(previous, ("size", "step", "h", "w", "ny", "nx", "line")), 32]
    case = dict(op="pool", reads=reads, writes=[dest], when=[(previous("step"), True)])
    linked = {"control": [dict(name="options", cases=[dict(op="config", when=[(["this", "valid"], True)])])]}
    recipe = complete({"regions": [dict(when="step == 0")]}, [case], linked, lambda ref: ref[-1])
    assert recipe["regions"][1]["repeat"] == [["ny", "line * pitch"]]
    admitted = Expr(recipe["requires"], {"step", "valid"})
    assert admitted(dict(step=2, valid=1)) == 1
    assert admitted(dict(step=2, valid=0)) == 0
    assert admitted(dict(step=2)) is None

    state = dict(step=2, valid=1, size=3, h=3, w=3, ny=2, nx=2, line=3, start=0, lanes=8, up=1, side=1, pitch=8, element_bytes=1)

    def valid(recipe):
        return Expr(recipe["regions"][1]["requires"], set(state))

    assert valid(recipe)(state) == 0  # Lower and right samples require explicit zero-padding support.
    case["reads"] = [*reads[:-1], previous("up"), previous("side"), reads[-1]]
    padded = complete({"regions": [dict(when="step == 0")]}, [case], linked, lambda ref: ref[-1])
    fits = valid(padded)
    assert fits(state) == 1
    assert fits(dict(state, start=24)) == 0  # crosses a bank boundary
    assert fits(dict(state, up=3)) == 0  # a whole window in padding
    assert fits(dict(state, ny=4)) == 0
    assert fits(dict(state, pitch=7)) == 0
    assert fits({k: v for k, v in state.items() if k != "side"}) is None
