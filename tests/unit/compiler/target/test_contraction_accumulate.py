"""K accumulation on real and invented units, judged by exact execution and by planted bugs."""

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hardware_fixture import invented_unit
from tests.assertions import raises

from merlin.compiler.frontend import ir
from merlin.compiler.target.common.contraction.accumulate import (
    AccumulationError,
    Accumulator,
    accumulate,
    accumulate_on,
    check_accumulation,
    check_on,
)
from merlin.contracts import load_design
from merlin.verification import reference

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def product(m, n, k, *, mapping=None, seeded=False, transposed=False):
    """An i8 x i8 -> i32 matrix product, from zero or from an argument, with either weight layout."""
    weights, layout = ((n, k), "d1, d2") if transposed else ((k, n), "d2, d1")
    a, b, c = f"tensor<{m}x{k}xi8>", f"tensor<{weights[0]}x{weights[1]}xi8>", f"tensor<{m}x{n}xi32>"
    start = "" if seeded else f"""
        %empty = tensor.empty() : {c}
        %zero = arith.constant 0 : i32
        %init = linalg.fill ins(%zero : i32) outs(%empty : {c}) -> {c}"""
    attributes = f' {{merlin.mapping = "{mapping}"}}' if mapping else ""
    return f"""module {{
      func.func @forward(%a: {a}, %b: {b}{f', %init: {c}' if seeded else ''}) -> {c} {{{start}
        %r = "linalg.generic"(%a, %b, %init) <{{
            indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> ({layout})>,
                             affine_map<(d0, d1, d2) -> (d0, d1)>],
            iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>,
                              #linalg.iterator_type<reduction>],
            operandSegmentSizes = array<i32: 2, 1>}}> ({{
        ^bb0(%x: i8, %y: i8, %sum: i32):
          %l = arith.extsi %x : i8 to i32
          %w = arith.extsi %y : i8 to i32
          %p = arith.muli %l, %w : i32
          %s = arith.addi %sum, %p : i32
          linalg.yield %s : i32
        }}){attributes} : ({a}, {b}, {c}) -> {c}
        return %r : {c}
      }}
    }}"""


def execute(text, seed=0):
    module, rng = ir.parse(text), np.random.default_rng(seed)
    types = ir.entry_function(module).function_type.inputs
    bounds = {"i8": (-128, 128, np.int8), "i32": (-10**6, 10**6, np.int32)}
    arguments = []
    for kind in types:
        low, high, dtype = bounds[str(kind.element_type)]
        arguments.append(rng.integers(low, high, kind.get_shape(), dtype=dtype))
    return np.asarray(reference.evaluate(module, arguments))


@pytest.mark.parametrize("name,mapping,transposed,live", [
    ("gemmini", None, False, 21), pytest.param("atlas", "mxu0_matmul", True, 2, id="transposed-two-live"), ("atlas", "mxu1_matmul", False, 2)])
def test_each_unit_keeps_as_many_sums_as_it_holds_and_the_result_is_exact(name, mapping, transposed, live):
    design = load_design(DESIGNS / name / "spec")
    text = product(100, 40, 70, mapping=mapping, transposed=transposed)
    tiled = accumulate(text, design)
    assert check_accumulation(text, tiled, design)["peak_live"] == live
    np.testing.assert_array_equal(execute(tiled), execute(text))


def test_a_unit_without_the_capability_is_refused_by_name():
    atlas, mx = (load_design(DESIGNS / name / "spec") for name in ("atlas", "mx_gemmini"))
    seeded = product(64, 32, 64, mapping="mxu0_matmul", seeded=True)
    mappings = atlas.software["mappings"]
    stages = [stage for stage in mappings["mxu0_matmul"]["stages"] if stage["role"] != "load_seed"]
    unseeded = replace(atlas, software=atlas.software | {
        "mappings": mappings | {"mxu0_matmul": mappings["mxu0_matmul"] | {"stages": stages}}})
    with raises(AccumulationError, contains="mxu0_matmul cannot load an initial value"):
        accumulate(seeded, unseeded)
    accumulate(seeded, atlas)
    accumulate(seeded.replace("mxu0", "mxu1"), atlas)
    with raises(AccumulationError, contains="mappings.projection.partials.live_tiles is unknown"):
        accumulate(product(64, 32, 64, mapping="projection"), mx)
    with raises(AccumulationError, contains="names its mapping"):
        accumulate(product(64, 32, 64), atlas)


# ---- invented machines -----------------------------------------------------------------------------


def corrupt(text, rng):
    """One random edit of a tiled program: move a slice, reorder, drop or rewire a tile."""
    module = ir.parse(text)
    slices = [op for op in module.walk() if op.name in ("tensor.extract_slice", "tensor.insert_slice")]
    tiles = [op for op in module.walk() if op.name == "linalg.generic"]
    kind = rng.randrange(4)
    if kind == 0:
        op = rng.choice(slices)
        offsets = list(op.static_offsets.get_values())
        axis = rng.randrange(len(offsets))
        offsets[axis] = max(0, offsets[axis] + rng.choice((-2, -1, 1, 2)))
        whole = (op.source if op.name == "tensor.extract_slice" else op.dest).type.get_shape()
        if offsets[axis] + op.static_sizes.get_values()[axis] > whole[axis]:
            return None
        op.static_offsets = type(op.static_offsets).from_list(op.static_offsets.elt_type, offsets)
    elif kind == 1 or len(tiles) < 2:
        op = rng.choice(tiles)
        op.results[0].replace_all_uses_with(op.outputs[0])
        op.detach()
        op.erase()
    else:
        first, second = sorted(rng.sample(range(len(tiles)), 2))
        first, second = tiles[first], tiles[second]
        index = rng.randrange(3) if kind == 2 else 2
        if first.operands[index].type != second.operands[index].type:
            return None
        second.operands[index] = first.operands[index]
    try:
        module.verify()
    except Exception:  # noqa: BLE001  not a program, so nothing to judge
        return None
    return ir.print_generic(module)


def judge_invented_units(seed, rounds):
    """Programs and corrupted programs for random units; every accepted one must execute exactly."""
    rng, seen = random.Random(seed), Counter()
    for _ in range(rounds):
        unit = invented_unit(rng)
        text = product(*(rng.randint(1, 7) for _ in range(3)), seeded=rng.random() < 0.3,
                       transposed=rng.random() < 0.5)
        try:
            tiled = accumulate_on(text, (unit,))
        except AccumulationError:
            seen["machine refused"] += 1
            continue
        want, report = execute(text), check_on(text, tiled, (unit,))
        assert report["peak_live"] <= unit.live_tiles
        np.testing.assert_array_equal(execute(tiled), want)
        seen["exact"] += 1
        for _ in range(6 if report["products"] else 0):
            if (bad := corrupt(tiled, rng)) is None:
                continue
            try:
                check_on(text, bad, (unit,))
            except ValueError:
                seen["edit refused"] += 1
            else:
                np.testing.assert_array_equal(execute(bad), want, err_msg=f"accepted for {unit}:\n{bad}")
                seen["edit accepted"] += 1
    return seen


def test_invented_units_get_exact_programs_and_no_wrong_program_is_accepted():
    seen = judge_invented_units(20261222, 40)
    assert seen["exact"] > 15 and seen["machine refused"] > 4 and seen["edit refused"] > 40, seen


# ---- the checker -----------------------------------------------------------------------------------

UNIT = Accumulator("unit", (4, 4, 4), 2, True, False)


@pytest.mark.parametrize("change,reason", [
    ({"live_tiles": 1}, "2 partial sums are live and unit holds 1"),
    ({"continues": False}, "unit cannot add to a partial sum it holds"),
    ({"tile": (4, 4, 2)}, "a tile of 4 exceeds the 2"),
    ({"live_tiles": None}, "partials.live_tiles is unknown"),
])
def test_the_checker_judges_the_unit_it_is_given_not_the_one_the_pass_used(change, reason):
    text = product(8, 4, 8)
    tiled = accumulate_on(text, (UNIT,))
    check_on(text, tiled, (UNIT,))
    with raises(AccumulationError, contains=reason):
        check_on(text, tiled, (replace(UNIT, **change),))


def test_k_steps_keep_source_order_because_rounding_sums_depend_on_it():
    text = product(4, 4, 8)
    module = ir.parse(accumulate_on(text, (UNIT,)))
    first, second = (op for op in module.walk() if op.name == "linalg.generic")
    for index in (0, 1):
        a, b = first.operands[index], second.operands[index]
        b.owner.detach()
        first.parent.insert_op_before(b.owner, first)
        first.operands[index], second.operands[index] = b, a
    swapped = ir.print_generic(module)
    np.testing.assert_array_equal(execute(swapped), execute(text))  # exact for wrapping integers only
    with raises(ValueError, contains="adds K from 4 to a sum that holds K below 0"):
        check_on(text, swapped, (UNIT,))


def test_every_declared_fact_changes_a_plan_or_a_verdict():
    def outcome(unit, **options):
        try:
            return accumulate_on(product(8, 4, 8, **options), (unit,))
        except AccumulationError as refusal:
            return str(refusal)

    changes = {"tile": (2, 4, 4), "live_tiles": 1, "continues": False, "seedable": True}
    same = [fact for fact, value in changes.items() if all(
        outcome(replace(UNIT, **{fact: value}), seeded=s) == outcome(UNIT, seeded=s) for s in (False, True))]
    assert not same
    for fact in ("live_tiles", "continues", "seedable"):
        with raises(AccumulationError, contains=f"{fact} is unknown"):
            accumulate_on(product(8, 4, 8), (replace(UNIT, **{fact: None}),))


def test_a_product_that_fits_and_the_rest_of_the_program_stay_as_they_were():
    text = product(4, 4, 4)
    assert ir.same_typed_graph(ir.parse(accumulate_on(text, (UNIT,))), ir.parse(text))
    with raises(ValueError, contains="does not match"):
        check_on(text, text.replace("constant 0", "constant 1"), (UNIT,))


def test_rectangular_reuse_is_visible_in_mlir_and_preserves_a_seed_and_tails():
    unit = Accumulator("unit", (4, 4, 4), 4, True, True)
    text = product(7, 8, 6, seeded=True, transposed=True)
    tiled = accumulate_on(text, (unit,))
    assert check_on(text, tiled, (unit,)) == {"peak_live": 4, "tiled": 1, "products": 8}
    products = [op for op in ir.parse(tiled).walk() if op.name == "linalg.generic"]
    for index in (0, 1):
        assert len({op.inputs[index] for op in products}) == 4
    np.testing.assert_array_equal(execute(tiled), execute(text))


def test_panel_tradeoffs_match_exhaustive_search():
    from itertools import product as combinations

    from merlin.compiler.semantic.panels import panel_choices

    for mt, nt, capacity, inputs in combinations(range(1, 10), range(1, 11), range(1, 12), (1, 3, 7)):
        m, n = 3 * mt - 2, 5 * nt - 1
        options = panel_choices(m, n, (3, 5, 2), capacity, max_lhs_tiles=inputs)
        actual = [p.sweeps(mt, nt) for p in options]
        all_costs = {(-(-nt // w), -(-mt // h))
                     for h in range(1, min(mt, inputs) + 1) for w in range(1, nt + 1) if h*w <= capacity}
        assert set(actual) == {(a, b) for a, b in all_costs if not any(
            x <= a and y <= b and (x, y) != (a, b) for x, y in all_costs)}
        costs = [a*m + b*n for a, b in actual]
        assert costs == sorted(costs)
        for panel in options:
            assert panel.rows * panel.columns <= capacity and panel.rows <= inputs
