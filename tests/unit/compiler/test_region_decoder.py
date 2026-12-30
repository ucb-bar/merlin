from copy import deepcopy
import itertools
import random
from math import prod

import numpy as np
import pytest
from xdsl.dialects.builtin import IntegerType, TensorType, f32

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body, regions
from merlin.compiler.interface.regions import Access, RegionRefused, check, decode, draw, emit, matches
from merlin.contracts import load_design
from merlin.contracts.numerics import readout
from merlin.verification import design_reference, reference

GEMMINI = load_design("examples/designs/gemmini/spec")
FORMATS = {name: IntegerType(int(name[1:])) for name in ("i8", "i32")} | {"f32": f32}
TERMS = ("row", "operand", "column", "weight")


def tensors(*texts):
    """``"2x3xi8"`` as a tensor type."""
    return [TensorType(FORMATS[element], [int(d) for d in shape]) for *shape, element in (t.split("x") for t in texts)]


def table(shape, taps, accesses, types):
    """The terms of a region from its definition, one loop iteration at a time."""
    found = {}
    for point in np.ndindex(*shape, *taps):
        for access in accesses:
            extents = types[access.operand].get_shape()
            at = [sum(m * p for m, p in zip(row, point)) + o for row, o in zip(access.matrix, access.offset)]
            if all(0 <= a < extent for a, extent in zip(at, extents)):
                key = (int(np.ravel_multi_index(point[:len(shape)], shape)) if shape else 0, access.operand,
                       int(np.ravel_multi_index(at, extents)))
                found[key] = found.get(key, 0) + access.weight
    return sorted((*key, weight) for key, weight in found.items() if weight)


def terms(region):
    return list(zip(*(getattr(region.linear, name).tolist() for name in TERMS)))


def value(region, inputs):
    """What a decoded region computes, from the design's scalar readout."""
    return design_reference.region(GEMMINI, [region], inputs)[0].ravel().tolist()


def draws(types, seed=0):
    rng = np.random.default_rng(seed)
    high = {t: 2**31 if t.element_type == FORMATS["i32"] else 128 for t in types}
    return [rng.integers(-high[t], high[t], t.get_shape()).astype(reference.storage_dtype(str(t.element_type)))
            for t in types]


def evaluated(block, inputs):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Region

    region = block.parent.clone() if block.parent else Region(block)
    function = func.FuncOp("forward", (block.arg_types, block.last_op.operand_types), region)
    return reference.evaluate(builtin.ModuleOp([function]), inputs)


WINDOW = (3, 3), (3, 3), [Access(0, ((2, 0, 1, 0), (0, 2, 0, 1)), (-1, -1))], ["6x6xi8"]
CASES = {
    "window": (*WINDOW, {"exit": "raw"}, "accumulate"),
    "prefix_sum": ((5, 4), (5,), [Access(0, ((1, 0, -1), (0, 1, 0)), (0, 0))], ["5x4xi8"], {"exit": "raw"},
                   "accumulate"),
    "flip_and_pad": ((7, 4), (), [Access(0, ((-1, 0), (0, 1)), (5, 0))], ["5x4xi8"], {"constant": 9}, "transfer"),
    "transpose_and_broadcast": ((2, 4, 5), (), [Access(0, ((0, 0, 1), (0, 1, 0)), (0, 0))], ["5x4xf32"], {},
                                "transfer"),
    "concat": ((7, 4), (), [Access(0, ((1, 0), (0, 1)), (0, 0)), Access(1, ((1, 0), (0, 1)), (-5, 0))],
               ["5x4xi8", "2x4xi8"], {}, "transfer"),
    "weighted_sum": ((5, 4), (), [Access(0, ((1, 0), (0, 1)), (0, 0), 3), Access(1, ((0, 0), (0, 1)), (0, 0), -2)],
                     ["5x4xi8", "1x4xi8"], {"constant": 7, "exit": "raw"}, "weighted"),
    "scaled_window": (*WINDOW, {"exit": "scaled", "scale": 0.0725, "relu": True}, "accumulate"),
    "scale_per_output": (*WINDOW, {"exit": "scaled", "scale": np.linspace(0.01, 0.5, 9)}, "accumulate"),
    "wrapped_difference": ((5, 4), (), [Access(0, ((1, 0), (0, 1)), (0, 0), 3), Access(1, ((0, 0), (0, 1)), (0, 0), -128)],
                           ["5x4xi8", "1x4xi32"], {"constant": 7, "exit": "wrapped"}, "weighted_wide"),
    "rectified_window": (*WINDOW, {"constant": -5, "exit": "rectified"}, "weighted_wide"),
    "window_to_i64": (*WINDOW, {"exit": "raw", "widened": True}, "accumulate"),
    "fill": ((2, 3), (), [], [], {"constant": -4}, "transfer"),
}


@pytest.mark.parametrize("name", CASES)
def test_an_emitted_body_decodes_to_its_definition(name):
    shape, taps, accesses, texts, options, mapping = CASES[name]
    types = tensors(*texts)
    block = emit(GEMMINI, shape, taps, accesses, types, **options)
    _check_tensor_body(block, allow_scalar_loops=True)
    region, = decode(GEMMINI, block)
    assert terms(region) == table(shape, taps, accesses, types)
    assert region.linear.rows == prod(shape) and region.exit == options.get("exit", "copy")
    assert region.relu == options.get("relu", False)
    if "scale" in options:
        assert np.array_equal(region.scale, np.broadcast_to(np.float32(options["scale"]), prod(shape)))
    assert matches(GEMMINI, [region], types)[0] == mapping
    inputs = draws(types)
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


def test_a_row_refuses_what_it_does_not_declare():
    types = tensors("5x4xi8", "1x4xi8")
    regions = decode(GEMMINI, emit(GEMMINI, *CASES["weighted_sum"][:3], types, exit="raw"))
    codes = {"transfer": "undeclared_exit", "accumulate": "weight_range", "absent": "undeclared_mapping"}
    for mapping, code in codes.items():
        with pytest.raises(RegionRefused) as refusal:
            check(GEMMINI, mapping, regions, types)
        assert refusal.value.code == code


def body(text):
    return ir.entry_function(ir.parse(text)).body.block


REDUCE = """func.func @forward(%x: {0}<4x3xi8>) -> tensor<3xi8> {{
  %init = arith.constant dense<0> : tensor<3xi8>
  %y = linalg.reduce ins(%x : {0}<4x3xi8>) outs(%init : tensor<3xi8>) dimensions = [0]
    (%a: i8, %b: i8) {{
      %s = arith.addi %a, %b : i8
      linalg.yield %s : i8
    }}
  func.return %y : tensor<3xi8>
}}"""


def test_a_tensor_reduction_is_a_pure_body():
    _check_tensor_body(body(REDUCE.format("tensor")), allow_scalar_loops=True)
    with pytest.raises(InterfaceError, match="linalg.reduce is not a pure"):
        _check_tensor_body(body(REDUCE.format("memref")), allow_scalar_loops=True)


EXITS = [("transfer", "copy"), *((name, exit) for name in ("accumulate", "weighted") for exit in ("raw", "scaled")),
         *(("weighted_wide", exit) for exit in ("raw", "wrapped", "rectified"))]


@pytest.mark.parametrize("mapping,exit", EXITS)
def test_draws_are_legal_bodies_of_the_requested_row(mapping, exit):
    for seed in range(12):
        size = (16, 15, 33)[seed % 3]
        block, record = draw(GEMMINI, mapping, exit, random.Random(seed), size)
        again, _ = draw(GEMMINI, mapping, exit, random.Random(seed), size)
        assert again.is_structurally_equivalent(block)
        assert size in record.values() and all(type(v) is int and v > 0 for v in record.values())
        types = list(block.arg_types)
        _check_tensor_body(block, allow_scalar_loops=True)
        region, = decode(GEMMINI, block)
        assert region.exit == exit and matches(GEMMINI, [region], types)[0] == mapping
        assert bool(region.linear.row.size) == ("inputs" in record)
        inputs = draws(types, seed)
        assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


def test_a_copy_draw_is_sometimes_a_fill_and_a_summed_draw_never_is():
    fills = {}
    for seed in range(160):
        block, record = draw(GEMMINI, "transfer", "copy", random.Random(seed), 15)
        if not block.args:
            region, = decode(GEMMINI, block)
            assert 15 in record.values() and "inputs" not in record and matches(GEMMINI, [region], []) == ["transfer"]
            assert region.linear.constant.tolist() == evaluated(block, [])[0].ravel().tolist()
            fills.setdefault(str(region.result.element_type), []).append(region.linear.constant[0])
        assert draw(GEMMINI, "accumulate", "raw", random.Random(seed), 15)[0].args
    assert set(fills) == {"i8", "i32", "f32"} and all(any(values) for values in fills.values())
    assert 8 <= sum(map(len, fills.values())) <= 40


def elementwise(result, scalars, *inputs):
    """A parallel generic whose scalar body is ``scalars`` and yields ``%r``."""
    names = "abcd"[:len(inputs)]
    typed = [f"tensor<2x3x{t}>" for t in inputs]
    identity = "affine_map<(d0, d1) -> (d0, d1)>"
    arguments = ", ".join(f"%{n}s: {t}" for n, t in zip(names, typed))
    return body(f"""func.func @forward({arguments}) -> tensor<2x3x{result}> {{
      %e = tensor.empty() : tensor<2x3x{result}>
      %y = linalg.generic {{indexing_maps = [{", ".join([identity] * (len(inputs) + 1))}],
          iterator_types = ["parallel", "parallel"]}}
          ins({", ".join(f"%{n}s" for n in names)} : {", ".join(typed)}) outs(%e : tensor<2x3x{result}>) {{
        ^bb0({", ".join(f"%{n}: {t}" for n, t in zip(names, inputs))}, %u: {result}):
          {scalars}
          linalg.yield %r : {result}
      }} -> tensor<2x3x{result}>
      func.return %y : tensor<2x3x{result}>
    }}""")


NARROW = """%lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %n = math.roundeven %q : f32
  %m = arith.maximumf %n, %lo : f32
  %c = arith.minimumf %m, %hi : f32
  %r = arith.fptosi %c : f32 to i8"""
CHANGE_ONE = """%k = arith.constant 5 : {0}
  %h = arith.constant {1} : {0}
  %t = arith.cmpi eq, %a, %k : {0}
  %r = arith.select %t, %h, %a : {0}"""
REFUSED = {
    "add_that_wraps_in_i16": ("may_wrap", "i16", "%x = arith.extsi %a : i8 to i16\n%k = arith.constant 300 : i16\n"
                              "%r = arith.muli %x, %k : i16", "i8"),
    "wrap_then_widen": ("may_wrap", "i32", "%s = arith.addi %a, %b : i8\n%r = arith.extsi %s : i8 to i32", "i8", "i8"),
    "product": ("product_of_inputs", "i32", "%x = arith.extsi %a : i8 to i32\n%r = arith.muli %x, %x : i32", "i8"),
    "maximum": ("not_linear", "i8", "%r = arith.maxsi %a, %b : i8", "i8", "i8"),
    "float_add": ("not_linear", "f32", "%r = arith.addf %a, %b : f32", "f32", "f32"),
    "float_plus_zero": ("not_integer", "f32", "%z = arith.constant 0.0 : f32\n%r = arith.addf %a, %z : f32", "f32"),
    "one_value_differs": ("tail_mismatch", "i8", CHANGE_ONE.format("i8", 6), "i8"),
    "one_of_every_i32_differs": ("tail_domain", "i32", CHANGE_ONE.format("i32", 6), "i32"),
    "narrowing_to_an_undeclared_format": ("tail_domain", "i16", "%r = arith.trunci %a : i32 to i16", "i32"),
    "wrap_then_clamp": ("may_wrap", "i8", "%n = arith.trunci %a : i32 to i8\n%z = arith.constant 0 : i8\n"
                        "%r = arith.maxsi %n, %z : i8", "i32"),
    "clamp_then_wrap": ("tail_domain", "i8", "%z = arith.constant 0 : i32\n%m = arith.maxsi %a, %z : i32\n"
                        "%r = arith.trunci %m : i32 to i8", "i32"),
    "largest_of_an_i32_and_one": ("tail_domain", "i32", "%o = arith.constant 1 : i32\n%r = arith.maxsi %a, %o : i32", "i32"),
    "smallest_of_an_i32_and_zero": ("tail_mismatch", "i32", "%z = arith.constant 0 : i32\n%r = arith.minsi %a, %z : i32",
                                    "i32"),
    "unsigned_comparison_with_zero": ("tail_domain", "i32", "%z = arith.constant 0 : i32\n"
                                      "%t = arith.cmpi ugt, %a, %z : i32\n%r = arith.select %t, %a, %z : i32", "i32"),
    "magnitude_of_every_i32": (
        "tail_domain", "i8", "%k = arith.constant -1.0 : f32\n%f = arith.sitofp %a : i32 to f32\n"
        "%g = arith.mulf %f, %k : f32\n%t = arith.cmpf olt, %f, %g : f32\n%q = arith.select %t, %g, %f : f32\n"
        + NARROW, "i32"),
    "true_as_minus_one": ("tail_mismatch", "i8", "%r = arith.extsi %a : i1 to i8", "i1"),
    "sum_of_bools": ("may_wrap", "i1", "%r = arith.addi %a, %b : i1", "i1", "i1"),
    "float_result": ("no_readout", "f32", "%r = arith.sitofp %a : i8 to f32", "i8"),
    "poison": ("undefined_value", "i8", "%k = arith.constant 9.0 : f32\n%f = arith.sitofp %a : i8 to f32\n"
               "%q = arith.mulf %f, %k : f32\n%r = arith.fptosi %q : f32 to i8", "i8"),
    # Spike rectifies after the scale, so a rectified sum has no portable negative scale.
    "negative_multiple_of_a_rectified_sum": (
        "tail_mismatch", "i8", "%k = arith.constant -0.1 : f32\n%z = arith.constant 0 : i8\n%p = arith.maxsi %a, %z : i8\n"
        "%f = arith.sitofp %p : i8 to f32\n%q = arith.mulf %f, %k : f32\n" + NARROW, "i8"),
    "falling_multiple_of_an_i32_plus_an_offset": (
        "tail_mismatch", "i8", "%k = arith.constant -0.1 : f32\n%z = arith.constant 127.0 : f32\n"
        "%f = arith.sitofp %a : i32 to f32\n%s = arith.mulf %f, %k : f32\n%q = arith.addf %s, %z : f32\n" + NARROW,
        "i32"),
    "rectified_negative_multiple_of_the_least_i32": (
        "tail_mismatch", "i8", "%k = arith.constant -0.1 : f32\n%z = arith.constant 0.0 : f32\n"
        "%f = arith.sitofp %a : i32 to f32\n%s = arith.mulf %f, %k : f32\n%q = arith.maximumf %s, %z : f32\n" + NARROW,
        "i32"),
    "division_whose_reciprocal_rounds": (
        "tail_mismatch", "i8", "%k = arith.constant 14.0 : f32\n%f = arith.sitofp %a : i8 to f32\n"
        "%q = arith.divf %f, %k : f32\n" + NARROW, "i8"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_body_that_is_not_shown_exact_is_refused(name):
    code, result, scalars, *inputs = REFUSED[name]
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, elementwise(result, scalars, *inputs))
    assert refusal.value.code == code


@pytest.mark.parametrize("scale,weight,readout", [(1.0, -1, 1.0), (0.1, 1, -0.1)])
def test_a_negated_float_is_its_product_with_minus_one(scale, weight, readout):
    block = elementwise("i8", f"%k = arith.constant {scale} : f32\n%f = arith.sitofp %a : i8 to f32\n"
                        "%s = arith.mulf %f, %k : f32\n%q = arith.negf %s : f32\n" + NARROW, "i8")
    region, = decode(GEMMINI, block)
    assert set(region.linear.weight.tolist()) == {weight} and set(region.scale.tolist()) == {float(np.float32(readout))}
    inputs = [np.array([[-128, -5, 0], [5, 64, 127]], np.int8)]
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


def test_a_guard_against_nan_does_not_hide_the_readout_of_a_wide_sum():
    guarded = NARROW.replace("%r = arith.fptosi %c", "%o = arith.cmpf ord, %c, %c : f32\n  %u0 = arith.constant 0.0 : f32\n"
                             "  %g = arith.select %o, %c, %u0 : f32\n  %r = arith.fptosi %g")
    text = "%k = arith.constant 0.1 : f32\n%f = arith.sitofp %a : i32 to f32\n%q = arith.mulf %f, %k : f32\n"
    region, = decode(GEMMINI, elementwise("i8", text + guarded, "i32"))
    assert region.exit == "scaled" and set(region.scale.tolist()) == {float(np.float32(0.1))}


@pytest.mark.parametrize("factor", ["-0.1", "-1.0", "-3.0"])
def test_a_rectified_negative_multiple_rectifies_the_negated_sum(factor):
    """Hardware rectifies before it scales, so a negative scale would keep the wrong half of the sums."""
    block = elementwise("i8", f"%k = arith.constant {factor} : f32\n%z = arith.constant 0.0 : f32\n"
                        "%f = arith.sitofp %a : i8 to f32\n%s = arith.mulf %f, %k : f32\n"
                        "%q = arith.maximumf %s, %z : f32\n" + NARROW, "i8")
    region, = decode(GEMMINI, block)
    assert region.relu and (region.scale > 0).all() and (region.linear.weight < 0).all()
    inputs = [np.array([[-128, -5, 0], [5, 64, 127]], np.int8)]
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


def sum_in_loops(last, step="%c"):
    """Sums of columns 1 to ``last - 1`` of each row, two at a time."""
    return body(f"""func.func @forward(%x: tensor<3x9xi8>) -> tensor<3xi32> {{
      %e = tensor.empty() : tensor<3xi32>
      %y = linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}}
          outs(%e : tensor<3xi32>) {{
        ^bb0(%u: i32):
          %i = linalg.index 0 : index
          %zero = arith.constant 0 : i32
          %a = arith.constant 0 : index
          %b = arith.constant 1 : index
          %c = arith.constant 2 : index
          %last = arith.constant 9 : index
          %total = scf.for %j = %b to {last} step {step} iter_args(%s = %zero) -> (i32) {{
            %pair = scf.for %k = %a to %c step %b iter_args(%t = %s) -> (i32) {{
              %at = arith.addi %j, %k : index
              %v = tensor.extract %x[%i, %at] : tensor<3x9xi8>
              %w = arith.extsi %v : i8 to i32
              %n = arith.addi %t, %w : i32
              scf.yield %n : i32
            }}
            scf.yield %pair : i32
          }}
          linalg.yield %total : i32
      }} -> tensor<3xi32>
      func.return %y : tensor<3xi32>
    }}""")


def test_a_scalar_loop_with_known_bounds_is_run_step_by_step():
    block = sum_in_loops("%last")
    region, = decode(GEMMINI, block)
    assert terms(region) == [(row, 0, 9 * row + column, 1) for row in range(3) for column in range(1, 9)]
    inputs = draws(block.arg_types)
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


@pytest.mark.parametrize("last,step,code", [("%i", "%c", "data_dependent_index"), ("%last", "%a", "unsupported_operation"),
                                            ("%last", "%c", "oversize")])
def test_a_scalar_loop_is_refused_without_known_forward_and_few_steps(last, step, code, monkeypatch):
    if code == "oversize":
        monkeypatch.setattr(regions, "MAX_LOOP_STEPS", 11)  # 4 outer steps of 2 inner ones make 12.
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, sum_in_loops(last, step))
    assert refusal.value.code == code


@pytest.mark.parametrize("result,admitted", [("i8", ("transfer", "copy")), ("i32", ("accumulate", "raw")),
                                             ("i64", ("accumulate", "raw"))])
def test_a_bool_widens_as_a_byte_that_holds_zero_or_one(result, admitted):
    block = elementwise(result, f"%r = arith.extui %a : i1 to {result}", "i1")
    regions, inputs = decode(GEMMINI, block), [np.array([[0, 1, 1], [1, 0, 0]], bool)]
    assert (matches(GEMMINI, regions, block.arg_types)[0], regions[0].exit) == admitted
    actual, expected = design_reference.region(GEMMINI, regions, inputs)[0], evaluated(block, inputs)[0]
    assert actual.dtype == expected.dtype and actual.tolist() == expected.tolist() == inputs[0].astype(int).tolist()


WRAPPING = {
    "add": ("i8", "%r = arith.addi %a, %b : i8", "i8", "i8"),
    "product": ("i8", "%k = arith.constant 2 : i8\n%r = arith.muli %a, %k : i8", "i8"),
    "narrowing": ("i8", "%r = arith.trunci %a : i32 to i8", "i32"),
    "narrowing_of_a_wrapped_sum": ("i8", "%s = arith.addi %a, %b : i32\n%r = arith.trunci %s : i32 to i8", "i32", "i32"),
}


@pytest.mark.parametrize("name", WRAPPING)
def test_a_sum_that_wraps_in_the_result_type_needs_a_wrapped_exit(name):
    result, scalars, *inputs = WRAPPING[name]
    block = elementwise(result, scalars, *inputs)
    region, = decode(GEMMINI, block)
    assert region.exit == "wrapped" and matches(GEMMINI, [region], block.arg_types) == ["weighted_wide"]
    arrays = draws(list(block.arg_types))
    assert value(region, arrays) == evaluated(block, arrays)[0].ravel().tolist()
    without = deepcopy(GEMMINI)
    del without.software["readout_bindings"]["weighted_wide"]["wrapped"]
    with pytest.raises(RegionRefused):
        decode(without, block)


def product(left, text):
    return body(f"""func.func @forward(%x: tensor<3x4x{left}>, %y: tensor<4x5xi32>) -> tensor<3x5xi32> {{
      %z = arith.constant 0 : i32
      %e = tensor.splat %z : tensor<3x5xi32>
      %r = linalg.generic {{indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>,
          affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"]}}
          ins(%x, %y : tensor<3x4x{left}>, tensor<4x5xi32>) outs(%e : tensor<3x5xi32>) {{
      ^bb0(%a: {left}, %b: i32, %c: i32):
        {text}
        %s = arith.addi %c, %p : i32
        linalg.yield %s : i32
      }} -> tensor<3x5xi32>
      func.return %r : tensor<3x5xi32>
    }}""")


@pytest.mark.parametrize("left,text", [
    ("i32", "%k = arith.constant -3 : i32\n%q = arith.muli %a, %k : i32\n%p = arith.muli %b, %q : i32"),
    ("i8", "%w = arith.extsi %a : i8 to i32\n%p = arith.muli %w, %b : i32")])
def test_a_matrix_product_needs_a_row_that_declares_products(left, text):
    block = product(left, text)
    types, regions = list(block.arg_types), decode(GEMMINI, block)
    arrays = draws(types)
    np.testing.assert_array_equal(evaluated(block, arrays)[0], design_reference.region(GEMMINI, regions, arrays)[0])
    assert matches(GEMMINI, regions, types) == ["weighted_wide"]
    without = deepcopy(GEMMINI)
    del without.software["region_mappings"]["weighted_wide"]["products"]
    assert matches(without, regions, types) == []


@pytest.mark.parametrize("text", [
    "%q = arith.muli %a, %b : i32\n%p = arith.muli %q, %b : i32",
    "%k = arith.constant 0.5 : f32\n%f = arith.sitofp %a : i32 to f32\n%d = arith.mulf %f, %k : f32\n"
    "%h = arith.fptosi %d : f32 to i32\n%p = arith.muli %h, %b : i32"], ids=["three_inputs", "rounded_input"])
def test_a_product_of_anything_but_two_elements_is_refused(text):
    with pytest.raises(RegionRefused, match="product_of_inputs|not_linear"):
        decode(GEMMINI, product("i32", text))


@pytest.mark.parametrize("text", ["%t = arith.cmpi sgt, %a, %z : i32\n%r = arith.select %t, %a, %z : i32",
                                  "%t = arith.cmpi sle, %a, %z : i32\n%r = arith.select %t, %z, %a : i32",
                                  "%r = arith.maxsi %z, %a : i32"])
def test_the_positive_part_of_every_i32_has_an_exit(text):
    block = elementwise("i32", "%z = arith.constant 0 : i32\n" + text, "i32")
    region, = decode(GEMMINI, block)
    assert region.exit == "rectified"
    arrays = [np.array([[-2**31, -1, 0], [1, 255, 2**31 - 1]], np.int32)]
    assert value(region, arrays) == evaluated(block, arrays)[0].ravel().tolist() == [0, 0, 0, 1, 255, 2**31 - 1]


def test_a_tail_that_changes_nothing_is_a_copy():
    region, = decode(GEMMINI, elementwise("i8", CHANGE_ONE.format("i8", 5), "i8"))
    assert region.exit == "copy"


@pytest.mark.parametrize("element", ["i8", "f32"])
def test_an_index_read_from_an_input_is_refused(element):
    block = body(f"""func.func @forward(%x: tensor<4x{element}>, %i: tensor<index>) -> tensor<1x{element}> {{
      %at = tensor.extract %i[] : tensor<index>
      %v = tensor.extract %x[%at] : tensor<4x{element}>
      %y = tensor.splat %v : tensor<1x{element}>
      func.return %y : tensor<1x{element}>
    }}""")
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, block)
    assert refusal.value.code == "data_dependent_index" and refusal.value.op.name == "tensor.extract"


def test_a_wide_sum_that_may_pass_the_accumulator_is_refused():
    block, _ = captured(lambda x: x.sum(1), np.zeros((6, 2), np.int32))
    with pytest.raises(RegionRefused):
        decode(GEMMINI, block)


def test_a_result_without_elements_is_refused():
    block, _ = captured(lambda x: x.permute(1, 0), np.zeros((0, 4), np.int8))
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, block)
    assert refusal.value.code == "unsupported_shape"


def test_an_oversize_body_is_refused_before_it_is_expanded():
    block = body("""func.func @forward(%x: tensor<65536x65536xi8>) -> tensor<65536x65536xi8> {
      func.return %x : tensor<65536x65536xi8>
    }""")
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, block)
    assert refusal.value.code == "oversize"


def test_a_fill_keeps_the_sign_of_zero():
    block = emit(GEMMINI, (4,), (), [Access(0, ((1,),), (-1,))], tensors("3xf32"), constant=-0.0)
    region, = decode(GEMMINI, block)
    assert region.linear.row.tolist() == [1, 2, 3] and np.signbit(region.linear.constant[0])


def test_each_output_may_have_its_own_divisor():
    block = body(f"""func.func @forward(%x: tensor<4x3xi8>) -> tensor<3xi8> {{
      %init = arith.constant dense<0.0> : tensor<3xf32>
      %by = arith.constant dense<[1.0, 3.0, 4.0]> : tensor<3xf32>
      %e = tensor.empty() : tensor<3xi8>
      %sum = linalg.generic {{indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j)>],
          iterator_types = ["reduction", "parallel"]}} ins(%x : tensor<4x3xi8>) outs(%init : tensor<3xf32>) {{
        ^bb0(%a: i8, %s: f32):
          %f = arith.sitofp %a : i8 to f32
          %t = arith.addf %s, %f : f32
          linalg.yield %t : f32
      }} -> tensor<3xf32>
      %y = linalg.generic {{indexing_maps = [affine_map<(j) -> (j)>, affine_map<(j) -> (j)>, affine_map<(j) -> (j)>],
          iterator_types = ["parallel"]}} ins(%sum, %by : tensor<3xf32>, tensor<3xf32>) outs(%e : tensor<3xi8>) {{
        ^bb0(%v: f32, %d: f32, %u: i8):
          %q = arith.divf %v, %d : f32
          {NARROW}
          linalg.yield %r : i8
      }} -> tensor<3xi8>
      func.return %y : tensor<3xi8>
    }}""")
    region, = decode(GEMMINI, block)
    assert region.exit == "scaled" and region.scale.tolist() == [np.float32(1 / d) for d in (1, 3, 4)]
    inputs = [np.array([[127, 1, 1]] * 2 + [[127, 1, 1], [127, -128, 3]], np.int8)]
    assert value(region, inputs) == evaluated(block, inputs)[0].tolist() == [127, -42, 2]


def captured(function, *inputs):
    """The body an ordinary PyTorch call imports as, and its eager result."""
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert

    class Call(torch.nn.Module):
        def forward(self, *args):
            return function(*args)

    inputs = tuple(torch.from_numpy(x) for x in inputs)
    converted = convert(Call(), inputs)
    assert not converted.opaque_calls
    return ir.entry_function(converted.module).body.block, Call()(*inputs).numpy()


def narrowed(x):
    torch = pytest.importorskip("torch")

    return (x.round() if x.is_floating_point() else x).clamp(-128, 127).to(torch.int8)


CAPTURES = {
    "sum": (lambda x: x.sum(1, dtype=x.int().dtype), ["6x8xi8"], ("accumulate", "raw")),
    "prefix_sum": (lambda x: x.cumsum(0, dtype=x.int().dtype), ["6x8xi8"], ("accumulate", "raw")),
    "sum_to_i64": (lambda x: x.sum(1), ["6x8xi8"], ("accumulate", "raw")),
    "prefix_sum_to_i64": (lambda x: x.cumsum(0), ["6x8xi8"], ("accumulate", "raw")),
    "sum_of_no_values": (lambda x: x[:, :0].sum(1), ["6x8xi8"], ("transfer", "copy")),
    "concat_with_an_empty_part": (lambda x: __import__("torch").cat((x[:0], x)), ["6x8xi8"], ("transfer", "copy")),
    "permute": (lambda x: x.permute(1, 0), ["6x8xf32"], ("transfer", "copy")),
    "repeat": (lambda x: x.repeat(2, 3), ["6x8xi8"], ("transfer", "copy")),
    "saturating_add": (lambda x, y: narrowed(x.int() + y.int()), ["6x8xi8"] * 2, ("accumulate", "scaled")),
    "difference": (lambda x, y: x.int() - y.int() * 2, ["6x8xi8"] * 2, ("weighted", "raw")),
    "wrapping_i32_add": (lambda x, y: x + y, ["6x8xi32"] * 2, ("accumulate", "raw")),
    "relu": (lambda x: x.relu(), ["6x8xi8"], ("accumulate", "scaled")),
    "i32_relu": (lambda x: x.relu(), ["6x8xi32"], ("weighted_wide", "rectified")),
    "i32_negate": (lambda x: -x, ["6x8xi32"], ("weighted_wide", "raw")),
    "i32_difference": (lambda x, y: x - y * 2, ["6x8xi32"] * 2, ("weighted_wide", "raw")),
    "i32_times_a_number": (lambda x: x * 3, ["6x8xi32"], ("weighted_wide", "raw")),
    "i32_copied_to_i8": (lambda x: x.char(), ["6x8xi32"], ("weighted_wide", "wrapped")),
    "i32_prefix_sum_in_i8": (lambda x: x.cumsum(0, dtype=x.char().dtype), ["6x8xi32"], ("weighted_wide", "wrapped")),
    "mean_of_an_odd_count": (lambda x: narrowed(x.float().mean(0)), ["7x8xi8"], ("accumulate", "scaled")),
    "mean_of_an_even_count": (lambda x: narrowed(x.float().mean(0)), ["6x8xi8"], ("accumulate", "scaled")),
    "mean_past_the_enumerated_sums": (lambda x: narrowed(x.float().mean()), ["128x128xi8"], ("accumulate", "scaled")),
    "mean_kept_as_a_one_element_tensor": (
        lambda x: narrowed(x.float().mean((0, 1), keepdim=True)), ["6x8xi8"], ("accumulate", "scaled")),
    "division": (lambda x: narrowed(x.float() / 3), ["6x8xi8"], ("accumulate", "scaled")),
    "sum_of_quarters": (lambda x: narrowed((x.float() / 4).sum(0)), ["6x8xi8"], ("accumulate", "scaled")),
    "requantized_i32": (lambda x: narrowed(x.float() * 5e-8), ["6x8xi32"], ("accumulate", "scaled")),
    "requantized_i32_with_integer_clamp": (
        lambda x: (x.float() * 5e-8).round().int().clamp(-128, 127).char(), ["6x8xi32"], ("accumulate", "scaled")),
}


@pytest.mark.parametrize("name", CAPTURES)
def test_an_imported_call_decodes_to_what_pytorch_computes(name):
    function, texts, admitted = CAPTURES[name]
    types = tensors(*texts)
    inputs = draws(types)
    block, eager = captured(function, *inputs)
    _check_tensor_body(block, allow_scalar_loops=True)
    region, = decode(GEMMINI, block)
    assert (matches(GEMMINI, [region], types)[0], region.exit) == admitted
    assert value(region, inputs) == eager.ravel().tolist()


def every_pair_or_many_rows(terms):
    if terms == 2:
        return np.array(list(itertools.product(range(-128, 128), repeat=2)), np.int8)
    drawn = np.random.default_rng(terms).integers(-128, 128, (1 << 16, terms))
    drawn[:1 << 10] = np.random.default_rng(0).choice((-128, -127, -1, 0, 1, 126, 127), (1 << 10, terms))
    drawn[:2] = [[-128], [127]]
    return drawn.astype(np.int8)


def spread(window, stride=(1, 1), padding=(0, 0), counted=True, divisor=None, gain=1.0):
    """The gradient of an average pool, which adds each input over its window after dividing it, then a rescale."""
    def compute(x):
        torch = pytest.importorskip("torch")

        size = [(n - 1) * s + w - 2 * p for n, s, w, p in zip(x.shape[2:], stride, window, padding)]
        return narrowed(gain * torch.ops.aten.avg_pool2d_backward.default(
            x.float(), torch.zeros(*x.shape[:2], *size), window, stride, padding, False, counted, divisor))
    return compute


def differences(function, shape):
    """The decoded region of one row of inputs, and in how many of many rows PyTorch disagrees with it."""
    torch = pytest.importorskip("torch")

    x = every_pair_or_many_rows(prod(shape))
    region, = decode(GEMMINI, captured(function, x[:1].reshape(1, *shape))[0])
    eager = function(torch.from_numpy(x.reshape(-1, *shape))).numpy().reshape(len(x), -1)
    totals = np.zeros((len(x), region.linear.rows), np.int64) + region.linear.constant
    for row, _, column, weight in terms(region):
        totals[:, row] += weight * x[:, column].astype(np.int64)
    wrong = 0
    for row in range(region.linear.rows):
        sums, at = np.unique(totals[:, row], return_inverse=True)
        read = [readout.evaluate(GEMMINI, region.exit, int(v), scale=float(region.scale[row])) for v in sums]
        wrong += int((np.array(read)[at] != eager[:, row]).sum())
    return region, wrong, eager


@pytest.mark.parametrize("count", [2, 3, 4, 9])
@pytest.mark.parametrize("divisor", [3, 5, 7, 9, 41])
def test_a_sum_of_rounded_quotients_equals_the_rounded_sum(divisor, count):
    region, wrong, _ = differences(spread((count, 1), divisor=divisor), (1, count, 1))
    assert not wrong and np.bincount(region.linear.row).max() == count
    assert region.exit == "scaled" and set(region.scale.tolist()) == {float(np.float32(1 / divisor))}


SUMS = {
    "divisor_of_the_window": (spread((3, 1)), (1, 2, 1), {1 / 3}),
    "saturated_at_both_ends": (spread((3, 1), gain=2.0), (1, 3, 1), {2 / 3}),
    "padding_not_counted": (spread((4, 1), (4, 1), (1, 0), counted=False), (1, 3, 1), {1 / 3, 1 / 4}),
    "difference": (lambda x: narrowed(x[:, 0].float() / 7 - x[:, 1].float() / 7), (2,), {1 / 7}),
    "binary64": (lambda x: narrowed((x.double() / 7).sum(1)), (5,), {1 / 7}),
}


@pytest.mark.parametrize("name", SUMS)
def test_other_sums_of_rounded_terms_equal_the_rounded_sum(name):
    function, shape, scales = SUMS[name]
    region, wrong, eager = differences(function, shape)
    assert not wrong and set(region.scale.tolist()) == {float(np.float32(s)) for s in scales}
    assert name != "saturated_at_both_ends" or {-128, 127} <= set(eager.ravel().tolist())


UNDECIDED = {
    "tie": ("rounding_decides", spread((3, 2)), (2, 1), 6),
    "rescale_that_makes_a_tie": ("rounding_decides", spread((3, 1), gain=1.5), (2, 1), 2),
    "rescale_that_comes_near_a_tie": ("rounding_decides", spread((2, 1), divisor=5, gain=0.7), (2, 1), 1 / 0.14),
    "different_divisors_in_one_sum": ("unequal_scales", spread((3, 1), padding=(1, 0), counted=False), (3, 1), None),
}


@pytest.mark.parametrize("name", UNDECIDED)
def test_a_sum_whose_result_rounding_could_change_is_refused(name):
    torch = pytest.importorskip("torch")

    code, function, shape, divisor = UNDECIDED[name]
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, captured(function, np.ones((1, 1, *shape), np.int8))[0])
    assert refusal.value.code == code
    if divisor:  # PyTorch really departs from the rounded quotient of the sum on some pair.
        x = every_pair_or_many_rows(2)
        eager = function(torch.from_numpy(x.reshape(-1, 1, *shape))).numpy()[:, 0, 1, 0]
        assert (np.clip(np.rint(np.float32(x.sum(1, dtype=np.int64)) * np.float32(1 / divisor)), -128, 127) != eager).any()


def loop(inputs, output, steps):
    """A program with one loop over four elements. ``steps`` yields ``%y`` from the inputs ``%x0``, ``%x1`` and so on."""
    names = [f"%a{i}: tensor<4x{t}>" for i, t in enumerate(inputs)]
    maps = ", ".join(["affine_map<(d0) -> (d0)>"] * (len(inputs) + 1))
    return f"""func.func @forward({", ".join(names)}) -> tensor<4x{output}> {{
  %e = tensor.empty() : tensor<4x{output}>
  %r = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel"]}}
      ins({", ".join(f"%a{i}" for i in range(len(inputs)))} : {", ".join(f"tensor<4x{t}>" for t in inputs)})
      outs(%e : tensor<4x{output}>) {{
  ^bb0({", ".join(f"%x{i}: {t}" for i, t in enumerate(inputs))}, %o: {output}):
{steps}
    linalg.yield %y : {output} }} -> tensor<4x{output}>
  func.return %r : tensor<4x{output}> }}"""


def masked_product(step):
    """A matrix product with a boolean factor, and ``step`` on each sum ``%x0``."""
    after = loop(["i32"], "i32", f"    %c = arith.constant 0 : i32\n    %y = arith.{step} %x0, %c : i32")
    return """func.func @forward(%m: tensor<1x4xi1>, %b: tensor<4x4xi8>) -> tensor<4xi32> {
  %z = arith.constant 0 : i32
  %i = tensor.splat %z : tensor<1x4xi32>
  %s = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>,
      affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%m, %b : tensor<1x4xi1>, tensor<4x4xi8>) outs(%i : tensor<1x4xi32>) {
  ^bb0(%p: i1, %q: i8, %o: i32):
    %u = arith.extui %p : i1 to i32
    %v = arith.extsi %q : i8 to i32
    %w = arith.muli %u, %v : i32
    %t = arith.addi %o, %w : i32
    linalg.yield %t : i32 } -> tensor<1x4xi32>
  %a0 = tensor.collapse_shape %s [[0, 1]] : tensor<1x4xi32> into tensor<4xi32>
""" + after.split("\n", 1)[1]


LOW = -2**31
BELOW = {  # Every program needs a value that the accumulator cannot hold, or a step that no exit has.
    "scaled": (["i32"], "i8", """    %c = arith.constant 1 : i64
    %k = arith.constant 1.0e-06 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %p = arith.extsi %x0 : i32 to i64
    %s = arith.subi %p, %c : i64
    %f = arith.sitofp %s : i64 to f32
    %m = arith.mulf %f, %k : f32
    %n = math.roundeven %m : f32
    %h = arith.maximumf %n, %lo : f32
    %d = arith.minimumf %h, %hi : f32
    %y = arith.fptosi %d : f32 to i8"""),
    "rectified": (["i8"], "i32", f"""    %c = arith.constant {LOW} : i64
    %z = arith.constant 0 : i64
    %p = arith.extsi %x0 : i8 to i64
    %s = arith.addi %p, %c : i64
    %m = arith.maxsi %s, %z : i64
    %y = arith.trunci %m : i64 to i32"""),
    "equality": (["i8", "i8"], "i8", """    %w = arith.constant 16384 : i32
    %c = arith.constant -8388608 : i32
    %h = arith.constant 100.0 : f32
    %p = arith.extsi %x0 : i8 to i32
    %q = arith.extsi %x1 : i8 to i32
    %v = arith.muli %p, %w : i32
    %s = arith.addi %v, %q : i32
    %t = arith.addi %s, %c : i32
    %b = arith.cmpi eq, %t, %c : i32
    %f = arith.sitofp %b : i1 to f32
    %m = arith.mulf %f, %h : f32
    %y = arith.fptosi %m : f32 to i8"""),
}


@pytest.mark.parametrize("name", BELOW)
def test_a_result_that_the_accumulator_cannot_give_is_refused(name):
    inputs, output, steps = BELOW[name]
    with pytest.raises(RegionRefused):
        decode(GEMMINI, body(loop(inputs, output, steps)))


@pytest.mark.parametrize("step,exits", [("addi", ["raw"]), ("maxsi", ["rectified"]), ("minsi", None)])
def test_a_step_after_a_product_with_a_boolean_factor_is_not_lost(step, exits):
    block = body(masked_product(step))
    if exits is None:
        with pytest.raises(RegionRefused):
            decode(GEMMINI, block)
        return
    regions = decode(GEMMINI, block)
    assert [region.exit for region in regions] == exits
    inputs = [np.array([[True, False, True, True]]), np.array([[63, -1, 92, 33]] * 4, np.int8) - 40]
    assert value(regions[0], inputs) == evaluated(block, inputs)[0].ravel().tolist()


def test_the_size_of_a_tensor_is_not_one_of_its_elements():
    text = """func.func @forward(%x: tensor<2x1x1xi8>) -> tensor<2x1x1xi32> {
      %z = arith.constant 0 : index
      %d = tensor.dim %x, %z : tensor<2x1x1xi8>
      %n = arith.index_cast %d : index to i32
      %e = tensor.empty() : tensor<2x1x1xi32>
      %y = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
          iterator_types = ["parallel", "parallel", "parallel"]} ins(%x : tensor<2x1x1xi8>) outs(%e : tensor<2x1x1xi32>) {
        ^bb0(%a: i8, %o: i32):
          %p = arith.extsi %a : i8 to i32
          %r = arith.addi %p, %n : i32
          linalg.yield %r : i32 } -> tensor<2x1x1xi32>
      func.return %y : tensor<2x1x1xi32> }"""
    with pytest.raises(RegionRefused) as refusal:
        decode(GEMMINI, body(text))
    assert refusal.value.code == "unsupported_operation"


LOST = {  # The inputs drop out of both sums before the last steps.
    "fraction": ("i8", """    %t = arith.constant true
    %h = arith.constant 0.5 : f32
    %f = arith.sitofp %x0 : i8 to f32
    %s = arith.select %t, %h, %f : f32
    %n = math.roundeven %s : f32
    %y = arith.fptosi %n : f32 to i8"""),
    "wrapped": ("i32", """    %c = arith.constant 300 : i32
    %p = arith.extsi %x0 : i8 to i32
    %d = arith.subi %p, %p : i32
    %s = arith.addi %d, %c : i32
    %n = arith.trunci %s : i32 to i8
    %y = arith.extsi %n : i8 to i32"""),
}


@pytest.mark.parametrize("name", LOST)
def test_a_sum_without_inputs_keeps_its_value(name):
    output, steps = LOST[name]
    block = body(loop(["i8"], output, steps))
    region, = decode(GEMMINI, block)
    inputs = [np.array([8, -90, 89, 0], np.int8)]
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()
