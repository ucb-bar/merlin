"""The layers of an int8 network become products, chains and pooling that an int8 array with an accumulator does whole, or products and
convolutions that a device scales to int8 by itself."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.normalize.factors import narrow_integer_products
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.verification.reference import evaluate

GEMMINI, NVDLA = (load_design(Path(__file__).resolve().parents[3] / "examples/designs" / name / "spec") for name in ("gemmini", "nvdla"))
ALL = "affine_map<(n, c, h, w) -> (n, c, h, w)>"
ROUND = """%t0 = arith.sitofp %x0 : i32 to f32 %t1 = arith.constant 0.0078125 : f32 %t2 = arith.mulf %t0, %t1 : f32
        %t3 = math.roundeven %t2 : f32 %t4 = arith.constant -128.0 : f32 %t5 = arith.constant 127.0 : f32
        %t6 = arith.maximumf %t3, %t4 : f32 %t7 = arith.minimumf %t6, %t5 : f32 %r = arith.fptosi %t7 : f32 to i8"""


def loop(result, inputs, output, maps, kinds, compute):
    """One loop nest. An input is a name and a type."""
    def element(kind):
        return kind.removesuffix(">").rpartition("x")[2]

    numbers = ", ".join(f"%x{i}: {element(kind)}" for i, (_, kind) in enumerate(inputs))
    zero = "0.0" if "f" in element(output) else 0
    start = -128 if "maxsi %y" in compute else "0xFF800000" if "maximumf %y" in compute else zero
    return f"""{result}_e = tensor.empty() : {output}
      %{result[1:]}_0 = arith.constant {start} : {element(output)}
      {result}_start = linalg.fill ins(%{result[1:]}_0 : {element(output)}) outs({result}_e : {output}) -> {output}
      {result} = linalg.generic {{indexing_maps = [{", ".join(maps)}], iterator_types = [{", ".join(f'"{kind}"' for kind in kinds)}]}}
        ins({", ".join(name for name, _ in inputs)} : {", ".join(kind for _, kind in inputs)}) outs({result}_start : {output}) {{
      ^bb0({numbers}, %y: {element(output)}):
        {compute}
        linalg.yield %r : {element(output)}
      }} -> {output}"""


def convolution(result, image, weight, output, maps, more):
    """Both factors are widened first, as PyTorch does."""
    wide = [loop(f"{result}{name[1:]}", [(name, kind)], kind.replace("xi8", "xi32"), [ALL] * 2, ["parallel"] * 4,
                 "%r = arith.extsi %x0 : i8 to i32") for name, kind in (image, weight)]
    return "\n".join((*wide, loop(
        result, [(f"{result}{name[1:]}", kind.replace("xi8", "xi32")) for name, kind in (image, weight)], output, maps,
        ["parallel"] * 4 + ["reduction"] * more, "%t0 = arith.muli %x0, %x1 : i32 %r = arith.addi %y, %t0 : i32")))


def scaled(before, shape, bias=None):
    """The loops after a product: a bias, relu, a scale and the rounding to int8. Images have their channels as the second axis."""
    wide, rank = f"tensor<{shape}xi32>", shape.count("x") + 1
    kinds, axes = ["parallel"] * rank, ", ".join(f"d{axis}" for axis in range(rank))
    whole, own = f"affine_map<({axes}) -> ({axes})>", f"affine_map<({axes}) -> (d1)>"
    steps = [loop("%s", [(before, wide), bias], wide, [whole, own, whole], kinds, "%r = arith.addi %x0, %x1 : i32")] if bias else []
    return "\n".join((
        *steps, loop("%l", [("%s" if bias else before, wide)], wide, [whole] * 2, kinds,
                     "%t0 = arith.constant 0 : i32 %t1 = arith.cmpi sgt, %x0, %t0 : i32 %r = arith.select %t1, %x0, %t0 : i32"),
        loop("%q", [("%l", wide)], f"tensor<{shape}xi8>", [whole] * 2, kinds, ROUND)))


def placed(source, design=GEMMINI):
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    module = ir.parse(ir.print_generic(prepared.module))
    found = narrow_integer_products(module)
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)), [design],
                             {"schema": "merlin.plan", "placement": {"operations": True}})
    return prepared.module, found, ir.parse(lowered.text)


def scales_itself(source, *shapes, bias=None, design=NVDLA):
    """The steps that NVDLA does for a program, which gives the same numbers with the rounding that the program has."""
    source, _, module = placed(source, design)
    rng = np.random.default_rng(1)
    arguments = [rng.integers(-128, 128, shape, np.int8) for shape in shapes]
    arguments += [] if bias is None else [rng.integers(-90000, 90000, bias, np.int32)]
    written, _ = outlined.as_written(module) or (module, 0)
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(written, arguments)[0])
    return [call.step() for call in outlined.dispatches(module)], module


def test_a_convolution_with_its_bias_limit_and_scale_is_one_product_and_pooling_one_operation():
    image, weight, wide, narrow = "tensor<1x3x9x9xi8>", "tensor<4x3x3x3xi8>", "tensor<1x4x4x4xi32>", "tensor<1x4x4x4xi8>"
    source, products, module = placed(f"""func.func @forward(%x: {image}, %w: {weight}, %b: tensor<4xi32>) -> tensor<1x4x2x2xi8> {{
      {convolution("%c", ("%x", image), ("%w", weight), wide, [
          "affine_map<(n, f, h, w, c, y, x) -> (n, c, h * 2 + y, w * 2 + x)>",
          "affine_map<(n, f, h, w, c, y, x) -> (f, c, y, x)>", "affine_map<(n, f, h, w, c, y, x) -> (n, f, h, w)>"], 3)}
      {loop("%s", [("%c", wide), ("%b", "tensor<4xi32>")], wide, [ALL, "affine_map<(n, c, h, w) -> (c)>", ALL], ["parallel"] * 4,
            "%r = arith.addi %x0, %x1 : i32")}
      {loop("%l", [("%s", wide)], wide, [ALL] * 2, ["parallel"] * 4, "%t0 = arith.constant 0 : i32 %r = arith.maxsi %x0, %t0 : i32")}
      {loop("%q", [("%l", wide)], narrow, [ALL] * 2, ["parallel"] * 4, ROUND)}
      %window = tensor.empty() : tensor<2x2xi8>
      {loop("%m", [("%q", narrow), ("%window", "tensor<2x2xi8>")], "tensor<1x4x2x2xi8>", [
          "affine_map<(n, c, h, w, y, x) -> (n, c, h * 2 + y, w * 2 + x)>", "affine_map<(n, c, h, w, y, x) -> (y, x)>",
          "affine_map<(n, c, h, w, y, x) -> (n, c, h, w)>"], ["parallel"] * 4 + ["reduction"] * 2, "%r = arith.maxsi %y, %x0 : i8")}
      return %m : tensor<1x4x2x2xi8> }}""")
    product, pool = outlined.dispatches(module)
    assert products == 1 and (pool.step().window, pool.step().strides) == ((2, 2), (2, 2))
    assert [(row.scale, row.relu, row.bias) for row in product.projections()] == [(0.0078125, True, 2)]
    rng = np.random.default_rng(1)
    arguments = [rng.integers(-128, 128, shape, np.int8) for shape in ((1, 3, 9, 9), (4, 3, 3, 3))]
    arguments.append(rng.integers(-5000, 5000, 4, np.int32))
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(module, arguments)[0])


def test_a_depthwise_convolution_is_a_batch_of_products_and_a_residual_sum_is_scaled_at_once():
    image, wide, narrow = "tensor<1x4x6x6xi8>", "tensor<1x4x4x4xi32>", "tensor<1x4x4x4xi8>"
    source, products, module = placed(f"""func.func @forward(%x: {image}, %w: tensor<4x1x3x3xi8>, %b: {narrow}) -> {narrow} {{
      {convolution("%c", ("%x", image), ("%w", "tensor<4x1x3x3xi8>"), wide, [
          "affine_map<(n, c, h, w, y, x) -> (n, c, h + y, w + x)>", "affine_map<(n, c, h, w, y, x) -> (c, 0, y, x)>",
          "affine_map<(n, c, h, w, y, x) -> (n, c, h, w)>"], 2)}
      {loop("%d", [("%c", wide)], narrow, [ALL] * 2, ["parallel"] * 4, ROUND)}
      {loop("%s", [("%d", narrow), ("%b", narrow)], wide, [ALL] * 3, ["parallel"] * 4,
            "%t0 = arith.extsi %x0 : i8 to i32 %t1 = arith.extsi %x1 : i8 to i32 %r = arith.addi %t0, %t1 : i32")}
      {loop("%q", [("%s", wide)], narrow, [ALL] * 2, ["parallel"] * 4, ROUND)}
      return %q : {narrow} }}""")
    product, residual = outlined.dispatches(module)
    assert products == 1 and product.call.operands[0].type.get_shape() == (4, 16, 9)
    assert [row.scale for row in product.projections()] == [0.0078125]
    assert (residual.step().computation, residual.step().elements) == (("add", "mul", "quantize"), ("i8", "i8"))
    rng = np.random.default_rng(1)
    arguments = [rng.integers(-128, 128, shape, np.int8) for shape in ((1, 4, 6, 6), (4, 1, 3, 3), (1, 4, 4, 4))]
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(module, arguments)[0])


@pytest.mark.parametrize("number, operands", [(-77, [("whole", -77.0, 0.0078125)]), ((1 << 24) + 1, [("whole", 0.0078125)])])
def test_a_number_joins_a_sum_if_fp32_holds_it(number, operands):
    wide, maps = "tensor<4x6xi32>", ["affine_map<(r, c) -> (r, c)>"] * 2
    source, _, module = placed(f"""func.func @forward(%x: {wide}) -> tensor<4x6xi8> {{
      {loop("%s", [("%x", wide)], wide, maps, ["parallel"] * 2, f"%t0 = arith.constant {number} : i32 %r = arith.addi %x0, %t0 : i32")}
      {loop("%q", [("%s", wide)], "tensor<4x6xi8>", maps, ["parallel"] * 2, ROUND)}
      return %q : tensor<4x6xi8> }}""")
    assert [tuple(one.step().record()["operands"]) for one in outlined.dispatches(module)] == operands
    given = [np.random.default_rng(1).integers(-20000, 20000, (4, 6), np.int32) - (number if number > 77 else 0)]
    assert np.array_equal(evaluate(source, given)[0], evaluate(module, given)[0])


@pytest.mark.parametrize("lowest, expected", [(0, [("add", "max", "mul", "quantize")]), (5, [("add",), ("mul", "quantize")])])
def test_a_sum_takes_the_limit_of_relu_and_no_other(lowest, expected):
    narrow, wide, maps = "tensor<4x6xi8>", "tensor<4x6xi32>", ["affine_map<(r, c) -> (r, c)>"] * 3
    source, _, module = placed(f"""func.func @forward(%x: {narrow}, %z: {narrow}) -> {narrow} {{
      {loop("%s", [("%x", narrow), ("%z", narrow)], wide, maps, ["parallel"] * 2,
            "%t0 = arith.extsi %x0 : i8 to i32 %t1 = arith.extsi %x1 : i8 to i32 %r = arith.addi %t0, %t1 : i32")}
      {loop("%l", [("%s", wide)], wide, maps[:2], ["parallel"] * 2,
            f"%t0 = arith.constant {lowest} : i32 %t1 = arith.cmpi sgt, %x0, %t0 : i32 %r = arith.select %t1, %x0, %t0 : i32")}
      {loop("%q", [("%l", wide)], narrow, maps[:2], ["parallel"] * 2, ROUND.replace("0.0078125", "0.5"))}
      return %q : {narrow} }}""")
    assert [one.step().computation for one in outlined.dispatches(module)] == expected
    given = [np.random.default_rng(seed).integers(-128, 128, (4, 6), np.int8) for seed in (1, 2)]
    assert np.array_equal(evaluate(source, given)[0], evaluate(module, given)[0])


@pytest.mark.parametrize("groups", [1, 2])
def test_a_convolution_with_its_padding_bias_relu_and_scale_is_one_operation_for_each_group(groups):
    weight, wide = f"tensor<6x{4 // groups}x3x2xi8>", "tensor<2x6x4x3xi32>"
    maps = ["affine_map<(n, f, h, w, c, y, x) -> (n, c, h * 2 + y, w * 2 + x * 3)>",
            "affine_map<(n, f, h, w, c, y, x) -> (f, c, y, x)>", "affine_map<(n, f, h, w, c, y, x) -> (n, f, h, w)>"]
    source = convolution("%c", ("%p", "tensor<2x4x10x9xi8>"), ("%w", weight), wide, maps, 3)
    if groups > 1:
        parts = "tensor<2x2x3x4x3xi32>"
        source = f"""%o = tensor.expand_shape %w [[0, 1], [2], [3], [4]] output_shape [2, 3, 2, 3, 2] : {weight} into tensor<2x3x2x3x2xi8>
      {loop("%g", [("%p", "tensor<2x4x10x9xi8>"), ("%o", "tensor<2x3x2x3x2xi8>")], parts, [
          "affine_map<(n, g, f, h, w, c, y, x) -> (n, g * 2 + c, h * 2 + y, w * 2 + x * 3)>",
          "affine_map<(n, g, f, h, w, c, y, x) -> (g, f, c, y, x)>", "affine_map<(n, g, f, h, w, c, y, x) -> (n, g, f, h, w)>"],
            ["parallel"] * 5 + ["reduction"] * 3, "%t0 = arith.extsi %x0 : i8 to i32 %t1 = arith.extsi %x1 : i8 to i32 "
            "%t2 = arith.muli %t0, %t1 : i32 %r = arith.addi %y, %t2 : i32")}
      %c = tensor.collapse_shape %g [[0], [1, 2], [3], [4]] : {parts} into {wide}"""
    steps, _ = scales_itself(f"""func.func @forward(%x: tensor<2x4x7x6xi8>, %w: {weight}, %b: tensor<6xi32>) -> tensor<2x6x4x3xi8> {{
      %zero = arith.constant 0 : i8 %empty = tensor.empty() : tensor<2x4x10x9xi8>
      %around = linalg.fill ins(%zero : i8) outs(%empty : tensor<2x4x10x9xi8>) -> tensor<2x4x10x9xi8>
      %p = tensor.insert_slice %x into %around[0, 0, 1, 0] [2, 4, 7, 6] [1, 1, 1, 1] : tensor<2x4x7x6xi8> into tensor<2x4x10x9xi8>
      {source}
      {scaled("%c", "2x6x4x3", ("%b", "tensor<6xi32>"))}
      return %q : tensor<2x6x4x3xi8> }}""", (2, 4, 7, 6), (6, 4 // groups, 3, 2), bias=6)
    assert [(step.operation, step.first, step.second, step.strides, step.dilations, step.pads) for step in steps] == [
        ("convolution_bias_relu", (2, 7, 6, 4 // groups), (3, 2, 4 // groups, 6 // groups), (2, 2), (1, 3), (1, 0, 2, 3))] * groups


PRODUCT = loop("%c", [("%x", "tensor<5x7xi8>"), ("%w", "tensor<6x7xi8>")], "tensor<5x6xi32>", [
    "affine_map<(m, n, k) -> (m, k)>", "affine_map<(m, n, k) -> (n, k)>", "affine_map<(m, n, k) -> (m, n)>"],
    ["parallel"] * 2 + ["reduction"], "%t0 = arith.extsi %x0 : i8 to i32 %t1 = arith.extsi %x1 : i8 to i32 "
    "%t2 = arith.muli %t0, %t1 : i32 %r = arith.addi %y, %t2 : i32")


def test_a_product_with_its_bias_relu_and_scale_is_one_operation_that_keeps_the_mark_of_the_conversion():
    steps = scaled("%c", "5x6", ("%b", "tensor<6xi32>")).replace(
        "outs(%q_start : tensor<5x6xi8>)", "outs(%q_start : tensor<5x6xi8>) attrs = {prov.int8_conversion = 0 : i64}")
    (step,), module = scales_itself(f"""func.func @forward(%x: tensor<5x7xi8>, %w: tensor<6x7xi8>, %b: tensor<6xi32>) -> tensor<5x6xi8> {{
      {PRODUCT}
      {steps}
      return %q : tensor<5x6xi8> }}""", (5, 7), (6, 7), bias=6)
    assert (step.operation, step.first, step.second, step.bias) == ("matmul_bias_relu", (5, 7), (7, 6), "i32")
    assert [str(op.results[0].type) for op in module.walk() if "prov.int8_conversion" in op.attributes] == ["tensor<5x6xi8>"]


EXACT = replace(NVDLA, numerics=NVDLA.numerics | {"conversions": {}})


@pytest.mark.parametrize("design, factor, steps", [(NVDLA, 0.3, [[("mul", 0.0078125), ("div", 0.3)]]), (EXACT, 0.5, None)])
def test_one_scale_does_what_several_factors_of_a_program_do(design, factor, steps):
    whole = ["affine_map<(r, c) -> (r, c)>"] * 2
    factors = ROUND.replace("%t2 = arith.mulf %t0, %t1 : f32", f"""%n0 = arith.mulf %t0, %t1 : f32 %n1 = arith.constant {factor} : f32
        %t2 = arith.divf %n0, %n1 : f32""")
    (step,), _ = scales_itself(f"""func.func @forward(%x: tensor<5x7xi8>, %w: tensor<6x7xi8>) -> tensor<5x6xi8> {{
      {PRODUCT}
      {loop("%q", [("%c", "tensor<5x6xi32>")], "tensor<5x6xi8>", whole, ["parallel"] * 2, factors)}
      return %q : tensor<5x6xi8> }}""", (5, 7), (6, 7), design=design)
    assert step.operation == "matmul" and step.scale == pytest.approx(0.0078125 / factor, 2**-14)
    assert (step.program and [[(name, round(number, 7)) for name, number in row] for row in step.program.steps]) == steps


def scaled_by(scales, axis, size, before="%c", given=""):
    """The loop that scales each column (c) or each row (r) of a 5 x 6 product by its own number and rounds to int8."""
    whole = "affine_map<(r, c) -> (r, c)>"
    return given + loop("%q", [(before, "tensor<5x6xi32>"), (scales, f"tensor<{size}xf32>")], "tensor<5x6xi8>", [
        whole, f"affine_map<(r, c) -> ({axis})>", whole], ["parallel"] * 2,
        ROUND.replace("%t1 = arith.constant 0.0078125 : f32", "").replace("%t0, %t1", "%t0, %x1"))


@pytest.mark.parametrize("axis, size, bias, first, second", [("c", 6, False, (5, 7), (7, 6)), ("r", 5, True, (6, 7), (7, 5))])
def test_a_product_takes_a_scale_for_each_column_or_row_and_its_bias_or_zeros(axis, size, bias, first, second):
    whole, wide = "affine_map<(r, c) -> (r, c)>", "tensor<5x6xi32>"
    added = loop("%s", [("%c", wide), ("%b", f"tensor<{size}xi32>")], wide, [whole, f"affine_map<(r, c) -> ({axis})>", whole],
                 ["parallel"] * 2, """%a = arith.addi %x0, %x1 : i32 %zero_point = arith.constant 0 : i32
                 %r = arith.subi %a, %zero_point : i32""") + "\n" if bias else ""
    scaled = scaled_by("%v", axis, size, "%s" if bias else "%c", added)
    if bias:
        scaled = scaled.replace("%t3 = math.roundeven %t2", """%k = arith.constant 1.0 : f32 %u = arith.mulf %t2, %k : f32
        %t3 = math.roundeven %u""")
    takes = f"%x: tensor<5x7xi8>, %w: tensor<6x7xi8>, %v: tensor<{size}xf32>" + (f", %b: tensor<{size}xi32>" if bias else "")
    source, _, module = placed(f"""func.func @forward({takes}) -> tensor<5x6xi8> {{
      {PRODUCT}
      {scaled}
      return %q : tensor<5x6xi8> }}""", NVDLA)
    step, = (call.step() for call in outlined.dispatches(module))
    assert (step.operation, step.first, step.second, step.scale, step.bias) == ("matmul_per_channel", first, second, None, "i32")
    rng = np.random.default_rng(1)
    arguments = [*(rng.integers(-128, 128, shape, np.int8) for shape in ((5, 7), (6, 7))), rng.uniform(0, 0.01, size).astype(np.float32)]
    arguments += [rng.integers(-9000, 9000, size, np.int32)] * bias
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(outlined.as_written(module)[0], arguments)[0])


def test_constant_scales_beyond_the_design_stay_on_the_host_and_the_report_says_why():
    source = f"""func.func @forward(%x: tensor<5x7xi8>, %w: tensor<6x7xi8>) -> tensor<5x6xi8> {{
      %v = arith.constant dense<[0.1, 0.2, 0.3, 0.1, 0.1, 0.1]> : tensor<6xf32>
      {PRODUCT}
      {scaled_by("%v", "c", 6)}
      return %q : tensor<5x6xi8> }}"""
    module = ir.parse(source)
    narrow_integer_products(module)
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)), [NVDLA],
                             {"schema": "merlin.plan", "placement": {"operations": True}})
    assert not outlined.dispatches(ir.parse(lowered.text))
    assert "its scales are from 0.1 to 0.3, and the design has scales from 0 to 0.249992" in lowered.placement["sites"][0]["why"]
