"""Operations that scale integers and round halves away from zero: products, convolutions, pooling and elementwise ones."""

from pathlib import Path

import numpy as np
import pytest
from test_integer_networks import ALL, loop, placed

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.operation import ELEMENT, WHOLE, Step, check
from merlin.compiler.interface.pooling import Pool
from merlin.compiler.interface.scaled import Scaled
from merlin.compiler.pipeline import _run
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa.operations import operations as rows
from merlin.contracts.isa.realize import Device
from merlin.contracts.numerics.arrays import convert, decode
from merlin.oot.grading.operation_programs import program
from merlin.testgen.isa.meaning import meaning
from merlin.testgen.isa.sizes import Description
from merlin.verification.reference import evaluate, parse

DESIGN = load_design(Path(__file__).resolve().parents[3] / "examples/designs/nvdla/spec")
CONVOLUTION = "conv_2d_nhwc_hwcf", "add", "max", "mul", "quantize"


def wanted(name, values, sizes):
    """What the row of the ISA gives, in the format of the result."""
    record, kind = rows(DESIGN.isa)[name], Description(DESIGN).formats["int8"]
    exact = meaning(record, values, sizes)["y"]
    assert np.any(np.abs(exact - np.trunc(exact)) == 0.5)
    return decode(convert(kind, exact, record["operands"]["y"], None, DESIGN.numerics["conversions"]["int8"])["elements"], kind.element)


def run(step, *arguments):
    """The results of a step, whose text has to describe it completely."""
    text = program(DESIGN, [step])
    module = ir.parse(text)
    outlined.verify(module, [DESIGN])
    assert outlined.dispatches(module)[0].step() == step
    return evaluate(parse(text), arguments)[0]


def numbers(*shape, most=9, kind=np.int8):
    return np.random.default_rng(len(shape)).integers(-most, most, shape, kind, endpoint=True)


def test_a_product_with_bias_and_relu_is_scaled_once():
    a, b, bias = numbers(7, 11), numbers(11, 5), numbers(5, most=300, kind=np.int32)
    step = Scaled("matmul_bias_relu", ("matmul", "add", "max", "mul", "quantize"), a.shape, b.shape, 0.5, ("i8", "i8"), "i32", ties="away")
    assert np.array_equal(run(step, a, b, bias), wanted(
        step.operation, {"a": a, "b": b, "bias": bias, "scale": 0.5}, {"m": 7, "k": 11, "n": 5}))


def test_a_convolution_moves_its_kernels_over_a_padded_image():
    image, kernels, bias = numbers(2, 7, 6, 3), numbers(3, 2, 3, 5), numbers(5, most=300, kind=np.int32)
    step = Scaled("convolution_bias_relu", CONVOLUTION, image.shape, kernels.shape, 0.5, ("i8", "i8"), "i32",
                  (2, 1), (1, 3), (1, 0, 2, 3), "away")
    assert step.result == (2, 4, 6, 5)
    sizes = dict(zip(("row", "column", "kernel"), step.result[1:]), channel=3, kernel_row=3, kernel_column=2, stride_rows=2,
                 stride_columns=1, dilation_rows=1, dilation_columns=3, pad_top=0, pad_left=0)
    padded = np.pad(image, ((0, 0), (1, 2), (0, 3), (0, 0)))
    assert np.array_equal(run(step, image, kernels, bias), np.stack([wanted(
        step.operation, {"x": one, "w": kernels, "bias": bias, "scale": 0.5}, sizes) for one in padded]))


@pytest.mark.parametrize("name, kinds, most", [
    ("max_pool", ("pooling_nhwc_max",), 128), ("average_pool", ("pooling_nhwc_mean", "quantize"), 9)])
def test_a_window_reaches_over_the_edge_of_an_image(name, kinds, most):
    image = numbers(1, 5, 6, 3, most=most - 1)
    step = Pool(name, kinds, image.shape, (2, 3), (2, 1), "i8", (1, 2, 0, 1), "away" if len(kinds) > 1 else "even")
    outside = np.pad(image[0].astype(float), ((1, 0), (2, 1), (0, 0)), constant_values=0 if len(kinds) > 1 else -np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(outside, (2, 3), (0, 1))[::2]
    exact = windows.mean((-2, -1)) if len(kinds) > 1 else windows.max((-2, -1))
    assert np.array_equal(run(step, image)[0], np.trunc(exact + np.copysign(0.5, exact)) if len(kinds) > 1 else exact)


@pytest.mark.parametrize("step, compute", [
    (Step("multiply", ("mul", "mul", "quantize"), (WHOLE, ELEMENT, 2.0**-7), 6, 8, ("i8", "i8"), ties="away"), lambda x, b: x * b / 128),
    (Step("scaled_add_relu", ("mul", "add", "max", "mul", "quantize"), (WHOLE, -1.5, ELEMENT, 0.0, 0.25), 6, 8, ("i8", "i8"), ties="away"),
     lambda x, b: np.maximum(b - x * 1.5, 0) / 4),
    (Step("clamp", ("max", "min"), (WHOLE, -5.0, 90.0), 6, 8, ("i8", "i8")), lambda x: np.clip(x, -5, 90))])
def test_elementwise_rows_of_an_image_take_a_matrix(step, compute):
    arguments = [numbers(*(step.sizes[loop] for loop in loops), most=127) for loops in step.arguments]
    exact = compute(*(value.astype(float) for value in arguments))
    assert np.array_equal(run(step, *arguments), np.trunc(exact + np.copysign(0.5, exact)))


@pytest.mark.parametrize("change", [{"scale": 0.3}, {"ties": "even"}, {"strides": (9, 1)}, {"bias": "i16"}])
def test_a_step_that_the_design_cannot_do_is_refused(change):
    step = {"scale": 0.5, "bias": "i32", "strides": (1, 1), "ties": "away"} | change
    with pytest.raises(InterfaceError, match="no operation convolution_bias_relu"):
        check(Scaled("convolution_bias_relu", CONVOLUTION, (1, 20, 20, 8), (3, 3, 8, 8), elements=("i8", "i8"), **step), Device(DESIGN))


IMAGE, WIDE = "tensor<2x4x6x6xi8>", "%a = arith.extsi %x0 : i8 to i32 %b = arith.extsi %x1 : i8 to i32"
TO_FLOAT = "%f = arith.sitofp %s : i32 to f32"


def rounded(step, number, lowest=-128, highest=127):
    """Multiply or divide the FP32 number %f, and round it to int8 as PyTorch does."""
    return f"""%k = arith.constant {number} : f32 %g = arith.{step} %f, %k : f32 %h = math.roundeven %g : f32
        %l0 = arith.constant {lowest}.0 : f32 %l1 = arith.constant {highest}.0 : f32
        %l2 = arith.maximumf %h, %l0 : f32 %l3 = arith.minimumf %l2, %l1 : f32 %r = arith.fptosi %l3 : f32 to i8"""


def two_scales(first, one, combine, other):
    """Two int8 tensors in FP32, each with its scale, and their sum or difference %f."""
    return f"""%a = arith.sitofp %x0 : i8 to f32 %b = arith.sitofp %x1 : i8 to f32 %s0 = arith.constant {one} : f32
        %s1 = arith.constant {other} : f32 %c = arith.{first} %a, %s0 : f32 %d = arith.mulf %b, %s1 : f32 %f = arith.{combine} %c, %d : f32"""


def check_program(source, expected):
    """Place a program on the design. With the rounding of the program it has to give equal numbers, also where PyTorch recorded them,
    and otherwise almost."""
    source, _, module = placed(source, DESIGN)
    steps = [one.step() for one in outlined.dispatches(module)]
    assert [step.operation for step in steps] == expected
    arguments = [np.random.default_rng(seed).integers(-128, 128, kind.get_shape(), np.int8)
                 for seed, kind in enumerate(ir.entry_function(source).function_type.inputs)]
    exact, found = (evaluate(one, arguments)[0].astype(int) for one in (source, module))
    np.testing.assert_equal(_run((outlined.as_written(module) or (module, 0))[0], arguments), _run(source, arguments))
    assert np.max(np.abs(found - exact)) <= DESIGN.numerics["tolerances"]["rounding"]["absolute"]
    return module, steps


@pytest.mark.parametrize("expected, compute", [
    (["add"], f"{WIDE} %s = arith.addi %a, %b : i32 {TO_FLOAT} {rounded('mulf', 0.3)}"),
    (["multiply"], f"""%a = arith.sitofp %x0 : i8 to f32 %b = arith.sitofp %x1 : i8 to f32 %f = arith.mulf %a, %b : f32
        {rounded('divf', 90.0)}"""),
    (["add"], f"""{WIDE} %s = arith.addi %a, %b : i32 %k0 = arith.constant -128 : i32 %k1 = arith.constant 127 : i32
        %l = arith.maxsi %s, %k0 : i32 %h = arith.minsi %l, %k1 : i32 %r = arith.trunci %h : i32 to i8"""),
    (["add"], f"""%a = arith.extsi %x0 : i8 to i32 %b = arith.constant 7 : i32 %s = arith.subi %a, %b : i32
        {TO_FLOAT} {rounded('mulf', 0.3)}"""),
    (["scale", "clamp"], f"%f = arith.sitofp %x0 : i8 to f32 {rounded('mulf', 0.3, 0, 23)}"),
    (["clamp"], """%k0 = arith.constant -30 : i8 %k1 = arith.constant 90 : i8 %c0 = arith.cmpi sgt, %x0, %k1 : i8
        %h = arith.select %c0, %k1, %x0 : i8 %c1 = arith.cmpi slt, %h, %k0 : i8 %r = arith.select %c1, %k0, %h : i8"""),
    (["maximum"], "%c = arith.cmpi slt, %x0, %x1 : i8 %r = arith.select %c, %x1, %x0 : i8"),
    ([], f"%f = arith.sitofp %x0 : i8 to f32 {rounded('mulf', 1e6)}"),
    (["scale"], f"""%a = arith.sitofp %x0 : i8 to f32 %s = arith.constant 0.9 : f32 %f = arith.mulf %a, %s : f32 {rounded('divf', 1.7)}"""),
    (["scaled_add"], f"{two_scales('mulf', 0.43, 'addf', 0.71)} {rounded('mulf', 1.0)}"),
    (["scaled_add_relu"], f"{two_scales('divf', 1.7, 'subf', 0.003)} {rounded('mulf', 1.3, 0)}"),
    ([], f"{two_scales('mulf', 901.7, 'addf', 803.3)} {rounded('mulf', 1.0)}"),
    (["multiply"], f"{two_scales('mulf', 0.43, 'mulf', 0.71)} {rounded('mulf', 1.3)}"),
    (["scaled_add"], f"%n = arith.constant 0.0 : f32 {two_scales('mulf', 0.43, 'addf', 0.71)} {rounded('mulf', 1.3)}".replace(
        "%a = arith.sitofp %x0 : i8", """%o = arith.constant 0 : i64 %p = arith.extsi %x0 : i8 to i64 %q = arith.subi %p, %o : i64
        %a = arith.sitofp %q : i64""").replace("%b = arith.sitofp %x1 : i8 to f32", """%t = arith.sitofp %x1 : i8 to f32
        %b = arith.subf %t, %n : f32""").replace("%h = math.roundeven %g : f32", """%u = math.roundeven %g : f32
        %h = arith.addf %u, %n : f32""")),
    (["scale_relu"], f"""%a = arith.sitofp %x0 : i8 to f32 %s = arith.constant 0.9 : f32 %b = arith.mulf %a, %s : f32
        %o = arith.constant 0.0 : f32 %f = arith.maximumf %b, %o : f32 {rounded('mulf', 1.3)}"""),
], ids=["sum", "product_divided", "saturated_sum", "number_subtracted", "limits_after_scale", "clamp", "maximum", "scale_too_large",
        "two_factors", "two_scales", "two_scales_subtracted", "two_scales_too_large", "product_of_two_scales", "zero_points_of_0",
        "relu_between_scales"])
def test_a_step_on_int8_numbers_is_placed_however_the_program_writes_and_rounds_it(expected, compute):
    check_program(f"""func.func @forward(%x: {IMAGE}, %z: {IMAGE}) -> {IMAGE} {{
      {loop("%r", [("%x", IMAGE), ("%z", IMAGE)], IMAGE, [ALL] * 3, ["parallel"] * 4, compute)}
      return %r : {IMAGE} }}""", expected)


@pytest.mark.parametrize("wide, before, compute, expected, forms", [
    ("i32", "%r = arith.extsi %x0 : i8 to i32",
     f"%a = arith.extsi %x1 : i8 to i32 %s = arith.addi %x0, %a : i32 {TO_FLOAT} {rounded('mulf', 0.3)}", "add", [WHOLE, ELEMENT]),
    ("f32", "%f = arith.sitofp %x0 : i8 to f32 %s = arith.constant 0.9 : f32 %r = arith.mulf %f, %s : f32",
     f"%a = arith.sitofp %x1 : i8 to f32 %f = arith.addf %x0, %a : f32 {rounded('mulf', 0.3)}", "scaled_add", [ELEMENT, WHOLE])])
def test_an_operand_that_is_widened_before_it_is_repeated_is_not_repeated_for_the_device(wide, before, compute, expected, forms):
    small, wide, last = "tensor<6xi8>", f"tensor<6x{wide}>", "affine_map<(n, c, h, w) -> (w)>"
    _, (step,) = check_program(f"""func.func @forward(%x: {IMAGE}, %z: {small}) -> {IMAGE} {{
      {loop("%w", [("%z", small)], wide, ["affine_map<(c) -> (c)>"] * 2, ["parallel"], before)}
      {loop("%r", [("%w", wide), ("%x", IMAGE)], IMAGE, [last, ALL, ALL], ["parallel"] * 4, compute)}
      return %r : {IMAGE} }}""", [expected])
    assert [form for form in step.operands if form in (WHOLE, ELEMENT)] == forms


@pytest.mark.parametrize("scale, combine, factors, expected", [
    (None, "addf", [9.0], ["average_pool"]), (None, "addf", [8.0], []), (0.3, "addf", [9.0, 0.3], ["average_pool"]),
    (0.3, "maximumf", [0.3], ["max_pool"]), (0.3, "maximumf", [0.7], ["max_pool", "scale"])])
def test_a_padded_image_is_pooled_as_int8_numbers_also_if_the_program_scales_them_before(scale, combine, factors, expected):
    padded, wide = "tensor<2x4x8x8xf32>", IMAGE.replace("i8", "f32")
    window, before = "affine_map<(n, c, h, w, i, j) -> (", "%r = arith.sitofp %x0 : i8 to f32"
    if scale:
        before = f"%a = arith.sitofp %x0 : i8 to f32 %s = arith.constant {scale} : f32 %r = arith.mulf %a, %s : f32"
    after = rounded("divf", factors[-1]).replace("%f,", "%x0,")
    if len(factors) > 1:
        after = f"%n = arith.constant {factors[0]} : f32 %f = arith.divf %x0, %n : f32 {rounded('divf', factors[1])}"
    mark = "attrs = {prov.int8_conversion = 0 : i64}" if combine == "addf" else ""
    _, steps = check_program(f"""func.func @forward(%x: {IMAGE}) -> {IMAGE} {{
      {loop("%w", [("%x", IMAGE)], wide, [ALL] * 2, ["parallel"] * 4, before)}
      %outside = arith.constant {"0.0" if combine == "addf" else "0xFF800000"} : f32
      %around = tensor.splat %outside : {padded}
      %p = tensor.insert_slice %w into %around[0, 0, 1, 1] [2, 4, 6, 6] [1, 1, 1, 1] : {wide} into {padded}
      %i = tensor.empty() : tensor<3x3xf32>
      {loop("%s", [("%p", padded), ("%i", "tensor<3x3xf32>")], wide,
            [f"{window}{read})>" for read in ("n, c, h + i, w + j", "i, j", "n, c, h, w")],
            ["parallel"] * 4 + ["reduction"] * 2, f"%r = arith.{combine} %y, %x0 : f32")}
      {loop("%r", [("%s", wide)], IMAGE, [ALL] * 2, ["parallel"] * 4, after)
          .replace("outs(%r_start : " + IMAGE + ")", "outs(%r_start : " + IMAGE + ") " + mark)}
      return %r : {IMAGE} }}""", expected)
    assert [step.pads for step in steps[:1]] == [(1, 1, 1, 1)] * len(expected[:1])


def test_a_mean_and_the_sum_after_it_are_placed_if_one_loop_rounds_the_mean_and_widens_it():
    rows, mean = "affine_map<(r, c) -> (r, c)>", "affine_map<(r, c) -> (c)>"
    check_program(f"""func.func @forward(%x: tensor<12x16xi8>, %z: tensor<12x16xi8>) -> tensor<12x16xi8> {{
      {loop("%wide", [("%x", "tensor<12x16xi8>")], "tensor<12x16xf32>", [rows] * 2, ["parallel"] * 2, "%r = arith.sitofp %x0 : i8 to f32")}
      {loop("%sums", [("%wide", "tensor<12x16xf32>")], "tensor<16xf32>", [rows, mean], ["reduction", "parallel"], "%r = arith.addf %y, %x0 : f32")}
      {loop("%mean", [("%sums", "tensor<16xf32>")], "tensor<16xi32>", ["affine_map<(c) -> (c)>"] * 2, ["parallel"],
            rounded("divf", 12.0).replace("%f,", "%x0,").replace("%r =", "%i =") + " %r = arith.extsi %i : i8 to i32")}
      {loop("%sum", [("%mean", "tensor<16xi32>"), ("%z", "tensor<12x16xi8>")], "tensor<12x16xi8>", [mean, rows, rows], ["parallel"] * 2,
            f"%a = arith.extsi %x1 : i8 to i32 %s = arith.addi %x0, %a : i32 {TO_FLOAT} {rounded('mulf', 0.61)}")}
      return %sum : tensor<12x16xi8> }}""", ["average_pool", "add"])
