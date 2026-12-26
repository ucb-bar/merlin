"""Operations that scale integers and round halves away from zero: products, convolutions, pooling and elementwise ones."""

from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.operation import ELEMENT, WHOLE, Step, check
from merlin.compiler.interface.pooling import Pool
from merlin.compiler.interface.scaled import Scaled
from merlin.compiler.placement import operations, outlined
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
    a, b, bias = numbers(7, 11), numbers(11, 5), numbers(5, most=300, kind=np.int16)
    step = Scaled("matmul_bias_relu", ("matmul", "add", "max", "mul", "quantize"), a.shape, b.shape, 0.5, ("i8", "i8"), "i16", ties="away")
    assert np.array_equal(run(step, a, b, bias), wanted(
        step.operation, {"a": a, "b": b, "bias": bias, "scale": 0.5}, {"m": 7, "k": 11, "n": 5}))


def test_a_convolution_moves_its_kernels_over_a_padded_image():
    image, kernels, bias = numbers(2, 7, 6, 3), numbers(3, 2, 3, 5), numbers(5, most=300, kind=np.int16)
    step = Scaled("convolution_bias_relu", CONVOLUTION, image.shape, kernels.shape, 0.5, ("i8", "i8"), "i16",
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
    (Step("clamp", ("max", "min"), (WHOLE, -5.0, 90.0), 6, 8, ("i8", "i8")), lambda x: np.clip(x, -5, 90))])
def test_elementwise_rows_of_an_image_take_a_matrix(step, compute):
    arguments = [numbers(*(step.sizes[loop] for loop in loops), most=127) for loops in step.arguments]
    exact = compute(*(value.astype(float) for value in arguments))
    assert np.array_equal(run(step, *arguments), np.trunc(exact + np.copysign(0.5, exact)))


@pytest.mark.parametrize("change", [{"scale": 0.3}, {"ties": "even"}, {"strides": (9, 1)}, {"bias": "i32"}])
def test_a_step_that_the_design_cannot_do_is_refused(change):
    step = {"scale": 0.5, "bias": "i16", "strides": (1, 1), "ties": "away"} | change
    with pytest.raises(InterfaceError, match="no operation convolution_bias_relu"):
        check(Scaled("convolution_bias_relu", CONVOLUTION, (1, 20, 20, 8), (3, 3, 8, 8), elements=("i8", "i8"), **step), Device(DESIGN))


def test_a_program_that_rounds_halves_to_even_gets_no_operation_that_rounds_them_away():
    module = ir.parse("""func.func @forward(%x: tensor<4x6xi8>) -> (tensor<4x6xi8>, tensor<4x6xi8>) {
      %e = tensor.empty() : tensor<4x6xi8>
      %scaled = linalg.generic {indexing_maps = [affine_map<(r, c) -> (r, c)>, affine_map<(r, c) -> (r, c)>],
          iterator_types = ["parallel", "parallel"]} ins(%x : tensor<4x6xi8>) outs(%e : tensor<4x6xi8>) {
      ^bb0(%x0: i8, %y: i8):
        %wide = arith.extsi %x0 : i8 to i32 %t0 = arith.sitofp %wide : i32 to f32 %half = arith.constant 0.5 : f32
        %t1 = arith.mulf %t0, %half : f32 %t2 = math.roundeven %t1 : f32 %low = arith.constant -128.0 : f32
        %high = arith.constant 127.0 : f32 %t3 = arith.maximumf %t2, %low : f32 %t4 = arith.minimumf %t3, %high : f32
        %r = arith.fptosi %t4 : f32 to i8
        linalg.yield %r : i8
      } -> tensor<4x6xi8>
      return %scaled, %x : tensor<4x6xi8>, tensor<4x6xi8> }""")
    assert operations.select(module, [DESIGN], integers=True) == []
