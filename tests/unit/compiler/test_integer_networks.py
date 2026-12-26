"""The layers of an int8 network become products, chains and pooling that an int8 array with an accumulator does whole."""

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

GEMMINI = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
ALL = "affine_map<(n, c, h, w) -> (n, c, h, w)>"
ROUND = """%t0 = arith.sitofp %x0 : i32 to f32 %t1 = arith.constant 0.0078125 : f32 %t2 = arith.mulf %t0, %t1 : f32
        %t3 = math.roundeven %t2 : f32 %t4 = arith.constant -128.0 : f32 %t5 = arith.constant 127.0 : f32
        %t6 = arith.maximumf %t3, %t4 : f32 %t7 = arith.minimumf %t6, %t5 : f32 %r = arith.fptosi %t7 : f32 to i8"""


def loop(result, inputs, output, maps, kinds, compute):
    """One loop nest. An input is a name and a type."""
    def element(kind):
        return kind.removesuffix(">").rpartition("x")[2]

    numbers = ", ".join(f"%x{i}: {element(kind)}" for i, (_, kind) in enumerate(inputs))
    return f"""{result}_e = tensor.empty() : {output}
      %{result[1:]}_0 = arith.constant {-128 if "maxsi %y" in compute else 0} : {element(output)}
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


def placed(source):
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    module = ir.parse(ir.print_generic(prepared.module))
    found = narrow_integer_products(module)
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)), [GEMMINI],
                             {"schema": "merlin.plan", "placement": {"operations": True}})
    return prepared.module, found, ir.parse(lowered.text)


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


@pytest.mark.parametrize("image, kernel, output, step, stored", [
    ((2, 3, 9, 8), (3, 2), (2, 4, 4, 4), 2, False), ((1, 1, 5, 4), (3, 3), (1, 4, 3, 2), 1, False),
    ((1, 3, 5, 3), (3, 3), (1, 1, 3, 1), 1, False), ((1, 3, 9, 8), (3, 2), (1, 4, 4, 4), 2, True),
    ((1, 1, 4, 7), (3, 3), (1, 2, 1, 3), 2, False)])
def test_a_whole_convolution_keeps_its_window(image, kernel, output, step, stored):
    """Weights that a model stores arrive with the filters last. The last program does not read the end of its image."""
    weights = (image[1], *kernel, output[1]) if stored else (output[1], image[1], *kernel)
    shapes = image, weights, output
    kinds = [f"tensor<{'x'.join(map(str, shape))}x{kind}>" for shape, kind in zip(shapes, ("i8", "i8", "i32"), strict=True)]
    source, _, module = placed(f"""func.func @forward(%x: {kinds[0]}, %w: {kinds[1]}) -> {kinds[2]} {{
      {convolution("%c", ("%x", kinds[0]), ("%w", kinds[1]), kinds[2], [
          f"affine_map<(n, f, h, w, c, y, x) -> (n, c, h * {step} + y, w * {step} + x)>",
          f"affine_map<(n, f, h, w, c, y, x) -> {'(c, y, x, f)' if stored else '(f, c, y, x)'}>",
          "affine_map<(n, f, h, w, c, y, x) -> (n, f, h, w)>"], 3)}
      return %c : {kinds[2]} }}""")
    product, = outlined.dispatches(module)
    window = product.window().window
    assert (window.kernel, window.output_spatial) == (kernel, output[2:])
    arguments = [np.random.default_rng(1).integers(-128, 128, shape, np.int8) for shape in shapes[:2]]
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(module, arguments)[0])


def test_a_product_that_is_reshaped_before_its_limit():
    lhs, rhs, wide, narrow = "tensor<4x3xi8>", "tensor<3x5xi8>", "tensor<2x2x5xi32>", "tensor<2x2x5xi8>"
    rows, cube = "affine_map<(a, b) -> (a, b)>", "affine_map<(a, b, c) -> (a, b, c)>"
    widen = "%r = arith.extsi %x0 : i8 to i32"
    source, _, module = placed(f"""func.func @forward(%x: {lhs}, %w: {rhs}) -> {narrow} {{
      {loop("%a", [("%x", lhs)], "tensor<4x3xi32>", [rows] * 2, ["parallel"] * 2, widen)}
      {loop("%b", [("%w", rhs)], "tensor<3x5xi32>", [rows] * 2, ["parallel"] * 2, widen)}
      %z = arith.constant 0 : i32
      %e = tensor.empty() : tensor<4x5xi32>
      %f = linalg.fill ins(%z : i32) outs(%e : tensor<4x5xi32>) -> tensor<4x5xi32>
      %p = linalg.matmul ins(%a, %b : tensor<4x3xi32>, tensor<3x5xi32>) outs(%f : tensor<4x5xi32>) -> tensor<4x5xi32>
      %s = tensor.expand_shape %p [[0, 1], [2]] output_shape [2, 2, 5] : tensor<4x5xi32> into {wide}
      {loop("%n", [("%s", wide)], narrow, [cube] * 2, ["parallel"] * 3, """%t0 = arith.constant -128 : i32 %t1 = arith.constant 127 : i32
        %t2 = arith.maxsi %x0, %t0 : i32 %t3 = arith.minsi %t2, %t1 : i32 %r = arith.trunci %t3 : i32 to i8""")}
      return %n : {narrow} }}""")
    arguments = [np.random.default_rng(1).integers(-128, 128, shape, np.int8) for shape in ((4, 3), (3, 5))]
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


@pytest.mark.parametrize("compute, result, products", [
    ("%s = arith.extui %a : i8 to i32 %t = arith.extsi %b : i8 to i32 %u = arith.muli %s, %t : i32", "m, n, o", 0),
    ("%s = arith.muli %a, %b : i8 %u = arith.extsi %s : i8 to i32", "m, n, o", 0),
    ("%s = arith.extsi %a : i8 to i32 %t = arith.extsi %b : i8 to i32 %u = arith.muli %s, %t : i32", "m, o, n", 1)],
    ids=("unsigned", "wrapping", "swapped columns"))
def test_a_narrowed_product_gives_the_same_numbers(compute, result, products):
    """Unsigned factors and products that wrap in int8 stay as they are. A bias keeps its place if the result swaps its columns."""
    size, cube = {"m": 4, "n": 2, "o": 3}, "affine_map<(a, b, c) -> (a, b, c)>"
    shape = [size[axis] for axis in result.split(", ")]
    wide, term = (f"tensor<{'x'.join(map(str, one))}xi32>" for one in (shape, shape[1:]))
    loops = "affine_map<(m, n, o, k) -> "
    module = ir.parse(f"""func.func @forward(%x: tensor<4x5xi8>, %w: tensor<5x2x3xi8>, %v: {term}) -> {wide} {{
      %z = arith.constant 0 : i32
      %e = tensor.empty() : {wide}
      %f = linalg.fill ins(%z : i32) outs(%e : {wide}) -> {wide}
      %p = linalg.generic {{indexing_maps = [{loops}(m, k)>, {loops}(k, n, o)>, {loops}({result})>],
                           iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
        ins(%x, %w : tensor<4x5xi8>, tensor<5x2x3xi8>) outs(%f : {wide}) {{
      ^bb0(%a: i8, %b: i8, %y: i32):
        {compute}
        %r = arith.addi %y, %u : i32
        linalg.yield %r : i32
      }} -> {wide}
      {loop("%q", [("%p", wide), ("%v", term)], wide, [cube, "affine_map<(a, b, c) -> (b, c)>", cube], ["parallel"] * 3,
            "%r = arith.addi %x0, %x1 : i32")}
      return %q : {wide} }}""")
    rng = np.random.default_rng(1)
    arguments = [rng.integers(-128, 128, one, np.int8) for one in ((4, 5), (5, 2, 3))] + [rng.integers(-999, 999, shape[1:], np.int32)]
    before = evaluate(module, arguments)[0]
    assert narrow_integer_products(module) == products
    assert np.array_equal(before, evaluate(module, arguments)[0])


@pytest.mark.parametrize("width", ("i16", "i64"))
def test_a_sum_that_cannot_wrap_is_placed_in_any_width(width):
    narrow, wide, rows = "tensor<4x6xi8>", f"tensor<4x6x{width}>", ["affine_map<(r, c) -> (r, c)>"] * 3
    source, _, module = placed(f"""func.func @forward(%x: {narrow}, %z: {narrow}) -> {narrow} {{
      {loop("%s", [("%x", narrow), ("%z", narrow)], wide, rows, ["parallel"] * 2,
            f"%t0 = arith.extsi %x0 : i8 to {width} %t1 = arith.extsi %x1 : i8 to {width} %r = arith.addi %t0, %t1 : {width}")}
      {loop("%q", [("%s", wide)], narrow, rows[:2], ["parallel"] * 2, ROUND.replace("i32", width))}
      return %q : {narrow} }}""")
    assert [one.step().computation for one in outlined.dispatches(module)] == [("add", "mul", "quantize")]
    given = [np.random.default_rng(seed).integers(-128, 128, (4, 6), np.int8) for seed in (1, 2)]
    assert np.array_equal(evaluate(source, given)[0], evaluate(module, given)[0])


def test_a_sum_that_wraps_in_int8_is_not_a_sum_of_the_device():
    kind = "tensor<1x2x3x5xi8>"
    source, _, module = placed(f"""func.func @forward(%x: {kind}, %v: {kind}) -> {kind} {{
      {loop("%s", [("%x", kind), ("%v", kind)], kind, [ALL] * 3, ["parallel"] * 4, "%r = arith.addi %x0, %x1 : i8")}
      {loop("%q", [("%s", kind)], kind, [ALL] * 2, ["parallel"] * 4, ROUND.replace("i32", "i8"))}
      return %q : {kind} }}""")
    arguments = [np.random.default_rng(seed).integers(-128, 128, (1, 2, 3, 5), np.int8) for seed in (1, 2)]
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(module, arguments)[0])


@pytest.mark.parametrize("compute", [
    "%s = arith.addi %x1, %x0 : i32", "%k = arith.constant -56 : i8 %l = arith.extui %k : i8 to i32 %s = arith.addi %x0, %l : i32",
    "%k = arith.constant 0 : i32 %l = arith.cmpi ugt, %x0, %k : i32 %s = arith.select %l, %x0, %k : i32",
    "%k = arith.constant 3 : i8 %l = arith.extsi %k : i8 to i32 %s = arith.addi %l, %l : i32",
    """%k = arith.constant 2147483520 : i32 %l = arith.addi %x0, %k : i32 %z = arith.constant 0 : i32
       %m = arith.maxsi %l, %z : i32 %s = arith.extsi %m : i32 to i64"""],
    ids=("bias first", "unsigned number", "unsigned limit", "two numbers", "a limit behind a large number"))
def test_a_chain_of_integer_steps_gives_the_same_numbers(compute):
    wide, narrow, rows = "tensor<2x3xi32>", "tensor<2x3xi8>", "affine_map<(a, b) -> (a, b)>"
    source, _, module = placed(f"""func.func @forward(%x: {wide}, %v: tensor<3xi32>) -> {narrow} {{
      {loop("%q", [("%x", wide), ("%v", "tensor<3xi32>")], narrow, [rows, "affine_map<(a, b) -> (b)>", rows], ["parallel"] * 2,
            compute + ROUND.replace("%x0", "%s").replace("i32", "i64" if "i64" in compute else "i32"))}
      return %q : {narrow} }}""")
    arguments = [np.array([[-9000, 700, -5], [40, 0, 90]], np.int32), np.array([1000, -2000, 3000], np.int32)]
    assert np.array_equal(evaluate(source, arguments)[0], evaluate(module, arguments)[0])


@pytest.mark.parametrize("into, inputs, maps", [
    ("%p", "%v : i32", ["()"]), ("%v2", "%p : tensor<4xi32>", ["(a)"]), ("%e", "%p, %v : tensor<4xi32>, i32", ["(a)", "()"])],
    ids=("into the product", "into another tensor", "a scalar operand"))
def test_a_loop_behind_a_narrowed_product_keeps_its_operands(into, inputs, maps):
    """A loop may add to the tensor that it writes to, or read a number that is no tensor."""
    maps = ", ".join(f"affine_map<(a) -> {one}>" for one in (*maps, "(a)"))
    numbers = [f"%n{place}" for place in range(inputs.count("%"))]
    sums = numbers if into == "%e" else [*numbers, "%o"]
    module = ir.parse(f"""func.func @forward(%x: tensor<4x5xi8>, %w: tensor<5xi8>, %v: i32, %v2: tensor<4xi32>) -> tensor<4xi32> {{
      %z = arith.constant 0 : i32
      %e = tensor.empty() : tensor<4xi32>
      %f = linalg.fill ins(%z : i32) outs(%e : tensor<4xi32>) -> tensor<4xi32>
      %p = linalg.generic {{indexing_maps = [affine_map<(m, k) -> (m, k)>, affine_map<(m, k) -> (k)>, affine_map<(m, k) -> (m)>],
                           iterator_types = ["parallel", "reduction"]}} ins(%x, %w : tensor<4x5xi8>, tensor<5xi8>) outs(%f : tensor<4xi32>) {{
      ^bb0(%a: i8, %b: i8, %y: i32):
        %s = arith.extsi %a : i8 to i32 %t = arith.extsi %b : i8 to i32 %u = arith.muli %s, %t : i32 %r = arith.addi %y, %u : i32
        linalg.yield %r : i32
      }} -> tensor<4xi32>
      %q = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel"]}} ins({inputs}) outs({into} : tensor<4xi32>) {{
      ^bb0({", ".join(f"{one}: i32" for one in numbers)}, %o: i32):
        %r = arith.addi {", ".join(sums)} : i32
        linalg.yield %r : i32
      }} -> tensor<4xi32>
      return %q : tensor<4xi32> }}""")
    rng = np.random.default_rng(1)
    arguments = [rng.integers(-128, 128, (4, 5), np.int8), rng.integers(-128, 128, 5, np.int8), np.int32(70), np.arange(4, dtype=np.int32)]
    before = evaluate(module, arguments)[0]
    assert narrow_integer_products(module) == 1
    assert np.array_equal(before, evaluate(module, arguments)[0])
