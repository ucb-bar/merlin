"""Recognize equivalent affine convolution access maps without sampling equivalence."""

from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineExpr, AffineMap

from merlin.compiler.discovery.convolution_window import match
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.grading.families import Arg, Writer, module as program
from merlin.verification import reference


SOURCE = """module {
  func.func @gather(%image: tensor<1x2x7x9xi8>, %weights: tensor<4x2x3x3xi8>)
      -> (tensor<4x18xi8>, tensor<18x12xi8>) {
    %empty = tensor.empty() : tensor<2x3x3x1x3x4xi8>
    %windows = linalg.generic {
      indexing_maps = [
        affine_map<(c,ky,kx,b,y,x) -> (b,c,y*2+ky,x*2+kx)>,
        affine_map<(c,ky,kx,b,y,x) -> (c,ky,kx,b,y,x)>
      ],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]
    } ins(%image : tensor<1x2x7x9xi8>) outs(%empty : tensor<2x3x3x1x3x4xi8>) {
    ^bb0(%v: i8, %old: i8):
      linalg.yield %v : i8
    } -> tensor<2x3x3x1x3x4xi8>
    %packed = tensor.collapse_shape %windows [[0, 1, 2, 3, 4, 5]]
        : tensor<2x3x3x1x3x4xi8> into tensor<216xi8>
    %rhs = tensor.expand_shape %packed [[0, 1]] output_shape [18, 12]
        : tensor<216xi8> into tensor<18x12xi8>
    %flat = tensor.collapse_shape %weights [[0, 1, 2, 3]]
        : tensor<4x2x3x3xi8> into tensor<72xi8>
    %lhs = tensor.expand_shape %flat [[0, 1]] output_shape [4, 18]
        : tensor<72xi8> into tensor<4x18xi8>
    return %lhs, %rhs : tensor<4x18xi8>, tensor<18x12xi8>
  }
}"""


@pytest.mark.parametrize("form", ["canonical", "reordered", "distributed", "changed", "floor"])
def test_window_geometry_follows_the_affine_access(form):
    from xdsl.dialects.builtin import TensorType, i32
    from xdsl.dialects.tensor import EmptyOp

    module = ir.parse(SOURCE)
    module.verify()
    block = ir.entry_function(module).body.block
    gather = next(op for op in block.ops if isinstance(op, GenericOp))
    (source, output) = gather.indexing_maps.data
    b, c, vertical, horizontal = source.data.results
    y, tap = AffineExpr.dimension(4), AffineExpr.dimension(1)
    two = AffineExpr.constant(2)
    if form == "reordered":
        vertical = AffineBinaryOpExpr(AffineBinaryOpKind.Add, tap, y * two)
    elif form == "distributed":
        vertical = AffineBinaryOpExpr(AffineBinaryOpKind.Add, y + tap, y)
    elif form == "changed":
        vertical = vertical + 1
    elif form == "floor":
        vertical = vertical + y // two
    gather.properties["indexing_maps"] = ArrayAttr([AffineMapAttr(AffineMap(
        source.data.num_dims, source.data.num_symbols, (b, c, vertical, horizontal))), output])
    lhs, rhs = block.last_op.operands
    result = EmptyOp((), TensorType(i32, (4, 12))).tensor

    found = match(lhs, rhs, result)
    if form in ("changed", "floor"):
        assert found is None
    else:
        assert found.window.input_shape == (1, 7, 9, 2)
        assert found.window.stride == (2, 2)
        assert found.window.dilation == (1, 1)
        assert found.window.output_spatial == (3, 4)


@pytest.mark.parametrize("layout", ["nchw", "nhwc", "positions_filters", "flat_after_bias"])
@pytest.mark.parametrize("exit_", ["raw", "clamp", "scale", "relu_scale"])
def test_a_captured_convolution_keeps_its_bias_and_exit_on_the_device(exit_, layout):
    body, shape, kernel = Writer(), [2, 5, 6, 7], [3, 5, 3, 2]
    padded, size = body.pad("%image", shape, "i8", 1, "0")
    out = [2, 3, 3, 8]
    maps = ["(d0, d4, ((d2 * 2) + d5), (d3 + d6))", "(d1, d4, d5, d6)", "(d0, d1, d2, d3)"]
    value = body.signed_dot([(padded, size, "i8"), ("%weights", kernel, "i8")], out,
                            [f"(d0, d1, d2, d3, d4, d5, d6) -> {m}" for m in maps], reductions=3)
    element, dims = "i32", "(d0, d1, d2, d3)"
    if layout == "positions_filters" or (layout, exit_) == ("flat_after_bias", "raw"):
        value, out = body.transpose(value, out, "i32", [0, 2, 3, 1])
        value, out, dims = body.reshape(value, out, "i32", [48, 3]), [48, 3], "(d0, d1)"
    if exit_ != "raw":
        value = body.elementwise([(value, out, "i32"), ("%bias", [3], "i32")], out, "i32",
                                 lambda a: [f"%s = arith.addi {a[0]}, {a[1]} : i32", "linalg.yield %s : i32"],
                                 maps=[f"{dims} -> {dims}", f"{dims} -> (d1)"])
        if layout == "flat_after_bias":
            value, out = body.transpose(value, out, "i32", [0, 2, 3, 1])
            value, out = body.reshape(value, out, "i32", [48, 3]), [48, 3]
        low = "0" if exit_ == "relu_scale" else "-128"
        value = {
            "clamp": lambda: body.elementwise([(value, out, "i32")], out, "i8", lambda a: [
                "%l = arith.constant -128 : i32", "%h = arith.constant 127 : i32", f"%m = arith.maxsi {a[0]}, %l : i32",
                "%n = arith.minsi %m, %h : i32", "%t = arith.trunci %n : i32 to i8", "linalg.yield %t : i8"]),
        }.get(exit_, lambda: body.elementwise([(rectified(body, value, out) if low == "0" else value, out, "i32")], out, "i8",
                                              lambda a: [
            "%k = arith.constant 0.125 : f32", "%l = arith.constant -1.280000e+02 : f32",
            "%h = arith.constant 1.270000e+02 : f32", f"%f = arith.sitofp {a[0]} : i32 to f32",
            "%p = arith.mulf %f, %k : f32", "%r = math.roundeven %p : f32", "%m = arith.maximumf %r, %l : f32",
            "%n = arith.minimumf %m, %h : f32", "%t = arith.fptosi %n : f32 to i8", "linalg.yield %t : i8"]))()
        element = "i8"
    if layout == "nhwc":
        value, out = body.transpose(value, out, element, [0, 2, 3, 1])
    source = program([Arg("image", tuple(shape), "i8"), Arg("weights", tuple(kernel), "i8"), Arg("bias", (3,), "i32")],
                     body, [(value, out, element)])
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design],
                             {"schema": "merlin.plan"}, outlined=True, supports_region=lambda region: True)
    placed = ir.parse(lowered.text)
    dispatch, = outlined.dispatches(placed)
    assert dispatch.schedule == "direct_convolution" and dispatch.window().window.stride == (2, 1)
    assert dispatch.window_readout().relu is (exit_ == "relu_scale")
    if exit_ == "clamp":
        names = {op.name for op in dispatch.function.walk()}
        assert "math.roundeven" in names and "arith.trunci" not in names
    host = [op.name for op in ir.entry_function(placed).body.block.ops]
    assert "linalg.generic" not in host and host.count("linalg.transpose") == (layout == "nchw")
    rng = np.random.default_rng(17)  # small enough that every exit has values inside its range
    inputs = [rng.integers(-9, 10, shape, np.int8), rng.integers(-9, 10, kernel, np.int8), rng.integers(-90, 90, 3, np.int32)]
    for actual, expected in zip(reference.evaluate(placed, inputs), reference.evaluate(ir.parse(source), inputs), strict=True):
        assert len(np.unique(expected)) > 5
        np.testing.assert_array_equal(actual, expected)


def rectified(body, value, shape):
    return body.elementwise([(value, shape, "i32")], shape, "i32", lambda a: [
        "%z = arith.constant 0 : i32", f"%m = arith.maxsi {a[0]}, %z : i32", "linalg.yield %m : i32"])


@pytest.mark.parametrize("biased", [False, True])
def test_packed_dot_preserves_every_proved_cut_as_a_direct_window(biased):
    from merlin.compiler.interface.materialize import outline
    from merlin.compiler.placement import place
    from merlin.oot.repository.forms import forms_of

    body = Writer()
    image, weights = (1, 3, 2, 4), (1, 1, 3, 5)
    args = [Arg("image", image, "i8"), Arg("weights", weights, "i8")]
    nhwc, shape = body.transpose("%image", image, "i8", [0, 2, 3, 1])
    lhs = body.reshape(nhwc, shape, "i8", [8, 3])
    rhs = body.reshape("%weights", weights, "i8", [3, 5])
    sums = body.matmul(lhs, rhs, 8, 3, 5)
    if biased:
        args.append(Arg("bias", (5,), "i32"))
        sums = body.add_bias(sums, [8, 5], "%bias")
    source = program(args, body, [(body.scale(sums, [8, 5], [0.125]), [8, 5], "i8")])
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    search = place(source, [design], {"automatic": {}}).search
    rng = np.random.default_rng(53)
    inputs = [rng.integers(-12, 13, image, np.int8), rng.integers(-12, 13, weights, np.int8)]
    if biased:
        inputs.append(np.array([1, -5, 11, 10000, -10000], np.int32))
    image_rows = inputs[0].transpose(0, 2, 3, 1).reshape(8, 3).astype(np.int32)
    expected = image_rows @ inputs[1].reshape(3, 5) + (inputs[2] if biased else 0)
    expected = np.clip(np.rint(expected * 0.125), -128, 127).astype(np.int8)
    forms = set()
    for row in search["alternatives"]:
        if "direct_convolution" not in row["signature"].get("parameters", {}):
            continue
        selection = {search["program_key"]: [row["id"]]}
        chosen = place(source, [design], {"automatic": {"selections": selection}})
        module = ir.parse(source)
        outline(ir.entry_function(module), chosen.regions, {}, module=module)
        outlined.stamp(module, chosen.units)
        module.verify()
        call, = outlined.dispatches(module)
        assert call.schedule == "direct_convolution"
        call.window()
        forms.add(forms_of(ir.print_generic(module))[0]["form"])
        actual, = reference.evaluate(module, inputs)
        np.testing.assert_array_equal(actual, expected)
    assert forms == ({"dispatch", "dispatch_bias", "dispatch_bias_scales"} if biased
                     else {"dispatch", "dispatch_scales"})


@pytest.mark.parametrize("geometry", [
    ((6, 6), (3, 3), (1, 1), (1, 1), (1, 1, 1, 1)),
    ((4, 7), (2, 3), (2, 3), (1, 2), (0, 3, 2, 0)),
    ((1, 1), (3, 2), (1, 2), (2, 1), (3, 1, 3, 1)),
])
def test_interior_box_is_exactly_the_windows_without_padding(geometry):
    from merlin.compiler.semantic.convolution import Window2D

    sizes, kernel, stride, dilation, padding = geometry
    window = Window2D((1, *sizes, 4), kernel, stride, dilation, padding)
    for axis, interior in enumerate(window.interior):
        expected = [out for out in range(window.output_spatial[axis])
                    if all(0 <= out * stride[axis] + tap * dilation[axis] - padding[axis] < sizes[axis]
                           for tap in range(kernel[axis]))]
        assert list(interior) == expected
    parts = window.channel_partition(7)
    height, width = window.output_spatial
    inside = 0
    fragments = 0
    for y in range(height):
        for x in range(width):
            valid = all(0 <= out * s + tap * d - pad < size
                        for out, s, d, pad, size, extent in zip(
                            (y, x), stride, dilation, padding[:2], sizes, kernel, strict=True)
                        for tap in range(extent))
            assert valid == (parts["interior_y_start"] <= y < parts["interior_y_stop"]
                             and parts["interior_x_start"] <= x < parts["interior_x_stop"])
            inside += valid
            # Enumerate legal channel runs at each output, including dilated kernels.
            run = kernel[1] if valid and dilation[1] == 1 else 1
            fragments += kernel[0] * (kernel[1] // run) * len(range(0, 4 * run, 7))
    assert parts["interior_positions_per_image"] == inside
    assert parts["boundary_positions_per_image"] == height * width - inside
    assert parts["nhwc_interior_only_fragments_per_image"] == fragments
    assert fragments <= parts["per_tap_fragments_per_image"]


@pytest.mark.parametrize("channels,step", [(6, 8), (16, 8), (21, 6), (128, 16)])
def test_per_tap_channel_partition(channels, step):
    from merlin.compiler.semantic.convolution import Window2D

    window = Window2D((1, 9, 9, channels), (2, 2))
    parts = window.channel_partition(step)
    widths = [min(step, channels - offset) for offset in range(0, channels, step)]
    assert parts["total_tiles"] == len(widths) * 4
    assert parts["full_tiles_per_tap"] == widths.count(step)
    assert parts["tail_channels_per_tap"] == (widths[-1] if widths[-1] < step else 0)
    with pytest.raises(ValueError, match="positive channel"):
        window.channel_partition(0)


@pytest.mark.parametrize("rows,columns,tile,bits,budget", [
    (19, 11, (4, 5, 3), 16, 160),
    (2, 11, (3, 4, 2), 32, 47),
    (25, 17, (8, 4, 8), 32, 1025),
    (24, 24, (4, 8, 2), 20, 2400),
])
def test_panel_sweep_counts_follow_live_output_capacity(rows, columns, tile, bits, budget):
    from merlin.compiler.placement.geometry import output_panels

    report = output_panels(rows, columns, tile, accumulator_bits=bits, storage_bytes=budget)
    m, n, _ = tile
    mt, nt = len(range(0, rows, m)), len(range(0, columns, n))
    assert report["output_grid"] == [mt, nt]
    examples = report["capacity_only_examples"]
    assert bool(examples) == (budget * 8 >= m * n * bits)
    for group in examples:
        h, w = group["m_tiles"], group["n_tiles"]
        assert 0 < h <= mt and 0 < w <= nt
        assert group["live_result_bytes"] == h * w * ((m * n * bits + 7) // 8) <= budget
        lhs = [(i, j // w) for i in range(mt) for j in range(nt)]
        rhs = [(i // h, j) for i in range(mt) for j in range(nt)]
        assert len(set(lhs)) == group["lhs_sweeps"] * mt
        assert len(set(rhs)) == group["rhs_sweeps"] * nt
    with pytest.raises(ValueError):
        output_panels(rows, 0, tile, accumulator_bits=bits, storage_bytes=budget)
