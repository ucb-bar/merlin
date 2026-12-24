"""Running a quantized contraction in integers gives what its captured float statement gives.

Every scale is a power of two and every code is small, so numpy's float result is exact and the integer
datapath has to match it to the bit. A case the integer datapath cannot hold has to be left in float,
where the same comparison applies.
"""

from __future__ import annotations

import numpy as np
import pytest
from captured_program import capture, dequantize, matmul, quantize, tensor, transpose

from merlin.frontends.linalg_mlir import parse_mlir_file
from merlin.llvmlower.calibrated_operand import zero_arguments
from merlin.llvmlower.passes_quant_int import lower_contraction_int8, lower_conv_int8
from merlin.llvmlower.passes_xdsl import lower_bf16_matmul_f32acc, lower_quant_ext
from merlin.runtime import linalg_numpy
from merlin.runtime.linalg_numpy import evaluate

_M, _K, _N = 3, 5, 4
_X = np.random.default_rng(0).integers(-128, 128, (_M, _K)).astype(np.int8)
_W = np.random.default_rng(1).integers(-128, 128, (_K, _N)).astype(np.int8)
_SCALES = np.array([2**-4, 2**-5, 2**-3, 2**-4], np.float32)
_NO_OFFSET = np.zeros(_N, np.int64)
_SHAPES = ((_M, _K), (_K, _N), (_M, _N))


def _per_channel(axis: int = 1, codes: str = "int8", shape=(_K, _N), element: str = "f32") -> str:
    extent = shape[axis]
    return f"""  %wd = "quant_ext.dequantize_per_channel"(%w, %s, %z)
      <{{axis = {axis} : i64, quant_min = -128 : i64, quant_max = 127 : i64, input_dtype = "{codes}"}}>
      : ({tensor(shape, "i8")}, tensor<{extent}x{element}>, tensor<{extent}xi64>) -> {tensor(shape, "f32")}
"""


def _windowed(op, env, constants=None):
    """A windowed ``linalg.generic``, point by point: the numpy evaluator reads no window."""
    maps, kinds = [m.data for m in op.indexing_maps], [str(kind.data) for kind in op.iterator_types]
    values, out = [env[id(value)] for value in op.inputs], np.array(env[id(op.outputs[0])])
    if all(hasattr(expr, "position") for m in maps for expr in m.results):
        return _generic(op, env, constants)
    n, f, height, width = out.shape
    _f, channels, taps_h, taps_w = values[1].shape
    assert len(kinds) == 7
    block = op.body.blocks[0]
    for point in np.ndindex(n, f, height, width, channels, taps_h, taps_w):
        cells = [tuple(m.eval(point, ())) for m in maps]
        scope = dict(env)
        for argument, value, cell in zip(block.args, [*values, out], cells, strict=True):
            scope[id(argument)] = value[cell]
        for inner in list(block.ops)[:-1]:
            scope[id(inner.results[0])] = linalg_numpy._body_op(inner, scope)
        out[cells[-1]] = scope[id(block.last_op.operands[0])]
    return [out]


_generic = linalg_numpy._generic


def _run(
    tmp_path,
    body,
    *,
    extra=(),
    x=_X,
    w=_W,
    scales=_SCALES,
    offsets=_NO_OFFSET,
    known=False,
    lower=lower_contraction_int8,
    shape=(_M, _N),
):
    """``(numbers, contractions lowered to integers, counters)``."""
    arguments = [("w", w, True), ("s", scales, True), ("z", offsets, True), *extra, ("x", x, False)]
    path = capture(tmp_path, arguments, body, tensor(shape, "f32"))
    module, report = parse_mlir_file(path), {}
    zeros = zero_arguments(module, tmp_path) if known else frozenset()
    count = lower(module, report_out=report, zero_arguments=zeros)
    lower_quant_ext(module)
    module.verify()
    for op in module.walk():
        if op.name == "linalg.generic":  # what MLIR checks when it reads the module back
            held = [value.type.element_type for value in (*op.inputs, *op.outputs)]
            assert held == [argument.type for argument in op.body.block.args]
    (answer,) = evaluate(module, [array for _name, array, _stored in arguments])
    return answer, count, report


def _values(codes, scale, zero=0):
    return (codes.astype(np.float64) - zero) * scale


_ACTIVATION = dequantize("%xd", "%x", (_M, _K), 0.5)


@pytest.mark.parametrize("known", [False, True], ids=["zero point unread", "zero point read"])
@pytest.mark.parametrize("offsets", [(0, 0, 0, 0), (3, -5, 7, 0)])
def test_a_per_channel_zero_point_is_kept(tmp_path, offsets, known):
    body = _ACTIVATION + _per_channel() + matmul("%xd", "%wd", _SHAPES, result="%y")
    answer, count, report = _run(tmp_path, body, offsets=np.array(offsets, np.int64), known=known)
    np.testing.assert_array_equal(answer, _values(_X, 0.5) @ _values(_W, _SCALES, np.array(offsets)))
    assert count == 1
    # A zero point the weights file shows to be zero costs nothing.
    assert report.get("zero_point_subtracted", 0) == int(any(offsets) or not known)


def test_a_transposed_weights_zero_point_is_kept(tmp_path):
    offsets = np.array([3, -5, 7, 0], np.int64)
    turned = _per_channel(axis=0, shape=(_N, _K)) + transpose("%wt", "%wd", (_N, _K))
    body = _ACTIVATION + turned + matmul("%xd", "%wt", _SHAPES, result="%y")
    answer, count, _report = _run(tmp_path, body, w=_W.T.copy(), offsets=offsets)
    np.testing.assert_array_equal(answer, _values(_X, 0.5) @ _values(_W, _SCALES, offsets))
    assert count == 1


def test_an_activation_zero_point_is_kept(tmp_path):
    body = dequantize("%xd", "%x", (_M, _K), 0.5, 9) + _per_channel() + matmul("%xd", "%wd", _SHAPES, result="%y")
    answer, count, _report = _run(tmp_path, body, known=True)
    np.testing.assert_array_equal(answer, _values(_X, 0.5, 9) @ _values(_W, _SCALES))
    assert count == 1


def test_unsigned_codes_are_not_read_as_signed(tmp_path):
    body = _ACTIVATION + _per_channel(codes="uint8") + matmul("%xd", "%wd", _SHAPES, result="%y")
    answer, _count, _report = _run(tmp_path, body)
    np.testing.assert_array_equal(answer, _values(_X, 0.5) @ _values(_W.view(np.uint8), _SCALES))


def test_a_scale_along_the_reduction_stays_on_its_own_axis(tmp_path):
    # Square, so that the scale of the wrong axis would fit.
    w, scales = _W[:4], _SCALES
    body = (
        dequantize("%xd", "%x", (_M, 4), 0.5)
        + _per_channel(axis=0, shape=(4, 4))
        + matmul("%xd", "%wd", ((_M, 4), (4, 4), (_M, 4)), result="%y")
    )
    answer, _count, _report = _run(tmp_path, body, x=_X[:, :4], w=w)
    np.testing.assert_array_equal(answer, _values(_X[:, :4], 0.5) @ _values(w, scales[:, None]))


def test_a_contractions_starting_value_is_added(tmp_path):
    start = np.random.default_rng(2).integers(-9, 9, (_M, _N)).astype(np.float32)
    body = _ACTIVATION + _per_channel() + matmul("%xd", "%wd", _SHAPES, result="%y", start="%b")
    answer, count, _report = _run(tmp_path, body, extra=[("b", start, True)])
    np.testing.assert_array_equal(answer, _values(_X, 0.5) @ _values(_W, _SCALES) + start)
    assert count == 1


def test_a_body_that_doubles_each_product_is_not_a_plain_contraction(tmp_path):
    out = tensor((_M, _N), "f32")
    body = f"""{_ACTIVATION}{_per_channel()}  %c = arith.constant 0.0 : f32
  %f = tensor.splat %c : {out}
  %y = linalg.generic {{indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>,
      affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"]}}
      ins(%xd, %wd : {tensor((_M, _K), "f32")}, {tensor((_K, _N), "f32")}) outs(%f : {out}) {{
  ^bb0(%p: f32, %q: f32, %o: f32):
    %t = arith.mulf %p, %q : f32
    %t2 = arith.addf %t, %t : f32
    %r = arith.addf %o, %t2 : f32
    linalg.yield %r : f32
  }} -> {out}"""
    answer, _count, _report = _run(tmp_path, body)
    np.testing.assert_array_equal(answer, 2 * (_values(_X, 0.5) @ _values(_W, _SCALES)))


@pytest.mark.parametrize("held", [("f64", "f32"), ("f32", "f64"), ("f64", "f64")])
def test_scales_held_in_f64_build(tmp_path, held):
    body = (
        dequantize("%xd", "%x", (_M, _K), 0.5, element=held[0])
        + _per_channel(element=held[1])
        + matmul("%xd", "%wd", _SHAPES, result="%y")
    )
    scales = _SCALES.astype(np.float64 if held[1] == "f64" else np.float32)
    answer, count, _report = _run(tmp_path, body, scales=scales)
    np.testing.assert_array_equal(answer, _values(_X, 0.5) @ _values(_W, _SCALES))
    assert count == 1


_CUT = """  %a = tensor.extract_slice %xd[0, 2] [3, 5] [1, 1] : tensor<3x9xf32> to tensor<3x5xf32>
"""
_JOIN = """  %l = tensor.extract_slice %xd[0, 0] [3, 2] [1, 1] : tensor<3x9xf32> to tensor<3x2xf32>
  %r = tensor.extract_slice %xd[0, 6] [3, 3] [1, 1] : tensor<3x9xf32> to tensor<3x3xf32>
  %a = tensor.concat dim(1) %l, %r : (tensor<3x2xf32>, tensor<3x3xf32>) -> tensor<3x5xf32>
"""


@pytest.mark.parametrize(
    ("moved", "columns"), [(_CUT, [2, 3, 4, 5, 6]), (_JOIN, [0, 1, 6, 7, 8])], ids=["slice", "concat"]
)
def test_a_calibrated_activation_keeps_its_scale_through_movement(tmp_path, moved, columns):
    x = np.random.default_rng(3).integers(-20, 21, (3, 9)).astype(np.int8)
    body = dequantize("%xd", "%x", (3, 9), 0.5) + moved + _per_channel() + matmul("%a", "%wd", _SHAPES, result="%y")
    answer, count, _report = _run(tmp_path, body, x=x)
    np.testing.assert_array_equal(answer, _values(x[:, columns], 0.5) @ _values(_W, _SCALES))
    assert count == 1


def _convolution(start: str = "%f") -> str:
    out = "tensor<1x2x3x3xf32>"
    return f"""  %c = arith.constant 0.0 : f32
  %f = tensor.splat %c : {out}
  %y = linalg.generic {{indexing_maps = [affine_map<(n, f, y, x, c, h, w) -> (n, c, y + h, x + w)>,
      affine_map<(n, f, y, x, c, h, w) -> (f, c, h, w)>, affine_map<(n, f, y, x, c, h, w) -> (n, f, y, x)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}}
      ins(%xd, %wd : tensor<1x2x4x4xf32>, tensor<2x2x2x2xf32>) outs({start} : {out}) {{
  ^bb0(%p: f32, %q: f32, %o: f32):
    %t = arith.mulf %p, %q : f32
    %r = arith.addf %o, %t : f32
    linalg.yield %r : f32
  }} -> {out}"""


@pytest.mark.parametrize("offsets", [(0, 0), (3, -5)])
@pytest.mark.parametrize("codes", ["int8", "uint8"])
@pytest.mark.parametrize("started", [False, True])
def test_a_convolution_keeps_its_offsets_signs_and_start(tmp_path, monkeypatch, offsets, codes, started):
    monkeypatch.setattr(linalg_numpy, "_generic", _windowed)
    rng = np.random.default_rng(4)
    x, w = rng.integers(-128, 128, (1, 2, 4, 4)).astype(np.int8), rng.integers(-128, 128, (2, 2, 2, 2)).astype(np.int8)
    start = rng.integers(-9, 9, (1, 2, 3, 3)).astype(np.float32) * started
    body = (
        dequantize("%xd", "%x", (1, 2, 4, 4), 0.5)
        + _per_channel(axis=0, codes=codes, shape=(2, 2, 2, 2))
        + _convolution("%b" if started else "%f")
    )
    answer, count, _report = _run(
        tmp_path,
        body,
        extra=[("b", start, True)],
        x=x,
        w=w,
        scales=_SCALES[:2],
        offsets=np.array(offsets, np.int64),
        known=True,
        lower=lower_conv_int8,
        shape=(1, 2, 3, 3),
    )
    stored = w.view(np.uint8) if codes == "uint8" else w
    kernel = _values(stored, _SCALES[:2].reshape(2, 1, 1, 1), np.array(offsets).reshape(2, 1, 1, 1))
    patches = np.lib.stride_tricks.sliding_window_view(_values(x, 0.5)[0], (2, 2), axis=(1, 2))
    np.testing.assert_array_equal(answer[0], np.einsum("cyxhw,fchw->fyx", patches, kernel) + start[0])
    assert count == int(codes == "int8" and not any(offsets))


@pytest.mark.parametrize("kind", ["f16", "bf16"])
def test_a_half_precision_contraction_accumulates_from_its_start(tmp_path, kind):
    a, b, out = (tensor(shape, kind) for shape in _SHAPES)
    casts = "".join(
        f"""  %{name}e = tensor.empty() : {tensor(shape, kind)}
  %{name}h = linalg.generic {{indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]}} ins(%{name} : {tensor(shape, "f32")})
      outs(%{name}e : {tensor(shape, kind)}) {{
  ^bb0(%{name}v: f32, %{name}o: {kind}):
    %{name}t = arith.truncf %{name}v : f32 to {kind}
    linalg.yield %{name}t : {kind}
  }} -> {tensor(shape, kind)}
"""
        for name, shape in zip("pqb", _SHAPES, strict=True)
    )
    widen = f"""  %we = tensor.empty() : {tensor(_SHAPES[2], "f32")}
  %y = linalg.generic {{indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]}} ins(%mm : {out}) outs(%we : {tensor(_SHAPES[2], "f32")}) {{
  ^bb0(%v: {kind}, %o: f32):
    %t = arith.extf %v : {kind} to f32
    linalg.yield %t : f32
  }} -> {tensor(_SHAPES[2], "f32")}"""
    body = f"{casts}  %mm = linalg.matmul ins(%ph, %qh : {a}, {b}) outs(%bh : {out}) -> {out}\n{widen}"
    rng = np.random.default_rng(5)
    p, q, start = (rng.integers(-3, 4, shape).astype(np.float32) for shape in _SHAPES)
    path = capture(tmp_path, [("p", p, False), ("q", q, False), ("b", start, False)], body, tensor(_SHAPES[2], "f32"))
    module = parse_mlir_file(path)
    assert lower_bf16_matmul_f32acc(module) == 1
    module.verify()
    (answer,) = evaluate(module, [p, q, start])
    np.testing.assert_array_equal(answer, p @ q + start)


def test_a_closed_range_that_starts_at_zero_is_read(tmp_path):
    path = capture(
        tmp_path, [("x", _X.astype(np.float32), False)], quantize("%y", "%x", (_M, _K), 1.0, (0, 5)), "tensor<3x5xi8>"
    )
    module = parse_mlir_file(path)
    lower_quant_ext(module)
    (answer,) = evaluate(module, [_X.astype(np.float32)])
    np.testing.assert_array_equal(answer, np.clip(_X, 0, 5))
