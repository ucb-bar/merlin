"""A program moved to a device gives the numbers it gave before, or stays where it was.

The device here computes exactly what the statement says (:func:`captured_program.device_calls`), and the
expected numbers come from numpy on the values, so anything a statement cannot hold shows up as a wrong
answer. Square matrices matter: a transpose that is lost leaves every shape as it was.
"""

from __future__ import annotations

import numpy as np
import pytest
from captured_program import (
    capture,
    contraction,
    dequantize,
    device_calls,
    matmul,
    quantize,
    tensor,
    transpose,
)
from fake_quant_layer import Oracle
from logical_device_target import install

from merlin.frontends.linalg_mlir import parse_mlir_file
from merlin.llvmlower import device_shim
from merlin.llvmlower.device_offload import rewrite_groups_to_device
from merlin.llvmlower.passes_xdsl import lower_quant_ext
from merlin.llvmlower.whole_program import WholeProgramError, whole_program_buffer
from merlin.runtime.linalg_numpy import evaluate
from merlin.system import offload

_SQUARE = (4, 4, 4)
_SIZES = [pytest.param((4, 4, 4), id="square"), pytest.param((3, 5, 4), id="rectangular")]


@pytest.fixture
def route(tmp_path, monkeypatch):
    install(monkeypatch)
    monkeypatch.setattr(device_shim, "kernel_abi_for", lambda _: device_shim.KernelAbi("kernel", version=2))

    def run(arguments, body: str, result: str):
        """``(numbers, calls made, why nothing moved)`` of the program after the device rewrite."""
        path = capture(tmp_path, arguments, body, result)
        module = parse_mlir_file(path)
        stored = {index for index, (_name, _array, kept) in enumerate(arguments) if kept}
        rewrite = rewrite_groups_to_device(
            module, "synthetic", select=lambda _: True, oracle=Oracle(), weight_args=stored, capture=path
        )
        lower_quant_ext(module)
        module.verify()
        (answer,) = evaluate(module, [array for _, array, _ in arguments], calls=device_calls(rewrite.entries))
        return answer, rewrite.moved, " ".join(why for _name, why in rewrite.skipped)

    return run


def _codes(*shape, seed=0):
    return np.random.default_rng([seed, *shape]).integers(-20, 21, shape).astype(np.int8)


def _wide(value):
    return value.astype(np.int64)


@pytest.mark.parametrize("sizes", _SIZES)
def test_a_stored_left_operand_reaches_the_device_and_comes_back_the_right_way_round(route, sizes):
    m, k, n = sizes
    w, x = _codes(n, k), _codes(k, m, seed=1)
    body = contraction("%w", "%x", ((n, k), (k, m), (n, m)), loops="m, n, k")
    answer, moved, why = route([("w", w, True), ("x", x, False)], body, tensor((n, m), "i32"))
    assert moved == 1, why
    np.testing.assert_array_equal(answer, _wide(w) @ _wide(x))


def _layer(sizes, *, before="", x="%xd", w="%wd", after="", closing="%mm", out=None, stored=(5, 4), bounds=(-128, 127)):
    m, k, n = sizes
    return (
        dequantize("%xd", "%x", stored_x(sizes, x), 0.5)
        + dequantize("%wd", "%w", stored_w(sizes, w), 0.25)
        + before
        + matmul(x, w, ((m, k), (k, n), (m, n)))
        + after
        + quantize("%y", closing, out or (m, n), 4.0, bounds)
    )


def stored_x(sizes, name):
    return sizes[1::-1] if name == "%xt" else sizes[:2]


def stored_w(sizes, name):
    return sizes[:0:-1] if name == "%wt" else sizes[1:]


def _readout(accumulator, bounds=(-128, 127), factor=1.0):
    return np.clip(np.rint(accumulator * 0.125 * factor / 4.0), *bounds).astype(np.int8)


@pytest.mark.parametrize("sizes", _SIZES)
@pytest.mark.parametrize("stored", [True, False], ids=["stored weight", "two activations"])
def test_a_transpose_after_a_dequantize_is_kept(route, sizes, stored):
    m, k, n = sizes
    x, w = _codes(k, m), _codes(n, k, seed=1)
    turned = transpose("%xt", "%xd", (k, m)) + transpose("%wt", "%wd", (n, k))
    body = _layer(sizes, before=turned, x="%xt", w="%wt")
    answer, moved, why = route([("w", w, stored), ("x", x, False)], body, tensor((m, n), "i8"))
    assert moved == 1, why
    np.testing.assert_array_equal(answer, _readout(_wide(x).T @ _wide(w).T))


@pytest.mark.parametrize("sizes", _SIZES)
def test_a_transpose_before_the_closing_quantize_is_kept(route, sizes):
    m, k, n = sizes
    x, w = _codes(m, k), _codes(k, n, seed=1)
    body = _layer(sizes, after=transpose("%mt", "%mm", (m, n)), closing="%mt", out=(n, m))
    answer, moved, why = route([("w", w, True), ("x", x, False)], body, tensor((n, m), "i8"))
    assert moved == 1, why
    np.testing.assert_array_equal(answer, _readout(_wide(x) @ _wide(w)).T)


def test_a_slice_after_a_dequantize_is_kept(route):
    x, w = _codes(3, 9), _codes(5, 4, seed=1)
    body = (
        dequantize("%xd", "%x", (3, 9), 0.5)
        + dequantize("%wd", "%w", (5, 4), 0.25)
        + "  %cut = tensor.extract_slice %xd[0, 2] [3, 5] [1, 1] : tensor<3x9xf32> to tensor<3x5xf32>\n"
        + matmul("%cut", "%wd", ((3, 5), (5, 4), (3, 4)))
        + quantize("%y", "%mm", (3, 4), 4.0)
    )
    answer, moved, why = route([("w", w, True), ("x", x, False)], body, "tensor<3x4xi8>")
    assert moved == 1, why
    np.testing.assert_array_equal(answer, _readout(_wide(x[:, 2:7]) @ _wide(w)))


_MAPS = {
    "lhs": (("(k, m)", "(k, n)", "(m, n)"), lambda x, w: x.T @ w),
    "rhs": (("(m, k)", "(n, k)", "(m, n)"), lambda x, w: x @ w.T),
    "out": (("(m, k)", "(k, n)", "(n, m)"), lambda x, w: (x @ w).T),
}


@pytest.mark.parametrize("which", _MAPS)
def test_a_transpose_stated_by_an_index_map_is_not_lost(route, which):
    maps, expected = _MAPS[which]
    x, w = _codes(4, 4), _codes(4, 4, seed=1)
    body = contraction("%x", "%w", ((4, 4),) * 3, maps=maps)
    answer, _moved, _why = route([("w", w, True), ("x", x, False)], body, "tensor<4x4xi32>")
    np.testing.assert_array_equal(answer, expected(_wide(x), _wide(w)))


_BODIES = {
    "zero point": (
        "    %z = arith.constant 3 : i32\n    %c = arith.subi %lx, %z : i32\n    %term = arith.muli %c, %rx : i32",
        lambda x, w: (x - 3) @ w,
    ),
    "doubled": (
        "    %p = arith.muli %lx, %rx : i32\n    %term = arith.addi %p, %p : i32",
        lambda x, w: 2 * (x @ w),
    ),
}


@pytest.mark.parametrize("name", _BODIES)
def test_a_body_that_is_not_a_plain_product_keeps_its_meaning(route, name):
    text, expected = _BODIES[name]
    x, w = _codes(3, 5), _codes(5, 4, seed=1)
    body = contraction("%x", "%w", ((3, 5), (5, 4), (3, 4)), body=text)
    answer, _moved, _why = route([("w", w, True), ("x", x, False)], body, "tensor<3x4xi32>")
    np.testing.assert_array_equal(answer, expected(_wide(x), _wide(w)))


@pytest.mark.parametrize("widen", [("extui", "extsi"), ("extsi", "extui")])
def test_unsigned_operands_are_not_handed_to_a_signed_unit(route, widen):
    x, w = _codes(3, 5), _codes(5, 4, seed=1)
    body = contraction("%x", "%w", ((3, 5), (5, 4), (3, 4)), widen=widen)
    answer, _moved, _why = route([("w", w, True), ("x", x, False)], body, "tensor<3x4xi32>")
    left, right = (
        _wide(value.view(np.uint8) if kind == "extui" else value) for value, kind in zip((x, w), widen, strict=True)
    )
    np.testing.assert_array_equal(answer, left @ right)


@pytest.mark.parametrize("bounds", [(-3, 2), (0, 5), (-127, 127), (5, 9)])
def test_a_narrower_closing_range_is_kept(route, bounds):
    x, w = np.full((3, 5), -128, np.int8), np.full((5, 4), 127, np.int8)
    x[0] = 127
    answer, moved, why = route([("w", w, True), ("x", x, False)], _layer((3, 5, 4), bounds=bounds), "tensor<3x4xi8>")
    assert moved == 1, why
    np.testing.assert_array_equal(answer, _readout(_wide(x) @ _wide(w), bounds))


_STATEMENTS = {
    "as stated": (_layer(_SQUARE), None),
    "stored weight transposed": (_layer(_SQUARE, before=transpose("%wt", "%wd", (4, 4)), w="%wt"), None),
    "stored weight on the left": (_layer(_SQUARE, x="%wd", w="%xd"), "transposed"),
    "activation transposed": (_layer(_SQUARE, before=transpose("%xt", "%xd", (4, 4)), x="%xt"), "transposed"),
    "result transposed": (_layer(_SQUARE, after=transpose("%mt", "%mm", (4, 4)), closing="%mt"), "transposed"),
    "narrower closing range": (_layer(_SQUARE, bounds=(-127, 127)), "clamps"),
}


@pytest.mark.parametrize("name", _STATEMENTS)
def test_a_command_buffer_states_a_layer_as_it_is_or_refuses_it(tmp_path, monkeypatch, name):
    # No command names a transpose or bounds, and square matrices give a lost one the right shapes.
    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))
    body, refusal = _STATEMENTS[name]
    arguments = [("w", _codes(4, 4), True), ("x", _codes(4, 4, seed=1), False)]
    path = capture(tmp_path, arguments, body, tensor((4, 4), "i8"))
    manifest = {"0": {"kind": "weight", "weight": "w"}, "1": {"kind": "input", "name": "x"}}
    options = dict(weight_args=(0,), oracle=Oracle(), manifest=manifest, capture=path, open_model=True)
    if refusal is None:
        assert whole_program_buffer(parse_mlir_file(path), "synthetic", **options)["commands"]
    else:
        with pytest.raises(WholeProgramError, match=refusal):
            whole_program_buffer(parse_mlir_file(path), "synthetic", **options)


def test_a_factor_beside_the_readouts_scales_is_refused_by_name(route):
    x, w = _codes(3, 5), _codes(5, 4, seed=1)
    halve = """  %he = tensor.empty() : tensor<3x4xf32>
  %h = linalg.generic {indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<3x4xf32>) outs(%he : tensor<3x4xf32>) {
  ^bb0(%p: f32, %o: f32):
    %half = arith.constant 5.000000e-01 : f32
    %q = arith.mulf %p, %half : f32
    linalg.yield %q : f32
  } -> tensor<3x4xf32>
"""
    answer, moved, why = route(
        [("w", w, True), ("x", x, False)], _layer((3, 5, 4), after=halve, closing="%h"), "tensor<3x4xi8>"
    )
    assert moved == 0 and "factor" in why
    np.testing.assert_array_equal(answer, _readout(_wide(x) @ _wide(w), factor=0.5))
