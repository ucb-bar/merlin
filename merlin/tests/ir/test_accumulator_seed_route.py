"""A contraction's starting accumulator value survives the move to a device, or the move is refused.

A device kernel computes the product alone. A captured integer layer adds its bias as the starting value of
the accumulator, so a route that forgets that value builds, links, runs and answers with the bias missing.
"""

from __future__ import annotations

import numpy as np
import pytest
from fake_quant_layer import Oracle
from xdsl.dialects import arith
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, impl_external, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import TypedPtr

from merlin.common import mlir_query as mq
from merlin.llvmlower.device_offload import rewrite_contractions_to_device, rewrite_groups_to_device

_DEVICE = "synthetic"
_TAG = '{prov.accumulator_init = "int32_seed"}'


def _seeded(tag: str) -> str:
    """``seed + x @ w`` in i32, the form an integer capture gives a layer with a bias."""
    return f"""builtin.module {{
  func.func @forward(%x: tensor<4x8xi8>, %w: tensor<8x16xi8>, %seed: tensor<4x16xi32>) -> tensor<4x16xi32> {{
    %out = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
        affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel", "reduction"]}}
        ins(%x, %w : tensor<4x8xi8>, tensor<8x16xi8>) outs(%seed : tensor<4x16xi32>) attrs = {tag} {{
    ^bb0(%a: i8, %b: i8, %acc: i32):
      %ax = arith.extsi %a : i8 to i32
      %bx = arith.extsi %b : i8 to i32
      %p = arith.muli %ax, %bx : i32
      %s = arith.addi %p, %acc : i32
      linalg.yield %s : i32
    }} -> tensor<4x16xi32>
    func.return %out : tensor<4x16xi32>
  }}
}}"""


def _shaped(values: np.ndarray) -> ShapedArray:
    return ShapedArray(TypedPtr.new_int32(values.reshape(-1).tolist()), list(values.shape))


@register_impls
class _Device(InterpreterFunctions):
    """A kernel that computes the product it was asked for and never reads its destination."""

    @impl(arith.ExtSIOp)
    def widen(self, _interpreter, _op, args):
        return args

    @impl_external("merlin_dev_synthetic_0")
    def product(self, _interpreter, _op, args):
        lhs, rhs = (np.array(list(a.data), dtype=np.int64).reshape(a.shape) for a in args[:2])
        return (_shaped(lhs @ rhs),)


def _run(module, *arrays: np.ndarray) -> np.ndarray:
    interpreter = Interpreter(module)
    for functions in (ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(), _Device()):
        interpreter.register_implementations(functions)
    (out,) = interpreter.call_op("forward", tuple(_shaped(a) for a in arrays))
    return np.array(list(out.data)).reshape(out.shape)


def _route(module, **options):
    return rewrite_groups_to_device(
        module, _DEVICE, oracle=Oracle(), weight_args={1}, select=lambda _shape: True, **options
    )


def _inputs() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [
        rng.integers(-128, 128, (4, 8)),
        rng.integers(-128, 128, (8, 16)),
        rng.integers(-(2**20), 2**20, (4, 16)),
    ]


def test_a_routed_integer_contraction_still_adds_its_starting_value():
    arrays = _inputs()
    original = _run(mq.parse(_seeded(_TAG)), *arrays)
    module = mq.parse(_seeded(_TAG))
    rewrite = _route(module)
    assert rewrite.moved == 1, rewrite.skipped
    module.verify()
    np.testing.assert_array_equal(_run(module, *arrays), original)


def test_an_unrecognised_starting_value_keeps_the_contraction_on_the_host():
    arrays = _inputs()
    module = mq.parse(_seeded("{}"))
    original = _run(mq.parse(_seeded("{}")), *arrays)
    rewrite = _route(module)
    assert rewrite.moved == 0
    assert any("starting value" in why for _name, why in rewrite.skipped)
    np.testing.assert_array_equal(_run(module, *arrays), original)
    with pytest.raises(ValueError, match="starting value"):
        _route(module, require_complete_groups=True)


def _requantized_layer(start: str) -> str:
    """quantize(start + dq(x) @ dq(w)), with the model's float input put on the integer grid first."""
    grid = "quant_min = -128 : i64, quant_max = 127 : i64"
    return f"""builtin.module {{
  func.func @forward(%x: tensor<4x8xf32>, %w: tensor<8x16xi8>) -> tensor<4x16xi8> {{
    %s = arith.constant dense<5.000000e-01> : tensor<f32>
    %z = arith.constant dense<0> : tensor<i64>
    %start = arith.constant {start} : f32
    %xq = "quant_ext.quantize_per_tensor"(%x, %s, %z) <{{{grid}, output_dtype = "int8"}}>
        : (tensor<4x8xf32>, tensor<f32>, tensor<i64>) -> tensor<4x8xi8>
    %xd = "quant_ext.dequantize_per_tensor"(%xq, %s, %z) <{{{grid}}}>
        : (tensor<4x8xi8>, tensor<f32>, tensor<i64>) -> tensor<4x8xf32>
    %wd = "quant_ext.dequantize_per_tensor"(%w, %s, %z) <{{{grid}}}>
        : (tensor<8x16xi8>, tensor<f32>, tensor<i64>) -> tensor<8x16xf32>
    %e = tensor.empty() : tensor<4x16xf32>
    %f = linalg.fill ins(%start : f32) outs(%e : tensor<4x16xf32>) -> tensor<4x16xf32>
    %mm = linalg.matmul ins(%xd, %wd : tensor<4x8xf32>, tensor<8x16xf32>)
        outs(%f : tensor<4x16xf32>) -> tensor<4x16xf32>
    %out = "quant_ext.quantize_per_tensor"(%mm, %s, %z) <{{{grid}, output_dtype = "int8"}}>
        : (tensor<4x16xf32>, tensor<f32>, tensor<i64>) -> tensor<4x16xi8>
    func.return %out : tensor<4x16xi8>
  }}
}}"""


def test_a_starting_value_inside_a_device_readout_is_refused_by_name():
    # The readout rounds and clamps on the device, so adding the value to the call's result is a different program.
    assert _route(mq.parse(_requantized_layer("0.0"))).moved == 1
    rewrite = _route(mq.parse(_requantized_layer("1.0")))
    assert rewrite.moved == 0
    assert any("starting value" in why for _name, why in rewrite.skipped)


def test_a_command_buffer_refuses_a_starting_value_it_cannot_state(monkeypatch):
    from merlin.llvmlower import whole_program as WP
    from merlin.system import offload

    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))

    def buffer(start):
        return WP.whole_program_buffer(
            mq.parse(_requantized_layer(start)),
            _DEVICE,
            weight_args=(1,),
            oracle=Oracle(),
            manifest={"0": {"kind": "input", "name": "x"}, "1": {"kind": "weight", "weight": "w"}},
        )

    assert buffer("0.0")
    with pytest.raises(WP.WholeProgramError, match="starting value"):
        buffer("1.0")


def test_the_contraction_route_leaves_a_seeded_contraction_on_the_host(monkeypatch):
    from merlin.system import offload

    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))
    module = mq.parse(_seeded(_TAG))
    assert rewrite_contractions_to_device(module, _DEVICE, select=lambda _shape: True).moved == 0
    assert mq.op_count(module, "linalg.generic") == 1
