"""Concurrent parsing and host layout lowering must not share implicit regions."""

import sys
from concurrent.futures import ThreadPoolExecutor

from xdsl.dialects import builtin, tensor

from merlin.compiler.frontend import ir
from merlin.runtime.device_calls import _transpose

SOURCE = """builtin.module {
  func.func @dot(%x: tensor<2x2xi32>, %y: tensor<2x2xi32>, %z: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %0 = linalg.matmul ins(%x, %y : tensor<2x2xi32>, tensor<2x2xi32>) outs(%z : tensor<2x2xi32>) -> tensor<2x2xi32>
    func.return %0 : tensor<2x2xi32>
  }
}"""


def _build(i):
    if i % 2:
        ir.parse(SOURCE).verify()
    else:
        x = tensor.EmptyOp([], builtin.TensorType(builtin.i32, (2, 3)))
        ops, _ = _transpose(x.tensor, (1, 0))
        ops[1].verify()


def test_named_regions_can_be_built_while_parsing():
    interval = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.00001)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(_build, range(128)))
    finally:
        sys.setswitchinterval(interval)
