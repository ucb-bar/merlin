"""Recognize equivalent affine convolution access maps without sampling equivalence."""

import pytest
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineExpr, AffineMap

from merlin.compiler.discovery.convolution_window import match
from merlin.compiler.frontend import ir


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
