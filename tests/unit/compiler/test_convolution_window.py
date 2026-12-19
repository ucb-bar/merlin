"""A convolution's windows fix its kernel, whatever produced the weight matrix it multiplies."""

from pathlib import Path

from xdsl.dialects import tensor
from xdsl.dialects.builtin import DenseArrayBase, i64
from xdsl.dialects.linalg.ops import TransposeOp

from merlin.compiler.discovery.convolution_window import match
from merlin.compiler.frontend import open_bundle, prepare
from merlin.compiler.normalize import normalize

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "frontend"


def test_the_kernel_shape_comes_from_the_windows_not_from_the_weight_path():
    (program,) = prepare(open_bundle(FIXTURES / "int8"))
    module = normalize(program).module
    product, found = next((op, conv) for op in module.walk() if len(getattr(op, "inputs", ())) == 2
                          and (conv := match(*op.inputs, op.results[0])) is not None)
    # Read the same weight matrix through an exact copy: the product is the same convolution.
    weights = product.inputs[1]
    empty = tensor.EmptyOp([], weights.type)
    copy = TransposeOp(weights, empty.results[0], DenseArrayBase.from_list(i64, [0, 1]), weights.type)
    product.parent.insert_ops_before([empty, copy], product)
    product.operands[1] = copy.results[0]
    again = match(*product.inputs, product.results[0])
    assert again is not None and (again.window, again.filters) == (found.window, found.filters)
    assert again.weights is copy.results[0] and again.weight_permutation is None
