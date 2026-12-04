"""Fold a private three-axis transpose into the indices of a scalar read."""
from xdsl.dialects.builtin import DenseArrayBase, IndexType, TensorType, i32, i64
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.dialects.tensor import EmptyOp, ExtractOp
from xdsl.ir import Block, Region

from merlin.compiler.normalize.weights import fold_extract_permutations


def example():
    source, permuted = TensorType(i32, (2, 3, 4)), TensorType(i32, (4, 2, 3))
    args = [source, IndexType(), IndexType(), IndexType()]
    body = Block(arg_types=args)
    empty = EmptyOp([], permuted)
    transpose = TransposeOp(body.args[0], empty.tensor, DenseArrayBase.from_list(i64, [2, 0, 1]), permuted)
    read = ExtractOp(transpose.results[0], list(body.args[1:]), i32)
    body.add_ops([empty, transpose, read, ReturnOp(read.result)])
    function = FuncOp.from_region("read", args, [i32], Region(body))
    function.verify()
    assert fold_extract_permutations(function) == 1
    function.verify()
    assert list(read.operands) == [body.args[i] for i in (0, 2, 3, 1)]
    return function


if __name__ == "__main__":
    print(example())
