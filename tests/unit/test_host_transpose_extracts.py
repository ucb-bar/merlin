from xdsl.dialects.builtin import DenseArrayBase, IndexType, TensorType, bf16, i64
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.dialects.tensor import EmptyOp, ExtractOp
from xdsl.ir import Block

from merlin.compiler.frontend.ir import parse
from merlin.runtime.host_phase import outline_host


def outlined_transpose(*, return_matrix):
    block = Block(arg_types=[TensorType(bf16, [5, 3]), IndexType(), IndexType()])
    matrix, k, n = block.args
    empty = EmptyOp([], TensorType(bf16, [3, 5]))
    transpose = TransposeOp(matrix, empty.tensor, DenseArrayBase.from_list(i64, [1, 0]))
    read = ExtractOp(transpose.res[0], [k, n], bf16)
    outputs = [read.result, transpose.res[0]] if return_matrix else [read.result]
    return parse(outline_host(block.args, outputs, [empty, transpose, read]))


def test_host_load_reads_the_stored_weight_axes():
    module = outlined_transpose(return_matrix=False)
    read, = (op for op in module.walk() if isinstance(op, ExtractOp))
    assert tuple(read.operands) == (read.parent.args[0], read.parent.args[2], read.parent.args[1])
    assert not any(isinstance(op, (TransposeOp, EmptyOp)) for op in module.walk())


def test_observed_transpose_result_is_retained():
    module = outlined_transpose(return_matrix=True)
    transpose, = (op for op in module.walk() if isinstance(op, TransposeOp))
    read, = (op for op in module.walk() if isinstance(op, ExtractOp))
    assert read.tensor is transpose.res[0]
