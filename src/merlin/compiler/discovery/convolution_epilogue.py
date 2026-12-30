"""Recognize an exact per-channel bias and saturating signed-byte convolution exit."""

from dataclasses import dataclass

from xdsl.dialects import builtin
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Operation, SSAValue
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.discovery.contraction import _elementwise_term, _saturating_integer_exit
from merlin.compiler.discovery.convolution_window import reshape_source, transpose_source


@dataclass(frozen=True)
class Epilogue:
    root: GenericOp
    bias: SSAValue
    members: tuple[Operation, ...]


def _consumer(value, name):
    uses = list(value.uses)
    if len(uses) == 1 and uses[0].operation.name == name:
        return uses[0].operation
    return None


def _reshape_consumer(value, shape):
    collapse = _consumer(value, "tensor.collapse_shape")
    if collapse is not None:
        expand = _consumer(collapse.results[0], "tensor.expand_shape")
        if expand is not None and expand.results[0].type.get_shape() == shape:
            if reshape_source(expand.results[0], value.type.get_shape()) is value:
                return expand.results[0], (collapse, expand)
    return None


def epilogue(conv, result):
    """Find a single-use modular channel bias and signed-byte clamp.

    A binary32 conversion at gain one preserves every integer inside the i8
    range. Integers outside it remain at or beyond the same saturation bound.
    """
    if not conv.transpose_output:
        return None
    batch = conv.window.input_shape[0]
    channels = conv.filters
    oh, ow = conv.window.output_spatial
    view = _reshape_consumer(result, (channels, batch, oh, ow))
    if view is None:
        # With a singleton batch, this view has the same row-major layout
        # without the transpose of the channel and batch axes.
        if batch != 1:
            return None
        view = _reshape_consumer(result, (batch, channels, oh, ow))
        if view is None:
            return None
        nchw, chain = view
    else:
        view, chain = view
        transpose = _consumer(view, "linalg.transpose")
        if transpose is None or transpose_source(transpose.results[0], (1, 0, 2, 3)) is not view:
            return None
        nchw = transpose.results[0]
        chain += (transpose,)
    bias_op = _consumer(nchw, "linalg.generic")
    if (bias_op is None or len(bias_op.inputs) != 2 or bias_op.inputs[0] is not nchw
            or len(bias_op.results) != 1 or bias_op.results[0].type != nchw.type
            or [it.data.value for it in bias_op.iterator_types] != ["parallel"] * 4):
        return None
    bias = bias_op.inputs[1]
    identity = AffineMap.identity(4)
    column = AffineMap(4, 0, (AffineExpr.dimension(1),))
    if (bias.type.get_shape() != (channels,) or bias.type.element_type != builtin.i32
            or [attr.data for attr in bias_op.indexing_maps] != [identity, column, identity]):
        return None
    block = bias_op.body.block
    if len(block.ops) != 2:
        return None
    add, end = block.ops
    if (add.name != "arith.addi" or add.overflow_flags.data
            or set(add.operands) != set(block.args[:2]) or end.name != "linalg.yield"
            or list(end.operands) != list(add.results)):
        return None
    transpose = _consumer(bias_op.results[0], "linalg.transpose")
    if transpose is None or transpose_source(transpose.results[0], (0, 2, 3, 1)) is not bias_op.results[0]:
        return None
    short = _reshape_consumer(transpose.results[0], (batch * oh * ow, channels))
    if short is None:
        return None
    short, final_view = short
    narrow = _consumer(short, "linalg.generic")
    if narrow is None:
        return None
    acc = ("arg", "i32")
    term = _elementwise_term(narrow, short, acc)
    if term is None or not _saturating_integer_exit(term, acc, 8):
        return None
    return Epilogue(narrow, bias, (*chain, bias_op, transpose, *final_view, narrow))
