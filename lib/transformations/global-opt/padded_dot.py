"""Fold a proved unit-stride NCHW convolution into a packed signed-byte dot."""

from merlin.compiler.discovery.padded_dot import has_raw_readout, padded_dot_matches
from merlin.compiler.frontend import ir
from xdsl.dialects import arith, equivalence, tensor
from xdsl.dialects.builtin import AffineMapAttr, TensorType, i8, i32
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.rewriter import Rewriter


def _gather(source, output_type, indices):
    # The output is indexed identically, so its shape defines the iteration domain.
    rank = len(output_type.get_shape())
    block = Block(arg_types=[source.type.element_type, output_type.element_type])
    result = block.args[0]
    if source.type.element_type != output_type.element_type:
        # The matcher proved each padded i32 input is a sign extension of a byte, or zero.
        narrow = arith.TruncIOp(result, i8)
        block.add_op(narrow)
        result = narrow.result
    block.add_op(YieldOp(result))
    empty = tensor.EmptyOp([], output_type)
    maps = [AffineMap(rank, 0, tuple(indices)), AffineMap.identity(rank)]
    gather = GenericOp(
        [source],
        [empty.tensor],
        Region(block),
        list(map(AffineMapAttr, maps)),
        [IteratorTypeAttr(IteratorType.PARALLEL)] * rank,
        [output_type],
    )
    return empty, gather


def _packed(padded, weight, oh, ow):
    batch, channels, _, _ = padded.type.get_shape()
    filters, _, kh, kw = weight.type.get_shape()
    rows, k = batch * oh * ow, channels * kh * kw
    m, r = map(AffineExpr.dimension, range(2))
    # NCHW and OIHW enumerate channel, kernel row, kernel column in that order.
    lhs_indices = (m // (oh * ow), r // (kh * kw), m // ow % oh + r // kw % kh, m % ow + r % kw)
    lhs_alloc, lhs = _gather(padded, TensorType(i8, [rows, k]), lhs_indices)
    rhs_indices = (r, m // (kh * kw), m // kw % kh, m % kw)
    rhs_alloc, rhs = _gather(weight, TensorType(i8, [k, filters]), rhs_indices)

    result_type = TensorType(i32, [rows, filters])
    zero = arith.ConstantOp.from_int_and_width(0, i32)
    initial = tensor.SplatOp(zero.result, [], result_type)
    block = Block(arg_types=[i8, i8, i32])
    a, b, acc = block.args
    wide_a, wide_b = arith.ExtSIOp(a, i32), arith.ExtSIOp(b, i32)
    product = arith.MuliOp(wide_a, wide_b)
    total = arith.AddiOp(product, acc)
    block.add_ops([wide_a, wide_b, product, total, YieldOp(total)])
    i, j, r = map(AffineExpr.dimension, range(3))
    maps = [AffineMapAttr(AffineMap(3, 0, idx)) for idx in [(i, r), (r, j), (i, j)]]
    loops = [IteratorType.PARALLEL, IteratorType.PARALLEL, IteratorType.REDUCTION]
    dot = GenericOp(
        [lhs.results[0], rhs.results[0]],
        [initial.result],
        Region(block),
        maps,
        list(map(IteratorTypeAttr, loops)),
        [result_type],
    )

    n, f, y, x = map(AffineExpr.dimension, range(4))
    unpack_alloc, unpack = _gather(
        dot.results[0], TensorType(i32, [batch, filters, oh, ow]), (n * (oh * ow) + y * ow + x, f)
    )
    return [lhs_alloc, lhs, rhs_alloc, rhs, zero, initial, dot, unpack_alloc, unpack], dot, unpack.results[0]


def transform(design, source, mapping, *, as_graph=False):
    """Return verified tensor IR and one witness record per rewritten direct convolution."""
    module = ir.parse(source)
    module.verify()
    proofs = []
    if not has_raw_readout(design, mapping):
        return source, proofs

    # Rewriting changes block iteration and shifts subsequent site indices.
    matches = list(padded_dot_matches(design, module, [mapping]))
    for match in matches:
        op = match.operation
        body, dot, result = _packed(match.padded, match.weight, *match.output_hw)
        dot.attributes.update({k: v for k, v in op.attributes.items() if k.startswith("prov.")})
        if as_graph:
            direct = op.clone()
            choices = equivalence.ClassOp(direct.results[0], result)
            graph = equivalence.GraphOp(
                [result.type], Region(Block([direct, *body, choices, equivalence.YieldOp(choices.result)]))
            )
            Rewriter.replace_op(op, graph)
        else:
            Rewriter.replace_op(op, body, new_results=[result])
        proofs.append(match.proof)
    module.verify()
    return ir.print_generic(module), proofs
