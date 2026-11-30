"""Fold a proved unit-stride NCHW convolution into a packed signed-byte dot."""

from merlin.compiler.frontend import ir
from merlin.contracts.arithmetic import signed_dot_derivation
from xdsl.dialects import arith, equivalence, tensor
from xdsl.dialects.builtin import AffineMapAttr, TensorType, i8, i32
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.rewriter import Rewriter


def _generic(op, maps, loops):
    return (
        isinstance(op, GenericOp)
        and len(op.outputs) == len(op.results) == 1
        and len(op.inputs) + 1 == len(maps)
        and op.outputs[0].type == op.results[0].type
        and all(isinstance(v.type, TensorType) for v in [*op.inputs, *op.outputs])
        and [a.type for a in op.body.block.args] == [v.type.element_type for v in [*op.inputs, *op.outputs]]
        and [m.data for m in op.indexing_maps] == maps
        and [i.data.value for i in op.iterator_types] == loops
    )


def _signed_extension(value):
    owner = value.owner
    identity = AffineMap.identity(4)
    if not _generic(owner, [identity, identity], ["parallel"] * 4):
        return None
    source = owner.inputs[0]
    if (
        ir.element_type(value.type) != "i32"
        or ir.element_type(source.type) != "i8"
        or value.type.get_shape() != source.type.get_shape()
    ):
        return None
    block = owner.body.block
    body = list(block.ops)
    if (
        [op.name for op in body] == ["arith.extsi", "linalg.yield"]
        and list(body[0].operands) == [block.args[0]]
        and list(body[1].operands) == list(body[0].results)
    ):
        return source
    return None


def _conv(op):
    if not isinstance(op, GenericOp) or len(op.inputs) != 2:
        return None
    batch, channel, row, col, kchan, ky, kx = map(AffineExpr.dimension, range(7))
    maps = [
        AffineMap(7, 0, terms)
        for terms in [
            (batch, kchan, row + ky, col + kx),
            (channel, kchan, ky, kx),
            (batch, channel, row, col),
        ]
    ]
    if not _generic(op, maps, ["parallel"] * 4 + ["reduction"] * 3):
        return None
    if not ir.is_zero_splat(op.outputs[0]) or ir.element_type(op.outputs[0].type) != "i32":
        return None
    block = op.body.block
    body = list(block.ops)
    if (
        [op.name for op in body] != ["arith.muli", "arith.addi", "linalg.yield"]
        or any(op.overflow_flags.data for op in body[:2])
        or set(body[0].operands) != set(block.args[:2])
        or set(body[1].operands) != {block.args[2], body[0].result}
        or list(body[2].operands) != [body[1].result]
    ):
        return None
    pad = op.inputs[0].owner
    w = _signed_extension(op.inputs[1])
    if (
        w is None
        or not isinstance(pad, tensor.InsertSliceOp)
        or not ir.is_zero_splat(pad.dest)
        or any((pad.offsets, pad.sizes, pad.strides))
    ):
        return None
    x = _signed_extension(pad.source)
    if x is None:
        return None
    dims = [v.type.get_shape() for v in (x, w, pad.dest, op.outputs[0])]
    if any(len(s) != 4 or min(s) < 1 for s in dims):
        return None
    (n, c, h, width), (co, wc, kh, kw), (pn, pc, ph, pw), (on, oc, oh, ow) = dims
    offs = tuple(pad.static_offsets.get_values())
    if (
        n != pn
        or c != pc
        or c != wc
        or n != on
        or co != oc
        or oh != ph - kh + 1
        or ow != pw - kw + 1
        or len(offs) != 4
        or offs[:2] != (0, 0)
        or min(offs) < 0
        or offs[2] + h > ph
        or offs[3] + width > pw
        or tuple(pad.static_sizes.get_values()) != dims[0]
        or tuple(pad.static_strides.get_values()) != (1, 1, 1, 1)
    ):
        return None
    return op.inputs[0], w, oh, ow, (n, c, h, width), (co, wc, kh, kw), offs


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
    exits = design.software.get("readout_bindings", {}).get(mapping, {})
    if not any(design.numerics["readouts"][name]["steps"] == [] for name in exits):
        return source, proofs

    for index, op in enumerate(list(ir.entry_function(module).body.block.ops)):
        candidate = _conv(op)
        if candidate is None:
            continue
        padded, weight, oh, ow, image_shape, filter_shape, offsets = candidate
        _, c, kh, kw = filter_shape
        proof = signed_dot_derivation(design, mapping, c * kh * kw)
        if proof is None:
            continue
        body, dot, result = _packed(padded, weight, oh, ow)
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
        proofs.append(
            {
                "op": index,
                "mapping": mapping,
                "dot": proof,
                "input_nchw": list(image_shape),
                "filter_oihw": list(filter_shape),
                "output_hw": [oh, ow],
                "padding_offset": list(offsets[2:]),
                "padded_hw": list(padded.type.get_shape()[2:]),
                "reduction_order": ["channel", "kernel_row", "kernel_column"],
            }
        )
    module.verify()
    return ir.print_generic(module), proofs
