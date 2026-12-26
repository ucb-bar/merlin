"""Legality of packing a signed, zero-padded NCHW convolution into a dot."""

from dataclasses import dataclass

from merlin.compiler.frontend import ir
from merlin.contracts.numerics.arithmetic import signed_dot_derivation
from xdsl.dialects import tensor
from xdsl.dialects.builtin import NoneAttr, TensorType, i32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import SSAValue
from xdsl.ir.affine import AffineExpr, AffineMap


def _generic(op, maps, loops):
    return (
        isinstance(op, GenericOp)
        and len(op.outputs) == len(op.results) == 1
        and len(op.inputs) + 1 == len(maps)
        and op.outputs[0].type == op.results[0].type
        and all(
            isinstance(v.type, TensorType) and isinstance(v.type.encoding, NoneAttr)
            for v in [*op.inputs, *op.outputs]
        )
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
    if not isinstance(op, GenericOp) or len(op.iterator_types) != 7 or len(op.inputs) != 2:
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
    # Sign extension may be hoisted before zero padding or fused into the reduction.
    inline = [step.name for step in body[:2]] == ["arith.extsi", "arith.extsi"]
    operands = block.args[:2]
    if inline:
        if (any(ir.element_type(value.type) != "i8" for value in op.inputs)
                or {step.operands[0] for step in body[:2]} != set(operands)
                or any(step.result.type != i32 for step in body[:2])):
            return None
        operands = [step.result for step in body[:2]]
        body = body[2:]
    if (
        [op.name for op in body] != ["arith.muli", "arith.addi", "linalg.yield"]
        or any(op.overflow_flags.data for op in body[:2])
        or set(body[0].operands) != set(operands)
        or set(body[1].operands) != {block.args[2], body[0].result}
        or list(body[2].operands) != [body[1].result]
    ):
        return None
    pad = op.inputs[0].owner
    w = op.inputs[1] if inline else _signed_extension(op.inputs[1])
    if (
        w is None
        or not isinstance(pad, tensor.InsertSliceOp)
        or not ir.is_zero_splat(pad.dest)
        or any((pad.offsets, pad.sizes, pad.strides))
    ):
        return None
    x = pad.source if inline else _signed_extension(pad.source)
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


def has_raw_readout(design, mapping):
    exits = design.software.get("readout_bindings", {}).get(mapping, {})
    return any(design.numerics["readouts"][name]["steps"] == [] for name in exits)


@dataclass(frozen=True)
class PaddedDotMatch:
    operation: GenericOp
    padded: SSAValue
    weight: SSAValue
    output_hw: tuple[int, int]
    proof: dict


def padded_dot_matches(design, module, mappings):
    """Yield the source operands and witness for each legal (site, mapping) pair."""
    mappings = [mapping for mapping in mappings if has_raw_readout(design, mapping)]
    if not mappings:
        return
    for index, op in enumerate(ir.entry_function(module).body.block.ops):
        candidate = _conv(op)
        if candidate is None:
            continue
        padded, weight, oh, ow, image_shape, filter_shape, offsets = candidate
        _, c, kh, kw = filter_shape
        for mapping in mappings:
            dot = signed_dot_derivation(design, mapping, c * kh * kw)
            if dot is None:
                continue
            proof = {
                "op": index,
                "mapping": mapping,
                "dot": dot,
                "input_nchw": list(image_shape),
                "filter_oihw": list(filter_shape),
                "output_hw": [oh, ow],
                "padding_offset": list(offsets[2:]),
                "padded_hw": list(padded.type.get_shape()[2:]),
                "reduction_order": ["channel", "kernel_row", "kernel_column"],
            }
            yield PaddedDotMatch(op, padded, weight, (oh, ow), proof)


def padded_candidates(design, module):
    """Describe available packings without rewriting or extracting a program."""
    return [
        {"rule": "padded-dot", **match.proof}
        for match in padded_dot_matches(design, module, design.software["mappings"])
    ]
