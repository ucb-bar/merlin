"""Prove that static matrix views read the same values by tracing their coordinates.

Based on the repeated RHS analysis in merlin-full-model@e7df771e8,
src/merlin/transforms/shared_rhs_views.py. This version also traces pure
elementwise maps over the repeat, including quantization with shared scales.
"""

import math

import numpy as np
from xdsl.dialects import tensor
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir import SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineMap


def matrix_key(value: SSAValue):
    """Equal keys certify equal matrices for all runtime inputs."""
    shape = value.type.get_shape()
    if len(shape) != 2 or min(shape) < 1 or math.prod(shape) > 16384:
        return value
    if not isinstance(value.owner, (tensor.CollapseShapeOp, tensor.ExpandShapeOp, tensor.ExtractSliceOp,
                                    tensor.SplatOp, TransposeOp)):
        return value
    coordinates = np.arange(math.prod(shape), dtype=np.int64)
    return value.type, _source(value, coordinates, iter(range(64)))


def _source(value, coordinates, budget):
    owner = value.owner
    original = (value, coordinates.tobytes())
    if next(budget, None) is None:
        return original
    if isinstance(owner, tensor.SplatOp):
        return owner.operands[0]
    if isinstance(owner, (tensor.CollapseShapeOp, tensor.ExpandShapeOp)):
        source = owner.operands[0]
        a, b = source.type.get_shape(), value.type.get_shape()
        if (source.type.element_type == value.type.element_type and all(n > 0 for n in (*a, *b))
                and math.prod(a) == math.prod(b)):
            return _source(source, coordinates, budget)
    if isinstance(owner, TransposeOp):
        if len(owner.inputs) != 1 or len(owner.outputs) != 1 or len(owner.results) != 1:
            return original
        src = owner.inputs[0]
        if not isinstance(src.type, TensorType) or owner.outputs[0].type != value.type:
            return original
        shape = src.type.get_shape()
        output_shape = value.type.get_shape()
        permutation = tuple(owner.permutation.get_values())
        body = owner.body.block
        if (len(body.args) != 2 or len(body.ops) != 1 or not isinstance(body.last_op, YieldOp)
                or tuple(body.last_op.operands) != (body.args[0],)
                or any(n < 1 for n in (*shape, *output_shape))
                or sorted(permutation) != list(range(len(shape)))
                or output_shape != tuple(shape[axis] for axis in permutation)):
            return original
        output = np.unravel_index(coordinates, output_shape)
        source = tuple(output[permutation.index(axis)] for axis in range(len(shape)))
        return _source(src, np.ravel_multi_index(source, shape), budget)
    if isinstance(owner, tensor.ExtractSliceOp) and not (owner.offsets or owner.sizes or owner.strides):
        source = owner.source
        sizes = tuple(owner.static_sizes.get_values())
        shape = source.type.get_shape()
        if sizes == value.type.get_shape() and len(sizes) == len(shape) and min((*sizes, *shape)) > 0:
            offsets = owner.static_offsets.get_values()
            strides = owner.static_strides.get_values()
            indices = tuple(o + i * s for i, o, s in zip(np.unravel_index(coordinates, sizes), offsets, strides,
                                                         strict=True))
            if all((indices[i] >= 0).all() and (indices[i] < n).all() for i, n in enumerate(shape)):
                return _source(source, np.ravel_multi_index(indices, shape), budget)
    if not isinstance(owner, GenericOp) or owner.library_call is not None:
        return original
    if len(owner.results) != 1 or len(owner.outputs) != 1 or len(owner.body.blocks) != 1:
        return original
    shape = value.type.get_shape()
    maps = [m.data for m in owner.indexing_maps]
    args = tuple(owner.body.block.args)
    if (any(n < 1 for n in shape) or len(maps) != len(owner.inputs) + 1 or len(args) != len(maps) or args[-1].uses
            or owner.outputs[0].type != value.type or len(owner.iterator_types) != len(shape)
            or maps[-1] != AffineMap.identity(len(shape))
            or any(it.data.value != "parallel" for it in owner.iterator_types)
            or any(op.regions or not (op.name.startswith(("arith.", "math.")) or op.name == "linalg.yield")
                   for op in owner.body.block.ops)):
        return original
    positions = np.unravel_index(coordinates, shape)
    inputs = []
    for operand, mapping in zip(owner.inputs, maps[:-1], strict=True):
        if not isinstance(operand.type, TensorType) or mapping.num_dims != len(shape) or mapping.num_symbols or any(
            not isinstance(e, (AffineConstantExpr, AffineDimExpr)) for e in mapping.results
        ):
            return original
        indices = tuple(positions[e.position] if isinstance(e, AffineDimExpr) else np.full_like(coordinates, e.value)
                        for e in mapping.results)
        source_shape = operand.type.get_shape()
        if len(indices) != len(source_shape) or any(
            not ((index >= 0).all() and (index < n).all()) for index, n in zip(indices, source_shape, strict=True)
        ):
            return original
        flat = np.ravel_multi_index(indices, source_shape) if indices else np.zeros_like(coordinates)
        inputs.append(_source(operand, flat, budget))
    # The scalar body is the same operation in both views. Only its input coordinates vary.
    return owner, tuple(inputs)
