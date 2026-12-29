"""Fold single-use, immutable argument concatenations into session linking."""

from dataclasses import dataclass

import numpy as np
from xdsl.dialects import tensor
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, TensorType
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.weights import STORED


@dataclass(frozen=True)
class WeightPack:
    """Indices refer to the captured signature, before compaction and after layout binding."""

    sources: tuple[int, ...]
    axis: int
    shape: tuple[int, ...]

    def __post_init__(self):
        if (type(self.axis) is not int or not 0 <= self.axis < len(self.shape)
                or any(type(size) is not int or size < 0 for size in self.shape)):
            raise ValueError("weight packing requires a static shape and a valid axis")

    def bind(self, read):
        values = [read(i) for i in self.sources]
        if any(v.dtype != values[0].dtype for v in values):
            raise ValueError("packed weight storage types differ")
        packed = np.concatenate(values, axis=self.axis)
        if packed.shape != self.shape:
            raise ValueError("packed weights disagree with the native signature")
        return packed


def bindings(program, packs):
    """Map each physical ABI argument to one stored group or one unchanged input."""
    replacements = {}
    consumed = set()
    for pack in packs:
        if (len(pack.sources) < 2 or len(set(pack.sources)) != len(pack.sources)
                or not consumed.isdisjoint(pack.sources)
                or any(type(i) is not int or not 0 <= i < len(program.arguments)
                       or program.arguments[i].kind not in STORED for i in pack.sources)):
            raise ValueError("weight packs require disjoint stored arguments")
        replacements[pack.sources[0]] = pack
        consumed.update(pack.sources)
    return [(i, replacements.get(i)) for i in range(len(program.arguments))
            if i not in consumed or i in replacements]


def fold_weight_concats(module, program):
    """Rewrite only top-level concats whose inputs have no other uses or live bindings."""
    entry = ir.entry_function(module)
    block = entry.body.block
    args = tuple(block.args)
    if len(args) != len(program.arguments):
        raise ValueError("captured and placed arguments disagree")
    plans = []
    for op in block.ops:
        if not isinstance(op, tensor.ConcatOp) or len(op.operands) < 2:
            continue
        if not all(v.owner is block and v.has_one_use() and program.arguments[v.index].kind in STORED
                   and isinstance(v.type, TensorType) and v.type.has_static_shape() for v in op.operands):
            continue
        axis = op.dim.value.data
        result = op.results[0]
        if not result.type.has_static_shape() or not 0 <= axis < len(result.type.get_shape()):
            continue
        plans.append((op, WeightPack(tuple(v.index for v in op.operands), axis, result.type.get_shape())))
    if not plans:
        return ()
    packs = tuple(pack for _, pack in plans)
    physical = bindings(program, packs)
    attrs = entry.arg_attrs
    for op, pack in plans:
        first = pack.sources[0]
        value = block.insert_arg(op.results[0].type, args[first].index)
        op.results[0].replace_all_uses_with(value)
        Rewriter.erase_op(op)
    for pack in packs:
        for source in pack.sources:
            block.erase_arg(args[source])
    if attrs is not None:
        entry.properties["arg_attrs"] = ArrayAttr(
            attrs.data[i] if pack is None else DictionaryAttr({}) for i, pack in physical
        )
    entry.update_function_type()
    module.verify()
    return packs


def pack_arguments(program, packs, arrays):
    """Bind the compact ABI after the caller has applied its weight layouts."""
    if len(arrays) != len(program.arguments):
        raise ValueError("weight packing requires the original argument list")
    return [arrays[i] if pack is None else pack.bind(arrays.__getitem__) for i, pack in bindings(program, packs)]
