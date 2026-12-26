"""Cut the matrix products of a program into the tiles that a device multiplies.

A program widens its FP8 numbers before it multiplies them, as in ``matmul(extf(a), extf(b))`` in BF16 or FP32. The array
takes the FP8 numbers themselves and does the widening. So each factor is followed back to its FP8 numbers, over casts and over
anything that only moves them. If both factors have some, the product becomes calls of the tile that the design declares, and the
arithmetic of this tile (:mod:`merlin.compiler.lower.quant.tile_body`) replaces the one of the program. Tiles that are not full
are filled up with zeros.

A product is any contraction of two tensors: loops that both factors and the result have are done one after another, and all
others count as rows, columns or the sum. A longer sum than a tile has goes on in the next tile if that can start from a partial
sum. Otherwise the partial sums are added up afterwards.

Tiles that share their weights follow each other, so that a compiler can keep the weights on the device.
"""

from __future__ import annotations

from math import prod

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import AnyFloat, FloatAttr, StringAttr, TensorType, f32
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block, BlockArgument, Operation
from xdsl.ir.affine import AffineDimExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.common.placed_ir import PLACEMENT, entry_function
from merlin.compiler.discovery import steps as read
from merlin.compiler.interface import operation as placed
from merlin.compiler.normalize.canonical import RESHAPES

from .reshape import kind_of, reshaped, shape_of

SLICES = {"tensor.extract_slice", "tensor.insert_slice", "tensor.concat"}


def _tile_of(design, admitted):
    """The mapping and the signature of the tile that multiplies plain FP8 numbers, or None."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    found = [(name, one) for name, one in virtual_tile_signatures(design).items()
             if one.element in placed.LARGEST and one.result in placed.ELEMENTS and not one.block_scaled
             and (admitted is None or admitted(name))]
    return max(found, key=lambda pair: pair[1].seeded, default=None)


class _Products:
    def __init__(self, module, design, mapping, signature):
        self.module, self.design, self.mapping, self.signature = module, design, mapping, signature
        self.block = entry_function(module).body.block
        self.element, self.result = placed.ELEMENTS[signature.element], placed.ELEMENTS[signature.result]
        self.known, self.made, self.rows = {}, {}, []
        self.point = None

    def run(self):
        for op in list(self.block.ops):
            found = self.contraction(op)
            if found is None or not all(map(self.is_stored, op.operands[:2])):
                continue
            factors = [self.stored(value) for value in op.operands[:2]]
            self.point = InsertPoint.before(op)
            self.replace(op, factors, *found)
        return self.rows

    # region Factors

    def contraction(self, op):
        """The index maps of a sum of products of two tensors, or None."""
        if op.name not in ("linalg.generic", "linalg.matmul", "linalg.batch_matmul") or len(op.operands) != 3 or len(op.results) != 1:
            return None
        if not isinstance(kind_of(op.results[0]), AnyFloat):
            return None
        if op.name == "linalg.batch_matmul" and "indexing_maps" not in op.properties:
            maps = [AffineMap(4, 0, tuple(AffineDimExpr(axis) for axis in axes)) for axes in ((0, 1, 3), (0, 3, 2), (0, 1, 2))]
        else:
            maps = [amap.data for amap in op.properties["indexing_maps"]]
        if any(not isinstance(entry, AffineDimExpr) for amap in maps for entry in amap.results):
            return None
        if op.name == "linalg.generic":
            inside = op.regions[0].block
            kept = {entry.position for entry in maps[-1].results}
            found = None if read.is_elementwise(op) else read.combined(inside.last_op.operands[0], inside.args[-1])
            if found is None or found[0] != "add" or read.contraction_of(found[1], kept) is None:
                return None
        return (maps,)

    def ending(self, op):
        """What a loop returns before the last casts that make it wider."""
        value = op.regions[0].block.last_op.operands[0]
        while not isinstance(value, BlockArgument) and value.owner.name == "arith.extf":
            value = value.owner.operands[0]
        return value

    def is_stored(self, value):
        """Are these numbers of the format that the array multiplies, only moved and made wider?"""
        if kind_of(value) == self.element or read.number(value) == 0:
            return True
        if value not in self.known:
            op, own = value.owner, False
            if isinstance(op, Operation):
                if op.name in RESHAPES or op.name in SLICES:
                    own = all(self.is_stored(operand) for operand in op.operands if isinstance(operand.type, TensorType))
                elif op.name == "linalg.transpose":
                    own = self.is_stored(op.operands[0])
                elif op.name == "linalg.generic" and read.is_elementwise(op) and len(op.results) == 1:
                    end = self.ending(op)
                    own = self.is_stored(op.operands[end.index]) if isinstance(end, BlockArgument) else end.type == self.element
            self.known[value] = own
        return self.known[value]

    def stored(self, value):
        """The same numbers as a tensor of that format."""
        if kind_of(value) == self.element:
            return value
        if value not in self.made:
            shape, op = shape_of(value), value.owner
            kind = TensorType(self.element, shape)
            operands = [] if read.number(value) == 0 or op.name == "linalg.generic" else [
                self.stored(operand) if isinstance(operand.type, TensorType) else operand
                for operand in (op.operands[:1] if op.name == "linalg.transpose" else op.operands)]
            self.point = InsertPoint.before(op) if isinstance(op, Operation) else InsertPoint.at_start(self.block)
            if read.number(value) == 0:
                self.made[value] = self.zeros(shape)
            elif op.name == "linalg.transpose":
                self.made[value] = self.add(linalg.TransposeOp(operands[0], self.empty(self.element, shape), op.permutation, kind))
            elif op.name == "linalg.generic":
                self.made[value] = self.shortened(op, kind)
            else:
                self.made[value] = self.add(type(op).create(operands=operands, result_types=[kind], properties=dict(op.properties)))
        return self.made[value]

    def shortened(self, op, kind):
        """A loop without the casts at its end."""
        end, maps = self.ending(op), [amap.data for amap in op.indexing_maps]
        inputs, inside = list(op.inputs), op.regions[0].block
        if isinstance(end, BlockArgument):
            if maps[end.index] == maps[-1]:
                return self.stored(inputs[end.index])
            inputs, maps = [self.stored(inputs[end.index])], [maps[end.index], maps[-1]]
            self.point = InsertPoint.before(op)

        def compute(block, arguments):
            if isinstance(end, BlockArgument):
                return arguments[0]
            needed, pending = set(), [end.owner]
            while pending:
                one = pending.pop()
                needed.add(one)
                pending += [operand.owner for operand in one.operands if not isinstance(operand, BlockArgument)]
            values = dict(zip(inside.args, arguments, strict=True))
            block.add_ops([one.clone(values) for one in inside.ops if one in needed])
            return values[end]

        return placed.loop(self.add, inputs, maps, self.empty(self.element, kind.get_shape()),
                           [IteratorType.PARALLEL] * maps[0].num_dims, compute)

    # endregion

    # region Tiles

    def add(self, op):
        Rewriter.insert_op(op, self.point)
        return op.results[0]

    def empty(self, element, shape):
        return self.add(tensor.EmptyOp([], TensorType(element, shape)))

    def zeros(self, shape, element=None):
        element = element or self.element
        zero = self.add(arith.ConstantOp(FloatAttr(0.0, element)))
        return self.add(linalg.FillOp([zero], [self.empty(element, shape)], [TensorType(element, shape)]))

    def arranged(self, value, loops, order):
        """A factor with its axes in this order of loops."""
        while loops != order and isinstance(value.owner, Operation) and value.owner.name == "linalg.transpose":
            taken = value.owner.permutation.get_values()        # a second transpose would often undo this one
            loops = [loops[taken.index(axis)] for axis in range(len(taken))]
            value = value.owner.operands[0]
        if loops != order:
            shape = [shape_of(value)[loops.index(one)] for one in order]
            value = self.add(linalg.TransposeOp(value, self.empty(self.element, shape), _array([loops.index(one) for one in order]),
                                                TensorType(self.element, shape)))
        return value

    def replace(self, op, factors, maps):
        loops = [[entry.position for entry in amap.results] for amap in maps]
        size = {loop: extent for own, value in zip(loops, op.operands) for loop, extent in zip(own, shape_of(value), strict=True)}
        first, second, kept = map(set, loops)
        groups = [[loop for loop in range(maps[0].num_dims) if chosen(loop)] for chosen in (
            lambda loop: loop in first & second & kept, lambda loop: loop in first - second,
            lambda loop: loop in second - first, lambda loop: loop in first & second - kept)]
        batch, rows, columns, summed = groups
        many, m, n, k = (prod(size[loop] for loop in group) for group in groups)
        weights = [columns, summed] if self.signature.transposed else [summed, columns]
        a = self.arranged(factors[0], loops[0], [*batch, *rows, *summed])
        b = self.arranged(factors[1], loops[1], [*batch, *weights[0], *weights[1]])
        a = reshaped(self.add, a, (many * m, k))
        b = reshaped(self.add, b, (many * n, k) if self.signature.transposed else (many * k, n))
        total = self.empty(self.result, (many * m, n))
        for one in range(many):
            total = self.multiply(a, b, total, one, (m, n, k), op)
        order = [*batch, *rows, *columns]
        total = reshaped(self.add, total, [size[loop] for loop in order])
        if order != loops[2]:
            shape = [size[loop] for loop in loops[2]]
            total = self.add(linalg.TransposeOp(total, self.empty(self.result, shape), _array([order.index(loop) for loop in loops[2]]),
                                                TensorType(self.result, shape)))
        self.finish(op, total)

    def multiply(self, a, b, total, one, sizes, op):
        """One matrix product, written into ``total``."""
        (m, n, k), (tm, tn, tk) = sizes, self.signature.mnk
        parts = {}
        for row in range(0, m, tm):
            for step in range(0, k, tk):
                parts[row, step] = self.part(a, one * m, (row, step), (m, k), (tm, tk))
        for column in range(0, n, tn):
            sums = {row: [] for row in range(0, m, tm)}
            for step in range(0, k, tk):
                if self.signature.transposed:
                    weight = self.part(b, one * n, (column, step), (n, k), (tn, tk))
                else:
                    weight = self.part(b, one * k, (step, column), (k, n), (tk, tn))
                for row in sums:
                    seed = sums[row].pop() if self.signature.seeded and sums[row] else None
                    sums[row].append(self.call(parts[row, step], weight, seed, op))
            for row, found in sums.items():
                value = found[0] if len(found) == 1 else self.sum(found)
                size = [min(tm, m - row), min(tn, n - column)]
                if size != [tm, tn]:
                    value = self.add(tensor.ExtractSliceOp.from_static_parameters(value, [0, 0], size))
                total = value if size == list(shape_of(total)) else self.add(
                    tensor.InsertSliceOp.from_static_parameters(value, total, [one * m + row, column], size))
        return total

    def part(self, value, start, offsets, sizes, shape):
        """A tile of the matrix that begins in row ``start`` of ``value``."""
        size = [min(want, whole - offset) for want, whole, offset in zip(shape, sizes, offsets, strict=True)]
        if size != list(shape_of(value)):
            value = self.add(tensor.ExtractSliceOp.from_static_parameters(value, [start + offsets[0], offsets[1]], size))
        if size != list(shape):
            value = self.add(tensor.InsertSliceOp.from_static_parameters(value, self.zeros(shape), [0, 0], size))
        return value

    def call(self, a, b, seed, op):
        from merlin.compiler.interface.tiles import tile_pins

        from .outlined import insert_tile

        pins = {key: StringAttr(value) for key, value in tile_pins(self.design, self.mapping).items()}
        output = TensorType(self.result, self.signature.mnk[:2])
        made = insert_tile(self.module, self.design, self.mapping, [a, b, *([seed] if seed is not None else [])], output, pins)
        self.rows.append({key: value.data for key, value in pins.items()} | {"placement": self.design.name})
        return self.add(made)

    def sum(self, values):
        """The host adds up partial sums, unless the device has an operation for it, which a later pass finds."""
        whole = AffineMap.identity(2)

        def compute(inside, arguments):
            total = placed.cast(inside, arguments[0], f32)
            for value in arguments[1:-1]:
                total = placed.scalar(inside, "add", [total, placed.cast(inside, value, f32)])
            return placed.cast(inside, total, self.result)

        return placed.loop(self.add, values, [whole] * (len(values) + 1), self.empty(self.result, shape_of(values[0])),
                           [IteratorType.PARALLEL] * 2, compute)

    def finish(self, op, total):
        """Add what the product starts from, in the format of the program."""
        kind, start = kind_of(op.results[0]), op.operands[2]
        if read.number(start) != 0 or kind != self.result:
            whole = AffineMap.identity(len(shape_of(total)))
            inputs = [total] if read.number(start) == 0 else [total, start]

            def compute(inside, arguments):
                value = placed.cast(inside, arguments[0], kind if len(inputs) == 1 else f32)
                if len(inputs) == 2:
                    value = placed.scalar(inside, "add", [value, placed.cast(inside, arguments[1], f32)])
                return placed.cast(inside, value, kind)

            total = placed.loop(self.add, inputs, [whole] * (len(inputs) + 1), self.empty(kind, shape_of(total)),
                                [IteratorType.PARALLEL] * whole.num_dims, compute)
        op.results[0].replace_all_uses_with(total)

    # endregion


def _array(values):
    from xdsl.dialects.builtin import DenseArrayBase, i64

    return DenseArrayBase.from_list(i64, values)


def tile_products(module, designs, admitted=None):
    """Replace the products of numbers that one of these designs multiplies by calls of its tile. ``admitted(design, mapping)``
    says which tiles may be used. Returns the pins of each call."""
    rows = []
    for design in designs:
        found = _tile_of(design, None if admitted is None else lambda name, design=design: admitted(design, name))
        if found is not None:
            try:
                rows += _Products(module, design, *found).run()
            finally:
                read.forget()
    return rows


def exact_products(module, designs):
    """A copy of a placed program whose tiles multiply exactly and round each result once.

    The array rounds inside a sum, so a placed product is off by what the hardware costs. This copy leaves that out. What it still
    differs from the program before placement comes from the cutting, from the vector operations and from the order of rounding."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signatures = {design.name: virtual_tile_signatures(design) for design in designs}
    copy = module.clone()
    for function in copy.ops:
        placement = function.attributes.get(PLACEMENT) if isinstance(function, func.FuncOp) else None
        if placement is None or getattr(placement.data.get("kind"), "data", None) != "tile":
            continue
        transposed = signatures[placement.data["unit"].data][placement.data["mapping"].data].transposed
        block = Block(arg_types=function.function_type.inputs.data)
        result, = function.function_type.outputs.data
        wide = TensorType(f32, result.get_shape())

        def add(op):
            block.add_op(op)
            return op.results[0]

        row, column, step = (AffineDimExpr(axis) for axis in range(3))
        maps = [AffineMap(3, 0, axes) for axes in ((row, step), (column, step) if transposed else (step, column), (row, column))]
        whole = [AffineMap.identity(2)] * 2
        zero = add(arith.ConstantOp(FloatAttr(0.0, f32)))
        start = add(linalg.FillOp([zero], [add(tensor.EmptyOp([], wide))], [wide]))
        if len(block.args) == 3:
            start = placed.loop(add, block.args[2:], whole, start, [IteratorType.PARALLEL] * 2,
                                lambda inside, arguments: placed.cast(inside, arguments[0], f32))
        total = placed.loop(
            add, block.args[:2], maps, start, [IteratorType.PARALLEL] * 2 + [IteratorType.REDUCTION],
            lambda inside, arguments: placed.scalar(inside, "add", [arguments[2], placed.scalar(
                inside, "mul", [placed.cast(inside, value, f32) for value in arguments[:2]])]))
        total = placed.loop(add, [total], whole, add(tensor.EmptyOp([], result)), [IteratorType.PARALLEL] * 2,
                            lambda inside, arguments: placed.cast(inside, arguments[0], result.element_type))
        block.add_op(func.ReturnOp(total))
        function.body.detach_block(function.body.block)
        function.body.add_block(block)
    return copy


__all__ = ["exact_products", "tile_products"]
