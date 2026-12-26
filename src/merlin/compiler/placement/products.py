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

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import FloatAttr, StringAttr, TensorType, f32
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block
from xdsl.ir.affine import AffineDimExpr, AffineMap

from merlin.common.placed_ir import PLACEMENT, entry_function
from merlin.compiler.discovery import steps as read
from merlin.compiler.interface import operation as placed
from merlin.compiler.normalize.factors import Factors
from merlin.compiler.normalize.reshape import kind_of, reshaped, shape_of


def _tile_of(design, admitted):
    """The mapping and the signature of the tile that multiplies plain FP8 numbers, or None."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    found = [(name, one) for name, one in virtual_tile_signatures(design).items()
             if one.element in placed.LARGEST and one.result in placed.ELEMENTS and not one.block_scaled
             and (admitted is None or admitted(name))]
    return max(found, key=lambda pair: pair[1].seeded, default=None)


class _Products(Factors):
    def __init__(self, module, design, mapping, signature):
        super().__init__(entry_function(module).body.block, placed.ELEMENTS[signature.element])
        self.module, self.design, self.mapping, self.signature = module, design, mapping, signature
        self.result = placed.ELEMENTS[signature.result]
        self.rows = []

    def run(self):
        for op in list(self.block.ops):
            maps = self.contraction(op)
            if maps is not None and all(map(self.is_stored, op.operands[:2])):
                self.replace(op, maps)
        return self.rows

    # region Tiles

    def replace(self, op, maps):
        product = self.matrices(op, maps, transposed=self.signature.transposed)
        many, m, n, k = product.sizes
        a = reshaped(self.add, product.a, (many * m, k))
        b = reshaped(self.add, product.b, (many * n, k) if self.signature.transposed else (many * k, n))
        total = self.empty(self.result, (many * m, n))
        for one in range(many):
            total = self.multiply(a, b, total, one, (m, n, k), op)
        self.finish(op, product.restore(total))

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
