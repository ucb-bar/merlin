"""Give the matrix products of small floats in a program to the arrays of a device.

A program widens its FP8 numbers before it multiplies them, as in ``matmul(extf(a), extf(b))`` in BF16 or FP32. The array
takes the FP8 numbers themselves and does the widening. So each factor is followed back to its FP8 numbers, over casts and over
anything that only moves them. If both factors have some, the array does the product.

A product is any contraction of two tensors: loops that both factors and the result have are done one after another, and all
others count as rows, columns or the sum. A contraction becomes one call (:mod:`merlin.compiler.interface.product`).
"""

from __future__ import annotations

from xdsl.dialects import func
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, StringAttr, TensorType, f32, i64
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Operation, Region
from xdsl.ir.affine import AffineDimExpr, AffineMap

from merlin.common.placed_ir import entry_function
from merlin.compiler.discovery import steps as read
from merlin.compiler.interface import operation as placed
from merlin.compiler.interface.product import Product
from merlin.compiler.normalize.factors import Factors
from merlin.compiler.normalize.reshape import kind_of, reshaped, shape_of
from merlin.contracts.isa.realize import Device

from .outlined import insert


def _sources(op):
    """The tensors with numbers that an operation reads."""
    return [value for value in op.operands if isinstance(value.type, TensorType)
            and not (isinstance(value.owner, Operation) and value.owner.name in ("tensor.empty", "linalg.fill"))]


class _Products(Factors):
    def __init__(self, module, design, offer):
        super().__init__(entry_function(module).body.block, placed.ELEMENTS[offer.element])
        self.module, self.design, self.offer, self.result = module, design, offer, placed.ELEMENTS[offer.result]
        self.rows = []

    def found(self):
        for op in list(self.block.ops):
            maps = self.contraction(op)
            if maps is not None and all(map(self.is_stored, op.operands[:2])):
                yield op, maps

    def run(self):
        for op, maps in self.found():
            transposed = self.layout(op.operands[1], maps)
            product = self.matrices(op, maps, transposed=transposed)
            self.finish(op, product.restore(self.whole(product, transposed, op)))
        return self.rows

    def layout(self, value, maps):
        """Should the second factor come transposed? The way that the arrays read it is best for a tensor that the program only
        converts, since that happens before the model runs. A tensor that the program computes stays as it lies, if the device can
        turn it."""
        first, *other = self.offer.layouts
        if not other or any(not isinstance(entry, AffineDimExpr) for amap in maps for entry in amap.results):
            return first
        value, loops = self.before_transposes(self.stored(value), [entry.position for entry in maps[1].results])
        while isinstance(value.owner, Operation):
            sources = [] if isinstance(value.owner, func.CallOp) else _sources(value.owner)
            if len(sources) != 1:
                return loops[-1] not in {entry.position for entry in maps[2].results}
            value, = sources
        return first

    def whole(self, product, transposed, op):
        """One call for all matrix products of a contraction."""
        step = Product(product.sizes, transposed, (self.offer.element, self.offer.result), self.offer.operation)
        takes, gives = step.types()
        factors = [reshaped(self.add, value, kind.get_shape()) for value, kind in zip((product.a, product.b), takes, strict=True)]
        site, none = op.attributes.get("prov.region_id"), DenseArrayBase.from_list(i64, [])
        self.rows.append({"site": site.data if isinstance(site, StringAttr) else op.name, "unit": self.design.name, **step.record()})
        return self.add(insert(self.module, factors, gives, lambda: Region(placed.body(step)), {
            "unit": StringAttr(self.design.name), "sites": ArrayAttr([]), "resident": none, "resident_results": none,
            **placed.attributes(step)}))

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


def place_products(module, designs, admitted):
    """Replace the products of numbers that one of these designs multiplies by calls. ``admitted(design, operation)`` says which
    operations may be used. Returns a description of each call."""
    rows = []
    for design in designs:
        try:
            for offer in Device(design, lambda name, design=design, **more: admitted(design, name, **more)).products:
                rows += _Products(module, design, offer).run()
        finally:
            read.forget()
    return rows


def refused_products(module, designs, admitted):
    """The contractions that one of these designs does and its compiler does not accept, each with the design and the operation."""
    rows = []
    for design in designs:
        try:
            for offer in Device(design).products:
                if not admitted(design, offer.operation):
                    rows += [(op, design, offer.operation) for op, _ in _Products(module, design, offer).found()]
        finally:
            read.forget()
    return rows


__all__ = ["place_products", "refused_products"]
