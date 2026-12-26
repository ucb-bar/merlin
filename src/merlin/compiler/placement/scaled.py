"""Give the matrix products and convolutions of int8 numbers to a device that also scales their sums to int8 in the same operation.

A prepared program has every sum of int8 products as a matrix product (:mod:`merlin.compiler.normalize.factors`). A bias, a relu, a
scale and the rounding to int8 come after it in loops of their own. If the device has an operation for exactly these steps
(``Device.scaled``), all of them become one call of a placed function (:mod:`merlin.compiler.interface.scaled`).

The scale is a number, or a tensor of FP32 with one for each column. An operation that takes such scales gets them and the bias of the
program, which is zero if there is none. A tensor that the program computes, or gets when it runs, is not looked into.

A convolution is a matrix product whose first factor has the windows of an image. The loop that writes them out still says which
number of the image each one is. From there the kernel, the strides, the dilations and the padding are read back, the device
gets the image itself, and that loop goes away. The padding stays on the host if the operation does not take it, and a
convolution that no operation can do remains a matrix product.

The operations have no groups, so a batch of products or a grouped convolution becomes one call for each group.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, prod

import numpy as np
from xdsl.dialects import arith, linalg, tensor
from xdsl.dialects.builtin import (AffineMapAttr, AnyFloat, ArrayAttr, DenseArrayBase, FloatAttr, IntegerAttr, StringAttr, TensorType, i8,
                                   i32, i64)
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.ir import BlockArgument, Operation, Region, SSAValue
from xdsl.ir.affine import AffineDimExpr, AffineExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.common.placed_ir import entry_function
from merlin.compiler.discovery import steps as read
from merlin.compiler.frontend import ir
from merlin.compiler.interface import operation as placed
from merlin.compiler.interface.rounding import Rounding, accepted, product
from merlin.compiler.interface.scaled import Scaled
from merlin.compiler.normalize.canonical import RESHAPES, eliminate_dead
from merlin.compiler.normalize.factors import Factors
from merlin.compiler.normalize.reshape import kind_of, reshaped, shape_of
from merlin.contracts.isa.realize import Device, Offer, is_number

from .operations import ANCHOR, SITE, Refused, _Selection
from .outlined import insert


@dataclass(frozen=True)
class Window:
    """An image and how kernels move over it. ``order`` has the axes of ``source`` as images, rows, columns and channels, and ``shape``
    the size of these four. ``kernel`` has the sizes that the program sums over, in its order, and ``places`` says which of them
    are the rows, the columns and the channels of a kernel."""
    source: SSAValue
    order: tuple[int, ...]
    shape: tuple[int, int, int, int]
    kernel: tuple[int, ...]
    places: tuple[tuple[int, ...], ...]
    strides: tuple[int, int]
    dilations: tuple[int, int]
    pads: tuple[int, int, int, int]


@dataclass(frozen=True)
class Match:
    """What an operation of the device does for a product. ``last`` is the loop that rounds to int8, and ``parts`` has the axes of its
    result as parts of those of the sums. ``swapped`` says that the device multiplies the transposed factors in the other order.
    ``bias`` is a number or a tensor, and which axes of the sums it has. ``scales`` is the same for a tensor of scales."""
    step: Scaled
    last: Operation
    parts: list
    swapped: bool
    window: Window | None
    bias: tuple | None
    scales: tuple | None


def _after(offer):
    """What an operation does with its sums, as steps on int32 numbers."""
    names = ["sum", *(["bias"] if "add" in offer.kinds else []), *(["zero"] if "max" in offer.kinds else []), "scale"]
    return Offer(offer.operation, offer.kinds[1:], tuple((name, ()) for name in names),
                 ((names.index("zero"), 0.0),) if "zero" in names else (), (), ("i32", offer.elements[1]), (), None, (), True,
                 rounding=offer.rounding)


def _regrouped(axes, shape):
    """The same numbers in the same order with the axes of another shape, or None. An axis is a list of parts of the original axes:
    (axis, distance between two steps, size)."""
    waiting, found = [part for axis in axes for part in axis], []
    for size in shape:
        found.append([])
        while size > 1:
            axis, distance, own = waiting.pop(0) if waiting else (None, 1, 0)
            if own > size and own % size == 0:
                waiting.insert(0, (axis, distance, own // size))
                distance, own = distance * (own // size), size
            elif own == 0 or size % own:
                return None
            found[-1].append((axis, distance, own))
            size //= own
    return found


def _whole(parts, shape):
    """The axes of ``shape`` that these parts make, or None if one of them is not whole."""
    joined = []
    for axis, distance, size in parts:
        if joined and joined[-1][:2] == (axis, distance * size):
            size *= joined.pop()[2]
        joined.append((axis, distance, size))
    return None if any((distance, size) != (1, shape[axis]) for axis, distance, size in joined) else [axis for axis, *_ in joined]


def _factors(entry, loops):
    """{loop: factor} for an index that is a sum of loops, each times a factor, or None."""
    found = {loop: entry.eval([int(loop == one) for one in range(loops)], []) for loop in sorted(read.axes_of(entry))}
    total = sum((AffineExpr.dimension(loop) * factor for loop, factor in found.items()), AffineExpr.constant(0))
    return found if entry.simplify(loops, 0) == total.simplify(loops, 0) else None


def _unpadded(value):
    """(tensor, zeros before each axis, zeros after it) if ``value`` is a tensor with zeros around it, or None."""
    op = value.owner
    if not isinstance(op, tensor.InsertSliceOp) or op.offsets or op.sizes or op.strides or read.number(op.dest) != 0 or (
            {*op.static_strides.get_values()} != {1} or tuple(op.static_sizes.get_values()) != shape_of(op.source)):
        return None
    before = op.static_offsets.get_values()
    return op.source, before, [
        whole - start - size for whole, start, size in zip(shape_of(value), before, shape_of(op.source), strict=True)]


class _Steps(_Selection):
    """Reads the steps after a product. Its scale can be several factors in a row. If the design only accepts equal results, one factor has
    to give the same ones as all of them. This is compared for every sum up to the one from which on both only give -128 or 127, unless
    that is larger than ``most``."""
    most = 1 << 22

    def scaled(self, offer, value, free, limited):
        """(integer, scale, the factors of the program) for a scaled sum, or None. The scale is a number, or what a loop reads from a
        tensor. Behind a tensor, a program can still multiply by 1, which is a quantization with the scale 1."""
        value, steps = read.scaling(value, limited)
        if all(number == 1 for _, number in steps) and not isinstance(value, BlockArgument) and value.owner.name == "arith.mulf":
            for whole, scale in (value.owner.operands, value.owner.operands[::-1]):
                whole, scale = read.unshifted(whole), read.source(scale)
                if not isinstance(whole, BlockArgument) and whole.owner.name == "arith.sitofp" and isinstance(scale, BlockArgument):
                    return read.whole(whole), scale, {}
        if isinstance(value, BlockArgument) or value.owner.name != "arith.sitofp":
            return None
        if offer.rounding is None and [name for name, _ in steps] != ["mul"]:
            if (factor := float(abs(product(steps)))) * self.most < 130:
                return None
            most = ceil(130 / factor)
            steps = [("mul", read.one_scale(steps, np.arange(-most, most + 1)))]
            if None in steps[0]:
                return None
        return read.whole(value), float(product(steps)), {"program": Rounding("even", (tuple(steps),))}


class _Sums(Factors):
    """The products of a program, and what a device that scales them to int8 does for each."""

    def __init__(self, module, design, device):
        super().__init__(entry_function(module).body.block, i8)
        self.module, self.design = module, design
        self.offers = sorted(
            (offer for offer in device.scaled if offer.elements == ("i8", "i8")), key=lambda offer: offer.kinds[0] == "matmul")
        after = {offer.kinds[1:]: _after(offer) for offer in self.offers}
        device.chains = sorted(after.values(), key=lambda offer: -len(offer.kinds))
        self.reader = _Steps(module, device, design.name)
        self.added, self.rows = [], []

    def products(self):
        return [op for op in self.block.ops if ir.integer_contraction(op)] if self.offers else []

    def run(self):
        for op in self.products():
            try:
                match = self.match(op)
            except Refused:
                continue
            self.place(op, match)
        if self.rows:
            eliminate_dead(entry_function(self.module))
        return self.rows

    def add(self, op):
        self.added.append(op)
        return super().add(op)

    def filled(self, number, kind, shape):
        constant = self.add(arith.ConstantOp((FloatAttr if isinstance(kind, AnyFloat) else IntegerAttr)(number, kind)))
        return self.add(tensor.SplatOp(constant, [], TensorType(kind, shape)))

    # region Reading a program

    def match(self, op):
        """What the device does for a product. The program stays as it is. Raises ``Refused`` with the reason if there is nothing."""
        self.added, self.reader.terms = [], {}
        try:
            total, parts, last = self.ending(op)
            kinds, bias, steps, scales = self.scaling(op, total)
        finally:
            for one in reversed(self.added):
                Rewriter.erase_op(one)
        *_, rows, columns = range(len(shape := shape_of(op.results[0])))
        first, second = self.windows(op.operands[0], False), self.windows(op.operands[1], True)
        swapped = bool(second) and not first
        if axes := {axis for one in (bias, scales) if one is not None for axis in one[1]} & {rows, columns}:
            if len(axes) == 2:
                raise Refused("its bias or its scale is not one number for each column")
            swapped = axes == {rows}
        rows, columns, inside = *((columns, rows) if swapped else (rows, columns)), shape_of(op.operands[0])[-1]
        reason = f"no operation does {', '.join(kinds)} after a product of this shape"
        offers = [offer for offer in self.offers if offer.per_channel == (scales is not None)]
        if scales is not None:
            if not offers:
                raise Refused("no single number scales its sums")
            if bias is None and not any(offer.kinds[1:] == kinds for offer in offers):
                kinds, bias = ("add", *kinds), (0, ())
        for offer in offers:
            if offer.kinds[1:] != kinds:
                continue
            if bias is not None and offer.bias != (found := "i32" if is_number(bias[0]) else str(kind_of(bias[0]))):
                reason = f"its bias is {found} and not {offer.bias}"
                continue
            if scales is not None and not offer.spans(known := read.numbers(scales[0]) or ()):
                reason = f"its scales are from {min(known):g} to {max(known):g}, and the design has scales from 0 to {offer.scale.max:g}"
                continue
            if (rounding := accepted(offer, "even", steps)) is None:
                reason = f"the design does not accept the scale {float(product(steps[0])):g} with this rounding" if steps else (
                    "the design does not accept this rounding")
                continue
            step = Scaled(offer.operation, offer.kinds, (shape[rows], inside), (inside, shape[columns]), rounding[0], offer.elements,
                          offer.bias, **rounding[1])
            for window in [None] if offer.kinds[0] == "matmul" else second if swapped else first:
                if window is not None:
                    down, right, channels = (prod(window.kernel[place] for place in places) for places in window.places)
                    step = replace(step, first=(*window.shape[:3], channels), second=(down, right, channels, shape[columns]),
                                   strides=window.strides, dilations=window.dilations, pads=window.pads)
                    if prod(step.result[:3]) != shape[rows] or not offer.fits(step.kernel, step.strides, step.dilations, step.pads):
                        continue
                if ANCHOR not in last.attributes or step.types()[1] == [last.results[0].type]:
                    return Match(step, last, parts, swapped, window, bias, scales)
        raise Refused(reason)

    def ending(self, op):
        """The loops after a product up to the one that rounds to int8, as loops on the sums in their own shape, also if the program moves
        them in between. Returns their result, and the loop of the program that rounds with the axes of its result as parts of
        those of the sums."""
        total = value = op.results[0]
        shape = shape_of(total)
        axes = [[(axis, 1, size)] if size > 1 else [] for axis, size in enumerate(shape)]
        self.point = InsertPoint.at_end(self.block)
        while kind_of(value) != self.element:
            if value.uses.get_length() != 1:
                raise Refused("several steps read its sums")
            user = next(iter(value.uses)).operation
            if user.name in RESHAPES:
                axes = _regrouped(axes, shape_of(user.results[0]))
            elif user.name == "linalg.transpose":
                axes = [axes[axis] for axis in user.permutation.get_values()]
            elif user.name == "linalg.generic" and read.is_elementwise(user) and len(user.results) == 1:
                total = self.on_sums(user, value, total, axes, shape)
            else:
                raise Refused("its sums are not scaled to int8")
            if axes is None:
                raise Refused("its sums are reshaped before they are scaled")
            value = user.results[0]
        return total, axes, value.owner

    def on_sums(self, loop, value, total, axes, shape):
        """The same loop with ``total``, which has the numbers of ``value`` in the shape of the sums."""
        *maps, whole = (amap.data for amap in loop.indexing_maps)
        if whole != AffineMap.identity(len(axes)) or any(inner.name == "linalg.index" for inner in loop.regions[0].block.ops):
            raise Refused("its sums are not scaled one by one")
        inputs, reads = [], []
        for operand, amap in zip(loop.inputs, maps, strict=True):
            own = [*range(len(shape))]
            if operand is value and amap == whole:
                inputs.append(total)
            elif (number := read.number(operand)) is not None:
                inputs.append(self.filled(number, kind_of(operand), shape))
            else:
                entries = [entry for entry, size in zip(amap.results, shape_of(operand), strict=True) if size > 1]
                own = _whole([part for entry in entries for part in axes[entry.position]], shape) if operand is not value and all(
                    isinstance(entry, AffineDimExpr) for entry in entries) else None
                if own is None:
                    raise Refused("a step after it reads numbers that do not belong to whole rows or columns")
                inputs.append(reshaped(self.add, operand, [shape[axis] for axis in own]))
            reads.append(AffineMap(len(shape), 0, tuple(map(AffineDimExpr, own))))
        kind = TensorType(kind_of(loop.results[0]), shape)
        return self.add(linalg.GenericOp(
            inputs, [self.empty(kind.element_type, shape)], loop.regions[0].clone(),
            [AffineMapAttr(amap) for amap in (*reads, AffineMap.identity(len(shape)))],
            [IteratorTypeAttr(IteratorType.PARALLEL)] * len(shape), [kind]))

    def scaling(self, op, total):
        """The steps that compute ``total`` from the sums: their names, the bias, if there is one, the factors of the program
        (:class:`merlin.compiler.interface.rounding.Rounding`), and None or a tensor of scales with the axes of the sums that it has."""
        value = total.owner.regions[0].block.last_op.operands[0]
        sums = op.results[0], tuple(range(len(shape_of(total))))
        if (found := self.reader.chain(value)) is not None:
            kinds, (term, *others), bias = found.offer.kinds, found.arguments, None
            if "add" in kinds:
                term, bias = sorted((term, others[0]), key=lambda one: _operand(one) != sums)
                bias = (bias, ()) if is_number(bias) else _operand(bias)
            if _operand(term) == sums and (bias is None) == ("add" not in kinds):
                return kinds, bias, *((found.program.steps, None) if is_number(others[-1]) else ((), _operand(others[-1])))
        rounded = read.rounded_to_int8(value)
        raise Refused("its sums are not rounded to the nearest int8" if rounded is None else "no single number scales its sums"
                      if read.scaled_integer(rounded[0]) is None else "the design has no operation with the steps after it")

    def windows(self, value, swapped):
        """The image that a factor has the windows of, once with its padding left to the device and once as it is, if a loop of the host
        writes them out. The factor has a row for each window or, if it is ``swapped``, a column."""
        shape = shape_of(value)
        value = _before_reshapes(value)
        op = value.owner
        if not isinstance(op, linalg.GenericOp) or not read.is_elementwise(op) or len(op.inputs) != 1 or (
                op.regions[0].block.last_op.operands[0] is not op.regions[0].block.args[0]):
            return []
        (reads, whole), sizes = (amap.data for amap in op.indexing_maps), shape_of(value)
        own = _regrouped([[(loop, 1, size)] if size > 1 else [] for loop, size in enumerate(sizes)], shape)
        if whole != AffineMap.identity(len(sizes)) or own is None or any(size != sizes[loop] for axis in own for loop, _, size in axis):
            return []
        *groups, moved, summed = ([loop for loop, *_ in axis] for axis in own)
        moved, summed, groups = *((summed, moved) if swapped else (moved, summed)), [loop for axis in groups for loop in axis]
        source, = op.inputs
        images, moving, channels = [], [], []
        for axis, (entry, size) in enumerate(zip(reads.results, shape_of(source), strict=True)):
            if (factors := _factors(entry, reads.num_dims)) is None:
                return []
            place, down, group = ([loop for loop in among if loop in factors] for among in (moved, summed, groups))
            if max(map(len, (place, down, group))) > 1 or place and group:
                return []
            covers = prod(sizes[loop] for loop in (*place, *down, *group)) == size and all(factors[loop] == 1 for loop in (*place, *down))
            if group:
                if not covers or factors[group[0]] != prod(sizes[loop] for loop in down):
                    return []
                channels.insert(0, (axis, place, down))
            elif covers and not (place and down):
                (channels if down else images).append((axis, place, down))
            else:
                moving.append((axis, place, down, factors))
        if len(moving) == 1 and len(images) > 1:
            moving = sorted([(*images.pop(), {}), *moving], key=lambda one: one[0])
        first = len(groups)
        channels[first:] = sorted(channels[first:], key=lambda one: summed.index(one[2][0]))
        axes = [*images, *(one[:3] for one in moving), *channels]
        if not 1 <= len(moving) <= 2 or [loop for _, place, _ in axes for loop in place] != moved or sorted(
                loop for _, _, down in axes for loop in down) != sorted(summed) or len(channels) < first:
            return []
        return list(self.padded(source, images, [None] * (2 - len(moving)) + moving, channels, sizes, summed))

    def padded(self, source, images, moving, channels, sizes, summed):
        """The ways to read these axes of an image. ``moving`` has its rows and its columns, or None for a single row."""
        none = [0] * len(shape_of(source))
        for image, before, after in filter(None, (_unpadded(source), (source, none, none))):
            shape, window = shape_of(image), []
            for one in moving:
                axis, place, down, factors = one or (None, [], [], {})
                size, pads = (1, (0, 0)) if one is None else (shape[axis], (before[axis], after[axis]))
                kernel, dilation = (sizes[down[0]], factors[down[0]]) if down else (1, 1)
                stride = factors.get(place[0], 1) if place else size + sum(pads) - (kernel - 1) * dilation
                window.append((size, stride, dilation, pads, tuple(map(summed.index, down))))
            fixed = [axis for axis, *_ in (*images, *channels)]
            if any(before[axis] or after[axis] for axis in fixed) or any(stride < 1 for _, stride, *_ in window):
                continue
            (rows, columns), strides, dilations, ((top, bottom), (left, right)), places = zip(*window, strict=True)
            yield Window(image, tuple(one[0] for one in (*images, *filter(None, moving), *channels)),
                         (prod(shape[one[0]] for one in images), rows, columns, prod(shape[one[0]] for one in channels)),
                         tuple(sizes[loop] for loop in summed),
                         (*places, tuple(summed.index(loop) for _, _, down in channels for loop in down)), strides, dilations,
                         (top, left, bottom, right))

    # endregion

    # region Building the new program

    def place(self, op, match):
        """Replace a product and what comes after it by calls."""
        self.point = InsertPoint.before(match.last)
        shape, step, window = shape_of(op.results[0]), match.step, match.window
        rank, count = len(shape), prod(shape[:-2])
        matrix = [*range(rank - 2), rank - 1, rank - 2] if match.swapped else [*range(rank)]
        first, second = op.operands[1::-1] if match.swapped else op.operands[:2]
        if window is None:
            first = self.turned(first, shape_of(first), matrix, (count, *step.first))
            second = self.turned(second, shape_of(second), matrix, (count, *step.second))
        else:
            first = self.turned(window.source, shape_of(window.source), window.order, window.shape)
            sizes = count, *((step.second[-1], *window.kernel) if match.swapped else (*window.kernel, step.second[-1]))
            inside = [1 + match.swapped + place for places in window.places for place in places]
            second = self.turned(second, sizes, [0, *inside, 1 if match.swapped else len(sizes) - 1], (count, *step.second))
        operands = [(first, 0 if window is None else 3), (second, 0)]
        for one in filter(None, (match.bias, match.scales)):
            operands.append((self.for_columns(*one, [*range(rank - 2), matrix[-1]], shape), 0))
        total = self.each_group(op, step, operands, count, match.last.attributes.get(ANCHOR))
        parts = [part for axis in match.parts for part in axis]
        layout = sorted(parts, key=lambda part: (matrix.index(part[0]), -part[1]))
        match.last.results[0].replace_all_uses_with(self.turned(
            total, [size for _, _, size in layout], [layout.index(part) for part in parts], shape_of(match.last.results[0])))

    def each_group(self, op, step, operands, count, anchor):
        """One call for each group. ``operands`` has the tensors for all of them, and which axis has the groups. Returns the results one
        after another."""
        results = []
        for group in range(count):
            parts = []
            for (value, axis), kind in zip(operands, step.types()[0], strict=True):
                if count > 1:
                    sizes = [size // count if place == axis else size for place, size in enumerate(shape_of(value))]
                    value = self.add(tensor.ExtractSliceOp.from_static_parameters(
                        value, [group * size if place == axis else 0 for place, size in enumerate(sizes)], sizes))
                parts.append(reshaped(self.add, value, kind.get_shape()))
            results.append(self.call(op, step, parts, anchor))
        if count == 1:
            return results[0]
        whole = TensorType(self.element, (count, *step.result))
        return self.add(tensor.ConcatOp([reshaped(self.add, one, (1, *step.result)) for one in results], 0, whole))

    def call(self, op, step, operands, anchor=None):
        """``anchor`` is the number of a recorded conversion to int8, which the body then has as well."""
        site, none = op.attributes.get(SITE), DenseArrayBase.from_list(i64, [])
        region = Region(placed.body(step))
        if anchor is not None:
            region.block.last_op.operands[0].owner.attributes[ANCHOR] = anchor
        self.rows.append({"site": site.data if isinstance(site, StringAttr) else op.name, "unit": self.design.name, **step.record()})
        return self.add(insert(self.module, operands, step.types()[1], region if anchor is not None else lambda: region, {
            "unit": StringAttr(self.design.name), "sites": ArrayAttr([]), "resident": none, "resident_results": none,
            **placed.attributes(step)}))

    def for_columns(self, value, axes, wanted, shape):
        """A bias or scales with the ``wanted`` axes of the sums."""
        sizes = [shape[axis] for axis in wanted]
        if is_number(value):
            return self.filled(value, i32, sizes)
        value = reshaped(self.add, value, [shape[axis] for axis in axes])
        if [*axes] == [axis for axis in wanted if shape[axis] > 1]:
            return reshaped(self.add, value, sizes)
        places = AffineMap(len(wanted), 0, tuple(AffineDimExpr(wanted.index(axis)) for axis in axes))
        return placed.loop(self.add, [value], [places, AffineMap.identity(len(wanted))], self.empty(kind_of(value), sizes),
                           [IteratorType.PARALLEL] * len(wanted), lambda inside, arguments: arguments[0])

    def turned(self, value, sizes, order, shape):
        """A tensor with its numbers in another order: with axes of these ``sizes``, which are then taken in this ``order``, and at last in
        another shape. If the program has already transposed it from there, that goes away."""
        axes, wanted = ([axis for axis in some if sizes[axis] > 1] for some in (range(len(sizes)), order))
        if axes != wanted:
            value, axes = self.before_transposes(reshaped(self.add, value, [sizes[axis] for axis in axes]), axes, wanted)
        if axes != wanted:
            value = self.transposed(value, [axes.index(axis) for axis in wanted])
        return reshaped(self.add, value, shape)

    # endregion


def _before_reshapes(value):
    while isinstance(value.owner, Operation) and value.owner.name in RESHAPES:
        value = value.owner.operands[0]
    return value


def _operand(term):
    """The tensor that a scalar of a loop comes from, before any reshape, and the axes that the loop reads it at, or None."""
    if not isinstance(term, BlockArgument):
        return None
    loop = term.block.parent_op()
    return _before_reshapes(loop.operands[term.index]), tuple(
        entry.position for entry in loop.indexing_maps.data[term.index].data.results)


def place_scaled(module, designs, admitted):
    """Replace the products and convolutions of int8 numbers that one of these designs scales to int8 by calls. ``admitted(design,
    operation)`` says which operations may be used. Returns a description of each call."""
    rows = []
    for design in designs:
        try:
            rows += _Sums(module, design, Device(design, lambda name, design=design, **more: admitted(design, name, **more))).run()
        finally:
            read.forget()
    return rows


def refused_scaled(module, designs):
    """The products of int8 numbers that are left in a program, for each design that scales such sums: (operation, design, why it does not
    do this one, or None if only its compiler does not accept it)."""
    rows = []
    for design in designs:
        sums = _Sums(module, design, Device(design))
        try:
            for op in sums.products():
                try:
                    rows.append((op, design, sums.match(op) and None))
                except Refused as why:
                    rows.append((op, design, str(why)))
        finally:
            read.forget()
    return rows


__all__ = ["place_scaled", "refused_scaled"]
