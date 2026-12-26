"""Give the steps of a program that a device has operations for to these operations.

What the device can do comes from ``operations`` in its ISA view (:class:`merlin.contracts.isa.realize.Device`). The test
generator asks the same class, so a step that it counts as work for the device is placed here.

``select`` goes through the program once. A linalg loop is taken apart into its scalar computations
(:mod:`merlin.compiler.discovery.steps`), and each one that the device can do, alone or by a rule, becomes a call of a placed
function (:mod:`merlin.compiler.interface.operation`). The others stay in loops for the host. This runs after the passes that
fuse and move loops, and a program without any such step does not change.

The device computes in the format of its vector unit, such as BF16. A program often widens such numbers to FP32 for a while. An
FP32 number may be rounded if everything that it is computed from has the format of the device. Other FP32 numbers are left alone.

Integers stay equal. An integer device does several steps in one go, such as a sum, its scale and the rounding to int8, and only
such a whole chain is placed. This happens after the matrix products are placed (``select_integers``), since they take the limit,
the scale and the rounding of their own result.

A design can accept that it rounds and scales a little differently (:mod:`merlin.compiler.interface.rounding`). How a program rounds is
then no reason to leave a step on int8 numbers to the host, and neither is the way it is written: with integers or in FP32, which holds
these sums and products, with a scale or a division, or with an operand that is widened before it is repeated. The placed step
says what the program has, and gives the same numbers with that.

This is also how two int8 tensors with a scale each are added. The operation multiplies one of them by the ratio of the scales, the
tensor with which the sum is closer to the program's. A pair of scales stays on the host if a result could be off by more than the
design accepts, or if the settings of the operation have no room for it.

A quantized network scales int8 numbers in FP32 around every operation and adds a zero point. If that is 0, it is no step. Only
the scales are left: a product has those of both tensors in its own, and a pooling needs none if they take each other back.

The mean of a window is a sum of an image and a loop that divides it. If this loop goes on with the rounded mean, it is split behind it.
Padding that a program writes around an image becomes a part of the pooling, if the added numbers change no result and the device adds
them as well.

Two steps in a row become one if the ISA has an operation for both, such as an exponential after a subtraction, or a conversion
that also multiplies by a power of two.

Left on the host:

- A loop that multiplies two tensors for a sum of products. It is part of a contraction, which the array computes.
- A loop with a single number. To move it to the device costs more than to compute it.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite, prod

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import (AnyFloat, ArrayAttr, DenseArrayBase, DictionaryAttr, FloatAttr, IntegerAttr, IntegerType, StringAttr,
                                   SymbolRefAttr, TensorType, f32, i64)
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import BlockArgument, Operation, Region, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.common.placed_ir import PLACEMENT, entry_function
from merlin.compiler.discovery import steps as read
from merlin.compiler.interface import operation as placed
from merlin.compiler.interface.operation import ELEMENT, GROUP, WHOLE, Step
from merlin.compiler.interface.pooling import COMBINE, Pool, start_of
from merlin.compiler.interface.rounding import Rounding, accepted, cancels, product, shared
from merlin.compiler.normalize.canonical import RESHAPES, pure
from merlin.compiler.normalize.reshape import kind_of, reshaped, shape_of
from merlin.contracts.isa.computations import COMPUTATIONS, CONTRACTIONS, ELEMENTWISE, REDUCTION
from merlin.contracts.isa.realize import COMMUTATIVE, Device, Offer, is_number, nodes

ANCHOR = "prov.int8_conversion"
SITE = "prov.region_id"
MOVES = {*RESHAPES, "tensor.extract_slice", "tensor.insert_slice", "tensor.concat", "linalg.transpose", "linalg.broadcast"}
FROM_INTEGERS = {"arith.sitofp", "arith.uitofp", "arith.bitcast"}
NEUTRAL = {"add": lambda x: x == 0, "mul": lambda x: x == 1, "max": lambda x: x <= -3.38e38, "min": lambda x: x >= 3.38e38}
PARALLEL = IteratorType.PARALLEL


class Refused(Exception):
    """This loop stays as it is."""


@dataclass(frozen=True)
class Host:
    """A scalar operation for the host, with its arguments."""
    op: Operation
    arguments: tuple


@dataclass(frozen=True)
class Held:
    """A tensor whose axes are loops, in order. It is the same for every number of a loop that is missing."""
    value: SSAValue
    loops: tuple[int, ...]


@dataclass(frozen=True)
class Read:
    """The number that a loop could read from this tensor with this index map."""
    value: SSAValue
    amap: AffineMap


@dataclass(frozen=True)
class Chain:
    """Integer steps in a row that one operation of the device does, and how it rounds."""
    offer: Offer
    arguments: tuple
    ties: str = "even"
    program: Rounding | None = None


def _inside(term):
    """Everything that a term is made of."""
    parts = term.arguments if isinstance(term, (Host, Chain)) else term[1:] if isinstance(term, tuple) else ()
    return [term, *(inner for part in parts for inner in _inside(part))]


class _Selection:
    def __init__(self, module, device, unit, block=None):
        self.module, self.device, self.unit = module, device, unit
        self.block = block or entry_function(module).body.block
        self.element = placed.ELEMENTS[device.element] if device.element else None
        self.names = {name for name, row in COMPUTATIONS.items() if row.group == ELEMENTWISE and device.computes(name)}
        self.taken = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
        self.calls = {}         # placed call -> (its step, the site it comes from)
        self.narrowed = {}      # FP32 tensor -> the same numbers in the format of the device
        self.exact = {}         # FP32 tensor -> is it computed only from numbers in the format of the device?
        self.reshaped = {}
        self.rounds = any(offer.rounding for offer in (*device.chains, *device.windows))
        self.op, self.point, self.made, self.reduced, self.terms, self.sizes = None, None, {}, set(), {}, {}

    def run(self):
        loops = [op for op in self.block.ops if op.name in ("linalg.generic", "linalg.reduce") and (
            self.rounds or ANCHOR not in op.attributes)]
        self.waiting = dict.fromkeys(loops)
        # A loop that rounds to a narrow format may contain the limits that a loop before it computes. One that completes a larger
        # computation comes before the loop with its comparison, which would go to the host.
        for op in sorted(loops, key=lambda op: (not _rounds(op), not self.completes(op))):
            self.visit(op)
        for op in list(self.block.ops):
            self.pass_on(op)
        self.remove_unused()
        self.scale()
        self.merge()
        self.remove_unused()
        return self.define()

    def visit(self, op):
        """Give what a loop computes to the device, once. Another loop can need that before its turn."""
        if op not in self.waiting:
            return
        del self.waiting[op]
        before = self.op, self.point, self.made, self.reduced, self.terms, self.sizes
        self.op, self.point, self.made, self.reduced, self.terms = op, InsertPoint.before(op), {}, set(), {}
        try:
            if read.is_elementwise(op):
                if not self.average() and not self.split():
                    self.elementwise()
            elif not self.pooling():
                self.reduction()
        except Refused:
            pass
        finally:
            self.op, self.point, self.made, self.reduced, self.terms, self.sizes = before

    # region Reading a loop

    def completes(self, op):
        """Does it complete a computation of the device, such as lerp, with a comparison from another loop?"""
        if not self.names or not read.is_elementwise(op):
            return False
        return any(read.compares_before(value, stop) and (read.entries(value, stop, among=self.names) or [()])[0]
                   for inner in op.regions[0].block.ops if inner.name.startswith(("arith.", "math."))
                   for value in inner.results for stop in ((), self.start(value)))

    def start(self, value):
        """Where an expression can also start, if it has a part from there on that the device cannot do on its own."""
        start = read.widened(value) if self.names else ()
        return start if start and read.computations(value, start) - self.names else ()

    def maps(self, op):
        """Which loops each operand of ``op`` reads, as index maps."""
        if op.name == "linalg.generic":
            return [amap.data for amap in op.indexing_maps]
        whole = AffineMap.identity(len(shape_of(op.operands[0])))
        gone = set(op.dimensions.get_values())
        kept = AffineMap(whole.num_dims, 0, tuple(entry for i, entry in enumerate(whole.results) if i not in gone))
        size = len(op.operands) - len(op.results)
        return [whole] * size + [kept] * len(op.results)

    def measure(self):
        """The size of each loop with more than one step."""
        sizes = {}
        for value, amap in zip(self.op.operands, self.maps(self.op), strict=True):
            for entry, size in zip(amap.results, shape_of(value) if isinstance(value.type, TensorType) else (), strict=True):
                if isinstance(entry, AffineDimExpr):
                    sizes[entry.position] = size
        self.sizes = {loop: size for loop, size in sorted(sizes.items()) if size > 1}
        if not self.sizes:
            raise Refused("a single number")

    def term(self, value, until=None):
        """What a scalar value is computed from: a number, an argument of a loop, a tuple for the device or :class:`Host`.
        ``until`` is a value before which nothing is given to the device."""
        if (value, until) not in self.terms:        # a value can be read many times
            self.terms[value, until] = self.term_of(value, until)
        return self.terms[value, until]

    def term_of(self, value, until):
        if (number := read.number(value)) is not None:
            return number
        if isinstance(value, BlockArgument):
            return value
        op = value.owner
        until = None if value is until else until
        if until is None and (chain := self.chain(value)) is not None:
            return self.unscaled(chain)
        if op.name in ("linalg.index", "tensor.extract"):
            return Host(op, tuple(self.term(operand) for operand in op.operands[1:]))
        if op.regions or not op.name.startswith(("arith.", "math.")):
            raise Refused(op.name)
        kinds = (f32, self.element)
        floating = all(kind_of(one) in kinds for one in (*op.operands, value))
        if floating and op.name in ("arith.extf", "arith.truncf"):
            return self.term(op.operands[0], until)
        if until is not None:
            return Host(op, tuple(self.term(operand, until) for operand in op.operands))
        if read.conversion_in(op) == "quantize" and isinstance(kind_of(op.operands[0]), AnyFloat):
            return self.quantize(op, value)
        if self.names and kind_of(value) in kinds:
            for stop in filter(None, ((None,), self.compared(op), self.start(value))):
                found, leaves = read.entries(value, stop, among=self.names) or ({}, ())
                if any(kind_of(leaf) not in kinds or not isinstance(leaf, BlockArgument) and leaf not in stop for leaf in leaves):
                    continue
                ways = [self.device.realize(name, *(self.term(leaves[part[0]]) if isinstance(part, tuple) else part
                                                    for part in arguments)) for name, arguments in found.items()]
                if ways := [way for way in ways if way is not None]:
                    return min(ways, key=lambda way: len(nodes(way)))
        name, arguments = read.computation_in(op), tuple(self.term(operand) for operand in op.operands)
        if (floating and name in COMPUTATIONS or name == "dequantize" and self.device.operation(name, *arguments)
                and self.device.operation(name)[0].elements == (str(kind_of(op.operands[0])), str(self.element))):
            if (way := self.device.realize(name, *arguments)) is not None:
                return way
        return Host(op, arguments)

    def compared(self, op):
        """The values that a selection compares and chooses from, if this loop computes them. A limit is such a selection."""
        if op.name != "arith.select" or isinstance(op.operands[0], BlockArgument) or op.operands[0].owner.name != "arith.cmpf":
            return ()
        parts = {part for part in (*op.operands[1:], *op.operands[0].owner.operands) if read.number(part) is None}
        return parts if all(read.source(part) is part for part in parts) else ()

    def quantize(self, op, value):
        """Rounding to a narrow format also limits the numbers to it, so limits right before it are a part of it."""
        source, lowest, highest = read.limited(op.operands[0])
        limit = placed.LARGEST.get(str(kind_of(value)))
        kinds = str(self.element), str(kind_of(value))
        if limit is None or not any(offer.elements == kinds for offer in self.device.operation("quantize", value)):
            return Host(op, (self.term(op.operands[0], source),))
        # Another loop may have computed the number. It is not computed again, unless the loop only widens it.
        known = isinstance(source, BlockArgument) or source.owner.parent is op.parent or (
            source.owner.name == "arith.extf" and isinstance(source.owner.operands[0], BlockArgument))
        return self.device.realize("quantize", self.term(
            source if known and lowest <= -limit and highest >= limit else op.operands[0]))

    def chain(self, value):
        """The longest chain of integer steps that ends with this value and that the device has an operation for. Another operation can
        apply limits to its int8 numbers, such as those of relu6."""
        offers = [offer for offer in self.device.chains if str(kind_of(value)) == offer.elements[1]]
        for offer in offers:
            if (found := self.follow(offer, value)) is not None:
                return found
        limits = [offer for offer in offers if offer.kinds == ("max", "min")] if self.rounds else ()
        if limits and (found := read.rounded(value)) is not None:
            for offer in offers:
                if "quantize" in offer.kinds and (inner := self.follow(offer, value, (found[0], -128))) is not None:
                    return Chain(limits[0], (inner, *map(float, found[1:])))
        return None

    def unscaled(self, chain):
        """The int8 numbers that a chain starts from if it only scales them and takes this back, up to an error that is too small to give
        other numbers. Otherwise the chain, also if the checks look for the rounding of this loop by its mark."""
        if chain.offer.kinds != ("mul", "quantize") or chain.offer.elements != ("i8", "i8") or ANCHOR in self.op.attributes or (
                chain.program is None or len(chain.program.steps[0]) == 1 or not abs(chain.arguments[1] - 1) < 1 / 512):
            return chain
        numbers = chain.arguments[0]
        if isinstance(numbers, BlockArgument):
            loop = numbers.block.parent_op()
            return Read(loop.operands[numbers.index], self.maps(loop)[numbers.index])
        return numbers

    def follow(self, offer, value, rounded=None):
        """An operation on integers with its arguments if it computes this value. If its design accepts another rounding, it takes int8
        numbers in every way that a program can write this (``free``). ``rounded`` has the float before the rounding, and the lowest
        result, if something else applies the limits of the program."""
        if offer.ratio is not None:
            return self.summed(offer, value, rounded)
        after, limit, rounds, free = [], None, {}, offer.rounding is not None and offer.elements[0] == "i8"
        element = placed.ELEMENTS[offer.elements[0]]
        if free and offer.kinds == ("mul", "mul", "quantize") and (found := self.multiplied(offer, value, rounded)) is not None:
            return found
        if offer.kinds == ("max", "min"):
            value, *numbers = read.limits(value)
            return self.complete(offer, (self.leaf(value, element), *numbers), rounds) if all(map(isfinite, numbers)) else None
        for place, name in reversed([*enumerate(offer.kinds)]):
            value = read.whole(value) if free else read.source(value)
            if name == "quantize":
                if (found := rounded or read.rounded_to_int8(value) or (read.saturated(value) if free else None)) is None:
                    return None
                value, limit = found
            elif offer.kinds[place + 1:place + 2] == ("quantize",):
                found = self.scaled(offer, value, free, limit == 0)
                if found is None or limit == 0 and is_number(found[1]) and not found[1] > 0:
                    return None
                value, scale, rounds = found
                after.insert(0, scale)
            elif name == "max" and limit == 0:      # the limit was moved behind a scale, and no design has a negative one
                after.insert(0, limit)
                limit = None
            elif isinstance(value, BlockArgument):
                return None
            elif place == 0:
                arguments = sorted((self.leaf(part, element, free) for part in self.operands(name, value, free)), key=is_number)
                return self.complete(offer, (*arguments, *after), rounds) if limit != 0 else None
            else:
                parts = sorted(self.operands(name, value, free), key=is_number)
                if [*map(is_number, parts)] != [False, True]:
                    return None
                value, number = parts
                after.insert(0, float(number))
        return self.complete(offer, (self.leaf(value, element, free), *after), rounds) if limit != 0 else None

    def pair(self, offer, value, rounded, names):
        """(two tensors, the steps that scale each, those after) if one of these computations takes two int8 tensors that the program has
        scaled, or None."""
        if (found := rounded or read.rounded_to_int8(value)) is None:
            return None
        (value, limit), element = found, placed.ELEMENTS[offer.elements[0]]
        value, both = read.scaling(value, limit == 0)
        if (limit == 0) != ("max" in offer.kinds) or limit == 0 and product(both) < 0 or isinstance(value, BlockArgument) or (
                value.owner.name not in names or kind_of(value) != f32):
            return None
        parts = [read.scaling(part) for part in value.owner.operands]
        if value.owner.name == "arith.subf":
            parts[1][1].append(("mul", -1.0))
        tensors, steps = [self.leaf(part, element, True, before) for part, before in parts], [tuple(part) for _, part in parts]
        if None in tensors or any(map(is_number, tensors)) or not any(steps):
            return None
        return tensors, steps, tuple(both)

    def summed(self, offer, value, rounded=None):
        """The same for an operation that adds two tensors with a scale each. Either one can be the first, which gets the ratio of the
        scales. The one with the smaller error does."""
        if (found := self.pair(offer, value, rounded, ("arith.addf", "arith.subf"))) is None:
            return None
        tensors, steps, both = found
        ways = [(tensors[one], tensors[1 - one], (steps[one], steps[1 - one], *([both] if both else []))) for one in (0, 1)]
        if not (found := [(way[0], one) for one, (*_, rows) in enumerate(ways) if (way := shared(offer, rows))]):
            return None
        first, second, rows = ways[min(found)[1]]
        (ratio, scale), rounds = accepted(offer, "even", rows)
        return self.complete(offer, (first, ratio, second, *(number for _, number in offer.constants), scale), rounds)

    def multiplied(self, offer, value, rounded=None):
        """The same for an operation that multiplies two tensors. Its scale has the ones of both and those of the product."""
        if (found := self.pair(offer, value, rounded, ("arith.mulf",))) is None:
            return None
        tensors, steps, both = found
        scale, rounds = accepted(offer, "even", (*steps, both)) or (None, None)
        return None if scale is None else self.complete(offer, (*tensors, scale), rounds)

    def complete(self, offer, arguments, rounds):
        """The operation with these arguments, unless one is missing, a number is not the one that the operation always has, or it is
        one above 2**24, since a placed function names numbers in FP32."""
        if len(arguments) != len(offer.operands) or None in arguments or all(map(is_number, arguments)) or any(
                is_number(part) and abs(part) > 1 << 24 for part in arguments) or any(
                    arguments[place] != number for place, number in offer.constants):
            return None
        return Chain(offer, arguments, **rounds)

    def operands(self, name, value, free):
        """The two scalars or numbers that this computation takes if ``value`` is one, or nothing. To subtract a number is to add
        another one."""
        found, sign = value.owner.operands, 1
        if name in ("max", "min"):
            kind, *found = read.limit_in(value) or (None,)
            if kind != name:
                return ()
        elif free and name == "add" and value.owner.name in ("arith.subi", "arith.subf") and read.number(found[1]) is not None:
            sign = -1
        elif value.owner.name not in (placed.INTEGERS[name].name, *([f"arith.{name}f"] if free else [])):
            return ()
        elif not free:
            return found
        numbers = [read.number(part) for part in found]
        return tuple(part if number is None else sign * number for part, number in zip(found, numbers, strict=True))

    def scaled(self, offer, value, free, limited):
        """(integer, scale, how a step rounds) for a float that is a scaled integer, or None. With ``free`` it can have several factors.
        ``limited`` is as in :func:`merlin.compiler.discovery.steps.scaling`."""
        value, steps = read.scaling(value, limited) if free else read.scaled_integer(value) or (None, None)
        if free and isinstance(value, BlockArgument) and len(offer.kinds) == 2:
            value = self.leaf(value, placed.ELEMENTS[offer.elements[0]], free, steps)
        rounds = None if value is None else accepted(offer, "even", (tuple(steps),) if free else steps)
        return None if rounds is None else (value, *rounds)

    def leaf(self, value, element, free=False, steps=None):
        """The term for an integer of the type ``element`` that this value is, or None if it is a wider one. If it is scaled in a loop of
        its own before it is repeated, that goes in front of ``steps``, or gives None without them."""
        if isinstance(value, Read):
            return value
        if is_number(value):
            most = 1 << element.width.data - 1
            return float(value) if -most <= value < most and value == int(value) else None
        value = read.unshifted(value)
        while kind_of(value) != element:
            if isinstance(value, BlockArgument) and free:
                loop = value.block.parent_op()
                source = self.integers(loop, value.index, element, steps)
                return None if source is None else Read(source, self.maps(loop)[value.index])
            if isinstance(value, BlockArgument) or value.owner.name not in ("arith.extsi", *(["arith.sitofp"] if free else [])):
                return None
            value = read.unshifted(value.owner.operands[0])
        if self.rounds and not isinstance(value, BlockArgument) and (loop := value.owner.parent_op()) is not self.op and (
                loop is not None and ANCHOR in loop.attributes):
            return Read(loop.results[0], AffineMap.identity(len(shape_of(loop.results[0]))))
        return self.term(value)

    def integers(self, op, place, element, steps=None):
        """A tensor with the integers of this type that an operand of ``op`` has in a wider type, or None. ``steps`` is as in ``leaf``."""
        if isinstance(owner := op.operands[place].owner, Operation):
            self.visit(owner)
        value = op.operands[place]
        owner = value.owner
        if kind_of(value) == element or not isinstance(owner, Operation):
            return value if kind_of(value) == element else None
        if owner.name in RESHAPES and len(owner.operands) == 1 or isinstance(owner, linalg.TransposeOp):
            if (source := self.integers(owner, 0, element, steps)) is None:
                return None
            if owner.name in RESHAPES:
                return self.reshape(source, shape_of(value))
            with self.behind(value):
                return self.turned(source, owner.permutation.get_values())
        if read.is_elementwise(owner) and _plain(self.maps(owner)[-1]) and len(owner.results) == 1:
            inner = owner.regions[0].block.last_op.operands[0]
            if steps is not None:
                inner, steps[:0] = read.scaling(inner)
            while not isinstance(inner, BlockArgument) and inner.owner.name in ("arith.extsi", "arith.sitofp"):
                inner = inner.owner.operands[0]
            if isinstance(inner, BlockArgument) and _plain(self.maps(owner)[inner.index]):
                return self.integers(owner, inner.index, element, steps)
        return None

    # endregion

    # region Numbers that may be rounded

    def is_exact(self, value):
        """Is this tensor computed only from numbers in the format of the device, or in a smaller one?"""
        kind = kind_of(value)
        if not isinstance(kind, AnyFloat) or kind.bitwidth > 32:
            return False
        if kind.bitwidth < 32 or value in self.narrowed or read.number(value) is not None:
            return True
        if value not in self.exact:
            op = value.owner
            self.exact[value] = isinstance(op, Operation) and op.name.startswith(("linalg.", "tensor.")) and not any(
                inner.name in FROM_INTEGERS for inner in op.walk()) and all(map(self.is_exact, _tensors(op)))
        return self.exact[value]

    def allowed(self, term, rounds=False):
        """Refuse a loop if the device would round a number that has another format for a reason."""
        if isinstance(term, BlockArgument):
            loop = term.block.parent_op()
            if rounds and not self.is_exact(loop.operands[term.index]):
                raise Refused("it computes with FP32 numbers from elsewhere")
        elif isinstance(term, Host) and term.op.name == "tensor.extract":
            if rounds and not self.is_exact(term.op.operands[0]):
                raise Refused("it computes with FP32 numbers from elsewhere")
        elif isinstance(term, Host):
            if rounds and (term.op.name in FROM_INTEGERS or not isinstance(kind_of(term.op.results[0]), AnyFloat)):
                raise Refused("it computes with integers")
            for part, operand in zip(term.arguments, term.op.operands, strict=True):
                self.allowed(part, rounds and isinstance(kind_of(operand), AnyFloat))
        elif isinstance(term, Chain):
            for part in term.arguments:
                self.allowed(part)
        elif isinstance(term, tuple):
            for part in term[1:]:
                if is_number(part) and not placed.in_range(part, str(self.element)):
                    raise Refused("a number beyond the format of the device")
                self.allowed(part, True)

    def rounded(self, value):
        """The numbers of a tensor in the format of the device."""
        if kind_of(value) != f32 or self.element == f32:
            return value
        if value not in self.narrowed:
            with self.behind(value):
                op = value.owner
                source = _widened(op) if isinstance(op, Operation) else None
                if source is not None and kind_of(source) == self.element:
                    self.narrowed[value] = source
                elif isinstance(op, Operation) and op.name in RESHAPES and len(op.operands) == 1:
                    self.narrowed[value] = self.reshape(self.rounded(op.operands[0]), shape_of(value))
                elif isinstance(op, linalg.TransposeOp):
                    self.narrowed[value] = self.add(linalg.TransposeOp(
                        self.rounded(op.operands[0]), self.empty(self.element, shape_of(value)), op.permutation,
                        TensorType(self.element, shape_of(value))))
                else:
                    whole = AffineMap.identity(len(shape_of(value)))
                    self.narrowed[value] = self.loop([value], [whole], self.element, shape_of(value),
                                                     lambda inside, arguments: placed.cast(inside, arguments[0], self.element))
        return self.narrowed[value]

    # endregion

    # region Building the new program

    def add(self, op):
        Rewriter.insert_op(op, self.point)
        return op.results[0]

    @contextmanager
    def behind(self, value):
        """Add operations right behind the one that computes ``value``. Loops anywhere in the program can then use the result."""
        before = self.point
        self.point = InsertPoint.after(value.owner) if isinstance(value.owner, Operation) else InsertPoint.at_start(self.block)
        try:
            yield
        finally:
            self.point = before

    def empty(self, element, shape):
        return self.add(tensor.EmptyOp([], TensorType(element, shape)))

    def loop(self, inputs, maps, element, shape, compute, result=None):
        """A loop for the host. ``result`` is the index map of its result."""
        result = result or AffineMap.identity(maps[0].num_dims)
        return placed.loop(self.add, inputs, [*maps, result], self.empty(element, shape), [PARALLEL] * result.num_dims, compute)

    def reshape(self, value, shape):
        key = value, tuple(shape)
        if key not in self.reshaped:
            with self.behind(value):
                self.reshaped[key] = reshaped(self.add, value, shape)
        return self.reshaped[key]

    def held(self, term):
        """The tensor for a term, computed in front of the loop that is looked at."""
        if term not in self.made:
            if isinstance(term, BlockArgument):
                loop = term.block.parent_op()
                self.made[term] = self.argument(loop.operands[term.index], self.maps(loop)[term.index])
            elif isinstance(term, Read):
                self.made[term] = self.argument(term.value, term.amap)
            elif isinstance(term, Host):
                self.made[term] = self.host(term, self.element if isinstance(kind_of(term.op.results[0]), AnyFloat) else None)
            elif isinstance(term, Chain):
                self.made[term] = self.compute(
                    [term.offer], [part if is_number(part) else self.held(part) for part in term.arguments],
                    ties=term.ties, program=term.program)
            elif COMPUTATIONS[term[0]].group == REDUCTION:
                self.made[term] = self.reduce(term[0], self.on_device(term[1]))
            else:
                self.made[term] = self.compute(self.device.operation(*term), [
                    part if is_number(part) else self.on_device(part) for part in term[1:]])
        return self.made[term]

    def on_device(self, term):
        held = self.held(term)
        return replace(held, value=self.rounded(held.value))

    def argument(self, value, amap):
        """An operand of a loop. Its axes come into the order of the loops, and those with a single number go away."""
        shape = shape_of(value) if isinstance(value.type, TensorType) else ()
        axes = [entry for entry, size in zip(amap.results, shape, strict=True) if size > 1]
        if not isinstance(value.type, TensorType):
            raise Refused("a number outside of any tensor")
        if all(isinstance(entry, AffineDimExpr) for entry in axes):
            loops = tuple(entry.position for entry in axes)
            if loops == tuple(sorted(set(loops))) and all(self.sizes[one] == size for one, size in zip(
                    loops, (size for size in shape if size > 1), strict=True)):
                return Held(self.reshape(value, [self.sizes[one] for one in loops]), loops)
        if any(isinstance(entry, AffineConstantExpr) for entry in axes):
            raise Refused("a part of an operand")
        used = set().union(*map(read.axes_of, axes))
        loops = tuple(one for one in self.sizes if one in used)
        return Held(self.loop([value], [self.renamed(amap, loops)], kind_of(value), [self.sizes[one] for one in loops],
                              lambda inside, arguments: arguments[0], AffineMap.identity(len(loops))), loops)

    def renamed(self, amap, loops):
        """An index map over all loops of the program as one over ``loops``. The others only have one step."""
        dims = [AffineExpr.dimension(loops.index(one)) if one in loops else AffineExpr.constant(0) for one in range(amap.num_dims)]
        return AffineMap(len(loops), 0, tuple(entry.replace_dims_and_symbols(dims, []) for entry in amap.results))

    def over(self, held, loops):
        """The index map of a tensor in a loop nest over ``loops``."""
        return AffineMap(len(loops), 0, tuple(AffineExpr.dimension(loops.index(one)) for one in held.loops))

    def host(self, term, element=None):
        """One loop for the host with all its operations that follow each other."""
        element = element or kind_of(term.op.results[0])
        read_by_host = []

        def collect(term):
            for part in term.arguments:
                if isinstance(part, Host):
                    collect(part)
                elif not is_number(part) and part not in read_by_host:
                    read_by_host.append(part)

        collect(term)
        inputs = [self.held(part) for part in read_by_host]
        positions = {part.op.dim.value.data for part in _inside(term) if isinstance(part, Host) and part.op.name == "linalg.index"}
        loops = tuple(one for one in self.sizes if one in positions or any(one in held.loops for held in inputs))

        def build(inside, term, arguments):
            if term.op.name == "linalg.index":
                place = term.op.dim.value.data
                made = linalg.IndexOp(loops.index(place)) if place in loops else arith.ConstantOp(IntegerAttr(0, term.op.results[0].type))
                inside.add_op(made)
                return made.results[0]
            values = {}
            for operand, part in zip(term.op.operands[-len(term.arguments) or len(term.op.operands):], term.arguments, strict=True):
                if is_number(part):
                    constant = arith.ConstantOp((FloatAttr if isinstance(operand.type, AnyFloat) else IntegerAttr)(part, operand.type))
                    inside.add_op(constant)
                    values[operand] = constant.result
                    continue
                value = build(inside, part, arguments) if isinstance(part, Host) else arguments[read_by_host.index(part)]
                values[operand] = placed.cast(inside, value, operand.type) if isinstance(operand.type, AnyFloat) else value
            made = term.op.clone(values)
            inside.add_op(made)
            return made.results[0]

        def compute(inside, arguments):
            value = build(inside, term, arguments)
            return placed.cast(inside, value, element) if isinstance(element, AnyFloat) else value

        return Held(self.loop([held.value for held in inputs], [self.over(held, loops) for held in inputs], element,
                              [self.sizes[one] for one in loops], compute, AffineMap.identity(len(loops))), loops)

    def spread(self, held, loops):
        """The host writes a tensor out over more loops, or in another order of them."""
        if held.loops == loops:
            return held
        return Held(self.loop([held.value], [self.over(held, loops)], kind_of(held.value), [self.sizes[one] for one in loops],
                              lambda inside, arguments: arguments[0], AffineMap.identity(len(loops))), loops)

    # endregion

    # region Operations of the device

    def compute(self, offers, arguments, **rounds):
        """An elementwise computation or a conversion, with one of these operations."""
        tensors = [held for held in arguments if isinstance(held, Held)]
        loops = tuple(one for one in self.sizes if any(one in held.loops for held in tensors))
        if offers[0].kinds[0] in COMMUTATIVE and len(tensors) == 2 and tensors == [*arguments[:2]] and (
                arguments[0].loops != loops == arguments[1].loops):
            arguments = [arguments[1], arguments[0], *arguments[2:]]

        def role(held, at):
            return {loops: WHOLE, loops[:at]: GROUP, loops[at:]: ELEMENT}.get(held.loops) if held.loops != loops else WHOLE

        last = max(len(loops) - 1, 0)
        at = max(range(len(loops) + 1), key=lambda at: (sum(role(held, at) is not None for held in tensors), at == last))
        arguments = [self.spread(held, loops) if isinstance(held, Held) and role(held, at) is None else held for held in arguments]
        operands = [role(held, at) if isinstance(held, Held) else held for held in arguments]
        offer = max(self.fitting(offers, operands), key=lambda found: found[0])[1]
        sizes = prod(self.sizes[one] for one in loops[:at]), prod(self.sizes[one] for one in loops[at:])
        step = Step(offer.operation, offer.kinds, tuple(
            placed.rounded(float(one), str(self.element)) if is_number(one) else one for one in operands), *sizes, offer.elements, **rounds)
        call = self.call(step, [held.value for held in arguments if isinstance(held, Held)])
        return Held(self.reshape(call.results[0], [self.sizes[one] for one in loops]), loops)

    def fitting(self, offers, operands):
        """The operations for these operands, with how many of them they take as they are. Others have to be repeated."""
        for offer in offers:
            whole = offer.operands[0][1]
            score = 0
            for place, operand in enumerate(operands):
                index = offer.operands[place][1]
                if is_number(operand):
                    score += 2 if place in dict(offer.constants) else index == ()
                elif len(index) < len(operand):
                    break
                else:
                    score += index == tuple(whole[loop] for loop in operand)
            else:
                yield score, offer

    def reduce(self, name, held):
        kept = tuple(one for one in held.loops if one not in self.reduced)
        gone = tuple(one for one in held.loops if one in self.reduced)
        if not gone:
            return held
        offers = {offer.leading: offer for offer in reversed(self.device.operation(name, held))}
        leading = gone + kept == held.loops != kept + gone and True in offers or False not in offers
        order = gone + kept if leading else kept + gone
        held, offer = self.spread(held, order), offers[leading]
        sizes = [prod(self.sizes[one] for one in part) for part in ((gone, kept) if leading else (kept, gone))]
        call = self.call(Step(offer.operation, offer.kinds, (WHOLE,), *sizes, offer.elements, leading), [held.value])
        return Held(self.reshape(call.results[0], [self.sizes[one] for one in kept]), kept)

    def call(self, step, values):
        takes, gives = step.types()
        operands = [self.reshape(value, kind.get_shape()) for value, kind in zip(values, takes, strict=True)]
        call = func.CallOp(self.name(), operands, gives)
        self.add(call)
        site = self.op.attributes.get(SITE)
        self.calls[call] = step, site.data if isinstance(site, StringAttr) else self.op.name
        return call

    def name(self):
        index = len(self.taken)
        while (name := f"__merlin_dispatch_{index}") in self.taken:
            index += 1
        self.taken.add(name)
        return name

    # endregion

    # region Loops of the program

    def elementwise(self):
        op = self.op
        if read.starts_contraction(op):
            return
        self.measure()
        terms = [self.term(value) for value in op.regions[0].block.last_op.operands]
        if isinstance(terms[0], tuple) and terms[0][0] == "dequantize" and len(terms[0]) == 2 and _only_multiplied(op.results[0]):
            return      # the product takes the numbers as they are
        self.replace(terms)

    def pass_on(self, op):
        """Remove a loop that rounds numbers which another loop has just widened, also if they got another shape in between. The
        other way round, the first loop has rounded them, and the program needs that."""
        source = _widened(op)
        while source is not None and isinstance(source.owner, Operation) and source.owner.name in RESHAPES:
            source = source.owner.operands[0]
        before = _widened(source.owner) if source is not None and isinstance(source.owner, Operation) else None
        if before is not None and kind_of(before) == kind_of(op.results[0]) and (
                kind_of(before).bitwidth < kind_of(source).bitwidth):
            op.results[0].replace_all_uses_with(self.reshape(before, shape_of(op.results[0])))

    def reduction(self):
        op = self.op
        inside, amap = op.regions[0].block, self.maps(op)[-1]
        if len(op.results) != 1 or not isinstance(kind_of(op.results[0]), AnyFloat):
            return
        accumulator = inside.args[-1]
        found = read.combined(inside.last_op.operands[0], accumulator)
        if found is None or any(not isinstance(entry, AffineDimExpr) for entry in amap.results):
            return
        combine, value = found
        self.measure()
        kept = {entry.position for entry in amap.results}
        if op.name == "linalg.generic" and read.contraction_of(value, kept):
            return
        self.reduced = set(self.sizes) - kept
        term = self.term(value)
        if is_number(term) or not any(set(self.sizes) <= self.reach(part) for part in _inside(term) if isinstance(part, BlockArgument)):
            return
        way = self.device.realize(f"reduce_{read.REDUCTIONS[combine]}", term)
        start = read.number(op.operands[-1])
        if way is None or start is not None and NEUTRAL[combine](start):
            pass
        else:
            way = self.device.realize(combine, way, accumulator if start is None else start)
        if way is not None:
            self.replace([way])

    def pooling(self):
        """The largest or smallest number in each window of an image, if the device has an operation for it. A program can also look for it
        among int8 numbers that it has scaled in FP32. It is the same one, and is scaled after the operation then."""
        op = self.op
        found = pooled(op, self.maps(op)) if self.device.windows and len(op.results) == 1 else None
        if found is None or found[0] == "add" or found[1].whole and not self.rounds:
            return False
        kind = kind_of(op.operands[0])
        return self.pool(op, *found, kind if isinstance(kind, IntegerType) else IntegerType(8))

    def average(self):
        """The mean of each window of an image, if the device has an operation for it."""
        found = self.averaged(self.op.regions[0].block.last_op.operands[0])
        return found is not None and self.pool(found[0], "mean", found[1], IntegerType(8), found[2])

    def averaged(self, value):
        """(the loop that adds the numbers up, its windows, the steps after it) if this int8 number of a loop is a scaled sum of a window of
        an image, or None. The program divides the sums or multiplies them by 1 / size. It can also scale the image before."""
        op, offers = self.op, [offer for offer in self.device.windows if offer.averages]
        if not offers or len(op.results) != 1 or not _plain(self.maps(op)[-1]):
            return None
        value, lowest = read.rounded_to_int8(value) or (None, None)
        adds, steps = (self.sums(value) if lowest == -128 else None) or (None, ())
        name, windows = (pooled(adds, self.maps(adds)) if adds else None) or (None, None)
        if name != "add" or not any(offer.fits(windows.window, windows.strides) for offer in offers):
            return None
        size = prod(windows.window)
        if size >= 1 << 16:
            return None
        same = read.round_alike(steps, [("div", size)], range(-128 * size, 128 * size))
        return adds, windows, [("div", size)] if same else steps

    def split(self):
        """A loop can go on with the mean of a window after it has rounded it, for example widen it for a sum. Then it becomes two loops,
        and the first one ends with the mean."""
        op, last = self.op, self.op.regions[0].block.last_op.operands[0]
        for inner in op.regions[0].block.ops:
            if read.conversion_in(inner) == "quantize" and (mean := inner.results[0]) is not last and self.averaged(mean):
                first = self.part(mean)
                second = self.part(last, mean, first)
                self.put(second, op.results[0])
                for made in (first.owner, second.owner):
                    made.attributes |= {SITE: op.attributes[SITE]} if SITE in op.attributes else {}
                    self.waiting[made] = None
                    self.visit(made)
                return True
        return False

    def part(self, value, known=None, numbers=None):
        """A loop that computes only this scalar of the current one. The tensor ``numbers`` has what the scalar ``known`` is there."""
        op, needed, steps = self.op, {value}, []
        for inner in reversed([*op.regions[0].block.ops]):
            if needed.intersection(inner.results) and known not in inner.results:
                steps.insert(0, inner)
                needed.update(inner.operands)
        read_here = [one for one in op.regions[0].block.args if one in needed]

        def compute(inside, arguments):
            values = dict(zip([*read_here, known], arguments))
            inside.add_ops([inner.clone(values) for inner in steps])
            return values[value]

        maps, shape = self.maps(op), shape_of(op.results[0])
        more = ([], []) if known is None else ([numbers], [AffineMap.identity(len(shape))])
        return self.loop([*(op.operands[one.index] for one in read_here), *more[0]], [*(maps[one.index] for one in read_here), *more[1]],
                         kind_of(value), shape, compute)

    def sums(self, value):
        """(the loop that adds numbers up, what scales its sums) for a scaled sum that several loops can compute, or None."""
        steps = []
        while True:
            value, more = read.scaling(value)
            value, steps = read.whole(value), more + steps
            if not isinstance(value, BlockArgument) or not _plain(self.maps(loop := value.block.parent_op())[value.index]):
                return None
            source = loop.operands[value.index]
            while isinstance(source.owner, Operation) and source.owner.name in RESHAPES:
                source = source.owner.operands[0]
            op = source.owner
            if not isinstance(op, Operation) or op.name not in ("linalg.generic", "linalg.reduce") or len(op.results) != 1:
                return None
            if not read.is_elementwise(op):
                return op, steps
            if not _plain(self.maps(op)[-1]):
                return None
            value = op.regions[0].block.last_op.operands[0]

    def pool(self, op, name, windows, kind, after=()):
        """Give the image that ``op`` pools to the device, for the result of this loop. If the program writes the number around the image
        that changes no result, or 0 for a mean, the operation does that too, if it can. ``after`` has what scales the sums of a mean."""
        inner, before = [], []
        image = self.integers(op, 0, kind, before)
        around = padding(op.operands[0] if image is None else image, 0 if name == "mean" else start_of(
            name, kind_of(op.operands[0]) if image is None else kind))
        source = around and self.integers(around[0], 0, kind, inner)
        goal, order = [shape_of(op.results[0])[axis] for axis in windows.result], windows.order
        for value, pads, steps in ((source, around and windows.pads(around[1]), [*inner, *(before if image is not None else [])]),
                                   (image, (0, 0, 0, 0), before)):
            size, rows = prod(windows.window), ()
            if name == "mean" and (steps or after != [("div", size)]):
                rows = tuple(steps), tuple(after)
            if any(factor <= 0 for _, factor in steps) or rows and not cancels(sum(rows, ()), size):
                continue
            for offer in self.device.windows if value is not None and pads is not None else ():
                if offer.kind.rpartition("_")[2] != name or offer.element != str(kind) or not offer.fits(
                        windows.window, windows.strides, pads) or (rounds := accepted(offer, "even", rows)) is None:
                    continue
                step = Pool(offer.operation, offer.kinds, windows.image([shape_of(value)[axis] for axis in order]), windows.window,
                            windows.strides, str(kind), pads, **rounds[1])
                if [size for size in step.result if size > 1] == [size for size in goal if size > 1]:
                    call = self.call(step, [self.turned(value, order)])
                    result = self.turned(self.reshape(call.results[0], goal), [windows.result.index(axis) for axis in range(len(goal))])
                    result = self.reshape(result, shape_of(self.op.results[0]))
                    if kind_of(self.op.results[0]) != kind:
                        result = self.loop([result], [AffineMap.identity(len(shape_of(result)))], f32, shape_of(result),
                                           lambda inside, found, by=tuple(steps): placed.multiplied(
                                               inside, placed.cast(inside, found[0], f32), by))
                    self.put(result, self.op.results[0])
                    return True
        return False

    def turned(self, value, order):
        """A tensor with its axes in another order."""
        if [*order] == [*range(len(order))]:
            return value
        kind = TensorType(kind_of(value), [shape_of(value)[axis] for axis in order])
        return self.add(linalg.TransposeOp(value, self.empty(kind.element_type, kind.get_shape()), DenseArrayBase.from_list(i64, order), kind))

    def reach(self, argument):
        loop = argument.block.parent_op()
        return set().union(*map(read.axes_of, self.maps(loop)[argument.index].results))

    def replace(self, terms):
        """Compute the results of the loop with ``terms`` instead, if the device does some of it."""
        if any(is_number(term) for term in terms) or not any(
                isinstance(part, (tuple, Chain, Read)) for term in terms for part in _inside(term)):
            return
        for term in terms:
            self.allowed(term)
        op = self.op
        for term, result, amap in zip(terms, op.results, self.maps(op)[-len(op.results):], strict=True):
            if any(not isinstance(entry, AffineDimExpr) for entry in amap.results):
                raise Refused("a result at computed positions")
            kind = kind_of(result)
            held = self.host(term, kind) if isinstance(term, Host) else self.on_device(term) if (
                kind == f32 and self.element is not None) else self.held(term)
            order = tuple(entry.position for entry in amap.results if entry.position in self.sizes)
            value = self.reshape(self.spread(held, order).value, shape_of(result))
            if kind_of(value) != kind:
                exact = value
                whole = AffineMap.identity(len(shape_of(result)))
                value = self.loop([exact], [whole], kind, shape_of(result),
                                  lambda inside, arguments, kind=kind: placed.cast(inside, arguments[0], kind))
                self.narrowed[value] = exact
            elif isinstance(term, Host) and kind == f32:
                self.exact[value] = self.is_exact(result)
            self.put(value, result)

    def put(self, value, result):
        """Use ``value`` for a result of this loop. The checks look for a recorded conversion by its mark, so that moves along."""
        if ANCHOR in self.op.attributes and isinstance(value.owner, Operation):
            value.owner.attributes[ANCHOR] = self.op.attributes[ANCHOR]
        result.replace_all_uses_with(value)

    def scale(self):
        """A multiplication by a number and a conversion that two loops did become one conversion with a scale."""
        def plain(call):
            step = self.calls[call][0] if call in self.calls else None
            return isinstance(step, Step) and len(call.operands) == 1 and not step.reduces and len(step.computation) == 1

        for second in list(self.calls):
            if second not in self.calls or not plain(second):
                continue
            value = second.operands[0]
            while isinstance(value.owner, Operation) and value.owner.name in RESHAPES and value.uses.get_length() == 1:
                value = value.owner.operands[0]
            if not plain(value.owner) or value.uses.get_length() > 1:
                continue
            (before, _), (step, site) = self.calls[value.owner], self.calls[second]
            if not placed.SCALED.keys() & {*before.computation, *step.computation}:
                continue
            way = self.device.realize(*step.computation, (*before.computation, "x", *before.operands[1:]), *step.operands[1:])
            if len(way) == 3 and way[1] == "x":
                offer = self.device.operation(*way)[0]
                scaled = Step(offer.operation, offer.kinds, (WHOLE, *way[2:]), *step.sizes, offer.elements)
                call = func.CallOp(self.name(), [self.reshape(value.owner.operands[0], step.sizes)], scaled.types()[1])
                Rewriter.insert_op(call, InsertPoint.before(second))
                second.results[0].replace_all_uses_with(call.results[0])
                self.calls[call] = scaled, site
                self.remove(second)

    def merge(self):
        """Two steps in a row as one operation, if there is one for both."""
        fused = {offer.kinds: [] for offer in self.device.offers if len(offer.kinds) > 1}
        for offer in self.device.offers:
            if len(offer.kinds) > 1:
                fused[offer.kinds].append(offer)
        for second in list(self.calls) if fused else ():
            if second not in self.calls:
                continue
            step, site = self.calls[second]
            first = second.operands[0].owner if second.operands else None
            if first not in self.calls or step.operands[0] != WHOLE or first.results[0] is not second.operands[0]:
                continue
            before, _ = self.calls[first]
            alone = first.results[0].uses.get_length() == 1
            for offer in fused.get(before.computation + step.computation, ()):
                keeps = len(offer.results) == 2
                operands = before.operands + step.operands[1:]
                if (before.sizes != step.sizes or before.reduces or not (alone or keeps) or keeps and len(second.operands) > 1
                        or step.reduces and step.leading != offer.leading or any(
                            is_number(operand) or offer.operands[place][1] != tuple(offer.operands[0][1][loop] for loop in operand)
                            for place, operand in enumerate(operands))):
                    continue
                merged = replace(before, operation=offer.operation, computation=offer.kinds, operands=operands,
                                 leading=step.leading, keeps=keeps)
                call = func.CallOp(self.name(), [*first.operands, *second.operands[1:]], merged.types()[1])
                Rewriter.insert_op(call, InsertPoint.before(first if keeps else second))
                if keeps:
                    first.results[0].replace_all_uses_with(call.results[0])
                second.results[0].replace_all_uses_with(call.results[-1])
                self.calls[call] = merged, site
                break

    def unused(self, op):
        return op.results and not any(result.uses for result in op.results) and (op in self.calls or pure(op))

    def remove_unused(self):
        for op in reversed(tuple(self.block.ops)):
            if self.unused(op):
                self.calls.pop(op, None)
                Rewriter.erase_op(op)

    def remove(self, op):
        """Remove an operation that nothing reads any more, and those that only it has read. To go through the whole program for
        each one would take too long for a large model."""
        pending = [op]
        while pending:
            op = pending.pop()
            if isinstance(op, Operation) and op.parent is self.block and self.unused(op):
                pending += [value.owner for value in op.operands]
                self.calls.pop(op, None)
                Rewriter.erase_op(op)

    def define(self):
        """Add the functions that the calls name, one for equal steps, and describe each call."""
        rows, functions = [], {}
        for call in [op for op in self.block.ops if op in self.calls]:
            step, site = self.calls[call]
            rows.append({"site": site, "unit": self.unit, **step.record()})
            if step not in functions:
                functions[step] = call.callee.string_value(), []
            name, sites = functions[step]
            call.properties["callee"] = SymbolRefAttr(name)
            sites.append(site)
        for step, (name, sites) in functions.items():
            none = DenseArrayBase.from_list(i64, [])
            function = func.FuncOp(name, step.types(), Region(placed.body(step)), visibility="private")
            function.attributes[PLACEMENT] = DictionaryAttr({
                "unit": StringAttr(self.unit), "sites": ArrayAttr([StringAttr(site) for site in dict.fromkeys(sites)]),
                "resident": none, "resident_results": none, **placed.attributes(step)})
            self.module.body.block.add_op(function)
        return rows

    # endregion


@dataclass(frozen=True)
class Windows:
    """Which axes of an image count images, which ones a window moves over, and which one has the channels. ``result`` has the place
    in the result for each axis that is left, in the same order. ``whole`` says that there is one window, over all of these axes."""
    images: tuple[int, ...]
    moving: tuple[int, ...]
    channels: tuple[int, ...]
    result: tuple[int, ...]
    window: tuple[int, int]
    strides: tuple[int, int] = (1, 1)
    whole: bool = False

    @property
    def order(self):
        return *self.images, *self.moving, *self.channels

    def image(self, sizes):
        """The image, row, column and channel of an image with these sizes in this order."""
        first, last = len(self.images), len(self.images) + len(self.moving)
        return prod(sizes[:first]), *(*sizes[first:last], 1)[:2], prod(sizes[last:])

    def pads(self, amounts):
        """The rows and columns around the image (top, left, bottom, right), or None if another axis has some as well."""
        spare = [amounts[axis] for axis in (*self.images, *self.channels)]
        rows, columns = (*(amounts[axis] for axis in self.moving), (0, 0))[:2]
        return None if any(map(any, spare)) else (rows[0], columns[0], rows[1], columns[1])


def pooled(op, maps):
    """What a loop does if it pools an image: ("max", "min" or "add", :class:`Windows`), or None."""
    if len(maps) < 2:
        return None
    inside = op.regions[0].block
    image, *_, whole = maps
    found = read.combined(inside.last_op.operands[0], inside.args[-1])
    if found is None or found[0] not in (*COMBINE, "add") or read.whole(found[1]) is not inside.args[0] or any(
            not isinstance(entry, AffineDimExpr) for entry in whole.results):
        return None
    kept = [entry.position for entry in whole.results]
    sizes = {entry.position: size for amap, value in zip(maps, op.operands) for entry, size in zip(
        amap.results, shape_of(value), strict=True) if isinstance(entry, AffineDimExpr)}
    plain = [axis for axis, entry in enumerate(image.results) if isinstance(entry, AffineDimExpr)]
    start = read.number(op.operands[-1])
    if start != (0 if found[0] == "add" else start_of(found[0], kind_of(op.results[0]))):
        return None
    if len(plain) == len(image.results) == image.num_dims:
        left = [axis for axis in plain if image.results[axis].position in kept]
        moving = [axis for axis in plain if axis not in left]
        if len(moving) not in (1, 2) or len(left) != len(kept):
            return None
        return found[0], Windows((*left[:-1],), (*moving,), (*left[-1:],), tuple(kept.index(image.results[axis].position) for axis in left),
                                 (*(sizes[image.results[axis].position] for axis in moving), 1)[:2], whole=True)
    moving = [axis for axis in range(len(image.results)) if axis not in plain]
    if len(plain) != 2 or len(moving) != 2:
        return None
    places, window, strides = [], [], []
    for axis in moving:
        entry = image.results[axis]
        place, down = read.axes_of(entry) & {*kept}, read.axes_of(entry) - {*kept}
        if len(place) != 1 or len(down) != 1:
            return None
        (place,), (down,) = place, down
        stride = entry.eval([int(loop == place) for loop in range(image.num_dims)], [])
        if entry.simplify(image.num_dims, 0) != (AffineExpr.dimension(place) * stride + AffineExpr.dimension(down)).simplify(image.num_dims, 0):
            return None
        places.append(place)
        window.append(sizes[down])
        strides.append(stride)
    loops = [image.results[plain[0]].position, *places, image.results[plain[1]].position]
    if sorted(loops) != sorted(kept):
        return None
    return found[0], Windows((plain[0],), (*moving,), (plain[1],), tuple(kept.index(loop) for loop in loops), (*window,), (*strides,))


def padding(value, number):
    """(the operation, the numbers before and behind each axis) if one adds only this number around a tensor, or None."""
    op = value.owner
    if not isinstance(op, Operation) or op.name != "tensor.insert_slice" or len(op.operands) != 2 or (
            read.number(op.operands[1]) != number):
        return None
    first, sizes, steps = (op.properties[f"static_{name}"].get_values() for name in ("offsets", "sizes", "strides"))
    if {*steps} != {1} or tuple(sizes) != shape_of(op.operands[0]):
        return None
    return op, [(before, whole - before - size) for before, size, whole in zip(first, sizes, shape_of(value), strict=True)]


def _tensors(op):
    """The tensors that an operation reads, also inside of its loop."""
    return [value for inner in op.walk() for value in inner.operands if isinstance(value.type, TensorType)
            and not (isinstance(value.owner, Operation) and value.owner.name == "tensor.empty")]


def _rounds(op):
    last = op.regions[0].block.last_op.operands[0]
    return not isinstance(last, BlockArgument) and read.conversion_in(last.owner) == "quantize"


def _plain(amap):
    return amap == AffineMap.identity(amap.num_dims)


def _only_multiplied(value):
    """Do only products read this tensor, over any movement?"""
    def multiplies(op):
        return any(step["computation"] in CONTRACTIONS for step in read.operation_steps(op, set()))

    uses = [use.operation for use in value.uses]
    return bool(uses) and all(multiplies(op) or op.name in MOVES and _only_multiplied(op.results[0]) for op in uses)


def _widened(op):
    """The tensor that a loop only converts to another floating point format, element by element."""
    if op.name != "linalg.generic" or len(op.inputs) != 1 or any(
            amap.data != AffineMap.identity(amap.data.num_dims) for amap in op.indexing_maps):
        return None
    inside = [inner for inner in op.regions[0].block.ops]
    if (len(inside) == 2 and inside[0].name in ("arith.extf", "arith.truncf") and inside[0].operands[0] is op.regions[0].block.args[0]
            and inside[1].operands[0] is inside[0].results[0]):
        return op.inputs[0]
    return None


def select(module, designs, admitted=None, *, integers=False, block=None):
    """Replace the steps of a program that these designs have operations for by calls: those on floats, or those on
    ``integers``. ``admitted(design, operation)`` says which operations may be used. ``block`` is a block inside of the program, such as
    a branch, to go through instead of the whole program. Returns a description of each call."""
    rows = []
    for design in designs:
        device = Device(design, lambda name, design=design, **more: admitted is None or admitted(design, name, **more))
        device.keep(integers)
        if device.offers or device.windows:
            try:
                rows += _Selection(module, device, design.name, block).run()
            finally:
                read.forget()
    return rows


__all__ = ["Refused", "select"]
