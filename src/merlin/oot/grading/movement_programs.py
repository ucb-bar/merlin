"""Programs that move matrices (``dispatch_operation``): in the first one no value is shared, and it has every kind of part. In the
second one movements and the computations of the compiler share values."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from merlin.compiler.interface.movement import INSERT, SLICE, TRANSPOSE, Move
from merlin.compiler.interface.operation import WHOLE, Step
from merlin.compiler.interface.product import Product, results as product_results
from merlin.contracts.isa.realize import MoveOffer, ProductOffer, WindowOffer, formats_of
from merlin.contracts.numerics.arrays import decode, encode
from merlin.contracts.numerics.data_format import IntegerType
from merlin.oot.grading.operation_programs import _forms, _size, _stored, program
from merlin.verification.reference import evaluate, parse, storage_dtype

WAYS = ("tiles", "any", "rows", "row", "column")
LARGEST = (1, 3, 15)        # of whole numbers, so that all arrays of a design give the same sums
ROUNDING = 1.25     # of a result, for its tolerance and the rounding of an operand that is changed by one


def _place(rng, shape, tile, way):
    """The offsets and the shape of a part of a matrix."""
    if way == "tiles" and max(shape) > tile:
        starts = [int(rng.integers(0, -(-size // tile))) * tile for size in shape]
        return tuple(starts), tuple(min(size - start, int(rng.integers(1, 3)) * tile) for size, start in zip(shape, starts))
    part = [int(rng.integers(1, max(size, 2))) for size in shape]
    part = {"rows": [part[0], shape[1]], "row": [1, shape[1]], "column": [shape[0], 1]}.get(way, part)
    return tuple(int(rng.integers(0, size - taken, endpoint=True)) for size, taken in zip(shape, part)), tuple(part)


def movement(target, offer, rng, shape, way=None, kind=None):
    kind, shape = kind or str(rng.choice(offer.kinds)), tuple(shape)
    more = () if kind == TRANSPOSE else _place(rng, shape, target.tile, way or str(rng.choice(WAYS)))
    return Move(offer.operation, kind, shape, offer.element, *more)


def _apply(step, values):
    if step.kind == TRANSPOSE:
        return values[0].T
    place = tuple(slice(start, start + size) for start, size in zip(step.offsets, step.part))
    if step.kind == SLICE:
        return values[0][place]
    result = values[1].copy()
    result[place] = values[0]
    return result


def moved(step, rng):
    """Any bits as arguments of a movement, and its results."""
    dtype = np.dtype(storage_dtype(step.element))
    arguments = [rng.integers(0, 256, (*kind.get_shape(), dtype.itemsize), np.uint8).view(f"u{dtype.itemsize}")[..., 0] for kind in step.types()[0]]
    return [value.view(dtype) for value in arguments], [np.ascontiguousarray(_apply(step, arguments)).view(dtype)]


def alone(target, offers, _, rng):
    """Steps, what they read, arguments, expected results, and no tolerance."""
    steps, arguments, expected = [], [], []
    for number, way in enumerate(way for way in WAYS for _ in offers[0].kinds):
        shape = [_size(rng, target.tile), _size(rng, target.tile)]
        if way == "tiles":
            shape = [int(rng.integers(2, 4)) * target.tile for _ in shape]
        elif offers[0].kinds == (TRANSPOSE,) and way in ("row", "column"):
            shape[way == "column"] = 1
        step = movement(target, offers[number // len(offers[0].kinds) % len(offers)], rng, shape, way, offers[0].kinds[number % len(offers[0].kinds)])
        given, results = moved(step, rng)
        steps, arguments, expected = [*steps, step], arguments + given, expected + results
    return steps, None, arguments, expected, None


class _Program:
    """Steps that share values. A value is the number of an argument of the program, or (step, result)."""

    def __init__(self, target, offers, computations, rng):
        self.target, self.rng = target, rng
        self.computations = [offer for offer in computations if not isinstance(offer, (MoveOffer, WindowOffer))]
        self.formats = {kind.element.mlir: kind.element for kind in formats_of(target.design).values()}
        self.steps, self.uses, self.values, self.elements, self.off, self.tolerance = [], [], {}, {}, {}, None
        self.offers = [offer for offer in offers if self.ways(None, offer.element) and self.ways(offer.element, None)] or offers

    def ways(self, before, after):
        """The computations that read, or give, numbers of a type."""
        return [offer for offer in self.computations if before in (None, self._types(offer)[0]) and after in (None, self._types(offer)[1])]

    @staticmethod
    def _types(offer):
        return (offer.element, offer.result) if isinstance(offer, ProductOffer) else offer.elements

    def given(self, shape, element, largest=None):
        value = sum(isinstance(value, int) for value in self.values)
        largest = largest or int(self.rng.choice(LARGEST))
        exact = isinstance(self.formats[element], IntegerType)
        self.values[value] = self.rng.integers(-largest * exact, largest, shape, endpoint=True).astype(storage_dtype(element))
        self.elements[value], self.off[value] = element, 0
        return value

    def add(self, step, used, results, off):
        for place, (result, kind) in enumerate(zip(results, step.types()[1], strict=True)):
            value = len(self.steps), place
            self.values[value], self.elements[value], self.off[value] = result, str(kind.element_type), off
        self.steps.append(step)
        self.uses.append(used)
        return len(self.steps) - 1, 0

    def move(self, step, *used):
        return self.add(step, used, [_apply(step, [self.values[value] for value in used])], max(self.off[value] for value in used))

    def compute(self, shape, *used, result=None):
        """A computation of this shape that reads these values, or new ones, or None. With ``result`` it gives a whole matrix of
        that type."""
        ways = self.ways(self.elements[used[0]] if used else None, result)
        for place in self.rng.permutation(len(ways)):
            before = dict(self.values), dict(self.off), self.tolerance
            made = (self._product if isinstance(ways[place], ProductOffer) else self._step)(ways[place], shape, used, result)
            if made:
                return self.add(*made)
            self.values, self.off, self.tolerance = before
        return None

    def _product(self, offer, shape, used, result):
        (m, k), transposed = shape, bool(self.rng.choice(offer.layouts))
        if result:
            m, n, k = *shape, int(self.rng.integers(1, self.target.tile, endpoint=True))
            used = self.given((m, k), offer.element, 1), self.given((n, k) if transposed else (k, n), offer.element, 1)
        elif len(used) == 1:
            n = int(self.rng.integers(1, self.target.tile, endpoint=True))
            used = *used, self.given((n, k) if transposed else (k, n), offer.element, 1)
        else:
            other = self.values[used[1]].shape
            transposed = other != (k, m)
            if transposed not in offer.layouts or transposed and other[1] != k:
                return None
            n = other[not transposed]
        a, b = (self.values[value].astype(float) for value in used)
        found = product_results(self.target.design, offer, a, b.T if transposed else b)
        if any(self.off[value] for value in used) or not all(inside.all() and np.array_equal(codes, found[0][0]) for codes, inside in found):
            return None
        return (Product((1, m, n, k), transposed, (offer.element, offer.result), offer.operation), used,
                [_stored(found[0][0], self.formats[offer.result])], 0)

    def _step(self, offer, shape, used, result):
        if result and (offer.results[0][1] != offer.operands[0][1] or len(offer.results) > 1):
            return None
        operands, reads, waiting = [], [], list(used)
        for place, loops in enumerate(_forms(offer, self.rng, True)):
            if loops is not None:
                operands.append(loops)
                reads.append(waiting.pop(0) if waiting and loops == WHOLE else self.given([shape[loop] for loop in loops], offer.elements[0]))
            elif offer.scale is None or place != offer.scale[0]:
                operands.append(dict(offer.constants).get(place, float(self.rng.integers(1, 3))))
            elif len(offer.kinds) > 1:
                operands.append(1.0)
        if waiting:
            return None
        step = Step(offer.operation, offer.kinds, tuple(operands), *shape, offer.elements, offer.leading, len(offer.results) > 1)
        if offer.exact:
            return step, reads, evaluate(parse(program(self.target.design, [step])), [self.values[value] for value in reads]), 0
        results = self._approximate(offer, step, [self.values[value].astype(float) for value in reads], [self.off[value] for value in reads])
        return results and (step, reads, results, 1 + max(self.off[value] for value in reads))

    def _approximate(self, offer, step, numbers, off):
        """The results, or None if an operand that is off may move them further than it is off itself."""
        from merlin.testgen.isa import expected

        record, row = self.target.operations[offer.operation], dict(offer.formats)
        name = record.get("tolerance")
        if name and self.tolerance not in (None, name):
            return None
        self.tolerance = name or self.tolerance
        kinds, sizes = {key: self.target.formats[name].element for key, name in row.items()}, dict(zip(offer.operands[0][1], step.sizes))
        allowed = self.target.design.numerics["tolerances"][name] if name else {"relative": 0, "absolute": 0}

        rest = expected.draw(self.target, offer.operation, row, sizes, self.rng, "close", 0)      # with a scale of 1

        def results(change):
            waiting, drawn = [*zip(numbers, off)], dict(rest)
            for place, (key, _) in enumerate(offer.operands):
                operand = step.operands[place] if place < len(step.operands) else 1.0
                value, may = waiting.pop(0) if isinstance(operand, tuple) else (np.float64(operand), 0)
                if place not in dict(offer.constants):
                    drawn[key] = {"elements": encode(value + change * bool(may) * (allowed["relative"] * np.abs(value) + allowed["absolute"]), kinds[key])}
            found = expected.results(self.target, offer.operation, row, sizes, drawn)
            return [(decode(found[key].planes["elements"], kinds[key]), found[key].known.all()) for key, _ in offer.results], found

        exact, found = results(0)
        for change in (0, 1, -1):
            for (value, known), (other, still) in zip(exact, results(change)[0]):
                if not known or not still or np.any(np.abs(other - value) > ROUNDING * (allowed["relative"] * np.abs(value) + allowed["absolute"])):
                    return None
        return [_stored(found[key].planes["elements"], kinds[key]) for key, _ in offer.results]

    def finish(self):
        """Steps, what they read, arguments, expected results and tolerance."""
        read = {value for used in self.uses for value in used}
        last = [value for value in self.values if value not in read and not isinstance(value, int)]
        expected, tolerance = [self.values[value] for value in last], None
        if self.tolerance:
            most = ROUNDING * max(self.off[value] for value in last)
            tolerance = {key: most * part for key, part in self.target.design.numerics["tolerances"][self.tolerance].items()}
            expected = [value.astype(float) for value in expected]
        return self.steps, self.uses, [value for key, value in self.values.items() if isinstance(key, int)], expected, tolerance


def shared(target, offers, computations, rng):
    """Steps, what they read, arguments, expected results and tolerance."""
    made = _Program(target, offers, computations, rng)
    for pattern in (_between, _again, _into, _twice):
        offer = made.offers[rng.integers(len(made.offers))]
        shape = [max(2, _size(rng, target.tile)) for _ in range(2)]
        pattern(made, offer, shape, lambda kind, shape, offer=offer, **more: movement(target, offer, rng, shape, kind=kind, **more))
    return made.finish()


def _between(made, offer, shape, step):
    """A computed matrix is moved, computed with, moved back, and read."""
    value = made.compute(shape, result=offer.element) or made.given(shape, offer.element)
    if TRANSPOSE in offer.kinds:
        value, shape = made.move(step(TRANSPOSE, shape), value), shape[::-1]
    else:
        cut = step(SLICE, shape)
        part = made.move(cut, value)
        part = made.compute(cut.part, part, result=offer.element) or part
        value = made.move(replace(cut, kind=INSERT), part, made.given(shape, offer.element))
    made.compute(shape, value)


def _again(made, offer, shape, step):
    """A matrix is read before and after a movement reads it or changes a copy of it."""
    value = made.given(shape, offer.element)
    made.compute(shape, value)
    if TRANSPOSE in offer.kinds:
        made.compute(shape[::-1], made.move(step(TRANSPOSE, shape), value))
    else:
        put = step(INSERT, shape)
        made.compute(shape, made.move(put, made.given(put.part, offer.element), value))
    made.compute(shape, value)


def _into(made, offer, shape, step):
    """A computed matrix replaces a part of one that an earlier step reads."""
    value = made.given(shape, offer.element)
    made.compute(shape, value)
    if TRANSPOSE in offer.kinds:
        computed = made.compute(shape, value, result=offer.element) or value
        made.compute(shape[::-1], made.move(step(TRANSPOSE, shape), computed))
    else:
        put = step(INSERT, shape)
        part = made.compute(put.part, result=offer.element) or made.given(put.part, offer.element)
        made.compute(shape, made.move(put, part, value))


def _twice(made, offer, shape, step):
    """Two parts of a matrix, or a matrix and its transpose, meet in one computation."""
    value = made.given(shape, offer.element, 1)
    if TRANSPOSE in offer.kinds:
        turned = made.move(step(TRANSPOSE, shape), value)
        made.compute(shape, value, turned) or made.compute(shape, value, made.move(step(TRANSPOSE, shape[::-1]), turned))
    else:
        cut = step(SLICE, shape)
        other = replace(cut, offsets=tuple(int(made.rng.integers(0, size - taken, endpoint=True)) for size, taken in zip(shape, cut.part)))
        first, second = made.move(cut, value), made.move(other, value)
        made.compute(cut.part, first, second) or made.move(
            replace(cut, kind=INSERT), first, made.move(replace(other, kind=INSERT), second, value))
