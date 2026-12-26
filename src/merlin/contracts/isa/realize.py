"""Which computations a device can do with its operations, and with which ones.

The answer comes from ``operations`` in the ISA view of a design and from nothing else. The compiler asks it before it places a
step of a program, and the test generator before it says that a step runs on the device, so both always agree::

    device = Device(design)
    device.realize("div", "a", "b")     ("mul", "a", ("reciprocal", "b")) on a device without a divider, or None
    device.operation("mul", "a", "b")   the operations that do one computation with these arguments

An argument is a number, or anything else that stands for a tensor. A computation with arguments is a tuple that starts with its
name, so arguments can be nested.

``RULES`` says how one computation is made of others. They hold for every device, and a rule is only used if the device has an
operation for each part. Each part rounds its result to the format of the vector unit. A rule whose result is then further away
from the exact one than the parts are is no rule: ``exp2(x * 1.4427)`` is not ``exp(x)``, since the exponent loses its last bits,
and ``tanh`` made of ``exp`` is wrong around zero.

Only elementwise computations, reductions and conversions of floating point tensors are answered here. An integer device adds,
limits and scales what it has just multiplied, and the compiler finds those steps together with the product. Block-scaled
formats are left out too, since their conversion also computes scales.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..numerics.computations import REFERENCES
from ..numerics.data_format import DataFormat, FloatType
from .computations import COMPUTATIONS, CONVERSION, ELEMENTWISE, REDUCTION
from .operations import format_rows, operations, steps

RULES = {
    "negf(x)": "mul(x, -1)",
    "sub(a, b)": "add(a, mul(b, -1))",
    "square(x)": "mul(x, x)",
    "fma(a, b, c)": "add(mul(a, b), c)",
    "squared_difference(a, b)": "square(sub(a, b))",
    "lerp(a, b, t)": "add(a, mul(t, sub(b, a)))",
    "div(a, b)": "mul(a, reciprocal(b))",
    "div(1, x)": "reciprocal(x)",
    "reciprocal(x)": "div(1, x)",
    "sqrt(x)": "reciprocal(rsqrt(x))",
    "rsqrt(x)": "reciprocal(sqrt(x))",
    "powf(x, 2)": "square(x)",
    "powf(x, 3)": "mul(square(x), x)",
    "powf(x, 0.5)": "sqrt(x)",
    "powf(x, -0.5)": "rsqrt(x)",
    "powf(x, -1)": "reciprocal(x)",
    "log(x)": "mul(log2(x), 0.6931471805599453)",
    "log2(x)": "mul(log(x), 1.4426950408889634)",
    "log10(x)": "mul(log2(x), 0.3010299956639812)",
    "max(a, b)": "negf(min(negf(a), negf(b)))",
    "min(a, b)": "negf(max(negf(a), negf(b)))",
    "maxnum(a, b)": "max(a, b)",        # they differ for NaN
    "minnum(a, b)": "min(a, b)",
    "clamp(x, low, high)": "min(max(x, low), high)",
    "abs(x)": "max(x, negf(x))",
    "relu(x)": "max(x, 0)",
    "relu6(x)": "clamp(x, 0, 6)",
    "leaky_relu(x, slope)": "add(max(x, 0), mul(min(x, 0), slope))",
    "prelu(x, slope)": "add(max(x, 0), mul(min(x, 0), slope))",
    "hard_sigmoid(x)": "clamp(add(mul(x, 0.16666666666666666), 0.5), 0, 1)",
    "hard_swish(x)": "mul(x, hard_sigmoid(x))",
    "sigmoid(x)": "reciprocal(add(exp(negf(x)), 1))",
    "silu(x)": "mul(x, sigmoid(x))",
    "reduce_max(x)": "negf(reduce_min(negf(x)))",
    "reduce_min(x)": "negf(reduce_max(negf(x)))",
    "reduce_l1(x)": "reduce_sum(abs(x))",
    "reduce_l2(x)": "sqrt(reduce_sum(square(x)))",
}


# How far a floating point result of a program may be off (relative, over a whole tensor) because the device computes in fewer
# bits than the program and in another order: half a step of FP8.
TOLERANCE = 2.0**-4
COMMUTATIVE = {"add", "mul", "max", "min", "maxnum", "minnum"}      # a number is the second operand


def _term(node):
    if isinstance(node, ast.Call):
        return node.func.id, *map(_term, node.args)
    return node.id if isinstance(node, ast.Name) else float(ast.literal_eval(node))


def _parsed(rules):
    found = {}
    for left, right in rules.items():
        name, *parameters = _term(ast.parse(left, mode="eval").body)
        found.setdefault(name, []).append((parameters, _term(ast.parse(right, mode="eval").body)))
    return found


_RULES = _parsed(RULES)


def is_number(argument):
    return isinstance(argument, (int, float))


def nodes(term):
    """Every computation inside of a term, each one once."""
    if not isinstance(term, tuple):
        return set()
    return {term}.union(*map(nodes, term[1:]))


@dataclass(frozen=True)
class Offer:
    """One operation that computes on tensors of numbers without block scales."""
    operation: str
    kinds: tuple[str, ...]
    operands: tuple[tuple[str, tuple[str, ...]], ...]       # what it reads, in order: name and indices
    constants: tuple[tuple[int, float], ...]        # (place of an operand, the only number it can have)
    results: tuple[tuple[str, tuple[str, ...]], ...]
    elements: tuple[str, str]       # MLIR types of the first operand and of the first result
    formats: tuple[tuple[str, str], ...]        # (operand or result, format of the design)
    tolerance: str | None
    limits: tuple[tuple[int, str, float], ...]      # (place of an operand, "max" or "min", the number to keep it at): see _limits
    in_place: bool          # are its operands and results in the same memory, so that one step can follow another?

    @property
    def leading(self):
        """Does a reduction leave one number for each index on the inside, such as for each column?"""
        return self.results[-1][1] == self.operands[0][1][1:]


def _formats(design):
    return {name: DataFormat.from_record(name, row) for name, row in design.numerics["formats"].items()
            if name != "bytes" and (row["kind"] != "floating" or "exponent_bits" in row)}


def float_elements(design):
    """The MLIR types of the floats in the formats of a design, such as bf16 and f8E4M3FN."""
    return frozenset(kind.element.mlir for kind in _formats(design).values() if isinstance(kind.element, FloatType))


def _offers(design):
    formats = _formats(design)
    for name, record in operations(design.isa).items():
        groups = {COMPUTATIONS[kind].group for kind in steps(record)}
        if not groups <= {ELEMENTWISE, REDUCTION, CONVERSION} or "init" in record:
            continue
        for used, _ in format_rows(record):
            kinds = [formats.get(used[key]) for key in used if record["operands"][key]]
            if any(kind is None or kind.scales or kind.codebook or not isinstance(kind.element, FloatType) for kind in kinds):
                continue
            read = [key for key in record["operands"] if key not in record["results"]]
            fixed = record.get("constants", {})
            yield Offer(name, tuple(steps(record)), tuple((key, tuple(record["operands"][key])) for key in read),
                        tuple((read.index(key), float(value)) for key, value in fixed.items()),
                        tuple((key, tuple(record["operands"][key])) for key in record["results"]),
                        (formats[used[read[0]]].element.mlir, formats[used[record["results"][0]]].element.mlir),
                        tuple(used.items()), record.get("tolerance"),
                        tuple(_limits(record, read, formats[used[record["results"][0]]].element)),
                        len({tuple(where) for key, where in record.get("storage", {}).items() if record["operands"][key]}) <= 1)
            break


def _limits(record, read, element):
    """Where to keep an operand inside of the ``domain`` of an operation. Beyond some limits the right result is always the same
    number, and ``exp(x)`` becomes ``exp(max(x, -334))`` on a device that computes exp(-400) wrong. The program has to keep the
    other limits."""
    for key, domain in record.get("domain", {}).items():
        for keep, limit in zip(("max", "min"), domain):
            if limit is not None:
                with np.errstate(all="ignore"):
                    beyond = REFERENCES[steps(record)[0]](np.array([1, 2, 16, 1024]) * np.float64(limit))
                if len({element.encode(float(number)) for number in beyond}) == 1:
                    yield read.index(key), keep, float(limit)


class Device:
    """What a design computes with single operations on tensors. ``admitted`` leaves out operations by their name."""

    def __init__(self, design, admitted=None):
        self.design = design
        self.offers = sorted((offer for offer in _offers(design) if admitted is None or admitted(offer.operation)),
                             key=lambda offer: not offer.in_place)
        self._found = {}

    @cached_property
    def element(self):
        """The MLIR type that the elementwise operations compute in, or None if there are none."""
        kinds = {offer.elements for offer in self.offers if {COMPUTATIONS[kind].group for kind in offer.kinds} != {CONVERSION}}
        if len(kinds) > 1 or any(before != after for before, after in kinds):
            raise ValueError(f"{self.design.name}: the vector operations compute in several formats: {sorted(kinds)}")
        return next(iter(kinds))[0] if kinds else None

    def operation(self, name, *arguments):
        """The operations that do this one computation. One with a fixed number needs this number."""
        return [offer for offer in self.offers if offer.kinds == (name,) and len(arguments) <= len(offer.operands) and all(
            place < len(arguments) and is_number(arguments[place]) and arguments[place] == value
            for place, value in offer.constants)]

    def realize(self, name, *arguments):
        """How the device computes this, with the fewest operations: a nested term, or None."""
        return self._realize(name, arguments, ())

    def _realize(self, name, arguments, inside):
        if all(map(is_number, arguments)):
            with np.errstate(all="ignore"):
                return float(REFERENCES[name](*map(np.float64, arguments)))
        if name in COMMUTATIVE and is_number(arguments[0]):
            arguments = arguments[::-1]
        if offers := self.operation(name, *arguments):
            return name, *self._limited(offers[0], arguments, inside)
        if name in inside:
            return None
        key = name, tuple(argument if is_number(argument) else None for argument in arguments), inside
        if key not in self._found:
            stand_ins = [argument if is_number(argument) else f"#{place}" for place, argument in enumerate(arguments)]
            ways = [way for parameters, body in _RULES.get(name, ()) if (known := _bind(parameters, stand_ins)) is not None
                    and (way := self._build(body, known, (*inside, name))) is not None]
            self._found[key] = min(ways, key=lambda way: len(nodes(way)), default=None)
        return _fill(self._found[key], {f"#{place}": argument for place, argument in enumerate(arguments)})

    def _limited(self, offer, arguments, inside):
        arguments = list(arguments)
        for place, keep, limit in offer.limits:
            given = arguments[place]
            if not is_number(given) and not (isinstance(given, tuple) and given[0] == keep and given[2] == limit):
                arguments[place] = self._realize(keep, (given, limit), inside) or given
        return arguments

    def _build(self, body, known, inside):
        if not isinstance(body, tuple):
            return known.get(body, body)
        parts = [self._build(part, known, inside) for part in body[1:]]
        return None if None in parts else self._realize(body[0], parts, inside)

    def computes(self, name):
        """Can the device do this computation for tensors of any numbers?"""
        row = COMPUTATIONS[name]
        size = len(row.operands) - row.optional + len(row.attributes) * (row.group == ELEMENTWISE)
        return self.realize(name, *(f"x{place}" for place in range(size))) is not None


def _bind(parameters, arguments):
    """The values of the parameters of a rule. A number among them has to be the argument itself."""
    if len(parameters) != len(arguments) or any(
            isinstance(parameter, float) and parameter != argument for parameter, argument in zip(parameters, arguments)):
        return None
    return {parameter: argument for parameter, argument in zip(parameters, arguments) if isinstance(parameter, str)}


def definition(name, arguments):
    """What a computation is made of by the first rule for these arguments, whatever a device can do, or None."""
    for parameters, body in _RULES.get(name, ()):
        if (known := _bind(parameters, arguments)) is not None:
            return _fill(body, known)
    return None


def _fill(term, known):
    if isinstance(term, tuple):
        return term[0], *(_fill(part, known) for part in term[1:])
    return known.get(term, term) if isinstance(term, str) else term
