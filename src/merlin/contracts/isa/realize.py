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

The rules are for floating point. An integer device has to give equal numbers, so nothing is made of other computations, and
its operations are only used as they are, such as the scale and the rounding to int8 that a store does. One that adds two tensors
with a scale each has the steps ``mul``, ``add``, ``mul`` and ``quantize``: (x * ratio + b) * scale. Two operations also count as
one, named ``first_then_second``, if the second reads the result of the first where it is on the device: a sum in the accumulator,
and the store that scales it. The compiler looks for the longest of these ``chains`` in a program.

A conversion between two float formats can have a scale, such as a power of two. Then a multiplication by a number in front of
``quantize`` or behind ``dequantize`` is a part of the conversion::

    device.realize("quantize", ("mul", "a", 0.25))      ("quantize", "a", 4.0), since quantize divides by its scale

These answers are about elementwise computations, reductions and conversions. ``windows`` lists the operations that pool an image,
``moves`` those that only move numbers, and ``products`` the matrix products of small floats. ``scaled`` has the operations that
multiply whole matrices of integers, or convolve an image, and scale the sums in the same step. Block-scaled formats are left out,
since their conversion also computes scales. Only a product takes them, with scales of 1, which leave a number as it is.

An operation that rounds to integers has ``ties`` from ``conversions`` in nums.py: halves go to the even integer, or away from zero.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from functools import cached_property
import re

import numpy as np

from ..numerics.computations import REFERENCES
from ..numerics.data_format import BYTES, F32, DataFormat, FloatType, IntegerType, only_scales
from .computations import COMPUTATIONS, CONVERSION, ELEMENTWISE, POOLING, REDUCTION
from .operations import Use, arguments as uses, format_rows, operations, refusal, steps
from .policy import forbidden
from .steps import flow, plain, steady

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
WHOLE_PRODUCTS = "matmul", "conv_2d_nhwc_hwcf"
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


def holds(kind, scale):
    """Is this number one that a scale of this type can be?"""
    return is_number(scale) and (kind.signed or scale > 0) and kind.decode(kind.encode(scale)) == scale


def nearest(kind, scale):
    """The number of this type for a scale, or None if the scale is outside of its range."""
    if not is_number(scale) or not kind.min_positive <= scale <= kind.max:
        return None
    return kind.decode(kind.encode(scale))


def nodes(term):
    """Every computation inside of a term, each one once."""
    if not isinstance(term, tuple):
        return set()
    return {term}.union(*map(nodes, term[1:]))


@dataclass(frozen=True)
class Offer:
    """One operation that computes on tensors of numbers without block scales. ``scale`` is the place and the type of the operand that
    only is a scale, if not every FP32 number is one. ``ties`` says where halves go if it rounds to integers: "even" or "away".
    ``rounding`` is the entry of ``tolerances`` in nums.py that a program may be off by if it rounds in another way. ``ratio`` is like
    ``scale``, for an operation that adds two tensors with a scale each: the scale of the first one divided by that of the second."""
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
    scale: tuple[int, FloatType] | None = None
    ties: str = "even"
    rounding: str | None = None
    ratio: tuple[int, FloatType] | None = None
    design: object = field(default=None, compare=False, repr=False)

    @property
    def scales_in(self):
        """The type of the scale, or None if every FP32 number is one."""
        return self.scale and self.scale[1]

    def holds(self, scale, ratio=None):
        """Is this number one that the operation can scale by? Its settings may not have room for every pair of a scale and a ratio."""
        if ratio is None:
            return holds(self.scale[1], scale)
        numbers = {self.operands[place][0]: (kind, number) for (place, kind), number in ((self.ratio, ratio), (self.scale, scale))}
        return all(holds(*one) for one in numbers.values()) and refusal(self.design, Use(self.operation, dict(self.formats), {
            name: kind.encode(number) for name, (kind, number) in numbers.items()})) is None

    @property
    def scale_is_optional(self):
        """Can a program go without the scale? It can for a conversion of floats."""
        return self.scale is not None and not self.exact

    def unscaled(self):
        """The same operation with the scale 1, which no program can change. A step that only multiplies by it goes away."""
        place = self.scale[0]
        return replace(self, kinds=self.kinds[self.kinds[0] == "mul":], operands=self.operands[:place] + self.operands[place + 1:], scale=None)

    @property
    def exact(self):
        """Does it compute with integers, so that a result has to be equal?"""
        return self.elements[0].startswith("i")

    @property
    def leading(self):
        """Does a reduction leave one number for each index on the inside, such as for each column?"""
        return self.results[-1][1] == self.operands[0][1][1:]


def formats_of(design):
    """The number formats of a design by name, without raw bytes."""
    return {name: DataFormat.from_record(name, row) for name, row in design.numerics["formats"].items()
            if name != "bytes" and (row["kind"] != "floating" or "exponent_bits" in row)}


def float_elements(design):
    """The MLIR types of the floats in the formats of a design, such as bf16 and f8E4M3FN."""
    return frozenset(kind.element.mlir for kind in formats_of(design).values() if isinstance(kind.element, FloatType))


def _rounds(design, name):
    """How a design rounds to an integer format, as fields of an offer."""
    record = design.numerics.get("conversions", {}).get(name, {})
    return {"ties": record.get("ties", "even"), "rounding": record.get("tolerance")}


def _offers(design):
    formats, banned = formats_of(design), forbidden(design)
    for name, record in operations(design.isa).items():
        groups = {COMPUTATIONS[kind].group for kind in steps(record)}
        if not groups <= {ELEMENTWISE, REDUCTION, CONVERSION} or "init" in record or banned.keys() & {*record["instructions"]}:
            continue
        if not plain(record):
            continue
        for used, _ in format_rows(record):
            kinds = [formats.get(used[key]) for key in used if record["operands"][key]]
            if any(kind is None or kind.scales or kind.codebook for kind in kinds):
                continue
            read = [key for key in record["operands"] if key not in record["results"]]
            fixed = record.get("constants", {})
            after = formats[used[record["results"][0]]].element
            found = Offer(name, tuple(steps(record)), tuple((key, tuple(record["operands"][key])) for key in read),
                          tuple((read.index(key), float(value)) for key, value in fixed.items()),
                          tuple((key, tuple(record["operands"][key])) for key in record["results"]),
                          (formats[used[read[0]]].element.mlir, after.mlir), tuple(used.items()), record.get("tolerance"),
                          tuple(_limits(record, read, after)) if isinstance(after, FloatType) else (),
                          len({tuple(where) for key, where in record.get("storage", {}).items() if record["operands"][key]}) <= 1,
                          next(((place, formats[used[key]].element) for place, key in enumerate(read)
                                if only_scales(formats[used[key]].element)), None))
            if all(isinstance(kind.element, FloatType) for kind in kinds):
                yield found
            elif not any(isinstance(kind.element, FloatType) for kind in kinds):
                if "quantize" in found.kinds:
                    ratio, scale = [None, None, *((place, formats[used[key]].element) for place, key in enumerate(read) if isinstance(
                        formats[used[key]].element, FloatType) and formats[used[key]].element != F32)][-2:]
                    found = replace(found, **_rounds(design, used[record["results"][0]]), ratio=ratio, scale=scale, design=design)
                yield from (replace(found, elements=(kind, after.mlir)) for kind in _loaded(design, formats, name, used))
            break


def _loaded(design, formats, name, used):
    """The integer types that every tensor which an operation reads can have in the memory of the host. Another format row, or the
    copy that brings an operand to its place on the device, may widen it."""
    record, found = operations(design.isa)[name], []
    for key, index in record["operands"].items():
        if not index or key in record["results"]:
            continue
        rows = [row for row, _ in format_rows(record)]
        if record["storage"][key] != ["host"]:
            rows = [{key: row[x], **{other: used[other] for other in used if other != key}}
                    for copy in operations(design.isa).values() if steps(copy) == ["copy"]
                    for x, y in [(next(iter(copy["operands"])), copy["results"][0])]
                    if copy["storage"][x] == ["host"] and copy["storage"][y] == record["storage"][key]
                    for row, _ in format_rows(copy) if row[y] == used[key]]
        found.append({formats[row[key]].element.mlir for row in rows if row[key] in formats and all(
            row[other] == used[other] for other in used if other != key)})
    return sorted(set.intersection(*found), key=lambda kind: int(kind[1:]))


def _takes(offer, wanted):
    """Does the hardware take these arguments? ``wanted`` has pairs of an argument, or of the only number it can be, and its value. What
    also depends on the size of an image is no reason against it, since a compiler can cut the image."""
    given = {}
    return all((given.setdefault(size, value) if isinstance(size, str) else size) == value for size, value in wanted) and refusal(
        offer.design, Use(offer.operation, dict(offer.formats), given)) is None


@dataclass(frozen=True)
class WindowOffer:
    """One operation that pools the numbers in the windows of an image (rows, columns, channels). Numbers around the image take no
    part in ``max`` and ``min``, and count as 0 for ``mean``. ``pads`` has the arguments of the operation for the padding (top, left,
    bottom, right), or the only number that each can have."""
    operation: str
    kind: str
    element: str        # MLIR type of the image and of the result
    formats: tuple[tuple[str, str], ...]
    design: object = field(compare=False, repr=False)
    pads: tuple = (0, 0, 0, 0)
    ties: str = "even"
    rounding: str | None = None
    tolerance: str | None = None
    scales_in = None

    @property
    def kinds(self):
        return (self.kind, "quantize") if self.averages else (self.kind,)

    @property
    def averages(self):
        return self.kind.endswith("mean")

    def fits(self, window, strides, pads=(0, 0, 0, 0)):
        """Does it take a window of these sizes that moves by these steps? Each window has to reach the image."""
        attributes = {"strides": [1, 1], "dilations": [1, 1], **next(
            step.attributes for step in flow(operations(self.design.isa)[self.operation]) if step.kind == self.kind)}
        return all(pad < size for pad, size in zip(pads, (*window, *window))) and _takes(self, zip(
            (*attributes["window"], *attributes["strides"], *attributes["dilations"], *self.pads), (*window, *strides, 1, 1, *pads)))


def _window_offers(design):
    formats, banned = formats_of(design), forbidden(design)
    for name, record in operations(design.isa).items():
        kinds = [step.kind for step in steady(record)]
        pools = [kind for kind in kinds if COMPUTATIONS[kind].group == POOLING]
        if len(pools) != 1 or banned.keys() & {*record["instructions"]}:
            continue
        averages = pools[0].endswith("mean")
        if kinds != (["cast", *pools, "quantize"] if averages else pools):
            continue
        for used, _ in format_rows(record):
            elements = {formats[kind].element if kind in formats else None for kind in used.values()}
            if len(elements) == 1 and None not in elements and not any(formats[kind].scales or formats[kind].codebook for kind in used.values()):
                element, = elements
                yield WindowOffer(name, *pools, element.mlir, tuple(used.items()), design, _pads(record, pools[0], element),
                                  **_rounds(design, used[record["results"][0]]) if averages else {}, tolerance=record.get("tolerance"))


def _pads(record, kind, element):
    """The arguments for the rows and columns that a pooling adds around an image, if they hold numbers that change no result."""
    for step in flow(record) if isinstance(element, IntegerType) else ():
        harmless = {"max": element.min, "min": element.max}.get(kind.rpartition("_")[2], 0)
        if step.kind == "pad" and step.attributes.get("value", 0) == harmless:
            rows, columns = (step.attributes["amounts"].get(axis, (0, 0)) for axis in record["operands"][step.inputs[0]][:2])
            found = rows[0], columns[0], rows[1], columns[1]
            if all(isinstance(amount, int) or amount.isidentifier() for amount in found):
                return found
    return 0, 0, 0, 0


@dataclass(frozen=True)
class ScaledOffer:
    """One operation that multiplies matrices of integers, or convolves an image (rows, columns, channels) with kernels, and scales
    the sums to narrow integers. It may add a bias to each column or kernel and apply relu before. With ``per_channel`` each of them also
    has a scale of its own, which is an operand. Its tensors are in the memory of the host, so they can have any size: a compiler cuts
    them into pieces. ``elements`` has the MLIR types of both factors and of the result."""
    operation: str
    kinds: tuple[str, ...]
    elements: tuple[str, str]
    bias: str | None
    scale: FloatType
    formats: tuple[tuple[str, str], ...]
    design: object = field(compare=False, repr=False)
    ties: str = "even"
    rounding: str | None = None
    per_channel: bool = False
    tolerance: str | None = None

    @property
    def scales_in(self):
        return self.scale

    def holds(self, scale):
        return holds(self.scale, scale)

    def spans(self, scales):
        """Can the kernels have these scales? One between two numbers of the format is rounded, within ``tolerance``."""
        return all(0 <= scale <= self.scale.max for scale in scales)

    def fits(self, kernel, strides, dilations, pads):
        """Does it take kernels of this size (rows, columns) that move by these steps, and an image with this padding (top, left,
        bottom, right)? A product has no window."""
        axes = _axes(operations(self.design.isa)[self.operation])
        return (all(axis[-1] != 0 for axis in axes) or not any(pads)) and _takes(self, (
            pair for axis, *values in zip(axes, kernel, strides, dilations, pads) for pair in zip(axis, values)))


def _axes(record):
    """For the rows and columns of a convolution, what says the size of the kernel, the stride, the dilation and the padding: an argument,
    or the only number it can be. None if an index of the image is another expression."""
    image, kernel = [*record["operands"].values()][:2]
    result, found = record["operands"][record["results"][0]], []
    for place, inside, moved in zip(image, kernel[:2], result):
        match = re.fullmatch(rf"{moved}(?: \* (\w+))? \+ {inside}(?: \* (\w+))?(?: - (\w+))?", place)
        if match is None:
            return None
        found.append((inside, match[1] or 1, match[2] or 1, match[3] or 0))
    return found


def _scaled_offers(design):
    formats, banned = formats_of(design), forbidden(design)
    for name, record in operations(design.isa).items():
        operands, (kind, *rest), (result, *_) = record["operands"], steps(record), record["results"]
        extra = [part for part in ("add", "max") if part in rest]
        if kind not in WHOLE_PRODUCTS or rest != [*extra, "mul", "quantize"] or "init" in record or (
                not plain(record)) or banned.keys() & {*record["instructions"]} or any(
                    record.get("storage", {}).get(key) != ["host"] for key, index in operands.items() if index):
            continue
        first, second, *others, scale = (key for key in operands if key not in record["results"])
        a, b, y = (operands[key] for key in (first, second, result))
        whole = (a, b) == ([y[0], b[0]], [b[0], y[1]]) if kind == "matmul" else _axes(record) and (a[2], b[3]) == (b[2], y[2])
        bias = others[0] if "add" in extra else None
        zeros = others[len(extra) - 1:] if "max" in extra else []
        if not whole or operands[scale] not in ([], y[-1:]) or bias and operands[bias] != y[-1:] or (
                record.get("constants", {}) != dict.fromkeys(zeros, 0)):
            continue
        used, _ = format_rows(record)[0]
        kinds = {key: formats[used[key]].element for key in used if used[key] in formats and not (
            formats[used[key]].scales or formats[used[key]].codebook)}
        if kinds.keys() == used.keys() and kinds[first] == kinds[second] and isinstance(kinds[scale], FloatType) and not any(
                isinstance(kinds[key], FloatType) for key in used if key != scale):
            yield ScaledOffer(name, (kind, *rest), (kinds[first].mlir, kinds[result].mlir), bias and kinds[bias].mlir, kinds[scale],
                              tuple(used.items()), design, **_rounds(design, used[result]), per_channel=operands[scale] != [],
                              tolerance=record.get("tolerance"))


@dataclass(frozen=True)
class MoveOffer:
    """One operation that moves a matrix of any size, or a part of one, and changes no number. A step with it is one of ``kinds``,
    which are ``transpose``, or ``slice`` and ``insert_slice``."""
    operation: str
    kinds: tuple[str, ...]
    element: str


def _move_offers(design):
    """A row that transposes, and the first copy from the host to each memory together with one from there back. Such a copy moves
    bytes, and it needs a pitch in the memory of the host to reach a part of a matrix."""
    formats, banned, into, back = formats_of(design), forbidden(design), {}, {}
    stored = {used[key] for record in operations(design.isa).values() for used, _ in format_rows(record)
              for key, index in record["operands"].items() if index}
    elements = sorted({formats[name].element.mlir for name in stored & formats.keys() if not (
        formats[name].codebook or formats[name].element.bits % 8 or only_scales(formats[name].element))})
    for name, record in operations(design.isa).items():
        (first, index), *_ = record["operands"].items()
        last, used, row = record["results"][0], *format_rows(record)[0]
        if banned.keys() & {*record["instructions"]} or len(index) != 2:
            continue
        if steps(record) == ["transpose"] and record["operands"][last] == index[::-1] and used[first] in formats:
            yield MoveOffer(name, ("transpose",), formats[used[first]].element.mlir)
        elif steps(record) == ["copy"] and {*used.values()} == {BYTES}:
            places = record.get("storage", {})
            for near, far, found in ((first, last, into), (last, first, back)):
                if places.get(near) == ["host"] and f"{near}.pitch" in uses(record, row):
                    found.setdefault(tuple(places.get(far, ())), name)
    for memory in into:
        if memory in back:
            yield from (MoveOffer(f"{into[memory]}_then_{back[memory]}", ("slice", "insert_slice"), element) for element in elements)


@dataclass(frozen=True)
class ProductOffer:
    """The matrix product of small floats, for matrices of any size. The arrays of a design can round in different ways. A
    compiler chooses one for each tile of the result, and the sum goes along its axis in order."""
    element: str        # MLIR types of the factors and of the result
    result: str
    arrays: tuple[tuple[str, int | None], ...]      # (entry of ``products`` in nums.py, how many products an instruction adds up)
    layouts: tuple[bool, ...]       # may the second factor come transposed? First the way that the arrays read it
    operation: str = "matmul"
    kinds = ("matmul",)


def _products(design):
    from ..dialects.virtual import virtual_tile_signatures
    from .mappings import is_tile

    formats, banned, arrays = formats_of(design), forbidden(design), {}
    turned = {signature.transposed for name, signature in virtual_tile_signatures(design).items() if is_tile(design, name)}
    for record in operations(design.isa).values():
        if steps(record) != ["matmul"] or "product" not in record or banned.keys() & {*record["instructions"]}:
            continue
        for used, _ in format_rows(record):
            a, b, result = (formats.get(used[key]) for key in ("a", "b", record["results"][0]))
            if None not in (a, b, result) and a.element == b.element and isinstance(a.element, FloatType) and a.element.bits == 8 and not (
                    a.codebook or b.codebook or result.scales):
                depth = (record.get("sizes") or {}).get("k")
                arrays.setdefault((a.element.mlir, result.element.mlir), {})[record["product"], depth] = None
    turns = any(steps(record) == ["transpose"] and not banned.keys() & {*record["instructions"]}
                for record in operations(design.isa).values())
    for (element, result), found in arrays.items():
        if len(turned) == 1:
            first, = turned
            yield ProductOffer(element, result, tuple(found), (first, not first) if turns else (first,))


def _joined(design, offers):
    """Pairs of operations on integers of which the second reads the result of the first on the device."""
    records = operations(design.isa)
    for first in offers:
        for second in offers:
            made, taken = (records[one.operation]["storage"][key] for one, key in (
                (first, first.results[0][0]), (second, second.operands[0][0])))
            if made == taken != ["host"] and dict(first.formats)[first.results[0][0]] == dict(second.formats)[second.operands[0][0]] and (
                    second.elements[0] == first.elements[1]):
                yield replace(
                    first, operation=f"{first.operation}_then_{second.operation}", kinds=first.kinds + second.kinds,
                    operands=first.operands + second.operands[1:], results=second.results,
                    constants=first.constants + tuple((place + len(first.operands) - 1, number) for place, number in second.constants),
                    elements=(first.elements[0], second.elements[1]), formats=first.formats + second.formats,
                    ties=second.ties, rounding=second.rounding, scale=second.scale and (second.scale[0] + len(first.operands) - 1, second.scale[1]))


def _limits(record, read, element):
    """Where to keep an operand inside of the ``domain`` of an operation. Beyond some limits the right result is always the same
    number, and ``exp(x)`` becomes ``exp(max(x, -334))`` on a device that computes exp(-400) wrong. The program has to keep the
    other limits."""
    for key, domain in record.get("domain", {}).items():
        if key in record["results"]:
            continue
        for keep, limit in zip(("max", "min"), domain):
            if limit is not None:
                with np.errstate(all="ignore"):
                    beyond = REFERENCES[steps(record)[0]](np.array([1, 2, 16, 1024]) * np.float64(limit))
                if len({element.encode(float(number)) for number in beyond}) == 1:
                    yield read.index(key), keep, float(limit)


class Device:
    """What a design computes with single operations on tensors. ``admitted`` leaves out operations by their name, and with
    ``scale=True`` it says whether a conversion may come with a scale."""

    def __init__(self, design, admitted=None):
        from merlin.compiler.interface.operation import written

        self.design, self._admitted = design, admitted
        single = [offer if not offer.scale_is_optional or admitted is None or admitted(offer.operation, scale=True) else offer.unscaled()
                  for offer in _offers(design)]
        found = single + [*_joined(design, [offer for offer in single if offer.exact])]
        self.offers = sorted((offer for offer in found if (admitted is None or admitted(offer.operation)) and written(offer)),
                             key=lambda offer: not offer.in_place)
        self.floating = [offer for offer in self.offers if not offer.exact]
        self.chains = sorted((offer for offer in self.offers if offer.exact), key=lambda offer: -len(offer.kinds))
        self.windows = [offer for offer in _window_offers(design) if admitted is None or admitted(offer.operation)]
        self.moves = [offer for offer in _move_offers(design) if admitted is None or admitted(offer.operation)]
        self.scaled = [offer for offer in _scaled_offers(design) if admitted is None or admitted(offer.operation)]
        self._found = {}

    @cached_property
    def products(self):
        return [offer for offer in _products(self.design) if self._admitted is None or self._admitted(offer.operation)]

    def keep(self, integers):
        """Leave out the operations on floats or, without ``integers``, those on integers."""
        self.floating, self.chains = ([], self.chains) if integers else (self.floating, [])
        self.offers = self.chains or self.floating
        self.windows = [offer for offer in self.windows if offer.element.startswith("i") == integers]

    @cached_property
    def element(self):
        """The MLIR type that the elementwise operations on floats compute in, or None if there are none."""
        kinds = {offer.elements for offer in self.floating if CONVERSION not in {COMPUTATIONS[kind].group for kind in offer.kinds}}
        if len(kinds) > 1 or any(before != after for before, after in kinds):
            raise ValueError(f"{self.design.name}: the vector operations compute in several formats: {sorted(kinds)}")
        return next(iter(kinds))[0] if kinds else None

    def operation(self, name, *arguments):
        """The operations that do this one computation on floats. One with a fixed number needs this number, and a scale has to
        be a number that the operation holds."""
        return [offer for offer in self.floating if offer.kinds == (name,) and len(arguments) <= len(offer.operands) and all(
            place < len(arguments) and is_number(arguments[place]) and arguments[place] == value
            for place, value in offer.constants) and (
                offer.scale is None or len(arguments) <= offer.scale[0] or offer.holds(arguments[offer.scale[0]]))]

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
            return self._scaled((name, *self._limited(offers[0], arguments, inside)))
        if name in inside:
            return None
        key = name, tuple(argument if is_number(argument) else None for argument in arguments), inside
        if key not in self._found:
            stand_ins = [argument if is_number(argument) else f"#{place}" for place, argument in enumerate(arguments)]
            ways = [way for parameters, body in _RULES.get(name, ()) if (known := _bind(parameters, stand_ins)) is not None
                    and (way := self._build(body, known, (*inside, name))) is not None]
            self._found[key] = min(ways, key=lambda way: len(nodes(way)), default=None)
        return self._scaled(_fill(self._found[key], {f"#{place}": argument for place, argument in enumerate(arguments)}))

    def _scaled(self, term):
        """The same term, where a conversion also does a multiplication by a number next to it, if it can."""
        name, inner, *rest = term if isinstance(term, tuple) else (None, None)
        if not isinstance(inner, tuple):
            return term
        if name == "quantize" and inner[0] == "mul" and is_number(inner[2]) and inner[2]:
            found = name, inner[1], (*rest, 1.0)[0] / inner[2]
        elif name == "mul" and inner[0] == "dequantize" and is_number(rest[0]):
            found = "dequantize", inner[1], (*inner[2:], 1.0)[0] * rest[0]
        else:
            return term
        return self._scaled(found) if self.operation(*found) else term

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
