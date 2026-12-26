"""Take a lowered program apart into the computations of :mod:`merlin.contracts.isa.computations`.

An ATen operator may be larger than what one hardware operation does. The compiler lowers it to linalg on tensors, where
the parts can be seen. ``steps`` names them, in the order of the program::

    aten.softmax:  [{"computation": "reduce_max", "mlir": "linalg.reduce"}, {"computation": "sub", "mlir": "arith.subf"},
                    {"computation": "exp", "mlir": "math.exp"}, ...]

``mlir`` is the operation that does the computation. Several operations that together compute a larger entry of the list
form one step, and ``made_of`` lists what is inside::

    {"computation": "sigmoid", "made_of": [{"computation": "negf", ...}, {"computation": "exp", ...}, ...]}

Such an entry is found by its values, not by how it is written. A step without a ``computation`` has no name in the list.

Some things are no step. Constants are known before the program runs. A reshape moves nothing. A cast between two floating
or two integer types belongs to the formats of the computation around it, unless floating point is converted to or from a
type of 8 bits or less: that is ``quantize``, together with the rounding and the limits right before it, or ``dequantize``.
Arithmetic on positions, such as the index of a lookup, belongs to the lookup.
"""

from __future__ import annotations

from functools import cache
from itertools import permutations, product

import numpy as np
from xdsl.dialects.arith import Arith
from xdsl.dialects.builtin import (AnyFloat, DenseIntOrFPElementsAttr, FloatAttr, IndexType, IntegerAttr, IntegerType,
                                   TensorType, f32)
from xdsl.dialects.math import Math
from xdsl.ir import BlockArgument
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr

from merlin.contracts.isa.computations import COMPUTATIONS, ELEMENTWISE, computation_of
from merlin.contracts.numerics.computations import REFERENCES

# The order of the predicates in MLIR. The unordered comparisons differ only for NaN, and "ordered" is the opposite of isnan.
FLOAT_PREDICATES = (None, "equal", "greater", "greater_equal", "less", "less_equal", "not_equal", "isnan",
                    "equal", "greater", "greater_equal", "less", "less_equal", "not_equal", "isnan", None)
INTEGER_PREDICATES = ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "less", "less_equal",
                      "greater", "greater_equal")
RESIZING = {f"arith.{name}" for name in "extf truncf extsi extui trunci index_cast index_castui".split()}
NOTHING = {"tensor.empty", "tensor.dim", "tensor.cast", "arith.constant", "func.return", "linalg.yield", "scf.yield",
           "cf.assert"}
REDUCTIONS = {"add": "sum", "mul": "prod", "max": "max", "min": "min", "maxnum": "max", "minnum": "min",
              "logical_and": "and", "logical_or": "or"}
LIMITS = ("arith.select", "arith.max", "arith.min", "math.roundeven", "math.round", "math.floor", "math.ceil", "math.trunc")
SIGNED = {"arith.maxsi": "max", "arith.minsi": "min", "arith.maximumf": "max", "arith.minimumf": "min"}
# What one operation on scalars computes.
ELEMENTARY = {computation_of(op.name) for dialect in (Arith, Math) for op in dialect.operations}
POINTS = 600


class Unknown(Exception):
    """The value of this expression is not defined here."""


# region 1. Scalar expressions

def _operation(op):
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def _element(value):
    return value.type.element_type if isinstance(value.type, TensorType) else value.type


def _type(value):
    """f for floating point, i for integers, b for truth values."""
    kind = _element(value)
    return "f" if isinstance(kind, AnyFloat) else "b" if kind == IntegerType(1) else "i"


def conversion_in(op):
    """quantize from floating point to 8 bits or less, dequantize for the way back, or None."""
    name = _operation(op)
    if name in ("arith.fptosi", "arith.fptoui", "arith.truncf") and 1 < _element(op.results[0]).bitwidth <= 8:
        return "quantize"
    if name in ("arith.sitofp", "arith.uitofp", "arith.extf") and 1 < _element(op.operands[0]).bitwidth <= 8:
        return "dequantize"
    return None


def _resizes(op):
    """Does it only change the type, which belongs to the formats of the computation around it?"""
    return _operation(op) in RESIZING and conversion_in(op) is None


def computation_in(op):
    """The computation of one scalar operation."""
    name = _operation(op)
    if conversion := conversion_in(op):
        return conversion
    if name in ("arith.cmpf", "arith.cmpi"):
        return (FLOAT_PREDICATES if name.endswith("f") else INTEGER_PREDICATES)[op.predicate.value.data]
    name = computation_of(name)
    if _type(op.results[0]) == "b":
        return {"andi": "logical_and", "ori": "logical_or", "xori": "logical_xor"}.get(name, name)
    return name


def _apply(op, values):
    name = _operation(op)
    if name in RESIZING:
        return values[0]
    if name in ("arith.sitofp", "arith.uitofp"):
        return np.asarray(values[0], np.float64)
    if name in ("arith.fptosi", "arith.fptoui"):
        return np.nan_to_num(np.trunc(values[0]), nan=0, posinf=2.0**31, neginf=-2.0**31).astype(np.int64)
    computation = computation_in(op)
    if computation == "isnan":
        found = np.isnan(values[0]) | np.isnan(values[-1])
        return ~found if name == "arith.cmpf" and FLOAT_PREDICATES.index("isnan") == op.predicate.value.data else found
    if computation not in REFERENCES or COMPUTATIONS[computation].group != ELEMENTWISE:
        raise Unknown(name)
    return REFERENCES[computation](*values)


@cache
def is_elementwise(op):
    """Does this loop compute each element of its results on its own?"""
    return op.name == "linalg.generic" and all(kind.data.value == "parallel" for kind in op.get_iterator_types()) and (
        not any(inner.regions for inner in op.regions[0].block.ops))


@cache
def _maps(op):
    """The index maps of a loop. linalg.reduce has none."""
    return [] if op.name == "linalg.reduce" else [
        entry.data if hasattr(entry, "data") else entry for entry in op.get_indexing_maps()]


def forget():
    """Drop what is remembered about the operations of programs, which keeps these programs in memory."""
    for remembered in (is_elementwise, _maps, number):
        remembered.cache_clear()


def _identity(amap):
    return amap.num_dims == len(amap.results) and all(
        isinstance(entry, AffineDimExpr) and entry.position == i for i, entry in enumerate(amap.results))


def _source(value):
    """The value that a loop argument stands for: a constant, or the element that another elementwise loop computes."""
    while isinstance(value, BlockArgument) and (op := value.block.parent_op()).name in ("linalg.generic", "linalg.reduce"):
        operand = op.operands[value.index]
        if not is_elementwise(op) and value.index >= len(op.operands) - len(op.results):
            return value        # the running result of a reduction
        if number(operand) is not None:
            return operand
        if isinstance(operand, BlockArgument) or not is_elementwise(operand.owner) or op.name == "linalg.reduce" or (
                not is_elementwise(op) or not _identity(_maps(op)[value.index])):
            return value
        inner, place = operand.owner, operand.index
        if not _identity(_maps(inner)[len(inner.inputs) + place]):
            return value
        value = inner.regions[0].block.last_op.operands[place]
    return value


@cache
def number(value):
    """The number that this value always has, or None."""
    if isinstance(value, BlockArgument):
        source = _source(value)
        return None if source is value else number(source)
    op, name = value.owner, _operation(value.owner)
    if name == "arith.constant":
        held = op.value
        if isinstance(held, DenseIntOrFPElementsAttr):
            values = list(held.iter_values())
            return values[0] if values and values.count(values[0]) == len(values) else None
        held = held.value.data if isinstance(held, (FloatAttr, IntegerAttr)) else None
        return bool(held) if held is not None and _type(value) == "b" else held
    if name in RESIZING or name in ("tensor.splat", "linalg.fill", "tensor.expand_shape", "tensor.collapse_shape",
                                    "arith.sitofp") or name == "tensor.from_elements" and len(op.operands) == 1:
        return number(op.operands[0])
    return None


def numbers(value):
    """All numbers of a tensor that is a constant, or None."""
    while not isinstance(value, BlockArgument) and _operation(value.owner) in ("tensor.expand_shape", "tensor.collapse_shape"):
        value = value.owner.operands[0]
    held = None if isinstance(value, BlockArgument) or _operation(value.owner) != "arith.constant" else value.owner.value
    return list(held.iter_values()) if isinstance(held, DenseIntOrFPElementsAttr) else None


def _constant(value):
    """Is it known before the program runs?"""
    return number(value) is not None or not isinstance(value, BlockArgument) and (
        _operation(value.owner) in ("arith.constant", "tensor.empty")
        or _operation(value.owner) in ("tensor.from_elements", "tensor.expand_shape", "tensor.collapse_shape")
        and all(map(_constant, value.owner.operands)))


def _leaf(value):
    """Does it come from outside of the scalar operations, such as an element of an operand?"""
    return isinstance(value, BlockArgument) or not _operation(value.owner).startswith(("arith.", "math."))


def _quantized(value):
    """Is it the result of a conversion to 8 bits or less? An expression starts there: what comes before is rounded away."""
    return not isinstance(value, BlockArgument) and conversion_in(value.owner) == "quantize"


def _cone(value, stop=()):
    """The operations of an expression from the last to the first, its varying leaves and its constants."""
    inside, leaves, constants, pending, first, seen = [], [], [], [value], _source(value), set()
    while pending:
        value = pending.pop(0)
        value = value if value in stop else _source(value)
        if value in seen:
            continue
        seen.add(value)
        if number(value) is not None:
            constants.append(number(value))
        elif value in stop or _leaf(value) or value is not first and _quantized(value):
            leaves.append(value)
        else:
            inside.append(value)
            pending += value.owner.operands
    return [list(dict.fromkeys(found)) for found in (inside, leaves, constants)]


def widened(value):
    """The computed numbers of a narrower format that an expression widens, such as the BF16 numbers that an operator converts to
    FP32 for its own arithmetic. What comes before is rounded away, so an expression can start there."""
    before = {part.owner.operands[0] for part in _cone(value)[0] if _operation(part.owner) == "arith.extf"}
    return {part for part in before if not _leaf(_source(part)) and number(part) is None}


def computations(value, stop=()):
    """The names of the computations in an expression, without conversions."""
    return {computation_in(part.owner) for part in _cone(value, stop)[0]
            if _operation(part.owner) not in RESIZING and conversion_in(part.owner) is None}


def compares_before(value, stop=()):
    """Does an expression use truth values that a loop before it computes?"""
    return any(_type(part) == "b" and part.owner.parent is not value.owner.parent and part in part.owner.parent.last_op.operands
               for part in _cone(value, stop)[0])


def _evaluate(value, known):
    value = value if value in known else _source(value)
    if value not in known:
        if (constant := number(value)) is not None:
            return np.asarray(constant)
        if _leaf(value):
            raise Unknown("leaf")
        known[value] = _apply(value.owner, [_evaluate(operand, known) for operand in value.owner.operands])
    return known[value]


GRID = np.array([-60.0, -7.5, -3.0, -2.0, -1.5, -1.0, -0.5, -0.125, 0.0, 0.125, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 7.5, 60.0])
BEYOND = np.array([np.inf, -np.inf, np.nan, 1.0, 0.0])
WHOLE = np.array([-60, -7, -3, -2, -1, 0, 1, 2, 3, 7, 8, 60])


@cache
def _points(place, kind, beyond):
    grid = {"f": np.concatenate([GRID, BEYOND]) if beyond else GRID, "i": WHOLE, "b": np.array([False, True])}[kind]
    return np.random.default_rng(place).choice(grid, POINTS)


def _values(value, leaves):
    """The values of an expression for many values of its leaves."""
    kinds = tuple(map(_type, leaves))
    for beyond in (False, True):        # isinf and isfinite are the same everywhere on ordinary numbers
        known = {leaf: _points(i, kind, beyond) for i, (leaf, kind) in enumerate(zip(leaves, kinds))}
        with np.errstate(all="ignore"):
            values = np.broadcast_to(_evaluate(value, known), POINTS)
        if not np.all(values == values[0]):
            return values, kinds, beyond
    raise Unknown("the same everywhere")


@cache
def _reference(name, arguments, beyond):
    """The values of a computation. An argument is (number of a leaf, its kind) or a constant."""
    values = [_points(*argument, beyond) if isinstance(argument, tuple) else argument for argument in arguments]
    plain = len(COMPUTATIONS[name].operands)
    try:
        return np.asarray(REFERENCES[name](*values[:plain], **dict(zip(COMPUTATIONS[name].attributes, values[plain:]))))
    except (TypeError, ValueError, AttributeError):
        return None


def _same(actual, expected):
    if expected is None or actual.shape != expected.shape or (actual.dtype == bool) != (expected.dtype == bool):
        return False
    if actual.dtype == bool:
        return np.array_equal(actual, expected)
    largest = np.max(np.abs(actual), where=np.isfinite(actual), initial=0)      # (x + 1) * 1e-12 is not x * 1e-12
    return all(np.allclose(actual[part], expected[part], rtol=1e-5, atol=1e-9 * min(largest, 1), equal_nan=True)
               for part in (slice(8), slice(8, None)))        # most candidates already fail for a few values


def _recognize(values, kinds, beyond, constants=(), among=None):
    """The entries of the list with these values, given the kinds of the leaves and the constants they may use: {name: its
    arguments}. An argument is (number of a leaf, its kind) or a constant."""
    found = {}
    constants = list(dict.fromkeys(float(c) if "f" in kinds else c for c in constants))[:4]
    for extra in range(3 if constants else 1):
        for name, row in COMPUTATIONS.items():
            size = len(row.operands) + len(row.attributes)
            if row.group != ELEMENTWISE or size != len(kinds) + extra or among and name not in among:
                continue
            for places in permutations(range(size), len(kinds)):
                if any((kind == "b") != (row.elements == "b" or row.operands[place:place + 1] == (":bool",))
                       for place, kind in zip(places, kinds)):
                    continue
                for fixed in product(constants, repeat=extra):
                    rest = iter(fixed)
                    arguments = tuple((places.index(i), kinds[places.index(i)]) if i in places else next(rest)
                                      for i in range(size))
                    if name not in found and _same(values, _reference(name, arguments, beyond)):
                        found[name] = arguments
    return {name: arguments for name, arguments in found.items()        # they differ for NaN
            if name not in ("maxnum", "minnum") or name[:3] not in found}


def _entries(value, stop=()):
    """The entries of the list that this expression computes, or None if it changes nothing. A single operation counts if
    it computes something with fewer operands, such as the square of a number."""
    found = entries(value, stop)
    return None if found is None else [*found[0]]


@cache
def _strict_points(place, kind, constants):
    """Numbers around the constants of an expression, and small and large ones."""
    around = np.outer((-2, -1.01, -1, -0.99, -0.5, 0.5, 0.99, 1, 1.01, 2), [1e-30, 1e-6, *GRID, 88.0, 100.0, 300.0, 1e6, 1e30, *constants])
    grid = {"f": around[np.abs(around) <= np.finfo(np.float32).max], "b": np.array([False, True]),
            "i": np.unique(np.round(around[np.abs(around) < 1 << 31])).astype(np.int64)}[kind]
    rng = np.random.default_rng(place)
    return rng.permutation(np.concatenate([np.unique(grid), rng.choice(grid, 4 * POINTS)]))[:4 * POINTS]


def _holds(value, leaves, constants, name, arguments):
    """Does an entry that fits for ordinary numbers also give the small and large results of an expression? An upper limit of 100
    and a sum with 1e-10 only show there. An entry may be finite where the expression overflows on the way, and what is left of
    much larger numbers depends on the order of the operations."""
    constants = tuple(sorted({float(c) for c in constants if np.isfinite(c)}))
    kinds = tuple(map(_type, leaves))
    points = [_strict_points(i, kind, constants) for i, kind in enumerate(kinds)]
    values = [points[argument[0]] if isinstance(argument, tuple) else argument for argument in arguments]
    plain = len(COMPUTATIONS[name].operands)
    with np.errstate(all="ignore"):
        actual = np.broadcast_to(_evaluate(value, dict(zip(leaves, points))), points[0].shape)
        expected = np.asarray(REFERENCES[name](*values[:plain], **dict(zip(COMPUTATIONS[name].attributes, values[plain:]))))
        if actual.dtype == bool:
            return np.array_equal(actual, expected)
        left = 1e-12 * np.max([np.abs(row, dtype=float) for row in points], axis=0)
        return bool(np.all(~np.isfinite(actual) | (np.abs(actual - expected) <= 1e-3 * np.abs(actual) + left)))


def entries(value, stop=(), among=None):
    """The same with the arguments of each entry, and the leaves that these count. The entries ``among`` some names replace the
    expression in a program, so they have to agree everywhere."""
    inside, leaves, constants = _cone(value, stop)
    inside = [part for part in inside if not _resizes(part.owner)]
    if not inside or not 1 <= len(leaves) <= 3 or len(inside) == 1 and len(leaves) >= len(inside[0].owner.operands):
        return {}, leaves
    try:
        values, kinds, beyond = _values(value, leaves)
    except Unknown:
        return {}, leaves
    if any(_same(values, _points(i, kind, beyond)) for i, kind in enumerate(kinds)):
        return None
    found = _recognize(values, kinds, beyond, constants if len(inside) > 1 else (), among)
    return {name: arguments for name, arguments in found.items()
            if among is None or _holds(value, leaves, constants, name, arguments)}, leaves


def _last(value):
    """The step for the last operation of an expression. With a constant it can have its own entry, such as 1 / x."""
    op = value.owner
    names = _entries(value, {_source(operand) for operand in op.operands if number(operand) is None})
    return _group(names or [], [{"computation": computation_in(op), "mlir": _operation(op)}])


def _finest(value, stop=()):
    """One step for each operation of an expression, from the first to the last."""
    inside = [part for part in _cone(value, stop)[0] if not _resizes(part.owner)]
    return _unique([step for part in reversed(inside) for step in _last(part)])


def _expression(value, done):
    """The steps that compute a scalar value from its leaves."""
    value = _source(value)
    if value in done or number(value) is not None or _leaf(value) or isinstance(value.type, IndexType):
        return []
    done.add(value)
    if conversion_in(value.owner) == "quantize":
        source, limits = _limited(value.owner.operands[0])
        return _expression(source, done) + [{"computation": "quantize", "mlir": _operation(value.owner),
                                             **({"made_of": limits} if limits else {})}]
    stored = [leaf for leaf in _cone(value)[1] if _quantized(leaf)]
    before = [step for leaf in stored for step in _expression(leaf, done)]
    names = _entries(value)
    if names == [] and (start := widened(value)) and (names := _entries(value, start)):
        return before + [step for part in _cone(value, start)[1] for step in _expression(part, done)] + _group(
            names, _finest(value, start))
    return before + ([] if names is None else _group(names, _parts(value, set(stored) if names else done)))


def _limited(value):
    """The value before it is rounded and limited, and the steps that do this."""
    steps, value = [], _source(value)
    while not _leaf(value) and (name := _operation(value.owner)).startswith(LIMITS):
        inner = {_source(operand) for operand in value.owner.operands if number(operand) is None}
        if name == "arith.select":      # it chooses between a limit and the value that it has compared
            inner -= {condition := _source(value.owner.operands[0])}
            if _leaf(condition) or not _operation(condition.owner).startswith("arith.cmp") or not inner >= {
                    _source(operand) for operand in condition.owner.operands if number(operand) is None}:
                break
            steps.append(condition.owner)
        if len(inner) != 1:
            break
        steps.append(value.owner)
        value, = inner
    return value, _unique([{"computation": computation_in(op), "mlir": _operation(op)} for op in reversed(steps)])


def limited(value):
    """The scalar that ``value`` limits, with the lowest and the highest number that it can become."""
    source, _ = _limited(value)
    points = np.array([-1e30, 1e30, *GRID])
    try:
        values = np.broadcast_to(_evaluate(value, {source: points}), points.shape)
    except Unknown:
        return value, -np.inf, np.inf
    if source is _source(value) or not np.array_equal(values, np.clip(points, *values[:2])):
        return value, -np.inf, np.inf
    return source, *(float(limit) if abs(limit) < 1e30 else float(limit) * np.inf for limit in values[:2])


def source(value):
    """The value that a loop argument stands for: a constant, or the element that another elementwise loop computes."""
    return _source(value)


def limit_in(value):
    """("max" or "min", first, second) if ``value`` is the larger or the smaller one of two signed numbers, or None."""
    value = _source(value)
    if _leaf(value):
        return None
    if value.owner.name in SIGNED:
        return SIGNED[value.owner.name], *value.owner.operands
    if value.owner.name != "arith.select" or _leaf(compared := _source(value.owner.operands[0])) or (
            compared.owner.name not in ("arith.cmpi", "arith.cmpf")):
        return None
    predicate = compared.owner.predicate.value.data
    names = INTEGER_PREDICATES[:6] if compared.owner.name == "arith.cmpi" else FLOAT_PREDICATES
    larger = names[predicate] if predicate < len(names) else None

    def key(part):
        part = _source(part) if number(part) is None else number(part)
        loop = part.block.parent_op() if isinstance(part, BlockArgument) else None
        return part if loop is None or not is_elementwise(loop) else (loop.operands[part.index], _maps(loop)[part.index])

    (first, second), (chosen, other) = compared.owner.operands, value.owner.operands[1:]
    if larger not in ("greater", "greater_equal", "less", "less_equal") or {key(first), key(second)} != {key(chosen), key(other)}:
        return None
    return "max" if larger.startswith("greater") == (key(first) == key(chosen)) else "min", chosen, other


def limits(value):
    """(value, lowest, highest) for the scalar that ``value`` keeps between two numbers, whichever of them comes first."""
    lowest, highest = -np.inf, np.inf
    while (found := limit_in(value)) and (known := [number(part) for part in found[1:]]).count(None) == 1:
        place = known.index(None)
        limit, value = min(max(float(known[1 - place]), lowest), highest), _source(found[1 + place])
        lowest, highest = (limit, highest) if found[0] == "max" else (lowest, limit)
    return _source(value), lowest, highest


def unshifted(value):
    """The scalar that ``value`` adds 0 to or takes 0 from, as a quantized network does for a zero point of 0. For an integer, or a number
    that becomes one, this changes nothing."""
    value = _source(value)
    while not _leaf(value) and (name := computation_in(value.owner)) in ("add", "sub"):
        first, second = value.owner.operands
        if number(second) != 0 and (name == "sub" or number(first) != 0):
            break
        value = _source(first if number(second) == 0 else second)
    return value


def whole(value):
    """The integer that ``value`` is in a wider type or as a float."""
    value = unshifted(value)
    while not _leaf(value) and value.owner.name in ("arith.extsi", "arith.sitofp"):
        value = unshifted(value.owner.operands[0])
    return value


def scaling(value, limited=False):
    """(value, steps) for the scalar that ``value`` multiplies or divides by numbers in FP32, such as ("div", 9.0). If the result is
    ``limited`` to 0 and above, a relu in front of positive numbers makes no difference and is left out."""
    value, steps = unshifted(value), []
    while not _leaf(value) and _element(value) == f32:
        if limited and limits(value)[1:] == (0, np.inf) and all(factor > 0 for _, factor in steps):
            value = unshifted(limits(value)[0])
            continue
        if value.owner.name not in ("arith.mulf", "arith.divf"):
            break
        name, (first, second) = computation_in(value.owner), value.owner.operands
        if name == "mul" and number(second) is None:
            first, second = second, first
        if number(second) is None or name == "div" and not number(second):
            break
        steps.insert(0, (name, float(number(second))))
        value = unshifted(first)
    return value, steps


def round_alike(steps, others, integers):
    """Do two ways to scale these integers in FP32 round to the same int8 numbers?"""
    def rounded(steps):
        values = np.asarray(integers, np.float32)
        for name, factor in steps:
            values = values * np.float32(factor) if name == "mul" else values / np.float32(factor)
        return np.clip(np.rint(values), -128, 127)

    return np.array_equal(rounded(steps), rounded(others))


def one_scale(steps, integers):
    """The FP32 number that scales these integers to the same int8 numbers as all ``steps`` together, or None."""
    near = np.float32(np.prod([factor if name == "mul" else 1 / factor for name, factor in steps]))
    return next((float(scale) for scale in (near, *(np.nextafter(near, np.float32(end)) for end in (0, np.inf)))
                 if round_alike(steps, [("mul", scale)], integers)), None)


def scaled_integer(value):
    """(integer, scale) if ``value`` is ``sitofp(integer) * scale`` in FP32, or None."""
    value = _source(value)
    if _leaf(value) or value.owner.name != "arith.mulf" or _element(value) != f32:
        return None
    for number_, other in (value.owner.operands, value.owner.operands[::-1]):
        other = unshifted(other)
        if (scale := number(number_)) is not None and not _leaf(other) and other.owner.name == "arith.sitofp":
            return other.owner.operands[0], float(scale)
    return None


def rounded(value):
    """(float, lowest, highest) if ``value`` is the int8 number for this float, rounded to the nearest integer or the even one of two,
    and limited to ``lowest`` and ``highest``. None for anything else."""
    value = _source(value)
    if _leaf(value) or value.owner.name != "arith.fptosi" or _element(value) != IntegerType(8):
        return None
    before = _limited(unshifted(_limited(value.owner.operands[0])[0]))[0]
    points = np.concatenate([np.arange(-300, 300) / 2, np.arange(-300, 300) / 2 + 0.25, [-1e30, 1e30]])
    try:
        found = np.broadcast_to(_evaluate(value, {before: points}), points.shape)
    except Unknown:
        return None
    lowest, highest = (int(limit) for limit in found[-2:])
    return (before, lowest, highest) if lowest <= highest and np.array_equal(found, np.clip(np.rint(points), lowest, highest)) else None


def rounded_to_int8(value):
    """(float, lowest) if ``value`` is this float, rounded to the nearest integer or the even one of two, and limited to
    ``lowest`` and 127, where the lowest number is -128 or 0. It is also 0 for a relu that positive numbers scale after it. None for
    anything else."""
    found = rounded(value)
    if not found or found[1] not in (-128, 0) or found[2] != 127:
        return None
    inner, steps = scaling(found[0])
    return found[0], 0 if limits(inner)[1:] == (0, np.inf) and all(factor > 0 for _, factor in steps) else found[1]


def saturated(value):
    """(integer, lowest) if ``value`` is a wider integer that is limited to ``lowest`` and 127, where the lowest number is -128 or 0."""
    value = _source(value)
    if _leaf(value) or value.owner.name != "arith.trunci" or _element(value) != IntegerType(8):
        return None
    value, lowest, highest = limits(value.owner.operands[0])
    return (value, int(lowest)) if lowest in (-128, 0) and highest == 127 else None


def _group(names, parts):
    """One step for all parts, if they compute an entry of the list."""
    if not names or all(part["computation"] == names[0] for part in parts):
        return parts
    also = [name for name in names[1:] if name in ELEMENTARY]
    return [{"computation": names[0], **({"also": also} if also else {}), "made_of": _unique(parts)}]


def _parts(value, done):
    """The same for an expression that is not one entry of the list as a whole."""
    for middle in _cone(value)[0][1:]:      # clamp is the smaller one of a limit and of a larger one
        between = _cone(value, {middle})
        if middle in between[1] and len(between[0]) > 1 and (names := _entries(value, {middle})):
            return _expression(middle, done) + _group(names, _finest(value, {middle}))
    op = value.owner
    parts = [step for operand in op.operands for step in _expression(operand, done)]
    return parts if _resizes(op) else parts + _last(value)


def _unique(steps):
    return [step for i, step in enumerate(steps) if step not in steps[:i]]

# endregion


# region 2. Loops

def axes_of(expression):
    """The loops in one entry of an index map."""
    if isinstance(expression, AffineDimExpr):
        return {expression.position}
    if isinstance(expression, AffineConstantExpr):
        return set()
    return axes_of(expression.lhs) | axes_of(expression.rhs)


def _movement(source, result, shape):
    """What it means to read an operand with this index map: nothing, or a movement."""
    plain = [axes_of(entry) for entry in source.results]
    if any(not isinstance(entry, (AffineDimExpr, AffineConstantExpr)) for entry in source.results):
        return "slice"
    if any(isinstance(entry, AffineConstantExpr) and size != 1 for entry, size in zip(source.results, shape)):
        return "extract"
    order, whole = [next(iter(axes)) for axes in plain if axes], [
        entry.position for entry in result.results if isinstance(entry, AffineDimExpr)]
    if order != [axis for axis in whole if axis in order]:
        return "transpose"
    return "broadcast" if len(order) < len(whole) and any(size != 1 for size in shape) else None


def factors_of(value):
    """The two operands of a loop that this value is the product of, or None."""
    value = _narrow(value)
    if _leaf(value) or computation_in(value.owner) != "mul":
        return None
    factors = [_narrow(factor) for factor in value.owner.operands]
    return factors if factors[0] is not factors[1] and all(isinstance(factor, BlockArgument) for factor in factors) else None


def contraction_of(value, kept):
    """The name of the sum of this value over all loops except the kept ones, if it is a product of two operands."""
    if (factors := factors_of(value)) is None:
        return None
    maps = [_maps(factor.block.parent_op())[factor.index] for factor in factors]
    axes = [[axes_of(entry) for entry in amap.results] for amap in maps]
    first, second = (set().union(*entries) for entries in axes)
    groups = first & second & kept        # an entry with such an axis counts channels, and no window moves over them
    if window := {axis for entry in (*axes[0], *axes[1]) if len(entry) > 1 and not entry & groups for axis in entry} - kept:
        layout, kernel = {1: ("nwc", "w"), 2: ("nhwc", "hw"), 3: ("ndhwc", "dhw")}[len(window)]
        single = {axis for factor, entries in zip(factors, axes) for entry, size in zip(
            entries, factor.block.parent_op().operands[factor.index].type.get_shape()) if size == 1 for axis in entry}
        depthwise = bool(groups)
        if depthwise and not (first & second) - window - single <= kept:
            return None         # several channels in each group
        return f"{'depthwise_' if depthwise else ''}conv_{len(window)}d_{layout}_{kernel}{'c' if depthwise else 'cf'}"
    summed, only_first, only_second = (first & second) - kept, bool(first - second), bool(second - first)
    if first & second & kept:
        return "batch_matmul" if summed and (only_first or only_second) else None
    return {(True, True): "matmul" if summed else None, (True, False): "matvec", (False, True): "vecmat",
            (False, False): "dot"}[only_first, only_second]


def starts_contraction(op):
    """The contraction that an elementwise loop starts, if a reduction adds up its products right after it."""
    use = op.results[0].get_user_of_unique_use() if len(op.results) == 1 and is_elementwise(op) else None
    if use is None or use.name != "linalg.reduce" or not _identity(_maps(op)[-1]):
        return None
    block = use.regions[0].block
    ends = block.last_op.operands[0]
    if len(use.results) != 1 or isinstance(ends, BlockArgument) or computation_in(ends.owner) != "add" or (
            set(ends.owner.operands) != set(block.args)):
        return None
    kept = set(range(_maps(op)[-1].num_dims)) - set(use.dimensions.get_values())
    return contraction_of(op.regions[0].block.last_op.operands[0], kept)


def _terms(value, accumulator):
    """The parts of an expression that do not depend on the running result."""
    value = _source(value)
    if value is accumulator or number(value) is not None:
        return []
    if _leaf(value) or accumulator not in _cone(value)[1]:
        return [value]
    return [term for operand in value.owner.operands for term in _terms(operand, accumulator)]


def combined(value, accumulator):
    """(how, term) if ``value`` is ``how(accumulator, term)``, such as ("add", term) in a loop that adds up its terms."""
    terms = list(dict.fromkeys(_terms(value, accumulator)))
    # The largest number stays the same, whichever position is kept for equal ones.
    positions = [term for term in terms if term in accumulator.block.args[accumulator.index:] or not _leaf(term) and all(
        _type(leaf) == "i" for leaf in _cone(term)[1])] if len(terms) > 1 else []
    terms = [term for term in terms if term not in positions]
    terms = [term for term in terms if not any(set(_cone(term, {other})[1]) <= {other} for other in terms if other is not term)]
    if len(terms) != 1:
        return None
    term, = terms
    try:
        values, kinds, beyond = _values(value, [accumulator, term, *positions])
    except Unknown:
        return None
    how = _recognize(values, kinds[:2], beyond, among=REDUCTIONS)
    return (next(iter(how)), term) if how else None


def _reduction(value, accumulator, result, done):
    """The steps of ``accumulator = combine(accumulator, term)``."""
    if (found := combined(value, accumulator)) is None:
        return None
    combine, term = found
    name = REDUCTIONS[combine]
    kept = set().union(*map(axes_of, result.results)) if result else None
    if result is None:
        if isinstance(term, BlockArgument) and term.block.parent_op().operands[term.index].owner in done:
            return []           # a contraction, which its first loop has named
        return _expression(term, done) + [{"computation": f"reduce_{name}", "mlir": "linalg.reduce"}]
    maps = dict(zip(accumulator.block.args, _maps(accumulator.block.parent_op())))
    if combine == "add" and (contraction := contraction_of(term, kept)):
        return [{"computation": contraction, "mlir": "linalg.generic"}]
    windows = {axis for leaf in _cone(term)[1] if leaf in maps for entry in maps[leaf].results if len(axes_of(entry)) > 1
               for axis in axes_of(entry)} - kept
    if 1 <= len(windows) <= 3 and (pooling := f"pooling_{('nwc', 'nhwc', 'ndhwc')[len(windows) - 1]}_{name}") in COMPUTATIONS:
        return _expression(term, done) + [{"computation": pooling, "mlir": "linalg.generic"}]
    return _expression(term, done) + [{"computation": f"reduce_{name}", "mlir": "linalg.generic"}]


def _narrow(value):
    """The value before it was made wider."""
    value = _source(value)
    while not _leaf(value) and _operation(value.owner) in RESIZING:
        value = _source(value.owner.operands[0])
    return value


def _passed_on(op):
    """Is every result only read by elementwise loops, which then contain it?"""
    maps = _maps(op)[len(op.inputs):]
    return all(result.uses.get_length() and _identity(amap) and all(
        is_elementwise(use.operation) and _identity(_maps(use.operation)[use.index]) for use in result.uses)
        for result, amap in zip(op.results, maps))


def _loop(op, done):
    """The steps of a linalg operation with a scalar body."""
    block, maps = op.regions[0].block, _maps(op)
    yields, first = list(block.last_op.operands), len(op.operands) - len(op.results)
    if nested := [inner for inner in block.walk() if inner.regions]:
        return [{"computation": None, "mlir": _operation(inner)} for inner in nested]
    # A value at a computed position.
    steps = [{"computation": "gather", "mlir": "tensor.extract"} for inner in block.ops
             if _operation(inner) == "tensor.extract"][:1]
    if contraction := starts_contraction(op):
        done.add(op)
        return [{"computation": contraction, "mlir": op.name}]
    if is_elementwise(op):
        read = {leaf for value in yields for leaf in _cone(value)[1]}
        for argument, amap in zip(block.args[:first], maps):
            kind = argument in read and not _constant(op.operands[argument.index]) and _movement(
                amap, maps[first], op.operands[argument.index].type.get_shape()
                if isinstance(op.operands[argument.index].type, TensorType) else ())
            steps += [{"computation": kind, "mlir": op.name}] if kind else []
        if _passed_on(op):
            return steps
        for value in yields:
            _, leaves, _ = _cone(value)
            if any(not isinstance(leaf, BlockArgument) and _operation(leaf.owner) == "linalg.index" for leaf in leaves):
                steps.append({"computation": "iota", "mlir": "linalg.index"})
            found = _expression(value, done)
            if not found and not steps and number(value) is None and not _leaf(source := _source(value)) and (
                    computation_of(_operation(source.owner)) == "cast"):
                found = [{"computation": "cast", "mlir": _operation(source.owner)}]
            steps += found
        return steps
    for place, value in enumerate(yields):
        found = _reduction(value, block.args[first + place], maps[first + place] if maps else None, done)
        if found is None and place and steps and steps[-1]["computation"] in ("reduce_max", "reduce_min") and any(
                _operation(inner) == "linalg.index" for inner in block.ops):
            found = [{"computation": steps[-1]["computation"].replace("reduce_", "arg"), "mlir": op.name}]
        steps += [{"computation": None, "mlir": op.name}] if found is None else found
        if found and steps[-1]["computation"] == "reduce_sum" and not _constant(op.operands[first + place]):
            steps.append({"computation": "add", "mlir": op.name})
    return steps

# endregion


# region 3. Programs

def steps(module):
    """The steps of a program, each one once."""
    functions = [op for op in module.ops if op.name == "func.func" and op.body.blocks]
    return _unique([step for function in functions for step in _block(function.body.block, set())])


def flow(module):
    """The operations of a program in order, each as its steps and the numbers of the operations that its operands come from.
    An operand that comes from outside of the program, such as an input or a weight, has the number None."""
    found, origin = [], {}
    for function in (op for op in module.ops if op.name == "func.func" and op.body.blocks):
        done = set()
        for op in function.body.block.ops:
            # A loop also reads values that are not among its operands.
            read = [value for inner in op.walk() for value in inner.operands
                    if isinstance(value.type, TensorType) and not _constant(value) and not _made_in(value, op)]
            sources = set().union(*(origin.get(value, {None}) for value in read))
            if own := operation_steps(op, done):
                found.append((own, sources))
                sources = {len(found) - 1}
            origin |= {result: sources for result in op.results}
    return found


def _made_in(value, op):
    """Is it an empty tensor, or a value of a region of ``op``?"""
    if isinstance(value, BlockArgument):
        return value.block.parent_op() is not None and op.is_ancestor(value.block)
    return value.owner.name == "tensor.empty" or value.owner is not op and op.is_ancestor(value.owner)


def _block(block, done):
    return [step for op in block.ops for step in operation_steps(op, done)]


def operation_steps(op, done):
    """The steps of one operation of a program. ``done`` collects the scalar operations that belong to a step."""
    name = _operation(op)
    if name in NOTHING or op.results and all(map(_constant, op.results)):
        return []
    if op.name in ("scf.for", "scf.if", "scf.while"):
        return [{"computation": None, "mlir": name},
                *(step for region in op.regions for inner in region.blocks for step in _block(inner, done))]
    if name == "func.call":
        return [{"computation": None, "mlir": f"@{op.callee.string_value()}"}]
    if name.startswith(("arith.", "math.")):
        if all(_operation(use.operation).startswith(("arith.", "math.")) for use in op.results[0].uses):
            return []
        return _expression(op.results[0], done)
    if name in ("linalg.generic", "linalg.reduce"):
        return _loop(op, done)
    kind = computation_of(name)
    one = all(isinstance(value.type, TensorType) and value.type.element_count() == 1 or not isinstance(
        value.type, TensorType) for value in (*op.operands[:1], *op.results))
    if name in ("tensor.extract", "tensor.from_elements", "tensor.insert"):       # a scalar in a tensor of one element
        kind = "reshape" if one else {"tensor.extract": "extract", "tensor.insert": "insert_slice"}.get(name, "concat")
    return [] if kind == "reshape" else [{"computation": kind, "mlir": name}]

# endregion
