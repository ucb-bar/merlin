"""Decode a pure tensor body into the weighted sums it computes, and draw bodies of that form.

``decode`` runs a body on symbolic inputs. An element is a sum of input elements plus a constant until a scalar
operation makes it anything else. The scalar operations from there on are a tail over that sum, admitted only when it
equals a declared readout on every value the sum can reach. A sum of terms that were each scaled and rounded is the
scaled exact sum up to a bound, and nothing within that bound may change the result. Known values, tails and movement are
evaluated with the semantics of ``verification.reference``. Whatever cannot be shown exact raises ``RegionRefused``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from xdsl.dialects import arith, func, scf, tensor
from xdsl.dialects.builtin import (
    AffineMapAttr, DenseIntOrFPElementsAttr, FixedBitwidthType, Float32Type, Float64Type, FloatAttr, IndexType,
    IntegerAttr, IntegerType, TensorType, f32, i1, i8, i32, i64,
)
from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, ReduceOp, YieldOp
from xdsl.dialects import math as xmath
from xdsl.ir import Block
from xdsl.ir import Region as Body
from xdsl.ir.affine import AffineDimExpr, AffineExpr, AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.structured import _tensor_map
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.arithmetic import evaluate_scalar, signed_bounds
from merlin.contracts.numerics.readout import RECTIFIED, SCALED, UNSCALED, WRAPPED
from merlin.contracts.numerics.regions import OPAQUE
from merlin.verification import reference

COPY = "copy"
MAX_ELEMENTS = 1 << 22
MAX_ENUMERATED_SUMS = 1 << 20
MAX_DISTINCT_TAILS = 1 << 11
MAX_DRAWN_ITERATIONS = 1 << 14
MAX_LOOP_STEPS = 1 << 14

_MANTISSA = {Float32Type: 24, Float64Type: 53}
_CONVERSIONS = {
    "arith.extsi", "arith.trunci", "arith.index_cast", "arith.sitofp", "arith.fptosi", "arith.extf", "arith.truncf",
}
_PRODUCTS = {"arith.muli", "arith.mulf", "arith.divf"}
_SUMS = {"arith.addi": 1, "arith.addf": 1, "arith.subi": -1, "arith.subf": -1}
_MONOTONE_IN_VARIABLE = {
    "arith.sitofp", "arith.fptosi", "arith.extf", "arith.truncf", "arith.mulf", "arith.maximumf", "arith.minimumf",
    "arith.maxsi", "arith.minsi", "arith.negf", "arith.addf", "arith.subf", "math.roundeven",
}
ORDERED = 7  # the ``ord`` predicate of ``arith.cmpf``
_SEES_SIGN_OF_ZERO = {"arith.bitcast", "math.copysign"}
_ORDERED = {"arith.cmpi": range(2, 6), "arith.cmpf": (*range(2, 6), *range(9, 13))}


class RegionRefused(InterfaceError):
    """A body or region outside the declared linear regions, with a short reason code."""

    def __init__(self, code, op=None, detail=""):
        self.code, self.op = code, op
        super().__init__(": ".join(str(part) for part in (code, getattr(op, "name", None), detail) if part))


@dataclass(frozen=True)
class Linear:
    """``rows`` sums in row-major order. Terms are sorted by row and merged, with no zero weights.

    With ``n`` inputs, operand ``n + a * n + b`` multiplies element ``i`` of input ``a`` by element ``j`` of input ``b``,
    at column ``i * size(b) + j``.
    """

    rows: int
    row: np.ndarray
    operand: np.ndarray
    column: np.ndarray
    weight: np.ndarray
    constant: np.ndarray

    def inputs(self, count):
        """The inputs that some term reads."""
        operand = np.unique(self.operand)
        products = np.divmod(operand[operand >= count] - count, count)
        return {*operand[operand < count].tolist(), *np.concatenate(products).tolist()}


@dataclass(frozen=True)
class Region:
    """One dispatch result. A sum wraps in the accumulator format before its readout.

    ``linear.constant`` has the result's own type for a copy and is int64 for a sum.
    """

    linear: Linear
    result: TensorType
    exit: str
    scale: np.ndarray | None
    relu: bool


@dataclass(frozen=True)
class Access:
    """Source index = matrix @ (output dims + taps) + offset. Outside the source it contributes nothing."""

    operand: int
    matrix: tuple[tuple[int, ...], ...]
    offset: tuple[int, ...]
    weight: int = 1


@dataclass(frozen=True)
class _Step:
    """A tail operation. Each argument is another step, one constant per row, or None for the sum itself.

    Without an operation, the program computes some value no further from the first argument than the second.
    """

    op: object
    args: tuple


@dataclass(frozen=True)
class _Value:
    """One sum per row, then a tail.

    ``terms`` has four rows: output row, operand, input column and weight. Terms and constant count multiples of
    2**-shift. ``wraps`` is the type a sum is modulo, when it is not exact.
    """

    terms: np.ndarray
    constant: np.ndarray
    tail: _Step | None = None
    shift: int = 0
    wraps: IntegerType | None = None

    @property
    def known(self):
        return self.tail is None and not self.terms.size


@dataclass(frozen=True)
class _Case:
    """Rows sharing one tail. ``unit * sums`` decide it, ``values`` are its results and ``gain`` its rough factor."""

    rows: np.ndarray
    unit: int
    sums: np.ndarray
    values: np.ndarray
    gain: float


def _bounded(size, op=None):
    if size > MAX_ELEMENTS:
        raise RegionRefused("oversize", op, size)


def _shape(typ):
    return tuple(typ.get_shape()) if isinstance(typ, TensorType) else ()


def _size(typ):
    shape = _shape(typ)
    if min(shape, default=0) < 0:
        raise RegionRefused("unsupported_shape", detail=shape)
    _bounded(math.prod(shape))
    return math.prod(shape)


def _element(typ):
    return typ.element_type if isinstance(typ, TensorType) else typ


def _stored(element):
    """A stored bool is a byte that holds 0 or 1."""
    return i8 if element == i1 else element


def _storage(element):
    return reference.storage_dtype(str(element))


def _range(element):
    """The integers an element type holds exactly, or None. A 64-bit type loses one bit to binary64 intervals."""
    if type(element) in _MANTISSA:
        return -(1 << _MANTISSA[type(element)]), 1 << _MANTISSA[type(element)]
    width = 64 if isinstance(element, IndexType) else element.width.data if isinstance(element, IntegerType) else 1
    return signed_bounds(min(width, 63)) if width > 1 else None


def _within(values, bounds):
    return bounds is not None and bool(((values >= bounds[0]) & (values <= bounds[1])).all())


def _bits(design, name):
    return design.numerics["formats"][name]["bits"]


def _known(constant):
    return _Value(np.zeros((4, 0), np.int64), np.ravel(constant))


def _plain(value, element):
    """A sum that lost all its terms as a constant of its own type. Any other value stays as it is."""
    if not value.known or not (value.shift or value.wraps):
        return value
    constant = np.ldexp(value.constant.astype(np.float64), -value.shift) if value.shift else value.constant
    return _known(constant.astype(_storage(element)))


def _merge(terms):
    """Sort terms, add up repeated ones and drop zero weights."""
    _bounded(terms.shape[1])
    if terms.size:
        row, operand, column, weight = terms
        if math.prod(float(part.max()) + 1 for part in (row, operand, column)) >= 2.0**63:
            raise RegionRefused("oversize")
        key = (row * (operand.max() + 1) + operand) * (column.max() + 1) + column
        if (key[1:] <= key[:-1]).any():
            order = np.argsort(key, kind="stable")
            start = np.flatnonzero(np.diff(key[order], prepend=-1))
            weight = np.add.reduceat(weight[order], start)
            terms = np.stack((*terms[:3, order[start]], weight))
        if not weight.all():
            terms = terms[:, weight != 0]
    return terms


def _join(values, constant):
    """Put the terms of several values into the same rows."""
    terms = _merge(np.concatenate([value.terms for value in values], axis=1))
    return _Value(terms, constant, None, values[0].shift,
                  next((value.wraps for value in values if value.wraps), None))


def _add(left, right):
    return _join([left, right], left.constant + right.constant)


def _times(value, factor):
    largest = max(np.abs(part).max(initial=0) for part in (value.terms[3], value.constant))
    if float(largest) * float(np.abs(factor).max(initial=0)) >= 2.0**62:
        raise RegionRefused("may_wrap")
    factor = np.broadcast_to(factor, value.constant.shape)
    terms = np.stack((*value.terms[:3], value.terms[3] * factor[value.terms[0]]))
    return replace(value, terms=_merge(terms), constant=value.constant * factor)


def _take(value, rows):
    """Select rows, repeating their terms and tail constants."""
    terms = value.terms
    if terms.size:
        counts = np.bincount(terms[0], minlength=value.constant.size)
        starts, counts = (np.cumsum(counts) - counts)[rows], counts[rows]
        _bounded(int(counts.sum()))
        at = np.arange(counts.sum()) + np.repeat(starts - np.cumsum(counts) + counts, counts)
        terms = np.stack((np.repeat(np.arange(rows.size), counts), *terms[1:, at]))
    return replace(value, terms=terms, constant=value.constant[rows], tail=_take_tail(value.tail, rows))


def _integers(constant):
    """The same values as int64, or None when they are not all integers."""
    if constant.dtype.kind in "iub":
        return constant.astype(np.int64, copy=False)
    wide = constant.astype(np.float64)
    exact = (np.abs(wide) <= 2.0**53) & (wide == np.rint(wide))
    return wide.astype(np.int64) if exact.all() else None


def _whole(value):
    """The value as integer sums over a power of two, or None."""
    constant, shift = _integers(value.constant), 0
    if constant is None:
        constant, shift = _integers(value.constant.astype(np.float64) * 2.0**24), 24
        if constant is None:
            return None
        low = int(np.bitwise_or.reduce(constant))
        shift -= min(24, (low & -low).bit_length() - 1)
        constant >>= 24 - shift
    terms = value.terms * [[1], [1], [1], [1 << shift]]
    return replace(value, terms=terms, constant=constant, shift=value.shift + shift)


def _aligned(values):
    """The values as integer sums over one power of two, or None."""
    parts = [_whole(value) for value in values]
    if any(part is None for part in parts):
        return None
    shift = max(part.shift for part in parts)
    return [replace(_times(part, 1 << shift - part.shift), shift=shift) if part.shift < shift else part
            for part in parts]


def _alike(values):
    """The values with constants of one type over one power of two, or None."""
    return values if len({(value.constant.dtype, value.shift) for value in values}) == 1 else _aligned(values)


def _same_sum(left, right):
    return left.terms is right.terms and left.constant is right.constant or (
        (left.shift, left.wraps) == (right.shift, right.wraps)
        and np.array_equal(left.terms, right.terms) and np.array_equal(left.constant, right.constant))


def _steps(tail, found=None):
    """Every distinct step and constant of a tail by identity, arguments first."""
    found = {} if found is None else found
    if tail is not None and id(tail) not in found:
        for arg in tail.args if isinstance(tail, _Step) else ():
            _steps(arg, found)
        found[id(tail)] = tail
    return found


def _take_tail(tail, rows):
    built = {id(None): None}
    for key, node in _steps(tail).items():
        built[key] = (replace(node, args=tuple(built[id(arg)] for arg in node.args)) if isinstance(node, _Step)
                      else node[rows])
    return built[id(tail)]


def _evaluate(op, args):
    """One operation under the reference semantics.

    Poison and a non-finite result of finite inputs are refused.
    """
    args = [np.asarray(arg, _storage(_element(value.type))) for arg, value in zip(args, op.operands, strict=True)]
    if op.name == "arith.fptosi" and not _within(np.trunc(args[0].astype(np.float64)), _range(op.results[0].type)):
        raise RegionRefused("undefined_value", op)
    value, = reference.evaluate_op(op, dict(zip(map(id, op.operands), args)))
    if value.dtype.kind not in "iub" and not np.isfinite(value).all() and all(
            arg.dtype.kind in "iub" or np.isfinite(arg).all() for arg in args):
        raise RegionRefused("undefined_value", op)
    return value


def _scalings(value):
    """``(steps, error)`` of a tail that only multiplies and divides by constants, first step first, or None."""
    tail, steps, error = value.tail, [], np.zeros(value.constant.size)
    if isinstance(tail, _Step) and tail.op is None:
        tail, error = tail.args
    while isinstance(tail, _Step) and tail.op is not None and tail.op.name in ("arith.mulf", "arith.divf"):
        rest, factor = tail.args
        if tail.op.name == "arith.mulf" and isinstance(rest, np.ndarray):
            rest, factor = factor, rest
        if not isinstance(factor, np.ndarray):
            return None
        steps.insert(0, (tail.op, factor))
        tail = rest
    return (steps, error) if tail is None and not value.wraps else None


def _with_scalings(value, steps, error):
    tail = None
    for op, factor in steps:
        tail = _Step(op, (tail, factor))
    return replace(value, tail=_Step(None, (tail, error)) if error.any() else tail)


def _stacked(values):
    """The rows of several values one after another, under one tail that only scales, or None.

    A part that is zero everywhere takes the factors of another, since scaling keeps it zero.
    """
    if all(value.tail is None for value in values) or not all(value.constant.size for value in values):
        return None
    scalings, parts = [_scalings(value) for value in values], _aligned([replace(value, tail=None) for value in values])
    if parts is None or None in scalings:
        return None
    model = max((steps for steps, _ in scalings), key=len)
    kinds, factors = [(op.name, _element(op.results[0].type)) for op, _ in model], []
    for part, (steps, _) in zip(parts, scalings):
        if not steps and part.known and not part.constant.any():
            steps = [(op, np.broadcast_to(factor[:1], part.constant.size)) for op, factor in model]
        if [(op.name, _element(op.results[0].type)) for op, _ in steps] != kinds:
            return None
        factors.append([factor for _, factor in steps])
    starts = np.cumsum([0, *(part.constant.size for part in parts)])
    placed = [replace(part, terms=part.terms + [[start], [0], [0], [0]]) for part, start in zip(parts, starts)]
    return _with_scalings(_join(placed, np.concatenate([part.constant for part in parts])),
                          [(op, np.concatenate(column)) for (op, _), column in zip(model, zip(*factors))],
                          np.concatenate([error for _, error in scalings]))


def _is_near(step):
    return isinstance(step, _Step) and step.op is None


def _run(value, sums, side=0):
    """What a value and each step of its tail are for each of ``sums``, by step identity.

    ``side`` picks the lower (-1) or upper (1) end of what a step without an operation may be.
    """
    values = {id(None): np.ldexp(sums, -value.shift) if value.shift else sums}
    for key, node in _steps(value.tail).items():
        if _is_near(node):
            values[key] = values[id(node.args[0])].astype(np.float64) + side * node.args[1]
            continue
        values[key] = _evaluate(node.op, [values[id(arg)] for arg in node.args]) if isinstance(node, _Step) else node
    return values


def _is_clamp(step):
    """``select(x < c, c, x)`` and its variants: the larger or the smaller of a value and a constant."""
    condition, *chosen = step.args
    if not isinstance(condition, _Step) or not any(isinstance(arg, np.ndarray) for arg in chosen):
        return False
    return (condition.op.predicate.value.data in _ORDERED.get(condition.op.name, ())
            and {id(arg) for arg in condition.args} == {id(arg) for arg in chosen})


def _is_nan_guard(step, values):
    """``select(x is a number, x, c)`` where ``x`` is finite, and therefore is ``x``."""
    condition, chosen, _ = step.args
    return (isinstance(condition, _Step) and condition.op.name == "arith.cmpf"
            and condition.op.predicate.value.data == ORDERED and all(arg is chosen for arg in condition.args)
            and bool(np.isfinite(values[id(chosen)]).all()))


def _breaks_at_zero(step):
    """Whether a step is the larger or the smaller of the sum itself and zero."""
    sides = step.args[-2:]
    clamp = step.op.name in ("arith.maxsi", "arith.minsi") or step.op.name == "arith.select" and _is_clamp(step)
    return clamp and all(side is None or isinstance(side, np.ndarray) and not side.any() for side in sides)


def _is_monotone(value, ends, side=0):
    """Whether every step of the tail is monotone in the sum between its two extreme values."""
    values = _run(value, ends, side)
    for node in _steps(value.tail).values():
        if not isinstance(node, _Step) or node.op is None:
            continue
        name = node.op.name
        varying = [arg for arg in node.args if not isinstance(arg, np.ndarray)]
        if name in _ORDERED:
            predicate = node.op.predicate.value.data
            monotone = predicate in _ORDERED[name] or name == "arith.cmpf" and predicate == ORDERED
        elif name == "arith.select":
            monotone = _is_clamp(node) or _is_nan_guard(node, values)
        elif name == "arith.trunci":
            monotone = np.array_equal(values[id(node)], values[id(node.args[0])])
        else:
            by_constant = name == "arith.divf" and isinstance(node.args[1], np.ndarray)
            monotone = len(varying) == 1 and (by_constant or name in _MONOTONE_IN_VARIABLE)
        if not monotone:
            return False
    return True


def _run_ends(result, low, high):
    """Both ends of every run of a monotone ``result``. A monotone readout equal there is equal everywhere."""
    first, last = (int(end) for end in result(np.array([low, high])))
    sign = 1 if first <= last else -1
    if abs(last - first) >= MAX_ENUMERATED_SUMS:
        raise RegionRefused("tail_domain")
    level = np.arange(sign * first + 1, sign * last + 1)
    below, above = np.full(level.size, low), np.full(level.size, high)
    while (above - below > 1).any():
        middle = (below + above) // 2
        reached = sign * result(middle).astype(np.int64) >= level
        below, above = np.where(reached, below, middle), np.where(reached, middle, above)
    return np.unique(np.concatenate(([low, high], below, above)))


def _gain(tail):
    """The factor a tail multiplies its sum by, ignoring rounding, offsets and clamps."""
    if not isinstance(tail, _Step):
        return 1.0
    gain = _gain(next(arg for arg in reversed(tail.args) if not isinstance(arg, np.ndarray)))
    if tail.op is None:
        return gain
    factor = next((float(arg.item()) for arg in tail.args if isinstance(arg, np.ndarray)), 1.0) or 1.0
    return {"arith.mulf": gain * factor, "arith.divf": gain / factor, "arith.negf": -gain}.get(tail.op.name, gain)


def _narrow(sums, scale, bits, relu):
    """The declared scaled readout: rectify, binary32 product, round to nearest even, saturate."""
    sums = np.maximum(sums, 0) if relu else sums
    return np.clip(np.rint(np.asarray(sums, np.float32) * scale), *signed_bounds(bits)).astype(np.int64)


def _scale(case, input_bits, bits, relu):
    """``(scale, divisor)`` whose readout of ``sum / divisor`` is the tail on every sum, or None.

    Hardware rectifies the sum before it scales. A rectified negative multiple is therefore the negated sum, rectified,
    times a positive scale.
    """
    sign = -1 if relu and case.gain < 0 else 1
    for unit, sums in ((case.unit, case.sums), (1, case.unit * case.sums)):
        divisor, sums = sign * unit, sign * sums
        if not _within(sums, signed_bounds(input_bits)):
            continue
        near = np.float32(case.gain * divisor)
        for scale in (near, np.nextafter(near, np.float32(0)), np.nextafter(near, np.float32(np.inf))):
            if abs(float(scale)) < 2.0**96 and np.array_equal(_narrow(sums, scale, bits, relu), case.values):
                return scale, divisor
    return None


def _wrapping(design):
    """The accumulator types of regions whose declared addition wraps."""
    formats = {row["result"] for row in design.software.get("region_mappings", {}).values()}
    for reduction in design.numerics.get("reductions", {}).values():
        if reduction["accumulator"] in formats:
            bits = _bits(design, reduction["accumulator"])
            low, high = signed_bounds(bits)
            if evaluate_scalar(design.numerics["functions"][reduction["add"]], high, 1) == low:
                yield IntegerType(bits)


class _Decoder:
    def __init__(self, design, block, products):
        self.design, self.products = design, products
        self.exits = {name: binding for mapping in design.software.get("region_mappings", {})
                      for name, binding in design.software.get("readout_bindings", {}).get(mapping, {}).items()}
        self.sums = set(_wrapping(design))
        residues = [design.numerics["readouts"][name] for name in self.exits if self.sums]
        self.wrapping = self.sums | {IntegerType(_bits(design, readout["output"])) for readout in residues
                                     if readout["steps"] == WRAPPED}
        self.inputs = [_element(arg.type) for arg in block.args]
        bounds = [(0, 1) if e == i1 else signed_bounds(e.width.data) if isinstance(e, IntegerType) else (np.nan, np.nan)
                  for e in self.inputs]
        self.low, self.high = np.array(bounds, np.float64).reshape(-1, 2).T
        self.env, self.loop_steps = {}, 0
        for operand, arg in enumerate(block.args):
            rows = np.arange(_size(arg.type))
            terms = np.stack((rows, np.full_like(rows, operand), rows, np.ones_like(rows)))
            self.env[arg] = _Value(terms, np.zeros(rows.size, _storage(self.inputs[operand])))
        self.sizes = np.array([_size(arg.type) for arg in block.args], np.int64)
        most = np.maximum(-self.low, self.high)
        largest = np.multiply.outer(most, most).ravel()
        self.low, self.high = np.append(self.low, -largest), np.append(self.high, largest)

    def interval(self, value):
        """Each row's smallest and largest sum over all input values. NaN when an input is not an integer."""
        row, operand, _, weight = value.terms
        ends = weight * self.low[operand], weight * self.high[operand]
        return tuple(value.constant + np.bincount(row, side(*ends), value.constant.size)
                     for side in (np.minimum, np.maximum))

    def fits(self, value, element):
        return value.shift <= 64 and all(_within(side, _range(element)) for side in self.interval(value))

    def settle(self, value, element, op):
        """Admit a sum that is exact, or wraps as the accumulator does. None when a float would round."""
        if not value.wraps and self.fits(value, element):
            return value
        if element in self.wrapping and not np.isnan(self.interval(value)[0]).any():
            return replace(value, wraps=element)
        if isinstance(element, (IntegerType, IndexType)):
            raise RegionRefused("may_wrap", op)
        return None

    def scalar(self, op, args):
        if len(op.results) != 1 or op.regions or op.name in _SEES_SIGN_OF_ZERO:
            raise RegionRefused("unsupported_operation", op)
        args = [_plain(arg, _element(value.type)) for arg, value in zip(args, op.operands)]
        if all(arg.known for arg in args):
            return _known(_evaluate(op, [arg.constant for arg in args]))
        summed = self.summed(op, args) if all(arg.tail is None for arg in args) else None
        if summed is not None:
            return summed
        base, *others = (arg for arg in args if not arg.known)
        if not all(_same_sum(arg, base) for arg in others):
            if op.name in _SUMS and (stacked := _stacked([args[0], _times(args[1], _SUMS[op.name])])) is not None:
                return self.nearly(stacked, np.tile(np.arange(base.constant.size), 2), base.constant.size,
                                   _element(op.results[0].type), op)
            raise RegionRefused("not_linear", op)
        if base.wraps and base.wraps not in self.sums:
            raise RegionRefused("may_wrap", op)
        return replace(base, tail=_Step(op, tuple(arg.constant if arg.known else arg.tail for arg in args)))

    def summed(self, op, args):
        """The result when it is a sum again, or None."""
        name, element = op.name, _element(op.results[0].type)
        if name in ("arith.extui", "arith.uitofp"):
            value, = args  # Unsigned and signed reads agree on a value that is never negative.
            whole = not value.shift and not value.wraps and (self.interval(value)[0] >= 0).all()
            return value if whole and self.fits(value, element) else None
        if name in _CONVERSIONS:
            value, = args
            if _element(op.operands[0].type) == i1:
                return None
            if name == "arith.trunci" and not value.shift and not self.fits(value, element) and element in self.wrapping:
                return replace(value, wraps=element)
            whole = not value.shift or name in ("arith.extf", "arith.truncf")
            return value if whole and not value.wraps and self.fits(value, element) else None
        if name == "arith.select":
            condition, *sides = args
            sides = _alike(sides)
            if not condition.known or sides is None:
                return None
            mask = condition.constant.astype(bool)
            kept = [replace(side, terms=side.terms[:, chosen[side.terms[0]]])
                    for side, chosen in zip(sides, (mask, ~mask))]
            return _join(kept, np.where(mask, sides[0].constant, sides[1].constant))
        if name in _PRODUCTS:
            value, factor = args
            if value.known and name != "arith.divf":
                value, factor = factor, value
            if not factor.known:
                return self.settle(self.product(value, factor, op), element, op)
            if name == "arith.divf":
                divisor = factor.constant.astype(np.float64)
                if not (np.abs(np.frexp(divisor)[0]) == 0.5).all():
                    return None
                factor = _known(1 / divisor)
            value, factor = _whole(value), _whole(factor)
            if value is None or factor is None:
                return None
            product = replace(_times(value, factor.constant), shift=value.shift + factor.shift)
            return self.settle(product, element, op)
        if name == "arith.negf":
            return self.settle(_times(args[0], -1), element, op)
        if name not in _SUMS or (args := _aligned(args)) is None:
            return None
        left, right = args
        return self.settle(_add(left, _times(right, _SUMS[name])), element, op)

    def nearly(self, value, to, rows, element, op):
        """Add scaled rows into the rows ``to``: the scaled exact sum, and a bound on how far the program is from it.

        Let g be the product of a row's factors, k their number, u the unit roundoff, S the exact sum of the n rows that
        are not always zero, and f(S) that sum scaled in floats. Without underflow |f(s) - g s| <= ku / (1 - ku) |g s| for
        every s, and adding n floats in any order is off by at most (n-1)u / (1 - (n-1)u) times the sum of their
        magnitudes. So the program's sum is within ``bound`` of f(S), and one row alone is f(S) itself. ``case`` admits
        the rest of the tail only if it is monotone and equal at both ends of that interval for every S in the range.
        """
        steps, error = _scalings(value)
        busy = value.constant != 0
        busy[value.terms[0]] = True
        extent = np.maximum(*map(np.abs, self.interval(value)))
        total, gain, shared = np.bincount(to, extent, rows)[to], np.ones(busy.size) / 2.0**value.shift, []
        for step, factor in steps:
            of_row = np.full(rows, factor[0])
            of_row[to[busy]] = factor[busy]
            if not np.array_equal(of_row[to[busy]], factor[busy]):
                raise RegionRefused("unequal_scales", op)
            shared.append((step, of_row))
            size = np.where(busy, np.abs(factor.astype(np.float64)), 1)
            gain = gain * size if step.name == "arith.mulf" or not size.all() else gain / size
            if not ((gain >= 2.0**-100) & (gain * total <= 2.0**100))[busy].all():
                raise RegionRefused("inexact_float", op)
        constant = np.zeros(rows, np.int64)
        np.add.at(constant, to, value.constant)
        summed = _Value(_merge(np.stack((to[value.terms[0]], *value.terms[1:]))), constant, None, value.shift)
        if not self.fits(summed, element):
            raise RegionRefused("inexact_float", op)
        unit = 2.0**-_MANTISSA[type(element)]
        scaling, adding = (unit * count / (1 - unit * count) for count in (
            len(steps), np.maximum(np.bincount(to, busy, rows) - 1, 0)))
        size, before = np.bincount(to, gain * extent * busy, rows), np.bincount(to, error, rows)
        bound = before + 2 * scaling * size + adding * ((1 + scaling) * size + before)
        return _with_scalings(summed, shared, np.where(adding > 0, bound * (1 + 2.0**-20), before))

    def product(self, left, right, op):
        count, nest = len(self.inputs), op.parent_op()
        if (not self.products or op.name != "arith.muli" or nest is None or not ir.has_matmul_maps(nest)
                or any(value.constant.any() or (value.terms[1] >= count).any() or (np.diff(value.terms[0]) == 0).any()
                       for value in (left, right))):
            raise RegionRefused("product_of_inputs", op)
        other = np.zeros((3, right.constant.size), np.int64)
        other[:, right.terms[0]] = right.terms[1:]
        scaled = _times(left, other[2])
        row, operand, column, weight = scaled.terms
        second, at, _ = other[:, row]
        return replace(scaled, terms=np.stack(
            (row, count + operand * count + second, column * self.sizes[second] + at, weight)))

    def extract(self, op, source, indices):
        if not all(index.known for index in indices):
            raise RegionRefused("data_dependent_index", op)
        return _take(source, self.elements([index.constant for index in indices], op.operands[0], op))

    @staticmethod
    def elements(indices, tensor_value, op):
        """Row-major element numbers of one index array per axis."""
        try:
            return np.ravel_multi_index(tuple(indices), _shape(tensor_value.type)) if indices else np.zeros(1, np.int64)
        except ValueError as error:
            raise RegionRefused("index_out_of_bounds", op) from error

    def structured(self, op):
        """Run a loop nest over its whole iteration space at once."""
        if isinstance(op, ReduceOp):
            rank = len(_shape(op.input.type))
            axes = [AffineExpr.dimension(i) for i in range(rank) if i not in op.dimensions.get_values()]
            maps, parallel = [AffineMap.identity(rank), AffineMap(rank, 0, tuple(axes))], len(axes) == rank
        else:
            maps = [attr.data for attr in op.get_indexing_maps()]
            parallel = all(attr.data.value == "parallel" for attr in op.get_iterator_types())
        extents = {expr.position: size for value, indexing in zip(op.operands, maps, strict=True)
                   for expr, size in zip(indexing.results, _shape(value.type)) if isinstance(expr, AffineDimExpr)}
        if any(indexing.num_symbols or indexing.num_dims != len(extents) for indexing in maps):
            raise RegionRefused("unsupported_operation", op)
        dims = tuple(extents[i] for i in range(len(extents)))
        points = math.prod(dims)
        _bounded(points, op)
        index = [axis.ravel() for axis in np.indices(dims)] if dims else []

        def at(value, indexing):
            """The element each point touches. None when point ``i`` touches element ``i``."""
            if indexing == AffineMap.identity(len(dims)) and _shape(value.type) == dims:
                return None
            axes = [np.broadcast_to(expr.eval(index, []), points) for expr in indexing.results]
            return np.broadcast_to(self.elements(axes, value, op), points)

        body = op.regions[0].block
        outputs = list(zip(op.operands, body.args, maps))[-len(op.results):]
        accumulators = () if parallel else [arg for _, arg, _ in outputs]
        combiners = [self.combiner(op, value, arg) for value, arg in zip(body.last_op.operands, accumulators)]
        local = {}
        for value, arg, indexing in zip(op.operands, body.args, maps, strict=True):
            if arg.uses and arg not in accumulators:
                where = at(value, indexing)
                local[arg] = self.env[value] if where is None else _take(self.env[value], where)
        self.pointwise(body, local, index, points, combiners)
        results = []
        for i, (init, arg, indexing) in enumerate(outputs):
            source = body.last_op.operands[i] if parallel else next(v for v in combiners[i].operands if v is not arg)
            value, to = local[source] if source in local else self.widened(source, points, op), at(init, indexing)
            if not parallel:
                value = self.reduced(op, value, np.arange(points) if to is None else to, init)
            elif to is not None:
                size = _size(init.type)
                if points != size or not np.bincount(to, minlength=size).all():
                    raise RegionRefused("partial_write", op)
                value = _take(value, np.argsort(to))
            results.append(value)
        return results

    def pointwise(self, body, local, index, points, skipped=()):
        """Run a loop body at every point. A loop inside it runs step by step."""
        for op in body.ops:
            if op is body.last_op or op in skipped:
                continue
            args = [local[v] if v in local else self.widened(v, points, op) for v in op.operands
                    if not isinstance(v.type, TensorType)]
            if isinstance(op, IndexOp):
                results = [_known(index[op.dim.value.data])]
            elif isinstance(op, tensor.ExtractOp):
                results = [self.extract(op, self.env[op.tensor], args)]
            elif isinstance(op, arith.ConstantOp):
                results = [self.constant(op, points)]
            elif isinstance(op, scf.ForOp):
                results, inner = args[3:], op.body.block
                for step in self.steps(op, args[:3], points):
                    local.update(zip(inner.args, [_known(np.full(points, step)), *results], strict=True))
                    self.pointwise(inner, local, index, points)
                    results = [local[v] if v in local else self.widened(v, points, op) for v in inner.last_op.operands]
            else:
                results = [self.scalar(op, args)]
            local.update(zip(op.results, results, strict=True))

    def steps(self, op, bounds, points):
        numbers = [np.unique(bound.constant) for bound in bounds if bound.known]
        if [n.size for n in numbers] != [1, 1, 1]:
            raise RegionRefused("data_dependent_index", op)
        start, stop, step = (n.item() for n in numbers)
        if step <= 0 or any(isinstance(value.type, TensorType) for value in op.operands):
            raise RegionRefused("unsupported_operation", op)
        steps = range(start, stop, step)
        self.loop_steps += len(steps)
        if self.loop_steps > MAX_LOOP_STEPS:
            raise RegionRefused("oversize", op, self.loop_steps)
        _bounded(self.loop_steps * points, op)
        return steps

    @staticmethod
    def combiner(op, value, accumulator):
        """The addition that folds one point into the running result."""
        add = value.owner
        if (getattr(add, "name", None) not in ("arith.addi", "arith.addf") or accumulator not in add.operands
                or len(list(accumulator.uses)) != 1 or len(list(value.uses)) != 1):
            raise RegionRefused("not_linear", op)
        return add

    def reduced(self, op, value, to, init):
        """Add points into the rows ``to``. Every partial sum has to be exact, whatever the order."""
        if (stacked := _stacked([value, self.env[init]])) is not None:
            rows = self.env[init].constant.size
            return self.nearly(stacked, np.concatenate((to, np.arange(rows))), rows, _element(init.type), op)
        parts = _aligned([value, self.env[init]])
        if parts is None or any(part.tail is not None for part in parts):
            raise RegionRefused("not_linear", op)
        points, start = parts
        constant = np.zeros_like(start.constant)
        np.add.at(constant, to, points.constant)
        moved = _merge(np.stack((to[points.terms[0]], *points.terms[1:])))
        total = _add(replace(points, terms=moved, constant=constant), start)
        element = _element(init.type)
        partial = [first + np.bincount(to, side(each, 0), start.constant.size) for first, each, side in
                   zip(self.interval(start), self.interval(points), (np.minimum, np.maximum))]
        if not all(_within(side, _range(element)) for side in partial):
            if isinstance(element, (Float32Type, Float64Type)):
                raise RegionRefused("inexact_float", op)
            total = replace(total, wraps=element)
        return self.settle(total, element, op)

    def widened(self, value, points, op):
        """A scalar from outside a loop nest, at every point."""
        if value not in self.env:
            raise RegionRefused("unsupported_operation", op)
        return _take(self.env[value], np.zeros(points, np.int64))

    @staticmethod
    def constant(op, points):
        return _known(np.broadcast_to(np.ravel(_evaluate(op, [])), points))

    def moved(self, op):
        """Follow element numbers through a movement operation, then gather those elements."""
        parts = [self.env[value] for value in op.operands]
        starts = np.cumsum([0, *(part.constant.size for part in parts)])
        if isinstance(op, tensor.FromElementsOp):
            at = np.arange(starts[-1])
        else:
            env = {id(value): np.arange(start, end).reshape(_shape(value.type))
                   for value, start, end in zip(op.operands, starts, starts[1:])}
            at = reference.evaluate_op(op, env)[0].ravel()
        if not at.size:
            return _take(parts[0], at)
        first, last = np.searchsorted(starts, (at.min(), at.max()), side="right") - 1
        if first == last:
            return _take(parts[first], at - starts[first])
        if (stacked := _stacked(parts)) is not None:
            return _take(stacked, at)
        parts = _alike(parts)
        if parts is None or any(part.tail is not None for part in parts):
            raise RegionRefused("not_linear", op)
        placed = [replace(part, terms=part.terms + [[start], [0], [0], [0]]) for part, start in zip(parts, starts)]
        return _take(_join(placed, np.concatenate([part.constant for part in parts])), at)

    def run(self, op):
        sizes = [_size(value.type) for value in (*op.operands, *op.results)]
        if isinstance(op, (LinalgStructuredOperation, ReduceOp)):
            return self.structured(op)
        args = [self.env[value] for value in op.operands]
        if op.name in ("tensor.empty", "arith.constant"):
            return [self.constant(op, sizes[-1])]
        if op.name in ("tensor.collapse_shape", "tensor.expand_shape"):
            return args
        if op.name == "tensor.splat":
            return [self.widened(op.operands[0], sizes[-1], op)]
        if isinstance(op, tensor.ExtractOp):
            return [self.extract(op, *args[:1], args[1:])]
        if op.name.startswith("tensor.") and op.name not in ("tensor.dim", "tensor.rank"):
            return [self.moved(op)]
        if op.name.startswith(("arith.", "math.")):
            return [self.scalar(op, args)]
        raise RegionRefused("unsupported_operation", op)

    def cases(self, value):
        """Split rows by tail constants and pick the sums that decide each tail."""
        rows, constant = value.constant.size, _integers(value.constant)
        low, high = self.interval(value)
        if constant is None or np.isnan(low).any():
            raise RegionRefused("not_integer", getattr(value.tail, "op", None))
        unit = np.ones(rows, np.int64)
        if value.wraps:
            low, high = (np.full(rows, bound) for bound in _range(value.wraps))
        elif value.terms.size:
            start = np.flatnonzero(np.diff(value.terms[0], prepend=-1))
            row = value.terms[0, start]
            unit[row] = np.gcd(np.gcd.reduceat(value.terms[3], start), constant[row])
        group = np.zeros(rows, np.int64)
        for part in (unit, *_steps(value.tail).values()):
            if isinstance(part, np.ndarray) and (part != part[0]).any():
                part = np.unique(part, return_inverse=True)[1]
                group = np.unique(group * (part.max() + 1) + part, return_inverse=True)[1]
        order = np.argsort(group, kind="stable")
        if group.max() >= MAX_DISTINCT_TAILS:
            raise RegionRefused("oversize", getattr(value.tail, "op", None))
        groups = np.split(order, np.flatnonzero(np.diff(group[order])) + 1)
        return [self.case(value, at, int(unit[at[0]]), int(low[at].min()), int(high[at].max()),
                          min(MAX_ENUMERATED_SUMS, MAX_ELEMENTS // len(groups))) for at in groups]

    @staticmethod
    def case(value, rows, unit, low, high, budget):
        low, high = low // unit, high // unit
        shared = replace(value, tail=_take_tail(value.tail, rows[:1]))

        def result(sums, side=0):
            return _run(shared, unit * sums, side)[id(shared.tail)]

        near = any(map(_is_near, _steps(shared.tail).values()))
        if near and not (high - low < budget and all(
                _is_monotone(shared, unit * np.array([low, high]), side) for side in (-1, 1))):
            raise RegionRefused("tail_domain", value.tail.op)
        if high - low < budget:
            sums = np.arange(low, high + 1)
        elif value.tail is None:
            sums = np.array([low, high])
        elif _breaks_at_zero(shared.tail):
            sums = np.unique(np.clip([low, -1, 0, 1, high], low, high))
        elif _is_monotone(shared, unit * np.array([low, high])):
            sums = _run_ends(result, low, high)
        else:
            raise RegionRefused("tail_domain", value.tail.op)
        if near and not np.array_equal(result(sums, -1), result(sums, 1)):
            raise RegionRefused("rounding_decides", value.tail.op)
        return _Case(rows, unit, sums, result(sums), _gain(shared.tail) / 2.0**value.shift)

    def region(self, value, result):
        """Match one result with a copy or a declared exit. A wider integer than the exit's holds an exact sum."""
        element, cases = _element(result), None
        if not value.constant.size:
            raise RegionRefused("unsupported_shape", detail=_shape(result))
        if value.tail is not None:
            cases = self.cases(value)
            if all(np.array_equal(case.unit * case.sums, case.values) for case in cases):
                value = replace(value, tail=None)
        if self.copies(value, element):
            constant = value.constant.astype(_storage(element))
            return Region(Linear(constant.size, *value.terms, constant), result, COPY, None, False)
        code = "no_readout"
        for name, binding in self.exits.items():
            readout = self.design.numerics["readouts"][name]
            bits = _bits(self.design, readout["output"])
            widened = (not readout["steps"] and isinstance(element, IntegerType) and element.width.data > bits
                       and not value.wraps and self.fits(value, IntegerType(bits)))
            if not (element == IntegerType(bits) or widened) or readout["steps"] not in (*UNSCALED, SCALED):
                continue
            row, operand, column, weight = value.terms
            constant = _integers(value.constant)
            if readout["steps"] in UNSCALED:
                if self.reads(value, cases, readout):
                    linear = Linear(constant.size, row, operand, column, weight, constant)
                    return Region(linear, result, name, None, False)
            elif not value.wraps or value.wraps in self.sums:
                cases = cases or self.cases(value)
                for relu in (False, True)[:1 + ("relu_after_narrow" in binding)]:
                    found = [_scale(case, _bits(self.design, readout["input"]), bits, relu) for case in cases]
                    if None in found:
                        continue
                    scale, divisor = np.empty(constant.size, np.float32), np.empty(constant.size, np.int64)
                    for case, pair in zip(cases, found):
                        scale[case.rows], divisor[case.rows] = pair
                    linear = Linear(constant.size, row, operand, column, weight // divisor[row], constant // divisor)
                    return Region(linear, result, name, scale, relu)
            code = "tail_mismatch"
        raise RegionRefused(code, getattr(value.tail, "op", None), element)

    def reads(self, value, cases, readout):
        """Whether an exit without a scale returns this value."""
        steps = readout["steps"]
        if steps == RECTIFIED:
            accumulator = signed_bounds(_bits(self.design, readout["input"]))
            return cases is not None and not value.shift and all(
                _within(case.unit * case.sums, accumulator)
                and np.array_equal(np.maximum(case.unit * case.sums, 0), case.values) for case in cases)
        return value.tail is None and (steps == WRAPPED) == (value.wraps not in (None, *self.sums))

    def copies(self, value, element):
        """Whether every row is one unchanged input element, or a constant of the result's own type."""
        row, operand, _, weight = value.terms
        return (value.tail is None and not value.wraps and not value.shift
                and isinstance(element, FixedBitwidthType) and element.bitwidth % 8 == 0
                and (isinstance(element, IntegerType) or value.constant.dtype == _storage(element))
                and all(i < len(self.inputs) and _stored(self.inputs[i]) == element for i in np.unique(operand))
                and bool((weight == 1).all()) and bool((row[1:] > row[:-1]).all()) and not value.constant[row].any())


def decode(design, block, *, products=True):
    """The regions a pure tensor body computes, one per result. Raises ``RegionRefused``."""
    op = None
    try:
        decoder = _Decoder(design, block, products)
        for op in block.ops:
            if op is not block.last_op:
                decoder.env.update(zip(op.results, decoder.run(op), strict=True))
        return tuple(decoder.region(decoder.env[value], value.type) for value in block.last_op.operands)
    except reference.ReferenceError as error:
        raise RegionRefused("unsupported_operation", op, error) from error


def check(design, name, regions, input_types):
    """Raise ``RegionRefused`` unless the declared row admits every region.

    A sum is bounded only by its result format. A path through the mesh also has to keep each partial sum in the
    design's ``partial_sum`` format. Splitting a sum into panels that do is the target compiler's work.
    """
    row = design.software.get("region_mappings", {}).get(name)
    if row is None:
        raise RegionRefused("undeclared_mapping", detail=name)
    for region in regions:
        if row["result"] == OPAQUE or region.exit == COPY:
            if row["result"] != OPAQUE or region.exit != COPY:
                raise RegionRefused("undeclared_exit", detail=f"{name} {region.exit}")
            continue
        linear, binding = region.linear, design.software["readout_bindings"][name].get(region.exit)
        if binding is None or region.relu and "relu_after_narrow" not in binding:
            raise RegionRefused("undeclared_exit", detail=f"{name} {region.exit}")
        if "products" not in row and (linear.operand >= len(input_types)).any():
            raise RegionRefused("product_of_inputs", detail=name)
        formats = {IntegerType(_bits(design, fmt)) for fmt in row["inputs"]}
        if any(_stored(_element(input_types[operand])) not in formats for operand in linear.inputs(len(input_types))):
            raise RegionRefused("input_format", detail=name)
        if not _within(linear.weight, row["weights"]):
            raise RegionRefused("weight_range", detail=name)
        if row["terms"] is not None and np.bincount(linear.row).max(initial=0) > row["terms"]:
            raise RegionRefused("term_count", detail=name)


def matches(design, regions, input_types):
    """The declared rows that admit every region, in declaration order."""
    names = []
    for name in design.software.get("region_mappings", {}):
        try:
            check(design, name, regions, input_types)
        except RegionRefused:
            continue
        names.append(name)
    return names


def emit(design, result_shape, taps, accesses, input_types, *, constant=0, exit=COPY, scale=None, relu=False,
         widened=False):
    """Build a body from affine accesses.

    A copy overlays its accesses in order on ``constant``. Any other exit adds them to ``constant`` over every tap and
    applies the declared readout. A copy without inputs is a byte tensor. ``widened`` returns raw sums as i64.
    """
    copied = exit == COPY
    if copied:
        element = _element(input_types[0]) if input_types else i8
    else:
        readout = design.numerics["readouts"][exit]
        element = IntegerType(_bits(design, readout["input"]))
    block = Block(arg_types=input_types)
    outer = Scalar(block)
    fill = arith.ConstantOp((IntegerAttr if isinstance(element, IntegerType) else FloatAttr)(constant, element))
    block.add_op(fill)
    result = outer.emit(tensor.SplatOp, fill.result, [], TensorType(element, result_shape))

    dims = (*result_shape, *taps)
    window = [outer.emit(tensor.EmptyOp, [], TensorType(i8, taps))] if taps else []
    body = Block(arg_types=[*[i8] * len(window), element])
    b, accumulator = Scalar(body), body.args[-1]
    index = [b.emit(IndexOp, i) for i in range(len(dims))]
    total = accumulator if copied else None
    for access in accesses:
        value, inside = _read(b, block.args[access.operand], access, dims, index)
        if copied:
            total = value if inside is None else b.emit(arith.SelectOp, inside, value, total)
            continue
        if value.type != element:
            value = b.emit(arith.ExtUIOp if value.type == i1 else arith.ExtSIOp, value, element)
        if access.weight != 1:
            value = b.emit(arith.MuliOp, value, b.constant(access.weight, element))
        if inside is not None:
            value = b.emit(arith.SelectOp, inside, value, b.constant(0, element))
        total = value if total is None else b.emit(arith.AddiOp, total, value)
    if not copied:
        total = accumulator if total is None else b.emit(arith.AddiOp, accumulator, total)
    body.add_op(YieldOp(total))
    axes = [AffineExpr.dimension(i) for i in range(len(dims))]
    maps = [axes[len(result_shape):]] * len(window) + [axes[:len(result_shape)]]
    result = outer.emit(
        GenericOp, window, [result], Body(body), [AffineMapAttr(AffineMap(len(dims), 0, tuple(m))) for m in maps],
        [IteratorTypeAttr.parallel()] * len(result_shape) + [IteratorTypeAttr.reduction()] * len(taps), [result.type])
    if scale is not None:
        result = _scaled(block, result, scale, _bits(design, readout["output"]), relu)
    elif not copied and readout["steps"] == WRAPPED:
        narrow = IntegerType(_bits(design, readout["output"]))
        result = _tensor_map(block, [result], narrow, _converted(arith.TruncIOp, narrow))
    elif not copied and readout["steps"] == RECTIFIED:
        result = _tensor_map(block, [result], element, _rectified)
    if widened:
        result = _tensor_map(block, [result], i64, _converted(arith.ExtSIOp, i64))
    block.add_op(func.ReturnOp(result))
    return block


def _converted(op, to):
    def compute(body):
        body.add_op(YieldOp(Scalar(body).emit(op, body.args[0], to)))
    return compute


def _rectified(body):
    b, value = Scalar(body), body.args[0]
    body.add_op(YieldOp(b.emit(arith.MaxSIOp, value, b.constant(0, value.type))))


def _read(b, source, access, dims, index):
    """One input element and whether it exists. The flag is None when every index is inside."""
    inside, position = None, []
    for coefficients, offset, extent in zip(access.matrix, access.offset, _shape(source.type), strict=True):
        ends = [sorted((0, factor * (size - 1))) for factor, size in zip(coefficients, dims, strict=True)]
        at = b.constant(offset, IndexType())
        for factor, axis in zip(coefficients, index):
            if factor:
                at = b.emit(arith.AddiOp, at, b.emit(arith.MuliOp, axis, b.constant(factor, IndexType())))
        if offset + sum(low for low, _ in ends) < 0 or offset + sum(high for _, high in ends) >= extent:
            clamped = b.emit(arith.MinSIOp, b.emit(arith.MaxSIOp, at, b.constant(0, IndexType())),
                             b.constant(extent - 1, IndexType()))
            exists = b.emit(arith.CmpiOp, at, clamped, "eq")
            inside, at = exists if inside is None else b.emit(arith.AndIOp, inside, exists), clamped
        position.append(at)
    return b.emit(tensor.ExtractOp, source, position, source.type.element_type), inside


def _scaled(block, result, scale, bits, relu):
    """Append the declared scaled readout with one binary32 scale, or one per output."""
    scales = np.broadcast_to(np.asarray(scale, np.float32).ravel(), _size(result.type)).tolist()
    gains = arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(TensorType(f32, _shape(result.type)), scales))
    block.add_op(gains)

    def compute(body):
        b, (value, gain, _) = Scalar(body), body.args
        if relu:
            value = b.emit(arith.MaxSIOp, value, b.constant(0, value.type))
        value = b.emit(xmath.RoundEvenOp, b.emit(arith.MulfOp, b.emit(arith.SIToFPOp, value, f32), gain))
        low, high = (b.emit(arith.ConstantOp, FloatAttr(float(bound), f32)) for bound in signed_bounds(bits))
        value = b.emit(arith.MinimumfOp, b.emit(arith.MaximumfOp, value, low), high)
        body.add_op(YieldOp(b.emit(arith.FPToSIOp, value, IntegerType(bits))))

    identity = AffineMap.identity(len(_shape(result.type)))
    return _tensor_map(block, [result, gains.result], IntegerType(bits), compute, input_maps=[identity, identity])


def draw(design, name, exit, rng, max_dim):
    """A random body whose first legal row is ``name``, with this exit and one result dimension of ``max_dim``.

    The record gives its result and tap sizes and its input count. A copy is sometimes a fill, which has no inputs and
    records no count.
    """
    row = design.software["region_mappings"][name]
    copied = exit == COPY
    for _ in range(1000):
        loops = [max_dim]
        for _ in range(rng.randrange(4)):
            loops.append(rng.randint(1, max(1, min(max_dim, MAX_DRAWN_ITERATIONS // math.prod(loops)))))
        summed = 0 if copied else rng.randrange(min(3, len(loops)))
        taps, shape = loops[1:summed + 1], loops[:1] + loops[summed + 1:]
        rng.shuffle(shape)
        shared = rng.choice((i8, i32, f32))
        filled = copied and rng.random() < 1 / 8
        accesses, types = [], []
        for operand in range(0 if filled else rng.randint(1, 3)):
            beyond = max(0, row["weights"][1].bit_length() - 7)  # Half of the weights fit in eight bits.
            weight = rng.randint(*row["weights"]) >> rng.choice((rng.randint(0, beyond), beyond))
            access, extents = _drawn_access(rng, operand, shape, taps, weight or 1)
            accesses.append(access)
            element = shared if copied else IntegerType(_bits(design, rng.choice(row["inputs"])))
            if not copied and element == i8 and rng.random() < 1 / 8:
                element = i1
            types.append(TensorType(element, extents))
        options = {"constant": rng.choice((0, rng.randint(-128, 127))), "exit": exit}
        steps = None if copied else design.numerics["readouts"][exit]["steps"]
        if steps == SCALED:
            options |= _drawn_readout(design, name, exit, rng, shape, taps, accesses, types)
        elif steps == []:
            options["widened"] = rng.random() < 1 / 4
        block = _drawn_fill(rng, shape, shared) if filled else emit(design, shape, taps, accesses, types, **options)
        try:
            regions = decode(design, block)
        except RegionRefused:
            continue
        if (regions[0].exit == exit and (filled or regions[0].linear.row.size)
                and next(iter(matches(design, regions, types)), None) == name):
            record = {f"d{i}": size for i, size in enumerate(shape)} | {f"tap{i}": size for i, size in enumerate(taps)}
            return block, record if filled else record | {"inputs": len(types)}
    raise RegionRefused("no_legal_draw", detail=f"{name} {exit}")


def _drawn_fill(rng, shape, element):
    if element == f32:
        value = FloatAttr(float(np.float32(rng.uniform(-128, 128))), f32)
    else:
        value = IntegerAttr(rng.randint(*signed_bounds(element.width.data)), element)
    block = Block()
    outer = Scalar(block)
    fill = outer.emit(arith.ConstantOp, value)
    block.add_op(func.ReturnOp(outer.emit(tensor.SplatOp, fill, [], TensorType(element, shape))))
    return block


def _drawn_access(rng, operand, shape, taps, weight):
    """Pair input axes with loops at random strides, then slice or pad each axis."""
    dims = (*shape, *taps)
    chosen = rng.sample(range(len(shape)), rng.randint(1, len(shape)))
    matrix = [[0] * len(dims) for _ in chosen]
    for coefficients, axis in zip(matrix, chosen):
        coefficients[axis] = rng.choice((1, 1, 1, 2, -1))
    for tap in range(len(shape), len(dims)):
        if rng.random() < 0.5:
            matrix.append([0] * len(dims))
            chosen.append(tap)
        rng.choice(matrix)[tap] = rng.choice((1, 1, 2, -1))
    offsets, extents = [], []
    for coefficients, axis in zip(matrix, chosen):
        ends = [sorted((0, factor * (size - 1))) for factor, size in zip(coefficients, dims)]
        low, span = sum(end[0] for end in ends), sum(end[1] - end[0] for end in ends) + 1
        if rng.random() < 0.25:
            offset, extent = 0, dims[axis]
        else:
            offset = rng.choice((0, 0, 0, -1, 1, 2, -(dims[axis] // 2))) - low
            extent = max(1, span + rng.choice((0, 0, 0, -1, 1, 2)))
        offsets.append(offset)
        extents.append(extent)
    return Access(operand, tuple(map(tuple, matrix)), tuple(offsets), weight), extents


def _drawn_readout(design, name, exit, rng, shape, taps, accesses, types):
    """A scale that spreads the sums over the result format, sometimes different in the first slice."""
    reach = math.sqrt(math.prod(taps) * len(accesses)) * max(
        abs(access.weight) * 2.0**(_element(typ).width.data - 1) for access, typ in zip(accesses, types))
    high = signed_bounds(_bits(design, design.numerics["readouts"][exit]["output"]))[1]
    scale = np.full(shape, rng.uniform(0.3, 2) * high / reach, np.float32)
    if rng.random() < 0.25:
        scale[0] /= 2
    relu = "relu_after_narrow" in design.software["readout_bindings"][name][exit] and rng.random() < 0.5
    return {"scale": scale, "relu": relu}
