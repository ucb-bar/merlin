"""An independent numpy interpreter for linalg-on-tensors programs.

    outputs = evaluate(module, arguments)                       # every result of the function
    outputs = evaluate(module, arguments, observe=hook)         # hook(op, index, results) per op

It reads each operation's semantics off the IR (indexing maps, iterator types, body)
and computes it with numpy, so a mistake in Merlin's frontend is a disagreement with
this, not a shared mistake. It does not import ``merlin.compiler``; it parses with
its own context, and it defines ``quant_ext.quantize_per_tensor`` from TorchAO's
specification rather than from the frontend's lowering.

Semantics:

* integers wrap at their declared width, and a signed reading takes a true i1 as -1;
  an int8 x int8 contraction sums exactly, and a matmul with an i1 result is refused;
* float arithmetic runs at the declared precision; a reduced-precision matmul runs its scalar
  region in K order. An ordinary floating contraction sums
  through BLAS, whose order differs from a loop, so float results are an oracle up
  to reassociation and float comparisons are bounded, never exact;
* other floating reductions run in source order one reduction index at a time,
  unless every combiner allows reassociation.

Only the operations these programs use are implemented; any other raises, naming
the operation. Nothing here names a target or a model.
"""

from __future__ import annotations

import math
from collections import ChainMap, Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from xdsl.dialects.builtin import ModuleOp
    from xdsl.ir import Dialect

QUANTIZE = "quant_ext.quantize_per_tensor"


class ReferenceError(RuntimeError):
    """An operation this interpreter cannot evaluate, named."""


_DYN = -9223372036854775808  # xDSL's dynamic-extent sentinel

_STORAGE = {
    "f64": np.float64,
    "f32": np.float32,
    "f16": np.float16,
    "i64": np.int64,
    "i32": np.int32,
    "i16": np.int16,
    "i8": np.int8,
    "i6": np.int8,
    "i4": np.int8,
    "ui8": np.uint8,
    "i1": np.bool_,
    "index": np.int64,
}
_REDUCED_FLOATS = {
    "bf16": "bfloat16",
    "f4E2M1FN": "float4_e2m1fn",
    "f6E2M3FN": "float6_e2m3fn",
    "f6E3M2FN": "float6_e3m2fn",
    "f8E4M3FN": "float8_e4m3fn",
    "f8E5M2": "float8_e5m2",
    "f8E8M0FNU": "float8_e8m0fnu",
}


def _contiguous(x, dtype=None) -> np.ndarray:
    """``np.ascontiguousarray`` that keeps a rank-0 array rank-0."""
    array = np.asarray(x, dtype=dtype)
    return array if array.ndim == 0 else np.ascontiguousarray(array)


#: The printed name of an element type. Attributes are immutable and compare by value.
_element_name = lru_cache(maxsize=None)(str)


def _elem(t) -> str:
    return _element_name(getattr(t, "element_type", t))


def storage_dtype(element: str):
    if element in _REDUCED_FLOATS:
        try:
            import ml_dtypes
        except ImportError as error:
            raise ReferenceError(f"{element} execution requires ml_dtypes") from error
        return getattr(ml_dtypes, _REDUCED_FLOATS[element])
    if element not in _STORAGE:
        raise ReferenceError(f"no numpy storage for element type {element!r}")
    return _STORAGE[element]


def _shape(t) -> tuple[int, ...]:
    get = getattr(t, "get_shape", None)
    return tuple(int(d) for d in get()) if get is not None else ()


def _ints(attr) -> list[int]:
    return [int(v) for v in attr.get_values()]


def _load(value: np.ndarray, element: str) -> np.ndarray:
    return value


def _signed(value, element: str) -> np.ndarray:
    """Signless integers read as signed. A true i1 is -1, and an i4 or i6 is sign-extended in its int8 storage."""
    value = np.asarray(value)
    if element not in ("i1", "i4", "i6"):
        # Signless arguments may arrive as unsigned host buffers. The operation chooses the interpretation.
        if value.dtype.kind == "u" and element in ("i8", "i16", "i32", "i64", "index"):
            return value.astype(storage_dtype(element), copy=False)
        return value
    sign = 1 << (int(element[1:]) - 1)
    return ((value.astype(np.int8) & (2 * sign - 1)) ^ sign) - sign


def _wrap(value, element: str) -> np.ndarray:
    """An integer result at its declared width, which keeps its low bits."""
    return _signed(value, element).astype(storage_dtype(element), copy=False)


def _inside(index, extent: int):
    """An index that a tensor has. NumPy would count a negative one from the end."""
    if np.any((np.asarray(index) < 0) | (np.asarray(index) >= extent)):
        raise ReferenceError(f"an index outside [0, {extent}) reads or writes past its tensor")
    return index


def _store(value, element: str, shape: Sequence[int] | None = None) -> np.ndarray:
    out = np.asarray(value)
    out = _wrap(out, element) if out.dtype.kind in "iu" else out.astype(storage_dtype(element), copy=False)
    if shape is not None:
        shape = tuple(int(e) for e in shape)
        out = out.reshape(shape) if out.size == int(np.prod(shape, dtype=np.int64)) else np.broadcast_to(out, shape)
    return out


# --------------------------------------------------------------------------------------- scalars

#: arith.cmpi predicates by their enum value (eq ne slt sle sgt sge ult ule ugt uge).
_CMPI = {
    0: np.equal,
    1: np.not_equal,
    2: np.less,
    3: np.less_equal,
    4: np.greater,
    5: np.greater_equal,
    6: np.less,
    7: np.less_equal,
    8: np.greater,
    9: np.greater_equal,
}


def _cmpf(predicate: int, a, b):
    """arith.cmpf by enum value (false oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno true)."""
    a, b = np.asarray(a), np.asarray(b)
    unordered = np.isnan(a) | np.isnan(b)
    ordered = ~unordered
    table = {
        0: lambda: np.zeros(np.broadcast(a, b).shape, np.bool_),
        1: lambda: ordered & (a == b),
        2: lambda: ordered & (a > b),
        3: lambda: ordered & (a >= b),
        4: lambda: ordered & (a < b),
        5: lambda: ordered & (a <= b),
        6: lambda: ordered & (a != b),
        7: lambda: ordered,
        8: lambda: unordered | (a == b),
        9: lambda: unordered | (a > b),
        10: lambda: unordered | (a >= b),
        11: lambda: unordered | (a < b),
        12: lambda: unordered | (a <= b),
        13: lambda: unordered | (a != b),
        14: lambda: unordered,
        15: lambda: np.ones(np.broadcast(a, b).shape, np.bool_),
    }
    if predicate not in table:
        raise ReferenceError(f"arith.cmpf predicate {predicate} is not defined")
    return table[predicate]()


def _bits(element: str) -> int:
    return int(element[1:]) if element.startswith("i") and element[1:].isdigit() else 64


def _unsigned(value, element: str):
    bits = _bits(element)
    kind = {1: np.uint8, 4: np.uint8, 6: np.uint8, 8: np.uint8,
            16: np.uint16, 32: np.uint32, 64: np.uint64}[bits]
    unsigned = np.asarray(value).astype(kind)
    return unsigned & ((1 << bits) - 1) if bits < 8 else unsigned


_ERF = np.frompyfunc(math.erf, 1, 1)


def _erf(x):
    """erf in float64 per element (numpy has none), returned in the input's float type."""
    x = np.asarray(x)
    return _ERF(x.astype(np.float64)).astype(np.float64).astype(x.dtype)


def _predicate(op) -> int:
    # An explicit None test: predicate 0 (``eq``) is an IntegerAttr that is falsy, so ``a or b`` would
    # read it as absent.
    attr = op.properties.get("predicate")
    if attr is None:
        attr = op.attributes.get("predicate")
    if attr is None:
        raise ReferenceError(f"{op.name} has no predicate")
    return int(attr.value.data)


def _constant(op):
    """An arith.constant as a numpy scalar or array."""
    value = op.properties["value"]
    rtype = op.results[0].type
    element = _elem(rtype)
    if hasattr(rtype, "get_shape"):  # a dense tensor constant
        shape = _shape(rtype)
        from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, IntegerType

        if (
            type(value) is DenseIntOrFPElementsAttr
            and value.type == rtype
            and isinstance(value.get_element_type(), IntegerType)
            and element in ("i8", "i16", "i32", "i64")
            and len(value.data.data) % value.get_element_type().compile_time_size == 0
        ):
            # xDSL's scalar unpack format also specifies signedness and byte order.
            # Copy into native storage so the array is writable.
            values = np.frombuffer(value.data.data, dtype=np.dtype(value.get_element_type().format)).astype(
                storage_dtype(element), copy=True
            )
        else:
            values = list(value.get_values()) if hasattr(value, "get_values") else None
        if values is None:
            raise ReferenceError(f"tensor constant {value} has no readable elements")
        if len(values) == 1 and int(np.prod(shape, dtype=np.int64)) != 1:
            array = np.full(shape, values[0], dtype=storage_dtype(element))
        else:
            array = np.asarray(values, dtype=storage_dtype(element)).reshape(shape)
        return _store(array, element)
    data = getattr(value, "value", None)
    raw = data.data if data is not None and hasattr(data, "data") else value
    if element in {"f32", "f16", "f64"} or element in _REDUCED_FLOATS:
        return np.asarray(float(raw), dtype=storage_dtype(element))[()]
    return _wrap(int(raw), element)[()]


def _cast_to(value, element: str):
    """Values converted to ``element``."""
    return _store(value, element)


def _fma_f32(a, b, c):
    """Evaluate an IEEE binary32 fused multiply-add with one rounding."""
    product = np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    total = product + c
    # The product is exact in binary64. Recover the sign of the sum's lost bits
    # with FastTwoSum, using the operand with the larger magnitude first.
    product_first = np.abs(product) >= np.abs(c)
    large = np.where(product_first, product, c)
    small = np.where(product_first, c, product)
    residual = small - (total - large)
    # Every binary32 midpoint has an even binary64 significand. Round inexact
    # binary64 intermediates to odd so the following binary32 cast resolves ties
    # in the direction of the exact sum. Preserve exact sums and nonfinite results.
    even = (total.view(np.uint64) & np.uint64(1)) == 0
    adjust = even & np.isfinite(total) & (residual != 0)
    direction = np.copysign(np.inf, residual)
    return np.where(adjust, np.nextafter(total, direction), total).astype(np.float32)


def _body_op(op, env: dict[int, Any], *, index_of: Callable[[int], np.ndarray] | None = None):
    """One scalar op of a region, over numpy arrays (or scalars). Returns its result."""
    name = op.name
    args = [env[id(o)] for o in op.operands]
    out = op.results[0].type if op.results else None
    element = _elem(out) if out is not None else None

    def fl(v):
        return np.asarray(v)

    if name == "arith.constant":
        return _constant(op)
    if name == "linalg.index":
        if index_of is None:
            raise ReferenceError("linalg.index outside a structured op")
        return index_of(int(op.properties["dim"].value.data))
    if name in ("arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.maximumf", "arith.minimumf"):
        a, b = fl(args[0]), fl(args[1])
        fn = {
            "arith.addf": np.add,
            "arith.subf": np.subtract,
            "arith.mulf": np.multiply,
            "arith.divf": np.divide,
            "arith.maximumf": np.maximum,
            "arith.minimumf": np.minimum,
        }[name]
        with np.errstate(all="ignore"):
            return _cast_to(fn(a, b), element)
    if name in ("arith.maxnumf", "arith.minnumf"):
        fn = np.fmax if name == "arith.maxnumf" else np.fmin
        return _cast_to(fn(fl(args[0]), fl(args[1])), element)
    if name == "arith.negf":
        return _cast_to(-fl(args[0]), element)
    if name in ("arith.addi", "arith.subi", "arith.muli", "arith.andi", "arith.ori", "arith.xori"):
        fn = {
            "arith.addi": np.add,
            "arith.subi": np.subtract,
            "arith.muli": np.multiply,
            "arith.andi": np.bitwise_and,
            "arith.ori": np.bitwise_or,
            "arith.xori": np.bitwise_xor,
        }[name]
        with np.errstate(all="ignore"):
            return _wrap(fn(_signed(args[0], element), _signed(args[1], element)), element)
    if name in ("arith.maxsi", "arith.minsi"):
        fn = np.maximum if name == "arith.maxsi" else np.minimum
        return _wrap(fn(_signed(args[0], element), _signed(args[1], element)), element)
    if name in ("arith.divsi", "arith.remsi", "arith.floordivsi"):
        # Integer arithmetic throughout: a float quotient loses the low bits of any operand past 2**53.
        a, b = (_signed(v, element).astype(np.int64) for v in args)
        if np.any(b == 0):
            raise ReferenceError(f"{name} by zero is undefined")
        if name != "arith.remsi" and np.any((a == -1 << (_bits(element) - 1)) & (b == -1)):
            raise ReferenceError(f"{name} of the least value by -1 is undefined")
        with np.errstate(over="ignore"):
            floor = np.floor_divide(a, b)  # rounds toward -inf, as arith.floordivsi does
            quotient = floor + (((a - b * floor) != 0) & ((a < 0) != (b < 0)))  # round toward zero
            result = {"arith.divsi": quotient, "arith.floordivsi": floor}.get(name, a - b * quotient)
        return _wrap(result, element)
    if name in ("arith.divui", "arith.remui"):
        ua, ub = _unsigned(args[0], element), _unsigned(args[1], element)
        if np.any(ub == 0):
            raise ReferenceError(f"{name} by zero is undefined")
        return _wrap(ua // ub if name == "arith.divui" else ua % ub, element)
    if name in ("arith.minui", "arith.maxui"):
        a, b = fl(args[0]), fl(args[1])
        ua, ub = _unsigned(a, element), _unsigned(b, element)
        keep_a = ua <= ub if name == "arith.minui" else ua >= ub
        return np.where(keep_a, a, b).astype(storage_dtype(element))
    if name in ("arith.shrsi", "arith.shrui", "arith.shli"):
        # An amount outside [0, width) is poison in the IR, so it is refused rather
        # than given whatever value numpy's shift would produce.
        width = _bits(element)
        a, s = _signed(args[0], element), fl(args[1]).astype(np.int64)
        if np.any((s < 0) | (s >= width)):
            raise ReferenceError(f"{name} by an amount outside [0, {width}) is poison")
        a = _unsigned(a, element) if name == "arith.shrui" else a
        shift = np.left_shift if name == "arith.shli" else np.right_shift
        return _wrap(shift(a, s.astype(a.dtype)), element)
    if name == "arith.cmpi":
        predicate, source = _predicate(op), _elem(op.operands[0].type)
        read = _unsigned if predicate >= 6 else _signed
        return _CMPI[predicate](read(args[0], source), read(args[1], source))
    if name == "arith.cmpf":
        return _cmpf(_predicate(op), args[0], args[1])
    if name == "arith.select":
        yes, no = args[1], args[2]
        if element in ("i8", "i16", "i32", "i64", "index"):
            # Mixing uint64 and int64 in np.where promotes both to float64, losing low bits.
            yes, no = _signed(yes, element), _signed(no, element)
        return np.where(fl(args[0]).astype(np.bool_), yes, no)
    if name in ("arith.extsi", "arith.trunci", "arith.index_cast"):
        return _wrap(_signed(args[0], _elem(op.operands[0].type)), element)
    if name in ("arith.extui", "arith.index_castui"):
        source = _elem(op.operands[0].type)
        return _wrap(_unsigned(args[0], source), element)
    if name == "arith.sitofp":
        return _cast_to(_signed(args[0], _elem(op.operands[0].type)).astype(np.float64), element)
    if name == "arith.uitofp":
        return _cast_to(_unsigned(args[0], _elem(op.operands[0].type)).astype(np.float64), element)
    if name == "arith.fptosi":
        value = np.trunc(fl(args[0]))
        if element in ("i1", "i4", "i6") and not np.all(np.abs(value + 0.5) < 1 << (_bits(element) - 1)):
            raise ReferenceError(f"{name} of a value outside {element} is poison")
        with np.errstate(all="ignore"):
            return _wrap(value.astype(np.int64), element)
    if name in ("arith.extf", "arith.truncf"):
        return _cast_to(args[0], element)
    if name == "arith.bitcast":
        source_type = op.operands[0].type
        source = _elem(source_type)
        target_dtype = np.dtype(storage_dtype(element))
        value = np.asarray(args[0], dtype=storage_dtype(source))
        if (value.dtype.itemsize != target_dtype.itemsize or source == "index" or element == "index"
                or source == "i1" or element == "i1"):
            raise ReferenceError(f"unsupported scalar bitcast from {source} to {element}")
        if source in {"i4", "i6"}:
            value = _unsigned(value, source)
        return _cast_to(value.view(target_dtype), element)
    if name == "math.absi":
        return _wrap(np.abs(_signed(args[0], element)), element)
    if name == "math.ctlz":
        value = _unsigned(args[0], element)
        # frexp gives the exact bit length for a 32-bit word, including powers of two.
        if int(element[1:]) <= 32:
            return (int(element[1:]) - np.frexp(value)[1]).astype(storage_dtype(element))
        raise ReferenceError(f"unsupported count-leading-zeros type {element}")
    if name.startswith("math."):
        x = fl(args[0])
        with np.errstate(all="ignore"):
            if name == "math.exp":
                # NumPy's binary32 SIMD exponential can introduce a full ULP
                # of error before softmax or integer rounding. Evaluate with
                # a wider intermediate, then round to the declared result.
                y = np.exp(x.astype(np.float64)) if element == "f32" else np.exp(x)
            elif name == "math.exp2":
                y = np.exp2(x)
            elif name == "math.erf":
                y = _erf(x)
            elif name == "math.tanh":
                y = np.tanh(x)
            elif name == "math.absf":
                y = np.abs(x)
            elif name == "math.copysign":
                y = np.copysign(x, args[1])
            elif name == "math.trunc":
                y = np.trunc(x)
            elif name == "math.rsqrt":
                y = 1.0 / np.sqrt(x)
            elif name == "math.sqrt":
                y = np.sqrt(x)
            elif name == "math.fma" and element == "f32":
                return _fma_f32(*args)
            elif name == "math.roundeven":
                y = np.rint(x)
            elif name == "math.round":
                y = np.sign(x) * np.floor(np.abs(x) + 0.5)
            elif name == "math.floor":
                y = np.floor(x)
            elif name == "math.ceil":
                y = np.ceil(x)
            elif name == "math.absf":
                y = np.abs(x)
            elif name == "math.sin":
                y = np.sin(x)
            elif name == "math.cos":
                y = np.cos(x)
            elif name == "math.log":
                y = np.log(x)
            elif name == "math.log2":
                y = np.log2(x)
            elif name == "math.powf":
                y = np.power(x, fl(args[1]))
            else:
                raise ReferenceError(f"no numpy evaluation for {name}")
        return _cast_to(y, element)
    raise ReferenceError(f"no numpy evaluation for body op {name}")


# ------------------------------------------------------------------------------ structured ops


def _bind_extents(value_shape: Sequence[int], amap, extents: list[int | None]) -> None:
    """Record the extent of every dim ``amap`` names as a bare result, from the operand's shape."""
    from xdsl.ir.affine import AffineDimExpr

    for axis, expr in enumerate(amap.results):
        if isinstance(expr, AffineDimExpr) and extents[int(expr.position)] is None:
            extents[int(expr.position)] = int(value_shape[axis])


def _affine(expr, index_of: Callable[[int], np.ndarray]):
    """An affine expression over the iteration space, as a broadcastable integer array."""
    from xdsl.ir.affine import (
        AffineBinaryOpExpr,
        AffineBinaryOpKind,
        AffineConstantExpr,
        AffineDimExpr,
    )

    if isinstance(expr, AffineDimExpr):
        return index_of(int(expr.position))
    if isinstance(expr, AffineConstantExpr):
        return np.int64(int(expr.value))
    if isinstance(expr, AffineBinaryOpExpr):
        lhs, rhs = _affine(expr.lhs, index_of), _affine(expr.rhs, index_of)
        kind = expr.kind
        if kind == AffineBinaryOpKind.Add:
            return lhs + rhs
        if kind == AffineBinaryOpKind.Mul:
            return lhs * rhs
        if kind == AffineBinaryOpKind.FloorDiv:
            return np.floor_divide(lhs, rhs)
        if kind == AffineBinaryOpKind.CeilDiv:
            return -np.floor_divide(-lhs, rhs)
        if kind == AffineBinaryOpKind.Mod:
            return np.mod(lhs, rhs)
    raise ReferenceError(f"affine expression {expr} is not evaluated")


def _index_of(space: Sequence[int]) -> Callable[[int], np.ndarray]:
    """The index of a dim as an array that broadcasts over the iteration space."""
    return lambda d: np.arange(space[d], dtype=np.int64).reshape([-1 if e == d else 1 for e in range(len(space))])


def _map_view(value: np.ndarray, amap, extents: list[int | None]) -> np.ndarray:
    """``value`` laid over the iteration space through ``amap``: a view broadcastable to it.

    A map of distinct dims and constants is a transpose-and-reshape (no copy); a map with a compound
    result (a window's ``stride * out + tap``) or a repeated dim (a diagonal) is a gather over index
    arrays built from the map."""
    from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr

    n = int(amap.num_dims)
    array = np.asarray(value)
    named = [int(e.position) for e in amap.results if isinstance(e, AffineDimExpr)]
    if (len(set(named)) != len(named)
            or any(not isinstance(e, (AffineDimExpr, AffineConstantExpr)) for e in amap.results)):
        if any(e is None for e in extents):
            raise ReferenceError(f"a gathering map {amap} reads dims no other operand bounds")
        index = tuple(np.asarray(_inside(_affine(e, _index_of(extents)), size))
                      for e, size in zip(amap.results, array.shape, strict=True))
        return array[index] if index else array
    dims: list[int] = []
    take: list[tuple[int, int]] = []
    for axis, expr in enumerate(amap.results):
        if isinstance(expr, AffineDimExpr):
            d = int(expr.position)
            dims.append(d)
            size = array.shape[axis] if array.ndim else 1
            if extents[d] is None:
                extents[d] = int(size)
        else:
            take.append((axis, int(expr.value)))
    for axis, index in sorted(take, reverse=True):
        array = np.take(array, _inside(index, array.shape[axis]), axis=axis)
    order = sorted(range(len(dims)), key=lambda i: dims[i])
    array = np.transpose(array, order) if array.ndim > 1 else array
    shape = [1] * n
    for i, d in enumerate(sorted(dims)):
        shape[d] = array.shape[i]
    return array.reshape(shape)


def _output_from_space(value: np.ndarray, amap, shape: Sequence[int]) -> np.ndarray:
    """A value over the iteration space (reduced dims dropped) laid out by an output map."""
    from xdsl.ir.affine import AffineDimExpr

    dims = [int(e.position) for e in amap.results if isinstance(e, AffineDimExpr)]
    fixed = [axis for axis, e in enumerate(amap.results) if not isinstance(e, AffineDimExpr)]
    if any(shape[axis] != 1 for axis in fixed):
        raise ReferenceError("an output map with a constant result needs an axis of extent one")
    array = np.asarray(value)
    keep = sorted(dims)
    # One axis per iteration dim; a dim the output does not name was reduced to extent one.
    dropped = tuple(d for d in range(array.ndim) if d not in keep)
    if dropped:
        if any(array.shape[d] != 1 for d in dropped):
            raise ReferenceError("an output map drops a dim that was not reduced")
        array = np.squeeze(array, axis=dropped)
    order = [keep.index(d) for d in dims]
    array = np.transpose(array, order) if array.ndim > 1 else array
    return np.broadcast_to(np.expand_dims(array, fixed), tuple(shape))


_COMBINERS = {
    "arith.addf": np.add,
    "arith.addi": np.add,
    "arith.maximumf": np.maximum,
    "arith.minimumf": np.minimum,
    "arith.maxnumf": np.fmax,
    "arith.minnumf": np.fmin,
    "arith.maxsi": np.maximum,
    "arith.minsi": np.minimum,
    "arith.mulf": np.multiply,
    "arith.muli": np.multiply,
    "arith.andi": np.bitwise_and,
    "arith.ori": np.bitwise_or,
}


def _split_reduction(block, acc_args: Sequence[Any]):
    """``(combiner op, the operand that is not the accumulator)`` for each yielded value, or None."""
    yielded = list(block.last_op.operands)
    out = []
    for value, acc in zip(yielded, acc_args, strict=True):
        owner = getattr(value, "owner", None)
        if owner is None or owner.name not in _COMBINERS or len(owner.operands) != 2:
            return None
        a, b = owner.operands
        if a is acc:
            out.append((owner, b))
        elif b is acc:
            out.append((owner, a))
        else:
            return None
    return out


def _ordered_float_reduction(split) -> bool:
    """Scalar fast-math permission belongs to the actual combiner, never provenance/shape."""
    for combiner, _ in split:
        element = _elem(combiner.results[0].type)
        if element not in {"f16", "f32", "f64"} and element not in _REDUCED_FLOATS:
            continue
        # NumPy promotes low-precision reduction intermediates. Reassociation does
        # not authorize changing each source operation's declared precision.
        if element == "f16" or element in _REDUCED_FLOATS:
            return True
        flags = getattr(getattr(combiner, "fastmath", None), "data", ())
        if not any(getattr(flag, "value", None) == "reassoc" for flag in flags):
            return True
    return False


def _depends_on(value, targets: set[int], block) -> bool:
    seen: set[int] = set()
    stack = [value]
    while stack:
        v = stack.pop()
        if id(v) in targets:
            return True
        owner = getattr(v, "owner", None)
        if owner is None or getattr(owner, "parent", None) is not block or id(owner) in seen:
            continue
        seen.add(id(owner))
        # An operation also reads what its nested regions capture.
        for inner in owner.walk():
            stack.extend(inner.operands)
    return False


def _contraction(block):
    """``(a arg index, b arg index, a chain, b chain)`` when the body is cast(a) * cast(b) + acc."""
    acc = block.args[-1]
    split = _split_reduction(block, [acc])
    if split is None or split[0][0].name not in ("arith.addf", "arith.addi"):
        return None
    _combiner, product = split[0]
    # A plain sum (``acc + in``) adds a block argument, whose owner is the block, not an operation.
    owner = getattr(product, "owner", None)
    if getattr(owner, "name", None) not in ("arith.mulf", "arith.muli"):
        return None

    def chain(value):
        ops = []
        while not any(value is arg for arg in block.args):
            o = getattr(value, "owner", None)
            if o is None or o.name not in ("arith.extsi", "arith.extui", "arith.sitofp", "arith.extf", "arith.truncf"):
                return None
            ops.append(o)
            value = o.operands[0]
        index = next(i for i, arg in enumerate(block.args) if arg is value)
        return index, list(reversed(ops))

    left, right = chain(owner.operands[0]), chain(owner.operands[1])
    if left is None or right is None or left[0] == right[0] or max(left[0], right[0]) >= len(block.args) - 1:
        return None
    return left, right, owner


def _einsum_letters(n: int) -> str:
    return "abcdefghijklmnopqrstuvwxyz"[:n]


def _generic(op, env: dict[int, Any]) -> list[np.ndarray]:
    from xdsl.ir.affine import AffineDimExpr

    maps = [m.data for m in op.indexing_maps.data]
    iterators = [str(i.data) for i in op.iterator_types.data]
    n = len(iterators)
    inputs, outputs = list(op.inputs), list(op.outputs)
    operands = inputs + outputs
    extents: list[int | None] = [None] * n
    elements = [_elem(v.type) for v in operands]
    raw = [env[id(v)] for v in operands]
    for r, m in zip(raw, maps, strict=True):
        _bind_extents(np.shape(r), m, extents)
    views = [_map_view(_load(r, e), m, extents) for r, e, m in zip(raw, elements, maps, strict=True)]
    block = op.body.blocks[0]
    reduced = [d for d, kind in enumerate(iterators) if kind == "reduction"]
    if any(e is None for e in extents):
        raise ReferenceError(f"iteration extents {extents} are not all bound by an operand")
    shapes = [_shape(v.type) for v in outputs]

    if reduced:
        contraction = _contraction(block)
        if (contraction is not None and len(outputs) == 1
                and not _REDUCED_FLOATS.keys() & set(elements)
                and all(isinstance(e, AffineDimExpr) for e in maps[-1].results)):
            (li, lchain), (ri, rchain), _ = contraction
            benv: dict[int, Any] = {}
            letters = _einsum_letters(n)

            def operand(index, chain_ops):
                results = maps[index].results
                if all(isinstance(expr, AffineDimExpr) for expr in results):
                    dims = [expr.position for expr in results]
                    benv[id(block.args[index])] = _load(raw[index], elements[index])
                else:
                    # Gather only the axes used by this operand. Let einsum
                    # contract over them without broadcasting the full product.
                    used = set().union(*(expr.used_dims() for expr in results))
                    dims = sorted(used)
                    axes = tuple(d for d in range(n) if d not in used)
                    benv[id(block.args[index])] = np.squeeze(views[index], axis=axes)
                for c in chain_ops:
                    benv[id(c.results[0])] = _body_op(c, benv)
                result = chain_ops[-1].results[0] if chain_ops else block.args[index]
                return benv[id(result)], "".join(letters[d] for d in dims)

            a, lhs = operand(li, lchain)
            b, rhs = operand(ri, rchain)
            out = "".join(letters[expr.position] for expr in maps[-1].results)
            spec = f"{lhs},{rhs}->{out}"
            out_element = elements[-1]
            if np.asarray(a).dtype.kind in "iub":
                # EXACT: products of int8-range operands and their sums stay far below 2**53, so float64
                # BLAS adds them without rounding. Wider operands take the exact integer path.
                small = all(-1 << 15 <= np.min(v, initial=0) and np.max(v, initial=0) <= 1 << 15 for v in (a, b))
                depth = int(np.prod([extents[d] for d in reduced]))
                if small and depth < (1 << 20):
                    summed = np.einsum(spec, np.asarray(a, np.float64), np.asarray(b, np.float64), optimize=True)
                    summed = np.rint(summed).astype(np.int64)
                else:
                    summed = np.einsum(spec, np.asarray(a, np.int64), np.asarray(b, np.int64))
                init = np.asarray(_load(raw[-1], out_element)).astype(np.int64)
                total = summed + init
            else:
                summed = np.einsum(spec, np.asarray(a, np.float32), np.asarray(b, np.float32), optimize=True)
                total = summed.astype(np.float32) + np.asarray(_load(raw[-1], out_element), np.float32)
            return [_store(total, out_element, shapes[0])]

    space = tuple(int(e) for e in extents)
    index_of = _index_of(space)
    benv = {id(arg): view for arg, view in zip(block.args, views, strict=True)}
    body_env = ChainMap(benv, env)
    if not reduced:
        for body in block.ops:
            if body.name == "linalg.yield":
                break
            _eval_body(body, body_env, index_of=index_of)
        results = []
        for value, amap, shape, element in zip(
            block.last_op.operands, maps[len(inputs) :], shapes, elements[len(inputs) :], strict=True
        ):
            full = np.broadcast_to(np.asarray(benv[id(value)]), space)
            results.append(_contiguous(_store(_output_from_space(full, amap, shape), element)))
        return results

    # General reductions use the original source loop unless their arithmetic permits the folded
    # path. That path computes the input-only side, folds it, then combines the initial output once.
    accs = list(block.args[len(inputs) :])
    split = _split_reduction(block, accs)
    acc_ids = {id(a) for a in accs}
    # A combined operand that reads any accumulator changes at every step, so it cannot be folded first.
    if (split is None or _ordered_float_reduction(split)
            or any(_depends_on(x, acc_ids, block) for _, x in split)):
        return _sequential_reduction(op, block, env, views, space, reduced, maps, shapes, elements, len(inputs))
    for body in block.ops:
        if body.name == "linalg.yield":
            break
        if any(body is s[0] for s in split):
            continue
        if any(_depends_on(r, acc_ids, block) for r in body.results):
            raise ReferenceError("a reduction body that reads its accumulator before combining is not evaluated")
        _eval_body(body, body_env, index_of=index_of)
    results = []
    for (combiner, x), acc_view, amap, shape, element in zip(
        split, views[len(inputs) :], maps[len(inputs) :], shapes, elements[len(inputs) :], strict=True
    ):
        ufunc = _COMBINERS[combiner.name]
        full = np.broadcast_to(_signed(benv[id(x)], element), space)
        folded = ufunc.reduce(full, axis=tuple(reduced), keepdims=True)
        with np.errstate(all="ignore"):
            total = _cast_to(ufunc(_signed(acc_view, element), folded), element)
        results.append(_contiguous(_store(_output_from_space(total, amap, shape), element)))
    return results


#: A source-ordered reduction runs one reduction index at a time; bound that interpreter work.
SEQUENTIAL_REDUCTION_LIMIT = 1 << 16


def _sequential_reduction(op, block, env, views, space, reduced, maps, shapes, elements, n_inputs):
    """A reduction evaluated as the IR states it: one reduction index after another, the body run over
    every parallel point at once with the accumulators carried between steps. Exact for any body (an
    arg-min's value/index pair included), and bounded, because it is a loop in Python."""
    steps = int(np.prod([space[d] for d in reduced], dtype=np.int64))
    if steps > SEQUENTIAL_REDUCTION_LIMIT:
        raise ReferenceError(
            f"a source-ordered reduction runs {steps} steps, over the "
            f"{SEQUENTIAL_REDUCTION_LIMIT} this evaluator steps through"
        )
    n = len(space)
    carried = [
        np.array(np.broadcast_to(v, [1 if d in reduced else space[d] for d in range(n)])) for v in views[n_inputs:]
    ]
    for point in np.ndindex(*[space[d] for d in reduced]):
        at = dict(zip(reduced, point, strict=True))

        def index_of(d: int, at=at) -> np.ndarray:
            return np.int64(at[d]) if d in at else _index_of(space)(d)

        benv: dict[int, Any] = {}
        for arg, view in zip(block.args[:n_inputs], views[:n_inputs], strict=True):
            index = tuple(slice(at[d], at[d] + 1) if d in at and view.shape[d] != 1 else slice(None) for d in range(n))
            benv[id(arg)] = view[index]
        for arg, value in zip(block.args[n_inputs:], carried, strict=True):
            benv[id(arg)] = value
        body_env = ChainMap(benv, env)
        for body in block.ops:
            if body.name == "linalg.yield":
                carried = [
                    np.array(np.broadcast_to(benv[id(v)], c.shape)) for v, c in zip(body.operands, carried, strict=True)
                ]
                break
            _eval_body(body, body_env, index_of=index_of)
    return [
        _contiguous(_store(_output_from_space(value, amap, shape), element))
        for value, amap, shape, element in zip(carried, maps[n_inputs:], shapes, elements[n_inputs:], strict=True)
    ]


def _ordered_matmul(op, env):
    """Run the named operation's scalar region in K order, including the seed and each rounding.

    Adapted from the reference of ucb-bar/merlin at 14cb00f0ff (branch feat/compiler-from-spec).
    """
    from xdsl.ir.affine import AffineDimExpr, AffineMap

    maps = [AffineMap(3, 0, tuple(map(AffineDimExpr, dims))) for dims in ((0, 2), (2, 1), (0, 1))]
    elements = [_elem(v.type) for v in op.operands]
    raw = [env[id(v)] for v in op.operands]
    (m, k), (depth, n), seed = map(np.shape, raw)
    if depth != k or seed != (m, n):
        raise ReferenceError("inconsistent matrix or seed shape")
    space = [m, n, k]
    views = [_map_view(_load(value, element), amap, space)
             for value, element, amap in zip(raw, elements, maps, strict=True)]
    return _sequential_reduction(op, op.regions[0].block, env, views, space, [2], maps,
                                 [_shape(op.results[0].type)], elements, 2)


def _extract(op, env):
    source = np.asarray(env[id(op.operands[0])])
    indices = tuple(np.asarray(env[id(value)], dtype=np.int64) for value in op.operands[1:])
    for index, extent in zip(indices, source.shape[source.ndim - len(indices):], strict=True):
        _inside(index, extent)
    if source.ndim > len(indices):  # one operand of several tiles, stacked by _evaluate_tiles
        if any(index.ndim >= env["tile"].ndim for index in indices):
            raise ReferenceError("a shared tile run does not read a tensor at an index taken from data")
        indices = (env["tile"], *indices)
    return _load(source[indices], _elem(op.operands[0].type))


def _eval_body(op, env, *, index_of=None):
    if op.name == "tensor.extract":
        values = [_extract(op, env)]
    elif op.name == "scf.for":
        values = _scf_for(op, env, index_of=index_of)
    else:
        values = [_body_op(op, env, index_of=index_of)]
    for result, value in zip(op.results, values, strict=True):
        env[id(result)] = value


def evaluate_lanes(block, inputs: Sequence[np.ndarray]) -> list[np.ndarray]:
    """A pointwise tensor function on flat lanes instead of its own shape."""
    from xdsl.ir.affine import AffineMap

    env = dict(zip(map(id, block.args), inputs, strict=True))
    for op in block.ops:
        if op.name == "linalg.generic":
            maps = [m.data for m in op.indexing_maps]
            identity = AffineMap.identity(len(op.iterator_types))
            if (any(i.data.value != "parallel" for i in op.iterator_types) or len(op.results) != 1
                    or maps[-1] != identity or any(m.results and m != identity for m in maps)):
                raise ReferenceError("a generic that is not pointwise")
            lanes = {id(arg): env[id(value)] for arg, value in zip(op.body.block.args, op.inputs)}
            for inner in op.body.block.ops:
                if inner.name == "linalg.yield":
                    env[id(op.results[0])] = lanes[id(inner.operands[0])]
                elif not set(map(id, inner.operands)) <= lanes.keys():
                    raise ReferenceError("a body that reads its output or a value from outside")
                else:
                    _eval_body(inner, lanes)
        elif op.name == "tensor.splat":
            env[id(op.results[0])] = env[id(op.operands[0])]
        elif op.name == "arith.constant" and not getattr(op.results[0].type, "shape", ()):
            env[id(op.results[0])] = _constant(op)
        elif op.name == "func.return":
            return [np.broadcast_to(env[id(value)], np.shape(inputs[0])) for value in op.operands]
        elif op.name != "tensor.empty":
            raise ReferenceError(f"{op.name} is not pointwise")
    raise ReferenceError("the function returns nothing")


def _reduce(op, env) -> list[np.ndarray]:
    dims = tuple(_ints(op.properties["dimensions"]))
    count = len(op.results)
    inputs, inits = list(op.operands)[:count], list(op.operands)[count:]
    block = op.regions[0].blocks[0]
    split = _split_reduction(block, list(block.args[count:]))
    if split is None or any(x is not arg for (_c, x), arg in zip(split, block.args[:count], strict=True)):
        raise ReferenceError("a linalg.reduce whose body is not combiner(input, acc) is not evaluated")
    if _ordered_float_reduction(split):
        return _ordered_reduce(op, env, dims)
    out = []
    for (combiner, _x), value, init, result in zip(split, inputs, inits, op.results, strict=True):
        element = _elem(result.type)
        data = _load(env[id(value)], _elem(value.type))
        folded = _COMBINERS[combiner.name].reduce(_signed(data, element), axis=dims)
        with np.errstate(all="ignore"):
            total = _COMBINERS[combiner.name](_signed(_load(env[id(init)], element), element), folded)
        out.append(_contiguous(_store(_cast_to(total, element), element, _shape(result.type))))
    return out


def _ordered_reduce(op, env, dims) -> list[np.ndarray]:
    """Interpret the original scalar region at each reduction point, with the original init."""
    count = len(op.results)
    inputs, inits = list(op.operands)[:count], list(op.operands)[count:]
    block = op.regions[0].blocks[0]
    values = [_load(env[id(value)], _elem(value.type)) for value in inputs]
    carried = [np.array(_load(env[id(value)], _elem(value.type))) for value in inits]
    shape = values[0].shape
    steps = math.prod(shape[dim] for dim in dims)
    if steps > SEQUENTIAL_REDUCTION_LIMIT:
        raise ReferenceError(
            f"a source-ordered reduction runs {steps} steps, over the "
            f"{SEQUENTIAL_REDUCTION_LIMIT} this evaluator steps through"
        )
    for point in np.ndindex(*(shape[dim] for dim in dims)):
        at = dict(zip(dims, point, strict=True))
        selection = tuple(at.get(dim, slice(None)) for dim in range(len(shape)))
        arguments = [value[selection] for value in values] + carried
        local = {id(arg): value for arg, value in zip(block.args, arguments, strict=True)}
        body_env = ChainMap(local, env)
        for body in block.ops:
            if body.name == "linalg.yield":
                carried = [np.array(local[id(value)]) for value in body.operands]
                break
            _eval_body(body, body_env)
    return [
        _contiguous(_store(value, _elem(result.type), _shape(result.type)))
        for value, result in zip(carried, op.results, strict=True)
    ]


def _scf_for(op, env, *, index_of=None, evaluate=None) -> list[Any]:
    operands = list(op.operands)
    bounds = [np.asarray(env[id(o)]) for o in operands[:3]]
    if any(bound.ndim for bound in bounds):
        raise ReferenceError("scf.for bounds must be invariant across the parallel linalg body")
    lower, upper, step = map(int, bounds)
    if step <= 0:
        raise ReferenceError("scf.for requires a positive step")
    iterations = range(lower, upper, step)
    if len(iterations) > SEQUENTIAL_REDUCTION_LIMIT:
        raise ReferenceError(f"scf.for exceeds the {SEQUENTIAL_REDUCTION_LIMIT} iteration limit")
    carried = [env[id(o)] for o in operands[3:]]
    block = op.regions[0].blocks[0]
    for i in iterations:
        local = ChainMap({id(block.args[0]): i}, env)
        for arg, value in zip(block.args[1:], carried, strict=True):
            local[id(arg)] = value
        if index_of is None:
            carried = _region(block, local, evaluate)
        else:
            for body in block.ops:
                if body.name == "scf.yield":
                    carried = [local[id(value)] for value in body.operands]
                    break
                _eval_body(body, local, index_of=index_of)
    return carried


#: The scalar operations that a shared run admits. Each has one right word for every element, whatever loop NumPy picks
#: for the shape and strides of its operands: integer arithmetic is exact, a comparison gives a bit, and the others copy
#: words. Float arithmetic stays out, because the sign and payload of a NaN and the sign of a zero depend on that loop.
_LAYOUT_FREE = frozenset({
    *(f"arith.{name}" for name in (
        "addi", "subi", "muli", "andi", "ori", "xori", "shli", "shrsi", "shrui", "maxsi", "minsi", "maxui", "minui",
        "divsi", "remsi", "divui", "remui", "floordivsi", "extsi", "extui", "trunci", "index_cast",
        "cmpi", "cmpf", "select", "bitcast", "constant")),
    "math.absi", "math.ctlz", "linalg.index", "linalg.yield", "scf.for", "scf.yield", "tensor.extract"})


def _shares_runs(function) -> bool:
    """Whether calls can share a run: one looped elementwise body of layout-free operations that reads tensors
    of static shape only by tensor.extract."""
    ops = list(function.body.block.ops)
    if len(ops) < 2:
        return False
    generic, end = ops[-2:]
    inner = [op for op in generic.walk() if op is not generic]
    read = [value for op in inner if op.name != "tensor.extract" for value in op.operands]
    return (generic.name == "linalg.generic" and all(op.name == "tensor.empty" for op in ops[:-2])
            and tuple(end.operands) == tuple(generic.results) and any(op.name == "scf.for" for op in inner)
            and all(kind.data.value == "parallel" for kind in generic.iterator_types.data)
            and all(m.data == m.data.identity(m.data.num_dims) for m in generic.indexing_maps.data)
            and all(op.name in _LAYOUT_FREE for op in inner) and not any(_shape(v.type) for v in read)
            and all(_shape(arg.type) and arg.type.has_static_shape() for arg in function.body.block.args))


def _evaluate_tiles(function, calls: Sequence[Sequence[Any]]) -> list[list[np.ndarray]]:
    """The results of each call, from one run of the shared body over a leading tile axis."""
    *empties, generic, _end = function.body.block.ops
    block, space = generic.body.block, _shape(generic.results[0].type)
    env = {id(arg): np.stack(values) for arg, values in zip(function.body.block.args, zip(*calls), strict=True)}
    env |= {id(op.results[0]): np.stack(evaluate_op(op, {}) * len(calls)) for op in empties}
    env |= {id(arg): env[id(value)] for arg, value in zip(block.args, generic.operands, strict=True)}
    env["tile"] = np.arange(len(calls)).reshape(-1, *[1] * len(space))
    for op in list(block.ops)[:-1]:
        _eval_body(op, env, index_of=_index_of(space))
    results = [np.broadcast_to(_store(env[id(value)], _elem(result.type)), (len(calls), *space))
               for value, result in zip(block.last_op.operands, generic.results, strict=True)]
    return [list(map(np.array, tile)) for tile in zip(*results, strict=True)]


def _tile_runs(block, placed, env):
    """``(stored, results)`` for calls that share runs of up to 64, each joining once ``env`` has all its operands."""
    shared = {name: function for name, function in placed.items() if _shares_runs(function)}
    missing, readers, ready, done = {}, defaultdict(list), defaultdict(dict), {}
    for op in block.ops:
        if op.name == "func.call" and op.callee.root_reference.data in shared:
            missing[op] = {id(value) for value in op.operands}
            for key in missing[op]:
                readers[key].append(op)

    def stored(key):
        for op in readers.pop(key, ()):
            missing[op].remove(key)
            if not missing[op]:
                ready[op.callee.root_reference.data][op] = True

    def results(op):
        waiting = ready[name := op.callee.root_reference.data]
        if waiting.pop(op, False) and waiting:
            group = [op, *(waiting.popitem()[0] for _ in range(min(len(waiting), 63)))]
            try:
                calls = [[env[id(value)] for value in call.operands] for call in group]
                done.update(zip(group, _evaluate_tiles(shared[name], calls), strict=True))
            except ReferenceError:
                return None  # each call of the group runs alone, so the error names its call
            for call in group:
                for result, value in zip(call.results, done[call], strict=True):
                    env[id(result)] = value
                    stored(id(result))
        return done.pop(op, None)

    for key in list(env):
        stored(key)
    return stored, results


def _region(block, env, evaluate=None) -> list[Any]:
    """Run a region's ops over scalars/tensors; returns what its terminator yields."""
    for op in block.ops:
        if op.name in ("scf.yield", "linalg.yield", "tensor.yield"):
            return [env[id(o)] for o in op.operands]
        for result, value in zip(op.results, (evaluate or evaluate_op)(op, env), strict=True):
            env[id(result)] = value
    return []


def evaluate_op(op, env: Mapping[int, Any], *, evaluate_branch=None) -> list[Any]:
    """Every result of one top-level (or region) operation, from the values in ``env`` by ``id``."""
    name = op.name
    if name == "builtin.unregistered" and op.op_name.data == QUANTIZE:
        return [quantize_per_tensor(op, env)]
    if name == "builtin.unregistered" and op.op_name.data == "quant_ext.dequantize_per_tensor":
        return [_dequantize_per_tensor(op, env)]
    if name == "builtin.unregistered" and op.op_name.data == "quant_ext.dequantize_per_channel":
        return [_dequantize_per_channel(op, env)]
    if name == "builtin.unregistered" and op.op_name.data == "merlin_iface.dispatch":
        from merlin.verification.interface import evaluate_dispatch

        return evaluate_dispatch(op, env)
    if name == "linalg.generic":
        return _generic(op, env)
    if name == "linalg.reduce":
        return _reduce(op, env)
    if name == "linalg.transpose":
        permutation = _ints(op.properties["permutation"])
        return [_contiguous(np.transpose(env[id(op.operands[0])], permutation))]
    if name == "linalg.matmul":
        maps = op.properties.get("indexing_maps")
        a, b, c = (env[id(o)] for o in op.operands)
        element = _elem(op.results[0].type)
        if "unsigned" in str(op.properties.get("cast")):
            raise ReferenceError("linalg.matmul with an unsigned cast is not evaluated")
        if maps is not None:
            identity = [str(m.data) for m in maps.data] == [
                "(d0, d1, d2) -> (d0, d2)",
                "(d0, d1, d2) -> (d2, d1)",
                "(d0, d1, d2) -> (d0, d1)",
            ]
            if not identity:
                raise ReferenceError(f"linalg.matmul with maps {[str(m.data) for m in maps.data]} is not evaluated")
        if element == "i1":
            raise ReferenceError("a matmul with an i1 result is not evaluated")
        if any(_elem(v.type) in _REDUCED_FLOATS for v in op.operands):
            return _ordered_matmul(op, env)
        # An integer operand widens to the result's type before the product.
        a, b = (_cast_to(_signed(v, _elem(o.type)), element) if np.asarray(v).dtype.kind in "iub" else v
                for v, o in zip((a, b), op.operands))
        product = np.matmul(_load(a, _elem(op.operands[0].type)), _load(b, _elem(op.operands[1].type)))
        return [_store(_cast_to(product + _load(c, element), element), element)]
    if name == "linalg.fill":
        value, init = env[id(op.operands[0])], op.operands[1]
        element = _elem(init.type)
        return [_contiguous(_store(np.full(_shape(init.type), value), element))]
    if name == "scf.for":
        return _scf_for(op, env, evaluate=evaluate_branch)
    if name == "scf.if":
        taken = op.regions[0] if bool(env[id(op.operands[0])]) else op.regions[1]
        if not taken.blocks:
            return []
        return _region(taken.blocks[0], ChainMap({}, env), evaluate_branch)
    if name == "tensor.splat":
        element = _elem(op.results[0].type)
        value = env[id(op.operands[0])]
        return [_contiguous(_store(np.full(_shape(op.results[0].type), value, storage_dtype(element)), element))]
    if name == "arith.constant":
        return [_constant(op)]
    if name == "tensor.empty":
        rtype = op.results[0].type
        dynamic = iter(op.operands)
        shape = [int(env[id(next(dynamic))]) if d <= _DYN // 2 else d for d in _shape(rtype)]
        return [np.zeros(shape, storage_dtype(_elem(rtype)))]
    if name == "tensor.extract":
        return [_extract(op, env)]
    if name == "tensor.insert":
        scalar = env[id(op.operands[0])]
        element = _elem(op.operands[1].type)
        destination = np.array(env[id(op.operands[1])], copy=True)
        index = tuple(_inside(int(env[id(o)]), extent)
                      for o, extent in zip(op.operands[2:], destination.shape, strict=True))
        destination[index] = _store(np.asarray(scalar), element)
        return [destination]
    if name.startswith(("arith.", "math.")):
        return [_body_op(op, env)]
    if name == "cf.assert":
        # The program's own runtime check: evaluated, never skipped, so a violated bound stops the oracle
        # exactly where the compiled program would trap.
        if not np.all(np.asarray(env[id(op.operands[0])]).astype(np.bool_)):
            message = op.properties.get("msg") or op.attributes.get("msg")
            raise ReferenceError(f"cf.assert failed: {getattr(message, 'data', message)}")
        return []
    if name == "tensor.dim":
        source = np.asarray(env[id(op.operands[0])])
        axis = int(env[id(op.operands[1])])
        if not 0 <= axis < source.ndim:
            raise ReferenceError(f"tensor.dim index {axis} is outside rank {source.ndim}")
        return [np.int64(source.shape[axis])]
    if name in (
        "tensor.collapse_shape",
        "tensor.expand_shape",
        "tensor.concat",
        "tensor.pad",
        "tensor.extract_slice",
        "tensor.insert_slice",
        "tensor.from_elements",
        "tensor.cast",
        "tensor.reshape",
    ):
        if name in ("tensor.cast",):
            return [env[id(op.operands[0])]]
        return [_view(op, env)]
    raise ReferenceError(f"no numpy evaluation for {name}")


# ------------------------------------------------------------------------------- tensor views


def _slice_index(op, rank: int) -> tuple[slice, ...]:
    segments = _ints(op.properties["operandSegmentSizes"])
    if any(segments[-3:]):
        raise ReferenceError(f"{op.name} with dynamic offsets, sizes or strides is not evaluated")
    arrays = [_ints(op.properties[k]) for k in ("static_offsets", "static_sizes", "static_strides")]
    if any(len(a) != rank for a in arrays):
        raise ReferenceError(f"{op.name} static arrays do not have the source rank {rank}")
    return tuple(slice(o, o + s * t, t) for o, s, t in zip(*arrays))


def _view(op, env) -> np.ndarray:
    """Pure data movement: reshapes, slices, concatenation and element packing."""
    name = op.name
    result_shape = _shape(op.results[0].type)
    if name in ("tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape"):
        return np.ascontiguousarray(env[id(op.operands[0])]).reshape(result_shape)
    if name == "tensor.concat":
        return np.concatenate([env[id(o)] for o in op.operands], axis=int(op.properties["dim"].value.data))
    if name == "tensor.extract_slice":
        source = np.asarray(env[id(op.operands[0])])
        return np.ascontiguousarray(source[_slice_index(op, source.ndim)]).reshape(result_shape)
    if name == "tensor.insert_slice":
        source, destination = env[id(op.operands[0])], np.array(env[id(op.operands[1])], copy=True)
        index = _slice_index(op, destination.ndim)
        destination[index] = np.asarray(source).reshape(destination[index].shape)
        return destination
    if name == "tensor.from_elements":
        element = _elem(op.results[0].type)
        return np.array([env[id(o)] for o in op.operands], dtype=storage_dtype(element)).reshape(result_shape)
    raise ReferenceError(f"no numpy evaluation for {name}")


# ------------------------------------------------------------------------------ quantization


def _codes(op, value: np.ndarray) -> np.ndarray:
    """The integers a dequantize reads. ``i8`` states no sign, so a ``quant_max`` above its maximum means unsigned."""
    high = op.properties.get("quant_max", op.attributes.get("quant_max"))
    if high is not None and int(high.value.data) > np.iinfo(value.dtype).max:
        return _unsigned(value, _elem(op.operands[0].type))
    return value


def _dequantize_per_tensor(op, env) -> np.ndarray:
    """Cast to f32 before subtracting the scalar zero point and multiplying the scalar scale."""
    if len(op.operands) != 3 or len(op.results) != 1:
        raise ReferenceError("per-tensor dequantization requires three operands and one result")
    x, scale, zp = op.operands
    result_type = op.results[0].type
    if (_elem(x.type) not in {"i8", "ui8", "i16", "i32"} or _elem(scale.type) != "f32"
            or _elem(zp.type) not in {"i32", "i64"} or _elem(result_type) != "f32"
            or _shape(x.type) != _shape(result_type) or _shape(scale.type) or _shape(zp.type)):
        raise ReferenceError("unsupported per-tensor dequantize signature")
    value, factor, zero_point = (np.asarray(env[id(v)]) for v in op.operands)
    if (value.dtype != storage_dtype(_elem(x.type)) or factor.shape or zero_point.shape
            or factor.dtype != np.float32 or zero_point.dtype != storage_dtype(_elem(zp.type))):
        raise ReferenceError("per-tensor dequantize operands disagree with their declared types")
    centered = _codes(op, value).astype(np.float32) - zero_point.astype(np.float32)
    return _contiguous(centered * factor)


def _dequantize_per_channel(op, env) -> np.ndarray:
    """TorchAO applies integer subtraction before multiplying by the channel scale."""
    value, scales, zero_points = (env[id(operand)] for operand in op.operands)
    axis = op.properties.get("axis", op.attributes.get("axis")).value.data
    extent = value.shape[axis]
    if (scales.shape != (extent,) or zero_points.shape != (extent,) or scales.dtype != np.float32
            or value.dtype not in (np.int8, np.int32) or zero_points.dtype not in (np.int32, np.int64)):
        raise ReferenceError("unsupported per-channel dequantization signature")
    shape = [extent if dim == axis % value.ndim else 1 for dim in range(value.ndim)]
    centered = _codes(op, value).astype(zero_points.dtype) - zero_points.reshape(shape)
    return _contiguous(centered.astype(np.float32) * scales.reshape(shape))


def quantize_per_tensor(op, env) -> np.ndarray:
    """TorchAO ``quantize_per_tensor``: ``clamp(round_half_even(x * f32(1 / scale)) + zp)``.

    The reciprocal is formed in f32 first (TorchAO's order); a NaN becomes 0, as
    PyTorch's integer cast does.
    """
    value, scale, zero_point = (env[id(o)] for o in op.operands)
    low = int(op.properties.get("quant_min", op.attributes.get("quant_min")).value.data)
    high = int(op.properties.get("quant_max", op.attributes.get("quant_max")).value.data)
    element = _elem(op.results[0].type)
    with np.errstate(all="ignore"):
        inverse = np.float32(1.0) / np.asarray(scale, np.float32)
        scaled = np.asarray(value, np.float32) * inverse
        shifted = np.rint(scaled) + np.float32(np.asarray(zero_point).astype(np.float64))
        clamped = np.clip(shifted, np.float32(low), np.float32(high))
    clamped = np.where(np.isnan(clamped), np.float32(0), clamped)
    return _contiguous(clamped.astype(np.int64).astype(storage_dtype(element)))


# ------------------------------------------------------------------------------------ programs


def _signless(value, typ):
    """uint8 data as the ``i8`` words that hold it."""
    return value.view(np.int8) if getattr(value, "dtype", None) == np.uint8 and _elem(typ) == "i8" else value


def last_uses(block) -> dict[int, int]:
    """``{id(value): index of the last top-level op that reads it}``."""
    last: dict[int, int] = {}
    for index, op in enumerate(block.ops):
        for inner in op.walk():
            for operand in inner.operands:
                last[id(operand)] = index
    return last


def evaluate(module, arguments: Sequence[np.ndarray], *,
             observe: Callable[[Any, int, list[Any]], None] | None = None,
             substitute: Callable[[Any, int, list[Any], Mapping[int, Any]], list[Any] | None] | None = None,
             evaluate_bound: Callable[[Any, Mapping[int, Any]], list[Any] | None] | None = None,
             observe_placed: Callable[[Any], None] | None = None, tile_runs: Counter | None = None,
             share_runs: bool = False) -> list[np.ndarray]:
    """Every result of the module's single function with a body, on ``arguments``.

    ``observe(op, index, results)`` is called after each top-level op.
    ``substitute(op, index, results, env)`` may return replacement results for an op,
    which later ops then read (``env`` maps ``id(value)`` to the values computed so far).
    A value is released after its last reader, so intermediates do not accumulate.
    ``evaluate_bound`` can supply the semantics of a top-level operation bound to
    an explicit numerical contract. Returning ``None`` uses the standard interpreter.
    ``observe_placed`` receives each reached placed call in execution order.
    ``tile_runs`` counts the placed calls that shared a run of their body and those that ran alone.
    ``share_runs`` lets calls that are ready share runs. Set it only when ``evaluate_bound``
    answers no placed call and no operation in the body of one, because a shared run does not ask it.
    """
    from merlin.common.placed_ir import PLACEMENT

    functions = [op for op in module.ops if op.name == "func.func" and op.body.blocks]
    entries = [op for op in functions if PLACEMENT not in op.attributes]
    if len(entries) != 1:
        raise ReferenceError(f"expected one entry function with a body, found {len(entries)}")
    placed = {op.sym_name.data: op for op in functions if PLACEMENT in op.attributes}
    return _evaluate_block(entries[0].body.block, arguments, observe, substitute, evaluate_bound, placed,
                           observe_placed, Counter() if tile_runs is None else tile_runs, share_runs)


def _evaluate_block(block, arguments, observe, substitute, evaluate_bound, placed, observe_placed=None, tile_runs=None,
                    share_runs=False):
    if len(arguments) != len(block.args):
        raise ReferenceError(f"the function takes {len(block.args)} arguments, {len(arguments)} were given")
    env: dict[int, Any] = {id(arg): _signless(value, arg.type) for arg, value in zip(block.args, arguments, strict=True)}
    released: dict[int, list[int]] = {}
    for key, index in last_uses(block).items():
        released.setdefault(index, []).append(key)
    stored, shared = _tile_runs(block, placed if share_runs and substitute is None else {}, env)

    def run(op, local):
        target = placed.get(op.callee.root_reference.data) if op.name == "func.call" else None
        if target is not None and observe_placed is not None:
            observe_placed(op)
        values = evaluate_bound(op, local) if evaluate_bound is not None else None
        if values is None and target is not None:
            args = [local[id(value)] for value in op.operands]
            early = shared(op) if local is env else None
            bound = evaluate_bound if early is None else lambda op, _: early if op.name == "linalg.generic" else None
            tile_runs["alone" if early is None else "shared"] += 1
            values = _evaluate_block(target.body.block, args, observe, None, bound, {})
        if values is None:
            values = evaluate_op(op, local, evaluate_branch=run if placed else None)
        return values

    for index, op in enumerate(block.ops):
        if op.name == "func.return":
            return [np.asarray(env[id(o)]) for o in op.operands]
        try:
            values = run(op, env)
        except ReferenceError as error:
            region = op.attributes.get("prov.region_id")
            raise ReferenceError(f"op {index} ({op.name}, {getattr(region, 'data', None)}): {error}") from error
        if substitute is not None:
            replaced = substitute(op, index, values, env)
            values = values if replaced is None else replaced
        for result, value in zip(op.results, values, strict=True):
            env[id(result)] = value
            stored(id(result))
        if observe is not None:
            observe(op, index, values)
        for key in released.get(index, ()):
            env.pop(key, None)
    raise ReferenceError("the function has no func.return")


def parse(text: str, *, dialects: tuple[Dialect, ...] = ()) -> ModuleOp:
    """Parse with the evaluator's upstream context under the common xDSL lock."""
    from xdsl.context import Context
    from xdsl.dialects.arith import Arith
    from xdsl.dialects.builtin import Builtin
    from xdsl.dialects.cf import Cf
    from xdsl.dialects.func import Func
    from xdsl.dialects.linalg import Linalg
    from xdsl.dialects.math import Math
    from xdsl.dialects.scf import Scf
    from xdsl.dialects.tensor import Tensor

    from merlin.common.xdsl_parse import DenseFloatParser

    context = Context(allow_unregistered=True)
    for dialect in (Builtin, Func, Arith, Math, Linalg, Tensor, Scf, Cf, *dialects):
        context.load_dialect(dialect)
    return DenseFloatParser(context, text).parse_module()


def without_products(module, arguments):
    """Re-evaluate with each recognized contraction contributing zero to its initializer.

    This intervention preserves biases, skips, other consumers of the same operands,
    and the entire downstream numerical program. Unknown operations keep their normal
    semantics. A program with no observable recognized product gives no evidence.
    """
    from merlin.verification.interface import evaluate_dispatch

    def intervene(op, env):
        if op.name == "linalg.matmul":
            return [env[id(op.operands[2])]]
        if (op.name == "linalg.generic" and len(op.outputs) == 1
                and any(str(i.data) == "reduction" for i in op.iterator_types.data)
                and _contraction(op.body.blocks[0]) is not None):
            return [env[id(op.outputs[0])]]
        if op.name == "builtin.unregistered" and op.op_name.data == "merlin_iface.dispatch":
            return evaluate_dispatch(op, env, suppress_products=True)
        return None

    return evaluate(module, arguments, evaluate_bound=intervene)


__all__ = ["QUANTIZE", "ReferenceError", "evaluate", "evaluate_op", "parse", "quantize_per_tensor", "storage_dtype", "without_products"]
