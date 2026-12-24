"""The meaning in NumPy of each computation in :mod:`merlin.contracts.isa.computations`.

``REFERENCES[name]`` takes the operands, then the attributes by name. ``quantize`` and ``dequantize`` have no entry: their
values depend on the data formats, which a design describes in ``nums.py``.
"""

from __future__ import annotations

from functools import partial, wraps
from math import copysign, erf, erfc, floor, inf, lgamma, nan, sqrt
from statistics import NormalDist
from string import ascii_lowercase

import numpy as np

# region 1. Elementwise


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softplus(x):
    return np.logaddexp(x, 0)


def divide(a, b):
    """Integers round towards zero, as arith.divsi does."""
    return np.trunc(a / b).astype(np.result_type(a, b)) if np.result_type(a, b).kind in "iu" else a / b


def _bits(x):
    """The same bits as an unsigned integer."""
    x = np.asarray(x)
    return x.view(f"u{x.itemsize}")


def shift_right_logical(a, b):
    a, b = np.broadcast_arrays(a, np.asarray(b, np.asarray(a).dtype))
    return (_bits(a) >> _bits(b)).view(a.dtype)


def _length(x):
    """The position of the highest bit that is set, counted from 1."""
    return BIT_LENGTH(_bits(x))


def _erfinv(x):
    if abs(x) >= 1 or x != x:
        return copysign(inf, x) if abs(x) == 1 else nan
    return NormalDist().inv_cdf((1 + x) / 2) / sqrt(2)


def _lgamma(x):
    return inf if abs(x) == inf or x <= 0 and x == floor(x) else lgamma(x)


BIT_LENGTH = np.vectorize(int.bit_length, otypes=[int])
ERF, ERFC, ERFINV, LGAMMA = (np.vectorize(function, otypes=[float]) for function in (erf, erfc, _erfinv, _lgamma))

ELEMENTWISE = dict(
    negf=np.negative, abs=np.abs, sign=np.sign, square=np.square, relu=lambda x: np.maximum(x, 0),
    relu6=lambda x: np.clip(x, 0, 6), reciprocal=lambda x: 1 / x, sqrt=np.sqrt, rsqrt=lambda x: 1 / np.sqrt(x), cbrt=np.cbrt,
    exp=np.exp, exp2=np.exp2, expm1=np.expm1, log=np.log, log2=np.log2, log10=np.log10, log1p=np.log1p, sin=np.sin,
    cos=np.cos, tan=np.tan, asin=np.arcsin, acos=np.arccos, atan=np.arctan, sinh=np.sinh, cosh=np.cosh, tanh=np.tanh,
    asinh=np.arcsinh, acosh=np.arccosh, atanh=np.arctanh, erf=ERF, erfc=ERFC, erfinv=ERFINV, lgamma=LGAMMA,
    floor=np.floor, ceil=np.ceil,
    trunc=np.trunc, round=lambda x: np.trunc(x + np.copysign(0.5, x)), roundeven=np.rint, isnan=np.isnan,
    isinf=np.isinf, isfinite=np.isfinite, sigmoid=sigmoid, log_sigmoid=lambda x: -softplus(-x), softplus=softplus,
    softsign=lambda x: x / (1 + np.abs(x)), silu=lambda x: x * sigmoid(x), mish=lambda x: x * np.tanh(softplus(x)),
    gelu=lambda x: x * (1 + ERF(x / np.sqrt(2))) / 2,
    gelu_tanh=lambda x: x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))) / 2,
    hard_sigmoid=lambda x: np.clip(x / 6 + 0.5, 0, 1), hard_swish=lambda x: x * np.clip(x / 6 + 0.5, 0, 1),
    selu=lambda x: 1.0507009873554805 * np.where(x > 0, x, 1.6732632423543772 * np.expm1(x)),
    leaky_relu=lambda x, slope: np.where(x > 0, x, slope * x),
    elu=lambda x, slope: np.where(x > 0, x, slope * np.expm1(x)),
    add=np.add, sub=np.subtract, mul=np.multiply, div=divide, max=np.maximum, min=np.minimum, remainder=np.remainder,
    remf=np.fmod, squared_difference=lambda a, b: np.square(a - b), equal=np.equal, not_equal=np.not_equal,
    less=np.less, less_equal=np.less_equal, greater=np.greater, greater_equal=np.greater_equal, powf=np.power,
    maxnum=np.fmax, minnum=np.fmin, floordiv=np.floor_divide, atan2=np.arctan2, copysign=np.copysign, hypot=np.hypot,
    logaddexp=np.logaddexp, prelu=lambda x, slope: np.where(x > 0, x, slope * x), shli=np.left_shift,
    shrsi=np.right_shift, shrui=shift_right_logical, ceildiv=lambda a, b: -(-a // b),
    ctpop=lambda x: np.bitwise_count(_bits(x)).astype(x.dtype), ctlz=lambda x: (8 * x.itemsize - _length(x)).astype(x.dtype),
    cttz=lambda x: np.where(x, _length(x & -x) - 1, 8 * x.itemsize).astype(x.dtype),
    andi=np.bitwise_and, ori=np.bitwise_or, xori=np.bitwise_xor, bitwise_not=np.bitwise_not,
    logical_and=np.logical_and, logical_or=np.logical_or, logical_xor=np.logical_xor, logical_not=np.logical_not,
    fma=lambda a, b, c: a * b + c, clamp=lambda x, low, high: np.minimum(np.maximum(x, low), high),
    lerp=lambda a, b, t: a + t * (b - a), select=np.where)

# endregion

# region 2. Reductions


def _reduction(function, x, axes=None):
    return function(x, axis=axes and tuple(axes))


REDUCTIONS = {f"reduce_{name}": partial(_reduction, function) for name, function in dict(
    sum=np.sum, max=np.max, min=np.min, prod=np.prod, mean=np.mean, variance=np.var, std=np.std,
    l1=lambda x, axis: np.sum(np.abs(x), axis=axis), l2=lambda x, axis: np.sqrt(np.sum(x * x, axis=axis)),
    logsumexp=np.logaddexp.reduce, **{"and": np.all, "or": np.any}).items()}
REDUCTIONS |= dict(argmax=np.argmax, argmin=np.argmin, cumulative_sum=np.cumsum, cumulative_prod=np.cumprod,
                   cumulative_max=np.maximum.accumulate, cumulative_min=np.minimum.accumulate)

# endregion

# region 3. Contractions, convolutions and pooling


def _contraction(equation, a, b, start=0):
    return np.einsum(equation, a, b) + start


CONTRACTIONS = {name: partial(_contraction, equation) for name, equation in dict(
    matmul="mk,kn->mn", batch_matmul="bmk,bkn->bmn", matvec="mk,k->m", vecmat="k,kn->n", dot="k,k->",
    outer="m,n->mn").items()}


def _windows(x, window, strides, dilations):
    """Split each spatial axis of n, spatial axes, c into the position of a window and the place inside it."""
    ones = [1] * len(window)
    for axis, (size, stride, dilation) in enumerate(zip(window, strides or ones, dilations or ones)):
        inside, last = np.arange(size) * dilation, x.shape[1 + 2 * axis] - (size - 1) * dilation
        x = np.take(x, np.arange(0, last, stride)[:, None] + inside, axis=1 + 2 * axis)
    return x


def convolution(x, weight, bias=0, *, strides=None, dilations=None, depthwise=False):
    spatial = x.ndim - 2
    parts = _windows(x, weight.shape[:spatial], strides, dilations)
    at, inside = ascii_lowercase[:spatial], ascii_lowercase[spatial:2 * spatial]
    both, out = "".join(a + i for a, i in zip(at, inside)), "y" if depthwise else "z"
    return np.einsum(f"x{both}y,{inside}y{'' if depthwise else 'z'}->x{at}{out}", parts, weight) + bias


def transposed_convolution(x, weight, bias=0, *, strides=None, dilations=None):
    spatial = x.ndim - 2
    strides, dilations = strides or [1] * spatial, dilations or [1] * spatial
    sizes = [(n - 1) * s + (k - 1) * d + 1 for n, k, s, d in zip(x.shape[1:], weight.shape, strides, dilations)]
    y = np.zeros((x.shape[0], *sizes, weight.shape[-1]), x.dtype)
    for at in np.ndindex(x.shape[1:-1]):
        for inside in np.ndindex(weight.shape[:spatial]):
            place = tuple(a * s + i * d for a, s, i, d in zip(at, strides, inside, dilations))
            y[(slice(None), *place)] += x[(slice(None), *at)] @ weight[inside]
    return y + bias


def pooling(combine, x, window, strides=None, dilations=None):
    parts = _windows(x, window, strides, dilations)
    return combine(parts, axis=tuple(range(2, parts.ndim - 1, 2)))


WINDOWS = {f"pooling_{axes}_{name}": partial(pooling, combine) for axes in ("nwc", "nhwc", "ndhwc")
           for name, combine in dict(max=np.max, min=np.min, sum=np.sum, mean=np.mean).items()}
for _axes in ("1d_nwc_w", "2d_nhwc_hw", "3d_ndhwc_dhw"):
    WINDOWS |= {f"conv_{_axes}cf": convolution, f"depthwise_conv_{_axes}c": partial(convolution, depthwise=True),
                f"transposed_conv_{_axes}cf": transposed_convolution}

# endregion

# region 4. Normalisation and attention


def softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    return x - np.logaddexp.reduce(x, axis=axis, keepdims=True)


def _normalize(x, mean, variance, epsilon, scale=1, bias=0):
    return (x - mean) / np.sqrt(variance + epsilon) * scale + bias


def layer_norm(x, scale=1, bias=0, *, epsilon):
    return _normalize(x, x.mean(-1, keepdims=True), x.var(-1, keepdims=True), epsilon, scale, bias)


def rms_norm(x, scale=1, *, epsilon):
    return _normalize(x, 0, np.mean(x * x, -1, keepdims=True), epsilon, scale)


def batch_norm(x, mean, variance, scale=1, bias=0, *, epsilon):
    return _normalize(x, mean, variance, epsilon, scale, bias)


def group_norm(x, scale=1, bias=0, *, groups, epsilon):
    parts = x.reshape(*x.shape[:-1], groups, -1)
    axes = (*range(1, x.ndim - 1), -1)
    parts = _normalize(parts, parts.mean(axes, keepdims=True), parts.var(axes, keepdims=True), epsilon)
    return parts.reshape(x.shape) * scale + bias


def attention(q, k, v):
    return softmax(q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])) @ v


NORMALIZATIONS = dict(softmax=softmax, log_softmax=log_softmax, layer_norm=layer_norm,
                      rms_norm=rms_norm, batch_norm=batch_norm, group_norm=group_norm, attention=attention)

# endregion

# region 5. Movement and conversion


def _part(axis, *bounds):
    return (slice(None),) * axis + (slice(*bounds),)


def _insert_slice(x, part, axis, start, stop):
    y = x.copy()
    y[_part(axis, start, stop)] = part
    return y


def _pad(mode, x, amounts, **value):
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [amounts], mode, **{f"{mode}_values": v for v in value.values()})


def _scatter(x, index, update, axis):
    y = x.copy()
    np.put_along_axis(y, index, update, axis)
    return y


def _scatter_into(combine, x, index, update, axis):
    y, at = x.copy(), list(np.indices(index.shape))
    at[axis] = index
    combine.at(y, tuple(at), update)
    return y


def _put(x, where, update):
    y = x.copy()
    y[where] = update.flat[:np.count_nonzero(where)] if where.dtype == bool else update
    return y


def _index_add(x, index, update):
    y = x.copy()
    np.add.at(y, index, update)
    return y


def _resize(x, factors, linear):
    for axis, factor in enumerate(factors, 1):
        size = x.shape[axis]
        at = np.clip((np.arange(int(size * factor)) + 0.5) / factor - (0.5 if linear else 0), 0, size - 1)
        low = np.floor(at).astype(int)
        part = ((at - low) if linear else 0 * at).reshape([-1 if d == axis else 1 for d in range(x.ndim)])
        x = np.take(x, low, axis) * (1 - part) + np.take(x, np.minimum(low + 1, size - 1), axis) * part
    return x


MOVEMENT = dict(
    copy=np.array, transpose=np.transpose, broadcast=lambda x, shape: np.broadcast_to(x, shape),
    fill=lambda value, shape: np.full(shape, value), reshape=lambda x, shape: np.reshape(x, shape),
    expand_dims=np.expand_dims, concat=lambda a, b, axis: np.concatenate([a, b], axis),
    slice=lambda x, axis, start=None, stop=None, step=None: x[_part(axis, start, stop, step)],
    insert_slice=_insert_slice, extract=lambda x, axis, index: np.take(x, index, axis), diagonal=np.diagonal,
    pad=partial(_pad, "constant"), pad_reflect=partial(_pad, "reflect"), pad_edge=partial(_pad, "edge"),
    reverse=np.flip, roll=np.roll, tile=np.tile, repeat=np.repeat, take=np.take,
    embedding=lambda table, index: np.take(table, index, 0), gather=np.take_along_axis, scatter=_scatter,
    scatter_add=partial(_scatter_into, np.add), scatter_prod=partial(_scatter_into, np.multiply),
    scatter_max=partial(_scatter_into, np.maximum), scatter_min=partial(_scatter_into, np.minimum), index_copy=_put,
    index_add=_index_add, masked_select=lambda x, mask: x[mask], masked_scatter=_put,
    tril=np.tril, triu=np.triu, sort=np.sort, argsort=np.argsort,
    top_k=lambda x, k, axis: np.take(-np.sort(-x, axis), np.arange(k), axis),
    iota=lambda start, stop, step: np.arange(start, stop, step), resize_nearest_2d=partial(_resize, linear=False),
    resize_bilinear_2d=partial(_resize, linear=True), cast=lambda x, dtype: x.astype(dtype),
    bitcast=lambda x, dtype: x.view(dtype))

# endregion


def _quiet(function):
    """Without NumPy's warnings: a logarithm of a negative number is NaN, and that is its meaning."""
    @wraps(function, assigned=())
    def run(*operands, **attributes):
        with np.errstate(all="ignore"):
            return function(*operands, **attributes)
    return run


REFERENCES = {name: _quiet(function) for group in (
    ELEMENTWISE, REDUCTIONS, CONTRACTIONS, WINDOWS, NORMALIZATIONS, MOVEMENT) for name, function in group.items()}
