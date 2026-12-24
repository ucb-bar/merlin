"""Arithmetic on f32 storage with several live operands, as the declared quantized model.

software-spec `quantized_native_fallback`: every operand is quantized over the declared observer domain, the operation
is exact rational arithmetic on the codes, and its result is quantized to a byte once and dequantized once. With the
scale 1/64 of `scalarfn.declared_quantization` for every tensor and codes q, r in [-128, 127]:

    result = r / 64,   r = clamp(RNE(64 y), -128, 127),   64 y = sum(a_m S_m) + C

for a body that is a polynomial of degree at most two: S_m is q, the product q q', or their sum over the reduced loops,
an exact i32. The single rounding is the accumulator readout r = sat8(RNE(f32(T) * s)) of an i32 T. Two constructions:

  line    T = w sum(n_m S_m) + o with coprime integers n_m. Readout and target are both nondecreasing in the integer
          sum, so equality at the 255 inputs where the target steps, and just below them, proves it for every integer.
          With rounded weights the same is proved in the widest term, for each value of the others.
  exact   for finer coefficients: a first readout finds the lower of two candidate codes, and the exact remainder, which
          fits i32 at 2^-31, is compared with the half between them. Proved by algebra when the coefficients are
          multiples of 2^-31, otherwise at the steps for each value of all terms but the widest.

What neither proves is declined.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from fractions import Fraction
from math import gcd, lcm, prod
from types import SimpleNamespace

import numpy as np

from . import lower_linalg as L
from . import scalarfn as sf
from .ctx import Tensor
from .isa import MAX_LOAD_BYTES, f32_bits
from .prims import SIZE, View

I32 = 2 ** 31 - 1
CODES = (-128, 127)
PRODUCTS = (-128 * 127, 128 * 128)
WEIGHTS = tuple(1 << i for i in range(20)) + tuple(range(3, 64, 2))     # tried for a single readout
GRID = 1024                                                            # combinations of the smaller terms in a proof


# ---- scalar bodies ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Bits:
    """The storage word of a value."""
    of: dict


def _add(a, b, k=1):
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, 0) + k * c
    return {m: c for m, c in out.items() if c}


def _mul(a, b):
    out = {}
    for m, c in a.items():
        for n, d in b.items():
            out = _add(out, {tuple(sorted(m + n)): c * d})
    return out


def _literal(v):
    """The polynomial of an f32 literal, or None when it is not finite."""
    with np.errstate(over="ignore"):
        x = float(np.float32(v))
    return ({(): Fraction(x)} if x else {}) if np.isfinite(x) else None


def _compare(pred, a, b):
    """cmpf on finite values: True, False, or None when it depends on them."""
    if pred in (0, 7, 14, 15):
        return pred in (7, 15)
    return pred % 7 in (1, 3, 5) if a == b else None


def _polynomial(block, args, captured):
    """The yielded value over the rationals as {sorted argument indices: coefficient}, or None.

    The model computes on finite codes: a NaN test is false, so the branch that repairs NaN payloads is not taken.
    """
    env = dict(zip(block.args, args))

    def value(v):
        return env[v] if v in env else captured(v)

    for op in block.ops:
        o = [value(v) for v in op.operands]
        n = op.name
        if n == "linalg.yield":
            return o[0] if len(o) == 1 and isinstance(o[0], dict) else None
        ty = str(op.results[0].type)
        get = lambda key: getattr(getattr(op.properties.get(key, op.attributes.get(key)), "value", None), "data", None)
        real = [x for x in o if isinstance(x, dict)]
        r = None
        if n == "arith.constant":
            v = get("value")
            r = None if v is None else _literal(v) if ty == "f32" else ({(): Fraction(v)} if v else {}) if ty == "f64" and np.isfinite(v) \
                else int(v) if ty[0] == "i" else None
        elif n == "arith.sitofp" and isinstance(o[0], int) and ty == "f32":
            r = _literal(o[0])
        elif n == "arith.cmpf" and len(real) == 2:
            r = _compare(get("predicate"), *real)
        elif n == "arith.select":
            r = o[1] if o[0] is True or o[1] == o[2] else o[2] if o[0] is False else None
        elif n == "arith.bitcast" and real and ty == "i32":
            r = _Bits(real[0])
        elif n == "arith.bitcast" and isinstance(o[0], _Bits) and ty == "f32":
            r = o[0].of
        elif n in ("arith.extf", "arith.truncf") and real:
            r = real[0]
        elif n == "arith.negf" and real:
            r = _add({}, real[0], -1)
        elif n in ("arith.addf", "arith.subf") and len(real) == 2:
            r = _add(*real, -1 if n == "arith.subf" else 1)
        elif n == "arith.mulf" and len(real) == 2:
            r = _mul(*real)
        elif n == "math.fma" and len(real) == 3:
            r = _add(_mul(real[0], real[1]), real[2])
        elif n == "arith.divf" and len(real) == 2 and set(real[1]) == {()}:
            r = _mul(real[0], {(): 1 / real[1][()]})
        env[op.results[0]] = r
    return None


# ---- readouts -----------------------------------------------------------------------------------------------------
def _sat8(acc, scale):
    """The device readout of i32 values."""
    with np.errstate(over="ignore"):
        return np.clip(np.rint(np.asarray(acc, np.int64).astype(np.float32) * np.float32(scale)), -128, 127).astype(np.int64)


def _wrap(v):
    return (int(v) + 2 ** 31) % 2 ** 32 - 2 ** 31


def _code(v: Fraction):
    return max(-128, min(127, sf.rne(v)))


@dataclass(frozen=True)
class Line:
    """r = sat8(RNE(f32(sum(weights . S) + offset) * scale))."""
    weights: tuple
    offset: int
    scale: float


@dataclass(frozen=True)
class Exact:
    """One exact comparison with the half between two codes; y = sum(a . S) + C.

    c = the `coarse` readout of y - 1/4, so that r is c or c + 1;  u = 2^31 (y - c - 1/2) in i32;  t = sat8(128 u)
    is -128, 0 or 127 with the sign of u;  r = sat8(RNE((256 c + t + 128 - 2 g) / 256)): c, the even one, or c + 1.
    u wraps only where c is saturated: r = 127 at c = 127 for every t, and `guard`, the relu readout
    g = sat8(256 (-128 - y)), keeps r = -128 below the range.
    """
    coarse: Line
    fine: tuple
    fine_offset: int
    guard: object


def _steps(unit, C, lo, hi):
    """[least integer N in lo..hi + 1 with clamp(RNE(unit N + C)) >= r for r = -127..127], unit > 0."""
    out = []
    for r in range(-127, 128):
        t = (r - Fraction(1, 2) - C) / unit      # the tie itself rounds to the even neighbour
        first = -(-t.numerator // t.denominator) if r % 2 == 0 else t.numerator // t.denominator + 1
        out.append(max(lo, min(hi + 1, first)))
    return out


def solve_line(coefs, bounds, C):
    """A proved Line for clamp(RNE(sum(coefs . S) + C)) with S_m any integer in bounds[m], or None."""
    den = lcm(*(a.denominator for a in coefs))
    n = [int(a * den) for a in coefs]
    g = gcd(*n)
    n = [x // g for x in n]
    unit = Fraction(g, den)                      # target(N) = clamp(RNE(unit N + C)), unit > 0
    lo = sum(min(x * a, x * b) for x, (a, b) in zip(n, bounds))
    hi = sum(max(x * a, x * b) for x, (a, b) in zip(n, bounds))
    inside = list(zip(_steps(unit, C, lo, hi), range(-127, 128)))
    reach = [(t, r) for t, r in inside if t <= hi]       # readout(t) >= r
    below = [(t - 1, r) for t, r in inside if t > lo]    # readout(t - 1) < r
    at = np.array([t for t, _ in reach] + [t for t, _ in below], np.object_)
    want = np.array([r for _, r in reach + below])
    up = np.arange(len(want)) < len(reach)
    for w in WEIGHTS:
        if w * max(-lo, hi, 1) > I32:
            continue
        centre = max(-I32, min(I32, sf.rne(C * w / unit)))
        with np.errstate(over="ignore"):
            near = np.float32(min(max(float(unit / w), 2.0 ** -60), 1024.0))
        scales = [near]
        for d in (np.float32(np.inf), np.float32(0)):
            x = near
            for _ in range(3):
                x = np.nextafter(x, d)
                scales.append(x)
        for d, s in itertools.product((0, 1, -1, 2, -2) if C else (0,), scales):
            o = centre + d
            if w * lo + o < -I32 or w * hi + o > I32:
                continue
            got = _sat8((at * w + o).astype(np.int64), s)
            if ((got >= want) == up).all():
                return Line(tuple(w * x for x in n), o, float(s))
    return None


class _Cases:
    """The target clamp(RNE(sum(coefs . S) + C)) as steps in the widest term N, for each choice of the other terms.

    A readout that is nondecreasing in N equals it everywhere when it does at `ends` and at each step and just below it.
    """

    def __init__(self, coefs, bounds, C):
        self.main = max(range(len(coefs)), key=lambda m: bounds[m][1] - bounds[m][0])
        self.side = [m for m in range(len(coefs)) if m != self.main]
        self.sign = 1 if coefs[self.main] > 0 else -1
        self.lo, self.hi = sorted(self.sign * x for x in bounds[self.main])
        rows = list(itertools.product(*(range(bounds[m][0], bounds[m][1] + 1) for m in self.side)))
        self.at = np.array(rows, np.int64).reshape(len(rows), len(self.side))
        unit = abs(coefs[self.main])
        self.steps = np.array([_steps(unit, C + sum(coefs[m] * x for m, x in zip(self.side, row)), self.lo, self.hi)
                               for row in rows], np.int64)
        self.points = self.around(self.steps)
        self.want = self.target(self.points)

    @staticmethod
    def count(bounds):
        sizes = sorted(b - a + 1 for a, b in bounds)
        return prod(sizes[:-1])

    def around(self, *steps):
        ends = np.tile(np.array([[self.lo, self.hi]], np.int64), (len(self.at), 1))
        return np.concatenate([x for s in steps for x in (s, s - 1)] + [ends], axis=1).clip(self.lo, self.hi)

    def target(self, n):
        row = np.arange(len(self.at), dtype=np.int64)[:, None]
        shift = row * (self.hi - self.lo + 2) - self.lo
        return np.searchsorted((self.steps + shift).reshape(-1), (n + shift).reshape(-1), side="right").reshape(n.shape) - 255 * row - 128

    def word(self, weights, o, n):
        """sum(weights . S) + o at the points n, exactly."""
        return n * (weights[self.main] * self.sign) + (self.at @ np.array([weights[m] for m in self.side], np.int64) + o)[:, None]


def _multipliers(coefs, bounds, C, top):
    """Integer images of y = sum(coefs . S) + C under multipliers that fit i32: [(error bound, weights, offset, scale)]
    with y = scale (sum(weights . S) + offset) up to the error, best first."""
    most = I32 / 2 / float(top)
    main = max(range(len(coefs)), key=lambda m: bounds[m][1] - bounds[m][0])
    lam = np.concatenate([2.0 ** np.arange(-8, 31), np.arange(1, 4097) / abs(float(coefs[main]))])
    lam = lam[lam <= most]
    if not len(lam):
        return []
    size = [float(max(map(abs, b))) for b in bounds]
    err = sum(np.abs(np.rint(lam * float(a)) - lam * float(a)) * z for a, z in zip(coefs, size))
    err = (err + np.abs(np.rint(lam * float(C)) - lam * float(C))) / lam
    out = []
    for i in np.argsort(err, kind="stable")[:12]:
        scale = float(np.float32(1 / lam[i]))
        w, o, s = tuple(int(np.rint(lam[i] * float(a))) for a in coefs), int(np.rint(lam[i] * float(C))), Fraction(scale)
        off = sum(abs(x * s - a) * max(map(abs, b)) for x, a, b in zip(w, coefs, bounds)) + abs(o * s - C) + top / 2 ** 23
        out.append((off, w, o, scale))
    return sorted(out, key=lambda x: x[0])


def solve_near(coefs, bounds, C):
    """A proved Line with rounded weights for clamp(RNE(sum(coefs . S) + C)), or None."""
    if _Cases.count(bounds) > GRID:
        return None
    low, high = _range(coefs, bounds, C)
    top, cases = max(abs(low), abs(high)) + 1, _Cases(coefs, bounds, C)
    k = next((k for k in range(30, -1, -1) if top * 2 ** k <= I32 // 2), 0)
    tries = [(w, o, x) for _, w, o, s in _multipliers(coefs, bounds, C, top)
             for x in (s, float(np.nextafter(np.float32(s), np.float32(1e9))), float(np.nextafter(np.float32(s), np.float32(0))))]
    for j in range(k, max(k - 4, -1), -1):
        exact = [a * 2 ** j for a in (*coefs, C)]
        near = [(x, x + (1 if e > x else -1)) if x != e else (x,) for x, e in ((sf.rne(e), e) for e in exact)]
        tries += [(w[:-1], w[-1], 2.0 ** -j) for w in itertools.product(*near)]
    for w, o, scale in tries:
        a, b = _range(w, bounds, o)
        if w[cases.main] * cases.sign > 0 and -I32 <= a and b <= I32 \
                and (_sat8(cases.word(w, o, cases.points), scale) == cases.want).all():
            return Line(w, o, scale)
    return None


def _range(coefs, bounds, C):
    return [sum(f(x * a, x * b) for x, (a, b) in zip(coefs, bounds)) + C for f in (min, max)]


def solve_exact(coefs, bounds, C):
    """A proved Exact for clamp(RNE(sum(coefs . S) + C)) with S_m any integer in bounds[m], or None."""
    low, high = _range(coefs, bounds, C)
    images = _multipliers(coefs, bounds, C - Fraction(1, 4), max(abs(low), abs(high)) + 130)
    if not images:
        return None
    off, w, o, scale = images[0]
    coarse, guard = Line(w, o, scale), None
    if low < -128 - Fraction(1, 4):                        # 256 (-128 - y), where o stands for C - 1/4
        guard = Line(tuple(-x for x in w), sf.rne((-128 - C) / Fraction(scale)), scale * 256)
        off += Fraction(scale)
    unit = [a * 2 ** 31 for a in (*coefs, C - Fraction(1, 2))]
    if off < Fraction(1, 8) and all(x.denominator == 1 for x in unit):
        # y - c is in (-3/8, 7/8), so u is exact and does not wrap unless c is saturated; g >= 64 below -128.5 and
        # g = 0 above -127.5
        return Exact(coarse, tuple(_wrap(x) for x in unit[:-1]), _wrap(unit[-1]), guard)
    # u has rounded weights. Where c is constant and u does not wrap, t and -g are nondecreasing in N, hence so is r;
    # it is compared with the target at both ends of every interval on which c and the target are constant.
    if _Cases.count(bounds) > GRID:
        return None
    cases = _Cases(coefs, bounds, C)
    lo, hi, main = cases.lo, cases.hi, cases.main
    if w[main] * cases.sign <= 0:
        return None
    a, b = np.full(cases.steps.shape, lo, np.int64), np.full(cases.steps.shape, hi + 1, np.int64)
    level = np.arange(-127, 128)
    while (a < b).any():                                   # the steps of c
        mid = (a + b) >> 1
        reached = _sat8(cases.word(w, o, np.minimum(mid, hi)), scale) >= level
        a, b = np.where((a >= b) | reached, a, mid + 1), np.where((a < b) & reached, mid, b)
    n = cases.around(cases.steps, a)
    want, c = cases.target(n), _sat8(cases.word(w, o, n), scale)
    if ((want != c) & (want != c + 1)).any():
        return None
    near = [(x, x + (1 if e > x else -1)) if x != e else (x,) for x, e in ((sf.rne(e), e) for e in unit)]
    for fine in itertools.product(*near):
        step = fine[main] * cases.sign
        if step <= 0 or sum(abs(x) * max(map(abs, b)) for x, b in zip(fine, bounds)) + abs(fine[-1]) > 2 ** 61:
            continue
        u = cases.word(fine[:-1], fine[-1], n) - (c << 31)
        wraps = np.abs(u) > I32
        if (wraps & (c < 127) & ((c > -128) | (u > 0))).any():
            continue
        if (wraps & (c == -128)).any():                    # u >= -2^31 from `first` on; below it g must hold r at -128
            first = -((cases.word(fine[:-1], fine[-1], np.zeros((len(cases.at), 1), np.int64)) + (128 << 31) + I32) // step)
            held = guard and _sat8(cases.word(guard.weights, guard.offset, np.clip(first - 1, lo, hi)), guard.scale) >= 64
            if guard is None or not held[first > lo].all():
                continue
        g = np.maximum(_sat8(cases.word(guard.weights, guard.offset, n), guard.scale), 0) if guard else 0
        t = np.where(wraps, np.where(c == 127, -128, 127), np.clip(u, -1, 1) * 128).clip(-128, 127)
        if (_sat8(256 * c + t + 128 - 2 * g, 2.0 ** -8) == want).all():
            return Exact(coarse, tuple(map(_wrap, fine[:-1])), _wrap(fine[-1]), guard)
    return None


def solve(coefs, bounds, C):
    """The cheapest proved form of clamp(RNE(sum(coefs . S) + C)), or None."""
    return solve_line(coefs, bounds, C) or solve_near(coefs, bounds, C) or solve_exact(coefs, bounds, C)


# ---- emission -----------------------------------------------------------------------------------------------------
def _flat(t, cols=MAX_LOAD_BYTES):
    """Dense rows of `cols` elements, then the tail."""
    q, r = divmod(t.size, cols)
    size = SIZE[t.dtype]
    return ([View(t.base, q, cols, cols * size, t.dtype)] if q else []) + \
        ([View(t.base + q * cols * size, 1, r, r * size, t.dtype)] if r else [])


def _read(ctx, shape, terms, scale=1.0, relu=False):
    """sat8(RNE(sum(terms) * scale)) of dense tensors, as a new i8 tensor."""
    out = ctx.temp(shape, "i8")
    for dst, *src in zip(_flat(out), *map(_flat, terms)):
        ctx.p.accumulate(dst, src, act=int(relu), scale_bits=f32_bits(scale))
    return out


def _emit(ctx, form, shape, sums):
    """The result codes from the dense S tensors."""
    from . import words

    def word(weights, o, more=()):
        terms = [(w, t) for w, t in zip(weights, sums) if w] + list(more)
        if len(terms) == 1 and terms[0][0] == 1 and not o:
            return terms[0][1]
        t = ctx.temp(shape, "i32")
        words.linear_combination(ctx, t, terms, o)
        return t
    if isinstance(form, Line):
        return _read(ctx, shape, [word(form.weights, form.offset)], form.scale)
    c = _emit(ctx, form.coarse, shape, sums)
    t = _read(ctx, shape, [word(form.fine, form.fine_offset, [(-2 ** 31, c)])], 128.0)
    last = [(256, c), (1, t)]
    if form.guard:
        last.append((-2, _read(ctx, shape, [word(form.guard.weights, form.guard.offset)], form.guard.scale, relu=True)))
    r = ctx.temp(shape, "i32")
    words.linear_combination(ctx, r, last, 128)
    return _read(ctx, shape, [r], 2.0 ** -8)


@dataclass
class Quantized(L.Deferred):
    """An f32 result r / 64 whose codes r the next operation can take: quantizing r / 64 gives r again."""
    codes: object = None


def _result(low, shape, compute):
    """compute() emits the dense i8 codes; they are computed at most once."""
    from . import quantops
    kept = []

    def codes():
        if not kept:
            kept.append(compute())
        return kept[0]
    scale = sf.declared_quantization()[1]
    return Quantized(shape, "f32", lambda out: quantops.dequantize(low.ctx, out, codes(), scale), codes=codes)


def _quantize(low, v):
    """The codes of an f32 value as a view of its shape; broadcast loops of the value are quantized once."""
    if isinstance(v, Quantized):
        return low.whole(replace(v.codes(), shape=v.shape))
    a = low.access(v)
    keep = [d for d, (n, s) in enumerate(zip(a.shape, a.strides)) if n > 1 and s]
    src = low.dense(L.Access(a.tensor, a.offset, tuple(a.strides[d] for d in keep), tuple(a.shape[d] for d in keep)))
    out = low.ctx.temp(src.shape, "i8")
    net, q = sf.quantizer_net(sf.declared_quantization()[0])
    net.layer([q], dst="y")
    net.emit(low.ctx, out, src)
    strides = [0] * len(a.shape)
    for d, s in zip(keep, L.dense_strides(src.shape)):
        strides[d] = s
    return L.Access(out, 0, tuple(strides), a.shape)


# ---- operations --------------------------------------------------------------------------------------------------
def _named(op):
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def _loops(low, op, operands):
    """(indexing maps, scalar body or None for the operation's own meaning) or None."""
    from . import named
    name = _named(op)
    if not name.startswith("linalg."):
        return None
    name, attrs = name[7:], {**op.properties, **op.attributes}
    rank = len(op.results[0].type.get_shape())
    block = op.regions[0].block if len(op.regions) == 1 and len(op.regions[0].blocks) == 1 else None
    if block is not None and block.last_op is None:
        block = None
    given = attrs.get("indexing_maps") or attrs.get("linalg.memoized_indexing_maps")
    if name == "generic":
        return L._maps(op), block
    if name == "reduce":
        dims = set(op.dimensions.get_values())
        ident = [(0, {d: 1}) for d in range(len(op.operands[0].type.get_shape()))]
        return ([ident, [m for d, m in enumerate(ident) if d not in dims]], block) if len(operands) == 2 else None
    if name in ("add", "sub", "mul"):
        return [[(0, {d: 1}) for d in range(rank)]] * len(operands), block
    spec, pool = named._spec(name)
    if (spec is None and name != "contract") or pool in ("max", "min") or name.startswith("quantized") or name.endswith("_q"):
        return None
    if given is not None and not any(c in (spec or "") for c in named.WINDOW):
        return L._maps(SimpleNamespace(indexing_maps=given, name=name)), block
    if spec is None:
        return None
    strides, dilations = (tuple(int(x) for x in attrs[k].get_values()) if k in attrs else None
                          for k in ("strides", "dilations"))
    return named._maps_of(spec, strides, dilations)[0], block


def _own_body(name):
    """The polynomial of a named operation without a region; its operands are 0, 1 and the initial value 2."""
    one = Fraction(1)
    if name in ("linalg.add", "linalg.sub"):
        return {(0,): one, (1,): one if name == "linalg.add" else -one}
    if name == "linalg.mul":
        return {(0, 1): one}
    return {(0,): one, (2,): one} if "pooling" in name else {(0, 1): one, (2,): one}


def lower(low, op):
    """The declared quantized model of one linalg operation on f32 storage, as a deferred value.

    None when the operation is not a sum of literal multiples of f32 operands, or of products of two of them, over
    any parallel and reduction loops (an elementwise body of one operand belongs to scalarfn). Declines what has no
    proved single rounding.
    """
    if len(op.results) != 1 or not op.operands or not hasattr(op.results[0].type, "get_shape"):
        return None
    shape, dt = L._ttype(op.results[0].type)
    operands = [low.env.get(o) for o in op.operands]
    if dt != "f32" or any(v is None or v.dtype != "f32" for v in operands):
        return None
    loops = _loops(low, op, operands)
    if loops is None or len(loops[0]) != len(operands):
        return None
    maps, block = loops
    rank = 1 + max((d for m in maps for _, t in m for d in t), default=-1)
    if _named(op) == "linalg.generic":
        rank = op.indexing_maps.data[0].data.num_dims
    ext = [None] * rank
    for v, m in zip(operands, maps):
        for size, (c, t) in zip(v.shape, m):
            if c == 0 and list(t.values()) == [1]:
                d, = t
                ext[d] = size if ext[d] is None else min(ext[d], size)
    result = [next(iter(t)) for c, t in maps[-1] if c == 0 and list(t.values()) == [1]]
    if None in ext or len(result) != len(maps[-1]) or len(set(result)) != len(result):
        return None
    reduced, init = [d for d in range(rank) if d not in result], len(operands) - 1

    args = [_literal(v.value) if isinstance(v, L.Splat) and not (reduced and i == init) else {(i,): Fraction(1)}
            for i, v in enumerate(operands)]

    def captured(v):
        x = low.env.get(v)
        return _literal(x.value) if isinstance(x, L.Splat) and x.dtype == "f32" else None
    if block is None:
        poly = {}
        for m, c in _own_body(_named(op)).items():
            term = {(): c}
            for i in m:
                term = None if term is None or args[i] is None else _mul(term, args[i])
            poly = None if poly is None or term is None else _add(poly, term)
    else:
        poly = _polynomial(block, args, captured)
    if poly is None or any(len(m) > 2 for m in poly):
        return None
    K = prod(ext[d] for d in reduced)
    const = poly.pop((), Fraction(0)) * K
    start = []                                    # the live initial value of a reduction joins its sum once
    if reduced:
        if poly.pop((init,), 0) != 1 or any(init in m for m in poly):
            return None
        if isinstance(operands[init], L.Splat):
            first = _literal(operands[init].value)
            if first is None:
                low.fail(op, "a reduction starting from a value that is not finite")
            const += first.get((), 0)
        else:
            start = [((init,), Fraction(1))]
    used = {i for m in poly for i in m} | {i for m, _ in start for i in m}
    if any(isinstance(operands[i], L.Undefined) for i in used):
        low.fail(op, "reads an undefined operand")
    if not reduced and len(used) == 1 and all(len(m) == 1 for m in poly):
        return None
    if prod(shape) == 0:
        return L.Splat(0.0, shape, dt)

    # 64 y = sum(a_m S_m) + C in the codes
    s_in, s_out = sf.declared_quantization()
    terms = [(m, a * s_in ** len(m) / s_out, K) for m, a in sorted(poly.items()) if K]
    terms += [(m, a * s_in / s_out, 1) for m, a in start]
    C = const / s_out
    if not terms:
        return L.Splat(float(_code(C) * s_out), shape, dt)
    coefs = [a for _, a, _ in terms]
    bounds = [tuple(n * b for b in (CODES if len(m) == 1 else PRODUCTS)) for m, _, n in terms]
    form = solve(coefs, bounds, C)
    if form is None:
        low.fail(op, f"no proved single rounding of {' + '.join(f'({a}) S{list(m)}' for m, a, _ in terms)} + {C} "
                     f"with S in {bounds}")

    def compute():
        codes = {}
        for i in sorted(used):
            same = next((j for j in codes if operands[j] is operands[i]), None)
            codes[i] = codes[same] if same is not None else _quantize(low, operands[i])
        views = [(codes[i], m) if i in codes else None for i, m in enumerate(maps)]
        return _emit(low.ctx, form, shape, [summed(m, views, (m, Fraction(1)) in start) for m, _, _ in terms])

    def seen(i, views):
        return low.dense(low._permute(low.through(*views[i], ext), result))

    def summed(m, views, once):
        """The dense tensor S_m."""
        if once:
            v, amap = views[m[0]]
            return low.dense(low._permute(low.through(v, amap, ext), result))
        if not reduced:
            if len(m) == 1:
                return seen(m[0], views)
            from . import named
            t = low.ctx.temp(shape, "i32")
            named.product(low.ctx, t, seen(m[0], views), seen(m[1], views))
            return t
        zero = L.Splat(0, shape, "i32")
        if len(m) == 1:
            its = ["reduction" if d in reduced else "parallel" for d in range(rank)]
            return low.dense(low.reduction(op, {m: 1}, views, zero, maps[-1], its, ext, shape, "i32"))
        count = low.contractions                  # counts integer contractions of the source only
        s = low.dense(low.contraction(op, *m, 1, views, zero, True, result, reduced, ext, shape, "i32"))
        low.contractions = count
        return s
    return _result(low, shape, compute)
