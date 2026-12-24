"""Exact elementwise scalar functions with an f32 result, computed on the mesh.

A tensor of N elements is an [N x bytes] int8 matrix, and a function is a short straight-line network over its
rows (`Net`): integer maps followed by the readout, and sums of byte-shifted i32 words. The last step writes the
raw f32 words. Three constructions cover the family:

  table    i8 -> f32: thermometer features [x >= t], one per input where the result changes.
  steps    i32 -> f32 taking few distinct values (scaling by 0, inf, nan, tiny or huge literals): [x >= t] again.
  affine   i32 -> f32, RN(A * RN24(x) + B) with one final rounding: sitofp, multiply, divide, fused multiply-add.

  scaling  f32 -> f32, x * c and x / c for every input word: the affine construction with a live exponent.

A body may read its position (linalg.index): the vectorized and the tail loop of the source framework round
c * alpha + f once and twice. Positions with the same scalar function form regions that are lowered separately.
`quantized_net` is the declared quantized model of floating storage; `float_net` is native binary32 scaling, used
for the exact identities.

Bit identities used throughout (s is a stored signed byte, u its unsigned value, h_j = floor(s / 2^j)):
  u = s - 256 h_7;  bit_j = h_j - 2 h_{j+1} (j < 7);  bit_7 = -h_7.
Flags are {0, 127}; in a sum taken modulo 2^32 a flag has weight c after multiplication by c / 127 mod 2^32.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from . import isa
from .errors import Decline
from .kir import Expr
from .prims import View

CHUNK = 256          # elements per iteration of the element loop; bounds every temporary
MAX_STEPS = 16       # most distinct constant pieces handled by the `steps` construction
INV127 = pow(127, -1, 1 << 32)
INF = 0x7F800000


# ---- exact f32 arithmetic ---------------------------------------------------------------------------------------
def rne(q: Fraction) -> int:
    return round(q)  # Fraction.__round__ is half-to-even


def round_f32(v: Fraction, zero=0) -> int:
    """Bits of the binary32 value nearest to the exact rational v; `zero` is the result for v == 0."""
    if v == 0:
        return zero
    sign, a = (1 << 31 if v < 0 else 0), abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if a < Fraction(2) ** e:
        e -= 1
    lsb = max(e - 23, -149)
    return sign | min((max(e + 126, 0) << 23) + rne(a / Fraction(2) ** lsb), INF)


def f32_value(bits: int):
    """The exact value of a finite f32 word, or None."""
    if bits >> 23 & 255 == 255:
        return None
    return Fraction(struct.unpack("<f", struct.pack("<I", bits))[0])


def _fma32(a, b, c):
    """Correctly rounded f32 a * b + c: the f64 product is exact, the f64 sum is rounded to odd."""
    a, b, c = (np.asarray(v, np.float32).astype(np.float64) for v in (a, b, c))
    p = np.asarray(a * b)
    s = np.asarray(p + c)
    t = s - p
    err = (p - (s - t)) + (c - t)
    bits = s.view(np.int64) if s.ndim else np.asarray(s).reshape(1).view(np.int64).reshape(())
    fix = np.isfinite(s) & (err != 0) & (bits & 1 == 0)
    toward = np.where(err > 0, np.inf, -np.inf)
    return np.where(fix, np.nextafter(s, toward), s).astype(np.float32)


# ---- scalar bodies ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Affine:
    """RN(A * v + B), one rounding, where v is the f32 value of the live argument."""
    A: Fraction
    B: Fraction
    kind: str
    exact: bool = False   # v is the integer argument itself, not its f32 rounding


@dataclass
class ScalarFn:
    """evaluate(inputs) gives the result words (uint32) of the source body; `forms` are candidate closed forms."""
    evaluate: object
    in_type: str
    out_type: str
    forms: list
    text: str
    regions: tuple | None = None   # (period, [(offset, length, ScalarFn)]) when the function depends on the position


_CMP = {0: lambda a, b, u: np.zeros_like(u), 1: lambda a, b, u: a == b, 2: lambda a, b, u: a > b,
        3: lambda a, b, u: a >= b, 4: lambda a, b, u: a < b, 5: lambda a, b, u: a <= b,
        6: lambda a, b, u: (a != b) & ~u, 7: lambda a, b, u: ~u, 8: lambda a, b, u: (a == b) | u,
        9: lambda a, b, u: (a > b) | u, 10: lambda a, b, u: (a >= b) | u, 11: lambda a, b, u: (a < b) | u,
        12: lambda a, b, u: (a <= b) | u, 13: lambda a, b, u: a != b, 14: lambda a, b, u: u,
        15: lambda a, b, u: np.ones_like(u)}
_ICMP = {0: np.equal, 1: np.not_equal, 2: np.less, 3: np.less_equal, 4: np.greater, 5: np.greater_equal}
_UCMP = {6: np.less, 7: np.less_equal, 8: np.greater, 9: np.greater_equal}
_INT = {"arith.addi": np.add, "arith.subi": np.subtract, "arith.muli": np.multiply, "arith.andi": np.bitwise_and,
        "arith.ori": np.bitwise_or, "arith.xori": np.bitwise_xor}
_FLT = {"arith.addf": np.add, "arith.subf": np.subtract, "arith.mulf": np.multiply, "arith.divf": np.divide}


def _wrap(v, bits):
    """Two's complement wrap: int64 arrays up to 64 bits, arrays of Python integers above."""
    if bits > 64 or v.dtype == object:
        half = 1 << bits - 1
        v = ((v.astype(object) + half) & ((1 << bits) - 1)) - half
        return v if bits > 64 else v.astype(np.int64)
    if bits >= 64:
        return v
    half = np.int64(1) << np.int64(bits - 1)
    return ((v + half) & ((np.int64(1) << np.int64(bits)) - 1)) - half


def _width(t):
    s = str(t)
    if s in ("f32", "f64"):
        return s
    if s == "index":
        return 64
    if s[0] == "i" and s[1:].isdigit() and int(s[1:]) <= 512:
        return int(s[1:])
    raise Decline(f"no lowering for scalar type {s}")


def _constant(value, width):
    """A Python scalar (or a uint32 word wrapped as np.uint32 for f32) as a one-element array."""
    if width == "f32":
        if isinstance(value, np.uint32):
            return np.array([value], np.uint32).view(np.float32)
        with np.errstate(over="ignore"):
            return np.array([value], np.float64).astype(np.float32)
    if width == "f64":
        return np.array([value], np.float64)
    return _wrap(np.array([int(value)], object), width) if width > 1 else np.array([int(value) & 1], np.int64)


def _step(op, env, index):
    """The value of one operation: f32/f64 as numpy floats, integers as sign-extended int64 (i1 as 0/1)."""
    n, a, r = op.name, [env[o] for o in op.operands], op.results[0]
    w = _width(r.type)
    real = {"f32": np.float32, "f64": np.float64}.get(w)
    get = lambda key: op.properties.get(key, op.attributes.get(key))
    src = _width(op.operands[0].type) if op.operands else None
    if n == "arith.constant":
        return _constant(get("value").value.data, w)
    if n == "linalg.index":
        return index[get("dim").value.data]
    if n == "arith.sitofp":
        return (a[0] if src > 1 else -a[0]).astype(real)
    if n == "arith.uitofp" and src < 64:
        return (a[0] & ((np.int64(1) << np.int64(src)) - 1)).astype(real)
    if n in ("arith.truncf", "arith.extf") and real:
        return a[0].astype(real)
    if n == "arith.bitcast" and src == w:
        return a[0]
    if n == "arith.bitcast" and (src, w) == (32, "f32"):
        return a[0].astype(np.int32).view(np.float32)
    if n == "arith.bitcast" and (src, w) == ("f32", 32):
        return np.ascontiguousarray(a[0]).view(np.int32).astype(np.int64)
    if n == "arith.negf" and w == "f32":
        return (np.ascontiguousarray(a[0]).view(np.uint32) ^ np.uint32(1 << 31)).view(np.float32)
    if n in _FLT:
        return _FLT[n](a[0], a[1]).astype(real)
    if n == "math.fma" and w == "f32":
        return np.atleast_1d(_fma32(*a))
    if n == "arith.cmpf":
        return np.asarray(_CMP[get("predicate").value.data](a[0], a[1], np.isnan(a[0]) | np.isnan(a[1])), np.int64)
    if n == "arith.cmpi":
        p = get("predicate").value.data
        if p in _UCMP and src > 64:
            m = (1 << src) - 1
            return _UCMP[p](a[0] & m, a[1] & m).astype(np.int64)
        if p in _UCMP:  # sign extension preserves the unsigned order of one width
            return _UCMP[p](a[0].astype(np.uint64), a[1].astype(np.uint64)).astype(np.int64)
        s = -1 if src == 1 else 1
        return _ICMP[p](s * a[0], s * a[1]).astype(np.int64)
    if n == "arith.select":
        return np.where(a[0] != 0, a[1], a[2])
    if n in _INT:
        v = _INT[n](a[0], a[1])
        return _wrap(v, w) if w > 1 else v & 1
    if n in ("arith.maxsi", "arith.minsi") and w > 1:
        return (np.maximum if n == "arith.maxsi" else np.minimum)(a[0], a[1])
    if n in ("arith.shli", "arith.shrui", "arith.shrsi"):  # an oversized shift is poison: any value will do
        by, v = np.minimum(a[1].astype(object) & ((1 << w) - 1), w), a[0].astype(object)
        return _wrap(v << by if n == "arith.shli" else (v & ((1 << w) - 1) if n == "arith.shrui" else v) >> by, w)
    if n == "arith.extsi" or n == "arith.index_cast" and w >= src:
        return _wrap(-a[0] if src == 1 else a[0], w)
    if n == "arith.extui" and w > 64:
        return a[0].astype(object) & ((1 << src) - 1)
    if n == "arith.extui":
        return a[0] & ((np.int64(1) << np.int64(src)) - 1)
    if n in ("arith.trunci", "arith.index_cast"):
        return _wrap(a[0], w) if w > 1 else (a[0] & 1).astype(np.int64)
    raise Decline(f"no scalar lowering for {n} : ({','.join(str(o.type) for o in op.operands)}) -> {r.type}")


def _run(block, env, index):
    env = dict(env)
    with np.errstate(all="ignore"):
        for op in block.ops:
            if op.name == "linalg.yield":
                if len(op.operands) != 1:
                    raise Decline(f"no scalar lowering for a body yielding {len(op.operands)} values")
                return env[op.operands[0]], env
            env[op.results[0]] = _step(op, env, index)
    raise Decline("no scalar lowering for a body without linalg.yield")


def _forms(block, live, env):
    """The single-rounding affine form of the yielded value, as a list (empty when it has none).

    `env` holds the values on finite probe inputs; a select is followed when its condition agrees on all of them.
    """
    exact, forms, dep = {live} if str(live.type) == "f32" else set(), {}, {live}

    def const(o):
        v = env[o]
        return None if o in dep or v.dtype != np.float32 else f32_value(int(np.ascontiguousarray(v).view(np.uint32)[0]))

    for op in block.ops:
        if not op.results:
            continue
        r, o = op.results[0], list(op.operands)
        if any(x in dep for x in o):
            dep.add(r)
        if op.name == "arith.sitofp" and o[0] is live and str(r.type) == "f32":
            exact.add(r)
            forms[r] = Affine(Fraction(1), Fraction(0), "convert")
            continue
        e = [x in exact for x in o]
        c = [None if q else const(x) for x, q in zip(o, e)]
        if op.name == "arith.mulf" and sum(e) == 1 and c[e.index(False)] is not None:
            forms[r] = Affine(c[e.index(False)], Fraction(0), "mul")
        elif op.name == "arith.divf" and e == [True, False] and c[1]:
            forms[r] = Affine(1 / c[1], Fraction(0), "div")
        elif op.name in ("arith.addf", "arith.subf") and sum(e) == 1 and c[e.index(False)] is not None:
            i, k = e.index(True), c[e.index(False)]
            sub = op.name == "arith.subf"
            forms[r] = Affine(Fraction(-1 if sub and i == 1 else 1), -k if sub and i == 0 else k, "add")
        elif op.name == "math.fma" and sum(e) == 1:
            i = e.index(True)
            k = [x for j, x in enumerate(c) if j != i]
            if None not in k:
                forms[r] = Affine(Fraction(1), k[0] * k[1], "add") if i == 2 else Affine(k[0], k[1], "fma")
        elif op.name == "arith.negf" and o[0] in forms:
            forms[r] = Affine(-forms[o[0]].A, -forms[o[0]].B, "neg")
        elif op.name == "arith.bitcast" and o[0] in forms and r.type == o[0].type:
            forms[r] = forms[o[0]]
        elif op.name == "arith.select":
            taken = env[o[0]] != 0
            pick = o[1] if taken.all() else o[2] if not taken.any() else None
            if pick in forms:
                forms[r] = forms[pick]
            if pick in exact:
                exact.add(r)
    y = list(block.ops)[-1].operands[0]
    return [forms[y]] if y in forms else []


def _readout_form(block, live, env, evaluate):
    """The candidate RN(A x) of a body that computes its f32 result in wide integers from K x, as a list.

    K is the product of the literal factors and left shifts of the argument; the result at the largest input fixes
    the power of two. The candidate is only a guess here: `int_net` proves it on tie and boundary inputs.
    """
    factor, dep = {live: 1}, {live}
    for op in block.ops:
        o = list(op.operands)
        if not op.results or not any(x in dep for x in o):
            continue
        r = op.results[0]
        dep.add(r)
        i = next((i for i, x in enumerate(o) if x in factor), None)
        other = [x for j, x in enumerate(o) if j != i]
        if i is None or any(x in dep for x in other):
            continue
        if op.name == "arith.extsi":
            factor[r] = factor[o[i]]
        elif op.name == "arith.muli":
            factor[r] = factor[o[i]] * int(env[other[0]].reshape(-1)[0])
        elif op.name == "arith.shli" and i == 0:
            factor[r] = factor[o[0]] << int(env[o[1]].reshape(-1)[0])
    K, x = list(factor.values())[-1], 2 ** 31 - 1
    y = f32_value(int(evaluate(np.array([x]))[0]))
    if not K or not y or y / K < 0:
        return []
    q = y / (K * x)
    u = q.numerator.bit_length() - q.denominator.bit_length()
    u = min((u - 1, u, u + 1), key=lambda e: abs(q / Fraction(2) ** e - 1))
    return [Affine(K * Fraction(2) ** u, Fraction(0), "readout", True)]


def _index_classes(block, live, fixed, extents, order):
    """(class of every position in `order`, one index vector per class); a class fixes every position-dependent
    value that meets the live argument or the result."""
    index = {d: np.arange(e, dtype=np.int64).reshape([-1 if i == d else 1 for i in range(len(extents))])
             for d, e in enumerate(extents)}
    env, dep, meet, positional = dict(fixed), {live}, [], set()
    for op in block.ops:
        o = list(op.operands)
        if not op.results or any(x in dep for x in o):
            meet += [x for x in o if x in positional and x not in meet]
            dep.update(op.results)
            continue
        with np.errstate(all="ignore"):
            env[op.results[0]] = _step(op, env, index)
        if op.name == "linalg.index" or any(x in positional for x in o):
            positional.add(op.results[0])
    label = np.zeros([1] * len(extents), np.int64)
    for v in meet:
        a = env[v]
        a = a.astype(np.float64).view(np.int64) if a.dtype.kind == "f" else a
        label = label * 1000 + np.unique(a, return_inverse=True)[1].reshape(a.shape)
        label = np.unique(label, return_inverse=True)[1].reshape(label.shape)
        if label.max() >= 64:
            raise Decline(f"no scalar lowering for a body with a different function at each of {label.max() + 1} positions")
    label = np.broadcast_to(label, extents)
    reps = [dict(enumerate(np.array([int(i)]) for i in np.unravel_index(int(np.argmax(label == c)), extents)))
            for c in range(int(label.max()) + 1)]
    return label.transpose(order).reshape(-1), reps


def from_body(block, arg_index, literals, extents=None, order=None, probes=None) -> ScalarFn:
    """The scalar function of a linalg.generic body: `arg_index` is live, `literals` fixes other block arguments.

    A literal is a Python number; an f32 literal may also be given by its word as np.uint32. A body reading
    linalg.index needs the loop `extents`, and `order`, the loop order of the dense result (default 0, 1, ..),
    unless the position does not matter. `probes` replaces the inputs on which selects are traced.
    """
    args = list(block.args)
    live = args[arg_index]
    fixed = {args[i]: _constant(v, _width(args[i].type)) for i, v in literals.items()}
    ops = list(block.ops)
    used = {o for op in ops for o in op.operands}
    for i, a in enumerate(args):
        if a in used and a is not live and a not in fixed:
            raise Decline(f"no scalar lowering for a body reading non-literal argument {i} : {a.type} "
                          f"besides argument {arg_index} : {live.type}")
    in_type, out_type = str(live.type), str(ops[-1].operands[0].type)
    _width(live.type)
    shown = {i: (hex(v) if isinstance(v, np.uint32) else v) for i, v in literals.items()}
    text = f"[{'; '.join(o.name + ':' + ','.join(str(r.type) for r in o.results) for o in ops)}] with literals {shown}"

    def start(x):
        if in_type == "f32":
            return np.ascontiguousarray(x).astype(np.uint32).view(np.float32)
        return np.asarray(x, np.int64)

    def at(index):
        def evaluate(x):
            x = np.atleast_1d(np.asarray(x))
            out = np.ascontiguousarray(np.broadcast_to(_run(block, {**fixed, live: start(x)}, index)[0], x.shape))
            return out.view(np.uint32) if out_type == "f32" else out
        finite = FINITE if in_type == "f32" else BYTES if in_type == "i8" else PROBES
        env = _run(block, {**fixed, live: start(finite if probes is None else probes)}, index)[1]
        forms = _forms(block, live, env)
        if not forms and (in_type, out_type) == ("i32", "f32"):
            forms = _readout_form(block, live, env, evaluate)
        return ScalarFn(evaluate, in_type, out_type, forms, text)

    dims = [o.properties.get("dim", o.attributes.get("dim")).value.data for o in ops if o.name == "linalg.index"]
    if not dims:
        return at({})
    if extents is None:
        # no positions known: accept only a function that no probed position changes
        marks = {0, 1, 7, 8, 15, 1 << 20}
        for o in ops:
            if o.name == "arith.constant" and str(o.results[0].type) == "index":
                v = o.properties["value"].value.data
                marks |= {v - 1, v, v + 1}
        fns = [at({d: np.array([m], np.int64) for d in dims}) for m in sorted(m for m in marks if m >= 0)]
        if len({_key(f) for f in fns}) > 1:
            raise Decline(f"no scalar lowering for a position-dependent body without loop extents: {text}")
        return fns[0]
    extents = [max(e, 1) for e in extents]
    label, reps = _index_classes(block, live, fixed, tuple(extents), list(order or range(len(extents))))
    fns = [at(rep) for rep in reps]
    keys = [_key(f) for f in fns]
    first = np.array([keys.index(k) for k in keys])
    label = first[label] if len(label) else label
    if len(np.unique(label)) <= 1:
        return fns[int(label[0]) if len(label) else 0]
    # the shortest repeating block made of whole trailing loops, then its runs
    shape, period = [extents[d] for d in (order or range(len(extents)))], len(label)
    tail = 1
    for e in reversed(shape):
        tail *= e
        if (label.reshape(-1, tail) == label[:tail]).all():
            period = tail
            break
    row = label[:period]
    cuts = [0, *(np.flatnonzero(np.diff(row)) + 1).tolist(), period]
    if len(cuts) > 9:
        raise Decline(f"no scalar lowering for a body with {len(cuts) - 1} position runs: {text}")
    out = fns[int(row[0])]
    return ScalarFn(None, out.in_type, out.out_type, [], text,
                    (period, [(a, b - a, fns[int(row[a])]) for a, b in zip(cuts, cuts[1:])]))


def _key(fn):
    """Equal keys imply equal functions: the traced form (or none) and the results on the probe inputs."""
    x = {"i8": BYTES, "i32": PROBES, "f32": WORDS}[fn.in_type]
    return tuple(fn.forms), fn.evaluate(x).tobytes()


# ---- networks ---------------------------------------------------------------------------------------------------
class Lin:
    """An integer linear form over the int8 features (buffer, byte column) of a network."""
    __slots__ = ("c", "k")

    def __init__(self, c=None, k=0):
        self.c, self.k = c or {}, k

    def __add__(self, o):
        if not isinstance(o, Lin):
            return Lin(self.c, self.k + o)
        c = dict(self.c)
        for f, w in o.c.items():
            c[f] = c.get(f, 0) + w
        return Lin(c, self.k + o.k)

    __radd__ = __add__

    def __mul__(self, m):
        return Lin({f: w * m for f, w in self.c.items()}, self.k * m)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o


def total(items):
    out = Lin()
    c = out.c
    for x in items:
        out.k += x.k
        for f, w in x.c.items():
            c[f] = c.get(f, 0) + w
    return out


def digits(c, n):
    """Signed base-256 digits of c modulo 256^n."""
    out = []
    for _ in range(n):
        d = ((c + 128) & 255) - 128
        out.append(d)
        c = (c - d) >> 8
    return out


@dataclass
class _Map:
    dst: str
    srcs: list           # [(buffer, int64 weights [bytes x outputs])]
    bias: np.ndarray
    act: int
    scale: float
    wide: bool           # raw i32 columns instead of the i8 readout
    # weights and bias may carry a leading axis: one integer map per column of the tensor


@dataclass
class _Sum:
    dst: tuple           # (buffer, byte offset) of one i32 column
    terms: list          # [(buffer, byte offset)] unaligned i32 columns, or (buffer, byte offset, "i8")


@dataclass
class Net:
    """Layers over buffers of `width[b]` bytes per element; 'x' is the input and 'y' the f32 output word."""
    in_bytes: int
    width: dict = field(default_factory=dict)
    ops: list = field(default_factory=list)

    def __post_init__(self):
        self.width.update(x=self.in_bytes, y=4)

    def layer(self, forms, act=0, scale=1.0, wide=False, dst=None):
        """Features readout(form); returns them as forms (i8) or the buffer name (raw i32 columns)."""
        dst = dst or f"b{len(self.ops)}"
        if forms and isinstance(forms[0], list):  # one list of forms per tensor column
            one = [self._weights(f, {b: None for g in forms for q in g for b, _ in q.c}) for f in forms]
            self.width[dst] = len(forms[0]) * (4 if wide else 1)
            self.ops.append(_Map(dst, [(b, np.stack([dict(w)[b] for w in one])) for b, _ in one[0]],
                                 np.array([[q.k for q in f] for f in forms], np.int64), act, float(np.float32(scale)), wide))
            return dst
        # i8 features are at most 128 in magnitude: an accumulator below 2^24 converts to f32 without rounding
        assert all(sum(map(abs, f.c.values())) * 128 + abs(f.k) < 1 << (31 if wide else 24) for f in forms), "range"
        srcs = self._weights(forms, dict.fromkeys(f[0] for form in forms for f in form.c))
        self.width[dst] = len(forms) * (4 if wide else 1)
        self.ops.append(_Map(dst, srcs, np.array([f.k for f in forms], np.int64), act, float(np.float32(scale)), wide))
        return dst if wide else [Lin({(dst, j): 1}) for j in range(len(forms))]

    def _weights(self, forms, buffers):
        srcs = []
        for b in buffers:
            w = np.zeros((self.width[b], len(forms)), np.int64)
            for j, form in enumerate(forms):
                for (b2, col), v in form.c.items():
                    if b2 == b:
                        w[col, j] = v
            srcs.append((b, w))
        return srcs

    def flags(self, forms):
        """{0, 127} flags [form >= 1]."""
        return self.layer(forms, act=1, scale=127.0)

    def sum(self, dst, terms):
        self.ops.append(_Sum(dst, terms))

    def shifts(self, byte_forms):
        """h_j = floor(s / 2^j), j = 0..7, of each stored byte; one layer at readout scale 1/192."""
        out = self.layer([s * g + o for s in byte_forms for g, o in _SHIFT], scale=1 / 192)
        return [[s] + out[7 * i:7 * i + 7] for i, s in enumerate(byte_forms)]

    def lanes(self, value: Lin, n, slots):
        """value mod 256^n as n nonnegative i32 lanes, value = sum(lane_l 256^l); `slots` lists column -> lane.

        Columns without a lane are written as zero. Every lane is below 2^24.
        """
        if isinstance(value, list):
            return self.layer([self._lanes(v, n, slots, max(self._bound(q, n) for q in value)) for v in value], wide=True)
        return self.layer(self._lanes(value, n, slots, self._bound(value, n)), wide=True)

    @staticmethod
    def _bound(value, n):
        dg = [digits(w, n) for w in value.c.values()]
        return max(sum(abs(d[l]) for d in dg) for l in range(n)) * 128 if dg else 0

    @staticmethod
    def _lanes(value, n, slots, bound):
        dg = {f: digits(w, n) for f, w in value.c.items()}
        off = 1 << max(bound, 1).bit_length()
        assert off + bound + 255 < 1 << 24, "lane range"
        k = (value.k - off * sum(256 ** l for l in range(n))) % 256 ** n
        return [Lin() if l is None else Lin({f: d[l] for f, d in dg.items() if d[l]}, off + (k >> 8 * l & 255))
                for l in slots]

    def word(self, value: Lin):
        """Write value mod 2^32 to the output. Lane l is read l bytes early, behind a zero column."""
        b = self.lanes(value, 4, [0, None, 1, None, 2, None, 3])
        self.sum(("y", 0), [(b, 8 * l - l) for l in range(4)])

    # ---- numpy execution, with the range conditions of every layer checked ------------------------------------
    def simulate(self, x, col=None):
        """x: [n x in_bytes] int8; col: the tensor column of each row. Returns the output words (uint32) or bytes."""
        n = len(x)
        mem = {b: np.full((n, w), 0x5A, np.uint8) for b, w in self.width.items()}
        mem["x"] = np.ascontiguousarray(x).view(np.uint8).reshape(n, self.in_bytes)
        for op in self.ops:
            if isinstance(op, _Sum):
                acc = np.zeros(n, np.uint32)
                for b, o, *t in op.terms:
                    acc = acc + (mem[b][:, o].astype(np.int8).astype(np.int32).view(np.uint32) if t else
                                 np.ascontiguousarray(mem[b][:, o:o + 4]).view("<u4")[:, 0])
                b, o = op.dst
                mem[b][:, o:o + 4] = acc.view(np.uint8).reshape(n, 4)
                continue
            each = op.bias.ndim == 2
            acc = op.bias[col].astype(np.float64) if each else np.tile(op.bias.astype(np.float64), (n, 1))
            for b, w in op.srcs:
                if each:
                    acc += np.einsum("ni,nij->nj", mem[b].view(np.int8).astype(np.float64), w[col].astype(np.float64))
                    continue
                acc += mem[b].view(np.int8).astype(np.float64) @ w.astype(np.float64)
            assert np.abs(acc).max(initial=0) < 2 ** 31, "accumulator range"
            acc = acc.astype(np.int32)
            if op.wide:
                mem[op.dst] = np.ascontiguousarray(acc).view(np.uint8).reshape(n, -1)
            else:
                v = np.rint((np.maximum(acc, 0) if op.act else acc).astype(np.float32) * np.float32(op.scale))
                mem[op.dst] = np.clip(v, -128, 127).astype(np.int8).view(np.uint8)
        y = np.ascontiguousarray(mem["y"])
        if self.width["y"] not in (1, 4):
            return y.view(np.int8)            # [n x bytes] for other result widths
        return y.view("<u4")[:, 0] if self.width["y"] == 4 else y.view(np.int8)[:, 0]

    # ---- emission -----------------------------------------------------------------------------------------------
    def emit(self, ctx, out, src, columns=1):
        """columns > 1: the elements are rows of `columns` entries, and some layers have one map per entry."""
        k, p, N = ctx.k, ctx.p, out.size
        rows = max(CHUNK // columns, 1)          # whole rows per chunk, or a part of one row
        size = min(N, rows * columns if columns > 1 else CHUNK, max(CHUNK, 1))
        base = {b: k.temp(size * w) for b, w in self.width.items() if b not in "xy"}
        base["x"], base["y"] = src.base, out.base

        def chunk(off, n, first, cols):
            p._dirty = True  # temporaries are rewritten by every iteration: complete the previous one first
            at = lambda b, o=0: base[b] + o + (off * self.width[b] if b in "xy" else 0)
            for op in self.ops:
                if isinstance(op, _Sum):
                    p.accumulate(View(at(*op.dst), n, 1, self.width[op.dst[0]], "i32"),
                                 [View(at(b, o), n, 1, self.width[b], *(t or ["i32"])) for b, o, *t in op.terms])
                elif op.bias.ndim == 1:
                    self._emit_map(ctx, op, at, n, 1, None)
                else:
                    p.sync()
                    with k.loop(cols) as j:
                        self._emit_map(ctx, op, lambda b, o=0: at(b, o) + j * self.width[b], n // cols, cols, j + first)

        if columns == 1:
            for off, n in k.tiles(N, CHUNK):
                chunk(off, n, 0, 1)
        elif columns <= CHUNK:
            for r, nr in k.tiles(N // columns, rows):
                chunk(r * columns, nr * columns, Expr(0), columns)
        else:
            with k.loop(N // columns) as r:
                for c, nc in k.tiles(columns, CHUNK):
                    chunk(r * columns + c, nc, c, nc)

    def _emit_map(self, ctx, op, at, n, step, column):
        """One layer over n rows that lie `step` rows apart; `column` selects its literals."""
        k, p = ctx.k, ctx.p
        w = op.bias.shape[-1]

        def literal(a):  # the selected matrix, row major
            data = View(k.constant(a.tobytes()), a.shape[-2], a.shape[-1], a.shape[-1] * a.itemsize,
                        "i32" if a.itemsize == 4 else "i8")
            return data if column is None else replace(data, base=data.base + column * (a.itemsize * a.shape[-1] * a.shape[-2]))

        dst = View(at(op.dst), n, w, self.width[op.dst] * step, "i32" if op.wide else "i8")
        prods = []
        for b, m in op.srcs:
            used = np.flatnonzero(m.any(axis=-1).reshape(-1, m.shape[-2]).any(axis=0))
            if len(used):
                lo, hi = int(used[0]), int(used[-1]) + 1
                A = View(at(b, lo), n, hi - lo, self.width[b] * step)
                prods += [(A, literal(q)) for q in _planes(m[..., lo:hi, :])]
        seeds = []
        if op.bias.any() or not prods:
            seeds = [replace(literal(op.bias.astype(np.int32)[..., None, :]), rows=n, stride=0)]
        p.matmul(dst, prods, seeds, op.act, isa.f32_bits(op.scale))


def _planes(w):
    out = []
    while w.any():
        q = np.clip(w, -128, 127)
        out.append(q.astype(np.int8))
        w = w - q
    return out


def _shift_weights():
    """(g, o) with RNE(f32(g s + o) * f32(1/192)) = floor(s / 2^j) for every int8 s, for j = 1..7."""
    s, out = np.arange(-128, 128), []
    for j in range(1, 8):
        g = 192 >> j
        for o in range(-g * (1 << j), 1) if j < 7 else [-96]:
            acc = (s * (g if j < 7 else 1) + o).astype(np.float32)
            if (np.rint(acc * np.float32(1 / 192)) == s >> j).all():
                out.append((g if j < 7 else 1, o))
                break
        else:
            raise AssertionError(j)
    return out


_SHIFT = _shift_weights()


def _bit(h, i):
    """Bit i of a little-endian byte string given its shift features."""
    b, j = h[i // 8], i % 8
    return -b[7] if j == 7 else b[j] - 2 * b[j + 1]


# ---- table and steps --------------------------------------------------------------------------------------------
def table_net(words, net=None, x=None) -> Net:
    """words[v + 128] is the result for the int8 value v: thermometer flags, then one wrapping byte per lane."""
    net = net or Net(1)
    x = x if x is not None else Lin({("x", 0): 1})
    words = [int(w) for w in words]
    at = [v for v in range(-127, 128) if words[v + 128] != words[v + 127]]
    flags = net.flags([x - t + 1 for t in at]) if at else []
    # 127 * 127 = 1 mod 256: the low byte of each raw i32 lane is the wanted byte
    forms = []
    for b in range(4):
        byte = [w >> 8 * b & 255 for w in words]
        forms.append(total([f * digits((byte[t + 128] - byte[t + 127]) * 127, 1)[0] for f, t in zip(flags, at)]
                           + [Lin(k=byte[0])]))
    b = net.layer(forms, wide=True)
    net.layer([Lin({(b, 4 * i): 1}) for i in range(4)], dst="y")
    return net


def find_steps(evaluate, lo=-2 ** 31, hi=2 ** 31 - 1, most=MAX_STEPS):
    """[(first input, word)] of a function that is monotone on each side of zero, or None if it has many pieces."""
    f = lambda v: int(evaluate(np.array([v], np.int64))[0])
    out = []
    for a, z in ((lo, -1), (0, 0), (1, hi)):
        end = f(z)
        while a <= z:
            v = f(a)
            if not out or out[-1][1] != v:
                out.append((a, v))
            if len(out) > most:
                return None
            if v == end:
                break
            l, r = a, z
            while r - l > 1:
                m = (l + r) // 2
                l, r = (m, r) if f(m) == v else (l, m)
            a = r
    return out


def steps_net(steps) -> Net:
    """Lexicographic byte comparison of x with each threshold, then a sum of word differences."""
    net = Net(4)
    s = [Lin({("x", i): 1}) for i in range(4)]
    ge = []
    if len(steps) > 1:
        h7 = net.layer([v + _SHIFT[6][1] for v in s[:3]], scale=1 / 192)
        u = [v - 256 * h for v, h in zip(s, h7)] + [s[3]]
        cmp = []
        for t, _ in steps[1:]:
            d = [t >> 8 * i & 255 for i in range(3)] + [t >> 24]
            cmp += [u[i] - d[i] + e for i in range(4) for e in (0, 1)]
        c = net.flags(cmp)
        # c_i = [u_i > d_i] + [u_i >= d_i] - 1 in {-1, 0, 1}; the sign of sum(2^i c_i) is the lexicographic order
        ge = net.flags([total([(c[8 * q + 2 * i] + c[8 * q + 2 * i + 1]) * (1 << i) for i in range(4)]) - 127 * 15 + 1
                        for q in range(len(steps) - 1)])
    net.word(total([g * ((b[1] - a[1]) * INV127 % 2 ** 32) for g, a, b in zip(ge, steps, steps[1:])]
                   + [Lin(k=steps[0][1])]))
    return net


# ---- affine -----------------------------------------------------------------------------------------------------
GATE = 3 * 127       # an unselected feature loses 381, more than any gated range below
MAJOR = 100          # weight of the round bit against the at most 99 sticky bits


def _odd(q: Fraction):
    """q = n / d * 2^e with n, d odd (n carries the sign)."""
    n, d, e = q.numerator, q.denominator, 0
    a, b = (n & -n).bit_length() - 1, (d & -d).bit_length() - 1
    return n >> a, d >> b, a - b


@dataclass
class _Class:
    """Results |S| = (n + phi) 2^unit with leading bit k of n (k = -1: n = 0)."""
    const: int           # result word without the terms below
    digits: dict         # output digit d -> [(bit of n, position)]
    up: tuple | None     # (weights {bit: w}, constant, threshold): add one ulp iff the sum reaches the threshold


def _classify(k, unit, phi, cut, sign) -> _Class:
    """phi is exact when cut is None. Otherwise n approximates from above and bits below `cut` carry no information."""
    if k < 0:
        return _Class(sign | round_f32(phi * Fraction(2) ** unit), {}, None)
    E = k + unit
    if E > 127:
        return _Class(sign | INF, {}, None)
    w = max(k - 23, -149 - unit)              # bit of n holding the result's last place
    const = sign + (max(E + 126, 0) << 23) + (1 << k - w if k >= w else 0)
    dg = {}
    for i in range(max(w, 0), k):
        dg.setdefault((i - w) // 8, []).append((i, (i - w) % 8))
    up = None
    if w < 0:
        const += rne(phi * 2 ** -w)           # n 2^-w is even, so ties resolve on this constant alone
    elif w == 0:
        if phi == Fraction(1, 2):
            up = ({0: 1}, 1)
        else:
            const += int(phi > Fraction(1, 2))
    elif w <= k + 1:
        low = {i: 1 for i in range(cut or 0, w - 1)}
        if 0 < phi < 1:
            up = ({w - 1: 1}, 1)
        else:
            up = ({**low, w - 1: MAJOR, w: 1}, MAJOR + 1 if phi == 0 else w)
            assert len(low) + 1 < MAJOR and w <= MAJOR
    if up:                                    # bit k is 1 and higher bits are 0 in this class
        weights, need = up
        up = ({i: v for i, v in weights.items() if i < k}, weights.get(k, 0), need)
    return _Class(const, dg, up)


def _round_input(net, s, h, unsigned):
    """x + delta = RN24(x) as a form over features, for signed x or for a magnitude in [0, 2^31].

    Binade w (2^(23+w) <= |x| < 2^(24+w), w = 1..7) replaces t = x mod 2^(w+1) by 2^w RNE(t / 2^w). For negative x the
    binade of ~x is used; they differ only where |x| is a power of two, which every candidate rounding preserves.
    2^31 is such a power as well and needs no class.
    """
    bits = {i: (-h[3][7] if i == 31 else h[3][i - 24] - 2 * h[3][i - 23]) for i in range(24, 32)}
    ws = range(1, 8)
    pos = [bits[23 + w] - total([bits[i] for i in range(24 + w, 32)]) for w in ws]
    neg = [] if unsigned else [1 - bits[23 + w] - total([1 - bits[i] for i in range(24 + w, 32)]) for w in ws]
    f = net.flags(pos + neg)
    sel = f[:7] if unsigned else [a + b for a, b in zip(f, f[7:])]
    t = [s[0] - (h[0][w + 1] * 2 ** (w + 1) if w < 7 else h[0][7] * 256) for w in ws]
    up = net.layer([t[w - 1] * 2 ** (7 - w) + 3 * sel[w - 1] - GATE for w in ws], act=1, scale=1 / 128)
    old = net.layer([t[w - 1] - 128 + 3 * sel[w - 1] - GATE for w in ws])
    x = total([(s[i] - 256 * h[i][7] if i < 3 or unsigned else s[i]) * 256 ** i for i in range(4)])
    return x + total([up[w - 1] * 2 ** w - (old[w - 1] + 128) for w in ws])


def _wide_bits(net, value, M):
    """Bit forms of value mod 2^(16 M)."""
    slots = [l for m in range(M) for l in (2 * m, None, 2 * m + 1, None, None)]
    b = net.lanes(value, 2 * M, slots)
    for m in range(M):
        at = 20 * m
        net.sum((b, at + 12), [(b, at), (b, at + 7)] + ([(b, at - 20 + 14)] if m else []))
    h = net.shifts([Lin({(b, 20 * m + 12 + i): 1}) for m in range(M) for i in (0, 1)])
    return [_bit(h, i) for i in range(16 * M)]


def _multiplier(n, d, unit):
    """(C, unit, cut) with J = v C 2^unit the product by n / d * 2^unit; cut is None when it is exact.

    Otherwise C = ceil(2^t / d) for odd d < 2^24, and v is an integer below 2^32. J exceeds the
    quotient by less than J / C <= 2^(k-53), k the leading bit of J, while the quotient is a rounding boundary or
    further than 2^(k-49) from one: bits of J below k - 52 only say that an exact boundary was approximated.
    """
    if d == 1:
        return n, unit, None
    if n != 1 or d >= 1 << 24:
        raise Decline(f"no scalar lowering for f32 scaling by the rational {n}/{d} * 2^{unit}")
    t = d.bit_length() + 55
    return -(-(1 << t) // d), unit - t, 52


def affine_net(A: Fraction, B: Fraction, zero: int, exact=False, columns=None) -> Net:
    """RN(A * RN24(x) + B) for every i32 x; `zero` is the word for x = 0 when B = 0.

    exact: RN(A * x), the integer itself is scaled. columns: one positive dyadic scale per tensor column (B = 0);
    J = C_j |f| in the smallest common unit, so that every layer but the product is the same for all columns.
    """
    net = Net(4)
    s = [Lin({("x", i): 1}) for i in range(4)]
    n_, d_, unit = _odd(A)
    cut_bits = None
    if B == 0:
        # sign and magnitude: J = C |f|, C > 0
        negative, n_ = n_ < 0, abs(n_)
        if columns is None:
            C, unit, cut_bits = _multiplier(n_, d_, unit)
            each = [C]
        else:
            unit = min(_odd(a)[2] for a in columns)
            each = [a / Fraction(2) ** unit for a in columns]
            if min(columns) <= 0 or any(c.denominator != 1 for c in each):
                raise Decline("no scalar lowering for per-column f32 scales that are not positive dyadic rationals")
            each, negative = [int(c) for c in each], False
            C = max(each)
        sig = net.layer([s[3] + _SHIFT[6][1]], scale=1 / 192)[0]          # -[x < 0]
        gated = net.layer([v + GATE * sig for v in s] + [-1 - v - GATE * sig - GATE for v in s])
        net.layer([a + b + 128 for a, b in zip(gated, gated[4:])], dst="flip")  # x or ~x
        one = net.layer([-sig])[0]                                          # [x < 0]
        net.width["mag"] = 4
        net.sum(("mag", 0), [("flip", 0), (next(iter(one.c))[0], 0, "i8")])
        m = [Lin({("mag", i): 1}) for i in range(4)]
        if exact:
            h7 = net.layer([v + _SHIFT[6][1] for v in m], scale=1 / 192)
            f = total([(m[i] - 256 * h7[i]) * 256 ** i for i in range(4)])
        else:
            f = _round_input(net, m, net.shifts(m), True)
        P, phi, jmin, jmax = 0, Fraction(0), 0, C << 31
    else:
        if d_ != 1:
            raise Decline(f"no scalar lowering for f32 RN({A} * f + {B})")
        C, negative, one = n_, False, None
        q = B / Fraction(2) ** unit
        P = q.numerator // q.denominator
        phi = q - P
        f = _round_input(net, s, net.shifts(s), False)
        ends = (-(C << 31) + P, (C << 31) + P)
        jmin, jmax = min(ends), max(ends)
    size = max(jmax.bit_length(), (~jmin).bit_length() if jmin < 0 else 0) + (jmin < 0)
    M = -(-size // 16)
    if 16 * M > 112:
        raise Decline(f"no scalar lowering for f32 RN({A} * f + {B}): a {size}-bit intermediate")
    # J mod 2^(16 M): chunk m = lane_2m + 256 lane_2m+1 + (chunk m-1 >> 16); its low two bytes are exact digits.
    # Columns per chunk: lane, zero, lane, chunk, zero (the zeros back the byte-shifted reads).
    bits = _wide_bits(net, f * C + P if columns is None else [f * c for c in each], M)
    # classes: sign of J and leading bit of n = J or ~J (|S| = n + phi or n + 1 - phi, in units)
    classes = []
    if jmax >= 0:
        least = min(each) if B == 0 else max(jmin, 0)
        for k in range(least.bit_length() - 1, jmax.bit_length()):
            if k >= 0:
                sign = 1 << 31 if negative else 0
                classes.append((False, k, _classify(k, unit, phi, None if cut_bits is None else max(k - cut_bits, 0), sign)))
    if jmin < 0:
        for k in range((max(-jmax - 1, 0)).bit_length() - 1, (~jmin).bit_length()):
            classes.append((True, k, _classify(k, unit, 1 - phi, None, 1 << 31)))
    rest = zero if B == 0 else round_f32(phi * Fraction(2) ** unit)        # n = 0, J >= 0
    n_bits = {False: bits, True: [1 - v for v in bits]}
    above = {}
    for neg, v in n_bits.items():
        acc, above[neg] = Lin(), [None] * len(v)
        for i in range(len(v) - 1, -1, -1):
            above[neg][i] = acc
            acc = acc + v[i]
        above[neg].append(acc)
    sel = net.flags([(n_bits[neg][k] - above[neg][k]) if k >= 0 else 1 - above[neg][-1] for neg, k, _ in classes])
    sign_term = [one * 2 ** 31] if one is not None else []
    _assemble(net, bits, sel, [(neg, c) for neg, _, c in classes], rest, sign_term)
    return net


def _parts(net, bits, sel, classes, gated=()):
    """The selected digits and roundings: [(class, form with values 0..255, weight)], [(class, {0, 127} flag)].

    classes: [(n is ~J, _Class)]. gated: [(form with values 0..255, flag, weight)], further selected digits, of
    class None. A form is 0 and a flag is 0 unless its class is selected.
    """
    need = sorted({i for _, c in classes for i in [j for d in c.digits.values() for j, _ in d] + list(c.up[0] if c.up else ())})
    minus = dict(zip(need, net.layer([-bits[i] for i in need]))) if need else {}   # -bit: weights -1..-128 fit int8
    val = lambda neg, i: 1 + minus[i] if neg else -minus[i]
    gates = [f - 128 + 3 * g - GATE for f, g, _ in gated]
    tags, ups, rounds = [(None, w) for _, _, w in gated], [], []
    for q, (g, (neg, c)) in enumerate(zip(sel, classes)):
        for d, items in c.digits.items():
            gates.append(total([val(neg, i) * (1 << j) for i, j in items]) - 128 + 3 * g - GATE)
            tags.append((q, 256 ** d))
        if c.up:
            weights, k0, least = c.up
            ups.append(total([val(neg, i) * v for i, v in weights.items()]) + k0 - least + 1 + 3 * g - GATE)
            rounds.append(q)
    return ([(q, v + 128, w) for v, (q, w) in zip(net.layer(gates) if gates else [], tags)],
            list(zip(rounds, net.flags(ups) if ups else [])))


def _assemble(net, bits, sel, classes, rest, extra, gated=()):
    """Write rest + sum over the selected class (at most one flag of `sel` is set) + extra."""
    values, ups = _parts(net, bits, sel, classes, gated)
    terms = [Lin(k=rest)] + [g * ((c.const - rest) * INV127 % 2 ** 32) for g, (_, c) in zip(sel, classes)] + extra
    net.word(total(terms + [v * w for _, v, w in values] + [v * INV127 for _, v in ups]))


def _probe_inputs():
    """Boundary inputs: powers of two and 24-bit rounding ties +- a few, extremes, and a fixed pseudorandom set."""
    v = {0, 2 ** 31 - 1, -2 ** 31}
    for e in range(32):
        v |= {2 ** e + d for d in range(-3, 4)}
    rng = np.random.default_rng(24)
    for w in range(1, 8):
        for m in rng.integers(2 ** 23, 2 ** 24, 24):
            v |= {(int(m) << w) + (1 << w - 1) + d for d in (-1, 0, 1)}
    v |= {int(a) >> int(b) for a, b in zip(rng.integers(0, 2 ** 31, 700), rng.integers(0, 31, 700))}
    v |= {-a for a in v}
    return np.array(sorted(a for a in v if -2 ** 31 <= a < 2 ** 31), np.int64)


PROBES = _probe_inputs()
BYTES = np.arange(-128, 128)


def _probe_words():
    """f32 words: every exponent with boundary and random significands, both signs, and the special values."""
    rng = np.random.default_rng(32)
    m = np.concatenate([[0, 1, 2, 0x400000, 0x3FFFFF, 0x400001, 0x7FFFFF, 0x7FFFFE], rng.integers(0, 1 << 23, 4)])
    w = (np.arange(256)[:, None] << 23 | m).reshape(-1)
    w = np.concatenate([w, 1 << np.arange(23), (1 << np.arange(23)) - 1, rng.integers(0, 1 << 23, 64)])
    return np.concatenate([w, w | 1 << 31]).astype(np.uint32)


WORDS = _probe_words()
FINITE = WORDS[(WORDS >> 23 & 255) != 255]


def tie_inputs(A, count=250):
    """Integers x next to a rounding boundary of A x: ties, representable values and binades."""
    rng, out = np.random.default_rng(5), set()
    for x in rng.integers(1, 2 ** 31, count) >> rng.integers(0, 31, count):
        v = abs(A) * max(int(x), 1)
        e = v.numerator.bit_length() - v.denominator.bit_length()
        lsb = Fraction(2) ** max(e - 23, -149)
        for at in ((v // lsb + Fraction(1, 2)) * lsb, (v // lsb) * lsb, Fraction(2) ** e):
            c = round(at / abs(A))
            out |= {c - 1, c, c + 1}
    out |= {-c for c in out}
    return np.array(sorted(c for c in out if -2 ** 31 <= c < 2 ** 31), np.int64)


@dataclass
class ColumnFn:
    """One scalar function per column (last loop) of the tensor: RN(A_j v), v the i32 argument or its f32 value."""
    evaluate: object     # (inputs, columns) -> uint32 words
    scales: list
    exact: bool
    text: str


def from_body_columns(block, arg_index, literals, columns) -> ColumnFn:
    """Like from_body, for block arguments fed by a dense literal vector along the last dimension of the result.

    columns: {argument index: sequence with one literal per column}.
    """
    args, count = list(block.args), {len(v) for v in columns.values()}
    if len(count) != 1:
        raise Decline("no scalar lowering for column literals of different lengths")
    keys = list(zip(*columns.values()))
    few = np.array([1, -1, 5, 2 ** 31 - 1, -2 ** 31, 0], np.int64)
    known = {}
    for key in keys:
        if key not in known:
            known[key] = from_body(block, arg_index, {**literals, **dict(zip(columns, key))}, probes=few)
    fns = [known[key] for key in keys]
    forms = [f.forms[0] if f.forms else None for f in fns]
    if any(f is None or f.B != 0 or f.A <= 0 for f in forms) or len({f.exact for f in forms}) != 1 \
            or (fns[0].in_type, fns[0].out_type) != ("i32", "f32"):
        raise Decline(f"no lowering for elementwise ({fns[0].in_type}) -> {fns[0].out_type} body {fns[0].text} "
                      f"with {len(keys)} column literals: not one positive scale per column")
    fixed = {args[i]: _constant(v, _width(args[i].type)) for i, v in literals.items()}
    table = {args[i]: np.concatenate([_constant(v, _width(args[i].type)) for v in vs]) for i, vs in columns.items()}

    def evaluate(x, col):
        x = np.asarray(x, np.int64)
        env = {**fixed, **{a: v[col] for a, v in table.items()}, args[arg_index]: x}
        return np.ascontiguousarray(np.broadcast_to(_run(block, env, {})[0], x.shape)).view(np.uint32)

    return ColumnFn(evaluate, [f.A for f in forms], forms[0].exact, fns[0].text)


def columns_net(fn: ColumnFn) -> Net:
    """The common network of all columns, checked against the source body on boundary inputs of every column."""
    net = affine_net(max(fn.scales), Fraction(0), 0, fn.exact, fn.scales)
    count = len(fn.scales)
    ties = {a: tie_inputs(a, max(4, 400 // count)) for a in dict.fromkeys(fn.scales)}
    x = np.concatenate([ties[a] for a in fn.scales] + [PROBES])
    col = np.concatenate([np.full(len(ties[a]), j) for j, a in enumerate(fn.scales)] + [np.arange(len(PROBES)) % count])
    want = fn.evaluate(x, col)
    v = x if fn.exact else x.astype(np.float32).astype(np.int64)
    if any(round_f32(fn.scales[j] * int(a)) != int(w) for a, j, w in zip(v, col, want)):
        raise Decline(f"no lowering for elementwise (i32) -> f32 body {fn.text} with {count} column literals")
    if (net.simulate(x.astype("<i4").view(np.int8).reshape(-1, 4), col) != want).any():
        raise AssertionError(f"column network disagrees with {fn.text}")
    return net


def lower_columns(ctx, out, src, fn: ColumnFn):
    """out[.., j] = fn_j(src[.., j]) for dense tensors whose last extent is the number of column literals."""
    count = len(fn.scales)
    if out.size != src.size or (out.dtype, src.dtype) != ("f32", "i32") or not out.shape or out.shape[-1] != count:
        raise Decline(f"no scalar lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)} body {fn.text} "
                      f"with {count} column literals")
    if out.size:
        columns_net(fn).emit(ctx, out, src, count)


def int_net(fn: ScalarFn) -> Net:
    """The network of an i32 -> f32 body, checked against the source body on the probe inputs."""
    for form in fn.forms:
        if form.exact:
            x = np.concatenate([PROBES, tie_inputs(form.A)])
            want = fn.evaluate(x)
            if all(round_f32(form.A * int(v)) == int(w) for v, w in zip(x, want)):
                net = affine_net(form.A, form.B, 0, True)
                if (net.simulate(x.astype("<i4").view(np.int8).reshape(-1, 4)) != want).any():
                    raise AssertionError(f"readout network disagrees with {fn.text}")
                return net
    want = fn.evaluate(PROBES)
    steps = find_steps(fn.evaluate)
    if steps is not None:
        first = np.array([a for a, _ in steps])
        value = np.array([v for _, v in steps], np.uint32)
        if (value[np.searchsorted(first, PROBES, side="right") - 1] == want).all():
            return steps_net(steps)
    zero = int(fn.evaluate(np.array([0]))[0])
    values = [f32_value(struct.unpack("<I", struct.pack("<f", float(np.float32(int(v)))))[0]) for v in PROBES]
    for form in fn.forms:
        if form.A and not form.exact and all(round_f32(form.A * v + form.B, zero if form.B == 0 else 0) == int(w)
                          for v, w in zip(values, want)):
            net = affine_net(form.A, form.B, zero)
            if (net.simulate(PROBES.astype("<i4").view(np.int8).reshape(-1, 4)) != want).any():
                raise AssertionError(f"affine network disagrees with {fn.text}")
            return net
    raise Decline(f"no lowering for elementwise (i32) -> f32 body {fn.text}: not a single-rounding affine function of "
                  "sitofp and not piecewise constant")


def lower(ctx, out, src, fn: ScalarFn):
    """out[i] = fn(src[i]) for dense tensors of equal element count: i8 or i32 storage to f32."""
    if out.size != src.size or out.dtype != "f32" or src.dtype not in ("i8", "i32") or fn.in_type != src.dtype \
            or fn.out_type != "f32":
        raise Decline(f"no scalar lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)} body {fn.text}")
    if fn.regions and out.size:
        _by_region(ctx, out, src, fn, lower)
    elif out.size:
        net = table_net(fn.evaluate(BYTES)) if src.dtype == "i8" else int_net(fn)
        net.emit(ctx, out, src)


def _by_region(ctx, out, src, fn, route):
    period, runs = fn.regions
    assert out.size % period == 0
    with ctx.k.loop(out.size // period) as i:
        for off, n, part in runs:
            route(ctx, *(replace(t, shape=(n,), base=t.base + (i * period + off) * t.esize) for t in (out, src)), part)


# ---- floating storage: exact scaling ------------------------------------------------------------------------------
def _word_fields(net):
    """(h7 of each byte, exponent field form, low 23 bits form) of the input word."""
    s = [Lin({("x", i): 1}) for i in range(4)]
    h7 = net.layer([v + _SHIFT[6][1] for v in s], scale=1 / 192)
    u = [s[i] - 256 * h7[i] for i in range(2)] + [s[2] - 128 * h7[2]]
    return s, h7, 2 * s[3] - 256 * h7[3] - h7[2], u


def _leading(bits, top):
    """met(condition) = 1 iff the condition on the leading bit of J holds, else <= 0. Conditions: None (true),
    ("leads", k), ("below", k): no bit above k, ("tops", k): k is top or top + 1 and J leads at one of the two."""
    def met(cond):
        if cond is None:
            return Lin(k=1)
        kind, k = cond
        if kind == "tops":
            return bits[top + 1] if k > top else 1 - bits[top + 1]
        return 1 - total(bits[k + 1:]) if kind == "below" else bits[k] - total(bits[k + 1:])
    return met


def scaling_net(A: Fraction) -> Net:
    """RN(x * A) for every f32 word x, A = c or 1 / c with c a finite nonzero f32 value.

    x = sig 2^(max(e, 1) - 150) with a 24-bit sig that is normalized for e >= 1, and J = sig C. Classes:
      e >= 2, normal result: the leading bit of J is top or top + 1, and the result exponent is e plus a constant;
      e >= 2, subnormal result: the last place of J depends on e only, one class per e;
      e <= 1: the exponent is fixed; one class for the subnormal results, one per leading bit above them;
      overflow, infinity, and NaN (the input word with its quiet bit set).
    """
    net = Net(4)
    n, d, unit = _odd(A)
    negative = n < 0
    C, unit, cut_bits = _multiplier(abs(n), d, unit)
    top = C.bit_length() + 22
    M = -(-(top + 2) // 16)
    cut = lambda k: None if cut_bits is None else max(k - cut_bits, 0)
    s, h7, expo, u = _word_fields(net)
    unit1 = unit - 149                                   # J's unit for e <= 1; for larger e it is unit + e - 150
    limit = -126 - unit1                                 # leading bit of J in the first normal binade, e <= 1
    first = max(2, 24 - top - unit)                      # least e >= 2 with only normal results
    # (lowest e, highest e, leading-bit condition, class); condition: None, bit k leads, or no bit above k
    cls = []
    if limit >= 0:
        cls.append((0, 1, ("below", limit), _window(limit - 23, min(limit, top + 1), cut(min(limit, top + 1)))))
    for k in range(max(limit + 1, C.bit_length() - 1), top + 2):
        cls.append((0, 1, ("leads", k), _classify(k, unit1, Fraction(0), cut(k), 0)))
    for e in range(2, min(first, 255)):
        w = 1 - unit - e
        if w <= top + 2:
            cls.append((e, e, None, _window(w, top + 1, cut(top + 1))))
    normal = []
    for k in (top, top + 1):
        last = min(254, 277 - k - unit)                  # greatest e without overflow
        if first <= last:
            c = _classify(k, -k, Fraction(0), cut(k), 0)  # as if the value were in [1, 2)
            c.const += (k + unit - 150) << 23             # the exponent field e is added from the input
            normal.append(len(cls))
            cls.append((first, last, ("tops", k), c))
        if max(last + 1, 2) <= 254:
            cls.append((max(last + 1, 2), 254, ("tops", k), _Class(INF, {}, None)))
    marks = sorted({v for a, b, _, _ in cls for v in (a, b + 1) if v > 0} | {1, 255})
    f = net.flags([expo - v + 1 for v in marks] + [total(u)])
    ge, frac = {0: Lin(k=127), **dict(zip(marks, f))}, f[-1]
    # hidden bit: a flag is {0, 127}, so its weight is divided by 127 modulo the width of J
    sig = u[0] + u[1] * 256 + u[2] * 65536 + ge[1] * ((1 << 23) * pow(127, -1, 1 << 16 * M))
    bits = _wide_bits(net, sig * C, M)
    met = _leading(bits, top)
    sel = net.flags([ge[a] - ge[b + 1] + 127 * met(cond) - 253 for a, b, cond, _ in cls]
                    + [ge[255] - frac - 126, ge[255] + frac - 253])
    rest = 1 << 31 if negative else 0
    classes = [(False, _Class(rest + c.const, c.digits, c.up)) for _, _, _, c in cls]
    classes += [(False, _Class(rest + INF, {}, None)), (False, _Class(0x7FC00000, {}, None))]
    # exponent and payload digits in 0..255, stored less 128 so that the gating weights stay small
    h6 = net.layer([3 * s[2] + _SHIFT[5][1]], scale=1 / 192)[0]
    own = [v + 128 for v in net.layer([expo - 128, u[0] - 128, u[1] - 128, s[2] - 64 * h6 - 128])]
    gated = [(own[0], total([sel[i] for i in normal]), 1 << 23)] if normal else []
    gated += [(own[i + 1], sel[-1], 256 ** i) for i in range(3)]
    _assemble(net, bits, sel, classes, rest, [-h7[3] * 2 ** 31], gated)
    return net


def _window(w, k, cut) -> _Class:
    """RNE(n / 2^w) for n < 2^(k + 1): a result word in the subnormal range or the first normal binade."""
    dg = {}
    for i in range(max(w, 0), k + 1):
        dg.setdefault((i - w) // 8, []).append((i, (i - w) % 8))
    up = None
    if 1 <= w <= k + 2:
        up = ({**{i: 1 for i in range(cut or 0, w - 1)}, w - 1: MAJOR, w: 1}, MAJOR + 1)
        assert len(up[0]) <= MAJOR
        up = ({i: v for i, v in up[0].items() if i <= k}, 0, up[1])
    return _Class(0, dg, up)


def special_net(evaluate) -> Net:
    """f32 -> f32 bodies that are constant on the zeros, the finite values and the infinity of each sign, and
    quiet a NaN input: scaling by 0, inf or nan."""
    net = Net(4)
    s, h7, expo, u = _word_fields(net)
    f = net.flags([expo - 254, total(u), expo + total(u), -h7[3]])
    top, frac, some, neg = f
    sel = net.flags([kind + side - 253 for side in (127 - neg, neg) for kind in (127 - some, some - top, top - frac)]
                    + [top + frac - 253])
    words = evaluate(np.array([z | m for z in (0, 1 << 31) for m in (0, 0x3F800000, INF)], np.uint32))
    h6 = net.layer([3 * s[2] + _SHIFT[5][1]], scale=1 / 192)[0]
    own = [v + 128 for v in net.layer([u[0] - 128, u[1] - 128, s[2] - 64 * h6 - 128])]
    classes = [(False, _Class(int(w), {}, None)) for w in words] + [(False, _Class(0x7FC00000, {}, None))]
    gated = [(v, sel[-1], 256 ** i) for i, v in enumerate(own)] + [(128 - 128 * h7[3] - 128, sel[-1], 1 << 24)]
    _assemble(net, [], sel, classes, 0, [], gated)
    return net


def float_net(fn: ScalarFn) -> Net:
    """The network of an f32 -> f32 scaling body, checked against the source body on the probe words."""
    raw, want = WORDS.view(np.int8).reshape(-1, 4), fn.evaluate(WORDS)
    form = fn.forms[0] if fn.forms else None
    if form is None or form.A == 0:
        net = special_net(fn.evaluate)
    elif form.B == 0:
        net = scaling_net(form.A)
    else:
        net = None
    if net is None or (net.simulate(raw) != want).any():
        raise Decline(f"no lowering for elementwise (f32) -> f32 body {fn.text}: not a scaling by one literal")
    return net


def lower_float(ctx, out, src, fn: ScalarFn):
    """out[i] = fn(src[i]) for f32 storage under the declared semantics of floating data.

    software-spec `floating_storage_arithmetic: declared_quantized_model`: arithmetic by a literal is the
    declared quantized program, except the exact identities x * 1 and x / 1, which keep every bit.
    """
    if out.size != src.size or (out.dtype, src.dtype, fn.in_type, fn.out_type) != ("f32",) * 4:
        raise Decline(f"no scalar lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)} body {fn.text}")
    if fn.regions and out.size:
        _by_region(ctx, out, src, fn, lower_float)
    elif out.size:
        form = fn.forms[0] if fn.forms else None
        if form is None:
            raise Decline(f"no lowering for elementwise (f32) -> f32 body {fn.text}: not affine in the operand")
        offset = "arith.addf" in fn.text or "arith.subf" in fn.text  # a literal offset is arithmetic even when it is 0
        if form.A == 1 and form.B == 0 and not offset:
            float_net(fn).emit(ctx, out, src)
        else:
            quantized_net(form.A, form.B).emit(ctx, out, src)


lower_quantized = lower_float  # the name the linalg route calls


def lower_native(ctx, out, src, fn: ScalarFn):
    """out[i] = fn(src[i]) for an f32 tensor computed from integer storage: IEEE arithmetic, bit for bit."""
    if out.size != src.size or (out.dtype, src.dtype, fn.in_type, fn.out_type) != ("f32",) * 4:
        raise Decline(f"no scalar lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)} body {fn.text}")
    if fn.regions and out.size:
        _by_region(ctx, out, src, fn, lower_native)
    elif out.size:
        float_net(fn).emit(ctx, out, src)



# ---- floating storage: the declared quantized model ---------------------------------------------------------------
DOMAIN = (Fraction(-1), Fraction(1))  # numerical_semantics.calibration_domain


def _declared_scale():
    s = Fraction(1, 1 << 20)
    while DOMAIN[0] < -128 * s or DOMAIN[1] > 127 * s:
        s *= 2
    return s


def declared_quantization():
    """(input scale, output scale) of every tensor of the declared quantized model: 1/64 for both.

    quantized_native_fallback.calibration is declared_observer_domain_only and calibration_domain is one fixed observer
    range, [-1, 1], "for all static recipe tensors; values outside the range clamp at quantization": the result is not
    observed over its own range. scale_policy enclosing_power_of_two is the smallest power of two whose codes
    [-128, 127] contain the range; +1 would need code 128 at 1/128.
    """
    return (_declared_scale(),) * 2


def quantized_words(A, B, s_in, s_out):
    """The f32 word for every input code: exact rational operation, one byte quantization, dequantization."""
    out = []
    for q in range(-128, 128):
        y = min(max(rne((A * q * s_in + B) / s_out), -128), 127)
        out.append(round_f32(y * s_out))
    return out


def quantizer_net(s_in: Fraction):
    """(net, q): q = clamp(RNE(v / s_in), -128, 127) of the f32 word v, NaN -> 0, for a power-of-two scale.

    With exponent field e and p = log2(1 / s_in), |v| / s_in = (128 + m7 + frac) 2^(e - 134 + p): one class per
    exponent whose result is neither 0 nor saturated, rounded by the readout with frac reduced to 0 or 1/2.
    """
    n, d, e = _odd(s_in)
    top = 134 + e  # exponent field of |v| / s_in in [128, 256)
    if n != 1 or d != 1 or not 10 <= top <= 254:
        raise Decline(f"no scalar lowering for f32 quantization at scale {s_in}")
    net = Net(4)
    s = [Lin({("x", i): 1}) for i in range(4)]
    h7 = net.layer([s[2] + _SHIFT[6][1], s[3] + _SHIFT[6][1]], scale=1 / 192)
    low = net.flags([s[0], -s[0], s[1], -s[1]])                      # low 16 mantissa bits nonzero
    field_m7 = s[2] - 128 * h7[0]                                    # b2 & 127
    expo = 2 * s[3] - 256 * h7[1] - h7[0]
    lows = [top - i for i in range(8, 0, -1)]                        # classes: 1/2 <= |v| / s_in < 128
    f = net.flags([expo - v + 1 for v in lows + [top, 255]] + [field_m7 + total(low), -s[3], 1 + h7[1]])
    ge, nan_e, frac, sign = dict(zip(lows + [top], f)), f[-4], f[-3], f[-2:]
    m7 = net.layer([field_m7])[0]
    st = net.layer([total(low)], scale=1 / 170)[0]                   # 127 or 254 -> 1
    on = {v: ge[v] - ge[v + 1] for v in lows}
    neg = -h7[1]
    out = []
    for group in (lows[:4], lows[4:]):
        # RNE((2 (128 + m7) + st) 2^(v - top - 1)) where class and sign match, at one readout scale per group
        g = net.layer([(2 * (128 + m7) + st + 5 * on[v] + 5 * z - 1270) * 2 ** (v - group[0])
                       for z in sign[::-1] for v in group], act=1, scale=2.0 ** (group[0] - top - 1))
        out += g[:4] + [-v for v in g[4:]]
    # saturation: e >= top and not NaN, in units of 127; and |q| = 128 from the last class (m7 = 127, negative)
    over = 2 * ge[top] - nan_e - frac
    sat = net.flags([over + 254 * (1 - neg) - 254, over + 254 * neg - 254])
    more = net.layer([over + 254 * neg - 254], act=1, scale=1 / 170)[0]
    last = net.layer([m7 - 126 + 127 * neg - 127 + on[top - 1] - 127], act=1)[0]
    q = net.layer([total(out) + sat[0] - sat[1] - more - last])[0]
    return net, q


def quantized_net(A, B) -> Net:
    s_in, s_out = declared_quantization()
    net, q = quantizer_net(s_in)
    return table_net(quantized_words(A, B, s_in, s_out), net, q)
