"""Elementwise integer functions of one live operand on the device.

`relu` is the direct form of max(x, 0). `lower_body` takes any scalar body with an integer result:

  one-byte source    the body is evaluated for every input at compile time and becomes a table;
  wider source       the body is compiled over features of the source bytes (`Compiler`). A value of w bits is held
                     as a linear form modulo 2^w, as exact unsigned byte digits, or as bits, all of them linear in
                     int8 features. Sums and literal products act on the first, comparisons and selections on the
                     second, and logic, shifts, truncation and extension on the third; conversions are made on demand.

Every compiled network is checked against direct evaluation of the body on boundary and random inputs.
"""
from __future__ import annotations

import numpy as np

from . import scalarfn as sf
from .errors import Decline
from .isa import f32_bits
from .prims import View
from .scalarfn import Lin, total


def relu(ctx, out, src):
    """out = max(src, 0) for signed i8 or i32 storage; an i8 source may widen to an i32 result."""
    p = ctx.p
    if src.dtype == "i8":
        narrow = out if out.dtype == "i8" else ctx.temp(out.shape, "i8")
        p.accumulate(narrow.view(), [src.view()], act=1)
        if narrow is not out:
            p.accumulate(out.view(), [narrow.view()])
        return
    n = src.size
    raw, dst = src.raw(4), out.raw(4)
    neg = p.temp(n, 5, "i8", "sign")
    # Features per word: bytes b0..b3 and s = [word < 0], a floor division of the top byte by 128:
    # [b3 < 0] = rne((255 - 2 b3) / 512). All five share the readout scale 1/512, so bytes carry weight 512.
    w = np.zeros((4, 5), np.int64)
    for j in range(4):
        w[j, j] = 512
    w[3, 4] = -2
    p.linear(neg, raw, w, bias=[0, 0, 0, 0, 255], scale_bits=f32_bits(1 / 512))
    # With s = 0 a byte is relu(b) - relu(-b - 1) - [b < 0]; with s = 1 every part is zero.
    # [b < 0 and s = 0] = rne(relu(127 - b - 512 s) / 256): 128..255 -> 0.5..0.996 and 0..127 -> below 0.5.
    part = p.temp(n, 12, "i8", "part")
    w = np.zeros((5, 12), np.int64)
    bias = np.zeros(12, np.int64)
    for j in range(4):
        w[j, j], w[4, j] = 2, -1024
        w[j, 4 + j], w[4, 4 + j], bias[4 + j] = -2, -1024, -2
    p.linear(View(part.base, n, 8, 12), neg, w[:, :8], bias[:8], act=1, scale_bits=f32_bits(0.5))
    w = np.zeros((5, 4), np.int64)
    for j in range(4):
        w[j, j], w[4, j] = -2, -1024
    p.linear(View(part.base + 8, n, 4, 12), neg, w, [255] * 4, act=1, scale_bits=f32_bits(1 / 512))
    w = np.zeros((12, 4), np.int64)
    for j in range(4):
        w[j, j], w[4 + j, j], w[8 + j, j] = 1, -1, -1
    p.linear(dst, part, w)


# ---- direct evaluation --------------------------------------------------------------------------------------------
def _trunc_div(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _over(f):  # division by zero is undefined behaviour in the source: any value will do
    return lambda a, b: 0 if b == 0 else f(a, b)


_SIGNED = {"arith.divsi": _over(_trunc_div), "arith.remsi": _over(lambda a, b: a - b * _trunc_div(a, b)),
           "arith.floordivsi": _over(lambda a, b: a // b), "arith.ceildivsi": _over(lambda a, b: -(-a // b))}
_UNSIGNED = {"arith.divui": _over(lambda a, b: a // b), "arith.remui": _over(lambda a, b: a % b),
             "arith.ceildivui": _over(lambda a, b: -(-a // b)), "arith.maxui": max, "arith.minui": min}
_UNARY = {"math.absi": lambda u, w: (1 << w) - u if u >> w - 1 else u, "math.ctpop": lambda u, w: bin(u).count("1"),
          "math.ctlz": lambda u, w: w - u.bit_length(), "math.cttz": lambda u, w: (u & -u).bit_length() - 1 if u else w}
_ROUND = {"math.roundeven": np.rint, "math.floor": np.floor, "math.ceil": np.ceil, "math.trunc": np.trunc,
          "math.absf": np.abs, "math.round": lambda v: np.trunc(v + np.copysign(np.nextafter(np.asarray(.5, v.dtype), 0), v))}
_MINMAX = {"arith.maximumf": np.maximum, "arith.minimumf": np.minimum, "arith.maxnumf": np.fmax, "arith.minnumf": np.fmin}


def _step(op, env):
    """One operation on arrays, in the conventions of scalarfn._step, which evaluates every other operation."""
    n = op.name
    if n in ("arith.shli", "arith.shrui", "arith.shrsi") and sf._width(op.results[0].type) == 1:
        return np.where(env[op.operands[1]] != 0, 0, env[op.operands[0]])   # i1 is 0 / 1; a shift by 1 is poison
    if n not in _SIGNED and n not in _UNSIGNED and n not in _UNARY and n not in _ROUND and n not in _MINMAX \
            and n not in ("arith.fptosi", "arith.fptoui", "arith.maxsi", "arith.minsi"):
        return sf._step(op, env, {})
    a, w = [env[o] for o in op.operands], sf._width(op.results[0].type)
    if n in _ROUND:
        return _ROUND[n](a[0]).astype(a[0].dtype)
    if n in _MINMAX:
        return _MINMAX[n](*a)
    if n in ("arith.fptosi", "arith.fptoui"):  # out of range is poison
        v = [int(x) if np.isfinite(x) else 0 for x in a[0].astype(np.float64)]
        return _store(v, w)
    a = np.broadcast_arrays(*a)
    mask = (1 << w) - 1
    if n in ("arith.maxsi", "arith.minsi"):
        pick = max if (n == "arith.maxsi") == (w > 1) else min   # i1: true is -1
        return _store([pick(int(x), int(y)) for x, y in zip(*a)], w)
    if n in _UNARY:
        return _store([_UNARY[n](int(x) & mask, w) for x in a[0]], w)
    if n in _UNSIGNED:
        return _store([_UNSIGNED[n](int(x) & mask, int(y) & mask) for x, y in zip(*a)], w)
    s = -1 if w == 1 else 1
    return _store([_SIGNED[n](s * int(x), s * int(y)) for x, y in zip(*a)], w)


def _store(values, w):
    v = np.array(values, object)
    return sf._wrap(v, w) if w > 1 else (v & 1).astype(np.int64)


def _evaluate(block, env):
    env = dict(env)
    with np.errstate(all="ignore"):
        for op in block.ops:
            if op.name == "linalg.yield":
                return env[op.operands[0]]
            if len(op.results) != 1 or op.name == "linalg.index":
                raise Decline(f"no integer lowering for {op.name} : ({','.join(str(o.type) for o in op.operands)})")
            env[op.results[0]] = _step(op, env)


# ---- values over features -----------------------------------------------------------------------------------------
class Value:
    """A w-bit value. At least one of: `mod`, a form congruent to it modulo 2^w; `digits`, forms equal to its
    unsigned base-256 digits; `bit`, forms equal to its bits. A literal has const set."""

    def __init__(self, w, mod=None, digits=None, bit=None, const=None):
        self.w, self.mod, self.digits, self.bit, self.const = w, mod, digits, bit, const
        if const is not None:
            self.const = c = const & ((1 << w) - 1)
            self.mod, self.bit = Lin(k=c), [Lin(k=c >> i & 1) for i in range(w)]
            self.digits = [Lin(k=c >> i & 255) for i in range(0, w, 8)]


class Compiler:
    """Builds the network of one body; every method returns values or forms, adding layers when it has to."""

    def __init__(self, width):
        self.net = sf.Net(width // 8)
        h = self.net.shifts([Lin({("x", i): 1}) for i in range(width // 8)])
        self.source = Value(width, bit=[sf._bit(h, i) for i in range(width)])

    def compact(self, forms, limit, offset=0):
        """Equal forms with small coefficients: a form of large total weight becomes one stored feature. The static
        range check of a layer takes every feature as large as 128, so long sums must not be scaled further.
        Each form - offset has int8 values."""
        heavy = [i for i, f in enumerate(forms) if sum(map(abs, f.c.values())) > limit]
        out = list(forms)
        for i, g in zip(heavy, self.net.layer([forms[i] - offset for i in heavy]) if heavy else []):
            out[i] = g + offset
        return out

    # ---- representations
    def bits(self, v):
        if v.bit is None:
            if v.digits is not None and v.w == 1:
                v.bit = v.digits
            elif v.digits is not None:     # floor shifts of digit - 128, whose top bit is inverted
                v.digits = self.compact(v.digits, 600, 128)
                h = self.net.shifts([d - 128 for d in v.digits])
                v.bit = [1 - sf._bit(h, i) if i % 8 == 7 else sf._bit(h, i) for i in range(v.w)]
                if v.w % 8:                # the last digit is below 128: its bits below 7 are unaffected by - 128
                    v.bit = v.bit[:v.w]
            else:
                v.bit = sf._wide_bits(self.net, v.mod, -(-v.w // 16))[:v.w]
        return v.bit

    def digits(self, v):
        if v.digits is None:
            b = self.bits(v)
            v.digits = [total([b[i + j] * (1 << j) for j in range(min(8, v.w - i))]) for i in range(0, v.w, 8)]
        return v.digits

    def exact(self, v):
        """A form equal to the unsigned value."""
        return total([d * 256 ** i for i, d in enumerate(self.digits(v))])

    def mod(self, v):
        if v.mod is None:
            v.mod = self.exact(v)
        return v.mod

    def top(self, v):
        """The sign bit, as a form."""
        if v.bit is None and v.digits is not None and v.w % 8 == 0:
            g, o = sf._SHIFT[6]
            return 1 + self.net.layer([(v.digits[-1] - 128) * g + o], scale=1 / 192)[0]
        return self.bits(v)[-1]

    def signed(self, v):
        """A form equal to the signed value."""
        t = self.top(v)
        return self.exact(v) - t * (1 << v.w)

    # ---- gates: [form >= 1] for forms that never exceed 1
    def unit(self, forms):
        live = [f for f in forms if f.c]
        out = iter(self.net.layer(live, act=1) if live else [])
        return [next(out) if f.c else Lin(k=max(f.k, 0)) for f in forms]

    # ---- operations
    def compare(self, p, a, b):
        """The bit a <p> b."""
        swap = {2: 4, 3: 5, 4: 2, 5: 3, 6: 8, 7: 9, 8: 6, 9: 7}
        if a.const is not None:
            a, b, p = b, a, swap.get(p, p)
        w, sign = a.w, 2 <= p <= 5
        base = p + 4 if sign else p                       # 0 eq, 1 ne, 6 ult, 7 ule, 8 ugt, 9 uge
        flip = lambda v: Lin(k=1 << w - 1) - self.top(v) * (1 << w) if sign else Lin()   # x + 2^(w-1) mod 2^w
        if b.const is not None:
            c = b.const ^ (1 << w - 1 if sign else 0)
            u = list(self.digits(a))
            n, half = len(u), 1 << (w - 1) % 8
            if sign:                                       # the same offset, inside the last digit
                u[-1] = u[-1] + half - self.top(a) * (2 * half)
            f = self.net.flags([x - (c >> 8 * i & 255) + e for i, x in enumerate(u) for e in (0, 1)])
            gt, ge = f[0::2], f[1::2]
            same = [x - y for x, y in zip(ge, gt)]        # {0, 127}: digit i equals the literal's
            # first difference at digit i, or none: at most one of these is 1
            need = ([] if base in (0, 1) else list(range(n))) + ([n] if base in (0, 1, 6, 9) else [])
            r = self.net.layer([(total(same[i + 1:]) + gt[i] if i < n else total(same)) - 127 * (n - 1 - i if i < n else n - 1)
                                for i in need], act=1, scale=1 / 127)
            more, equal = total(r[:n]) if base > 1 else None, r[-1] if n in need else None
        else:
            d = self.exact(a) + flip(a) - self.exact(b) - flip(b) + (1 << w)     # bit w: a >= b
            e = self.bits(Value(w + 1, mod=d))
            equal = self.unit([1 - total(e[:w])])[0] if base in (0, 1, 7, 8) else None
            if base == 9:
                return Value(1, bit=[e[w]])
            if base == 6:
                return Value(1, bit=[1 - e[w]])
            more = e[w] - equal if base > 1 else None
        r = {0: lambda: equal, 1: lambda: 1 - equal, 8: lambda: more, 7: lambda: 1 - more,
             9: lambda: more + equal, 6: lambda: 1 - more - equal}[base]()
        return Value(1, bit=[r])

    def select(self, c, a, b):
        if c.const is not None:
            return a if c.const else b
        c, = self.compact(self.bits(c)[:1], 4)
        if a.const is not None and b.const is not None:
            return Value(a.w, bit=[y + c * (x.k - y.k) for x, y in zip(a.bit, b.bit)])
        parts = [Lin()] * len(range(0, a.w, 8))
        gates = []
        for v, on in ((a, c), (b, 1 - c)):
            for i, d in enumerate(self.digits(v)):
                if v.const is not None or not d.c:
                    parts[i] = parts[i] + on * d.k
                else:
                    gates.append((i, d - 128 + (on - 1) * 256))
        for (i, _), g in zip(gates, self.net.layer([f for _, f in gates]) if gates else []):
            parts[i] = parts[i] + g + 128
        return Value(a.w, digits=parts)

    def logic(self, n, a, b):
        if a.const is not None:
            a, b = b, a
        full = (1 << a.w) - 1
        if b.const == full and n == "arith.xori" and a.bit is None and a.mod is not None:
            return Value(a.w, mod=-1 - a.mod)
        x, y = self.bits(a), self.bits(b)
        both = self.unit([p + q - 1 if q.c and p.c else (p * q.k if not q.c else q * p.k) for p, q in zip(x, y)]) \
            if b.const is None else [p * q.k for p, q in zip(x, y)]
        m = {"arith.andi": (0, 1), "arith.ori": (1, -1), "arith.xori": (1, -2)}[n]
        return Value(a.w, bit=[(p + q) * m[0] + r * m[1] for p, q, r in zip(x, y, both)])

    def shift(self, n, a, b):
        w = a.w
        if b.const is None:                                # an amount of w or more is poison
            for i in range(max((w - 1).bit_length(), 1)):
                a = self.select(Value(1, bit=[self.bits(b)[i]]), self.shift(n, a, Value(w, const=1 << i)), a)
            return a
        k = min(b.const, w)
        if n == "arith.shli":
            return Value(w, mod=None if a.mod is None else a.mod * (1 << k), bit=None if a.mod is not None and a.bit is None
                         else [Lin()] * k + self.bits(a)[:w - k])
        x = self.bits(a)
        return Value(w, bit=x[k:] + [x[-1] if n == "arith.shrsi" else Lin()] * k)

    def product(self, a, b):
        """Literal factor: linear. Otherwise the digits of one factor gated by the bits of the other."""
        if a.const is not None:
            a, b = b, a
        if b.const is not None:
            return Value(a.w, mod=self.mod(a) * b.const)
        x, y = self.compact(self.bits(a), 16), self.compact(self.digits(b), 600, 128)
        at = [(i, j) for i in range(a.w) if x[i].c or x[i].k for j in range(len(y)) if i + 8 * j < a.w]
        g = self.net.layer([y[j] - 128 + (x[i] - 1) * 256 for i, j in at])
        return Value(a.w, mod=total([(q + 128) * (1 << i + 8 * j) for q, (i, j) in zip(g, at)]))

    def floor_div(self, n, top, d):
        """floor(n / d) as a form, for a form 0 <= n <= top and a literal d > 0."""
        if d == 1:
            return n
        size = top.bit_length()
        s = size + (d - 1).bit_length()
        m = -(-(1 << s) // d)                              # 0 <= n (m d - 2^s) < 2^size d <= 2^s: the floor is exact
        width = (top * m).bit_length()
        b = sf._wide_bits(self.net, n * m, -(-width // 16))[:width]
        return total([q * (1 << i) for i, q in enumerate(b[s:])])

    def divide(self, n, a, b):
        w, kind = a.w, n.split(".")[1]
        rem, unsigned = kind.startswith("rem"), kind.endswith("ui")
        if unsigned:
            d, x, top = b.const, self.exact(a), (1 << w) - 1
            q = self.floor_div(x + d - 1, top + d - 1, d) if kind == "ceildivui" else self.floor_div(x, top, d)
        else:
            d = b.const - (1 << w) if b.const >> w - 1 else b.const
            x, m, r = self.signed(a), abs(d), {"ceildivsi": "ceil", "floordivsi": "floor"}.get(kind, "zero")
            if d < 0 and r != "zero":                      # floor(x / d) = -ceil(x / |d|) and conversely
                r = "ceil" if r == "floor" else "floor"
            up = {"zero": self.top(a) * (m - 1), "ceil": Lin(k=m - 1), "floor": Lin()}[r]
            k = -(-(1 << w - 1) // m)                      # x + k m >= 0
            q = self.floor_div(x + up + k * m, (1 << w - 1) - 1 + m - 1 + k * m, m) - k
            q = -q if d < 0 else q
        return Value(w, mod=x - q * d if rem else q)

    def extend(self, a, w, signed):
        b = self.bits(a)
        return Value(w, bit=b + [b[-1] if signed else Lin()] * (w - a.w))

    def truncate(self, a, w):
        if w % 8 or a.mod is None and a.digits is None:
            return Value(w, bit=self.bits(a)[:w])
        return Value(w, mod=a.mod, digits=a.digits[:w // 8] if a.digits is not None else None,
                     bit=None if a.bit is None else a.bit[:w])

    def apply(self, op, a, w):
        """The value of `op` on operands that are not all literals."""
        n = op.name
        get = lambda key: op.properties.get(key, op.attributes.get(key))
        if n == "arith.addi":
            return Value(w, mod=self.mod(a[0]) + self.mod(a[1]))
        if n == "arith.subi":
            return Value(w, mod=self.mod(a[0]) - self.mod(a[1]))
        if n == "arith.muli":
            return self.product(*a)
        if n in ("arith.andi", "arith.ori", "arith.xori"):
            return self.logic(n, *a)
        if n in ("arith.shli", "arith.shrui", "arith.shrsi"):
            return self.shift(n, *a)
        if n == "arith.cmpi":
            return self.compare(get("predicate").value.data, *a)
        if n == "arith.select" and str(op.operands[0].type) == "i1":
            return self.select(*a)
        if n in ("arith.maxsi", "arith.minsi", "arith.maxui", "arith.minui"):
            p = {"maxsi": 5, "minsi": 3, "maxui": 9, "minui": 7}[n[6:]]
            return self.select(self.compare(p, *a), *a)
        if n in _SIGNED or n in _UNSIGNED:
            if a[1].const:
                return self.divide(n, *a)
            return None
        if n == "arith.bitcast" and a[0].w == w or n == "arith.index_cast" and a[0].w == w:
            return a[0]
        if n in ("arith.extsi", "arith.extui") or n in ("arith.index_cast", "arith.index_castui") and w > a[0].w:
            return self.extend(a[0], w, n in ("arith.extsi", "arith.index_cast"))
        if n in ("arith.trunci", "arith.index_cast", "arith.index_castui"):
            return self.truncate(a[0], w)
        if n == "math.absi":
            return self.select(Value(1, bit=[self.top(a[0])]), Value(w, mod=-self.mod(a[0])), a[0])
        if n == "math.ctpop":
            return Value(w, mod=total(self.bits(a[0])))
        if n in ("math.ctlz", "math.cttz"):
            b = self.bits(a[0]) if n == "math.ctlz" else self.bits(a[0])[::-1]
            return Value(w, mod=total(self.unit([1 - total(b[i:]) for i in range(w)])))
        return None

    # ---- result
    def write(self, v):
        """Store v: one byte 0 / 1 for i1, otherwise its little-endian bytes."""
        net = self.net
        if v.w == 1:
            net.layer([self.bits(v)[0]], dst="y")
        elif v.w == 32:
            net.word(self.mod(v))
        elif v.w == 8:
            b = net.lanes(self.mod(v), 1, [0])
            net.layer([Lin({(b, 0): 1})], dst="y")
        else:
            M = v.w // 16
            slots = [l for m in range(M) for l in (2 * m, None, 2 * m + 1, None, None)]
            b = net.lanes(self.mod(v), 2 * M, slots)
            for m in range(M):
                at = 20 * m
                net.sum((b, at + 12), [(b, at), (b, at + 7)] + ([(b, at - 6)] if m else []))
            net.layer([Lin({(b, 20 * m + 12 + i): 1}) for m in range(M) for i in (0, 1)], dst="y")


def _signature(block, arg_index, literals):
    names, text = {a: f"%{i}" for i, a in enumerate(block.args)}, []
    for op in block.ops:
        for r in op.results:
            names[r] = f"%{len(names)}"
        p = op.properties.get("value", op.properties.get("predicate"))
        text.append(f"{' '.join(names[r] + ' = ' for r in op.results)}{op.name}({', '.join(names[o] for o in op.operands)}"
                    f"{'' if p is None else ' ' + str(getattr(getattr(p, 'value', p), 'data', p))})"
                    f" : {','.join(str(r.type) for r in op.results)}")
    return f"({', '.join(f'{names[a]}: {a.type}' for a in block.args)}) live {arg_index} literals {literals} [{'; '.join(text)}]"


def body_net(block, arg_index, literals, in_type, out_type):
    """(network, evaluate) of a body with one live integer argument."""
    args, last = list(block.args), list(block.ops)[-1]
    live, why = args[arg_index], _signature(block, arg_index, literals)
    if last.name != "linalg.yield" or len(last.operands) != 1 or str(last.operands[0].type) != out_type \
            or str(live.type) != in_type or in_type not in STORED or out_type not in STORED:
        raise Decline(f"no integer lowering for ({in_type}) -> {out_type} body {why}")
    fixed = {args[i]: sf._constant(v, sf._width(args[i].type)) for i, v in literals.items()}
    read = {o for op in block.ops for o in op.operands}
    if any(a in read and a is not live and a not in fixed for a in args):
        raise Decline(f"no integer lowering for a body reading a second live operand: {why}")
    w, bytes_out = STORED[in_type], max(STORED[out_type] // 8, 1)

    def evaluate(x):
        return np.broadcast_to(_evaluate(block, {**fixed, live: np.asarray(x, np.int64)}), np.shape(x)).astype(np.int64)

    try:
        if w <= 8:
            x = np.arange(-128, 128) if w == 8 else (np.arange(-128, 128) > 0).astype(np.int64)
            return _byte_table(evaluate(x), bytes_out), evaluate
        return _compile(block, live, fixed, w, evaluate), evaluate
    except Decline as e:
        raise Decline(f"no integer lowering for ({in_type}) -> {out_type} body {why}: {e}") from None


STORED = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}


def _byte_table(values, count):
    """values[v + 128] for the stored byte v: thermometer flags, then one wrapping byte per raw lane."""
    net, x = sf.Net(1), Lin({("x", 0): 1})
    words = [int(v) & ((1 << 8 * count) - 1) for v in values]
    at = [v for v in range(-127, 128) if words[v + 128] != words[v + 127]]
    flags = net.flags([x - t + 1 for t in at]) if at else []
    byte = lambda v, b: words[v + 128] >> 8 * b & 255
    lanes = net.layer([total([f * sf.digits((byte(t, b) - byte(t - 1, b)) * 127, 1)[0] for f, t in zip(flags, at)]
                             + [Lin(k=byte(-128, b))]) for b in range(count)], wide=True)   # 127 * 127 = 1 mod 256
    net.layer([Lin({(lanes, 4 * b): 1}) for b in range(count)], dst="y")
    return net


def _compile(block, live, fixed, w, evaluate):
    c = Compiler(w)
    known = {live: c.source}

    def value(v):
        """Demand-driven: only operations the result depends on add layers."""
        if v in known:
            return known[v]
        width, args = sf._width(v.type), []
        if v in fixed:
            a = fixed[v]
        else:
            op = v.owner
            typed = f"operation {op.name} : ({', '.join(str(o.type) for o in op.operands)}) -> {v.type}"
            if len(op.results) != 1 or op.regions or op.name == "linalg.index":
                raise Decline(typed)
            args = [value(o) for o in op.operands]
            if all(isinstance(q, np.ndarray) or q.const is not None for q in args):   # floats are always literal here
                with np.errstate(all="ignore"):
                    a = _step(op, {o: q if isinstance(q, np.ndarray) else _store([q.const], q.w)
                                   for o, q in zip(op.operands, args)})
            else:
                integer = isinstance(width, int) and not any(isinstance(q, np.ndarray) for q in args)
                a = c.apply(op, args, width) if integer else None
                if a is None:
                    raise Decline(typed)
                known[v] = a
                return a
        known[v] = Value(width, const=int(a.reshape(-1)[0])) if isinstance(width, int) else a
        return known[v]

    c.write(value(list(block.ops)[-1].operands[0]))
    x = probe_inputs(w, block, fixed)
    want = _bytes(evaluate(x), c.net.width["y"])
    if (_bytes(c.net.simulate(_bytes(x, w // 8)), c.net.width["y"]) != want).any():
        raise AssertionError(f"integer network disagrees with its body {_signature(block, 0, {})}")
    return c.net


def _bytes(v, n):
    """[len x n] storage bytes of integers (or of the simulator's result)."""
    v = np.asarray(v)
    if v.ndim == 2:
        return v
    if v.dtype != np.int64:
        v = v.astype(np.int64)
    return np.ascontiguousarray(v).view(np.int8).reshape(len(v), 8)[:, :n]


def probe_inputs(w, block=None, fixed=(), count=1500):
    """Powers of two, extremes and body literals, each with neighbours and negated, and random values of every size."""
    marks = {0, 1 << w - 1, (1 << w - 1) - 1} | {1 << i for i in range(w)}
    if block is not None:
        for a in [_step(op, {}) for op in block.ops if op.name == "arith.constant"] + list(dict(fixed).values()):
            if a.dtype.kind != "f":
                marks.add(int(a.reshape(-1)[0]))
    marks = {s * m + d for m in marks for s in (1, -1) for d in range(-2, 3)}
    rng = np.random.default_rng(w)
    near = np.array([((m + (1 << w - 1)) & ((1 << w) - 1)) - (1 << w - 1) for m in marks], object).astype(np.int64)
    r = rng.integers(-1 << w - 1, 1 << w - 1, count, dtype=np.int64)
    return np.concatenate([near, r, r >> rng.integers(0, w, count)])


def lower_body(ctx, out, src, block, arg_index, literals):
    """out[i] = body(src[i]) for dense tensors of equal element count and integer storage (i1 as bytes 0 / 1).

    `arg_index` is the live block argument and `literals` maps the others the body reads to Python numbers.
    """
    if out.size != src.size:
        raise Decline(f"no integer lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)}")
    net, _ = body_net(block, arg_index, literals, src.dtype, out.dtype)
    if out.size:
        net.emit(ctx, out, src)
