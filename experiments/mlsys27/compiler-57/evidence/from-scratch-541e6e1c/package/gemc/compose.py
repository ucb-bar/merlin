"""Fused chains: contraction -> seed / integer extension -> readout, scaled operand sums, shared inputs.

A function is read as one scalar expression per result element: elementwise generics are inlined into each
other, so the split of a chain into generics does not matter. An expression is a nested tuple
  ("arg", i, kind, type) | ("lit", i, kind, type)    a tensor element; kind: full | col (last index) | one
  ("const", value, type) | ("mac", i)                a scalar literal | an element of contraction i
  (operation name, type, operand, ...)
and the chain is matched on those expressions. Whatever does not match returns None from `try_lower`.

Dataflow policy. A lone contraction -> i8 readout (no seed, extension or sibling) with K > 16 runs output
stationary when literal weights prove every 20-bit partial sum over all int8 inputs. With K >= OS_K = 4096 and
no such proof (runtime weights, or a literal interval outside [-2^19, 2^19 - 1]) it is declined; below OS_K it
runs weight stationary. The source carries no dataflow marker: the 4096 threshold is a policy fitted to the
public capsules (os_constant, os_bound_outside, os_runtime), not a hardware limit, and a weight-stationary
schedule would compute the declined programs exactly.

Store widths. An i8 readout with one gain for the whole tensor stores 16 rows x up to 64 columns per command
(16-column blocks stacked every 16 accumulator rows). A gain that varies by column stores one 16-column block
at a time under its own CONFIG_ST. Full i32 stores are at most 16 columns.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, FloatAttr, IntegerAttr
from xdsl.ir import BlockArgument
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr

from . import isa
from .errors import Decline
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW, GARBAGE, SPAD_ROWS, f32_bits
from .kir import Expr
from .prims import View

ACC_TILES = isa.ACC_ROWS // DIM
MESH_MIN, MESH_MAX = -(1 << (isa.MESH_BITS - 1)), (1 << (isa.MESH_BITS - 1)) - 1
MAX_K = 131071  # contraction_k_extension.shape_bounds
OS_K = SPAD_ROWS // 4  # the dataflow policy above
WIDE = 4 * DIM  # columns of one i8 accumulator load or tensor-gain store
# software-spec.yaml caps MVOUT at 16 columns (maximum_mvout_columns) on both operand-sum rows, while the
# capsules list one store per 16 rows of up to 33 columns. This follows the capsules; DIM follows the row.
SUM_STORE = WIDE


class _NotAChain(Exception):
    pass


def _type(t):
    return str(t.get_element_type()) if hasattr(t, "get_element_type") else str(t)


def _shape(v):
    return tuple(v.type.get_shape())


def _round16(n):
    return -(-n // DIM) * DIM


# ---- reading ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Mac:
    lhs: tuple      # ("arg" | "lit", index)
    weight: tuple
    init: tuple     # i32 expression
    M: int
    K: int
    N: int


_SCALAR = {"arith.extsi", "arith.sitofp", "arith.fptosi", "arith.addi", "arith.subi", "arith.muli", "arith.maxsi",
           "arith.minsi", "arith.addf", "arith.subf", "arith.mulf", "arith.maximumf", "arith.minimumf",
           "math.roundeven"}


class _Reader:
    def __init__(self, func):
        self.block = func.body.block
        self.lits, self.macs, self.memo = [], [], {}

    def results(self):
        ret = self.block.last_op
        if ret is None or ret.name != "func.return" or not ret.operands:
            raise _NotAChain
        return [self.tensor(v) for v in ret.operands]

    def tensor(self, v):
        """The expression of an element of v at its own index."""
        if v not in self.memo:
            self.memo[v] = self._tensor(v)
        return self.memo[v]

    def _tensor(self, v):
        if not hasattr(v.type, "get_shape") or any(d < 0 for d in _shape(v)):
            raise _NotAChain
        if isinstance(v, BlockArgument):
            return ("arg", v.index, "full", _type(v.type))
        op = v.owner
        if op.name == "arith.constant":
            return self.literal(op.value, "full")
        if op.name == "linalg.fill":
            return self.scalar_constant(op.operands[0])
        if op.name == "linalg.generic":
            kinds = [k.data.value for k in op.iterator_types.data]
            if all(k == "parallel" for k in kinds):
                return self.elementwise(op)
            return self.contraction(op) if "arith.muli" in [o.name for o in op.body.block.ops] else self.window(op)
        raise _NotAChain

    @staticmethod
    def scalar_constant(v):
        a = getattr(v.owner, "value", None) if not isinstance(v, BlockArgument) else None
        if isinstance(a, IntegerAttr):
            return ("const", int(a.value.data), _type(v.type))
        if isinstance(a, FloatAttr):
            return ("const", float(np.float32(a.value.data)), _type(v.type))
        raise _NotAChain

    def literal(self, attr, kind):
        t = _type(attr.type) if isinstance(attr, DenseIntOrFPElementsAttr) else None
        dt = {"i8": np.int8, "i32": np.int32, "f32": np.float32}.get(t)
        if dt is None:
            raise _NotAChain
        a = np.array(attr.get_values(), dtype=np.float32 if t == "f32" else np.int64).astype(dt)
        shape = tuple(attr.type.get_shape())
        a = np.full(shape, a[0], dt) if a.size == 1 else a.reshape(shape)
        if a.size and (a == a.flat[0]).all() and t != "i8":
            return ("const", a.flat[0].item(), t)
        self.lits.append(a)
        return ("lit", len(self.lits) - 1, kind, t)

    def elementwise(self, op):
        maps = [m.data for m in op.indexing_maps.data]
        rank = maps[-1].num_dims
        dims = [AffineDimExpr(i) for i in range(rank)]
        if len(op.results) != 1 or list(maps[-1].results) != dims:
            raise _NotAChain
        shape, env, args = _shape(op.results[0]), {}, op.body.block.args
        for v, m, a in zip(op.operands, maps, args):
            if a.first_use is None:
                continue
            res = list(m.results)
            if res == dims and _shape(v) == shape:
                env[a] = self.tensor(v)
                continue
            if rank > 1 and res == dims[-1:] and _shape(v) == shape[-1:]:
                kind = "col"
            elif all(isinstance(e, AffineConstantExpr) and e.value == 0 for e in res) and np.prod(_shape(v)) == 1:
                kind = "one"
            else:
                raise _NotAChain
            if isinstance(v, BlockArgument):
                env[a] = ("arg", v.index, kind, _type(v.type))
            elif v.owner.name == "arith.constant":
                env[a] = self.literal(v.owner.value, kind)
            else:
                raise _NotAChain
        return self.body(op, env)

    def body(self, op, env):
        for o in op.body.block.ops:
            if o.name == "linalg.yield":
                return self.use(o.operands[0], env)
            if o.name == "arith.constant":
                env[o.results[0]] = self.scalar_constant(o.results[0])
            elif o.name in _SCALAR:
                env[o.results[0]] = (o.name, _type(o.results[0].type), *(self.use(x, env) for x in o.operands))
            else:
                raise _NotAChain
        raise _NotAChain

    def use(self, v, env):
        return env[v] if v in env else self.scalar_constant(v)

    def operand(self, v):
        if len(_shape(v)) != 2 or _type(v.type) != "i8":
            raise _NotAChain
        if isinstance(v, BlockArgument):
            return ("arg", v.index)
        if v.owner.name != "arith.constant":
            raise _NotAChain
        return self.literal(v.owner.value, "full")[:2]

    def contraction(self, op):
        """sum over k of sext(A[m, k]) * sext(W[k, n]) + init[m, n]"""
        maps = [m.data for m in op.indexing_maps.data]
        kinds = [k.data.value for k in op.iterator_types.data]
        if len(op.operands) != 3 or len(op.results) != 1 or sorted(kinds) != ["parallel", "parallel", "reduction"]:
            raise _NotAChain
        if not all(isinstance(e, AffineDimExpr) for m in maps for e in m.results):
            raise _NotAChain
        x, y, out = (tuple(e.position for e in m.results) for m in maps)
        red = kinds.index("reduction")
        if len(out) != 2 or red in out or out[0] == out[1]:
            raise _NotAChain
        a, b = op.operands[0], op.operands[1]
        if (x, y) == ((red, out[1]), (out[0], red)):
            a, b = b, a
        elif (x, y) != ((out[0], red), (red, out[1])):
            raise _NotAChain
        s = [("in", i, "i8") for i in range(2)]
        e = self.body(op, dict(zip(op.body.block.args, (*s, ("dest",)))))
        prod = [("arith.muli", "i32", *(("arith.extsi", "i32", q) for q in o)) for o in (s, s[::-1])]
        if e not in [("arith.addi", "i32", *o) for p in prod for o in ((p, ("dest",)), (("dest",), p))]:
            raise _NotAChain
        (M, K), N = _shape(a), _shape(b)[1]
        self.macs.append(Mac(self.operand(a), self.operand(b), self.tensor(op.operands[2]), M, K, N))
        return ("mac", len(self.macs) - 1)

    def window(self, op):
        """A windowed maximum of a readout is a chain, and one the declared contract refuses."""
        m = op.indexing_maps.data[0].data
        args, last = op.body.block.args, op.body.block.last_op
        body = [o for o in op.body.block.ops if o is not last]
        if (len(body) != 1 or body[0].name != "arith.maxsi" or set(body[0].operands) != {args[0], args[-1]}
                or all(isinstance(e, AffineDimExpr) for e in m.results)):
            raise _NotAChain
        src, padded = op.operands[0], False
        while not isinstance(src, BlockArgument) and src.owner.name in (
                "tensor.expand_shape", "tensor.collapse_shape", "tensor.pad"):
            padded |= src.owner.name == "tensor.pad"
            src = src.owner.operands[0]
        acc = _readout(self.tensor(src))[0]
        fused = acc[0] == "mac" or acc[0] == "arith.addi"
        why = ["max reduction is outside the declared contraction readout chain"] if fused else []
        why += ["pool_window and pool_stride lack derived register bounds"]
        why += ["the pooled-store pad value is not derived"] if padded else []
        raise Decline(f"max pool over the f32 readout of {'a contraction' if fused else 'an int8 tensor'}, "
                      f"{op.operands[0].type} -> {op.results[0].type} by {m}: " + "; ".join(why))


# ---- matching ---------------------------------------------------------------------------------------------
def _with_const(e, name):
    """(other operand, constant) of a commutative operation, or None."""
    if e[0] == name:
        for x, c in ((e[2], e[3]), (e[3], e[2])):
            if c[0] == "const":
                return x, c[1]
    return None


def _is_gain(e):
    return e[-1] == "f32" and (e[0] == "const" or (e[0], e[2]) in (("lit", "col"), ("arg", "one")))


def _readout(e):
    """(accumulator expression, relu, gain expression) of sat8(rne(f32(relu?(acc)) * gain))."""
    if e[0] != "arith.fptosi" or e[1] != "i8":
        raise _NotAChain
    x, lo, hi, rounded = e[2], -np.inf, np.inf, False
    while True:
        up, down = _with_const(x, "arith.maximumf"), _with_const(x, "arith.minimumf")
        if up:
            x, lo = up[0], max(lo, up[1])
        elif down:
            x, hi = down[0], min(hi, down[1])
        elif x[0] == "math.roundeven":
            x, rounded = x[2], True
        else:
            break
    if not rounded or hi != 127 or lo not in (-128, 0):
        raise _NotAChain
    gain = ("const", 1.0, "f32")
    if x[0] == "arith.mulf":
        x, gain = (x[2], x[3]) if _is_gain(x[3]) else (x[3], x[2])
        if not _is_gain(gain):
            raise _NotAChain
    relu = _with_const(x, "arith.maximumf")
    if relu:
        if relu[1] != 0:
            raise _NotAChain
        x = relu[0]
    if x[0] != "arith.sitofp":
        raise _NotAChain
    acc = x[2]
    clip = _with_const(acc, "arith.maxsi")
    if clip and clip[1] == 0:
        acc, relu = clip[0], True
    if lo == 0 and not relu:  # sat to [0, 127] is the relu only under a known nonnegative gain
        if gain[0] != "const" or gain[1] < 0:
            raise _NotAChain
        relu = True
    return acc, int(bool(relu)), gain


def _linear(e, k=1, terms=None):
    """Integer expression as {atom: coefficient}; the atom None is the constant 1."""
    terms = {} if terms is None else terms
    c = _with_const(e, "arith.muli")
    if e[0] == "const":
        terms[None] = terms.get(None, 0) + k * e[1]
    elif e[0] in ("arith.addi", "arith.subi"):
        _linear(e[2], k, terms)
        _linear(e[3], -k if e[0] == "arith.subi" else k, terms)
    elif c:
        _linear(c[0], k * c[1], terms)
    else:
        terms[e] = terms.get(e, 0) + k
    return {a: v for a, v in terms.items() if v}


def _i8_leaf(e):
    return e[0] in ("arg", "lit") and e[2:] == ("full", "i8")


def _scaled_leaf(e):
    """(leaf, scale) of sitofp(i8 leaf) [* constant]."""
    s = _with_const(e, "arith.mulf") or (e, 1.0)
    if s[0][0] == "arith.sitofp" and _i8_leaf(s[0][2]):
        return s[0][2], s[1]
    raise _NotAChain


def _rounded(e):
    """x of fptosi_i32(roundeven(x)); a missing rounding is reported."""
    if e[0] != "arith.fptosi" or e[1] != "i32":
        raise _NotAChain
    return (e[2][2], True) if e[2][0] == "math.roundeven" else (e[2], False)


@dataclass(frozen=True)
class Chain:
    mac: int
    seeds: tuple  # i32 leaves / constants
    exts: tuple   # (int8 leaf, integer coefficient)


def _chain(e, macs):
    terms = _linear(e)
    found = [a for a in terms if a and a[0] == "mac"]
    if len(found) != 1 or terms.pop(found[0]) != 1:
        raise _NotAChain
    for a, c in _linear(macs[found[0][1]].init).items():
        terms[a] = terms.get(a, 0) + c
    seeds, exts = [], []
    for a, c in terms.items():
        if a is None:
            seeds.append(("const", c, "i32"))
        elif a[0] in ("arg", "lit") and a[3] == "i32" and a[2] in ("full", "col") and c == 1:
            seeds.append(a)
        elif a[0] == "arith.extsi" and _i8_leaf(a[2]):
            exts.append((a[2], c))
        else:
            x, rne = _rounded(a)
            leaf, s = _scaled_leaf(x)
            if s != int(s) if np.isfinite(s) else True:
                raise Decline(f"K-extension coefficient must be an exact integer: accumulator + "
                              f"{'rne' if rne else 'trunc'}({s!r} * R), R {leaf[3]}, rounds before the readout")
            if abs(s) * 128 > 1 << 24:
                raise _NotAChain
            exts.append((leaf, c * int(s)))
    return Chain(found[0][1], tuple(seeds), tuple(exts))


# ---- scalar evaluation (operand-sum proofs) ---------------------------------------------------------------
def _eval(e, env):
    if e in env:
        return env[e]
    if e[0] == "const":
        return np.float32(e[1]) if e[2] == "f32" else np.int64(e[1])
    a = [_eval(x, env) for x in e[2:]]
    name = e[0]
    if name == "arith.fptosi":
        return np.asarray(a[0]).astype(np.int64)
    if name == "arith.sitofp":
        return np.asarray(a[0]).astype(np.float32)
    if name == "arith.extsi":
        return a[0]
    if name == "math.roundeven":
        return np.rint(a[0])
    f = {"addi": np.add, "addf": np.add, "subi": np.subtract, "subf": np.subtract, "muli": np.multiply,
         "mulf": np.multiply, "maxsi": np.maximum, "maximumf": np.maximum, "minsi": np.minimum,
         "minimumf": np.minimum}[name.split(".")[1]]
    return f(a[0], a[1])


def _device_readout(acc, relu, g):
    return np.clip(np.rint((np.maximum(acc, 0) if relu else acc).astype(np.float32) * np.float32(g)), -128, 127)


_A, _B = (x.reshape(-1).astype(np.int64) for x in np.meshgrid(np.arange(-128, 128), np.arange(-128, 128)))
_PROBE = np.random.default_rng(0).integers(0, 65536, 2048)


# ---- emission ---------------------------------------------------------------------------------------------
@dataclass
class Exit:
    dst: object            # Tensor
    relu: int = 0
    gain: tuple | None = None  # None: the raw i32 accumulator


class _Emit:
    def __init__(self, ctx, args, reader):
        self.ctx, self.k, self.p, self.args, self.r = ctx, ctx.k, ctx.p, args, reader
        self._lit, self._scalar, self._ld = {}, {}, {}

    # ---- operands ---------------------------------------------------------------------------------------
    def view(self, leaf, rows=None, cols=None):
        if leaf[0] == "const":
            return self.p.splat(leaf[1], rows, cols)
        if leaf[0] == "arg":
            t = self.args[leaf[1]]
        else:
            t = self._lit.get(leaf[1])
            if t is None:
                t = self._lit[leaf[1]] = self.ctx.literal(self.r.lits[leaf[1]])
        return t.view() if leaf[2:3] != ("col",) else replace(t.view(), rows=rows, stride=0)

    def bits(self, gain, col):
        """Scale bits of a gain at one column: an integer, or the runtime scale word."""
        if gain is None:
            return isa.ONE
        if gain[0] == "arg":
            if gain[1] not in self._scalar:
                self._scalar[gain[1]] = self.k.scalar(self.args[gain[1]].base)
            return self._scalar[gain[1]]
        return f32_bits(gain[1] if gain[0] == "const" else float(self.r.lits[gain[1]][col]))

    def check(self, gain, relu):
        if gain is None or gain[0] == "arg":
            return
        g = np.float32(gain[1]) if gain[0] == "const" else self.r.lits[gain[1]]
        if not np.isfinite(g).all():
            raise Decline("readout gain is not a finite f32")
        if relu and (np.asarray(g) < 0).any():
            raise Decline("relu before a negative readout gain: activation before scale requires a nonnegative multiplier")

    def runs(self, cols, gains):
        """Maximal column ranges over which every gain is one scalar."""
        tables = [self.r.lits[g[1]] for g in gains if g is not None and g[0] == "lit"]
        cuts = [c for c in range(1, cols) if any(t[c] != t[c - 1] for t in tables)]
        return list(zip([0, *cuts], [*cuts, cols]))

    @staticmethod
    def store_columns(ex, wide=WIDE):
        """Columns per store: full i32 and column-varying gains one block, one tensor-wide gain several."""
        return DIM if ex.gain is None or ex.gain[0] == "lit" else wide

    def config_st(self, ex, col):
        self.k.config_st(ex.dst.view().stride, self.bits(ex.gain, col), ex.relu)

    # ---- contraction chains -----------------------------------------------------------------------------
    def contractions(self, jobs):
        """jobs: [(Chain, [Exit])] over one left operand, which is loaded once and stays resident."""
        k, macs = self.k, self.r.macs
        mac = macs[jobs[0][0].mac]
        A, M, K, Kp = self.view(mac.lhs), mac.M, mac.K, _round16(mac.K)
        if self.output_stationary(jobs):
            return
        for chain, _ in jobs:
            digits = sum(self.digits(c)[0][1] + len(self.digits(c)) - 1 for _, c in chain.exts)
            if chain.exts and K + digits * macs[chain.mac].N > MAX_K:
                raise Decline(f"K-extension of {K} + {digits} digits * {macs[chain.mac].N} columns exceeds K {MAX_K}")

        def scratch(strips, job):  # rows beside the resident left operand, for one column tile of weights
            N = macs[job[0].mac].N
            return Kp + sum(strips * _round16(N) + len(self.digits(c)) * 2 * _round16(N) for _, c in job[0].exts)
        strips = -(-M // DIM)
        while strips and strips * Kp + max(scratch(strips, j) for j in jobs) > SPAD_ROWS:
            strips -= 1
        if not strips:
            return self.streamed(A, jobs)
        self.p.sync()
        for m0, nm in k.tiles(M, strips * DIM):
            k.config_ld(A.stride)
            for r, nr in k.tiles(nm, DIM):
                for kk, nk in k.tiles(K, 4 * DIM):
                    k.mvin(A.at(m0 + r, kk), r * (Kp // DIM) + kk, nr, nk)
            for job in jobs:
                base = strips * Kp
                self.job(job, K, m0, nm, strips, base, SPAD_ROWS - base - scratch(strips, job) + Kp)
        self.p._dirty = True

    @staticmethod
    def digits(c):
        """Additive int8 digits of c as [(digit, repetitions)], every |digit| <= 127."""
        s, q, r = (1 if c > 0 else -1), abs(c) // 127, abs(c) % 127
        return [(s * d, n) for d, n in ((127, q), (r, 1)) if d and n]

    def job(self, job, K, m0, nm, strips, base, room):
        """One contraction with the left operand resident at row 0; `room` rows hold weight tiles."""
        k, (chain, exits) = self.k, job
        mac = self.r.macs[chain.mac]
        M, N, Kp, Np = mac.M, mac.N, _round16(K), _round16(mac.N)
        W, seeds = self.view(mac.weight), [self.view(s, M, N) for s in chain.seeds]
        wide = min(4, _round16(N) // DIM)  # accumulator column blocks of one tile row
        fit = min(wide, room // Kp)        # column tiles of weights resident together
        batch = ACC_TILES // wide * DIM  # rows whose accumulator tiles are live together
        w_base, exts = base, []
        top = SPAD_ROWS
        runs = self.runs(N, [e.gain for e in exits])
        below = _round16(max(lo + (hi - lo - 1) // DIM * DIM for lo, hi in runs))
        if chain.exts:  # identity rows no compute read may still be marked as loaded
            k.fence()
        for leaf, c in chain.exts:  # [.. | R] @ [.. ; d * I]: R strips, then one shifted identity per digit, so all N columns
            # of R enter every output tile (K' = K + digits * N)
            top -= strips * Np
            R, r_base = self.view(leaf), top
            k.config_ld(R.stride)
            for r, nr in k.tiles(nm, DIM):
                for j, nj in k.tiles(N, 4 * DIM):
                    k.mvin(R.at(m0 + r, j), Expr(r_base) + r * (Np // DIM) + j, nr, nj)
            bands = []
            for d, reps in self.digits(c):
                top -= 2 * Np
                k.config_ld(0, state=1)
                zero = self.p.splat(0, DIM, DIM, "i8")
                for part, rows in ((0, below), (below + DIM, Np - DIM)):
                    for z, nz in k.tiles(rows, DIM):
                        k.mvin(zero.base, Expr(top + part) + z, nz, DIM, 1)
                k.config_ld(DIM, state=1)
                k.mvin(self.p.const(d * np.eye(DIM, dtype=np.int8)).base, top + below, DIM, DIM, 1)
                bands.append((top + below, reps))
            exts.append((r_base, bands))
        k.config_ld(W.stride, state=1, block_stride=Kp)
        for i, s in enumerate(seeds[:1]):
            k.config_ld(s.stride, state=2)

        def acc(r, c, flags=0):
            return Expr(ACC | flags) + r * wide + c

        def load_weights(n, nn):
            for kk, nk in k.tiles(K, DIM):
                k.mvin(W.at(kk, n), Expr(w_base) + kk, nk, nn, 1)

        for lo, hi in runs:
            if len(exits) == 1:
                self.config_st(exits[0], lo)
            for n, nn in k.tiles(hi - lo, wide * DIM):
                n = n + lo
                if fit == wide:
                    load_weights(n, nn)
                for b0, nb in k.tiles(nm, batch):
                    for i, sd in enumerate(seeds):
                        if len(seeds) > 1:
                            if i:
                                k.fence()
                            k.config_ld(sd.stride, state=2)
                        for c, nc in k.tiles(nn, DIM):
                            for r, nr in k.tiles(nb, DIM):
                                k.mvin(sd.at(m0 + b0 + r, n + c), acc(r, c, ACCUMULATE if i else 0), nr, nc, 2)
                    for g, ng in k.tiles(nn, fit * DIM):
                        if fit < wide:
                            load_weights(n + g, ng)

                        def step(weights, data, nk, pitch, flags):
                            """acc[r, g + c] += data[r, 16 columns] @ weights(c) for every tile of the batch."""
                            for c, nc in k.tiles(ng, DIM):
                                for r, nr in k.tiles(nb, DIM):
                                    k.preload(weights(c), acc(r, g + c, flags), nk, nc, nr, nc)
                                    k.compute(data + (b0 + r) * (pitch // DIM), nr, nk)

                        def source(kk, nk, flags):
                            step(lambda c: Expr(w_base) + kk + c * (Kp // DIM), kk, nk, Kp, flags)
                        first = 0 if seeds else min(K, DIM)
                        if first:
                            source(Expr(0), first, 0)
                        for kk, nk in k.tiles(K - first, DIM):
                            source(kk + first, nk, ACCUMULATE)
                        for r_base, bands in exts:
                            for ident, reps in bands:
                                with k.loop(reps):
                                    for j, nj in k.tiles(N, DIM):
                                        step(lambda c: Expr(ident) + j - n - g - c, Expr(r_base) + j, nj, Np, ACCUMULATE)
                    for ex in exits:
                        if len(exits) > 1:
                            self.config_st(ex, lo)
                        for c, nc in k.tiles(nn, self.store_columns(ex)):
                            for r, nr in k.tiles(nb, DIM):
                                k.mvout(ex.dst.view().at(m0 + b0 + r, n + c),
                                        acc(r, c, 0 if ex.gain else FULL_ROW), nr, nc)

    def streamed(self, A, jobs):
        """K too long for a resident strip: every output is its own K-blocked contraction."""
        for chain, exits in jobs:
            mac = self.r.macs[chain.mac]
            if chain.exts:
                raise Decline(f"no resident schedule for a K-extension of {mac.M}x{mac.K}x{mac.N}")
            W, seeds = self.view(mac.weight), [self.view(s, mac.M, mac.N) for s in chain.seeds]
            for ex in exits:
                for lo, hi in self.runs(mac.N, [ex.gain]):
                    cut = [x.sub(0, x.rows, lo, hi - lo) for x in (ex.dst.view(), W, *seeds)]
                    self.p.matmul(cut[0], [(A, cut[1])], cut[2:], ex.relu, self.bits(ex.gain, lo))

    def output_stationary(self, jobs):
        """K products accumulate in the mesh and reach the accumulator once, when literal weights prove it."""
        (chain, exits), mac = jobs[0], self.r.macs[jobs[0][0].mac]
        if len(jobs) > 1 or len(exits) > 1 or chain.seeds or chain.exts or exits[0].gain is None or mac.K <= DIM:
            return False
        what = f"output-stationary contraction i8 [{mac.M}, {mac.K}] @ [{mac.K}, {mac.N}] -> f32 readout"
        literal, axis = (mac.weight, 0) if mac.weight[0] == "lit" else (mac.lhs, 1)
        if literal[0] != "lit":
            if mac.K >= OS_K:
                raise Decline(f"{what}: OS requires literal weights; runtime weights give no {isa.MESH_BITS}-bit partial-sum bound")
            return False
        w = self.r.lits[literal[1]].astype(np.int64)
        # every prefix interval contains 0 and grows with K, so the total bounds all of them
        low = int(np.minimum(w * -128, w * 127).sum(axis).min())
        high = int(np.maximum(w * -128, w * 127).sum(axis).max())
        if low < MESH_MIN or high > MESH_MAX:
            if mac.K >= OS_K:
                raise Decline(f"{what}: OS constant-weight partial sum [{low}, {high}] exceeds the mesh bound "
                              f"[{MESH_MIN}, {MESH_MAX}]")
            return False
        k, ex, A, W = self.k, exits[0], self.view(mac.lhs), self.view(mac.weight)
        M, K, N, KB = mac.M, mac.K, mac.N, SPAD_ROWS // 2
        self.p.sync()
        k.config_ex(dataflow=isa.OS)
        k.config_ld(A.stride)
        k.config_ld(W.stride, state=1)

        def load_a(m, nm, k0, nk):
            for r, nr in k.tiles(nm, DIM):
                for kk, n1 in k.tiles(nk, 4 * DIM):
                    k.mvin(A.at(m + r, k0 + kk), r * (_round16(nk) // DIM) + kk, nr, n1)

        def tile(m, nm, n, nn, k0, nk, dst):
            """Weights of one column tile, then one compute chain per output tile of the strip."""
            for kk, n1 in k.tiles(nk, DIM):
                k.mvin(W.at(k0 + kk, n), Expr(KB) + kk, n1, nn, 1)
            last = (nk - 1) // DIM * DIM
            for r, nr in k.tiles(nm, DIM):
                def step(kk, n1, dst, more):
                    k.preload(Expr(GARBAGE), dst, DIM, DIM, nr, nn)
                    k.compute(r * (_round16(nk) // DIM) + kk, nr, n1, Expr(KB) + kk, n1, nn, accumulate=more)
                if last:
                    step(Expr(0), DIM, Expr(GARBAGE), False)
                    for kk, n1 in k.tiles(last - DIM, DIM):
                        step(kk + DIM, n1, Expr(GARBAGE), True)
                step(Expr(last), nk - last, dst + r * wide, bool(last))

        wide = min(4, _round16(N) // DIM)
        strips = min(ACC_TILES // wide, KB // _round16(K)) if K <= KB else 1
        for m, nm in k.tiles(M, strips * DIM):
            if K <= KB:
                load_a(m, nm, 0, K)
            for lo, hi in self.runs(N, [ex.gain]):
                self.config_st(ex, lo)
                for n, nn in k.tiles(hi - lo, wide * DIM):
                    n = n + lo
                    for c, nc in k.tiles(nn, DIM):
                        if K <= KB:
                            tile(m, nm, n + c, nc, 0, K, Expr(ACC) + c)
                        else:
                            load_a(m, nm, 0, KB)
                            tile(m, nm, n + c, nc, 0, KB, Expr(ACC) + c)
                            for k0, nk in k.tiles(K - KB, KB):
                                load_a(m, nm, k0 + KB, nk)
                                tile(m, nm, n + c, nc, k0 + KB, nk, Expr(ACC | ACCUMULATE) + c)
                    for c, nc in k.tiles(nn, self.store_columns(ex)):
                        for r, nr in k.tiles(nm, DIM):
                            k.mvout(ex.dst.view().at(m + r, n + c), Expr(ACC) + r * wide + c, nr, nc)
        k.config_ex()
        self.p._dirty = True
        return True

    # ---- operand sums -----------------------------------------------------------------------------------
    def config_ld(self, state, stride, bits):
        if self._ld.get(state) != (stride, bits):
            self.k.config_ld(stride, state=state, shrink=1, scale_bits=bits)
            self._ld[state] = (stride, bits)

    def add(self, dst, terms, relu, segments, step):
        """dst = readout(0 + sum of sat8(rne(X * scale))): the mesh defines the zero, every operand load accumulates.

        The tile's starting value is a compute result (a zero tile through zero weights), so both operands take the
        same accumulating, scaled load path, which is the schedule the operand-sum capsules declare.

        segments: [(first column, columns, readout scale)]; either one, or several that start on 16-column
        blocks of a tile of at most 64 columns. Operands load whole; each segment stores under its own scale.
        """
        k = self.k
        self.p.sync()
        k.fence()  # the zero tile's rows may still be marked by an earlier load
        k.config_ld(0)
        k.mvin(self.p.splat(0, DIM, DIM, "i8").base, 0, DIM, DIM)
        self._ld.pop(0, None)
        for i, (v, scale) in enumerate(terms):
            self.config_ld(i, v.stride, scale)
        full = FULL_ROW if dst.dtype == "i32" else 0
        wide = min(4, _round16(dst.cols) // DIM)
        if len(segments) == 1:
            k.config_st(dst.stride, segments[0][2], relu)
        for r, nr in k.tiles(dst.rows, ACC_TILES // wide * DIM):
            for c, nc in k.tiles(dst.cols, WIDE):
                for r2, n2 in k.tiles(nr, DIM):
                    for c2, m2 in k.tiles(nc, DIM):
                        k.preload(Expr(0), Expr(ACC) + r2 * wide + c2, DIM, m2, n2, m2)
                        k.compute(Expr(0), n2, DIM)
                for i, (v, _) in enumerate(terms):
                    if i:
                        k.fence()
                    for r2, n2 in k.tiles(nr, DIM):
                        k.mvin(v.at(r + r2, c), Expr(ACC | ACCUMULATE) + r2 * wide, n2, nc, i)
                for at, width, bits in segments:
                    if len(segments) == 1:
                        width = nc
                    else:
                        k.config_st(dst.stride, bits, relu)
                    for c2, m2 in k.tiles(width, step):
                        for r2, n2 in k.tiles(nr, DIM):
                            k.mvout(dst.at(r + r2, c + at + c2), Expr(ACC | full) + r2 * wide + at + c2, n2, m2)
        self.p._dirty = True

    def combine(self, dst, terms, relu, segments, step):
        """dst = readout(sum of p * X) for small integers p: each tile through p * identity on the mesh."""
        k, ((_, _, bits),) = self.k, segments
        self.p.sync()
        self._ld.clear()
        ident = SPAD_ROWS // 2
        k.config_ld(DIM, state=2)
        for i, (_, c) in enumerate(terms):
            k.mvin(self.p.const(np.int8(c) * np.eye(DIM, dtype=np.int8)).base, ident + i * DIM, DIM, DIM, 2)
        k.config_st(dst.stride, bits, relu)
        full = FULL_ROW if dst.dtype == "i32" else 0
        for i, (v, _) in enumerate(terms):
            k.config_ld(v.stride, state=i)
        for r, nr in k.tiles(dst.rows, DIM):
            for c, nc in k.tiles(dst.cols, 4 * DIM):
                for i, (v, _) in enumerate(terms):
                    k.mvin(v.at(r, c), i * 4 * DIM, nr, nc, i)
                for i in range(len(terms)):
                    for c2, m2 in k.tiles(nc, DIM):
                        k.preload(Expr(ident + i * DIM), Expr(ACC | (ACCUMULATE if i else 0)) + c2, m2, m2, nr, m2)
                        k.compute(Expr(i * 4 * DIM) + c2, nr, m2)
                for c2, m2 in k.tiles(nc, step):
                    k.mvout(dst.at(r, c + c2), Expr(ACC | full) + c2, nr, m2)
        self.p._dirty = True

    def operand_sum(self, s, ex):
        dst, step = ex.dst.view(), self.store_columns(ex, SUM_STORE)
        views, runs = [self.view(leaf) for leaf in s.leaves], self.runs(dst.cols, [ex.gain, *s.gains])
        cut = lambda v, lo, hi: v.sub(0, v.rows, lo, hi - lo)
        plans = []  # (columns, emitter, load or mesh factors, readout scale, stage scale)
        for lo, hi in runs:
            scales = [self.value(g, lo) for g in s.gains]
            gain = None if ex.gain is None or ex.gain[0] == "arg" else self.value(ex.gain, lo)
            prove = self.per_operand if s.rounded_each else self.single_rounding
            plans.append((lo, hi, *prove(s, ex, scales, gain, self.bits(ex.gain, lo), lo)))
        if s.rounded_each:
            for i, (v, relu) in enumerate(zip(views, s.relus)):
                # outside the load scaler's declared range: requantize on the store path instead
                if relu or any(not 0 < self.value(s.gains[i], lo) <= 1 for lo, _ in runs):
                    views[i] = t = self.p.temp(v.rows, v.cols)
                    for lo, hi in self.runs(v.cols, [s.gains[i]]):
                        self.add(cut(t, lo, hi), [(cut(v, lo, hi), isa.ONE)], relu,
                                 [(0, hi - lo, self.bits(s.gains[i], lo))], step)
                    for q in plans:
                        q[3][i] = isa.ONE
        groups = []  # neighbouring runs with equal loads share them
        for q in plans:
            lo, hi, emit, factors, _, stage = q
            g = groups[-1] if groups else None
            wide = _round16(hi - g[0][0]) // DIM if g else 0
            if (g and emit == self.add and stage is None and g[-1][2:4] == (emit, factors) and g[-1][5] is None
                    and (lo - g[0][0]) % DIM == 0 and wide <= 4 and dst.rows <= ACC_TILES // wide * DIM):
                g.append(q)
            else:
                groups.append([q])
        for g in groups:
            lo, hi, (_, _, emit, factors, bits, stage) = g[0][0], g[-1][1], g[0]
            out, terms = cut(dst, lo, hi), [(cut(v, lo, hi), x) for v, x in zip(views, factors)]
            if stage is None:
                emit(out, terms, ex.relu, [(q[0] - lo, q[1] - q[0], q[4]) for q in g], step)
            else:
                t = self.p.temp(out.rows, out.cols)
                emit(t, terms, 0, [(0, hi - lo, stage)], SUM_STORE)
                self.add(out, [(t, isa.ONE)], ex.relu, [(0, hi - lo, bits)], step)

    def value(self, gain, col):
        return float(gain[1] if gain[0] == "const" else self.r.lits[gain[1]][col])

    def source(self, s, ex, col):
        """The source's result at every int8 operand pair: the i8 readout, or the i32 sum before a runtime gain."""
        e = s.acc if ex.gain is not None and ex.gain[0] == "arg" else s.result
        env = {leaf: v for leaf, v in zip(s.leaves, (_A, _B))}
        for i, a in enumerate(self.r.lits):
            if a.dtype == np.float32 and a.ndim == 1:
                env["lit", i, "col", "f32"] = a[col]
        with np.errstate(all="ignore"):
            return _eval(e, env)

    def per_operand(self, s, ex, scales, gain, bits, col):
        want = self.source(s, ex, col)
        acc = sum(_device_readout(full, relu, x).astype(np.int64) for x, relu, full in zip(scales, s.relus, (_A, _B)))
        if (want != (acc if gain is None else _device_readout(acc, ex.relu, gain))).any():
            raise Decline(f"operand sum with load scales {scales} and readout gain {gain} differs from the source")
        return self.add, [f32_bits(x) for x in scales], bits, None

    def single_rounding(self, s, ex, scales, gain, bits, col):
        want = self.source(s, ex, col)

        def proved(acc, g, want, relu):
            for at in (_PROBE, slice(None)):
                got = acc(_A[at], _B[at])
                if (want[at] != (got if g is None else _device_readout(got, relu, g))).any():
                    return False
            return True

        def plan(want, relu, gain):
            """(emitter, factors, readout scale) proved equal to `want` on all 65,536 pairs."""
            top = max(1.0, *map(abs, scales))
            x, y = (float(np.float32(v / top)) for v in scales)
            if min(x, y) > 0 and (gain is not None or top == 1.0):
                g = None if gain is None else float(np.float32(top * gain))
                if proved(lambda a, b: (_device_readout(a, 0, x) + _device_readout(b, 0, y)).astype(np.int64),
                          g, want, relu):
                    return self.add, [f32_bits(x), f32_bits(y)], g
            big = max(scales, key=abs)
            for p in range(1, 128) if big else ():
                q = [round(v / big * p) for v in scales]
                unit = big / p
                if any(abs(v - c * unit) > 1e-5 * abs(big) for v, c in zip(scales, q)) or (gain is None and unit != 1):
                    continue
                g = None if gain is None else float(np.float32(unit * gain))
                if g is not None and g < 0:
                    q, g = [-c for c in q], -g
                if proved(lambda a, b: a * q[0] + b * q[1], g, want, relu):
                    return self.combine, q, g
            return None
        found = plan(want, ex.relu, gain)
        if found:
            emit, factors, g = found
            return emit, factors, bits if g is None else f32_bits(g), None
        if s.acc is not None:  # an i8-sized rounded sum can be stored and read out again
            total = _eval(s.acc, dict(zip(s.leaves, (_A, _B))))
            found = plan(total, 0, 1.0) if total.min() >= -128 and total.max() <= 127 else None
            if found:
                return found[0], found[1], bits, f32_bits(found[2])
        raise Decline(f"single-rounding operand sum rne(f32(l * {scales[0]!r}) + f32(r * {scales[1]!r})) with readout gain "
                      f"{gain} has no device form equal on all 65536 int8 pairs")


@dataclass(frozen=True)
class Sum:
    leaves: tuple
    gains: tuple
    relus: tuple
    rounded_each: bool
    acc: tuple | None   # i32 sum expression
    result: tuple


def _operand_sum(e):
    """(Sum, relu, gain) of an expression over exactly two int8 tensors."""
    relu, gain, acc = 0, None, e
    if e[1] == "i8":
        try:
            acc, relu, gain = _readout(e)
        except _NotAChain:  # the float sum itself, rounded and saturated
            x, bare = e, []
            while x[0] in ("arith.fptosi", "math.roundeven", "arith.maximumf", "arith.minimumf"):
                c = _with_const(x, x[0]) if x[0].endswith("mumf") else (x[2], None)
                if c is None:
                    raise
                bare.append((x[0], c[1]))
                x = c[0]
            if x[0] != "arith.addf" or sorted(map(str, bare)) != sorted(map(str, [
                    ("arith.fptosi", None), ("math.roundeven", None), ("arith.maximumf", -128.0), ("arith.minimumf", 127.0)])):
                raise
            parts = [_scaled_leaf(q) for q in x[2:]]
            acc, gain = None, ("const", 1.0, "f32")
    if acc is not None:
        terms = _linear(acc)
        if len(terms) == 1 and set(terms.values()) == {1} and None not in terms:
            x, rne = _rounded(next(iter(terms)))
            if not rne or x[0] != "arith.addf":
                raise _NotAChain
            parts = [_scaled_leaf(q) for q in x[2:]]
        elif len(terms) == 2 and set(terms.values()) == {1} and None not in terms:
            leaves, gains, relus = [], [], []
            for a in terms:
                if a[0] != "arith.extsi" or a[1] != "i32":
                    raise _NotAChain
                q, r, g = (a[2], 0, ("const", 1.0, "f32")) if _i8_leaf(a[2]) else _readout(a[2])
                if not _i8_leaf(q) or g[0] == "arg":
                    raise _NotAChain
                leaves.append(q)
                gains.append(g)
                relus.append(r)
            if leaves[0] == leaves[1] or (e[1] == "i32" and all(_i8_leaf(a[2]) for a in terms)):
                raise _NotAChain  # one operand, or a plain integer addition
            return Sum(tuple(leaves), tuple(gains), tuple(relus), True, acc, e), relu, gain
        else:
            raise _NotAChain
    if parts[0][0] == parts[1][0]:
        raise _NotAChain
    gains = tuple(("const", s, "f32") for _, s in parts)
    return Sum(tuple(p[0] for p in parts), gains, (0, 0), False, acc, e), relu, gain


def _mentions_mac(e):
    return isinstance(e, tuple) and (e[:1] == ("mac",) or any(_mentions_mac(x) for x in e))


# ---- entry ------------------------------------------------------------------------------------------------
def try_lower(func, make_ctx):
    """The emitted ctx, None when `func` is not a composition chain; raises Decline for a refused chain."""
    try:
        reader = _Reader(func)
        exprs = reader.results()
        plans = []
        for e in exprs:
            if _mentions_mac(e):
                acc, relu, gain = _readout(e) if e[0] == "arith.fptosi" and e[1] == "i8" else (e, 0, None)
                plans.append((_chain(acc, reader.macs), relu, gain))
            elif e[0] in ("arg", "lit", "const"):
                return None
            else:
                plans.append(_operand_sum(e))
    except _NotAChain:
        return None
    ctx, args, results = make_ctx()
    em = _Emit(ctx, args, reader)
    for plan, relu, gain in plans:
        em.check(gain, relu)
        for g, r in zip(plan.gains, plan.relus) if isinstance(plan, Sum) else ():
            em.check(g, r)
    ctx.k.prologue()
    for _, _, gain in plans:  # live scales are read once, ahead of every loop
        if gain is not None and gain[0] == "arg":
            em.bits(gain, 0)
    groups, sums = {}, []
    for (plan, relu, gain), dst in zip(plans, results):
        if isinstance(plan, Sum):
            sums.append((plan, Exit(dst, relu, gain)))
        else:
            groups.setdefault(reader.macs[plan.mac].lhs, {}).setdefault(plan, []).append(Exit(dst, relu, gain))
    for jobs in groups.values():
        em.contractions(list(jobs.items()))
    for plan, ex in sums:
        em.operand_sum(plan, ex)
    ctx.k.fence()
    return ctx
