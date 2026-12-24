"""Scalar bodies of linalg.generic as integer polynomials.

A value is a polynomial over the block arguments (read as signed integers) with integer coefficients, valid
modulo 2**width. Widening is only exact while the value provably fits its type, which intervals decide.
"""
from __future__ import annotations

from dataclasses import dataclass


class NotPolynomial(Exception):
    pass


@dataclass(frozen=True)
class Poly:
    terms: tuple          # ((monomial, coefficient), ...): monomial is a sorted tuple of argument indices
    width: int
    lo: int               # interval of the mathematical value; meaningful while `exact`
    hi: int
    exact: bool           # the polynomial equals the signed value of the type, not only modulo 2**width

    @property
    def d(self):
        return dict(self.terms)


@dataclass(frozen=True)
class Index:
    """Affine in the iteration indices: const + sum(coef * dim)."""
    const: int
    dims: tuple


@dataclass(frozen=True)
class Test:
    """cmp(lhs, rhs) of two values."""
    pred: int
    lhs: object
    rhs: object


@dataclass(frozen=True)
class Relu:
    arg: int


@dataclass(frozen=True)
class Prefix:
    """seed + (value where dims[inner] <= dims[outer], otherwise zero)."""
    value: Poly
    inner: int
    outer: int
    seed: Poly


@dataclass(frozen=True)
class Element:
    """tensor.extract of a captured tensor at affine indices."""
    tensor: object
    indices: tuple


def poly(terms, width, lo, hi, exact=True):
    terms = tuple(sorted((m, c) for m, c in terms.items() if c % (1 << width)))
    fits = exact and -(1 << (width - 1)) <= lo and hi < (1 << (width - 1))
    return Poly(terms, width, lo, hi, fits)


def constant(v, width):
    v = (v + (1 << (width - 1))) % (1 << width) - (1 << (width - 1))
    return poly({(): v}, width, v, v)


def argument(i, width, boolean=False):
    lo, hi = (0, 1) if boolean else (-(1 << (width - 1)), (1 << (width - 1)) - 1)
    # an i1 lives in its own width; its interval is the unsigned storage value
    return Poly((((i,), 1),), width, lo, hi, True)


def _add(a, b, s=1):
    t = a.d
    for m, c in b.terms:
        t[m] = t.get(m, 0) + s * c
    lo, hi = (a.lo + b.lo, a.hi + b.hi) if s == 1 else (a.lo - b.hi, a.hi - b.lo)
    return poly(t, a.width, lo, hi, a.exact and b.exact)


def _mul(a, b):
    t = {}
    for m, c in a.terms:
        for n, e in b.terms:
            k = tuple(sorted(m + n))
            if len(k) > 2:
                raise NotPolynomial("degree above two")
            t[k] = t.get(k, 0) + c * e
    ends = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    return poly(t, a.width, min(ends), max(ends), a.exact and b.exact)


def evaluate(block, args, captured):
    """Symbolic value of the yielded operand; args are the symbolic block arguments and captured(value) is
    the symbolic value of a constant defined outside the body (or None)."""
    env = dict(zip(block.args, args))

    def idx(v):
        if isinstance(v, Index):
            return v
        if isinstance(v, int):
            return Index(v, ())
        raise NotPolynomial("non-affine index")

    def get(v):
        r = env[v] if v in env else captured(v)
        if r is None:
            raise NotPolynomial("non-integer or captured value")
        return r

    # Only operations the yielded value depends on are analysed. What feeds a cf.assert alone is a trap-only
    # precondition on the inputs: the lowering is exact wherever the source is defined.
    needed, todo = {block.last_op}, [block.last_op]
    while todo:
        for x in todo.pop().operands:
            if getattr(x.owner, "parent_block", None) and x.owner not in needed and x.owner in block.ops:
                needed.add(x.owner)
                todo.append(x.owner)
    for op in block.ops:
        n = op.name
        if op not in needed:
            continue
        if n == "linalg.yield":
            return [get(o) for o in op.operands]
        o = [x if hasattr(x.type, "get_shape") else get(x) for x in op.operands]
        ty = str(op.results[0].type) if op.results else ""
        if n == "arith.constant":
            if not (ty == "index" or ty.startswith("i")):
                raise NotPolynomial("floating constant")
            v = op.value.value.data
            r = Index(v, ()) if ty == "index" else constant(v, int(ty[1:]))
        elif n == "linalg.index":
            r = Index(0, ((op.dim.value.data, 1),))
        elif n in ("arith.addi", "arith.subi", "arith.muli") and ty == "index":
            a, b = idx(o[0]), idx(o[1])
            if n == "arith.muli":
                if a.dims and b.dims:
                    raise NotPolynomial("product of indices")
                a, b = (a, b) if a.dims else (b, a)
                r = Index(a.const * b.const, tuple((d, c * b.const) for d, c in a.dims))
            else:
                s = 1 if n == "arith.addi" else -1
                t = dict(a.dims)
                for d, c in b.dims:
                    t[d] = t.get(d, 0) + s * c
                r = Index(a.const + s * b.const, tuple(sorted(t.items())))
        elif n == "arith.addi" and any(isinstance(x, Prefix) for x in o):
            m, p = o if isinstance(o[0], Prefix) else o[::-1]
            r = Prefix(m.value, m.inner, m.outer, _add(m.seed, *_polys([p])))
        elif n == "arith.addi":
            r = _add(*_polys(o))
        elif n == "arith.subi":
            r = _add(*_polys(o), s=-1)
        elif n == "arith.muli":
            r = _mul(*_polys(o))
        elif n in ("arith.extsi", "arith.extui"):
            a, = _polys(o)
            if not a.exact or (n == "arith.extui" and a.lo < 0) or (n == "arith.extsi" and a.width == 1):
                raise NotPolynomial(f"{n} of a value outside its type")
            r = poly(a.d, int(ty[1:]), a.lo, a.hi)
        elif n == "arith.trunci":
            a, = _polys(o)
            r = poly(a.d, int(ty[1:]), a.lo, a.hi, a.exact)
        elif n == "arith.cmpi":
            r = Test(op.predicate.value.data, o[0], o[1])
        elif n == "arith.select":
            r = _select(*o)
        elif n in ("arith.maxsi", "arith.minsi"):
            a, b = _polys(o)
            r = _select(Test(2 if n == "arith.minsi" else 4, a, b), a, b)
        elif n == "tensor.extract":
            r = Element(op.operands[0], tuple(idx(x) for x in o[1:]))
        else:
            raise NotPolynomial(n)
        env[op.results[0]] = r
    raise NotPolynomial("no yield")


def _polys(o):
    if not all(isinstance(x, Poly) for x in o):
        raise NotPolynomial("operation on a non-polynomial value")
    return o


def _zero(p):
    return isinstance(p, Poly) and not p.terms


def _bare(p):
    return p.terms[0][0][0] if isinstance(p, Poly) and p.exact and len(p.terms) == 1 and len(p.terms[0][0]) == 1 \
        and p.terms[0][1] == 1 else None


def _select(c, t, f):
    if not isinstance(c, Test):
        raise NotPolynomial("select on a computed condition")
    p, a, b = c.pred, c.lhs, c.rhs
    if isinstance(a, Index) and isinstance(b, Index):  # dims[i] <= dims[j] (or the mirrored spelling), else zero
        if p in (5, 9):
            p, a, b = p - 2, b, a
        single = [x.dims[0][0] if x.const == 0 and len(x.dims) == 1 and x.dims[0][1] == 1 else None for x in (a, b)]
        if p in (3, 7) and None not in single and _zero(f):
            return Prefix(t, *single, constant(0, t.width))
        raise NotPolynomial("index comparison")
    # max(x, 0) in every signed spelling
    if p in (4, 5):
        p, a, b = p - 2, b, a      # a > b  ->  b < a
    if p in (2, 3):
        x = _bare(b if _zero(a) else a)
        if x is not None and _zero(b) and _zero(t) and _bare(f) == x:      # x < 0 ? 0 : x
            return Relu(x)
        if x is not None and _zero(a) and _zero(f) and _bare(t) == x:      # 0 < x ? x : 0
            return Relu(x)
    raise NotPolynomial("select")
