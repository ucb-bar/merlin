"""Elementwise arithmetic over floating storage -> one `float_map` operation (see float_model.py).

Admitted: a connected set of parallel elementwise operations whose live operands are f32/f16/bf16 function
arguments (through row-major views), fused into one exact rational expression; literals may arrive through
constants, splats, fills, broadcasts and constant-bound block arguments.  x * 1 and x / 1 keep their exact bits.
"""
from __future__ import annotations

from fractions import Fraction

from xdsl.ir import Block

from .. import float_model as fm
from ..program import Decline, Op, Program, row_major
from ..wholeprog import bind_single_task
from . import ir
from . import scalar as S

PRIORITY = 20
_OPS = {"arith.addf": "add", "arith.subf": "sub", "arith.mulf": "mul", "arith.divf": "div", "arith.negf": "neg",
        "arith.maximumf": "max", "arith.maxnumf": "max", "arith.minimumf": "min", "arith.minnumf": "min", "math.absf": "abs"}
_NAMED = {"linalg.add": "add", "linalg.sub": "sub", "linalg.mul": "mul", "linalg.div": "div", "linalg.max": "max",
          "linalg.min": "min", "linalg.negf": "neg", "linalg.abs": "abs"}
_VIEWS = ("tensor.expand_shape", "tensor.collapse_shape", "tensor.cast")


class _NotMine(Exception):
    pass


def _source(v):
    while not isinstance(v.owner, Block) and ir.op_name(v.owner) in _VIEWS:
        v = v.owner.operands[0]
    return v


def _literal(value, dtype):
    return ("c", fm.round_literal(float(value), dtype))


def _expression(v, live: list, func, access=None):
    """Exact expression of one floating tensor value in row-major order of the result.

    live: [(function argument, access)].  access: None for the argument's own row-major order, else
    ((extent, result stride, argument stride), ...) in elements for a broadcast or permuted operand."""
    v = _source(v)
    if isinstance(v.owner, Block):
        if v not in func.body.block.args or ir.dtype(v.type) not in fm.FMT:
            raise _NotMine
        if (v, access) not in live:
            live.append((v, access))
        return ("x", live.index((v, access)))
    s = S.splat(v)
    if s is not None:
        return _literal(s.value, s.type)
    if access is not None:
        raise Decline("a computed floating value which is broadcast or permuted before use", "linalg.generic")
    op = v.owner
    name, shape = ir.op_name(op), ir.shape(v.type)
    if len(op.results) != 1 or ir.dtype(v.type) not in fm.FMT:
        raise _NotMine
    if name in _NAMED:
        arity = 1 if _NAMED[name] in ("neg", "abs") else 2
        if any(ir.shape(x.type) != shape for x in op.operands[:arity]):
            raise _NotMine
        return (_NAMED[name], *(_expression(x, live, func) for x in op.operands[:arity]))
    g = S.structured(op)
    if g is None or not g.parallel or not g.yields:
        raise _NotMine
    rank = len(shape)
    ident = tuple(range(rank))
    if g.maps[len(g.ins)] != ident or tuple(g.extents) != tuple(shape):
        raise _NotMine
    operands = (*g.ins, *g.outs)

    def walk(e):
        if e.op == "const":
            return _literal(e.value, e.type)
        if e.op == "arg":
            if not isinstance(e.value, int):
                raise _NotMine
            if S.splat(operands[e.value]) is not None:
                return _literal(S.splat(operands[e.value]).value, ir.dtype(operands[e.value].type))
            m = g.maps[e.value]
            have = ir.shape(operands[e.value].type)
            if None in m or len(set(m)) != len(m):
                raise Decline("floating arithmetic over an operand which is not a projected permutation", name)
            own = {d: s for d, s in zip(m, row_major(have))}
            dims = tuple((shape[d], s, own.get(d, 0)) for d, s in enumerate(row_major(shape)) if shape[d] != 1)
            return _expression(operands[e.value], live, func, None if all(a == b for _, a, b in dims) else dims)
        if e.op in ("arith.extf", "arith.truncf"):
            return walk(e.args[0])
        if e.op in _OPS:
            return (_OPS[e.op], *(walk(a) for a in e.args))
        if e.op == "arith.select" and e.args[0].op == "arith.cmpf" and int(e.args[0].value) in fm._CMP:
            c = e.args[0]
            return ("select", int(c.value), walk(c.args[0]), walk(c.args[1]), walk(e.args[1]), walk(e.args[2]))
        raise _NotMine
    return walk(g.yields[0])


def _fold(e):
    if e[0] in ("x", "c"):
        return e
    if e[0] == "select":
        e = ("select", e[1], *(_fold(a) for a in e[2:]))
    else:
        e = (e[0], *(_fold(a) for a in e[1:]))
    one = ("c", Fraction(1))
    if e[0] == "mul" and one in e[1:]:
        return e[2] if e[1] == one else e[1]
    if e[0] == "div" and e[2] == one:
        return e[1]
    if e[0] != "select" and all(a[0] == "c" for a in e[1:]):
        return ("c", fm.evaluate(e, ()))
    return e


def match(func, text):
    rets = ir.returned(func)
    if len(rets) != 1 or ir.dtype(rets[0].type) not in fm.FMT or isinstance(rets[0].owner, Block):
        return None
    if any(g is not None and not g.parallel for g in map(S.structured, ir.body_ops(func))):
        return None                           # reductions and contractions: floating_reduce.py
    live: list = []
    try:
        e = _expression(rets[0], live, func)
    except _NotMine:
        return None
    dtype = ir.dtype(rets[0].type)
    if not live or e[0] == "x":               # fills and movement belong to their own matchers
        return None
    e = _fold(e)
    p = Program("linalg", source_text=text)
    names = {}
    for a in func.body.block.args:
        names[a] = ir.arg_name(a)
        p.add(names[a], ir.shape(a.type), ir.dtype(a.type), "input")
    dst = rets[0].name_hint or "Y0"
    while dst in p.tensors:
        dst += "_"
    p.add(dst, ir.shape(rets[0].type), dtype, "output")
    p.outputs.append(dst)
    if e[0] == "x" and live[e[1]][1] is None and ir.dtype(live[e[1]][0].type) == dtype:
        p.ops.append(Op("movement", {"src": names[live[e[1]][0]], "dst": dst}, {"form": "identity", "output_dtype": dtype}))
        return p
    if e[0] == "c":
        return None
    if len(live) > 2:
        raise Decline("floating arithmetic over more than two live tensors", ir.op_name(rets[0].owner))
    shift = fm.output_shift(e, len(live))
    codes = fm.fit(e, len(live), shift)
    attrs = {"n": len(live), "expr": e, "shift": shift, "codes": codes, "access": [a for _, a in live]}
    p.ops.append(Op("float_map", {**{f"x{i}": names[v] for i, (v, _) in enumerate(live)}, "dst": dst}, attrs, (), []))
    return bind_single_task(p, func)
