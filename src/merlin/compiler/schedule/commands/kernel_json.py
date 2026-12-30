"""Schedule IR kernels and configuration effects as the JSON that the Lean model reads.

The format is documented in ``kernel_json.lean`` beside this file. An adapter is exported
extensionally: its projection of every call the pass can see.
"""

from __future__ import annotations

from merlin.compiler.schedule.commands.ir import NULL, Call, Const, CommandSchedule, Loop, Ptr, Scaled, Select, Sum, Var


def expr(e):
    if type(e) is Const and type(e.value) is int:
        return {"const": e.value}
    if type(e) is Var:
        return {"var": e.name}
    if type(e) is Sum:
        return {"sum": [expr(t) for t in e.terms]}
    if type(e) is Scaled and type(e.factor) is int:
        return {"scaled": [expr(e.expr), e.factor]}
    if type(e) is Select and type(e.equals) is int:
        return {"select": {"var": e.var, "equals": e.equals, "then": expr(e.then), "other": expr(e.other)}}
    raise ValueError(f"not a modelled expression: {e!r}")


def value(v):
    if type(v) is Ptr:
        return {"ptr": {"tensor": v.tensor, "offset": expr(v.offset)}}
    if v is NULL:
        return {"null": True}
    if type(v) is float:
        if v != v or (v == 0 and str(v).startswith("-")):
            raise ValueError("NaN and negative zero compare differently from their text")
        return {"float": v.hex()}
    return {"expr": expr(v)}


def pairs(items, encode):
    return [[k, encode(v)] for k, v in items]


def call(c):
    return {
        "instr": c.instr,
        "args": pairs(c.args, value),
        "unit": c.unit,
        "produces": c.produces,
        "awaits": list(c.awaits),
        "stages": [
            {"memory": s.memory, "row": s.row, "rows": s.rows, "bank": s.bank, "writes": s.writes, "depth": s.depth}
            for s in c.stages
        ],
        "sets": pairs(c.sets, value),
        "assumes": pairs(c.assumes, value),
    }


def stmt(s):
    if type(s) is Call:
        return {"call": call(s)}
    if type(s) is Loop:
        return {
            "loop": {
                "var": s.var,
                "extent": s.extent,
                "body": [stmt(b) for b in s.body],
                "iter_args": [list(p) for p in s.iter_args],
                "yields": list(s.yields),
                "results": list(s.results),
            }
        }
    raise ValueError(f"not a statement: {s!r}")


def kernel(k):
    if type(k) is not CommandSchedule:
        raise ValueError("not a kernel")
    return {
        "name": k.name,
        "args": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype, "access": t.access} for t in k.args],
        "body": [stmt(s) for s in k.body],
        "attrs": [list(p) for p in k.attrs],
    }


def effect(e):
    if e is None:
        return None
    return {
        "reads": [list(p) for p in e.reads],
        "writes": [list(p) for p in e.writes],
        "clobbers": list(e.clobbers),
        "ordered": e.ordered,
        "pure_write": e.pure_write,
    }


def calls(body):
    for s in body:
        if type(s) is Loop:
            yield from calls(s.body)
        else:
            yield s


def adapter(project, *kernels):
    """The projection of every distinct call in ``kernels``."""
    seen = []
    for k in kernels:
        for c in calls(k.body):
            if c not in seen:
                seen.append(c)
    return [[call(c), effect(project(c))] for c in seen]
