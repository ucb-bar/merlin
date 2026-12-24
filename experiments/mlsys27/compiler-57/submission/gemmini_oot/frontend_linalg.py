"""linalg-on-tensors text -> Program, through the registered whole-program matchers."""
from __future__ import annotations

from .linalg import MATCHERS, components, ir, mixed
from .program import Decline, Program


def parse(text: str) -> Program:
    func = ir.load(text)
    if len(ir.body_ops(func)) > mixed.MODEL_OPS:      # whole-function forms are kernels, not models of this size
        p = mixed.match(func, text)
        if p is not None:
            return p
    refusal = None
    for m in MATCHERS:
        try:
            p = m.match(func, text)
        except Decline as d:
            # Integer components without an admitted device form are ineligible, not malformed: route them to an
            # explicit host task.  Refusals by any other matcher are premises of the source and stay refusals.
            p = mixed.host_route(func, text, d.reason) if m is components else None
            if p is None:
                if not mixed.has_float_step(func):
                    raise
                refusal = refusal or d       # one integer part of a model: the partitioner places the others
        if p is not None:
            return p
    if refusal is not None:
        raise refusal
    ops = [o for o in ir.body_ops(func) if ir.op_name(o) not in ("arith.constant", "tensor.empty")]
    named = "; ".join(ir.describe(o) for o in ops[:6]) or "a direct yield of its arguments"
    raise Decline(f"no lowering for linalg program: {named}"[:1800], ir.op_name(ops[0]) if ops else "func.return")
