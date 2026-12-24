"""Shared access to linalg-on-tensors input through typed xDSL IR."""
from __future__ import annotations

import re
import struct

from xdsl.context import Context
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects import get_all_dialects
from xdsl.dialects.builtin import (ComplexType, DenseIntOrFPElementsAttr, FloatAttr, FunctionType, IntegerAttr,
                                   IntegerType, TensorType)
from xdsl.dialects.func import FuncOp
from xdsl.ir import Block, BlockArgument, Operation, SSAValue
from xdsl.parser import Parser
from xdsl.rewriter import Rewriter

from ..float_model import round_literal
from ..program import Decline
from . import named


_FLOAT_DENSE = re.compile(r'dense<([^<>"]*0x[^<>"]*)>(\s*:\s*tensor<((?:\d+x)*)(f16|bf16|f32|f64)>)')


def _exact_float_literals(text: str) -> str:
    """Hexadecimal elements of a floating dense literal are bit patterns (MLIR prints NaN and infinities so), but
    xDSL reads them as integers.  Restate such literals as the equivalent raw little-endian byte string."""
    def fix(m):
        kind, shape_ = m[4], [int(d) for d in m[3].split("x") if d]
        size, code = {"f16": (2, "<e"), "bf16": (2, None), "f32": (4, "<f"), "f64": (8, "<d")}[kind]
        raw = []
        for tok in re.findall(r"[^\s,\[\]]+", m[1]):
            if tok.lower().startswith("0x"):
                raw.append(int(tok, 16).to_bytes(size, "little"))
            elif code:
                raw.append(struct.pack(code, float(tok)))
            else:
                raise ValueError("mixed decimal and hexadecimal bf16 literal")
        count = 1
        for d in shape_:
            count *= d
        if len(raw) == 1:
            raw *= count
        if len(raw) != count:
            raise ValueError(f"dense literal holds {len(raw)} elements for {count}")
        return f'dense<"0x{b"".join(raw).hex().upper()}">{m[2]}'
    return _FLOAT_DENSE.sub(fix, text)


def _fold_literal_conversions(module):
    """Replace each conversion of an integer literal to a floating type by the correctly rounded literal, in place, so
    operations keep their positions.  Front ends write a scalar this way when its type cannot hold it exactly."""
    for op in list(module.walk()):
        if op.name not in ("arith.sitofp", "arith.uitofp") or isinstance(op.operands[0].owner, Block):
            continue
        value, t = op.operands[0].owner.properties.get("value"), op.results[0].type
        if op.operands[0].owner.name != "arith.constant" or not isinstance(value, IntegerAttr):
            continue
        x, w = value.value.data, value.type.width.data
        x &= (1 << w) - 1
        if op.name == "arith.sitofp" and x >> w - 1:
            x -= 1 << w
        try:
            Rewriter.replace_op(op, ConstantOp(FloatAttr(float(round_literal(x, dtype(t))), t)))
        except Decline:                                     # the type has no finite value for it
            pass


def load(text: str) -> FuncOp:
    text = _exact_float_literals(text)
    ctx = Context(allow_unregistered=True)
    for name, factory in get_all_dialects().items():
        ctx.register_dialect(name, named.dialect if name == "linalg" else factory)
    try:
        module = Parser(ctx, text).parse_module()
        named.generalize(module)
        _fold_literal_conversions(module)
        module.verify()
    except (IndexError, TypeError, AttributeError, NotImplementedError) as e:   # leaks of the reader on bad text
        raise ValueError(f"malformed source: {type(e).__name__}: {e}") from e
    funcs = [o for o in module.body.block.ops if isinstance(o, FuncOp) and o.body.blocks]
    declared = {o.sym_name.data for o in module.body.block.ops if isinstance(o, FuncOp) and not o.body.blocks}
    for o in module.walk():
        if o.name == "func.call" and o.callee.string_value() in declared:
            raise Decline(f"a call of @{o.callee.string_value()}, whose meaning the program does not state", "func.call")
    if len(funcs) != 1:
        raise ValueError(f"expected one source function, found {len(funcs)}")
    return funcs[0]


def body_ops(func: FuncOp) -> list[Operation]:
    """Direct operations in source order; their positions are the public `source_op_index` values."""
    return [o for o in func.body.block.ops if o.name != "func.return"]


def returned(func: FuncOp) -> tuple[SSAValue, ...]:
    return tuple(func.body.block.last_op.operands)


def op_name(op: Operation) -> str:
    n = getattr(op, "op_name", None)
    return n.data if op.name == "builtin.unregistered" and n is not None else op.name


def dtype(t) -> str:
    e = t.element_type if isinstance(t, TensorType) else t
    if isinstance(e, ComplexType):
        return f"complex<{e.element_type}>"
    return str(e)


def shape(t) -> tuple[int, ...]:
    return tuple(t.get_shape()) if isinstance(t, TensorType) else ()


def attr(op: Operation, key: str):
    """Original attribute or property, whichever dictionary carries it."""
    v = op.properties.get(key)
    return op.attributes.get(key) if v is None else v


def arg_name(a: BlockArgument) -> str:
    return a.name_hint or f"arg{a.index}"


def scalar_signature(op: Operation) -> str:
    """`arith.extsi(i8)->i32; ...` for a region op: names the arithmetic in diagnostics."""
    out = []
    for r in op.regions:
        for b in r.blocks:
            out += [f"{op_name(o)}({','.join(dtype(x.type) for x in o.operands)})->{','.join(dtype(x.type) for x in o.results)}"
                    for o in b.ops]
    return "; ".join(out)


def describe(op: Operation) -> str:
    maps = attr(op, "indexing_maps")
    s = f"{op_name(op)} ({', '.join(str(x.type) for x in op.operands)}) -> {', '.join(str(x.type) for x in op.results)}"
    if maps is not None:
        s += " maps=" + str(maps)
    return s + (f" body=[{scalar_signature(op)}]" if op.regions else "")
