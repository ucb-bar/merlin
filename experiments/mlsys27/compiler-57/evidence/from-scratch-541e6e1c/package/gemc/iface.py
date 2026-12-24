"""The merlin_iface carrier: text -> typed operation list."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from xdsl.dialects.builtin import ArrayAttr, BoolAttr, FloatAttr, IntegerAttr, StringAttr
from xdsl.parser import Parser

from .errors import Decline


@dataclass
class Op:
    name: str            # mnemonic without the dialect prefix
    result: str | None   # SSA name
    operands: list       # SSA names
    attrs: dict
    types: list = field(default_factory=list)   # operand types: (shape, dtype) or an opaque string
    out: object = None                          # result type
    index: int = 0


_LINE = re.compile(r"^\s*(?:%([\w.$-]+)\s*=\s*)?merlin_iface\.(\w+)\s*(.*)$", re.S)


def _split(s, sep=","):
    out, depth, cur, quoted = [], 0, "", False
    for ch in s:
        if ch == '"':
            quoted = not quoted
        if not quoted:
            depth += ch in "([{<"
            depth -= ch in ")]}>"
        if ch == sep and depth == 0 and not quoted:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _type(s):
    s = s.strip()
    m = re.fullmatch(r"tensor<((?:\d+x)*)(\w+)>", s)
    if not m:
        return s
    return tuple(int(d) for d in m.group(1).split("x") if d), m.group(2)


def _value(a):
    if isinstance(a, StringAttr):
        return a.data
    if isinstance(a, IntegerAttr):
        v = a.value.data
        return bool(v) if str(a.type) == "i1" else v
    if isinstance(a, FloatAttr):
        return a.value.data
    if isinstance(a, ArrayAttr):
        return [_value(x) for x in a.data]
    return str(a)


def _attrs(text, ctx):
    if not text:
        return {}
    parsed = Parser(ctx, text).parse_optional_attr_dict()
    return {k: _value(v) for k, v in parsed.items()}


def _balanced(s):
    """Length of the leading brace-delimited attribute dictionary of s."""
    depth, quoted = 0, False
    for i, ch in enumerate(s):
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                return i + 1
    raise ValueError("unterminated attribute dictionary")


def _statements(text):
    """One string per operation: an operation may span lines, so split where the next one starts."""
    body = text[text.index("{", text.index("}") if "attributes" in text.split("{", 1)[0] else 0) + 1:text.rindex("}")]
    starts = [m.start() for m in re.finditer(r"^[ \t]*(?:%[\w.$-]+\s*=\s*)?merlin_iface\.\w+", body, re.M)]
    return [body[a:b] for a, b in zip(starts, starts[1:] + [len(body)])]


def parse(text):
    from .parse import context
    ctx = context()
    m = re.search(r'merlin_iface\.version\s*=\s*"([^"]*)"', text)
    if m is None or m.group(1) != "0.1":
        raise ValueError(f"unsupported merlin_iface version {m and m.group(1)!r}")
    ops, known = [], set()
    for stmt in _statements(text):
        res, name, rest = _LINE.match(stmt).groups()
        rest = re.sub(r"//[^\n]*", "", rest).strip()
        operands = []
        brace = rest.find("{")
        colon = _split(rest, ":")
        if brace >= 0 and rest[:brace].count(":") == 0:
            head, tail = rest[:brace], rest[brace:]
            n = _balanced(tail)
            attrs, sig = _attrs(tail[:n], ctx), tail[n:].lstrip().removeprefix(":").strip()
        else:
            head, attrs, sig = colon[0], {}, rest.split(":", 1)[1].strip()
        operands = [o.lstrip("%") for o in _split(head) if o]
        for o in operands:
            if o not in known:
                raise ValueError(f"use of undefined value %{o}")
        if "->" in sig:
            a, r = sig.rsplit("->", 1)
            types = [_type(t) for t in _split(a.strip()[1:-1])]
            out = None if r.strip() == "()" else _type(r)
        else:
            types, out = [], _type(sig)
        ops.append(Op(name, res, operands, attrs, types, out, len(ops)))
        if res:
            if res in known:
                raise ValueError(f"redefinition of %{res}")
            known.add(res)
    if not ops:
        raise ValueError("empty interface program")
    return ops


def describe(op):
    return f"merlin_iface.{op.name} {op.types} -> {op.out} {op.attrs}"


__all__ = ["Op", "parse", "describe", "Decline", "BoolAttr"]
