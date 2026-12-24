"""Parsing of both carriers into xDSL modules.

The interface dialect uses a custom assembly (`%r = merlin_iface.op %a {attrs} : (T) -> T`), which is
rewritten token-for-token into MLIR's generic form so that one parser and one verifier serve both.
"""
from __future__ import annotations

from xdsl.context import Context
from xdsl.dialects import get_all_dialects
from xdsl.parser import Parser

_DIALECTS = ("builtin", "func", "arith", "tensor", "math", "linalg", "scf", "cf")


def context() -> Context:
    ctx = Context(allow_unregistered=True)
    table = get_all_dialects()
    for name in _DIALECTS:
        ctx.register_dialect(name, table[name])
    return ctx


def is_interface(text: str) -> bool:
    """The interface carrier has no function; its operations are module-level `merlin_iface` ops."""
    return "merlin_iface." in text and "func.func" not in text


def parse_linalg(text: str):
    module = Parser(context(), text).parse_module()
    module.verify()
    return module
