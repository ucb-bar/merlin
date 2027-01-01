"""Build arithmetic for scalar functions and command effects without evaluating symbolic branches."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, overload

if TYPE_CHECKING:
    from .isa.rocc import FieldOrigin


@dataclass(frozen=True, eq=False)
class Formula:
    """Build an expression for the existing checked effect evaluator."""

    node: ast.expr
    is_predicate: bool = False
    origin: FieldOrigin | None = None

    @classmethod
    def constant(cls, value: int) -> Formula:
        return cls(_node(value))

    @classmethod
    def symbol(cls, name: str, *, flag: bool = False, origin: FieldOrigin | None = None) -> Formula:
        root, *attrs = name.split(".")
        if (root != "{bank}" and not root.isidentifier()) or not all(part.isidentifier() for part in attrs):
            raise ValueError(f"invalid effect symbol {name!r}")
        node: ast.expr = ast.Name(id=root, ctx=ast.Load())
        for attr in attrs:
            node = ast.Attribute(value=node, attr=attr, ctx=ast.Load())
        return cls(node, is_predicate=flag if origin is None else origin.encoding.width == 1, origin=origin)

    def __bool__(self) -> Never:
        raise TypeError("use &, | and ~ for symbolic conditions")

    def __str__(self) -> str:
        if isinstance(self.node, ast.BoolOp) and isinstance(self.node.op, ast.And):
            return " and ".join(f"({ast.unparse(x)})" if isinstance(x, (ast.BoolOp, ast.IfExp)) else ast.unparse(x)
                                for x in self.node.values)
        return ast.unparse(self.node)

    def __getattr__(self, name: str) -> Formula:
        if name.startswith("_") or self.origin is not None or not isinstance(self.node, (ast.Name, ast.Attribute)):
            raise AttributeError(name)
        return Formula(ast.Attribute(self.node, name, ast.Load()), is_predicate=self.is_predicate)

    def _binary(self, op: ast.operator, other: Formula | int) -> Formula:
        return Formula(ast.BinOp(self.node, op, _node(other)))

    def _compare(self, op: ast.cmpop, other: Formula | int) -> Formula:
        return Formula(ast.Compare(self.node, [op], [_node(other)]), is_predicate=True)

    # Equality builds a predicate. Python types object equality as a concrete bool.
    def __eq__(self, other: Formula | int) -> Formula:  # type: ignore[override]
        return self._compare(ast.Eq(), other)

    def __ne__(self, other: Formula | int) -> Formula:  # type: ignore[override]
        return self._compare(ast.NotEq(), other)

    def __ge__(self, other: Formula | int) -> Formula:
        return self._compare(ast.GtE(), other)

    def __lt__(self, other: Formula | int) -> Formula:
        return self._compare(ast.Lt(), other)

    def __le__(self, other: Formula | int) -> Formula:
        return self._compare(ast.LtE(), other)

    def __gt__(self, other: Formula | int) -> Formula:
        return self._compare(ast.Gt(), other)

    def __add__(self, other: Formula | int) -> Formula:
        return self._binary(ast.Add(), other)

    def __sub__(self, other: Formula | int) -> Formula:
        return self._binary(ast.Sub(), other)

    def __mul__(self, other: Formula | int) -> Formula:
        return self._binary(ast.Mult(), other)

    def __floordiv__(self, other: Formula | int) -> Formula:
        return self._binary(ast.FloorDiv(), other)

    def __rfloordiv__(self, other: int) -> Formula:
        return Formula(ast.BinOp(_node(other), ast.FloorDiv(), self.node))

    def __mod__(self, other: Formula | int) -> Formula:
        return self._binary(ast.Mod(), other)

    def low(self, width: int) -> Formula:
        return bits(self, 0, width)

    def __lshift__(self, other: Formula | int) -> Formula:
        return self._binary(ast.LShift(), other)

    def __rshift__(self, other: Formula | int) -> Formula:
        return self._binary(ast.RShift(), other)

    def __invert__(self) -> Formula:
        if not self.is_predicate:
            raise TypeError("logical negation needs a predicate or flag")
        return negate(self)

    def _combine(self, other: Formula | int, op: ast.And | ast.Or) -> Formula:
        # Mixing an integer and a comparison is bitwise, as in rounding a significand.
        if not (self.is_predicate and isinstance(other, Formula) and other.is_predicate):
            return self._binary(ast.BitAnd() if isinstance(op, ast.And) else ast.BitOr(), other)
        left = self.node
        terms = left.values if isinstance(left, ast.BoolOp) and isinstance(left.op, type(op)) else [left]
        return Formula(ast.BoolOp(op, [*terms, _node(other)]), is_predicate=True)

    def __and__(self, other: Formula | int) -> Formula:
        return self._combine(other, ast.And())

    def __or__(self, other: Formula | int) -> Formula:
        return self._combine(other, ast.Or())

    def __xor__(self, other: Formula | int) -> Formula:
        if self.is_predicate and isinstance(other, Formula) and other.is_predicate:
            # Keep one-bit parity in the portable arithmetic used by existing layouts.
            return Formula(((self + other) % 2).node, is_predicate=True)
        return self._binary(ast.BitXor(), other)

    def __radd__(self, other: Formula | int) -> Formula:
        return Formula(ast.BinOp(_node(other), ast.Add(), self.node))

    def __rsub__(self, other: Formula | int) -> Formula:
        return Formula(ast.BinOp(_node(other), ast.Sub(), self.node))

    def __rmul__(self, other: Formula | int) -> Formula:
        return Formula(ast.BinOp(_node(other), ast.Mult(), self.node))

    def __rlshift__(self, other: Formula | int) -> Formula:
        return Formula(ast.BinOp(_node(other), ast.LShift(), self.node))


def _node(value: Formula | int) -> ast.expr:
    if isinstance(value, Formula):
        return value.node
    if type(value) is int:
        return ast.Constant(value)
    raise TypeError("an effect operand must be a named field or integer")


def all_of(*values: Formula | int) -> Formula:
    if len(values) < 2:
        raise ValueError("a conjunction needs at least two conditions")
    return Formula(ast.BoolOp(ast.And(), [_node(v) for v in values]), is_predicate=True)


def negate(value: Formula | int) -> Formula:
    return Formula(ast.UnaryOp(ast.Not(), _node(value)), is_predicate=True)


def any_of(*values: Formula | int) -> Formula:
    if len(values) < 2:
        raise ValueError("a disjunction needs at least two conditions")
    return Formula(ast.BoolOp(ast.Or(), [_node(v) for v in values]), is_predicate=True)


def select(test: Formula | int, yes: Formula | int, no: Formula | int) -> Formula:
    predicate = all(isinstance(x, Formula) and x.is_predicate for x in (yes, no))
    return Formula(ast.IfExp(_node(test), _node(yes), _node(no)), is_predicate=predicate)


def _call(name: str, *args: Formula | int) -> Formula:
    return Formula(ast.Call(ast.Name(name, ast.Load()), [_node(arg) for arg in args], []))


def minimum(a: Formula | int, b: Formula | int) -> Formula:
    return _call("min", a, b)


@overload
def maximum(a: Formula, b: Formula | int) -> Formula: ...


@overload
def maximum(a: int, b: Formula) -> Formula: ...


@overload
def maximum(a: int, b: int) -> int: ...


def maximum(a: Formula | int, b: Formula | int) -> Formula | int:
    return max(a, b) if type(a) is int and type(b) is int else _call("max", a, b)


def bits(value: Formula | int, low: int, width: int) -> Formula:
    return _call("bits", value, low, width)


def popcount(value: Formula) -> Formula:
    """Count set bits in an unsigned operand."""
    return _call("popcount", value)


def sext(value: Formula | int, width: int) -> Formula:
    return _call("sext", value, width)


@overload
def ceil_div(count: Formula, size: Formula | int) -> Formula: ...


@overload
def ceil_div(count: int, size: Formula) -> Formula: ...


@overload
def ceil_div(count: int, size: int) -> int: ...


def ceil_div(count: Formula | int, size: Formula | int) -> Formula | int:
    return (count + (size - 1)) // size if type(size) is int else (count + size - 1) // size


class Symbols:
    """Command operands, named intermediates and configuration paths resolved at binding."""

    def __init__(self, *, flags: bool = False) -> None:
        self._flags = flags

    def __getattr__(self, name: str) -> Formula:
        if name.startswith("_"):
            raise AttributeError(name)
        return Formula.symbol(name, flag=self._flags)


UNKNOWN = Formula(ast.Constant(None), is_predicate=True)


def implies(condition: Formula, consequence: Formula) -> Formula:
    """Require a constraint only in the selected mode."""
    return any_of(negate(condition), consequence)


def within(shape: tuple[Formula, ...], bounds: tuple[Formula | int, ...]) -> tuple[Formula, ...]:
    """Compare corresponding extents, preserving the order of the declared axes."""
    if not shape or len(shape) != len(bounds):
        raise ValueError("expected one bound for each dimension")
    return tuple(n <= bound for n, bound in zip(shape, bounds, strict=True))


def positive_counts(width: int, *extents: Formula) -> tuple[Formula, ...]:
    """A nonempty extent must fit in the available unsigned counter bits."""
    if type(width) is not int or not 1 <= width <= 64 or not extents:
        raise ValueError("expected counter width and one or more extents")
    return tuple(all_of(n > 0, n < 1 << width)
                 for n in extents)
