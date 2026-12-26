"""Build arithmetic for scalar functions and command effects without evaluating symbolic branches."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class Formula:
    """Build an expression for the existing checked effect evaluator."""

    node: ast.expr

    @classmethod
    def constant(cls, value):
        return cls(_node(value))

    @classmethod
    def symbol(cls, name):
        root, *attrs = name.split(".")
        if (root != "{bank}" and not root.isidentifier()) or not all(part.isidentifier() for part in attrs):
            raise ValueError(f"invalid effect symbol {name!r}")
        node = ast.Name(id=root, ctx=ast.Load())
        for attr in attrs:
            node = ast.Attribute(value=node, attr=attr, ctx=ast.Load())
        return cls(node)

    def __bool__(self):
        raise TypeError("use all_of() and negate() for symbolic conditions")

    def __str__(self):
        if isinstance(self.node, ast.BoolOp) and isinstance(self.node.op, ast.And):
            return " and ".join(f"({ast.unparse(x)})" if isinstance(x, ast.BoolOp) else ast.unparse(x)
                                for x in self.node.values)
        return ast.unparse(self.node)

    def __getattr__(self, name):
        if name.startswith("_") or not isinstance(self.node, (ast.Name, ast.Attribute)):
            raise AttributeError(name)
        return Formula(ast.Attribute(self.node, name, ast.Load()))

    def _binary(self, op, other):
        return Formula(ast.BinOp(self.node, op, _node(other)))

    def _compare(self, op, other):
        return Formula(ast.Compare(self.node, [op], [_node(other)]))

    def __eq__(self, other):
        return self._compare(ast.Eq(), other)

    def __ne__(self, other):
        return self._compare(ast.NotEq(), other)

    def __ge__(self, other):
        return self._compare(ast.GtE(), other)

    def __lt__(self, other):
        return self._compare(ast.Lt(), other)

    def __le__(self, other):
        return self._compare(ast.LtE(), other)

    def __gt__(self, other):
        return self._compare(ast.Gt(), other)

    def __add__(self, other):
        return self._binary(ast.Add(), other)

    def __sub__(self, other):
        return self._binary(ast.Sub(), other)

    def __mul__(self, other):
        return self._binary(ast.Mult(), other)

    def __floordiv__(self, other):
        return self._binary(ast.FloorDiv(), other)

    def __mod__(self, other):
        return self._binary(ast.Mod(), other)


    def __lshift__(self, other):
        return self._binary(ast.LShift(), other)

    def __rshift__(self, other):
        return self._binary(ast.RShift(), other)

    def __and__(self, other):
        return self._binary(ast.BitAnd(), other)

    def __or__(self, other):
        return self._binary(ast.BitOr(), other)

    def __radd__(self, other):
        return Formula(ast.BinOp(_node(other), ast.Add(), self.node))

    def __rsub__(self, other):
        return Formula(ast.BinOp(_node(other), ast.Sub(), self.node))

    def __rmul__(self, other):
        return Formula(ast.BinOp(_node(other), ast.Mult(), self.node))

    def __rlshift__(self, other):
        return Formula(ast.BinOp(_node(other), ast.LShift(), self.node))


def _node(value):
    if isinstance(value, Formula):
        return value.node
    if type(value) is int:
        return ast.Constant(value)
    raise TypeError("an effect operand must be a named field or integer")


def all_of(*values):
    if len(values) < 2:
        raise ValueError("a conjunction needs at least two conditions")
    return Formula(ast.BoolOp(ast.And(), [_node(v) for v in values]))


def negate(value):
    return Formula(ast.UnaryOp(ast.Not(), _node(value)))


def any_of(*values):
    if len(values) < 2:
        raise ValueError("a disjunction needs at least two conditions")
    return Formula(ast.BoolOp(ast.Or(), [_node(v) for v in values]))


def select(test, yes, no):
    return Formula(ast.IfExp(_node(test), _node(yes), _node(no)))


def _call(name, *args):
    return Formula(ast.Call(ast.Name(name, ast.Load()), [_node(arg) for arg in args], []))


def minimum(a, b):
    return _call("min", a, b)


def maximum(a, b):
    return _call("max", a, b)


def bits(value, low, width):
    return _call("bits", value, low, width)


def sext(value, width):
    return _call("sext", value, width)


def ceil_div(count, size):
    return (count + (size - 1)) // size if type(size) is int else (count + size - 1) // size


class Symbols:
    """Command operands, named intermediates and configuration paths resolved at binding."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Formula.symbol(name)


UNKNOWN = Formula(ast.Constant(None))
