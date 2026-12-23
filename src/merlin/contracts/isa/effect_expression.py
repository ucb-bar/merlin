"""Checked integer expressions over command operands and hardware constants."""

import ast
import operator



class EffectError(ValueError):
    pass


def _exact(left, right):
    """Division that must come out even, such as a size in tiles."""
    if right == 0 or left % right:
        raise EffectError(f"{left} is not a multiple of {right}")
    return left // right


FUNCTIONS = {"bits": lambda v, low, width: (v >> low) & ((1 << width) - 1),
             "sext": lambda v, width: (v & ((1 << width) - 1)) - ((v >> (width - 1) & 1) << width),
             "min": min, "max": max}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Div: _exact, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge}


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


class Expr:
    """An integer expression over named values; any unknown input makes the result unknown."""

    def __init__(self, text: str, names: set[str]):
        self.text = text
        self.names: set[str] = set()
        try:
            self.tree = ast.parse(text, mode="eval").body
        except SyntaxError as error:
            raise EffectError(f"{text!r}: {error.msg}") from None
        self._check(self.tree, names)

    def _check(self, node, names) -> None:
        name = _dotted(node)
        if name is not None:
            if name not in names:
                raise EffectError(f"{self.text!r}: {name} is not a field, operand or constant")
            self.names.add(name)
        elif isinstance(node, ast.Constant) and (type(node.value) is int or node.value is None):
            pass  # None: a value the description cannot know
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            self._check(node.left, names)
            self._check(node.right, names)
        elif isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub))):
            for child in getattr(node, "values", None) or [node.operand]:
                self._check(child, names)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            self._check(node.left, names)
            self._check(node.comparators[0], names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            for arg in node.args:
                self._check(arg, names)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "latest"
              and not node.keywords and len(node.args) == 2 and _dotted(node.args[0]) is not None):
            self._check(node.args[0], names)
            self._check(node.args[1], names)
        else:
            raise EffectError(f"{self.text!r}: unsupported {type(node).__name__}")

    def __call__(self, env: dict) -> int | None:
        return self._eval(self.tree, env)

    def _eval(self, node, env):
        name = _dotted(node)
        if name is not None:
            return env.get(name)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BoolOp):
            values = [self._eval(v, env) for v in node.values]
            if isinstance(node.op, ast.And):
                return 0 if any(v == 0 for v in values) else None if None in values else 1
            return 1 if any(v for v in values) else None if None in values else 0
        if isinstance(node, ast.Call) and node.func.id == "latest":
            name = _dotted(node.args[0])
            return env[name] if name in env else self._eval(node.args[1], env)
        if isinstance(node, ast.Call):
            args = [self._eval(a, env) for a in node.args]
            return None if None in args else FUNCTIONS[node.func.id](*args)
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, env)
            return None if v is None else (int(not v) if isinstance(node.op, ast.Not) else -v)
        if isinstance(node, ast.Compare):
            a, b = self._eval(node.left, env), self._eval(node.comparators[0], env)
            return None if a is None or b is None else int(_COMPARE[type(node.ops[0])](a, b))
        a, b = self._eval(node.left, env), self._eval(node.right, env)
        if a is None or b is None or (type(node.op) in (ast.FloorDiv, ast.Mod) and b == 0):
            return None
        return _BINARY[type(node.op)](a, b)
