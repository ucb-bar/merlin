"""Portable scalar integer expressions.

Expressions use the existing ScalarFunction record: name, arguments, result,
and expression. Intermediate binary operations wrap to signed i64, and the
declared result is narrowed at the return. No Python expression is executed.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, TypedDict

from ..formulas import Formula
from ..views import Record
from .declarations import STANDARD_FLOATS, Word, lane

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ..model import Design

_BINARY = {ast.Add: ("addi", operator.add), ast.Sub: ("subi", operator.sub),
           ast.Mult: ("muli", operator.mul), ast.BitAnd: ("andi", operator.and_),
           ast.BitOr: ("ori", operator.or_), ast.BitXor: ("xori", operator.xor),
           ast.LShift: ("shli", operator.lshift), ast.RShift: ("shrsi", operator.rshift)}
_COMPARE = {ast.Lt: ("slt", operator.lt), ast.LtE: ("sle", operator.le),
            ast.Gt: ("sgt", operator.gt), ast.GtE: ("sge", operator.ge),
            ast.Eq: ("eq", operator.eq), ast.NotEq: ("ne", operator.ne)}


def signed(bits: int) -> dict:
    if type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("integer formats require 1 to 64 bits")
    return {"kind": "signed_integer", "bits": bits}


def signed_bounds(bits: int) -> tuple[int, int]:
    magnitude = 1 << (bits - 1)
    return -magnitude, magnitude - 1


def unsigned(bits: int) -> dict:
    """Unsigned storage words, including packed floating-point operand bytes."""
    if type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("integer formats require 1 to 64 bits")
    return {"kind": "unsigned_integer", "bits": bits}


def floating(name: str, bits: int) -> dict:
    if not isinstance(name, str) or not name or type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("floating formats require a name and bit width")
    if (fmt := STANDARD_FLOATS.get(name)) is not None and fmt.bits == bits:
        return fmt.record()
    return {"kind": "floating", "name": name, "bits": bits}


class ScalarFunction(TypedDict):
    """The portable, validated output of a word equation."""

    name: str
    arguments: list[list[str | int | bool]]
    result: list[int | bool]
    expression: list[object]


def word_equation(function: Callable[..., Formula | int]) -> ScalarFunction:
    """Trace annotated storage words to the same checked integer IR as scalar()."""
    from inspect import Parameter, signature

    def port(annotation):
        from typing import Annotated, get_args, get_origin

        if get_origin(annotation) is Annotated:
            base, *metadata = get_args(annotation)
            if base not in (int, Formula) or len(metadata) != 1:
                raise TypeError("word ports require Annotated[int, signed(width) or unsigned(width)]")
            annotation, = metadata
        if not isinstance(annotation, dict) or annotation.get("kind") not in ("signed_integer", "unsigned_integer"):
            raise TypeError("word ports require signed(width) or unsigned(width)")
        return annotation["bits"], annotation["kind"] == "signed_integer"

    sig = signature(function)
    args = []
    for p in sig.parameters.values():
        if p.kind != Parameter.POSITIONAL_OR_KEYWORD or p.default is not Parameter.empty:
            raise TypeError("word ports must be positional without defaults")
        args.append((p.name, *port(p.annotation)))
    result = function(*(Formula.symbol(name) for name in sig.parameters))
    if not isinstance(result, Formula):
        raise TypeError("return an equation over the declared ports")
    return scalar(function.__name__, args, port(sig.return_annotation), result.node)


class WordEquations:
    """Name each checked word equation once, in the order declared by this arithmetic view."""

    def __init__(self) -> None:
        self.functions: dict[str, ScalarFunction] = {}

    def equation(self, function: Callable[..., Formula | int]) -> ScalarFunction:
        rule = word_equation(function)
        if rule["name"] in self.functions:
            raise ValueError(f"duplicate word equation {rule['name']}")
        self.functions[rule["name"]] = rule
        return rule

    def lane(self, operation: str, function: ScalarFunction, output: str = "result", *,
             input_format: str = "result", **extra: object) -> Record:
        if not isinstance(function, dict) or self.functions.get(function.get("name", "")) is not function:
            raise ValueError(f"{operation} requires a word equation from this arithmetic view")
        return dict(lane(operation, format=input_format, rounding="function"),
                    function=function["name"], output=output, **extra)


def scalar(name: str, arguments, result, expression: str | ast.expr, constants=None) -> ScalarFunction:
    """Capture a single pure integer expression into the shared scalar format."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("scalar function requires an identifier")
    args = [list(arg) for arg in arguments]
    names = [arg[0] for arg in args]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n.isidentifier() for n in names):
        raise ValueError("scalar arguments must be distinct identifiers")
    bindings = {key: ["arg", key] for key in names}
    for key, value in (constants or {}).items():
        if key in bindings or not key.isidentifier() or type(value) is not int or not -(1 << 63) <= value < 1 << 63:
            raise ValueError("invalid scalar constant")
        bindings[key] = ["const", value]

    def capture(node):
        if isinstance(node, ast.Name) and node.id in bindings:
            return bindings[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int and -(1 << 63) <= node.value < 1 << 63:
            return ["const", node.value]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return ["subi", ["const", 0], capture(node.operand)]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return [_BINARY[type(node.op)][0], capture(node.left), capture(node.right)]
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return ["compare", _COMPARE[type(node.ops[0])][0], capture(node.left), capture(node.comparators[0])]
        if isinstance(node, ast.BoolOp) and all(
            isinstance(v, ast.Compare | ast.BoolOp) or isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.Not)
            for v in node.values
        ):
            # Comparisons produce exactly zero or one in the integer expression format.
            op = "andi" if isinstance(node.op, ast.And) else "ori"
            first, *rest = node.values
            result = capture(first)
            for term in rest:
                result = [op, result, capture(term)]
            return result
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return ["compare", "eq", capture(node.operand), ["const", 0]]
        if isinstance(node, ast.IfExp):
            return ["select", capture(node.test), capture(node.body), capture(node.orelse)]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max")
                and len(node.args) == 2 and not node.keywords):
            left, right = map(capture, node.args)
            return ["select", ["compare", "slt" if node.func.id == "min" else "sgt", left, right], left, right]
        raise ValueError(f"unsupported scalar expression: {ast.dump(node, include_attributes=False)}")

    if isinstance(expression, str) and len(expression) <= 8192:
        expression = ast.parse(expression, mode="eval").body
    if not isinstance(expression, ast.expr):
        raise ValueError("expected a scalar expression of at most 8192 characters")
    if sum(1 for _ in ast.walk(expression)) >= 512:
        raise ValueError("scalar expression is too large")
    record: ScalarFunction = {
        "name": name, "arguments": args, "result": list(result), "expression": capture(expression),
    }
    validate_scalar(record)
    return record


def validate_scalar(record: Mapping[str, Any]) -> None:
    if set(record) != {"name", "arguments", "result", "expression"}:
        raise ValueError("invalid scalar record fields")
    if not isinstance(record["name"], str) or not record["name"].isidentifier():
        raise ValueError("invalid scalar function name")
    names = []
    for name, bits, is_signed in record["arguments"]:
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("invalid scalar argument name")
        _word(bits, is_signed)
        names.append(name)
    _word(*record["result"])

    def check(expr, depth=0):
        if depth > 64 or not isinstance(expr, (list, tuple)) or not expr:
            raise ValueError("invalid or excessively nested scalar expression")
        op, *args = expr
        if op == "arg" and len(args) == 1 and args[0] in names:
            return
        if op == "const" and len(args) == 1 and type(args[0]) is int and -(1 << 63) <= args[0] < 1 << 63:
            return
        if op in {v[0] for v in _BINARY.values()} and len(args) == 2:
            children = args
            if op in {"shli", "shrsi"}:
                # Every dynamic amount must be masked before the i64 shift.
                match args[1]:
                    case ["const", n] | ["andi", _, ["const", n]] if type(n) is int and 0 <= n < 64:
                        pass
                    case _:
                        raise ValueError("a scalar shift takes a constant amount from 0 to 63 or a masked amount")
        elif op == "select" and len(args) == 3:
            children = args
        elif op == "compare" and len(args) == 3 and args[0] in {v[0] for v in _COMPARE.values()}:
            children = args[1:]
        else:
            raise ValueError(f"unsupported scalar node {op!r}")
        for child in children:
            check(child, depth + 1)
    check(record["expression"])


def _word(bits, is_signed):
    if type(bits) is not int or not 1 <= bits <= 32 or type(is_signed) is not bool:
        raise ValueError("scalar ports require a 1 to 32-bit width and explicit signedness")


def wrap(value: Word, bits: int, is_signed: bool) -> Word:
    """Wrap an integer or its symbolic expression at the declared word width."""
    mask = (1 << bits) - 1
    if not is_signed:
        return value & mask
    sign = 1 << (bits - 1)
    return ((value + sign) & mask) - sign


def _evaluate(record: dict, values) -> int:
    if len(values) != len(record["arguments"]):
        raise ValueError("wrong number of scalar operands")
    bound = {}
    for (name, bits, is_signed), value in zip(record["arguments"], values):
        if type(value) is not int or wrap(value, bits, is_signed) != value:
            raise ValueError(f"{name}: operand does not fit its declared type")
        bound[name] = value
    binary = dict(_BINARY.values())
    comparisons = dict(_COMPARE.values())

    def execute(expr):
        op, *args = expr
        if op == "arg":
            return bound[args[0]]
        if op == "const":
            return args[0]
        if op == "select":
            return execute(args[1] if execute(args[0]) else args[2])
        if op == "compare":
            return int(comparisons[args[0]](execute(args[1]), execute(args[2])))
        return wrap(binary[op](execute(args[0]), execute(args[1])), 64, True)
    return wrap(execute(record["expression"]), *record["result"])


class ScalarEvaluator:
    """Validate and snapshot an expression once before repeated interpretation."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        validate_scalar(record)
        self._record = deepcopy(dict(record))

    def record(self) -> dict[str, Any]:
        """Export a copy so changing a declaration cannot change evaluation in place."""
        return deepcopy(self._record)

    def batch(self, *values: int | NDArray[Any]) -> NDArray[np.int64]:
        """Evaluate all broadcast input tuples, checking each port before narrowing."""
        from .arrays import batch

        return batch(self._record, values)

    def __call__(self, *values: int) -> int:
        return _evaluate(self._record, values)


def evaluate_scalar(record: Mapping[str, Any], *values: int) -> int:
    return ScalarEvaluator(record)(*values)


def bounded_signed_dot(design, mapping, k):
    return signed_dot_derivation(design, mapping, k) is not None


def signed_dot_derivation(design: Design, mapping: str, k: int) -> dict[str, Any] | None:
    """Certify the scalar recurrence and the no-wrap invariant of every reduction prefix."""
    row = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][row["reduction"]]
    if type(k) is not int or k < 1 or rule["unsupported"] or not design.tile_storage(mapping)["fits"]:
        return None
    formats = design.numerics["formats"]
    if any(formats[rule[key]]["kind"] != "signed_integer" for key in ("operand", "partial_sum", "accumulator", "result")):
        return None
    if [formats[rule[key]]["bits"] for key in ("operand", "accumulator", "result")] != [8, 32, 32]:
        return None
    partial = formats[rule["partial_sum"]]["bits"]
    accumulator = formats[rule["accumulator"]]["bits"]
    max_operand_magnitude = 1 << (formats[rule["operand"]]["bits"] - 1)
    panel_length = min(k, row["tile"][2])
    panel_bound = panel_length * max_operand_magnitude**2
    full_bound = k * max_operand_magnitude**2
    if panel_bound >= 1 << (partial - 1) or full_bound >= 1 << (accumulator - 1):
        return None
    equations = _dot_equations(design, rule)
    if equations is None:
        return None
    return {"equations": equations, "reduction_length": k, "panel_length": panel_length,
            "partial_abs_bound": panel_bound, "partial_signed_bits": partial, "sum_abs_bound": full_bound,
            "accumulator_signed_bits": accumulator}


def _dot_equations(design, rule):
    from .equivalence import prove_equation

    proofs = {}
    for role in ("mac", "add", "readout"):
        fn = design.numerics["functions"][rule[role]]
        ports = [["arg", name] for name, _, _ in fn["arguments"]]
        if role == "mac":
            a, b, c = ports
            expected = ["addi", c, ["muli", a, b]]
        elif role == "add":
            expected = ["addi", *ports]
        else:
            expected, = ports
        proof = prove_equation(fn, expected)
        if proof is None:
            return None
        proofs[role] = proof
    return proofs


def signed_dot_equations(design, rule):
    return _dot_equations(design, rule) is not None
