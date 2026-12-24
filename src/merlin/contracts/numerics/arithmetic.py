"""Portable scalar integer expressions.

Expressions use the existing ScalarFunction record: name, arguments, result,
and expression. Intermediate binary operations wrap to signed i64, and the
declared result is narrowed at the return. No Python expression is executed.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import operator


_BINARY = {ast.Add: ("addi", operator.add), ast.Sub: ("subi", operator.sub),
           ast.Mult: ("muli", operator.mul), ast.BitAnd: ("andi", operator.and_),
           ast.BitOr: ("ori", operator.or_), ast.BitXor: ("xori", operator.xor)}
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
    return {"kind": "floating", "name": name, "bits": bits}


def scalar(name: str, arguments, result, expression: str, constants=None) -> dict:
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
        if isinstance(node, ast.IfExp):
            return ["select", capture(node.test), capture(node.body), capture(node.orelse)]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max")
                and len(node.args) == 2 and not node.keywords):
            left, right = map(capture, node.args)
            return ["select", ["compare", "slt" if node.func.id == "min" else "sgt", left, right], left, right]
        raise ValueError(f"unsupported scalar expression: {ast.dump(node, include_attributes=False)}")

    if not isinstance(expression, str) or len(expression) > 8192:
        raise ValueError("scalar expression must be a string of at most 8192 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 512:
        raise ValueError("scalar expression is too large")
    record = {"name": name, "arguments": args, "result": list(result), "expression": capture(tree.body)}
    validate_scalar(record)
    return record


def validate_scalar(record: dict) -> None:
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
        elif op == "select" and len(args) == 3:
            children = args
        elif op == "compare" and len(args) == 3 and args[0] in {v[0] for v in _COMPARE.values()}:
            children = args[1:]
        else:
            raise ValueError(f"unsupported scalar node {op!r}")
        for child in children:
            check(child, depth + 1)
    check(record["expression"])


def validate_product(name: str, record: dict) -> None:
    """How the hardware adds up products, an entry of ``products`` in nums.py.

    ``sums`` has the type of the partial sum after each product: [exponent bits, fraction bits], or the width of an integer.
    The list repeats, and each pass over it is a window whose sum is then added to the ``total``, a format of the design.
    ``overflow`` says what happens to a partial sum that leaves its type. ``operands`` lists the element codes the multiplier
    takes, as ranges. All finite ones are taken without it. A product is exact, unless it is cut to ``fraction_bits``,
    set to zero ``flush_below`` a number, and held at a ``limit``. ``model`` names a reference in Merlin that evaluates
    what these fields cannot say.
    """
    rounding = {"fraction_bits", "rounding", "flush_below", "limit"}
    if not {"sums", "overflow", "total"} <= set(record) <= {"sums", "overflow", "total", "operands", "model"} | rounding:
        raise ValueError(f"product {name}: unknown fields")
    if rounding & set(record) and (not rounding <= set(record) or record["rounding"] != "toward_zero"):
        raise ValueError(f"product {name}: a rounded product needs {', '.join(sorted(rounding))}, with rounding toward_zero")
    if not record["sums"] or record["overflow"] not in ("infinity", "saturate", "wrap"):
        raise ValueError(f"product {name}: unknown arithmetic")


def _word(bits, is_signed):
    if type(bits) is not int or not 1 <= bits <= 32 or type(is_signed) is not bool:
        raise ValueError("scalar ports require a 1 to 32-bit width and explicit signedness")


def wrap(value: int, bits: int, is_signed: bool) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if is_signed and value >= 1 << (bits - 1) else value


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

    def __init__(self, record):
        validate_scalar(record)
        self._record = deepcopy(record)

    def __call__(self, *values):
        return _evaluate(self._record, values)


def evaluate_scalar(record: dict, *values: int) -> int:
    return ScalarEvaluator(record)(*values)


def bounded_signed_dot(design, mapping, k):
    return signed_dot_derivation(design, mapping, k) is not None


def signed_dot_derivation(design, mapping, k):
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
