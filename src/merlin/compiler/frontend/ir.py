"""The MLIR a capture bundle carries: parsing, printing, recognition and census.

Text is parsed exactly as received with upstream xDSL dialects. There is no repair
path: a program that does not parse is refused. ``quant_ext`` ops are not registered;
they parse as ``builtin.unregistered`` and are admitted by ``frontend.quant``.
"""

from __future__ import annotations

import io
from collections import Counter
from math import prod
from typing import Any

from xdsl.context import Context
from xdsl.dialects.arith import Arith, FloatingPointLikeBinaryOperation
from xdsl.dialects.builtin import Builtin, ModuleOp, SymbolRefAttr, TensorType
from xdsl.dialects.cf import Cf
from xdsl.dialects.func import CallOp, Func, FuncOp
from xdsl.dialects.linalg import Linalg
from xdsl.dialects.math import Math
from xdsl.dialects.scf import Scf
from xdsl.dialects.tensor import Tensor
from xdsl.ir import Dialect, ErasedSSAValue
from xdsl.irdl import irdl_op_definition, traits_def
from xdsl.printer import Printer
from xdsl.traits import Pure, SymbolTable
from xdsl.utils.symbol_table import SymbolTableCollection

from merlin.common.xdsl_parse import DenseFloatParser


@irdl_op_definition
class RemfOp(FloatingPointLikeBinaryOperation):
    """MLIR's ``arith.remf``, which xDSL does not define. The result has the sign of the dividend, as C's ``fmod``."""

    name = "arith.remf"
    traits = traits_def(Pure())


def context(*, dialects: tuple[Dialect, ...] = ()) -> Context:
    ctx = Context(allow_unregistered=True)
    for dialect in (Builtin, Func, Arith, Math, Linalg, Tensor, Scf, Cf, *dialects):
        ctx.load_dialect(dialect)
    ctx.load_op(RemfOp)
    return ctx


def parse(text: str, *, dialects: tuple[Dialect, ...] = ()) -> ModuleOp:
    return DenseFloatParser(context(dialects=dialects), text).parse_module()


def generic_form(text: str, *, timeout: float = 120) -> str:
    """Ask native MLIR to read custom syntax and print the generic operation form."""
    from subprocess import run

    from merlin.runtime.artifact import llvm_tool

    result = run([llvm_tool("mlir-opt"), "--allow-unregistered-dialect", "--mlir-print-op-generic"],
                 input=text, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise ValueError(f"mlir-opt could not read the IR: {result.stderr.strip()[-1500:]}")
    return result.stdout


def parse_stage(text: str, *, timeout: float = 120) -> ModuleOp:
    """Read an OOT stage, including LLVM, without importing candidate Python code."""
    from xdsl.dialects.llvm import LLVM
    from xdsl.utils.exceptions import ParseError

    def read(source):
        return DenseFloatParser(context(dialects=(LLVM,)), source).parse_module()

    try:
        return read(text)
    except ParseError:
        return read(generic_form(text, timeout=timeout))


def print_generic(module: ModuleOp) -> str:
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue()


def verify(module: ModuleOp) -> None:
    """``module.verify()`` with one symbol table for all calls, where xDSL scans the module for each callee.

    Only a call that plainly agrees with its callee passes here. xDSL checks every other operation and call.
    """
    tables = SymbolTableCollection()
    for op in module.walk():
        if not (isinstance(op, CallOp) and _agrees_with_callee(op, tables)):
            op.verify(verify_nested_ops=False)
        for region, block in ((region, block) for region in op.regions for block in region.blocks):
            if block.first_op is None or not all(region.is_ancestor(use.operation) for arg in block.args for use in arg.uses):
                block.verify()
            if block.parent is not region or any(child.parent is not block for child in block.ops):
                raise ValueError("a block or an operation has another parent than the one that holds it")


def _agrees_with_callee(call: CallOp, tables: SymbolTableCollection) -> bool:
    name = call.properties.get("callee")
    scope = call.parent_op()
    while scope is not None and not scope.has_trait(SymbolTable):  # as xDSL, stops at an unregistered operation
        scope = scope.parent_op()
    if (len(call.properties) != 1 or not isinstance(name, SymbolRefAttr) or name.nested_references.data
            or not isinstance(scope, ModuleOp)):
        return False
    callee = tables.lookup_symbol_in(scope, name)
    return (isinstance(callee, FuncOp) and tuple(callee.function_type.inputs) == tuple(call.operand_types)
            and tuple(callee.function_type.outputs) == tuple(call.result_types)
            and call.next_op is not None and not call.successors and not call.regions
            and not any(isinstance(value, ErasedSSAValue) for value in call.operands)
            and all(call.parent_region().is_ancestor(use.operation) for value in call.results for use in value.uses))


def same_typed_graph(actual, expected) -> bool:
    """Compare SSA edges and types, including results unused by later operations."""
    return actual.is_structurally_equivalent(expected) and all(
        left.result_types == right.result_types
        for left, right in zip(actual.walk(), expected.walk(), strict=True)
    )


def print_custom(op: Any) -> str:
    stream = io.StringIO()
    Printer(stream=stream).print_op(op)
    return stream.getvalue()


def op_name(op: Any) -> str:
    """The op's name, with unregistered ops under their own name (e.g. ``quant_ext.*``)."""
    if op.name == "builtin.unregistered":
        return op.op_name.data
    return op.name


def entry_function(module: ModuleOp) -> Any:
    from merlin.common.placed_ir import PLACEMENT

    functions = [op for op in module.ops if op.name == "func.func" and op.body.blocks
                 and PLACEMENT not in op.attributes]
    if len(functions) != 1:
        raise ValueError(f"expected one function with a body, found {len(functions)}")
    return functions[0]


def element_type(value_type: Any) -> str | None:
    return str(value_type.element_type) if isinstance(value_type, TensorType) else None


def _maps(op: Any) -> list[str]:
    return [str(m.data) for m in op.indexing_maps.data]


def _iterators(op: Any) -> list[str]:
    return [str(i.data) for i in op.iterator_types.data]


_MATMUL_MAPS = (
    ["(d0, d1, d2) -> (d0, d2)", "(d0, d1, d2) -> (d2, d1)", "(d0, d1, d2) -> (d0, d1)"],
    ["(d0, d1, d2, d3) -> (d0, d1, d3)", "(d0, d1, d2, d3) -> (d0, d3, d2)", "(d0, d1, d2, d3) -> (d0, d1, d2)"],
)
# The weights and result of a convolution; its image map holds the geometry (discovery.convolution_window).
_WINDOW_MAPS = ["(d0, d1, d2, d3, d4, d5, d6) -> (d1, d4, d5, d6)", "(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)"]


def is_zero_splat(value: Any) -> bool:
    """``value`` is ``tensor.splat`` (or ``linalg.fill``) of an integer or float constant 0."""
    owner = getattr(value, "owner", None)
    if getattr(owner, "name", None) not in ("tensor.splat", "linalg.fill"):
        return False
    scalar = getattr(owner.operands[0], "owner", None)
    if getattr(scalar, "name", None) != "arith.constant":
        return False
    attribute = scalar.properties["value"]
    return getattr(getattr(attribute, "value", None), "data", None) in (0, 0.0)


def fp32_matmul(op: Any) -> bool:
    """Recognize a zero-initialized, rank-two FP32 matrix product from maps, scalar body and SSA edges."""
    return _canonical_product(op, rank=2)


def fp32_batched_matmul(op: Any) -> bool:
    """Recognize independent FP32 products over a common batch axis."""
    return _canonical_product(op, rank=3)


def float_product(op: Any) -> bool:
    """Recognize a zero-initialized matrix product, or independent ones over a first axis, in BF16 or FP32."""
    return any(_canonical_product(op, rank=rank, element=element) for rank in (2, 3) for element in ("bf16", "f32"))


def _canonical_product(op, *, rank, element="f32"):
    if (op.name != ("linalg.matmul" if rank == 2 else "linalg.generic")
            or rank == 3 and _iterators(op) != ["parallel"] * 3 + ["reduction"]
            or len(op.inputs) != 2 or len(op.outputs) != 1
            or len(op.results) != 1 or op.results[0].type != op.outputs[0].type
            or any(element_type(v.type) != element or len(v.type.get_shape()) != rank for v in op.operands)
            or not is_zero_splat(op.outputs[0])):
        return False
    maps = op.properties.get("indexing_maps")
    if maps is not None and _maps(op) != _MATMUL_MAPS[rank - 2]:
        return False
    block = op.body.block
    if [step.name for step in block.ops] != ["arith.mulf", "arith.addf", "linalg.yield"]:
        return False
    mul, add, end = block.ops
    add_terms = (mul.result, block.args[2])
    return (tuple(mul.operands) == tuple(block.args[:2])
            and (tuple(add.operands) == add_terms or rank == 3 and tuple(add.operands) == add_terms[::-1])
            and tuple(end.operands) == (add.result,))


def has_matmul_maps(op: Any) -> bool:
    return (op.name == "linalg.generic" and _maps(op) in _MATMUL_MAPS
            and _iterators(op) == ["parallel"] * (len(_iterators(op)) - 1) + ["reduction"])


def matrix_shape(op: Any) -> tuple[int, ...]:
    """``([batch,] m, k, n)`` of an integer contraction. A whole convolution multiplies its positions by its filters."""
    lhs, rhs = (value.type.get_shape() for value in op.inputs)
    if len(op.iterator_types) != 7:
        return *lhs, rhs[-1]
    filters, *window = rhs
    return prod(op.results[0].type.get_shape()) // filters, prod(window), filters


def integer_contraction(op: Any) -> bool:
    return integer_contraction_derivation(op) is not None


def integer_contraction_derivation(op: Any) -> dict | None:
    """A signed ``i8 x i8 -> i32`` (batched) matmul or convolution: canonical maps, equivalent
    scalar MAC, and a zero-splat accumulator."""
    if (op.name != "linalg.generic" or len(op.inputs) != 2 or len(op.outputs) != 1
            or len(op.results) != 1 or op.results[0].type != op.outputs[0].type):
        return None
    if [element_type(v.type) for v in (*op.inputs, op.outputs[0])] != ["i8", "i8", "i32"]:
        return None
    window = _maps(op)[1:] == _WINDOW_MAPS and _iterators(op) == ["parallel"] * 4 + ["reduction"] * 3
    if not (window or has_matmul_maps(op)) or not is_zero_splat(op.outputs[0]):
        return None
    equation = _signed_dot_body(op.body.block)
    if equation is None:
        return None
    return {"indexing_maps": _maps(op), "iterators": _iterators(op), "initial_value": 0, "equation": equation}


def _signed_dot_body(block):
    """Prove the yielded i32 expression is acc + sext(lhs) * sext(rhs)."""
    from merlin.contracts.numerics.equivalence import prove_equation

    lhs, rhs, acc = (["arg", name] for name in ("lhs", "rhs", "acc"))
    if [str(arg.type) for arg in block.args] != ["i8", "i8", "i32"]:
        return None
    env = dict(zip(block.args, (lhs, rhs, acc), strict=True))
    sizes = {arg: 1 for arg in block.args}
    for inst in block.ops:
        if inst.name == "linalg.yield":
            if len(inst.operands) != 1:
                return None
            value = inst.operands[0]
            if value not in env or str(value.type) != "i32":
                return None
            return prove_equation(
                {"expression": env[value], "result": [32, True]}, ["addi", acc, ["muli", lhs, rhs]]
            )
        if len(inst.results) != 1 or str(inst.results[0].type) != "i32" or any(v not in env for v in inst.operands):
            return None
        expression_nodes = 1 + sum(sizes[v] for v in inst.operands)
        if expression_nodes > 128:
            return None
        if inst.name == "arith.extsi" and str(inst.operands[0].type) == "i8":
            term = env[inst.operands[0]]
        elif inst.name == "arith.constant":
            term = ["const", inst.value.value.data]
        elif inst.name in {"arith.addi", "arith.subi", "arith.muli"} and not inst.overflow_flags.data:
            term = [inst.name.split(".")[1], *(env[v] for v in inst.operands)]
        else:
            return None
        env[inst.results[0]] = term
        sizes[inst.results[0]] = expression_nodes
    return None


def float_contraction(op: Any) -> bool:
    """A floating multiply-accumulate: a named matmul or a reduction generic of ``mulf``/``addf``."""
    if not op.results:
        return False
    if op.name in ("linalg.matmul", "linalg.batch_matmul"):
        return element_type(op.results[0].type) in ("f16", "bf16", "f32", "f64")
    if op.name != "linalg.generic" or "reduction" not in _iterators(op):
        return False
    names = {o.name for o in op.body.block.ops}
    return {"arith.mulf", "arith.addf"} <= names


def integer_reduction(op: Any) -> bool:
    """A reduction generic accumulating with integer multiplication."""
    if op.name != "linalg.generic" or "reduction" not in _iterators(op):
        return False
    return "arith.muli" in {o.name for o in op.body.block.ops}


def byte_product(op: Any) -> bool:
    """An ``i8 x i8 -> i32`` multiply-accumulate of any sign, map or start: what a capture's census counts."""
    return (integer_reduction(op) and "arith.addi" in {o.name for o in op.body.block.ops}
            and {element_type(v.type) for v in op.inputs} == {"i8"} and element_type(op.outputs[0].type) == "i32")


def census(module: ModuleOp) -> dict[str, Any]:
    """Counts over a parsed program; every count comes from the IR, not from text."""
    ops: Counter[str] = Counter()
    types: Counter[str] = Counter()
    families: Counter[str] = Counter()
    contractions: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    top_level = with_prov = 0
    function = entry_function(module)
    for op in module.walk():
        if op is module:
            continue
        name = op_name(op)
        ops[name] += 1
        for result in op.results:
            if (element := element_type(result.type)) is not None:
                types[element] += 1
        if "prov.family" in op.attributes:
            families[op.attributes["prov.family"].data] += 1
        if integer_contraction(op):
            contractions["integer"] += 1
            *rows, k, n = matrix_shape(op)
            shapes["x".join(map(str, (*rows, n, k)))] += 1  # [b x] m x n x k
        elif float_contraction(op):
            contractions["float"] += 1
        if op.parent_op() is function and op.name != "func.return":
            top_level += 1
            with_prov += any(key.startswith("prov.") for key in op.attributes)
    dialects: Counter[str] = Counter()
    for name, count in ops.items():
        dialects[name.split(".")[0]] += count
    return {
        "ops": sum(ops.values()),
        "dialects": dict(sorted(dialects.items())),
        "op_counts": dict(sorted(ops.items(), key=lambda kv: (-kv[1], kv[0]))),
        "element_types": dict(sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))),
        "families": dict(sorted(families.items(), key=lambda kv: (-kv[1], kv[0]))),
        "integer_contractions": contractions["integer"],
        "integer_contraction_shapes": dict(sorted(shapes.items())),
        "float_contractions": contractions["float"],
        "quantize_ops": ops["quant_ext.quantize_per_tensor"],
        "int8_conversions": sum(1 for op in module.walk() if "prov.int8_conversion" in op.attributes),
        "func_calls": ops["func.call"],
        "prov_coverage": round(with_prov / top_level, 4) if top_level else 1.0,
        "arguments": len(function.args),
        "results": len(function.function_type.outputs.data),
    }


__all__ = ["census", "context", "element_type", "entry_function", "float_contraction", "integer_contraction",
           "integer_contraction_derivation", "integer_reduction", "is_zero_splat", "matrix_shape", "op_name", "parse", "print_custom", "print_generic"]
