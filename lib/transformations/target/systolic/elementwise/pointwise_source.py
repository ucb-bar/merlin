# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/elementwise/pointwise_source.py
"""Extract the typed scalar DAG of a complete pointwise tensor stage."""

from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, builtin, func
from xdsl.dialects.linalg.ops import YieldOp
from xdsl.ir import Block, Region

from merlin.compiler.dialects.dense_schedule import checked_static_linalg_shell
from merlin.compiler.ir.certificates import ir_text
from merlin.compiler.target.systolic.elementwise.fusion import (
    ScalarBudgetExceeded, ScalarGraph, UnsupportedElementwise, scalar_graph,
)


@dataclass(frozen=True)
class PointwiseSource:
    shape: tuple[int, ...]
    scalar_ir: bytes
    graph: ScalarGraph


def read_pointwise_source(operation, *, max_elements, max_operations, max_ir_bytes, allow_constant_captures=False):
    """Retain every typed scalar operation, constant and conversion in order."""
    if type(max_elements) is not int or max_elements <= 0:
        raise ValueError("pointwise source requires a positive logical element budget")
    if type(allow_constant_captures) is not bool:
        raise ValueError("pointwise constant capture admission requires an explicit Boolean")
    if type(max_operations) is not int or max_operations <= 0 or type(max_ir_bytes) is not int or max_ir_bytes <= 0:
        raise ValueError("pointwise source requires positive scalar operation and byte budgets")
    try:
        shell = checked_static_linalg_shell(operation)
    except ValueError as error:
        raise UnsupportedElementwise(str(error)) from error
    if any(d <= 0 for d in shell.shape) or prod(shell.shape) * len(shell.args) > max_elements:
        raise UnsupportedElementwise("pointwise source has empty extents or exceeds its logical element budget")
    body = shell.body
    if len(body) > max_operations + 1:
        raise ScalarBudgetExceeded("pointwise scalar source exceeds its selected operation budget")
    if (
        not body
        or type(body[-1]) is not YieldOp
        or len(body[-1].operands) != 1
        or body[-1].attributes
        or body[-1].properties
    ):
        raise UnsupportedElementwise("pointwise source needs one plain explicit scalar yield")
    block = Block(arg_types=[arg.type for arg in shell.args[:-1]])
    values = dict(zip(shell.args[:-1], block.args, strict=True))
    for operation in body[:-1]:
        if allow_constant_captures:
            for argument in operation.operands:
                if argument in values:
                    continue
                constant = argument.owner
                if (
                    type(constant) is not arith.ConstantOp
                    or constant.attributes
                    or set(constant.properties) != {"value"}
                    or type(constant.value) is not builtin.IntegerAttr
                    or type(argument.type) is not builtin.IntegerType
                    or constant.value.type != argument.type
                ):
                    raise UnsupportedElementwise("pointwise source captures nonconstant or unsupported scalar state")
                block.add_op(constant.clone(value_mapper=values))
        if operation.regions or operation.successors or any(arg not in values for arg in operation.operands):
            raise UnsupportedElementwise("pointwise source reads its initializer, captured state or an unknown region")
        clone = operation.clone(value_mapper=values)
        block.add_op(clone)
    returned = body[-1].operands[0]
    if returned not in values:
        raise UnsupportedElementwise("pointwise source yields its initializer or an external value")
    block.add_op(func.ReturnOp(values[returned]))
    function = func.FuncOp.from_region("source", [arg.type for arg in block.args], [returned.type], Region(block))
    module = builtin.ModuleOp([function])
    module.verify()
    source = ir_text(module).encode()
    return PointwiseSource(shell.shape, source, scalar_graph(source, max_operations, max_ir_bytes))
