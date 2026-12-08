"""Projection between counted call operands and the neutral replay model."""

from merlin.compiler.schedule.blocks import Compute, Load, Preload, Store
from merlin.compiler.schedule.kernel_ir.ir import Call, as_expr


def encode(op):
    """Write the neutral adapter's command operands into the counted kernel IR."""
    if isinstance(op, Load):
        name = op.role + "_load"
        keys = (
            "block0",
            "block1",
            "dram_row",
            "dram_col",
            "rows",
            "cols",
            "row",
            "step",
        )
        values = (
            *op.block,
            op.dram_row,
            op.dram_col,
            op.rows,
            op.cols,
            op.row,
            op.step,
        )
    elif isinstance(op, Preload):
        name = "preload"
        keys = (
            "weight_row",
            "block0",
            "block1",
            "accumulator_row",
            "accumulate",
            "rows",
            "cols",
            "weight_rows",
        )
        values = (
            op.weight_row,
            *op.weight_block,
            op.accumulator_row,
            op.accumulate,
            op.rows,
            op.cols,
            op.weight_rows,
        )
    elif isinstance(op, Compute):
        name = "compute"
        keys = ("input_row", "block0", "block1", "rows", "cols")
        values = (op.input_row, *op.input_block, op.rows, op.cols)
    elif isinstance(op, Store):
        name = "store"
        keys = ("dram_row", "dram_col", "rows", "cols", "accumulator_row")
        values = (op.dram_row, op.dram_col, op.rows, op.cols, op.accumulator_row)
    else:
        raise TypeError(f"unsupported tutorial operation {op!r}")
    return Call(name, tuple(zip(keys, map(as_expr, values), strict=True)))


def project(call):
    """Recover effects from actual operands, for both symbolic checks and concrete replay."""
    args = dict(call.args)
    if call.instr == "store":
        return Store(**args)
    block = (args.pop("block0"), args.pop("block1"))
    if call.instr in ("lhs_load", "weight_load"):
        return Load(call.instr.removesuffix("_load"), block, **args)
    if call.instr == "preload":
        return Preload(weight_block=block, **args)
    if call.instr == "compute":
        return Compute(input_block=block, fresh_weights=True, **args)
    raise ValueError(f"unsupported tutorial instruction {call.instr}")
