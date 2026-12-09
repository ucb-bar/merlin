"""Translate between synchronous dense block effects and counted commands."""

from merlin.compiler.schedule.kernel_ir.ir import Call, Const, as_expr
from merlin.compiler.schedule.nests.model import ROLES, Compute, Load, Preload, Store


def encode_dense_call(operation):
    """Encode a contiguous block command for reference scheduling and replay."""
    if isinstance(operation, Load) and operation.role in ROLES and operation.gather is None:
        name = f"{operation.role}_load"
        block = operation.block
        fields = ("dram_row", "dram_col", "rows", "cols", "row", "step")
    elif (isinstance(operation, Preload) and operation.weight_block is not None
          and operation.weight_row is not None and operation.weight_rows is not None):
        name = "preload"
        block = operation.weight_block
        fields = ("weight_row", "accumulator_row", "accumulate", "rows", "cols", "weight_rows")
    elif isinstance(operation, Compute) and operation.input_gather is None and operation.fresh_weights is True:
        name = "compute"
        block = operation.input_block
        fields = ("input_row", "rows", "cols")
    elif isinstance(operation, Store) and operation.readout is None:
        name = "store"
        block = None
        fields = ("dram_row", "dram_col", "rows", "cols", "accumulator_row")
    else:
        raise ValueError(f"unsupported contiguous block command: {operation!r}")
    args = {"block0": block[0], "block1": block[1]} if block is not None else {}
    args.update({field: getattr(operation, field) for field in fields})
    if isinstance(args.get("accumulate"), bool):
        args["accumulate"] = int(args["accumulate"])
    return Call(name, tuple((name, as_expr(value)) for name, value in args.items()))


def decode_dense_call(call):
    """Read the actual operands of a counted call for symbolic checking or execution."""
    args = dict(call.args)
    if call.instr == "store":
        return Store(**args)
    if call.instr not in ("lhs_load", "weight_load", "preload", "compute"):
        raise ValueError(f"unsupported contiguous block instruction: {call.instr}")
    block = args.pop("block0"), args.pop("block1")
    if call.instr in ("lhs_load", "weight_load"):
        return Load(call.instr.removesuffix("_load"), block, **args)
    if call.instr == "preload":
        accumulate = args["accumulate"]
        if isinstance(accumulate, Const):
            accumulate = accumulate.value
        if type(accumulate) is int:
            if accumulate not in (0, 1):
                raise ValueError("preload accumulation must be zero or one")
            args["accumulate"] = bool(accumulate)
        return Preload(weight_block=block, **args)
    return Compute(input_block=block, fresh_weights=True, **args)
