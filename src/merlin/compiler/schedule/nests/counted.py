"""Translate between synchronous dense block effects and counted commands."""

from dataclasses import dataclass

from merlin.compiler.schedule.commands.ir import Call, Const, as_expr
from merlin.compiler.schedule.nests.model import ROLES, Compute, Load, Preload, Store


@dataclass(frozen=True)
class ScaledStore(Store):
    """Store a full sum using one literal binary32 scale and an optional ReLU."""

    scale_bits: int = 0
    relu: int = 0


@dataclass(frozen=True)
class LoadBias:
    """Start ``rows`` sums with the same bias, one value per column from ``dram_col`` on."""

    dram_col: int
    rows: int
    cols: int
    accumulator_row: int


def encode_dense_call(operation):
    """Encode a contiguous block command for reference scheduling and replay."""
    if type(operation) is LoadBias:
        name, block = "bias_load", None
        fields = ("dram_col", "rows", "cols", "accumulator_row")
    elif isinstance(operation, Preload) and operation.weight_row is None and operation.weight_block is None:
        name = "preload_resident"
        block = None
        fields = ("accumulator_row", "accumulate", "rows", "cols", "weight_rows")
    elif isinstance(operation, Load) and operation.role in ROLES and operation.gather is None:
        name = f"{operation.role}_load"
        block = operation.block
        fields = ("dram_row", "dram_col", "rows", "cols", "row", "step")
    elif (isinstance(operation, Preload) and operation.weight_block is not None
          and operation.weight_row is not None and operation.weight_rows is not None):
        name = "preload"
        block = operation.weight_block
        fields = ("weight_row", "accumulator_row", "accumulate", "rows", "cols", "weight_rows")
    elif isinstance(operation, Compute) and operation.input_gather is None:
        name = "compute" if operation.fresh_weights else "compute_resident"
        block = operation.input_block
        fields = ("input_row", "rows", "cols")
    elif isinstance(operation, Store) and operation.readout is None:
        name = "store_scaled" if type(operation) is ScaledStore else "store"
        block = None
        fields = ("dram_row", "dram_col", "rows", "cols", "accumulator_row")
        if name == "store_scaled":
            fields += ("scale_bits", "relu")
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
    args.pop("host", None)
    if call.instr == "bias_load":
        return LoadBias(**args)
    if call.instr == "store":
        return Store(**args)
    if call.instr == "store_scaled":
        return ScaledStore(**args)
    if call.instr == "preload_resident":
        return Preload(None, None, **{**args, "accumulate": _flag(args["accumulate"])})
    if call.instr not in ("lhs_load", "weight_load", "preload", "compute", "compute_resident"):
        raise ValueError(f"unsupported contiguous block instruction: {call.instr}")
    block = args.pop("block0"), args.pop("block1")
    if call.instr in ("lhs_load", "weight_load"):
        return Load(call.instr.removesuffix("_load"), block, **args)
    if call.instr == "preload":
        return Preload(weight_block=block, **{**args, "accumulate": _flag(args["accumulate"])})
    return Compute(input_block=block, fresh_weights=call.instr == "compute", **args)


def _flag(accumulate):
    if isinstance(accumulate, Const):
        accumulate = accumulate.value
    if type(accumulate) is int:
        if accumulate not in (0, 1):
            raise ValueError("preload accumulation must be zero or one")
        return bool(accumulate)
    return accumulate
