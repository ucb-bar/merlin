"""Schedule whole matrix products as commands, from the design's facts alone.

``plan`` cuts one product into blocks that fit the unit's memories. Every generated ``commands`` compiler
starts from it. The passes that make the result faster are in :mod:`.passes`, which this module must not
import: a run whose ``compiler_profile`` is ``planner`` can read this file and not that one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import Literal

from merlin.compiler.schedule.blocks import Load, Store
from merlin.compiler.schedule.commands.ir import CommandSchedule, Ptr, as_expr
from merlin.compiler.schedule.nests.counted import LoadBias, decode_dense_call, encode_dense_call
from merlin.compiler.target.systolic.dense.compact import (
    DenseLoopAdapter, DenseLoopStorage, DenseMemoryView, emit_compact_dense,
)
from merlin.compiler.target.systolic.planning import DenseProblem, DenseResources, dense_blocks

INDEX_BITS = 64


class ScheduleRefused(ValueError):
    """The design leaves open something the schedule needs."""


@dataclass(frozen=True)
class Unit:
    """One matrix unit: its tile and the two memories a schedule addresses, in rows."""

    mapping: str
    tile: tuple[int, int, int]  # m, k, n
    operands: str
    operand_rows: int
    operand_bytes: int   # of one element
    sums: str
    sum_rows: int
    sum_bytes: int
    wide: int            # neighbouring operand tiles one load brings; they land a tile's rows apart
    wide_store: int      # neighbouring sum tiles, as far apart, that one store writes when it narrows them

    def storage(self) -> DenseLoopStorage:
        _, k, n = self.tile
        half = self.operand_rows // 2
        return DenseLoopStorage(
            DenseMemoryView("lhs", self.operands, k * self.operand_bytes, 0, half),
            DenseMemoryView("rhs", self.operands, n * self.operand_bytes, half, self.operand_rows - half),
            DenseMemoryView("sums", self.sums, n * self.sum_bytes, 0, self.sum_rows))


def resolve(design, mapping: str | None = None) -> Unit:
    """The unit a mapping describes, when a schedule can address its partial sums by row."""
    mappings = {name: row for name, row in design.software.get("mappings", {}).items() if row["operation"] == "matmul"}
    if mapping is None:
        found, reasons = [], []
        for name in mappings:
            try:
                found.append(resolve(design, name))
            except ScheduleRefused as error:
                reasons.append(str(error))
        if len(found) != 1:
            raise ScheduleRefused(f"name one of the mappings {[unit.mapping for unit in found]}" if found else
                                  "; ".join(reasons) or f"{design.name} maps no matrix product")
        return found[0]
    row, memories = mappings[mapping], design.software["memories"]
    stores = [row["operand_storage"], row["result_storage"]]
    if stores[0] == stores[1] or any(name not in memories for name in stores):
        raise ScheduleRefused(f"{mapping} keeps its partial sums in the unit, not in rows a schedule can address")
    if design.software.get("programming", {}).get("hazard_policy") == "software_scheduled":
        raise ScheduleRefused(f"{design.name} needs explicit waits, which these schedules do not place yet")
    if row.get("transpose_weights"):
        raise ScheduleRefused(f"{mapping} reads its weights transposed")
    m, n, k = row["tile"]
    sizes = []
    for name, width in zip(stores, ({k, n}, {n})):
        memory = memories[name]
        bits = design.numerics["formats"][memory["format"]]["bits"]
        row_bytes = memory["row_elements"] * bits // 8
        if width != {memory["row_elements"]} or bits % 8 or memory["address_unit"]["bytes"] != row_bytes:
            raise ScheduleRefused(f"one {name} row must hold one row of a tile")
        if any(row_bytes > ways[way]["max_row_bytes"] for ways in design.software["transfers"].values() for way in ("load", "store")):
            raise ScheduleRefused(f"the data mover cannot take one {name} row at once")
        sizes += [name, memory["bytes"] // row_bytes, bits // 8]
    wide, wide_store = (min(ways[way]["max_row_bytes"] for ways in design.software["transfers"].values()) // (k * sizes[2])
                        if m == k == n else 1 for way in ("load", "store"))
    return Unit(mapping, (m, k, n), *sizes, wide=wide, wide_store=wide_store)


def adapter(schedule_tensors) -> DenseLoopAdapter:
    """Commands that also carry the host address of what they move.

    A command moves what is at that address, whatever its tile coordinates say, so reading one back needs both to agree.
    """
    lhs, weight, *bias, out = schedule_tensors
    moves = (Load, Store, LoadBias)

    def host(operation):
        if isinstance(operation, LoadBias):
            tensor, row = bias[0], 0
        else:
            tensor, row = out if isinstance(operation, Store) else {"lhs": lhs, "weight": weight}[operation.role], operation.dram_row
        size, width = tensor.nbytes // prod(tensor.shape), tensor.shape[-1]
        return Ptr(tensor.name, (as_expr(row) * width + operation.dram_col) * size)

    def encode(operation):
        call = encode_dense_call(operation)
        return replace(call, args=(*call.args, ("host", host(operation)))) if isinstance(operation, moves) else call

    def project(call):
        operation = decode_dense_call(call)
        if isinstance(operation, moves) and dict(call.args).get("host") != host(operation):
            raise ValueError(f"{call.instr} moves another tile than the one its address names")
        return operation

    return DenseLoopAdapter(encode, project, "design", "exact-modular", True, True, INDEX_BITS)


def plan(shape: tuple[int, int, int], design, *, name: str = "product", mapping: str | None = None,
         dtypes=("i8", "i8", "i32"), output_tile_only: bool = False) -> CommandSchedule:
    """Plan ``[m, k] x [k, n]`` within the declared storage.

    The single-output-tile policy limits the M and N block extents to one
    and holds the partial sum through K. The default can retain operands
    across output tiles and ranks admitted blocks by requested bytes.
    """
    from merlin.compiler.schedule.commands.ir import DTYPE_BYTES, TensorArg
    from merlin.compiler.target.systolic.planning import dense_retained_choices

    unit, (m, k, n) = resolve(design, mapping), shape
    sizes = tuple(DTYPE_BYTES[dtype] for dtype in dtypes)
    if sizes != (unit.operand_bytes, unit.operand_bytes, unit.sum_bytes):
        raise ScheduleRefused(f"{unit.mapping} multiplies {unit.operand_bytes}-byte operands into {unit.sum_bytes}-byte sums")
    problem = DenseProblem(m, k, n, *unit.tile, *sizes)
    storage = unit.storage()
    tiles = [unit.operand_rows // unit.tile[0], unit.operand_rows // unit.tile[1]]
    resources = DenseResources(unit.operand_rows * unit.tile[1] * unit.operand_bytes,
                               unit.sum_rows * unit.tile[2] * unit.sum_bytes,
                               max_m_blocks=1 if output_tile_only else min(16, tiles[0]),
                               max_k_blocks=min(512, tiles[1]),
                               max_n_blocks=1 if output_tile_only else min(16, tiles[1]),
                               partial_output_tiles=True, partial_output_blocks=True)
    kept = () if output_tile_only else dense_retained_choices(problem, resources, storage)
    if kept:
        block, order = kept[0].block, kept[0].outer_order
    else:
        blocks = dense_blocks(problem, resources, k_limit=lambda bm, bn: storage.k_limit(problem, resources, bm, bn))
        fits = [b for b in blocks if storage.admits(problem, b, resources)]
        if not fits:
            raise ScheduleRefused(f"no block of {shape} fits {unit.operands} and {unit.sums}")
        block, order = min(fits, key=lambda b: (b.requested_operand_bytes, -b.m * b.n)), ("m", "n")
    tensors = [TensorArg("lhs", (m, k), dtypes[0], "read"), TensorArg("rhs", (k, n), dtypes[1], "read"),
               TensorArg("output", (m, n), dtypes[2], "write")]
    schedule = emit_compact_dense(problem, block, storage, adapter(tensors), name=name, dtypes=dtypes, outer_order=order)
    if [t.shape for t in schedule.args] != [t.shape for t in tensors]:
        raise AssertionError("the planner changed the tensors it was given")
    return _rename(schedule, tensors)


def _rename(schedule, tensors):
    """The planner's own tensors, under the names the host pointers use."""
    return replace(schedule, args=tuple(tensors))


@dataclass(frozen=True)
class SumPolicy:
    """Independent choices for moving and consuming a resident part of a byte sum."""

    transfer_tiles: int | None = None
    readout: Literal["interleave", "stage", "drain", "separate"] = "interleave"


def plan_dispatches(text: str, design, dispatches, *, output_tile_only: bool = False,
                    sums: SumPolicy = SumPolicy()) -> str:
    """Emit a checked command routine for each placed dispatch."""
    from merlin.common.placed_ir import PLACEMENT
    from merlin.compiler.frontend import ir
    from merlin.compiler.target.common.loops.scf_commands import print_schedules

    functions = {op.sym_name.data: op for op in ir.parse(text).ops if PLACEMENT in op.attributes}
    schedules = {}
    for row in dispatches:
        if row["unit"] != design.name:
            raise ScheduleRefused(f"dispatch {row['index']} is not for {design.name}")
        symbol = routine(design, row["index"])
        schedules[symbol] = plan_function(functions[row["function"]], design, name=symbol, mapping=row["mapping"],
                                          output_tile_only=output_tile_only, sums=sums)
    if not schedules:
        raise ScheduleRefused("the program dispatches nothing")
    return print_schedules(schedules)


def plan_function(function, design, *, name: str, mapping: str, output_tile_only: bool = False,
                  sums: SumPolicy = SumPolicy()) -> CommandSchedule:
    """Check one outlined dispatch's arithmetic and ABI before scheduling it."""
    from xdsl.dialects.linalg.ops import GenericOp, MatmulOp

    from merlin.common.placed_ir import PLACEMENT
    from merlin.compiler.frontend.ir import element_type
    from merlin.compiler.target.systolic.dense.source import read_zero_seeded_integer_matmul
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot

    block, placed = function.body.block, function.attributes[PLACEMENT].data
    if "kind" in placed and placed["kind"].data == "elementwise":
        from merlin.compiler.target.systolic.elementwise.sums import plan_function as plan_elementwise

        return plan_elementwise(function, design, name=name, mapping=mapping,
                                sum_transfer_tiles=sums.transfer_tiles, sum_readout=sums.readout)
    returned = tuple(block.last_op.operands)
    if "window" in placed or len(block.args) == 3 or element_type(returned[0].type) == "i8":
        from merlin.compiler.target.systolic.dense import windows

        return windows.plan_function(function, design, name=name, mapping=mapping)
    if len(returned) != 1 or not isinstance(product := returned[0].owner, (GenericOp, MatmulOp)):
        raise ScheduleRefused("the dispatch must return one matrix product")
    if tuple(product.inputs) != tuple(block.args):
        raise ScheduleRefused("the matrix product must consume exactly the two ABI operands")
    shape = read_zero_seeded_integer_matmul(product)
    if not bounded_signed_dot(design, mapping, shape[1]):
        raise ScheduleRefused(f"the {mapping} numerical contract cannot represent the reduction")
    return plan(shape, design, name=name, mapping=mapping, output_tile_only=output_tile_only)


def routine(design, index: int) -> str:
    """The device symbol of one dispatch."""
    return f"{design.name}_device_{index}"
