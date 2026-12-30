"""Program placement evidence, target-derived resources and local command planning.

- :mod:`.program` -- the source-bound host/device program graph.
- :mod:`.commands` -- counted scheduling and symbolic checks within a dispatch.
- :mod:`.derive` -- a :class:`~.machine.Machine` from a design description and RTL facts.
- :mod:`.nests` and :mod:`.blocks` -- the block schedule over a square array with operand and
  accumulator rows. These modules import nothing from Merlin so a backend may vendor them
  (:func:`.standalone.block_schedule_source`).
- ``merlin.compiler.dialects.schedule`` records selected decisions as IR.

Schedule families that apply these mechanisms to one architecture class live in
``merlin.compiler.target`` (``lib/transformations/target``).
"""

from __future__ import annotations

from typing import Any

from merlin.compiler.schedule.blocks import (
    AXES,
    BANK_ALIGNED,
    CONTIGUOUS,
    GROUPINGS,
    LHS,
    NEST,
    OPPOSITE_END,
    PLACEMENTS,
    ROLE,
    ROLES,
    WEIGHT,
    BlockSchedule,
    BlockScheduleError,
    Compute,
    Contraction,
    ConvContraction,
    GatherRun,
    Geometry,
    K,
    Knobs,
    Load,
    M,
    N,
    Op,
    Preload,
    Store,
    check_residency,
    execute,
    gather_runs,
    schedule_contraction,
    schedule_convolution,
    schedule_interface_program,
)
from merlin.compiler.schedule.derive import DecodeDisagreement, from_design, load_facts


# Adapted from merlin-refactored@2451b8134: src/merlin/compiler/schedule/__init__.py (geometry_from_machine)
def geometry_from_machine(machine: Any) -> Geometry:
    """Project a :class:`~merlin.compiler.schedule.machine.Machine` onto :class:`Geometry`, or refuse.

    The projection is lossy and one way, so the vendorable block schedule never depends on the
    machine model. It drops ports, arbiters, sharing, units, the thread hierarchy, per-instruction
    cost and every :class:`Unknown`; a schedule needing those needs a second projection.
    """
    edge = getattr(machine, "array_edge", None)
    if edge is None:
        raise BlockScheduleError(
            f"{machine.target!r}: its machine resolves no square array edge, so there is no block edge "
            f"to schedule in (unknowns: {sorted({u.quantity for u in machine.unknowns})})"
        )
    memories = list(getattr(machine, "memories", ()) or ())
    accumulators = [m for m in memories if m.accumulates]
    operands = [m for m in memories if not m.accumulates]
    if not operands:
        raise BlockScheduleError(f"{machine.target!r}: its machine describes no operand store to schedule into")
    if not accumulators:
        raise BlockScheduleError(
            f"{machine.target!r}: its machine describes no addressable accumulator store; this pass "
            "schedules into accumulator rows and an accumulator inside the compute element has none"
        )
    operand = min(operands, key=lambda m: (m.row_bytes is None, m.row_bytes or 0))
    accumulator = max(accumulators, key=lambda m: (m.row_bytes is not None, m.row_bytes or 0))
    for role, memory in (("operand", operand), ("accumulator", accumulator)):
        if memory.rows is None:
            raise BlockScheduleError(f"{machine.target!r}: the row count of its {role} store {memory.name!r} is UNKNOWN")
    return Geometry(
        block=edge,
        operand_rows=operand.rows,
        operand_bank_rows=operand.rows_per_bank,
        accumulator_rows=accumulator.rows,
        separate_accumulator_space=len({m.row_bytes for m in memories if m.row_bytes is not None}) > 1,
        sources={
            "machine": machine.digest(),
            "block": "machine.array_edge",
            "operand_rows": f"{operand.name}.rows",
            "operand_bank_rows": f"{operand.name}.rows_per_bank",
            "accumulator_rows": f"{accumulator.name}.rows (accumulates)",
        },
    )


__all__ = [
    "AXES",
    "BANK_ALIGNED",
    "BlockSchedule",
    "BlockScheduleError",
    "CONTIGUOUS",
    "Compute",
    "Contraction",
    "ConvContraction",
    "DecodeDisagreement",
    "GROUPINGS",
    "GatherRun",
    "Geometry",
    "K",
    "Knobs",
    "LHS",
    "Load",
    "M",
    "N",
    "NEST",
    "OPPOSITE_END",
    "Op",
    "PLACEMENTS",
    "Preload",
    "ROLE",
    "ROLES",
    "Store",
    "WEIGHT",
    "check_residency",
    "execute",
    "from_design",
    "gather_runs",
    "geometry_from_machine",
    "load_facts",
    "schedule_contraction",
    "schedule_convolution",
    "schedule_interface_program",
]
