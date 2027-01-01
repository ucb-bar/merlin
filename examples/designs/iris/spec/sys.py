"""Signed tile interface from iris-mlir's overlay, VME register layout and kernel."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend
from merlin.contracts.hardware.tiles import (
    OuterAccumulator,
    RowWrites,
    TileIssue,
)
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.tile_words import TileOp as tile

PARENT = "saturn"

# Signed A selects rd bit zero. Signed B requires the alternate format in live vtype.
slot = bits("slot", 11, 10)
result, request = bits("result", 11, 7), bits("request", 19, 15)
index = request.renamed("index")
lhs, rhs = bits("lhs", 24, 20), request.renamed("rhs")


class Instructions:
    # The extent setters return the selected size.
    MSETMTYPE = tile.set_precision(0x84007057, result, request.renamed("mode"), lhs.renamed("format"))
    MSETTN    = tile.set_columns(0x88007057, result, request)
    MSETTM    = tile.set_rows(0x88107057, result, request)
    MSETTK    = tile.set_depth(0x88207057, result, request)

    MM_S_S    = tile.accumulate_outer(0xF20000F7, slot, lhs, rhs)
    VTZERO_T  = tile.zero(0x43E06057, slot)
    VTMV_T_V  = tile.write_row(0x5E006057, index, lhs.renamed("vector"))
    VTMV_V_T  = tile.read_row(0x43F06057, result.renamed("vector"), index)
    VTDISCARD = tile.discard(0x43C06057)


VME = OuterAccumulator.encoded(
    Instructions, mnemonic=lambda name: "sf." + name.lower().replace("_", "."),
    operand_bits=8, accumulator_bits=32, slots=(0, 1, 2, 3),
    depth=4, operand_registers=8, issue=TileIssue.VECTOR_COLUMNS, overflow="wrap",
    selector_slot=bits("slot", 30, 29),
    row_writes=RowWrites(return_stages=2, reserved_registers=None, track_last=True),
    signed=(3, 1 << 8), readout=(1, 2 << 3),
    writes_on_width_change=2,  # Spike derives LMUL using the previous SEW on the first write.
)


def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    compute = vector.vector_mode(register_bits=256, dlen=128)
    dma = compute.vector_mode(dlen=256)
    vme = Component.outer("matrix", compute, VME, unresolved=(
        "FP8 is excluded. The array accumulates each product in FP32 and Spike rounds a grouped dot to odd.",
        "Full-core issue, column transfers and timing remain open.",
    ))
    cores = (*Core("hart", (compute, vme)).replicate(2), Core("hart2", (dma,)))
    return (parent.derive("iris", cores=cores, add=(Backend("iris", "matrix", extends="rvv"),)),)
