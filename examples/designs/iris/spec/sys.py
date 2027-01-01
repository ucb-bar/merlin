"""Signed tile interface from iris-mlir's overlay, VME register layout and kernel."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend
from merlin.contracts.hardware.tiles import (
    OuterAccumulator,
    RowWrites,
    TileControl,
    TileIssue,
)
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.tile_words import TileEncoding, TileSetters, TileWord

PARENT = "saturn"

# Signed A selects rd bit zero. Signed B requires the alternate format in live vtype.
slot = bits("slot", 11, 10)
result, request = bits("result", 11, 7), bits("request", 19, 15)
index = request.renamed("index")
lhs, rhs = bits("lhs", 24, 20), request.renamed("rhs")

# The extent setters return the selected size. A vector register index occupies the same five bits.
MSETMTYPE = TileWord(0x84007057, (result, request.renamed("mode"), lhs.renamed("format")))
MSETTN    = TileWord(0x88007057, (result, request))
MSETTM    = TileWord(0x88107057, (result, request))
MSETTK    = TileWord(0x88207057, (result, request))

MM_S_S    = TileWord(0xF20000F7, (slot, lhs, rhs))
VTZERO_T  = TileWord(0x43E06057, (slot,))
VTMV_T_V  = TileWord(0x5E006057, (index, lhs.renamed("vector")))
VTMV_V_T  = TileWord(0x43F06057, (result.renamed("vector"), index))
VTDISCARD = TileWord(0x43C06057)

setup = TileSetters(
    precision=MSETMTYPE, columns=MSETTN, rows=MSETTM, depth=MSETTK,
    signed=(3, 1 << 8), readout=(1, 2 << 3),
)
words = TileEncoding(
    setup=setup, selector_slot=bits("slot", 30, 29),
    update=MM_S_S, zero=VTZERO_T, write_row=VTMV_T_V, read_row=VTMV_V_T, discard=VTDISCARD,
)

VME = OuterAccumulator(
    encoding=words,
    operand_bits=8, accumulator_bits=32, slots=(0, 1, 2, 3),
    depth=4, operand_registers=8, issue=TileIssue.VECTOR_COLUMNS,
    row_writes=RowWrites(return_stages=2),
    control=TileControl(
        precision="sf.msetmtype", rows="sf.msettm", columns="sf.msettn", depth="sf.msettk",
        writes_on_width_change=2,  # The reference simulator derives LMUL using the previous SEW on the first write.
    ),
    zero="sf.vtzero.t", update="sf.mm.s.s", discard="sf.vtdiscard",
    write_row="sf.vtmv.t.v", read_row="sf.vtmv.v.t",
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
