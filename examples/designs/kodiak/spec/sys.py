"""Signed tile interface from kodiak-mlir's overlay, OPU kernel and Spike extension."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend
from merlin.contracts.hardware.tiles import (
    OuterAccumulator,
    PanelReads,
    RowWrites,
    TileIssue,
)
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.tile_words import TileEncoding, TileWord

PARENT = "saturn"

# Bit 4 of rd selects column transfers. Only row transfers are declared here.
slot, index = bits("slot", 10, 7), bits("index", 19, 15)
source = bits("vector", 24, 20)
destination = bits("vector", 10, 7)
lhs, rhs = index.renamed("lhs"), source.renamed("rhs")

OPMACC      = TileWord(0xA2002057, (slot, lhs, rhs))
OPMVIN      = TileWord(0xAA006057, (slot, index, source))
# Row broadcast ignores the scalar index.
OPMVINBCAST = TileWord(0xB2006057, (slot, source), ignored=(index,))
OPMVOUT     = TileWord(0xBA006057, (destination, index, source.renamed("slot")))

words = TileEncoding(update=OPMACC, write_row=OPMVIN, broadcast=OPMVINBCAST, read_row=OPMVOUT)

OPU = OuterAccumulator(
    encoding=words,
    operand_bits=8, accumulator_bits=32, slots=(1,),
    issue=TileIssue.NONEMPTY_VECTOR,  # VL enables the whole panel. It does not select a row count.
    # OuterProductSequencer.scala at 6295920 clears the left group on its first issue.
    panel_reads=PanelReads(inner="rhs", lhs_release="first"),
    row_writes=RowWrites(return_stages=2, reserved_registers=1, track_last=False),
    update="OPMACC", write_row="OPMVIN", broadcast="OPMVINBCAST", read_row="OPMVOUT",
    row_register_limit=1 << destination.bit_width,  # bit 4 selects column transfers
)


def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector").vector_mode(dlen=256)
    opu = Component.outer("matrix", vector, OPU, unresolved=(
        "Only slot 1 and full rows. Check decode, column erratum and write arbitration on the deployed revision.",
    ))
    cores = (*Core("compute", (vector, opu)).replicate(2), Core("scalar", ()))
    return (parent.derive("kodiak", cores=cores, add=(Backend("kodiak", "matrix", extends="rvv"),)),)
