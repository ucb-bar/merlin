"""Signed tile interface from iris-mlir's overlay, VME register layout and kernel."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend
from merlin.contracts.hardware.tiles import OuterAccumulator, TileControl
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.tile_words import TileEncoding, TileSetters, TileWord

PARENT = "saturn"

# Signed A selects rd bit zero. Signed B requires the alternate format in live vtype.
slot = bits("slot", 11, 10)
result, request = bits("result", 11, 7), bits("request", 19, 15)
setup = TileSetters(
    precision=TileWord(0x84007057, (result, bits("mode", 19, 15), bits("format", 24, 20))),
    columns=TileWord(0x88007057, (result, request)),
    rows=TileWord(0x88107057, (result, request)),
    depth=TileWord(0x88207057, (result, request)),
    signed=(3, 1 << 8), readout=(1, 2 << 3),
)
words = TileEncoding(
    setup=setup,
    update=TileWord(0xF20000F7, (slot, bits("lhs", 24, 20), bits("rhs", 19, 15))),
    zero=TileWord(0x43E06057, (slot,)),
    read_row=TileWord(0x43F06057, (bits("vector", 11, 7), bits("index", 19, 15))),
    selector_slot=bits("slot", 30, 29),
    discard=TileWord(0x43C06057),
)

VME = OuterAccumulator(
    encoding=words,
    operand_bits=8, accumulator_bits=32, slots=(0, 1, 2, 3),
    depth=4, operand_registers=8,
    control=TileControl(
        precision="sf.msetmtype", rows="sf.msettm", columns="sf.msettn", depth="sf.msettk",
        writes_on_width_change=2,
    ),
    zero="sf.vtzero.t", update="sf.mm.s.s", read_row="sf.vtmv.v.t", discard="sf.vtdiscard",
)


def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    compute = vector.vector_mode("vector", register_bits=256, element_bits=8, active=8, dlen=128)
    dma = vector.vector_mode("vector", register_bits=256, element_bits=8, active=8, dlen=256)
    vme = Component.outer("matrix", compute, VME, unresolved=(
        "Verify encoding, type transitions and tile state against RTL. Floating-point formats remain open.",
    ))
    cores = (*Core("hart", (compute, vme)).replicate(2), Core("hart2", (dma,)))
    return (parent.derive("iris", cores=cores, add=(Backend("iris", "matrix", extends="rvv"),)),)
