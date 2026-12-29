"""A four-lane resident product binds through setup roles, independent of command spelling."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import (
    BlockPort,
    Bytes,
    Equations,
    LoopInputs,
    ProductStages,
    ResidentProduct,
    RowBuffer,
    Rows,
    Sequencer,
    Stage,
    footprint,
    invalidates,
    requires,
)
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    packed,
    word,
)
from merlin.contracts.numerics.blocks import BlockScale, PackedFormat, PackedLayout
from merlin.contracts.numerics.declarations import BinaryFloat


def test_resident_product_uses_only_its_own_launch_ports():
    class Layout:
        rocc = word(0x0B)
        RANGE = Command(0, rs1=packed(n=4, low=6, high=6))
        RUN = Command(1, rs1=packed(dst=6, keep=1, next=1, packed=1, direct=1))
        START = Command(2, SourceRegisters())
        DOT = Command(3, SourceRegisters())
        AGAIN = Command(4, SourceRegisters())

    isa = InstructionCatalog(encoding=Layout())
    family = isa.sequencer(launch=Layout.RUN, slots=1)
    family.setting(Layout.RANGE, "Set interval", port="interval")
    family(Layout.RUN, "Execute")
    ops = isa.family(Layout.rocc)
    for cmd in (Layout.START, Layout.DOT, Layout.AGAIN):
        ops(cmd, "Product stage")
    order = ProductStages("START", "DOT", "AGAIN")
    rows = RowBuffer("local", "sram", Rows(32), Bytes(4))
    bus = BlockPort(isa, order, buffer=rows, address_limit=Formula.constant(256))
    v = Symbols()

    class Scan(Sequencer):
        command = "RUN"
        source = "Example"
        when = v.n > 0
        constants = Equations()
        overwrites = invalidates()

        def inputs(self):
            port = self.registers.interval
            return LoopInputs.panels({"n": port.n}, begin=port.low, end=port.high)

        def stages(self):
            return (
                Stage(
                    counts=order.counted(v.n, v.n),
                    reads=footprint(),
                    writes=footprint(),
                ),
            )

    layout = PackedLayout(activation="columns", weight="rows")
    byte = PackedFormat("byte", BinaryFloat("e5m2", 5, 2, 15), 1, 1, (4,), layout)
    product = ResidentProduct(
        controller=Scan,
        settings=("interval",),
        when=requires(direct=1),
        accumulate="keep",
        destination="dst",
        advance="next",
        tiled="packed",
        format=byte,
        scale=BlockScale(elements=16, bias=31, minimum_absmax=2.0**-20, nonfinite_code=63),
        dma_alignment=4,
        outputs={1: "packed"},
        accumulator_group=1,
        accumulator_bits=16,
        left_base="begin",
        right_end="end",
        unused_addresses=(),
    )
    protocol = product.record(order, {})
    assert protocol["encoding"] == "E5M2"
    assert protocol["scale_encoding"] == "E6M0"
    with pytest.raises(ValueError, match="all-ones"):
        replace(product, scale=replace(product.scale, nonfinite_code=62)).record(order, {})
    with pytest.raises(ValueError, match="distinct declared setup"):
        replace(product, settings=("missing",)).bind(bus, bus.commands, ())
    with pytest.raises(ValueError, match="resident address"):
        replace(product, right_end="n").bind(bus, bus.commands, ())
    with pytest.raises(ValueError, match="more than one"):
        product.bind(bus, bus.commands, (Scan,))
    launches = product.bind(bus, bus.commands, ())
    bus.commands.check_operations()
    assert bus.commands.operations["RUN"]["fields"]["accumulate"] == "keep"
    assert bus.commands.views(launches)["roles"]["compute"] == ["DOT", "AGAIN", "RUN"]


def test_only_bound_active_settings_can_drive_a_readout():
    class Layout:
        rocc = word(0x0B)
        MODE = Command(0, rtl="PHYSICAL")
        START = Command(1, SourceRegisters())
        DOT = Command(2, SourceRegisters())
        AGAIN = Command(3, SourceRegisters())

    isa = InstructionCatalog(encoding=Layout())
    ops = isa.family(Layout.rocc)
    for cmd in (Layout.START, Layout.DOT, Layout.AGAIN):
        ops(cmd, "Product stage")
    mode = ops.forms(Layout.MODE)

    def select(index):
        return SourceRegisters.selected(packed(mode=2)[0], index, rs1=(), rs2=None)

    mode.fields("live", "Active", select(0))
    mode.fields("absent", "Unavailable", select(1), availability="disabled")
    mode.fields("future", "No behavior", select(2), availability="reserved")
    bus = BlockPort(
        isa,
        ProductStages("START", "DOT", "AGAIN"),
        buffer=RowBuffer("local", "sram", Rows(32), Bytes(4)),
        address_limit=Formula.constant(256),
    )
    v = Symbols()
    with pytest.raises(ValueError, match="enabled setting"):
        bus._setting(v.PHYSICAL.live)
    bus.setting(mode)
    assert bus._setting(v.PHYSICAL.live) == "live"
    for state in (v.PHYSICAL.absent, v.PHYSICAL.future, v.MODE.live, v.OTHER.live):
        with pytest.raises(ValueError, match="enabled setting"):
            bus._setting(state)
