"""An independent two-bit channel with the store declared first."""

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.operands import Tile, Value, last
from merlin.contracts.isa.rv32 import RV32I, Commands, InstructionCatalog
from merlin.contracts.isa.transitions import wait
from merlin.contracts.isa.word_stream import TaggedChannel


def test_wait_derives_directions_and_upper_address_setting():
    isa = InstructionCatalog()
    tag = bits("tag", 8, 7)
    shape = RV32I.custom(0x0B, function=(31, 29))
    ports = (tag, bits("slot", 12, 9), bits("addr", 18, 13), bits("size", 26, 19))
    op = isa.family(Commands.by(shape, "function", SAVE=0, LOAD=1, PAGE=2, JOIN=3))

    def host(addr: Value, size: Value) -> Tile:
        return Tile("host", (last.PAGE.high << 20) + addr, rows=1, columns=size.low(8))

    @op("SAVE", operands=ports)
    def save(slot: Value, addr: Value, size: Value) -> None:
        "Write a buffer to the host."
        host(addr, size)[:] = Tile("buf", slot)

    @op("LOAD", operands=ports)
    def load(slot: Value, addr: Value, size: Value) -> None:
        "Read a buffer from the host."
        Tile("buf", slot)[:] = host(addr, size)

    @op("PAGE", operands=(bits("high", 14, 9),))
    def page() -> None:
        "Set the upper address."

    @op("JOIN", operands=(tag,))
    def join() -> None:
        "Wait for a tag."

    isa.issue.controller("JOIN", wait(["SAVE", "LOAD"], channel="tag", initial={"PAGE.high": 3}))
    instructions = {row["id"]: row for row in isa.build()}
    channel = TaggedChannel.from_wait(isa, beat_bytes=Symbols().beat, address_bits=26)
    assert channel.wait is isa["JOIN"]

    def bind():
        return AlignedDMA.channel(
            instructions, wait=channel.wait.name, rule=isa.controllers[channel.wait.name],
            line_slice=(2, 10), row_bytes="line", beat_bytes=str(channel.beat_bytes),
            address_bits=channel.address_bits,
        )

    dma = bind()
    assert (dma.load, dma.store, dma.selector) == ("LOAD", "SAVE", "tag")
    assert dma.transfer.configure == "PAGE"
    assert dma.transfer.address == "latest(PAGE.high, 3) * (1 << 20) + addr"
    with pytest.raises(ValueError, match="wait controller"):
        TaggedChannel.from_wait(isa, wait="PAGE", beat_bytes=Symbols().beat, address_bits=26)
    instructions["PAGE"]["cases"] = []
    with pytest.raises(ValueError, match="setting"):
        bind()
    instructions["SAVE"] = instructions["LOAD"]
    with pytest.raises(ValueError, match="reverse"):
        bind()
