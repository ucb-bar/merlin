"""An independent two-bit channel with the store declared first."""

from dataclasses import replace

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.operands import Tile, Value, last
from merlin.contracts.isa.rv32 import RV32I, Commands, InstructionCatalog
from merlin.contracts.isa.transitions import channel_rings


def test_a_wait_frees_its_own_slot_even_when_completions_reorder():
    rule = {"kind": "wait", "issues": ["SEND", "SAVE"], "channel": "tag", "initial": {}, "ring_slots": 2}
    rings = channel_rings({"JOIN": rule})

    def send(op, tag):
        rings[op].observe(op, {"tag": tag})

    send("SEND", 3)
    with pytest.raises(ValueError, match="channel 3"):
        send("SAVE", 3)
    send("SAVE", 2)
    send("JOIN", 2)
    send("JOIN", 2)
    with pytest.raises(ValueError, match="slot 0"):
        send("SEND", 1)
    send("JOIN", 3)
    send("SAVE", 1)


def test_wait_derives_directions_and_upper_address_setting():
    isa = InstructionCatalog()
    tag = bits("tag", 8, 7)
    shape = RV32I.custom(0x0B, function=(31, 29))
    ports = (tag, bits("slot", 12, 9), bits("addr", 18, 13), bits("size", 26, 19))
    op = isa.family(Commands.by(
        shape, "function", SAVE=(0, *ports), LOAD=(1, *ports), PAGE=(2, bits("high", 14, 9)), JOIN=(3, tag),
    ))

    def host(addr: Value, size: Value) -> Tile:
        return Tile("host", (last.PAGE.high << 20) + addr, rows=1, columns=size.low(8))

    @op.instruction
    def SAVE(slot: Value, addr: Value, size: Value) -> None:
        "Write a buffer to the host."
        host(addr, size)[:] = Tile("buf", slot)

    @op.instruction
    def LOAD(slot: Value, addr: Value, size: Value) -> None:
        "Read a buffer from the host."
        Tile("buf", slot)[:] = host(addr, size)

    @op.instruction
    def PAGE() -> None:
        "Set the upper address."

    @op.instruction
    def JOIN() -> None:
        "Wait for a tag."

    channel = isa.issue.wait(JOIN, ["SAVE", "LOAD"], channel="tag", initial={"PAGE.high": 3})
    isa.build()
    instructions = {op.name: op for op in isa.instructions}
    assert channel.command is isa["JOIN"]
    assert isa.channel_wait(isa["JOIN"]) is channel

    def bind(rule=channel):
        return AlignedDMA.channel(
            instructions, rule=rule,
            line_slice=(2, 10), row_bytes="line", beat_bytes=str(Symbols().beat),
            address_bits=26, max_bytes=128, capacity="1024",
        )

    dma = bind()
    assert (dma.load, dma.store, dma.selector) == ("LOAD", "SAVE", "tag")
    assert dma.transfer.configure == "PAGE"
    assert dma.transfer.address == "latest(PAGE.high, 3) * (1 << 20) + addr"
    with pytest.raises(ValueError, match="wait controller"):
        isa.channel_wait(isa["PAGE"])
    with pytest.raises(ValueError, match="wait controller"):
        bind(replace(channel, command=replace(isa["JOIN"])))
    instructions["PAGE"] = replace(instructions["PAGE"], body=None)
    with pytest.raises(ValueError, match="setting"):
        bind()
    instructions["SAVE"] = instructions["LOAD"]
    with pytest.raises(ValueError, match="reverse"):
        bind()
