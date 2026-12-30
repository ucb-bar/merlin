"""A three-source instruction with one read port per interleaved register bank."""

from dataclasses import asdict

import pytest

from merlin.contracts.isa.operands import Registers
from merlin.contracts.isa.rv32 import (
    RV32I,
    Commands,
    InstructionCatalog,
    RegisterBankEncoding,
)
from merlin.contracts.isa.stream import read_conflict, stream_rules


def example(*, banks=4, broadcast=True):
    regs = RegisterBankEncoding("stripe", holds=Registers(8, 1, 1, "byte"))
    x = regs.read(9, 7, name="x").group(2, alignment=2)
    y = regs.read(12, 10, name="y").group(2, alignment=2)
    z = regs.update(15, 13, name="z").group(2, alignment=2)
    word = RV32I.custom(0x0b, x, y, z, function=(31, 16))
    ops = Commands.by(word, "function", MERGE=0)
    catalog = InstructionCatalog()
    catalog.family(ops)("MERGE", "Combine both operands with the destination.")
    rule = regs.lockstep_reads(ops, banks=banks, broadcast=broadcast)
    return {"state": {"stripe": asdict(regs.storage)}, "instructions": catalog.build(),
            "stream": {"delay_slots": 0, "lockstep_reads": [rule]}}


def test_conflict_on_any_pair_including_a_read_write_destination():
    rule = stream_rules(example())["MERGE"]
    assert read_conflict(rule, {"x": 0, "y": 2}) is None  # allocation in progress
    assert read_conflict(rule, {"x": 0, "y": 2, "z": 2}) is None
    assert read_conflict(rule, {"x": 0, "y": 2, "z": 6}) == "y and z contend for read bank 2"
    assert read_conflict(rule, {"x": 4, "y": 0}) == "x and y contend for read bank 0"
    assert read_conflict(stream_rules(example(banks=8))["MERGE"], {"x": 0, "y": 2, "z": 6}) is None
    assert read_conflict(stream_rules(example(broadcast=False))["MERGE"], {"x": 0, "y": 0})


@pytest.mark.parametrize("edit", [
    {"file": "other"}, {"banks": True}, {"banks": 3}, {"banks": 0}, {"broadcast": 1},
    {"commands": ["NONE"]}, {"commands": ["MERGE", "MERGE"]}, {"commands": []},
])
def test_inconsistent_port_description(edit):
    isa = example()
    isa["stream"]["lockstep_reads"][0].update(edit)
    with pytest.raises(ValueError, match="lockstep|bank geometry"):
        stream_rules(isa)


@pytest.mark.parametrize("edit", [{"field": "nonexistent"}, {"span": 1}, {"span": 0}])
def test_sources_must_advance_together(edit):
    isa = example()
    isa["instructions"][0]["register_operands"][0].update(edit)
    with pytest.raises(ValueError, match="equal span"):
        stream_rules(isa)
