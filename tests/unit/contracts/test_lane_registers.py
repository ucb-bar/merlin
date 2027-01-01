"""Encoded SIMT tests must preserve lane and operand identities across different word layouts."""

from dataclasses import replace

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.exchange import Shuffle
from merlin.contracts.isa.rv32 import (
    Commands,
    InstructionCatalog,
    InstructionForm,
    RegisterBankEncoding,
)
from merlin.contracts.isa.vector_ops import Lane
from merlin.contracts.numerics.words import WordOp
from merlin.testgen.qualification import guards, obligations, protocols, suite
from merlin.testgen.qualification.operations import catalog
from merlin.testgen.qualification.registers import qualify_registers
from merlin.verification.lane_registers import LaneRegisters


@pytest.mark.parametrize("name", ("muon", "vortex"))
def test_lane_obligations(name):
    design = load_design(f"examples/designs/{name}/spec")
    rows = qualify_registers(design)
    assert len(rows) == (25 if name == "muon" else 28)
    assert all(row["cases"] == 5 and row["status"] == "checked_cpu" for row in rows.values())
    words = dict(suite.encodings(design.isa))
    protocols.padding(design.isa, words)
    report = obligations.evaluate(design, catalog(design)["forms"], words, protocols.controllers(design.isa, words),
                                  guards.generate(design.isa))
    for operation, row in rows.items():
        case = report["forms"][operation]
        assert case["register_evidence"] == row
        assert case["status"]["dataflow"] == "interpreted"
        assert case["status"]["execution"] == "unmeasured"
        assert not row["device_executed"] and not row["fx_match"]


def test_partial_initialization_aliases_and_rejection_before_commit():
    design = load_design("examples/designs/vortex/spec")
    a, b = ("scalar_register", 1), ("scalar_register", 2)
    machine = LaneRegisters(design, {a: (1, None, 3, 4), b: (2, 7, 9, 44)})
    word = encode(machine.modes, "SUB", {"rs1": 1, "rs2": 2, "rd": 2})
    before = dict(machine.registers)
    with pytest.raises(ValueError, match="lane 1"):
        machine.step(word, 0b0011)
    assert machine.registers == before
    result = machine.step(word, 0b0101)
    assert result.reads == (a, b) and result.destination == b
    assert result.values == (0xFFFFFFFF, 7, 0xFFFFFFFA, 44)
    assert machine.step(word, 0b0101).values == (2, 7, 9, 44)

    zero = machine.step(encode(machine.modes, "SUB", {"rs1": 0, "rs2": 2, "rd": 0}), 0b1111)
    assert zero.destination is None and zero.reads == (b,) and zero.values == (0,) * 4
    for bad in (-1, 0, False, 16):
        with pytest.raises(ValueError):
            machine.step(word, bad)


def test_contract_rejects_mismatched_equations_and_ports():
    design = load_design("examples/designs/vortex/spec")
    mode = next(m for m in design.isa["instructions"] if m["id"] == "ADD")
    row = mode["lane_operation"]
    row["equation"]["expression"][0] = "subi"
    with pytest.raises(ValueError, match="invalid lane operation"):
        design.validate()
    row["equation"] = WordOp.SUB.equation(32)
    with pytest.raises(ValueError, match="tensor mapping"):
        design.validate()
    row["equation"] = WordOp.ADD.equation(32)
    mode["register_operands"][0]["access"] = "read"
    with pytest.raises(ValueError, match="directions"):
        design.validate()


def test_nonstandard_opcode_register_names_and_width():
    bank = RegisterBankEncoding("pixels", count=5)
    z, x, y = bank.write(9, 7, name="z"), bank.read(12, 10, name="x"), bank.read(15, 13, name="y")
    form = InstructionForm(0x55, (z, x, y), width=16)

    class Encoding:
        arithmetic = Commands.by(form, "opcode", DIFFERENCE=0x55)

    class Pixels(InstructionCatalog, encoding=Encoding):
        lane_bits = 8

        class Arithmetic:
            DIFFERENCE = Lane(z).write(Lane(x) - Lane(y))

    isa = Pixels()
    with pytest.raises(ValueError, match="source order"):
        isa.equations(Pixels.Arithmetic, Commands.by(replace(form, operands=(z, y, x)), "opcode", DIFFERENCE=0x55))
    base = load_design("examples/designs/vortex/spec")
    added, = isa.build()
    words = base.isa["instructions"]
    design = replace(base, isa={**base.isa, "instructions": [*words, {**added, "priority": len(words)}]})
    cpu = LaneRegisters(design, {("pixels", 0): (1, 2, 3, 4), ("pixels", 4): (8,) * 4})
    assert cpu.step(0x8055, 0b1001).values == (249, 2, 3, 252)
    with pytest.raises(ValueError, match="bounds"):
        cpu.step(0xA055, 1)
    assert qualify_registers(design)["DIFFERENCE"]["status"] == "checked_cpu"


def test_exchange_can_alias_its_source_and_select_by_other_register_bits():
    bank = RegisterBankEncoding("pixels", count=5)
    z, x, y = bank.write(9, 7, name="z"), bank.read(12, 10, name="x"), bank.read(15, 13, name="y")
    form = InstructionForm(0x55, (z, x, y), width=16)

    class Pixels:
        NEIGHBOR = z.write(Shuffle(delta=8, clamp=4, segment=0).xor(x, y))

    isa = InstructionCatalog()
    isa.equations(Pixels, Commands.by(form, "opcode", NEIGHBOR=0x55))
    mode, = isa.build()
    base = load_design("examples/designs/vortex/spec")
    words = base.isa["instructions"]
    mode["priority"] = len(words)
    design = replace(base, isa={**base.isa, "instructions": [*words, mode]})
    cpu = LaneRegisters(design, {("pixels", 1): (5, 6, None, 8), ("pixels", 2): (0x130,) * 4})
    word = encode(cpu.modes, "NEIGHBOR", {"z": 1, "x": 1, "y": 2})
    assert cpu.step(word, 0b1011).values == (6, 5, None, 8)
    mode["lane_exchange"]["layout"]["clamp"] = 9
    with pytest.raises(ValueError, match="overlap"):
        design.validate()


def test_shared_floating_registers_preserve_inactive_payload_and_require_live_rounding():
    design = load_design("examples/designs/muon/spec")
    bank = "scalar_register"
    initial = {
        (bank, 1): (0x3F800000, 0x7FA00000) + (None,) * 14,
        (bank, 2): (0x3F800000,) * 16,
        (bank, 3): (0x33800000,) * 16,
    }
    cpu = LaneRegisters(design, initial)
    fields = {"rs1": 1, "rs2": 2, "rs3": 3, "rd": 1}
    static = encode(cpu.modes, "FMADD_S", fields)
    live = encode(cpu.modes, "FMADD_S_DYN", fields)
    for rounding in (None, True, -1, 5, 7):
        with pytest.raises(ValueError, match="live"):
            cpu.step(live, 1, rounding=rounding)
    with pytest.raises(ValueError, match="static"):
        cpu.step(static, 1, rounding=0)
    with pytest.raises(ValueError, match="finite"):
        cpu.step(static, 3)
    assert cpu.registers == initial

    # 1 * 1 + 2**-24 is exactly halfway between two adjacent binary32 numbers.
    assert cpu.step(static, 1).values == initial[bank, 1]
    for rm in range(5):
        cpu = LaneRegisters(design, initial)
        update = cpu.step(live, 1, rounding=rm)
        assert update.reads == tuple(initial)
        assert update.values == (0x3F800000 + int(rm in (3, 4)), *initial[bank, 1][1:])
        # A subsequent integer instruction reads the same physical register bits.
        word = encode(cpu.modes, "ADDI", {"rs1": 1, "rd": 2, "imm_low": 1, "imm_high": 0})
        assert cpu.step(word, 1).values[0] == update.values[0] + 1


def test_malformed_floating_register_order_fails_on_load():
    design = load_design("examples/designs/muon/spec")
    form = design.software["indexed"]["fmadd_s"]
    assert form["registers"] == ["rs1", "rs2", "rs3", "rd"]
    form["registers"][:2] = ["rs2", "rs1"]
    with pytest.raises(ValueError, match="register fields"):
        design.validate()
