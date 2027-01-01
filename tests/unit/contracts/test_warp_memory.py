"""Active-lane physical requests and completed byte effects."""

from copy import deepcopy

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.lane_memory import Interleave, LaneSpace, Window
from merlin.testgen.qualification.warp_memory import qualify_accesses
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.warp_control import WarpTrace
from merlin.verification.warp_memory import Access, WarpMemory


@pytest.mark.parametrize("machine,forms,cases", [("muon", 4, 8), ("vortex", 8, 64)])
def test_generated_accesses(machine, forms, cases):
    design = load_design(f"examples/designs/{machine}/spec")
    rows = qualify_accesses(design)
    assert len(rows) == forms
    assert all(r["status"] == "checked_cpu" and not r["device_executed"] for r in rows.values())
    assert sum(r["cases"] for r in rows.values()) == cases
    assert rows == qualify_accesses(design)


def test_local_decoder_excludes_the_unbacked_tail_from_global_memory():
    from examples.designs.vortex.spec.config import VortexConfig
    from examples.designs.vortex.spec.isa import VortexISA

    assert VortexConfig(threads=16).shared_bytes == 32768
    cfg = VortexConfig(shared_bytes=12288)
    design = load_design("examples/designs/vortex/spec")
    design.isa["instructions"] = VortexISA(cfg).build()
    effect = WarpMemory(design).effects["LB"]

    def access(offset):
        return effect.evaluate({"rs1": cfg.shared_base + offset, "rd": 1, "immediate": 0}, 0xFFFFFFFF)

    assert access(12287)["regions"][0]["name"] == "shared"
    assert "unbounded" in access(12288) and "unbounded" in access(16383)
    assert access(16384)["regions"][0]["name"] == "global"


def test_mixed_lanes_and_transactional_failures():
    design = load_design("examples/designs/vortex/spec")
    cpu = LaneRegisters(design)
    memory = WarpMemory(design)
    cpu.registers["scalar_register", 1] = (0xDFF80010, 0x23460, 0xDEADBEFF, 0xDFF40010)
    cpu.registers["scalar_register", 2] = (1, 2, 3, 4)
    with pytest.raises(ValueError, match="unaligned.*lane 2"):
        memory.step(WarpTrace(cpu, 15), 0xFE20A823)
    assert memory.data == {}
    warp = WarpTrace(cpu, 11)
    assert memory.step(warp, 0xFE20A823) == (
        Access(0, "shared", 0xDFF80000, 4, 1, True),
        Access(1, "global", 0x23450, 4, 2, True),
        Access(3, "global", 0xDFF4FD00, 4, 4, True),
    )
    before = memory.data.copy()
    cpu.registers["scalar_register", 1] = (0x23460,) * 4
    with pytest.raises(ValueError, match="conflicting"):
        memory.step(warp, 0xFE20A823)
    assert memory.data == before
    cpu.registers["scalar_register", 1] = (0x23460, 0x31450, None, 0x40)
    before = cpu.registers.copy()
    with pytest.raises(ValueError, match="uninitialized"):
        memory.step(warp, encode(cpu.modes, "LW", {"rs1": 1, "rd": 1, "immediate": 0xFF0}))
    assert cpu.registers == before
    with pytest.raises(ValueError, match="unsupported"):
        memory.step(WarpTrace(cpu, 8), encode(cpu.modes, "LB", {"rs1": 1, "rd": 0, "immediate": 0}))


@pytest.mark.parametrize("op,expected", [("LH", 0xFFFF80FF), ("LHU", 0x80FF), ("LB", 0xFFFFFFFF), ("LBU", 255)])
def test_load_overwrites_base_only_for_active_lanes(op, expected):
    design = load_design("examples/designs/vortex/spec")
    memory = WarpMemory(design)
    memory.data = {("global", 0): 255, ("global", 1): 128}
    cpu = LaneRegisters(design, {("scalar_register", 4): (2, 1, 2, 4)})
    for rd in (0, 4):
        word = encode(cpu.modes, op, {"rs1": 4, "rd": rd, "immediate": 4094})
        result = memory.step(WarpTrace(cpu, 5), word)
        assert [a.value for a in result] == [expected] * 2
    assert cpu.registers == {("scalar_register", 4): (expected, 1, expected, 4)}


def test_prefixed_ram_aliases_do_not_create_extra_storage():
    design = load_design("examples/designs/vortex/spec")
    store = next(m for m in design.isa["instructions"] if m["id"] == "SW")
    store["id"] = "PUT"
    store["lane_transfer"]["space"].update(windows=[], port_bits=13, ram_bytes=64, prefix=0x1000)
    memory = WarpMemory(design)
    cpu = LaneRegisters(design)
    cpu.registers["scalar_register", 1] = (60, 0x103C, 64, 0x1040)
    cpu.registers["scalar_register", 2] = (1, 2, 3, 4)
    word = encode(cpu.modes, "PUT", {"rs1": 1, "rs2": 2, "immediate_low": 0, "immediate_high": 0})
    with pytest.raises(ValueError, match="conflicting stores"):
        memory.transfer(cpu, 3, word)
    for mask in (5, 9):
        with pytest.raises(ValueError, match="unsupported address"):
            memory.transfer(cpu, mask, word)
    assert not memory.data
    assert memory.transfer(cpu, 2, word) == (Access(1, "global", 60, 4, 2, True),)
    cpu.registers["scalar_register", 1] = (60, 0x303C, 0, 0)
    with pytest.raises(ValueError, match="conflicting stores"):
        memory.transfer(cpu, 3, word)


def test_bad_declarations():
    with pytest.raises(ValueError, match="narrower"):
        LaneSpace("a", "r", 32, port_bits=33)
    with pytest.raises(ValueError, match="address prefix"):
        LaneSpace("a", "r", 32, port_bits=12, ram_bytes=64, prefix=4096)
    with pytest.raises(ValueError, match="disjoint"):
        LaneSpace("a", "r", 32, (Window("b", 0, 8), Window("c", 4, 12)))
    with pytest.raises(ValueError, match="complete groups"):
        Window("g", 4, 256, Interleave(2, 64, 4))
    with pytest.raises(ValueError, match="straddle"):
        LaneSpace("a", "r", 32, (Window("b", 2, 12),)).store(4)
    design = load_design("examples/designs/muon/spec")
    for key, value in (("direction", "load"), ("size", 8), ("signed", True)):
        edited = deepcopy(design)
        store = next(m for m in edited.isa["instructions"] if m["id"] == "SW")
        store["lane_transfer"][key] = value
        with pytest.raises(ValueError, match="invalid lane transfer"):
            edited.validate()
