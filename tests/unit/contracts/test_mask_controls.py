"""A predicate produced by arithmetic drives two complementary paths."""

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.testgen.qualification.masks import qualify_masks
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.warp_control import WarpTrace


@pytest.mark.parametrize("target,first,leader,distance", [
    ("muon", 0b0111, 0, 8),
    ("vortex", 0b1000, 3, 4),
])
def test_compute_split_conditional_writeback_and_resume(target, first, leader, distance):
    design = load_design(f"examples/designs/{target}/spec")
    evidence = qualify_masks(design)
    assert len(evidence) == (17 if target == "muon" else 7)
    assert all(case["status"] == "checked_cpu" and not case["device_executed"] for case in evidence.values())
    cpu = LaneRegisters(design)
    width = cpu.warp.width
    bank = "scalar_register"
    cpu.registers[bank, 1] = tuple(range(width))
    cpu.registers[bank, 2] = (3,) * width
    cpu.registers[bank, 3] = (99,) * width
    cpu.registers[bank, 5] = (7,) * width
    state = WarpTrace(cpu, 15)
    assert cpu.warp.leader_index(state.active) == leader
    comparison = encode(cpu.modes, "SLTU", {"rd": 4, "rs1": 1, "rs2": 2})
    state.issue(comparison, 0x1000)
    assert cpu.registers[bank, 4][:4] == (1, 1, 1, 0)
    split = encode(cpu.modes, "WARP_SPLIT", {"rs1": 4, "rd": 3})
    join = encode(cpu.modes, "WARP_JOIN", {"rs1": 3})
    step = state.issue(split, 0x1040)
    assert step.after == first
    if target == "muon":
        assert step.marker is None and cpu.registers[bank, 3] == (99,) * width
    else:
        assert step.marker == 0 and cpu.registers[bank, 3] == (0,) * width

    add = encode(cpu.modes, "ADD", {"rs1": 5, "rs2": 2, "rd": 5})
    sub = encode(cpu.modes, "SUB", {"rs1": 5, "rs2": 2, "rd": 5})
    state.issue(add if first == 7 else sub, 0x1060)
    resumed = state.issue(join, 0x1100)
    assert resumed.after == (15 ^ first) and resumed.redirect == 0x1040 + distance
    state.issue(sub if first == 7 else add, 0x1080)
    final = state.issue(join, 0x1100)
    assert final.after == 15 and final.redirect is None
    assert cpu.registers[bank, 5] == (10, 10, 10, 4) + (7,) * (width - 4)
    state.finish()
    with pytest.raises(ValueError, match="unmatched"):
        state.issue(join, 0x1100)


def test_clobbered_marker_does_not_reconverge():
    cpu = LaneRegisters(load_design("examples/designs/vortex/spec"))
    cpu.registers["scalar_register", 1] = (1, 1, 0, 0)
    state = WarpTrace(cpu, 15)
    state.issue(encode(cpu.modes, "WARP_SPLIT", {"rs1": 1, "rd": 3}), 0)
    state.issue(encode(cpu.modes, "ADD", {"rs1": 1, "rs2": 1, "rd": 3}), 4)
    with pytest.raises(ValueError, match="unmatched join"):
        state.issue(encode(cpu.modes, "WARP_JOIN", {"rs1": 3}), 8)
    assert state.active == 3
    with pytest.raises(ValueError, match="unfinished"):
        state.finish()


def test_undeclared_leader_and_invalid_control_direction():
    design = load_design("examples/designs/vortex/spec")
    del design.software["dataflow"]["families"]["threads"]["leader"]
    report = qualify_masks(design)
    assert report["TMC"]["status"] == "blocked" and "leader" in report["TMC"]["reason"]
    mode = next(m for m in design.isa["instructions"] if m["id"] == "WARP_JOIN")
    mode["register_operands"][0]["access"] = "write"
    with pytest.raises(ValueError, match="mask control ports"):
        design.validate()


def test_barrier_occupancy_and_drain():
    from merlin.verification.warp_block import WarpBlock

    design = load_design("examples/designs/vortex/spec")
    sample = qualify_masks(design)["BAR"]["barrier"]
    block = WarpBlock(design, (15, 15))
    assert block.limits.shared.stride(4097) == 4160
    assert block.limits.resident_limit(1, 4097) == 3
    assert block.limits.resident_limit(2, 4097) == 2
    with pytest.raises(ValueError, match="exceeds"):
        block.limits.resident_limit(1, 16385)

    block.bind(0, 1, (0, 1))
    for warp in block.warps:
        warp.cpu.registers["scalar_register", 1] = (256,) * 4
        warp.cpu.registers["scalar_register", 2] = (2,) * 4
    word = int(sample["word"], 16)
    ready = dict.fromkeys(sample["drain_holds"], True)
    with pytest.raises(ValueError, match="drain inputs"):
        block.barrier(0, word, ready={})
    held = block.barrier(0, word, ready={**ready, "stores": False})
    assert held.pending == ("stores",)
    with pytest.raises(ValueError, match="cannot mix"):
        block.arrive(1, 0, 1, 0)
    with pytest.raises(ValueError, match="another context"):
        block.bind(1, 0, (0,))
    with pytest.raises(ValueError, match="integer"):
        block.arrive(1, False, 1.0, 0)
    with pytest.raises(ValueError, match="byte address"):
        block.issue(1, 0x0020A023, -1)
    with pytest.raises(ValueError, match="draining"):
        block.issue(0, 0, 0)
    with pytest.raises(ValueError, match="outstanding"):
        block.retire(0)
    assert block.barrier(0, word, ready=ready).waiting == {0}
    with pytest.raises(ValueError, match="waiting"):
        block.issue(0, 0, 0)
    with pytest.raises(ValueError, match="missing"):
        block.retire(0)
    block.warps[1].cpu.registers["scalar_register", 2] = (3,) * 4
    with pytest.raises(ValueError, match="arrival count"):
        block.barrier(1, word, ready=ready)
    block.warps[1].cpu.registers["scalar_register", 2] = (2,) * 4
    assert block.barrier(1, word, ready=ready).released == {0, 1}
    block.retire(0)
    block.bind(0, 1, (0,))
    with pytest.raises(ValueError, match="phase"):
        block.arrive(0, 0, 1, 0)
    assert block.arrive(0, 0, 1, 1).generation == 2
    block.finish()


def test_leader_branch_indirect_link_and_mask():
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    warp = WarpTrace(cpu, 0b1010)
    bank = "scalar_register"
    cpu.registers[bank, 1] = (None, 0x80000000, None, 0) + (None,) * 12
    cpu.registers[bank, 2] = (None, 0, None, 8) + (None,) * 12
    displacement = {"imm_low": 0xFFFFF8, "imm_high": 255}
    operands = dict(rs1=1, rs2=2, **displacement)
    assert warp.issue(encode(cpu.modes, "BLT", operands), 0).redirect == 0xFFFFFFF8
    assert warp.issue(encode(cpu.modes, "BLTU", operands), 0).redirect is None
    # A link may replace the base register. The target uses the previous base.
    target = warp.issue(encode(cpu.modes, "JALR", dict(rs1=1, rd=1, **displacement)), 32)
    assert target.redirect == 0x7FFFFFF8
    assert cpu.registers[bank, 1][:4] == (None, 40, None, 40)
    warp.issue(encode(cpu.modes, "READ_TMASK", {"rd": 1}), 16)
    assert cpu.registers[bank, 1][:4] == (None, 10, None, 10)
    assert warp.issue(encode(cpu.modes, "JAL", dict(rd=0, **displacement)), 40).redirect == 32
    assert (bank, 0) not in cpu.registers
    with pytest.raises(ValueError, match="unaligned"):
        warp.issue(encode(cpu.modes, "JALR", dict(rs1=1, rd=1, **displacement)), 32)
    assert cpu.registers[bank, 1][:4] == (None, 10, None, 10)


def test_byte_relative_address_wraps_only_in_active_lanes():
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    cpu.registers["scalar_register", 1] = (5,) * 16
    trace = WarpTrace(cpu, 3)
    # This is a byte displacement of -9. No control transfer or implicit page shift.
    for rd in (0, 1):
        word = encode(cpu.modes, "AUIPC", {"rd": rd, "imm_low": 0xFFFFF7, "imm_high": 0xFF})
        step = trace.issue(word, 8)
        assert step.after == 3 and step.redirect is None
    assert ("scalar_register", 0) not in cpu.registers
    assert cpu.registers["scalar_register", 1] == (0xFFFFFFFF,) * 2 + (5,) * 14
