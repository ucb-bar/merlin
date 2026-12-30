"""Two warps execute an elementwise product followed by a residual addition, with and without rendezvous."""

import pytest
import torch

from merlin.contracts import load_design
from merlin.contracts.isa.collective import LocalBarrier
from merlin.contracts.isa.encoding import encode
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_orders import Barrier, Issue, explore


@pytest.mark.parametrize("target", ["muon", "vortex"])
def test_residual_program(target):
    design = load_design(f"examples/designs/{target}/spec")
    block = WarpBlock(design, [0b111, 0b111])
    block.bind(0, 0, (0, 1))
    modes = block.warps[0].cpu.modes
    operations = {m["id"]: m for m in modes}
    barrier, = (m for m in modes if "local_barrier" in m)
    rule = LocalBarrier.read(barrier)
    word = encode(modes, barrier["id"], {rule.selector: 1, rule.count: 2})
    wait = Barrier(word, dict.fromkeys(rule.drains, True))
    width = block.warps[0].cpu.warp.width
    bank = "scalar_register"
    x, y, residual = torch.tensor([[1, -3, 5], [7, 2, -2], [4, -5, 10]], dtype=torch.int32)
    expected = tuple(torch.addcmul(residual, x, y).tolist())
    mask = (1 << block.warps[0].cpu.xlen) - 1
    for warp in block.warps:
        for index, values in enumerate(([0] * 3, [2] * 3, x, y, residual, [0x10000, 0x10004, 0x10008]), 1):
            warp.cpu.registers[bank, index] = tuple(int(v) & mask for v in values) + (None,) * (width - 3)
    block.data.update({("global", 0x10000 + i): 0 for i in range(12)})

    def instruction(name, **fields):
        args = {f["name"]: 0 for f in operations[name]["operands"]}
        return Issue(encode(modes, name, args | fields), 0)

    producer = (instruction("MUL", rd=7, rs1=3, rs2=4), instruction("SW", rs1=6, rs2=7))
    consumer = (instruction("LW", rd=8, rs1=6), instruction("ADD", rd=9, rs1=8, rs2=5))

    def output(state):
        words = state.warps[1].cpu.registers[bank, 9][:3]
        return tuple((v & 0x7FFFFFFF) - (v & 0x80000000) for v in words)

    protected = ((*producer, wait), (wait, *consumer))
    ordered = explore(block, protected, output, budget=64)
    assert ordered.invariant and ordered.completed == 4, ordered
    assert set(ordered.witnesses) == {expected}
    race = explore(block, (producer, consumer), output, budget=64)
    assert race.completed == 6 and not race.invariant
    assert set(race.witnesses) == {expected, tuple(residual.tolist())}
    assert race.witnesses[expected] == (0, 0, 1, 1)
    missing = explore(block, (producer, (wait, *consumer)), output, budget=64)
    assert not missing.invariant and missing.refusals and not missing.completed
    limited = explore(block, protected, output, budget=10)
    assert limited.truncated and not limited.invariant
    assert not any(block.data.values()) and not block.waiting
