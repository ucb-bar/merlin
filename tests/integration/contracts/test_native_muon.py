"""Cross-warp data exchange with the pinned Cyclotron functional model.

The Rust harness uses the upstream decoder, register file, execution,
scoreboard and scheduler with direct flat memory. It supplies issue order.
"""

import subprocess
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, encode
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_control import ControlStep
from merlin.verification.warp_memory import Access
from tests.integration.contracts.test_native_streams import pinned

ACTIVE = 0x7F7F
REG = "scalar_register"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    root = pinned("MERLIN_TEST_CYCLOTRON_SRC", "muon", "cyclotron") / "src"
    work = tmp_path_factory.mktemp("exchange")

    def lines(unit, *spans):
        text = (root / f"{unit}.rs").read_text().splitlines(keepends=True)
        return "".join("".join(text[lo - 1:hi]) + "\n" for lo, hi in spans)

    # Omit unrelated floating, CSR and timing paths. Replace an external
    # Rust map crate with a standard-library lookup with the original entries.
    execute = lines("muon/execute", (15, 212), (447, 548), (578, 623), (650, 732), (738, 785), (808, 825), (831, 885))
    execute = execute.replace("FromPrimitive, ", "").replace("static INSTS:", "let INSTS:").replace("static OP", "let OP")
    execute = execute.replace("phf::Map", "std::collections::BTreeMap").replace('InstDef("b', 'InstDef::<fn([u32;2])->bool>("b')
    source = [
        lines("utils", (13, 28), (49, 86)).replace("sel64", "sel"),
        lines("muon/decode", (10, 226), (243, None)), execute,
        lines("muon/scheduler", (13, 57)), "impl Scheduler {",
        lines("muon/scheduler", (92, 99), (128, 315), (321, 324), (348, 371)), "}",
        lines("base/mem", (3, 49)), lines("sim/flat_mem", (8, 55)), "}", lines("sim/trace", (46, 54)),
        lines("muon/warp", (52, 94), (690, 709)), "impl Warp {", lines("muon/warp", (191, 250), (393, 566)), "}",
        lines("neutrino/counters", (9, 87)), lines("neutrino/scoreboard", (13, 116), (130, 310)),
        "impl Neutrino {", lines("neutrino/neutrino", (50, 145)),
    ]
    (work / "cyclotron.rs").write_text("\n".join(source))
    (work / "warp.rs").write_bytes((Path(__file__).parent / "lane_reference/warp.rs").read_bytes())
    subprocess.run(["rustc", "--edition=2021", "warp.rs"], cwd=work, check=True, timeout=60)
    return work / "warp"


def launch(order):
    design = load_design("examples/designs/muon/spec")
    block = WarpBlock(design, (ACTIVE, ACTIVE))
    block.bind(0, 1, (0, 1))
    for w, warp in enumerate(block.warps):
        for reg in range(1, 9):
            values = []
            for i in range(16):
                a = 0x210 + w * 64 + i * 4 if ACTIVE >> i & 1 else 0xFFFFFFFF
                b = 0x210 + (1 - w) * 64 + i * 4 if ACTIVE >> i & 1 else 0xFFFFFFFF
                operands = (a, 256 + 64 * w + i, (i ^ w) & 1, 0xBADC0DE, b, 1, 2, 0xFACEFEED)
                values.append(operands[reg - 1])
            warp.cpu.registers[REG, reg] = tuple(values)

    def emit(name, offset=None, **args):
        if offset is not None:
            args.update(imm_low=offset & 0xFFFFFF, imm_high=(offset >> 24) & 255)
        return encode(design.isa["instructions"], name, args)

    prefix = [
        emit("SW", -16, rs1=1, rs2=2),
        emit("WARP_SPLIT", rs1=3, rd=0),
        emit("BEQ", 24, rs1=3, rs2=0),
        emit("LW", -16, rs1=1, rd=4),
        emit("BEQ", 16, rs1=0, rs2=0),
        emit("ADDI", 4096, rd=4, rs1=2),
        emit("SW_SHARED", -16, rs1=1, rs2=4),
    ]
    join = emit("WARP_JOIN", rs1=0)
    suffix = [emit("FENCE_SHARED"), emit("NU_SYNC_WARPS", rs1=6, rs2=7), emit("LW_SHARED", -16, rs1=5, rd=8)]
    assert suffix[1] == 0x001000007062005B
    return block, prefix + (suffix + [join] if order.startswith("early") else [join] + suffix)


def replay(block, words, log):
    pc_next = [0x1000, 0x1000]
    transfers = 0
    for line in log:
        kind, who, *row = line.split()
        wid = int(who)
        warp = block.warps[wid]
        if kind == "result":
            assert tuple(int(x, 16) for x in row) == warp.cpu.registers[REG, 8]
            continue
        assert kind == "step"
        pc, active, after, resume, waiting = (int(x, 16) for x in row[:5])
        assert pc == pc_next[wid] and active == warp.active and wid not in block.waiting
        pc_next[wid] += 8
        word = words[(pc - 0x1000) // 8]
        name, fields = decode(warp.cpu.modes, word)
        if name == "NU_SYNC_WARPS":
            block.barrier(wid, word, ready={})
        elif name == "BEQ":
            # The two branches in this fixture are uniform on the selected path.
            source = fields["rs1"]
            values = warp.cpu.registers[REG, source] if source else (0,) * 16
            decisions = {x == 0 for i, x in enumerate(values) if active >> i & 1}
            assert len(decisions) == 1 and fields["rs2"] == 0 and fields["imm_high"] == 0
            if decisions.pop():
                pc_next[wid] = pc + fields["imm_low"]
        elif name != "FENCE_SHARED":  # flat-memory observation, no latency model
            step = block.issue(wid, word, pc)
            if isinstance(step, ControlStep) and step.redirect is not None:
                pc_next[wid] = step.redirect
            if isinstance(step, tuple):
                expected = []
                for event in row[5:]:
                    lane, bank, op, addr, value = event.split(":")
                    expected.append(Access(int(lane), {"g": "global", "s": "shared"}[bank],
                                           int(addr, 16), 4, int(value, 16), op == "w"))
                assert step == tuple(expected)
                transfers += len(step)
        assert pc_next[wid] == resume and after == warp.active
        assert waiting == sum(1 << w for w in block.waiting)
    block.finish()
    assert transfers == 98 and pc_next == [0x1000 + len(words) * 8] * 2


@pytest.mark.parametrize("order,correct", [("baseline", 28), ("rotate", 28), ("early", 22), ("early-rotate", 14)])
def test_exchange(model, order, correct):
    block, words = launch(order)
    schedule = "rotate" if order.endswith("rotate") else "baseline"
    run = subprocess.run([model, schedule], text=True, input="".join(f"{w:016x}\n" for w in words),
                         capture_output=True, check=True, timeout=10)
    log = run.stdout.splitlines()
    matched = 0
    for line in log[-2:]:
        result, wid, *values = line.split()
        assert result == "result" and len(values) == 16
        other = 1 - int(wid)
        for i, raw in enumerate(values):
            if ACTIVE >> i & 1:
                expected = 256 + 64 * other + i + (0 if (i ^ other) & 1 else 4096)
                matched += int(raw, 16) == expected
            else:
                assert int(raw, 16) == 0xFACEFEED
    assert matched == correct
    if correct == 28:
        replay(block, words, log)
    else:
        with pytest.raises(ValueError, match="unfinished branch paths"):
            replay(block, words, log)
