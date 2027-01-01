"""Optional independent comparisons for SIMT integer words and active-lane arithmetic."""

import os
import re
import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.warp_control import WarpTrace
from tests.integration.contracts.test_native_streams import pinned

HARNESS = Path(__file__).parent / "lane_reference"
REG = "ADD SUB SLL SLT SLTU XOR SRL SRA OR AND MUL".split()
IMM = "ADDI SLTI SLTIU XORI ORI ANDI".split()
SHIFT = "SLLI SRLI SRAI".split()
VALUES = (0, 1, 2, 31, 32, 63, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF, 0x11223344)
SIGNED = (-2048, -1025, -1024, -1, 0, 1, 31, 32, 1023, 1024, 2047)
WORD = 0xFFFFFFFF


def cases():
    for name in REG + IMM + SHIFT:
        rhs = VALUES if name in REG else SIGNED if name in IMM else range(32)
        for a, b in product(VALUES, rhs):
            yield name, a, b


def packed(cpu, name, rhs, *, registers=(3, 1, 2)):
    rd, rs1, rs2 = registers
    fields = {"rd": rd, "rs1": rs1}
    if name in REG:
        fields["rs2"] = rs2
    elif name in SHIFT:
        fields["shift"] = rhs
    elif cpu.modes[0]["width"] == 32:
        fields["immediate"] = rhs & 0xFFF
    else:
        fields.update(imm_low=rhs & 0xFFFFFF, imm_high=(rhs >> 24) & 255)
    return encode(cpu.modes, name, fields)


def test_rv32_word_and_scalar_value(tmp_path):
    if "MERLIN_TEST_RV32_SPIKE" not in os.environ:
        pytest.skip("set MERLIN_TEST_RV32_SPIKE to Spike with RV32 support")
    assembly = [".option norvc", ".text", ".global _start", "_start:"]
    for name, a, b in cases():
        assembly.append(f"li x1, 0x{a:x}")
        if name in REG:
            assembly.append(f"li x2, 0x{b:x}")
        assembly.append(f"{name.lower()} x3, x1, {'x2' if name in REG else b}")
    assembly += ["li x5, 1", "la x4, tohost", "sw x5, 0(x4)", "1: j 1b", ".data", ".align 6",
                 ".global tohost", "tohost: .quad 0", ".global fromhost", "fromhost: .quad 0"]
    (tmp_path / "run.S").write_text("\n".join(assembly) + "\n")
    (tmp_path / "link.ld").write_text("SECTIONS { . = 0x80000000; .text : { *(.text) } .data : { *(.data) } }")
    for command in (
        ["llvm-mc", "-triple=riscv32", "-mattr=+m", "-filetype=obj", "run.S", "-o", "run.o"],
        [os.getenv("MERLIN_TEST_LLD", "ld.lld"), "-m", "elf32lriscv", "-T", "link.ld", "--no-relax", "run.o",
         "-o", "run.elf"],
        [os.environ["MERLIN_TEST_RV32_SPIKE"], "-m16", "--isa=RV32IM", "--log-commits", "-l", "--log=run.log", "run.elf"],
    ):
        subprocess.run(command, cwd=tmp_path, check=True, timeout=30)
    log = (tmp_path / "run.log").read_text()
    trace = re.findall(r"\(0x([0-9a-f]+)\) x3\s+0x([0-9a-f]+)", log)
    assert len(trace) == 3113
    for design in ("vortex", "muon"):
        cpu = LaneRegisters(load_design(f"examples/designs/{design}/spec"))
        for (name, a, b), (encoding, result) in zip(cases(), trace, strict=True):
            word = packed(cpu, name, b)
            if design == "vortex":
                assert word == int(encoding, 16)
            cpu.registers["scalar_register", 1] = (a,) * cpu.warp.width
            cpu.registers["scalar_register", 2] = (b & WORD,) * cpu.warp.width
            assert cpu.step(word, 1).values[0] == int(result, 16)


def test_vortex_integer_rtl(tmp_path):
    root = pinned("MERLIN_TEST_VORTEX_SRC", "vortex")
    shutil.copy(HARNESS / "tb.sv", tmp_path)
    subprocess.run(["bash", HARNESS / "build.sh", root], cwd=tmp_path, check=True, timeout=120)
    cpu = LaneRegisters(load_design("examples/designs/vortex/spec"))
    rows = [(packed(cpu, op, b), a, b & WORD, (1, 3, 10, 15, 8)[i % 5])
            for i, (op, a, b) in enumerate(cases())]
    rows.extend((packed(cpu, op, b), 0x80000000, 0xFEEDBAAD, 15) for op in IMM for b in range(4096))
    invalid = {packed(cpu, op, 31) | (1 << 25) for op in SHIFT}
    rows.extend((word, 0, 0, 15) for word in sorted(invalid))
    (tmp_path / "in.txt").write_text("".join(f"{w:x} {a:x} {b:x} {m:x}\n" for w, a, b, m in rows))
    trace = subprocess.run(["obj_dir/Vtb"], cwd=tmp_path, check=True, text=True, stdout=subprocess.PIPE, timeout=30)
    results = [line.split() for line in trace.stdout.splitlines() if line.startswith(("R ", "ILLEGAL "))]
    checked = killed = 0
    for (word, a, b, mask), (tag, received, *lanes) in zip(rows, results, strict=True):
        assert int(received, 16) == word
        if word in invalid:
            assert tag == "ILLEGAL"
            with pytest.raises(ValueError):
                cpu.step(word, mask)
            continue
        assert tag == "R" and len(lanes) == 4
        cpu.registers["scalar_register", 1] = tuple((a ^ (i * 0xFAFE0001)) & WORD for i in range(4))
        cpu.registers["scalar_register", 2] = tuple((b + i * 0x40008011) & WORD for i in range(4))
        actual = cpu.step(word, mask)
        mutant = cpu.step(word ^ (1 << 30), mask) if actual.instruction == "SRAI" else None
        for i, raw in enumerate(lanes):
            if mask & (1 << i):
                assert actual.values[i] == int(raw, 16), (hex(word), i)
                checked += 1
                killed += mutant is not None and mutant.values[i] != int(raw, 16)
    assert (checked, killed) == (104529, 405)


def build_integer_unit(tmp_path, root):
    """Keep decode, GPR, collect and ALU logic. Omit the scheduler and simulator framework."""
    decode = (root / "src/muon/decode.rs").read_text()
    unit = (root / "src/muon/execute.rs").read_text()
    utils = (root / "src/utils.rs").read_text()
    bits = utils[utils.index("pub trait BitSlice64"):utils.index("impl<T: PrimInt")].replace("sel64", "sel")
    registers = decode[decode.index("#[derive(Debug"):decode.index("impl ModuleBehaviors for RegFile")]
    registers += decode[decode.index("impl RegFile {"):]
    alu = unit[unit.index("#[derive(Debug"):unit.index("    pub fn fpu")]
    alu = alu.replace("FromPrimitive, ", "").replace("static OP", "let OP").replace("phf::Map", "std::collections::BTreeMap")
    collect = unit[unit.index("    pub fn collect(ibuf:"):unit.index("    pub fn execute(\n")]
    masks = utils[utils.index("pub trait BitMask"):utils.index("macro_rules! parse_val")]
    branch = unit[unit.index("    pub fn branch("):unit.index("    fn load(")]
    branch = branch.replace("static INSTS", "let INSTS").replace("phf::Map", "std::collections::BTreeMap")
    branch = branch.replace("phf_map!", "branch_table!")
    sfu = unit[unit.index("    pub fn sfu("):unit.index("    pub fn custom3(")]
    scheduler = (root / "src/muon/scheduler.rs").read_text()
    state = scheduler[scheduler.index("#[derive(Debug"):scheduler.index("    pub fn spawn_single_warp")]
    actions = scheduler[scheduler.index("    pub fn sfu("):scheduler.index("    pub fn schedule(")]
    (tmp_path / "integer.rs").write_text(
        bits + masks + registers + alu + branch + collect + sfu + "}\n" + state + actions + "}\n"
    )
    shutil.copy(HARNESS / "probe.rs", tmp_path)
    subprocess.run(["rustc", "--edition=2021", "-O", "probe.rs"], cwd=tmp_path, check=True, timeout=60)


@pytest.fixture(scope="module")
def unit(tmp_path_factory):
    root = pinned("MERLIN_TEST_CYCLOTRON_SRC", "muon", "cyclotron")
    directory = tmp_path_factory.mktemp("cyclotron")
    build_integer_unit(directory, root)
    return directory


def test_wide_integer_model(unit):
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    rows = [(packed(cpu, name, b), 1, a, b & WORD) for name, a, b in cases()]
    groups = ((0, 127, 95), (126, 126, 127), (64, 63, 64), (127, 0, 1), (33, 33, 33))
    for op, regs, mask in product(REG + IMM + SHIFT, groups, (1, 0x8000, 0x1122, 0x5555, 0xFFFF)):
        literals = (0, 0x7FFFFF, 0x800000, 0xFF000001, 0x80000000, 0x7FFFFFFF, WORD)
        for b in (literals if op in IMM else (0, 1, 31) if op in SHIFT else (0,)):
            rows.append((packed(cpu, op, b, registers=regs), mask))
    assert len(rows) == 3113 + 1550
    # The old shift selector produced SRLI in the independent decoder.
    rows.append((0x00004010001A0613, 1, 0x80000000, 1))
    inputs = "".join(" ".join(f"{v:x}" for v in row) + "\n" for row in rows)
    run = subprocess.run(["./probe"], cwd=unit, input=inputs, check=True, stdout=subprocess.PIPE,
                         text=True, timeout=30)
    base = {("scalar_register", j): tuple((i * 0x82ABC123 + j * 0x3FEFFFD1) & WORD for i in range(16))
            for j in range(1, 128)}
    lines = run.stdout.splitlines()
    negative = lines.pop().split()
    assert negative[0] == "srli" and int(negative[1], 16) == 0x40000000
    for (word, mask, *args), line in zip(rows[:-1], lines, strict=True):
        cpu.registers = dict(base)
        for i, value in enumerate(args, 1):
            cpu.registers["scalar_register", i] = (value,) * 16
        actual = cpu.step(word, mask)
        tokens = line.split()
        assert tokens[:-16] == [actual.instruction.lower()] * mask.bit_count()
        assert tuple(int(x, 16) for x in tokens[-16:]) == actual.values, hex(word)


def test_wide_control_model(unit):
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    join = encode(cpu.modes, "WARP_JOIN", {"rs1": 3})
    controls = {
        "TMC": {"rs1": 2},
        "PRED": {"rs1": 1, "rs2": 2},
        "PRED_NOT": {"rs1": 1, "rs2": 2},
        "WARP_SPLIT": {"rs1": 1, "rd": 3},
        "WARP_SPLIT_NOT": {"rs1": 1, "rd": 3},
    }
    rows, expected = [], []
    for op, active, bits in product(controls, (*range(1, 16), 0xFFFF, 0x8001, 0xAA55), range(16)):
        predicate = bits * 0x1111
        cpu.registers["scalar_register", 1] = tuple(predicate >> i & 1 for i in range(16))
        cpu.registers["scalar_register", 2] = tuple(1 << i for i in range(16))
        state = WarpTrace(cpu, active)
        word = encode(cpu.modes, op, controls[op])
        rows.append(f"{word:x} {active:x} {predicate:x} {join:x}\n")
        step = state.issue(word, 0x1000)
        observations = [step.after, 0x1008]
        if op.startswith("WARP_SPLIT"):
            for _ in range(2):
                result = state.issue(join, 0x1040)
                observations.extend((result.after, result.redirect or 0x1048))
                if result.redirect is None:
                    break
        state.finish()
        expected.append(observations)
    output = subprocess.run(["./probe", "control"], input="".join(rows), cwd=unit,
                            check=True, text=True, stdout=subprocess.PIPE, timeout=30)
    for row, values, line in zip(rows, expected, output.stdout.splitlines(), strict=True):
        assert values == [int(token, 16) for token in line.split()], row


def test_wide_branch_decisions(unit):
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    rows = []
    for name, offset, mask in product(("BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU"),
                                      (-0x80000000, -24, 0, 48, 0x7FFFFFF8), (1, 0x2222, 0x8000)):
        word = encode(cpu.modes, name, {"rs1": 1, "rs2": 2, "imm_low": offset & 0xFFFFFF, "imm_high": offset >> 24 & 255})
        rows.extend((word, mask, a, b) for a, b in product(VALUES, repeat=2))
        rows.append((word, mask))
    inputs = "".join(" ".join(f"{v:x}" for v in row) + "\n" for row in rows)
    run = subprocess.run(["./probe", "branch"], cwd=unit, input=inputs, check=True, stdout=subprocess.PIPE,
                         text=True, timeout=30)
    for (word, mask, *values), line in zip(rows, run.stdout.splitlines(), strict=True):
        for j in (1, 2):
            cpu.registers["scalar_register", j] = ((values[j - 1],) * 16 if values else
                tuple((i * 0x82ABC123 + j * 0x3FEFFFD1) & WORD for i in range(16)))
        result = WarpTrace(cpu, mask).issue(word, 0)
        fields = line.split()
        operations, targets = fields[::2], fields[1::2]
        assert set(operations) == {result.instruction.lower()}
        assert len(operations) == len(targets) == mask.bit_count()
        # Compare the Cyclotron leader decision separately from ALUPipe's active-lane OR.
        first = WarpTrace(cpu, mask & -mask).issue(word, 0)
        assert first.redirect == (None if targets[0] == "-" else int(targets[0], 16))
        assert result.redirect == next((int(pc, 16) for pc in targets if pc != "-"), None)
