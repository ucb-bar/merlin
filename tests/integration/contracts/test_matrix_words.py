"""Project decode fields from pinned Chisel declarations and compare canonical assembler forms."""

import itertools
import re
import shutil
import subprocess

import pytest

from tests.integration.contracts.test_native_streams import pinned
from tests.integration.contracts.test_native_tiles import geometry


def records(src):
    src = src / "src/main/scala"
    const = (src / "common/Consts.scala").read_text()
    insns = (src / "insns/Instructions.scala").read_text()
    opm = const.split("object OPMFunct6 extends ChiselEnum {")[1].split("val illegal")[
        0
    ]
    enums = [
        x.strip() for g in re.findall(r"val (.*?) = Value", opm) for x in g.split(",")
    ]
    fields = {
        k: int(v, 2)
        for k, v in re.findall(r'def (opcVectorE?|OP[A-Z]{3}) = "b([01]+)"', const)
    }
    unit_list = (
        (src / "common/Parameters.scala")
        .read_text()
        .split("def opuInsns = Seq(")[1]
        .split(")")[0]
    )
    table = {}
    for group in unit_list.split(","):
        name, *form = group.strip().removeprefix("saturn.insns.").split(".")
        props = insns.split(f"object {name} ")[1].split("}")[0]
        f6 = re.search(r"F6\(OPMFunct6\.(\w+)\)", props)
        funct6 = (
            enums.index(f6[1])
            if f6
            else int(re.search(r'F6\(BitPat\("b([01]{6})"\)\)', props)[1], 2)
        )
        funct3 = (
            fields["OPM" + form[0]]
            if form
            else fields[re.search(r"F3\(VectorConsts\.(\w+)\)", props)[1]]
        )
        opcode = fields["opcVectorE" if "OPVE.Y" in props else "opcVector"]
        match, mask = funct6 << 26 | funct3 << 12 | opcode, 0xFC00707F
        for reg, offset in [("RS2", 20), ("RS1", 15)]:
            fixed = re.search(reg + r"\(\s*(\d+)\.U", props)
            if fixed:
                match |= int(fixed[1]) << offset
                mask |= 31 << offset
        table[name] = match, mask
    return table


def word(f7, rs2, rs1, f3, rd, op):
    return f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op


def check(unit, entries):
    root = pinned(f"MERLIN_TEST_{unit.upper()}_DECODER", unit, "saturn-vectors")
    table = records(root)
    llvm = shutil.which("llvm-mc")
    if not llvm:
        pytest.skip("requires llvm-mc")
    encoding = geometry(unit).unit.encoding
    forms = {
        "OPMACC": encoding.update,
        "OPMVIN": encoding.write_row,
        "OPMVINBCAST": encoding.broadcast,
        "OPMVOUT": encoding.read_row,
    }
    if unit == "iris":
        spike = (
            pinned("MERLIN_TEST_MATRIX_SPIKE", unit, "riscv-isa-sim")
            / "riscv/encoding.h"
        ).read_text()
        rocket = (
            pinned("MERLIN_TEST_MATRIX_ROCKET", unit, "rocket-chip")
            / "src/main/scala/rocket/Matrix.scala"
        ).read_text()
        forms = {
            "SF_MSETMTYPE": encoding.setup.precision,
            "SF_VSETTN": encoding.setup.columns,
            "SF_VSETTM": encoding.setup.rows,
            "SF_VSETTK": encoding.setup.depth,
            "SF_VTZERO_T": encoding.zero,
            "SF_MM_INT": encoding.update,
            "SF_VTMV_T_V": encoding.write_row,
            "SF_VTMV_V_T": encoding.read_row,
            "SF_VTDISCARD": encoding.discard,
        }
        for key, bits in re.findall(r'def (SF_\w+) = BitPat\("b([01?_]+)"', rocket):
            bits = bits.replace("_", "")
            table[key] = (
                int(bits.replace("?", "0"), 2),
                int("".join("0" if x == "?" else "1" for x in bits), 2),
            )
    words = []
    asm = []
    for name, line, signature, registers in entries:
        f0, f3, f7 = [
            int(x, 0)
            for x in re.search(
                r"\.insn r ([^,]+), ([^,]+), ([^,]+),",
                (root / "benchmarks/common" / ("vme.h" if unit == "iris" else "bme.h"))
                .read_text()
                .splitlines()[line - 1],
            ).groups()
        ]
        for rd, rs1, rs2 in itertools.product(*registers):
            val = word(f7, rs2, rs1, f3, rd, f0)
            assert [n for n, (m, k) in table.items() if val & k == m] == [name], (
                name,
                hex(val),
            )
            if signature:
                m, k = [
                    int(
                        re.search(
                            r"#define "
                            + prefix
                            + "_"
                            + signature
                            + r" (0x[0-9a-f]+)\b",
                            spike,
                        )[1],
                        16,
                    )
                    for prefix in ("MATCH", "MASK")
                ]
                assert val & k == m, (name, hex(val), hex(m), hex(k))
            form = forms[name]
            assert form.encode(**form.decode(val)) == val
            if name == "SF_MM_INT":
                assert form.decode(val) == {"lhs": rs2, "rhs": rs1, "slot": rd >> 3}
            if name == "OPMACC":
                assert form.decode(val) == {"lhs": rs1, "rhs": rs2, "slot": rd}
            asm.append(f".insn r {f0}, {f3}, {f7}, x{rd}, x{rs1}, x{rs2}")
            words.append(val)
    out = subprocess.run(
        [llvm, "-triple=riscv64", "-mattr=+v", "-show-encoding"],
        input="\n".join(asm) + "\n",
        text=True,
        check=True,
        capture_output=True,
    ).stdout
    actual = [
        int.from_bytes(bytes(int(x, 0) for x in m.split(",")), "little")
        for m in re.findall(r"encoding: \[([0-9xa-f,]+)\]", out)
    ]
    assert actual == words


regs = range(32)
one = [1]
z = [0]
tiles = [0, 8, 16, 24]
row = range(0, 32, 4)
vec = [0, 1, 8, 9, 16, 17, 24, 25]


def test_iris_words():
    check(
        "iris",
        [
            ("SF_MSETMTYPE", 71, "MSETMTYPE", ([1, 31], regs, regs)),
            ("SF_VSETTN", 116, "MSETTN", (regs, regs, z)),
            ("SF_VSETTM", 121, "MSETTM", (regs, regs, [1])),
            ("SF_VSETTK", 126, "MSETTK", (regs, regs, [2])),
            ("SF_VTZERO_T", 159, "VTZERO", (tiles, z, [30])),
            ("SF_MM_INT", 140, "VTMMS_TVV", ([t + 1 for t in tiles], vec, vec)),
            ("SF_VTMV_T_V", 165, "VTMV_T_V", (z, regs, row)),
            ("SF_VTMV_V_T", 163, "VTMV_V_T", (row, regs, [31])),
            ("SF_VTDISCARD", 161, "VTDISCARD", (z, z, [28])),
        ],
    )


def test_bme_family_words():
    check(
        "kodiak",
        [
            ("OPMACC", 58, None, (one, regs, regs)),
            ("OPMVIN", 46, None, (one, regs, row)),
            ("OPMVINBCAST", 54, None, (one, regs, row)),
            ("OPMVOUT", 50, None, (range(0, 16, 4), regs, one)),
        ],
    )
