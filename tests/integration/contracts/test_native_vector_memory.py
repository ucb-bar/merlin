"""Replay encoded loads and stores, with separate initial and reference data for each direction."""

import re
import subprocess
from random import Random

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, encode
from merlin.verification.vector_memory import MemoryWindow
from merlin.verification.vector_registers import VectorRegisters
from tests.integration.contracts.test_native_vectors import (
    FOOTER,
    HEADER,
    execute,
    mc,
    segment,
)

# SEW, group, EEW, field count, VL, mask, base register, restart index.
TRANSFERS = (
    (8, 1, 8, 1, 19, False, 8, 0), (8, 2, 8, 1, 39, True, 8, 0),
    (8, 1, 32, 1, 26, True, 28, 0), (64, 1, 8, 1, 3, False, 31, 0),
    (16, 1, 16, 2, 13, False, 8, 0), (8, 1, 16, 2, 25, True, 28, 0),
    (32, 1, 16, 3, 7, True, 29, 0), (32, 2, 32, 4, 13, False, 24, 0),
    (16, 1, 8, 8, 15, True, 24, 0), (32, 1, 64, 2, 7, True, 8, 0),
    (16, 2, 16, 2, 19, True, 8, 5), (16, 1, 16, 2, 0, True, 8, 0),
)


@pytest.fixture
def cpu():
    return VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=256)


def transfer(cpu, store, bits, count, masked, base):
    fields = {"vs3" if store else "vd": base, "rs1": 6, "nf": count - 1, "vm": int(not masked)}
    return encode(cpu.modes, f"VSE{bits}" if store else f"VLE{bits}", fields)


def test_all_segment_encodings(cpu):
    assembly, expected = [], []
    for width in (8, 16, 32, 64):
        for count in range(1, 9):
            for store, prefix in ((False, "vl"), (True, "vs")):
                kind = "" if count == 1 else f"seg{count}"
                for masked in (False, True):
                    mask = ",v0.t" if masked else ""
                    assembly.append(f"{prefix}{kind}e{width}.v v8,(t1){mask}")
                    expected.append(transfer(cpu, store, width, count, masked, 8))
                    assembly.append(f"{prefix}s{kind}e{width}.v v8,(t1),t2{mask}")
                    fields = {"vs3" if store else "vd": 8, "rs1": 6, "rs2": 7, "nf": count - 1, "vm": int(not masked)}
                    expected.append(encode(cpu.modes, f"{prefix.upper()}SE{width}", fields))
    proc = subprocess.run([*mc(), "-show-encoding"], input="\n".join(assembly) + "\n",
                          text=True, capture_output=True, check=True)
    encodings = re.findall(r"encoding: \[([^\]]+)\]", proc.stdout)
    assert len(encodings) == len(expected) == 256
    for raw, word in zip(encodings, expected, strict=True):
        assert int.from_bytes(bytes(int(b, 16) for b in raw.split(",")), "little") == word


def compare(label, reference, size, code):
    return f"""
  li a0,{2 * code + 1}
  la t1,{label}
  la t2,{reference}
  li t3,{size // 8}
1:
  ld t4,(t1)
  ld t5,(t2)
  bne t4,t5,done
  addi t1,t1,8
  addi t2,t2,8
  addi t3,t3,-1
  bnez t3,1b
"""


def memory_program(cpu, case, corrupt):
    sew, group, bits, count, length, masked, base, start = case
    rng = Random(771)
    size = 32 * count * max(1, group * bits // sew)
    before, values, incoming = (rng.randbytes(size) for _ in range(3))
    initial = rng.randbytes(size + 32)
    mask = bytes([0xAB, 0x76, 0x93, 0xD2] * 8)
    byte = cpu.mode(8)
    cpu.vectors.write(0, byte, mask)
    cfg = encode(cpu.modes, "VSETVLI", {"rd": 7, "rs1": 5, "vtype": cpu.control.encode(sew, group)})
    cpu.scalars[5] = length
    load_word, store_word = (transfer(cpu, store, bits, count, masked, base) for store in (False, True))
    output = MemoryWindow(0, bytearray(initial))
    for word, src, window in ((load_word, before, MemoryWindow(0, bytearray(incoming))), (store_word, values, output)):
        for i in range(size // 32):
            cpu.vectors.write(base + i, byte, src[i * 32:i * 32 + 32])
        cpu.step(cfg)
        cpu.start = start
        cpu.scalars[6] = 0 if word == load_word else 16
        row = cpu.step(word, memory=window)
        assert row.fault is None and cpu.start == 0
        if word == load_word:
            loaded = bytearray(x for i in range(size // 32) for x in cpu.vectors.read(base + i, byte))

    if corrupt == "load":
        loaded[0] ^= 1
    if corrupt == "store":
        output.data[16] ^= 1

    def copy(label, mnemonic):
        return f"  la t1,{label}\n" + "".join(
            f"  {mnemonic} v{base + i},(t1)\n  addi t1,t1,32\n" for i in range(size // 32)
        )

    configure = f"""
  li a0,5
  li t0,{length}
  .word {cfg:#x}
  bne t2,t0,done
  csrwi vstart,{start}
"""
    init = "  vsetvli t0,zero,e8,m1,tu,mu\n"
    code = HEADER + init + "  la t1,mask\n  vle8.v v0,(t1)\n"
    code += copy("before", "vle8.v") + configure
    code += f"  la t1,incoming\n  .word {load_word:#x}\n  csrr t2,vstart\n  bnez t2,done\n"
    code += init + copy("loaded", "vse8.v") + "  fence\n" + compare("loaded", "reference", size, 20)
    code += copy("values", "vle8.v") + configure
    code += f"  la t1,dest\n  addi t1,t1,16\n  .word {store_word:#x}\n  fence\n  csrr t2,vstart\n  bnez t2,done\n"
    code += compare("dest", "written", size + 32, 21) + FOOTER
    for label, data in (("mask", mask), ("before", before), ("values", values), ("incoming", incoming),
                        ("dest", initial), ("loaded", bytes(size)), ("reference", loaded), ("written", output.data)):
        code += segment(label, data, 8)
    return code


@pytest.mark.parametrize("target", ["spike", "rtl"])
@pytest.mark.parametrize("case", TRANSFERS)
def test_unit_stride(cpu, tmp_path, target, case):
    execute(tmp_path, memory_program(cpu, case, None), target)


@pytest.mark.parametrize("target", ["spike", "rtl"])
@pytest.mark.parametrize("direction, expected", [("load", 20), ("store", 21)])
def test_memory_mutation(cpu, tmp_path, target, direction, expected):
    execute(tmp_path, memory_program(cpu, TRANSFERS[5], direction), target, expected)


@pytest.mark.parametrize("target", ["spike", "rtl"])
def test_fault_only_first_exclusion(cpu, tmp_path, target):
    # A distinct memory operation. The pinned core leaves vstart at the shortened VL.
    with pytest.raises(ValueError, match="no instruction"):
        decode(cpu.modes, 0x03036407)  # vle32ff.v v8,(t1)
    program = HEADER + """
  vsetivli t0,4,e32,m1,tu,mu
  li t1,0x107ffffff8
  li t3,13
  sw t3,0(t1)
  sw t3,4(t1)
  fence
  vle32ff.v v8,(t1)
  csrr t0,vl
  csrr t1,vstart
  slli t1,t1,3
  or t1,t1,t0
  slli a0,t1,1
  ori a0,a0,1
  j done
""" + FOOTER
    execute(tmp_path, program, target, expected=18 if target == "rtl" else 2,
            memory="-m0x80000000:0x4000000,0x107ffff000:0x1000")
