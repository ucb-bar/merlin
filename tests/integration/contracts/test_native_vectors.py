"""Independent encoding and bare-metal comparisons on a single vector hart.

LLVM assembles the surrounding memory and checking code. All configuration
and arithmetic words under test are emitted by the public design codec.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.verification.vector_registers import VectorRegisters

HEADER = """
.globl _start
.text
.balign 4
_start:
  la t0, trap
  csrw mtvec, t0
  li t0, 0x600
  csrs mstatus, t0
"""
FOOTER = """
  li a0, 1
  j done
.balign 4
trap:
  li a0, 255
done:
  la t0, tohost
  sd a0, (t0)
  j done
.data
.balign 64
.globl tohost
tohost: .dword 0
.globl fromhost
fromhost: .dword 0
.balign 64
out: .zero 256
"""
SCRIPT = """
OUTPUT_ARCH("riscv")
ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : { *(.text*) }
  . = ALIGN(0x1000);
  .data : { *(.data*) }
}
"""

# Mnemonic, output width, group, VL. Each extension uses EEW = SEW / factor.
CASES = (
    ("vadd.vv", 8, 2, 49), ("vsub.vv", 16, 2, 28), ("vmul.vv", 8, 1, 21),
    ("vmin.vv", 8, 1, 30), ("vmax.vv", 16, 1, 15), ("vminu.vv", 32, 1, 4), ("vmaxu.vv", 64, 1, 4),
    ("vsra.vv", 32, 4, 26), ("vsrl.vv", 64, 8, 25), ("vsll.vv", 16, 1, 13),
    ("vxor.vv", 32, 2, 15), ("vand.vv", 16, 2, 30), ("vor.vv", 8, 4, 122),
    ("vsaddu.vv", 8, 1, 31), ("vsadd.vv", 16, 1, 14), ("vssubu.vv", 32, 2, 11), ("vssub.vv", 64, 4, 15),
    ("vsext.vf2", 16, 2, 29), ("vsext.vf4", 32, 4, 29), ("vsext.vf8", 64, 8, 28),
    ("vzext.vf2", 32, 1, 6), ("vzext.vf4", 32, 1, 7), ("vzext.vf8", 64, 1, 4),
    ("vsub.vv", 8, Fraction(1, 8), 3), ("vadd.vv", 8, Fraction(1, 4), 6),
    ("vmul.vv", 8, Fraction(1, 2), 9), ("vsub.vv", 32, Fraction(1, 2), 3),
    ("vsadd.vv", 8, 1, 0),
)


@pytest.fixture
def cpu():
    return VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=256)


def mc():
    assembler = shutil.which("llvm-mc")
    if not assembler:
        pytest.skip("requires llvm-mc with the RISC-V target")
    return [assembler, "-triple=riscv64", "-mattr=+v"]


def packed(cpu, op, masked):
    fields = {"vs2": 8, "vd": 24, "vm": int(not masked)}
    if op.endswith(".vv"):
        fields["vs1"] = 16
    return encode(cpu.modes, op.replace(".", "_").upper(), fields)


def test_llvm_vector_encodings(cpu):
    cases = [
        ("vsetivli t0,13,e8,m1,ta,ma", encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 13, "vtype": 192})),
        ("vsetvli t0,t1,e32,m4,tu,ma", encode(cpu.modes, "VSETVLI", {"rd": 5, "rs1": 6, "vtype": 146})),
        ("vsetvl t0,t1,t2", encode(cpu.modes, "VSETVL", {"rd": 5, "rs1": 6, "rs2": 7})),
    ]
    for op in sorted({c[0] for c in CASES}):
        for masked in (True, False):
            text = f"{op} v24,v8" + (",v16" if op.endswith(".vv") else "") + (",v0.t" if masked else "")
            cases.append((text, packed(cpu, op, masked)))
    proc = subprocess.run([*mc(), "-show-encoding"], input="\n".join(c[0] for c in cases) + "\n",
                          text=True, capture_output=True, check=True)
    encodings = re.findall(r"encoding: \[([^\]]+)\]", proc.stdout)
    assert len(encodings) == len(cases) == 49
    for raw, (text, word) in zip(encodings, cases, strict=True):
        assert bytes(int(b, 16) for b in raw.split(",")) == word.to_bytes(4, "little"), text


def segment(name, data, bits):
    raw = b"".join(x.to_bytes(bits // 8, "little") for x in data)
    return f".balign 64\n{name}: .byte " + ",".join(map(str, raw)) + "\n"


def arithmetic(cpu, cases, *, agnostic=False, corrupt=False, observe_after_fence=True):
    rng = Random(777)
    program, data = HEADER, ""
    for i, (op, sew, group, vl) in enumerate(cases, 1):
        masked = i % 4 != 0
        factor = 1 if op.endswith(".vv") else int(op[-1])
        bits = sew // factor
        source = cpu.mode(bits, Fraction(group) / factor)
        dest = cpu.mode(sew, group)
        n = max(source.capacity, 256 // bits)
        size = max(dest.capacity, 256 // sew)
        x, y = ([rng.getrandbits(bits) for _ in range(n)] for _ in range(2))
        mask = [rng.getrandbits(8) for _ in range(32)]
        mask[0] |= 1
        cpu.vectors.write(0, cpu.mode(8), mask)
        cpu.vectors.write(8, source, x)
        cpu.vectors.write(16, source, y)
        cpu.vectors.write(24, dest, [(1 << sew) - 4] * size)
        cpu.scalars[5] = vl
        cpu.clear_saturation(completed=True)
        raw = cpu.control.encode(sew, group, tails=agnostic, masked=agnostic)
        cfg = encode(cpu.modes, "VSETVLI", {"rd": 5, "rs1": 5, "vtype": raw})
        assert cpu.step(cfg).length == vl
        word = packed(cpu, op, masked)
        result = cpu.step(word)
        expected = [v if v is not None else result.before[j] for j, v in enumerate(result.values)]
        data += segment(f"A{i}", x, bits) + segment(f"B{i}", y, bits) + segment(f"M{i}", mask, 8)
        data += segment(f"E{i}", expected, sew)
        if corrupt and i == 1:
            word = packed(cpu, "vsub.vv", masked)
        # Separate the value check from the immediate status hazard observed on this RTL.
        barrier = "fence" if observe_after_fence else ""
        program += f"""
  li a0, {2 * i + 1}
  vsetvli t0,zero,e{sew},m{max(1, group)},tu,mu
  vmv.v.i v24,-4
  vsetvli t0,zero,e{bits},m{max(1, source.group)},tu,mu
  la t1,A{i}
  vle{bits}.v v8,(t1)
  la t1,B{i}
  vle{bits}.v v16,(t1)
  la t1,M{i}
  vlm.v v0,(t1)
  csrwi vxsat,0
  li t0,{vl}
  .word {cfg:#x}
  li t1,{vl}
  bne t0,t1,done
  .word {word:#x}
  {barrier}
  csrr t0,vxsat
  li t1,{int(cpu.saturated)}
  bne t0,t1,done
  li a0,{2 * i + 129}
  vsetvli t0,zero,e{sew},m{max(1, group)},tu,mu
  la t1,out
  vse{sew}.v v24,(t1)
  la t3,E{i}
"""
        if agnostic:
            load = {8: "lb", 16: "lh", 32: "lw", 64: "ld"}[sew]
            for j in range(size):
                offset = j * sew // 8
                program += f"  {load} t4,{offset}(t1)\n  {load} t5,{offset}(t3)\n"
                if result.activity.agnostic >> j & 1:
                    program += "  li t6,-1\n  beq t4,t6,1f\n"
                program += "  bne t4,t5,done\n1:\n"
        else:
            program += f"""
  li t2,{size * sew // 64}
loop_{i}:
  ld t4,(t1)
  ld t5,(t3)
  bne t4,t5,done
  addi t1,t1,8
  addi t3,t3,8
  addi t2,t2,-1
  bnez t2,loop_{i}
"""
    return program + FOOTER + data


def configuration(cpu):
    # Literal AVL=0, x0/x0 preserve, x0 request maximum, large requests and vill recovery.
    cases = [
        ("VSETIVLI", 0, 0), ("VSETIVLI", 13, 192), ("VSETVLI", None, 9), ("VSETVLI", None, 7),
        ("VSETVLI", 0, 15), ("VSETVLI", 37, 146), ("VSETVLI", 257, 131), ("VSETVLI", -1, 27),
        ("VSETVL", 19, 20), ("VSETVL", 19, 4), ("VSETVL", 19, 9), ("VSETIVLI", 31, 5),
        ("VSETIVLI", 31, 23), ("VSETIVLI", 31, 24), ("VSETVL", 24, 512), ("VSETIVLI", 5, 0),
    ]
    program = HEADER
    for i, (name, avl, raw) in enumerate(cases, 1):
        rd = 0 if i == 3 else 5
        program += f"  li a0,{2 * i + 1}\n"
        if avl is not None:
            cpu.scalars[6] = avl % (1 << 64)
            program += f"  li t1,{avl}\n"
        if i == 3:
            program += "  csrwi vstart,3\n"
            cpu.start = 3
        args = {"rd": rd}
        if name == "VSETIVLI":
            args["avl"] = avl
        else:
            args["rs1"] = 0 if avl is None else 6
        if name == "VSETVL":
            cpu.scalars[7] = raw
            program += f"  li t2,{raw}\n"
            args["rs2"] = 7
        else:
            args["vtype"] = raw
        word = encode(cpu.modes, name, args)
        # These two implementations select the maximum legal VL.
        length = {6: 32, 7: 256}.get(i)
        step = cpu.step(word, length=length)
        program += f"  .word {word:#x}\n  li t5,{step.length}\n"
        if rd:
            program += "  bne t0,t5,done\n"
        program += f"""
  csrr t4,vl
  bne t4,t5,done
  csrr t4,vtype
  li t5,{step.encoded:#x}
  bne t4,t5,done
  csrr t4,vstart
  bnez t4,done
"""
    return program + FOOTER


def execute(tmp_path, code, target, expected=0, *, memory="-m64"):
    name, variable = ("saturn", "MERLIN_TEST_VECTOR_SIM") if target == "rtl" else ("rvv", "MERLIN_TEST_VECTOR_SPIKE")
    if not os.environ.get(variable):
        pytest.skip(f"set {variable} to the simulator")
    exe = Path(os.environ[variable]).resolve()
    if target == "rtl":
        pins = json.loads(Path("examples/designs", name, "provenance/sources.json").read_text())
        assert hashlib.sha256(exe.read_bytes()).hexdigest() == pins["witness_executable"]["sha256"]
    linker = os.environ.get("MERLIN_TEST_LLD") or shutil.which("ld.lld")
    if not linker:
        pytest.skip("requires ld.lld")
    (tmp_path / "program.S").write_text(code)
    (tmp_path / "probe.ld").write_text(SCRIPT)
    subprocess.run([*mc(), "-filetype=obj", "program.S", "-o", "program.o"], cwd=tmp_path, check=True)
    subprocess.run([linker, "-m", "elf64lriscv", "--no-relax", "-T", "probe.ld", "-o", "program.elf", "program.o"],
                   cwd=tmp_path, check=True)
    flags = (["+permissive", "+max-cycles=400000", "+verbose", "+permissive-off"] if target == "rtl"
             else ["--isa=rv64gcv_zvl256b", memory])
    proc = subprocess.run(["bash", "-c", 'ulimit -c 0; ulimit -s 65536; exec "$@"', "run", exe,
                           *flags, tmp_path / "program.elf"], cwd=tmp_path, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360, check=False)
    if target == "rtl":
        assert ("*** PASSED ***" in proc.stdout and proc.returncode == 0 if not expected else
                f"*** FAILED *** (tohost = {expected})" in proc.stdout and proc.returncode != 0), proc.stdout
    else:
        assert proc.returncode == expected, proc.stdout


@pytest.mark.parametrize("target", ["spike", "rtl"])
@pytest.mark.parametrize("panel", ["configuration", "arithmetic", "agnostic", "mutation"])
def test_native_vector_results(cpu, tmp_path, target, panel):
    if panel == "configuration":
        program = configuration(cpu)
    elif panel == "mutation":
        program = arithmetic(cpu, CASES[:1], corrupt=True)
    elif panel == "agnostic":
        program = arithmetic(cpu, CASES[:3], agnostic=True)
    else:
        program = arithmetic(cpu, CASES)
    execute(tmp_path, program, target, expected=65 if panel == "mutation" else 0)


@pytest.mark.parametrize("target", ["spike", "rtl"])
def test_illegal_and_reserved_vector_words(cpu, tmp_path, target):
    """Distinguish observed retirement from legal compiler use of a reserved word."""
    probes = [
        (0x082203D7, ""), (0x08320357, ""), (0x08228357, ""), (0x08220057, ""),
        (0x08220357, "csrwi vstart,1"), (0x08220357, "li t0,4\n  vsetvl t1,t2,t0"),
    ]
    program = HEADER + "  li s0,0\n"
    for i, (word, setup) in enumerate(probes):
        cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 6, "vtype": 1}))
        if i == 4:
            cpu.start = 1
        if i == 5:
            cpu.scalars.update({5: 4, 7: 6})
            cpu.step(encode(cpu.modes, "VSETVL", {"rd": 6, "rs1": 7, "rs2": 5}))
        with pytest.raises(ValueError, match="misaligned|predicate register|restart|illegal vector"):
            cpu.step(word)
        # Record exactly which probes retire. On a trap, check both the cause and fault PC.
        program += f"""
  vsetivli t0,6,e8,m2,tu,mu
  vmv.v.i v2,7
  vmv.v.i v4,8
  vmset.m v0
  la t5,probe{i}
  la t6,resume{i}
  {setup}
probe{i}:
  .word {word:#x}
  ori s0,s0,{1 << i}
resume{i}:
  nop
"""
    program += """
  slli a0,s0,1
  ori a0,a0,1
  j done
.balign 4
trap:
  csrr t4,mepc
  bne t4,t5,unexpected
  csrr t4,mcause
  li t3,2
  bne t4,t3,unexpected
  csrw mepc,t6
  mret
unexpected:
  li a0,255
done:
""" + FOOTER.split("done:\n")[1]
    # The measured core retires the four reserved forms. Both cores trap on vstart and vill.
    execute(tmp_path, program, target, expected=15 if target == "rtl" else 0)

@pytest.mark.parametrize("target", ["spike", "rtl"])
def test_immediate_saturation_observation(cpu, tmp_path, target):
    # Pin a dependent CSR read separately. tohost=1 means the immediate vxsat comparison failed.
    case = (("vsaddu.vv", 8, 1, 31),)
    program = arithmetic(cpu, case, observe_after_fence=False)
    assert cpu.saturated
    with pytest.raises(ValueError, match="pending"):
        cpu.read_saturation(completed=False)
    execute(tmp_path, program, target, expected=1 if target == "rtl" else 0)


@pytest.mark.parametrize("target", ["spike", "rtl"])
def test_reserved_retirement_across_arithmetic_and_memory(tmp_path, target):
    """A decoder accepting the opcode is weaker evidence than reaching the next instruction."""
    probes = [
        ("e8,m2", 0x00410057), ("e8,m2", 0x024104D7), ("e8,m2", 0x02418457), ("e8,m2", 0x02510457),
        ("e32,m4", 0x4A92A457), ("e16,m4", 0x4BE2A457),
        ("e8,m2", 0x02037407), ("e8,m1", 0x00030007), ("e8,m1", 0x22030F87), ("e8,m2", 0x02037427),
    ]
    program = HEADER + "  li s0,0\n"
    for i, (config, word) in enumerate(probes):
        program += f"""
  vsetivli t0,1,{config},tu,mu
  la t1,buf
  la t5,subject{i}
  la t6,resume{i}
subject{i}:
  .word {word:#x}
  addi s0,s0,1
resume{i}:
  nop
"""
    retired = len(probes) if target == "rtl" else 0
    program += f"""
  li a0,3
  li t0,{retired}
  bne t0,s0,done
  li a0,1
  j done
.balign 4
trap:
  csrr t4,mepc
  bne t4,t5,unexpected
  csrr t4,mcause
  li t3,2
  bne t4,t3,unexpected
  csrw mepc,t6
  mret
unexpected:
  li a0,255
done:
""" + FOOTER.split("done:\n")[1] + "\n.balign 64\nbuf: .zero 512\n"
    execute(tmp_path, program, target)


def test_vector_extensions_match_assembler(cpu):
    lines, words = [], []
    for op in ("sum", "and", "or", "xor", "minu", "min", "maxu", "max", "fadd", "fsub", "fmul"):
        name = f"v{op}.vv" if op.startswith("f") else f"vred{op}.vs"
        lines.append(f"{name} v8,v4,v2,v0.t")
        words.append(encode(cpu.modes, name.replace(".", "_").upper(), {"vd": 8, "vs2": 4, "vs1": 2, "vm": 0}))
    for width in (8, 16, 32, 64):
        for op, port in (("vloxei", "vd"), ("vsoxei", "vs3")):
            lines.append(f"{op}{width}.v v8,(t1),v4")
            words.append(encode(cpu.modes, f"{op.upper()}{width}", {port: 8, "rs1": 6, "vs2": 4, "nf": 0, "vm": 1}))
    proc = subprocess.run([*mc(), "-show-encoding"], input="\n".join(lines)+"\n",
                          text=True, capture_output=True, check=True)
    encodings = re.findall(r"encoding: \[([^\]]+)\]", proc.stdout)
    assert [int.from_bytes(bytes(int(b, 16) for b in raw.split(",")), "little") for raw in encodings] == words


@pytest.mark.parametrize("target", ["spike", "rtl"])
def test_vector_result_and_memory_order(cpu, tmp_path, target):
    """The two different offset widths agree on byte addresses. Last writer wins."""
    def instruction(name, **args):
        return f".word {encode(cpu.modes, name, {**args, 'vm': 1}):#x}"

    program = HEADER + f"""
  li a0,3
  vsetivli t0,4,e32,m1,tu,mu
  la t1,offsets
  vle32.v v2,(t1)
  la t1,indices
  vle32.v v4,(t1)
  la t1,values
  vsetivli t0,4,e16,m1,tu,mu
  {instruction("VLOXEI32", vd=8, rs1=6, vs2=2, nf=0)}
  vmv.v.i v1,5
  {instruction("VREDSUM_VS", vd=3, vs2=8, vs1=1)}
  vmv.x.s t2,v3
  li t3,114
  bne t2,t3,done
  li a0,5
  la t1,out
  {instruction("VSOXEI32", vs3=8, rs1=6, vs2=4, nf=0)}
  fence
  lh t2,2(t1)
  li t3,37
  bne t2,t3,done
""" + FOOTER + """
.balign 32
offsets: .word 6,4,2,6
indices: .word 0,2,4,2
values: .half 3,12,23,37
"""
    execute(tmp_path, program, target)


def test_dynamic_vector_rounding(cpu, tmp_path):
    program = HEADER + """
  li t1,0x6000
  csrs mstatus,t1
  vsetivli t0,1,e32,m1,tu,mu
  li t0,0x3f800000
  vmv.v.x v2,t0
  li t0,0x33800000
  vmv.v.x v3,t0
"""
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 1, "vtype": 16}))
    cpu.vectors.write(2, cpu.mode(32), [0x3F800000] * 8)
    cpu.vectors.write(3, cpu.mode(32), [0x33800000] * 8)
    for name in ("VFADD_VV", "VFSUB_VV", "VFMUL_VV"):
        word = encode(cpu.modes, name, {"vd": 1, "vs2": 2, "vs1": 3, "vm": 1})
        for rounding in range(5):
            cpu.rounding = rounding
            expected = cpu.step(word).values[0]
            program += f"""
  li a0,{3+2*rounding}
  csrwi frm,{rounding}
  .word {word:#x}
  vmv.x.s t1,v1
  li t2,{expected}
  bne t1,t2,done
"""
    execute(tmp_path, program + FOOTER, "spike")


@pytest.mark.parametrize("bits", [32, 64])
def test_accrued_floating_exceptions(cpu, tmp_path, bits):
    """Compare both the result and fflags with the architectural simulator."""
    program = HEADER + f"""
  li t1,0x6000
  csrs mstatus,t1
  vsetivli t0,1,e{bits},m1,tu,mu
"""
    vtype = cpu.control.encode(bits, 1, tails=False, masked=False)
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 1, "vtype": vtype}))
    frac = 23 if bits == 32 else 52
    sign = 1 << (bits - 1)
    infinity = sign - (1 << frac)
    one = infinity // 2 & -(1 << frac)
    minimum = 1 << frac
    probes = [
        ("VFADD_VV", infinity, infinity | sign),
        ("VFADD_VV", infinity + 1, one),
        ("VFADD_VV", infinity + (1 << (frac - 1)), one),
        ("VFSUB_VV", infinity, infinity),
        ("VFSUB_VV", one, one),
        ("VFMUL_VV", 0, infinity),
        ("VFMUL_VV", infinity - 1, one + minimum),
        ("VFMUL_VV", 1, one - minimum),
        ("VFMUL_VV", minimum, one - 1),
        ("VFMUL_VV", minimum, one - 2),
        ("VFADD_VV", infinity - 1, 1),
        ("VFADD_VV", infinity - 1, infinity - 1),
    ]
    for i, (name, a, b) in enumerate(probes):
        word = encode(cpu.modes, name, {"vd": 1, "vs2": 2, "vs1": 3, "vm": 1})
        for reg, value in [(2, a), (3, b)]:
            cpu.vectors.write(reg, cpu.mode(bits), [value] * (256 // bits))
            program += f"  li t0,{value:#x}\n  vmv.v.x v{reg},t0\n"
        for rounding in range(5):
            cpu.rounding = rounding
            result = cpu.step(word)
            value = result.values[0]
            expected = value - 2 * sign if value & sign else value
            program += f"""
  li a0,{3 + i * 10 + 2 * rounding}
  csrwi frm,{rounding}
  csrwi fflags,0
  .word {word:#x}
  vmv.x.s t1,v1
  li t2,{expected}
  bne t1,t2,done
  csrr t1,fflags
  li t2,{result.exceptions}
  bne t1,t2,done
"""
    assert cpu.exceptions == 0b10111
    execute(tmp_path, program + FOOTER, "spike")
