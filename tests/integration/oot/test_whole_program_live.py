"""The whole-program check with real tools: its RISC-V rules against Spike, and the compilers that it accepts or not."""

import json
import os
import random
import re
import struct
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.host import HostMachine
from merlin.oot import cli
from merlin.oot.grading import command_checks
from merlin.oot.grading import run as execution
from merlin.oot.repository import hooks, scaffold
from merlin.runtime.abi import signature
from merlin.tools.cca.riscv import decode
from merlin.verification import binary, reference, rows, whole_program
from merlin.verification.terms import Graph, Term
from tests.integration.oot.test_pass_checks_live import DESIGN, FENCES, SHORTER, _ready

pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")

WHOLE = ("add sub and or xor slt sltu mul mulh mulhu mulhsu addw subw mulw sh1add sh2add sh3add add.uw sh1add.uw sh2add.uw sh3add.uw "
         "andn orn xnor min max minu maxu").split()
KNOWN = "sll srl sra sllw srlw sraw div divu rem remu divw divuw remw remuw bset bclr binv bext".split()  # only for numbers that do not depend on the inputs
SHIFTS = "slli srli srai slliw srliw sraiw slli.uw bseti bclri binvi bexti".split()
PLAIN = "sext.b sext.h zext.h".split()
FLOATS = "fadd.s fsub.s fmul.s fdiv.s fmin.s fmax.s fsgnj.s fsgnjn.s fsgnjx.s".split()
TESTS = "feq.s flt.s fle.s".split()
TO = [f"fcvt.{kind}.s %0, %1, {how}" for kind in ("w", "wu", "l", "lu") for how in ("rne", "rtz", "rdn", "rup")] + ["fmv.x.w %0, %1"]
FROM = [f"fcvt.s.{kind} %0, %1" for kind in ("w", "wu", "l", "lu")] + ["fmv.w.x %0, %1"]
BRANCHES = """long pick(long a, long b) { if (a < b) return a * 3; if ((unsigned long)a >= (unsigned long)b + 7) return b - 1; return a == b ? 5 : a; }
long clip(long a, long b) { int v = (int)a; if (v > 127) v = 127; if (v < -128) v = -128; signed char s = v; *(volatile short *)&b = s; return b; }
"""
ROWS = 24


def program(known):
    lines, longs, floats = [], 0, 0
    def whole(text, inputs):  # noqa: E306
        nonlocal longs
        lines.append(f'asm volatile("{text}" : "=r"(r) : {inputs}); out[n * LONGS + {longs}] = r;')
        longs += 1
    def number(text, inputs):  # noqa: E306
        nonlocal floats
        lines.append(f'asm volatile("{text}" : "=f"(q) : {inputs}); fout[n * FLOATS + {floats}] = q;')
        floats += 1
    for name in WHOLE + KNOWN * known:
        whole(f"{name} %0, %1, %2", '"r"(a[n]), "r"(b[n])')
    for name in SHIFTS:
        whole(f"{name} %0, %1, 7", '"r"(a[n])')
    for name in PLAIN:
        whole(f"{name} %0, %1", '"r"(a[n])')
    for name in TESTS:
        whole(f"{name} %0, %1, %2", '"f"(x[n]), "f"(y[n])')
    for text in TO:
        whole(text, '"f"(x[n])')
    for name in FLOATS:
        number(f"{name} %0, %1, %2", '"f"(x[n]), "f"(y[n])')
    number("fsqrt.s %0, %1", '"f"(x[n])')
    for text in FROM:
        number(text, '"r"(a[n])')
    for name in ("pick", "clip"):
        lines.append(f"out[n * LONGS + {longs}] = {name}(a[n], b[n]);")
        longs += 1
    body = "\n    ".join(lines)
    return (f"enum {{ LONGS = {longs}, FLOATS = {floats} }};\n{BRANCHES}"
            f"void forward(long *a, long *b, float *x, float *y, long *out, float *fout) {{\n  for (int n = 0; n < {ROWS}; n++) {{\n    long r; float q;\n    {body}\n  }}\n}}\n"), longs, floats


def numbers(seed):
    source = random.Random(seed)
    longs = [0, 1, -1, 2**31 - 1, -2**31, 2**63 - 1, -2**63, 2**32, 127, -129]
    singles = [0, 1 << 31, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 1, 0x3F000000, 0xBFC00000, 0x4F000000, 0xCF000000, 0x5F000000, 0x40200000]
    long = lambda: source.choice((source.choice(longs), source.getrandbits(64) - 2**63, source.randint(-300, 300)))  # noqa: E731
    single = lambda: source.choice((source.choice(singles), source.getrandbits(32), struct.unpack("I", struct.pack("f", source.gauss(0, 200)))[0]))  # noqa: E731
    pairs = [(7, 0, 0, 1 << 31), (-2**63, -1, 1 << 31, 0)]  # division by zero, the quotient that does not fit, both zeros
    return [list(column) for column in zip(*pairs, *((long(), long(), single(), single()) for _ in range(ROWS - len(pairs))))]


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_every_instruction_means_what_spike_does(tmp_path, seed, known):
    text, longs, floats = program(known)
    inputs = numbers(seed)
    arrays = "".join(f"{kind} {name}[] = {{{', '.join(f'{v & (1 << 64) - 1}ull' for v in values)}}};\n"
                     for (kind, name), values in zip((("unsigned long", "a"), ("unsigned long", "b"), ("unsigned", "x"), ("unsigned", "y")), inputs))
    harness = f"""#include <stdio.h>
void forward(void *, void *, void *, void *, void *, void *);
{arrays}unsigned long out[{ROWS * longs}]; unsigned fout[{ROWS * floats}];
int main(void) {{
  forward(a, b, x, y, out, fout);
  for (int i = 0; i < {ROWS * longs}; i++) printf("%lx\\n", out[i]);
  for (int i = 0; i < {ROWS * floats}; i++) printf("%x\\n", fout[i]);
  return 0;
}}
"""
    (tmp_path / "f.c").write_text(text.replace("{\n", '{\n  asm(".option arch, +zba, +zbb, +zbs");\n', 1))
    (tmp_path / "main.c").write_text(harness)
    tools, elf = execution.Tools.find(), tmp_path / "f.elf"
    assert not tools.link([tmp_path / "main.c", tmp_path / "f.c"], elf)
    printed = subprocess.run([str(tools.bin / "spike"), "--isa=rv64gc_zba_zbb_zbs", str(elf)], capture_output=True, text=True, timeout=60).stdout
    want = [int(line, 16) for line in printed.split() if re.fullmatch("[0-9a-f]+", line)]
    assert len(want) == ROWS * (longs + floats)

    graph, sizes = Graph(), (8, 8, 4, 4)
    signed = lambda v, size: (v + (1 << 8 * size - 1)) % (1 << 8 * size) - (1 << 8 * size - 1)  # noqa: E731
    given = lambda n, i: signed(inputs[n][i], sizes[n]) if known else graph.input(8 * sizes[n], (n, i))  # noqa: E731
    (host,) = binary.runs(binary.Elf(elf.read_bytes()), load_design(DESIGN), [
        *((name, size, ROWS, lambda i, n=n: given(n, i)) for n, (name, size) in enumerate(zip("abxy", sizes))),
        ("out", 8, ROWS * longs, None), ("fout", 4, ROWS * floats, None)], graph)
    terms = [host.result(4, i, 8) for i in range(ROWS * longs)] + [host.result(5, i, 4) for i in range(ROWS * floats)]
    assert known or any(isinstance(t, Term) for t in terms)
    found = graph.numbers(lambda bits, name: inputs[name[0]][name[1]], terms)
    names = [line for line in text.splitlines() if "out[n * " in line]
    order = [l for l in names if " out[n" in l or l.strip().startswith("out[n")] + [l for l in names if "fout[n" in l]
    wrong = {}
    for i, (got, wanted) in enumerate(zip(found, want)):
        size, row, column = (64, *divmod(i, longs)) if i < ROWS * longs else (32, *divmod(i - ROWS * longs, floats))
        if (got - wanted) % (1 << size):
            wrong.setdefault(order[column if size == 64 else longs + column].strip()[:60], (hex(got % (1 << size)), hex(wanted), [hex(v[row] % (1 << 64)) for v in inputs]))
    assert not wrong


def test_no_instruction_is_taken_for_another_one(tmp_path):
    draw, words, machine = random.Random(0), [], HostMachine(extensions="imafdc_zba_zbb_zbs")
    for _ in range(40000):
        word = draw.getrandbits(25) << 7 | draw.choice([0x03, 0x07, 0x13, 0x1B, 0x23, 0x27, 0x33, 0x3B, 0x63])
        words.append(word if draw.random() < 0.4 else word & 0x1FFFFFF | draw.choice([0, 1, 4, 5, 0x10, 0x14, 0x20, 0x24, 0x30, 0x34]) << 25)
    (tmp_path / "words.s").write_text("\n".join(f".insn 4, {word:#x}" for word in words) + "\n")
    tools = execution.Tools.find()
    subprocess.run([tools.cc, "-march=rv64gc_zba_zbb_zbs", "-mabi=lp64d", "-c", tmp_path / "words.s", "-o", tmp_path / "words.o"], check=True)
    text = subprocess.run([tools.bin / "riscv64-unknown-elf-objdump", "-d", "-Mno-aliases", tmp_path / "words.o"],
                          capture_output=True, text=True).stdout
    names = [line.split("\t")[2] for line in text.splitlines() if re.match(r" *[0-9a-f]+:\t", line)]
    assert len(names) == len(words)
    found = [decode(word, machine) for word in words]
    assert not [(hex(w), i.name, name) for w, i, name in zip(words, found, names) if i and i.name != name]
    assert sum(1 for i in found if i) > 10000


COPY = """func.func @forward(%a: tensor<4xi32>) -> tensor<4xi32> {
  func.return %a : tensor<4xi32>
}"""


def judged(folder, text, source=COPY, suffix="c", main="int main(void) { return 0; }", link_inputs=None):
    """The verdict on a function in C or assembly."""
    tools = execution.Tools.find()
    (folder / f"f.{suffix}").write_text(text)
    (folder / "main.c").write_text(main + "\n")
    subprocess.run([str(tools.cc), *tools.cflags, "-c", folder / f"f.{suffix}", "-o", folder / "f.o"], check=True)
    assert not tools.link([folder / "main.c", folder / "f.o"], folder / "f.elf", map_file=folder / "f.map", link_inputs=link_inputs)
    own = binary.own_data((folder / "f.map").read_text(), folder / "f.o")
    return whole_program.verify(source, (folder / "f.elf").read_bytes(), load_design(DESIGN), own)


def test_the_c_allocator_is_not_private_scratch(tmp_path):
    from merlin.runtime.host_phase import HostProfile
    from merlin.runtime.toolchain import host_link_inputs

    text = """
    #include <stdlib.h>
    void forward(int *a, int *b) {
        volatile int *t = malloc(4 * sizeof(int));
        for (int i = 0; i < 4; i++) t[i] = a[i];
        for (int i = 0; i < 4; i++) b[i] = t[i];
        free((void *)t);
    }
    """
    result = judged(tmp_path, text, link_inputs=host_link_inputs(HostProfile()))
    assert result.status == "undecided" and "external runtime calls" in result.detail, result


@pytest.mark.parametrize("body, status, reason", [
    ("for (int i = 0; i < 4; i++) b[i] = a[i];", "proved", ""),
    ("if (b <= a) for (int i = 0; i < 4; i++) b[i] = a[i]; else for (int i = 3; i >= 0; i--) b[i] = a[i];", "proved", ""),
    ("unsigned long far = b >= a ? (char *)b - (char *)a : (char *)a - (char *)b; if (far >= 16) for (int i = 0; i < 4; i++) b[i] = a[i];", "proved", ""),
    ("int t[4] __attribute__((aligned(64))); for (int i = 0; i < 4; i++) *(volatile int *)&t[i] = a[i]; for (int i = 0; i < 4; i++) b[i] = t[i];", "proved", ""),
    ("static int t[4]; for (int i = 0; i < 4; i++) *(volatile int *)&t[i] = a[i]; for (int i = 0; i < 4; i++) b[i] = t[i];", "proved", ""),
    ("static int calls; for (int i = 0; i < 4; i++) b[i] = a[i] + calls; calls++;", "undecided", "this call has not written"),
    ("volatile int t; for (int i = 0; i < 4; i++) b[i] = a[i] + ((long)&t >> 20 == 0x20000);", "undecided", "where the caller puts things"),
    ("for (int i = 0; i < 4; i++) b[i] = a[i] + ((unsigned long)b << 1 > 1ul << 40);", "undecided", "where the caller"),
    ("long n = 32 - (long)a; __asm__(\"\" : \"+r\"(n)); for (int *e = (int *)(48 - n); a != e; a++) *b++ = *a;", "proved", ""),
    ("for (int i = 0; i < a[0]; i++) b[i & 3] = i;", "undecided", "a loop runs"),
    ("int i = 0; b[2] = a[2]; b[3] = a[3]; if (a[0] & 1) goto odd; even: b[i] = a[i]; if (i) return; if (!(a[++i] & 1)) goto even;"
     " odd: b[i] = a[i] * 3 - a[i] * 2; if (i++) return; if (!(a[i] & 1)) goto even; goto odd;", "proved", ""),  # a round starts inside a branch
    ("__attribute__((noinline)) int same(int x) { if (x < 0) return -(int)(0u - x); __asm__(\"\"); return x; }"
     " for (int i = 0; i < 4; i++) b[i] = same(a[i]);", "proved", ""),
    ("for (int i = 0; i < 5; i++) b[i] = a[i & 3];", "wrong", "outside of what the caller gave it"),
    ("for (int i = 0; i < 4; i++) b[i] = a[i]; a[0] = 0;", "wrong", "of an input"),
    ('for (int i = 0; i < 4; i++) b[i] = a[i]; asm volatile("li s1, 7");', "wrong", "does not restore a register"),
    ("for (int i = 0; i < 4; i++) b[i] = a[i]; *(volatile short *)((char *)b + 1);", "undecided", "not a multiple of 2"),
    ("*(volatile int *)forward = 0; for (int i = 0; i < 4; i++) b[i] = a[i];", "undecided", "not the function's own"),
    ('asm volatile("csrwi frm, 1"); for (int i = 0; i < 4; i++) b[i] = a[i];', "undecided", "control register"),
    ("for (int i = 0; i < 4; i++) b[i] = a[i] == 77 ? 78 : a[i];", "wrong", "0x4e"),
    ("for (int i = 0; i < 4; i++) b[i] = a[0];", "wrong", "out[1]"),  # the first element is right
    ("for (int i = 0; i < 4; i++) b[i] = a[i]; int x = a[0]; asm(\"\" : \"+r\"(x)); if (a[0] > 5 && x < 3) b[7] = 0;", "undecided", "perhaps no input takes"),
    # found by an independent attack on this check
    ("for (int i = 0; i < 4; i++) if (a[i] != 1) b[i] = a[i];", "undecided", "this call has not written"),  # written on one side of a branch only
    ('long x; asm("add %0, %1, %2\\n sltu %0, %1, %0" : "=&r"(x) : "r"(a), "r"(1ul << 63)); for (int i = 0; i < 4; i++) b[i] = x ? 77 : a[i];', "wrong", "0x4d"),
    ('long x; asm("sll %0, %1, %2" : "=r"(x) : "r"(a), "r"(64)); for (int i = 0; i < 4; i++) b[i] = x ? 77 : a[i];', "wrong", "0x4d"),  # a shift by 0
    ('long x; asm("andi %0, ra, 15" : "=r"(x)); for (int i = 0; i < 4; i++) b[i] = a[i] + x;', "undecided", "where the caller"),
    ('long x; asm("sub %0, %1, %2\\n addi %0, %0, -56\\n sltiu %0, %0, 9" : "=r"(x) : "r"(b), "r"(a)); for (int i = 0; i < 4; i++) b[i] = a[i] + x;', "undecided", "where the caller"),
    ('long x; asm("sub %0, sp, %2\\n sltu %0, %0, %1" : "=&r"(x) : "r"(a), "r"(1 << 19)); for (int i = 0; i < 4; i++) b[i] = a[i] + (x && (long)a < (long)&x);', "undecided", "where the caller"),
    ("static int s; int bad = 0; if (a < b) s = 1; else bad = s; for (int i = 0; i < 4; i++) b[i] = bad ? 77 : a[i];", "undecided", "this call has not written"),
    ("extern int others[]; for (int i = 0; i < 4; i++) b[i] = a[i]; others[0] = 77;", "undecided", "not the function's own"),
    ("extern int others[]; for (int i = 0; i < 4; i++) b[i] = a[i] + others[0];", "undecided", "not the function's own"),
    ('asm volatile("fsd fs0, -8(sp)"); for (int i = 0; i < 4; i++) b[i] = a[i];', "undecided", "below its stack pointer"),
    ('for (int i = 0; i < 4; i++) b[i] = a[i]; asm volatile("li tp, 0");', "wrong", "does not restore a register"),
    ('int x = a[0]; asm volatile("addi sp, sp, -16\\n sw %0, 0(sp)\\n addi sp, sp, 16\\n addi sp, sp, -16\\n lw %0, 0(sp)\\n addi sp, sp, 16" : "+r"(x));'
     " b[0] = x; for (int i = 1; i < 4; i++) b[i] = a[i];", "undecided", "this call has not written"),  # an interrupt may use what is below the stack pointer
    ('static long t[8]; asm volatile("mv t0, sp\\n mv sp, %0\\n mv sp, t0" :: "r"(t) : "t0"); for (int i = 0; i < 4; i++) b[i] = a[i];', "undecided", "does not point into the stack"),
    ('for (int i = 0; i < 4; i++) b[i] = a[i]; asm volatile("csrr t0, 0x5c0" ::: "t0");', "undecided", "control register"),
])
def test_a_function_relies_only_on_what_its_caller_promises(tmp_path, body, status, reason):
    found = judged(tmp_path, f"void forward(int *a, int *b);\nvoid forward(int *a, int *b) {{ {body} }}\n", main="int others[4]; int main(void) { return 0; }")
    assert found.status == status and reason in found.detail, found


COMMANDS = """typedef unsigned long u64;
#define CMD(F, funct, a, b) __asm__ volatile(".insn r 0x7b, " #F ", " #funct ", x0, %0, %1" :: "r"((u64)(a)), "r"((u64)(b)) : "memory")
#define ROWS(at, rows) ((u64)(at) | 16ul << 32 | (u64)(rows) << 48)
#define STRIDES(load) CMD(3, 0, 1ul | 1ul << 8 | 16ul << 16 | 0x3f800000ul << 32, load); CMD(3, 0, 2ul, 16ul | 0x3f800000ul << 32)
#define LOAD(host, at, rows) CMD(3, 2, host, ROWS(at, rows))
#define STORE(host, at, rows) CMD(3, 3, host, ROWS(at, rows))
#define FENCE __asm__ volatile("fence" ::: "memory")
void forward(signed char *a, signed char *b) { static signed char t[64] __attribute__((aligned(64))); (void)t; STRIDES(16); """


@pytest.mark.parametrize("body, status, reason", [
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE;", "proved", ""),
    ("LOAD(a, 0, 4); STORE(t, 0, 4); FENCE; LOAD(t, 64, 4); STORE(b, 64, 4); FENCE;", "proved", ""),
    ("LOAD(a, 0, 4); STORE(t, 0, 4); LOAD(t, 64, 4); STORE(b, 64, 4); FENCE;", "wrong", "may still be writing"),
    ("for (int i = 0; i < 64; i++) ((volatile signed char *)t)[i] = a[i]; LOAD(t, 0, 4); STORE(t, 64, 4); FENCE; STORE(b, 0, 4); FENCE;", "wrong", "may still be reading"),
    ("LOAD(a, 0, 4); for (int i = 0; i < 4; i++) STORE(b + 16 * i, 0, 1); FENCE;", "wrong", "[16]"),  # the first row is right
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; b[63] = a[63];", "proved", ""),
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; b[63] = a[62];", "wrong", "[63]"),
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; b[63] = b[62];", "wrong", "[63]"),  # the host uses one number of a row
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; if (a[5] == 100) b[5] = 100;", "proved", ""),  # on one side of a branch only
    ("for (int i = 0; i < 16; i++) ((volatile signed char *)t)[i] = i < 4 ? a[i] : 0; LOAD(a, 0, 1); LOAD(t, 1, 1); CMD(3, 3, t + 16, 4ul << 32 | 1ul << 48); CMD(3, 3, t + 32, 1ul | 4ul << 32 | 1ul << 48);"
     " FENCE; CMD(3, 2, t + 16, 64ul | 4ul << 32 | 1ul << 48); CMD(3, 2, t + 32, 64ul | 4ul << 32 | 1ul << 48); STORE(t + 48, 64, 1); LOAD(a, 0, 4); STORE(b, 0, 4);"
     " FENCE; for (int i = 0; i < 4; i++) b[i] = t[48 + i];", "proved", ""),  # two loads into one row, equal where both have numbers
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; LOAD(a, 64, 4);", "wrong", "returns while"),
    ("LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; STRIDES(16);", "wrong", "returns while"),
    ('LOAD(a, 0, 4); STORE(b, 0, 4); __asm__ volatile("fence.tso" ::: "memory");', "wrong", "returns while"),
    ("{ long s[8] __attribute__((aligned(64))); for (int i = 0; i < 8; i++) ((volatile long *)s)[i] = ((long *)a)[i]; __asm__ volatile(\"\" :: \"r\"(s));"
     " __asm__ volatile(\"addi sp, sp, -64\\n mv t0, sp\\n .insn r 0x7b, 3, 2, x0, t0, %0\\n addi sp, sp, 64\" :: \"r\"(ROWS(0, 4)) : \"t0\", \"memory\"); }", "wrong", "gives back a part of the stack"),
    ("CMD(3, 0, 4ul | 1ul << 16 | 0x3f800000ul << 32, 1ul << 48); CMD(3, 6, ROWS(0, 16), ROWS(0x80000000u, 16)); CMD(3, 4, 16ul << 48, ROWS(0xffffffffu, 16)); FENCE;",
     "undecided", "without rows or columns"),  # stops the RTL
    ("LOAD(a, 0, 4); STORE(b, 0, 4); STORE(b, 0x80000000u, 0); FENCE;", "wrong", "moves no rows or columns"),
    ("LOAD(a, 0, 4); STORE(b, 0, 4); CMD(3, 3, b, 0x80000000u | 4ul << 48); FENCE;", "wrong", "moves no rows or columns"),
    ('LOAD(a, 0, 4); STORE(b, 0, 4); __asm__ volatile("lb t0, 0(%0)\\n beqz t0, 1f\\n fence\\n1:" :: "r"(a) : "t0", "memory");', "undecided", "only one side of a branch"),
    ("STRIDES((b - a) - (u64)a + 16); LOAD(a, 0, 4); STORE(b, 0, 4); FENCE;", "undecided", "where the caller puts things"),
    ("CMD(0, 2, a, ROWS(0, 4)); STORE(b, 0, 4); FENCE;", "undecided", "does not pass its registers"),
])
def test_commands_use_memory_only_when_it_is_safe(tmp_path, body, status, reason):
    found = judged(tmp_path, COMMANDS + body + " }\n", COPY.replace("4xi32", "4x16xi8"))
    assert found.status == status and reason in found.detail, found


GENERIC = """func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xRESULT> {
  %e = tensor.empty() : tensor<4xRESULT>
  %t = arith.constant true
  %r = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xRESULT>) {
  ^bb0(%x: i32, %y: i32, %s: RESULT):
    %c = arith.cmpi slt, %x, %y : i32
    BODY
    linalg.yield %m : RESULT
  } -> tensor<4xRESULT>
  func.return %r : tensor<4xRESULT>
}"""
SECOND = "func.func @forward(%x_0: tensor<4xi32>, %x_1: tensor<4xi32>) -> tensor<4xi32> {\n  func.return %x_1 : tensor<4xi32>\n}"
COPY_OF = "func.func @forward(%a: tensor<4xTYPE>) -> tensor<4xTYPE> {\n  BODY\n  func.return %r : tensor<4xTYPE>\n}"
INFINITE = "func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xf32> {\n  %c = arith.constant dense<0xFF800000> : tensor<4xf32>\n  func.return %c : tensor<4xf32>\n}"


@pytest.mark.parametrize("source, right, wrong", [
    (GENERIC.replace("RESULT", "i32").replace("BODY", "%m = arith.extsi %c : i1 to i32"), "-(a[i] < b[i])", "a[i] < b[i]"),
    (GENERIC.replace("RESULT", "i32").replace("BODY", "%m = arith.extui %c : i1 to i32"), "a[i] < b[i]", "-(a[i] < b[i])"),
    (GENERIC.replace("RESULT", "f32").replace("BODY", "%m = arith.sitofp %c : i1 to f32"), "a[i] < b[i] ? 0xBF800000 : 0", "a[i] < b[i] ? 0x3F800000 : 0"),
    (GENERIC.replace("RESULT", "i32").replace("BODY", "%q = arith.cmpi eq, %c, %t : i1\n    %m = arith.extui %q : i1 to i32"), "a[i] < b[i]", "0"),
    (SECOND, "b[i]", "a[i]"),
    (INFINITE, "0xFF800000", "0x4F7F8000"),
], ids=["signed bit", "unsigned bit", "bit to float", "true", "names", "infinity"])
def test_a_source_means_what_mlir_says(tmp_path, source, right, wrong):
    for value, status in ((right, "proved"), (wrong, "wrong")):
        text = f"void forward(int *a, int *b, int *c) {{ for (int i = 0; i < 4; i++) c[i] = {value}; }}\n"
        assert judged(tmp_path, text, source).status == status, value


@pytest.mark.parametrize("kind, body, reason", [
    ("i12", "%r = arith.addi %a, %a : tensor<4xi12>", "of i12"),  # how many bytes an element takes is not fixed
    ("f32", "%r = arith.constant dense<0x7F800001> : tensor<4xf32>", "not a number"),
    ("i32", "%c = arith.constant 2.0 : f32\n  %r = linalg.fill ins(%c : f32) outs(%a : tensor<4xi32>) -> tensor<4xi32>", "another type"),
])
def test_what_the_rules_do_not_cover_is_undecided(tmp_path, kind, body, reason):
    found = judged(tmp_path, "void forward(int *a, int *b) { b[0] = a[0]; }\n", COPY_OF.replace("TYPE", kind).replace("BODY", body))
    assert found.status == "undecided" and reason in found.detail, found


def test_an_input_that_mlir_leaves_open_does_not_count_against_a_program(tmp_path):
    """A float that does not fit the integer may become anything. Both programs are right where it fits."""
    source = GENERIC.replace("RESULT", "i8").replace("i32", "f32").replace("%c = arith.cmpi slt, %x, %y : f32", "").replace("BODY", "%m = arith.fptosi %x : f32 to i8")
    text = "void forward(float *a, float *b, signed char *c) {{ for (int i = 0; i < 4; i++) {{ int x = a[i]; c[i] = {}; }} }}\n"
    assert judged(tmp_path, text.format("x"), source).status == "proved"
    found = judged(tmp_path, text.format("x > 127 ? 127 : x < -128 ? -128 : x"), source)
    assert found.status == "undecided" and "leaves the result open" in found.detail, found
    assert judged(tmp_path, text.format("x > 100 ? 100 : x"), source).status == "wrong"


def loops(arguments, result, steps):
    """A source program with one linalg.generic for each step (result, inputs, their dimensions, loops, start, body)."""
    lines, types = [f"func.func @forward({', '.join(f'%{n}: {t}' for n, t in arguments.items())}) -> {result[1]} {{"], dict(arguments)
    for name, inputs, dims, loop, (start, type_), body in steps:
        number = type_[7:-1].rpartition("x")[2]
        lines.append(f"  %{name}_0 = " + (f"arith.constant dense<{start}> : {type_}" if start else f"tensor.empty() : {type_}"))
        maps = ", ".join(f"affine_map<({', '.join(loop)}) -> ({', '.join(d)})>" for d in dims)
        kinds = ", ".join('"parallel"' if n in dims[-1] else '"reduction"' for n in loop)
        given = ", ".join(f"%{name}_{i}: {types[n][7:-1].rpartition('x')[2]}" for i, n in enumerate(inputs, 1))
        lines += [f"  %{name} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}}",
                  f"      ins({', '.join('%' + n for n in inputs)} : {', '.join(types[n] for n in inputs)}) outs(%{name}_0 : {type_}) {{",
                  f"  ^bb0({given}, %{name}_o: {number}):", *(f"    {line.replace('@', '%' + name + '_')}" for line in body), f"  }} -> {type_}"]
        types[name] = type_
    return "\n".join([*lines, f"  func.return %{result[0]} : {result[1]}", "}"])


ONE, FOUR, TWICE = "tensor<i32>", "tensor<4xi32>", ["@t = arith.addi @1, @2 : i32", "linalg.yield @t : i32"]
ADD = ["@t = arith.addi @1, @o : i32", "linalg.yield @t : i32"]
SINGLE = loops({"s": ONE}, ("r", FOUR), [("r", "ss", ["", "", "i"], "i", (None, FOUR), TWICE)])
BOTH = loops({"a": ONE, "b": ONE, "c": FOUR}, ("r", FOUR), [("s", "ab", ["", "", ""], "", (None, ONE), TWICE), ("r", "cs", ["i", "", "i"], "i", (None, FOUR), TWICE)])
SUM = loops({"a": FOUR}, ("r", FOUR), [("s", "a", ["i", ""], "i", ("0", ONE), ADD), ("r", "as", ["i", "", "i"], "i", (None, FOUR), TWICE)])
SPREAD = loops({"a": FOUR}, ("r", "tensor<4xf32>"), [("s", "a", ["i", ""], "i", ("0", ONE), ADD),
                                                    ("r", "s", ["", "i"], "i", (None, "tensor<4xf32>"), ["@t = arith.sitofp @1 : i32 to f32", "linalg.yield @t : f32"])])
CUT = ["@c = arith.fptosi @1 : f32 to i8", "@w = arith.extsi @c : i8 to i32", "@t = arith.addi @w, @o : i32", "linalg.yield @t : i32"]
CUTS = loops({"a": "tensor<4x3xf32>"}, ("r", FOUR), [("r", "a", ["ij", "i"], "ij", ("0", FOUR), CUT)])
TURNED = loops({"a": "tensor<2x3xf32>"}, ("r", "tensor<3x2xi8>"), [
    ("c", "a", ["ij", "ij"], "ij", (None, "tensor<2x3xi8>"), ["@t = arith.fptosi @1 : f32 to i8", "linalg.yield @t : i8"]),
    ("r", "c", ["ji", "ij"], "ij", (None, "tensor<3x2xi8>"), ["@t = arith.addi @1, @1 : i8", "linalg.yield @t : i8"])])
PICK = """func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %c = arith.constant false
  %r = arith.select %c, %a, %b : tensor<4xi32>
  func.return %r : tensor<4xi32>
}"""
EACH, CLIP = "for (int i = 0; i < 4; i++) ", "(x > 127 ? 127 : x < -128 ? -128 : x)"


@pytest.mark.parametrize("source, function, status", [
    (SINGLE, "int *s, int *b) { EACH b[i] = 2 * s[0]; }", "proved"),
    (SINGLE, "int *s, int *b) { EACH b[i] = 0; }", "wrong"),
    (BOTH, "int *a, int *b, int *c, int *d) { EACH d[i] = c[i] + (a[0] + b[0]); }", "proved"),
    (BOTH, "int *a, int *b, int *c, int *d) { EACH d[i] = c[i] + 1; }", "wrong"),
    (SUM, "int *a, int *b) { int s = 0; EACH s += a[i]; EACH b[i] = a[i] + s; }", "proved"),
    (SUM, "int *a, int *b) { EACH b[i] = a[i]; }", "wrong"),
    (SPREAD, "int *a, float *b) { int s = 0; EACH s += a[i]; EACH b[i] = s; }", "proved"),
    (SPREAD, "int *a, float *b) { EACH b[i] = 1125899906842624.0f; }", "wrong"),
    (PICK, "int *a, int *b, int *c) { EACH c[i] = b[i]; }", "proved"),
    (PICK, "int *a, int *b, int *c) { EACH c[i] = a[i]; }", "wrong"),
    (CUTS, "float *a, int *b) { EACH { int s = 0; for (int j = 0; j < 3; j++) { int x = a[3 * i + j]; s += (signed char)x; } b[i] = s; } }", "proved"),
    (CUTS, "float *a, int *b) { EACH { int s = 0; for (int j = 0; j < 3; j++) { int x = a[3 * i + j]; s += CLIP; } b[i] = s; } }", "undecided"),
    (TURNED, "float *a, signed char *b) { for (int i = 0; i < 6; i++) { int x = a[i % 2 * 3 + i / 2]; b[i] = 2 * CLIP; } }", "undecided"),
    (TURNED, "float *a, signed char *b) { for (int i = 0; i < 6; i++) { int x = a[i]; b[i] = 2 * x; } }", "wrong"),
])
def test_a_tensor_of_one_number_is_not_that_number(tmp_path, source, function, status):
    """An independent attack on :mod:`.rows` got wrong programs proved like this, and right ones called wrong."""
    found = judged(tmp_path, f"void forward({function.replace('EACH', EACH).replace('CLIP', CLIP)}\n", source)
    assert found.status == status, found


def test_only_one_function_has_the_name(tmp_path):
    """A second symbol with its name could hide the function that the program really calls."""
    text = "void forward(int *a, int *b) { for (int i = 0; i < 4; i++) b[i] = a[i]; }\n"
    assert judged(tmp_path, text).status == "proved"
    found = judged(tmp_path, text, main="static int forward[4] __attribute__((used)); int main(void) { return 0; }")
    assert found.status == "undecided" and "exactly one function" in found.detail, found


@pytest.mark.parametrize("theirs, mine", [
    ("int count = 5;", "int count __attribute__((common));"),
    ('static int kept __asm__("kept") = 5; extern int count __attribute__((alias("kept")));',
     'extern int count; __asm__(".section .gone, \\"e\\"\\n .type kept, @object\\n .size kept, 4\\n kept: .word 0\\n .text");'),  # the linker drops this one
])
def test_data_that_only_shares_a_name_is_not_its_own(tmp_path, theirs, mine):
    copy = "void forward(int *a, int *b) { for (int i = 0; i < 4; i++) b[i] = a[i]; count = 99; }\n"
    found = judged(tmp_path, mine + "\n" + copy, main=theirs + " int main(void) { return 0; }")
    assert found.status == "undecided" and "not the function's own" in found.detail, found


# ---- a generated compiler ----------------------------------------------------------------------


def compiler(folder, passes):
    """A generated Gemmini compiler with these passes over its target dialect."""
    repo = folder / "r"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=DESIGN, input="merlin.placed")
    (repo / "dialect/transforms/passes").mkdir(exist_ok=True)
    for name, text in passes.items():
        (repo / f"dialect/transforms/passes/{name}.py").write_text(text)
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps({"schema": hooks.PIPELINE_SCHEMA, "passes": [
        {"name": name, "after": "isa", "module": name} for name in passes]}))
    return repo


@pytest.mark.parametrize("last, first_try, status, kept", [
    (FENCES, "proved", "as compiled", ["one", "two"]),
    (SHORTER, "wrong", "with fewer passes", ["one"])])
def test_only_a_proved_binary_is_kept(tmp_path, capsys, last, first_try, status, kept):
    repo = compiler(tmp_path, {"one": FENCES, "two": last})
    assert cli.main(["certify", str(repo), "--design", str(DESIGN), "--families", "matmul", "--count", "1", "--seed", "5",
                     "--max-dim", "20", "--out", str(tmp_path / "out")]) == 0
    record = json.loads(capsys.readouterr().out)
    (program,) = record["programs"]
    assert (program["status"], program["tried"][0]["status"], program["tried"][-1]["passes"]) == (status, first_try, kept)
    assert program["tried"][-1]["status"] == "proved" and (Path(program["kept"]) / "compile.json").exists()


def test_a_program_without_a_proof_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(command_checks.whole_program, "verify", lambda *_: command_checks.whole_program.Verdict("undecided", "too hard"))
    assert cli.main(["certify", str(compiler(tmp_path, {"one": FENCES})), "--design", str(DESIGN), "--families", "matmul",
                     "--count", "1", "--seed", "5", "--out", str(tmp_path / "out")]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["counts"] == {"as compiled": 0, "with fewer passes": 0, "refused": 1} and record["programs"][0]["kept"] is None


POSITIVE = loops({"a": "tensor<4x16xi8>"}, ("r", "tensor<4x16xi8>"), [("r", "a", ["ij", "ij"], "ij", (None, "tensor<4x16xi8>"), [
    "@z = arith.constant 0 : i8", "@t = arith.maxsi @1, @z : i8", "linalg.yield @t : i8"])])
THROUGH = "LOAD(a, 0, 4); STORE(t, 0, 4); FENCE; for (int i = 0; i < 64; i++) "
BYTES = ("for (int i = 0; i < 64; i++) ((volatile unsigned char *)t)[64 + i] = ((unsigned char *)a)[INDEX]; "
         "for (int i = 0; i < 64; i++) ((volatile unsigned char *)t)[i] = ((unsigned char *)t)[64 + i]; LOAD(t, 0, 4); STORE(b, 0, 4); FENCE;")


@pytest.mark.parametrize("source, body, status", [
    (COPY.replace("4xi32", "4x16xi8"), THROUGH + "b[i] = t[i];", "proved"),
    (COPY.replace("4xi32", "4x16xi8"), THROUGH + "b[i] = t[i ^ 1];", "wrong"),
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? t[i] : 0;", "proved"),
    (POSITIVE, THROUGH + "b[i] = t[i] > 1 ? t[i] : 0;", "wrong"),
    (POSITIVE, THROUGH + "b[i] = ((unsigned char *)t)[i] > 0 ? t[i] : 0;", "wrong"),  # reads the number without its sign
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? t[i ^ 1] : 0;", "undecided"),  # two numbers of a row in one result
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? ((short *)t)[i / 2] >> 8 * (i & 1) : 0;", "undecided"),  # two numbers read as one
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? a[i] : 0;", "proved"),  # an input element beside the number of the row
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? a[i ^ 1] : 0;", "wrong"),
    (POSITIVE, THROUGH + "b[i] = t[i] > 0 ? a[i < 63 ? i : 62] : 0;", "wrong"),  # only the last one is another element
    (COPY.replace("4xi32", "4x16xi8"), BYTES.replace("INDEX", "i"), "proved"),  # the host copies bytes without their sign
    (COPY.replace("4xi32", "4x16xi8"), BYTES.replace("INDEX", "i ^ 1"), "wrong"),
])
def test_the_host_may_go_on_with_each_number_of_a_row(tmp_path, monkeypatch, source, body, status):
    monkeypatch.setattr(whole_program, "MANY", 0)  # only rows of names decide, as in a large program
    found = judged(tmp_path, COMMANDS.replace("t[64]", "t[64 * 2]") + body + " }\n", source)
    assert found.status == status, found


def test_a_verdict_is_computed_once_for_a_source_binary_spec_and_checker(tmp_path, monkeypatch):
    """Grading asks again in every round. Only a change to one of the four may ask the checker again."""
    asked, source = [], COPY.replace("4xi32", "4x16xi8")
    judged(tmp_path, COMMANDS + "LOAD(a, 0, 4); STORE(b, 0, 4); FENCE; }\n", source)
    verify = whole_program.verify
    monkeypatch.setattr(whole_program, "verify", lambda *given: asked.append(1) or verify(*given))
    monkeypatch.setenv("MERLIN_EXECUTION_RECEIPTS", str(tmp_path / "private"))
    design, elf = load_design(DESIGN), tmp_path / "f.elf"
    ask = lambda design=design, source=source: (command_checks.program_result(design, source, elf).status, len(asked))  # noqa: E731
    assert [ask(), ask()] == [("pass", 1), ("pass", 1)]
    (tmp_path / "next").mkdir()  # the next round builds the same binary in another folder
    for name in ("f.elf", "f.o"):
        shutil.copyfile(tmp_path / name, tmp_path / "next" / name)
    (tmp_path / "next/f.map").write_text((tmp_path / "f.map").read_text().replace(str(tmp_path), str(tmp_path / "next")))
    assert command_checks.program_result(design, source, tmp_path / "next/f.elf").status == "pass" and len(asked) == 1
    assert ask(source=source + "\n") == ("pass", 2)  # another source
    assert ask(design=load_design(DESIGN.parent.parent / "mx_gemmini/spec"))[1] == 3  # another spec
    monkeypatch.setattr(command_checks, "_checker", lambda: "another checker")
    assert ask() == ("pass", 4)
    elf.write_bytes(elf.read_bytes() + b"\0")  # another binary
    assert ask() == ("pass", 5) and ask() == ("pass", 5)
    monkeypatch.setenv("MERLIN_FINAL", "1")  # final results are computed anew
    assert ask() == ("pass", 6)
    monkeypatch.delenv("MERLIN_FINAL")
    monkeypatch.setattr(command_checks.proofs, "installed", lambda: False)  # "Lean is not installed" is not a verdict to keep
    monkeypatch.setattr(command_checks, "_checker", lambda: "a third checker")
    assert ask()[1] == 7 and ask()[1] == 8


def test_a_proof_can_run_in_a_process_of_its_own(tmp_path):
    source = COPY.replace("4xi32", "4x16xi8")
    judged(tmp_path, COMMANDS + "LOAD(a, 0, 4); for (int i = 0; i < 4; i++) STORE(b + 16 * i, 0, 1); FENCE; }\n", source)
    found = command_checks.program_result_apart(DESIGN, source, tmp_path / "f.elf", 120)
    assert found.status == "fail" and "[16]" in found.message, found
    assert command_checks.program_result_apart(DESIGN, source, tmp_path / "f.elf", 0.01).status == "not_run"


def test_rows_of_names_give_the_same_terms_as_following_every_number(tmp_path, monkeypatch):
    same = []

    def both(source, elf, design, own):
        module, elf, parameters = reference.parse(source), binary.Elf(elf, own), signature(source)
        named = rows.Tensors(module, whole_program.elements(parameters))
        single, mine, _ = rows.pairs(named, elf, design, parameters, whole_program.arguments(named.graph, parameters))
        graph, wanted, _ = whole_program.each(module, elf, design, parameters)
        moved = [(n, i, *(rows.rebuild(single, side, None, graph) for side in sides)) for n, i, *sides in mine]
        same.append((sorted(set(moved), key=lambda pair: pair[:2]) == wanted, len(wanted)))  # one run for each way arguments may overlap
        return whole_program.Verdict("proved", "")
    monkeypatch.setattr(rows.Kind, "like", lambda self, lines: np.zeros(len(lines), bool))  # write every element out
    monkeypatch.setattr(command_checks.whole_program, "verify", both)
    cli.main(["rtl-checks", str(compiler(tmp_path, {"one": FENCES})), "--design", str(DESIGN), "--families", "matmul,conv", "--count", "6", "--seed", "5",
              "--max-dim", "20", "--gate", "program_result", "--out", str(tmp_path / "out")])
    assert len(same) >= 3 and all(equal and count for equal, count in same), same


def test_grading_reports_the_verdict_on_the_whole_program(tmp_path, capsys):
    repo = compiler(tmp_path, {"one": SHORTER})
    assert cli.main(["rtl-checks", str(repo), "--design", str(DESIGN), "--families", "matmul", "--count", "1", "--seed", "5",
                     "--max-dim", "20", "--gate", "program_result", "--verdict", "--out", str(tmp_path / "out")]) == 0
    verdict = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not verdict["passed"] and verdict["decided"]["program_result"] == {"passed": 0, "failed": 1, "undecided": 0}


NO_WAITS = """def run(text):
    return "\\n".join(line for line in text.split("\\n") if "fence" not in line.lower())
"""


@pytest.mark.skipif(not all(map(os.environ.get, ("MERLIN_PERFORMANCE_PANEL", "MERLIN_DENSE_PANEL_BUNDLE"))), reason="set MERLIN_PERFORMANCE_PANEL to a dense panel.json and MERLIN_DENSE_PANEL_BUNDLE to its bundle directory")
@pytest.mark.parametrize("passes, prove, passed", [({"one": NO_WAITS}, False, True), ({"one": NO_WAITS}, True, False), ({"one": FENCES}, True, True)])
def test_a_speed_counts_only_with_a_proof(tmp_path, capsys, passes, prove, passed):
    """Without its waits the program is faster and gives the right numbers in the one run that measures it."""
    assert cli.main(["grade-panel", str(compiler(tmp_path, passes)), "--kind", "dense", "--case", "matmul:16x16x16", "--fidelity", "functional",
                     "--verdict", "--out", str(tmp_path / "out"), *(["--prove"] if prove else [])]) == 0
    verdict = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert verdict["passed"] is passed and ("program_result: wrong" in json.dumps(verdict)) is not passed
