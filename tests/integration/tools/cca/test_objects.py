"""A function lifted from a relocatable object issues the commands it issues linked into an executable.

Runs only when the inputs are given: MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) and a
riscv64-unknown-elf-gcc (MERLIN_RISCV64_UNKNOWN_ELF_GCC, or on PATH). Small C files are compiled
with ``-c -O2`` (linker relaxation left on, so the object carries R_RISCV_RELAX and the branch,
jump and call relocations a relaxing assembler keeps), then linked alone with ``--no-relax`` by a
script that leaves each section where the linker's orphan placement puts it. Placing the object's
sections at those addresses must give the same bytes, and lifting ``forward`` from either file
the same commands.
"""

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.cli import main
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.tools.cca import api
from merlin.tools.cca.lifting import LiftError, lift, load_elf, load_target

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
ROCC = ('#include <stdint.h>\n#define ROCC(f, a, b) __asm__ volatile(".insn r 0x7b, 3, %0, x0, %1, %2" '
        ':: "i"(f), "r"((uint64_t)(a)), "r"((uint64_t)(b)) : "memory")\n')
KERNEL = ROCC + r"""
static const uint64_t rows[4] = {16, 8, 4, 2};
uint64_t stride = 16;
static uint64_t extra[3];

static __attribute__((noinline)) uint64_t local_row(int i) { return (uint64_t)i * 16; }

static __attribute__((noinline)) uint64_t pick(int k) {
  switch (k & 7) {
    case 0: return 1; case 1: return 3; case 2: return 7; case 3: return 15;
    case 5: return 31; case 6: return 63; default: return 0;
  }
}

void forward(int8_t *in, int8_t *out, int n) {
  ROCC(0, (stride << 32) | 1, 0);  /* CONFIG_LD, stride from .sdata */
  ROCC(0, 2, 64);                  /* CONFIG_ST */
  for (int i = 0; i < n; i++) {
    uint64_t r = rows[i & 3];
    ROCC(2, in + i * 64, (r << 48) | (16ull << 32) | local_row(i));
    extra[i % 3] += pick(i);
    ROCC(3, out + i * 64, (r << 48) | (16ull << 32) | (local_row(i) + extra[i % 3]));
  }
  if (n > 5) ROCC(8, n, 0);        /* LOOP_WS without its setup commands */
  ROCC(7, 0, 0);
}
"""
EXTERNAL = ROCC + r"""
#include <string.h>
static const uint64_t table[4] = {0x10, 0x20, 0x30, 0x40};
extern void notify(int);

void forward(uint64_t *scratch, int n) {
  uint64_t local[4];
  memcpy(local, table, sizeof local);
  memset(scratch, 0x11, 32);
  ROCC(2, local[n & 3], scratch[1]);
  if (n > 3) notify(n);
  ROCC(7, 0, 0);
}
"""
GOT = ROCC + "extern uint64_t shared;\nvoid forward(void) { ROCC(7, shared, 0); }\n"
BUFFERS = {"a0": ("in", 4096, 0x9000_0000), "a1": ("out", 4096, 0x9001_0000)}


@pytest.fixture(scope="module")
def toolchain():
    facts = os.environ.get("MERLIN_GEMMINI_FACTS")
    try:
        gcc = resolve("riscv64-unknown-elf-gcc")
    except ToolNotFound as error:
        pytest.skip(f"needs riscv64-unknown-elf-gcc on PATH: {error}")
    if not facts:
        pytest.skip("set MERLIN_GEMMINI_FACTS")
    return gcc.path, Path(facts)


def _compile(gcc, tmp: Path, source: str, *flags) -> Path:
    (tmp / "k.c").write_text(source)
    subprocess.run([gcc, "-march=rv64gc", "-mabi=lp64d", "-O2", "-ffunction-sections", *flags, "-c",
                    tmp / "k.c", "-o", tmp / "k.o"], check=True)
    return tmp / "k.o"


def _sections(elf: Path) -> dict:
    """Allocated section name -> (address, bytes) of a linked ELF64."""
    data = elf.read_bytes()
    shoff, = struct.unpack_from("<Q", data, 0x28)
    size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * size) for i in range(count)]
    strings = headers[names][4]
    out = {}
    for name, kind, flags, address, offset, length, *_ in headers:
        if flags & 2 and length:
            text = data[strings + name:data.index(b"\0", strings + name)].decode()
            out[text] = (address, bytes(length) if kind == 8 else data[offset:offset + length])
    return out


def _commands(lifted):
    return [(e["pc"], e["name"], {k: o["value"] for k, o in e["operands"].items()}, e["fields"], e.get("memory"))
            for e in lifted["events"]]


@pytest.mark.parametrize("model, base, pair", [("medany", 0x8000_0000, "R_RISCV_PCREL_LO12_I"),
                                               ("medlow", 0x10000, "R_RISCV_LO12_I")])
def test_an_object_placed_where_the_linker_put_it_lifts_as_the_executable_does(
    toolchain, tmp_path, model, base, pair, monkeypatch,
):
    gcc, facts = toolchain
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    obj = _compile(gcc, tmp_path, KERNEL, f"-mcmodel={model}")
    (tmp_path / "at.ld").write_text(f"SECTIONS {{ . = 0x{base:x}; }}\n")
    elf = tmp_path / "k.elf"
    subprocess.run([gcc, "-nostdlib", "-nostartfiles", "-static", "-Wl,--no-relax", "-Wl,-e,forward",
                    "-T", tmp_path / "at.ld", obj, "-o", elf], check=True)
    linked = _sections(elf)
    program = load_elf(obj, {name: address for name, (address, _) in linked.items()})
    assert {label: (address, bytes(body)) for address, body, label in program.segments} == linked
    applied = program.relocations["applied"]
    assert {"R_RISCV_CALL_PLT", "R_RISCV_BRANCH", "R_RISCV_RVC_JUMP", pair} <= set(applied)
    assert set(program.relocations["skipped"]) == {"R_RISCV_RELAX"}

    target = load_target(DESIGNS / "gemmini" / "spec", facts)
    run = dict(entry="forward", registers={"a2": 6}, buffers=BUFFERS)
    from_object, from_elf = lift(program, target, **run), lift(load_elf(elf), target, **run)
    assert _commands(from_object) == _commands(from_elf)
    assert from_object["status"]["reason"] == from_elf["status"]["reason"] == "returned from the entry"
    names = [e["name"] for e in from_object["events"]]
    assert names == ["CONFIG_CMD"] * 2 + ["LOAD_CMD", "STORE_CMD"] * 6 + ["LOOP_WS", "FLUSH_CMD"]
    assert all(o["value"] is not None for e in from_object["events"] for o in e["operands"].values())
    launch = from_object["events"][-2]
    assert target.roles[launch["name"]] == "compute"
    assert "unknown" in launch["effects"]
    assert "unbounded" in launch["memory"]
    loop, = from_object["hardware_loops"]
    assert loop["pc"] == launch["pc"] and "LOOP_WS_CONFIG_BOUNDS" in loop["missing"]
    assert loop["shape"] == {"i": None, "j": None, "k": None}
    mvin = from_object["events"][2]
    assert mvin["operands"]["rs1"]["value"] == 0x9000_0000 and mvin["fields"]["destination_rows"] == 16
    assert from_object["program"]["buffers"]["in"] == {"register": "a0", "address": 0x9000_0000, "bytes": 4096}

    # merlin cca check takes the object too: LOOP_WS is reported at its placed address
    argv = ["cca", "check", "--elf", str(obj), "--entry", "forward", "--target", str(DESIGNS / "gemmini" / "spec"),
            "--facts", str(facts), "--set", "a2=6", "--buffer", "a0=in:4096", "--buffer", "a1=out:4096"]
    argv += [a for name, (address, _) in linked.items() for a in ("--place", f"{name}=0x{address:x}")]
    assert main(argv) == 1
    found = api.check(target=DESIGNS / "gemmini" / "spec", facts=facts, elf=obj, entry="forward",
                      registers={"a2": 6}, buffers=BUFFERS, place={n: a for n, (a, _) in linked.items()})
    (loop_ws,) = [f for f in found["findings"] if f["class"] == "LOOP_WS"]
    assert loop_ws["executed"] == 1 and linked[".text.forward"][0] <= loop_ws["pc"] < linked[".rodata"][0]


def test_calls_the_object_does_not_define_are_summarised_or_stop_the_lift(toolchain, tmp_path):
    gcc, facts = toolchain
    obj = _compile(gcc, tmp_path, EXTERNAL, "-mcmodel=medany", "-fno-builtin")
    program = load_elf(obj)
    assert sorted(program.externals.values()) == ["memcpy", "memset", "notify"]
    target = load_target(DESIGNS / "gemmini" / "spec", facts)
    scratch = {"a0": ("scratch", 64, None)}
    lifted = lift(program, target, entry="forward", registers={"a1": 2}, buffers=scratch)
    st = lifted["status"]
    assert (st["reason"], st["external_calls"]) == ("returned from the entry", {"memcpy": 1, "memset": 1})
    mvin = lifted["events"][0]  # rs1 = table[2] copied to the stack, rs2 = scratch[1] after the memset
    assert (mvin["name"], mvin["operands"]["rs1"]["value"], mvin["operands"]["rs2"]["value"]) == \
        ("LOAD_CMD", 0x30, 0x1111_1111_1111_1111)
    lifted = lift(program, target, entry="forward", registers={"a1": 5}, buffers=scratch)
    assert lifted["status"]["reason"] == f"called notify, which {obj} does not define and the lift does not summarise"
    with raises(LiftError, contains="no main; pass the entry symbol"):
        lift(program, target)


def test_relocations_that_need_a_linker_built_table_are_refused(toolchain, tmp_path):
    gcc, _ = toolchain
    obj = _compile(gcc, tmp_path, GOT, "-fPIC")
    with raises(LiftError, contains="R_RISCV_GOT_HI20 at .text.forward+0x0: needs a global offset table"):
        load_elf(obj)
    with raises(LiftError, contains="no allocated section named .nothing"):
        load_elf(_compile(gcc, tmp_path, KERNEL), {".nothing": 0})
    with raises(LiftError, contains="out of reach of lui"):  # medlow code above 2 GiB
        load_elf(_compile(gcc, tmp_path, KERNEL, "-mcmodel=medlow"), object_base=0x8000_0000)


def test_a_common_symbol_gets_zeroed_storage_of_its_own(toolchain, tmp_path):
    gcc, facts = toolchain
    obj = _compile(gcc, tmp_path, ROCC + "long counter;\nvoid forward(void) { counter += 7; ROCC(7, counter, 0); }\n",
                   "-fcommon", "-mcmodel=medany")
    program = load_elf(obj)
    assert program.placement["COMMON counter"] == program.symbols["counter"] > program.placement[".text.forward"]
    lifted = lift(program, load_target(DESIGNS / "gemmini" / "spec", facts), entry="forward")
    assert [(e["name"], e["operands"]["rs1"]["value"]) for e in lifted["events"]] == [("FLUSH_CMD", 7)]


@pytest.mark.parametrize("origin", [None, 0x20000, 0x80000000])
def test_platform_origin_controls_lift_and_policy_pcs(toolchain, tmp_path, origin, monkeypatch):
    gcc, facts = toolchain
    obj = _compile(gcc, tmp_path, ROCC + "void forward(void) { ROCC(8, 0, 0); }\n")
    from merlin.contracts.isa.command_binding import binding_document

    platform = binding_document(DESIGNS / "gemmini/spec")
    platform["spec"]["path"] = str(DESIGNS / "gemmini/spec")
    if origin is None:
        del platform["machine"]["object_base"]
    else:
        platform["machine"]["object_base"] = origin
    description = tmp_path / "platform.json"
    description.write_text(json.dumps(platform))
    options = dict(target=description, facts=facts, elf=obj, entry="forward")
    lifted = api.lift(**options, out=tmp_path / "lift")
    base = origin or 0
    assert lifted["program"]["placement"][".text.forward"] == base
    (event,) = lifted["events"]
    monkeypatch.delenv("MERLIN_EXCLUDE_HW_CTRL", raising=False)
    assert api.check(**options)["findings"] == []
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    (finding,) = api.check(**options)["findings"]
    assert finding["rule"] == "isa.LOOP_WS.hw_ctrl"
    neutral = lift(load_elf(obj), load_target(description, facts), entry="forward")
    assert event["pc"] == finding["pc"] == base + neutral["events"][0]["pc"]
    override = api.lift(**options, place={".text.forward": 0x40000}, out=tmp_path / "placed")
    assert override["events"][0]["pc"] == 0x40000 + event["pc"] - base
