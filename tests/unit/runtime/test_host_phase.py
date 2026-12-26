import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises
from xdsl.dialects.builtin import TensorType, i32
from xdsl.dialects.tensor import InsertSliceOp
from xdsl.ir import Block

from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_math import widen_strict_exp
from merlin.runtime.host_phase import HostProfile, compile_host, outline_host
from merlin.runtime.toolchain import NativeToolchain, Tools

_LINKER_SCRIPT = "SECTIONS { .startup : { *(.startup) } } INSERT AFTER .text;\n"


@pytest.fixture
def cc():
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    return compiler


def test_strict_host_exp_uses_wider_math_only_for_scalar_f32():
    from merlin.compiler.frontend import ir

    module = ir.parse("""
    builtin.module {
      func.func @forward(%x: f32, %y: f64) -> (f32, f32, f64) {
        %strict = "math.exp"(%x) {test.source = "strict"} : (f32) -> f32
        %fast = math.exp %x fastmath<afn> : f32
        %wide = math.exp %y : f64
        return %strict, %fast, %wide : f32, f32, f64
      }
    }
    """)
    assert widen_strict_exp(module) == 1
    module.verify()
    assert widen_strict_exp(module) == 0
    extend, strict, narrow, fast, wide, ret = ir.entry_function(module).body.block.ops
    assert [op.name for op in (extend, strict, narrow)] == ["arith.extf", "math.exp", "arith.truncf"]
    assert strict.attributes["test.source"].data == "strict"
    assert strict.operands[0] is extend.results[0]
    assert narrow.operands[0] is strict.results[0]
    assert tuple(ret.operands) == (narrow.results[0], fast.results[0], wide.results[0])


def test_compile_host_uses_wide_exponential_at_rounding_boundary(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    source = tmp_path / "source.mlir"
    source.write_text("""
    module {
      func.func @forward(%x: f32) -> f32 {
        %value = math.exp %x : f32
        return %value : f32
      }
    }
    """)
    artifact = compile_host(source, tmp_path, None, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
    #include <math.h>
    #include <stdint.h>
    #include <string.h>
    extern float forward(float);
    double __wrap_exp(double);
    double __real_exp(double);
    static int calls;
    double __wrap_exp(double x) {
        ++calls;
        return __real_exp(x);
    }
    int main(void) {
        const uint32_t bits = 0x3ec3ef42;
        float input;
        memcpy(&input, &bits, sizeof(bits));
        const float output = forward(input);
        uint32_t result;
        memcpy(&result, &output, sizeof(result));
        if (result != 0x3fbbacf5) return 1;
        if (forward(-INFINITY) != 0.0f || forward(INFINITY) != INFINITY) return 2;
        if (forward(-0.0f) != 1.0f || !isnan(forward(NAN))) return 3;
        return calls != 5;
    }
    """)
    exe = tmp_path / "run"
    subprocess.run([cc, runner, artifact, "-Wl,--wrap=exp", "-lm", "-o", exe], check=True, capture_output=True)
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


def test_outlined_host_phase_preserves_borrowed_destination(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
    block = Block(arg_types=[TensorType(i32, (1,)), TensorType(i32, (3,))])
    update, original = block.args
    insert = InsertSliceOp.from_static_parameters(update, original, [1], [1])
    block.add_op(insert)
    source = tmp_path / "source.mlir"
    source.write_text(outline_host(block.args, [insert.result], [insert]))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    artifact = compile_host(source, tmp_path, 3, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
extern void forward(const int32_t *, const int32_t *, int32_t *);
int main(void) {
  int32_t update = 9, original[] = {1, 2, 3}, result[3] = {0};
  forward(&update, original, result);
  return !(update == 9 && original[0] == 1 && original[1] == 2 && original[2] == 3
      && result[0] == 1 && result[1] == 9 && result[2] == 3);
}
""")
    executable = tmp_path / "run"
    subprocess.run([cc, runner, artifact, "-o", executable], check=True, capture_output=True)
    subprocess.run([executable], check=True, capture_output=True, timeout=30)


def test_bf16_host_phase_uses_injected_allocator(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    source = tmp_path / "source.mlir"
    source.write_text("""
module {
  func.func private @touch(memref<131072xf32>)
  func.func @forward(%in: tensor<1xf32>) -> tensor<1xbf16> {
    %tmp = memref.alloc() : memref<131072xf32>
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    memref.store %x, %tmp[%zero] : memref<131072xf32>
    func.call @touch(%tmp) : (memref<131072xf32>) -> ()
    %a = memref.load %tmp[%zero] : memref<131072xf32>
    %b = arith.truncf %a : f32 to bf16
    %empty = tensor.empty() : tensor<1xbf16>
    %out = tensor.insert %b into %empty[%zero] : tensor<1xbf16>
    return %out : tensor<1xbf16>
  }
}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 2, 30, profile=HostProfile(expand_bf16=True, target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

extern void forward(const uint32_t *, uint16_t *);
static _Alignas(64) unsigned char memory[131072 * sizeof(float) + 64];
static unsigned allocs, frees;

void *__wrap_malloc(size_t size) {
  if (allocs != frees || size > sizeof(memory))
    abort();
  ++allocs;
  return memory;
}

void __wrap_free(void *ptr) {
  if (ptr != memory || allocs != frees + 1)
    abort();
  ++frees;
}

void touch(float *ptr) {
  if ((void *)ptr != memory)
    abort();
}

int main(void) {
  const uint32_t inputs[] = {0x3f808000, 0x3f818000, 0x80000000, 0x7f800000};
  const uint16_t wanted[] = {0x3f80, 0x3f82, 0x8000, 0x7f80};
  for (unsigned i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) {
    uint16_t out = 0xffff;
    forward(&inputs[i], &out);
    if (out != wanted[i] || allocs != i + 1 || frees != i + 1)
      return 1;
  }
  return 0;
}
""")
    exe = tmp_path / "program"
    subprocess.run([cc, runner, artifact, "-Wl,--wrap=malloc", "-Wl,--wrap=free", "-o", exe], check=True,
                   capture_output=True)
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


@pytest.mark.parametrize("name, exponent, fraction, bias, top", [
    ("f8E4M3FN", 4, 3, 7, 0x7F), ("f8E5M2", 5, 2, 15, 0x7C), ("f6E3M2FN", 3, 2, 3, 0x1F), ("f6E2M3FN", 2, 3, 1, 0x1F),
    ("f4E2M1FN", 2, 1, 1, 0x7),
])
def test_compile_host_rounds_small_float_casts_once(tmp_path, cc, name, exponent, fraction, bias, top):
    """The numbers halfway between two small floats and their f32 neighbors, all bf16 numbers, and every code back."""
    _run_casts(tmp_path, cc, name, f"""
enum {{ FRACTION = {fraction}, BIAS = {bias}, TOP = {top}, SIGN = 1 << {exponent} + FRACTION }};
""" + """
static float value(int code) {
  int exponent = code >> FRACTION, fraction = code & ((1 << FRACTION) - 1);
  return ldexpf((exponent ? 1 << FRACTION : 0) + fraction, (exponent ? exponent : 1) - BIAS - FRACTION);
}

int main(void) {
  for (int code = 0; code < TOP; ++code) {
    float here = value(code), half = (here + value(code + 1)) / 2;
    for (int sign = 0; sign < 2; ++sign) {
      float s = sign ? -1 : 1;
      int bit = sign * SIGN;
      if (bits(widen(code | bit)) != bits(s * here)) return 1;
      if (narrow(s * here) != (code | bit)) return 2;
      if (narrow(s * nextafterf(half, 0)) != (code | bit)) return 3;
      if (narrow(s * half) != (code + (code & 1) | bit)) return 4;
      if (narrow(s * nextafterf(half, INFINITY)) != (code + 1 | bit)) return 5;
    }
  }
  for (int code = TOP; code < SIGN; ++code)
    if (!(SIGN < 128 ? widen(code) == value(code) : code == 0x7C ? isinf(widen(code)) : isnan(widen(code)))) return 6;
  if (narrow(1e30f) != TOP || narrow(-INFINITY) != (TOP | SIGN)) return 7;
  if (SIGN == 128 && (narrow(NAN) & 127) != 127) return 8;
  return same_through_bf16(2 * SIGN) ? 0 : 9;
}
""")


def test_compile_host_casts_block_scales(tmp_path, cc):
    """Every scale to f32 and back, the f32 neighbors of the middle between two of them, and all bf16 numbers."""
    _run_casts(tmp_path, cc, "f8E8M0FNU", """
int main(void) {
  for (int code = 0; code < 255; ++code) {
    float here = ldexpf(1, code - 127), half = 1.5f * here;
    if (widen(code) != here || narrow(here) != code || narrow(-here) != code) return 1;
    if (code && (narrow(nextafterf(half, 0)) != code || narrow(half) != code + 1)) return 2;
  }
  if (narrow(0) != 0 || narrow(INFINITY) != 255 || narrow(NAN) != 255 || !isnan(widen(255))) return 3;
  return same_through_bf16(256) ? 0 : 4;
}
""")


def _run_casts(tmp_path, cc, name, main):
    """Compile the casts from f32 and bf16 to a small float and back, and call them from a C program."""
    try:
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(tool)
    except ToolNotFound as error:
        pytest.skip(str(error))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    casts = [("wide", "truncf", "f32", name), ("brain", "truncf", "bf16", name),
             ("small", "extf", name, "f32"), ("small", "extf", name, "bf16")]
    body = "".join(f"""
    %x{i} = tensor.extract %{value}[%zero] : tensor<1x{start}>
    %y{i} = arith.{cast} %x{i} : {start} to {end}
    %e{i} = tensor.empty() : tensor<1x{end}>
    %r{i} = tensor.insert %y{i} into %e{i}[%zero] : tensor<1x{end}>"""
                   for i, (value, cast, start, end) in enumerate(casts))
    results = ", ".join(f"tensor<1x{end}>" for *_, end in casts)
    source = tmp_path / "source.mlir"
    source.write_text(f"""
module {{
  func.func @forward(%wide: tensor<1xf32>, %brain: tensor<1xbf16>, %small: tensor<1x{name}>) -> ({results}) {{
    %zero = arith.constant 0 : index{body}
    return %r0, %r1, %r2, %r3 : {results}
  }}
}}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 7, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <math.h>
#include <stdint.h>
#include <string.h>
extern void forward(const float *, const uint16_t *, const uint8_t *, uint8_t *, uint8_t *, float *, uint16_t *);

typedef struct { uint8_t wide, brain; float to_wide; uint16_t to_brain; } Casts;
static Casts cast(float wide, uint16_t brain, uint8_t small) {
  Casts y;
  forward(&wide, &brain, &small, &y.wide, &y.brain, &y.to_wide, &y.to_brain);
  return y;
}
static uint8_t narrow(float x) { return cast(x, 0, 0).wide; }
static float widen(uint8_t code) { return cast(0, 0, code).to_wide; }
static uint32_t bits(float x) { uint32_t y; memcpy(&y, &x, 4); return y; }

static int same_through_bf16(int codes) {
  for (int code = 0; code < codes; ++code)
    if (cast(0, 0, code).to_brain != bits(widen(code)) >> 16) return 0;
  for (uint32_t code = 0; code < 1 << 16; ++code) {
    uint32_t wide = code << 16;
    float x;
    memcpy(&x, &wide, 4);
    if (cast(0, code, 0).brain != narrow(x)) return 0;
  }
  return 1;
}
""" + main)
    exe = tmp_path / "program"
    subprocess.run([cc, runner, artifact, "-lm", "-o", exe], check=True, capture_output=True)
    assert subprocess.run([exe], timeout=30).returncode == 0


def test_bf16_rounding_needs_no_library_function(tmp_path):
    """LLVM calls __truncsfbf2 on RISC-V, which the libgcc of GCC 13 does not have.

    The named product is there because MLIR refuses a change of its body.
    """
    try:
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(tool)
    except ToolNotFound as error:
        pytest.skip(str(error))
    source = tmp_path / "source.mlir"
    source.write_text("""
module {
  func.func @forward(%in: tensor<1xf32>, %matrix: tensor<1x1xbf16>) -> (tensor<1xbf16>, tensor<1x1xbf16>) {
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    %cast = arith.truncf %x : f32 to bf16
    %double = arith.extf %cast : bf16 to f64
    %half = arith.truncf %double : f64 to bf16
    %one = arith.constant 1 : i32
    %number = arith.sitofp %one : i32 to bf16
    %y = arith.addf %half, %number : bf16
    %empty = tensor.empty() : tensor<1xbf16>
    %out = tensor.insert %y into %empty[%zero] : tensor<1xbf16>
    %product = linalg.matmul ins(%matrix, %matrix : tensor<1x1xbf16>, tensor<1x1xbf16>)
        outs(%matrix : tensor<1x1xbf16>) -> tensor<1x1xbf16>
    return %out, %product : tensor<1xbf16>, tensor<1x1xbf16>
  }
}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 4, 30, profile=HostProfile(target_triple="riscv64-unknown-elf"))
    assert not re.search(rb"__\w*bf", artifact.read_bytes())


def test_compile_and_link_scalar_program_cli(tmp_path, cc):
    from merlin.cli import main

    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
    objcopy = shutil.which("objcopy")
    if objcopy is None:
        pytest.skip("objcopy required to load a native toolchain")

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "cc").symlink_to(cc)
    (runtime / "objcopy").symlink_to(objcopy)
    (runtime / "script.ld").write_text(_LINKER_SCRIPT)
    (runtime / "cycle.h").touch()
    (runtime / "host.json").write_text(json.dumps({
        "target_triple": subprocess.check_output([cc, "-dumpmachine"], text=True).strip(),
        "cycle_reader": "cycle.h", "link_inputs": [], "device_link_inputs": [],
        "toolchain": {"cc": "cc", "objcopy": "objcopy", "bin_dir": "runtime", "runtime_root": "runtime",
                      "cflags": [], "includes": [], "startup": [], "linker_script": "script.ld"},
    }))
    source = tmp_path / "scalar.mlir"
    source.write_text("""
module {
  func.func private @device(i32) -> i32
  func.func @main() -> i32 {
    %mask = arith.constant true
    %x = arith.extsi %mask : i1 to i32
    %y = func.call @device(%x) : (i32) -> i32
    return %y : i32
  }
}
""")
    device = tmp_path / "device.c"
    device.write_text("int device(int value) { return value != -1; }\n")
    subprocess.run([cc, "-c", device, "-o", device.with_suffix(".o")], check=True)
    compiled = tmp_path / "compile"
    assert main(["runtime", "compile-host", str(source), "--repo", str(tmp_path), "--entry", "main",
                 "--out", str(compiled)]) == 0
    exe = tmp_path / "program.elf"
    assert main(["runtime", "link", str(compiled / "host.o"), str(device.with_suffix(".o")),
                 "--repo", str(tmp_path), "--out", str(exe)]) == 0
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


@pytest.mark.parametrize(("suffix", "option", "link_only"), [
    (".c", "-include", False),
    (".c", "-specs", False),
    (".c", "--specs=", True),
    (".c++", None, False),
])
def test_provider_link_preserves_flags_and_compiles_sources(tmp_path, monkeypatch, suffix, option, link_only):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC is required")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for tool in ("cc", "objcopy"):
        (runtime / tool).symlink_to(gcc)
    (runtime / "script.ld").write_text(_LINKER_SCRIPT)
    (runtime / "cycle.h").touch()
    main = tmp_path / "main.c"
    main.write_text("int fixture(void); int main(void) { return fixture(); }\n")
    helper = runtime / f"helper{suffix}"
    flags, startup = [], []
    if option == "-include":
        (runtime / "defs.h").write_text("#define STARTUP_VALUE FIXTURE_VALUE\n#define HELPER_VALUE 5\n")
        (runtime / "startup.c").write_text("int startup = STARTUP_VALUE;\n")
        helper.write_text("extern int startup; int fixture(void) { return startup + HELPER_VALUE; }\n")
        flags, startup = ["-DFIXTURE_VALUE=18", option, "defs.h"], ["startup.c"]
        expected = 23
    elif option is not None:
        spec_file = runtime / "wrap.c"
        spec_file.write_text("*link:\n+ --wrap=fixture\n")
        flags = [f"{option}{spec_file.name}"] if link_only else [option, spec_file.name]
        helper.write_text("int fixture(void) { return 5; } int __wrap_fixture(void) { return 23; }\n")
        expected = 23
    else:
        helper.write_text('extern "C" int fixture(void) { return 19; }\n')
        expected = 19
    cflags, lflags = ([], flags) if link_only else (flags, [])
    (runtime / "host.json").write_text(json.dumps({
        "target_triple": "fixture-target", "cycle_reader": "cycle.h", "device_link_inputs": [],
        "link_inputs": [*lflags, "-Wl,--start-group", {"file": helper.name}, "-Wl,--end-group"],
        "toolchain": {"cc": "cc", "objcopy": "objcopy", "bin_dir": "runtime", "runtime_root": "runtime",
                      "cflags": cflags, "includes": [], "startup": startup, "linker_script": "script.ld"},
    }))
    profile = HostProfile.load(tmp_path)
    tools = Tools.find(profile.toolchain)
    assert "RISCV" not in tools.compile_env()
    commands = []
    run = subprocess.run

    def record(command, **kwargs):
        commands.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.chdir(runtime)
    elf = tmp_path / "program"
    assert tools.link([main], elf, link_inputs=profile.link_inputs) == ""
    assert run([elf], check=False).returncode == expected
    *compile_commands, link_command = commands
    objects = []
    for command, source in zip(compile_commands, [*startup, helper.name], strict=True):
        obj = command[-1]
        assert command[1:] == [*cflags, "-c", str(runtime / source), "-o", obj]
        objects.append(obj)
    assert link_command[1:-2] == [*cflags, "-T", str(runtime / "script.ld"), str(main),
                                 *objects[:-1], *lflags, "-Wl,--start-group", objects[-1], "-Wl,--end-group"]


def test_provider_startup_rebuilds_after_source_and_header_edits(tmp_path, cc):
    includes = tmp_path / "include"
    includes.mkdir()
    startup, header = tmp_path / "startup.c", includes / "value.h"
    startup.write_text('#include "value.h"\nint startup(void) { return VALUE; }\n')
    header.write_text("#define VALUE 1\n")
    (tmp_path / "script.ld").write_text(_LINKER_SCRIPT)
    main = tmp_path / "main.c"
    main.write_text("extern int startup(void); int main(void) { return startup(); }\n")
    compiler = Path(cc)
    profile = NativeToolchain(compiler.name, "objcopy", str(compiler.parent), str(tmp_path), (), (includes.name,),
                              (startup.name,), "script.ld")
    tools = Tools(compiler.parent, tmp_path, native=profile)

    def result(expected):
        executable = tmp_path / f"program-{expected}"
        assert tools.link([main], executable, link_inputs=()) == ""
        return subprocess.run([executable], check=False).returncode

    assert result(1) == 1
    startup.write_text(startup.read_text().replace("return VALUE", "return VALUE + 1"))
    assert result(2) == 2
    header.write_text("#define VALUE 2\n")
    assert result(3) == 3


def test_llvm_object_uses_provider_triple_aliases_and_flags(tmp_path, monkeypatch):
    from merlin.runtime import artifact

    commands = []
    triple = "fixture-alias"

    def run(command, **kwargs):
        commands.append(command)
        output = command[-1]
        if command[0] == "mlir-translate":
            output.write_text(f'target triple = "{triple}"\ndefine void @forward(ptr %arg) {{\n}}\n')
        else:
            output.write_bytes(b"object")

    monkeypatch.setattr(artifact, "llvm_tool", lambda name: name)
    monkeypatch.setattr(artifact, "run", run)
    compiled = tmp_path / "compile"
    compiled.mkdir()
    (compiled / "final.mlir").touch()
    record = {"abi": "merlin.c", "stages": [{"level": "llvm", "ir": "final.mlir"}]}
    options = {"parameter_count": 1, "target_triple": "fixture-target", "object_flags": ("-relocation-model=pic",)}
    with raises(ValueError, contains="incompatible"):
        artifact.link_input(compiled, record, **options)
    link_input = artifact.link_input(compiled, record, compatible_triples=(triple,), **options)
    assert link_input.read_bytes() == b"object"
    assert commands[-1][:5] == ["llc", "-O2", "-mtriple=fixture-target", "-relocation-model=pic", "-filetype=obj"]
