#!/usr/bin/env python3
"""host_case.py --case CASEDIR --out OUTDIR
One operation that the spec leaves to the CPU, compiled by Merlin and not by the candidate:
  capture -> upstream MLIR bufferization and CPU lowering -> clang rv64gc -> Spike without the accelerator -> compare with the reference.
Spike runs without the accelerator extension, so an accelerator instruction would trap. Floats follow the host_f32 tolerance; other types are exact.
Writes OUTDIR/result.json with the fields that aggregate193.py reads."""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bva_lib import CFLAGS, TOOLS, Fail, sh
from run_case import NPD, flat, to_bytes

OUT_PARAMS = "buffer-results-to-out-params{modify-public-functions%s},"


def lowering(repeated_result, dynamic):
    """Upstream Merlin's host pass list (src/merlin/infra/mlir.py). One value returned twice cannot be hoisted into two results.
    A result whose size is known only at run time is returned as a memref descriptor."""
    results = "" if dynamic else OUT_PARAMS % ("" if repeated_result else " hoist-static-allocs")
    func = "func.func(llvm-request-c-wrappers),convert-func-to-llvm" if dynamic else "convert-func-to-llvm{use-bare-ptr-memref-call-conv}"
    return ("builtin.module(func.func(linalg-generalize-named-ops),"
            "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
            f"{results}buffer-deallocation-pipeline,func.func(convert-linalg-to-loops),convert-scf-to-cf,expand-strided-metadata,lower-affine,"
            "convert-math-to-llvm,convert-math-to-libm,finalize-memref-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-cf-to-llvm,"
            f"{func},reconcile-unrealized-casts)")


def signature(text):
    found = re.search(r'"func\.func"\(\) <{[^\n]*?function_type = \(([^()]*)\) -> (\([^()]*\)|tensor<[^>]*>)', text) \
        or re.search(r"func\.func @forward\((.*?)\) -> (\([^()]*\)|tensor<[^>]*>)", text)
    tensors = lambda s: [([int(d) if d != "?" else None for d in dims.split("x") if d], dtype)
                         for dims, dtype in re.findall(r"tensor<((?:(?:\d+|\?)x)*)(\w+)>", s)]
    return tensors(found[1]), tensors(found[2])


def reals(value):
    if isinstance(value, dict) and value.get("kind") == "complex":
        return [value["real"], value["imag"]]
    return [reals(v) for v in value] if isinstance(value, list) else value


def references(case, count):
    """Expected values of every program result. Operands that the operation updates in place come before its results."""
    request, golden = (json.loads((case / f).read_text()) for f in ("request.json", "golden.json"))
    expected = request["expected"]
    several = isinstance(expected, list) or (isinstance(expected, dict) and expected.get("kind") == "tuple")
    values = golden if several else [golden]
    if len(values) < count:
        def updated(path):
            group, key = re.match(r"(args|kwargs)[\[.](\w+)", path).groups()
            operands = request["post_arguments"][group]
            operands = operands.get("items", operands) if isinstance(operands, dict) else operands
            return operands[int(key) if key.isdigit() else key].get("values")
        values = [updated(p) for p in request["mutated_arguments"]] + values
    if len(values) != count:
        raise Fail("compare", f"{count} program results, {len(values)} references")
    return reals(values), request.get("comparison") == "metadata"


def size(shape, dtype):
    return int(np.prod(shape, dtype=int)) * np.dtype(NPD[dtype]).itemsize


def main_c(inputs, outputs, values, dynamic):
    lines = ["#include <stdint.h>", '#include "htif.h"', "void console_init(void);",
             "static unsigned char heap[1 << 24] __attribute__((aligned(64))); static unsigned long used;",
             "void *malloc(unsigned long n) { void *p = heap + used; used += (n + 127) & ~63UL;"
             ' if (used > sizeof heap) { htif_puts("HEAP FULL\\n"); htif_exit(3); } return p; }',
             "void free(void *p) {}",
             'static void hex(const unsigned char *p, long n) { while (n--) { htif_putc("0123456789abcdef"[*p >> 4]); htif_putc("0123456789abcdef"[*p++ & 15]); } }']
    for i, ((_, dtype), value) in enumerate(zip(inputs, values)):
        lines.append(f"static unsigned char a{i}[] __attribute__((aligned(64))) = {{{','.join(map(str, to_bytes(list(flat(value)), dtype))) or 0}}};")
    args = [f"a{i}" for i in range(len(inputs))]
    begin = "int main(int hart) { if (hart) for (;;); console_init();"
    if dynamic:
        (shape, dtype), = outputs
        for i, (dims, _) in enumerate(inputs):
            strides = [int(np.prod(dims[k + 1:], dtype=int)) for k in range(len(dims))]
            lines.append(f"static long d{i}[] = {{0, 0, 0, {', '.join(map(str, dims + strides))}}};")
        rank = len(shape)
        lines += [f"void _mlir_ciface_forward({', '.join(['void *'] * (len(inputs) + 1))});", begin, f"long r[{3 + 2 * rank}], n = 1;"]
        lines += [f"d{i}[0] = d{i}[1] = (long)a{i};" for i in range(len(inputs))]
        lines += [f"_mlir_ciface_forward({', '.join(['r'] + [f'd{i}' for i in range(len(inputs))])});",
                  f"for (int i = {rank} - 1; i >= 0; i--) {{ if (r[3 + i] != 1 && r[{3 + rank} + i] != n) htif_exit(4); n *= r[3 + i]; }}",
                  f'htif_puts("OUT 0 "); hex((unsigned char *)r[1] + r[2] * {size([], dtype)}, n * {size([], dtype)}); htif_putc(10);']
    else:
        lines += [f"static unsigned char o{i}[{max(1, size(*o))}] __attribute__((aligned(64)));" for i, o in enumerate(outputs)]
        args += [f"o{i}" for i in range(len(outputs))]
        lines += [f"void forward({', '.join(['void *'] * len(args)) or 'void'});", begin]
        lines += [f"for (unsigned long i = 0; i < sizeof o{i}; i++) o{i}[i] = 0xA5;" for i in range(len(outputs))]
        lines.append(f"forward({', '.join(args)});")
        lines += [f'htif_puts("OUT {i} "); hex(o{i}, {size(*o)}); htif_putc(10);' for i, o in enumerate(outputs)]
    return "\n".join(lines + ['htif_puts("DONE\\n"); htif_exit(0); return 0; }']) + "\n"


def differences(console, outputs, expected):
    bad, worst = [], 0.0
    for i, ((_, dtype), reference) in enumerate(zip(outputs, expected)):
        got = np.frombuffer(bytes.fromhex(re.search(rf"^OUT {i} ([0-9a-f]*)", console, re.M)[1]), NPD[dtype])
        want = np.array([np.nan if v is None else v for v in flat(reference)], dtype="f8" if dtype[0] == "f" else NPD[dtype])
        if got.size != want.size:
            bad.append(f"out{i}: {got.size} values, reference has {want.size}")
            continue
        same = got == want
        if dtype[0] == "f":
            with np.errstate(all="ignore"):
                error = np.abs(got.astype("f8") - want)
                same |= (np.isnan(got) & np.isnan(want)) | (error <= 1e-5 + 1e-4 * np.abs(want))
            worst = max(worst, float(np.nanmax(np.where(np.isfinite(error), error, 0.0), initial=0.0)))
        if not same.all():
            bad.append(f"out{i}[{dtype}]: {int((~same).sum())} of {same.size} values differ")
    return bad, worst


def build_and_run(case, out, res, log):
    def step(name, cmd, **kw):
        p, _ = sh(cmd, stage=name, log=log, **kw)
        if p.returncode:
            raise Fail(name, p.stderr.decode(errors="replace")[-600:])
        return p.stdout.decode(errors="replace")
    # xDSL prints a terminator's attributes before its operands and MLIR reads them after.
    text = re.sub(r"(linalg\.yield) \{[^\n]*?\} (%)", r"\1 \2", (case / "capsule.linalg.mlir").read_text())
    (out / "source.mlir").write_text(text)
    inputs, outputs = signature(text)
    dynamic = any(None in shape for shape, _ in outputs)
    returned = re.findall(r'"func\.return"\(([^)]*)\)', text)
    repeated = bool(returned) and len(set(returned[-1].split(", "))) < len(outputs)
    values = json.loads((case / "inputs.json").read_text())
    values = reals(list(values.values()) if isinstance(values, dict) else values)
    if len(values) != len(inputs):
        raise Fail("abi", f"program has {len(inputs)} inputs, case has {len(values)}")
    llvm, rt = Path(TOOLS["LLVM"]) / "bin", Path(TOOLS["RT"])
    step("mlir-opt", [llvm / "mlir-opt", out / "source.mlir", "--pass-pipeline=" + lowering(repeated, dynamic), "-o", out / "kernel.llvm.mlir"])
    res["static_rocc_insns"] = (out / "kernel.llvm.mlir").read_text().count(".insn ")
    step("translate", [llvm / "mlir-translate", "--mlir-to-llvmir", out / "kernel.llvm.mlir", "-o", out / "kernel.ll"])
    step("clang", [llvm / "clang-23", "--target=riscv64-unknown-elf", "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-O2", "-ffreestanding",
                   "-fno-builtin", "-c", out / "kernel.ll", "-o", out / "kernel.o"])
    (out / "main.c").write_text(main_c(inputs, outputs, values, dynamic))
    step("link", [TOOLS["GCC"], *CFLAGS, "-T", rt / "link.ld", "-I", rt, rt / "crt.S", out / "main.c", rt / "htif.c", rt / "libc_min.c", rt / "memref_copy.c",
                  out / "kernel.o", "-o", out / "prog.elf", "-Wl,--start-group", "-lm", "-lgcc", "-Wl,--end-group"])
    console = step("spike", [TOOLS["SPIKE"], "--isa=rv64gc", "-p1", "-m0x80000000:2147483648", out / "prog.elf"], timeout=300)
    (out / "spike.console.txt").write_text(console)
    if "DONE" not in console:
        raise Fail("spike", "no DONE")
    res["device_insns_retired"] = 0
    expected, metadata_only = references(case, len(outputs))
    if metadata_only:
        res["metadata_only"] = True
        return
    bad, res["max_abs_err"] = differences(console, outputs, expected)
    if bad:
        res["outcome"] = "wrong"
        raise Fail("compare", "; ".join(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    case, out = Path(a.case), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res = dict(case=str(case), compiled_by="merlin host", outcome="crashed", stage="init", cause="", policy_applied="host_f32")
    with open(out / "steps.log", "w") as log:
        try:
            build_and_run(case, out, res, log)
            res.update(outcome="ok", stage="compared")
        except Fail as f:
            res.update(stage=f.stage, cause=f.msg[:300])
        except Exception as e:
            res["cause"] = f"{type(e).__name__}: {e}"[:300]
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("case", "outcome", "stage", "cause")}))


if __name__ == "__main__":
    main()
