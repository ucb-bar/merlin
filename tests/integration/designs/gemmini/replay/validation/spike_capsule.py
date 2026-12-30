"""Compile a generated calibration profile or readout capsule and compare every Spike output byte."""
import argparse
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from merlin.api import prepare
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.isa import decode, decode_payload
from merlin.infra.spike_log import commit, register_writes
from merlin.verification.numerical import load_program

# The historical full-program reader predates these newer frontend annotations.
# Its input retains the complete typed SSA graph and every operation/property.
TRACE_ANNOTATIONS = {"prov.original_sites", "prov.int8_conversion", "prov.int_mm_lhs_dtype",
                     "prov.int_mm_rhs_dtype", "prov.level", "prov.transform"}


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def historical_input(text, path):
    module = ir.parse(text)
    removed = set()
    for op in module.walk():
        for name in TRACE_ANNOTATIONS.intersection(op.attributes):
            del op.attributes[name]
            removed.add(name)
    module.verify()
    path.write_text(ir.print_generic(module))
    return sorted(removed)


def run(argv, *, env=None, stdout=None):
    result = subprocess.run(argv, env=env, stdout=stdout or subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode})\n{result.stderr.decode(errors='replace')[-4000:]}")
    return result.stdout


def emit_harness(path, entry, arguments, results):
    # No reference values are linked into the ELF. The host compares the printed result bytes.
    code = ['#include <math.h>', '#include <stdio.h>',
            # The bare-metal libc lacks roundevenf; explicitly request RNE from the scalar RV64 FPU.
            'float roundevenf(float v) {',
            '  if (!isfinite(v) || fabsf(v) >= 0x1p23f) return v;',
            '  int k; __asm__("fcvt.w.s %0,%1,rne" : "=r"(k) : "f"(v));',
            '  return k == 0 ? copysignf(0.0f, v) : (float)k;', '}']
    args = []
    for i, tensor in enumerate(arguments):
        name = f"arg{i}"
        args.append(name)
        initializer = ",".join(map(str, tensor.tobytes()))
        code.append(f"_Alignas(64) static unsigned char {name}[] = {{{initializer}}};")
    for i, result in enumerate(results):
        args.append(f"out{i}")
        code.append(f"_Alignas(64) static unsigned char out{i}[{result.nbytes}];")
    code.extend([f"extern void {entry}({', '.join(['void *'] * len(args))});",
                 "extern void kernel_complete(void);", "int main(void) {"])
    # Poison each byte with a fixed marker before execution to expose unwritten outputs.
    for i, result in enumerate(results):
        code.append(f"  for (int i=0; i<{result.nbytes}; ++i) out{i}[i] = 0xa5;")
    code.append(f"  {entry}({', '.join(args)});")
    if entry == "kernel_entry":
        code.append("  kernel_complete();")
    for i, result in enumerate(results):
        code.extend([f'  printf("output{i}=");', f'  for (int j=0; j<{result.nbytes}; ++j) printf("%02x",out{i}[j]);',
                     '  puts("");'])
    path.write_text("\n".join([*code, "  return 0;", "}", ""]))


def retired(trace, design):
    """Read source register values before applying the current instruction's register writes."""
    modes = design.isa["instructions"]
    by_name = {m["id"]: m for m in modes}
    opcodes = {m["match"] & 127 for m in modes}
    register = [None] * 32
    register[0] = 0
    result = []
    with trace.open() as stream:
        for line in stream:
            record = commit(line)
            if record is None:
                continue
            priv, address, word, changes = record
            if priv == 0 and word & 127 in opcodes:
                instruction, fields = decode(modes, word)
                mode = by_name[instruction]
                item = {"pc": f"0x{address:016x}", "word": f"0x{word:08x}", "instruction": instruction}
                if mode.get("payloads"):
                    values = {role: register[fields[role]] for role in ("rs1", "rs2") if role in fields}
                    form, payload = decode_payload(mode, values)
                    item.update(form=form, payload=payload)
                result.append(item)
            for reg, value in register_writes(changes):
                if reg:
                    register[reg] = value
    if not result:
        raise ValueError("Spike trace contains no retired accelerator commands")
    return result


def check_readout(trace, region):
    binding = region["fields"]
    move, move_form, reg, field, control = binding["control"]
    scaled = "scale" in region["parameters"]
    config = None
    stores = 0
    if scaled:
        insn, form, rs, bits = binding["scale"]
        scale_word, = struct.unpack("<I", struct.pack("<f", region["parameters"]["scale"]))
    for item in trace:
        if scaled and (item["instruction"], item.get("form")) == (insn, form):
            config = item["payload"]
        if (item["instruction"], item.get("form")) != (move, move_form):
            continue
        if item["payload"][reg][field] != control:
            if scaled:
                raise ValueError("scaled capsule performed a raw readout")
            continue
        if scaled:
            if config is None or config[rs][bits] != scale_word:
                raise ValueError("retired scaled store used a different binary32 multiplier")
            if region["parameters"].get("relu"):
                _, _, rs_relu, activation, expected = binding["relu_after_narrow"]
                if config[rs_relu][activation] != expected:
                    raise ValueError("retired store lacks the selected activation")
        stores += 1
    if stores == 0:
        raise ValueError("no retired store implements the selected exit")
    return {"exit": region["exit"], "stores": stores, "scale_bits": scale_word if scaled else None}


def check_calibrated_exit(capsule, trace, region, readout, symbols, args):
    """Bind the narrowed command to the calibrated binary32 and its actual bias input in the ELF."""
    path = capsule / "calibration.json"
    receipt = json.loads(path.read_bytes())
    if receipt["schema"] != "merlin.capsule.calibrated_exit.v1" or any(
        digest(capsule / name) != receipt["files"][name]
        for name in ("program.mlir", "program.pt2", "tensors.npz", "interface.mlir")
    ):
        raise ValueError("calibration receipt does not identify these program artifacts")
    if region["parameters"] != receipt["region"]["parameters"] or (
        f"0x{readout['scale_bits']:08x}" != receipt["scales"]["multiplier_binary32_hex"]
    ):
        raise ValueError("retired multiplier differs from the independently calibrated binary32")
    index = region["parameters"]["bias_argument"]
    fields = (line.split() for line in symbols.splitlines())
    address = next((row[0] for row in fields if len(row) == 3 and row[2] == f"arg{index}"), None)
    if address is None:
        raise ValueError("ELF has no symbol for the captured bias")
    base = int(address, 16)
    size = args[index].nbytes
    insn, form, register, field, expected = region["parameters"]["preload"]
    preloads = [item for item in trace if (item["instruction"], item.get("form")) == (insn, form)
                and item["payload"][register][field] == expected]
    if not preloads or any(not (base <= item["payload"]["rs1"]["host_address"] < base + size)
                           for item in preloads):
        raise ValueError("accumulator preload did not read from the ELF's captured bias")
    return {"receipt_sha256": digest(path), "multiplier_binary32_hex": receipt["scales"]["multiplier_binary32_hex"],
            "bound_bias_argument": index, "bound_bias_address": base, "bias_preloads": len(preloads)}


def replay(capsule, directory, backend, llvm, chipyard, design):
    directory.mkdir(parents=True, exist_ok=False)
    tools = chipyard / ".conda-env/riscv-tools"
    cc = tools / "bin/riscv64-unknown-elf-gcc"
    cflags = ["-O2", "-mcmodel=medany", "-march=rv64gc", "-mabi=lp64d"]
    obj = directory / "kernel.o"
    annotations = []
    if (capsule / "bundle/bundle.json").is_file():
        bundle = capsule / "bundle"
        program, = prepare(bundle)
        source = capsule / "phase-0/program.mlir"
        if program.prepared_text != source.read_text():
            raise ValueError("phase source disagrees with the admitted bundle")
        data = load_program(bundle, program.name, io_only=True)
        args, results = data.arguments, data.goldens
        text = source.read_text()
        entry = "kernel_entry"
        annotations = historical_input(text, directory / "compiler-input.mlir")
        compiler = backend / "compiler/compiler.py"
        env = {**os.environ, "PYTHONPATH": str(backend / "compiler/compiler_library"),
               "PYTHONDONTWRITEBYTECODE": "1", "MERLIN_CLANG": str(llvm / "bin/clang"), "MERLIN_MLIR_INSTALL": str(llvm)}
        # Force the donor's content-addressed cache into a task-owned fresh directory for this replay.
        with tempfile.TemporaryDirectory() as tmp, (directory / "machine.mlir").open("wb") as emitted:
            run([sys.executable, compiler, directory / "compiler-input.mlir", "--emit-target-artifact",
                 f"--emit-command-buffer={directory/'commands.json'}"], env={**env, "TMPDIR": tmp}, stdout=emitted)
        commands = json.loads((directory / "commands.json").read_bytes())
        slots = commands["kernel_abi"]["args"]
        expected_slots = [f"arg{i}" for i in range(len(args))] + [f"output{i}" for i in range(len(results))]
        if [r["tensor"] for r in slots] != expected_slots or not commands["params"]["device_calls"]:
            raise ValueError("compiler ABI or device placement does not match the captured phase")
        run([llvm / "bin/mlir-translate", "--mlir-to-llvmir", directory/"machine.mlir", "-o", directory/"machine.ll"])
        run([llvm / "bin/clang", "--target=riscv64-unknown-elf", *cflags, "-c", directory/"machine.ll", "-o", obj])
        inputs = {"bundle_sha256": digest(bundle / "bundle.json"), "recipe_sha256": digest(bundle / "recipe.json")}
    else:
        source = capsule / "program.mlir"
        text = source.read_text()
        compiler = backend / "conversion/input_to_matrix/raw_matmul.py"
        spec = importlib.util.spec_from_file_location("input_to_matrix", compiler)
        lowering = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lowering)
        entry = "run"
        with np.load(capsule / "tensors.npz", allow_pickle=False) as values:
            args = [values[f"arg{i}"] for i in range(len([k for k in values if k.startswith("arg")]))]
            results = [values[f"out{i}"] for i in range(len([k for k in values if k.startswith("out")]))]
        (directory/"kernel.c").write_text(lowering.lower(text, design))
        run([cc, *cflags, "-I", chipyard/"generators/gemmini/software/gemmini-rocc-tests", "-c", directory/"kernel.c",
             "-o", obj])
        inputs = {"tensor_file_sha256": digest(capsule / "tensors.npz"), "torch_export_sha256": digest(capsule/"program.pt2")}
    emit_harness(directory / "harness.c", entry, args, results)
    run([cc, *cflags, directory/"harness.c", obj, "-lm", "-o", directory/"program.elf"])
    spike, extension, pk = tools/"bin/spike", tools/"lib/libgemmini.so", tools/"riscv64-unknown-elf/bin/pk"
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "commits.log"
        output = run([spike, "--log-commits", f"--log={log}", f"--extlib={extension}", "--extension=gemmini",
                      pk, directory / "program.elf"])
        trace = retired(log, design)
    regions = discover(design, text)["regions"]
    # The standalone region converter requires a complete returned cut. The whole-phase compiler's
    # placement report identifies its accumulator-typed contraction output; its float epilogue runs on the host.
    if entry == "kernel_entry":
        calls = commands["params"]["device_calls"]
        dense = [r for r in calls if any(t.endswith("xi32>") for t in r.get("output_types", ()))]
        if len(dense) != 1:
            raise ValueError("this experiment requires one accelerator accumulator cut")
        matches = [r for r in regions if not r["parameters"]]
    else:
        module = ir.parse(text)
        function = ir.entry_function(module)
        returned, = function.body.block.last_op.operands
        ops = list(function.body.block.ops)
        matches = [r for r in regions if ops[r["ops"][-1]] is returned.owner]
    region, = matches
    checks = []
    for i, golden in enumerate(results):
        prefix = f"output{i}=".encode()
        value = next((line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)), None)
        if value is None:
            raise ValueError("missing result tensor")
        observed = bytes.fromhex(value.decode())
        if observed != golden.tobytes():
            raise ValueError(f"accelerator program disagrees with result {i}")
        (directory / f"output{i}.bin").write_bytes(observed)
        checks.append({"dtype": str(golden.dtype), "shape": list(golden.shape), "elements": int(golden.size),
                       "sha256": hashlib.sha256(observed).hexdigest()})
    (directory/"retired.json").write_text(json.dumps(trace, indent=2) + "\n")
    report = {"schema": "merlin.example.spike_capsule", "comparison": "exact_bytes", "results": checks,
              **inputs, "source_sha256": digest(source), "design_sha256": design.sha256,
              "retired_commands": len(trace), "readout": check_readout(trace, region), "retired_sha256": digest(directory/"retired.json"),
              "backend_revision": run(["git", "-C", backend, "rev-parse", "HEAD"]).decode().strip(),
              "compiler_entry_sha256": digest(compiler), "removed_trace_annotations": annotations, "elf_sha256": digest(directory/"program.elf"),
              "spike_sha256": digest(spike), "extension_sha256": digest(extension), "pk_sha256": digest(pk),
              "scope": "Mixed complete quantized phase" if entry=="kernel_entry" else "Full captured operator with bound scaled exit"}
    if (capsule / "calibration.json").is_file():
        symbols = run([tools/"bin/riscv64-unknown-elf-nm", "-n", directory/"program.elf"]).decode()
        report["calibrated_exit"] = check_calibrated_exit(capsule, trace, region, report["readout"], symbols, args)
    (directory/"report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capsule", type=Path, help="Calibration profile directory or generated operator test directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", required=True, type=Path, help="Existing Gemmini MLIR OOT checkout")
    parser.add_argument("--llvm", required=True, type=Path, help="LLVM/MLIR installation")
    parser.add_argument("--chipyard", required=True, type=Path)
    parser.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[6] / "examples/designs/gemmini/spec")
    options = parser.parse_args()
    print(json.dumps(replay(options.capsule.resolve(), options.out.resolve(), options.backend.resolve(),
                            options.llvm.resolve(), options.chipyard.resolve(), load_design(options.spec)), indent=2))
