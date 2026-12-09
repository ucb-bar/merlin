"""Lower the finite FP8 capsule to a reset-entry ELF and execute its words on standalone AtlasCore."""

import argparse
import hashlib
import inspect
import os
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.isa import decode
from merlin.contracts.numerics.proof import floating_recipe
from merlin.testgen.quantization.floating import replay


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _virtual(design, capsule):
    recipe = json.loads((capsule / "recipe.json").read_text())
    mapping = recipe["mapping"]
    expected = floating_recipe(design, mapping)
    if recipe != {**(expected or {}), "mapping": mapping, "design_sha256": design.sha256}:
        raise ValueError("capsule recipe differs from the selected design")
    if recipe["tile_mnk"] != [32, 32, 32] or not recipe["transpose_weights"] or mapping != "mxu0_matmul":
        raise ValueError("this physical ABI requires the selected row-major MXU0 tile")
    program = capsule / "tests/tile" / f"{mapping}.mlir"
    module = ir.parse(program.read_text())
    module.verify()
    function = ir.entry_function(module)
    block = function.body.block
    ops = list(block.ops)
    if (len(ops) != 2 or ir.op_name(ops[0]) != f"{design.name}_tile.{mapping}"
            or tuple(ops[0].operands) != tuple(block.args) or ops[0].regions or ops[0].properties
            or set(ops[0].attributes) != {"op_name__"} or ops[1].name != "func.return"
            or tuple(ops[1].operands) != tuple(ops[0].results) or len(ops[0].results) != 1
            or [str(v.type) for v in block.args] != ["tensor<32x32xf8E4M3FN>"] * 2
            or str(ops[0].results[0].type) != "tensor<32x32xbf16>"):
        raise ValueError("expected one pure product of the two capsule input tensors")
    return mapping, program, """module {
  func.func @atlas_program() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415923200 : i64} {
    %s = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %s1, %a = "atlas.virtual_input_fp8"(%s) {index = 0 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s2, %w = "atlas.virtual_input_fp8"(%s1) {index = 1 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %v = "atlas.virtual_mxu_matmul"(%a, %w) {unit = 0 : i32} : (!atlas.virtual_fp8, !atlas.virtual_fp8) -> !atlas.virtual_bf16
    %s3 = "atlas.virtual_output_bf16"(%s2, %v) {index = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s3 : !atlas.virtual_state
  }
}
"""


def check_receipt(directory):
    """Check the saved RTL observation against the identified frontend and ELF artifacts."""
    import hashlib
    import json
    from pathlib import Path

    import numpy as np

    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    capsule = directory / report["capsule"]
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    for path, value in report["capsule_sha256"].items():
        assert digest(capsule / path) == value
    assert digest(capsule / "tests/tile" / (report["mapping"] + ".mlir")) == report["tile_sha256"]
    assert digest(directory / "source-witness.json") == report["source_witness_sha256"]
    assert digest(directory / "program.elf") == report["elf_sha256"]
    words = (directory / "program.text.bin").read_bytes()[:4*report["words"]]
    assert hashlib.sha256(words).hexdigest() == report["words_sha256"]
    with np.load(capsule / "tensors.npz", allow_pickle=False) as data:
        expected = data["result_bf16"]
        assert expected.size == report["checked_result_words"]
        assert (directory / "readback.bf16le").read_bytes() == expected.astype("<u2").tobytes()
    assert report["halted"] and report["inputs_and_guard_preserved"]


def run(*command):
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout


def lower_tile(design, capsule, out, atlas_bin, *, pipeline):
    """Bind the captured recurrence to the generated tile, then compile its physical ABI."""
    mapping, tile, source = _virtual(design, capsule)
    module = ir.parse((capsule / "program.mlir").read_text())
    module.verify()
    candidates = discover(design, module)
    matches = [c for c in candidates.get("conditional_candidates", ()) if c["mapping"] == mapping]
    if len(matches) != 1:
        raise ValueError("expected one source recurrence matching the virtual tile")
    witness, = matches
    ops = list(ir.entry_function(module).body.block.ops)
    if list(ops[-1].operands) != [ops[i].results[0] for i in [*witness["operand_ops"], witness["root"]]]:
        raise ValueError("capsule outputs must expose the two actual source operands and their ordered product")
    out.mkdir(parents=True, exist_ok=False)
    (out / "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (out / "source-witness.json").write_text(json.dumps(witness, indent=2) + "\n")
    virtual = out / "virtual.mlir"
    virtual.write_text(source)
    opt = atlas_bin / "atlas-opt"
    emitter = atlas_bin / "atlas-emit"
    machine = out / "machine.mlir"
    machine.write_text(run(opt, *pipeline, virtual))
    run(opt, "--verify-atlas-generated-schedule", "--verify-atlas-machine-stream", machine, "-o", "/dev/null")
    words = [int(v, 16) for v in run(emitter, machine).splitlines()]
    decoded = [decode(design.isa["instructions"], w) for w in words]
    bindings = design.software["mappings"][mapping]["stages"]
    stages = {x["role"]: x["instruction"] for x in bindings}
    active_stages = [name for name, fields in decoded if name in stages.values()]
    if active_stages != [stages["load_weights"], stages["first_product"], stages["readout"]]:
        raise ValueError("physical stream disagrees with the declared weight/product/readout protocol")
    (out / "decoded.json").write_text(json.dumps(decoded, indent=2) + "\n")
    return mapping, tile, words, active_stages


def execute(design, capsule, out, *, atlas_bin, llvm_bin, linker, core, state):
    from mlc.backends import cosim_atlas

    replay(capsule)
    mapping, tile, words, active_stages = lower_tile(
        design, capsule, out, atlas_bin, pipeline=["--verify-atlas-virtual-stream", "--lower-atlas-virtual-to-machine"])
    opt, emitter = atlas_bin / "atlas-opt", atlas_bin / "atlas-emit"
    machine = out / "machine.mlir"
    llvm = out / "program.llvm.mlir"
    ll = out / "program.ll"
    obj, elf = out / "program.o", out / "program.elf"
    llvm.write_text(run(opt, "--convert-atlas-to-llvm", machine))
    ll.write_text(run(llvm_bin / "mlir-translate", "--mlir-to-llvmir", llvm))
    run(llvm_bin / "llc", "-mtriple=riscv32-unknown-elf", "-mattr=-c", "-filetype=obj", ll, "-o", obj)
    run(linker, "-m", "elf32lriscv", "--no-relax", "-Ttext=0", "-e", "atlas_program", "-o", elf, obj)
    binary = out / "program.text.bin"
    run(llvm_bin / "llvm-objcopy", "--dump-section", f".text={binary}", elf)
    expected = struct.pack(f"<{len(words)}I", *words)
    if not binary.read_bytes().startswith(expected):
        raise ValueError("linked reset-entry instruction bytes differ from the checked machine stream")
    with np.load(capsule / "tensors.npz", allow_pickle=False) as data:
        a, w = (data[n].tobytes() for n in ("lhs_fp8", "rhs_fp8"))
        expected_output = data["result_bf16"]
    address, stride = 0x90000000, 0x800
    guard = b"\x5a" * 64
    preloads = [(address, a), (address+stride, w), (address+2*stride, b"\xa5"*2048), (address+3*stride, guard)]
    linked_words = struct.unpack_from(f"<{len(words)}I", binary.read_bytes())
    result = cosim_atlas.run_program(core, state, linked_words, preload=preloads, max_cycles=20000,
                                     halt_signal="scalar/halt_now")
    if not result.halted or any(result.slave.captured(addr, len(value)) != value
                                for addr, value in (preloads[0], preloads[1], preloads[3])):
        raise ValueError("machine execution failed to halt or clobbered input/guard memory")
    raw = result.slave.captured(address+2*stride, 2048)
    observed = np.frombuffer(raw, dtype="<u2").reshape(2,32,16).transpose(1,0,2).reshape(32,32)
    np.testing.assert_array_equal(observed, expected_output, strict=True)
    (out / "readback.bf16le").write_bytes(observed.tobytes())
    report = {"capsule": os.path.relpath(capsule.resolve(), out.resolve()), "mapping": mapping, "design_sha256": design.sha256, "tile_sha256": _sha(tile),
              "capsule_sha256": {p: _sha(capsule / p) for p in ("program.pt2", "program.mlir", "tensors.npz")},
              "core_sha256": _sha(core), "state_sha256": _sha(state), "elf_sha256": _sha(elf),
              "source_witness_sha256": _sha(out / "source-witness.json"),
              "tool_sha256": {"atlas-opt": _sha(opt), "atlas-emit": _sha(emitter)},
              "words_sha256": hashlib.sha256(expected).hexdigest(), "words": len(words), "decoded_stages": active_stages,
              "machine_execution": "standalone RTL-linked AtlasCore ARC", "halted": True,
              "cycles_to_halt": result.cycles, "read_beats": result.reads, "write_beats": result.writes,
              "checked_result_words": int(expected_output.size), "inputs_and_guard_preserved": True}
    (out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    check_receipt(out)
    (out / "test_machine_receipt.py").write_text(
        inspect.getsource(check_receipt) + "\n\ndef test_machine_receipt():\n"
        "    from pathlib import Path\n    check_receipt(Path(__file__).parent)\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "capsule", "out"):
        parser.add_argument(name, type=Path)
    for name in ("atlas-bin", "llvm-bin", "linker", "core", "state"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = vars(parser.parse_args())
    design = load_design(args.pop("spec"))
    print(json.dumps(execute(design, **args), indent=2))
