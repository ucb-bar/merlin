"""Check the pinned Exo code against an independent functional Spike commit trace."""

import argparse
import json
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, STDOUT, run
from threading import Timer

from merlin.infra.artifacts import file_sha256, write_json
from merlin.tools.cca import oracle
from merlin.tools.cca.lifting import _entry_pc, lift, load_elf, load_target

HERE = Path(__file__).resolve().parent
DESIGN = HERE.parents[4] / "examples/designs/gemmini"


def checked(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"{path.name}: SHA-256 differs from the declared provenance")
    return path


def arguments(variant, symbols):
    if variant == "matmul":
        return {"a0": 0, "a1": symbols["scale"], "a2": 0, "a3": symbols["lhs"],
                "a4": symbols["rhs"], "a5": symbols["output"]}
    return {"a0": 0, "a1": symbols["output"], "a2": symbols["bias"], "a3": symbols["input"],
            "a4": symbols["weights"], "a5": 0, "a6": symbols["scale"]}


def _trace(command, program, entry):
    """Pass the bounded trace directly to CCA. Keep no scalar commit log."""
    with Popen(command, stdout=DEVNULL, stderr=PIPE, text=True, errors="replace") as proc:
        assert proc.stderr is not None
        watchdog = Timer(60, proc.kill)
        watchdog.start()
        try:
            records = oracle.commands(proc.stderr, entry=_entry_pc(program, entry), limit=300_000)
            for _ in proc.stderr:
                pass
            if proc.wait() != 0:
                raise ValueError("the trace harness failed or timed out on functional Spike")
        finally:
            watchdog.cancel()
    return records


def verify(args):
    pins = json.loads((DESIGN / "kernels/exo.json").read_text())
    expert = pins["variants"][args.variant]
    libs = [checked(args.build / name, sha) for name, sha in pins["trace_build"].items()]
    script = checked(args.bundle / "operator-provenance/build-inputs/riscv-tests/benchmarks/common/test.ld",
                     pins["trace_linker_script_sha256"])
    upstream = checked(args.bundle / "public-reference/elf" / expert["elf"], expert["elf_sha256"])
    simulator = json.loads((DESIGN / "sims/functional.json").read_text())["options"][0]["binaries"]
    spike = checked(args.spike, simulator["spike"]["sha256"])
    extension = checked(args.extension, simulator["extension"]["sha256"])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    elf = out / "trace.elf"
    compile_trace = [args.gcc, "-march=rv64gc", "-mabi=lp64d", "-O3", "-mcmodel=medany",
                     "-fno-tree-loop-distribute-patterns", "-Wl,-Bstatic", "-nostartfiles", "-nostdlib",
                     "-T", script, HERE / "trace_exo_main.c", *libs, "-o", elf]
    if args.variant == "convolution":
        compile_trace.insert(1, "-DEXO_TRACE_CONV")
    run(compile_trace, check=True)
    command = [spike, f"--extlib={extension}", "--extension=gemmini"]
    with (out / "numerical.log").open("wb") as log:
        run([*command, upstream], stdout=log, stderr=STDOUT, check=True, timeout=90)
    numerical = (out / "numerical.log").read_text()
    if "Correct" not in numerical.splitlines():
        raise ValueError("the unchanged upstream harness did not report exact CPU agreement")
    target = load_target(DESIGN / "spec", args.facts)
    program = load_elf(elf, object_base=target.object_base)
    commands = _trace([*command, "--log-commits", elf], program, expert["entry"])
    registers = oracle.entry_registers(commands) | arguments(args.variant, program.symbols)
    lifted = lift(program, target, entry=expert["entry"], registers=registers, max_events=300_000)
    result = oracle.compare(commands, lifted)
    accelerator_trace = write_json(out / "commands.json", [row.to_json() for row in commands.commands])
    result.update(program="trace.elf", trace=accelerator_trace.name, trace_sha256=file_sha256(accelerator_trace),
                  trace_format="accelerator commands extracted from streamed functional Spike commits",
                  trace_elf_sha256=file_sha256(elf), engine_sha256=file_sha256(spike),
                  extension_sha256=file_sha256(extension), original_expert_elf_sha256=expert["elf_sha256"],
                  numerical="numerical.log", independent_cpu_output_match=True,
                  scope="Functional trace of the unchanged compiled expert archive in a reduced ABI harness.")
    receipt = write_json(out / "oracle.json", result)
    if not result["full"] or result["unknown_operands"]:
        raise ValueError(f"{receipt}: command trace or operand evidence is incomplete")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "build", "facts", "gcc", "spike", "extension", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--variant", choices=("matmul", "convolution"), default="matmul")
    print(verify(parser.parse_args()))


if __name__ == "__main__":
    main()
