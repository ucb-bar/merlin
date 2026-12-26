"""Replay a self-checking RV64 harness on the selected runtime engines."""

import json
import time
import numpy as np
from pathlib import Path
from shutil import copy2

from merlin.common import cache
from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.oot.engines import Job, Outcome, select


def placed_call_sequence(placed, source, arguments, symbols):
    """Derive native call multiplicity and order from the placed reference execution."""
    from merlin.common.digest import canonical_sha256, sha256_bytes
    from merlin.verification.reference import evaluate, storage_dtype
    from .abi import signature

    params = [param for param in signature(source) if not param.output]
    if len(arguments) != len(params):
        raise ValueError("trace input count differs from the placed ABI")
    inputs = []
    for value, param in zip(arguments, params, strict=True):
        array = np.asarray(value)
        dtype = np.dtype(storage_dtype(param.element))
        if array.dtype.kind == "V" and dtype.kind == "V" and array.dtype.itemsize == dtype.itemsize:
            # NPZ represents extension dtypes as plain void scalars.
            array = array.view(dtype)
        if tuple(array.shape) != param.shape or array.dtype != dtype:
            raise ValueError(f"trace input {param.name} differs from the placed ABI")
        inputs.append(array)

    called = []

    def observe(call):
        if (symbol := symbols.get(call.callee.root_reference.data)) is not None:
            called.append(symbol)

    evaluate(placed.module, inputs, observe_placed=observe)
    digest = canonical_sha256([
        {"shape": value.shape, "element": str(value.dtype), "sha256": sha256_bytes(value.tobytes())}
        for value in inputs
    ])
    return called, digest


def replay_elf(elf, target, engines, out, *, sha256=None, design=None, tools=None, timeout_s=120):
    """Run identical ELF bytes on every named engine and retain each receipt.

    The ELF must report its result using Merlin's numerical harness protocol.
    The functional engine supplies a correctness result without a cycle measurement.
    """
    elf = Path(elf).resolve(strict=True)
    out = Path(out).resolve()
    names = tuple(engines)
    if not names or len(set(names)) != len(names):
        raise ValueError("select distinct simulator engines")
    digest = sha256_file(elf)
    if sha256 is not None and digest != sha256:
        raise ValueError("ELF hash differs from the expected artifact")
    choices = [select(target, engine=name, tools=tools, design=design) for name in names]
    out.mkdir(parents=True, exist_ok=False)
    stored = cache.store(elf) if elf.stat().st_size >= cache.LINK_MIN else None
    if stored is not None and stored.name != digest:
        raise ValueError("ELF bytes changed while preparing the replay")
    results = []
    for choice in choices:
        engine = choice.engine
        destination = out / engine.name
        destination.mkdir()
        executable = destination / elf.name
        if stored is None:
            copy2(elf, executable)
        else:
            cache.link(stored, executable)
        if sha256_file(executable) != digest:
            raise ValueError("ELF bytes changed while preparing the replay")
        outcome = Outcome(elf.stem, "", {}, False)
        with engine.hold(label=f"ELF replay: {elf.name}"):
            start = time.monotonic()
            engine.execute(tools, [Job(executable, destination, target, outcome)], timeout_s)
            elapsed = time.monotonic() - start
        results.append({
            "engine": engine.name, "fidelity": engine.fidelity, "passed": outcome.passed,
            "execution_seconds": elapsed,
            "timed_cycles": None if engine.fidelity == "functional" else outcome.cycles,
            "detail": outcome.detail, "engine_build": choice.engine_build, "profile": outcome.profile,
        })
    report = {"elf_sha256": digest, "runs": results}
    write_pretty_json(out / "elf-replay.json", report)
    return report


def trace_grouped_elf(elf, source, compiled, *, sha256, design, tools, engine=None, isa=None, sims=None,
                      arguments=None, timeout_s=120):
    """Observe the checked groups in a pinned self-checking ELF's first counter window.

    The result identifies executed words, register operands and fences. A target
    verifier must compare them to the source-bound lowering and storage rules.
    Conditional groups require the exact arguments embedded by the caller.
    Those arguments independently determine the expected calls, including none.
    """
    import subprocess

    from merlin.compiler.schedule.program import dispatch_steps
    from merlin.contracts import load_design
    from merlin.oot.engines.drivers.annotated_spike import OBJDUMP, counter_window
    from merlin.oot.grading.dispatch_trace import replay
    from merlin.oot.repository.driver import COMPILE_SCHEMA, check_grouped_record
    from merlin.oot.placement import PlacedProgram

    elf = Path(elf).resolve(strict=True)
    root = Path(compiled).resolve(strict=True)
    if sha256_file(elf) != sha256:
        raise ValueError("ELF hash differs from the expected artifact")

    def read_stage(name):
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("a grouped compile stage must be inside its build directory")
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("a grouped compile stage must be inside its build directory")
        return path.read_text()

    record = json.loads(read_stage("compile.json"))
    receipt = read_stage("program-schedule-lowering.json")
    proof = json.loads(receipt)
    if (record.get("schema") != COMPILE_SCHEMA or record.get("abi") != "merlin.c"
            or proof.get("schema") != "merlin.oot.grouped_program_lowering.v1"):
        raise ValueError("expected a checked grouped compile record and its canonical ABI receipt")
    spec = load_design(design)
    final, = [stage["ir"] for stage in record["stages"] if stage["level"] == "llvm"]
    source_text = Path(source).read_text()
    checked, _ = check_grouped_record(record, spec, source_text,
                                      read_stage(record["host_graph"]), read_stage(final))
    if json.loads(json.dumps(checked)) != proof:
        raise ValueError("grouped ABI receipt differs from the current source and compile stages")

    placed = PlacedProgram(source_text, spec)
    steps = tuple(dispatch_steps(placed.schedule.record()))
    conditional = any("path" in steps[i] for group in checked["groups"] for i in group["indices"])
    if conditional and arguments is None:
        raise ValueError("conditional group trace requires the exact harness arguments")
    expected = None
    if conditional:
        anchors = {steps[group["indices"][0]]["callee"]: group["symbol"] for group in checked["groups"]}
        expected, input_identity = placed_call_sequence(placed, source_text, arguments, anchors)

    choice = select(spec.name, engine=engine, tools=tools, sims=sims)
    result = subprocess.run([tools.bin / OBJDUMP, "-d", "--no-show-raw-insn", elf], check=True,
                            capture_output=True, text=True, timeout=timeout_s)
    scope = counter_window(result.stdout) | {"elf_sha256": sha256, "occurrence": 0}
    outcome = Outcome(elf.stem, "grouped", {}, False, elf=str(elf), sha256=sha256)
    calls = replay(outcome, scope, checked["groups"], tools, spec.name, design,
                   timeout=timeout_s, choice=choice, isa=isa, expected=expected, ordered=True)
    if any(not any(word is not None for _, word, _, _ in events) for _, _, events in calls):
        raise ValueError("a grouped call executed no accelerator instruction")
    return {"schema": "merlin.runtime.grouped_command_trace.v1", "scope": scope,
            "observation": "pinned_functional_spike_commit_log", "source_sha256": sha256_text(source_text),
            "program_schedule_lowering_sha256": sha256_text(receipt), "engine": choice.engine.name,
            "engine_build": choice.engine_build, "isa": isa,
            **({"expected_symbols": expected, "reference_inputs_sha256": input_identity}
               if expected is not None else {}),
            "calls": [
                {"symbol": symbol, "arguments": arguments, "commands": [
                    {"pc": pc, "word": word, "rs1": rs1, "rs2": rs2} if word is not None else {"pc": pc, "fence": True}
                    for pc, word, rs1, rs2 in events
                ]}
                for symbol, arguments, events in calls
            ]}
