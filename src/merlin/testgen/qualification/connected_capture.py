"""Run a captured FP32 model on the host, phase by phase, and check every output against the capture."""

import json
import sys
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.compiler.frontend.bundle import open_bundle
from merlin.compiler.frontend.prepare import prepare_program
from merlin.verification import native, reference
from merlin.verification.numerical import FloatPolicy, compare, load_program


def connect(record, arguments, bindings, results, *, feedback=False):
    """Replace only dynamic inputs, preserving the parameter order in the compiled signature."""
    indices = [i for i, row in enumerate(record["arguments"]) if row["kind"] == "input"]
    written = set()
    for edge in bindings:
        src, dst = edge["from"], edge["to"]
        if dst["program"] != record["name"] or (src["program"] == record["name"]) != feedback:
            continue
        ordinal = dst["input"]
        if type(ordinal) is not int or not 0 <= ordinal < len(indices) or ordinal in written:
            raise ValueError("invalid or multiply bound dynamic input")
        written.add(ordinal)
        values = results.get(src["program"], ())
        index = src["result"]
        if type(index) is not int or not 0 <= index < len(values):
            raise ValueError("missing producer result in execution order")
        value = values[index]
        prior = arguments[indices[ordinal]]
        if prior.shape != value.shape or prior.dtype != value.dtype:
            raise ValueError("producer and consumer tensor types differ")
        arguments[indices[ordinal]] = value
    return len(written)


def replay(path: Path, directory: Path) -> dict:
    bundle = open_bundle(path)
    if bundle.format != "fp32":
        raise ValueError("this example checks floating captures only")
    directory.mkdir(parents=True, exist_ok=False)
    results, phases = {}, {}
    edges = [*bundle.bindings, *bundle.feedback_bindings]
    for program in bundle.programs:
        name = program.name
        source = prepare_program(program, bundle.format)
        data = load_program(bundle.path, name, io_only=True)
        count = connect(program.record, data.arguments, edges, results)
        compiled = native.compile_program(source.prepared_text, directory / name, name=name)
        outputs, _ = native.execute(compiled, data.arguments, repeats=1)
        results[name] = outputs
        rows = [compare(a, b, FloatPolicy()) for a, b in zip(outputs, data.goldens, strict=True)]
        phases[name] = {"live_inputs": count, "outputs": rows, "ok": bool(rows) and all(r["ok"] for r in rows)}
        # The capture has a golden for the first invocation only. Keep its
        # outputs for downstream phases. Test recurrence in a separate fork.
        args = data.arguments.copy()
        feedback = connect(program.record, args, edges, results, feedback=True)
        if feedback:
            expected = reference.evaluate(reference.parse(source.received_text), args)
            actual, _ = native.execute(compiled, args, repeats=1)
            second = [compare(a, b, FloatPolicy()) for a, b in zip(actual, expected, strict=True)]
            phases[name].update(feedback_inputs=feedback, second_outputs=second)
            phases[name]["ok"] &= bool(second) and all(r["ok"] for r in second)
    if sum(row["live_inputs"] + row.get("feedback_inputs", 0) for row in phases.values()) != len(edges):
        raise ValueError("session contains unconsumed edges")
    return {"workload": bundle.workload, "manifest_sha256": sha256_file(bundle.path / "bundle.json"),
            "execution": "native_cpu_one_invocation_per_phase", "feedback_unexecuted": [],
            "phases": phases, "ok": bool(phases) and all(row["ok"] for row in phases.values())}


if __name__ == "__main__":
    report = replay(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(report, indent=2))
    sys.exit(int(not report["ok"]))
