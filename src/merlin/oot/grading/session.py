"""Grade an ordered session after promotion, with live state and a private framework reference."""

import os
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common.digest import sha256_file
from merlin.common.text import portable_name
from merlin.contracts import load_design
from merlin.oot.engines import Job, Outcome, select
from merlin.oot.grading import forbidden, measurement, phase, run
from merlin.oot.grading.input import design_path
from merlin.oot.repository.manifest import load
from merlin.runtime.abi import signature
from merlin.runtime.native_session import CompiledPhase, link_compiled_session, session_bindings
from merlin.runtime.toolchain import Tools, host_link_inputs
from merlin.verification.reference import storage_dtype

ENV = "MERLIN_EVALUATION_SESSION"
SCHEMA = "merlin.evaluation_session.v1"


def read_case(directory):
    """The three files are pinned as one evaluator input. Port numbers count external inputs only."""
    directory = Path(directory).resolve(strict=True)
    bundle_path, reference = directory / "bundle", directory / "oracle.npz"
    manifest = directory / "session.json"
    for path in (bundle_path, reference, manifest):
        if not path.resolve(strict=True).is_relative_to(directory):
            raise ValueError("session inputs must remain inside the evaluator directory")
    spec = measurement.read(manifest)
    if (set(spec) != {"schema", "name", "bundle_sha256", "oracle_sha256", "repeats", "inputs", "results"}
            or spec["schema"] != SCHEMA or not isinstance(spec["name"], str)
            or not spec["name"].strip("._-")
            or portable_name(spec["name"]) != spec["name"]):
        raise ValueError("invalid session declaration")
    if (sha256_file(bundle_path / "bundle.json") != spec["bundle_sha256"]
            or sha256_file(reference) != spec["oracle_sha256"]):
        raise ValueError("session bundle or oracle digest changed")
    bundle = load_bundle(bundle_path)
    initial, feedback = session_bindings(bundle)
    repeats = spec["repeats"]
    if (not isinstance(repeats, dict) or set(repeats) != {p.name for p in bundle.programs}
            or any(type(n) is not int or not 0 < n < 2**31 for n in repeats.values())):
        raise ValueError("declare a positive invocation count for every session phase")
    if not initial and not any(repeats[name] > 1 for name, _ in feedback):
        raise ValueError("session evaluation needs live inter-phase or recurrent bindings")
    ports = {(p.name, i): arg.tensor for p in bundle.programs
             for i, arg in enumerate(a for a in p.arguments if a.kind == "input")}
    constants, sequences = {}, {}
    with np.load(reference, allow_pickle=False) as arrays:
        def read(key, tensor, prefix=()):
            value = arrays[key]
            if value.shape != (*prefix, *tensor.shape) or value.dtype != np.dtype(storage_dtype(tensor.dtype)):
                raise ValueError(f"session shape or dtype mismatch for {key}")
            return value

        results = bundle.programs[-1].results
        if not results or not isinstance(spec["results"], list) or len(spec["results"]) != len(results):
            raise ValueError("session requires each final result in order")
        keys = list(spec["results"])
        if not isinstance(spec["inputs"], list):
            raise ValueError("session inputs must be a list")
        for source in spec["inputs"]:
            if (not isinstance(source, dict) or set(source) != {"phase", "port", "array", "sequence"}
                    or type(source["port"]) is not int or type(source["sequence"]) is not bool):
                raise ValueError("invalid session input")
            port = source["phase"], source["port"]
            if port not in ports or port in constants or port in sequences or port in initial:
                raise ValueError(f"unknown, duplicate or producer-bound session input {port}")
            key = source["array"]
            keys.append(key)
            if source["sequence"]:
                if port in feedback:
                    raise ValueError(f"cannot bypass session feedback at {port}")
                sequences[port] = read(key, ports[port], (repeats[port[0]],))
            else:
                constants[port] = read(key, ports[port])
        if (not all(isinstance(k, str) and k for k in keys) or len(set(keys)) != len(keys)
                or sorted(arrays.files) != sorted(keys)):
            raise ValueError("expected exactly one oracle array for each declared input and result")
        goldens = [read(k, r.tensor) for k, r in zip(spec["results"], results, strict=True)]
    return spec, bundle, dict(repeats=repeats, inputs=constants, input_sequences=sequences, goldens=goldens)


def _objects(repo, tools, bundle, compilation, verdict, design):
    """Use precisely the checked phase objects and the public argument ABI from whole-phase grading."""
    objects = []
    captured = prepare(bundle, design=load_design(design))
    for i, (program, prepared, case) in enumerate(zip(bundle.programs, captured, verdict["programs"], strict=True)):
        if program.name != case["name"] or prepared.prepared_sha256 != case["prepared_sha256"]:
            raise ValueError("session phase differs from its compile receipt")
        directory = compilation / f"phase-{i}" / "compile"
        source = directory / "input.interface.mlir"
        params = signature(source.read_text() if source.exists() else phase._forward(prepared))
        record = measurement.read(directory / "compile.json")
        artifact, _ = run._grading_artifact(directory, record, len(params), tools, repo)
        layouts, packs = run.input_layouts(directory, program)
        objects.append(CompiledPhase(program.name, artifact, params, {v.argument: v.record() for v in layouts}, packs))
    return objects


def grade(repo, directory, *, timeout_s=18000, out=None, link_only=False):
    """Link for post-freeze hardware evaluation or require an actual execution with device work."""
    if any(os.getenv(key) != "1" for key in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION")):
        raise ValueError("a linked session can only be graded in the frozen evaluator")
    from merlin.common.cache import tree_digest

    directory = Path(directory).resolve(strict=True)
    identity = tree_digest(directory)
    spec, bundle, invocation = read_case(directory)
    manifest = load(repo)
    design = design_path(manifest.target)
    tools = Tools.find(repo=repo)
    choice = select(manifest.target, fidelity="cycle-approx", design=design.parent, tools=tools)
    phase.check_runtime_evidence(choice)
    out = Path(out or run.default_out("session", 0)).resolve()
    compilation = out / "qualification"
    compiler = measurement.compiler_identity(repo)
    with measurement.claim(out):
        grading = phase.grade([str(repo)], bundle.path, fidelity="cycle-approx", compile_only=True,
                              keep=True, jobs=1, design=design, tools=tools, timeout_s=timeout_s, sandbox=True,
                              out=compilation, places=[compilation], private_inputs=(Path(directory).resolve(),))
        verdict = grading.verdict_of(0)
        if not verdict["passed"]:
            return verdict
        if (verdict["bundle_sha256"] != spec["bundle_sha256"] or not verdict["metrics"]["compile_only"]
                or measurement.compiler_identity(repo) != compiler):
            raise ValueError("session compiler or capture changed during qualification")
        phases = _objects(repo, tools, bundle, compilation, verdict, design)
        for i in range(len(phases)):
            # Each of these scratch files duplicates a full set of weights.
            for name in ("capture.bin", "forward.elf"):
                (compilation / f"phase-{i}" / name).unlink(missing_ok=True)
        linked = link_compiled_session(bundle, phases, out, tools=tools, **invocation,
                                       link_inputs=host_link_inputs(tools.profile, include_device=True))
        (out / "arguments.bin").unlink()
        policy = forbidden.load(manifest.target, design)
        if problem := forbidden.check_binary(linked.elf, policy, timeout_s=timeout_s):
            raise ValueError(f"{forbidden.CODE}: {problem}")
        digest = sha256_file(linked.elf)
        if tree_digest(directory) != identity or measurement.compiler_identity(repo) != compiler:
            raise ValueError("session input or compiler changed during linking")
        receipt = {
            "declaration": spec, "compiler_sha256": compiler, "elf_sha256": digest,
            "input_sha256": identity, "harness_sha256": sha256_file(linked.harness.source),
            "phase_sha256": list(linked.link_input_sha256),
        }
        if link_only:
            # This tier only validates the link. Never add to numerical passes or emit estimated cycles.
            result = {
                "passed": True, "advisory": True, "checks": [], "summary": "Session linked. Numerical and timing checks await FPGA.",
                "metrics": {"session": receipt, "evaluation": "pending_fpga",
                            "invocation_protocol": measurement.FIRST_PROTOCOL},
                "artifacts": [{"path": str(linked.elf), "sha256": digest, "kind": "session-link"}],
            }
            measurement.write(out / "verdict.json", result)
            return result
        outcome = Outcome(spec["name"], "session", {}, False, elf=str(linked.elf), sha256=digest)
        engine = choice.engine
        with engine.hold(label="frozen session"):
            engine.execute(tools, [Job(linked.elf, out, manifest.target, outcome)], timeout_s)
        if sha256_file(linked.elf) != digest:
            raise ValueError("linked session changed during execution")
        phase.require_device_work(outcome)
        report = run.RunReport.chosen(choice, 0, [dict(name=spec["name"], family="session")], str(out))
        report.results.append(outcome)
        result = run.verdict(report)
        result["metrics"].update(invocation_protocol=measurement.FIRST_PROTOCOL, session=receipt)
        measurement.write(out / "verdict.json", result)
        return result
