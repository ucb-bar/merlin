"""Run two compiled projections and one strided host phase in a recurrent session ELF."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.cli import main
from merlin.common.digest import canonical_sha256, sha256_file
from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.schedule import program as schedule
from merlin.oot.engines import Job, Outcome, select
from merlin.oot.repository.scaffold import create
from merlin.runtime.abi import signature
from merlin.runtime.host_phase import compile_host
from merlin.runtime.native import _phase_input, run_host_session, run_oot_session
from merlin.runtime.native_session import CompiledPhase, link_compiled_session, read_outputs
from merlin.runtime.toolchain import Tools
from merlin.verification.numerical import load_program
from merlin.verification.reference import evaluate


@pytest.mark.parametrize("mode", ["host", "host-cli", "oot", "compiled", "rotated"])
@pytest.mark.parametrize("sequenced", [False, True])
def test_compiled_recurrent_session_uses_live_values(tmp_path, mode, sequenced, monkeypatch):
    repository = os.environ.get("MERLIN_RUNTIME_SESSION_OOT")
    if mode == "oot" and not repository:
        pytest.skip("set MERLIN_RUNTIME_SESSION_OOT to a compiler repository that compiles tests/fixtures/frontend/session-int8")
    if mode != "oot" and os.environ.get("MERLIN_RUNTIME_TEST_HOST") != "1":
        pytest.skip("set MERLIN_RUNTIME_TEST_HOST=1 when upstream MLIR, Spike and the RV64 toolchain are available")
    bundle = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "session-int8"
    output = tmp_path / "session"
    seed = np.full((2, 8), 1.75, dtype=np.float32)
    step_count = 3 if mode == "rotated" and sequenced else 2
    options = {"repeats": {"step": step_count}, "inputs": {("step", 1): seed},
               "engine": os.environ.get("MERLIN_RUNTIME_ENGINE", "spike")}
    encode, step, head = prepare(open_bundle(bundle))
    context, = evaluate(encode.module, load_program(bundle, "encode", io_only=True).arguments)
    if sequenced:
        # Keep feedback on "step". Supply two distinct inputs to the real
        # encode phase and check that its final invocation feeds the consumer.
        original, = load_program(bundle, "encode", io_only=True).arguments[-1:]
        changed = original + np.asarray(0.5, dtype=original.dtype)
        options["repeats"]["encode"] = 2
        options["input_sequences"] = {("encode", 0): np.stack((original, changed))}
        args = load_program(bundle, "encode", io_only=True).arguments
        args[-1] = changed
        context, = evaluate(encode.module, args)
    if mode in ("host", "host-cli"):
        design = bundle.parents[3] / "examples/designs/gemmini/spec"
        if mode == "host-cli":
            initial = tmp_path / "initial.npy"
            np.save(initial, seed)
            arguments = ["runtime", "run-host", str(bundle), "--out", str(output), "--design", str(design),
                         "--engine", options["engine"], "--repeat", f"step={step_count}",
                         "--input", f"step:1={initial}"]
            if sequenced:
                sequence = tmp_path / "sequence.npy"
                np.save(sequence, options["input_sequences"]["encode", 0])
                arguments.extend(["--repeat", "encode=2", "--input-sequence", f"encode:0={sequence}"])
            assert main(arguments) == 0
            with np.load(output / "outputs.npz", allow_pickle=False) as saved:
                got = saved["result0"]
        else:
            (got,) = run_host_session(bundle, output, design=design, **options)
    elif mode in ("compiled", "rotated"):
        tools = Tools.find()
        phases = []
        for program in (encode, step, head):
            directory = tmp_path / program.name
            directory.mkdir()
            source = directory / "source.mlir"
            text, _ = _phase_input(program.module, source)
            parameters = signature(text)
            artifact = compile_host(source, directory, len(parameters), 60, profile=tools.profile)
            phases.append(CompiledPhase(program.name, artifact, parameters))
        # Exercises raw object inputs and a live recurrent call inside the far layout.
        linked = link_compiled_session(bundle, phases, output, tools=tools, repeats=options["repeats"],
                                       inputs=options["inputs"], input_sequences=options.get("input_sequences"),
                                       argument_layout="far" if sequenced else "near", rotate_feedback=mode == "rotated")
        assert linked.harness.far_arguments == sequenced
        assert len(linked.harness.feedback_rotations) == int(mode == "rotated")
        design = bundle.parents[3] / "examples/designs/gemmini"
        choice = select("gemmini", engine=options["engine"], tools=tools, design=design)
        outcome = Outcome("session", "session", {}, False)
        assert choice.engine_build["pinned"]
        with choice.engine.hold(label="compiled session test"):
            choice.engine.execute(tools, [Job(linked.elf, output, "gemmini", outcome)], 30)
        assert outcome.passed, outcome.detail
        (got,) = read_outputs(output / f"{choice.engine.name}.log", open_bundle(bundle).program("head"))
    else:
        (got,) = run_oot_session(repository, bundle, output, **options)
    args = load_program(bundle, "step", io_only=True).arguments
    args[-2:] = [context, seed]
    for _ in range(step_count):
        want, = evaluate(step.module, args)
        args[-1] = want
    want, = evaluate(head.module, [want])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    if mode == "oot" and options["engine"] == "spike-timing":
        from merlin.oot.grading import session

        private = tmp_path / "evaluator"
        shutil.copytree(bundle, private / "bundle")
        arrays = {"seed": seed, "expected": want}
        ports = [dict(phase="step", port=1, array="seed", sequence=False)]
        counts = dict(encode=1, step=step_count, head=1)
        if sequenced:
            counts["encode"] = 2
            arrays["sequence"] = options["input_sequences"][("encode", 0)]
            ports.append(dict(phase="encode", port=0, array="sequence", sequence=True))
        np.savez(private / "oracle.npz", **arrays)
        declaration = dict(schema=session.SCHEMA, name="recurrent", repeats=counts,
                           bundle_sha256=sha256_file(bundle / "bundle.json"),
                           oracle_sha256=sha256_file(private / "oracle.npz"), inputs=ports, results=["expected"])
        (private / "session.json").write_text(json.dumps(declaration))
        monkeypatch.setenv("MERLIN_FINAL", "1")
        monkeypatch.setenv("MERLIN_FROZEN_EVALUATION", "1")
        graded = session.grade(Path(repository), private, out=tmp_path / "grade", timeout_s=90)
        assert graded["passed"], graded["checks"]
        assert graded["metrics"]["session"]["declaration"] == declaration
        assert graded["metrics"]["session"]["elf_sha256"] == sha256_file(tmp_path / "grade/session.elf")
    if mode in ("compiled", "rotated"):
        assert (output / "phase-0/phase.o").is_file()
        if mode == "compiled":
            # Replay the same objects with the comparison inside the ELF.
            # A deliberately wrong oracle must affect the engine verdict.
            for name, golden in (("correct", want), ("wrong", -want - 1)):
                directory = tmp_path / name
                checked = link_compiled_session(
                    bundle, phases, directory, tools=tools, repeats=options["repeats"], inputs=options["inputs"],
                    input_sequences=options.get("input_sequences"), goldens=[golden],
                    argument_layout="far" if sequenced else "near",
                )
                result = Outcome("session", "session", {}, False)
                with choice.engine.hold(label="checked session test"):
                    choice.engine.execute(tools, [Job(checked.elf, directory, "gemmini", result)], 30)
                assert result.passed == (name == "correct"), result.detail
                if not result.passed:
                    assert "first mismatch:" in (directory / f"{choice.engine.name}.log").read_text()
        return
    np.testing.assert_array_equal(np.load(output / "outputs.npz")["result0"], got)
    receipt = json.loads((output / "session.json").read_text())
    assert receipt["elf_sha256"]
    executor = "host" if mode == "host-cli" else mode
    assert [(p["executor"], p["repeat"]) for p in receipt["phases"]] == [
        (executor, 2 if sequenced else 1), (executor, 2), ("host", 1),
    ]
    assert receipt["engine_build"]["pinned"]

    def checked_path(artifact):
        path = Path(artifact["path"])
        assert not path.is_absolute() and ".." not in path.parts
        assert sha256_file(output / path) == artifact["sha256"]
        return output / path

    assembly = json.loads(checked_path(receipt["assembly"]).read_text())
    assert assembly["schema"] == "merlin.runtime.native_session_assembly.v1"
    assert checked_path(assembly["elf"]) == output / "session.elf"
    assert assembly["elf"]["sha256"] == receipt["elf_sha256"]
    assert receipt["program"]["format"] == "elf" and receipt["program"]["abi"] == "merlin.c"
    assert checked_path(receipt["program"]).samefile(output / "session.elf")
    for key in ("harness", "argument_data", "argument_assembly"):
        checked_path(assembly[key])
    capture = open_bundle(bundle)
    assert assembly["bundle_manifest_sha256"] == canonical_sha256(capture.manifest)
    assert assembly["initial_bindings"] == [capture.bindings[0], capture.bindings[2]]
    assert assembly["feedback_bindings"] == capture.bindings[1:2]
    assert assembly["input_overrides"] == [{"program": "step", "input": 1}]
    assert len(assembly["input_sequences"]) == int(sequenced)
    assert assembly["readback"] == {"phase": "head", "invocation": 0, "result_ports": [0]}
    assert [(row["name"], row["placement"], row["repeat"]) for row in assembly["phases"]] == [
        (row["name"], row["executor"], row["repeat"]) for row in receipt["phases"]
    ]
    for i, (row, program) in enumerate(zip(assembly["phases"], capture.programs, strict=True)):
        source = checked_path(row["native_input"]).read_text()
        assert row["symbol"] == f"merlin_phase_{i}"
        assert row["argument_kinds"] == [arg.kind for arg in program.arguments]
        assert [(port["element"], tuple(port["shape"]), port["output"]) for port in row["parameters"]] == [
            (port.element, port.shape, port.output) for port in signature(source)
        ]
        for field in ("compile_record", "link_input", "linked_object"):
            checked_path(row[field])
        assert row["linked_object"]["path"] == f"phase-{i}/phase.o"
        if "program_schedule" in row:
            bound = schedule.read(checked_path(row["program_schedule"]).read_text(), ir.parse(source))
            assert bool(bound.dispatch_symbols) == (row["placement"] == "oot")
        if row["placement"] == "oot":
            checked_path(row["pass_provenance"])
    if mode == "oot" and (output / "phase-0/context.json").is_file():
        assert "program_schedule" in assembly["phases"][0]
    if receipt["timing"] is not None:
        timing = receipt["timing"]
        assert timing["scope"] == "whole session"
        assert timing["counter_window"]["elf_sha256"] == assembly["elf"]["sha256"]
        assert (timing["target_commands"].get("compute_ws", 0) > 0) == (mode == "oot")
    assert "memrefCopy" in (output / "phase-2" / "compile" / "host.llvm.mlir").read_text()


def test_prepared_host_fallback_links_buffer_deallocation(tmp_path):
    if os.environ.get("MERLIN_RUNTIME_TEST_HOST") != "1":
        pytest.skip("set MERLIN_RUNTIME_TEST_HOST=1 when upstream MLIR, Spike and the RV64 toolchain are available")
    from tests.unit.compiler.schedule.test_program_schedule import LOOP

    bundle = tmp_path / "bundle"
    phase = bundle / "forward"
    phase.mkdir(parents=True)
    (phase / "model.mlir").write_text(LOOP)
    rng = np.random.default_rng(205)
    lhs, rhs = [rng.integers(-7, 8, (16, 16), dtype=np.int8) for _ in range(2)]
    values = (lhs, rhs, np.array([5], dtype=np.int32), np.array([37], dtype=np.int32))
    dot = lhs.astype(np.int32) @ rhs.astype(np.int32)
    want = np.array([37 + dot[:5:2, 0].sum()], dtype=np.int32)
    arguments = []
    for index, value in enumerate(values):
        key = f"arg{index}"
        arguments.append({"index": index, "key": key, "name": key, "kind": "input", "shape": list(value.shape),
                          "dtype": "i8" if value.dtype == np.int8 else "i32", "source": "inputs.npz"})
    np.savez(phase / "inputs.npz", **{f"arg{i}": value for i, value in enumerate(values)})
    np.savez(phase / "outputs.npz", out0=want)
    files = {path.name: {"sha256": sha256_file(path)} for path in phase.iterdir()}
    manifest = {"schema": "m2m.bundle", "format": "as_authored", "workload": {"name": "prepared_host_loop"},
                "programs": [{"name": "forward", "dir": "forward", "entry": "forward",
                              "census": {"integer_contractions": 1}, "arguments": arguments, "files": files,
                              "results": [{"dtype": "i32", "shape": [1], "key": "out0", "golden": "outputs.npz"}]}]}
    (bundle / "bundle.json").write_text(json.dumps(manifest))

    repository = tmp_path / "prepared"
    create(repository, target="gemmini", flavor="xdsl", levels=["tile"])
    design = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    out = tmp_path / "prepared-session"
    (actual,) = run_oot_session(repository, bundle, out, design=design, engine="spike")
    np.testing.assert_array_equal(actual, want)
    receipt = json.loads((out / "session.json").read_text())
    assert receipt["phases"][0]["executor"] == "host"
    assert not (out / "phase-0/compile/pass-provenance.json").exists()
    assert "llvm.call @free" in (out / "phase-0/compile/host.llvm.mlir").read_text()
