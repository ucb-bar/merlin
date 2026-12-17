"""Run two compiled projections and one strided host phase in a recurrent session ELF."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from merlin.cli import main
from merlin.compiler.frontend import open_bundle, prepare
from merlin.oot.engines import Job, Outcome, select
from merlin.runtime.abi import signature
from merlin.runtime.host_phase import compile_host
from merlin.runtime.native import _phase_input, run_host_session, run_oot_session
from merlin.runtime.native_session import CompiledPhase, link_compiled_session, read_outputs
from merlin.runtime.toolchain import Tools
from merlin.verification.numerical import load_program
from merlin.verification.reference import evaluate


@pytest.mark.parametrize("mode", ["host", "host-cli", "oot", "compiled", "rotated"])
@pytest.mark.parametrize("sequenced", [False, True])
def test_compiled_recurrent_session_uses_live_values(tmp_path, mode, sequenced):
    repository = os.environ.get("MERLIN_RUNTIME_SESSION_OOT")
    if mode == "oot" and not repository:
        pytest.skip("set MERLIN_RUNTIME_SESSION_OOT to a compatible compiler")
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
    if mode in ("compiled", "rotated"):
        assert (output / "phase-0/phase.o").is_file()
        return
    np.testing.assert_array_equal(np.load(output / "outputs.npz")["result0"], got)
    receipt = json.loads((output / "session.json").read_text())
    assert receipt["elf_sha256"]
    executor = "host" if mode == "host-cli" else mode
    assert [(p["executor"], p["repeat"]) for p in receipt["phases"]] == [
        (executor, 2 if sequenced else 1), (executor, 2), ("host", 1),
    ]
    assert "memrefCopy" in (output / "phase-2" / "compile" / "host.llvm.mlir").read_text()
