"""Run two compiled projections and one strided host phase in a recurrent session ELF."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import open_bundle, prepare
from merlin.runtime.native import run_oot_session
from merlin.verification.numerical import load_program
from merlin.verification.reference import evaluate


@pytest.mark.skipif(not os.environ.get("MERLIN_RUNTIME_SESSION_OOT"), reason="set MERLIN_RUNTIME_SESSION_OOT to a compatible compiler")
def test_compiled_recurrent_session_uses_live_values(tmp_path):
    bundle = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "session-int8"
    output = tmp_path / "session"
    seed = np.full((2, 8), 1.75, dtype=np.float32)
    (got,) = run_oot_session(os.environ["MERLIN_RUNTIME_SESSION_OOT"], bundle, output, repeats={"step": 2},
                             inputs={("step", 1): seed}, engine=os.environ.get("MERLIN_RUNTIME_ENGINE", "spike"))
    encode, step, head = prepare(open_bundle(bundle))
    context, = evaluate(encode.module, load_program(bundle, "encode", io_only=True).arguments)
    args = load_program(bundle, "step", io_only=True).arguments
    args[-2:] = [context, seed]
    for _ in range(2):
        want, = evaluate(step.module, args)
        args[-1] = want
    want, = evaluate(head.module, [want])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.load(output / "outputs.npz")["result0"], got)
    receipt = json.loads((output / "session.json").read_text())
    assert receipt["elf_sha256"]
    assert [(p["executor"], p["repeat"]) for p in receipt["phases"]] == [("oot", 1), ("oot", 2), ("host", 1)]
    assert "memrefCopy" in (output / "phase-2" / "compile" / "host.llvm.mlir").read_text()
