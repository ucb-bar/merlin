"""Single-rounding and live-state controls for the standalone SIMT profile."""

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.hardware.lanes import Activity
from merlin.contracts.kernels import kernels
from merlin.testgen.qualification.indexed import evaluate, evaluate_lanes


def test_live_rounding_and_masked_fma():
    design = load_design("examples/designs/muon/spec")
    static, dynamic = (k.equation for k in kernels(design) if k.equation.op == "fma")
    n, = static.output.tensor.shape
    ulp = 2.0 ** -23
    args = tuple(np.resize(np.array(v, np.float32), n) for v in (
        [1 + ulp, 1, -1, -0.0], [1 - ulp, 1, 1, 2], [-1, ulp / 2, -ulp / 2, -0.0],
    ))
    a, b, c = args
    exact = evaluate(static, args)
    assert exact[0] == -(ulp ** 2) and (a * b + c)[0] == 0
    assert exact.view(np.uint32)[3] == 0x80000000
    for mode, (pos, neg) in enumerate([(0, 0), (0, 0), (0, 1), (1, 0), (1, 1)]):
        words = evaluate(dynamic, args, rounding=mode).view(np.uint32)
        assert tuple(words[1:3]) == (0x3F800000 + pos, 0xBF800000 + neg)
    for mode in (None, 5, True):
        with pytest.raises(ValueError, match="live"):
            evaluate(dynamic, args, rounding=mode)
    with pytest.raises(ValueError, match="static"):
        evaluate(static, args, rounding=0)
    prior = np.full(n, 0x7FA01234, np.uint32).view(np.float32)
    a[1:] = prior[1:]
    updated = evaluate_lanes(static, args, prior, Activity(n, 1))
    assert updated[0] == exact[0] and updated[1:].tobytes() == prior[1:].tobytes()
    with pytest.raises(ValueError, match="finite"):
        evaluate(static, args)


def test_fma_match_requires_explicit_rounding(tmp_path):
    pytest.importorskip("m2m.api")
    from merlin.compiler.discovery import discover
    from merlin.testgen.support.fused import generate_fused

    design = load_design("examples/designs/muon/spec")
    fixed, dynamic = generate_fused(tmp_path, design)
    assert fixed["status"] == "checked_mlir" and dynamic["status"] == "requires_live_rounding"
    text = (tmp_path / fixed["directory"] / "program.mlir").read_text()
    matches = discover(design, text)["indexed_candidates"]["matches"]
    assert [row["mapping"] for row in matches] == ["fmadd_s"]
    for other in ("math.fma %x, %y, %z fastmath<fast> : f32",
                  "arith.mulf %x, %y : f32\n      %sum = arith.addf %fused, %z : f32"):
        changed = text.replace("math.fma %x, %y, %z : f32", other)
        if "%sum" in changed:
            changed = changed.replace("yield %fused", "yield %sum")
        assert not discover(design, changed)["indexed_candidates"]["matches"]
