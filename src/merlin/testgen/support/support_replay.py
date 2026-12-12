"""Generated suite entry point. PyTorch replays work standalone. Set MERLIN_DESIGN_SPEC for matcher checks."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "support.json").read_text())
CASES = [row for row in REPORT["cases"] if "directory" in row]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["overload"] + "-" + c["form"])
def test_export(case):
    folder = ROOT / case["directory"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        args = [torch.from_numpy(tensors[f"arg{i}"]) for i in range(case["arguments"])]
        if case["form"] == "ordered":
            args = [a.view(torch.float8_e4m3fn) for a in args]
        actual = torch.export.load(folder / "program.pt2").module()(*args)
        outputs = actual if isinstance(actual, tuple) else (actual,)
        assert len(outputs) == case["outputs"]
        for i, output in enumerate(outputs):
            np.testing.assert_array_equal(
                output.detach().numpy(), tensors[f"out{i}"], strict=True
            )


@pytest.fixture(scope="module")
def design():
    if "MERLIN_DESIGN_SPEC" not in os.environ:
        pytest.skip("set MERLIN_DESIGN_SPEC to replay the discovery rules")
    from merlin.contracts import load_design

    selected = load_design(Path(os.environ["MERLIN_DESIGN_SPEC"]))
    assert selected.sha256 == REPORT["design_sha256"]
    return selected


@pytest.mark.parametrize(
    "obligation", [o for m in REPORT["mappings"] for o in m["obligations"]]
)
def test_obligation(obligation, design):
    from merlin.compiler.discovery import discover
    from merlin.testgen.support import satisfies

    assert "case" in obligation, obligation
    case = REPORT["cases"][obligation["case"]]
    assert case["status"] == "checked", case
    path = ROOT / case["directory"]
    current = discover(design, (path / "program.mlir").read_text())
    assert current == json.loads((path / "candidates.json").read_text())
    if case["form"] == "ordered":
        import ml_dtypes

        from merlin.compiler.frontend import ir
        from merlin.testgen.quantization.floating import tiled_product
        from merlin.verification.design_reference import ordered_fp8
        from merlin.verification.reference import evaluate

        plans = current.get("conditional_matrices", [])
        assert satisfies(dict(case, matrices=plans), obligation), obligation
        with np.load(path / "tensors.npz", allow_pickle=False) as tensors:
            args = [tensors["arg0"], tensors["arg1"]]
            golden = ordered_fp8(*args).view(np.uint32)
            np.testing.assert_array_equal(tensors["out0"].view(np.uint32), golden, strict=True)
            module = ir.parse((path / "program.mlir").read_text())
            actual, = evaluate(module, [a.view(ml_dtypes.float8_e4m3fn) for a in args])
            np.testing.assert_array_equal(actual.view(np.uint32), golden, strict=True)
            for plan in plans:
                for block in plan["blocks"]:
                    result = tiled_product(plan, block, *args)
                    np.testing.assert_array_equal(result.view(np.uint32), golden, strict=True)
        return
    regions = [
        {"exit": r["exit"], "parameters": r["parameters"], "sites": r["original_sites"]}
        for r in current["regions"]
        if r["mapping"] == case["mapping"]
    ]
    groups = [{"exit": g["exit"], "parameters": g["parameters"], "sites": g["original_sites"]}
              for g in current.get("grouped_products", ()) if g["mapping"] == case["mapping"]]
    assert satisfies(dict(case, regions=regions, groups=groups), obligation), obligation
