"""Generated suite entry point. PyTorch replays work standalone. Set MERLIN_DESIGN_SPEC for matcher checks."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "support.json").read_text())
CASES = [row for row in REPORT["cases"] if "directory" in row and "export_exact" in row]  # PyTorch cannot run the others.


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["overload"] + "-" + c["form"])
def test_export(case):
    folder = ROOT / case["directory"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        args = [torch.from_numpy(tensors[f"arg{i}"]) for i in range(case["arguments"])]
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
    + [{"case": i} for i, row in enumerate(REPORT["cases"]) if row.get("source") == "indexed"],
)
def test_obligation(obligation, design):
    from merlin.compiler.discovery import discover
    from merlin.testgen.support import satisfies

    assert "case" in obligation, obligation
    case = REPORT["cases"][obligation["case"]]
    assert case["status"] in ("checked", "emitted"), case
    path = ROOT / case["directory"]
    if "region" in case:
        from merlin.compiler.frontend import ir
        from merlin.testgen.support.search import classify_region

        _, record = classify_region(design, ir.parse((path / "program.mlir").read_text()))
        assert satisfies(dict(case, region=record), obligation), obligation
        return
    current = discover(design, (path / "program.mlir").read_text())
    assert current == json.loads((path / "candidates.json").read_text())
    if case.get("source") == "indexed":
        from merlin.testgen.support.matching import analyze

        math = analyze(torch.export.load(path / "program.pt2"), design)
        saved = json.loads((path / "math.json").read_text())
        for key in ("design_sha256", "source_equations", "matches", "equalities", "fusion_candidates", "extraction"):
            assert json.loads(json.dumps(math[key])) == saved[key]
        for evidence in (current["indexed_candidates"], math):
            assert evidence["complete"]
            if "consumer" in case:
                assert any(p["mappings"] == [case["mapping"], case["consumer"]]
                           for p in evidence["fusion_candidates"])
            else:
                assert case["mapping"] in {m["mapping"] for m in evidence["matches"]}
        return
    regions = [
        {"exit": r["exit"], "parameters": r["parameters"], "sites": r["original_sites"]}
        for r in current["regions"]
        if r["mapping"] == case["mapping"]
    ]
    groups = [{"exit": g["exit"], "parameters": g["parameters"], "sites": g["original_sites"]}
              for g in current.get("grouped_products", ()) if g["mapping"] == case["mapping"]]
    assert satisfies(dict(case, regions=regions, groups=groups), obligation), obligation

if "mixed_equivalence" in REPORT:
    def test_mixed_products(design):
        from merlin.testgen.support.mixed import qualify_mixed

        saved = json.loads((ROOT / REPORT["mixed_equivalence"]).read_text())
        current = qualify_mixed(design, seed=saved["seed"])
        assert json.loads(json.dumps(current)) == saved
        assert current["rows"] and all(row["status"] == "sampled" for row in current["rows"])


if "lane_equivalence" in REPORT:
    def test_lane_evidence(design):
        from merlin.testgen.support.lanes import qualify_lanes

        saved = json.loads((ROOT / REPORT["lane_equivalence"]).read_text())
        assert json.loads(json.dumps(qualify_lanes(design))) == saved
