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
        if case["form"].startswith(("ordered", "bf16_")):
            args = [a.view(torch.bfloat16 if a.dtype == torch.uint16 else torch.float8_e4m3fn) for a in args]
        actual = torch.export.load(folder / "program.pt2").module()(*args)
        outputs = actual if isinstance(actual, tuple) else (actual,)
        assert len(outputs) == case["outputs"]
        for i, output in enumerate(outputs):
            if output.dtype == torch.bfloat16:
                output = output.view(torch.uint16)
            result, expected = output.detach().numpy(), tensors[f"out{i}"]
            np.testing.assert_array_equal(result, expected, strict=True)
            assert result.tobytes() == expected.tobytes()  # Include the sign of zero.


@pytest.fixture(scope="module")
def design():
    if "MERLIN_DESIGN_SPEC" not in os.environ:
        pytest.skip("set MERLIN_DESIGN_SPEC to replay the discovery rules")
    from merlin.contracts.authored import load_for_generation

    selected = load_for_generation(os.environ["MERLIN_DESIGN_SPEC"], os.environ.get("MERLIN_DESIGN_SPECIR_SOURCE"))
    assert selected.sha256 == REPORT["design_sha256"]
    return selected


@pytest.mark.parametrize(
    "obligation", [o for m in REPORT["mappings"] for o in m["obligations"]]
)
def test_obligation(obligation, design):
    from merlin.compiler.discovery import discover
    from merlin.compiler.frontend import ir
    from merlin.contracts.numerics.recipes import column_stage
    from merlin.testgen.support.generate import FLOATING_FORMS, satisfies

    assert "case" in obligation, obligation
    case = REPORT["cases"][obligation["case"]]
    assert case["status"] == "checked", case
    path = ROOT / case["directory"]
    module = ir.parse((path / "program.mlir").read_text())
    current = discover(design, module)
    assert current == json.loads((path / "candidates.json").read_text())
    if case["form"] in FLOATING_FORMS:
        from merlin.testgen.quantization.floating import (
            column_planes,
            floating_witness,
            tiled_product,
        )
        from merlin.verification.reference import evaluate

        plans = [p for p in current.get("conditional_matrices", []) if p["mapping"] == case["mapping"]]
        assert satisfies(dict(case, matrices=plans, vectors=current.get("conditional_vectors", [])), obligation)
        shape = case["shape"] if "shape" in case else case["shape_mkn"]
        arrays, stored, expected = floating_witness(design, case["mapping"], case["form"], shape, case["seed"])
        goldens = expected if isinstance(expected, tuple) else (expected,)

        def check_outputs(values):
            for actual, wanted in zip(values, goldens, strict=True):
                np.testing.assert_array_equal(actual, wanted, strict=True)
                assert actual.tobytes() == wanted.tobytes()

        with np.load(path / "tensors.npz", allow_pickle=False) as tensors:
            for i, original in enumerate(stored):
                np.testing.assert_array_equal(tensors[f"arg{i}"], original, strict=True)
            check_outputs(tensors[f"out{i}"].view(wanted.dtype) if wanted.dtype.name == "bfloat16"
                          else tensors[f"out{i}"] for i, wanted in enumerate(goldens))
        check_outputs(evaluate(module, arrays))
        if "virtual_plan" in case:
            from merlin.testgen.support.virtual_dispatch import replay

            text = (path / "program.mlir").read_text()
            search, pinned, observed = replay(design, text, stored, path / case["virtual_plan"])
            assert search["status"] == "replayed"
            check_outputs(observed if isinstance(observed, tuple) else (observed,))
            for alternative in search["alternatives"]:
                if not {"pack", "batch_products"}.intersection(alternative["signature"].get("parameters", {})):
                    continue
                # Replace just these sites in the single-product cover.
                others = [r["id"] for r in search["alternatives"] if r["id"] in search["baseline"]
                          and set(r["sites"]).isdisjoint(alternative["sites"])]
                pinned["placement"]["automatic"]["selections"][search["program_key"]] = [*others, alternative["id"]]
                _, _, packed = replay(design, text, stored, pinned)
                check_outputs(packed if isinstance(packed, tuple) else (packed,))
        for vector in current.get("conditional_vectors", ()):
            if stage := column_stage(case["form"].split("_")):
                words = column_planes(*stored, vector["columns_per_register"], stage)
                np.testing.assert_array_equal(words.astype(np.uint32) << 16, goldens[0].view(np.uint32), strict=True)
        from merlin.compiler.discovery.virtual import matrix_operands

        for i, plan in enumerate(plans):
            wanted = goldens[0][i] if case["batched"] else goldens[i]
            stage = column_stage(plan.get("epilogue", "").split("_"))
            extra = [stored[plan[f"{stage}_argument"]]] if stage else []
            for block in plan["blocks"]:
                for dispatch in plan.get("dispatches", [None]):
                    result = tiled_product(plan, block, *matrix_operands(plan, stored), *extra, dispatch=dispatch)
                    np.testing.assert_array_equal(result.view(np.uint32), wanted.astype(np.float32).view(np.uint32), strict=True)
        return
    regions = [
        {"exit": r["exit"], "parameters": r["parameters"], "sites": r["original_sites"]}
        for r in current["regions"]
        if r["mapping"] == case["mapping"]
    ]
    groups = [{"exit": g["exit"], "parameters": g["parameters"], "sites": g["original_sites"]}
              for g in current.get("grouped_products", ()) if g["mapping"] == case["mapping"]]
    assert satisfies(dict(case, regions=regions, groups=groups), obligation), obligation
