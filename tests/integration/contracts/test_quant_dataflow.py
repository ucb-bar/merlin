"""A numerical policy should follow exported edges, shapes and the mapping's bound readout."""

from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.common.digest import canonical_sha256
from merlin.contracts import load_design
from merlin.contracts.numerics.readout import recipe
from merlin.testgen.quantization.dataflow import (
    analyze_graph,
    compare_realization,
    compare_reference,
    infer_policy,
)


def test_infer_interlayer_choices(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.api")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    )
    workload = tmp_path / "unseen"
    workload.mkdir()
    (workload / "workload.toml").write_text(
        'schema="m2m.workload"\nname="units"\nentry="model:build"\nseed=3\n[params]\n'
    )
    (workload / "model.py").write_text("""
import torch
from m2m.workload import Program
from torch.nn import functional as F

class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Conv2d(2, 3, 1)
        self.next = torch.nn.Conv2d(3, 3, 1)

    def forward(self, x):
        a = F.max_pool2d(self.first(x).relu(), 3, 2, 1)
        b = self.next(a)
        return F.adaptive_avg_pool2d((b + b).relu(), (1, 1))

def build(params, *, seed):
    torch.manual_seed(seed)
    return [Program("example", Network().eval(), (torch.randn(1, 2, 8, 8),))]
""")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    result = infer_policy(design, "matmul", str(workload), [], calibration_count=2)
    sites = result["programs"]["example"]["sites"]
    assert [
        len(sites[key])
        for key in ("integer_global_mean", "shared_grid_add", "narrow_before_max_pool")
    ] == [1, 1, 1]
    assert sites["integer_global_mean"][0]["macs"] == 48
    assert set(result["programs"]["example"]["contraction_exits"].values()) == {
        "requant"
    }
    ext = result["candidate_extensions"]
    reference = deepcopy(result["base_recipe"])
    reference.update(
        families=result["candidate_families"],
        operand_sum_grid=ext["operand_sum_grid"],
        integer_mean=deepcopy(ext["integer_mean"]),
    )
    reference["epilogue"].update(
        output_quantization=ext["output_quantization"], pool={"reductions": ["max"]}
    )
    reference["epilogue"]["order"].append("pool")
    reference["integer_mean"]["max_macs"] += 7
    assert compare_reference(result, reference)["all_checked_fields_agree"]
    reference["recipe_sha256"] = canonical_sha256(
        {k: v for k, v in reference.items() if k not in ("recipe_sha256", "why")}
    )
    capture = {
        "recipe_sha256": reference["recipe_sha256"],
        "quantization_stats": {
            "recipe_sha256": reference["recipe_sha256"],
            "integer_epilogue": {"by_exit": {"accumulator": 0, "requant": 2}},
            "shared_grid_operand_sums": {"rewritten": 1},
            "calibration_samples": 2,
            "integer_mean": {
                "sites": [
                    {
                        "status": "rewritten",
                        "window_elements": 16,
                        "weight_bytes": 16,
                        "macs": 48,
                    }
                ]
            },
        },
    }
    assert compare_realization(result, reference, capture)["counts_and_shapes_agree"]
    capture["quantization_stats"]["shared_grid_operand_sums"]["rewritten"] = 2
    assert not compare_realization(result, reference, capture)[
        "counts_and_shapes_agree"
    ]
    capture["recipe_sha256"] = "0" * 64
    with raises(ValueError, contains="identities"):
        compare_realization(result, reference, capture)
    reference["integer_mean"]["max_macs"] = 1
    assert not compare_reference(result, reference)["all_checked_fields_agree"]

    class Wide(torch.nn.Module):
        def forward(self, a, b):
            residual = a + b
            return residual, torch.nn.functional.adaptive_avg_pool2d(residual, (2, 2))

    sample = torch.randn(1, 2, 4, 4)
    exported = torch.export.export(Wide(), (sample, sample.clone())).run_decompositions(
        {}
    )
    graph = analyze_graph(
        design, "matmul", exported, recipe(design, "matmul", calibration_count=2)
    )
    assert not any(graph["sites"].values())
