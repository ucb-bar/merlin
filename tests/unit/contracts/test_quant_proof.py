import os
from pathlib import Path
import subprocess

import pytest

from merlin.contracts import load_design
from merlin.contracts.quant_proof import quantization_evidence, quantization_certificate

ROOT = Path(__file__).resolve().parents[3]


def test_grid_bounds_and_replay(tmp_path):
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    report = quantization_evidence(design)
    rows = report["mappings"]["matmul"]["grids"]
    assert len({row["theorem"] for row in rows}) == 49
    for row in rows:
        term = -row["activation_range"][0] * row["weight_range"][1]
        limit = (1 << (min(row["widths"]["accumulator"], row["widths"]["result"])-1)) - 1
        assert row["max_reduction_k"] * term <= limit < (row["max_reduction_k"] + 1) * term
        assert row["tile_k"] * term == row["max_abs_tile_sum"]
    proof = quantization_certificate(report)
    assert all(f"#print axioms {r['theorem']}\n" in proof for r in rows)


def test_bad_grid_claim_fails_kernel(tmp_path):
    lean = os.environ.get("MERLIN_LEAN")
    if not lean:
        pytest.skip("set MERLIN_LEAN to the pinned lean executable")
    report = quantization_evidence(load_design(ROOT / "examples/designs/gemmini/spec"))
    rows = report["mappings"]["matmul"]["grids"]
    rows[:] = rows[:1]
    source = tmp_path / "Grid.lean"
    source.write_text(quantization_certificate(report))
    subprocess.run([lean, "-DwarningAsError=true", source], check=True)
    rows[0]["max_reduction_k"] += 1
    source.write_text(quantization_certificate(report))
    result = subprocess.run([lean, "-DwarningAsError=true", source], capture_output=True, text=True)
    assert result.returncode and "error:" in result.stdout


def test_domain_changes_disable_floating_profile():
    design = load_design(ROOT / "examples/designs/atlas/spec")
    mapping = next(iter(design.software["mappings"]))
    result = quantization_evidence(design)["mappings"][mapping]
    assert not result["grids"] and result["floating_recipe"]["max_magnitude"] == 240
    assert result["floating_recipe"]["flush_below"] == 15/1024
    design.numerics["policy"]["reduction_cadence"] = "end"
    assert quantization_evidence(design)["mappings"][mapping]["floating_recipe"] is None
