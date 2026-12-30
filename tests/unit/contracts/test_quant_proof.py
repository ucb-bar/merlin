import os
from pathlib import Path
import subprocess

import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.proof import quantization_evidence, quantization_certificate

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
    assert not result["grids"] and result["floating_recipe"]["max_magnitude"] == 448
    assert result["floating_recipe"]["flush_below"] == 15/1024
    design.numerics["policy"]["reduction_cadence"] = "end"
    assert quantization_evidence(design)["mappings"][mapping]["floating_recipe"] is None


@pytest.mark.parametrize("high", [14, 15])
def test_certificate_and_step_admit_the_same_finite_codes(high):
    import numpy as np
    import z3
    from merlin.compiler.discovery.finite_certificate import finite_step_query, finite_tile_certificate

    design = load_design(ROOT / "examples/designs/atlas/spec")
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, high]
    profile = quantization_evidence(design)["mappings"]["mxu0_matmul"]["floating_recipe"]
    profile["tile_mnk"] = [1, 1, 1]
    domain, _ = z3.parse_smt2_string(finite_step_query([profile]))
    solver = z3.Solver()
    solver.add(domain)
    a, b = z3.BitVecs("a b", 8)
    one = np.array([[0x38]], np.uint8)
    expected = np.zeros((1, 1), np.uint16)
    for code in range(256):
        magnitude = code & 0x7f
        valid = magnitude == 0 or 8 <= magnitude <= (0x77 if high == 14 else 0x7e)
        assert solver.check(a == 0x38, b == code) == (z3.sat if valid else z3.unsat)
        operand = np.array([[code]], np.uint8)
        if valid:
            finite_tile_certificate(profile, one, operand, expected)
        else:
            with pytest.raises(ValueError, match="normal-or-zero"):
                finite_tile_certificate(profile, one, operand, expected)


@pytest.mark.parametrize("high, byte, result", [(14, 0x77, 0x4370), (15, 0x7e, 0x43e0)])
def test_finite_tile_certificate_rejects_changed_word(tmp_path, high, byte, result):
    import numpy as np
    from merlin.compiler.discovery.finite_certificate import finite_tile_certificate

    lean = os.environ.get("MERLIN_LEAN")
    if not lean:
        pytest.skip("set MERLIN_LEAN to the pinned lean executable")
    profile = {"tile_mnk": [1, 1, 1], "transpose_weights": True, "exponent_range": [1, high]}
    operand = np.array([[byte]], np.uint8)
    one = np.array([[0x38]], np.uint8)
    expected = np.array([[result]], np.uint16)
    path = tmp_path / "Word.lean"
    path.write_text(finite_tile_certificate(profile, operand, one, expected))
    subprocess.run([lean, "-DwarningAsError=true", path], check=True)
    expected[0, 0] ^= 1
    path.write_text(finite_tile_certificate(profile, operand, one, expected))
    failed = subprocess.run([lean, "-DwarningAsError=true", path], capture_output=True, text=True)
    assert failed.returncode and "is false" in failed.stdout


@pytest.mark.parametrize("high", [14, 15])
def test_finite_operand_theorems_check_the_declared_domain(tmp_path, high):
    from merlin.compiler.discovery.certificate import projected_certificate
    from merlin.compiler.discovery.finite_operand import finite_operand_terms
    from merlin.compiler.discovery.readout_chain import _units

    lean = os.environ.get("MERLIN_LEAN")
    if not lean:
        pytest.skip("set MERLIN_LEAN to the pinned lean executable")
    design = load_design(ROOT / "examples/designs/atlas/spec")
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, high]
    recipe = quantization_evidence(design)["mappings"]["mxu0_matmul"]["floating_recipe"]
    witness = {"exponent_range": [1, high], "max_units": _units(recipe["max_magnitude"]),
               "flush_below_units": _units(recipe["flush_below"]), "outer_clamp_units": _units(448.0)}
    for name, valid in (("Range", True), ("Wrong", False)):
        source = tmp_path / f"{name}.lean"
        if not valid:
            witness["max_units"] = _units(240.0 if high == 15 else 448.0)
        terms = finite_operand_terms(witness, "carrier").splitlines()
        source.write_text(projected_certificate(["FiniteOperand.lean"], terms, open_namespace="Merlin.FiniteOperand"))
        result = subprocess.run([lean, "-DwarningAsError=true", source], capture_output=True, text=True)
        assert (result.returncode == 0) == valid, result.stdout
    source = tmp_path / "Quantization.lean"
    source.write_text(quantization_certificate(quantization_evidence(design)))
    subprocess.run([lean, "-DwarningAsError=true", source], check=True)
