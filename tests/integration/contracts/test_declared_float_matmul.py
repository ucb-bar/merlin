import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.discovery import discover
from merlin.contracts import load_design, write_design
from merlin.contracts.cli import main
from merlin.testgen.capsules.floating import indexed_finite_cases
from merlin.testgen.matmul.floating import (
    _wide_operands,
    matrix_cases,
    replay_declared,
    write_declared,
)
from merlin.verification.ordered_fp8 import ordered_bf16_words


def test_mlsys_wide_exponents():
    """Freeze the original numerical probe independently of the workload sampler."""
    pytest.importorskip("ml_dtypes")
    # examples/atlas/target/probe_native_numerics.py at e7df771e8.
    # Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR), Apache-2.0.
    i, k = np.ogrid[:32, :32]
    lhs = ((i + 2 * k) % 2 << 7) | ((1 + (i + 3 * k) % 14) << 3) | (i + k) % 8
    rhs = ((2 * i + k + 1) % 2 << 7) | ((1 + (5 * i + k) % 14) << 3) | (3 * i + k) % 8
    words = ordered_bf16_words(lhs.astype(np.uint8), rhs.astype(np.uint8))
    assert sha256(words.astype("<u2").tobytes()).hexdigest() == (
        "8fb45bae84deef250f8a912a8c9a27135b271cf5db6f28eea683df89dd338766"
    )


def test_generated_panels_cover_the_signed_normal_domain_without_seed_aliases():
    public = _wide_operands(64, 64, 128, 0, (1, 14))
    repeat = _wide_operands(64, 64, 128, 0, (1, 14))
    held_out = _wide_operands(64, 64, 128, 56, (1, 14))
    domain = set(range(8, 120)) | set(range(136, 248))
    for panel, same, other in zip(public, repeat, held_out, strict=True):
        np.testing.assert_array_equal(panel, same, strict=True)
        assert not np.array_equal(panel, other)
        for sample in (panel, other):
            assert len(np.unique(sample, axis=0)) == 64
            assert set(sample.ravel()) == domain


def test_matrix_budgets_bound_storage_work_and_graph_independently(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    case = dict(design.application["matmuls"][0], m=128, n=128, k=128)
    output = tmp_path / "matrix"
    for limit, budget in (
        ({"max_elements": 3 * 128**2 - 1}, "element"),
        ({"max_macs": 128**3 - 1}, "MAC"),
        ({"max_steps": 127}, "unrolled step"),
    ):
        with pytest.raises(ValueError, match=f"{budget} budget"):
            write_declared(design, case, output, **limit)
    write_declared(design, case, output)
    assert replay_declared(output) == 128**2
    checks = json.loads((output / "test.json").read_text())["checks"]
    for control in ("skipped_panel", "stale_weights", "misplaced_output"):
        assert checks["dispatch_controls"][control] > 0
    source = (output / "program.mlir").read_text()
    (plan,) = discover(design, source)["conditional_matrices"]
    assert plan["mapping"] == "mxu0_matmul"
    assert plan["grid_mnk"] == [4, 4, 4]
    assert {(c["m"], c["n"]) for c in plan["blocks"]} == {(1, 1), (2, 1), (1, 2)}
    assert len(plan["source_steps"]) == case["k"]
    assert "conditional_matrices" not in discover(
        design, source.replace('"arith.addf"', '"arith.subf"', 1)
    )
    software = deepcopy(design.software)
    mapping = software["mappings"][case["mapping"]]
    mapping["stages"] = [
        stage for stage in mapping["stages"] if stage["role"] != "next_product"
    ]
    assert "conditional_matrices" not in discover(
        replace(design, software=software), source
    )


def test_generate_and_replay_declared_fp8_matrix(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    app = deepcopy(design.application)
    (case,) = app["matmuls"]
    case.update(name="projection", m=3, k=6, n=5, seed=37)
    software = deepcopy(design.software)
    mapping = software["mappings"].pop(case["mapping"])
    mapping["tile"] = [3, 5, 4]
    case["mapping"] = "ordered_projection"
    software["mappings"][case["mapping"]] = mapping
    spec = write_design(
        replace(design, application=app, software=software), tmp_path / "spec"
    )
    cases = list(matrix_cases(load_design(spec), case["mapping"]))
    assert [(c["m"], c["n"], c["k"]) for _, c, _ in cases] == [
        (3, 5, 6),
        (3, 6, 4),
        (3, 5, 5),
    ]
    output = tmp_path / "case"
    assert (
        main(["generate", str(spec), "--case", case["name"], "--out", str(output)]) == 0
    )
    record = json.loads((output / "test.json").read_text())
    assert record["case"] == case
    assert record["checks"]["device_execution"] == "not_checked"
    continuation = record["checks"]["k_continuation"]
    assert (continuation["tile_k"], continuation["panels"]) == (4, 2)
    assert continuation["reset_mismatched_words"] > 0
    assert continuation["sum_of_partials_mismatched_words"] > 0
    assert replay_declared(output) == 15
    (plan,) = discover(load_design(spec), (output / "program.mlir").read_text())[
        "conditional_matrices"
    ]
    assert plan["logical_mnk"] == [3, 5, 6] and plan["grid_mnk"] == [1, 1, 2]
    assert plan["mapping"] == case["mapping"]

    design = load_design(spec)
    entry = {
        "directory": output.name,
        "program_sha256": sha256((output / "program.mlir").read_bytes()).hexdigest(),
        "origin": {
            "mapping": case["mapping"],
            "kind": "declared_float_matmul",
            "test_sha256": sha256((output / "test.json").read_bytes()).hexdigest(),
        },
    }
    index = {
        "schema": "merlin.oot.capsules.v1",
        "target": design.name,
        "design_sha256": design.sha256,
        "programs": [entry],
    }
    origins, excluded = indexed_finite_cases(index, tmp_path, design, case["mapping"])
    assert origins == {output.name: entry["origin"]} and not excluded
    record["expected"][1][0] += 1
    (output / "test.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="frozen index"):
        indexed_finite_cases(index, tmp_path, design, case["mapping"])
    with pytest.raises(AssertionError):
        replay_declared(output)
