"""Discover ATen calls from the design with no public case roster or operator list."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.support import generate_support, satisfies


def test_registry_shape_matches_do_not_establish_ordered_arithmetic():
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.registry import floating_screens

    mm, bmm = torch.ops.aten.mm.default, torch.ops.aten.bmm.default
    formats = [{"name": name} for name in ("fp8.e4m3.raw", "bf16.raw", "bf16.raw")]
    screens = list(floating_screens([mm, bmm], (3, 4, 5), formats, ordered_recipe={"exponent_range": [1, 14]}))
    for row in screens:
        if row["operand_dtype"] in ("torch.bfloat16", "torch.float32"):
            op = str(bmm if row["batched"] else mm)
            assert op in row["candidates"] and row["outcomes"][op] == "different_numerics"


def test_unsupported_rounding_reports_shape_evidence_without_admitting_a_plain_dot(tmp_path):
    pytest.importorskip("m2m")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    case, = design.application["matmuls"]
    mapping = case["mapping"]
    design.reduction_policy(mapping)["rounding"] = "toward_zero"
    design.validate()
    report = generate_support(design, tmp_path / "support")
    result, = (m for m in report["mappings"] if m["mapping"] == mapping)
    assert result["status"] == "no_generator_for_mapping"
    obligation, = result["obligations"]
    assert obligation["application_case"] == case["name"] and obligation["status"] == "unmet"
    assert obligation["reason"] == result["arithmetic_limitation"]
    assert not any(c["mapping"] == mapping for c in report["cases"])
    assert {"shared_lhs", "shared_rhs", "independent"} <= {r["form"] for r in result["unverified_workloads"]}
    assert any(s["outcomes"].get("aten.mm.default") == "shape_only_unverified" for s in result["screens"])


def test_registry_search_and_design_obligations(tmp_path):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torch")
    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    # The capability search uses no names from the application case roster.
    design.application["matmuls"].clear()
    design.application.pop("reference_kernels", None)
    design.validate()
    out = tmp_path / "discovery"
    report = generate_support(design, out)
    (mapping,) = report["mappings"]
    assert report["registry_overloads"] > len(report["binary_functional_schemas"]) > 0
    assert mapping["obligations"] and all(
        o["status"] == "satisfied" for o in mapping["obligations"]
    )
    assert set(mapping["unbound_readouts"]) == {"requant_half_up", "shift_rne"}
    (floor,) = [o for o in mapping["obligations"] if o["form"] == "floor"]
    case = report["cases"][floor["case"]]
    space = json.loads((out / case["directory"] / "placement.json").read_text())
    assert any("math.floor" in op["body_ops"] and op["placement"] == "host_under_current_rules"
               for op in space["operations"])
    assert not floor["expect_match"] and satisfies(case, floor)
    assert not satisfies(dict(case, regions=[]), floor)
    raw_case = next(
        c for c in report["cases"] if c["form"] == "raw" and c.get("regions")
    )
    assert raw_case["source"] == "registry" and raw_case["mlir_exact"]
    assert (out / raw_case["directory"] / "program.pt2").is_file()
    assert (
        json.loads((out / "support.json").read_text())["design_sha256"] == design.sha256
    )
    with pytest.raises(FileExistsError):
        generate_support(design, out)

    without_readouts = deepcopy(design)
    without_readouts.software.pop("readout_bindings")
    (gap,) = generate_support(without_readouts, tmp_path / "gap")["mappings"]
    assert gap["status"] == "no_generator_for_mapping" and not gap["obligations"]
