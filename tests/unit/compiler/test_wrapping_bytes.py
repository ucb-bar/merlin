"""Check modular arithmetic independently on the graph and on parsed linalg."""

from dataclasses import replace
from pathlib import Path

import pytest

from examples.designs.rvv.spec import sw
from merlin.contracts.authored import _load_bundled
from merlin.contracts.kernels import kernels


@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
def test_wrapping_byte_support(tmp_path: Path, operation: str) -> None:
    pytest.importorskip("m2m.api")
    from merlin.compiler.discovery import discover
    from merlin.testgen.support.indexed import _probe, generate_indexed

    design = _load_bundled(Path(sw.__file__).parent)
    kernel, = (k for k in kernels(design) if k.equation.op == operation)
    assert kernel.instruction == f"V{operation.upper()}_VV"
    updated = kernel.equation
    rows = []
    (tmp_path / "tests").mkdir()
    generate_indexed(tmp_path, design, rows)
    case, = (row for row in rows if row["mapping"] == kernel.name)
    assert case["status"] == "checked", case
    assert case["export_match"] and case["mlir_match"]
    text = (tmp_path / case["directory"] / "program.mlir").read_text()
    flagged = text.replace("#arith.overflow<none>", "#arith.overflow<nsw>")
    assert flagged != text
    assert not discover(design, flagged)["indexed_candidates"]["matches"]

    exact = replace(updated, numerical_policy="exact", input_policies=("exact", "exact"))
    with pytest.raises(ValueError, match="wrapping int8"):
        _probe(exact)
    design.software["indexed"][kernel.name] = replace(kernel, equation=exact).record()
    with pytest.raises(ValueError, match="vector equation"):
        design.validate()
    assert not discover(design, text)["indexed_candidates"]["matches"]


@pytest.mark.parametrize("bits", (8, 16, 32, 64))
def test_signed_word_shapes_and_predicates(tmp_path, bits, monkeypatch):
    pytest.importorskip("m2m.api")
    from examples.designs.rvv.spec import config
    from merlin.compiler.discovery import discover
    from merlin.contracts.assembly import Assembly
    from merlin.testgen.support.indexed import generate_indexed

    monkeypatch.setattr(config, "CONFIG", config.RvvConfig(sew=bits))
    design = Assembly(config.__package__)._design()
    design.validate()
    rows = []
    (tmp_path / "tests").mkdir()
    generate_indexed(tmp_path, design, rows)
    assert {row["mapping"] for row in rows} == {
        "vector_add", "vector_sub", "vector_mul", "vector_minimum", "vector_maximum",
    }
    for case in rows:
        assert case["status"] == "checked" and case["export_match"] and case["mlir_match"], case
        sample = case["register_sample"]
        assert sample["element_bits"] == bits and not sample["device_executed"]
        assert sample["synthetic_register_bits"] > bits * sample["active"]
        if case["mapping"] in ("vector_minimum", "vector_maximum"):
            mlir = (tmp_path / case["directory"] / "program.mlir").read_text()
            # A swap to unsigned comparison preserves the tensor shapes and provenance tags.
            signed = 4 if case["mapping"] == "vector_minimum" else 2
            changed = mlir.replace(f"predicate = {signed} :", f"predicate = {signed + 4} :")
            assert mlir != changed
            assert not discover(design, changed)["indexed_candidates"]["matches"]
