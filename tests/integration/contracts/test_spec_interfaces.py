"""The same generator exercises the declared products, lane operations and static moves."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.elementwise import reference_table
from merlin.testgen.qualification.suite import generate

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_declared_interfaces_and_guards(target, tmp_path):
    design = load_design(DESIGNS / target / "spec")
    report = generate(design, tmp_path / "run")
    cases = report["cases"]
    expected = set(design.software["mappings"]) | set(design.software.get("elementwise_mappings", {}))
    expected.update(design.software.get("move_mappings", {}))
    assert {r["mapping"] for r in cases if "producer" not in r} == expected
    missing = {}
    for name, mapping in design.software.get("elementwise_mappings", {}).items():
        rule = design.numerics["elementwise"][mapping["semantics"]]
        if rule["rounding"] == "table":
            try:
                reference_table(rule)
            except ValueError as error:
                assert str(error).startswith(f"missing unary reference {rule['sha256']}")
                missing[name] = str(error)
    assert {r["mapping"]: r["reason"] for r in cases if r["status"] == "blocked"} == missing
    assert report["counts"]["evaluated"] == len(cases) - len(missing)
    assert all(r["status"] == "checked" and r["rejected"] for r in report["encodings"].values()
               if len(r["samples"]) > 2)
    assert all(r["status"] == "checked" for r in report["encodings"].values())
    assert report["guards"] and all(r["status"] == "matched" for r in report["guards"])
    if target == "atlas":
        assert ("pack_fp8", "gather") in {(r.get("producer"), r["mapping"]) for r in cases}
    if target == "mx_gemmini":
        other = replace(design, **{k: {**getattr(design, k), "target": "unit"}
                                   for k in ("software", "numerics", "isa", "application", "configuration")})
        renamed = generate(other, tmp_path / "other")
        assert [r["words_sha256"] for r in cases] == [r["words_sha256"] for r in renamed["cases"]]



def test_unavailable_unary_data_blocks_only_its_consumers(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path / "empty"))
    design = load_design(DESIGNS / "atlas/spec")
    report = generate(design, tmp_path / "run")
    required = {name for name, mapping in design.software["elementwise_mappings"].items()
                if design.numerics["elementwise"][mapping["semantics"]]["rounding"] == "table"}
    blocked = [row for row in report["cases"] if row["status"] == "blocked"]
    assert required and {row["mapping"] for row in blocked} == required
    assert all("missing unary reference" in row["reason"] for row in blocked)
    assert report["counts"]["evaluated"] + len(required) == len(report["cases"])
