"""Each corpus selection follows its own declarations and evaluator capabilities."""

from argparse import ArgumentParser
from pathlib import Path

import pytest

from merlin.contracts.structure import component_specs
from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.testgen.workload import corpus, corpus_cases

DESIGNS = repo_root() / "examples/designs"


def test_selected_designs_derive_the_full_tutorial_cohort():
    parser = ArgumentParser()
    corpus.configure(parser)
    first, *others = component_specs(DESIGNS)
    extra = [arg for path in others for arg in ("--include", str(path))]
    args = parser.parse_args(["output", "parent", "--design", str(first), *extra])
    development, designs, cases = corpus._selection(args.design, args.include)
    assert development == load_design(first).name
    assert set(cases) == {load_design(path).name for path in (first, *others)}
    for name, entry in cases.items():
        application = designs[name].application
        matrices = application["matmuls"]
        assert set(entry.bounded) == {r["name"] for r in matrices if r.get("input_bound") is not None}
        assert ([entry.matrix] if entry.matrix else []) == [r for r in matrices if r.get("input_bound") is None]
        workloads = application["workloads"]
        groups = entry.record()
        selected = groups["attention"] + groups["reference"] + groups["external_captures"]
        assert sorted(selected) == sorted(row["id"] for row in workloads)
        assert set(entry.captures) == {row["id"] for row in workloads if row.get("capture")}


def test_new_workloads_and_renamed_designs_follow_their_geometry():
    design = load_design(DESIGNS / "gemmini/spec")
    for view in (design.configuration, design.application, design.software, design.isa, design.numerics):
        view["target"] = "other_mesh"
    first, = corpus_cases.derive(design).attention
    second = dict(first, id="long_attention", query_shape=[66, 64])
    design.application["workloads"].append(second)
    design.validate()
    plan = corpus_cases.derive(design)
    assert plan.attention == (first, second)
    assert "long_attention" in plan.record()["attention"]
    second["key_shape"] = [64, 65]
    with pytest.raises(ValueError, match="incompatible attention"):
        design.validate()
    second["key_shape"] = first["key_shape"]
    design.application["workloads"].append({"id": "unimplemented", "phases": ["x"]})
    with pytest.raises(ValueError, match="no reference corpus builder.*unimplemented"):
        corpus_cases.derive(design)


def test_missing_or_ambiguous_design_inputs_fail_before_generation():
    path = DESIGNS / "gemmini/spec"
    with pytest.raises(ValueError, match="duplicate"):
        corpus._selection(path, [path])
    with pytest.raises(ValueError, match="capture target"):
        corpus._resolve_captures({}, [("unspecified", Path("missing"))])
    design = load_design(DESIGNS / "atlas/spec")
    first, = design.application["matmuls"]
    design.application["matmuls"].append(dict(first, name="other"))
    with pytest.raises(ValueError, match="exactly one unbounded"):
        corpus_cases.derive(design)
