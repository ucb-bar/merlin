"""Prompt frontmatter, trait-based selection and staging."""

from pathlib import Path

import pytest

from tests.assertions import raises

from merlin import library
from merlin.contracts import load_design
from merlin.contracts.traits import derive

DESIGNS = Path(__file__).resolve().parents[2] / "examples" / "designs"


def write(root, rel, requires=(), any_=(), body="Guidance.\n"):
    path = root / f"{rel}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    front = [f"id: {rel}", f"title: {rel}", f"requires: {list(requires)!r}".replace("'", '"'),
             f"any: {list(any_)!r}".replace("'", '"'), "facts: []", "sources: []"]
    path.write_text("---\n" + "\n".join(front) + "\n---\n" + body)
    return path


def test_selection_follows_requires_and_any(tmp_path):
    write(tmp_path, "compute/systolic", ["systolic"])
    write(tmp_path, "communication/mmio", ["mmio_csr"])
    write(tmp_path, "numerics/float", any_=["bf16", "fp8"])
    write(tmp_path, "method/evidence")
    prompts = library.load(tmp_path)
    gemmini = derive(load_design(DESIGNS / "gemmini" / "spec"))
    atlas = derive(load_design(DESIGNS / "atlas" / "spec"))
    assert [p.id for p in library.select(gemmini, prompts)] == ["compute/systolic", "method/evidence"]
    assert [p.id for p in library.select(atlas, prompts)] == [
        "communication/mmio", "compute/systolic", "method/evidence", "numerics/float"]
    mmio = next(p for p in prompts if p.id == "communication/mmio")
    assert mmio.reason(gemmini) == "missing ['mmio_csr']"


@pytest.mark.parametrize("front, message", [
    ('id: other\ntitle: t\nrequires: []\nany: []\nfacts: []\nsources: []', "is not its path"),
    ('id: x\ntitle: t\nrequires: ["gemmini"]\nany: []\nfacts: []\nsources: []', "not traits"),
    ('id: x\ntitle: t\nrequires: []\nany: []\nfacts: []', "needs"),
])
def test_malformed_frontmatter_is_refused(tmp_path, front, message):
    path = tmp_path / "x.md"
    path.write_text(f"---\n{front}\n---\nbody\n")
    with raises(ValueError, contains=message):
        library.parse(path, tmp_path)


def test_staging_copies_the_selection_with_digests(tmp_path):
    write(tmp_path / "src", "compute/systolic", ["systolic"])
    prompts = library.load(tmp_path / "src")
    record = library.stage(prompts, tmp_path / "out")
    assert (tmp_path / "out" / "compute" / "systolic.md").read_text() == (tmp_path / "src/compute/systolic.md").read_text()
    assert set(record["prompts"]) == {"compute/systolic"}
    with pytest.raises(FileExistsError):
        library.stage(prompts, tmp_path / "out")


def test_agent_templates_are_separate_from_the_optimization_library():
    from merlin.agent import prompts

    package = DESIGNS.parents[1] / "src" / "merlin"
    assert not (package / "prompts").exists()
    assert prompts.ROOT == package / "agent" / "prompts"
    assert "You are working inside a harness" in prompts.text("developer/harness")
    assert library.prompt_root() == DESIGNS.parents[1] / "lib" / "prompts"
    assert (library.prompt_root() / "mechanisms/catalog.json").is_file()
    assert not any(p.id.startswith(("developer/", "turns/", "roles/")) for p in library.load())


def test_every_library_prompt_parses():
    for prompt in library.load():
        assert prompt.body.strip(), prompt.id


@pytest.mark.parametrize("name, present, absent", [
    ("gemmini", {"compute/systolic", "communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation"},
     {"communication/mmio-csr", "numerics/block-scaled", "compute/simt"}),
    ("atlas", {"compute/systolic", "communication/mmio-csr", "communication/dma", "numerics/mixed-precision-float"},
     {"communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation"}),
    ("mx_gemmini", {"compute/systolic", "communication/rocc", "numerics/block-scaled", "numerics/mixed-precision-float"},
     {"compute/vector", "communication/mmio-csr"}),
])
def test_library_selection_follows_each_designs_traits(name, present, absent):
    chosen = {p.id for p in library.select(derive(load_design(DESIGNS / name / "spec")))}
    assert present <= chosen and not absent & chosen
    assert {"method/evidence", "method/generalization"} <= chosen


def test_transform_catalog_uses_real_passes_and_selected_design_traits(capsys):
    import json

    from merlin.cli import main
    from merlin.common.digest import is_sha256
    from merlin.compiler.pipeline import TRANSFORMS
    from merlin.oot.repository.hooks import family_requirements

    spec = DESIGNS / "gemmini" / "spec"
    design = load_design(spec)
    assert main(["lib", "transforms", str(spec)]) == 0
    published = json.loads(capsys.readouterr().out)
    assert published == library.transformations(design)
    assert published["design_sha256"] == design.sha256
    for row in published["global_transforms"]:
        transform = TRANSFORMS[row["pass"]]
        assert row["implementation"] == transform.source_record()
        assert {key: item["default"] for key, item in row["options"].items()} == transform.options
        assert {key: item["minimum"] for key, item in row["options"].items() if "minimum" in item} == transform.minimums
    changed = load_design(DESIGNS / "atlas" / "spec")
    observed = {row["family"]: row for row in published["target_families"]}
    reduced = {row["family"]: row for row in library.transformations(changed)["target_families"]}
    for name, requirements in family_requirements().items():
        assert observed[name]["requires"] == list(requirements)
        assert observed[name]["eligible"] is (not observed[name]["missing_traits"])
        assert is_sha256(observed[name]["implementation"]["tree_sha256"])
        assert reduced[name]["implementation"] == observed[name]["implementation"]
    assert observed["systolic"]["eligible"] and not reduced["systolic"]["eligible"]
    assert "accumulator" in reduced["systolic"]["missing_traits"]


def test_strategy_catalog_reports_checked_family_entry_points_and_fallbacks(monkeypatch):
    from importlib import import_module
    from inspect import Parameter, signature

    from merlin.common.digest import sha256_file
    from merlin.compiler.pipeline import Transform
    from merlin.compiler.target.common.library_sources import library_modules

    spec = load_design(DESIGNS / "gemmini" / "spec")
    unexpanded = library.transformations(spec)
    def unexpected_pass_digest(_):
        pytest.fail("strategy inspection should not open unrelated global transforms")

    monkeypatch.setattr(Transform, "source_record", unexpected_pass_digest)
    expanded = library.transformations(spec, strategies="systolic")
    systolic, = [row for row in unexpanded["target_families"] if row["family"] == "systolic"]
    assert expanded["family"] == systolic
    assert expanded["schema"] == "merlin.lib.schedule_strategies.v1"
    strategies = expanded["strategies"]
    by_name = {}
    for row in strategies:
        module, _, name = row["entrypoint"].rpartition(".")
        assert module in library_modules()
        owner = import_module(module)
        function = getattr(owner, name)
        assert row["implementation_sha256"] == sha256_file(owner.__file__)
        assert row["required_arguments"] == [p.name for p in signature(function).parameters.values()
                                              if p.default is Parameter.empty
                                              and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
        assert row["optional_arguments"] == [p.name for p in signature(function).parameters.values()
                                              if p.default is not Parameter.empty
                                              and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
        assert row["admission_event"] == function.admission_api
        assert row["fallback"] == function.admission_fallback_route
        by_name[name] = row
    assert "consumer emits nothing on refusal" in by_name["schedule_dense_shared_rhs"]["fallback"]
    panels = by_name["schedule_dense_shared_rhs_panels"]
    assert "one verified loop body for all full panels" in panels["contract"]
    assert "raw accumulator-width outputs" in panels["contract"]
    assert "emits no segmented RHS schedule" in panels["fallback"]
    joined = by_name["schedule_dense_row_join"]
    assert "One physical M tile" in joined["contract"]
    assert "original shared RHS route" in joined["fallback"]
    assert {"dispatch", "storage", "epoch_law", "transfers", "external_buffers_disjoint"} <= set(
        joined["required_arguments"]
    )
    pipeline = by_name["schedule_dense_pipeline"]
    assert {"automatic_panels", "pipeline_admission", "source_identity"} <= set(pipeline["optional_arguments"])
    assert "independently qualified overlap law" in pipeline["contract"]
    assert "keeps the compact planner" in pipeline["contract"]
    assert "original readout" in by_name["schedule_dense_ready_readout"]["fallback"]
    assert "materializer emits nothing on refusal" in by_name["materialize_grouped_rolling_window"]["fallback"]
    assert "issue/progress laws" in by_name["materialize_grouped_rolling_window"]["contract"]
    with raises(ValueError, contains="unknown schedule family"):
        library.transformations(spec, strategies="unregistered")


def test_grouped_rolling_catalog_fallback_is_reported_by_real_refusal(monkeypatch):
    from merlin.compiler.target.common import library_sources
    from merlin.compiler.target.systolic.spatial.rolling_window import materialize_grouped_rolling_window

    monkeypatch.setattr(library_sources, "_ADMISSIONS", {})
    monkeypatch.setattr(library_sources, "_ADMISSION_STATE", {"dropped": 0, "exit_hook": True})
    with raises(ValueError, contains="requires its original rolling-window plan"):
        materialize_grouped_rolling_window(None, output_rows=2)
    event = materialize_grouped_rolling_window.admission_api
    refused = [row for row in library_sources.admission_records() if row["api"] == event and not row["admitted"]]
    assert any(row["fallback_route"] == materialize_grouped_rolling_window.admission_fallback_route for row in refused)
