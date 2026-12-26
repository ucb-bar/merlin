"""Pin external publication readers independently of shared command analysis."""
import json

import pytest
from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.parser import Parser

from merlin.common.digest import sha256_file
from merlin.contracts import authored, providers
from merlin.tools.cca import ports, stages
from merlin.tools.cca.contracts import Observation
from merlin.tools.cca.ranking import Candidate, rank


def test_renamed_provider_is_pinned_and_report_paths_cannot_supply_code(tmp_path, monkeypatch):
    monkeypatch.setattr(authored, "_DESIGNS", tmp_path)
    monkeypatch.setattr(providers, "_DESIGNS", tmp_path)
    package = tmp_path / "third_array/spec/publication"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").write_text(
        "from merlin.tools.cca.ports import Hooks\nfrom .mapping import coordinates\n"
        "def provide(): return Hooks(bind_image=coordinates)\n")
    code = package / "mapping.py"
    code.write_text("def coordinates(tile): return tile // 3\n")
    spec = {"target": "third_array", "publication_sha256": providers.identity("third_array", "publication")}
    assert ports.hooks(spec).bind_image(8) == 2
    assert ports.hooks({"path": str(package), "target": "unknown"}).bind_image is None
    with pytest.raises(ValueError, match="changed"):
        ports.hooks(spec | {"target": "../third_array"})
    code.write_text("raise AssertionError('untrusted source executed')\n")
    with pytest.raises(ValueError, match="changed"):
        ports.hooks(spec)
    (package / "indirect.py").symlink_to(code)
    with pytest.raises(ValueError, match="indirect"):
        providers.identity("third_array", "publication")


def test_mlir_has_ssa_edges_and_preserves_dynamic_issue_ids(tmp_path):
    lift = {"program": {"sha256": "a" * 64},
            "sites": [{"pc": 12, "name": 'a"\\b', "role": "read"}, {"pc": 4, "name": "accumulate"}],
            "events": [{"seq": 0, "pc": 12}, {"seq": 1, "pc": 12}, {"seq": 2, "pc": 4}]}
    schedule = {"coverage": {"unknown_operands": 2},
                "local_dependencies": {"examples": [{"producer": 1, "consumer": 2,
                                                       "read": {"memory": "buf", "rows": [8, 16]}}]}}
    info = stages.publish(tmp_path, lift, schedule)
    ctx = Context(allow_unregistered=True)
    ctx.load_dialect(Builtin)
    module = Parser(ctx, (tmp_path / info["file"]).read_text()).parse_module()
    module.verify()
    coverage, producer, consumer, edge = module.body.block.ops
    assert coverage.attributes["unknown_operands"].value.data == 2
    assert producer.attributes["issues"].value.data == 2
    assert edge.attributes["producer_issue"].value.data == 1
    assert tuple(edge.operands) == (producer.results[0], consumer.results[0])
    assert "completion_issue" not in edge.attributes


def test_stage_inventory_distinguishes_missing_from_tampered(tmp_path):
    manifest = tmp_path / "compile.json"
    manifest.write_text(json.dumps({"stages": [], "passes": [], "artifact": "linked.o"}))
    placed = tmp_path / "input.interface.mlir"
    placed.write_text("module {}")
    view = tmp_path / "cca.mlir"
    view.write_text("module {}")
    lift = {"program": {"sha256": "binary"}, "compiler": {
        "binary_sha256": "binary", "placed_sha256": sha256_file(placed), "compile_record_sha256": sha256_file(manifest)}}
    path = tmp_path / "lifted.json"
    path.write_text(json.dumps(lift))
    (tmp_path / "phase.json").write_text(json.dumps({
        "program_sha256": "binary", "mlir": {"sha256": sha256_file(view)}, "lift_sha256": sha256_file(path)}))
    rows = stages.inventory(tmp_path, path, tmp_path)["stages"]
    states = {r["stage"]: r["status"] for r in rows}
    assert states["dispatch"] == "matched" and states["object"] == "not_retained"
    assert states["torchao.fx.py"] == "not_supplied"
    placed.write_text("changed")
    with pytest.raises(ValueError, match="digest mismatch for dispatch"):
        stages.inventory(tmp_path, path, tmp_path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="pin this lift"):
        stages.inventory(tmp_path, path, tmp_path)


def test_review_order_and_new_metric_do_not_need_a_transformation_branch():
    candidates = [Candidate("missing", 900, False, True), Candidate("hypothesis", 600, True, False),
                  Candidate("cost", 500, True, True, True), Candidate("checked", 500, True, True)]
    assert [c.key for c in rank(reversed(candidates))] == ["checked", "cost", "hypothesis"]
    rule = Observation("ops.configs", "decrease", preserve=("output",), costs=("stores",))
    before = {"ops": {"configs": 17}, "output": "same", "stores": 1}
    assert rule.compare(before, before | {"ops": {}}) == "unestablished"
    assert rule.compare(before, before | {"ops": {"configs": 2}, "stores": 2}) == "cost_increase"
    assert rule.compare(before, before | {"ops": {"configs": 2}}) == "observed"


def test_vector_evidence_requires_unique_observed_case():
    from merlin.tools.cca.semantic import vectors

    def tile(field):
        return {"memory": "tiles", "at": ["this", field], "rows": ["this", "rows"], "format": "half"}

    case = {"when": [[["==", ["this", "selector"], 5], True]], "op": "square",
            "reads": [tile("input")], "writes": [tile("output")]}
    form = {"name": "apply", "cases": [case]}
    spec = {"target": "third_array", "local_memories": {"tiles": {"rows": 32, "row_bytes": 16}},
            "semantics": {"formats": {"half": {"bits": 16}}, "forms": {"V": [form]}}}
    fields = {"input": 0, "output": 12, "rows": 3, "selector": 5}
    event = {"seq": 7, "name": "V", "form": "apply", "fields": fields}
    row, = vectors(spec, [event])
    assert (row["operation"], row["logical_elements_per_command"]) == ("square", 24)
    for key, value in (("selector", None), ("selector", 4), ("output", 31)):
        assert not list(vectors(spec, [event | {"fields": fields | {key: value}}]))
    form["cases"].append(case | {"op": "cube"})
    assert not list(vectors(spec, [event]))
    form["cases"] = [case | {"when": [[["last", "config", "selector"], True]]}]
    assert not list(vectors(spec, [event]))


def test_bundled_designs_have_no_legacy_analysis_providers():
    from pathlib import Path

    designs = Path(__file__).resolve().parents[4] / "examples/designs"
    for spec in designs.glob("*/spec"):
        for path in (spec.parent / "cca.json", spec / "cca.json", spec / "cca"):
            assert not path.is_symlink() and not path.exists(), path
    assert set(ports.Hooks.__annotations__) == {"bind_image", "bind_connected", "timing", "replay_arm"}
