"""``merlin oot sections``: partition, signatures, operands and products on a bundle with repeated blocks."""

import json

import numpy as np
import pytest
from sections_fixture import build

from merlin.api import load_bundle, prepare, verify
from merlin.compiler.frontend import ir
from merlin.compiler.frontend import sections as cut
from merlin.oot import cli
from merlin.oot.grading import run as execution
from merlin.oot.grading import sections
from merlin.verification import reference
from merlin.verification.numerical import load_program


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return build(tmp_path_factory.mktemp("repeated") / "bundle")


def _phase(path):
    (phase,) = prepare(load_bundle(path))
    return phase


def _signatures(path, granularity="block"):
    return [s.signature for s in cut.partition(_phase(path), granularity).sections]


@pytest.mark.parametrize("granularity", cut.GRANULARITIES)
def test_passthrough_phase_has_no_empty_section(granularity):
    text = """module {
      func.func @forward(%input: tensor<4xf32>) -> tensor<4xf32> {
        return %input : tensor<4xf32>
      }
    }"""
    found = cut.partition(None, granularity, text=text, name="passthrough")
    assert not found.sections
    assert found.totals["ops"] == 0
    edge, = found.boundary_graph()["edges"]
    assert edge["producer"] == {"argument": 0} and edge["returns"] == [0]


def test_blocks_follow_provenance_and_cover_every_op(bundle):
    found = cut.partition(_phase(bundle), "block")
    assert found.granularity == "block"
    assert [s.name for s in found.sections] == ["embed", "layers.0", "layers.1", "layers.2", "output"]
    owned = [op for s in found.sections for op in s.ops]
    assert len(owned) == len(set(owned)) == found.totals["ops"]  # disjoint, and every op but cheap constants
    for s in found.sections[1:4]:  # quantize, matmul, dequantize, residual add, relu: one block
        assert s.contractions == 1 and len(s.conversions) == 1
        assert s.roles == ["activation", "state", "state"] and len(s.outputs) == 1
    assert found.sections[-1].name == cut.OUTPUT and found.sections[-1].contractions == 1  # the unattributed head
    assert found.totals["macs"] == 3 * 4 * 8 * 8 + 4 * 8 * 4
    graph = found.boundary_graph()
    inter_section = [edge for edge in graph["edges"] if "section" in edge["producer"] and edge["consumers"]]
    assert [(edge["producer"]["section"], edge["consumers"][0]["section"])
            for edge in inter_section] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert sum(len(edge["returns"]) for edge in graph["edges"]) == 1


def test_signature_excludes_weights_and_scales_but_not_shapes(bundle, tmp_path):
    names = [s.signature for s in cut.partition(_phase(bundle), "block").sections]
    assert names[1] == names[2] == names[3] and len(set(names)) == 3  # different weights and scales, one program
    assert _signatures(build(tmp_path / "seed", seed=7)) == names  # other weights, scales and inputs
    assert _signatures(build(tmp_path / "rows", rows=6))[1] != names[1]  # a shape is structure
    assert _signatures(build(tmp_path / "relu", relu_zero=0.5))[1] != names[1]  # max(x, 0) is a special constant


def test_constant_classes():
    from xdsl.dialects.builtin import FloatAttr, IndexType, IntegerAttr, f32, i32

    assert cut.constant_class(FloatAttr(0.031, f32)) == cut.constant_class(FloatAttr(0.5, f32)) == "f32 *"
    assert cut.constant_class(FloatAttr(0.0, f32)) != cut.constant_class(FloatAttr(-0.0, f32))
    assert cut.constant_class(IntegerAttr(127, i32)) == "i32 127"
    assert cut.constant_class(IntegerAttr(1234567, i32)) == cut.constant_class(IntegerAttr(1500000, i32))
    assert cut.constant_class(IntegerAttr(100, i32)) != cut.constant_class(IntegerAttr(1000, i32))  # 8 vs 16 bits
    assert cut.constant_class(IntegerAttr(1000, IndexType())) == "index 1000"


def test_multiplicity_and_coverage(bundle):
    found = sections.survey(bundle)
    assert [(g.name, g.multiplicity) for g in found.groups] == [
        ("forward.embed", 1), ("forward.layers.0", 3), ("forward.output", 1)]
    record = found.describe()
    assert record["sections"] == 5 and record["unique"] == 3
    once = (4 * 8 * 8 + 4 * 8 * 4) / found.totals["macs"]
    assert record["coverage"]["executed"]["macs"] == pytest.approx(once, abs=1e-6)
    assert record["coverage"]["represented"]["macs"] == 1.0
    assert [o.name for o in sections.survey(bundle, occurrences=2).chosen] == [
        "forward.embed", "forward.layers.0", "forward.layers.0@2", "forward.output"]


def test_other_granularities(bundle, tmp_path):
    phase = _phase(bundle)
    per_op = cut.partition(phase, "op")
    assert [s.contractions for s in per_op.sections] == [1, 1, 1, 1]
    assert per_op.sections[1].signature == per_op.sections[2].signature
    assert len(cut.partition(phase, "cut").sections) == 4
    bare = cut.partition(_phase(build(tmp_path / "bare", fqn=False)), "auto")
    assert bare.granularity == "cut" and bare.sections[1].signature == per_op.sections[1].signature


def test_section_operands_come_from_the_phase_and_match_its_golden(bundle):
    found = sections.survey(bundle, occurrences=3)
    report = sections.capture(found)
    assert report["ok"] and report["end_to_end"]["forward"]["anchored"] == 4
    assert report["end_to_end"]["forward"]["outputs"][0]["exact"]
    by_name = {o.name: o for o in found.chosen}
    blocks = [by_name["forward.layers.0"], by_name["forward.layers.0@2"], by_name["forward.layers.0@3"]]
    np.testing.assert_array_equal(blocks[1].inputs[0], blocks[0].goldens[0])  # one block's output feeds the next
    np.testing.assert_array_equal(blocks[2].inputs[0], blocks[1].goldens[0])
    np.testing.assert_array_equal(by_name["forward.output"].inputs[0], blocks[2].goldens[0])
    data = load_program(bundle, "forward")
    np.testing.assert_array_equal(by_name["forward.output"].goldens[0], data.goldens[0])  # the head's is the model's
    np.testing.assert_array_equal(blocks[1].inputs[1], data.arguments[2])  # its own weights, not the first block's
    assert all(o.check["bit_exact"] for o in found.chosen)


def test_products_are_admitted_bundles_and_programs(bundle, tmp_path):
    found = sections.survey(bundle)
    record = sections.write(found, tmp_path / "out")
    products = record["products"]
    unique = load_bundle(products["bundle"])
    assert [p.name for p in unique.programs] == ["forward.embed", "forward.layers.0", "forward.output"]
    assert unique.program("forward.layers.0").record["section"]["multiplicity"] == 3
    report = verify(products["bundle"])
    assert report["ok"], report
    assert report["programs"]["forward.layers.0"]["anchored"]["conversions"] == 1
    (stitched,) = prepare(load_bundle(products["stitched"]))
    assert stitched.program.record["section"]["sections"] == ["embed", "layers.0", "output"]
    # layers.0 is wired from embed; the head reads layers.2's output, which the stitch skips: an argument
    activations = [row for row in stitched.program.record["arguments"] if row["kind"] == "input"]
    assert [row["name"] for row in activations][:1] == ["x"] and len(activations) == 2
    assert activations[1]["from"]["section"] == "layers.2"
    assert verify(products["stitched"])["ok"]
    files = sorted(p.name for p in (tmp_path / "out" / "programs").iterdir())
    assert files == ["forward.embed.mlir", "forward.layers.0.mlir", "forward.output.mlir", "forward.stitched.mlir"]
    saved = json.loads((tmp_path / "out" / "sections.json").read_text())
    assert saved["capture"]["ok"] and saved["unique"] == 3 and saved["glue"]["ops_outside_sections"] == 0


def test_stitched_program_runs_each_unique_section_once(bundle):
    found = sections.survey(bundle)
    part = found.partitions[0]
    text, inputs, outputs, marks = part.stitched([0, 1, 4])
    assert marks == [0, 3]  # layers.0's quantize and the head's, renumbered 0 and 1 in the text
    assert sum(1 for op in reference.parse(text).walk() if ir.op_name(op) == reference.QUANTIZE) == 2
    sources = [part.describe_ref(r) for r in inputs if r[0] != cut.ARGUMENT]
    assert [s["section"] for s in sources] == ["layers.2"]
    assert len(outputs) == 2  # layers.0's output (it feeds layers.1, skipped) and the model's


def test_composed_estimate_arithmetic(bundle):
    found = sections.survey(bundle)
    estimate = sections.compose(found, {"forward.embed": 10, "forward.layers.0": 100, "forward.output": 7})
    assert estimate["cycles"] == 10 + 3 * 100 + 7 and estimate["complete"] and not estimate["missing"]
    partial = sections.compose(found, {"forward.layers.0": 100})
    assert partial["cycles"] == 300 and partial["missing"] == ["forward.embed", "forward.output"]
    assert partial["coverage"]["represented"]["macs"] == pytest.approx(3 * 256 / found.totals["macs"], abs=1e-6)
    assert estimate["glue"]["ops_outside_sections"] == 0 and estimate["glue"]["boundary_values"] == 4


def _fake_engine(monkeypatch, tmp_path, cycles):
    from oot_fixtures import fake_sims, make_compiler

    class Tools:
        def command(self, *args, **kwargs):
            return ["engine"]

        def compile_env(self):
            return {}

    seen = []

    def build(repo, command, plan, program, index, seed, dest, **kwargs):  # compiled, linked and run
        data = kwargs["goldens"]
        assert program.family == "whole_phase" and data
        seen.append(kwargs)
        return execution.Outcome(program.name, program.family, {}, True, cycles=cycles(len(seen))), None

    monkeypatch.setattr(execution, "_build", build)
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls, *, repo: Tools()))
    sims = fake_sims(tmp_path / "sims", monkeypatch, "cycle-approx")
    return make_compiler(tmp_path / "repo"), sims, seen


def test_grade_composes_cycles_times_multiplicity(bundle, tmp_path, monkeypatch):
    repo, sims, seen = _fake_engine(monkeypatch, tmp_path, lambda n: 100 * n)
    result = sections.grade(repo, bundle, out=tmp_path / "graded", sims=sims, jobs=1)
    assert result["passed"], result["checks"]
    assert [c["name"] for c in result["checks"]] == ["forward.embed", "forward.layers.0", "forward.output"]
    assert result["metrics"]["fidelity"] == "cycle-approx"
    assert result["metrics"]["cycles"] == 100 + 3 * 200 + 300
    assert result["metrics"]["estimate"]["complete"]
    assert len(seen) == 3 and seen[1]["inputs"][1].dtype == np.int8  # the block's own weights reach the harness


def test_grade_stitched_apportions_by_work(bundle, tmp_path, monkeypatch):
    repo, sims, seen = _fake_engine(monkeypatch, tmp_path, lambda n: 1000)
    result = sections.grade(repo, bundle, mode="stitched", out=tmp_path / "graded", sims=sims)
    found = sections.survey(bundle)
    ran = sum(s.work for s in found.partitions[0].sections if s.name in ("embed", "layers.0", "output"))
    assert result["passed"] and len(seen) == 1
    assert result["metrics"]["cycles"] == round(1000 * found.totals["work"] / ran)


def test_grade_as_a_grader_tier_finds_the_workspace_and_the_bundle_variable(bundle, tmp_path, monkeypatch, capsys):
    repo, sims, seen = _fake_engine(monkeypatch, tmp_path, lambda n: 100)
    monkeypatch.setenv("MERLIN_LOOP_WORKSPACE", str(repo))
    monkeypatch.setenv("MERLIN_BUNDLE_SECTIONS_TEST", str(bundle))
    argv = ["sections", "grade", "--bundle-env", "MERLIN_BUNDLE_SECTIONS_TEST", "--sims", str(sims),
            "--out", str(tmp_path / "graded"), "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"] and len(seen) == 3 and verdict["metrics"]["cycles"] == 500
    assert cli.main(["sections", "grade", "--bundle-env", "MERLIN_BUNDLE_NONE", "--verdict"]) == 2
    assert "set MERLIN_BUNDLE_NONE" in capsys.readouterr().out


def test_cli_lists_and_writes(bundle, tmp_path, capsys):
    assert cli.main(["sections", str(bundle), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["unique"] == 3 and record["groups"][1]["multiplicity"] == 3
    assert cli.main(["sections", str(bundle), "--granularity", "op", "--write", str(tmp_path / "w")]) == 0
    out = capsys.readouterr().out
    assert "4 sections, 3 unique signatures" in out and "capture ok" in out
    assert (tmp_path / "w" / "bundle" / "bundle.json").is_file()


def test_a_section_that_was_not_measured_is_not_a_pass(bundle, tmp_path, monkeypatch):
    repo, sims, seen = _fake_engine(monkeypatch, tmp_path, lambda n: 100)
    build = execution._build

    def build_one(*args, **kwargs):
        outcome, job = build(*args, **kwargs)
        outcome.passed = None if len(seen) == 3 else True
        return outcome, job

    monkeypatch.setattr(execution, "_build", build_one)
    result = sections.grade(repo, bundle, out=tmp_path / "graded", sims=sims, jobs=1)
    assert not result["passed"] and result["counts"] == {"passed": 2, "failed": 0, "not_measured": 1}
