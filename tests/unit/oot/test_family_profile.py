"""Drive workload-conditioned grading and synthetic capsules with real captured phases."""

from dataclasses import replace
import json
from pathlib import Path
import random

import pytest

from tests.assertions import raises

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.contracts import load_design, write_design
from merlin.oot.grading import families
from merlin.oot.grading.probe import draw, probe
from merlin.testgen.workload.families import _source_pattern, _residual_patterns, workload_profile
from oot_fixtures import make_compiler

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/fixtures/frontend"
SPEC = ROOT / "examples/designs/gemmini/spec"


def app(phases, repeats=None):
    design = load_design(SPEC)
    workload = {"id": "application", "capture": "tiny_session", "phases": phases,
                "capture_phases": {"initial": "encode"} if "initial" in phases else {}, "repeats": repeats or {}}
    return replace(design, application={**design.application, "workloads": [workload]})


def test_selected_phases_and_execution_counts_change_observations(tmp_path):
    selected = workload_profile(app(["initial", "step"], {"step": 3}), [FIXTURES / "session-int8"])
    assert selected["patterns"]["fc"] == [{"count": 4, "pattern": []}]
    phases = selected["captures"][0]["phases"]
    assert [p["capture_phase"] for p in phases] == ["encode", "step"]
    assert all(p["observations"] == [{"family": "fc", "pattern": [], "aten_site": "linear"}] for p in phases)
    assert all(p["prepared_sha256"] and p["basis"] == "original_aten_sites_and_prepared_residuals" for p in phases)
    examples = list(families.workload_witnesses(selected, tmp_path))
    assert len(examples) == 1 and examples[0][1]["observed_count"] == 4
    assert examples[0][1]["profile_sha256"] == canonical_sha256(selected)
    ir.parse((examples[0][0] / "program.mlir").read_text()).verify()
    head = workload_profile(app(["head"]), [FIXTURES / "session-int8"])
    assert all(not rows for rows in head["patterns"].values())
    head_phase, = head["captures"][0]["phases"]
    assert head_phase["status"] == "no_supported_geometry" and head_phase["unmatched_source_overloads"]
    with raises(ValueError, contains="requires captured program"):
        workload_profile(app(["missing"]), [FIXTURES / "session-int8"])
    with raises(ValueError, contains="bound to"):
        workload_profile(app(["initial"]), [FIXTURES / "int8"])


def test_agent_probe_and_manifest_use_the_same_profile(tmp_path, monkeypatch):
    spec = write_design(app(["initial"]), tmp_path / "spec")
    design = load_design(spec)
    bundle = FIXTURES / "session-int8"
    expected = workload_profile(design, [bundle])
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(spec))
    monkeypatch.delenv("MERLIN_FAMILY_PROFILE", raising=False)
    monkeypatch.delenv("MERLIN_FAMILY_BUNDLES", raising=False)
    monkeypatch.delenv("MERLIN_DEVELOPMENT_BUNDLE", raising=False)
    monkeypatch.setenv("MERLIN_QUALIFY_BUNDLE", str(bundle))
    unprofiled, = draw(1, 3, kinds=("fc",), unit=design.name)
    assert unprofiled.sampling == {"basis": "generic_coverage", "profile_sha256": None}
    monkeypatch.setenv("MERLIN_DEVELOPMENT_BUNDLE", str(bundle))
    with raises(ValueError, contains="held-out bundle"):
        draw(1, 3, kinds=("fc",), unit=design.name)
    monkeypatch.setenv("MERLIN_QUALIFY_BUNDLE", str(tmp_path / "unavailable"))
    repo = make_compiler(tmp_path / "backend")
    report = probe(repo, count=2, seed=3, families=("fc", "conv"))
    assert [p["sampling"]["basis"] for p in report.programs] == ["workload_frequency", "generic_coverage"]
    assert all(p["sampling"]["profile_sha256"] == canonical_sha256(expected) for p in report.programs)
    path = tmp_path / "profile.json"
    write_pretty_json(path, expected)
    monkeypatch.setenv("MERLIN_FAMILY_PROFILE", str(path))
    assert report.programs == [p.describe() for p in draw(2, 3, kinds=("fc", "conv"), unit=design.name)]
    monkeypatch.setenv("MERLIN_UNSEEN_BUNDLE", str(bundle))
    with raises(ValueError, contains="held-out bundle"):
        draw(1, 3, kinds=("fc",), unit=design.name)
    monkeypatch.delenv("MERLIN_UNSEEN_BUNDLE")
    changed = json.loads(path.read_text())
    changed["patterns"]["fc"][0]["count"] += 1
    write_pretty_json(path, changed)
    with raises(ValueError, contains="phase observations"):
        draw(2, 3, kinds=("fc",), unit=design.name)


def test_unsupported_dilation_padding_groups_and_dynamic_width_are_excluded():
    row = {"overload": "aten.conv2d.default", "args": [{"shape": [1, 3, 8, 8]}, {"shape": [8, 3, 5, 5]}],
           "kwargs": {"padding": [2, 2], "stride": [3, 3]}}
    assert _source_pattern(row) == ("conv", (5, 3))
    for change in ({"padding": [0, 2]}, {"dilation": [2, 2]}, {"groups": 3}, {"stride": [1, 2]}):
        assert _source_pattern({**row, "kwargs": row["kwargs"] | change}) is None


def test_rare_patterns_use_the_observed_weights():
    rows = [{"pattern": [5, 1], "count": 10}, {"pattern": [3, 1], "count": 1}]
    rng = random.Random(11)
    samples = [families.draw_conv(rng, 8, rows)["kernel"] for _ in range(250)]
    assert samples.count(5) > 6 * samples.count(3) > 0


@pytest.mark.parametrize(("kind", "stride"), [("identity", 1), ("projection", 3)])
def test_residual_patterns_follow_shared_ssa_and_real_stride(kind, stride):
    shape = {"cin": 4, "cm": 1, "f": 4, "h": 4, "w": 4, "stride": stride, "shortcut": kind}
    module = ir.parse(families.block_program(shape))
    assert [(k, p) for k, p, _ in _residual_patterns(module, "arbitrary_name")] == [
        ("residual", (kind, stride)), ("block", (kind, stride))]


def test_bundle_profile_rejects_mismatched_access_map(tmp_path):
    from merlin.testgen.workload.geometry import _convolution
    # One im2col column gather with true NCHW coordinates and a 1x1 OIHW weight.
    text = """module {
      func.func @f(%x: tensor<1x2x4x4xf32>, %w: tensor<3x2x1x1xf32>) -> tensor<3x4xf32> {
        %buf = tensor.empty() : tensor<2x1x1x1x2x2xf32>
        %g = linalg.generic {indexing_maps = [affine_map<(c,y,x,n,h,w)->(n,c,h*2+y,w*2+x)>,
          affine_map<(c,y,x,n,h,w)->(c,y,x,n,h,w)>], iterator_types = ["parallel","parallel","parallel","parallel","parallel","parallel"]}
          ins(%x : tensor<1x2x4x4xf32>) outs(%buf : tensor<2x1x1x1x2x2xf32>) {
          ^bb0(%v:f32,%o:f32): linalg.yield %v : f32
        } -> tensor<2x1x1x1x2x2xf32>
        %a = tensor.collapse_shape %w [[0],[1,2,3]] : tensor<3x2x1x1xf32> into tensor<3x2xf32>
        %b = tensor.collapse_shape %g [[0,1,2],[3,4,5]] : tensor<2x1x1x1x2x2xf32> into tensor<2x4xf32>
        %z = tensor.empty() : tensor<3x4xf32>
        %p = linalg.matmul ins(%a,%b : tensor<3x2xf32>,tensor<2x4xf32>) outs(%z : tensor<3x4xf32>) -> tensor<3x4xf32>
        func.return %p : tensor<3x4xf32>
      }}"""
    from xdsl.dialects.builtin import StringAttr

    for body, expected in ((text, (1, 2, 2, 3)), (text.replace("w*2+x", "w+x"), None)):
        dot = next(op for op in ir.parse(body).walk() if op.name == "linalg.matmul")
        dot.attributes["prov.aten"] = StringAttr("aten.convolution.default")
        match = _convolution(dot)
        assert (match and match[0]) == expected


def test_repackaging_held_out_inputs_cannot_supply_sampling_evidence(tmp_path, monkeypatch):
    import shutil

    from merlin.testgen.workload.families import grading_profile

    spec = write_design(app(["initial"]), tmp_path / "spec")
    design = load_design(spec)
    held = FIXTURES / "session-int8"
    copy = shutil.copytree(held, tmp_path / "development")
    manifest = copy / "bundle.json"
    data = json.loads(manifest.read_text())
    data["environment"]["threads"] += 1
    write_pretty_json(manifest, data)
    profile = workload_profile(design, [copy])
    receipt = tmp_path / "profile.json"
    write_pretty_json(receipt, profile)
    monkeypatch.setenv("MERLIN_UNSEEN_BUNDLE", str(held))
    monkeypatch.delenv("MERLIN_FAMILY_PROFILE", raising=False)
    monkeypatch.delenv("MERLIN_FAMILY_BUNDLES", raising=False)
    monkeypatch.setenv("MERLIN_DEVELOPMENT_BUNDLE", str(copy))
    with pytest.raises(ValueError, match="held-out bundle"):
        grading_profile(spec, design.name)
    monkeypatch.setenv("MERLIN_FAMILY_PROFILE", str(receipt))
    with pytest.raises(ValueError, match="held-out bundle"):
        grading_profile(spec, design.name)
    del profile["captures"][0]["phase_input_sha256s"]
    write_pretty_json(receipt, profile)
    with pytest.raises(ValueError, match="phase input hashes"):
        grading_profile(spec, design.name)
