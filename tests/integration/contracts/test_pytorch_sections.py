"""Exercise complete CPU-origin sections and exact captured phase binding."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.assertions import raises

from xdsl.dialects.builtin import StringAttr

from merlin.common.paths import repo_root
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.grading.sections import survey
from merlin.testgen.workload.pytorch_sections import (
    _proven_dead,
    _restore_dense_layout,
    _same_phase_body,
    generate_pytorch_sections,
    replay_pytorch_phase,
)
from merlin.testgen.workload.section_replay import check_phase, replay_interfaces


def test_source_runtime_provenance_cannot_mask_changed_literal():
    text = """module {
      func.func @forward() -> f32 {
        %r = arith.constant 1.0 : f32
        return %r : f32
      }
    }"""
    original, replay = (ir.entry_function(ir.parse(text)) for _ in range(2))
    original.body.block.first_op.attributes["prov.source_runtime"] = StringAttr("torch+one")
    replay.body.block.first_op.attributes["prov.source_runtime"] = StringAttr("torch+two")
    assert _same_phase_body(original, replay)

    different = ir.entry_function(ir.parse(text.replace("1.0", "2.0")))
    assert not _same_phase_body(original, different)


def test_checked_sections_and_missing_source_receipts(tmp_path):
    torch = pytest.importorskip("torch")
    capture = pytest.importorskip("m2m.capture").capture
    workload = tmp_path / "tiny"
    workload.mkdir()
    (workload / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "section_sources"\nentry = "model:build"\n')
    (workload / "model.py").write_text(
        "import torch\n"
        "from m2m.workload import Program\n"
        "def build(params, *, seed):\n"
        "    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))\n"
        "    return [Program('forward', model, (torch.arange(8).float().reshape(2, 4),))]\n")
    bundle = capture(workload, format="fp32", out=tmp_path / "bundle", keep_exports=True)
    source = bundle / "programs/forward/source.pt2"
    found = survey(bundle)
    cases = generate_pytorch_sections(bundle, found, {"forward": source}, tmp_path / "selected")
    report = json.loads((tmp_path / "selected/coverage.json").read_text())
    assert len(cases) == report["live_signatures"] > 1
    for _, folder, inputs, goldens in cases:
        output = torch.export.load(folder / "program.pt2").module()(*inputs)
        for actual, expected in zip(output, goldens, strict=True):
            np.testing.assert_array_equal(actual.detach().numpy(), expected, strict=True)
    replay = replay_pytorch_phase(bundle, found, "forward", source, tmp_path / "stitched")
    assert len(replay["replayed_sections"]) == len(found.partitions[0].sections)
    assert replay["phase_checks"][0]["bit_exact"]
    boundaries = [
        edge for edge in replay["graph"]["edges"] if edge["consumers"] and "section" in edge["producer"]
    ]
    assert boundaries and all("producer_cpu_sha256" in edge for edge in boundaries)

    design = load_design(repo_root() / "examples/designs/gemmini/spec")
    folder = tmp_path / "interface-replay"
    checked = check_phase(bundle, design, "forward", folder)
    assert checked["ok"] and checked["phase_checks"][0]["ok"]
    assert len(checked["sections"]) == len(replay["replayed_sections"])
    assert replay_interfaces(bundle, folder) == checked
    interface = folder / "lowered/section_000/interface.mlir"
    interface.write_text(interface.read_text() + "\n")
    with raises(ValueError, contains="differs from its checked lowering"):
        replay_interfaces(bundle, folder)

    cases = generate_pytorch_sections(bundle, found, {}, tmp_path / "missing")
    assert not cases
    refused = json.loads((tmp_path / "missing/coverage.json").read_text())
    assert refused["live_signatures"] == report["live_signatures"]
    assert all(row["status"] == "refused" and "source export" in row["reason"] for row in refused["sections"])


def test_saved_dense_layout_is_restored_from_canonical_input():
    torch = pytest.importorskip("torch")
    example = torch.arange(24).reshape(1, 4, 6).transpose(1, 2)
    graph = torch.fx.Graph()
    argument = graph.placeholder("tensor")
    graph.output(_restore_dense_layout(graph, argument, example))
    replay = torch.fx.GraphModule(torch.nn.Module(), graph)
    restored = replay(example.contiguous())
    assert restored.stride() == example.stride()
    assert torch.equal(restored, example)


def test_only_unused_pure_tensor_chains_count_as_dead():
    module = ir.parse('''
        "builtin.module"() ({
          "func.func"() <{sym_name = "forward", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>):
            %first = "arith.addf"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            %dead = "arith.addf"(%first, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            %held = "arith.addf"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            %opaque = "unknown.might_write"(%held) : (tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%x) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()
    ''')
    part = SimpleNamespace(_ops=list(ir.entry_function(module).body.block.ops), _users={(0, 0): {1}, (2, 0): {3}})
    assert _proven_dead(part, {0, 1, 2, 3}) == {0, 1}


@pytest.mark.parametrize(("dtype", "words"), [("bfloat16", np.uint16), ("float8_e4m3fn", np.uint8)])
def test_typed_section_inputs_and_boundaries_keep_cpu_words(tmp_path, dtype, words):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ml_dtypes")
    capture = pytest.importorskip("m2m.capture").capture
    (tmp_path / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "typed_sections"\nentry = "model:build"\n')
    (tmp_path / "model.py").write_text(
        "import torch\n"
        "from m2m.workload import Program\n"
        "class RoundTrip(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x.float().clamp(-448.0, 448.0).to(x.dtype)\n"
        "def build(params, *, seed):\n"
        f"    x = torch.tensor([-0.0, 0.0, 1.0, -0.5]).to(torch.{dtype})\n"
        "    return [Program('forward', RoundTrip(), (x,))]\n")
    bundle = capture(tmp_path, format="as_authored", out=tmp_path / "bundle", keep_exports=True)
    found = survey(bundle, elements=frozenset({"bf16", "f8E4M3FN"}))
    source = bundle / "programs/forward/source.pt2"
    selected = tmp_path / "selected"
    cases = generate_pytorch_sections(bundle, found, {"forward": source}, selected)
    report = json.loads((selected / "coverage.json").read_text())
    assert len(cases) == report["live_signatures"] > 0, report
    assert any(check.get("policy") == "exact_storage_words"
               for row in report["sections"] for check in row["checks"])
    word = torch.uint16 if words is np.uint16 else torch.uint8
    for _, folder, inputs, expected in cases:
        output = torch.export.load(folder / "program.pt2").module()(*inputs)
        for value, wanted in zip(output, expected, strict=True):
            if value.dtype == getattr(torch, dtype):
                np.testing.assert_array_equal(value.view(word).numpy(), wanted, strict=True)
